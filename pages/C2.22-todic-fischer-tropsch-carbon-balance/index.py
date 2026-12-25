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
# title: "Todic et al. (2013): a Fischer-Tropsch product distribution whose carbon balance needs the products above C15"
# description: "A Fischer-Tropsch rate model resolved by carbon number, on a cobalt-rhenium catalyst. With its printed constants, at the 24 conditions of the experiments, most of the carbon lies in products above C15, which the printed sums for CO and H2 consumption leave out; the sum over all chains is no safe replacement either: it is 0.49 to 3.2 times the measured consumption with one reading of the site balance and 0.76 to 11 times with the other, and the paper gives no value for the upper limit of that balance."
# categories: [sec:C, struct:S11, tier:T1, data:tier3]
# date: 2026-12-24
# ---
#
# # Todic et al. (2013): a Fischer-Tropsch product distribution whose carbon balance needs the products above C15
#
# **Catalog ID:** `C2.22` · **Structures:** `S11` · **Tier:** T1
#
# Fischer-Tropsch synthesis builds hydrocarbon chains from CO and H₂, one carbon atom at a time. Todic et al. fitted a
# rate model for a cobalt-rhenium catalyst to the products with one to fifteen carbon atoms (C1 to C15), and, as the
# paper says, its sums for the CO and H₂ consumption leave the heavier products out. **With the printed constants,
# 62 to 96 % of the carbon in the model's products lies above C15 at the 24 conditions of the experiments, so these sums
# miss most of the CO that the model consumes at the same temperature and pressures.** That part is an extrapolation,
# larger than the measurements leave room for at two of the three conditions whose product rates the paper draws: the model
# puts 75 % (493 K) and 79 % (503 K) of the carbon above C15, the measurements, read from the figure, at most about 64 % and
# 52 % (at 478 K the difference is within the error of the carbon balance). Use the model for the distribution of C1 to C15,
# take the CO consumption from a measurement or a rate fitted to it on the same catalyst, inside the conditions
# of that fit, and count the difference as heavier products, by-products and error.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.22-todic-fischer-tropsch-carbon-balance"  # equals the page directory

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
# Imports. pymrm is used in model.py: construct_convflux_upwind, construct_div and newton for the second route,
# checks.find_roots for the tank balance. The rate model itself is numpy.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M
from model import ALL

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}
SHORT_C, ALL_C, DATA_C = "#d95f02", "#1f78b4", "black"


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def up(x, digits):
    """Round away from below, for a sentence that says "at most"."""
    return np.ceil(x * 10**digits) / 10**digits


def down(x, digits):
    """Round away from above, for a sentence that says "at least"."""
    return np.floor(x * 10**digits) / 10**digits


# %% [markdown]
# ## Background
#
# On the catalyst a chain grows by one carbon atom at a time until it leaves as a paraffin or an olefin; the *chain growth
# probability* is the chance that it grows instead of leaving. The *site balance* counts the free and occupied places on the
# catalyst (Eq. 16 below) and sets the level of the rates.
#
# The products of a Fischer-Tropsch reactor run from methane to wax. A lumped rate (one number for the CO
# consumption, as in `C2.7`) is enough for a conversion, but not for the products. Todic, Bhatelia, Froment, Ma,
# Jacobs, Davis and Bukur (2013) derived ten rate models from forms of the *carbide mechanism*, in which CO is first
# hydrogenated to a CH₂ group that is then built into the chain, and chose one of them, FTS-I. Its special feature,
# taken over from Botes (their ref. 25), is that a 1-olefin desorbs more slowly the longer it is, so the growth
# probability rises with the carbon number.
#
# The rates were fitted to C1 to C15 on purpose. The paper reports (p. 671) that products accumulate in such reactors, that
# this is dominant above C17 (Shi and Davis; Masuku et al., cited there), and "Therefore our kinetic analysis focused only on hydrocarbons in
# C1−C15 range." The question of this page is what that range means for somebody who puts the model into a reactor
# balance, which needs the CO and H₂ consumption and the heat release. The paper names this use: with mass and energy
# balances the model can "be used as the basis for advanced design, scale-up, and optimization of all FTS reactor
# types" (p. 677).

# %% [markdown]
# ## The published model
#
# Equation numbers are those of the paper; $n$ is the carbon number.
#
# - **Growth probability** (Eqs. 13 to 15), the ratio of the coverage by chains of length $n$ to that of length $n-1$:
#   $$\alpha_n=\frac{k_1P_{CO}}{k_1P_{CO}+k_5P_{H_2}+k_{6,0}e^{cn}}\ (n\ge3),\quad
#   \alpha_1=\frac{k_1P_{CO}}{k_1P_{CO}+k_{5M}P_{H_2}},\quad
#   \alpha_2=\frac{k_1P_{CO}}{k_1P_{CO}+k_5P_{H_2}+k_{6E}e^{2c}},\qquad c=-\Delta E/RT .$$
#   The three terms are growth, hydrogenation to paraffin and desorption to 1-olefin.
# - **Site balance** (Eq. 16): the fraction $[S]$ of vacant sites, with $\sqrt{K_7P_{H_2}}[S]$ covered by hydrogen:
#   $$[S]=1\Big/\Big\{1+\sqrt{K_7P_{H_2}}+\sqrt{K_7P_{H_2}}\Big(1+\frac1{K_4}+\frac1{K_3K_4P_{H_2}}
#   +\frac{P_{H_2O}}{K_2K_3K_4P_{H_2}^2}\Big)\sum_{i=1}^{n}x_i\Big\},\qquad x_i=\alpha_1\alpha_2\cdots\alpha_i .$$
#   The upper limit of the sum is printed as $n$ and given no value, in the paper or in its Supporting Information. The
#   nearest statement is "Species used in our modeling are C1−C15 n-paraffins and C2−C15
#   1-olefins" (p. 673).
# - **Rates** (Eqs. 17 to 20): paraffin $k_5P_{H_2}\sqrt{K_7P_{H_2}}\,[S]\,x_n$, 1-olefin
#   $k_{6,0}e^{cn}\sqrt{K_7P_{H_2}}\,[S]\,x_n$, with $k_{5M}$ for methane and $k_{6E}$ for ethylene.
# - **Consumption** (Eqs. 31 and 32), as printed:
#   $$R_{CO}=\sum_{n=1}^{15}n\,(R_{C_nH_{2n+2}}+R_{C_nH_{2n}}),\qquad
#   R_{H_2}=\sum_{n=1}^{15}\big[(2n+1)R_{C_nH_{2n+2}}+2nR_{C_nH_{2n}}\big].$$
#
# **Over all chains** the CO sum has a short form, worked out here from the chain balance. Every start and every
# growth step adsorbs one CO, so
# $$R_{CO}^{all}=k_1P_{CO}\sqrt{K_7P_{H_2}}\,[S]\Big(1+\sum_{n\ge1}x_n\Big),\qquad
# R_{H_2}^{all}=2R_{CO}^{all}+\sum_{n\ge1} R_{C_nH_{2n+2}} .$$
# In the ratio of two carbon sums $\sqrt{K_7P_{H_2}}[S]$ cancels. **The share of the carbon above C15 therefore depends
# on neither the site balance nor the water pressure**, only on the growth and loss constants, $T$, $P_{CO}$ and $P_{H_2}$.
#
# Eq. 10 of the paper has a factor $P_{H_2}$ in the olefin rate that Eqs. 13, 15, 18 and 20 and Eq. S.2 of the Supporting
# Information do not have. The page uses it without; R4 shows what it would do.
#
# **What the paper says about its own sums** (p. 676). The calculated CO and H₂ consumption is compared with the measured one in
# Fig. 5b. The larger errors there are put down to three things: the two rates "were not used in the
# objective function", "they were more affected by catalyst deactivation than the hydrocarbon species", and "eqs 31
# and 32 do not include formation rates of minor products (e.g., oxygenates) and heavy hydrocarbon products
# (>C15). However, in spite of this, the estimates are still within a reasonable error range." The Conclusions
# (p. 677) repeat "a reasonable prediction of the reactant consumption rates". The share of the carbon above C15 is
# given neither in the paper nor in the Supporting Information (both searched in full, for C15, C5+, heavy, wax and the like).

# %% [markdown]
# ## Parameters and assumptions
#
# All constants are printed in Table S4 and all 24 conditions in Table S1 of the Supporting Information.
#
# **Conditions of all numbers:** the paper's cobalt-rhenium catalyst in a stirred slurry reactor, 478 to 503 K, 1.5 and 2.5 MPa, a feed
# with 1.4 or 2.1 mol H₂ per mol CO (the *feed ratio*) and, chosen by this page, one mol of water in the gas per mol of CO converted.
#
# **Chosen by this page, because the paper prints no value:**
#
# - *Upper limit of the site balance.* It sets the level of every rate. The page shows two readings side by side: all chains, and 15. No absolute rate below stands without its site limit.
# - *Water.* $P_{H_2O}=P_{CO}X/(1-X)$: one water per CO converted, all in the gas. The table of readings repeats the sums without water.
# - *Litre.* A normal litre is 1/22.414 mol, and the space velocity contains no nitrogen. The experimental axis of Fig. 5b
#   agrees with this (Validation).
# - *Equations above C15.* They are used unchanged. This is the extrapolation that the message is about.
# - *Lowered growth constant.* 0.786 on $k_1$ is the factor that gives the slope of the drawn curve at 478 K (R4).
# - *Stirred tank.* 2.13 mol H₂ used and 0.17 mol hydrocarbon gas formed per mol CO, rounded from a fit to the 48 printed pressures of Table S1,
#   the same for both sums.
# - *Heat release.* From ideal-gas formation enthalpies at 298 K; from C7 on a constant increment per CH₂. Condensation of the
#   heavy products is left out.
#
# The thresholds of the verdicts in the claims table were set when planning values of these numbers were already
# known. They guard the results; they are no blind tests.

# %%
LOADED = {k: load_data(f"{f}.csv", page=PAGE) for k, f in dict(
    s4="todic2013-si-table-s4", s1="todic2013-si-table-s1", fig6="todic2013-fig6", fig7="todic2013-fig7",
    fig5a="todic2013-fig5a", first="todic2013-fig5b-co", second="todic2013-fig5b-second-reading",
    heats="nist-formation-enthalpies").items()}
DATA = dict(table=M.parameters(LOADED["s4"]), cond=M.conditions(LOADED["s1"]), fig6=LOADED["fig6"], fig5a=LOADED["fig5a"],
            fig5b=dict(first=LOADED["first"], second=LOADED["second"]), heats=LOADED["heats"])
for r in LOADED["s4"].itertuples():
    print(f"{r.parameter:>4}  A = " + (f"{r.value:9.3g} {r.unit:<16}" if r.parameter != "dE" else " " * 26) + f"  {r.energy} = {r.energy_kJ_mol:g} kJ/mol")

# %% [markdown]
# ## The data
#
# - **Tables S1 and S4** of the Supporting Information, transcribed. They alone carry the message.
# - **Figs. 5a, 5b, 6 and 7** of the paper, DIGITISED, as cross-checks. Fig. 5b was read twice by different methods; the reader of the
#   second pass had seen three values of the first. Which marker belongs to which condition is not printed; the page
#   pairs them by the measured CO consumption.
# - **Formation enthalpies** from the NIST WebBook, for the heat release only.
# - **Check values**, computed for this page by a separate script.
#
# Not used: Fig. 3 (product distributions at repeated conditions, also only to C15) and the
# separate paraffin and olefin rates of Fig. 6a, d and g; the sum and the ratio of the two are used. The caption of Fig. 5 says "C5+" where the legend and p. 676 say C5 to C15; at
# 503 K one marker agrees with the C5 to C15 sum of Fig. 6 (printed below). The C2 to C4 sum of the same condition has no marker
# in Fig. 5a, so how that group was summed is open.

# %%
for f in ("todic2013-si-table-s1.csv", "todic2013-si-table-s4.csv", "todic2013-fig6.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
CHECK = assert_check_values(M.check_rows(DATA), page=PAGE)
COND = DATA["cond"]
_rep = [("493_173", "493_293"), ("478_158", "478_253"), ("503_148", "503_249")]
_x = dict(zip(COND["id"], COND["X_percent"]))
_c5 = LOADED["fig5a"].query("group == 'C5-15'")
_f6 = M.figure6(DATA, "503K")
_pt = np.array([_f6["drawn"][4:].sum(), _f6["measured"][4:].sum()])
_m = _c5[["calculated_mol_gcat_h", "experimental_mol_gcat_h"]].to_numpy(float)
_m = _m[np.argmin(((_m / _pt - 1) ** 2).sum(axis=1))]
print(f"503 K, C5 to C15 rate, calculated / measured: Fig. 6 summed {_pt[0]:.5f} / {_pt[1]:.5f}, marker of Fig. 5a {_m[0]:.5f} / {_m[1]:.5f} mol/(g h)")
_g = LOADED["fig5a"].query("group == 'C2-4'")[["calculated_mol_gcat_h", "experimental_mol_gcat_h"]].to_numpy(float)
_p24 = np.array([_f6["drawn"][1:4].sum(), _f6["measured"][1:4].sum()])
_m24 = _g[np.argmin(((_g / _p24 - 1) ** 2).sum(axis=1))]
print(f"503 K, C2 to C4 rate, calculated / measured: Fig. 6 summed {_p24[0]:.5f} / {_p24[1]:.5f}, nearest marker of Fig. 5a {_m24[0]:.5f} / {_m24[1]:.5f} mol/(g h)")
print("repeated conditions of Table S1, conversion early / late:",
      ", ".join(f"{_x[a]:.1f}/{_x[b]:.1f} = {_x[a] / _x[b]:.2f}" for a, b in _rep))

# %% [markdown]
# At a repeated condition the conversion falls by the last ratios above, which the paper ascribes to deactivation
# (p. 671). A difference of that size between model and measurement means little.

# %% [markdown]
# ## PyMRM implementation
#
# The rate model needs no pymrm: it is a running product, a sum and a division. `model.Kinetics` computes
# $\alpha_n$ and $x_n$ up to $n = 200$; beyond that the olefin term is gone, $\alpha_n$ is constant and the tail is a
# geometric series in closed form. Growth probabilities reach 0.98, so a plain sum would need thousands of terms.
#
# pymrm shows what the model is: **steady growth along the carbon number**. With $T_n$ the growth flux out of chain
# $n$ (relative to the chain starts),
# $$\frac{dT}{dn}+\Big(\frac1{\alpha_n}-1\Big)T=0,\qquad T_0=1,$$
# on cells of one carbon number. First-order upwind on this grid *is* the chain balance, so there is no grid error
# and no convergence study. The inlet face has the value 1 (`{"a": 0, "b": 1, "d": 1}`) and the far end is
# `{"outflow": True}`. The operators are constant, the Jacobian is exact.
#
# The stirred tank is one equation in the conversion: consumption at the outlet pressures equals CO fed times
# conversion. `pymrm.checks.find_roots` scans the whole range up to complete use of a reactant and the page stops unless there is exactly
# one root.

# %%
C0 = M.Config()
RES = {}
for name in M.STUDIES:
    _s = time.time()
    RES[name] = M.STUDIES[name](DATA, C0)
    TIMES[name] = time.time() - _s


def derive(res):
    """All scalar results of a set of studies in one dictionary."""
    return {k: v for r in res.values() for k, v in r.items() if np.ndim(v) == 0 and not isinstance(v, (str, dict))}


D0 = derive(RES)
S, A, K, F = RES["share"], RES["absolute"], RES["tank"], RES["figures"]
RICH = COND["h"] < 2          # feed ratio 1.4

# %% [markdown]
# ## Results
#
# ### R1. The carbon above C15

# %%
ORDER = sorted(range(24), key=lambda i: (COND["h"][i] < 2, COND["T"][i], S["share"][i]))
LABELS = [f"{COND['T'][i]:.0f} K, {COND['tos'][i]:.0f} h" for i in ORDER]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
limits = np.arange(1, 151)
for i in range(24):
    ax[0].plot(limits, [100 * S["chain"].share_above(int(N))[i] for N in limits], lw=1,
               color=SHORT_C if RICH[i] else ALL_C, label={0: "feed H2/CO 2.1", 3: "feed H2/CO 1.4"}.get(i))
ax[0].axvline(15, color="k", ls="--", lw=1)
ax[0].text(17, 3, "C15, limit of Eqs. 31 and 32", fontsize=8)
ax[0].set(xlabel="carbon number N", ylabel="carbon above C_N, % of the model's products", ylim=(0, 100),
          title="Constants of Table S4, 24 conditions")
ax[0].legend(fontsize=8)
ax[1].plot(range(24), 100 * S["share"][ORDER], "o", color=ALL_C, label="constants as printed")
ax[1].plot(range(24), 100 * S["share_low"][ORDER], "s", mfc="none", color=SHORT_C, label=f"k1 x {C0.k1_low}")
ax[1].axhline(50, color="k", lw=0.8, ls=":")
ax[1].set_xticks(range(24), LABELS, rotation=90, fontsize=7)
ax[1].set(ylabel="carbon above C15, %", ylim=(0, 100), title="left: feed 2.1, right: feed 1.4")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_rf = RES["refit"]["refit"]
_low = S["share_low"]
_sets = [("Table S4, as printed", S["share"]), (f"Table S4 with k1 x {C0.k1_low} (slope of the drawn curves)", _low),
         ("refit to the measured points of Fig. 6, site limit 15", _rf[15]["share"]),
         ("refit to the measured points of Fig. 6, site limit all", _rf[ALL]["share"])]
print("share of the product carbon above C15            24 conditions    feed 2.1 (15)    feed 1.4 (9)")
for lab, s in _sets:
    print(f"{lab:<56}{s.min():.3f} to {s.max():.3f}  {s[~RICH].min():.2f} to {s[~RICH].max():.2f}  {s[RICH].min():.2f} to {s[RICH].max():.2f}")
print(f"every printed digit of the constants and pressures moved by half a unit: {D0['share_corner_min']:.3f} to {D0['share_corner_max']:.3f}")
say("With the printed constants the share is <<a:.3f>> to <<b:.3f>>: up to <<c:.2f>> at the feed ratio 2.1, at least <<d:.2f>> at 1.4. "
    "Rounding cannot bring it down to a half (lowest <<e:.3f>>). **The constants can.** The share depends on them: its lowest value falls from <<ml:.0f>> to <<fl:.0f>> % "
    "when $k_1$ is lowered to follow the slope of the paper's own curves, and to <<rl:.0f>> % when the constants are refitted to the measured rates of Fig. 6. With the lowered $k_1$ "
    "the range is <<f:.3f>> to <<g:.3f>>, above a half at <<h:d>> of 24. A refit of the six constants behind the growth "
    "probability to the measured points of Fig. 6 (45 total rates, and the olefin/paraffin ratios of C2 to C11; three conditions, all at feed 2.1) describes "
    "those rates with a mean deviation of <<q0:.2f>> (site limit 15) and <<q:.2f>> (all), against <<w:.2f>> for the printed constants with the site limit 15, "
    "and gives <<r:.2f>> to <<t:.2f>>. So the measured C1 to C15 rates of these three conditions do not fix the share. "
    "Whether the rates of all 24 conditions, to which Table S4 was fitted, would fix it was not tested: the paper does not print them all. "
    "Its t test finds all constants significant (lowest t 12.3, footnote of Table S4).",
    a=D0["share_min"], b=D0["share_max"], c=D0["share_feed21_max"], d=D0["share_feed14_min"], e=down(D0["share_corner_min"], 3),
    f=D0["share_low_min"], g=D0["share_low_max"], h=D0["share_low_over_half"], q0=_rf[15]["dev"], q=_rf[ALL]["dev"], w=D0["dev_s4"],
    r=D0["refit_share_min"], t=D0["refit_share_max"], ml=100 * D0["share_min"], fl=100 * D0["share_low_min"], rl=100 * D0["refit_share_min"])

# %%
ALPHA_PAPER = 0.95    # largest growth probability for C3 to C15 given on p. 676
say("That much of the carbon lies above C15 is no surprise by itself. At a constant growth probability $\\alpha$ the "
    "Anderson-Schulz-Flory distribution, which the paper names as the usual description of the product distribution (p. 669), has the fraction "
    "$\\alpha^N[1+N(1-\\alpha)]$ of the carbon above C$_N$: <<asf:.2f>> for $N=15$ and $\\alpha=<<al:.2f>>$, the largest growth probability that the "
    "paper gives for C3 to C15 (p. 676). New here are the number for the printed constants, what it does to Eqs. 31 and 32, and the test "
    "against the measured carbon.", asf=ALPHA_PAPER ** 15 * (1 + 15 * (1 - ALPHA_PAPER)), al=ALPHA_PAPER)

# %% [markdown]
# ### R2. Both sums against the CO converted in the experiments
#
# The converted CO is space velocity times conversion over the CO part of the feed, from Table S1.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, site in zip(ax, (ALL, 15)):
    r = A["readings"][site, "wet"]
    a.axhspan(1 / 1.3, 1 / 0.7, color="0.9", label="the paper's +-30 % lines")
    a.axhline(1, color="k", lw=0.8)
    a.semilogy(range(24), r["short"][ORDER], "o", color=SHORT_C, label="sum to C15 (Eq. 31)")
    a.semilogy(range(24), r["full"][ORDER], "s", color=ALL_C, label="sum over all chains")
    a.set_xticks(range(24), LABELS, rotation=90, fontsize=7)
    a.set_title(f"site balance: {'all chains' if site == ALL else 'n = 15'}")
ax[0].set_ylabel("calculated / converted CO")
ax[0].legend(fontsize=8, loc="upper left")
fig.tight_layout()
plt.show()

# %%
print("CO consumption over converted CO, 24 conditions, Table S4; 'in' = points inside the paper's +-30 % lines")
print("site limit  water   sum to C15        in   all chains        in   all chains, feed 2.1   feed 1.4         H cov.  CO cov.")
for (site, wet), r in A["readings"].items():
    s, f = r["short"], r["full"]
    print(f"{site!s:>10}  {wet:<5}  {s.min():.2f} to {s.max():.2f}  {r['inside_short']:4d}   {f.min():.2f} to {f.max():5.2f}  {r['inside_full']:4d}"
          f"   {f[~RICH].min():.2f} to {f[~RICH].max():.2f}           {f[RICH].min():.2f} to {f[RICH].max():5.2f}"
          f"   {r['h_cov'].mean():.3f}   {r['co_cov'].min():.2f} to {r['co_cov'].max():.2f}")
_all, _15 = A["readings"][ALL, "wet"], A["readings"][15, "wet"]
_near = {s: np.abs(np.log(r["short"])) < np.abs(np.log(r["full"])) for s, r in ((ALL, _all), (15, _15))}
say("- **The printed sum** is below the converted CO at all 24 conditions and in all four readings; at most <<n:d>> of 24 points "
    "falls inside the paper's own ±30 % lines.\n"
    "- **The sum over all chains** is <<a:.2f>> to <<b:.2f>> times the converted CO when the site balance runs over all chains and "
    "<<c:.2f>> to <<d:.2f>> when it stops at 15. At the feed ratio 1.4 it is above the converted CO at 9 of 9 conditions with either limit "
    "(at least <<e:.2f>> and <<f:.1f>> times): the model then makes more product carbon than CO was converted, so the calculated tail is no estimate of a product.\n"
    "- **The water does not enter the share above C15.** Without water in the gas the sum over all chains is <<dw1:.2f>> to <<dw2:.1f>> times the converted CO with the site "
    "balance over all chains and <<dw3:.1f>> to <<dw4:.0f>> times with the limit 15.\n"
    "- **Which sum is nearer to the measurement depends on the site limit.** With all chains in the site balance it is the full sum at "
    "<<g:d>> of 24. With 15 it is the short sum at <<h:d>> of 9 conditions of feed 1.4 and at <<i:d>> of 15 of feed 2.1.\n"
    "- The paper gives a calculated hydrogen coverage of \"around 4%\" and 10 to 45 % for the species that contain CO (p. 676). The columns above do not "
    "single out a site limit: 15 is nearer for hydrogen, and the CO coverage is about the same for both. The species list quoted under Eq. 16, the hydrogen coverage and the "
    "measured rates of R4 are nearer to 15 than to all chains; none of them settles it.",
    n=D0["inside_short_max"], a=D0["full_min_all"], b=D0["full_max_all"], c=D0["full_min_15"], d=D0["full_max_15"],
    e=D0["full14_min_all"], f=D0["full14_min_15"], dw1=D0["dry_full_min_all"], dw2=D0["dry_full_max_all"],
    dw3=D0["dry_full_min_15"], dw4=D0["dry_full_max_15"], g=int((~_near[ALL]).sum()), h=int(_near[15][RICH].sum()), i=int(_near[15][~RICH].sum()))

# %% [markdown]
# ### R3. What it does in a stirred tank
#
# The tank has the temperature, pressure, feed and space velocity of each condition; only the CO sum changes.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, site in zip(ax, (ALL, 15)):
    r = K["cases"][site, 1.0, 1.0]
    a.plot(range(24), COND["X"][ORDER], "k_", ms=10, label="measured (Table S1)")
    a.plot(range(24), r["short"][ORDER], "o", color=SHORT_C, label="sum to C15")
    a.plot(range(24), r["full"][ORDER], "s", color=ALL_C, label="all chains")
    a.set_xticks(range(24), LABELS, rotation=90, fontsize=7)
    a.set_title(f"site balance: {'all chains' if site == ALL else 'n = 15'}")
ax[0].set(ylabel="CO conversion of the tank", ylim=(0, 0.75))
ax[0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_tu = M.tank_unsolved(DATA, C0)
_ids14 = {i for i, h in zip(COND["id"], COND["h"]) if h < 2}
assert set(_tu[1.0]["none"]) == _ids14 and set(_tu[C0.k1_low]["none"]) <= _ids14    # the conditions without a solution are those of feed 1.4
print("site limit  k1 x     X, sum to C15     X, all chains     ratio of X       ratio of heat    heat per CO, short over all")
for (site, fac, _), r in K["cases"].items():
    print(f"{site!s:>10}  {fac:5.3f}   {r['short'].min():.3f} to {r['short'].max():.3f}   {r['full'].min():.3f} to {r['full'].max():.3f}   "
          f"{r['ratio'].min():.3f} to {r['ratio'].max():.3f}   {r['heat'].min():.3f} to {r['heat'].max():.3f}   {1 + r['excess'].min():.3f} to {1 + r['excess'].max():.3f}")
say("A reactor balance with the printed sum gives a lower conversion and a lower heat release than the model's own chain "
    "balance. Over both site limits and both values of $k_1$ the ratio is <<a:.2f>> to <<b:.2f>> for the conversion and at most <<c:.2f>> for the heat "
    "release. Without water in the gas, and with all chains in the site balance, it is at most <<w:.2f>> for the conversion. (Without water and with the limit 15 the full sum "
    "uses up the hydrogen at all <<n1:d>> conditions of feed ratio 1.4 (<<n2:d>> with the lowered $k_1$), which then have no tank solution; at the others the ratio is at most <<rr:.2f>>.) The heat falls a little less than the conversion, because the short sum contains relatively more methane and light paraffin and "
    "so releases <<d:.1f>> to <<e:.1f>> % more heat per mol of CO. "
    "Over all these tank cases, with the gas without water and all chains in the site balance included, the model's heat per mol of CO is <<q1:.1f>> to <<q2:.1f>> kJ "
    "(ideal gas at 298 K, no condensation, NIST enthalpies).",
    a=D0["tank_ratio_min"], b=D0["tank_ratio_max"], c=up(D0["tank_heat_max"], 2), d=down(100 * D0["heat_excess_min"], 1),
    e=up(100 * D0["heat_excess_max"], 1), w=up(M.study_tank(DATA, C0, sites=(ALL,), waters=(0.0,))["tank_ratio_max"], 2),
    n1=len(_tu[1.0]["none"]), n2=len(_tu[C0.k1_low]["none"]), rr=up(max(v["ratio"].max() for v in _tu.values()), 2),
    q1=D0["heat_co_min"], q2=D0["heat_co_max"])

# %% [markdown]
# ### R4. The paper's own figures (DIGITISED)
#
# Fig. 6 shows measured and calculated product rates at three conditions, all with feed ratio 2.1.

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
n15 = np.arange(1, 16)
for a, (case, v) in zip(ax, F["cases"].items()):
    a.semilogy(n15, v["measured"], "o", color=DATA_C, ms=4, label="measured (Fig. 6)")
    a.semilogy(n15, v["drawn"], "-", color="0.55", label="calculated, as drawn")
    a.semilogy(n15, v["model"][15].product[0], "--", color=SHORT_C, label="Table S4, site limit 15")
    a.semilogy(n15, v["model"][ALL].product[0], "-.", color=ALL_C, label="Table S4, site limit all")
    a.set(xlabel="carbon number", title=f"{case}, {COND['P'][v['row']]:.1f} MPa")
ax[0].set_ylabel("product rate, mol/(g h)")
ax[0].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
AXIS_MAX = 0.0006     # mol/(g h), the bound of claim axis_gap
print("                                          " + "".join(f"{c:>9}" for c in F["cases"]) + "     mean")
_rows = [("mean deviation from the measured rates: drawn curves", lambda v: v["dev_drawn"]),
         ("   Table S4, site limit 15", lambda v: v["dev"][15]), ("   Table S4, site limit 17", lambda v: v["dev"][17]),
         ("   Table S4, site limit all", lambda v: v["dev"][ALL]),
         ("C1-C15 carbon over measured: Table S4, limit 15", lambda v: v["carbon"][15]),
         ("   Table S4, site limit all", lambda v: v["carbon"][ALL]),
         ("mean deviation of the carbon distribution: drawn", lambda v: v["dist"]["drawn"]),
         ("   Table S4 (any site limit)", lambda v: v["dist"]["printed"]),
         ("factor on k1 that gives the drawn slope", lambda v: v["factor"]),
         ("measured C1-C15 carbon over converted CO", lambda v: v["measured_share"]),
         ("share above C15 if the C10-C15 slope continues", lambda v: v["tail_share"])]
for lab, f in _rows:
    q = [f(v) for v in F["cases"].values()]
    print(f"{lab:<54}" + "".join(f"{x:7.3f}" for x in q) + f"   {np.mean(q):.3f}")
_f7 = M.slope_factor(DATA, C0, LOADED["fig7"]["rate_calc_mol_gcat_h"].to_numpy(float), COND["id"].index("478_253"))[0]
_w = RES["site"]["worst"]
print(f"\nlargest factor between drawn and Table S4 rates (45 rates): site limit 15 {_w[15]:.2f}, 17 {_w[17]:.2f}, all {_w[ALL]:.2f}; "
      f"best limit of 3 to 200 and all: {RES['site']['best_limit']} with {D0['best_worst_factor']:.3f}")
print(f"factor on k1 from Fig. 7a, the same 478 K condition on a larger scale: {_f7:.3f}")

# %%
say("**Table S4 against Figs. 6 and 7.** The olefin/paraffin ratios for C3 to C10 agree within <<o:.0f>> %. With the factor $P_{H_2}$ of Eq. 10 they would not (break table). "
    "The drawn curves fall faster with carbon number than Table S4 gives: the slope needs $k_1P_{CO}$ times <<k0:.2f>> to <<k1:.2f>>. "
    "At 478 K the table gives a growth probability of <<a3:.3f>> at C3 and <<a15:.3f>> at C15 (at least <<ac:.4f>> with every printed digit of the constants and pressures moved by "
    "half a unit), where Fig. 7a is labelled \"0.8 - 0.93\". "
    "Over the three conditions of Fig. 6 the table gives <<ga:.3f>> to <<gb:.3f>> from C3 to C15, and <<gc:.3f>> to <<gd:.3f>> with $k_1$ times <<kl:.3f>>; "
    "the text says \"from 0.8 to 0.95\" (p. 676), lower at both ends than the table gives. Which constants belong to that range is not stated, so nothing more follows from it. "
    "The level depends on the site limit that is not printed. With 15 the table describes the *measured* rates as well as the drawn curves do "
    "(mean deviation <<d15:.2f>> and <<dd:.2f>>; better at 478 and 503 K, worse at 493 K); with all chains it does not (<<da:.2f>>). "
    "No site limit from 3 upward brings the table closer to the *drawn* curves than a largest factor of <<bw:.2f>>. "
    "Which parameter values the curves were drawn with is not stated.",
    o=up(100 * D0["opr_dev"], 0), k0=min(v["factor"] for v in F["cases"].values()), k1=max(v["factor"] for v in F["cases"].values()),
    a3=D0["alpha3"], a15=D0["alpha15"], ac=down(D0["alpha15_corner_min"], 4), d15=D0["dev_s4"], dd=D0["dev_drawn"],
    da=np.mean([v["dev"][ALL] for v in F["cases"].values()]), bw=down(D0["best_worst_factor"], 2),
    ga=D0["alpha_fig6_min"], gb=D0["alpha_fig6_max"], gc=D0["alpha_fig6_low_min"], gd=D0["alpha_fig6_low_max"], kl=C0.k1_low)
say("**What the measurements say about the missing carbon.** The measured C1 to C15 carbon is <<a:.2f>> to <<b:.2f>> of the converted CO at the three conditions. "
    "More than half of it is somewhere else: in heavier hydrocarbons, oxygenates, CO₂, products still in the reactor, the closure of the balances "
    "(\"typically better than 100 ± 5%\", p. 671), or something not named here. It is no measurement of the tail, but it is a ceiling: if all the rest were "
    "hydrocarbons above C15, their share of the converted CO would be <<c0:.2f>>, <<c1:.2f>> and <<c2:.2f>> at 478, 493 and 503 K (<<d0:.2f>>, <<d1:.2f>> and <<d2:.2f>> if the "
    "converted CO is too low by <<cl:.0f>> % of the CO fed), against <<m0:.2f>>, <<m1:.2f>> and <<m2:.2f>> in the model. With the printed constants the calculated tail is "
    "therefore too large at 493 and 503 K, by at least <<x1:.2f>> (<<x2:.2f>> with that closure); at 478 K the excess is <<z1:.2f>>, and <<z2:.3f>> with it: within the closure. "
    "The assumption is that the converted CO that is not in C1 to C15 is all hydrocarbon above C15. The paper says that reactor wax samples were analysed (p. 670); no "
    "amount of wax or of products above C15 is printed in the paper or in its Supporting Information (text layers searched for wax, heavy, C16, C20 and >C15). "
    "If the measured slope from C10 to C15 simply went on, only <<c:.2f>> to <<d:.2f>> of the hydrocarbon carbon would lie above C15, much less than "
    "the model's share at these conditions (<<e:.2f>> to <<f:.2f>>).",
    a=D0["measured_share_min"], b=D0["measured_share_max"], c=D0["tail_data_min"], d=D0["tail_data_max"],
    e=min(S["share"][v["row"]] for v in F["cases"].values()), f=max(S["share"][v["row"]] for v in F["cases"].values()),
    c0=F["ceiling"][0], c1=F["ceiling"][1], c2=F["ceiling"][2], d0=F["ceiling_closure"][0], d1=F["ceiling_closure"][1], d2=F["ceiling_closure"][2],
    cl=100 * C0.closure, m0=F["model_share_fig6"][0], m1=F["model_share_fig6"][1], m2=F["model_share_fig6"][2],
    x1=down(D0["ceiling_excess_min"], 2), x2=down(D0["ceiling_excess_closure_min"], 2),
    z1=F["model_share_fig6"][0] - F["ceiling"][0], z2=F["model_share_fig6"][0] - F["ceiling_closure"][0])

# %% [markdown]
# **Fig. 5b.** The figure plots measured against calculated consumption. The page pairs its 24 CO markers with the
# conditions by the measured value and compares the calculated value with both sums; the paper calculates it with Eq. 31 (p. 676). The first table uses only the paper's figures; Table S1 enters it only in the pairing.

# %%
print("calculated CO of Fig. 5b over the C1-C15 carbon of the drawn curves of Fig. 6 (nearest marker first)")
for case, v in F["cases"].items():
    print(f"  {case}: second reading " + ", ".join(f"{x:.2f}" for x in v["ratio"]["second"]) + "   first reading "
          + ", ".join(f"{x:.2f}" for x in v["ratio"]["first"]))
print("\ncalculated CO of Fig. 5b over the sums from Table S4, 24 conditions")
print("site limit  water   sum to C15          all chains         rms ln, C15 / all")
for (site, w), (sh, fu) in RES["fig5b"]["fig5b"].items():
    print(f"{site!s:>10}  {'wet' if w else 'dry':<5}  {sh.min():.2f} to {sh.max():5.2f}      {fu.min():.2f} to {fu.max():.2f}       "
          f"{np.sqrt((np.log(sh) ** 2).mean()):.2f} / {np.sqrt((np.log(fu) ** 2).mean()):.2f}")
fig, ax = plt.subplots(figsize=(5.6, 4.6))
_p = M.fig5b(DATA, "second")
ax.plot([0, 0.13], [0, 0.13], "k-", lw=0.8)
for s_ in (0.7, 1.3):
    ax.plot([0, 0.13], [0, 0.13 * s_], "k:", lw=0.8)
ax.plot(_p[:, 0], _p[:, 1], "o", color=DATA_C, ms=5, label="as drawn in Fig. 5b (digitised)")
_r = M.at_conditions(DATA, C0, ALL)
ax.plot(_r.co(15), A["converted"], "o", mfc="none", color=SHORT_C, label="Eq. 31 to C15, Table S4, site limit all")
ax.plot(M.at_conditions(DATA, C0, 15).co(15), A["converted"], "x", color=SHORT_C, label="Eq. 31 to C15, Table S4, site limit 15")
ax.set(xlabel="calculated CO consumption, mol/(g h)", ylabel="measured, mol/(g h)", xlim=(0, 0.13), ylim=(0, 0.1))
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
plt.show()

# %%
say("At 478 and 503 K one marker fits the condition; at 493 K three do, within the rounding of Table S1 and one pixel, so three ratios are "
    "printed. The smallest of all is <<a:.2f>>. With the nearest pairing the drawn values are at least <<b:.2f>> times the sum to C15 from Table S4 in each of the four readings, "
    "and at least <<b2:.2f>> times in every pairing that the reading error allows (every one-to-one pairing of the 24 markers with the 24 conditions inside the same window, "
    "each pair forced and the rest paired). The rule > 1.3 that was set before the run holds for the nearest pairing only. "
    "So the calculated consumption in Fig. 5b is larger than Eq. 31 gives, with the drawn curves at the three conditions of Fig. 6 and with Table S4 at all 24. "
    "The paper says that it was calculated with Eqs. 31 and 32 (p. 676). The page does not reproduce the drawn values that way, and the cause is not established: "
    "with which constants and which site limit the figures were made is not stated. "
    "In fairness to the statement on p. 676: of the values *as plotted*, <<c:d>> of 24 for CO and <<d:d>> of 24 for H₂ lie inside the paper's ±30 % lines.",
    a=D0["fig5b_ratio_min"], b=down(D0["fig5b_short_min"], 2), b2=down(D0["fig5b_any_min"], 2), c=D0["fig5b_inside_CO"], d=D0["fig5b_inside_H2"])

# %% [markdown]
# ### R5. The advice, tried
#
# Two conditions at the ends of the range (smallest and largest share), then a rate fitted to the measured consumption.

# %%
KIN = M.kinetics(DATA, C0)
print("condition        site   to C15   +tail formula   all chains   k1 PCO [H-S](1 + sum)   converted CO   (mmol/(g h))")
for cid in ("478_209", "503_366"):
    i = COND["id"].index(cid)
    pw = COND["pco"][i] * COND["X"][i] / (1 - COND["X"][i])
    for site in (ALL, 15):
        r = KIN.rates(COND["T"][i], COND["pco"][i], COND["ph2"][i], pw, site_limit=site)
        h = r.hydrogen_coverage[0]
        tail = h * M.tail_carbon(r.chain, 15)[0]
        print(f"{cid:<15}{site!s:>6}{1e3 * r.co(15)[0]:9.3f}{1e3 * (r.co(15)[0] + tail):13.3f}{1e3 * r.co(ALL)[0]:15.3f}"
              f"{1e3 * h * r.chain.events()[0]:18.3f}{1e3 * A['converted'][i]:22.3f}")
_two = {s: [A["readings"][s, "wet"]["full"][COND["id"].index(c)] for c in ("478_209", "503_366")] for s in (ALL, 15)}
_ch = KIN.chain(COND["T"], COND["pco"], COND["ph2"])
_tails = {N: M.tail_carbon(_ch, N) / (_ch.carbon(ALL) - _ch.carbon(N)) for N in (5, 10, 15, 30)}
print("tail formula over the exact tail: " + "; ".join(f"N = {N}: {q.min():.4f} to {q.max():.4f}" for N, q in _tails.items()))
L = RES["law"]
print(f"\npower law ln R_CO = a - E/RT + m ln P_CO + k ln P_H2 fitted to the converted CO: E = {-L['law_coef'][1] * M.R_GAS * 1e3:.0f} kJ/mol, "
      f"m = {L['law_coef'][2]:.2f}, k = {L['law_coef'][3]:.2f}")
print(f"predicted over measured, each condition left out in turn: {L['law_min']:.2f} to {L['law_max']:.2f}")
for g, v in L["law_groups"].items():
    print(f"   all conditions at {g} left out: {v.min():.2f} to {v.max():.2f}")
say("The formulas for all chains hold at both ends. The level does not: the full sum is <<e:.2f>> and <<f:.2f>> times the converted CO at 478 K, 209 h (site limit all and 15) and <<g:.1f>> and <<h:.1f>> times at 503 K, 366 h. A four-constant power law fitted to the measured consumption (CHOSEN as the simplest test, not a kinetic model) gives each "
    "condition it has not seen to <<a:.2f>> to <<b:.2f>>. It does so only inside the range it was fitted in: with one feed ratio or one temperature "
    "left out the prediction goes as low as <<c:.2f>> and as high as <<d:.2f>> times the measurement.",
    e=_two[ALL][0], f=_two[15][0], g=_two[ALL][1], h=_two[15][1],
    a=L["law_min"], b=L["law_max"], c=L["law_group_min"], d=L["law_group_max"])

# %%
SUB = RES["substitute"]
_k14 = L["law_groups"]["H2/CO 1.4"]
_n493, _n21 = int((COND["T"] == 493.0).sum()), int((~RICH).sum())
assert SUB["ys_spread"] < 1e-4 and SUB["ys_starts"] >= 5          # the refit is the same from many starts
print(f"rate of C2.7 with its constants over converted CO: 24 conditions {SUB['c27_min']:.3f} to {SUB['c27_max']:.3f}, "
      f"{_n493} conditions at 493 K {SUB['c27_493_min']:.3f} to {SUB['c27_493_max']:.3f}")
print(f"form of C2.7 refitted to feed 2.1, predicted at feed 1.4: {SUB['ys_min']:.3f} to {SUB['ys_max']:.3f} "
      f"({SUB['ys_starts']:.0f} of {SUB['ys_total']:.0f} starts end at the best fit; spread of the result between them (here {SUB['ys_spread']:.0e}))")
print(f"the same refit for each of the five groups left out (feed 1.4, feed 2.1, 478, 493 and 503 K) together: {SUB['ys_all_min']:.3f} to {SUB['ys_all_max']:.3f}")
say("The lumped rate of [`C2.7`](../C2.7-yates-satterfield-fischer-tropsch/) (a Co/MgO catalyst on silica; $a$ and $b$ at 220 and 240 °C from its page, continued to 478 K "
    "by a straight line in $\\ln a$ and $\\ln b$ against $1/T$, which is below the 493 to 513 K of its data; CO taken as $1/(1+<<u:.2f>>)$ of the H₂ plus CO consumption, "
    "with the usage ratio of the tank balance) gives <<a:.2f>> to <<b:.2f>> of the converted CO at the 24 conditions and <<c:.2f>> to <<d:.2f>> at the <<n:d>> conditions at 493 K: "
    "it shows the form of a rate, not its level. The same form with its four constants fitted to the <<n21:d>> conditions of feed ratio 2.1 gives <<e:.2f>> to <<f:.2f>> times the "
    "measurement at the <<n14:d>> of feed ratio 1.4 (the same result from <<st:d>> of <<tt:d>> starts), where the power law gives <<g:.2f>> to <<h:.2f>>. "
    "With each of the five groups left out in turn (both feed ratios and the three temperatures) the refitted form gives <<ya:.2f>> to <<yb:.2f>> and the power law <<pa:.2f>> to <<pb:.2f>>. "
    "A limit shown with one form is a limit of that form.",
    u=C0.usage, a=SUB["c27_min"], b=SUB["c27_max"], c=SUB["c27_493_min"], d=SUB["c27_493_max"], n=_n493, n21=_n21, n14=int(RICH.sum()),
    e=SUB["ys_min"], f=SUB["ys_max"], st=int(SUB["ys_starts"]), tt=int(SUB["ys_total"]), g=_k14.min(), h=_k14.max(),
    ya=SUB["ys_all_min"], yb=SUB["ys_all_max"], pa=L["law_group_min"], pb=L["law_group_max"])

# %% [markdown]
# ## Validation
#
# - **Check table.** All rows computed by another script agree within their tolerance before the first result above. That
#   script uses the same recursion and closed tail, so its rows test the transcription; the rows of both also share the
#   page's readings (water, litre, tank balance).
# - **Second route.** The chain balance solved by pymrm as convection along the carbon number, with 3000 cells and no
#   closed tail. It shares the growth probabilities with the first route.
# - **Identities.** That route and the count of CO adsorption events must agree with the product and the sum by construction; they
#   test the coding, not the kinetics.
# - **Litre.** The converted CO against the experimental axis of Fig. 5b.

# %%
say("- pymrm against the running product, 24 conditions, chains to C200: largest relative gap below 1e-11 (here <<a:.0e>>); share above C15 below 1e-11 (here <<b:.0e>>).\n"
    "- CO adsorption events against the carbon in the products, and H₂ against twice the CO plus the paraffins: below 1e-10 (here <<c:.0e>>).\n"
    "- Tail formula at N = 15 against the exact tail: within <<d:.2f>> %.\n"
    "- Converted CO against the 24 CO markers of Fig. 5b: largest difference <<e:.5f>> mol/(g h), about one and a half pixels. With a litre at 22.711 L/mol (0 °C, 1 bar) "
    "it is <<g1:.4f>>, over the bound of <<bd:.4f>>, and with 24.055 L/mol (20 °C, 1 atm) it is <<g2:.4f>>, about <<q:.0f>> times the gap here (break table).",
    a=D0["route_gap"], b=D0["route_share_gap"], c=D0["events_gap"], d=up(100 * D0["tail_dev"], 2), e=up(D0["axis_gap"], 5), bd=AXIS_MAX,
    g1=M.axis_gap(DATA, replace(C0, litre=22.711)), g2=M.axis_gap(DATA, replace(C0, litre=24.055)),
    q=M.axis_gap(DATA, replace(C0, litre=24.055)) / D0["axis_gap"])

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and
# shows which claims fail. The route gaps and the event count hold by construction (their bounds, 1e-11 and 1e-10, are round-off
# floors that test the coding, not the kinetics); each still has a row with the defect in one route only.

# %%
V = lambda r=1e-6: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, study, kind, options)
    ("share_min", "share", "value", V()), ("share_max", "share", "value", V()),
    ("share_corner_min", "share", "bound", dict(min=0.5, basis=CH, note="more than half with Table S4, constants and pressures moved by half a printed unit")),
    ("share_low_min", "share", "value", V()), ("share_low_max", "share", "value", V()),
    ("share_low_over_half", "share", "exact", dict(margin=D0["share_low_margin"], min_margin=0.005)),
    ("share_feed21_max", "share", "value", V()), ("share_feed14_min", "share", "value", V()),
    ("alpha3", "share", "value", V()), ("alpha15", "share", "value", V()),
    ("alpha15_corner_min", "share", "bound", dict(min=0.935, basis=CH, note="the label of Fig. 7a ends at 0.93")),
    ("refit_share_min", "refit", "value", V(1e-3)), ("refit_share_max", "refit", "value", V(1e-3)),
    ("refit_dev_max", "refit", "value", V(1e-3)),
    ("inside_short_max", "absolute", "bound", dict(max=2, basis=CH, note="of 24, largest count over four readings")),
    ("short_max_all", "absolute", "value", V()), ("short_max_15", "absolute", "value", V()),
    ("full_min_all", "absolute", "value", V()), ("full_max_all", "absolute", "value", V()),
    ("full_min_15", "absolute", "value", V()), ("full_max_15", "absolute", "value", V()),
    ("full14_min", "absolute", "bound", dict(min=1.0, basis=CH, note="feed 1.4: all chains above the converted CO, both site limits")),
    ("tank_ratio_max", "tank", "bound", dict(max=0.7, basis=CH, note="both site limits, k1 x 1 and x 0.786")),
    ("tank_heat_max", "tank", "bound", dict(max=0.7, basis=CH, note="both site limits, k1 x 1 and x 0.786")),
    ("tank_ratio_min", "tank", "value", V()),
    ("heat_excess_min", "tank", "value", V()), ("heat_excess_max", "tank", "value", V()),
    ("fig5b_ratio_min", "figures", "bound", dict(min=1.5, basis=CH, note="DIGITISED; every candidate marker, both readings")),
    ("fig5b_short_min", "fig5b", "bound", dict(min=1.3, basis=CH, note="DIGITISED; Table S4, four readings")),
    ("fig5b_inside_CO", "fig5b", "exact", dict(margin=D0["fig5b_margin_CO"], min_margin=0.01)),
    ("fig5b_inside_H2", "fig5b", "exact", dict(margin=D0["fig5b_margin_H2"], min_margin=0.01)),
    ("best_worst_factor", "site", "bound", dict(min=1.15, basis=CH, note="DIGITISED; 45 drawn rates, best site limit")),
    ("slope_factor_478", "figures", "value", V(1e-4)),
    ("opr_dev", "figures", "bound", dict(max=0.10, basis=CH, note="DIGITISED; olefin/paraffin, n = 3 to 10")),
    ("dev_s4", "figures", "value", V()), ("dev_drawn", "figures", "value", V()),
    ("dev_gap", "figures", "bound", dict(max=0.05, basis=CH, note="DIGITISED; site limit 15, against the drawn curves")),
    ("dist_printed_max", "figures", "value", V()), ("dist_drawn_max", "figures", "value", V()),
    ("measured_share_min", "figures", "value", V()), ("measured_share_max", "figures", "value", V()),
    ("tail_data_min", "figures", "value", V()), ("tail_data_max", "figures", "value", V()),
    ("axis_gap", "figures", "bound", dict(max=AXIS_MAX, basis=CH, note="DIGITISED; mol/(g h), under two pixels")),
    ("route_gap", "routes", "bound", dict(max=1e-11, basis="identity", note="pymrm upwind against the product, chains to C200")),
    ("route_share_gap", "routes", "bound", dict(max=1e-11, basis="identity", note="share above C15, 3000 cells against the closed tail")),
    ("events_gap", "routes", "bound", dict(max=1e-10, basis="identity", note="one CO per start or growth step")),
    ("tail_dev", "routes", "bound", dict(max=0.01, basis=CH, note="closed tail formula at N = 15")),
    ("share_fig6_min", "share", "value", V()), ("share_fig6_493", "share", "value", V()), ("share_fig6_max", "share", "value", V()),
    ("alpha_fig6_min", "share", "value", V()), ("alpha_fig6_max", "share", "value", V()),
    ("ceiling_min", "figures", "value", V()), ("ceiling_max", "figures", "value", V()),
    ("ceiling_excess_min", "figures", "value", V()), ("ceiling_excess_closure_min", "figures", "value", V()),
    ("lump_min", "absolute", "value", V()), ("lump_max", "absolute", "value", V()),
    ("dry_full_min_all", "absolute", "value", V()), ("dry_full_max_all", "absolute", "value", V()),
    ("dry_full_min_15", "absolute", "value", V()), ("dry_full_max_15", "absolute", "value", V()),
    ("fig5b_any_min", "fig5b", "bound", dict(min=1.1, basis=CH, note="DIGITISED; every pairing that the reading error allows, Table S4, four readings")),
    ("c27_min", "substitute", "value", V()), ("c27_max", "substitute", "value", V()),
    ("ys_min", "substitute", "value", V(1e-3)), ("ys_max", "substitute", "value", V(1e-3)),
    ("ys_all_min", "substitute", "value", V(1e-3)), ("ys_all_max", "substitute", "value", V(1e-3)),
    ("heat_co_min", "tank", "value", V()), ("heat_co_max", "tank", "value", V()),
    ("law_min", "law", "value", V()), ("law_max", "law", "value", V()),
    ("law_group_min", "law", "value", V()), ("law_group_max", "law", "value", V()),
]
for name, _, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("exponential removed, olefin constant of C3 kept", replace(C0, exponential=False), ("share", "figures", "refit")),
    ("k1 x 0.786 taken for the printed constant", replace(C0, k1_factor=0.786), ("share", "absolute", "figures", "site")),
    ("lowered growth constant 0.9 instead of 0.786", replace(C0, k1_low=0.9), ("share",)),
    ("sums over all chains in place of C15", replace(C0, sum_limit=ALL), ("absolute", "fig5b", "tank")),
    ("sums to C55 in place of C15", replace(C0, sum_limit=55), ("share", "tank", "figures", "refit")),
    ("olefin rate with the factor P_H2 of Eq. 10", replace(C0, eq10_ph2=True), ("share", "figures")),
    ("no water in the gas", replace(C0, water=0.0), ("absolute",)),
    ("litre at 24.055 L/mol", replace(C0, litre=24.055), ("absolute", "figures", "substitute")),
    ("feed 2.1 in place of 1.4", replace(C0, high_share_feed=2.1), ("absolute",)),
    ("site limit all in the comparison with the measured rates", replace(C0, fig_site=ALL), ("figures",)),
    ("deviations divided by the drawn rate", replace(C0, deviation_basis="drawn"), ("figures",)),
    ("measured slope continued from C5 instead of C10", replace(C0, tail_from=5), ("figures",)),
    ("parity lines at 20 % instead of 30 %", replace(C0, line=0.2), ("fig5b",)),
    ("heat taken as proportional to the CO consumption", replace(C0, heat_per_co="proportional"), ("tank",)),
    ("tank with 2.3 mol H2 per CO instead of 2.13", replace(C0, usage=2.3), ("tank",)),
    ("pymrm route only: loss one carbon number off", replace(C0, loss_shift=1), ("routes",)),
    ("event count without the chain start", replace(C0, count_start=False), ("routes",)),
    ("tail formula with the growth probability at C15", replace(C0, tail_alpha="N"), ("routes",)),
    ("power law without P_H2", replace(C0, law_terms=("T", "pco")), ("law",)),
    ("sensitivity: closure of 15 % in place of 5 %", replace(C0, closure=0.15), ("figures",)),
    ("refit of the form of C2.7 without the CO inhibition term", replace(C0, ys_inhibition=False), ("substitute",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, names in ROWS:
    Db = derive(M.run(DATA, cfg, names))
    for name, study, kind, opt in SPEC:
        if study in names:
            x = int(Db[name]) if kind == "exact" else float(Db[name])
            BREAK.append((row, name, x, claims.breaks(row, name, x)))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<58} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:4]))
_hit = {m_ for _, m_, _, c_ in BREAK if c_}
print(f"\n{len(ROWS)} rows; {len(_hit)} of {len(claims.metrics)} claims are failed by at least one row")
print("rows behind the verdicts (claim, value here, the smallest change that fails it):")
for name, _, kind, _ in SPEC:
    if kind == "bound":
        row, x = min(((r_, x_) for r_, m_, x_, c_ in BREAK if m_ == name and c_), key=lambda q: abs(q[1] - D0[name]))
        here = f"{D0[name]:.4g}" if D0[name] > 1e-6 else f"(here {D0[name]:.0e})"
        print(f"  {name:<20} {here:>14} -> {x:.4g}   {row}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** Why the drawn values of Fig. 5b are larger than Eq. 31 gives here, or with which constants the curves of
# Figs. 6 and 7 were drawn: the table and the figures differ, and that is all that can be seen. That the rate equations
# are wrong. That the calculated tail exists in the reactor, or that the carbon missing from the measured C1 to C15 is wax.

# %% [markdown]
# ## What pymrm adds
#
# Little. The model is a product, a sum and one root, and the results above do not need pymrm. `construct_convflux_upwind`,
# `construct_div` and `newton` give the second route, which shows the chain balance as steady growth along the carbon number;
# `checks.find_roots` solves the tank balance and finds one root in a scan of the whole range. That a high growth probability puts most of the carbon in the heavy
# products is the Anderson-Schulz-Flory result (R1). The number for the carbon share above C15, its dependence on the
# constants, the comparison of both sums with the conversions of Table S1 and with Fig. 5b, and the effect in a tank are this page's
# own; they are in neither the paper nor its Supporting Information. That the printed sums leave the products above C15 out is the paper's own remark (p. 676).

# %% [markdown]
# ## Reuse

# %%
_cf = [v["carbon"][15] for v in F["cases"].values()]
say(r"""1. **Products C1 to C15.** Use the model for how the carbon is distributed over C1 to C15; this does not
   depend on the site limit, and at the three conditions of Fig. 6 Table S4 does about as well as the drawn curves
   (R4). For absolute C1 to C15 rates state the site limit: 15 comes near the measured rates at the three conditions of Fig. 6, all at feed 2.1, and all chains stays below them (R4).
   The constants were fitted at 478 to 503 K, 1.5 and 2.5 MPa and feed ratios 1.4 and 2.1, and the paper gives a mean absolute relative residual of 26.6 % for the fit (p. 674);
   pressures are in MPa, and the code checks neither the range nor the unit. `rates` has no default for the site limit. To close the carbon, take the CO consumption from item 2 and the C1 to C15 rates with site limit 15, and count the rest as one lump
   (heavier hydrocarbons, oxygenates, CO₂ and the error of both rates). With the measured consumption that lump is <<l1:.2f>> to <<l2:.2f>> of the converted CO at the 24 conditions
   (with the water of this page); the C1 to C15 carbon itself was compared with measurements only at the three conditions of Fig. 6, all at feed ratio 2.1 (<<c1:.2f>> to <<c2:.2f>> times, R4).
   Fig. 5a draws lumped rates for all 24 conditions; it was not used here because its markers are not named.
2. **CO consumption, conversion and heat.** Do not take them from Eqs. 31 and 32. Take a measured consumption or a rate fitted to it on your own catalyst, inside the conditions of the fit
   (R5 shows what happens outside). The heat follows from the consumption with about <<h1:.0f>> to <<h2:.0f>> kJ per mol of CO (R3). The form matters: with the feed ratio 1.4 left out, the power law of R5 gives <<p1:.2f>> to <<p2:.2f>> of the measured rate and the form of
   [`C2.7`](../C2.7-yates-satterfield-fischer-tropsch/) refitted <<y1:.2f>> to <<y2:.2f>>; over all five groups left out in R5 it gives <<ya:.2f>> to <<yb:.2f>> (the power law <<pa:.2f>> to <<pb:.2f>>),
   so neither form is a licence to extrapolate. `C2.7` shows a common form; do not take over its constants, which belong to another cobalt catalyst
   and give <<s1:.2f>> to <<s2:.2f>> of the converted CO here.
3. **If you do sum over all chains,** use $k_1P_{CO}[H\text{-}S](1+\sum x_n)$, or add the tail $T_N\,[N+(1+b)/b]$ to a sum that stops at
   $N$, with $T_N=k_1P_{CO}[H\text{-}S]\,x_N$ and $b=k_5P_{H_2}/(k_1P_{CO})$. The formula leaves out the olefins above $N$: with these constants it is good to 1 % from $N=15$, not at $N=5$ (R5);
   for others use `r.co("all")`. Then test the result against a measured conversion at your own feed ratio first. At the ratio 1.4 it is <<f1:.2f>> to <<f2:.1f>> times the measurement with all
   chains in the site balance and <<f3:.1f>> to <<f4:.0f>> times with the limit 15.
4. **Another catalyst:** pass its constants as the same table to `Kinetics`. Compute `share_above(15)` before using sums that stop at C15.""",
    l1=D0["lump_min"], l2=D0["lump_max"], c1=min(_cf), c2=max(_cf), p1=_k14.min(), p2=_k14.max(), y1=SUB["ys_min"], y2=SUB["ys_max"], s1=SUB["c27_min"], s2=SUB["c27_max"],
    ya=SUB["ys_all_min"], yb=SUB["ys_all_max"], pa=L["law_group_min"], pb=L["law_group_max"], h1=D0["heat_co_min"], h2=D0["heat_co_max"],
    f1=D0["full14_min_all"], f2=D0["full14_max_all"], f3=D0["full14_min_15"], f4=D0["full14_max_15"])

# %% [markdown]
# ```python
# from gallery_utils import load_data
# from model import Kinetics, parameters
#
# PAGE = "C2.22-todic-fischer-tropsch-carbon-balance"
# table_s4 = load_data("todic2013-si-table-s4.csv", page=PAGE)
# kin = Kinetics(parameters(table_s4))
# r = kin.rates(493.0, 0.55, 1.14, 0.72, site_limit=15)     # K, MPa (CO, H2, H2O)
# r.product, r.chain.share_above(15), r.co(15), r.co("all")
# ```
#
# Related pages: `C2.7` (a lumped cobalt rate, which gives the consumption but no products); `F2.3` and `F2.4` (slurry
# columns that use such a lumped rate; this page is what they lack, a distribution over the carbon number, and does not replace
# their rate); `J2.4` (another balance over an internal coordinate, particle volume in place of carbon number).

# %%
# Numbers stated in the opening, each checked against its claim.
for lit_, name_ in (("62 %", "share_min"), ("96 %", "share_max"), ("75 %", "share_fig6_493"), ("79 %", "share_fig6_max"),
                    ("52 %", "ceiling_min"), ("64 %", "ceiling_max")):
    claims.says(lit_, name_)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

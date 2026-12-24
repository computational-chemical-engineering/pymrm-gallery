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
# description: "A Fischer-Tropsch rate model resolved by carbon number, on a cobalt-rhenium catalyst. With its printed constants most of the carbon lies in products above C15, which the printed sums for CO and H2 consumption leave out; the sum over all chains is no safe replacement either, because the upper limit of the site balance is not printed."
# categories: [sec:C, struct:S11, tier:T1, data:tier3]
# date: 2026-12-24
# ---
#
# # Todic et al. (2013): a Fischer-Tropsch product distribution whose carbon balance needs the products above C15
#
# **Catalog ID:** `C2.22` · **Structures:** `S11` · **Tier:** T1
#
# Fischer-Tropsch synthesis makes hydrocarbons from CO and H₂. On the catalyst a chain grows by one carbon atom at a
# time until it leaves as a paraffin or an olefin; the *chain growth probability* is the chance that it grows
# instead of leaving. Todic et al. fitted a rate model of this kind to the products with 1 to 15 carbon atoms (C1 to C15) from a
# stirred slurry reactor. Conditions of all numbers below: their cobalt-rhenium catalyst, 478 to 503 K, 1.5 and
# 2.5 MPa, a feed with 1.4 or 2.1 mol H₂ per mol CO (the *feed ratio*), and, chosen by this page, one mol of water in the gas per mol of CO converted.
#
# **With the constants printed for this Fischer-Tropsch model, 62 to 96 % of the carbon in the model's products lies
# above C15 at the 24 conditions of the experiments, so the printed sums for CO and H₂ consumption, which stop at C15,
# are not the consumption that the model implies.** The paper says that its sums leave these products out, but not how
# much they are. The share is an extrapolation of a fit to C1 to C15 and depends on the constants: it is 49 to 93 % when
# the growth constant is lowered to follow the slope of the paper's own curves. Do not use the sum over all chains
# untested either: it gives 0.48 to 3.2 times the measured CO consumption, and up to 11 times when the *site balance*
# (the count of free and occupied places on the catalyst, whose upper limit is not printed) also stops at C15. Use the model for the distribution of
# C1 to C15, and take the CO consumption from a measurement or a rate fitted to it.
#
# At the three conditions whose distribution the paper draws, the measurements point the same way: read from the
# figure, the carbon measured in C1 to C15 is only 0.36 to 0.49 of the converted CO. That does not show that the rest
# is as heavy as the model says (R4). The calculated CO consumption in the paper's own Fig. 5b
# is at least 1.5 times the C1 to C15 carbon of its own curves at these conditions, so that figure does not show the
# printed sum. In a stirred tank the sum to C15 gives at most 0.7 of the conversion, and of the heat release, that
# the sum over all chains gives (R3).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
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
# balance, which needs the CO and H₂ consumption and the heat release. The paper recommends this use: with mass and energy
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
#   The upper limit of the sum is printed as $n$ and given no value, in the paper or in its Supporting Information.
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
# 503 K one marker agrees with the C5 to C15 sum of Fig. 6 (printed below).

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
    "Rounding cannot bring it down to a half (lowest <<e:.3f>>). **The constants can.** With $k_1$ lowered to follow the slope of "
    "the drawn curves the range is <<f:.3f>> to <<g:.3f>>, above a half at <<h:d>> of 24. A refit of the six constants behind the growth "
    "probability to the measured points of Fig. 6 (45 total rates, and the olefin/paraffin ratios of C2 to C11; three conditions, all at feed 2.1) describes "
    "those rates with a mean deviation of <<q0:.2f>> (site limit 15) and <<q:.2f>> (all), against <<w:.2f>> for the printed constants with the site limit 15, "
    "and gives <<r:.2f>> to <<t:.2f>>. The share is a property of the printed constants, not something that the measured C1 to C15 rates fix. "
    "The refit serves only to show this: it uses 3 of the 24 conditions, and Table S4 was fitted to all of them.",
    a=D0["share_min"], b=D0["share_max"], c=D0["share_feed21_max"], d=D0["share_feed14_min"], e=down(D0["share_corner_min"], 3),
    f=D0["share_low_min"], g=D0["share_low_max"], h=D0["share_low_over_half"], q0=_rf[15]["dev"], q=_rf[ALL]["dev"], w=D0["dev_s4"],
    r=D0["refit_share_min"], t=D0["refit_share_max"])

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
    "- **Which sum is nearer to the measurement depends on the site limit.** With all chains in the site balance it is the full sum at "
    "<<g:d>> of 24. With 15 it is the short sum at <<h:d>> of 9 conditions of feed 1.4 and at <<i:d>> of 15 of feed 2.1.\n"
    "- The paper gives a calculated hydrogen coverage of \"around 4%\" and 10 to 45 % for the species that contain CO (p. 676). The columns above do not "
    "single out a site limit: 15 is nearer for hydrogen, and the CO coverage is about the same for both.",
    n=D0["inside_short_max"], a=D0["full_min_all"], b=D0["full_max_all"], c=D0["full_min_15"], d=D0["full_max_15"],
    e=D0["full14_min_all"], f=D0["full14_min_15"], g=int((~_near[ALL]).sum()), h=int(_near[15][RICH].sum()), i=int(_near[15][~RICH].sum()))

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
print("site limit  k1 x     X, sum to C15     X, all chains     ratio of X       ratio of heat    heat per CO, short over all")
for (site, fac, _), r in K["cases"].items():
    print(f"{site!s:>10}  {fac:5.3f}   {r['short'].min():.3f} to {r['short'].max():.3f}   {r['full'].min():.3f} to {r['full'].max():.3f}   "
          f"{r['ratio'].min():.3f} to {r['ratio'].max():.3f}   {r['heat'].min():.3f} to {r['heat'].max():.3f}   {1 + r['excess'].min():.3f} to {1 + r['excess'].max():.3f}")
say("A reactor balance with the printed sum gives a lower conversion and a lower heat release than the model's own chain "
    "balance. Over both site limits and both values of $k_1$ the ratio is <<a:.2f>> to <<b:.2f>> for the conversion and at most <<c:.2f>> for the heat "
    "release. Without water in the gas, and with all chains in the site balance, it is at most <<w:.2f>> for the conversion. (Without water and with the limit 15 the full sum "
    "uses up the hydrogen at some conditions, so that reading has no tank solution there and is left out.) The heat falls a little less than the conversion, because the short sum contains relatively more methane and light paraffin and "
    "so releases <<d:.1f>> to <<e:.1f>> % more heat per mol of CO.",
    a=D0["tank_ratio_min"], b=D0["tank_ratio_max"], c=up(D0["tank_heat_max"], 2), d=down(100 * D0["heat_excess_min"], 1),
    e=up(100 * D0["heat_excess_max"], 1), w=up(M.study_tank(DATA, C0, sites=(ALL,), waters=(0.0,))["tank_ratio_max"], 2))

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
    "The level depends on the site limit that is not printed. With 15 the table describes the *measured* rates as well as the drawn curves do "
    "(mean deviation <<d15:.2f>> and <<dd:.2f>>; better at 478 and 503 K, worse at 493 K); with all chains it does not (<<da:.2f>>). "
    "No site limit from 3 upward brings the table closer to the *drawn* curves than a largest factor of <<bw:.2f>>. "
    "Which parameter values the curves were drawn with is not stated.",
    o=up(100 * D0["opr_dev"], 0), k0=min(v["factor"] for v in F["cases"].values()), k1=max(v["factor"] for v in F["cases"].values()),
    a3=D0["alpha3"], a15=D0["alpha15"], ac=down(D0["alpha15_corner_min"], 4), d15=D0["dev_s4"], dd=D0["dev_drawn"],
    da=np.mean([v["dev"][ALL] for v in F["cases"].values()]), bw=down(D0["best_worst_factor"], 2))
say("**What the measurements say about the missing carbon.** The measured C1 to C15 carbon is <<a:.2f>> to <<b:.2f>> of the converted CO at the three conditions. "
    "More than half of it is somewhere else: in heavier hydrocarbons, oxygenates, CO₂, products still in the reactor, the closure of the balances "
    "(\"typically better than 100 ± 5%\", p. 671), or something not named here. It is no measurement of the tail. "
    "If the measured slope from C10 to C15 simply went on, only <<c:.2f>> to <<d:.2f>> of the hydrocarbon carbon would lie above C15, much less than "
    "the model's share at these conditions (<<e:.2f>> to <<f:.2f>>).",
    a=D0["measured_share_min"], b=D0["measured_share_max"], c=D0["tail_data_min"], d=D0["tail_data_max"],
    e=min(S["share"][v["row"]] for v in F["cases"].values()), f=max(S["share"][v["row"]] for v in F["cases"].values()))

# %% [markdown]
# **Fig. 5b.** The figure plots measured against calculated consumption. The page pairs its 24 CO markers with the
# conditions by the measured value and asks which sum the calculated value follows. The first table uses only the paper's figures.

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
    "printed. The smallest of all is <<a:.2f>>. Against Table S4 the drawn values are at least <<b:.2f>> times the sum to C15 in each of the four readings. "
    "So the calculated consumption in Fig. 5b is larger than the printed sum gives, with the drawn curves at the three conditions of Fig. 6 and with Table S4 at all 24. "
    "Which sum it does follow is left open: the paper does not say, and since the table does not redraw the curves the comparison cannot name a limit. "
    "In fairness to the statement on p. 676: of the values *as plotted*, <<c:d>> of 24 for CO and <<d:d>> of 24 for H₂ lie inside the paper's ±30 % lines.",
    a=D0["fig5b_ratio_min"], b=down(D0["fig5b_short_min"], 2), c=D0["fig5b_inside_CO"], d=D0["fig5b_inside_H2"])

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
    "- Converted CO against the 24 CO markers of Fig. 5b: largest difference <<e:.5f>> mol/(g h), about one and a half pixels; with a litre at 24.055 L/mol it is ten times that (break table).",
    a=D0["route_gap"], b=D0["route_share_gap"], c=D0["events_gap"], d=up(100 * D0["tail_dev"], 2), e=up(D0["axis_gap"], 5))

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and
# shows which claims fail. The route gaps and the event count are structural identities; each still has a row with the
# defect in one route only.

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
    ("axis_gap", "figures", "bound", dict(max=0.0006, basis=CH, note="DIGITISED; mol/(g h), under two pixels")),
    ("route_gap", "routes", "bound", dict(max=1e-11, basis="identity", note="pymrm upwind against the product, chains to C200")),
    ("route_share_gap", "routes", "bound", dict(max=1e-11, basis="identity", note="share above C15, 3000 cells against the closed tail")),
    ("events_gap", "routes", "bound", dict(max=1e-10, basis="identity", note="one CO per start or growth step")),
    ("tail_dev", "routes", "bound", dict(max=0.01, basis=CH, note="closed tail formula at N = 15")),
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
    ("litre at 24.055 L/mol", replace(C0, litre=24.055), ("absolute", "figures")),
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
# **What the page does not claim.** How the values of Fig. 5b were computed, or with which constants the curves of
# Figs. 6 and 7 were drawn: the table and the figures differ, and that is all that can be seen. That the rate equations
# are wrong. That the calculated tail exists in the reactor, or that the carbon missing from the measured C1 to C15 is wax.

# %% [markdown]
# ## What pymrm adds
#
# Little. The model is a product, a sum and one root, and the results above do not need pymrm. `construct_convflux_upwind`,
# `construct_div` and `newton` give the second route, which shows the chain balance as steady growth along the carbon number;
# `checks.find_roots` solves the tank balance and finds one root in a scan of the whole range. The size of the carbon share above C15, its dependence on the
# constants, the comparison of both sums with the conversions of Table S1 and with Fig. 5b, and the effect in a tank are this page's
# own; they are in neither the paper nor its Supporting Information. That the printed sums leave the products above C15 out is the paper's own remark (p. 676).

# %% [markdown]
# ## Reuse
#
# 1. **Products C1 to C15.** Use the model for how the carbon is distributed over C1 to C15; this does not
#    depend on the site limit, and at the three conditions of Fig. 6 Table S4 does about as well as the drawn curves
#    (R4). For absolute C1 to C15 rates state the site limit: 15 comes near the measured rates, all chains stays below them (R4).
#    `rates` has no default for it. To turn the distribution into rates without the site balance you need the share of the converted
#    CO that ends in C1 to C15; it was 0.36 to 0.48 at the three conditions of Fig. 6 (R4), and it need not be that elsewhere.
# 2. **CO consumption, conversion and heat.** Do not take them from Eqs. 31 and 32. Take a measured consumption or a rate fitted to it, inside
#    the temperatures and feed ratios of the fit (R5 shows what happens outside), such as the lumped rate of [`C2.7`](../C2.7-yates-satterfield-fischer-tropsch/).
# 3. **If you do sum over all chains,** use $k_1P_{CO}[H\text{-}S](1+\sum x_n)$, or add the tail $T_N\,[N+(1+b)/b]$ to a sum that stops at
#    $N$, with $T_N=k_1P_{CO}[H\text{-}S]\,x_N$ and $b=k_5P_{H_2}/(k_1P_{CO})$. The formula leaves out the olefins above $N$: it is good to 1 % from $N=15$, not at $N=5$ (R5). Then test the result
#    against a measured conversion at your own feed ratio first. At the ratio 1.4 it is too high at every condition here.
# 4. **Another catalyst:** pass its constants as the same table to `Kinetics`. Compute `share_above(15)` before using sums that stop at C15.
#
# ```python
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
for lit_, name_ in (("62 %", "share_min"), ("96 %", "share_max"), ("49 %", "share_low_min"), ("93 %", "share_low_max"),
                    ("0.48", "full_min_all"), ("3.2", "full_max_all"), ("11", "full_max_15"),
                    ("0.36", "measured_share_min"), ("0.49", "measured_share_max"), ("0.48", "measured_share_max"), ("at least 1.5", "fig5b_ratio_min"),
                    ("at most 0.7", "tank_ratio_max"), ("at most 0.7", "tank_heat_max")):
    claims.says(lit_, name_)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

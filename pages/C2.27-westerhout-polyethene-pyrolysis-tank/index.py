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
# title: "Westerhout et al. (1997): polyethene pyrolysis, and why the batch rate does not size a stirred tank"
# description: "Random chain breaking with evaporation of short fragments, the model Westerhout et al. fitted to polyethene, solved as a balance over chain lengths in a batch and in a stirred tank. At 430 °C and 95 % conversion the tank must hold 21 minutes of feed as melt; the batch rate or a first-order law matched at 70 to 90 % asks for 35 to 40 % less, and a tank of that size converts about half. On this model the area under the batch curve of melt left, each time weighted with exp(-t/tau), tau the melt held over the melt outflow, gives the right size."
# categories: [sec:C, struct:S1, struct:S11, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # Westerhout et al. (1997): polyethene pyrolysis, and why the batch rate does not size a stirred tank
#
# **Catalog ID:** `C2.27` · **Structures:** `S1`, `S11` · **Tier:** T1
#
# Heated to 400 to 450 °C without oxygen, molten polyethene breaks into shorter and shorter chains, and the short
# ones evaporate. Westerhout et al. measured how fast in small batches and fitted a model of random chain breaking.
# This page solves that model for a batch and for a stirred tank that is fed continuously (the page's own case), and
# asks how to size the tank with a batch curve.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.27-westerhout-polyethene-pyrolysis-tank"  # equals the page directory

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
# Imports. pymrm (in model.py): NumJac and newton for the chain-length balances, checks.observed_orders,
# checks.check_jacobian and checks.find_roots. numpy and scipy: the closed forms.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        text_ = format(v[name], fmt)
        return text_[:-1] + " %" if text_.endswith("%") else text_
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# Polyethene is a chain of thousands of carbon atoms. At 400 to 450 °C its bonds break at random places. Most breaks
# only turn a long chain into two shorter ones that stay in the melt; mass is lost when a piece is short enough to
# evaporate. In the words of the paper: "not every broken bond leads to the evaporation of a product" (p. 1956). The
# loss of mass therefore starts slowly, passes a maximum, and only at high conversion looks like a first-order reaction (explained in the paper, p. 1959).
#
# Westerhout et al. measured the mass of samples below 3 mg at constant temperature. They fitted a first-order law to
# conversions of 70 to 90 % and a model of random chain breaking (their random chain dissociation model) to 10 to 90 %. They
# restrict the first-order law themselves: it "is only applicable in a small conversion range, because the actual
# reaction order varies with the conversion" (p. 1958).
#
# **What the paper says about reactors.** Its aim is "To provide kinetic parameters and models for the design of
# pyrolysis reactors" (p. 1963), because "The lack of fundamental data hampers the optimal design and operation of
# pyrolysis reactors" (p. 1955), and a model should be usable "in single particle heat transfer and reactor models"
# (p. 1958). It sizes no reactor. The stirred tank and the two short-cut design rules below are this page's own.

# %% [markdown]
# ## The published model
#
# **First-order law (Eq. 2, p. 1956, order 1).** With $\xi$ the mass fraction evaporated,
# $d\xi/dt = k_1(1-\xi)$ and $k_1 = k_0\,e^{-E/(R_gT)}$.
#
# **Chain breaking (Eq. 3, p. 1959).** Every bond between carbon atoms of the chain breaks with the same constant $k$:
# $dN/dt = -kN$ for the number of bonds $N$. A piece of at most $L_c$ carbon atoms, the **evaporating length**,
# leaves at once. The paper solves this by drawing random numbers and averaging several runs (p. 1959).
#
# **The same model as a balance.** Let $n_i$ be the number of chains of $i$ atoms per unit mass of the charge, and
# $L = L_c + 1$ the shortest chain that stays. A chain of $i$ atoms is lost when any of its $i-1$ bonds breaks, and a longer
# chain gives a piece of $i$ atoms when one of two bonds breaks, $i$ atoms from either end:
#
# $$\frac{dn_i}{dt} = -k(i-1)\,n_i + 2k\sum_{j>i} n_j, \qquad 1-\xi = \sum_{i\ge L} i\,n_i, \qquad i \ge L. \tag{A}$$
#
# **Closed form.** The melt obeys two first-order steps in a row, $A \to B \to$ gas, with constants $(L-1)k$ and $Lk$.
# With $y = (L-1)kt$ and $A_0 = 1-(L-1)/N_n$:
#
# $$1-\xi = A_0\left[L e^{-y} - (L-1)e^{-yL/(L-1)}\right] + (1-A_0)\,e^{-yL/(L-1)}. \tag{B}$$
#
# Only the number-average length $N_n$ of the starting chains enters. **Long chains** means $N_n \to \infty$, $A_0 = 1$. The paper names it the main
# disadvantage of its model that "it is not possible to derive an analytical representation" (p. 1963) and also says that such forms exist
# for limiting cases of the model of Simha and Wall (p. 1956). That model of the paper also allows for several kinds of bonds and for side
# groups (p. 1959); (B) does not. Harmon et al. (2021) print the closed form for one starting length and credit it to Simha and Wall (Eq. 1,
# p. 6766); the bracket there lacks "$1 + x$". Eq. (B) is that equation written as two exponentials, worked out on this page from (A) and equal to
# Harmon's Eq. 1 with "$1 + x$" (R1); the older literature was not searched.
#
# **Stirred tank (the page's own case).** Feed $F$ (mass per time) enters a well-mixed melt of mass $M$; melt leaves at $W$ and vapour
# leaves at once. With the melt turnover time $\tau = M/W$ (melt held over melt outflow) and $Y = (L-1)k\tau$ the steady balance is linear in the chains,
# so its solution is the area under the batch curve (B) of melt left against time, each time weighted with $e^{-t/\tau}$, the share of the feed that the
# melt outflow has not yet carried away. A tracer that does not evaporate would stay $\tau$ on average; the melt itself is much younger (R2 gives its mean age),
# because old melt has evaporated. For long chains
#
# $$1-\xi = \frac{L}{1+Y} - \frac{L-1}{1+YL/(L-1)}. \tag{C}$$
#
# **Three quantities that are easily confused:**
#
# | quantity | meaning | symbol |
# |---|---|---|
# | batch time | time a charge needs to reach the conversion | $t$ |
# | melt turnover time | melt in the tank over melt outflow; the mean stay of a tracer that does not evaporate, not the age of the melt that leaves | $\tau = M/W$ |
# | **melt holdup in minutes of feed** (the *size* on this page) | melt in the tank over feed | $M/F = (1-\xi)\,\tau$ |
#
# At 95 % conversion only one twentieth of the feed leaves as melt, so $\tau$ is twenty times $M/F$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $k$ | bond constant, Table 5, 1/s | `bond_constant` |
# | $L$ | shortest chain that stays in the melt, $L_c + 1$ | `L` |
# | $N_n$ | number-average length of the feed | `Nn` |
# | $1-\xi$ | melt left, Eqs. (B) and (C) | `melt_batch`, `melt_tank` |
# | $(L-1)kM/F$ | dimensionless holdup | `theta` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** Bond constant of high-density polyethene (HDPE, chains without branches): $k_0 = 1.3\times10^{11}$ s⁻¹, $E$ = 207 kJ/mol; $L_c$ = 28
# (Table 6, p. 1962, for 430 °C); $R_g$ = 8.314 J/(mol K). Constants of the first-order law and of the other
# polymers: Tables 4 and 5 (p. 1960).
#
# **CHOSEN by the page.** Temperatures in °C are turned into K with 273, because the tables print the constants at 703 K for 430 °C.
# Pieces of 28 atoms still evaporate ($L$ = 29): scored in R1. Conversion asked for: 95 %, which is above the 10 to 90 % that the paper
# fitted, so the last points extrapolate the model. Chains of 2000 atoms where the balance is solved chain by chain.
# The two short-cut rules. All thresholds in the break table; they were set with planning values of the results known.
#
# **Assumptions.** One kind of bond. A mixed melt at one temperature. Pieces evaporate at once and do not return; nothing solid remains.
# $L_c$ depends on temperature and pressure (p. 1959) and is printed for 430 °C only. No measured tank was compared.

# %%
D = M.Data(lambda name: load_data(name, page=PAGE))
C0 = M.C0
K = M.bond_constant(D, "HDPE", C0.T)
print(f"HDPE at {C0.T:.0f} K: bond constant {K:.5e} 1/s; L = {C0.L}; (L - 1) k = {(C0.L - 1) * K:.5e} 1/s")
print(f"conversion asked for {C0.target:.0%}; first-order law fitted to the batch between {C0.window[0]:.0%} and {C0.window[1]:.0%}")

# %% [markdown]
# ## The data
#
# The numbers behind the main message are printed: Tables 5 and 6. Tables 1 and 4, and Tables 1 and 2 of Harmon et al. (2021), serve R3, R5
# and R6. The conversion curves exist only as figures. Points of Figs. 9 and 11 were digitised from the **drawn
# model curves** of the paper, and three markers from Fig. 1; none of them is a measurement. The file of Figs. 6, 9, 10 and 11 also holds points
# of Figs. 6 and 10 that this page does not use. The paper draws one measured curve (Fig. 6, 440 °C). In the upper part of the conversion range it lies above
# the drawn model curve and close to the first-order line, and the curves meet near the end of the range; the measured curve was not digitised and this page does not use it. The check values were computed by a separate script, not by the page.

# %%
for f in ["westerhout-1997-tables-1-2-3.csv", "westerhout-1997-tables-4-5.csv", "harmon-2021-tables-1-2.csv",
          "westerhout-1997-fig1.csv", "westerhout-1997-fig6-9-10-11.csv", "westerhout-1997-fig11-high.csv", "check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# `ChainBalance` in `model.py` solves (A) for every chain length from 29 to 2000. The sum over all longer chains would fill the matrix, so
# the cumulative number $S_i = \sum_{j\ge i} n_j$ is a second unknown with its own equation, $S_i = S_{i+1} + n_i$. The state has the shape
# (chain length, field) = (1972, 2).
#
# - **`NumJac`** with `axes_diagonals=[0]`: the source term reads the neighbour $S_{i+1}$. The balance is linear, so the matrix is
#   evaluated once.
# - **`newton`** solves each implicit stage of the batch (second-order SDIRK), the steady tank, and each implicit Euler step of a tank with a
#   **fixed melt holdup**. In that tank the overflow is what the vapour leaves, $W = F -$ evaporation, and evaporation depends on the
#   chains, so the balance is nonlinear; its Jacobian is exact and is compared with central differences below.
# - **`checks.observed_orders`**, **`checks.check_jacobian`** and **`checks.find_roots`** for the time steps, that Jacobian and every inversion.
# - **`tank_from_batch`** (plain numpy and scipy): the tank from a sampled batch curve alone, as the area under it weighted with $e^{-t/\tau}$ (R2, Reuse).
#
# There is no grid error: chain length is a whole number. Every row of the check table must agree before the Results.

# %%
CHECK = assert_check_values(M.check_rows(D), page=PAGE)
_ok, _err = M.jacobian_check()
assert _ok
print(f"Jacobian of the fixed-holdup tank against central differences: below 1e-5 relative (here {_err:.1e})")
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, D, (name,)))
    TIMES[name] = time.time() - _s

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**On the chain-breaking model that Westerhout et al. (1997) fitted to polyethene, a stirred tank sized with the batch rate at the wanted 95 % "
    "conversion converts about half of the feed.** In this model the bonds of long carbon chains break at random places, and pieces that are short enough "
    "evaporate at once. For high-density polyethene at 430 °C a well-mixed tank must hold <<m:.0f>> minutes of feed as melt; the batch rate at 95 % gives "
    "<<r:.0f>> and a first-order law fitted at high conversion gives <<f:.0f>>, because fresh long chains keep entering the tank and give little vapour "
    "when they break. On this model the whole batch curve does give the right size, without any chain constant: it is the area under the curve of melt left "
    "against time, each time weighted with the share of the feed that the melt outflow has not yet carried away. The missing share does not depend on the "
    "rate constant but the minutes do: matched to other published fits for high-density polyethene the model asks for up to about twice as much melt, and "
    "no measured tank was compared.",
    m=B["r2_melt_min"], r=B["r2_rate_min"], f=B["r2_first_min"])

# %% [markdown]
# ### R1. Chain breaking in closed form

# %%
_g, _o = B["_fig11"]
_X11, _r11, _e11 = D.curve("fig11_k2_0_HDPE")
_Xh, _rh, _eh = D.curve("fig11_k2_0_HDPE_high")
fig, ax = plt.subplots(figsize=(6.6, 4.2))
xx = np.linspace(0.02, 0.96, 120)
ax.plot(xx, [1e3 * (C0.L - 1) * K * M.rate_batch(M.y_batch(x)) for x in xx], "C0", label="Eq. (B), HDPE, L = 29")
ax.plot(_X11, 1e3 * _r11, "o", color="C0", mfc="none", label="Fig. 11, curve k2 = 0")
ax.errorbar(_Xh, 1e3 * _rh, 1e3 * _eh, fmt="s", color="C0", mfc="none", label="Fig. 11, k2 = 0, above 60 %")
_top, _bot = D.curve("fig9_band_top"), D.curve("fig9_band_bottom")
ax.vlines(_top[0], 1e3 * _bot[1], 1e3 * _top[1], color="0.4", lw=3, label="Fig. 9, band of four curves")
ax.set(xlabel="conversion", ylabel="conversion rate, 1e-3 1/s", ylim=(0, 1.75), title="430 °C: curves of the paper (markers, DIGITISED), here (lines)")
ax.legend(fontsize=8)
plt.show()
_Xh, _gh, _er = B["_fig11_hi"]
say("**The balance and the closed form agree.** The pymrm march over 1972 chain lengths ends within <<g:.1e>> of Eq. (B) with 400 steps ($y$ = 1, 2, 4), and its error falls with "
    "order <<a:.2f>> to <<b:.2f>>. The steady tank agrees to round-off.\n\n"
    "**Which piece is the last to evaporate?** The paper writes of fragments with a length \"less than a certain length $L_c$, which just can evaporate\" (p. 1959) and defines $L_c$ as the "
    "\"number of carbon atoms of largest molecule which can evaporate\" (p. 1963). "
    "With 28 atoms still evaporating ($L$ = 29) Eq. (B) redraws the curve $k_2 = 0$ of Fig. 11 within <<f:.1%>> at all <<n:d>> digitised points, which lie between <<c0:.0%>> and <<c1:.0%>> conversion; "
    "with $L$ = 28 it misses each of them by <<o:.1%>> or more. The closed form lies <<lo:.1%>> to <<hi:.1%>> below the band of Fig. 9, "
    "which the paper draws for four starting weights including the same standard case; the range covers both edges. The paper averages several random runs (p. 1959); why the two figures differ is not established. "
    "With $L$ = 28 instead of 29 the tank of R2 is <<s:.1%>> larger; the shortages below hardly change.\n\n"
    "**Near the end of the range Eq. (B) lies below the drawn curve.** At <<nh:d>> further digitised points between <<h0:.0%>> and <<h1:.0%>> (reading error up to <<eh:.0%>> of the rate) the gap of Eq. (B) "
    "to the drawn curve is negative from <<xn:.0%>> conversion on, <<g90:.1%>> at <<x90:.0%>> and <<g93:.1%>> at <<x93:.0%>>, the last point before the drawn curve ends; the cause is not established. "
    "If the drawn curve is taken instead (continued above <<x93:.0%>> with its last ratio to Eq. (B)), the size of a tank asked to convert <<x90:.0%>> by the batch rate moves by the same <<g90:+.1%>> "
    "(its size is inversely proportional to the rate), and the size by the weighted area of R2 by <<mt:+.1%>>.\n\n"
    "**A slip in the reprint.** At time zero the equation as printed by Harmon et al. (Eq. 1, p. 6766) gives a melt fraction of <<h:.1f>> for chains of 20 000 atoms; with \"$1 + x$\" in the "
    "bracket it gives 1 and equals Eq. (B).",
    g=B["r1_route_gap"], a=B["r1_order_min"], b=B["r1_order_max"], f=B["r1_fig11_L29"], o=B["r1_fig11_L28"], n=len(_g), s=M.tank_size(0.95, K, 28) / M.tank_size(0.95, K, 29) - 1, lo=B["r1_fig9_min"],
    hi=B["r1_fig9_max"], h=B["r1_harmon_eq1_x0"], c0=_X11.min(), c1=_X11.max(), nh=len(_Xh), h0=_Xh.min(), h1=_Xh.max(), eh=float(np.max(_er)),
    g90=B["r1_fig11_hi_gap_90"], g93=B["r1_fig11_hi_gap_93"], xn=float(_Xh[_gh < 0].min()), x90=M.FIG11_ASKED[0], x93=M.FIG11_ASKED[1], mt=B["r1_fig11_move_tank_90"])

# %% [markdown]
# ### R2. The stirred tank
#
# Two short cuts, both the page's own choice of what a designer might do with a batch curve, and one route that uses the whole curve:

# %%
say("- **Batch rate.** Read the batch rate at <<x:.0%>> conversion, per amount of melt left, and divide the conversion by it. This is the usual design "
    "equation of a mixed tank and is exact when the rate depends on conversion alone. Per amount charged the same division gives <<tr:.2f>> h. That is the melt turnover time $\\tau = M/W$ of a tank that does convert <<x:.0%>>, "
    "not $M/F$; built as $M/F$ it would be <<q:.0f>> times the melt that the balance asks for.\n"
    "- **First-order law.** Fit $k_1$ to the batch between <<w0:.0%>> and <<w1:.0%>>, where the paper fits it, and use $M/F = \\xi/k_1$.\n"
    "- **Weighted area, exact on this model.** With $m(t) = 1-\\xi_{batch}(t)$ the melt fraction left in the batch, $M/F = \\int_0^\\infty m(t)\\,e^{-t/\\tau}\\,dt$ and "
    "$\\xi_{tank} = 1 - (M/F)/\\tau$: the area under the curve of melt left against time, each time weighted with $e^{-t/\\tau}$, the share of the feed that the melt outflow "
    "has not yet carried away; $\\tau$ is the melt turnover time. It is exact because (A) is linear in the chains. It needs the batch curve only, no chain length and no rate constant. "
    "The area under $m(t)$ without the weight is the holdup at which no melt leaves. A tracer that does not evaporate would stay $\\tau$ = <<tt:.2f>> h on average at <<x:.0%>> conversion; "
    "the melt that leaves the tank is much younger, <<ag:.1f>> min on average (from the sampled curve below), because old melt has evaporated.",
    x=C0.target, w0=C0.window[0], w1=C0.window[1], tr=B["r2_tau_rate_h"], q=60 * B["r2_tau_rate_h"] / B["r2_melt_min"], tt=B["r2_tau_h"], ag=B["r2_melt_age_min"])

# %%
_d = B["_D"][29]
say("| HDPE, 430 °C, long chains, $L$ = 29 | melt holdup $M/F$, min of feed | too small by | a tank with that holdup converts | $M/W$ if the tank did convert 95 %, h |\n"
    "|---|---|---|---|---|\n"
    "| balance over chain lengths | <<m:.1f>> | | 95 % | <<t:.2f>> |\n"
    "| batch rate at 95 % | <<r:.1f>> | <<sr:.0%>> | <<xr:.1%>> | <<tr:.2f>> |\n"
    "| first-order law, 70 to 90 % | <<f:.1f>> | <<sf:.0%>> | <<xf:.1%>> | <<tf:.2f>> |\n"
    "| holdup at which no melt leaves | <<lim:.1f>> | | 100 % | |\n\nThe batch itself takes <<b:.1f>> min to 95 %.",
    m=B["r2_melt_min"], t=B["r2_tau_h"], r=B["r2_rate_min"], sr=B["r2_short_rate"], xr=B["r2_conv_rate"], tr=B["r2_tau_rate_h"],
    f=B["r2_first_min"], sf=B["r2_short_first"], xf=B["r2_conv_first"], tf=B["r2_tau_first_h"], lim=B["r2_limit_min"], b=B["r2_batch_min"])
UNIT = 1.0 / ((C0.L - 1) * K) / 60            # minutes per dimensionless holdup or time
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
xx = np.linspace(0.02, 0.9995, 200)
ax[0].plot([UNIT * M.theta_tank(x) for x in xx], xx, "k", label="chain balance, Eq. (C)")
_k1 = M.slope(0.7, 0.9)
ax[0].plot(UNIT * xx / _k1, xx, "C1:", label="first-order law")
for key, c, lab in (("theta_rate", "C3", "sized with the batch rate"), ("theta_first", "C1", "sized with the first-order law"), ("theta", "C0", "sized with the balance")):
    x_true = {"theta_rate": B["r2_conv_rate"], "theta_first": B["r2_conv_first"], "theta": 0.95}[key]
    ax[0].plot([UNIT * _d[key]] * 2, [x_true, 0.95], color=c, lw=1, ls="--")
    ax[0].plot(UNIT * _d[key], x_true, "o", color=c, label=lab)
    ax[0].plot(UNIT * _d[key], 0.95, "o", color=c, mfc="none")
ax[0].axvline(B["r2_limit_min"], color="0.6", lw=1)
ax[0].set(xlabel="melt holdup M/F, minutes of feed", ylabel="conversion", ylim=(0, 1.02), xlim=(0, 25), title="Open: what was asked. Filled: what the tank converts")
ax[0].legend(fontsize=8, loc="lower right")
_lab = {"theta_rate": ("C3", "batch-rate holdup"), "theta_first": ("C1", "first-order holdup"), "theta": ("C0", "balance holdup")}
for (key, start), r in B["_runs"].items():
    h = r["history"]
    ax[1].plot(UNIT * h[:, 0], h[:, 1], color=_lab[key][0], ls="-" if start == "feed" else "--",
               label=_lab[key][1] + (", started with feed" if start == "feed" else ", started with batch melt"))
ax[1].axhline(0.95, color="0.6", lw=1)
ax[1].set(xlabel="time, min", ylabel="feed evaporated at that moment, fraction", xlim=(0, 120), ylim=(0, 1.02), title="Tank with a fixed melt holdup (pymrm, 2000 atoms)")
ax[1].legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.show()

# %%
_t, _melt, _last, _exact, _dense = B["_age"]
print("batch curve sampled for the weighted area: time, min / melt fraction rounded to three decimals")
print("  ".join(f"{a:.0f}" for a in _t))
print("  ".join(f"{a:.3f}" for a in _melt))
say("**The weighted area of a sampled batch curve.** `tank_from_batch` takes the <<n:d>> samples above (every <<dt:.0f>> min to <<tm:.0f>> min) and returns <<a:.2f>> min of feed for <<x:.0%>> conversion, "
    "against <<m:.2f>> from the balance (<<g:.2%>> apart, with no chain length and no constant; the dense curve of Eq. (B) gives it within <<dd:.0e>>). "
    "The same curve stopped at <<xc:.0%>> conversion, its tail continued as a first-order decay through the last two samples, gives <<c:.1f>> min. "
    "The area under the melt curve, <<lim:.1f>> min, is the holdup at which no melt leaves.\n\n"
    "**Where the extrapolation matters.** The model was fitted from 10 to 90 % conversion. Asked for <<x90:.0%>>, the tanks of the two rules convert <<a90:.1%>> and <<b90:.1%>>, "
    "so the message does not need the extrapolation to <<x:.0%>>. The start matters more: the paper reports that experimental curves without a maximum \"showed a constant reaction rate at low conversions\" (p. 1961). "
    "If the rate stays at the value that Eq. (B) has at 10 % conversion over the first 10 %, the weighted area for <<x:.0%>> falls from <<m:.1f>> to <<e:.1f>> min.",
    n=len(_t), dt=_t[1], tm=_t[-1], a=B["r2_area_min"], x=C0.target, m=B["r2_melt_min"], g=B["r2_area_gap"], dd=abs(_dense), xc=1 - _melt[_last], c=B["r2_area_cut_min"],
    lim=B["r2_limit_min"], x90=M.TARGETS[2], a90=B["r2_conv_rate_90"], b90=B["r2_conv_first_90"], e=B["r2_early_min"])

# %%
print("Tank with fixed melt holdup and overflow, marched with pymrm to steady state (feed chains of 2000 atoms)")
print("holdup from          start        conversion   Eq. (C), 2000 atoms   Eq. (C), long chains   melt held / asked   largest change per y   steps")
_n = {"theta_rate": "batch rate", "theta_first": "first-order law", "theta": "balance"}
for key, start, x, xe, xl, melt, change, steps in B["_rows"]:
    print(f"{_n[key]:20s} {start:11s} {x:10.6f} {xe:16.6f} {xl:22.6f} {melt:20.6f} {'below 1e-10':>20s} {steps:9d}")
say("**The tank run in time gives the same answer.** The holdup is kept fixed, the overflow follows from the balance, and nothing about the outcome is prescribed. Started with feed or with batch melt "
    "(of <<s95:.0%>> conversion in the batch-rate tank, of <<s20:.0%>> in the other two), each tank ends at the conversion of the closed form within 1e-9 (here <<g:.0e>>); the run stops when no unknown changes by more than $10^{-10}$ of the largest per unit of $y$ (here <<c:.0e>>). "
    "The dashed red line shows the mechanism. The tank sized with the batch rate and filled with batch melt of <<s95:.0%>> conversion does start at <<s:.0%>>. Then fresh long chains come in, the melt "
    "changes, and the conversion falls to <<e:.0%>>. Chains of 2000 atoms instead of long ones raise the conversions by less than <<f:.2f>>.",
    g=B["r2_march_gap"], c=B["r2_march_change"], s=B["r2_start_rate"], s95=C0.target, s20=M.START_OTHER, e=B["_rows"][0][2], f=np.ceil(100 * B["r2_finite_gap"]) / 100)

# %%
_chain, _mb, _mt = B["_melts"]
fig, ax = plt.subplots(figsize=(6.6, 3.9))
for u, lab, c in ((_mb, "batch", "C3"), (_mt, "tank", "C0")):
    n = np.reshape(u, _chain.shape)[:, 0]
    w = _chain.i * n / (_chain.i @ n)
    ax.semilogy(_chain.i, w, color=c, label=lab)
ax.set(xlim=(29, 400), ylim=(1e-7, 0.1), xlabel="chain length, carbon atoms", ylabel="mass fraction of the melt per length", title="The melt at the 95 % point: batch and tank")
ax.legend()
plt.show()
say("**Why one point of the batch curve misleads.** On this model the melt loses mass at the rate $k\\,L(L-1)/\\bar N$ per amount of melt, with $\\bar N$ the number-average length of the chains in it. "
    "At 95 % conversion the batch melt is down to <<nb:.1f>> atoms on average, the tank melt to <<nt:.1f>>, because feed keeps arriving. The ratio of the two "
    "lengths is the ratio of the two holdups. Chains longer than 100 atoms make up <<lt:.0%>> of the tank melt and less than 0.01 % of the batch melt (feed of 2000 atoms). "
    "Harmon et al. (p. 6766) already read the deviation from a first-order curve as \"a measure of the change in reactivity of the remaining material\"; "
    "a tank has a different remaining material. The same page says of $f(\\alpha)$ (their Eq. 3) that its shape against $\\alpha$ is \"approximately independent of $L$\". "
    "The whole curve does not mislead: weighted with $e^{-t/\\tau}$ and integrated over time it gives Eq. (C).",
    nb=B["r2_length_batch"], nt=B["r2_length_tank"], lt=B["r2_long_tank"])

# %%
say("**Other evaporating lengths.** All chains long, 95 % asked:\n\n| $L$ | batch rate: too small by | converts | first-order law: too small by | converts | full conversion over 95 %, holdup |\n|---|---|---|---|---|---|\n"
    + "\n".join(fill("| <<L:d>> | <<a:.1%>> | <<b:.1%>> | <<c:.1%>> | <<d:.1%>> | <<e:.3f>> |", L=L, a=q["short_rate"], b=q["conv_rate"], c=q["short_first"], d=q["conv_first"], e=q["limit"] / q["theta"])
                for L, q in sorted(B["_D"].items()))
    + "\n\n**Other conversions asked for** ($L$ = 29):\n\n| asked | holdup by balance, min | batch rate: converts | first-order law: converts |\n|---|---|---|---|\n"
    + "\n".join(fill("| <<x:.0%>> | <<m:.1f>> | <<b:.1%>> | <<d:.1%>> |", x=x, m=UNIT * q["theta"], b=q["conv_rate"], d=q["conv_first"]) for x, q in B["_targets"]))
say("Both rules fall short at each length and target in these tables: at 95 % by <<a:.1%>> to <<b:.1%>> (batch rate) and <<c:.1%>> to <<d:.1%>> (first-order law) in holdup, for $L$ from 2 to 400.\n\n"
    "**The curve does not level off towards full conversion, so a little less melt costs a lot.** Full conversion needs only <<lim:.1%>> more melt than 95 %. With 10 % less melt than the right amount the tank converts "
    "<<lo:.0%>>. With 10 % more, evaporation can take the whole feed: no melt leaves and the level falls until <<l:.1f>> min of feed are left, which is <<lv:.0%>> of what was asked.\n\n"
    "**A formula.** For long chains the balance is a quadratic: $(L-1)k\\,M/F = h + \\sqrt{h^2 + \\xi(1-\\xi)(L-1)/L}$ with $h = \\xi(2L-1)/(2L)$. For large $L$ it becomes $\\xi + \\sqrt{\\xi}$, "
    "which is within <<g:.1%>> of it for $L$ = 29 at conversions from 2 to 99.8 %.",
    a=B["r2_short_rate_lo"], b=B["r2_short_rate_hi"], c=B["r2_short_first_lo"], d=B["r2_short_first_hi"], lim=_d["limit"] / _d["theta"] - 1,
    lo=B["r2_holdup_low"], l=B["r2_limit_min"], lv=B["r2_limit_min"] / (1.1 * B["r2_melt_min"]), g=B["r2_sqrt_gap"])

# %% [markdown]
# ### R5. Table 5 counts bonds, Table 4 counts mass
#
# The two tables of the paper list constants of different things, both in s⁻¹. A bond constant multiplies the number of bonds; the loss of mass per
# broken bond depends on how many carbon atoms leave with a piece.

# %%
say("**Warning.** For HDPE at <<T:.0f>> K the first-order constant of Table 4 is <<a:.1f>> times the bond constant of Table 5. A constant of Table 5 put into a first-order law is too small by that factor.",
    T=C0.T, a=B["r5_printed_HDPE"])

# %% [markdown]
# ### R6. How much the constants matter
#
# Harmon et al. (2021) print seven fits of one other rate law (their Eq. 6, single reaction) to other samples of HDPE: three to temperature ramps of one sample (Table 1) and four to
# the data of Budrugeac (Table 2), of which the extended Kissinger fit uses the ramps only and the other three the ramps and the isothermal runs. Of Table 2 the authors write that the
# profile "suggests a single reaction is not adequate" and that the fit of both $m$ and $n$ has "a physically unrealistic value of *m*"; their better fit with two reactions is not
# followed here. Each fit is turned into a bond constant in two ways, both CHOSEN: with the 70 to 90 % window of the first-order law, and so that the batch needs the same time to 95 %.
# The tank of R2 is then run with it.

# %%
_H = B["_H"]
_rows = "\n".join(fill("| Harmon, Table <<t:d>>, <<n>> | <<b:.1f>> | <<r:.2f>> | <<z:.1f>> | <<x:.0%>> | <<zt:.1f>> | <<xt:.0%>> |", t=t, n=n, b=h["t95"] / 60, r=h["over_T4"],
                    z=UNIT * h["size"], x=h["conv"], zt=UNIT * h["size_t"], xt=h["conv_t"]) for (t, n), h in _H.items())
say("| fit for HDPE, 430 °C | batch, min to 95 % | first-order constant <<w0:.0%>> to <<w1:.0%>>, over Table 4 | tank for 95 %, window match, min of feed | what the <<m:.1f>> min tank of R2 converts "
    "| tank for 95 %, match on the time to 95 %, min of feed | what the <<m:.1f>> min tank converts |\n|---|---|---|---|---|---|---|\n"
    "| Table 5, chain breaking (R2) | <<b:.1f>> | <<t5:.2f>> | <<m:.1f>> | 95 % | <<m:.1f>> | 95 % |\n"
    "| Table 4, first-order law | <<f:.1f>> | 1 | <<s4:.1f>> | <<x4:.0%>> | | |\n" + _rows,
    m=B["r2_melt_min"], b=B["r2_batch_min"], t5=1 / B["_ratio"]["HDPE"], f=B["r6_first_HDPE"], s4=B["r6_size_T4"], x4=B["r6_conv_T4"], w0=C0.window[0], w1=C0.window[1])
assert min(B["r6_size7_lo"], B["r6_size7_t_lo"]) > B["r2_melt_min"], "the statement that the model with the constant of every fit asks for a larger tank no longer holds"
assert B["r6_own_hi"] < B["r2_melt_min"], "taken as printed, a fit no longer asks for less than R2"
assert min(_H, key=lambda k: _H[k]["conv"]) == M.HARMON_WORST
say("**The correctly sized tank is only as good as its constant.** The seven fits are for other samples of HDPE, and nothing says that one of them holds for the polymer in the tank. "
    "With the bond constant of each fit matched on the window, the model asks for <<c:.1f>> to <<d:.1f>> min of feed, and the <<m:.0f>> min tank of R2 converts <<a:.1%>> to <<b:.1%>> instead of 95 %, and <<x4:.0%>> with the paper's own "
    "first-order constant (Table 4). Matched on the time to 95 % instead, it asks for <<ct:.1f>> to <<dt:.1f>> min and the tank converts <<at:.1%>> to <<bt:.1%>>: the choice of the matching "
    "moves both ranges. The lowest conversion of the window match, <<a:.1%>>, belongs to the extended Kissinger fit of Table 2, an analysis of ramped runs only; the other six give <<a6:.0%>> to <<b6:.0%>>. "
    "Harmon et al. find that optimising either $m$ or $n$ gives \"equally good fits\" (p. 6768); these two fits of Table 2 make the tank of R2 convert <<xm:.0%>> and <<xn:.0%>> with the window match. "
    "They also infer a variation of 2.3 times in time between polyethene samples (p. 6768). So the chain balance removes an error of the method, "
    "of <<sf:.0%>> to <<sr:.0%>> in size for these two rules, and leaves the constants, which can weigh as much. The two add up here: both rules are too small, and with the constant of any of the seven fits the model "
    "asks for a larger tank than R2, up to <<ratio:.1f>> times as much when matched on the time to 95 %.\n\n"
    "**The same fits, taken as printed.** Their own law is a rate that depends on conversion alone, and for such a rate the batch-rate rule is exact for a mixed tank. With it the seven fits ask for "
    "<<olo:.1f>> to <<ohi:.1f>> min of feed at <<x:.0%>> conversion, all less than the <<m:.1f>> min of R2. There is no contradiction: the larger tank belongs to the chain model with its constant set to "
    "reproduce the batch of a fit, the smaller one to the fit's own law, and one batch curve cannot say which of the two describes the melt.",
    m=B["r2_melt_min"], a=B["r6_conv7_lo"], b=B["r6_conv7_hi"], x4=B["r6_conv_T4"], c=B["r6_size7_lo"], d=B["r6_size7_hi"], sf=B["r2_short_first"], sr=B["r2_short_rate"],
    ct=B["r6_size7_t_lo"], dt=B["r6_size7_t_hi"], at=B["r6_conv7_t_lo"], bt=B["r6_conv7_t_hi"], a6=B["r6_conv6_lo"], b6=B["r6_conv6_hi"],
    xm=_H[2, "m optimized"]["conv"], xn=_H[2, "n optimized"]["conv"], ratio=B["r6_size7_t_ratio"],
    olo=B["r6_own_lo"], ohi=B["r6_own_hi"], x=C0.target)

# %% [markdown]
# ### R3. The first-order sets of Table 1

# %%
_k = B["_k"]
say("| set of Table 1 (order 1) | conversion, % | $k$ at 400 °C | 430 °C | 450 °C, 1/s |\n|---|---|---|---|---|\n"
    + "\n".join(fill("| <<l>><<f>> | <<x>> | <<a:.2e>> | <<b:.2e>> | <<c:.2e>> |", l=s["label"], f=" (b)" if n in B["_flagged"] else "", x=s["X_range"] or "not given",
                     a=_k[673.0][n], b=_k[703.0][n], c=_k[723.0][n]) for n, s in D.sets.items())
    + "\n| **largest over smallest** | | <<a:.0f>> | <<b:.0f>> | <<c:.0f>> |\n\n(b) footnote of the table: \"Possible mass and heat transfer limitations during experiment.\"",
    a=B["r3_spread_673"], b=B["r3_spread_703"], c=B["r3_spread_723"])
display(Markdown("Table 1 also lists a thirteenth first-order entry, from Anderson and Freeman (1961), with an activation energy but no $k_0$; it is not among the twelve."))
display(Markdown("At 430 °C the twelve first-order sets of Table 1, all drawn in Fig. 1, differ by a factor of 940, or 210 without the two sources flagged in the table. "
                 "The text takes its value from Fig. 1 and, with one of these two sources left out, gives a factor of 10. The reason for the difference is not established."))
say("The passage reads (p. 1956): \"It is evident from Figure 1 that the reported kinetic constants differ by a factor of 10, even if measurements in which mass or heat transfer limitations "
    "occurred (i.e., Klose (1972)) are eliminated. The observed differences can be due to the use of different types of PE, the influence of molecular weight and measurement errors. "
    "However, the use of the simple power law model over a large conversion is most probably the most important reason for the observed differences.\" "
    "Three markers read from Fig. 1 (DIGITISED) agree with the constants of Table 1 within <<g:.2f>> in $\\ln k$.", g=B["r3_fig1_gap"])

# %% [markdown]
# ## Validation
#
# Three routes give the tank: the closed form, one steady pymrm solve, and the pymrm march at fixed holdup (R2). The batch has the closed form and the
# pymrm march. The check table was computed by another script, from the same closed forms, which that script tests against sums over chain lengths, an
# integration in time and the integral of the batch curve weighted with the washout of the tank.

# %%
print("batch, 2000 atoms: relative gap of the melt to Eq. (B) at y = 1, 2, 4")
for n, g in B["_gaps"].items():
    print(f"  {n:4d} steps: " + "  ".join(f"{x:10.2e}" for x in g))
print("order against Eq. (B), per halving (rows) and time (columns)")
for row in B["_orders"]:
    print("   " + "  ".join(f"{x:.3f}" for x in row))
say("**Two definitions of the order.** Against the exact value the nine orders run from <<a:.3f>> to <<b:.3f>> (window 1.9 to 2.1, set for this definition before the page was run). "
    "From three successive step sizes alone, over the three times together, they are <<c:.3f>> to <<d:.3f>>. The value extrapolated from the finest three runs agrees with Eq. (B) within <<e:.0e>>. "
    "The gaps still fall fourfold in the last halving, so round-off is not reached.",
    a=B["r1_order_min"], b=B["r1_order_max"], c=B["r1_self_min"], d=B["r1_self_max"], e=B["r1_limit_gap"])
say("**Steady routes.** The steady pymrm tank agrees with Eq. (C) within $10^{-10}$ (here <<t:.0e>>), for a feed of 2000 atoms and for a mixture of chains of 60 and 300 atoms, of which only the number "
    "average enters. Without overflow the balance returns the limiting holdup within the same bound (here <<l:.0e>>). The direct formula of R2 agrees with the root search within $10^{-10}$ (here <<q:.0e>>).\n\n"
    "**Identities.** They hold by construction and test the coding only: the melt stays at the value asked for in the march, within $10^{-10}$ (here <<m:.0e>>); "
    "the two-step form (B) follows from (A) by linearity; a segregated and a fully mixed melt give the same conversion, because (A) is linear in the chains.",
    t=B["r1_tank_gap"], l=B["r2_limit_gap"], q=B["r2_direct_gap"], m=B["r2_march_melt"])

# %% [markdown]
# ### Claims and break table
#
# Each claim below is registered with its check. The break table injects one defect or one competing reading at a time and shows which claims fail. A feed
# whose chains all have $L$ atoms is the case in which both short-cut rules are exact: every break then sends the whole chain to the gas, and the kinetics are first order.

# %%
V = lambda r=1e-6: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("r1_route_gap", "bound", dict(max=2e-5, basis=CH, note="pymrm march, 400 steps, against Eq. (B); window set before the run")),
    ("r1_order_min", "bound", dict(min=1.9, max=2.1, basis="theory", note="second-order SDIRK, against Eq. (B)")),
    ("r1_order_max", "bound", dict(min=1.9, max=2.1, basis="theory", note="second-order SDIRK, against Eq. (B)")),
    ("r1_self_min", "value", V(1e-3)), ("r1_self_max", "value", V(1e-3)),
    ("r1_limit_gap", "bound", dict(max=1e-7, basis="tolerance", note="Richardson value against Eq. (B)")),
    ("r1_tank_gap", "bound", dict(max=1e-10, basis="tolerance", note="steady pymrm tank against Eq. (C), two feeds")),
    ("r1_fig11_L29", "bound", dict(max=0.01, basis=CH, note="DIGITISED Fig. 11, k2 = 0, 8 points, 15 to 60 % conversion")),
    ("r1_fig11_L28", "bound", dict(min=0.01, basis=CH, note="smallest gap with L = 28, same points")),
    ("r1_fig9_min", "value", V(1e-5)), ("r1_fig9_max", "value", V(1e-5)),
    ("r1_fig11_hi_gap_90", "value", V(1e-5)), ("r1_fig11_hi_gap_93", "value", V(1e-5)),
    ("r1_fig11_move_tank_90", "value", V(1e-4)),
    ("r1_harmon_eq1_x0", "value", V()),
    ("r2_batch_min", "value", V()), ("r2_melt_min", "value", V()), ("r2_rate_min", "value", V()), ("r2_first_min", "value", V()),
    ("r2_limit_min", "value", V()), ("r2_tau_h", "value", V()), ("r2_tau_rate_h", "value", V()), ("r2_tau_first_h", "value", V()),
    ("r2_conv_rate", "value", V()), ("r2_conv_first", "value", V()), ("r2_short_rate", "value", V()), ("r2_short_first", "value", V()),
    ("r2_short_rate_lo", "bound", dict(min=0.25, max=0.45, basis=CH, note="batch rate, L = 2 to 400")),
    ("r2_short_rate_hi", "bound", dict(min=0.25, max=0.45, basis=CH, note="batch rate, L = 2 to 400")),
    ("r2_short_first_lo", "bound", dict(min=0.25, max=0.45, basis=CH, note="first-order law, L = 2 to 400")),
    ("r2_short_first_hi", "bound", dict(min=0.25, max=0.45, basis=CH, note="first-order law, L = 2 to 400")),
    ("r2_conv_rate_hi", "bound", dict(max=0.65, basis=CH, note="conversion at the batch-rate holdup, largest over L = 2 to 400")),
    ("r2_conv_first_hi", "bound", dict(max=0.65, basis=CH, note="conversion at the first-order holdup, largest over L = 2 to 400")),
    ("r2_conv_lo", "value", V()),
    ("r2_limit_ratio", "bound", dict(max=1.10, basis=CH, note="holdup of full conversion over that of 95 %, L = 2 to 400")),
    ("r2_holdup_low", "value", V()), ("r2_length_batch", "value", V()), ("r2_length_tank", "value", V()),
    ("r2_conv_rate_90", "value", V()), ("r2_conv_first_90", "value", V()),
    ("r2_area_min", "value", V()), ("r2_area_gap", "bound", dict(max=2e-3, basis=CH, note="weighted area under 13 samples of the batch curve, melt rounded to three decimals, against the balance")),
    ("r2_area_cut_min", "value", V()), ("r2_early_min", "value", V()),
    ("r2_melt_age_min", "value", V()), ("r2_conv_mean_stay", "value", V()),
    ("r2_stop_60_min", "value", V()), ("r2_stop_75_min", "value", V()), ("r2_stop_90_min", "value", V()),
    ("r2_conv_rate_80", "value", V()), ("r2_conv_first_80", "value", V()), ("r2_conv_rate_99", "value", V()), ("r2_conv_first_99", "value", V()),
    ("r2_sqrt_gap", "value", V(1e-5)),
    ("r2_direct_gap", "bound", dict(max=1e-10, basis="tolerance", note="quadratic against root search")),
    ("r2_limit_gap", "bound", dict(max=1e-10, basis="tolerance", note="pymrm balance without overflow against the limit")),
    ("r2_march_gap", "bound", dict(max=1e-9, basis="tolerance", note="fixed-holdup march against Eq. (C), 2000 atoms, 6 runs")),
    ("r2_march_change", "bound", dict(max=1e-10, basis="tolerance", note="steady-state criterion")),
    ("r2_march_melt", "bound", dict(max=1e-10, basis="identity", note="melt held over melt asked, minus 1")),
    ("r2_start_rate", "value", V(1e-5)), ("r2_finite_gap", "value", V(1e-5)), ("r2_long_tank", "value", V(1e-5)),
    ("r2_long_batch", "bound", dict(max=1e-4, basis=CH, note="share of batch melt above 100 atoms at 95 %")),
    ("r5_printed_HDPE", "value", V()),
    ("r6_first_HDPE", "value", V()), ("r6_size_T4", "value", V()), ("r6_conv_T4", "value", V()),
    *[(n, "value", V()) for n in ("r6_size7_lo", "r6_size7_hi", "r6_conv7_lo", "r6_conv7_hi", "r6_size7_t_lo", "r6_size7_t_hi", "r6_conv7_t_lo", "r6_conv7_t_hi",
                                  "r6_conv6_lo", "r6_conv6_hi", "r6_area_harmon_lo", "r6_area_harmon_hi", "r6_own_lo", "r6_own_hi", "r6_area_power")],
    ("r6_size7_t_ratio", "bound", dict(min=1.75, max=2.25, basis=CH, note="largest of the seven fits matched on the time to 95 %, over the melt of R2")),
    ("r3_spread_673", "value", V()), ("r3_spread_703", "value", V()), ("r3_spread_723", "value", V()), ("r3_spread_unflagged", "value", V()),
    ("r3_spread_two_digits", "exact", dict(margin=5 - abs(B["r3_spread_703"] - 940), min_margin=1.0, note="r3_spread_703 to two digits; margin to the next rounding")),
    ("r3_unflagged_two_digits", "exact", dict(margin=5 - abs(B["r3_spread_unflagged"] - 210), min_margin=1.0, note="r3_spread_unflagged to two digits; margin to the next rounding")),
    ("r3_fig1_gap", "bound", dict(max=0.1, basis=CH, note="DIGITISED Fig. 1, 3 markers, ln k; reading error 0.1")),
    ("reuse_gap", "bound", dict(max=1e-10, basis="tolerance", note="tank_size run on 5 other cases against the pymrm balance")),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
def _end(cfg):
    """Conversion of the last sample of the sampled batch curve that the cut run keeps."""
    _, melt, last = M.run(cfg, D, ("age",))["_age"][:3]
    return 1.0 - melt[last]


ROWS = [  # (label, configuration, studies rerun)
    ("1.99 instead of 2 pieces per break (chain-length balance only)", replace(C0, daughters=1.99, ladder=(400,)), ("march", "routes", "holdup", "reuse")),
    ("backward Euler instead of SDIRK", replace(C0, scheme="euler"), ("march",)),
    ("weight average of the feed instead of number average", replace(C0, average="weight"), ("routes",)),
    ("pieces of 28 atoms do not evaporate (L = 28 for 29)", replace(C0, fig_L=28), ("figs",)),
    ("the rejected reading of Fig. 11 replaced by L = 29", replace(C0, fig_L_other=29), ("figs",)),
    ("Harmon Eq. 1 with 1 + x", replace(C0, harmon_one=True), ("figs",)),
    ("703.15 K instead of 703 K", replace(C0, T=703.15), ("design", "constants", "age")),
    ("L = 28 instead of 29 in the design (sensitivity)", replace(C0, L=28), ("design", "targets", "constants", "age")),
    ("first-order law fitted from 0 to 95 %", replace(C0, window=(0.0, 0.95)), ("design", "targets")),
    ("feed chains of L atoms (first-order kinetics)", replace(C0, feed_rel=1.0), ("design", "targets", "age")),
    ("feed chains of 2 L atoms", replace(C0, feed_rel=2.0), ("design",)),
    ("undersized tank keeps the melt turnover time, not the melt", replace(C0, held="tau"), ("design", "targets")),
    ("80 % conversion asked instead of 95 % (sensitivity)", replace(C0, target=0.80), ("design", "age")),
    ("batch curve sampled every 30 min instead of 5", replace(C0, sample_min=30.0), ("age",)),
    (f"last sample of the cut batch curve at {_end(replace(C0, cut=0.40)):.0%} conversion instead of {_end(C0):.0%}", replace(C0, cut=0.40), ("age",)),
    ("melt of the sampled batch curve rounded to two decimals instead of three", replace(C0, round=2), ("age",)),
    ("power law of order 1.5 instead of 2 in the melt left (sensitivity)", replace(C0, power_order=1.5), ("constants",)),
    ("holdup 5 % low instead of 10 %", replace(C0, holdup_change=0.05), ("design",)),
    ("direct formula with L + 1", replace(C0, direct_shift=1), ("targets",)),
    ("march stopped at a change of 0.1", replace(C0, stop_early=0.1), ("holdup",)),
    ("feed of 1000 atoms in the march", replace(C0, N=1000), ("holdup",)),
    ("batch melt taken at 80 % conversion", replace(C0, target=0.80), ("holdup",)),
    ("Tables 4 and 5 compared at 673 K", replace(C0, T=673.0), ("constants",)),
    ("exponents m and n of Harmon Eq. 6 swapped", replace(C0, swap_mn=True), ("constants",)),
    ("Table 1 without the LDPE set in nitrogen", replace(C0, drop_set="UrzLDN2"), ("table1",)),
    ("activation energies of Table 1 2 % high", replace(C0, e_factor=1.02), ("table1",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, parts in ROWS:
    Db = M.run(cfg, D, parts)
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, float(Db[name]))))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<64} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<64} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_open = sorted(set(claims.metrics) - {m_ for _, m_, _, c_ in BREAK if c_})
print(f"\n{len(ROWS)} rows; {len(claims.metrics) - len(_open)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %%
_row = {(r_, m_): x_ for r_, m_, x_, _ in BREAK}
_first, _tau = "feed chains of L atoms (first-order kinetics)", "undersized tank keeps the melt turnover time, not the melt"
say("**Two rows worth reading.** With feed chains of $L$ atoms both rules size the tank correctly: the shortages become 0 (here <<a:.0e>> and <<b:.0e>>). "
    "And if the undersized tanks are given the turnover time $M/W$ instead of the melt itself, they seem to convert <<c:.1%>> and <<d:.1%>>: "
    "the shortfall looks harmless when the wrong quantity is held fixed.",
    a=_row[_first, "r2_short_rate"], b=_row[_first, "r2_short_first"], c=_row[_tau, "r2_conv_rate"], d=_row[_tau, "r2_conv_first"])

# %% [markdown]
# **What the page does not claim.** That anybody sized a tank with these two rules, or that they are the paper's. That chain breaking is the true
# mechanism: the paper reports that the rate maximum it predicts "could not always be observed clearly in the experiments" (p. 1961). That another rate law gives the same shortage: with a rate that depends on
# conversion alone the batch-rate rule would be exact. That agreement with Fig. 11 tests the model against data: the figure is a calculation of the paper. That the sizes are measured: no tank was.

# %% [markdown]
# ## What pymrm adds
#
# A second and a third route, not the result itself. `NumJac` and `newton` solve the balance over 1972 chain lengths in a batch, in a steady tank and in a tank with fixed
# melt holdup; the last one shows without the closed form that the undersized tanks end at about half. `checks` measures the order in time, checks the Jacobian and finds the roots.
# The sizes themselves need only Eqs. (B) and (C). The paper has no stirred tank; that case, the use of the number average of the feed in the closed form, the use of the weighted area for a melt that evaporates and the comparison of the design rules are worked out on
# this page. The closed form itself is the equation that Harmon et al. credit to Simha and Wall, written as two exponentials. The weighted area itself is not new: it is the formula for complete segregation (Zwietering, see `A2.8`). `A2.8` also states for a first-order reaction that the state of
# mixing does not matter, because the rate is linear, and treats rates for which it does matter. The balance (A) is of the first kind in the chains, though not in the total mass.

# %% [markdown]
# ## Reuse
#
# The functions are run first on other conversions, lengths, feeds, polymers and temperatures.

# %%
print("asked     L   feed N_n   polymer   T, K   holdup, min of feed   same with long chains   converted (pymrm balance)")
for X, L, Nn, p, T, m, mlong, got in B["_reuse"]:
    print(f"{X:5.2f} {L:5d} {Nn:10.0f}   {p:7s} {T:6.0f} {m:15.2f} {mlong:23.2f} {got:22.6f}")
for call, text in ((lambda: M.conversion_at_holdup(2.2), "holdup above the limit"), (lambda: M.tank_size(1.0, K), "conversion of 1"),
                   (lambda: M.tank_size(0.95, -K), "negative constant"), (lambda: M.tank_size(0.95, K, 29, 20.0), "feed shorter than L"),
                   (lambda: M.ChainBalance(29, 200).fill_and_run(2.2), "march above the limit")):
    try:
        call()
        raise AssertionError(text + " was accepted")
    except ValueError as err:
        print(f"{text}: ValueError: {err}")

# %%
say("- **With a batch curve and no chain constants, take the weighted area under it instead of reading one point.** Let $m(t)$ be the melt fraction left in the batch. For a melt turnover time $\\tau$ the tank "
    "holds $M/F=\\int_0^\\infty m(t)\\,e^{-t/\\tau}\\,dt$ and converts $1-(M/F)/\\tau$; raise $\\tau$ until that is the conversion asked (`tank_from_batch(t, melt, X)`). The area under $m(t)$ without the weight is the holdup at which no melt leaves. "
    "This is exact when the chains break independently, as in (A), and for a first-order law. The <<n:d>> sampled points of the batch curve of R2, rounded to three decimals, give <<a:.2f>> min for <<x:.0%>>, against <<m:.2f>> from the balance. "
    "**Follow the batch to <<s75:.0%>> conversion or more:** the curve of R2 stopped at <<s60:.0%>>, <<s75:.0%>> and <<s90:.0%>> conversion gives <<v60:.1f>>, <<v75:.1f>> and <<v90:.1f>> min, against <<m:.1f>> from the balance (dense curve of Eq. (B), 1500 points). "
    "Beyond the last sample the function draws a first-order decay through the last two samples: thin a dense or noisy curve first, so that the melt left falls clearly between those two.\n"
    "- **Weight with the melt turnover time, not with the mean stay of the feed.** The weight $e^{-t/\\tau}$ needs $\\tau = M/W$ (here <<tt:.2f>> h), not the mean stay $M/F$ of the feed in the melt (<<m:.1f>> min), "
    "the time usually quoted for a mixed tank: with that time as $\\tau$ the same curve gives a tank that converts <<cs:.0%>> instead of <<x:.0%>>.\n"
    "- **Not for a rate that depends on conversion alone, first order excepted,** such as an $n$-th order or autocatalytic law in the melt left: there the batch-rate rule is exact for a mixed tank. "
    "For the seven laws of Harmon et al. at <<T:.0f>> K the weighted area asks for <<lo:.1f>> to <<hi:.1f>> times as much melt as that rule; for a power law of order <<po:.0f>> in the melt left it asks for "
    "<<pr:.2f>> times as much at <<x:.0%>> conversion, a tank that is too small. One batch curve cannot tell the two cases apart. It was tried on this model only, not on chains with side groups or two kinds of bonds.\n"
    "- **Size on the melt holdup, not on the melt turnover time.** `tank_size(X, k, L, Nn)` gives the holdup in seconds of feed for a bond constant `k` in 1/s; "
    "`conversion_at_holdup(theta, L, Nn)` gives the conversion of an existing tank, with $\\theta = (L-1)k\\,M/F$. Both stop with an error on the inputs listed above. "
    "For a mixture of chain lengths `Nn` is the number average, not the weight average.\n"
    "- **Leave room for the constant.** Run your tank with the slowest constant that you cannot exclude (R6), at your own temperature. On this model extra melt costs no conversion: the level falls until all feed evaporates. This is not a design rule: a real melt leaves residue, which nothing removes when no melt flows out, "
    "and residue, char and heat supply are not in the model.\n"
    "- **Another temperature or pressure needs its own $L_c$.** The paper prints 28 for 430 °C and says that it can be estimated from the boiling points of alkanes and alkenes (p. 1959). "
    "At 430 °C and a given `k` the holdup for 95 % would be <<a1:.1f>>, <<b1:.1f>> and <<c1:.1f>> min for $L$ = 25, 29 and 33. A constant fitted with one $L$ belongs to that $L$.\n"
    "- **The tank functions count no side groups and one kind of bond.**\n"
    "- **Do not use Table 5 in a first-order law** (R5).\n"
    "- **Related pages:** `A2.8` treats a mixed reactor for a power-law rate of one component, where the state of mixing matters; here the balance is linear in the chains, so it does not, and what differs from the batch is the "
    "chain lengths in the melt, which the weighted area accounts for. `J5.7` solves the balance over chain lengths for growth, this page for breaking. `B3.9` (competing paths in wood pyrolysis), `C1.5` (reporting $k_0$ and $E$), "
    "`C2.19` and `C2.28` (other printed rate constants tested against their own papers).",
    n=len(B["_age"][0]), a=B["r2_area_min"], x=C0.target, m=B["r2_melt_min"], T=C0.T, lo=B["r6_area_harmon_lo"], hi=B["r6_area_harmon_hi"],
    s60=M.STOPS[0], s75=M.STOPS[1], s90=M.STOPS[2], v60=B["r2_stop_60_min"], v75=B["r2_stop_75_min"], v90=B["r2_stop_90_min"],
    tt=B["r2_tau_h"], cs=B["r2_conv_mean_stay"], po=C0.power_order, pr=B["r6_area_power"],
    **{n_: M.tank_size(0.95, K, L) / 60 for n_, L in (("a1", 25), ("b1", 29), ("c1", 33))})

# %% [markdown]
# ## References
#
# Westerhout, R. W. J., Waanders, J., Kuipers, J. A. M. and van Swaaij, W. P. M. (1997). Ind. Eng. Chem. Res. 36(6), 1955-1964, doi 10.1021/ie960501m.
#
# Harmon, R. E., SriBala, G., Broadbelt, L. J. and Burnham, A. K. (2021). Energy & Fuels 35, 6765-6775, doi 10.1021/acs.energyfuels.1c00342: Eqs. 1 to 3 and 6, Tables 1 and 2.
#
# Not consulted: Simha and Wall (1952) and Budrugeac, as cited by Harmon et al.; the literature sets of Table 1, as listed by Westerhout et al.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
SAYS = {   # numbers typed in the text, title block, README, meta.yaml and models.yaml
    "r2_melt_min": ["21"], "r2_short_rate": ["40 %"], "r2_short_first": ["35 %"], "r3_spread_two_digits": ["940"], "r3_unflagged_two_digits": ["210"]}
for _name, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _name)
claims.report();   # the semicolon keeps the notebook from echoing the payload

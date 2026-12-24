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
# title: "Westerhout et al. (1997): polyethene pyrolysis, and why a batch curve does not size a stirred tank"
# description: "Random chain breaking with evaporation of short fragments, the model Westerhout et al. fitted to polyethene, solved as a balance over chain lengths in a batch and in a stirred tank. At 430 °C and 95 % conversion the tank must hold 21 minutes of feed as melt; the batch rate or a first-order law matched at 70 to 90 % asks for 35 to 40 % less, and a tank of that size converts about half."
# categories: [sec:C, struct:S1, struct:S11, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # Westerhout et al. (1997): polyethene pyrolysis, and why a batch curve does not size a stirred tank
#
# **Catalog ID:** `C2.27` · **Structures:** `S1`, `S11` · **Tier:** T1
#
# Heated to 400 to 450 °C without oxygen, molten polyethene breaks into shorter and shorter chains, and the short
# ones evaporate. Westerhout et al. measured how fast in small batches and fitted a model of random chain breaking.
# This page solves that model for a batch and for a stirred tank that is fed continuously (the page's own case), and
# asks whether the batch curve is enough to size the tank.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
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
# loss of mass therefore starts slowly, passes a maximum, and only at high conversion looks like a first-order reaction.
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
# for limiting cases of the model of Simha and Wall (p. 1956). Harmon et al. (2021) print the closed form for one starting length and
# credit it to Simha and Wall (Eq. 1, p. 6766); the bracket there lacks "$1 + x$". Eq. (B) is worked out on this page from (A); no search
# for the two-step form in the older literature was made.
#
# **Stirred tank (the page's own case).** Feed $F$ (mass per time) enters a well-mixed melt of mass $M$; melt leaves at $W$ and vapour
# leaves at once. With $\tau = M/W$ and $Y = (L-1)k\tau$ the steady balance is linear in the chains, so its solution is the average of (B)
# over exponentially distributed ages; for long chains
#
# $$1-\xi = \frac{L}{1+Y} - \frac{L-1}{1+YL/(L-1)}. \tag{C}$$
#
# **Three quantities that are easily confused:**
#
# | quantity | meaning | symbol |
# |---|---|---|
# | batch time | time a charge needs to reach the conversion | $t$ |
# | residence time of the melt that leaves | melt in the tank over melt outflow | $\tau = M/W$ |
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
# $L_c$ depends on temperature and pressure (p. 1959) and is printed for 430 °C only. No measured tank tests any of this.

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
# and R6. The conversion curves exist only as figures. Points of Figs. 6, 9, 10 and 11 were digitised from the **drawn
# model curves** of the paper, and three markers from Fig. 1; none of them is a measurement. The measured curve of Fig. 6 was not digitised.
# The check values were computed by a separate script, not by the page.

# %%
for f in ["westerhout-1997-tables-1-2-3.csv", "westerhout-1997-tables-4-5.csv", "harmon-2021-tables-1-2.csv",
          "westerhout-1997-fig1.csv", "westerhout-1997-fig6-9-10-11.csv", "check_values.csv"]:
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
say("**On the chain-breaking model that Westerhout et al. (1997) fitted to polyethene, a stirred tank sized from the batch curve converts about half of "
    "the feed where 95 % was asked.** In this model the bonds of long carbon chains break at random, pieces of up to 28 carbon atoms evaporate at "
    "once and nothing solid remains; with the constants for high-density polyethene at 430 °C a well-mixed tank must then hold <<m:.0f>> minutes of feed as "
    "melt to convert 95 %. Conversion divided by the batch rate per amount of melt, taken at 95 %, gives <<r:.1f>> minutes, and a tank with that much melt "
    "converts <<xr:.0%>>; the first-order law that fits the batch at high conversion leads to <<xf:.0%>>. The reason is that conversion does not fix the "
    "melt: at equal conversion a tank holds more long, freshly fed chains than a batch, so the chain lengths have to be balanced. No measured "
    "tank tests this, and the constants matter as much: with other published fits for this polymer the correctly sized tank also misses 95 %, in the worst case by as much.",
    m=B["r2_melt_min"], r=B["r2_rate_min"], xr=B["r2_conv_rate"], xf=B["r2_conv_first"])

# %% [markdown]
# ### R1. Chain breaking in closed form

# %%
_g, _o = B["_fig11"]
_X11, _r11, _e11 = D.curve("fig11_k2_0_HDPE")
_X10, _r10, _ = D.curve("fig10_500_PP")
fig, ax = plt.subplots(figsize=(6.6, 4.2))
xx = np.linspace(0.02, 0.96, 120)
ax.plot(xx, [1e3 * (C0.L - 1) * K * M.rate_batch(M.y_batch(x)) for x in xx], "C0", label="Eq. (B), HDPE, L = 29")
ax.plot(_X11, 1e3 * _r11, "o", color="C0", mfc="none", label="Fig. 11, curve k2 = 0")
_pp = M.SideGroupLaw(1)
ax.plot(xx, [1e3 * _pp.rate_at(x) * M.bond_constant(D, "PP1", 703.0) for x in xx], "C3--", label="polypropene, side groups counted")
ax.plot(_X10, 1e3 * _r10, "s", color="C3", mfc="none", label="Fig. 10, 500 methyl groups")
_top, _bot = D.curve("fig9_band_top"), D.curve("fig9_band_bottom")
ax.vlines(_top[0], 1e3 * _bot[1], 1e3 * _top[1], color="0.4", lw=3, label="Fig. 9, band of four curves")
ax.set(xlabel="conversion", ylabel="conversion rate, 1e-3 1/s", ylim=(0, 1.75), title="430 °C: curves of the paper (markers, DIGITISED), here (lines)")
ax.legend(fontsize=8)
plt.show()
say("**The balance and the closed form agree.** The pymrm march over 1972 chain lengths ends within <<g:.1e>> of Eq. (B) with 400 steps ($y$ = 1, 2, 4), and its error falls with "
    "order <<a:.2f>> to <<b:.2f>>. The steady tank agrees to round-off.\n\n"
    "**Which piece is the last to evaporate?** The paper says \"less than a certain length\" on p. 1959 and \"largest molecule which can evaporate\" on p. 1963. "
    "With 28 atoms still evaporating ($L$ = 29) Eq. (B) redraws the curve $k_2 = 0$ of Fig. 11 within <<f:.1%>> at all <<n:d>> digitised points; with $L$ = 28 it "
    "misses each of them by <<o:.1%>> or more. The closed form lies <<lo:.1%>> to <<hi:.1%>> below the band of Fig. 9, "
    "which the paper draws for four starting weights including the same standard case; the range covers both edges. The paper averages several random runs (p. 1959); why the two figures differ is not established. "
    "With $L$ = 28 instead of 29 the tank of R2 is <<s:.1%>> larger; the shortages below hardly change.\n\n"
    "**Side groups.** For polypropene, with one methyl group on every second atom counted in the length, the same law follows the curve of Fig. 10 within <<p:.0%>>, "
    "with the largest gap near 70 % conversion.\n\n"
    "**A slip in the reprint.** At time zero the equation as printed by Harmon et al. (Eq. 1, p. 6766) gives a melt fraction of <<h:.1f>> for chains of 20 000 atoms; with \"$1 + x$\" in the "
    "bracket it gives 1 and equals Eq. (B).",
    g=B["r1_route_gap"], a=B["r1_order_min"], b=B["r1_order_max"], f=B["r1_fig11_L29"], o=B["r1_fig11_L28"], n=len(_g), s=M.tank_size(0.95, K, 28) / M.tank_size(0.95, K, 29) - 1, lo=B["r1_fig9_min"],
    hi=B["r1_fig9_max"], p=B["r1_fig10_max"], h=B["r1_harmon_eq1_x0"])

# %% [markdown]
# ### R2. The stirred tank
#
# Two ways to size the tank without following the chains, both the page's own choice of what a designer might do with a batch curve:
#
# - **Batch rate.** Read the batch rate at 95 % conversion, per amount of melt left, and divide the conversion by it. This is the usual design
#   equation of a mixed tank and is exact when the rate depends on conversion alone.
# - **First-order law.** Fit $k_1$ to the batch between 70 and 90 %, where the paper fits it, and use $M/F = \xi/k_1$.

# %%
_d = B["_D"][29]
say("| HDPE, 430 °C, long chains, $L$ = 29 | melt holdup $M/F$, min of feed | too small by | a tank with that holdup converts | residence time of the melt that leaves, at 95 %, h |\n"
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
print("Tank with fixed melt holdup and overflow, marched with pymrm to steady state (feed chains of 2000 atoms)")
print("holdup from          start        conversion   Eq. (C), 2000 atoms   Eq. (C), long chains   melt held / asked   largest change per y   steps")
_n = {"theta_rate": "batch rate", "theta_first": "first-order law", "theta": "balance"}
for key, start, x, xe, xl, melt, change, steps in B["_rows"]:
    print(f"{_n[key]:20s} {start:11s} {x:10.6f} {xe:16.6f} {xl:22.6f} {melt:20.6f} {'below 1e-10':>20s} {steps:9d}")
say("**The tank run in time gives the same answer.** The holdup is kept fixed, the overflow follows from the balance, and nothing about the outcome is prescribed. From two "
    "different starts each tank ends at the conversion of the closed form within 1e-9 (here <<g:.0e>>); the run stops when no unknown changes by more than $10^{-10}$ of the largest per unit of $y$ (here <<c:.0e>>). "
    "The dashed red line shows the mechanism. The tank sized with the batch rate and filled with batch melt of 95 % conversion does start at <<s:.0%>>. Then fresh long chains come in, the melt "
    "changes, and the conversion falls to <<e:.0%>>. Chains of 2000 atoms instead of long ones raise the conversions by less than <<f:.2f>>.",
    g=B["r2_march_gap"], c=B["r2_march_change"], s=B["r2_start_rate"], e=B["_rows"][0][2], f=np.ceil(100 * B["r2_finite_gap"]) / 100)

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
say("**Why the batch curve misleads.** On this model the melt loses mass at the rate $k\\,L(L-1)/\\bar N$ per amount of melt, with $\\bar N$ the number-average length of the chains in it. "
    "At 95 % conversion the batch melt is down to <<nb:.1f>> atoms on average, the tank melt to <<nt:.1f>>, because feed keeps arriving. The ratio of the two "
    "lengths is the ratio of the two holdups. Chains longer than 100 atoms make up <<lt:.0%>> of the tank melt and less than 0.01 % of the batch melt (feed of 2000 atoms). "
    "Harmon et al. (p. 6766) already read the deviation from a first-order curve as \"a measure of the change in reactivity of the remaining material\"; "
    "a tank has a different remaining material.",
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

# %%
print("Tank sized with the printed first-order constant (Table 4) over tank sized with the printed bond constant (Table 5), 95 %")
print("            400 C    430 C    450 C    largest value that rounding of k0 and E allows")
for p in ("HDPE", "LDPE1", "LDPE2"):
    print(f"  {p:6s} " + " ".join(f"{B['_pair'][p, t]:8.3f}" for t in M.SPREAD_T) + "   " + " ".join(f"{B['_corner'][p, t]:7.3f}" for t in M.SPREAD_T))
say("**With the printed constants of both tables** the sign is the same: the first-order constants of Table 4 give a smaller tank than the bond constants of Table 5 in <<n:d>> of 9 cases, "
    "by <<a:.1%>> to <<b:.1%>>. The effect is smaller than above because Table 4 is slower than a first-order fit to the chain-breaking curve (R5). The tables print few "
    "digits: at the least favourable rounding of $k_0$ and $E$, <<c:d>> of the 9 stay below 1.",
    n=B["r2_pairs_below"], a=1 - B["r2_pairs_max"], b=1 - B["r2_pairs_min"], c=B["r2_pairs_corner"])

# %% [markdown]
# ### R5. Table 5 counts bonds, Table 4 counts mass
#
# The two tables of the paper list constants of different things, both in s⁻¹. A bond constant multiplies the number of bonds; the loss of mass per
# broken bond depends on how many carbon atoms leave with a piece.

# %%
say("| polymer | $k_1/k$ printed (Tables 4, 5; 703 K) | $k_1/k$ from chain breaking, 70 to 90 % | printed over predicted |\n|---|---|---|---|\n"
    + "\n".join(fill("| <<p>> | <<a:.1f>> | <<b:.1f>> | <<c:.2f>> |", p=p, a=B["_printed"][p], b=B["_pred"][M.SIDE[p]], c=B["_ratio"][p]) for p in M.SIDE))
say("The order of the printed ratios follows the count of side groups. All six are lower than predicted, by factors of <<a:.2f>> to <<b:.2f>> at 703 K; the cause is not established. "
    "The printed activation energies of the two tables differ, so the ratio changes with temperature. For polystyrene 703 K lies above the range of its experiments, which end at 400 °C (p. 1960). In Fig. 6 (one run at 440 °C, the two drawn model curves digitised) the "
    "same ratio of a first-order constant to $(L-1)k$ is <<f:.2f>>; chain breaking gives <<g:.2f>>.\n\n"
    "**For reuse:** a constant of Table 5 put into a first-order law is wrong by a factor of <<lo:.1f>> to <<hi:.1f>> for polyethene and polypropene.",
    a=B["r5_ratio_min"], b=B["r5_ratio_max"], f=B["r5_fig6"], g=M.slope(0.7, 0.9), lo=min(B["_printed"][p] for p in list(M.SIDE)[:5]), hi=max(B["_printed"].values()))

# %% [markdown]
# ### R6. How much the constants matter
#
# Harmon et al. (2021) print seven fits of one other rate law (their Eq. 6, single reaction) to other samples of HDPE: three to temperature ramps of one sample (Table 1) and four to
# isothermal and ramped runs of Budrugeac (Table 2). Three of them are followed here in the claims; all seven are in the table.
# Each is turned into a bond constant with the same 70 to 90 % window (CHOSEN), and the
# tank of R2 is then run with it.

# %%
_H = B["_H"]
_mark = {v: "*" for v in M.HARMON3.values()}
say("| fit for HDPE, 430 °C | batch, min to 95 % | first-order constant 70 to 90 %, over Table 4 | tank for 95 %, min of feed | what the <<m:.1f>> min tank of R2 converts |\n|---|---|---|---|---|\n"
    "| Table 5, chain breaking (R2) | <<b:.1f>> | <<t5:.2f>> | <<m:.1f>> | 95 % |\n"
    "| Table 4, first-order law | <<f:.1f>> | 1 | <<s4:.1f>> | <<x4:.0%>> |\n"
    + "\n".join(fill("| Harmon, Table <<t:d>>, <<n>><<s>> | <<b:.1f>> | <<r:.2f>> | <<z:.1f>> | <<x:.0%>> |", t=t, n=n, s=_mark.get((t, n), ""), b=h["t95"] / 60, r=h["over_T4"],
                     z=UNIT * h["size"], x=h["conv"]) for (t, n), h in _H.items())
    + "\n\n\\* the three fits followed in the claims",
    m=B["r2_melt_min"], b=B["r2_batch_min"], t5=1 / B["_ratio"]["HDPE"], f=B["r6_first_HDPE"], s4=B["r6_size_T4"], x4=B["r6_conv_T4"])
say("**The correctly sized tank is only as good as its constant.** If one of the seven other fits holds for the polymer in the tank, the <<m:.0f>> min tank converts <<a:.1%>> to <<b:.1%>> instead of 95 %, and "
    "with the paper's own first-order constant (Table 4) <<x4:.0%>>. The tank asked for grows to between <<c:.1f>> and <<d:.1f>> min of feed. Harmon et al. themselves infer a variation of 2.3 times in "
    "time between polyethene samples (p. 6768). So the chain balance removes an error of the method, "
    "of <<sf:.0%>> to <<sr:.0%>> in size for these two rules, and leaves one of similar size in the constants. The two add up here: both rules are too small, and all seven fits ask for a larger tank.\n\n"
    "The three starred fits need <<h1:.0f>> to <<h2:.0f>> min in a batch, against <<b5:.0f>> with Table 5; matched on that time instead of on the window they ask for a tank of <<t1:.0f>> to <<t2:.0f>> min. "
    "The first-order constants of these three are <<q1:.2f>>, <<q2:.2f>> and <<q3:.2f>> times that of Table 4.",
    m=B["r2_melt_min"], a=B["r6_conv7_lo"], b=B["r6_conv7_hi"], x4=B["r6_conv_T4"], c=B["r6_size7_lo"], d=B["r6_size7_hi"], sf=B["r2_short_first"], sr=B["r2_short_rate"],
    h1=B["r6_t95_lo"], h2=B["r6_t95_hi"], b5=B["r2_batch_min"], t1=B["r6_size_t_lo"], t2=B["r6_size_t_hi"], q1=B["r6_harmon_T1opt"], q2=B["r6_harmon_T1con"], q3=B["r6_harmon_T2mopt"])
print("batch time to 95 % at 430 C, min:   Table 5 (chain breaking)   Table 4 (first order)")
for p in M.SIDE:
    print(f"  {p:6s} {B['_t5'][p] / 60:24.1f} {B['_t4'][p] / 60:26.1f}" + ("   extrapolated: the runs end at 400 C" if p == "PS" else ""))
say("**Other polymers, 430 °C, batch.** Low-density polyethene (LDPE) needs <<a:.0f>> to <<b:.0f>> min and polypropene (PP) <<c:.0f>> to <<d:.0f>> min for 95 %, over both tables and both samples. "
    "The first-order constants of the two LDPE samples are equal at <<tl:.0f>> K and <<rl:.1f>> times apart at 500 °C; the two PP samples at <<tp:.0f>> K and <<rp:.1f>> times. The paper has data to 450 °C for these "
    "(p. 1960) and points out that $k_0$ and $E$ compensate each other; `C1.5` shows how to report such a pair.",
    a=B["r6_LDPE_lo"], b=B["r6_LDPE_hi"], c=B["r6_PP_lo"], d=B["r6_PP_hi"], tl=B["r6_cross_LDPE"], rl=B["r6_ratio500_LDPE"], tp=B["r6_cross_PP"], rp=B["r6_ratio500_PP"])

# %% [markdown]
# ### R3. The first-order sets of Table 1

# %%
_k = B["_k"]
say("| set of Table 1 (order 1) | conversion, % | $k$ at 400 °C | 430 °C | 450 °C, 1/s |\n|---|---|---|---|---|\n"
    + "\n".join(fill("| <<l>><<f>> | <<x>> | <<a:.2e>> | <<b:.2e>> | <<c:.2e>> |", l=s["label"], f=" (b)" if n in B["_flagged"] else "", x=s["X_range"] or "not given",
                     a=_k[673.0][n], b=_k[703.0][n], c=_k[723.0][n]) for n, s in D.sets.items())
    + "\n| **largest over smallest** | | <<a:.0f>> | <<b:.0f>> | <<c:.0f>> |\n\n(b) footnote of the table: \"Possible mass and heat transfer limitations during experiment.\"",
    a=B["r3_spread_673"], b=B["r3_spread_703"], c=B["r3_spread_723"])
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
# integration in time and an average over exit ages.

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
# whose chains all have $L$ atoms is the case in which a batch curve does size a tank: every break then sends the whole chain to the gas, the kinetics are first order, and
# both rules are exact.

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
    ("r1_fig11_L29", "bound", dict(max=0.01, basis=CH, note="DIGITISED Fig. 11, k2 = 0, 8 points")),
    ("r1_fig11_L28", "bound", dict(min=0.01, basis=CH, note="smallest gap with L = 28, same points")),
    ("r1_fig10_max", "value", V(1e-5)), ("r1_fig9_min", "value", V(1e-5)), ("r1_fig9_max", "value", V(1e-5)),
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
    ("r2_conv_rate_80", "value", V()), ("r2_conv_first_80", "value", V()), ("r2_conv_rate_99", "value", V()), ("r2_conv_first_99", "value", V()),
    ("r2_sqrt_gap", "value", V(1e-5)),
    ("r2_direct_gap", "bound", dict(max=1e-10, basis="tolerance", note="quadratic against root search")),
    ("r2_limit_gap", "bound", dict(max=1e-10, basis="tolerance", note="pymrm balance without overflow against the limit")),
    ("r2_march_gap", "bound", dict(max=1e-9, basis="tolerance", note="fixed-holdup march against Eq. (C), 2000 atoms, 6 runs")),
    ("r2_march_change", "bound", dict(max=1e-10, basis="tolerance", note="steady-state criterion")),
    ("r2_march_melt", "bound", dict(max=1e-10, basis="identity", note="melt held over melt asked, minus 1")),
    ("r2_start_rate", "value", V(1e-5)), ("r2_finite_gap", "value", V(1e-5)), ("r2_long_tank", "value", V(1e-5)),
    ("r2_long_batch", "bound", dict(max=1e-4, basis=CH, note="share of batch melt above 100 atoms at 95 %")),
    ("r2_pairs_below", "exact", dict(margin=B["_pairs_margin"], min_margin=1e-3, note="of 9 printed pairs, Table 4 over Table 5")),
    ("r2_pairs_min", "value", V()), ("r2_pairs_max", "bound", dict(max=1.0, basis=CH, note="largest of the 9 printed pairs; rounding can lift it above 1")),
    ("r2_pairs_corner", "exact", dict(margin=B["_corner_margin"], min_margin=1e-4, note="of 9, below 1 at the least favourable rounding")),
    ("r5_ratio_min", "bound", dict(min=0.6, max=0.9, basis=CH, note="printed over predicted k1/k, 703 K")),
    ("r5_ratio_max", "bound", dict(min=0.6, max=0.9, basis=CH, note="printed over predicted k1/k, 703 K")),
    ("r5_fig6", "value", V()),
    ("r6_harmon_T1opt", "bound", dict(min=0.8, max=1.25, basis=CH, note="constant 70 to 90 % over Table 4, HDPE")),
    ("r6_harmon_T1con", "bound", dict(min=0.8, max=1.25, basis=CH, note="constant 70 to 90 % over Table 4, HDPE")),
    ("r6_harmon_T2mopt", "bound", dict(min=0.8, max=1.25, basis=CH, note="constant 70 to 90 % over Table 4, HDPE")),
    *[(n, "value", V()) for n in ("r6_first_HDPE", "r6_t95_lo", "r6_t95_hi", "r6_size_lo", "r6_size_hi", "r6_size_t_lo", "r6_size_t_hi", "r6_conv_lo", "r6_conv_hi",
                                  "r6_size7_lo", "r6_size7_hi", "r6_conv7_lo", "r6_conv7_hi", "r6_size_T4", "r6_conv_T4", "r6_LDPE_lo", "r6_LDPE_hi", "r6_PP_lo", "r6_PP_hi")],
    ("r6_cross_LDPE", "value", V()), ("r6_cross_PP", "value", V()), ("r6_ratio500_LDPE", "value", V()), ("r6_ratio500_PP", "value", V()),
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
ROWS = [  # (label, configuration, studies rerun)
    ("1.99 instead of 2 pieces per break (chain-length balance only)", replace(C0, daughters=1.99, ladder=(400,)), ("march", "routes", "holdup", "reuse")),
    ("backward Euler instead of SDIRK", replace(C0, scheme="euler"), ("march",)),
    ("weight average of the feed instead of number average", replace(C0, average="weight"), ("routes",)),
    ("pieces of 28 atoms do not evaporate (L = 28 for 29)", replace(C0, fig_L=28), ("figs",)),
    ("the rejected reading of Fig. 11 replaced by L = 29", replace(C0, fig_L_other=29), ("figs",)),
    ("side groups of PP and PS not counted", replace(C0, side_groups=False), ("figs", "constants")),
    ("Harmon Eq. 1 with 1 + x", replace(C0, harmon_one=True), ("figs",)),
    ("703.15 K instead of 703 K", replace(C0, T=703.15), ("design", "constants")),
    ("L = 28 in the design", replace(C0, L=28), ("design", "targets", "constants")),
    ("first-order law fitted from 0 to 95 %", replace(C0, window=(0.0, 0.95)), ("design", "targets")),
    ("feed chains of L atoms (first-order kinetics)", replace(C0, feed_rel=1.0), ("design", "targets")),
    ("feed chains of 2 L atoms", replace(C0, feed_rel=2.0), ("design",)),
    ("undersized tank keeps the melt residence time, not the melt", replace(C0, held="tau"), ("design", "targets")),
    ("80 % conversion asked instead of 95 %", replace(C0, target=0.80), ("design",)),
    ("holdup 5 % low instead of 10 %", replace(C0, holdup_change=0.05), ("design",)),
    ("direct formula with L + 1", replace(C0, direct_shift=1), ("targets",)),
    ("march stopped at a change of 0.1", replace(C0, stop_early=0.1), ("holdup",)),
    ("feed of 1000 atoms in the march", replace(C0, N=1000), ("holdup",)),
    ("batch melt taken at 80 % conversion", replace(C0, target=0.80), ("holdup",)),
    ("printed pairs compared in a batch", replace(C0, printed_in="batch"), ("constants",)),
    ("Tables 4 and 5 compared at 673 K", replace(C0, T=673.0), ("constants",)),
    ("exponents m and n of Harmon Eq. 6 swapped", replace(C0, swap_mn=True), ("constants",)),
    ("Table 1 without the LDPE set in nitrogen", replace(C0, drop_set="UrzLDN2"), ("table1",)),
    ("activation energies of Table 1 2 % high", replace(C0, e_factor=1.02), ("table1",)),
    ("crossings and 500 °C ratios from Table 5", replace(C0, cross_from="bond"), ("constants",)),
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
_first, _tau = "feed chains of L atoms (first-order kinetics)", "undersized tank keeps the melt residence time, not the melt"
say("**Two rows worth reading.** With feed chains of $L$ atoms both rules size the tank correctly: the shortages become 0 (here <<a:.0e>> and <<b:.0e>>). "
    "And if the undersized tanks are given the residence time of the leaving melt instead of the melt itself, they seem to convert <<c:.1%>> and <<d:.1%>>: "
    "the shortfall looks harmless when the wrong quantity is held fixed.",
    a=_row[_first, "r2_short_rate"], b=_row[_first, "r2_short_first"], c=_row[_tau, "r2_conv_rate"], d=_row[_tau, "r2_conv_first"])

# %% [markdown]
# **What the page does not claim.** That anybody sized a tank with these two rules, or that they are the paper's. That chain breaking is the true
# mechanism: the paper reports that the rate maximum it predicts "could not always be observed clearly in the experiments" (p. 1961). That another rate law gives the same shortage: with a rate that depends on
# conversion alone the first rule would be exact. That agreement with Fig. 11 tests the model against data: the figure is a calculation of the paper. Anything about polystyrene at 430 °C or polyethene at 500 °C as a measurement.

# %% [markdown]
# ## What pymrm adds
#
# A second and a third route, not the result itself. `NumJac` and `newton` solve the balance over 1972 chain lengths in a batch, in a steady tank and in a tank with fixed
# melt holdup; the last one shows without the closed form that the undersized tanks end at about half. `checks` measures the order in time, checks the Jacobian and finds the roots.
# The sizes themselves need only Eqs. (B) and (C). The paper has no stirred tank; that case, the two-step form with the number average of the feed, and the comparison of the design rules are worked out on
# this page. The general principle, that a batch curve alone does not fix a mixed reactor when the kinetics are not first order, is not new; `A2.8` treats it for a power-law rate.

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
say("- **Size on the melt holdup, not on the residence time of the melt that leaves.** `tank_size(X, k, L, Nn)` gives the holdup in seconds of feed for a bond constant `k` in 1/s; "
    "`conversion_at_holdup(theta, L, Nn)` gives the conversion of an existing tank, with $\\theta = (L-1)k\\,M/F$. Both stop with an error on the inputs listed above. "
    "For a mixture of chain lengths `Nn` is the number average, not the weight average.\n"
    "- **Leave room for the constant.** Run your tank with the slowest constant that you cannot exclude (R6), at your own temperature. A tank with too much melt is the safe side on this model: its level falls and all feed evaporates.\n"
    "- **Another temperature or pressure needs its own $L_c$.** The paper prints 28 for 430 °C and says that it can be estimated from the boiling points of alkanes and alkenes (p. 1959). "
    "At 430 °C and a given `k` the holdup for 95 % would be <<a:.1f>>, <<b:.1f>> and <<c:.1f>> min for $L$ = 25, 29 and 33. A constant fitted with one $L$ belongs to that $L$.\n"
    "- **For polypropene and polystyrene** `SideGroupLaw` gives the batch (R1, R5). The tank functions here count no side groups.\n"
    "- **Do not use Table 5 in a first-order law** (R5).\n"
    "- **Related pages:** `A2.8` treats a mixed reactor for a power-law rate of one component, where the state of mixing matters; here the balance is linear in the chains, so it does not, and what differs from the batch is the "
    "chain lengths in the melt. `J5.7` solves the balance over chain lengths for growth, this page for breaking. `B3.9` (competing paths in wood pyrolysis), `C1.5` (reporting $k_0$ and $E$), "
    "`C2.19` and `C2.28` (other printed rate constants tested against their own papers).",
    **{n: M.tank_size(0.95, K, L) / 60 for n, L in (("a", 25), ("b", 29), ("c", 33))})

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

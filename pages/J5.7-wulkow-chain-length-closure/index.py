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
# title: "Wulkow (1996): why the weight average hardly depends on the moment closure"
# description: "Radical polymerisation with transfer to polymer, as moment equations and as full chain-length distributions: the weight average from Wulkow's equations hardly changes when the closing relation of Hulburt and Katz is multiplied by 0, 2 or 10; the longest chains show what the relation misses."
# categories: [sec:J, struct:S11, struct:S1, tier:T2, data:tier2]
# date: 2026-12-24
# ---
#
# # Wulkow (1996): why the weight average hardly depends on the moment closure
#
# **Catalog ID:** `J5.7` · **Structures:** `S11`, `S1` · **Tier:** T2
#
# When growing polymer chains attack finished ones, the balance for the second moment of the finished chains asks for the third;
# Wulkow (1996) takes it from a relation of Hulburt and Katz (1964) and finds a weight average of 3081, against 3188 from his solver for
# the full distribution, "so in this case the closing relation works". **Solved again from his equations, the weight average hardly depends
# on that relation: multiplied by 0 or by 10, it changes the result by less than 0.05 %. The attack turns a growing chain into a finished
# one and the reverse without changing a length, so the third moment cancels from the second-moment balance over all chains and comes back
# only through the growing chains, which hold a very small share of that moment.** Write that balance over all chains, neglect the growing
# chains' share of the second moment, and the weight average needs no closing relation. This holds for an attack proportional to the chain length, a
# termination coefficient that does not depend on it, and weak branching (`kl = 0.5`; rate of initiation inferred); the relation itself is
# poor, its z-average is 39 % too low.
#
# Three limits belong to it (R2). The insensitivity is lost as the second moment approaches its divergence (for these constants between `kl = 1` and `1.345`,
# where it diverges within the batch once the growing chains' share is dropped). The argument stops when the rate of attack rises faster than
# the first power of the chain length. And the third moment supplied must not run away from the true one: ten times the relation supplies
# 6 to 10 times the true value and does no harm, but a run fed with ten times its own third moment drives its own growth and passes through a
# state without physical meaning (more squared length in the growing chains than in all chains). Wulkow's own two averages differ by 3.5 %;
# in the page's equations the relation changes the weight average by only 0.002 %, so it does not explain that gap.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J5.7-wulkow-chain-length-closure"  # equals the page directory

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
# Imports. pymrm (in model.py): the operators in the chain length, newton and checks. SciPy: the moment equations.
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


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def fill(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", fill, text)))

# %% [markdown]
# ## Background
#
# A polymer is a mixture of chains of very different length $s$, and its properties depend on the averages
# $P_n = \mu_1/\mu_0$, $P_w = \mu_2/\mu_1$ and $P_z = \mu_3/\mu_2$ of the moments $\mu_k = \sum_s s^k D_s$. Equations for the moments are cheap, but some
# reaction steps couple a moment to the next higher one. Transfer to polymer is such a step: Table 1 of the paper (p. 397) answers "no" under "Closed
# moments". A growing chain takes a hydrogen atom from a finished chain, stops, and the finished chain grows on (a long branch).
#
# Wulkow solves for all chain lengths with an adaptive Galerkin method. One of his examples compares this with moment equations closed by
# the relation of Hulburt and Katz: "the deviations between both results are not large, so in *this* case the closing relation works" (p. 414).
# The page rebuilds the example and asks why it works, and for which averages.
#
# Hulburt and Katz (1964) obtained the relation (their Eq. 3.14, p. 563) from the leading term of a Laguerre series, which is a gamma distribution. They offer
# it as a check: compute the third moment from its own balance as well and confront the two (p. 564). `J2.1` treats that check for a population balance of growing particles.
# Moments for this kind of branching are older than the paper: Ray (1972, p. 50) credits Beasley, and Bamford and Tompa, whose papers were not read here. Ray also lists later workers (p. 50) and credits Bamford and Tompa with a Laguerre series for chain-length distributions (p. 27).

# %% [markdown]
# ## The published model
#
# Eq. 12 (p. 411), with growing chains $P_s$ and finished (dead) chains $D_s$:
#
# | step | reaction | rate coefficient |
# |---|---|---|
# | initiation | $I + M \to P_1$ | $k_s$ |
# | propagation | $P_s + M \to P_{s+1}$ | $k_p$ |
# | combination | $P_s + P_r \to D_{s+r}$ | $k_{tc}$ |
# | disproportionation | $P_s + P_r \to D_s + D_r$ | $k_{td}$ |
# | transfer to polymer | $P_s + D_r \to D_s + P_r$ | $k_l\, r$ |
# | transfer to monomer | $P_s + M \to D_s + P_1$ | $k_f$ |
#
# The balances of p. 412, with $L_0 = \sum_r P_r$ and the rate of initiation $R_i$:
#
# $$\frac{dP_s}{dt} = -k_p M (P_s - P_{s-1}) - k_f M P_s - k_t L_0 P_s - k_l P_s \sum_r r D_r + k_l s D_s L_0 + \delta_{s1}(R_i + k_f M L_0)$$
#
# $$\frac{dD_s}{dt} = k_f M P_s + k_{td} L_0 P_s + \tfrac12 k_{tc} \sum_{r=1}^{s-1} P_r P_{s-r} + k_l P_s \sum_r r D_r - k_l s D_s L_0$$
#
# together with $dI/dt = -R_i$ and $dM/dt = -R_i - (k_p + k_f) M L_0$. The closing relation (p. 414) is
# $\mu_3 = \mu_2 (2\mu_2\mu_0 - \mu_1^2)/(\mu_1\mu_0)$, so its own z-average is $2P_w - P_n$ (an identity).
#
# In the code: `Kinetics` holds the constants, `solve_moments` the moments $l_k$ of the growing chains and $T_k$ of **all** chains, `Closure` the source of $\mu_3$, and
# `ChainLengthModel` the full distributions.

# %% [markdown]
# ## Parameters and assumptions
#
# All constants are printed on pp. 412 and 413. The paper prints units for the time only; no result depends on the unit of concentration.
#
# | symbol | value | | symbol | value |
# |---|---|---|---|---|
# | $I(0)$, $M(0)$ | 0.01, 10 | | $k_t$ | $3\cdot10^7$ |
# | $k_s$ | $10^{-4}$ | | $k_{tc}$, $k_{td}$ | $\tfrac23 k_t$, $\tfrac13 k_t$ |
# | $k_p$ | 200 | | gel effect | $k_t = k_{t,0}\exp(-X_M)$ |
# | $k_f$ | 0.01 | | termination run | $k_t = 5\cdot10^8/(s+r)^{0.4}$ |
# | $k_l$ (transfer runs) | 0.5 | | end of the batch | 150 000 s |
#
# Choices of the page, each labelled **CHOSEN** or **inferred**:
#
# - **Rate of initiation $R_i = k_s I$, inferred.** The paper prints $k_s I M$; R1 compares both with the printed results.
# - $k_{t,0} = 3\cdot10^7$ in the gel-effect run (the paper does not print it separately). $X_M$ is the monomer conversion.
# - An average of Table 3 is "met" within 2.5 %. The number is the global tolerance of the paper's runs (p. 411); its norm is not printed, so its use here is CHOSEN.
# - Grid in the chain length, time steps and the reading of the peak: see the implementation.

# %%
print("constants of the basic run:", M.BASIC)
print("runs of Table 3:", ", ".join(M.RUNS), "and the closing relation")

# %% [markdown]
# ## The data
#
# Table 3 (p. 413) is transcribed as printed. The curves of Fig. 4 and the peak heights of Figs. 5 to 7 are **DIGITISED** model curves of the paper; no
# verdict rests on them. There are no measurements. Two further files hold values computed by other scripts, without pymrm and without the page's code: the check values,
# and averages from direct solves of every size class. Both files are stored; this notebook does not run those solves. Fig. 8 of the paper
# shows no result of this example and is not used.

# %%
table = load_data("wulkow-1996-table3.csv", page=PAGE)
fig4 = load_data("wulkow-1996-fig4.csv", page=PAGE)
peaks = load_data("wulkow-1996-fig5-7-peaks.csv", page=PAGE)
sizes = load_data("size-class-values.csv", page=PAGE)
checks = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
print(cite_data(load_meta("wulkow-1996-table3.csv", page=PAGE)))
print(table.to_string(index=False))
DATA = {"table3": table, "fig4": fig4, "peaks": peaks,
        "direct": {**sizes.set_index("name")["value"].to_dict(), "transfer_Pw": checks["d_transfer_Pw"]}}

# %% [markdown]
# ## PyMRM implementation
#
# **Moments.** Eleven ODEs (SciPy, BDF): $I$, $M$, the moments of order 0 to 3 of the growing chains and of order 0 to 4 of all chains. The free
# run takes $\mu_3 = T_3 - l_3$ from the balances (the balance of $l_3$ takes $\mu_4 = T_4$); the closed run takes it from the relation. pymrm plays no part here.
#
# **Distributions.** The chain length is the coordinate of the pymrm operators.
#
# - Cells hold whole numbers of chain lengths, with faces at half-integers. The first ten cells hold one length each; then the last length of a cell grows by the factor
#   $q$ (rounded) up to $4\cdot10^5$ (CHOSEN). $q$ = 1.2, 1.1 and 1.05 give the three grids.
# - Summed over a cell, the propagation term is $k_p M$ times the difference of $P$ at the last length of the cell and of the cell below it. That value is the upwind value plus $(\text{width}-1)/2$ times the
#   gradient: `construct_convflux_upwind` and `construct_grad` under `construct_div`. On cells of one length this *is* the discrete equation, so short chains carry no error of a continuous chain length.
# - Left end $P_0 = 0$. Right end `{"outflow": True}`: the last cell holds practically no polymer (its share is printed under Validation), so the choice there does not matter.
# - Combination uses the fixed pivot of `J2.4`, which keeps the number and the mass of the chains.
# - $I$, $M$, $P$ and $D$ form one Newton system with the exact dense Jacobian. The unknowns are scaled: $P$ is about $10^{-9}$ and an unscaled step tolerance would accept anything. Growing chains are not taken as quasi-steady.
# - 100 L-stable two-stage time steps. Every stage asserts that Newton converged and that initiator and growing chains stay positive (down to round-off for a consumed initiator).
# The termination row with the rate $k_s I M$ uses 400 time steps and $q$ = 1.2 and 1.1 instead.
#
# **Reading of the peak, CHOSEN.** The cell values of $s^2 D_s$ carry a small scatter from the uneven integer cell widths, and a flat maximum turns that into an uncertain position; so the peak is read from a local fit
# (a cubic in $\ln s$ through the cells within 0.2 of the highest one, a parabola when there are fewer than five), for every run. The reading was chosen after comparison with the direct solve of all size classes, for the basic and the transfer run.
#
# **Check values.** Before any result, the page's functions must reproduce all rows of an independent table. The rows named `d_` come from a direct solve of every size class, without any moment equation: they
# test the distributions independently. All other rows come from moment equations like the page's own and guard the transcription only. The two rows `transfer_kl1_Pw` and `transfer_kl1_D` are defined
# with $\mu_3 = T_3$ (the growing share dropped) and are computed that way; every other value at `kl = 1` uses the full moments.

# %%
CHECK = assert_check_values(M.check_values(), page=PAGE)
for run in ("basic", "transfer"):
    print(f"{run:9s} deviation from the direct solve of all size classes: " + ", ".join(
        f"{k} {100 * CHECK[f'd_{run}_{k}']:+.2f} %" for k in ("Pn", "Pw", "Pz", "peak_s", "peak_s2D")))
B = M.run(M.Config(), list(M.STUDIES), DATA)
say("Largest number of Newton iterations in any stage of the three fine runs: <<n:d>>. The scatter of $s^2 D_s$ about a smooth curve is <<s:.1e>> (relative, rms, $q$ = 1.05, transfer run); "
    "reading the peak from the three highest cells instead would put it <<p:.1f>> % away from the direct solve.",
    n=int(max(M.grid(k, 1.05).result["iterations"] for k in (M.RUNS["Basic model"], M.RUNS["Transfer"], M.RUNS["Termination"]))),
    s=B["v_scatter"], p=100 * B["v_three_point"])

# %% [markdown]
# ## Results
#
# ### R1. The averages of Table 3
#
# The first four rows come from the paper's solver for the distributions, the last from moment equations with the closing relation. The page computes the
# termination row from its distributions (extrapolated in the grid) and the others from the moments.

# %%
def averages_table(tag):
    print(f"{'row of Table 3':<18}{'P_n printed':>12}{'computed':>10}{'dev %':>8}{'P_w printed':>13}{'computed':>10}{'dev %':>8}")
    for r in table.itertuples():
        (n, w), (dn, dw) = B[f"comp_{tag}"][r.example], B[f"dev_{tag}"][r.example]
        print(f"{r.example:<18}{r.Pn:>12d}{n:>10.1f}{100 * dn:>+8.2f}{r.Pw:>13d}{w:>10.1f}{100 * dw:>+8.2f}")


print("deviation = printed / computed - 1 in all tables of this page\n\nrate of initiation ks I (inferred)")
averages_table("ksI")
print("\nrate of initiation ks I M (as printed)")
averages_table("printed")
say("With the rate $k_s I$ and every printed constant unchanged, <<a:d>> of the 10 averages are met within 2.5 %; with the printed rate, <<b:d>> of 10. "
    "The two misses are $P_w$ of the termination run (<<t:+.1f>> %) and of the transfer run (<<f:+.1f>> %). For comparison, the paper's own $P_w$ of the basic run differs by "
    "<<o:.1f>> % between Table 3 (<<p:d>>) and the end of the DIGITISED curve in Fig. 4 (<<q:d>>). **Cause of the misses not established.** "
    "Only 7 of the 10 computed averages are independent: transfer to polymer changes neither the number nor the mass of the chains, so three rows share one computed $P_n$ (the paper notes this too, p. 414), and the last two rows share one computed $P_w$ to <<s:.3f>> %. The gel-effect row uses $\\exp(-X_M)$ "
    "from the text (p. 412); the $(1 - X_M)$ of its label in Table 3 gives a $P_w$ of <<g:.0f>> against the printed 2400.",
    a=B["r1_met_ksI"], b=B["r1_met_printed"], t=100 * B["r1_termination_dev"], f=100 * B["r1_transfer_dev"],
    o=100 * (table.Pw[0] / fig4.Pw.iloc[-1] - 1), p=int(table.Pw[0]), q=int(fig4.Pw.iloc[-1]),
    g=M.moments(replace(M.BASIC, gel="lin"))["Pw"], s=100 * B["r2_shift_x1"])
say("**The two last rows.** The solver's 3188 lies <<g:.1f>> % above the 3081 of the closing relation. In the page's equations the closing relation changes $P_w$ by <<c:.4f>> %; the rest of the gap is numerical "
    "or an unstated difference between the runs. For the rate $k_s I$ the solver's value is the one further from the computed <<w:.0f>>.",
    g=100 * B["r1_printed_gap"], c=100 * B["r2_shift_x1"], w=B["r2_Pw_free"])

# %% [markdown]
# **The rate of initiation.** There is a discrepancy between the printed rate $k_s I M$ and the printed results: the paper prints the factor $M$ consistently (pp. 395, 411 and 412), yet the results in Table 3 follow without it.
# The table below scores rates and constants on seven printed numbers: $P_n$ and $P_w$ of the basic, gel-effect and closing rows, and the conversion of "about 52%" (p. 412). The $P_w$ of the termination and transfer rows are left out: the first needs a full distribution for each set, and the second shares its computed value with the closing row, so no set can bring both closer than about half the gap between their two printed values. The changed constants come from a search done before this page; the page computes only their scores.

# %%
print(f"{'rate and constants':<46}{'worst of 7':>11}{'averages':>10}{'  P_w of Fig. 4, 20 to 100 ks':>30}{'conversion, 20 ks':>19}")
for k, v in B["rates"].items():
    print(f"{k:<46}{100 * v['worst']:>9.1f} %{100 * v['averages']:>8.1f} %{100 * v['Pw_lo']:>+15.1f} to{100 * v['Pw_hi']:>+6.1f} %{100 * v['X20']:>+17.1f} %")
say("$k_s I$ is the reading in this table that changes no constant and stays within 1 % (worst <<a:.2f>> %). The printed rate misses by up to <<b:.0f>> %, and by <<c:.0f>> % after the best change of $k_s$ alone that the search found. With **two** constants changed it comes "
    "close as well (<<d:.1f>> % with $k_s$ and $k_t$; averages within <<e:.1f>> % with $k_s$ and $k_f$, conversion off by <<h:.1f>> %). On all ten averages two refits of the printed rate also meet 8 "
    "($k_s$ with $k_p$: <<m:d>>; $k_s$ with $k_f$: <<q:d>>). So the rate $k_s I$ is inferred, not established. The DIGITISED conversion curve of Fig. 4 fits none of them: at 20 000 s it reads <<x:.3f>>, "
    "computed <<y:.3f>> with $k_s I$, while the end value agrees.",
    a=100 * B["r1_rate_ksI"], b=100 * B["r1_rate_printed"], c=100 * B["r1_rate_one"], d=100 * B["r1_rate_ks_kt"], e=100 * B["r1_rate_ks_kf_averages"],
    h=100 * B["rates"]["ks I M, ks = 1.29e-5, kf = 0.0185"]["worst"], m=B["r1_kskp_met"], q=B["r1_kskf_met"], x=fig4.conversion.iloc[0], y=B["r1_fig4_X20_value"])
say("**The message does not rest on this choice.** Over the <<n:d>> sets of the table, setting the third moment to zero moves $P_w$ by at most <<a:.1e>>, the relation itself by at most <<b:.1e>>, and the relation's "
    "z-average is <<c:.2f>> to <<d:.2f>> times the one from the balances.", n=len(B["rate_shifts"]), a=B["r2_sets_x0_max"], b=B["r2_sets_x1_max"],
    c=B["r2_sets_Pz_min"], d=B["r2_sets_Pz_max"])

# %% [markdown]
# ### R2. Why the closing relation hardly matters for the weight average
#
# Transfer to polymer adds $-k_l P_s \mu_1 + k_l s D_s L_0$ to $dP_s/dt$ and the opposite to $dD_s/dt$. In the sum $P_s + D_s$ it cancels for every $s$. With $l_k$ for the growing and $T_k = l_k + \mu_k$ for all chains:
#
# $$\frac{dT_2}{dt} = R_i + k_p M (2 l_1 + l_0) + k_f M l_0 + k_{tc}\, l_1^2, \qquad
# \frac{dl_1}{dt} = R_i + k_p M l_0 + k_f M (l_0 - l_1) - k_t l_0 l_1 + k_l (l_0 \mu_2 - \mu_1 l_1)$$
#
# No third moment appears. It enters only in the balance of $l_2$, the squared length of the *growing* chains, and $\mu_2 = T_2 - l_2$ needs $l_2$ as a small correction. A larger third moment
# makes $l_2$ larger and $\mu_2$ smaller, so $P_w$ falls. The argument takes three conditions: a rate of attack proportional to the chain length, a termination coefficient that does not depend on the chain length,
# and growing chains that hold a small share of the second moment. Combination or disproportionation makes no difference to the cancellation. This is worked out for this page, not claimed as new; adding up growing and finished chains is an established device.
#
# The test multiplies the closing relation by a factor, so that the closed equations stay a model on their own.

# %%
print(f"P_w without a closure {B['r2_Pw_free']:.3f}; with the closing relation {B['r2_Pw_relation']:.3f}; direct solve of all size classes {DATA['direct']['transfer_Pw']:.2f}")
print("relation times  " + "".join(f"{f:>11g}" for f in M.FACTORS))
print("change of P_w   " + "".join(f"{100 * s:>+9.4f} %" for s in B["shift"].values()))
print(f"\nshare of the growing chains in the second moment, kl = {M.RUNS['Transfer'].kl:g}: " + ", ".join(
    f"{t} s {B['r2_share_' + n]:.1e}" for t, n in (("10", "10s"), ("1000", "1000s"), ("10 000", "10000s"), ("30 000", "30000s"), ("150 000", "end"))))
print(f"\n{'kl':>5}{'P_w':>10}{'relation x 0':>15}{'relation x 1':>15}")
for k in M.KLS:
    print(f"{k:>5g}{B[f'r2_kl{k:g}_Pw']:>10.0f}{100 * B[f'r2_kl{k:g}_x0']:>+13.4f} %{100 * B[f'r2_kl{k:g}_x1']:>+13.4f} %")
say("**Limit 1: strong branching.** The insensitivity is lost as $k_l$ grows: setting the third moment to zero moves $P_w$ by <<a:.2f>> % at $k_l = 1$, <<b:.2f>> % at 1.2 and <<c:.1f>> % at 1.3. From $k_l$ = <<d:.3f>> the second moment "
    "diverges within the batch if the growing chains' share is dropped (growing chains quasi-steady). In the full balances it stays finite, because the growing chains hold at most the monomer charged. No average is given beyond 1.3.",
    a=100 * B["r2_kl1_x0"], b=100 * B["r2_kl1.2_x0"], c=100 * B["r2_kl1.3_x0"], d=B["r2_kl_divergence"])
say("**Limit 2: order of the attack.** If the rate of attack goes as the chain length squared (the page's own case, $k = 0.5/3071$, growing chains quasi-steady), the relation times 0, 0.5 and 1 gives $P_w$ = <<a:.0f>>, <<b:.0f>> and <<c:.0f>>, because the first "
    "moment of the growing chains then needs the third moment. At 1.1 and 2 times the relation the second moment runs away within the batch (it passes <<L:.0e>> at <<d:.0f>> s and <<e:.0f>> s).",
    a=B["r2_square_x0"], b=B["r2_square_x0.5"], c=B["r2_square_x1"], d=B["r2_square_blowup_11"], e=B["r2_square_blowup_20"], L=M.BLOWUP_T2)
print(f"{'time (s)':>9}{'relation x 10: supplied / true':>32}{'own x 10: supplied / true':>27}{'l2 / T2':>9}{'P_w':>8}")
for t, a, b, share, pw in B["own10_course"]:
    print(f"{t:>9.0f}{a:>32.1f}{b:>27.3g}{share:>9.2g}{pw:>8.0f}")
say("**Limit 3: size of the third moment.** What counts is the third moment supplied against the true one. From 1000 s on the relation times 10 supplies <<lo:.0f>> to <<hi:.0f>> times the true one. Ten times the "
    "third moment of the run's own balance is another thing: it drives its own growth and is <<r:.0e>> times the true one at 10 000 s. At some of the printed times the growing chains then hold more squared length than all chains together "
    "($\\mu_2 < 0$, $l_2 / T_2$ up to <<s:.1f>>). That run is unphysical; it ends <<b:+.0f>> % off. Twice the own third moment changes $P_w$ by <<a:+.2f>> %.",
    lo=B["r2_rel10_supplied_lo"], hi=B["r2_rel10_supplied_hi"], r=B["r2_own10_supplied_1e4"], s=B["r2_own10_share_max"],
    b=100 * B["r2_own_x10"], a=100 * B["r2_own_x2"])
say("The 0.002 % of the relation is a difference between two moment runs (tolerance 1e-10). The direct solve confirms $P_w$ to <<d:.3f>> % and Table 3 is printed to <<p:.2f>> %, so neither could show it.",
    d=100 * B["r2_direct_gap"], p=100 * B["r1_print_resolution"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for f, m in ((0, "o"), (1, "s")):
    ax[0].semilogy(M.KLS, [100 * B[f"r2_kl{k:g}_x{f}"] for k in M.KLS], m + "-", label=f"closing relation times {f}")
ax[0].axvline(B["r2_kl_divergence"], color="k", ls=":", label="second moment diverges\n(growing share dropped)")
ax[0].set(xlabel="transfer constant $k_l$", ylabel="change of $P_w$ (%)", title="Error of the weight average")
ax[0].legend()
t = np.geomspace(10, 150000, 60)
ax[1].loglog(t, [o["live_share"] for o in M.moments(M.RUNS["Transfer"], M.FREE, tuple(t))])
ax[1].set(xlabel="time (s)", ylabel="$l_2 / T_2$", title="Share of the growing chains, $k_l = 0.5$")
fig.tight_layout()
plt.show()

# %%
say("**Where the closure does matter.** Hulburt and Katz (p. 564) advise to compute the third moment from its own balance and to confront it with the relation. Applied here, with the relation in place, "
    "the relation gives $P_z$ = <<a:.0f>> and the balance <<b:.0f>>: the relation is <<d:.0f>> % lower, which the page reads as a warning (the paper prints no tolerance), without any full distribution. The closure-free moments give <<c:.0f>>; against that the relation is <<e:.0f>> % low. "
    "They use the check to judge whether the leading term, the gamma distribution, is close enough to the distribution; here it is not (R3). The check does not measure the error of $P_w$. Closer to that question is their second guide, for choosing the truncation: the stability of the earlier moments when more terms are kept (p. 574); the factors above are a test in that spirit. `J2.1` finds the same direction for its case: the check overstates the miss of the lower moment.",
    a=B["r2_Pz_relation"], b=B["r2_Pz_own"], c=B["r2_Pz_true"], d=100 * B["r2_relation_below_own"], e=100 * B["r2_relation_below_true"])

# %% [markdown]
# ### R3. What the distribution adds
#
# The closing relation is exact for a gamma distribution. The one with the same number of chains, $P_n$ and $P_w$ as the transfer run is compared here with the distribution computed with pymrm.

# %%
free = M.moments(M.RUNS["Transfer"])
gam = M.gamma_of(free)
fine = M.grid(M.RUNS["Transfer"], 1.05)
print(f"gamma distribution: shape {gam.shape:.4f}, scale {gam.scale:.1f}")
print(f"{'':<34}{'computed':>10}{'gamma':>10}")
print(f"{'highest s^2 D_s':<34}{B['r3_peak']:>10.3f}{B['r3_gamma_peak']:>10.3f}")
print(f"{'  at the chain length':<34}{B['r3_peak_s']:>10.0f}{B['r3_gamma_peak_s']:>10.0f}")
a3 = [M.grid(M.RUNS["Transfer"], q).mass_above(1e3) for q in (1.1, 1.05)]
middle = [100 * (a3[1] + (a3[1] - a3[0]) / 3 - B["r3_above_1e4"]), 100 * (gam.mass_above(1e3) - gam.mass_above(1e4))]
print(f"{'mass from 1000 to 10 000 (%)':<34}{middle[0]:>10.1f}{middle[1]:>10.1f}")
print(f"{'mass above 10 000 units (%)':<34}{100 * B['r3_above_1e4']:>10.2f}{100 * B['r3_gamma_above_1e4']:>10.2f}")
print(f"{'mass above 20 000 units (%)':<34}{100 * B['r3_above_2e4']:>10.3f}{100 * B['r3_gamma_above_2e4']:>10.3f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
s = np.geomspace(1, 2e5, 600)
ax[0].semilogx(fine.x, fine.s2D, label="computed (pymrm)")
ax[0].semilogx(s, gam.s2D(s), "--", label="gamma, same $P_n$ and $P_w$")
ax[0].set(xlabel="chain length $s$", ylabel="$s^2 D_s$", title="Transfer run, end of the batch", xlim=(1, 2e5))
mass = np.cumsum(fine.x * fine.width * fine.y[2 + fine.n:])
show = (fine.last > 500) & (fine.last < 6e4)
ax[1].loglog(fine.last[show], (1 - mass / mass[-1])[show], label="computed (pymrm)")
ax[1].loglog(s[s > 500], gam.mass_above(s[s > 500]), "--", label="gamma")
ax[1].set(xlabel="chain length $s$", ylabel="share of the mass above $s$", title="The longest chains", xlim=(500, 6e4), ylim=(1e-5, 1))
for a in ax:
    a.legend()
fig.tight_layout()
plt.show()
say("Both have the same $P_n$ and $P_w$. The gamma distribution puts <<a:.1f>> % of the mass above 10 000 units and the computed one <<b:.1f>> %; above 20 000 units the shares are <<c:.2f>> % and <<d:.1f>> %. "
    "The gamma distribution holds more of its mass between 1000 and 10 000 units, with a higher peak. The shares of the computed distribution are extrapolated from $q$ = 1.1 and 1.05.",
    a=100 * B["r3_gamma_above_1e4"], b=100 * B["r3_above_1e4"], c=100 * B["r3_gamma_above_2e4"], d=100 * B["r3_above_2e4"])

# %%
fig, ax = plt.subplots(figsize=(7.5, 4))
colour = {}
for (name, row), c in zip(M.PEAK_RUNS.items(), ("C0", "C1", "C2", "C3")):
    m = M.grid(M.RUNS[row], 1.1 if name == "gel-effect" else 1.05)
    ax.semilogx(m.x, m.s2D, color=c, label=name)
    colour[name] = c
for r in peaks.itertuples():
    ax.plot([700, 3000], [r.peak_s2D] * 2, ":", color=colour[r.run], lw=1.2)
ax.set(xlabel="chain length $s$", ylabel="$s^2 D_s$", xlim=(10, 1e5), title="The four runs; dotted: peak heights DIGITISED from Figs. 5 to 7")
ax.legend()
plt.show()
print("figure  run           digitised  computed   (computed position)")
for r, d in zip(peaks.itertuples(), B["peak_diff"]):
    print(f"{r.figure:>6}  {r.run:<12}{r.peak_s2D:>10.2f}{r.peak_s2D - d:>10.3f}{B['tops'][r.run][0]:>14.0f}")
say("The computed peak heights lie within <<g:.2f>> of the DIGITISED ones (reading error about 0.02 to 0.03). This is a comparison with the figures only; no verdict of the page rests on a peak.", g=np.ceil(100 * B["r3_figure_gap"]) / 100)

# %% [markdown]
# ## Validation
#
# Independent of the page's moment equations, grid and time steps, with the same balances and constants: the direct solve of all size classes (rows `d_` of the check table and the file of size-class values). Independent of each other: the moments (no grid) and the distributions (no moment equation).
# The self-convergence order needs no reference; the error of the extrapolated limit uses one.

# %%
print("P_w on q = 1.2, 1.1, 1.05    order     limit (order 2)   reference")
ref = {"basic": M.moments()["Pw"], "transfer": free["Pw"], "termination": DATA["direct"]["termination_Pw"]}
for n in ref:
    v = B[f"ladder_{n}"]
    print(f"{n:<12}" + "".join(f"{x:>9.1f}" for x in v) + f"{B['v_order_' + n]:>9.3f}{v[2] + (v[2] - v[1]) / 3:>14.2f}{ref[n]:>14.2f}")
say("**Grid.** The self-convergence orders of $P_w$ run from <<a:.2f>> to <<b:.2f>> (window 1.7 to 2.2). The limits extrapolated with order 2 differ from the moments by <<c:.1e>> (basic) and <<d:.1e>> (transfer), and from the direct solve by <<e:.1e>> (termination, whose moments do not close); the bound is 1e-3. "
    "The mass above 10 000 units agrees with the direct solve to its four digits (relative difference <<f:.0e>>).",
    a=B["v_order_min"], b=B["v_order_max"], c=B["v_limit_basic"], d=B["v_limit_transfer"], e=B["v_limit_termination"], f=B["r3_tail_gap"])
say("**Round-off companion.** The finest difference of the basic ladder is more than 1000 times the effect of a thousandfold looser Newton tolerance. **Time.** 50, 100 and 200 steps give the order <<o:.2f>> for $P_w$; from 100 to 200 steps it changes by <<s:.1e>> ($q$ = 1.1, transfer run).",
    o=B["v_step_order"], s=B["v_step_change"])
say("**Moments against the direct solve.** $P_w$ of the transfer run differs by <<a:.1e>>; the direct solve takes the growing chains as quasi-steady. Dropping the growing share from the third moment changes $P_w$ at $k_l = 1$ by <<b:.1e>>.", a=B["r2_direct_gap"], b=B["r2_kl1_T3"])
say("**Monomer units.** Units in monomer and polymer exceed $M(0)$ by <<u:.1e>> on $q$ = 1.05: the fixed pivot keeps mass, the propagation on wide cells does so to second order. **Last cell.** Its share of the polymer mass is below 1e-9 (here <<l:.0e>>).",
    u=B["v_units"], l=B["v_last_cell"])
say("**Identities (they hold by construction and test the coding only).** On cells of one length the operator equals $P_s - P_{s-1}$ (largest difference below 1e-12). The closing relation returns the third moment of its own gamma distribution, by quadrature, to better than 1e-10 (here <<g:.0e>>). "
    "The exact Jacobian agrees with central differences to better than 1e-6 (here <<j:.0e>>).", g=B["r3_relation_on_gamma"], j=B["v_jacobian"])

# %% [markdown]
# ### Claims and break table
#
# Every rule below (thresholds, windows, the 2.5 %) was set with the planning values known. Each row of the break table injects one defect or one competing reading, and shows which claims fail.

# %%
CH, TH, ID, TOL = "chosen", "theory", "identity", "tolerance"
V = lambda r=1e-3: ("value", dict(rtol=r))   # noqa: E731


def bound(basis, note, **limits):
    return "bound", dict(basis=basis, note=note, **limits)


SPEC = {
    "r1_met_ksI": ("exact", dict(margin=B["r1_margin_ksI"], min_margin=1e-3, note="of 10 averages within 2.5 %, rate ks I")),
    "r1_met_printed": ("exact", dict(margin=B["r1_margin_printed"], min_margin=1e-3, note="of 10, rate ks I M")),
    "r1_largest_ksI": V(1e-2), "r1_largest_printed": V(1e-2), "r1_X_ksI": V(1e-4), "r1_X_printed": V(1e-4),
    "r1_transfer_dev": V(1e-2), "r1_termination_dev": V(1e-2), "r1_printed_gap": V(),
    "r1_table_transfer_Pw": V(), "r1_table_closing_Pw": V(), "r1_print_resolution": V(1e-2),
    "r1_kskp_met": ("exact", dict(margin=B["r1_kskp_margin"], min_margin=1e-4, note="of 10 averages within 2.5 %, ks and kp refitted")),
    "r1_kskf_met": ("exact", dict(margin=B["r1_kskf_margin"], min_margin=1e-4, note="of 10, ks and kf refitted")),
    "r1_rate_ksI": V(1e-2), "r1_rate_printed": V(1e-2), "r1_rate_one": V(1e-2), "r1_rate_ks_kt": V(1e-2), "r1_rate_ks_kf_averages": V(1e-2),
    "r1_fig4_X20": V(1e-2), "r1_fig4_X20_value": V(1e-3), "r1_fig4_Pw": V(1e-2),
    "r2_Pw_free": V(1e-5), "r2_Pw_relation": V(1e-5),
    "r2_shift_x0": bound(CH, "change of P_w with the third moment set to zero", max=1e-4),
    "r2_shift_x0.5": V(2e-2),
    "r2_shift_x1": V(2e-2),
    "r2_shift_x1_bound": bound(CH, "change of P_w by the closing relation", max=1e-4),
    "r2_shift_x2": V(2e-2), "r2_shift_x10": V(2e-2), "r2_shift_x100": V(2e-2),
    "r2_max_shift_0_to_10": bound(CH, "largest change of P_w, relation times 0, 0.5, 1, 2, 10", max=5e-4),
    "r2_own_x2": V(2e-2), "r2_own_x10": V(2e-2),
    "r2_rel10_supplied_lo": V(2e-2), "r2_rel10_supplied_hi": V(2e-2), "r2_own10_supplied_1e4": V(2e-2), "r2_own10_share_max": V(2e-2),
    "r2_square_blowup_11": V(1e-2), "r2_square_blowup_20": V(1e-2), "r2_zero_over_error_lo": V(2e-2), "r2_zero_over_error_hi": V(2e-2),
    "r2_share_10s": V(1e-2), "r2_share_1000s": V(1e-2), "r2_share_10000s": V(1e-2), "r2_share_30000s": V(1e-2), "r2_share_end": V(1e-2),
    "r2_Pz_true": V(1e-4), "r2_Pz_relation": V(1e-4), "r2_Pz_own": V(1e-4), "r2_relation_below_true": V(), "r2_relation_below_own": V(),
    "r2_sets_x0_max": bound(CH, "third moment zero, eight rate sets", max=2e-4), "r2_sets_x1_max": bound(CH, "the relation, eight rate sets", max=1e-4),
    "r2_sets_Pz_min": V(1e-2), "r2_sets_Pz_max": V(1e-2),
    "r2_kl0.9_x0": V(2e-2), "r2_kl1_x0": V(2e-2), "r2_kl1.2_x0": V(2e-2), "r2_kl1.3_x0": V(2e-2),
    "r2_kl0.9_x1": V(2e-2), "r2_kl1_x1": V(2e-2), "r2_kl1.2_x1": V(2e-2), "r2_kl1.3_x1": V(2e-2),
    "r2_kl_divergence": V(1e-4), "r2_kl1_T3": V(5e-2),
    "r2_square_x0": V(), "r2_square_x0.5": V(), "r2_square_x1": V(),
    "r2_direct_gap": bound(CH, "P_w, moments against the direct solve of all size classes", max=1e-3),
    "r3_above_1e4": V(1e-3), "r3_above_2e4": V(2e-3), "r3_gamma_above_1e4": V(1e-4), "r3_gamma_above_2e4": V(1e-3),
    "r3_peak": V(2e-3), "r3_peak_s": V(1e-2), "r3_gamma_peak": V(1e-4), "r3_gamma_peak_s": V(1e-4), "r3_gamma_shape": V(1e-4), "r3_gamma_scale": V(1e-4),
    "r3_relation_on_gamma": bound(ID, "relation against the third moment of its own gamma distribution", max=1e-10),
    "r3_tail_gap": bound(CH, "mass above 10 000 units against the direct solve", max=1e-3),
    "r3_figure_gap": V(5e-2),
    "v_order_min": bound(TH, "self-convergence of P_w, three runs, lowest", min=1.7, max=2.2),
    "v_order_max": bound(TH, "self-convergence of P_w, three runs, highest", min=1.7, max=2.2),
    "v_order_roundoff": bound(CH, "finest difference over the effect of the Newton tolerance", min=1e3),
    "v_limit_basic": bound(CH, "extrapolated P_w against the moments", max=1e-3),
    "v_limit_transfer": bound(CH, "extrapolated P_w against the moments", max=1e-3),
    "v_limit_termination": bound(CH, "extrapolated P_w against the direct solve", max=1e-3),
    "v_units": V(1e-2),
    "v_step_order": bound(TH, "order in time of P_w, 50, 100, 200 steps", min=1.7, max=2.2),
    "v_step_change": bound(CH, "P_w, 100 against 200 steps", max=5e-4),
    "v_operator": bound(ID, "operator on cells of one length against P_s - P_(s-1)", max=1e-12),
    "v_jacobian": bound(TOL, "exact Jacobian against central differences", max=1e-6),
    "v_last_cell": bound(CH, "share of the polymer mass in the last cell", max=1e-9),
    "v_scatter": V(5e-2), "v_three_point": V(5e-2),
    "reuse_max_gap": bound(CH, "three equations against the full moments, kl 0.5 to 1", max=2e-3),
    "reuse_gap_kl1.2": V(1e-2), "reuse_other_Pw": V(1e-4),
    "reuse_grid_gap": bound(CH, "three equations against the distribution, kl = 0.8, combination share 0.3", max=2e-3),
}


def derive(r):
    """Claim values; the change by the closing relation carries a value and a bound."""
    return {**r, "r2_shift_x1_bound": r["r2_shift_x1"]} if "r2_shift_x1" in r else r


D0 = derive(B)
for name, (kind, opt) in SPEC.items():
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

C0, K0 = M.Config(), M.BASIC
ROWS = [  # (label, configuration, studies rerun)
    ("gel effect as labelled in Table 3, 1 - X", replace(C0, gel="lin", table_levels=(1.2, 1.1)), ("table",)),
    ("ks I put in place of the printed rate", replace(C0, printed_law="I", table_levels=(1.2, 1.1)), ("table",)),
    ("printed rate ks I M put in place of ks I", replace(C0, base=replace(K0, law="IM"), table_levels=(1.2, 1.1)), ("table",)),
    ("gap of the last two rows read from P_n", replace(C0, gap_column="Pn"), ("table",)),
    ("kt 10 % higher in every rate set", replace(C0, pair_scale=1.1), ("rates", "sets")),
    ("finished chains lose 0.2 % more squared length than growing ones gain", replace(C0, leak=-0.002), ("closure", "kl", "sets")),
    ("combination term of the second moment halved", replace(C0, pair_l1=0.5), ("closure", "kl")),
    ("factor 2 of the closing relation dropped", replace(C0, two=1.0), ("closure", "distribution")),
    ("combination share 0.6 in the moments", replace(C0, base=replace(K0, pair_share=0.6)), ("kl",)),
    ("kt 10 % higher in the moments", replace(C0, base=replace(K0, kt0=3.3e7)), ("closure",)),
    ("attack proportional to the length in the test of the squared length", replace(C0, power=1), ("kl",)),
    ("combination share 0.6 in the grid route only", replace(C0, grid_share=0.6), ("distribution", "grid")),
    ("alpha = 0.38 in the grid route only", replace(C0, grid_alpha=0.38), ("grid",)),
    ("plain upwind face value", replace(C0, face="upwind"), ("grid",)),
    ("companion with 50 time steps instead of a looser tolerance", replace(C0, companion_steps=50), ("grid",)),
    ("backward Euler in time", replace(C0, gamma=1.0), ("steps",)),
    ("face value at the half-integer (continuous chain length)", replace(C0, face="half"), ("steps",)),
    ("Jacobian without transfer to polymer", replace(C0, jacobian_kl=0.0), ("steps",)),
    ("grid cut at 20 000 units", replace(C0, longest=2e4), ("steps",)),
    ("computed distribution fed to the relation instead of its gamma distribution", replace(C0, gamma_input=False), ("distribution",)),
    ("no transfer to polymer in R3", replace(C0, kl=0.0), ("distribution", "peaks")),
    ("kl 10 % higher in the three equations only", replace(C0, advice_kl=0.55), ("advice",)),
    ("peak from the local fit where three cells are meant; scatter on q = 1.1", replace(C0, narrow_band=0.2, scatter_q=1.1), ("peaks",)),
]
claims.define_rows([r for r, _, _ in ROWS])
BREAK = []
for row, cfg, only in ROWS:
    broken = derive(M.run(cfg, only, DATA))
    BREAK += [(row, name, broken[name], claims.breaks(row, name, broken[name])) for name in SPEC if name in broken]
print(f"{'injected defect or competing reading':<78}{'failed':>7}  examples (claim: value with the defect)")
for row, _, _ in ROWS:
    hit = [(n, x) for r, n, x, c in BREAK if r == row and c]
    print(f"{row:<78}{len(hit):>7d}  " + "; ".join(f"{n}: {x:.4g}" for n, x in hit[:3]))
caught = {n for _, n, _, c in BREAK if c}
print(f"\n{len(ROWS)} rows; {len(caught)} of {len(SPEC)} claims are failed by at least one row; open: {', '.join(sorted(set(SPEC) - caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s)")
# the numbers of the opening paragraph
for literal, name in (("3081", "r1_table_closing_Pw"), ("3188", "r1_table_transfer_Pw"), ("less than 0.05 %", "r2_max_shift_0_to_10"),
                      ("39 %", "r2_relation_below_true"), ("1.345", "r2_kl_divergence"), ("6", "r2_rel10_supplied_lo"), ("10", "r2_rel10_supplied_hi"),
                      ("3.5 %", "r1_printed_gap"), ("0.002 %", "r2_shift_x1"), ("0.3", "r2_zero_over_error_lo"), ("3.2", "r2_zero_over_error_hi")):
    claims.says(literal, name)

# %% [markdown]
# **What the page does not claim.** That closing relations work or fail in general; that the paper's solver is wrong, or why its $P_w$ differs; that the paper used the rate $k_s I$; anything beyond $k_l = 1.3$;
# agreement with measurements (there are none); a verdict from Figs. 4 to 7; that pymrm is faster or needs fewer unknowns than the paper's adaptive method.

# %% [markdown]
# ## What pymrm adds
#
# Nothing to the headline: that is a set of moment equations solved with SciPy. pymrm supplies the full distributions behind R3 and the termination row of R1: the chain length is the coordinate, propagation is upwind convection plus a gradient term, and `newton` solves growing and finished chains,
# initiator and monomer together. `checks` supplies the test of the Jacobian and the root search for the divergence. The paper's adaptive method needs fewer unknowns: 112 to 146 internal variables for both distributions (Table 3), against the uniform refinement here.
# The paper shows that the relation works in this case; the reason, the range in $k_l$ and the comparison with the gamma distribution are worked out on this page.

# %%
n = {q: M.grid(M.RUNS["Transfer"], q).n for q in (1.2, 1.1, 1.05)}
print("cells and unknowns per grid: " + ", ".join(f"q = {q}: {c} and {2 * c + 2}" for q, c in n.items()))
print("three equations without a closure (reuse advice), P_w against the full moments")
for (kl, share), gap in B["advice"].items():
    print(f"  kl = {kl:g}, combination share {share:.2f}: {100 * gap:+.3f} %")
say("The case $k_l = 0.8$ with a combination share of 0.3 was also solved as a full distribution: the three equations differ from its limit ($q$ = 1.2 and 1.1) by <<g:.2f>> %.", g=100 * B["reuse_grid_gap"])

# %% [markdown]
# ## Reuse
#
# - **For $P_w$ with transfer to polymer, write the second-moment balance over all chains and, in the balance for the length of the growing chains, put the second moment of all chains in place of that of the finished ones.** No closure is needed: `three_equations(kin)` solves for the monomer, the number of chains and $T_2$. It was run for the cases printed above, against
#   the full moments and once against the full distribution. It needs a rate of initiation `ks I`, an attack proportional to the chain length and a constant $k_t$ (it stops with an error for the other settings of `Kinetics`), and its error grows towards the divergence of the second moment. It takes the growing chains as quasi-steady. The divergence depends on all constants
#   (a smaller $k_t$ lowers it): find it first with `critical_kl(kin, lo, hi)`, with `lo` and `hi` on either side of it. Beyond it `three_equations` does not return.
# - **Before you trust an average from closed moments, change the closure and see whether that average moves** (in the spirit of Hulburt and Katz, p. 574). In the table of R2 the change of $P_w$ when the relation is set to zero is 0.3 to 3.2 times its error for `kl` from 0.5 to 1.3, so it gives the order of magnitude only. Their comparison of the third moment with its own balance (p. 564) tells whether the gamma distribution is close to the distribution, not how far $P_w$ is off.
# - **When the tail matters, or $k_t$ depends on the chain length, solve the distribution:** `ChainLengthModel(kin, q, Numerics(longest=...)).solve()`. Use at least two values of `q` and extrapolate; the averages converge with second order once the grid is long enough. Check that first: compare the averages with those on a longer grid (or with the moments where they close) and look at the share of the polymer in the last cell, `solve()["last_cell"]`. The default end of the grid served the runs of this page at `kl = 0.5` and `0.8`; at `kl = 1.2` it gives a weight average well below that of the moments, and a grid ten times as long agrees with them closely.
# - **Another system:** change the constants in `Kinetics`. A faster initiator needs more time steps, `Numerics(steps=...)`: with too few, a run stops with an error or gives averages that are off without one. Double the steps
#   until the averages stop moving.
# - **Related pages:** `J2.1` (Hulburt and Katz for growing particles; there this relation is the check, not the closure), `J2.4` (the fixed pivot), `J2.5` (closing moments by quadrature), `J5.1` (moments of radical polymerisation), `J5.3` (the gel effect), `J5.6` (emulsion polymerisation), `J5.8` (site types from a chain-length distribution).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

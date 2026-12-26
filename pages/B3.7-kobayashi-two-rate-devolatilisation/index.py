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
# title: "Kobayashi, Howard and Sarofim (1977): two competing rates of coal devolatilization, and what their data fix"
# description: "Two competing reactions with six printed constants and one fitted heating time per curve return the calculated curves of the paper. Four-constant refits with very different constants describe the measured yields better. Heated to 2100 K they differ by 0.02 at 1e5 K/s, by 0.10 at 1e4 K/s and by 0.28 at 1e3 K/s; the paper did not run the last two."
# categories: [sec:B, struct:S1, struct:S4, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Kobayashi, Howard and Sarofim (1977): two competing rates of coal devolatilization, and what their data fix
#
# **Catalog ID:** `B3.7` · **Structures:** `S1`, `S4` · **Tier:** T1
#
# **Rate constants that fit the same coal data about equally well can disagree about the yield at slower heating.**
# Kobayashi, Howard and Sarofim (1977) describe two coals by two competing reactions (six constants); four-constant
# refits fit the measurements better and lie within 8 % of each other in rms error for first yields from `0` to `0.5`
# and a second yield of `1`. Heated to 2100 K the refits differ by 0.02 at $10^5$ K/s, by 0.10 at $10^4$ K/s and by 0.28 at $10^3$ K/s; the paper
# did not run $10^4$ or $10^3$ K/s to 2100 K, so both are extrapolations. The data cannot say whether the reactions
# compete or follow each other. Do not carry the constants to slow heating, to holds longer than the runs of the paper
# (about 30 ms at 2100 K, 0.2 s at 1260 K) or to another coal.
#
# The paper measured how much of a lignite and of a bituminous coal leaves as volatiles
# between 1000 and 2100 K, and described both coals with two competing first-order reactions: one with a low
# yield that dominates at low temperature, one with a high yield that takes over at high temperature. In such
# a scheme the final yield depends on how fast the coal is heated. This page rebuilds the calculated curves of
# the paper, tests the scheme on the digitised yields, and asks what these data fix about the heating rate.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B3.7-kobayashi-two-rate-devolatilisation"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, NumJac and newton for the particle, and
# checks.find_roots. numpy and scipy: the kinetics along a temperature history and the fits.
import contextlib
import io
import math
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, observed_orders
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``; ``.2fu`` rounds up and ``.2fd`` down (for bounds)."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        x = v[name]
        if fmt[-1:] in ("u", "d"):
            s = 10 ** int(fmt[1])
            x = (math.ceil(x * s - 1e-9) if fmt[-1] == "u" else math.floor(x * s + 1e-9)) / s
            fmt = fmt[:-1]
        return format(x, fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# The volatiles that pulverised coal releases set ignition and flame stability (p. 411). The ASTM proximate test gave
# 46 % volatile matter (dry, ash-free) for both coals; the flow furnace gave about 63 % at 2100 K (pp. 411, 414). A single
# reaction with a fixed final yield has the same final yield at every temperature.
#
# The abstract states that "An empirical model based on two competing overall reactions gave a better fit of the
# data over all of the conditions of the present study than was obtained using the single-reaction model"
# (p. 411). The scheme is used in the paper, not first proposed there: the text credits it to its Ref. 25, an
# M.S. thesis of Kobayashi from 1972 (p. 421).
#
# The authors do not oversell their constants. They write that "Little effort was expended on trying to obtain a
# best fit and little physical significance should be attached to the constants in the model" (pp. 422-423). In the
# printed discussion N. M. Laurendeau asks whether consecutive reactions are not as likely to compare favorably
# with the data (p. 424). The authors answer that the schemes differ in the final weight loss, which depends on the
# temperature history for competing reactions and not for consecutive ones, that "it is conceivable that both models would
# fit the data equally well over relatively narrow temperature ranges" (pp. 424-425), and that "the data do not provide an
# adequate basis for a critical test of this feature of the models" (p. 425). This page puts numbers on these
# remarks.

# %% [markdown]
# ## The published model
#
# **One reaction (Eqs. 1, 2, p. 418).** $dV/dt = k\,(V_\infty - V)$ with $k = B\,e^{-E/RT}$.
#
# **Two competing reactions (Eqs. 3 to 5, pp. 421-422).** The coal $C$ goes to a fraction $\alpha_1$ of volatiles
# and $1-\alpha_1$ of residue with $k_1 = B_1 e^{-E_1/RT}$, or to $\alpha_2$ and $1-\alpha_2$ with
# $k_2 = B_2 e^{-E_2/RT}$.
#
# **Weight loss (Eq. 6, p. 422).** With the minus sign that the print lacks in the exponent:
#
# $$W(t) = \int_0^t (\alpha_1 k_1 + \alpha_2 k_2)\,\exp\!\left(-\int_0^{t'} (k_1+k_2)\,dt''\right) dt'.$$
#
# **Consecutive scheme (comment of N. M. Laurendeau, p. 424).** $C \to R_1 + V_1$ ($k_1$), $R_1 \to R_2 + V_2$
# ($k_2$). No stoichiometry is printed. CHOSEN here: $C \to \alpha_1 V + (1-\alpha_1) R_1$ and
# $R_1 \to \alpha_2 V + (1-\alpha_2) R_2$. Its final yield is $\alpha_1 + (1-\alpha_1)\,\alpha_2$ for any
# temperature history.
#
# **What the page derives (not in the paper).**
#
# - *Selectivity.* Coal that reacts at temperature $T$ gives the yield $y(T) = (\alpha_1 k_1 + \alpha_2 k_2)/(k_1+k_2)$, so
#   $W = \int y\,dX$ over the conversion $X = 1 - C$.
# - *A bound without a history.* If $E_2 > E_1 > 0$, $\alpha_2 > \alpha_1$ and $T(t) \le T_f$ throughout, then
#   $W(t) \le y(T_f)\,[1 - e^{-(k_1+k_2)(T_f)\,t}]$. Sketch: let $v(s)$ be the largest further loss per unit of unreacted
#   coal in the remaining time $s$; $v' = \max_{T \le T_f}\,[k_1(\alpha_1 - v) + k_2(\alpha_2 - v)]$. Because $k_1$ and $k_2/k_1$ both
#   grow with $T$ and $v < y(T_f)$, the maximum is at $T_f$, so staying at $T_f$ is optimal.
# - *Linear heating at rate $\beta$.* $C(T) = \exp(-[S(T) - S(T_0)]/\beta)$ with
#   $S(T) = \sum_i B_i\,[T e^{-a_i/T} - a_i\,\mathrm{E}_1(a_i/T)]$, $a_i = E_i/R$ and $\mathrm{E}_1$ the exponential integral.
# - *A particle with radial conduction.* With $\Lambda = R_p^2/(a_{th}\tau)$, $x = r/R_p$ and a surface that follows
#   $1 - e^{-t/\tau}$, the late solution for $\Lambda < \pi^2$ is
#   $\theta = 1 - c(x)\,e^{-t/\tau}$ with $c(x) = \sin(\sqrt\Lambda\,x)/(x \sin\sqrt\Lambda)$: every point follows the surface with the
#   delay $\tau \ln c(x)$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $\alpha_i, E_i, B_i$ | yield, activation energy, frequency factor | `Pair` |
# | $V_\infty, E, B$ | the same for one reaction | `Single` |
# | $W$ | weight loss, fraction of dry ash-free coal | `loss_competing`, `loss_single`, `loss_consecutive` |
# | $y(T)$ | yield at constant temperature | `selectivity` |
# | $T_f, \tau$ | furnace temperature, heating time | `temperature` |
# | $\beta$ | heating rate | `ramp_yield` |
# | $\Lambda$ | conduction time over heating time | `SphereModel` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** Caption of Fig. 6 (p. 422): $\alpha_1$ = 0.3, $E_1$ = 25 kcal/mole, $B_1 = 2\times10^5$ s$^{-1}$, $\alpha_2$ = 1.0,
# $E_2$ = 40 kcal/mole, $B_2 = 1.3\times10^7$ s$^{-1}$, for both coals. One reaction: $V_\infty$ = 70 % (p. 418), $E$ = 25 kcal/mole and
# $B = 6.6\times10^4$ s$^{-1}$ (p. 419). Heating rates $10^4$ to $2\times10^5$ K/s (p. 411); times to heat the particles "about 5 to 50 ms"
# (p. 414); coal of +400-325 Tyler mesh (p. 412).
#
# **Not printed.** The temperature histories (the paper refers to its Ref. 9, a Ph.D. thesis), the particle size in micrometres,
# the coal density and conductivity, the measure of fit, and the measured yields as numbers, apart from rounded values in the text.
#
# **CHOSEN by the page.**
#
# - History: $T = T_f - (T_f - T_0)\,e^{-t/\tau}$ with $T_0$ = 300 K and one heating time $\tau$ per curve. Mean heating rate: over the
#   first 95 % of the rise, $0.95\,(T_f - T_0)/(\tau\ln 20)$ (the check rows round $\ln 20$ to 3); 90 and 99 % are shown beside it.
# - Reading of a curve: soft-L1 fit, with a reading error of 0.5 % in weight loss and 0.3 ms in time.
# - Fits to the symbols: unweighted least squares in $W$, both coals together unless stated, histories kept fixed, variables $\ln k$ at 1700 K and
#   $E$, with $E$ from 1 to 100 (reaction 1) or 150 kcal/mol (reaction 2); several starts, the best kept.
# - $\alpha_1$ from 0 to 0.5 with $\alpha_2 = 1$ in the refits; 0.3 and 1 in the consecutive scheme (in R5 also 0.4, 0.5 and both free).
# - Linear ramps to 2100 K, then a hold until all coal has reacted. $10^3$ K/s stands for slow heating and lies ten times below the
#   lowest rate of the paper.
# - Particle: thermal diffusivity 1 to $3\times10^{-7}$ m²/s; 37 to 44 µm for the mesh cut (usual openings, not printed).
# - Every threshold in a verdict. They were set with the values of a separate planning calculation known, so meeting them is not an
#   independent test; the values are printed beside them.
#
# Two things were changed after a first run. A fit that ends on a bound of $\ln k$ or $E$ was to stop the page; this now
# holds for the fits that the verdicts on the recovered histories rest on, and the others are shown: those of the tables per coal and per
# history are counted, one more ($\alpha_1$ = 0.5 with $\alpha_2$ = 0.65) is named in R5. And these tests were added with the first results known: the
# long holds of Fig. 2, the refitted single reaction, the refits per coal in R6, the lowered symbols and the limits of $\alpha_1$.

# %%
C0, P0 = M.Config(), M.PRINTED
print("printed pair:", P0)
print("printed single reaction:", C0.single)
print("starts of the fits (ln k1, E1/10 kcal, ln k2, E2/10 kcal, alpha1, alpha2):")
for k_, v_ in M.STARTS.items():
    print("  ", k_, v_)
print("starts of the heating time:", M.TAU_STARTS, "s")
print(f"time grid of the kinetics: {M.GRID.t.size - 1} steps of {M.GRID.h * 1e3:g} ms, two Gauss points each")

# %% [markdown]
# ## The data
#
# The paper gives its yields as figures, apart from rounded values in the text. Fig. 6 (p. 422) was **digitised** (tier 4) from the page scan: the symbols, which are
# measurements, and the twelve drawn curves, which are **calculations of the authors** with Eq. 6. Reading error about 0.5 % in
# weight loss and 0.3 ms. Six symbols are cut by an axis; they are left out of the fits and kept in the bound of R3. Two
# bituminous symbols (a 1740 K diamond at 7 ms and a 1510 K square at 46 ms) are 1000 K triangles in Fig. 2 (p. 415); they are kept as
# Fig. 6 draws them. A lignite 1260 K symbol at about 150 ms is at about 25 % in Fig. 2 and at 20.4 % in Fig. 6; the value of Fig. 6 is used.
# Weight loss was measured by difference (used here) and with ash as a tracer (Fig. 4, p. 417, not used here), which gives consistently
# higher losses for the bituminous coal at the higher losses (p. 418). Cold tests lost less than 5 percent of the bituminous coal and less than 2 percent
# of the lignite in collection (p. 414). The check values come from an independent script, not from the page.
#
# Fig. 2 (p. 415) shows more symbols than Fig. 6. Two of them matter here, both lignite at a long hold: about 50 % at 1740 K and
# 40 % at 1510 K, after 177 and 174 ms. They are read separately, with a larger error (about 2 ms and 1.5 %), and used only in R5: first as a test of
# the fits to Fig. 6, then added to them. The measured yields also have a systematic error that no fit shows: besides the collection losses, condensed matter collected with the
# char may make the bituminous yields too low by "amounts that could exceed 10 percent" (p. 418).
#
# One more lignite triangle of Fig. 6 (1260 K, 38 ms), cut by the zero line, is not in the data file.

# %%
CURVES = load_data("kobayashi1977-fig6-curves.csv", page=PAGE)
POINTS = load_data("kobayashi1977-fig6-points.csv", page=PAGE)
for f_ in ("kobayashi1977-fig6-curves.csv", "kobayashi1977-fig6-points.csv", "kobayashi1977-fig2-long-hold.csv", "check_values.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
LONG = load_data("kobayashi1977-fig2-long-hold.csv", page=PAGE)
FIG = M.Fig6(CURVES, POINTS, LONG)
print(f"{len(FIG.keys)} curves with {len(CURVES)} points; {len(POINTS)} symbols, {(POINTS.symbol == 'cut').sum()} of them cut by an axis")
for c_, T_, t_, w_ in FIG.long:
    print(f"Fig. 2: {c_}, {T_} K, {1e3 * t_:.0f} ms, {100 * w_:.1f} %")

# %% [markdown]
# ## PyMRM implementation
#
# The kinetics need no transport solver: along a given history, Eq. 6 is a cumulative sum. In each step of 0.1 ms the rate constants
# are averaged over two Gauss points and the loss is $y$ times the coal that reacts, which stays bounded for any rate constant.
#
# pymrm solves the one transport problem of the page, a sphere whose interior is heated by conduction while both reactions run
# (`SphereModel`). The unknowns per cell are $\theta = (T-T_0)/(T_f-T_0)$, $C$ and $W$, shape `(n, 3)`:
#
# $$\frac{\partial\theta}{\partial t} = \frac{1}{\Lambda}\,\frac{1}{x^2}\frac{\partial}{\partial x}\!\left(x^2\frac{\partial\theta}{\partial x}\right),
# \qquad \frac{dC}{dt} = -\tau(k_1+k_2)\,C, \qquad \frac{dW}{dt} = \tau(\alpha_1k_1+\alpha_2k_2)\,C .$$
#
# The centre has zero gradient. The surface value $1 - e^{-t}$ changes every step, so it enters through `shapes_d` and the operators
# are assembled once. `construct_div(nu=2)` is the sphere, `NumJac((n, 3))` the pointwise Jacobian of the reactions, `newton` solves each step
# (four quarter steps of backward Euler, then Crank-Nicolson).
#
# Before any result, every row of the check table must agree within its tolerance. The closed forms, the ODE rows, the ramps and
# the sphere rows come from another route. The rows for the heating times, the rms values and the refits
# (`tau_ms_*`, `mean_rate_*`, `rms_*`, `*_a1_*`, `final_yield_consec6`, `t_schemes_part_*`) use the same fit rules and the same digitised data: they
# guard the transcription of these rules, not the data.

# %%
TABLE = {k_: float(v_) for k_, v_ in M.check_table(FIG).items()}
with contextlib.redirect_stdout(io.StringIO()):   # its line prints a round-off level gap
    assert_check_values(TABLE, page=PAGE)
_m = M.SphereModel(2100, M.SPHERES[2100], 10.0, n=10)
_u = np.random.default_rng(1).uniform(0.2, 0.9, _m.shape)
_j = check_jacobian(lambda v: _m.step_residual(v, np.zeros(30), np.zeros(30), 0.5, 0.05, 0.5), _u.ravel())
print(f"check table: all {len(TABLE)} rows agree within their tolerance; Jacobian of the sphere against central differences: {_j['ok']}")
t_ = time.time()
B = M.run(C0, tuple(M.STUDIES), FIG)
T_STUDIES = time.time() - t_

# %% [markdown]
# ## Results
#
# The authors say that little effort went into a fit and that their data give no adequate basis for a critical test of how the final
# yield depends on heating. In numbers:

# %%
say("- **Curves.** The six printed constants return the <<n>> calculated curves with one heating time fitted per curve (R2).\n"
    "- **Fast heating.** At $10^5$ K/s to 2100 K the six refits give <<c11_fast_min:.3f>> to <<c11_fast_max:.3f>> of the coal; the printed constants give <<r6_fast:.3f>>.\n"
    "- **Slower heating.** No run of the paper combines $10^4$ K/s with 2100 K (R6). Fitted to the lignite alone the refits already spread from "
    "<<r6_lignite_fast_min:.3f>> to <<r6_lignite_fast_max:.3f>> at $10^5$ K/s, and from <<r6_lignite_mid_min:.2f>> to <<r6_lignite_mid_max:.2f>> at $10^4$ K/s.\n"
    "- **Competing or in series.** With a first yield of 0.3 in both (four constants each), reactions in series have <<c12_ratio_both:.2f>> of the competing rms error on Fig. 6 "
    "and <<c12_fig2_ratio_a3:.2f>> with two long-time points of Fig. 2 added; with first yields of 0 and 0.1 they fit worse. With both yields fitted too (six each) "
    "the ratio with these points is <<c12_fig2_ratio_free:.2f>> (R5).", n=len(FIG.keys), **B)

# %% [markdown]
# ### R1. The constants

# %%
print("T (K)   k1 (1/s)   k2 (1/s)   yield at constant T   share of reaction 2 in the volatiles")
for T_ in M.FURNACE:
    a_, b_ = M.rates(T_, P0)
    print(f"{T_:5d}  {a_:9.4g}  {b_:9.4g}   {M.selectivity(T_, P0):12.4f}   {M.share_reaction_2(T_, P0):18.4f}")
say("The two rates are equal at <<r1_T_equal:.0f>> K. The paper notes that the model reduces to a single reaction \"at relatively low temperature "
    "where the second reaction is negligibly slow\" (p. 423), without a temperature. With the printed constants reaction 2 makes "
    "<<a:.0f>> % of the volatiles at 1260 K and <<b:.0f>> % at 1000 K, the two lowest furnace temperatures, and its share falls "
    "under 1 % below <<c1_T_share_1pct:.0f>> K. At constant temperature the printed set gives the 46 % of the proximate test at "
    "<<r1_T_046:.0f>> K.\n\n"
    "*Sign in Eq. 6.* As printed, without a minus sign in the exponent, the loss at a constant 1510 K is <<c2_printed_sign:.2f>> times the "
    "coal after 20 ms, which is impossible; with the minus sign it is <<c2_minus_sign:.3f>>. The page uses the minus sign, "
    "and R2 shows that the drawn curves do too.",
    a=100 * B["c1_share_1260"], b=100 * B["c1_share_1000"], **B)

# %% [markdown]
# ### R2. Heating times read back from the drawn curves
#
# The curves of Fig. 6 are Eq. 6 with the caption constants and the authors' histories, so they contain the histories. One heating time per
# curve is fitted. The result is **the page's reading of the drawn curves, not the authors' histories**. As a test, the end temperature
# is then freed as well: it should come back as the furnace temperature.
#
# The heating times are read with the printed constants, because the authors drew the curves with them. The refits of R5 keep these times, so they
# rest on the caption of Fig. 6 and on the exponential shape.

# %%
H, HE, HM, HR = (M.all_histories(FIG, P0, *a_) for a_ in ((), ("Tend",), ("m",), (None, "ramp")))
print("coal        T_f    tau (ms)  median |res|/error   mean rate 95 % (K/s)   free end T (K)   deviation")
for k_ in FIG.keys:
    h_ = H[k_]
    print(f"{k_[0]:<11}{k_[1]:5d}  {1e3 * h_['tau']:8.2f}  {h_['median']:12.2f}  {M.mean_rate(k_[1], h_['tau']):20.3g}"
          f"  {HE[k_]['Tend']:16.0f}  {100 * (HE[k_]['Tend'] / k_[1] - 1):10.1f} %")

COL = dict(zip(M.FURNACE, plt.cm.plasma(np.linspace(0.05, 0.85, 6))))
MARK = dict(zip(M.FURNACE, "^vsDdo"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, coal in zip(axes, M.COALS):
    for T_ in M.FURNACE[::-1]:
        t_, w_ = FIG.curves[coal, T_]
        o_ = np.argsort(t_)
        ax.plot(1e3 * t_[o_], 100 * w_[o_], color="0.75", lw=4, zorder=1)
        W_ = M.loss_competing(M.temperature(M.GRID.nodes, T_, H[coal, T_]["tau"]), M.GRID.h, P0)
        keep = M.GRID.t <= t_.max()
        ax.plot(1e3 * M.GRID.t[keep], 100 * W_[keep], color=COL[T_], lw=1.3, zorder=2)
        tp, wp, _ = FIG.points[coal, T_]
        ax.plot(1e3 * tp, 100 * wp, MARK[T_], color=COL[T_], mfc="white", ms=5, zorder=3, label=f"{T_} K")
    ax.set(title=coal, xlabel="residence time (ms)")
axes[0].set_ylabel("weight loss (% of d.a.f. coal)")
axes[1].legend(title="furnace", fontsize=8, loc="upper right")
fig.suptitle("Fig. 6, DIGITISED: drawn curves (grey), page with one heating time per curve (colour), measured symbols", fontsize=10)
plt.tight_layout()
plt.show()

# %%
say("All <<n>> curves come back: the worst median residual is <<c3_worst_median:.2f>> times the reading error. The heating times run from "
    "<<c5_tau_min_ms:.2f>> to <<c5_tau_max_ms:.1f>> ms and the mean rates from <<c5_rate_min_95:.0f>> to <<c5_rate_max_95:.0f>> K/s, "
    "against the printed $10^4$ to $2\\times10^5$ K/s (from <<c5_lowest:.0fd>> to <<c5_highest:.0fu>> K/s if the mean is taken over 90 "
    "to 99 % of the rise). The paper also prints times to heat the particles to the furnace temperature, \"about 5 to 50 ms\" (p. 414). The recovered histories take "
    "<<c5_time80_min_ms:.1f>> to <<c5_time80_max_ms:.0f>> ms for 80 % of the rise, <<c5_time90_min_ms:.1f>> to <<c5_time90_max_ms:.0f>> ms for 90 % and "
    "<<c5_time95_min_ms:.1f>> to <<c5_time95_max_ms:.0f>> ms for 95 %: the printed times fit best at 80 to 90 % of the rise, the printed rates at about 95 %. The freed end temperature stays within <<a:.1fu>> % of the furnace temperature up to 1740 K and within <<b:.1fu>> % for all "
    "curves; the largest deviation is at 2100 K, for both coals. "
    "There the fit returns <<c4_Tend_2100_lo:.0f>> K for the one coal and <<c4_Tend_2100_hi:.0f>> K for the other, not 2100 K: the exponential shape is only an approximation at 2100 K.\n\n"
    "The paper says that conditions were identical for both coals except at 1740 and 1940 K, where the bituminous coal was run with a higher "
    "carrier gas velocity (p. 414). The recovered times show the same: bituminous over lignite is <<c6_same_min:.2fd>> to <<c6_same_max:.2fu>> at the "
    "four shared conditions and at most <<c6_fast_max:.2fu>> at the other two.\n\n"
    "*Readings of the unprinted shape.* A constant heating rate followed by a hold fits the curves far worse (total cost <<rc:.0f>> against "
    "<<c3_total_cost:.0f>>, worst median <<rm:.1f>>). A stretched form $\\exp[-(t/\\tau)^m]$ with one more constant per curve gives "
    "$m$ = <<m0:.2f>> to <<m1:.2f>> from 1260 K up (worst median over all curves <<mm:.2f>>); at 1000 K the curve does not determine $m$ "
    "(<<n0:.1f>> and <<n1:.1f>>).",
    n=len(FIG.keys), a=100 * B["c4_dev_to_1740"], b=100 * B["c4_dev_all"], rc=sum(v["cost"] for v in HR.values()),
    rm=max(v["median"] for v in HR.values()), mm=max(v["median"] for v in HM.values()),
    m0=min(v["m"] for k, v in HM.items() if k[1] > 1000), m1=max(v["m"] for k, v in HM.items() if k[1] > 1000),
    n0=min(v["m"] for k, v in HM.items() if k[1] == 1000), n1=max(v["m"] for k, v in HM.items() if k[1] == 1000), **B)

# %% [markdown]
# ### R3. A test that needs no history
#
# A symbol above the bound of *The published model* would refute the constants for every history that stays at or below the furnace
# temperature. All symbols are used, the cut ones included, with 0.3 ms added to the time.

# %%
for k_, (t_, w_, whole_) in FIG.points.items():
    for tt_, ww_, bb_, ok_ in zip(t_, w_, M.isothermal_loss(k_[1], t_ + M.SIG_T, P0), whole_):
        if ww_ > bb_ + 0.01:
            print(f"{k_[0]} {k_[1]} K, {1e3 * tt_:.1f} ms: loss {ww_:.3f}, bound {bb_:.3f}{'' if ok_ else ' (symbol cut by the axis)'}")
say("<<c7_above>> of <<n>> digitised symbols lie more than 0.01 above the bound, all <<c7_above_bituminous>> bituminous, by at most "
    "<<c7_largest:.3fu>>. That is less than the collection loss of up to 0.05 that the paper reports for this coal, so no single symbol "
    "refutes the printed constants. At 1000 K a collection loss is a weak explanation: from the weight losses there the paper infers good collection (p. 416), and "
    "Fig. 2 (p. 415) has bituminous losses near zero up to 81 ms and one more symbol, of about 8 % at 201 ms, <<x:.2f>> above the bound. The printed constants are "
    "probably too slow for the bituminous coal at 1000 K, and too fast for the lignite, which Fig. 2 draws near or below zero there.", n=len(POINTS), x=0.08 - M.isothermal_loss(1000.0, 0.201 + M.SIG_T, P0), **B)

# %% [markdown]
# ### R4. Two reactions against one, with the printed constants

# %%
print("rms of the weight loss on the DIGITISED symbols (cut symbols left out), recovered histories")
for c_ in ("both", *M.COALS):
    print(f"  {c_:<11} n = {B['n_' + c_]:3d}   pair {B['c9_pair_' + c_]:.4f}   single {B['c9_single_' + c_]:.4f}   ratio {B['c9_ratio_' + c_]:.3f}")
ALLH = M.HISTORIES + ("ramp",)
print("\nthe same ratio, and refits, under other readings of the histories (tau scaled by 0.7 and 1.3; ramp = constant rate, then hold)")
print(f"{'history':<11} pair/single both  bituminous   refit/printed, largest over alpha1   consecutive/competing, 4 constants, both")
HT = {}
for h_ in ALLH:
    s_, sb_ = M.Symbols(FIG, h_), M.Symbols(FIG, h_, M.COALS[1:])
    pr_ = s_.rms("compete", P0)
    HT[h_] = (pr_ / s_.rms("single", C0.single), sb_.rms("compete", P0) / sb_.rms("single", C0.single),
              max(M.cached_fit(FIG, "compete", 4, a_, h_, M.COALS)["rms"] for a_ in C0.alphas) / pr_,
              M.cached_fit(FIG, "consec", 4, 0.3, h_, M.COALS)["rms"] / M.cached_fit(FIG, "compete", 4, 0.3, h_, M.COALS)["rms"])
    print(f"{h_:<11} {HT[h_][0]:16.2f}  {HT[h_][1]:10.2f}  {HT[h_][2]:22.2f}  {HT[h_][3]:34.2f}")
say("With the recovered histories the pair has <<c9_ratio_both:.2f>> times the rms of the single reaction for both coals together and "
    "<<c9_ratio_lignite:.2f>> times for the lignite. For the bituminous coal it is a tie (<<c9_ratio_bituminous:.3f>>). "
    "The tie rests on the yields by weight difference: with 0.10 added to the bituminous symbols above 30 % loss (a step CHOSEN here, for the condensed matter that the paper says may have been "
    "collected with the char, pp. 418 and 423), the pair has <<r4_cond_ratio_bituminous:.2f>> of the rms of the single reaction. The abstract claims the better "
    "fit for all conditions together, and there it holds. This compares two printed sets, six constants against three; the authors found the "
    "single-reaction constants from slopes (p. 418), not from a fit to these symbols. A refitted single reaction (three fitted constants, final yield <<r4_single_refit_V:.2f>>) has an rms of "
    "<<r4_single_refit_both:.3f>>, below the printed pair (<<c9_pair_both:.3f>>); the refitted pair with $\\alpha_1$ = 0.3 (four) has <<r4_pair_refit_both:.3f>>. Per coal the refitted "
    "single reaction has <<r4_single_refit_lignite:.3f>> (lignite) and <<r4_single_refit_bituminous:.3f>> (bituminous).\n\n"
    "The printed pair stays ahead of the printed single reaction as long as the heating times are longer than <<r4_flip_tau:.2f>> times the recovered ones. With heating times 0.7 times as long, or with a constant "
    "heating rate, the single reaction is closer for both coals together (<<a:.2f>> and <<b:.2f>>).\n\n"
    "*Scatter.* Symbols of one series within 1 ms of each other scatter with a standard deviation of <<r4_scatter:.3f>> (<<r4_scatter_dof>> degrees of "
    "freedom). *One place where the curves miss both coals:* at 1740 K the bituminous coal, heated faster, gives <<c:.1f>> % (<<r4_1740_n_bituminous>> symbols from 25 ms) "
    "and the lignite <<d:.1f>> % (<<r4_1740_n_lignite>> symbols from 45 ms), while the drawn curves end at <<e:.1f>> and <<f:.1f>> %. Coal and heating "
    "rate change together here, so this does not separate them.",
    a=HT["tau x 0.7"][0], b=HT["ramp"][0], c=100 * B["r4_1740_bituminous"], d=100 * B["r4_1740_lignite"],
    e=100 * FIG.curves["bituminous", 1740][1].max(), f=100 * FIG.curves["lignite", 1740][1].max(), **B)

# %% [markdown]
# ### R5. What the symbols fix: refits
#
# $\alpha_1$ is set to a value from 0 to 0.5 ($\alpha_2 = 1$) and the four rate constants are refitted to the symbols of both coals. Beside it,
# the consecutive scheme of the printed discussion with the same number of fitted constants.

# %%
FITS = {a_: M.cached_fit(FIG, "compete", 4, a_, "exp", M.COALS) for a_ in C0.alphas}
print("competing, alpha2 = 1, both coals (DIGITISED symbols); printed set: rms "
      f"{B['c9_pair_both']:.4f}; yields for a linear ramp to 2100 K, complete")
print("alpha1   rms     rms/printed   rms per start      E1, E2 (kcal/mol)   yield 1e3     1e4     1e5 K/s")
for a_, q_ in FITS.items():
    y_ = [M.ramp_yield(b_, 2100.0, q_["pair"]) for b_ in (1e3, 1e4, 1e5)]
    print(f"{a_:4.1f}   {q_['rms']:.4f}   {q_['rms'] / B['c9_pair_both']:8.3f}     " + ", ".join(f"{s_:.4f}" for s_ in q_["starts"])
          + f"   {q_['pair'].E1 / 1e3:6.1f}, {q_['pair'].E2 / 1e3:5.1f}     {y_[0]:9.3f} {y_[1]:7.3f} {y_[2]:7.3f}")
C4, C6, K6 = (M.cached_fit(FIG, k_, n_, 0.3, "exp", M.COALS) for k_, n_ in (("consec", 4), ("consec", 6), ("compete", 6)))
for n_, q_ in (("consecutive, alpha1 = 0.3, alpha2 = 1", C4), ("consecutive, both alphas free", C6), ("competing, both alphas free", K6)):
    print(f"{n_:<38} rms {q_['rms']:.4f}   E1 {q_['pair'].E1 / 1e3:.0f}, E2 {q_['pair'].E2 / 1e3:.0f} kcal/mol, "
          f"alpha1 {q_['pair'].a1:.2f}, alpha2 {q_['pair'].a2:.2f}")
print("\nthe two long-hold lignite symbols of Fig. 2: loss predicted by the refits to Fig. 6, and refits with the two symbols added")
print("alpha1   consecutive: " + ", ".join(f"{T_} K" for _, T_, _, _ in FIG.long) + "   competing: the same     rms with the two symbols: consecutive, competing, ratio")
for a_ in M.LOW_ALPHAS + M.LONG_ALPHAS:
    l_ = ["  ".join(f"{M.loss_at(FIG, k_, M.cached_fit(FIG, k_, 4, a_, 'exp', M.COALS)['pair'], c_, T_, t_):.3f}" for c_, T_, t_, _ in FIG.long)
          for k_ in ("consec", "compete")]
    s_ = [M.cached_fit(FIG, k_, 4, a_, "exp", M.COALS, long="as drawn")["rms"] for k_ in ("consec", "compete")]
    print(f"{a_:4.1f}     {l_[0]:>24}   {l_[1]:>22}   {s_[0]:22.4f}, {s_[1]:.4f}, {s_[0] / s_[1]:.3f}"
          f"   (Fig. 6 alone: {M.scheme_ratio(FIG, a_):.3f})")
print("measured " + "  ".join(f"{w_:.3f}" for *_, w_ in FIG.long))
print("\nthe same refits with alpha2 below 1, and with both yields free")
print("alpha1  alpha2    rms     yield 1e3     1e4     1e5 K/s")
for k_, q_ in M.refits_other_yields(C0, FIG).items():
    y_ = [M.ramp_yield(b_, 2100.0, q_["pair"]) for b_ in (1e3, 1e4, 1e5)]
    print(f"{q_['pair'].a1:5.2f}  {q_['pair'].a2:6.2f}   {q_['rms']:.4f}   {y_[0]:9.3f} {y_[1]:7.3f} {y_[2]:7.3f}"
          + ("   both free" if k_ == "free" else "") + ("   (E on a bound)" if q_["room"] < C0.room else ""))
print("\nrms per coal, competing with alpha2 = 1")
print("alpha1      " + "  ".join(f"{a_:6.1f}" for a_ in C0.alphas))
for c_ in M.COALS:
    print(f"{c_:<11} " + "  ".join(f"{B[f'r5_rms_{c_}_{10 * a_:.0f}']:.4f}" for a_ in C0.alphas))
print("\nchoice of symbols, consecutive over competing (4 constants, both coals):")
for n_, kw_ in (("cut symbols left out", {}), ("all symbols", {"cut": True}), ("from 5 ms", {"t_min": 5e-3})):
    s_ = M.Symbols(FIG, **kw_)
    print(f"  {n_:<22} n = {s_.w.size}: {M.fit_rates(s_, 'consec')['rms'] / M.fit_rates(s_, 'compete')['rms']:.2f}")

# %%
HITS = [q_ for q_ in M.tabulated_fits() if M.cached_fit(FIG, *q_)["room"] < C0.room]
print("tabulated 4-constant fits that end on a bound (scheme, alpha1, history, coals, bound reached):")
for q_ in HITS:
    f_ = M.cached_fit(FIG, *q_)
    w_ = M.cached_fit(FIG, *q_, (), False, True)
    print(f"  {q_[0]:<8} {q_[2]:.1f}  {q_[3]:<10} {'+'.join(q_[4]):<20} E1 = {f_['pair'].E1 / 1e3:.0f} kcal/mol, rms {f_['rms']:.4f}; "
          f"E from 0.001 to 400 kcal/mol: rms {w_['rms']:.4f}")
SHORT = M.cached_fit(FIG, "compete", 4, 0.0, "tau x 0.7", M.COALS[:1])
say("**Pooled.** Each four-constant refit is closer to the symbols than the printed set: <<c10_ratio_min:.2fd>> to <<c10_ratio_max:.2fu>> of its rms, and with any one "
    "series deleted, for all six values of $\\alpha_1$, the ratio stays below <<c10_deletion_max:.2fu>>. The rms hardly depends on $\\alpha_1$: it is within 5 % of its lowest value "
    "up to $\\alpha_1$ = <<r5_edge_both:.2f>>.\n\n"
    "**Per coal the picture differs.** The bituminous coal has its lowest rms at $\\alpha_1$ = <<r5_best_bituminous:.2f>> and is within 5 % of it from "
    "<<r5_low_edge_bituminous:.2f>> to <<r5_edge_bituminous:.2f>> (<<z:.1f>> % above it at 0). The lignite prefers a low $\\alpha_1$: the rms is <<r5_rms_lignite_0:.4f>> at 0, <<r5_rms_lignite_1:.4f>> at 0.1, "
    "<<r5_rms_lignite_2:.4f>> at 0.2 and <<r5_rms_lignite_3:.4f>> at 0.3, within 5 % of the lowest up to <<r5_edge_lignite:.2f>>. The value 0 is not a best estimate: from "
    "0 to 0.2 the first energy runs to its lower bound of 1 kcal/mol, so the low rms rests on a first reaction that hardly depends on temperature. "
    "With that energy held at <<held:.0f>> kcal/mol the rms at 0 is <<r5_held_rms_lignite_0:.3f>>, against <<r5_held_rms_lignite_3:.3f>> at 0.3. "
    "This holds for the recovered histories: with heating times 0.7 times as long the first energy at 0 is <<short_E1:.0f>> kcal/mol, off its bound, at an rms of <<short_rms:.3f>>.\n\n"
    "**Consecutive scheme.** With four fitted constants each, its rms is <<c12_ratio_both:.2f>> of the competing one for both coals, "
    "<<c12_ratio_lignite:.2f>> for the lignite and <<c12_ratio_bituminous:.2f>> for the bituminous coal; over the four exponential and stretched readings of the "
    "histories the ratio runs from <<c12_ratio_min:.2fd>> to <<c12_ratio_max:.2fu>>. Leaving out one furnace temperature at a time, with a first yield of 0.3 in both, it predicts the left-out symbols better at "
    "<<r5_left_out_better>> of <<nT>> temperatures; with first yields of 0, 0.1, 0.2, 0.4 and 0.5 at <<r5_left_out_better_0>>, <<r5_left_out_better_1>>, <<r5_left_out_better_2>>, <<r5_left_out_better_4>> and <<r5_left_out_better_5>> (fits that end on a bound are included). With both yields free (six constants) it reaches the lowest rms of the fits to both coals with the recovered histories, <<r5_consec6_rms:.4f>>, with a final yield of "
    "<<r5_consec6_final:.3f>>. The ratio depends on the first yield: with $\\alpha_1$ = 0, 0.1 and 0.2 in both schemes it is <<c12_ratio_a0:.2f>>, <<c12_ratio_a1:.2f>> and <<c12_ratio_a2:.2f>> "
    "on Fig. 6, and <<c12_fig2_ratio_a0:.2f>>, <<c12_fig2_ratio_a1:.2f>> and <<c12_fig2_ratio_a2:.2f>> with the long holds below (the consecutive fits at 0.1 end on the upper bound of $E_1$; "
    "wider bounds give <<w:.3f>> instead of <<c12_ratio_a1:.3f>> on Fig. 6). So 0.3 is the most favourable of the six values for the consecutive scheme on Fig. 6. This does not make it the right scheme: its first energy of about <<E:.0f>> kcal/mol (four constants) is a fit value.\n\n"
    "**The long holds of Fig. 2.** The lignite symbols are <<m1:.0f>> % at 1740 K after <<n1:.0f>> ms and <<m2:.0f>> % at 1510 K after <<n2:.0f>> ms. With $\\alpha_2 = 1$ the consecutive "
    "fit to Fig. 6 with the lowest rms ($\\alpha_1$ = 0.3, of 0.3, 0.4 and 0.5) gives <<p1:.0f>> and <<p2:.0f>> % there. With $\\alpha_1$ = 0.5 it passes nearer, <<p3:.0f>> and <<p4:.0f>> %, at an rms of "
    "<<r5_consec_a5_rms:.4f>> on Fig. 6 that is larger but still not above that of the competing scheme at the same $\\alpha_1$ = 0.5, its highest of the six (<<r5_compete_a5_rms:.4f>>). With both yields free it gives <<p5:.0f>> and <<p6:.0f>> %; the competing "
    "refits (four constants each, $\\alpha_2$ = 1) give <<q1:.0f>> to <<q2:.0f>> % and <<q3:.0f>> to <<q4:.0f>> %. With the two symbols in the fit the ratio of the rms rises from <<c12_ratio_both:.2f>> to "
    "<<c12_fig2_ratio_a3:.2f>> for both coals and from <<c12_ratio_lignite:.2f>> to <<c12_fig2_ratio_lignite:.2f>> for the lignite; at $\\alpha_1$ = 0.4 and 0.5 it is "
    "<<c12_fig2_ratio_a4:.2f>> and <<c12_fig2_ratio_a5:.2f>> (<<u4:.2f>> and <<u5:.2f>> on Fig. 6 alone). So the two schemes with four constants are then about equal, and these data do not decide between them. "
    "With both yields free, six constants each, the consecutive scheme keeps the lower rms (ratio <<c12_fig2_ratio_free:.2f>>)."
    "\n\n"
    "**Bounds.** <<r5_hits>> of the <<r5_fits>> tabulated fits end on a bound of $E_1$ (listed above). Two of them are consecutive fits with heating "
    "times 1.3 times as long, at 100 kcal/mol. With wider bounds their ratio to the competing scheme falls from <<c12_slow_both:.3f>> to <<c12_slow_wide_both:.3f>> "
    "(both coals) and from <<c12_slow_lignite:.3f>> to <<c12_slow_wide_lignite:.3f>> (lignite): for both coals the consecutive scheme stays closer either way, for the lignite the order turns with the bounds. "
    "One more fit, $\\alpha_1$ = 0.5 with $\\alpha_2$ = 0.65, is outside this count and ends on the upper bound of $E_2$ (150 kcal/mol). It sets the lowest yield at $10^5$ K/s "
    "in R6 (<<r6_other_fast_min:.3f>>); with wider bounds $E_2$ is <<r5_wide_E2:.0f>> and the yield <<r6_wide_fast:.3f>>.\n\n"
    "**No scheme reaches the scatter.** With the recovered histories the lowest rms for both coals is <<r5_best_over_scatter:.1f>> times the replicate standard deviation. "
    "With heating times 0.7 times as long the refits of both schemes come closer to the symbols (consecutive <<r5_short_consec_rms:.3f>>, competing <<r5_short_compete_rms:.3f>>, four "
    "constants each), and the consecutive scheme has no advantage. The residuals are larger than "
    "the scatter, so the page gives no confidence intervals.",
    w=M.cached_fit(FIG, "consec", 4, 0.1, "exp", M.COALS, (), False, True)["rms"] / FITS[0.1]["rms"],
    z=100 * (B["r5_zero_ratio_bituminous"] - 1), E=C4["pair"].E1 / 1e3, nT=len(M.FURNACE), held=C0.held_E1,
    short_E1=SHORT["pair"].E1 / 1e3, short_rms=SHORT["rms"],
    n1=1e3 * FIG.long[0][2], n2=1e3 * FIG.long[1][2], u4=M.scheme_ratio(FIG, 0.4), u5=M.scheme_ratio(FIG, 0.5),
    m1=100 * FIG.long[0][3], m2=100 * FIG.long[1][3], p1=100 * B["fig2_consec_a3_1740"], p2=100 * B["fig2_consec_a3_1510"],
    p3=100 * B["fig2_consec_a5_1740"], p4=100 * B["fig2_consec_a5_1510"], p5=100 * B["fig2_consec_free_1740"], p6=100 * B["fig2_consec_free_1510"],
    q1=100 * B["fig2_compete_min_1740"], q2=100 * B["fig2_compete_max_1740"], q3=100 * B["fig2_compete_min_1510"], q4=100 * B["fig2_compete_max_1510"], **B)

# %% [markdown]
# ### R6. Heating rate and final temperature

# %%
print("printed constants: yield after a linear ramp to T_f and a hold until complete; half = rate at which half has reacted on arrival at T_f")
print("rate (K/s)" + "".join(f"{T_:>9d}" for T_ in M.FURNACE))
for b_ in (1e3, 1e4, 1e5, 2e5):
    print(f"{b_:9.0e} " + "".join(f"{M.ramp_yield(b_, T_, P0):9.4f}" for T_ in M.FURNACE))
print("constant T" + "".join(f"{M.selectivity(T_, P0):9.4f}" for T_ in M.FURNACE))
print("half (K/s)" + "".join(f"{M.rate_half(T_, P0):9.3g}" for T_ in M.FURNACE))

beta = np.logspace(2, 6, 81)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
ax.axvspan(1e4, 2e5, color="0.9", zorder=0, label="heating rates of the paper")
for a_, col_ in zip(C0.alphas, plt.cm.viridis(np.linspace(0.0, 0.85, 6))):
    ax.semilogx(beta, [M.ramp_yield(b_, 2100.0, FITS[a_]["pair"]) for b_ in beta], color=col_, label=rf"refit, $\alpha_1$ = {a_:.1f}")
ax.semilogx(beta, [M.ramp_yield(b_, 2100.0, P0) for b_ in beta], "k--", label="printed constants")
ax.axhline(B["r5_consec6_final"], color="tab:red", ls=":", label="consecutive, yields free")
ax.set(xlabel="heating rate (K/s)", ylabel="yield after a ramp to 2100 K (-)", ylim=(0, 0.8))
ax.legend(fontsize=7, loc="lower right")
ax = axes[1]
for c_, mk_, col_ in (("both", "o-", "k"), ("lignite", "s-", "tab:blue"), ("bituminous", "^-", "tab:orange")):
    y_ = [FITS[a_]["rms"] if c_ == "both" else B[f"r5_rms_{c_}_{10 * a_:.0f}"] for a_ in C0.alphas]
    ax.plot(C0.alphas, y_, mk_, color=col_, label=c_ + " coals" * (c_ == "both"))
ax.axhline(B["c9_pair_both"], color="k", ls="--", label="printed set, both coals")
ax.axhline(B["r4_scatter"], color="0.5", ls=":", label="replicate scatter")
ax.set(xlabel=r"$\alpha_1$ (-)", ylabel="rms on the digitised symbols (-)", ylim=(0, 0.1))
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.show()

# %%
YH = [M.ramp_yield(1e5, 2100.0, M.cached_fit(FIG, "compete", 4, a_, h_, M.COALS)["pair"]) for h_ in M.HISTORIES[1:] for a_ in C0.alphas]
say("With the printed constants the yield to 2100 K rises from <<r6_slow:.3f>> at $10^3$ K/s through <<r6_mid:.3f>> at $10^4$ to <<r6_fast:.3f>> at $10^5$ K/s. "
    "At $10^4$ K/s the coal is consumed before 1940 K, so a higher final temperature adds nothing (difference below 1e-4 between 1940 and 2100 K). At 1260 K the heating rate "
    "hardly matters: $10^5$ instead of $10^4$ K/s adds <<c13_cool:.4f>>, because most coal reacts during the hold.\n\n"
    "The refits spread as follows at 2100 K: <<c11_fast_spread:.3f>> at $10^5$ K/s, <<c11_mid_spread:.3f>> at $10^4$ K/s and <<c11_slow_spread:.3f>> at $10^3$ K/s. "
    "The last number is about an extrapolation: the paper has no data at $10^3$ K/s. Heated at $10^5$ K/s to a lower final temperature and held until the coal has reacted, "
    "the refits differ by <<c11_hold_spread:.2f>> at 1260 K, <<c11_1400_spread:.2f>> at 1400 K and <<c11_1510_spread:.2f>> at 1510 K, against the limit of 0.04 set for agreement. If $\\alpha_2$ is refitted or lowered as well, the ranges are "
    "<<r6_other_fast_min:.3fd>> to <<r6_other_fast_max:.3fu>> at $10^5$, <<r6_other_mid_min:.3fd>> to <<r6_other_mid_max:.3fu>> at $10^4$ and "
    "<<r6_other_slow_min:.3fd>> to <<r6_other_slow_max:.3fu>> at $10^3$ K/s. With $\\alpha_2 = 1$ and the stretched, 0.7 times and 1.3 times "
    "readings of the histories, the refits give <<h0:.3fd>> to <<h1:.3fu>> at $10^5$ K/s.\n\n"
    "**Limits of the range.** The upper limit 0.5 of $\\alpha_1$ is CHOSEN. Refits stay closer to the symbols than the printed set up to $\\alpha_1$ = <<r5_alpha_tie:.2f>> (on a bound of "
    "$\\ln k_2$ from about <<r5_alpha_bound:.2f>>). The spread at $10^5$ K/s passes 0.04, the limit set for agreement, at $\\alpha_1$ = <<r6_alpha_spread:.2f>>. It also passes it "
    "(<<r6_other_fast_spread:.3f>>) when $\\alpha_2$ may fall to 0.65, and for each coal alone, over the same six values of $\\alpha_1$: <<r6_lignite_fast_min:.3fd>> to "
    "<<r6_lignite_fast_max:.3fu>> for the lignite, <<r6_bituminous_fast_min:.3fd>> to <<r6_bituminous_fast_max:.3fu>> for the bituminous coal. "
    "At $10^4$ K/s the refits to the lignite alone run from <<r6_lignite_mid_min:.2f>> to <<r6_lignite_mid_max:.2f>> (bituminous coal alone <<r6_bituminous_mid_min:.2f>> to "
    "<<r6_bituminous_mid_max:.2f>>); the three lowest ($\\alpha_1$ = 0 to 0.2) fit the lignite best but end on the bound of $E_1$, so these data hardly fix the lignite yield there. Lowering the symbols by the printed upper limits of the "
    "collection losses (0.02 and 0.05) moves the range to <<r6_loss_fast_min:.3fd>> to <<r6_loss_fast_max:.3fu>>. "
    "Adding 0.10 to the bituminous symbols above 30 % loss (a step CHOSEN here, for the condensed matter that may have been collected with the char: \"about 10 percent by weight of the bituminous coal\", "
    "p. 423; above a loss of 30 % the weight-difference and ash-tracer methods of p. 418 agree within ten percent for the bituminous coal), moves it to <<r6_cond_fast_min:.3f>> to <<r6_cond_fast_max:.3f>>. Between the six values the yield at $10^5$ K/s goes slightly lower, to "
    "<<r6_low_fast:.3f>> at $\\alpha_1$ = <<r6_low_alpha:.2f>>.\n\n"
    "**In the recovered histories no run combines $10^4$ K/s with 2100 K.** The slow runs (<<s1:.1f>> to <<s2:.1f>> $\\times 10^4$ K/s) are those at 1000 to 1510 K; the 2100 K runs heated at <<s3:.1f>> to <<s4:.1f>> "
    "$\\times 10^5$ K/s.\n\n"
    "**Across schemes.** The consecutive scheme with $\\alpha_2 = 1$ has no final yield below 1. For the same ramp ($10^5$ K/s to 2100 K, $\\alpha_1$ = 0.3) it gives <<r6_hold_10:.2f>> after a hold of "
    "10 ms, <<r6_hold_20:.2f>> after 20 ms and <<r6_hold_50:.2f>> after 50 ms. With both yields free it ends at <<r5_consec6_final:.3f>>.\n\n"
    "**What could separate the schemes.** Long holds, though not from every refit. For the consecutive scheme with both yields free (six constants, against four in each competing refit), 1260 K and more than <<r6_part_time:.2f>> s would separate it from the competing refit "
    "with $\\alpha_1$ = 0.3 by 0.10, but from the refit with $\\alpha_1$ = 0.5 it differs by at most <<r6_part_gap_a5:.3f>> up to 3 s. The symbols of the paper end near 0.2 s.",
    s1=B["c5_rate_min_95"] / 1e4, s2=B["c5_rate_to1510_max_95"] / 1e4, s3=B["c5_rate_2100_min_95"] / 1e5, s4=B["c5_rate_max_95"] / 1e5, h0=min(YH), h1=max(YH), **B)

# %% [markdown]
# ### R7. Is the particle isothermal?
#
# The paper computes one temperature per particle and does not test that. Here the surface follows the recovered history of the bituminous
# coal at three furnace temperatures (heating times rounded: 2.95, 4.64 and 25.8 ms at 2100, 1740 and 1510 K) and the interior is heated by conduction.

# %%
print("yield of the sphere at 2100 K (finite volumes) against the exact temperature series")
print("Lam      n    yield        gap to series   order against the series   order from three grids")
SPH = {}
for L_ in (1.0, 10.0, 30.0):
    ref_ = M.sphere_series(2100, M.SPHERES[2100], L_)
    r_ = observed_orders(lambda n: M.sphere_yield(L_, n), M.LADDER)
    e_ = np.array([M.sphere_yield(L_, n) - ref_ for n in M.LADDER])
    SPH[L_] = e_
    for i_, n_ in enumerate(M.LADDER):
        o1 = f"{np.log2(abs(e_[i_ - 1] / e_[i_])):.2f}" if i_ else ""
        o2 = f"{r_['orders'][0]:.2f}" if i_ == 2 else ""
        print(f"{L_:4.0f} {n_:5d}   {ref_ + e_[i_]:.7f}   {e_[i_]:12.2e}   {o1:>20}   {o2:>22}")

lam = np.linspace(0.05, 30.0, 61)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
ax = axes[0]
sol_ = M.SphereModel(2100, M.SPHERES[2100], B["c16_Lam"], n=40)
xc_ = 0.5 * (sol_.x_f[1:] + sol_.x_f[:-1])
for t_, col_ in zip((0.25, 0.5, 1.0, 2.0, 3.0), plt.cm.plasma(np.linspace(0.05, 0.85, 5))):
    u_ = sol_.solve(int(40 * t_), t_end=t_)["u"]
    ax.plot(xc_, 300 + 1800 * u_[:, 0], color=col_, label=rf"$t/\tau$ = {t_:g}")
ax.set(xlabel="r / R_p (-)", ylabel="T (K)", title=rf"44 µm, 2100 K furnace, $\Lambda$ = {B['c16_Lam']:.2f}", ylim=(300, 2500))
ax.legend(fontsize=8, ncol=3, loc="upper left")
ax = axes[1]
for (T_, tau_), col_ in zip(M.SPHERES.items(), ("tab:red", "tab:orange", "tab:blue")):
    iso_ = M.sphere_series(T_, tau_, 0.0)
    ax.plot(lam, [iso_ - M.sphere_series(T_, tau_, float(L_)) for L_ in lam], color=col_, label=f"{T_} K")
ax.axhline(0.01, color="0.4", ls=":", lw=1)
ax.set(xlabel=r"$\Lambda = R_p^2/(a_{th}\tau)$ (-)", ylabel="yield lost to conduction (-)", title="loss against the isothermal particle")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
LOSS44 = {T_: M.sphere_series(T_, t_, 0.0) - M.sphere_series(T_, t_, (0.5 * C0.diameter) ** 2 / (C0.a_th * t_)) for T_, t_ in M.SPHERES.items()}
say("At the upper opening taken for the paper's mesh cut (44 µm, not printed) and $a_{th} = 10^{-7}$ m²/s, $\\Lambda$ = <<c16_Lam:.2f>> at 2100 K. The surface runs up to <<c16_lag_K:.0f>> K ahead of the centre "
    "(<<c16_lag_K_Lam1:.0f>> K at $\\Lambda$ = 1), so the particle is not isothermal. Its yield is still that of an isothermal particle: the loss is below 1e-4 (<<l:.1e>>). The interior follows the surface history "
    "with a pure delay once the start has died out (<<d:.3f>> heating times at the centre for $\\Lambda$ = 1), and a delay does not change a final yield.\n\n"
    "At the same size and diffusivity the loss is <<l2:.1e>> at 1740 K and <<l3:.1e>> at 1510 K, where the slower heating makes $\\Lambda$ smaller. "
    "The yield falls by 0.01 at $\\Lambda$ = <<c17_Lam_2100:.1f>>, <<c17_Lam_1740:.1f>> and <<c17_Lam_1510:.1f>> at 2100, 1740 and 1510 K. At 2100 K that is a diameter of "
    "<<c17_size_um:.0f>> µm for $a_{th} = 10^{-7}$ m²/s and <<s3:.0f>> µm for $3\\times10^{-7}$ m²/s. This assumes that the surface history stays the same. A larger "
    "particle also heats more slowly as a whole, and that alone lowers the yield of an isothermal particle by 0.01 at <<c17_heat_lin_um:.0f>> µm (heating time in proportion to the diameter) "
    "or <<c17_heat_sq_um:.0f>> µm (in proportion to its square), from 44 µm. So <<c17_size_um:.0f>> µm is not a size limit.",
    l=B["c16_loss"], l2=LOSS44[1740], l3=LOSS44[1510], d=-np.log(np.sin(1.0)), s3=B["c17_size_um"] * np.sqrt(3.0), **B)

# %% [markdown]
# ## Validation
#
# None of these checks uses the data.

# %%
say("- **Gauss sums against an ODE solver** (competing and consecutive scheme, 1510 K, 50 to 200 ms): largest gap below 1e-6 (here <<v_ode_gap:.1e>>).\n"
    "- **Linear ramps**: the exponential integral with Gauss quadrature against an ODE solver, three ramps: below 1e-9 (here <<v_ramp_gap:.1e>>).\n"
    "- **The bound of R3** on 300 seeded random histories of 60 steps: no loss exceeds it (largest excess below 1e-12; here <<c8_excess:.1e>>). The "
    "stepped loss is exact for these histories.\n"
    "- **Sphere, order** at $\\Lambda$ = 10 on 10, 20 and 40 cells with 200, 400 and 800 time steps, against the exact series: <<c14_order_min:.2f>> and <<c14_order_max:.2f>>; from three grids, without "
    "a reference: <<c14_self:.2f>>. **Limit:** the gap to the series on 40 cells is <<c15_gap:.1e>>. The series shares the rate constants with the finite "
    "volumes, not the space or time discretisation. **Solver tolerance:** a hundredfold looser Newton tolerance moves the yield by less than 1.7e-8 "
    "(here <<c15_tolerance:.0e>>), a thousandth of that gap.\n"
    "- **Identity, by construction:** held to completion, the consecutive scheme gives $\\alpha_1 + (1-\\alpha_1)\\alpha_2$ after fast and slow heating, to below 1e-12 "
    "(here <<id_final_yield:.0e>>). This checks the code, not the scheme.", **B)

# %% [markdown]
# Each claim below is registered with its check. The break table then injects one defect, or one competing reading, at a time and
# shows which claims fail. A row that starts with "sensitivity" swaps a CHOSEN value or reading for its alternative; it is not a defect.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_share_1260", "bound", dict(min=0.30, basis=CH, note="share of reaction 2 in the volatiles")),
    ("c1_share_1000", "value", V(1e-6)),
    ("c1_T_share_1pct", "bound", dict(max=800.0, basis=CH, note="K")),
    ("r1_T_equal", "value", V(1e-6)), ("r1_T_046", "value", V(1e-6)),
    ("c2_printed_sign", "bound", dict(min=1.0, basis="theory", note="a loss above 1 is impossible")),
    ("c2_minus_sign", "value", V(1e-6)),
    ("c3_worst_median", "bound", dict(max=1.5, basis=CH, note="reading errors, worst of 12 DIGITISED curves")),
    ("c3_total_cost", "value", V(1e-3)),
    ("c4_dev_to_1740", "bound", dict(max=0.02, basis=CH, note="free end temperature, curves up to 1740 K")),
    ("c4_dev_all", "bound", dict(max=0.08, basis=CH, note="the same, all curves")),
    ("c5_lowest", "bound", dict(min=1e4 / 1.25, basis=CH, note="K/s, lowest of the 90, 95 and 99 % means")),
    ("c5_highest", "bound", dict(max=2e5 * 1.25, basis=CH, note="K/s, highest of the 90, 95 and 99 % means")),
    ("c5_rate_min_95", "value", V(1e-3)), ("c5_rate_max_95", "value", V(1e-3)),
    ("c5_tau_min_ms", "value", V(1e-3)), ("c5_tau_max_ms", "value", V(1e-3)),
    *[(f"c5_time{a_}_{e_}_ms", "value", V(1e-3)) for a_ in (80, 90, 95) for e_ in ("min", "max")],
    ("c6_same_min", "bound", dict(min=0.85, basis=CH, note="bituminous over lignite heating time, shared conditions")),
    ("c6_same_max", "bound", dict(max=1.15, basis=CH, note="the same, largest")),
    ("c6_fast_max", "bound", dict(max=0.5, basis=CH, note="the same at 1740 and 1940 K")),
    ("c7_largest", "bound", dict(max=0.05, basis=CH, note="DIGITISED symbols; printed collection loss, bituminous")),
    ("c7_above", "exact", dict(margin=B["c7_margin"], min_margin=1e-4, note="symbols more than 0.01 above the bound; margin in weight loss")),
    ("c7_above_bituminous", "exact", dict(note="of these, bituminous")),
    ("c8_excess", "bound", dict(max=1e-12, basis="theory", note="300 seeded histories")),
    ("c9_ratio_both", "bound", dict(max=0.90, basis=CH, note="rms pair over single, DIGITISED symbols, recovered histories")),
    ("c9_ratio_lignite", "bound", dict(max=0.90, basis=CH, note="the same, lignite")),
    ("c9_ratio_bituminous", "bound", dict(min=0.95, max=1.05, basis=CH, note="the same, bituminous: a tie")),
    ("c9_pair_both", "value", V(1e-3)), ("c9_single_both", "value", V(1e-3)),
    ("n_both", "exact", dict(note="symbols not cut by an axis")),
    ("r4_scatter", "value", V(1e-6)), ("r4_scatter_dof", "exact", {}),
    ("r4_1740_bituminous", "value", V(1e-6)), ("r4_1740_lignite", "value", V(1e-6)),
    ("r4_1740_n_bituminous", "exact", {}), ("r4_1740_n_lignite", "exact", {}),
    ("c10_ratio_max", "bound", dict(max=1.0, basis=CH, note="rms of the refits over the printed set, both coals")),
    ("c10_deletion_max", "bound", dict(max=1.0, basis=CH, note="the same with any one series left out, all alpha1")),
    ("c10_ratio_min", "value", V(1e-3)), ("c10_range", "value", V(2e-2)),
    ("c11_fast_spread", "bound", dict(max=0.04, basis=CH, note="yield at 1e5 K/s to 2100 K over the refits")),
    ("c11_slow_spread", "bound", dict(min=0.20, basis=CH, note="the same at 1e3 K/s, below the range of the paper")),
    ("c11_hold_spread", "bound", dict(min=0.10, basis=CH, note="the same at 1e5 K/s to 1260 K, held until the coal has reacted")),
    ("c11_mid_spread", "value", V(1e-2)),
    ("c11_fast_min", "value", V(5e-3)), ("c11_fast_max", "value", V(5e-3)),
    ("c11_mid_min", "value", V(5e-3)), ("c11_mid_max", "value", V(5e-3)),
    ("c11_slow_min", "value", V(1e-2)), ("c11_slow_max", "value", V(1e-2)),
    ("r5_other_ratio_max", "bound", dict(max=1.0, basis=CH, note="rms over the printed set when alpha2 is 0.65, 0.8 or free too")),
    ("r6_other_fast_min", "value", V(5e-3)), ("r6_other_fast_max", "value", V(5e-3)),
    ("r5_best_lignite", "bound", dict(max=0.05, basis=CH, note="lowest rms at the low end of alpha1; E1 on its bound there")),
    ("r5_best_bituminous", "value", V(2e-2)),
    ("r5_edge_both", "value", V(1e-2)), ("r5_edge_lignite", "value", V(1e-2)), ("r5_edge_bituminous", "value", V(1e-2)),
    *[(f"r5_rms_lignite_{i}", "value", V(2e-3)) for i in (0, 1, 2, 3)],
    ("r5_hits", "exact", dict(margin=B["r5_hits_margin"], min_margin=1e-4, note="tabulated fits that end on a bound")),
    ("c12_ratio_max", "bound", dict(max=1.10, basis=CH, note="rms consecutive over competing, 4 constants, 4 histories, per coal and pooled")),
    ("c12_ratio_min", "value", V(3e-3)),
    ("c12_ratio_both", "value", V(3e-3)), ("c12_ratio_lignite", "value", V(3e-3)), ("c12_ratio_bituminous", "value", V(3e-3)),
    ("c12_slow_both", "value", V(3e-3)), ("c12_slow_wide_both", "value", V(3e-3)),
    ("c12_slow_lignite", "value", V(3e-3)), ("c12_slow_wide_lignite", "value", V(3e-3)),
    ("r5_consec6_rms", "value", V(2e-3)), ("r5_consec6_final", "value", V(5e-3)),
    ("r5_best_over_scatter", "bound", dict(min=1.0, basis=CH, note="lowest rms over the replicate scatter")),
    ("r5_left_out_better", "exact", dict(margin=B["r5_left_out_margin"], min_margin=0.01, note="of 6 temperatures; relative margin in rms")),
    # added with the first results known
    ("c5_rate_to1510_max_95", "value", V(1e-3)), ("c5_rate_2100_min_95", "value", V(1e-3)),
    *[(f"r4_single_refit_{c_}", "value", V(2e-3)) for c_ in ("both", "lignite", "bituminous", "V")],
    ("r4_pair_refit_both", "value", V(2e-3)), ("r4_flip_tau", "value", V(2e-3)),
    *[(f"fig2_{k_}_{T_}", "value", V(4e-3)) for k_ in ("consec_a3", "consec_a5", "consec_free", "compete_min", "compete_max") for T_ in (1740, 1510)],
    *[(f"c12_fig2_ratio_{k_}", "value", V(3e-3)) for k_ in ("a0", "a1", "a2", "a3", "a4", "a5", "lignite", "free")],
    *[(f"c12_ratio_{k_}", "value", V(3e-3)) for k_ in ("a0", "a1", "a2")],
    ("r5_consec_a5_rms", "value", V(2e-3)), ("r5_compete_a5_rms", "value", V(2e-3)),
    ("r5_short_consec_rms", "value", V(2e-3)), ("r5_short_compete_rms", "value", V(2e-3)),
    ("r5_held_rms_lignite_0", "value", V(1e-3)), ("r5_held_rms_lignite_3", "value", V(1e-3)),
    ("r5_low_edge_bituminous", "value", V(2e-2)), ("r5_zero_ratio_bituminous", "value", V(1e-3)),
    *[(f"r6_{c_}_fast_{e_}", "value", V(5e-3)) for c_ in M.COALS for e_ in ("min", "max")],
    *[(f"r6_{c_}_mid_{e_}", "value", V(1e-2)) for c_ in M.COALS for e_ in ("min", "max")],
    ("r6_cond_fast_min", "value", V(5e-3)), ("r6_cond_fast_max", "value", V(5e-3)), ("r4_cond_ratio_bituminous", "value", V(1e-3)),
    ("r6_loss_fast_min", "value", V(5e-3)), ("r6_loss_fast_max", "value", V(5e-3)),
    ("r6_other_fast_spread", "value", V(2e-2)), ("r5_wide_E2", "value", V(1e-2)), ("r6_wide_fast", "value", V(5e-3)),
    ("r5_alpha_tie", "value", V(3e-3)), ("r5_alpha_bound", "value", V(3e-3)), ("r6_alpha_spread", "value", V(3e-3)),
    ("r6_low_alpha", "value", V(2e-2)), ("r6_low_fast", "value", V(3e-3)),
    *[(f"r6_hold_{t_}", "value", V(3e-3)) for t_ in (10, 20, 50)],
    ("r6_part_time", "value", V(5e-3)), ("r6_part_gap_a5", "value", V(5e-3)),
    ("c13_hot", "bound", dict(max=1e-4, basis=CH, note="yield at 1e4 K/s, 1940 against 2100 K")),
    ("c13_cool", "bound", dict(max=0.01, basis=CH, note="yield at 1260 K, 1e5 against 1e4 K/s")),
    ("r6_slow", "value", V(1e-6)), ("r6_mid", "value", V(1e-6)), ("r6_fast", "value", V(1e-6)),
    ("c14_order_min", "bound", dict(min=1.85, max=2.10, basis="theory", note="against the series, Lam 10, n 10, 20, 40")),
    ("c14_order_max", "bound", dict(min=1.85, max=2.10, basis="theory", note="the same, larger order")),
    ("c14_self", "value", V(5e-3)),
    ("c15_gap", "bound", dict(max=5e-5, basis=CH, note="yield on 40 cells against the series, Lam 10")),
    ("c15_tolerance", "bound", dict(max=1.7e-8, basis="tolerance", note="Newton tolerance 1e-9 against 1e-11")),
    ("c16_loss", "bound", dict(max=1e-4, basis=CH, note="44 um, 1e-7 m2/s, 2100 K")),
    ("c16_Lam", "value", V(1e-6)), ("c16_lag_K", "value", V(1e-5)), ("c16_lag_K_Lam1", "value", V(1e-5)),
    ("c17_min", "bound", dict(min=9.0, max=15.0, basis=CH, note="Lam at a loss of 0.01, lowest of three furnaces")),
    ("c17_max", "bound", dict(min=9.0, max=15.0, basis=CH, note="the same, highest")),
    ("c17_size_um", "value", V(1e-4)),
    ("v_ode_gap", "bound", dict(max=1e-6, basis=CH, note="Gauss sums against DOP853")),
    ("v_ramp_gap", "bound", dict(max=1e-9, basis="tolerance", note="exponential integral against LSODA")),
    ("id_final_yield", "bound", dict(max=1e-12, basis="identity", structural=True, note="consecutive scheme at completion")),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)
claims.says("0.10", "c11_mid_spread")
claims.says("0.28", "c11_slow_spread")
for text_, name_ in (("0.02", "c11_fast_spread"), ("8 %", "c10_range"), ("0.638", "r6_fast"), ("0.570", "c11_fast_min"), ("0.592", "c11_fast_max"),
                    ("0.618", "r6_cond_fast_min"), ("0.635", "r6_cond_fast_max"), ("0.070", "r5_held_rms_lignite_0"),
                    ("0.03", "r5_low_edge_bituminous"), ("0.48", "r5_edge_bituminous")):
    claims.says(text_, name_)

# %%
REV = M.Pair(0.3, 40e3, 1.3e7, 1.0, 25e3, 2e5)
ROWS = [  # (label, configuration, studies rerun)
    ("B2 ten times smaller, histories kept", replace(C0, pair=replace(P0, B2=1.3e6)), ("constants", "scores", "ramps")),
    ("Eq. 6 with the minus sign where the print is tested", replace(C0, eq6_sign=-1.0), ("constants",)),
    ("curves read with E2 = 39 kcal/mol", replace(C0, pair_hist=replace(P0, E2=39e3)), ("histories",)),
    ("curves read with E1 = 26 kcal/mol", replace(C0, pair_hist=replace(P0, E1=26e3)), ("histories",)),
    ("curves read with B2 ten times smaller", replace(C0, pair_hist=replace(P0, B2=1.3e6)), ("histories",)),
    ("curves read with B1 ten times smaller", replace(C0, pair_hist=replace(P0, B1=2e4)), ("histories",)),
    ("curves read with B1 ten times larger", replace(C0, pair_hist=replace(P0, B1=2e6)), ("histories",)),
    ("reading: constant heating rate, then hold", replace(C0, shape="ramp"), ("histories",)),
    ("bituminous 1260 K curve run at 1300 K", replace(C0, curve_at=(1260, 1300.0)), ("histories",)),
    ("bituminous 1260 K curve run at 1220 K", replace(C0, curve_at=(1260, 1220.0)), ("histories",)),
    ("bituminous 1940 K curve run at 2400 K", replace(C0, curve_at=(1940, 2400.0)), ("histories",)),
    ("B1 and B2 ten times smaller in the bound", replace(C0, pair=replace(P0, B1=2e4, B2=1.3e6)), ("bound",)),
    ("energies and factors exchanged in the random histories", replace(C0, bound_pair=REV), ("bound",)),
    ("single reaction with a final yield of 0.6", replace(C0, single=M.Single(V=0.6)), ("scores", "one_reaction")),
    ("cut symbols kept", replace(C0, cut=True), ("scores",)),
    ("replicates within 30 ms instead of 1 ms", replace(C0, replicate_gap=0.03), ("scores", "consecutive")),
    ("1740 K averages from 15 and 30 ms", replace(C0, plateau=(0.015, 0.030)), ("scores",)),
    ("alpha1 = 0.7 added to the refits", replace(C0, alphas=C0.alphas + (0.7,)), ("refits", "deletions")),
    ("alpha1 changed without refitting the rates", replace(C0, refit=False), ("one_reaction", "refits", "deletions", "other_yields")),
    ("fast and slow rate exchanged, 3e4 for 1e4 K/s", replace(C0, fast=1e3, slow=1e5, mid=3e4), ("refits", "other_yields", "losses", "holds", "ramps")),
    ("coals and schemes exchanged in the comparisons", replace(C0, exchange=True), ("alpha", "consecutive", "left_out")),
    ("bituminous coal alone where both are meant", replace(C0, pool=M.COALS[1:]), ("alpha", "consecutive")),
    ("consecutive scheme with the caption constants", replace(C0, consec_refit=False), ("consecutive",)),
    ("the two Fig. 2 symbols given each other's temperature", replace(C0, long="exchanged"), ("long_holds",)),
    ("sensitivity: the two Fig. 2 symbols left out of the fits", replace(C0, long=""), ("long_holds",)),
    ("collection losses not subtracted", replace(C0, losses=(0.0, 0.0)), ("losses",)),
    ("condensed matter not added to the bituminous symbols", replace(C0, condensed=0.0), ("condensed",)),
    ("sensitivity: limits of alpha1 at tau x 1.3", replace(C0, limit_history="tau x 1.3"), ("alpha_limit",)),
    ("first energy held at 10 kcal/mol instead of 20", replace(C0, held_E1=10.0), ("alpha",)),
    ("sensitivity: long hold at 1510 K instead of 1260 K", replace(C0, part_T=1510.0), ("holds",)),
    ("a fit within 1 of its bound counted as on it", replace(C0, room=1.0), ("bound_hits",)),
    ("spread after a hold read at 2100 K instead of 1260 K", replace(C0, hold_T=2100.0), ("refits",)),
    ("heating-rate statement at 2100 K instead of 1260 K", replace(C0, test_T=(1940.0, 2100.0)), ("ramps",)),
    ("final-temperature statement at 1e5 K/s", replace(C0, test_rate=1e5), ("ramps",)),
    ("finite volumes only: nu = 1 (cylinder)", replace(C0, nu=1), ("sphere",)),
    ("finite volumes only: backward Euler throughout", replace(C0, euler=True), ("sphere",)),
    ("companion solve only: heating time 0.1 % longer", replace(C0, tau_companion=1.001), ("sphere",)),
    ("200 um instead of 44 um, lag quoted at Lam = 2", replace(C0, diameter=200e-6, lag_Lam=2.0), ("size",)),
    ("diameter used for the radius in Lam", replace(C0, size_factor=2.0), ("size",)),
    ("thermal diffusivity 3e-7 m2/s", replace(C0, a_th=3e-7), ("size",)),
    ("ODE routes only: E2 = 40.4 kcal/mol", replace(C0, pair_ode=replace(P0, E2=40.4e3)), ("routes",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
t_ = time.time()
BREAK = []
for row, cfg, only in ROWS:
    D_ = M.run(cfg, only, FIG)
    for name, _, opt in SPEC:
        if name in D_ and not opt.get("structural"):
            BREAK.append((row, name, float(D_[name]), claims.breaks(row, name, float(D_[name]))))
T_BREAKS = time.time() - t_

# %%
print(f"{'injected defect or competing reading':<58} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; studies {T_STUDIES:.1f}, break table {T_BREAKS:.1f})")

# %% [markdown]
# **What the page does not claim.** That the competing scheme is wrong, or that the consecutive one is right. That the heating times
# are the authors' own. That the heating rate has no effect on real coal. That the pair fits the bituminous coal no better than one reaction in
# general: the tie holds for the printed constants, the recovered histories and the yields by weight difference. Which temperature the ASTM test used: the paper does
# not print it. Any particle size in micrometres as printed.

# %%
LAST = {c_: max(zip(*FIG.points[c_, 1260][:2])) for c_ in M.COALS}
say("**The abstract and Fig. 6.** The abstract gives a yield of \"about 30% (d.a.f.) at 1260 K and 20ms\" (p. 411). In Fig. 6 the last 1260 K symbols are "
    "<<a:.0f>> % at <<ta:.0f>> ms (lignite) and <<b:.0f>> % at <<tb:.0f>> ms (bituminous).",
    a=100 * LAST["lignite"][1], ta=1e3 * LAST["lignite"][0], b=100 * LAST["bituminous"][1], tb=1e3 * LAST["bituminous"][0])

# %% [markdown]
# ## What pymrm adds
#
# The sphere of R7, and only that: `construct_grad`, `construct_div(nu=2)`, `NumJac` and `newton` for conduction with two reactions, with
# `checks.check_jacobian`, `checks.observed_orders` and `checks.find_roots` for the checks and roots. The paper assumes one temperature per particle; the sphere shows that at its size the yield
# does not suffer from that. The kinetics, the bound, the ramps and all fits are NumPy and SciPy. The heating times, the refits and the
# comparison of the schemes are the page's own additions to the paper.

# %% [markdown]
# ## Reuse

# %%
say("- **Do not carry the six constants to slow heating, to holds longer than the runs of the paper (about 30 ms at 2100 K, 0.2 s at 1260 K) or to another coal.** Heated to 2100 K, refits that describe these data better differ by "
    "<<c11_mid_spread:.2f>> at $10^4$ K/s and by <<c11_slow_spread:.2f>> at $10^3$ K/s. Heated at $10^5$ K/s to 1260 K and held until the coal has reacted they differ by "
    "<<c11_hold_spread:.2f>>. These are competing refits. At higher temperatures the scheme matters: at 2100 K the consecutive refit of R6 (first yield 0.3, second yield 1) gives "
    "<<r6_hold_20:.2f>> after a hold of 20 ms and <<r6_hold_50:.2f>> after 50 ms, the competing refit <<hold_compete:.2f>>. The authors write that \"the reaction times reported here are too low to indicate the true asymptotic volatile yield (or yields) at the lower temperatures\" (p. 425). "
    "At $10^5$ K/s to 2100 K the printed constants give <<r6_fast:.3f>> and the six refits <<c11_fast_min:.3f>> to <<c11_fast_max:.3f>>, or <<r6_cond_fast_min:.3f>> to <<r6_cond_fast_max:.3f>> with the condensed matter of R6 added; "
    "the data do not show which is nearer. The constants "
    "stand for two coals with 46 % volatile matter (dry, ash-free); the paper quotes rate constants an order of magnitude apart for eleven coals under the same "
    "conditions (p. 419). Use data for your coal at the heating rate you need, or run the refits of R5 to see how far the answer spreads.",
    hold_compete=M.ramp_yield(1e5, 2100.0, M.cached_fit(FIG, "compete", 4, 0.3, "exp", M.COALS)["pair"]), **B)

# %% [markdown]
# - **Your own data:** use the layouts of the two CSV files; the curves file needs only one row per series. With `import model as M`, first set
#   `M.GRID = M.TimeGrid(t_end, n)` with `t_end` beyond your longest time and steps much shorter than the heating time (the grid of this page
#   ends at 0.2 s; a later symbol raises an error), and `M.COALS` to a tuple with your coal names. Build `fig = M.Fig6(curves, points)`, let
#   `M.history_temperatures` be a function of `(fig, name)` that returns a dictionary from (coal, furnace temperature in whole kelvin) to your temperatures at
#   `M.GRID.nodes`, shape (2, n), and call `M.fit_rates(M.Symbols(fig, coals=(name,)), "compete", 4, alpha1, alpha2)`.
#   With your own histories the number in `furnace_K` is only a label. Give runs to the same temperature at different heating rates different whole numbers;
#   with the same number they are merged into one series with one history. `M.Fig6` raises an error when the times of a series run back (two runs
#   listed one after the other), but not when the symbols of both runs are sorted by time together.
# - **Another scheme:** add a function like `loss_competing` to `LOSS` and pass starting values to `fit_rates`:
#   `starts=((ln k1, E1/1e4, ln k2, E2/1e4),)`, a tuple of starts, with k at 1700 K and E in cal/mol; for six constants add the two yields and set `n=6`. It must use the constants of `Pair`,
#   two yields and two rate constants; a third reaction needs a larger `Pair`, `unpack` and bounds. Fit the total number of
#   constants that you compare with.
# - **Larger particles:** `SphereModel(Tf, tau, Lam).solve(nt, t_end)` returns the yield and the coal left after `t_end` heating times (20 by
#   default). At 1000 and 1260 K with the heating times of this page that is too short: raise `t_end` and `nt` together until no coal is left.
#   Compute $\Lambda$ with the radius, not the diameter, and use the longer heating time of the larger particle.
# - **Related pages:** `B3.9` (competing paths in wood pyrolysis, printed rate sets and no data), `B3.1` (shrinking core), `C1.5` (Arrhenius rates).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

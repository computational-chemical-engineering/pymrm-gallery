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
# title: "Ruckenstein and Pulvermacher (1973): what the order of metal area loss tells about sintering"
# description: "Metal crystallites migrate over a support, merge and lose area as dS/dt = -K S^n. A high order n does not show that migration was the slow step from the start: a catalyst that starts with slow merging and grows into slow migration can give the same order and, once the time is scaled, nearly the same area curve over a 2.5-fold loss."
# categories: [sec:B, struct:S11, struct:S4, tier:T2, data:tier6, phase:gas-solid]
# date: 2026-12-23
# ---
#
# # Ruckenstein and Pulvermacher (1973): what the order of metal area loss tells about sintering
#
# **Catalog ID:** `B2.5` · **Structures:** `S11`, `S4` · **Tier:** T2
#
# **When metal crystallites migrate over a catalyst support and merge on contact, a high order n of the area loss (dS/dt = -K S^n, S the metal area) does not show that migration was the slow step from the start.**
# In the model of Ruckenstein and Pulvermacher (1973) with its five rate laws, fitted over a 2.5-fold loss of area from one log-normal mode of fresh sizes with a geometric standard deviation up to 2, n is at most 3.14 when only the merging is slow and at least 3.90 when only the migration is.
# But equal crystallites with a diffusion coefficient D ~ 1/r² (r the radius) and a merging rate constant that does not depend on size, for which merging holds 86 % of the resistance at the start, also give 3.9 to 4.0: as they grow they migrate more slowly and touch over a longer perimeter, so the control passes to migration during the run.
# A low order is no proof either: within this model merging must then hold a large part of the resistance at the start, not necessarily the larger part, but the model leaves out growth by single atoms and a diffusion coefficient that grows with size.
# So compute what your own fresh sizes and rates give (Reuse) before you read a mechanism from an order.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.8"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B2.5-ruckenstein-pulvermacher-sintering"  # equals the page directory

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
# Imports. pymrm: construct_grad and construct_div (in model.py), checks.find_roots, checks.observed_orders.
# numpy and scipy: the population balance, the fits and the quadratures.
import re
import time
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from pymrm.checks import find_roots, observed_orders
from scipy.optimize import minimize_scalar
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
LAW = {1: "D ~ 1/r²", 2: "D ~ 1/r", 3: "D constant", 4: "merging, α constant", 5: "merging, α growing"}
COLOR = {1: "#7b2d8b", 2: "#1b6ca8", 3: "#2a9d8f", 4: "#e07a1f", 5: "#c1121f"}
SPREADS = [round(1 + 0.1 * i, 1) for i in range(11)]


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v``."""
    display(Markdown(re.sub(r"<<(\w+):([^<>]*)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


def up(x, digits=2):
    """Round outward, for the upper end of a range."""
    return np.ceil(x * 10**digits) / 10**digits


def clock(name, start):
    """Add the time since ``start`` to the run-time table."""
    TIMES[name] = TIMES.get(name, 0.0) + time.time() - start


def root(f, lo, hi, n_scan=4, xtol=1e-5):
    """The one sign change of ``f`` between ``lo`` and ``hi``; anything else stops the page."""
    r = find_roots(f, lo, hi, n_scan=n_scan, xtol=xtol)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"expected one root between {lo} and {hi}: {r['message']}")
    return float(r["roots"][0])


# %% [markdown]
# ## Background
#
# A supported metal catalyst loses activity when its small crystallites grow into fewer, larger ones. Ruckenstein and Pulvermacher
# describe this as migration of whole crystallites over the support, followed by merging on contact; transport of single atoms from
# small to large crystallites is not in their model. Two steps in series can each be slow. If touching crystallites merge at once, the migration sets the rate: **diffusion
# control**. If they merge slowly compared with their motion, the merging sets it: **merging control**, which the paper calls sintering control.
#
# The paper solves the size balance "for the limiting cases in which the rate of the process is either diffusion controlled or sintering
# controlled" (p. 360) and finds that the area follows $dS/dt=-c''S^p$ "where *p* is an integer" (p. 361): "3 or 2" under merging control, "4 or larger"
# under diffusion control (p. 361) (the abstract says "from 4 to 8" and "less than 3", p. 356). It then reads measured orders backwards: a sixth-order reaction "indicates a diffusion controlled
# decay" (p. 361). With the similarity method of Friedlander (1961) and Swift and Friedlander (1964), which it cites, it also derives the law behind the integers, $n=4-3m$ (Eq. 32a, p. 363), and reports that "our numerical calculations have shown that after a short time the
# decay of the exposed surface area *S* is insensitive to the initial size distribution" (p. 363); the figures show only the start from equal sizes.
#
# This page asks what the reading backwards is worth. How short is the short time, what does a fit over a real run give before it, and what does the paper's own rate give when neither step is much slower than the other?

# %% [markdown]
# ## The published model
#
# **Balance.** With $c_k$ the number of crystallites of $k$ units per area of support (Eq. 3, p. 358) and the metal area (Eqs. 14 and 15, p. 360)
#
# $$\frac{dc_k}{dt}=\tfrac12\sum_{i+j=k}K_{ij}c_ic_j-c_k\sum_{i\ge1}K_{ik}c_i,\qquad S=S_1\sum_k k^{2/3}c_k .$$
#
# **Rate constant.** Around one crystallite the others diffuse on the surface, with $D_{ij}=D_i+D_j$ and contact at $R_{ij}=r_i+r_j$ (Eqs. 4 to 8, pp. 358, 359):
#
# $$\frac{\partial c}{\partial\theta}=D_{ij}\Big[\frac{\partial^2c}{\partial r^2}+\frac1r\frac{\partial c}{\partial r}\Big],\quad c=c_0\ (\theta=0),\quad \alpha_{ij}c=D_{ij}\frac{\partial c}{\partial r}\ (r=R_{ij}),\quad K_{ij}=\frac{2\pi R_{ij}D_{ij}}{c_0}\frac{\partial c}{\partial r}\Big|_{R_{ij}} .$$
#
# With $T=D_{ij}\theta/R_{ij}^2$ and $H=\alpha_{ij}R_{ij}/D_{ij}$ this gives $K_{ij}=4\pi D_{ij}F(T,H)$. The limits are $F\approx1/\ln4T$ for fast merging (Eq. 9'''a) and
# $K_{ij}=2\pi R_{ij}\alpha_{ij}$ for slow merging (Eq. 9b, p. 359). The paper names when each holds: diffusion control when $D/\alpha R$ is
# "sufficiently small", merging control when $2\alpha\sqrt{\theta/\pi D}\ll1$ (p. 359). The second condition comes from the series for short times (T1-3) and is
# sufficient, not necessary: in the example of Results 2 the left side is far above one (printed there) while merging holds most of the resistance. The time $\theta$ belongs to the small scale of one encounter. The rate depends on it only weakly, so the paper sets $\theta^{\ast}$ = 1 s and
# takes the logarithm of the pair (1, 1) for all pairs (p. 360).
#
# **Size laws** (Table 3, p. 360), all of the form $K_{ij}=C(r_i^{3m}+r_j^{3m})$ (Eq. 13):
#
# | Case | Control | Law | $m$ | Similarity order $4-3m$ |
# |---|---|---|---|---|
# | 1 | diffusion | $D_i\sim1/r_i^2$ | -2/3 | 6 |
# | 2 | diffusion | $D_i\sim1/r_i$ | -1/3 | 5 |
# | 3 | diffusion | $D_{ij}$ constant | 0 | 4 |
# | 4 | merging | $\alpha_{ij}$ constant | 1/3 | 3 |
# | 5 | merging | $\alpha_{ij}\sim(r_i^2+r_j^2)/(r_i+r_j)$, growing with size | 2/3 | 2 |
#
# The similarity order depends on the degree of $K_{ij}$ in the size alone. So a merging constant that falls as $1/R_{ij}$, which is not in
# Table 3, gives the balance of case 3 exactly: that is an identity, and the reason for the condition on $\alpha$ at the end of "Parameters and assumptions".
#
# **Misprints**, none used here. The bracket in Eq. 9 and T1-2 equals $-2/(\pi uR)$, so the printed rate is negative; its magnitude is right (Validation), and Eq. 8 defines the rate as an absolute value.
# In T1-1 (p. 358) the second integral is superfluous: for fast merging the first one alone becomes the solution T2-1. In T1-4 (p. 358) the leading term must be
# $4\pi D/\ln(T\beta)$ with the printed $\beta$, not a function of $T/\beta$ with the factor $4\pi R\alpha$ and the opposite sign.

# %% [markdown]
# ## Parameters and assumptions
#
# Units of the balance: mean fresh volume 1, fresh number 1, $K$ = 2 for two mean fresh crystallites. For equal fresh crystallites the time is then the paper's $\tau_1$ or $\tau_2$.
#
# From the paper: a planar support, a shape that is kept during growth, no atoms leaving or arriving, $\theta^{\ast}$ = 1 s, and the constants of Fig. 1 ($D_{11}=10^{-6}$ cm²/s, $R_{11}=10^{-7}$ cm), which
# give $T_{11}=D_{11}\theta^{\ast}/R_{11}^2=10^8$. The paper's estimates of $D$ and $R$ span $T=(10^2$ to $10^{10})\,\theta$ (p. 360).
#
# Two steps can be read in two ways; the page takes the reading that redraws the figures:
#
# | Step | Reading used | Why |
# |---|---|---|
# | $\tau_1,\tau_2$ (p. 364) contain $R_1$ and $D_1$ | values of one crystallite, so $K_{11}N_0t=2\tau$ | with the values of a pair the curves of Figs. 2 to 4 are missed (scores below) |
# | equation behind the curve of Fig. 1 | Eq. 9a or 9''a | the two cannot be told apart on the figure; Eq. 9'''a, which the text uses for the balance, fits worse |
#
# CHOSEN by this page, not in the paper:
#
# - **Fresh sizes.** The figures of the paper start from equal crystallites ("closely resembles the physical situation", pp. 360, 361). Its calculations with other fresh distributions are mentioned (p. 363), but their distributions and results are not given. The page takes log-normal modes with a
#   geometric standard deviation of the diameter, the *spread*, from 1 (equal sizes) to 2. No measured spread was at hand, so this range is a choice of cases.
# - **Fit.** $S/S_0=[1+(n-1)kt]^{-1/(n-1)}$ (Table 4 with $n$ free), $S_0$ known, least squares of the relative residuals at 21 points, from $S/S_0$ = 1 to 0.4. This is the "2.5-fold" loss printed for Gruber's data (p. 361).
#   Two sampling rules, equal steps in time and equal steps in area; every range spans both.
# - **Mixed control.** $\alpha$ and $D$ follow one law of Table 3 each. $H_{11}$ is their ratio for two mean fresh crystallites; the page states it as the *merging share* $1-F(T_{11},H_{11})/F(T_{11},\infty)$, the part of
#   the fresh resistance $1/K_{11}$ that merging holds.
#
# The mixed case of the opening has $D\sim1/r^2$, a constant merging rate and a time group $D_{11}\theta^{\ast}/R_{11}^2$ of $10^8$, that of the paper's Fig. 1. The limits use a merging rate constant that does not fall with size.

# %% [markdown]
# ## The data
#
# The paper prints no measured area curves. Its four figures show computed curves, all DIGITISED here and all scored below. The orders 2, 2, 6 and 7.7 to 8 are quoted (p. 361) from
# Maat and Moscou, Herrmann et al., Gruber and Hughes et al.; those papers were not read for this page.

# %%
FIG = {n: load_data(f"ruckenstein-1973-fig{n}.csv", page=PAGE) for n in (1, 2, 3, 4)}
for n, t in FIG.items():
    print(f"Fig. {n}: {len(t):3d} rows  {cite_data(load_meta(f'ruckenstein-1973-fig{n}.csv', page=PAGE))}")

# %% [markdown]
# ## PyMRM implementation
#
# **Capture rate (pymrm).** `capture` in `model.py` solves the surface diffusion around one crystallite on faces with equal steps in $\ln r$, from contact to $3\times10^7R$, with `construct_grad` and
# `construct_div(nu=1)` (cylindrical). The outward normal at contact points to smaller $r$, so $\alpha c=D\,\partial c/\partial r$ becomes $\partial c/\partial n+Hc=0$, `{"a": 1, "b": H, "d": 0}`; diffusion control is
# `{"a": 0, "b": 1, "d": 0}`. The equation is linear, the time steps grow by 10 % of the elapsed time, and each is backward Euler extrapolated to second order.
#
# `RateTable` holds the rate for 25 values of $H$. It interpolates $1/F-2/H$, the part of the resistance that is not merging, because $F$ itself runs over many decades. Each value is a Richardson limit of 100 and 200 cells.
#
# **Balance (NumPy and SciPy).** The size balance is a set of ordinary differential equations and needs no pymrm. Equal fresh crystallites use the paper's own discrete sizes 1, 2, 3, ... (`Discrete`). Spread starts use
# fixed pivots (`Run`), a grid with a constant volume ratio on which every merger is shared between two pivots so that numbers and volume are kept: the technique of page
# `J2.4`, which shows what such a pair of kept quantities does and does not guarantee. The *local order* $S\,S''/S'^2$ comes from the balance itself, not from differences of a table.

# %%
_s = time.time()
RATE = M.rate_table()
clock("capture rate table", _s)


@lru_cache(maxsize=None)
def run(case, spread, q=6, Smin=M.SMIN):
    """Balance for one law of Table 3 and one log-normal start, computed once."""
    return M.Run(M.CASES[case], spread, Smin=Smin, q=q)


@lru_cache(maxsize=None)
def equal(case, Smin=M.SMIN):
    """The same for equal fresh crystallites (discrete sizes)."""
    return M.Discrete(M.CASES[case], Smin=Smin)


@lru_cache(maxsize=None)
def mixed(a, H11, T_ref=M.T11, with_size=False, merging="constant", Smin=M.SMIN):
    """Equal fresh crystallites with both resistances."""
    return M.Discrete(M.mixed_kernel(a, H11, T_ref, with_size, merging), Smin=Smin)


RICH_AT = (1.1, 1.2, 1.5, 2.0)
_s = time.time()
RICH = {(c, g): M.richardson(lambda q: run(c, g, q).orders()) for c in M.CASES for g in RICH_AT}
ORDERS = {c: np.array([equal(c).orders()] + [RICH[c, g] if g in RICH_AT else run(c, g).orders() for g in SPREADS[1:]]) for c in M.CASES}
clock("orders against spread", _s)

# Independent values, before the first result.
_s = time.time()
FIGRUN = {c: M.Discrete(m, kmax={1: 300, 2: 400, 3: 600, 4: 1600, 5: 6000}[c], tau=10.2) for c, m in M.CASES.items()}
L8 = np.log(4e8)
rows = {f"capture_exact_T1e+{e:02d}": M.capture_exact(10.0**e) for e in (2, 5, 8, 12)}
rows |= {"capture_9ppp_T1e+08": 1 / L8, "capture_9pp_T1e+08": 1 / (L8 - 2 * M.EULER) - M.EULER / (L8 - 2 * M.EULER) ** 2, "capture_ratio_seven_decades": M.capture_exact(1e5) / M.capture_exact(1e12)}
rows |= {f"unisized_order0_case{c}": FIGRUN[c].local(1.0) for c in M.CASES}
rows |= {f"unisized_S_case{c}_tau{t}": FIGRUN[c].S(float(t)) for c, ts in ((1, (1, 5, 10)), (2, (1, 5, 10)), (3, (1, 5, 10)), (4, (1, 5)), (5, (1, 3))) for t in ts}
for g in (1.2, 1.5, 2.0):
    lim = M.richardson(lambda q: [run(3, g, q).te, run(3, g, q).local(1.0), run(3, g, q).local(M.SMIN)])
    rows |= {f"order_t_case3_sg{g}": RICH[3, g][0], f"order_S_case3_sg{g}": RICH[3, g][1], f"t_end_case3_sg{g}": lim[0], f"local0_case3_sg{g}": lim[1], f"local_at_0.4_case3_sg{g}": lim[2]}
rows |= {f"local0_case{c}_sg1.5_triple": M.richardson(lambda q: run(c, 1.5, q).local(1.0)) for c in M.CASES}
for c, g in ((1, 1.2), (1, 2.0), (2, 2.0), (4, 2.0), (5, 2.0)):
    rows |= {f"order_{r}_case{c}_sg{g}": RICH[c, g][i] for i, r in enumerate("tS")}
_o = M.richardson(lambda q: M.Run(1 / 3, M.two_modes(20, 0.4), q=q).orders())
rows |= {"order_t_case4_coarse20_share0.4": _o[0], "order_S_case4_coarse20_share0.4": _o[1]}
rows["misfit_case1_sg1.2_by_case2_sg1.8"] = M.misfit(run(1, 1.2), M.Run(-1 / 3, 1.8, Smin=0.33).tabulate())[0]
GAPS = assert_check_values(rows, page=PAGE)
clock("check values", _s)

# %% [markdown]
# The check values come from a separate script that uses neither pymrm nor code of this page. Independent routes: the quadrature of Eq. 9a, the closed forms at time zero and for constant $D$, the triple quadratures for the
# local order of a fresh catalyst, and, for the other fitted orders, a density form of the balance on a logarithmic grid. The rows `unisized_S` solve the same equation twice, so for cases 1, 2, 4 and 5 they guard the transcription only. All routes share the fit formula, the
# laws of Table 3 and $S\sim v^{2/3}$.
#
# ## Results
#
# ### First: does the model redraw the paper?

# %%
_s = time.time()


def score_figures(time_factor=1.0):
    """Relative deviations of S/S0 from Figs. 2, 3 and 4; ``time_factor`` 0.5 reads tau with the values of a pair."""
    dev = {}
    for f, col in ((2, "tau"), (3, "tau2"), (4, "tau1")):
        for r in FIG[f].itertuples(index=False):
            tau = getattr(r, col)
            if f > 2 and tau < 0.1:
                continue  # S/S0 = 1 by definition, and the marker centre is off by a pixel
            read = r.S_over_S0 if f == 2 else r.S0_over_S_pow_p_minus_1 ** (-1 / (M.LIMIT[r.case] - 1))
            dev.setdefault((f, int(r.case)), []).append(read / FIGRUN[r.case].S(time_factor * tau) - 1)
    return dev


rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
DEV, DEV_PAIR = score_figures(), score_figures(0.5)
ALL, ALL_PAIR = np.concatenate(list(DEV.values())), np.concatenate(list(DEV_PAIR.values()))
T1 = lambda factor=1.0: factor * M.T11 * FIG[1].theta_s.values


def score_fig1(factor=1.0):
    """Rms deviation of Fig. 1 from Eqs. 9a, 9''a and 9'''a; ``factor`` scales D11/R11^2."""
    T = T1(factor)
    log = np.log(4 * T)
    curves = {"9a": np.array([M.capture_exact(x) for x in T]), "9''a": 1 / (log - 2 * M.EULER) - M.EULER / (log - 2 * M.EULER) ** 2, "9'''a": 1 / log}
    return {k: rms(FIG[1].K11_over_4piD11.values / v - 1) for k, v in curves.items()}


FIG1 = score_fig1()
# Reading errors of the sidecars: in the ordinate (per figure and case) and 0.03 in tau (taken for Fig. 2 too).
READ_ERROR, TAU_ERROR = {(2, c): 0.003 for c in M.CASES} | {(3, 3): 0.05, (3, 1): 0.1, (4, 5): 0.02, (4, 4): 0.04}, 0.03


def reading_margins(time_factor=1.0):
    """Distance of each point of Figs. 2 to 4 inside (positive) or outside its reading error, in units of the ordinate error."""
    out = []
    for f, col in ((2, "tau"), (3, "tau2"), (4, "tau1")):
        for r in FIG[f].itertuples(index=False):
            tau, p = getattr(r, col), 1 if f == 2 else 1 - M.LIMIT[r.case]
            if f > 2 and tau < 0.1:
                continue
            read, e = r.S_over_S0 if f == 2 else r.S0_over_S_pow_p_minus_1, READ_ERROR[f, r.case]
            ends = [FIGRUN[r.case].S(time_factor * (tau + d)) ** p for d in (-TAU_ERROR, TAU_ERROR)]
            out.append(min(read - min(ends) + e, max(ends) + e - read) / e)
    return np.array(out)


def fig1_margins(factor=1.0):
    """The same for Fig. 1 against Eq. 9a, reading error 0.0002."""
    return 1 - np.abs(FIG[1].K11_over_4piD11.values - [M.capture_exact(x) for x in T1(factor)]) / 2e-4


INSIDE, INSIDE1 = reading_margins(), fig1_margins()
clock("figures of the paper", _s)
print(f"Figs. 2 to 4, {len(ALL)} points: rms {100 * rms(ALL):.2f} %, largest {100 * np.abs(ALL).max():.2f} %; tau read with pair values: {100 * rms(ALL_PAIR):.1f} %")
print("  rms per curve in %: " + ", ".join(f"Fig. {f} case {c}: {100 * rms(v):.2f} ({100 * rms(DEV_PAIR[f, c]):.0f})" for (f, c), v in DEV.items()) + "  (pair values in brackets)")
print(f"Fig. 1, {len(FIG[1])} points: rms " + ", ".join(f"Eq. {k} {100 * v:.2f} %" for k, v in FIG1.items()))

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
tau = np.linspace(0, 10, 200)
for c in M.CASES:
    ax[0].plot(tau, [FIGRUN[c].S(t) for t in tau], color=COLOR[c], label=f"case {c}: {LAW[c]}")
    t2 = FIG[2][FIG[2].case == c]
    ax[0].plot(t2.tau, t2.S_over_S0, "o", ms=4, mfc="none", color=COLOR[c])
ax[0].set(xlabel=r"$\tau_1$ or $\tau_2$", ylabel=r"$S/S_0$", title="Fig. 2 (circles: digitised)")
ax[0].legend(fontsize=7)
th = np.geomspace(1e-3, 1e4, 60)
ax[1].semilogx(th, [M.capture_exact(M.T11 * x) for x in th], "k-", label="Eq. 9a")
ax[1].semilogx(th, 1 / np.log(4 * M.T11 * th), "k--", lw=1, label="Eq. 9'''a")
ax[1].semilogx(FIG[1].theta_s, FIG[1].K11_over_4piD11, "o", ms=4, mfc="none", color=COLOR[2], label="digitised")
ax[1].set(xlabel=r"small-scale time $\theta$, s", ylabel=r"$K_{11}/4\pi D_{11}$", title="Fig. 1")
ax[1].legend(fontsize=8)
fig.tight_layout()
say("""The model redraws Figs. 2 to 4 to about <<r:.0f>> % (rms) and <<m:.0f>> % (largest). That is more than the reading errors in the data sidecars: <<n:d>> of the <<N:d>> points lie within them, and in Fig. 1 <<n1:d>> of <<N1:d>> for Eq. 9a. The cause is not established.""",
    r=100 * rms(ALL), m=100 * np.abs(ALL).max(), n=int(np.sum(INSIDE > 0)), N=len(INSIDE), n1=int(np.sum(INSIDE1 > 0)), N1=len(INSIDE1))

# %% [markdown]
# The same five solutions carry the paper's integers.
#
# ### 1. The two limits: the order depends on the fresh spread, and the short time is not always short

# %%
_s = time.time()
MERGING, DIFFUSION = np.concatenate([ORDERS[c] for c in (4, 5)]), np.concatenate([ORDERS[c] for c in (1, 2, 3)])
EDGE = {"t": ORDERS[3][0, 0], "S": ORDERS[3][0, 1]}


def last_departure(case, spread, gap=0.5):
    """Remaining area at which the local order comes within ``gap`` of 4 - 3m for good."""
    R = run(case, spread, Smin=0.35)
    r = find_roots(lambda s: abs(R.local(s) - M.LIMIT[case]) - gap, 0.35, 1.0, n_scan=40, xtol=1e-6)
    return r["roots"][0] if r["roots"] else None


LAST = {c: last_departure(c, 2.0) for c in (1, 2, 3)}
merging_departure = lambda spread, q=6: max(abs(R.local(s) - M.LIMIT[c]) for c in (4, 5) for R in [run(c, spread, q)] for s in np.linspace(M.SMIN, 1, 25))
DEPART = merging_departure(2.0)
LONG = {(c, g): run(c, g, 4, 1 / 15).orders() for c in M.CASES for g in (1.05, 2.0)}
LONG_GAP = {i: max(abs(v[i] - M.LIMIT[c]) for (c, _), v in LONG.items()) for i in (0, 1)}
clock("local orders, 15-fold loss", _s)

print("fitted order over a 2.5-fold loss, equal steps in time / equal steps in area")
print(f"{'':<24}{'4 - 3m':>7}{'local at 0':>12}" + "".join(f"{'spread ' + format(SPREADS[i], '.1f'):>16}" for i in (0, 2, 5, 10)))
for c in M.CASES:
    print(f"{LAW[c]:<24}{M.LIMIT[c]:7.0f}{FIGRUN[c].local(1.0):12.2f}" + "".join(f"{ORDERS[c][i, 0]:9.3f}/{ORDERS[c][i, 1]:.3f}" for i in (0, 2, 5, 10)))
print("remaining area at which the local order is last 0.5 from 4 - 3m, spread 2: " + ", ".join(f"{LAW[c]} {v:.3f}" for c, v in LAST.items()))
print(f"merging control, spread 2: the local order is at most {DEPART:.3f} from 4 - 3m at the 25 areas checked")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.1))
for c in M.CASES:
    ax[0].fill_between(SPREADS, ORDERS[c].min(axis=1), ORDERS[c].max(axis=1), color=COLOR[c], alpha=0.35)
    ax[0].plot(SPREADS, ORDERS[c][:, 0], color=COLOR[c], lw=1.2, label=LAW[c])
    s = np.linspace(M.SMIN, 1, 40)
    ax[1].plot(s, [run(c, 2.0).local(x) for x in s], color=COLOR[c])
    ax[1].axhline(M.LIMIT[c], color=COLOR[c], lw=0.7, ls=":")
ax[0].set(xlabel="spread of the fresh sizes (geometric standard deviation)", ylabel="fitted order n", title="2.5-fold loss; bands: the two sampling rules")
ax[0].legend(fontsize=7)
ax[1].set(xlabel=r"remaining area $S/S_0$", ylabel="local order", ylim=(1.5, 12), xlim=(1, M.SMIN), title="local order, spread 2 (dotted: 4 - 3m)")
fig.tight_layout()
say("""The paper's integers belong to the similarity solution. A fit over a 2.5-fold loss gives <<a:.2f>> to <<b:.2f>> under merging control and <<c:.2f>> to <<d:.2f>> under diffusion control. Within each diffusion law the order rises with the spread.

The "short time" is long when the fresh sizes are spread and $D$ falls with size. At a spread of 2 the local order comes within 0.5 of its limit only when <<l1:.0f>> % ($D\\sim1/r^2$), <<l2:.0f>> % ($D\\sim1/r$) or <<l3:.0f>> % ($D$ constant) of the area is left; under merging control it stays within <<m:.2f>> of its limit.
A run to a 15-fold loss, sampled in equal time steps, gives $4-3m$ within <<g:.3f>> for all five laws at spreads of 1.05 and 2, because most of its points then lie late. Sampled in equal area steps the largest gap is still <<h:.2f>>.""",
    a=MERGING.min(), b=up(MERGING.max()), c=DIFFUSION.min(), d=up(DIFFUSION.max()), l1=100 * LAST[1], l2=100 * LAST[2], l3=100 * LAST[3], m=up(DEPART), g=up(LONG_GAP[0], 3), h=up(LONG_GAP[1]))

# %% [markdown]
# ### 2. Both steps matter: the order runs through the gap and past it
#
# The paper derives the rate for the general case (Eq. 9) and solves the balance for the two limits only. Here the general rate goes into the balance: equal fresh crystallites as in the paper, $T_{11}=10^8$, one law of Table 3 for $D$ and one for $\alpha$.

# %%
_s = time.time()
H_HEAD, GROWTH = 0.0172, 1 / M.SMIN  # H11 of the example; volume over area, so the radius, grows by S0/S
HEAD, HEAD_LONG = mixed(2, H_HEAD), mixed(2, H_HEAD, Smin=0.33)
HEAD_ORDER = HEAD.orders()
SHARE = M.merging_share(H_HEAD)
SHARE_END = M.merging_share(H_HEAD * GROWTH**3)  # H = alpha R/D grows as r^3 for D ~ 1/r^2 and constant alpha


@lru_cache(maxsize=None)
def curve_gap(H11, a=2, case=3):
    """Largest relative gap between the area curves of mixed control and of a diffusion law (constant D), with each as base."""
    first = M.misfit(mixed(a, H11), equal(case, 0.33))
    second = M.misfit(equal(case), mixed(a, H11, Smin=0.33))
    return max(first[0], second[0]), first[1]


def same_rate_gap(H11, a=2):
    """The gap to constant D without a fitted time scale: both start with the same rate constant K11."""
    t, S = mixed(a, H11).points("S")
    if t[-1] > equal(3, 0.33).te:
        raise RuntimeError("the curve of constant D ends too early")
    return np.max(np.abs(np.array([equal(3, 0.33).S(x) for x in t]) / S - 1))


def half_way(H11):
    """Remaining area, and part of the run time, at which merging holds half of the resistance of a pair of the mean radius."""
    s = root(lambda x: M.merging_share(H11 / x**3) - 0.5, M.SMIN, 1.0)
    return s, mixed(2, H11).t_of(s) / mixed(2, H11).te


GAP_HEAD, SCALE_HEAD = curve_gap(H_HEAD)
GAP_SAME_RATE, (HALF, HALF_TIME) = same_rate_gap(H_HEAD), half_way(H_HEAD)
LOG_HEAD = mixed(2, H_HEAD, 1e8, True).orders()  # the logarithm depends on the sizes
AREA_END = M.area_weighted_share(HEAD, M.SMIN, M.mixed_kernel(2, H_HEAD), M.mixed_kernel(2, None), SHARE)


def half_way_area(H):
    """Remaining area, and part of the run, at which merging holds half with all pairs weighted by the area they lose."""
    r, kernels, first = mixed(2, H), (M.mixed_kernel(2, H), M.mixed_kernel(2, None)), M.merging_share(H)
    s = root(lambda x: M.area_weighted_share(r, x, *kernels, first) - 0.5, M.SMIN, 1.0)
    return s, r.t_of(s) / r.te


HALF_AREA, HALF_AREA_TIME = half_way_area(H_HEAD)
SHORT_TIME_GROUP = 2 * H_HEAD * np.sqrt(M.T11 / np.pi)  # 2 α sqrt(θ/(π D)), p. 359
_long = {(k, e): M.Run(k and M.mixed_kernel(2, k), 1.0, Smin=e) for k in (H_HEAD, 0.0) for e in (0.2, 0.13)}
GAP_5FOLD = max(M.misfit(_long[a, 0.2], _long[b, 0.13], end=0.2)[0] for a, b in ((H_HEAD, 0.0), (0.0, H_HEAD)))
H_SCAN = np.geomspace(1e-4, 1e2, 13)
SCAN = {key: np.array([mixed(a, h, merging=al).orders() for h in H_SCAN]) for key, a, al in (("1/r2", 2, "constant"), ("const", 0, "constant"), ("grow", 0, "growing"))}
SHARES = np.array([M.merging_share(h) for h in H_SCAN])
SPREAD_MIX = {(g, h): M.richardson(lambda q: M.Run(M.mixed_kernel(2, h), g, q=q).orders()) if g == 1.5 else M.Run(M.mixed_kernel(2, h), g).orders()
              for g, h in ((1.5, 0.0098), (2.0, 0.00354), (2.0, 0.0325), (2.0, 0.0435))}
clock("mixed control", _s)

# What a low order still allows: the merging share at which the order equals the upper end of merging control.
_s = time.time()
TOP = float(MERGING.max())


def rate_at_top(merging, T_ref=M.T11, with_size=False, level=TOP, end=None):
    """Merging rate H11 at which constant D reads ``level`` (equal area steps) over the loss down to ``end``."""
    return np.exp(root(lambda x: mixed(0, np.exp(x), T_ref, with_size, merging).order("S", end) - level, np.log(1e-3), np.log(10.0), xtol=1e-3))


def share_at_top(merging, T_ref=M.T11, with_size=False, level=TOP, lowest=True):
    """Merging share (fresh, and after the 2.5-fold loss) at which constant D reads ``level``, the lowest order there of the falling D laws or of fresh spreads 1.2, 1.5 and 2, and the share after the loss weighted by area loss. ``lowest=False`` skips the lowest order."""
    H = rate_at_top(merging, T_ref, with_size, level)
    growth = GROWTH if merging == "constant" else GROWTH**2
    others = min(mixed(a, H, T_ref, with_size, merging).order(r) for a in (1, 2) for r in "tS") if lowest else np.nan
    wide = min(M.Run(M.mixed_kernel(0, H, T_ref, with_size, merging), g).order("S") for g in (1.2, 1.5, 2.0)) if lowest else np.nan
    kernels = [M.mixed_kernel(0, h, T_ref, with_size, merging) for h in (H, None)]
    weighted = M.area_weighted_share(mixed(0, H, T_ref, with_size, merging), M.SMIN, *kernels, M.merging_share(H, T_ref))
    return M.merging_share(H, T_ref), M.merging_share(H * growth, T_ref / GROWTH**2 if with_size else T_ref), min(others, wide), weighted


LOW = {(al, T): share_at_top(al, T, ws) for al in ("constant", "growing") for T, ws in ((1e8, True), (1e2, True))}
LOW_1E8 = LOW["growing", 1e8][0]
ONE_LOG = {al: M.merging_share(rate_at_top(al)) for al in ("constant", "growing")}
SHORT_LOSS = M.merging_share(rate_at_top("growing", 1e8, True, end=1 / 1.5))
clock("what a low order allows", _s)

print(f"example: H11 = {H_HEAD}, D ~ 1/r², α constant, equal fresh crystallites, T11 = 1e8")
print(f"  merging holds {100 * SHARE:.1f} % of the fresh resistance and {100 * SHARE_END:.1f} % after the radius has grown {GROWTH:.1f} times ({100 * AREA_END:.1f} % weighted by the area that each pair loses)")
print(f"  the paper's condition for merging control, 2 α sqrt(θ/(π D)) << 1 (p. 359), reads {SHORT_TIME_GROUP:.0f} here: sufficient, not necessary")
print(f"  weighted by the area lost, merging holds half at S/S0 = {HALF_AREA:.3f}, after {100 * HALF_AREA_TIME:.0f} % of the run")
print(f"  merging holds half for a pair of the mean radius at S/S0 = {HALF:.3f}, after {100 * HALF_TIME:.0f} % of the run; logarithm depending on size: order {LOG_HEAD[0]:.3f} / {LOG_HEAD[1]:.3f}")
print(f"  fitted order {HEAD_ORDER[0]:.4f} / {HEAD_ORDER[1]:.4f}; area curve against constant D under diffusion control: largest gap {100 * GAP_HEAD:.2f} % with the time multiplied by {SCALE_HEAD:.3f}, {100 * GAP_SAME_RATE:.2f} % at equal fresh rate")
print(f"  over a 5-fold loss, time scale fitted again: largest gap {100 * GAP_5FOLD:.1f} %")
print("  local order at S/S0 = 1, 0.8, 0.6, 0.4: " + ", ".join(f"{HEAD.local(s):.2f}" for s in (1.0, 0.8, 0.6, 0.4)))
print("spread starts, same laws: " + "; ".join(f"spread {g}, share {100 * M.merging_share(h):.1f} %: {o[0]:.2f}/{o[1]:.2f}" for (g, h), o in SPREAD_MIX.items()))
print(f"merging share at which constant D reads {TOP:.2f} (equal area steps, logarithm with size): fresh, after the loss; lowest order at that merging rate of D ~ 1/r, D ~ 1/r² and of fresh spreads 1.2, 1.5, 2")
for (al, T), v in LOW.items():
    print(f"  α {al:<9} T11 {T:.0e} {100 * v[0]:5.1f} %  {100 * v[1]:5.1f} %   {v[2]:.2f}   (after the loss, weighted by area loss: {100 * v[3]:.1f} %)")
print("  one logarithm for all pairs, T11 = 1e8: " + ", ".join(f"α {al} {100 * v:.1f} %" for al, v in ONE_LOG.items()) + f"; α growing, T11 = 1e8, 1.5-fold loss: {100 * SHORT_LOSS:.1f} %")

# %%
_s = time.time()
SERIES = {}
for f in (1.0, 0.95, SHARE, 0.5, 0.0):
    SERIES[f] = M.EqualCrystallites(f).orders()
EQUAL_FOUR = [root(lambda f: M.EqualCrystallites(f).order(r) - 4, 0.5, 0.99) for r in "tS"]


def resistances_added(share):
    """K for D ~ 1/r² and constant α with 1/K the plain sum of the two resistances: no logarithm that depends on H."""
    def kernel(v, w):
        r, s = v ** (1 / 3), w ** (1 / 3)
        return 2 / (share / ((r + s) / 2) + (1 - share) / ((r**-2 + s**-2) / 2))
    return kernel


ADDED = M.Discrete(resistances_added(SHARE)).orders()
clock("explanation", _s)
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1))
for key, c, lab in (("1/r2", COLOR[1], "D ~ 1/r², α constant"), ("const", COLOR[3], "D constant, α constant"), ("grow", COLOR[5], "D constant, α growing")):
    ax[0].fill_between(100 * SHARES, SCAN[key].min(axis=1), SCAN[key].max(axis=1), color=c, alpha=0.3)
    ax[0].plot(100 * SHARES, SCAN[key][:, 0], ".-", color=c, lw=1.2, label=lab)
phi = np.linspace(0, 1, 60)
ax[0].plot(100 * phi, [M.EqualCrystallites(f).order("t") for f in phi], "k:", lw=1.2, label="D ~ 1/r², equal at all times (approximation)")
ax[0].axhspan(MERGING.min(), MERGING.max(), color=COLOR[4], alpha=0.12)
ax[0].axhspan(DIFFUSION.min(), 6.5, color=COLOR[2], alpha=0.10)
ax[0].plot(100 * SHARE, HEAD_ORDER[0], "k*", ms=11)
ax[0].set(xlabel="merging share of the fresh resistance, %", ylabel="fitted order n", ylim=(0.4, 6.5), title="bands: the two limits; star: the example")
ax[0].legend(fontsize=7)
s = np.linspace(M.SMIN, 1, 40)
ax[1].plot(s, [HEAD.local(x) for x in s], color=COLOR[1], label="the example")
ax[1].plot(s, [equal(3).local(x) for x in s], color=COLOR[3], label="D constant, diffusion control")
_t = ax[1].twinx()
_t.plot(s, [100 * M.merging_share(H_HEAD / x**3) for x in s], "k--", lw=1)
_t.set_ylabel("merging share at the grown radius, % (dashed)")
_t.set_ylim(0, 100)
_t.grid(False)
ax[1].set(xlabel=r"remaining area $S/S_0$", ylabel="local order", xlim=(1, M.SMIN), title="growth moves the control")
ax[1].legend(fontsize=7, loc="upper left")
t = np.linspace(0, HEAD.te, 80)
ax[2].plot(t / HEAD.te, [HEAD.S(x) for x in t], color=COLOR[1], lw=2.5, alpha=0.6, label="the example (starts with slow merging)")
ax[2].plot(t / HEAD.te, [equal(3, 0.33).S(SCALE_HEAD * x) for x in t], "--", color=COLOR[3], label="D constant, diffusion control, best time scale")
ax[2].set(xlabel="time over the time of a 2.5-fold loss", ylabel=r"$S/S_0$", title="the two area curves")
ax[2].legend(fontsize=7)
fig.tight_layout()
say("""**Slow merging at the start, order of diffusion control.** With merging at <<a:.0f>> % of the fresh resistance the fitted order is <<n1:.2f>> or <<n2:.2f>>, by the sampling rule. The nearest integer is 4, which Table 4 gives for diffusion control with constant $D$, and with the time of one of them multiplied by <<k:.2f>> the two area curves are at most <<g:.1f>> % apart; a measured curve needs that fit, because K is unknown. At the same fresh rate they are up to <<g0:.1f>> % apart. With the logarithm depending on size the example reads <<z1:.2f>> or <<z2:.2f>>. With wider fresh sizes the same happens at a larger share: at a spread of 1.5 and a share of <<s15:.0f>> % the order is <<m1:.2f>> or <<m2:.2f>>, and at a spread of 2 a share of <<s6:.0f>> % already gives order <<o6:.2f>> (equal time steps).

**Why.** While the area falls 2.5-fold the radius (volume over area) grows 2.5 times. Merging has a resistance $\\sim1/r$, migration one $\\sim r^2$, so their ratio changes with $r^3$ and the merging share falls from <<a:.0f>> to <<b:.0f>> % for a pair of the mean radius (to <<bw:.0f>> % with all pairs weighted by the area they lose). For the pair of the mean radius it is one half when <<h:.0f>> % of the area is left, after <<q:.0f>> % of the run; weighted by the area lost, when <<ha:.0f>> % is left, after <<qa:.0f>> % of the run. The local order climbs from <<l0:.2f>> to <<l1:.2f>>, and the fit returns a value between.
An approximation shows it in closed form: equal crystallites at all times, resistances added, $dS/dt\\sim-S^4/[\\varphi S+(1-\\varphi)S^{-2}]$ with $\\varphi$ the merging share. A constant rate gives order 4, merging alone 3, $D\\sim1/r^2$ alone 6. Fitted like the runs (equal time steps) it reads <<e1:.1f>>, <<e2:.1f>>, <<e3:.1f>>, <<e4:.1f>> and <<e5:.1f>> for shares of 100, 95, <<a:.0f>>, 50 and 0 %, and passes 4 at <<f:.0f>> %.
The full solution passes 4 near <<a:.0f>> %. The logarithm does not cause this difference: the balance with the two resistances simply added gives <<d1:.3f>> and <<d2:.3f>>, against <<n1x:.3f>> and <<n2x:.3f>> with the full rate. The two calculations differ only in the range of sizes that merging creates; it lowers the order by <<dd:.2f>>.

**What a low order allows.** Take an order of <<top:.2f>>, the upper end of merging control. At $T_{11}=10^8$, with constant or falling $D$, it needs a merging share of at least <<c1:.0f>> % if the merging constant does not depend on size, and of <<g1:.0f>> % if it grows as in the paper's case 5. At $T_{11}=10^2$, the low end of the paper's range, these shares are <<c2:.0f>> and <<g2:.0f>> %. These shares are floors for a 2.5-fold loss, for equal fresh crystallites and with the logarithm depending on size (one logarithm for all pairs, as in the paper, needs <<x:.0f>> and <<y:.0f>> % at $T_{11}=10^8$); wider fresh sizes and falling $D$ read higher at the same merging rate. A shorter run needs less: over a 1.5-fold loss <<sl:.0f>> % is enough for the same order (growing constant, $T_{11}=10^8$). After the 2.5-fold loss merging holds only <<ge:.0f>> % for a pair of the grown mean radius, or <<gw:.0f>> % weighted by the area lost (growing constant, $T_{11}=10^8$). So within this model a low order means that merging was a large part of the resistance at the start, not that it still is.""",
    a=100 * SHARE, b=100 * SHARE_END, n1=HEAD_ORDER[0], n2=HEAD_ORDER[1], n1x=HEAD_ORDER[0], n2x=HEAD_ORDER[1], g=up(100 * GAP_HEAD, 1), s15=100 * M.merging_share(0.0098), m1=SPREAD_MIX[1.5, 0.0098][0], m2=SPREAD_MIX[1.5, 0.0098][1],
    s6=100 * M.merging_share(0.0325), o6=SPREAD_MIX[2.0, 0.0325][0], l0=HEAD.local(1.0), l1=HEAD.local(M.SMIN), e1=SERIES[1.0][0], e2=SERIES[0.95][0], e3=SERIES[SHARE][0], e4=SERIES[0.5][0], e5=SERIES[0.0][0],
    f=100 * EQUAL_FOUR[0], d1=ADDED[0], d2=ADDED[1], top=TOP, c1=100 * LOW["constant", 1e8][0], c2=100 * LOW["constant", 1e2][0], g1=100 * LOW_1E8, g2=100 * LOW["growing", 1e2][0], ge=100 * LOW["growing", 1e8][1],
    k=SCALE_HEAD, g0=up(100 * GAP_SAME_RATE, 1), z1=LOG_HEAD[0], z2=LOG_HEAD[1], bw=100 * AREA_END, h=100 * HALF, q=100 * HALF_TIME, ha=100 * HALF_AREA, qa=100 * HALF_AREA_TIME, dd=SERIES[SHARE][0] - ADDED[0], x=100 * ONE_LOG["constant"], y=100 * ONE_LOG["growing"], sl=100 * SHORT_LOSS, gw=100 * LOW["growing", 1e8][3])

# %% [markdown]
# ### 3. What else the order does not tell
#
# Back to the pure limits: the size law of $D$, a coarse second mode, and the logarithm that the paper takes equal for all pairs.

# %%
_s = time.time()
D2 = ORDERS[1]


@lru_cache(maxsize=None)
def rival(spread):
    """Area gap between D ~ 1/r² (spread 1.2) and D ~ 1/r with another spread."""
    return M.misfit(run(1, 1.2), M.Run(-1 / 3, spread, Smin=0.33).tabulate())[0]


def best_rival(lo=1.05, hi=2.0, n=6):
    """Bounded search over the spread, after a scan with one change of direction."""
    g = np.linspace(lo, hi, n)
    v = np.array([rival(x) for x in g])
    if np.sum(np.diff(np.sign(np.diff(v))) != 0) != 1:
        raise RuntimeError("the gap has not one interior minimum on the scan")
    i = int(np.argmin(v))
    r = minimize_scalar(rival, bounds=(g[i - 1], g[i + 1]), method="bounded", options=dict(xatol=2e-3))
    return float(r.x), float(r.fun)


RIVAL = best_rival()
SIX = {"t": root(lambda g: run(1, g, 12).order("t") - 6, 1.2, 1.3, 2, 1e-4), "S": root(lambda g: run(1, g, 12).order("S") - 6, 1.2, 1.3, 2, 1e-4), "case 2": root(lambda g: run(2, g).order("S") - 6, 1.8, 1.9, 2, 1e-4)}
H_KNOWN = 0.0689  # chosen so that merging holds 60 % of the fresh resistance
KNOWN = M.merging_share(H_KNOWN), curve_gap(H_KNOWN, case=2)[0]
LIMITS_APART = M.misfit(equal(3), run(4, 2.0, Smin=0.33))[0], M.misfit(run(4, 2.0), equal(3, 0.33))[0]
clock("size law", _s)

_s = time.time()
coarse = lru_cache(maxsize=None)(lambda ratio, q=6: M.Run(1 / 3, M.two_modes(ratio, 0.4), q=q).orders())
COARSE = {r: root(lambda x: M.richardson(lambda q: coarse(x, q))[i] - EDGE[r], 10, 15, n_scan=3, xtol=2e-3) for i, r in enumerate("tS")}
COARSE_14 = coarse(14.0)
METAL = 0.4 * 14 / (0.4 * 14 + 0.6)
WIDE = {g: run(4, g, 4).orders() for g in (4.6, 5.1)}
LOGS = {(a, T): mixed(a, None, T, True).orders() for a in (0, 2) for T in (1e2, 1e8)}
clock("coarse mode, wide spread, logarithm", _s)

print(f"D ~ 1/r² alone, spread 1 to 2: order {D2.min():.3f} to {D2.max():.3f}")
print(f"order 6 at a spread of {SIX['t']:.4f} / {SIX['S']:.4f} for D ~ 1/r², and of {SIX['case 2']:.3f} for D ~ 1/r (equal area steps)")
print(f"area curve of D ~ 1/r² at a spread of 1.2 matched by D ~ 1/r at {RIVAL[0]:.2f} within {100 * RIVAL[1]:.2f} %")
print(f"equal fresh sizes: D ~ 1/r² with merging at {100 * KNOWN[0]:.1f} % of the fresh resistance (H11 = {H_KNOWN}) against D ~ 1/r: {100 * KNOWN[1]:.2f} %")
print(f"closest pair of the pure limits (constant D from equal sizes, constant α from a spread of 2): {100 * LIMITS_APART[0]:.2f} % / {100 * LIMITS_APART[1]:.2f} % by the base")
print(f"coarse mode with 40 % of the area, constant α: order of diffusion control from a size ratio of {COARSE['t']:.2f} / {COARSE['S']:.2f}; ratio 14: {COARSE_14[0]:.3f} / {COARSE_14[1]:.3f}")
print("one wide mode, constant α: " + "; ".join(f"spread {g}: {v[0]:.3f} / {v[1]:.3f}" for g, v in WIDE.items()) + f"  (edge {EDGE['t']:.3f} / {EDGE['S']:.3f})")
for (a, T), v in LOGS.items():
    print(f"logarithm with size, equal fresh crystallites, D ~ r^-{a}, T11 = {T:.0e}: {v[0]:.3f} / {v[1]:.3f}  (one logarithm: {ORDERS[{0: 3, 2: 1}[a]][0, 0]:.3f} / {ORDERS[{0: 3, 2: 1}[a]][0, 1]:.3f})")
say("""**The size law of $D$.** The law $D\\sim1/r^2$, of similarity order 6, gives <<a:.2f>> to <<b:.2f>> over these spreads. Order 6 itself comes from that law at a spread of <<c:.2f>> to <<d:.2f>> or, with equal area steps, from $D\\sim1/r$ at <<e:.2f>>. A better fit does not decide either: the area curve of $D\\sim1/r^2$ at a spread of 1.2 is matched within <<f:.1f>> % by $D\\sim1/r$ at a spread of <<g:.2f>>. A measured fresh size distribution removes the freedom of the spread, but not that of the merging: from equal fresh sizes $D\\sim1/r^2$ with merging at <<ks:.0f>> % of the fresh resistance gives the area curve of $D\\sim1/r$ within <<kg:.1f>> %, once the time is scaled. The paper reads the 7.7 to 8 of Hughes et al. as a "strongly size dependent diffusion coefficient" (p. 361). In this model $D\\sim1/r^2$, the strongest law of its Table 3, already gives <<w0:.2f>> to <<w1:.2f>> at a spread of 2; the loss of area behind the quoted order is not printed, so this is no test of those data.

**The two limits by their curves.** The closest pair of area curves from the two limits is <<h:.1f>> % apart, so an error of 5 % in the area hides even that difference.

**A coarse second mode.** Under pure merging control with constant $\\alpha$, a second mode of crystallites <<i:.0f>> to <<j:.0f>> times larger that holds 40 % of the fresh area lifts the order to that of diffusion control. At a ratio of 14 this mode holds <<k:.0f>> % of the metal. One very wide mode does the same at a spread between 4.6 and 5.1.

**The logarithm.** The paper calls the size dependence of its logarithm "also weak and can be neglected" (p. 360). For equal fresh crystallites, keeping it lowers the order of $D\\sim1/r^2$ by <<l8:.2f>> at $T_{11}=10^8$ and by <<l2:.2f>> at $T_{11}=10^2$ (equal time steps). The lower end of diffusion control moves from <<m0:.2f>> to <<m8:.2f>> and <<m2:.2f>>. It stays above merging control.""",
    a=D2.min(), b=up(D2.max()), c=SIX["t"], d=SIX["S"], e=SIX["case 2"], f=up(100 * RIVAL[1], 1), g=RIVAL[0], h=100 * max(LIMITS_APART), i=COARSE["S"], j=COARSE["t"], k=100 * METAL, ks=100 * KNOWN[0], kg=up(100 * KNOWN[1], 1), w0=D2[-1].min(), w1=up(D2[-1].max()),
    l8=ORDERS[1][0, 0] - LOGS[2, 1e8][0], l2=ORDERS[1][0, 0] - LOGS[2, 1e2][0], m0=DIFFUSION.min(), m8=LOGS[0, 1e8].min(), m2=LOGS[0, 1e2].min())

# %% [markdown]
# ## Validation
#
# None of these checks uses the figures.

# %%
_s = time.time()
CELLS, H_TEST, T_TEST = (100, 200, 400), (1e-3, 1e-2, 0.1, 1.0, 10.0), (1e2, 1e5, 1e8)


def capture_study(**defect):
    """Diffusion control at T = 1e8 against Eq. 9a on three grids."""
    ref = M.capture_exact(1e8)
    v = {n: M.capture([1e8], None, n, **defect)[0] for n in CELLS}
    err = [v[n] - ref for n in CELLS]
    return {"c12_error": abs((4 * v[400] - v[200]) / 3 / ref - 1), "c12_order": observed_orders(lambda n: v[n], CELLS)["orders"][-1],
            "ladder": [e / ref for e in err]}


def capture_exact_order(ratio=1.025, **defect):
    """Order against Eq. 9a of the two finest grids, with time steps so short that their error does not count."""
    ref = M.capture_exact(1e8)
    a, b = (M.capture([1e8], None, n, ratio=ratio, **defect)[0] - ref for n in CELLS[1:])
    return float(np.log2(abs(a / b)))


def merging_study(H_test=H_TEST, **defect):
    """Finite merging rates against the magnitude of Eq. 9: largest relative error of the Richardson limit."""
    worst = 0.0
    for H in H_test:
        a, b = (M.capture(T_TEST, H, n, **defect) for n in (200, 400))
        worst = max(worst, max(abs((4 * y - x) / 3 / M.capture_exact(T, H) - 1) for x, y, T in zip(a, b, T_TEST)))
    return worst


CAP, CAP_EXACT, CAP_EXACT_TABLE = capture_study(), capture_exact_order(), capture_exact_order(1.1)
FINE = [M.capture([1e8], None, 400, order_lu=o)[0] for o in ("COLAMD", "MMD_AT_PLUS_A")]
CAP_NOISE = abs(FINE[0] - FINE[1]) / abs(M.capture([1e8], None, 200)[0] - FINE[0])
MERGE_ERR = merging_study()
LEAD = {H: M.capture_exact(1e8, H) * (np.log(4e8) - 2 * M.EULER + 2 / H) for H in (0.01, 3.0)}  # F ln(T beta), Eq. T1-4
clock("capture rate", _s)

_s = time.time()
CLOSED = {g: M.ConstantKernel.from_lognormal(g).orders() for g in (1.2, 1.5, 2.0)}


def closed_gap(**defect):
    """Largest relative gap between fixed pivots (Richardson) and the closed form for constant D."""
    lim = (lambda g: M.richardson(lambda q: M.Run(0.0, g, q=q, **defect).orders())) if defect else (lambda g: RICH[3, g])
    return max(np.max(np.abs(lim(g) / CLOSED[g] - 1)) for g in CLOSED)


def pivot_order(**defect):
    """Self-convergence of the order of case 4 at a spread of 2 on 3, 6 and 12 pivots per doubling."""
    solve = lambda q: (M.Run(1 / 3, 2.0, q=q, **defect) if defect or q == 3 else run(4, 2.0, q)).order("S")
    return observed_orders(solve, (3, 6, 12))["orders"][-1]


ORDER0_GAP = lambda k12=None: max(abs(FIGRUN[c].local(1.0) / M.unisized_order(m, k12) - 1) for c, m in M.CASES.items())
VOLUME = max(run(c, 2.0).volume_gap for c in M.CASES)
P_ORDER = pivot_order()
P_NOISE = abs(M.Run(1 / 3, 2.0, q=12, rtol=1e-10).order("S") - run(4, 2.0, 12).order("S")) / abs(run(4, 2.0, 12).order("S") - run(4, 2.0, 6).order("S"))


def random_starts(n=100, seed=25):
    """Orders (constant D, equal time steps) of random starts of 2 or 3 sizes, from the closed form."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        k = rng.integers(2, 4)
        out.append(M.ConstantKernel(np.exp(np.r_[0, np.cumsum(rng.uniform(0.05, 4, k - 1))]), np.exp(rng.uniform(-8, 3, k)), h=0.25, span=(-60.0, 60.0)).order("t"))
    return np.array(out)


RANDOM, BASE = random_starts(), M.ConstantKernel([1.0], [1.0], h=0.25, span=(-60.0, 60.0)).order("t")
clock("balance", _s)

_s = time.time()
_h = np.geomspace(1e-3, 1e4, 50)
_g = M.CubicSpline(np.log(_h), [1 / M.capture_exact(M.T11, x) - 2 / x for x in _h])
quad_rate = lambda T, H=None: np.full_like(np.asarray(T, float), M.capture_exact(M.T11)) if H is None else 1 / (_g(np.log(H)) + 2 / H)
ROUTE_PIVOTS = np.max(np.abs(M.richardson(lambda q: M.Run(M.mixed_kernel(2, H_HEAD), 1.0, q=q).orders()) / HEAD_ORDER - 1))
ROUTE_RATE = np.max(np.abs(M.Discrete(M.mixed_kernel(2, H_HEAD, F=quad_rate)).orders() / HEAD_ORDER - 1))
FALLING = {h: M.Discrete(M.mixed_kernel(0, h, merging=lambda r, s: 2 / (r + s))).orders() for h in (H_HEAD,)}
clock("second routes of the example", _s)

print(f"pymrm capture rate, diffusion control, T = 1e8, {CELLS} cells: relative errors against Eq. 9a " + ", ".join(f"{e:.2e}" for e in CAP["ladder"]))
print(f"  observed order {CAP['c12_order']:.3f} from the three levels, {CAP_EXACT:.3f} against Eq. 9a with time steps growing by 2.5 %; Richardson limit within {CAP['c12_error']:.1e}")
print(f"  with the steps of the table (10 %) the order against Eq. 9a reads {CAP_EXACT_TABLE:.3f}: their small error does not shrink with the grid, so it adds to the ratio of the errors")
print(f"  finite merging rate, H = 0.001 to 10, T = 1e2 to 1e8: Richardson limits within {MERGE_ERR:.1e} of the magnitude of Eq. 9")
print("  F ln(T beta) at T = 1e8: " + ", ".join(f"{v:.3f} at H = {k}" for k, v in LEAD.items()))
print(f"constant D, spreads 1.2, 1.5, 2: pivots against the closed form within {closed_gap():.1e}")
print(f"local order at time zero, five laws: discrete balance against the closed form below 1e-9 (here {ORDER0_GAP():.1e})")
print(f"pivots, constant α, spread 2: observed order {P_ORDER:.2f} (three levels); volume kept below 1e-10 (here {VOLUME:.1e}), an identity of the split")
print(f"the example: fixed pivots against discrete sizes {ROUTE_PIVOTS:.1e}, quadrature of Eq. 9 in place of the pymrm rate {ROUTE_RATE:.1e} (relative, in the order)")
print(f"constant D, {len(RANDOM)} random starts of 2 or 3 sizes: {np.sum(RANDOM < BASE)} below equal sizes; smallest excess {RANDOM.min() - BASE:.1e}, largest order {RANDOM.max():.2f}")

# %% [markdown]
# Two notes. The pivots and the closed form share the fit and $S\sim v^{2/3}$; the closed form has no size grid. The smallest excess among the random starts is small because the search comes close to equal sizes itself.
#
# ### Claims and what breaks them
#
# All thresholds were set with the planning values known, so passing them is no blind test. Those on the orders (3.5, the middle between the paper's 3 and 4), on the integer and on the merging share (one half) follow from the paper or from the question; an area error of 5 % is a CHOSEN level.
# The rows inject one defect each, or a competing reading.

# %%
_s = time.time()
STEPS = np.array([np.diff(ORDERS[c], axis=0) for c in (1, 2, 3, 4)])
for i, c in enumerate((1, 2, 3, 4)):  # both ends of a step on the same grids
    STEPS[i, 2] = run(c, 1.3).orders() - run(c, 1.2).orders()
    STEPS[i, 4] = run(c, 1.5).orders() - run(c, 1.4).orders()
    STEPS[i, 5] = run(c, 1.6).orders() - run(c, 1.5).orders()
    STEPS[i, 9] = run(c, 2.0).orders() - run(c, 1.9).orders()
B, SPEC = {}, {}


def bound(name, value, lo=None, hi=None, basis="chosen", note="threshold set with the planning value known"):
    """Collect a claim with a window."""
    B[name], SPEC[name] = value, ("bound", {k: v for k, v in dict(min=lo, max=hi, basis=basis, note=note).items() if v is not None})


def value(name, x, rtol=1e-3, atol=0.0):
    """Collect a claim that CI compares with the stored value."""
    B[name], SPEC[name] = x, ("value", dict(rtol=rtol, atol=atol))


bound("c1_figures", rms(ALL), hi=0.015, note="rms in S/S0 over Figs. 2 to 4, DIGITISED")
value("c1_largest", np.abs(ALL).max(), rtol=0.01)
bound("c2_order0", ORDER0_GAP(), hi=1e-9, basis="theory")
bound("c3_merging_high", MERGING.max(), hi=3.5, note="middle between the paper's 3 and 4")
bound("c3_merging_low", MERGING.min(), lo=1.9)
bound("c4_diffusion_low", DIFFUSION.min(), lo=3.5, note="middle between the paper's 3 and 4")
value("merging_low", MERGING.min()), value("merging_high", MERGING.max(), rtol=2e-4), value("diffusion_low", DIFFUSION.min(), rtol=2e-4), value("diffusion_high", DIFFUSION.max()), value("d2_low", D2.min())
bound("c5_width", D2.max() - D2.min(), lo=2.0)
bound("c6_step", STEPS.min(), lo=5e-4, note="smallest of 80 steps of 0.1 in the spread, cases 1 to 4; case 5 is left out because its steps are smaller")
for c in (1, 2, 3):
    value(f"c7_area_case{c}", LAST[c], rtol=0.0, atol=2e-3)
bound("c7_merging_departure", DEPART, hi=0.5)
bound("c8_rival", RIVAL[1], hi=0.05, note="area error of 5 %")
value("c8_rival_gap", RIVAL[1], rtol=0.03), value("c8_rival_spread", RIVAL[0], rtol=0.01)
bound("c9_limits_apart", LIMITS_APART[0], hi=0.05, note="area error of 5 %"), bound("c9_limits_apart_other_base", LIMITS_APART[1], hi=0.05, note="area error of 5 %")
bound("c10_coarse14", min(COARSE_14[i] - EDGE[r] for i, r in enumerate("tS")), lo=0.0, note="order of the coarse-mode start above the lower end of diffusion control, both rules")
value("c10_ratio_t", COARSE["t"], rtol=2e-3), value("c10_ratio_S", COARSE["S"], rtol=2e-3), value("c10_metal", METAL)
value("c11_six_t", SIX["t"], 0.0, 2e-3), value("c11_six_S", SIX["S"], 0.0, 2e-3), value("c11_six_case2", SIX["case 2"], 0.0, 2e-3)
bound("c12_error", CAP["c12_error"], hi=3e-4), bound("c12_order", CAP["c12_order"], 1.9, 2.1, "theory", "self-convergence"), bound("c12_order_exact", CAP_EXACT, 1.9, 2.1, "theory", "against Eq. 9a")
bound("c12_noise", CAP_NOISE, hi=1e-3, basis="tolerance", note="round-off companion: two orderings of the factorisation, over the finest grid difference")
bound("c13_fig1_9a", FIG1["9a"], hi=0.012, note="rms, Fig. 1, DIGITISED"), bound("c13_fig1_9pp", FIG1["9''a"], hi=0.012, note="as c13_fig1_9a"), bound("c13_fig1_9ppp", FIG1["9'''a"], lo=0.02, note="as c13_fig1_9a")
bound("c14_log_gap", LOGS[0, 1e2].min() - MERGING.max(), lo=0.3)
bound("c15_closed", closed_gap(), hi=1e-4)
bound("c17_long", LONG_GAP[0], hi=0.03)
bound("c18_order", P_ORDER, 1.8, 2.1, "theory", "self-convergence, 3, 6 and 12 pivots per doubling")
bound("c18_noise", P_NOISE, hi=1e-2, basis="tolerance", note="integrator tolerance ten times tighter, over the finest grid difference")
bound("c19_volume", VOLUME, hi=1e-10, basis="identity", note="kept by the split onto the pivots")
value("c20_order_t", HEAD_ORDER[0]), value("c20_order_S", HEAD_ORDER[1])
bound("c21_curve", GAP_HEAD, hi=0.05, note="area error of 5 %")
value("c21_curve_gap", GAP_HEAD, rtol=0.05)
bound("c22_share_start", SHARE, lo=0.5, note="more than half"), bound("c22_share_end", SHARE_END, hi=0.5, note="less than half")
bound("c23_merging_rate", MERGE_ERR, hi=3e-4)
bound("c24_low_order_share", LOW_1E8, lo=0.5, note="more than half, T11 = 1e8")
value("c24_low_order_share_1e2", LOW["growing", 1e2][0], 5e-3), value("c24_low_order_end", LOW["growing", 1e8][1], 0.01), value("c24_low_order_constant", LOW["constant", 1e8][0], 5e-3)
bound("c24_other_laws", min(v[2] for v in LOW.values()) - TOP, lo=0.0, note="at those merging rates the falling D laws and wider fresh sizes read higher, so they need a larger share")
bound("c25_logarithm", np.max(np.abs(ADDED - HEAD_ORDER)), hi=0.01, note="effect on the order of adding the resistances without the logarithm that depends on H")
value("c25_equal_sizes", SERIES[SHARE][0]), value("c25_equal_four", EQUAL_FOUR[0])
value("c26_spread15_t", SPREAD_MIX[1.5, 0.0098][0]), value("c26_spread15_S", SPREAD_MIX[1.5, 0.0098][1]), value("c26_spread2", SPREAD_MIX[2.0, 0.00354][0]), value("c26_spread2_six_t", SPREAD_MIX[2.0, 0.0325][0]), value("c26_spread2_six_S", SPREAD_MIX[2.0, 0.0435][1])
value("c21_scale", SCALE_HEAD, rtol=2e-3), value("c21_same_rate_gap", GAP_SAME_RATE, rtol=0.01), value("c21_fivefold", GAP_5FOLD, rtol=0.01)
value("c33_half_area", HALF, rtol=5e-3), value("c33_half_time", HALF_TIME, rtol=0.01), value("c33_half_area_weighted", HALF_AREA, rtol=5e-3), value("c33_half_time_weighted", HALF_AREA_TIME, rtol=0.01), value("c22_area_share_end", AREA_END, rtol=0.01)
value("c24_low_area_end", LOW["growing", 1e8][3], 0.01), value("c24_one_log_constant", ONE_LOG["constant"], 5e-3), value("c24_one_log_growing", ONE_LOG["growing"], 5e-3), value("c24_short_loss", SHORT_LOSS, 5e-3)
value("c25_size_range", SERIES[SHARE][0] - ADDED[0], rtol=0.01)
value("c29_log_example_t", LOG_HEAD[0]), value("c29_log_example_S", LOG_HEAD[1])
value("c34_known_share", KNOWN[0], 5e-3), value("c34_known_gap", KNOWN[1], rtol=0.03), value("c5_d2_spread2_low", D2[-1].min())
value("c27_local_start", HEAD.local(1.0)), value("c27_local_end", HEAD.local(M.SMIN))
bound("c28_spread46", max(WIDE[4.6][i] - EDGE[r] for i, r in enumerate("tS")), hi=0.0, note="below diffusion control"), bound("c28_spread51", min(WIDE[5.1][i] - EDGE[r] for i, r in enumerate("tS")), lo=0.0, note="above")
value("c29_log_low_1e8", LOGS[0, 1e8].min()), value("c29_log_low_1e2", LOGS[0, 1e2].min()), value("c29_log_d2_1e2", LOGS[2, 1e2][0]), value("c29_log_d2_1e8", LOGS[2, 1e8][0])
bound("c30_route_pivots", ROUTE_PIVOTS, hi=2e-4), bound("c30_route_rate", ROUTE_RATE, hi=1e-4)
value("c31_falling_merging", FALLING[H_HEAD][0])
bound("c32_t14", abs(LEAD[0.01] - 1), hi=0.01, note="leading term of Eq. T1-4 as corrected here")
for name, (kind, opt) in SPEC.items():
    getattr(claims, kind)(name, B[name], **opt)
claims.count("c16_below_equal", RANDOM, BASE, min_margin=1e-8, above=False, note="of 100 random starts, seed 25, constant D")
claims.count("c1_within_reading", INSIDE, 0.0, min_margin=1e-3, note="points of Figs. 2 to 4 within the reading errors, DIGITISED")
claims.count("c13_fig1_within_reading", INSIDE1, 0.0, min_margin=1e-3, note="points of Fig. 1 within the reading error of Eq. 9a, DIGITISED")
claims.exact("c20_integer", int(np.rint(HEAD_ORDER).max()), margin=float(0.5 - np.abs(HEAD_ORDER - 4).max()), min_margin=0.1, note="nearest integer order, both rules")

# %%
STRONG, WEAK = 0.172, 0.00172


def row_loss_half():
    o = {c: np.array([equal(c).orders(0.5)] + [run(c, g).orders(0.5) for g in SPREADS[1:]]) for c in (1, 3, 4)}
    six = {"c11_six_t": root(lambda g: run(1, g, 12).order("t", 0.5) - 6, 1.2, 1.3, 2, 1e-4), "c11_six_S": root(lambda g: run(1, g, 12).order("S", 0.5) - 6, 1.2, 1.3, 2, 1e-4), "c11_six_case2": root(lambda g: run(2, g).order("S", 0.5) - 6, 1.7, 1.8, 2, 1e-4)}
    return six | {"merging_high": o[4].max(), "diffusion_low": o[3].min(), "diffusion_high": o[1].max(), "d2_low": o[1].min(), "c5_d2_spread2_low": o[1][-1].min()}


def row_loss_15():
    a = run(1, 1.2, 4, 1 / 15).order("t"), run(1, 1.3, 4, 1 / 15).order("t")
    d = np.r_[LONG[1, 1.05], LONG[1, 2.0]]
    return {"c5_width": d.max() - d.min(), "c6_step": a[1] - a[0]}


def row_faster_merging(H=STRONG):
    o = mixed(2, H).orders()
    p = mixed(2, H)
    return {"c20_order_t": o[0], "c20_order_S": o[1], "c20_integer": int(np.rint(o).max()), "c21_curve": curve_gap(H)[0], "c21_curve_gap": curve_gap(H)[0], "c21_scale": curve_gap(H)[1], "c22_share_start": M.merging_share(H),
            "c27_local_start": p.local(1.0), "c27_local_end": p.local(M.SMIN), "c25_equal_sizes": M.EqualCrystallites(M.merging_share(H)).order("t"),
            "c26_spread15_t": (s := M.Run(M.mixed_kernel(2, H), 1.5).orders())[0], "c26_spread15_S": s[1]}


def row_spread4():
    o = run(4, 4.0, 4).orders()
    return {"c3_merging_high": o.max(), "c14_log_gap": LOGS[0, 1e2].min() - o.max(), "c7_merging_departure": merging_departure(4.0, 4), "c28_spread51": min(o[i] - EDGE[r] for i, r in enumerate("tS"))}


def row_birth():
    R = M.Run(1 / 3, 2.0, birth=1.02)
    return {"c15_closed": closed_gap(birth=1.02), "c19_volume": R.volume_gap,
            "c30_route_pivots": np.max(np.abs(M.Run(M.mixed_kernel(2, H_HEAD), 1.0, birth=1.02).orders() / HEAD_ORDER - 1))}


def row_exact_as_paper():
    F = lambda T, H=None: 1 / (np.log(4 * T) + (0.0 if H is None else 1 / np.asarray(H)))
    return {"c30_route_rate": np.max(np.abs(M.Discrete(M.mixed_kernel(2, H_HEAD, F=F)).orders() / HEAD_ORDER - 1))}


def row_twice_as_fast():
    s, t = half_way(2 * H_HEAD)
    sw, tw = half_way_area(2 * H_HEAD)
    return {"c33_half_area": s, "c33_half_time": t, "c33_half_area_weighted": sw, "c33_half_time_weighted": tw, "c21_same_rate_gap": same_rate_gap(2 * H_HEAD), "c34_known_share": M.merging_share(2 * H_KNOWN), "c34_known_gap": curve_gap(2 * H_KNOWN, case=2)[0]}


ROWS = {  # label: what the claims become
    "competing reading: tau with the values of a pair": lambda: {"c1_figures": rms(ALL_PAIR), "c1_largest": np.abs(ALL_PAIR).max(), "c1_within_reading": int(np.sum(reading_margins(0.5) > 0))},
    "rate constant of sizes 1 and 2 taken as 2 in the closed form": lambda: {"c2_order0": ORDER0_GAP(2.0)},
    "spread 4 in place of at most 2, constant α": row_spread4,
    "spread 1.9 in place of 2": lambda: {f"c7_area_case{c}": last_departure(c, 1.9) for c in (1, 2, 3)},
    "area counted as the length, v^(1/3), growing α": lambda: (lambda x: {"c3_merging_low": x, "merging_low": x})(M.Run(2 / 3, 1.2, area=1 / 3).orders().min()),
    "constant D with merging at H11 = 0.01": lambda: {"c4_diffusion_low": mixed(0, 0.01).orders().min()},
    "loss of area 15-fold in place of 2.5-fold": row_loss_15,
    "loss of area 2-fold in place of 2.5-fold": row_loss_half,
    "rival held at the spread of 1.2": lambda: {"c8_rival": rival(1.2), "c8_rival_gap": rival(1.2), "c8_rival_spread": 1.2},
    "constant α from a spread of 1.05": lambda: {"c9_limits_apart": M.misfit(equal(3), run(4, 1.05, Smin=0.33))[0], "c9_limits_apart_other_base": M.misfit(run(4, 1.05), equal(3, 0.33))[0]},
    "coarse mode 10 times larger in place of 14": lambda: {"c10_coarse14": min(coarse(10.0)[i] - EDGE[r] for i, r in enumerate("tS")), "c10_metal": 0.4 * 10 / (0.4 * 10 + 0.6)},
    "coarse mode with 30 % of the area": lambda: {f"c10_ratio_{r}": root(lambda x: M.Run(1 / 3, M.two_modes(x, 0.3)).order(r) - EDGE[r], 11, 20, n_scan=3, xtol=1e-2) for r in "tS"},
    "planar in place of cylindrical diffusion (nu = 0)": lambda: {"c12_error": capture_study(nu=0)["c12_error"]},
    "gradient at contact from the first cell alone": lambda: {"c12_order": capture_study(cell_read=True)["c12_order"], "c12_order_exact": capture_exact_order(cell_read=True)},
    "time steps of 11 % in place of a second factorisation": lambda: {"c12_noise": abs(M.capture([1e8], None, 400, ratio=1.11)[0] - FINE[0]) / abs(M.capture([1e8], None, 200)[0] - FINE[0])},
    "Fig. 1 with twice the printed collision radius": lambda: (lambda d: {"c13_fig1_9a": d["9a"], "c13_fig1_9pp": d["9''a"], "c13_fig1_within_reading": int(np.sum(fig1_margins(0.25) > 0))})(score_fig1(0.25)),
    "Fig. 1 with 1.3 times the printed collision radius": lambda: {"c13_fig1_9ppp": score_fig1(1 / 1.3**2)["9'''a"]},
    "births 2 % too frequent": row_birth,
    "random starts compared with a spread of 1.3": lambda: {"c16_below_equal": int(np.sum(RANDOM < run(3, 1.3).order("t")))},
    "15-fold loss sampled in equal area steps": lambda: {"c17_long": LONG_GAP[1]},
    "every merger to the lower pivot, number kept": lambda: {"c18_order": pivot_order(lower_only=True)},
    "8 pivots per doubling in place of a tighter integrator": lambda: {"c18_noise": abs(M.Run(1 / 3, 2.0, q=8).order("S") - run(4, 2.0, 12).order("S")) / abs(run(4, 2.0, 12).order("S") - run(4, 2.0, 6).order("S"))},
    "merging ten times faster, H11 = 0.172": row_faster_merging,
    "merging ten times slower, H11 = 0.00172": lambda: {"c22_share_end": M.merging_share(WEAK * GROWTH**3), "c22_area_share_end": M.area_weighted_share(mixed(2, WEAK), M.SMIN, M.mixed_kernel(2, WEAK), M.mixed_kernel(2, None), M.merging_share(WEAK))},
    "sensitivity: merging twice as fast, H11 = 0.0344 and 0.1378": row_twice_as_fast,
    "sensitivity: 2.5-fold in place of 5-fold and 1.5-fold loss": lambda: {"c21_fivefold": GAP_HEAD, "c24_short_loss": LOW_1E8},
    "logarithm depending on size in place of one logarithm": lambda: {"c24_one_log_constant": LOW["constant", 1e8][0], "c24_one_log_growing": LOW_1E8},
    "merging term with the wrong sign (H = 0.01)": lambda: {"c23_merging_rate": merging_study((0.01,), sign=-1.0)},
    "low order set at 3.5 in place of the end of merging control": lambda: (lambda v, c: {"c24_low_order_share": v[0], "c24_low_order_end": v[1], "c24_low_area_end": v[3], "c24_low_order_constant": c[0]})(share_at_top("growing", with_size=True, level=3.5, lowest=False), share_at_top("constant", with_size=True, level=3.5, lowest=False)),
    "T11 = 1e8 in place of 1e2": lambda: {"c24_low_order_share_1e2": LOW["growing", 1e8][0], "c29_log_low_1e2": LOGS[0, 1e8].min(), "c29_log_d2_1e2": LOGS[2, 1e8][0]},
    "D growing with size, D ~ r": lambda: {"c24_other_laws": (lambda H: mixed(-1, H, merging="growing").orders().min() - TOP)(H_SCAN[6])},
    "no range of sizes: equal crystallites at all times": lambda: {"c25_logarithm": np.max(np.abs(SERIES[SHARE] - HEAD_ORDER)), "c25_size_range": 0.0},
    "order 5 in place of 4, equal crystallites": lambda: {"c25_equal_four": root(lambda f: M.EqualCrystallites(f).order("t") - 5, 0.3, 0.99)},
    "the two merging rates at a spread of 2 exchanged": lambda: {"c26_spread2": SPREAD_MIX[2.0, 0.0325][0], "c26_spread2_six_t": SPREAD_MIX[2.0, 0.00354][0], "c26_spread2_six_S": SPREAD_MIX[2.0, 0.00354][1]},
    "spread 5.1 in place of 4.6": lambda: {"c28_spread46": max(WIDE[5.1][i] - EDGE[r] for i, r in enumerate("tS"))},
    "one logarithm for all pairs": lambda: {"c29_log_low_1e8": DIFFUSION.min(), "c29_log_d2_1e8": ORDERS[1][0, 0], "c29_log_example_t": HEAD_ORDER[0], "c29_log_example_S": HEAD_ORDER[1]},
    "merging term 1/H in place of 2/H in the rate": row_exact_as_paper,
    "constant in place of falling merging rate": lambda: {"c31_falling_merging": mixed(0, H_HEAD).order("t")},
    "T/beta in place of T beta in Eq. T1-4": lambda: {"c32_t14": abs(M.capture_exact(1e8, 0.01) * (np.log(1e8 / 4) + 2 * M.EULER - 2 / 0.01) - 1)},
}
claims.define_rows(list(ROWS))
BREAK = [(row, name, v, claims.breaks(row, name, v)) for row, study in ROWS.items() for name, v in study().items()]
for literal, name in (("3.14", "merging_high"), ("3.90", "diffusion_low"), ("86 %", "c22_share_start"), ("3.9", "c20_order_S"), ("4.0", "c20_order_t")):
    claims.says(literal, name)
clock("break table", _s)

print(f"{'injected defect or competing reading':<64}{'failed':>7}  examples (claim: value with the defect)")
for r_ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<64}{len(hit):7d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
print(f"\n{len(ROWS)} rows; claims failed by at least one row: {len(_caught)} of {len(claims.metrics)}; open: {', '.join(sorted(set(claims.metrics) - _caught)) or 'none'}")
print("not caught by a row that names them: " + (", ".join(f"{m_} ({x_:.3g})" for _, m_, x_, c_ in BREAK if not c_) or "none"))
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That a given catalyst had this merging share, a given fresh spread or a given mechanism: no measured curve was at hand. That real fresh catalysts have spreads up to 2. That the paper is wrong about the mechanism of the
# catalysts it discusses. That an order proves a mechanism: it reads how the rate constant changes with size. Anything about growth by single atoms, or about $\theta^{\ast}$ = 1 s as a physical time.

# %% [markdown]
# ## What pymrm adds
#
# The paper has the balance, the rate for the general case, the law $n=4-3m$, the finding, from its own calculations, that the decay of the area is insensitive to the fresh distribution after a short time, and the criteria for the two kinds of control. This page adds numbers that
# were not found in it: how the fitted order depends on the fresh spread and how short the short time is, the order between the two limits, and how growth moves a catalyst from one control to the other.
#
# pymrm supplies the surface diffusion with a finite merging rate, a single boundary condition for all cases between the two limits, and the root finder and order study in `checks`. The quadrature of the paper's Eq. 9 gives the same rate: they differ by less than 3 in 10 000 (Validation). For the balance itself it adds nothing: that
# is NumPy and SciPy, with the fixed pivots of `J2.4`.

# %% [markdown]
# ## Reuse

# %%
_s = time.time()
# a histogram as fresh sizes: (number, volume, 1) per class, here 14 classes cut from a log-normal
def histogram(spread, classes=14):
    """Classes of equal width in ln d, volumes in mean fresh volumes; spread 1 in each class means one size."""
    z = np.linspace(-3.5, 3.5, classes)
    number, volume = np.exp(-z * z / 2), np.exp(3 * np.log(spread) * z)
    volume /= number @ volume / number.sum()
    return [(float(a), float(v), 1.0) for a, v in zip(number, volume)]


def closed_form(modes):
    """The same start through the closed form for constant D."""
    return M.ConstantKernel([v for _, v, _ in modes], [n for n, _, _ in modes]).orders()


HIST = {g: (M.Run(0.0, histogram(g), q=6).orders(), closed_form(histogram(g))) for g in (1.5, 2.0)}
HIST_GAP = max(np.max(np.abs(a - b)) for a, b in HIST.values())
HIST_MIXED = max(np.max(np.abs(M.Run(M.mixed_kernel(2, H_HEAD), histogram(g)).orders() - M.Run(M.mixed_kernel(2, H_HEAD), g).orders())) for g in (1.5, 2.0))
EXTREME = [np.max(np.abs(M.Run(M.mixed_kernel(2, h), 1.5).orders() - run(c, 1.5).orders())) for h, c in ((1e-6, 4), (1e5, 1))]
clock("reuse examples", _s)
print("histogram of 14 sizes, constant D: " + "; ".join(f"spread {g}: {a[0]:.3f}/{a[1]:.3f}, closed form {b[0]:.3f}/{b[1]:.3f}" for g, (a, b) in HIST.items()))
print(f"the same histograms with both resistances, H11 = {H_HEAD}: within {HIST_MIXED:.3f} of the log-normal starts they were cut from")
print(f"mixed kernel at H11 = 1e-6 and 1e5, spread 1.5: {EXTREME[0]:.4f} and {EXTREME[1]:.4f} from the orders of merging control (α constant) and diffusion control (D ~ 1/r²)")
say("""- **Before you read a mechanism from an order,** compute what your fresh sizes give. `Run(kernel, fresh).orders()` returns the fitted order for both sampling rules; `fresh` is a spread, or a list of modes `(number, mean volume, spread)`. For a measured histogram give each class as `(number, volume, 1)`, with volumes divided by the number-mean fresh volume, because $H_{11}$ and $T_{11}$ belong to that size; with `mixed_kernel` the code raises an error when the mean is not one. Tried with 14 classes at spreads of 1.5 and 2: within <<a:.3f>> of the closed form for constant $D$, and within <<c:.2f>> of the log-normal start with both resistances.
- **Your own rates:** `mixed_kernel(a, H11, T_ref, with_size, merging)` takes $D\\sim r^{-a}$, the ratio $H_{11}=\\alpha_{11}R_{11}/D_{11}$ of two mean fresh crystallites, $T_{11}$, and "constant", "growing" or a function `alpha(r, s)` of the radii in mean fresh radii that equals 1 at (1, 1); `merging_share(H11, T_ref)` turns $H_{11}$ into a share. At $H_{11}=10^{-6}$ and $10^5$ it returns the two limits within <<b:.3f>> in the order. Any other rate constant is a function `K(v, w)`.
- **Your own loss:** `Smin` is the remaining area. Use the loss and the sampling of your measurement: both move the order. For your own sampling times `t_meas`, the first one zero, use `fit_order(t, S)` with `t = run.te * t_meas / t_meas[-1]` and `S = np.array([run.S(x) for x in t])`, where `Smin` is the remaining area at the last one.
- **What to measure besides the area:** the fresh size distribution, because the order depends on it. It does not settle the mechanism: with known fresh sizes slow merging can still imitate another size law of $D$ (Results 3). A longer run can help: the example of Results 2 and constant $D$, less than <<e:.0f>> % apart over a 2.5-fold loss, are up to <<w:.0f>> % apart over a 5-fold loss, with the time scale fitted in both.
- **Related pages:** `J2.4` (the fixed pivot technique and the moments it keeps), `J2.6` (Smoluchowski's coagulation in three dimensions, one rate constant, the capture radius from counts), `B2.3` (which class of deactivation a run can show), `B2.1` (carbon on catalyst against time, an empirical law).""", a=up(HIST_GAP, 3), b=up(max(EXTREME), 3), c=up(HIST_MIXED), e=np.ceil(100 * GAP_HEAD), w=100 * GAP_5FOLD)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Beeckman and Froment (1979): pores blocked by coke, and when the activity curve does not show their open ends"
# description: "Coke covers active sites and blocks pores. When the pore sizes are not known, 16 evenly spaced points of activity against coke content with an error of 0.02 in the activity usually do not tell one open end from two for the pore set printed by the authors, and in a dead-end pore with coke formed from the product slow diffusion at a Thiele modulus of about 2 bends the start as much as a second open end does."
# categories: [sec:B, struct:S3, struct:S1, tier:T2, data:tier6, phase:gas-solid]
# date: 2026-12-23
# ---
#
# # Beeckman and Froment (1979): pores blocked by coke, and when the activity curve does not show their open ends
#
# **Catalog ID:** `B2.4` · **Structures:** `S3`, `S1` · **Tier:** T2
#
# **When the pore sizes are not known, 16 evenly spaced points of catalyst activity against coke content with an error
# of 0.02 in the activity usually do not tell whether the pores that the coke blocks have one open end or two, for the pore set that
# Beeckman and Froment (1979) print for a chromia-alumina catalyst.** In their model a covered site closes a narrow pore at once, but in a pore with two open
# ends the sites behind it can still be reached from the other side. For these pores and coke of the same size, the curves for one and
# two open ends still differ by up to 0.07 to 0.10 in activity after the scale of the coke content is fitted, but dead-end pores of other sizes, with their own scale, follow
# the curve for two open ends within about 0.013 to 0.029. A start that bends downwards is no proof either: in the
# dead-end pore of their 1982 paper, with coke formed from the product, slow diffusion at a Thiele modulus of about 2,
# higher than the constants printed there give, bends it as much as the second open end does in the printed pores.
# All of this is calculated; the papers print no measured activity to compare with.
#
# The table of these numbers, what a reader can conclude from a measured curve, and what the papers already say
# about it follow at the start of the Results.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.8"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B2.4-beeckman-froment-pore-blockage"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix, NumJac, newton
# and checks.find_roots. numpy and scipy: closed sums, linear programmes, simulations and the second routes.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}
BLUE, RED, GREEN, GREY = "#1f5fa8", "#c0392b", "#2e8b57", "0.45"


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# Coke lowers the activity of a catalyst in two ways: it covers active sites, and it blocks pores, so that
# sites that are still clean can no longer be reached. An empirical deactivation function (activity as a function
# of the coke content) does not separate the two. Beeckman and Froment (1979) derive the function from
# the pores: sites are covered at random, a covered site closes a pore that is not wider than the coke, and a
# site works as long as it is clean and can be reached from the gas.
#
# The paper itself judges pore structures by the shape of this curve (pp. 251 and 253, for networks of pores).
# For independent pores it also says that telling one open end from two asks for "a degree of accuracy in the
# experimentation which is not likely to be reached" (p. 250). For the same pores and the same coke size this page
# finds a difference of up to 0.07 to 0.10 in activity after fitting the coke scale, which an error of 0.02 does resolve; the distinction is lost
# when the pore sizes are free.
#
# Two later papers of the same authors extend the model. The 1980 paper (Chem. Eng. Sci. 35, 805-815) lets the
# coke grow at a finite rate, so that a pore is blocked some time after the first coke; the 1982 paper
# (Ind. Eng. Chem. Fundam. 21, 243-250) adds diffusion in the dead-end pore.

# %% [markdown]
# ## The published model
#
# **No concentration gradients (1979).** Every reachable clean site is covered at the same rate $r_{s0}$. Write
# $u = r_{s0}t$. In a dead-end pore, site $n$ from the mouth works while the sites 1 to $n$ are all clean, chance
# $e^{-nu}$. The means over a pore with $N$ sites are exact:
#
# $$\Phi_1 = \frac1N\sum_{n=1}^N e^{-nu},\qquad \Omega_1=\frac1N\sum_{n=1}^N\frac{1-e^{-nu}}{n}
#   \qquad\text{(one open end, Eqs. 21, 23, p. 247)}$$
#
# $$\Phi_2 = 2\Phi_1 - e^{-Nu},\qquad \Omega_2=2\Omega_1-\frac{1-e^{-Nu}}{N}
#   \qquad\text{(two open ends, Eqs. 32, 34, p. 248)}$$
#
# $\Phi$ is the relative activity and $\Omega$ the coverage, the fraction of all sites that carry coke. The coke
# content is proportional to $\Omega$ (Eq. 17, p. 247); the paper does not print the factor for this catalyst, so
# the **coke scale** is a free constant wherever two curves are compared here. For a set of independent pores, pores
# with $D \le D_c$ (the size of the coke) follow these sums and the sites in wider pores follow $e^{-u}$ and
# $1-e^{-u}$ (Eqs. 41, 42, p. 248).
#
# **Diffusion in the dead-end pore (1982).** A reacts reversibly to B on the clean sites, with $\sigma$ sites per metre:
#
# $$D_A s_p \frac{d^2 C_A}{dy^2} = \sigma S\,\frac{k_A K_A (C_A - C_B/K)}{C_t N_{Av}(1+K_AC_A+K_BC_B)},\qquad
#   C_A = C_A^s \text{ at the mouth},\quad \frac{dC_A}{dy}=0 \text{ at the blockage}$$
#
# (Eq. 1, p. 243, with the rate of p. 245 written per site). A site is covered at the rate $k_c'K_AC_A/(1+K_AC_A+K_BC_B)$ for coke from
# A or $k_c'K_BC_B/(1+K_AC_A+K_BC_B)$ for coke from B (Eqs. 14, 15). The concentration at a site, and so its covering
# rate, depends on where the pore is blocked. The page uses two descriptions of that, and names one of them at every
# number:
#
# - **the paper's averaged equations** (Eqs. 6 to 9, p. 244): the covering rate at $y$ is averaged over the
#   blockage positions beyond $y$, and the sites are then covered independently with this average rate;
# - **the exact chain** (the page's own): the pore is cut into $\sigma L$ equal slices with one site each, and
#   the open length is followed as a Markov chain. With $m$ open slices, site $j$ is covered at its own rate $K_{mj}$,
#   which leaves $j-1$ open slices. Nothing is averaged over blockage positions (the covering rates are means over each slice).
#
# | symbol | meaning | in the code |
# |---|---|---|
# | $u$ | reduced time $r_{s0}t$ | `u` |
# | $N$, $D_c$ | sites in a pore; size of the coke, angstrom | `N`, `coke_size` |
# | $\Phi$, $\Omega$ | relative activity; coverage | `a`, `o` |
# | $\sigma L$ | mean number of sites in the 1982 pore | `Pore82.sites` |
# | $\phi$ | Thiele modulus $L\sqrt{\sigma r'/(D_A s_p)}$, $r'$ the slope of the rate per site at the mouth | `Pore82.thiele()` |

# %% [markdown]
# ## Parameters and assumptions
#
# - **Pores of 1979:** Table II (p. 249), 16 pore sizes from 25 to 100 angstrom with their numbers of pores and
#   sites, and 225 sites in wider pores; coke of 50, 75 and 100 angstrom. The total of 1000 sites is the authors'
#   choice. They call the whole example "only illustrative", because some premises of the model may not be
#   fulfilled in butene dehydrogenation (p. 250).
# - **Pore of 1982** (all printed on p. 245): $C_A^s$ = 0.017 kmol/m³, $C_B^s$ = 0, $D_A$ = 0.04 m²/h, diameter 35 angstrom, $L$ = 0.2e-7 m,
#   $\sigma$ = 0.6e9 1/m, $K$ = 2, $K_A$ = 5.0 and $K_B$ = 3.0 m³/kmol, $C_t$ = 1e-8 kmol/kg, $k_A$ = 0.3e7 kmol/(kg h), $k_c'$ = 15 1/h (coke from A) and 300 1/h (coke from B).
#   $D_B$ is not in that list; the page takes $D_B = D_A$, which Fig. 2b supports (result 3), and shows what half and twice that value do.
# - **Assumptions of the 1979 paper** (p. 246): one site for the main reaction and for coking, coke that grows fast after
#   the first deposit, deposits at random, no diffusion limitation.
# - **CHOSEN by the page:** one site per slice, at the mouth side of the slice, in the exact chain; "even" coking (the same
#   rate for every reachable site) as a third case beside coke from A and from B; the measure of a bend and the noise test below;
#   the acceptance windows of the claims.

# %%
C0 = M.Config()                      # printed constants and page choices, see model.py
P82 = C0.pore
print(f"1982 pore: {P82.sites:.0f} sites on average, open cross-section {np.pi * P82.diameter**2 / 4:.3e} m2")

# %% [markdown]
# ## The data
#
# Neither paper prints a measured activity: the points in Fig. 6 of the 1979 paper are Monte Carlo results of Dumez (1975),
# and the measured points in Fig. 5 of the 1982 paper are a coke profile. The 1979 paper says in words that Dumez
# and Froment (1976) measured a roughly exponential fall with coke on this catalyst, and that the curves of Fig. 6
# are quite close to it (p. 250); here the largest difference between $e^{-C/C_m}$ with a free coke scale and the
# calculated curve is 0.10 to 0.12 with two open ends and 0.04 to 0.09 with one. The page loads Table II (Table I only feeds the check rows), the
# drawn curves of Figs. 5 and 6 and the Dumez points of the 1979 paper, and Figs. 2 and 3 of the 1982 paper. **All
# figure files are DIGITISED model curves or simulated points, not measurements.** The check values come from an independent script.

# %%
FILES = dict(table1="beeckman1979-table1.csv", table2="beeckman1979-table2.csv",
             drawn="beeckman1979-fig5-fig6-drawn.csv", dumez="beeckman1979-fig6-monte-carlo.csv",
             fig2="beeckman1982-fig2.csv", fig3="beeckman1982-fig3.csv")
DATA = {k: load_data(f, page=PAGE) for k, f in FILES.items()}
for f in [*FILES.values(), "check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "rows")

# %% [markdown]
# ## PyMRM implementation
#
# The 1979 model is algebra: NumPy sums. pymrm solves the pore of 1982. The concentration is needed for every
# possible blockage, so all open lengths are one system with the shape (cells, open lengths, 1):
#
# - **`construct_grad`, `construct_div`** (`nu=0`, a straight pore) along the pore, with $C_A = C_A^s$ at the mouth and zero
#   gradient (outward normal) at the closed end. They are assembled once;
# - **`construct_coefficient_matrix`** puts a face diffusivity of 0 at the blockage and behind it. A cell face lies on every
#   slice border, so the blockage is never inside a cell. Cells behind it hold a dummy linear rate that gives
#   $C_A = 0$ there;
# - **`NumJac`** on the last axis for the reversible Langmuir rate, and **`newton`**;
# - **`checks.find_roots`** for every Thiele modulus quoted here.
#
# The chain itself (12 sites) uses NumPy: its start slope and curvature are exact derivatives, no differencing.
# The averaged equations use the same pymrm solver with the site density $\sigma S(y,t)$, on 48 cells that are finer at the mouth.

# %%
_f = M.slice_field(P82, C0.cells)
_j = check_jacobian(_f.residual, 0.9 * _f.c.ravel() + 0.05)
assert _j["ok"], _j
print("Jacobian of the pore model against finite differences: ok")
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _s
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(DATA["table1"], DATA["table2"]), page=PAGE)
print(f"{len(CHECK)} of {len(load_data('check_values.csv', page=PAGE))} check values reproduced, each within its rtol")
assert B["sim_z"] < 4 and B["one_way_rise"] > -1e-10 and B["hull_route"] < 1e-4, "stop rule"

# %% [markdown]
# ## Results
#
# ### What the curve tells
#
# The **half gap** in the table is half the largest height of the curve above its lower convex envelope. For the
# printed sets that envelope is the straight line from the fresh point to the point where it touches the curve, and
# the curve itself after that. No convex curve comes closer to the curve than the half gap, even when its fresh
# activity is left free: if a convex $g$ stays within $d$ of the curve $f$, then $g-d$ is a convex curve below $f$
# and so lies below the envelope $E$; where $f-E$ is largest, $D$, this gives $f-g\ge D-d$, and as $f-g\le d$,
# $d\ge D/2$. The envelope raised by $D/2$ reaches that. The half gap is the size of the bend at the start.

# %%
display(Markdown("\n".join([
    "| activity difference between the pores with two open ends and | 50 angstrom | 75 angstrom | 100 angstrom |", "|---|---|---|---|",
    "| the nearest convex curve (half gap) | " + " | ".join(f"{B[f'half_gap_{d}']:.4f}" for d in M.SIZES) + " |",
    "| the best dead-end set found, pore sizes and coke scale free | " + " | ".join(f"{B[f'rival_{d}']:.4f}" for d in M.SIZES) + " |",
    "| the same pores as dead ends, coke size and coke scale free | " + " | ".join(f"{B[f'known_{d}']:.4f}" for d in M.SIZES) + " |",
    "| the same pores as dead ends, only the coke scale free | " + " | ".join(f"{B[f'same_size_{d}']:.4f}" for d in M.SIZES) + " |",
    "| Thiele modulus at which diffusion alone gives the same half gap (1982 pore, coke from B, exact chain) | "
    + " | ".join(f"{B[f'equal_{d}']:.2f}" for d in M.SIZES) + " |"])))
say("""**What a reader can conclude from a measured curve**

- **A start that is concave beyond the error** (activity falls slowly at first, then faster) can come from any of these, alone or together, and
  the list need not be complete: sites with two ways out; a diffusion limitation; coke that blocks only after a delay or first covers places that do
  nothing; an activity, a coke mass or a covering rate per site that differs from pore to pore or along a pore; or covering that is not random.
  It does not by itself mean "the pores have two open ends".
- **A convex or straight start within the error** tells nothing about open ends or blockage: coverage of two sites without any blockage,
  $(1-C/C_m)^2$, is convex as well. The whole curve tells more: this law stays <<a:.3f>>, <<b:.3f>> and <<c:.3f>> away from the printed set with
  dead-end pores (50, 75 and 100 angstrom, coke scale free).
- **If the pore sizes are not known**, dead-end pores of other sizes come within <<r1:.3f>>, <<r2:.3f>> and <<r3:.3f>> of the curve for two
  open ends (50, 75 and 100 angstrom). A fit of such pores to 16 evenly spaced points is rejected in <<f1:.0f>>, <<f2:.0f>> and <<f3:.0f>> % of
  simulated experiments at an error of 0.02 and in <<g1:.0f>>, <<g2:.0f>> and <<g3:.0f>> % at 0.01 (result 2).
- **If the pore sizes are known but the coke size is not**, one and two open ends differ by at most <<k1:.3f>>, <<k2:.3f>> and <<k3:.3f>>. A systematic
  error of half that size can hide the difference; a random error of that size in 16 points need not.
- **What else to measure:** the coke profile inside the pore or particle, and along an integral reactor. For pores open on both sides the 1982 paper
  (p. 246 and Appendix I) finds a minimum in the centre for coke from the reactant and two internal maxima for coke from the product. For the coking
  mechanism in an integral tubular reactor, the 1979 paper (p. 255) says that the average coke content does not suffice and that the profile is
  required. The page does not test what a profile tells about open ends.

**What the papers already say.** 1979, p. 250: one against two open ends asks for an accuracy "which is not likely to be reached". 1980, p. 809: with
slowly growing coke, the curves for pores open at both ends "are very similar in shape to those obtained for single ended pores". 1982, p. 246: with
diffusion and coke from the product (their Fig. 3b) the observed activity "has a much more linear behavior than when there are no concentration gradients". This page adds the numbers: the size of
the bend, the best dead-end imitation, the tests on 16 points below, and the Thiele modulus at which diffusion gives the same bend.""",
    a=B["square_1_50"], b=B["square_1_75"], c=B["square_1_100"], k1=B["known_50"], k2=B["known_75"], k3=B["known_100"],
    **{f"r{i}": B[f"rival_{d}"] for i, d in enumerate(M.SIZES, 1)},
    **{f"{c}{i}": 100 * B[f"power_fit_{d}_{e}"] for c, e in (("f", 2), ("g", 1)) for i, d in enumerate(M.SIZES, 1)})

# %% [markdown]
# ### 1. One pore: when does the curve start convex, and when concave?
#
# With $d\Omega = \Phi\,du$ the slope of the curve is $d\Phi/d\Omega = \Phi'/\Phi$ (a dash is $d/du$).
#
# **Conditions of both rules.** Every site has the same activity, the same covering rate and, once covered, the same mass
# of coke; sites are covered at random, independently of one another; coke forms on active sites only; a covered site blocks its pore at once; there is no diffusion
# limitation. The rule for two open ends also needs every blockable pore of the set to be open at both ends.
#
# **One way out: convex.** A site in a dead-end pore works while all $n$ sites on its only path, itself included, are
# clean: chance $e^{-nu}$. Under these conditions any set of dead-end pores has $\Phi = \sum_i w_i e^{-n_i u}$ with
# weights $w_i \ge 0$. Its slope is $-\langle n\rangle$, the mean of $n$ over the sites that still work, and
# $d\langle n\rangle/du = -\mathrm{Var}(n) \le 0$. The slope only rises, so the curve is convex from the first coke to
# the last. This also holds with unblockable pores in the set ($n = 1$).
#
# **Two ways out, coke that blocks at once: concave at the start.** Let every blockable pore of the set be open at both
# ends, under the same conditions. A site with $a$ sites on one side and $b$ on the other works with chance
# $e^{-u}(e^{-au}+e^{-bu}-e^{-(a+b)u}) = 1 - u + (\tfrac12 - ab)u^2 + \dots$ The start slope is $-1$ for every site, and
# the second derivative of $\Phi$ against $\Omega$ at the start is $-2\langle ab\rangle$, the mean over all sites. It is below
# zero as soon as one blockable pore holds three or more sites, however small its share of the sites. If all blockable
# pores hold one or two sites, the whole curve is a straight line. Dead-end pores in the same set work against the
# bend and can remove it. (The paper describes an inflection for all $N_s$ except 1 (p. 248); by the formula above
# the curve for $N_s = 2$ is straight as well.)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for x_, N in zip(ax, (3, 10)):
    for e, col in ((1, BLUE), (2, RED)):
        a, _, o = M.pore(N, M.U, e)
        x_.plot(o, a, color=col, label=f"{'one open end' if e == 1 else 'two open ends'}, exact sums")
        for r in B["_sim"]:
            if r[:2] == (N, e):
                x_.plot(r[4], r[3], "o", mfc="none", color=col, label="random simulation")
    x_.set(xlabel="coverage (fraction of sites with coke)", title=f"{N} sites in the pore")
ax[0].set_ylabel("relative activity")
ax[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
say("""The open symbols are a direct simulation that uses no formula of the paper: <<n:.0f>> pores per case, <<m>> means, all within 4 standard errors of the
sums (here at most <<z:.2f>>).""", n=C0.simulated, m=B["sim_means"], z=B["sim_z"])

# %% [markdown]
# **The conditions matter.** The rule "one way out: convex" needs all the conditions above. The cell below breaks four
# of them one at a time, with dead-end pores only: equal coke mass, equal covering rate, blocking at once, and coke
# on active sites only. Its last item adds dead-end pores to a set with two open ends.

# %%
say("""- **Coke mass that differs.** <<w1:.1f>> % of the sites in pores with 8 sites and <<w2:.1f>> % in pores with 31, and a coke mass per covered site that grows with the third
  power of the pore size (size taken proportional to the number of sites). The slope starts at <<a:.3f>> and reaches <<b:.3f>>: the curve falls faster later on, so it is not convex.
  The long pores take up much coke and close first; what is left loses more activity per unit of coke.
- **Covering rate that differs.** A third of the sites (<<w3:.0f>> %) in one-site pores that coke <<k:.0f>> times faster than pores with 3 sites. The slope starts at <<c:.3f>> and reaches <<d:.3f>>.
- **Coke that blocks after a delay.** A dead-end pore with 10 sites that is blocked only <<dl:.2f>> in $u$ after the first coke has a half gap of <<g:.4f>>, coke counted as covered sites. The delay is the
  subject of the 1980 paper (p. 806); there the coke keeps growing, so its coke content is not proportional to the covered sites.
- **Coke that first covers places without a reaction.** If inert places take up <<i1:.0f>> % of the coke that would cover all sites, <<i2:.0f>> times faster than a site is covered, the same 10-site dead-end pore has a half gap of <<ig:.4f>>.

- **Dead ends in the set.** With <<mw:.0f>> % of the sites in dead-end pores of 3 sites and <<mt:.0f>> % in pores of 3 sites with two open ends, the second derivative at
  the start is <<mx:+.3f>>: not concave.

Under the conditions above, <<n>> random sets of dead-end pores (1 to 60 sites) are all convex and the same sets with two open ends all start concave or straight, as the proofs say.""",
    w1=82.5, w2=17.5, a=B["counter_start"], b=B["counter_steepest"], w3=33, k=C0.counter_rate, c=B["rate_start"],
    d=B["rate_steepest"], dl=C0.delay, g=B["delay_gap"], i1=100 * C0.inert, i2=C0.inert_rate, ig=B["inert_gap"], n=2000, mw=100 * C0.mix_counter, mt=100 * (1 - C0.mix_counter), mx=B["mixed_start"])

# %% [markdown]
# **Coke that keeps growing.** The two rules are for coke that blocks at once. With slowly growing coke a set with two
# open ends need not start concave: for a network of parallel micropores with two exits each in the surrounding
# macropores, with the pore size distribution of this catalyst, Fig. 9 of the 1980 paper draws convex curves of
# activity against coke content (pp. 813 and 814).

# %% [markdown]
# ### 2. The printed set of pores
#
# Table II with coke of 50, 75 and 100 angstrom. The left panel shows the curve for two open ends with the best imitation by dead-end
# pores; the right panel shows what is left between the two.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for d, col in zip(M.SIZES, (BLUE, GREEN, RED)):
    k = B["_sets"][d]
    ax[0].plot(*k["curve"], color=col, label=f"two open ends, {d} angstrom")
    ax[0].plot(*k["rival"], "--", color=col, label=f"best dead-end set found, {d} angstrom")
    x = np.linspace(0, 1.05 * k["curve"][0][-1], 1500)
    ax[1].plot(x, M.on_axis(*k["rival"], x) - M.on_axis(*k["curve"], x), color=col, label=f"{d} angstrom")
q = DATA["dumez"]
ax[0].plot(q.coverage, q.activity, "k.", ms=4, label="Monte Carlo of Dumez (DIGITISED)")
ax[0].set(xlabel="coverage, or coke content over its scale", ylabel="relative activity", xlim=(0, 0.85))
ax[1].set(xlabel="coverage, or coke content over its scale", ylabel="dead-end set minus two open ends")
ax[0].legend(fontsize=7)
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
for d in M.SIZES:
    k = B["_sets"][d]
    print(f"{d} angstrom: best dead-end set found holds " + ", ".join(f"{100 * v:.0f} % of its sites in {n}-site pores" for n, v in k["mix"].items())
          + f"; coke scale {k['scale']:.2f}; known pores: best with coke of {B['_known'][d]} angstrom")

# %%
say("""**Size of the bend.** The second derivative at the start is <<a:.1f>>, <<b:.1f>> and <<c:.1f>> with two open ends and +<<d:.1f>>, +<<e:.1f>> and +<<f:.1f>> with one. That looks
like a clear difference, but it holds only at the start: the half gap is <<g:.4f>>, <<h:.4f>> and <<i:.4f>>. It is *half* the largest
gap because the nearest convex curve may lie above the fresh point and below the bend; if its fresh activity is held at 1, more is left, up to twice that value. The bend also disappears in a
mixture: with <<p:.0f>>, <<q:.0f>> and <<r:.0f>> % of the blockable sites in dead-end pores the start is straight.

**It depends on the 1000 sites**, which the authors chose. With a quarter of the sites per pore (rounded to whole sites) the half gaps are <<s1:.3f>>, <<s2:.3f>>, <<s3:.3f>>; with eight times as many
<<m1:.4f>>, <<m2:.4f>>, <<m3:.4f>>.

**The best dead-end set** was searched in two ways: linear programmes over the shares of 44 pore sizes from four starts, and a direct search over all pairs of sizes from 1 to 9 sites. They
agree within <<rr:.0e>> (the first is the better one). A better rival would only strengthen the message.""",
    a=B["start_two_50"], b=B["start_two_75"], c=B["start_two_100"], d=B["start_one_50"], e=B["start_one_75"], f=B["start_one_100"],
    g=B["half_gap_50"], h=B["half_gap_75"], i=B["half_gap_100"], p=100 * B["flip_50"], q=100 * B["flip_75"], r=100 * B["flip_100"],
    s1=B["few_50"], s2=B["few_75"], s3=B["few_100"], m1=B["many_50"], m2=B["many_75"], m3=B["many_100"], rr=5e-4)

# %% [markdown]
# **What can 16 measured points reject?** Take the fresh activity and 15 more points, evenly spaced up to 95 % of the largest coke content,
# with independent normal errors in the activity and an exact coke content. The pores really have two open ends. A test may
# call a wrong "not convex" in 5 % of the cases. The best test against one given convex curve is known (Neyman and Pearson), and a test against
# *all* convex curves cannot do better than that. The table gives this upper bound for the nearest convex points (least squares), for the
# convex curve that touches the true one, and for the nearest dead-end set found.

# %%
display(Markdown("\n".join([
    "| upper bound on the chance to reject, % | error 0.02: 50 | 75 | 100 angstrom | error 0.01: 50 | 75 | 100 angstrom |", "|---|---|---|---|---|---|---|"]
    + [f"| {lab} | " + " | ".join(f"{100 * B[f'power_{k}_{d}_{s}']:.0f}" for s in (2, 1) for d in M.SIZES) + " |"
       for k, lab in (("convex", "\"the curve is convex\", nearest convex points"), ("envelope", "\"the curve is convex\", touching convex curve"),
                      ("rival", "\"dead-end pores of any size\", nearest set found"))])))
say("""So with an error of 0.02 and evenly spaced points a real bend of this size is missed more often than it is found, for all three coke
sizes (first row, at most <<a:.0f>> %). Points placed for the bend do better: 6 fresh, 8 at its highest point and 2 at the touching point find it in
<<d1:.0f>>, <<d2:.0f>> and <<d3:.0f>> % of the experiments (50, 75 and 100 angstrom; exact for normal errors, one-sided 5 % test on the three mean
activities), and in <<e1:.0f>>, <<e2:.1f>> and <<e3:.0f>> % at an error of 0.01, but one must know beforehand where it is.

The table gives upper bounds, not the chance of a real test. A test that needs no chosen curve fits dead-end pores of free sizes and a free coke
scale to the 16 evenly spaced points (pairs of sizes from 1 to 13 sites, on a grid), and rejects them when the sum of squares is above the value
that 5 % of <<nn>> simulated experiments on the nearest fitted curve exceed. In <<nr>> simulated experiments per case, with two open ends and an
exact coke content, it rejects them in <<f1:.0f>>, <<f2:.0f>> and <<f3:.0f>> % at an error of 0.02 and in <<g1:.0f>>, <<g2:.0f>> and <<g3:.0f>> %
at 0.01 (standard error at most <<se:.0f>> points; 50, 75 and 100 angstrom), if the model is otherwise right. With the pore sizes known and only the
coke size and scale free, and an error of half the difference above, it rejects them in <<k1:.0f>>, <<k2:.0f>> and <<k3:.0f>> %; with the coke size
known as well, in <<m1:.0f>> % at 0.02.""", a=100 * B["power_convex_100_2"] + 0.5, nn=C0.fit_null, nr=C0.fit_runs,
    se=100 * B["fit_se"] + 0.5,
    **{f"{c}{i}": 100 * B[f"power_{k}_{d}_{e}"] for c, k, e in (("d", "design", 2), ("e", "design", 1), ("f", "fit", 2), ("g", "fit", 1))
       for i, d in enumerate(M.SIZES, 1)},
    **{f"k{i}": 100 * B[f"power_known_{d}"] for i, d in enumerate(M.SIZES, 1)}, m1=100 * min(B[f"power_same_{d}"] for d in M.SIZES))

# %%
say("""**Other laws through the same curves** (largest activity difference, coke scale free; 50, 75, 100 angstrom):

| law | dead-end pores | two open ends |
|---|---|---|
| $(1-C/C_m)^2$ | <<a1:.3f>>, <<a2:.3f>>, <<a3:.3f>> | <<b1:.3f>>, <<b2:.3f>>, <<b3:.3f>> |
| $e^{-C/C_m}$ | <<c1:.3f>>, <<c2:.3f>>, <<c3:.3f>> | <<d1:.3f>>, <<d2:.3f>>, <<d3:.3f>> |

For pores of one size with 10 to 50 sites and one open end, the first law stays within <<u:.3f>>.

**A reading.** The paper blocks pores with $D \\le D_c$ (p. 248), and with that rule the page follows the drawn curves of its Figs. 5 and 6 within <<e:.4f>> in coverage (<<n>> DIGITISED
points, read as the dark line nearest to the formula, so this is a weak test). The Monte Carlo points of Dumez in Fig. 6 lie up to <<f:.3f>> from these curves; with $D < D_c$ they lie within <<g:.3f>>. With $D < D_c$ the half gaps are <<s1:.4f>>, <<s2:.4f>> and <<s3:.4f>>, so
the choice does not change the message.""",
    **{f"a{i}": B[f"square_1_{d}"] for i, d in enumerate(M.SIZES, 1)}, **{f"b{i}": B[f"square_2_{d}"] for i, d in enumerate(M.SIZES, 1)},
    **{f"c{i}": B[f"exp_1_{d}"] for i, d in enumerate(M.SIZES, 1)}, **{f"d{i}": B[f"exp_2_{d}"] for i, d in enumerate(M.SIZES, 1)},
    **{f"s{i}": B[f"strict_{d}"] for i, d in enumerate(M.SIZES, 1)}, u=B["square_uniform"] + 5e-4, e=B["drawn_max"] + 5e-5, n=B["drawn_points"],
    f=B["dumez"], g=B["dumez_other"] + 5e-4)

# %% [markdown]
# ### 3. The dead-end pore with diffusion (1982)
#
# **First the figures of the paper, with the paper's averaged equations.** Fig. 2 shows the local coverage along the pore at five times, Fig. 3
# the observed activity, the observed coking rate and the fraction of working sites against the mean coverage.

# %%
fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
for j, (law, panel) in enumerate((("A", "a"), ("B", "b"))):
    k = B["_figures"][law]
    r = k["run"]
    for c, tm in enumerate(k["marks"], 1):
        ax[0, j].plot(k["z"], r["local"][int(np.argmin(abs(k["t"] - tm)))], color=plt.cm.viridis((c - 1) / 5), label=f"{tm:g} h")
    g = DATA["fig2"][DATA["fig2"].panel == panel]
    ax[0, j].plot(g.z_over_L, g.coverage, "ko", ms=3.5, mfc="none", label="Fig. 2 (DIGITISED)")
    ax[0, j].set(xlabel="distance from the mouth / L", ylabel="local coverage", title=f"coke from {law}", ylim=(0, 0.7))
    for nm, col, lab in (("activity", RED, "observed activity"), ("coking", GREEN, "observed coking rate"), ("sites", BLUE, "working sites")):
        ax[1, j].plot(r["coverage"], r[nm], color=col, label=lab)
        g = DATA["fig3"][(DATA["fig3"].panel == panel) & (DATA["fig3"].curve == nm)]
        ax[1, j].plot(g.coverage, g.activity, "o", ms=3.5, mfc="none", color=col)
    ax[1, j].set(xlabel="mean coverage", ylabel="fraction of the fresh value", xlim=(0, 0.35))
    ax[0, j].legend(fontsize=7)
ax[1, 0].legend(fontsize=8, title="lines: averaged equations\ncircles: Fig. 3 (DIGITISED)", title_fontsize=8)
fig.tight_layout()
plt.show()
say("""The rule, fixed before the comparison: every digitised point within 0.006 of the calculated curve, measured across the curve (chosen from the error on the axis ticks, see the sidecar). **<<p>> of the 4 panels pass:** Fig. 2a
<<a:.4f>>, Fig. 3a <<b:.4f>>, Fig. 3b <<c:.4f>>. **Fig. 2b misses it**, with <<d:.4f>> measured across the curve (<<v:.3f>> in coverage): <<o>> of its <<n>> points are outside, all on the
last curve (8.42 h) near its maximum, where the drawn coverage is higher; the first four times stay within <<f:.4f>>. Calculated for <<t:g>> h instead
of the printed 8.42 h, the last curve is within <<l:.4f>>; the cause is not established; with twice the cells and twice the time steps the calculated
coverage at these points changes by less than 0.002 (here <<gr:.4f>>). In Fig. 3b the drawn coking rate lies up to <<v3:.3f>> above the calculated
one, which the steep curve turns into <<c:.4f>>. Fig. 2b also supports $D_B = D_A$: with half or twice that value the largest miss of its
first four curves is <<db:.3f>> in coverage or more.

The pore has a Thiele modulus of <<phi:.2f>> and a fresh effectiveness factor of <<eta:.3f>>. The paper prints neither number.""",
    p=B["figures_passed"], a=B["fig2a"], b=B["fig3a"], c=B["fig3b"], d=B["fig2b"], o=B["fig2b_outside"], n=B["fig2b_points"],
    f=B["fig2b_first4"] + 5e-5, gr=B["fig2b_grid"], v=B["fig2b_vertical"], t=C0.later, l=B["fig2b_later"] + 5e-5, v3=B["fig3b_vertical"],
    db=B["fig2b_DB_miss"] - 5e-4, phi=B["thiele"], eta=B["effectiveness"])

# %% [markdown]
# **Then the exact chain.** The averaging of Eq. (7) is an approximation when coking depends on the blockage position. With coke from B, a pore blocked
# close to the mouth holds little B and cokes slowly, one that is open to the end cokes fast; the averaged rate gives both the same covering rate. The left panel
# compares the two descriptions for the same 12 slices and the printed constants, the right panel shows the bend against the Thiele modulus (changed through $k_A$).

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
NAMES = {"B": "coke from B", "even": "even coking", "A": "coke from A"}
for q, col in zip(M.LAWS, (RED, GREY, BLUE)):
    k = B["_chain"][q]
    ax[0].plot(*k["exact"], color=col, label=f"{NAMES[q]}, exact chain")
    ax[0].plot(*k["averaged"], "--", color=col, label=f"{NAMES[q]}, averaged equations")
    ax[1].plot(B["_gaps"]["phi"], B["_gaps"][q], color=col, label=f"{NAMES[q]}, exact chain")
for d in M.SIZES:
    ax[1].axhline(B[f"half_gap_{d}"], color="k", lw=0.8, ls=":")
    ax[1].text(1.02, B[f"half_gap_{d}"] + 4e-4, f"second open end, {d} angstrom", fontsize=7)
ax[1].axvline(B["thiele"], color="k", lw=0.8, ls="-.")
ax[1].text(B["thiele"] + 0.02, 0.05, "printed\nconstants", fontsize=7)
ax[0].set(xlabel="mean coverage", ylabel="observed activity", xlim=(0, 0.4), ylim=(0, 1))
ax[1].set(xlabel="Thiele modulus", ylabel="half gap in activity", ylim=(0, 0.06))
ax[0].legend(fontsize=7)
ax[1].legend(fontsize=8, loc="upper right")
fig.tight_layout()
plt.show()

# %%
say("""**Exact chain, 12 slices.** With one open end and diffusion the start of the curve turns from convex to concave at a Thiele modulus of about <<b:.1f>> for coke from B, <<e:.1f>> for even coking and
<<a:.1f>> for coke from A. At the printed constants the start is about straight for coke from B (second derivative <<sb:+.2f>>) and convex for even coking (<<se:+.2f>>) and coke from A (<<sa:+.2f>>).

- For coke from B the bend is as large as that of the second open end at a Thiele modulus of <<q1:.2f>>, <<q2:.2f>> and <<q3:.2f>> (50, 75 and 100 angstrom). At 3.0 the half gap is <<g1:.3f>>; it is <<g2:.3f>> for even coking and
  <<g3:.3f>> for coke from A. At the printed constants it is <<g0:.4f>> for coke from B.
- $D_B$ of half or twice $D_A$ moves the first limit from <<b2:.3f>> to <<s:.3f>> and <<f:.3f>>.

- The covering rate of the first slice is <<fs:.1f>> times higher when the whole pore is open than when the pore is blocked right behind that slice (coke from B).

**Averaged equations.** With the same slices they give a second derivative of <<ab:+.2f>> for coke from B, so a convex start, and their limit for coke from B is <<ax:.2f>> instead of <<b2:.2f>>; with sites at random places it is
<<ar:.2f>>. The last two differ by about <<pl:.2f>>, so the placement of the sites matters at that level, and the limits are given with one decimal. At equal coverage the activity of the averaged equations differs from the chain by up to <<db:.3f>> for coke
from B and <<da:.3f>> for coke from A. For even coking, where the covering rate does not depend on the blockage, the two agree to below 1e-6 (here <<de:.0e>>).""",
    fs=B["first_slice_ratio"], b=B["straight_B"], e=B["straight_even"], a=B["straight_A"], sb=B["start_B"], se=B["start_even"], sa=B["start_A"], q1=B["equal_50"], q2=B["equal_75"], q3=B["equal_100"],
    g0=B["gap_B_printed"], g1=B["gap_B_30"], g2=B["gap_even_30"], g3=B["gap_A_30"], b2=B["straight_B"], s=B["straight_B_slow"], f=B["straight_B_fast"], ab=B["start_averaged_B"],
    ax=B["straight_averaged_B"], ar=B["straight_averaged_random"], pl=B["straight_averaged_B"] - B["straight_averaged_random"], db=B["averaging_B"], da=B["averaging_A"], de=B["averaging_even"])
say("""**A random simulation of the averaging.** <<n:.0f>> pores with sites at random places, each site covered at the rate that belongs to the blockage of its own pore (Eq. 1 as in the paper, fixed seed). For coke from
B the activity at equal coverage differs from the averaged equations by up to <<b:.3f>>, <<z:.0f>> standard errors. For coke from A the largest difference is below 0.01 (here <<a:.4f>>, <<y:.1f>> standard errors), so the
simulation does not show one there. This simulation has other site positions than the chain, so the two sizes for B need not be equal.""",
    n=C0.random, b=B["random_B"], z=B["random_B_errors"], a=B["random_A"], y=B["random_A_errors"])

# %% [markdown]
# ## Validation
#
# - **Check table:** 77 values from an independent script (matrix exponentials, quadrature and closed forms, no pymrm and no page code) agree within their tolerances
#   before the first result. The rows of the closed sums test the page's transcription; the page's own second route for them is the random simulation of result 1. Some rows cover the pore networks of the paper, which this page does not use further.
# - **Second route for the pore of 1982:** the same chain from shooting solutions with SciPy, rates written out again, probabilities integrated in time. It shares the equations and the slices with the pymrm route, no code.
# - **Second route for the half gap:** the lower convex envelope of the sampled curve.
# - **Grid refinement** below: orders against the SciPy solution and from successive grids, the extrapolated limit against SciPy, and a companion quantity that is followed to much smaller errors to show that round-off is not reached.

# %%
o_ = B["_orders"]
print("second derivative at the start, exact chain, 4, 8, 16 and 32 cells per slice")
for q, v, e, x1, x2, g in o_["table"]:
    print(f"  {NAMES[q]:<12} " + " ".join(f"{t:.5f}" for t in v) + "   orders against SciPy " + " ".join(f"{t:.2f}" for t in x1)
          + "   from successive grids " + " ".join(f"{t:.2f}" for t in x2))
print("companion (uptake with half the pore open), 32, 64, 128 cells per slice: errors " + " ".join(f"{t:.1e}" for t in o_["companion"])
      + "   orders " + " ".join(f"{t:.2f}" for t in o_["companion_orders"]))
print(f"extrapolated limit against SciPy: below 1e-5 (here {B['limit_gap']:.0e}); activity curves, pymrm against SciPy, three laws: "
      f"below 1e-3 (here {max(B[f'route_{q}'] for q in M.LAWS):.0e})")
print(f"half gap, two routes: below 1e-4 (here {B['hull_route']:.0e}); Thiele modulus of the straight start, coke from B, pymrm against SciPy: "
      f"below 1e-3 (here {B['straight_scipy_gap']:.0e})")

# %% [markdown]
# ### Claims and break table
#
# Each number of the page is registered with its check. The break table injects one defect or one competing reading at a time and shows
# which claims fail. The rules were set with planning values known, so a pass is not a blind prediction; the miss of Fig. 2b is recorded as a miss.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [("sim_z", "bound", dict(max=4.0, basis=CH, note="largest distance, simulated means and closed sums, in standard errors")),
        ("sim_se", "bound", dict(max=0.0011, basis=CH, note="largest standard error of a simulated mean")),
        ("sim_means", "exact", dict(structural=True, note="number of means compared: 3 pores, 2 kinds, 6 times, 2 quantities")),
        ("one_way_rise", "bound", dict(min=-1e-10, basis="identity", note="one way out, 2000 random sets: smallest step of the slope; a theorem")),
        ("two_way_start", "bound", dict(max=1e-10, basis="identity", note="two ways out, the same sets: largest start second derivative; a theorem")),
        *[(k, "value", V(1e-4)) for k in ("counter_start", "counter_steepest", "rate_start", "rate_steepest", "delay_gap", "inert_gap")]]
for d in M.SIZES:
    SPEC += [(f"start_two_{d}", "value", V(1e-6)), (f"start_one_{d}", "value", V(1e-6)), (f"half_gap_{d}", "value", V(1e-4)), (f"flip_{d}", "value", V(1e-6))]
    SPEC += [(f"{k}_{d}", "value", V(1e-3)) for k in ("strict", "few", "many", "known", "same_size", "square_1", "square_2", "exp_1", "exp_2")]
    SPEC += [(f"rival_{d}", "value", V(5e-3)), (f"rival_pairs_{d}", "value", V(5e-3))]
    SPEC += [(f"power_{k}_{d}_{s}", "value", V(0.02)) for k in ("convex", "envelope", "rival") for s in (1, 2)]
SPEC += [(f"power_design_{d}_{e}", "value", V(1e-3)) for d in M.SIZES for e in (1, 2)]
SPEC += [(f"power_fit_{d}_{e}", "value", dict(rtol=0.0, atol=max(3 * B[f"se_fit_{d}_{e}"], 0.005))) for d in M.SIZES for e in (1, 2)]
SPEC += [(f"power_known_{d}", "value", dict(rtol=0.0, atol=max(3 * B[f"se_known_{d}"], 0.005))) for d in M.SIZES]
SPEC += [(f"power_same_{d}", "bound", dict(min=0.99, basis=CH, note="same pores and coke size known, error 0.02: resolved")) for d in M.SIZES]
SPEC += [("fit_se", "bound", dict(max=0.022, basis=CH, note="standard error of the simulated percentages, about 2 points")),
         ("mixed_start", "value", V(1e-4)),
         *[(k, "value", V(5e-3)) for k in ("fig2b_vertical", "fig2b_later", "fig3b_vertical", "fig2b_DB_miss")]]
SPEC += [("hull_route", "bound", dict(max=1e-4, basis=CH, note="half gap, two routes")),
         ("rival_route", "bound", dict(max=5e-4, basis=CH, note="best dead-end set, two optimisers")),
         ("rival_margin", "bound", dict(min=0.0, basis="theory", note="no dead-end set is closer than the half gap")),
         ("square_uniform", "value", V(1e-3)),
         ("drawn_max", "bound", dict(max=0.006, basis=CH, note="coverage, DIGITISED curves of Figs. 5 and 6 (1979)")),
         ("drawn_points", "exact", dict(structural=True, note="rows of the digitised file")),
         ("dumez", "value", V(1e-3)), ("dumez_other", "value", V(1e-3)),
         *[(k, "value", V(5e-3)) for k in ("fig2a", "fig2b", "fig3a", "fig3b")],
         ("figures_passed", "exact", dict(margin=B["figures_margin"], min_margin=5e-4, note="of 4 DIGITISED panels of 1982 within 0.006; a miss is recorded")),
         ("fig2b_first4", "bound", dict(max=0.006, basis=CH, note="Fig. 2b without its last curve")),
         ("fig2b_grid", "bound", dict(max=2e-3, basis=CH, note="change of the last curve of Fig. 2b on a grid and time step refined by two")),
         ("fig2b_outside", "exact", dict(note="points of Fig. 2b beyond 0.006")),
         ("fig2b_points", "exact", dict(structural=True, note="points of Fig. 2b")),
         ("thiele", "value", V(1e-6)), ("effectiveness", "value", V(1e-4)),
         *[(f"route_{q}", "bound", dict(max=1e-3, basis=CH, note="activity curve, pymrm against SciPy, exact chain")) for q in M.LAWS],
         ("sign_B", "bound", dict(max=0.0, basis=CH, note="start second derivative at the printed constants, exact chain")),
         ("sign_even", "bound", dict(min=0.0, basis=CH, note="the same, even coking")),
         ("sign_A", "bound", dict(min=0.0, basis=CH, note="the same, coke from A")),
         *[(k, "value", V(1e-3)) for k in ("start_B", "start_even", "start_A", "start_averaged_B", "averaging_A", "first_slice_ratio")],
         ("averaging_even", "bound", dict(max=1e-6, basis="tolerance", note="averaging changes nothing when coking does not depend on the blockage")),
         ("averaging_B", "bound", dict(min=0.03, basis=CH, note="averaged equations against the exact chain, coke from B")),
         ("averaging_B_value", "value", V(1e-3)),
         *[(k, "value", V(1e-4)) for k in ("straight_B", "straight_even", "straight_A", "straight_averaged_B", "straight_averaged_random", "straight_B_slow", "straight_B_fast",
                                            "equal_50", "equal_75", "equal_100")],
         *[(k, "value", V(5e-3)) for k in ("gap_B_printed", "gap_B_30", "gap_even_30", "gap_A_30")],
         ("straight_scipy_gap", "bound", dict(max=1e-3, basis=CH, note="straight start for coke from B, pymrm against SciPy")),
         ("safe_start", "bound", dict(min=0.0, basis=CH, note="smallest start second derivative, dead-end pores of 2 to 200 sites at a Thiele modulus of 0.9")),
         ("safe_cases", "exact", dict(structural=True, note="number of cases behind safe_start")),
         ("random_B", "bound", dict(min=0.03, basis=CH, note="averaged equations against the random simulation, coke from B")),
         ("random_B_value", "value", V(0.15)),
         ("random_B_errors", "bound", dict(min=10.0, basis=CH, note="the same in standard errors")),
         ("random_A", "bound", dict(max=0.01, basis=CH, note="the same difference for coke from A")),
         *[(k, "bound", dict(min=1.8, max=2.2, basis="theory", note=n)) for k, n in (
             ("order_low", "smallest order against SciPy"), ("order_high", "largest order against SciPy"), ("own_low", "smallest order from successive grids"),
             ("own_high", "largest order from successive grids"), ("companion_low", "round-off companion, smallest order"), ("companion_high", "round-off companion, largest order"))],
         ("limit_gap", "bound", dict(max=1e-5, basis=CH, note="extrapolated start second derivative against SciPy, relative"))]


def derive(R):
    """Claim values from a result dictionary (two claims share a source with a verdict)."""
    return {**R, **{f"{k}_value": R[k] for k in ("averaging_B", "random_B") if k in R}}


D0 = derive(B)
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, int(D0[name]) if kind == "exact" else float(D0[name]), **opt)
claims.says("0.013", "rival_50")
claims.says("0.029", "rival_100")
for lit, name in (("0.07", "same_size_50"), ("0.10", "same_size_100"), ("2", "equal_50"), ("2", "equal_100"), ("1.45", "thiele"),
                  ("below 0.001", "gap_B_printed"), ("0.10", "exp_2_75"), ("0.12", "exp_2_50"), ("0.04", "exp_1_100"),
                  ("0.09", "exp_1_50")):
    claims.says(lit, name)

# %%
PORE = lambda **k: replace(C0, pore=replace(P82, **k))   # noqa: E731
ROWS = [  # (label, configuration, studies rerun)
    ("last term of Eqs. 32 and 34 left out", replace(C0, drop_last=True), ("simulation",)),
    ("50000 simulated pores instead of 200000", replace(C0, simulated=50000), ("simulation",)),
    ("random sets: coke mass per site as (pore size)^3", replace(C0, mass_power=3.0), ("rules",)),
    ("random sets: dead-end pores where two open ends belong", replace(C0, mix=1.0), ("rules",)),
    ("counterexample with equal coke mass", replace(C0, counter_power=0.0), ("rules",)),
    ("counterexample with equal covering rate", replace(C0, counter_rate=1.0), ("rules",)),
    ("no coke on inert places", replace(C0, inert=0.0), ("rules",)),
    ("half the delay", replace(C0, delay=0.005), ("rules",)),
    ("mixed set without its dead-end pores", replace(C0, mix_counter=0.0), ("rules",)),
    ("sensitivity: one point at each of the three places", replace(C0, design_counts=(1, 1, 1)), ("sets",)),
    ("sensitivity: half the measuring error, 1000 and 500 experiments", replace(C0, fit_sd=0.5, fit_null=1000, fit_runs=500), ("fit",)),
    ("fit test given pairs with two open ends", replace(C0, fit_ends=2, fit_null=1000, fit_runs=500), ("fit", "fit_known")),
    ("sensitivity: known pores, error as large as the difference", replace(C0, known_sd=1.0), ("fit_known",)),
    ("sensitivity: last curve of Fig. 2b at the printed time", replace(C0, later=8.42), ("figure_misses",)),
    ("sensitivity: D_B of 0.9 and 1.1 times D_A against Fig. 2b", replace(C0, db_factors=(0.9, 1.1)), ("figure_misses",)),
    ("printed set with one open end", replace(C0, ends=1), ("sets", "rivals")),
    ("a quarter of the sites per pore", replace(C0, factor=0.25), ("sets",)),
    ("coke blocks D < Dc", replace(C0, strict=True), ("sets",)),
    ("half and four times the sites, instead of 1/4 and 8", replace(C0, few=0.5, many=4.0), ("sets",)),
    ("pores of one size from 5 sites instead of 10", replace(C0, uniform_sizes=(5, 51)), ("sets",)),
    ("second route of the half gap with 40 points", replace(C0, hull_points=40), ("sets",)),
    ("first optimiser with the coke scale fixed at 1.5 (50 angstrom)", replace(C0, rival_scale=1.5, rival_sizes=(50,)), ("rivals",)),
    ("rival given two open ends (50 angstrom)", replace(C0, rival_ends=2, rival_sizes=(50,)), ("rivals",)),
    ("diffusivities four times larger", PORE(DA=0.16, DB=0.16), ("figures",)),
    ("coke from A and from B exchanged", replace(C0, swap=True), ("figures",)),
    ("averaged equations on 12 cells instead of 48", replace(C0, figure_cells=12), ("figures", "figure_grid")),
    ("averaged covering rate where the exact chain belongs", replace(C0, averaged=True), ("chain", "thiele")),
    ("blockage half a cell too deep, pymrm route only", replace(C0, shift=True), ("chain", "thiele", "orders")),
    ("covering rate independent of the blockage", replace(C0, frozen=True), ("chain", "averaging")),
    ("coke from B where even coking belongs", replace(C0, even_law="B"), ("chain",)),
    ("equilibrium constant 4 instead of 2", PORE(K=4.0), ("chain", "thiele")),
    ("constants at a Thiele modulus of 1.2", replace(C0, phi=1.2), ("chain",)),
    ("constants at a Thiele modulus of 2.5", replace(C0, phi=2.5), ("chain",)),
    ("first-order pores at a Thiele modulus of 1.5 instead of 0.9", replace(C0, phi_safe=1.5), ("safe",)),
    ("6 time steps in the random simulation and the averaged equations", replace(C0, steps=6), ("averaging",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name, kind, opt in SPEC:
        if name in Db and not opt.get("structural"):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<66} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<66} {len(hit):6d}  " + "; ".join(f"{m_}: " + (f"{x_:.3g}" if abs(x_) > 1e-6 else "below 1e-6") for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_struct = {n_ for n_, _, o_ in SPEC if o_.get("structural")}
_open = sorted(set(claims.metrics) - _caught - _struct)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; {len(_struct)} are structural counts; "
      f"open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That a convex curve shows dead-end pores or blockage. That a concave start shows two open ends. Which of
# the two the chromia-alumina catalyst has. Anything about measured activities. That the paper's averaging is an error: it is an approximation when
# coking depends on the blockage position, and the sizes given here are for one pore with 12 sites. Why the last curve of Fig. 2b differs. That the
# 1000 sites are a property of the catalyst. The pore networks and the reactor of the 1979 paper are left out.

# %% [markdown]
# ## What pymrm adds
#
# Nothing for the 1979 model, which is algebra. For the pore of 1982 pymrm solves the reversible Langmuir kinetics for all blockage
# positions at once, which has no closed form; a shooting method does the same and is the second route here. The proofs, the half gap, the search for dead-end imitations,
# the noise bounds and tests and the exact chain are the page's own additions in NumPy and SciPy. The equations, the pore table and the constants are the papers'.

# %% [markdown]
# ## Reuse
#
# - **Another set of pores:** `PoreSet(sizes, weights, free)` takes the sites per pore, the share of all sites in each blockable class and the share in pores too wide to
#   block. `.half_gap()` gives the bend with two open ends for a curve with one bend (`hull_half_gap` for any curve). The lower of
#   `RivalSearch(*set_axis_curve(s, 2)).linear_steps()[0]` and `.pairs()[0]` is the distance of a good dead-end imitation; neither is
#   always the lower one, and a better imitation may exist.
# - **Before planning an experiment**, take the coke contents `x` and the calculated activities `y` of your points: `best_power(y - nearest_convex(x, y), sd)` is an upper bound on the chance to see the bend
#   with an error `sd`. `fit_power(y, pair_library(x), sd, np.random.default_rng(1))`, with `x` as coverage, simulates another question: whether dead-end pores of free
#   sizes are rejected. The library holds pairs of sizes from 1 to 13 sites, at most 4 apart, with a coke scale from 0.5 to 3.5. Check first that `np.abs(pair_library(x) - y).max(1).min()` is about
#   the distance that `RivalSearch` finds; if it is larger, the test also rejects real dead-end pores, such as the printed set with one open end. That chance can be higher than this bound, because not every convex curve belongs to dead-end pores. Put points inside the bend: with long pores beside many sites that cannot be blocked it is so close to the fresh state that evenly spaced points miss it.
# - **Before reading open ends from a curve, check diffusion.** For a first-order reaction, dead-end pores with 2 to 200 equally spaced sites start
#   convex at a Thiele modulus of 0.9 for all three coking laws; at 1.5 some do not. For other kinetics compute it: `Pore82(...)` with `slice_table` and `Chain(...).start()`.
# - **For coke whose rate depends on the concentration in the pore, use `Chain`** (run here with 12 sites, tried with 40 and 60) rather than an averaged covering rate.
# - **Related pages:** `B1.1` (diffusion and reaction in a pellet), `B2.1` (coke against time), `B2.2` (coke profiles), `B2.3` (deactivation classes) and `B2.6` (poison front). On
#   this page the loss of activity follows from the pores.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

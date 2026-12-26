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
# title: "Wakao and Smith (1962): the random-pore diffusivity on its own pellets and on a random grain network"
# description: "A three-path formula, with one constant read by the authors from their fluxes, predicts 22 measured fluxes through five alumina pellets to about 10 % rms; solving the composition in a random network with one value per grain shows what it assumes."
# categories: [sec:B, struct:S3, struct:S6, tier:T1, data:tier2, phase:gas-solid]
# date: 2026-12-22
# ---
#
# # Wakao and Smith (1962): the random-pore diffusivity on its own pellets and on a random grain network
#
# **Catalog ID:** `B1.9` · **Structures:** `S3`, `S6` · **Tier:** T1
#
# A pellet pressed from porous powder has two pore systems: macropores between the powder particles and
# micropores inside them. Wakao and Smith predict its effective diffusivity from the porosities and mean pore
# radii with three parallel paths: through macropores, through micropores, and through both in series. This page
# recomputes their test on 22 measured helium-nitrogen fluxes, asks which choices of the formula those data
# need, and then solves the composition in a three-dimensional random network of macropore and powder grains, with one
# value per grain, to show what the formula assumes.
#
# **The Wakao-Smith (1962) random-pore formula reproduces their 22 measured helium-nitrogen fluxes through alumina
# pellets to about 10 % rms, with one small-pore diffusivity read from some of those fluxes.** It adds three paths:
# large pores, porous powder, and both in series. The data support squaring the large-pore fraction, given the same
# rule inside the powder, but do not prove the series path: a better conducting powder with one fitted constant does
# about as well. It is not the diffusivity of a random grain network, which with one gas composition per grain passes
# only 36 to 89 % of the formula's flux. A finer grid, tried for one run, passes more.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B1.9-wakao-smith-random-pore"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_convflux_upwind_int, newton, checks.find_roots and
# checks.observed_orders. numpy and scipy: the formula, its scores, the finite elements.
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
TIMES = {}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def up(x, d):
    """``x`` rounded up to ``d`` decimals: a printed upper bound stays true."""
    return np.ceil(x * 10.0 ** d) / 10.0 ** d


def down(x, d):
    """``x`` rounded down to ``d`` decimals: a printed lower bound stays true."""
    return np.floor(x * 10.0 ** d) / 10.0 ** d


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# The diffusivity of a catalyst pellet sets its effectiveness factor (`B1.1`), and the dusty-gas and Bosanquet
# descriptions of pore diffusion (`A4.3`, `A4.4`) need a factor that turns a pore diffusivity into a pellet
# diffusivity. Those pages take porosity over tortuosity as given. Wakao and Smith predict the factor from pore
# data, for a pellet with two pore sizes, and test it on pellets pressed from one alumina powder to five densities.
#
# The authors conclude: "The theory predicts rates in good agreement with the data over the pressure range
# investigated, 1-12 atm" (p. 825). They also state the assumption behind the sum of three paths: "the three contributions are
# independent of each other" (p. 827). The page checks the first statement on the printed numbers and works out
# what one composition change for all three paths (Eq. 4) implies.

# %% [markdown]
# ## The published model
#
# **One capillary (Eqs. 2 and 3, p. 826).** At constant pressure, with $\alpha = 1 + N_B/N_A$ and the Knudsen
# diffusivity $D_k = 2\bar v_A a/3$ of a pore of radius $a$,
#
# $$N_A = -\frac{P}{RT}\,\frac{1}{(1-\alpha y_A)/D_{AB} + 1/D_k}\,\frac{dy_A}{dx}.$$
#
# **The cut plane (p. 826).** Cut the pellet and rejoin the two faces at random. With macropore volume fraction
# $\varepsilon_a$, macropore meets macropore on a fraction $\varepsilon_a^2$ of the plane, powder meets powder on
# $(1-\varepsilon_a)^2$, and the two meet each other on $2\varepsilon_a(1-\varepsilon_a)$. The last contact is
# two halves in series, which gives the harmonic mean (Eq. 4):
#
# $$N_A\frac{RT}{P} = -\left[\varepsilon_a^2 D_a + (1-\varepsilon_a)^2 D_i
#   + 2\varepsilon_a(1-\varepsilon_a)\frac{2}{1/D_a + 1/D_i}\right]\frac{\Delta y_A}{\Delta x},$$
#
# $$D_a = \frac{1}{(1-\alpha y_A)/D_{AB} + 1/\bar D_{ka}}, \qquad
#   D_i = \frac{\varepsilon_i^2/(1-\varepsilon_a)^2}{(1-\alpha y_A)/D_{AB} + 1/\bar D_{ki}} \quad\text{(Eqs. 5, 6)}.$$
#
# The bracket is called $F(\varepsilon_a, D_a, D_i)$ below. The micropores get the same square rule inside the
# powder, $\varepsilon_i^2/(1-\varepsilon_a)^2$.
#
# **The pellet (Eqs. 7 and 9, p. 827).** $N_A$ is constant through the pellet, so Eq. 4 integrates to three
# logarithms, Eq. 7. Eq. 9 replaces two of them by arithmetic means and is the form behind the printed table.
# The compared group is $RTLN_A/[(y_{A1}-y_{A2})D^\circ_{AB}]$ in atm, with $D^\circ_{AB} = P D_{AB}$.
#
# **Effective diffusivity (Eqs. 17 to 20, p. 832).** $N_A RT/P = -D_e/(1-\alpha y_A)\,dy_A/dx$. With
# macropores alone and no Knudsen resistance, $D_e/D_{AB} = \varepsilon_a^2$.
#
# **Beyond the paper: the page's own constructions, and standard variational bounds applied to them.**
#
# - *Plane family.* Let the composition be uniform on every $n$-th plane of half grains, with no exchange between
#   the columns in between. Then $F_n = \sum_k \binom nk \varepsilon_a^k(1-\varepsilon_a)^{n-k}\,
#   n/[k/D_a + (n-k)/D_i]$. $F_1$ is the arithmetic mean of the two diffusivities, $F_2 = F$ is the formula (an
#   identity), and $F_\infty$ is the two materials in series. So the formula is the case where the composition is uniform
#   on every plane of grain centres.
# - *Grain network.* A cubic lattice of $N^3$ grains, each macropore ($D_a$, probability $\varepsilon_a$) or powder
#   ($D_i$), joined to its six neighbours by the paper's joint $2/(1/D_1+1/D_2)$. The composition is solved, not
#   assumed uniform on the planes.
# - *A bound (standard variational argument).* In this network the solved conductivity is at most the mean of the joint conductances
#   along the flux, whose expected value tends to $F$: a trial field that is uniform on every plane has at least the
#   dissipation of the solution. It needs a linear problem, positive conductances and these end planes, and it
#   says nothing about cubes with a resolved interior.
# - *Resolved cubes.* The same grains as cubes with several cells per edge. Finite volumes with harmonic faces
#   give a lower bound and trilinear finite elements an upper bound of the conductivity of that sample.
#
# | symbol | meaning | code |
# |---|---|---|
# | $\varepsilon_a, \varepsilon_i$ | macropore and micropore volume fractions | `ea`, `ei` |
# | $\bar D_{ka}, \bar D_{ki}$ | Knudsen diffusivities, cm²/s | `Dka`, `Dki` |
# | $D_a, D_i$ | Eqs. 5 and 6, cm²/s | `Runs.diffusivities` |
# | $F$ | bracket of Eq. 4 | `joint` |
# | $F_n$ | plane family | `planes(n)` |
# | three terms of Eq. 7 or 9 | contributions, atm | `terms` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** $D^\circ_{AB}$ = 0.697 atm cm²/s for nitrogen-helium at 24 °C (p. 830); $\bar D_{ki}$ = 0.0072
# cm²/s (Eq. 16, p. 830); end area 5.07 cm² (Table 2, p. 829); porosities, radii and thicknesses in Table 1 (p. 828).
#
# **What the authors fitted.** $\bar D_{ki}$ was read from their own fluxes: straight lines on a logarithmic flux axis through pellets C, D
# and E at 1, 2 and 3 atm (Fig. 3a), extrapolated to $\varepsilon_a = 0$ (Eqs. 14 to 16, p. 830). So the test is not free of measured flux data. The micropore radius from
# nitrogen adsorption gives almost the same diffusivity, and the page scores that reading as well. For
# the macropores no constant was fitted to a flux.
#
# **From constants, not printed.** Gas constant 82.0574 cm³ atm/(mol K), 297.15 K, 28.0134 g/mol for nitrogen.
#
# **Left open by the paper, scored as readings.** Whether $\alpha$ is the measured ratio of each run or $1-2.64$; whether
# $\bar D_{ki}$ is Eq. 16 or Eq. 3 with the adsorption radius; and which porosities stand behind the calculated
# columns of pellet D (see the data section).
#
# **CHOSEN by the page.** Equal weights and $\ln(\text{calculated}/\text{observed})$ as the measure; a cubic
# lattice with the grain edge as the only length; 33 grains per side for the network (21 for the other readings and for the cause study of run D1, 17 for the check against the table) and 13 for the resolved cubes; fixed
# compositions on the first and last plane of grain centres and no flux through the sides; each sample holds the
# macroporosity exactly (to one grain); one ratio $D_i/D_a$ per run, at its mean composition; and every threshold used in a
# verdict. The thresholds were set after a separate planning calculation had given
# values for the same quantities, so passing them guards the computation and predicts nothing.
#
# **Assumptions of the paper.** Area fractions equal volume fractions (p. 825), circular capillaries, constant
# pressure, one mean radius per pore class.

# %%
C0 = M.C0
print(f"mean speed of nitrogen {M.mean_speed():.1f} cm/s; Eq. 16 is a pore radius of {C0.Dki / M.knudsen(1):.2f} Angstrom by Eq. 3")
print("Knudsen diffusivity by Eq. 3 (cm2/s): " + ", ".join(f"{a} A: {M.knudsen(a):.5f}" for a in (23, 24, 25)))

# %% [markdown]
# ## The data
#
# Both tables of the paper are printed numbers, so nothing is digitised. Table 2 holds measurements (pressure, end
# compositions, both rates) and the authors' own calculation from Eq. 9 (total and three contributions). The
# porosities of Table 1 were not measured on the diffusion pellets: they come by interpolation, and for
# pellet E by extrapolation, from six other pellets of the same powder (p. 828). The paper prints no error estimate for the rates.
#
# The paper also compares the formula with silver pellets (Fig. 6, p. 832), where the least dense one agrees reasonably
# with Eq. 20 and the denser ones deviate, as the paper expects, and with a low-area alumina in isobutane-helium at 200 to 700 mm Hg (Fig. 7, p. 833), where it reports
# agreement with Eq. 9. In the second case the micropore radius, 84 Angstrom, comes from the pore distribution and not
# from a flux. The page does not repeat these tests: for the silver the Knudsen diffusivities are not available, so that only Eq. 20 can be tested, on points of a figure, and for the low-area alumina the
# diffusivity $D^\circ_{AB}$ and the temperature are not printed and the end compositions are assumed.

# %%
T = {"t1": load_data("wakao-smith-1962-table1.csv", page=PAGE), "t2": load_data("wakao-smith-1962-table2.csv", page=PAGE),
     "t2s": load_data("wakao-smith-1962-table2.csv", page=PAGE, dtype=str), "cv": load_data("check_values.csv", page=PAGE)}
for f in ("wakao-smith-1962-table1.csv", "wakao-smith-1962-table2.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print(T["t1"].to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# The formula, its scores and the crossing pressures are arithmetic; they use NumPy and SciPy and no pymrm
# operator. pymrm enters in two places.
#
# - **Grain network and lower bound.** `construct_grad` and `construct_div` on a $(n_x, n_y, n_z)$ field, one pair
#   per axis, assembled once per grid. With one cell per grain, the harmonic face mean of a finite-volume scheme
#   *is* the joint of Eq. 4. All six sides have $\partial u/\partial n = 0$; the first and last plane of cells are held at
#   $u = 1$ and $u = 0$ by eliminating them, because a Dirichlet value on the outer face would add half a joint. The
#   linear system is solved by conjugate gradients with diagonal scaling to a relative residual of $10^{-9}$ for
#   the network and $10^{-6}$ for the resolved cubes.
# - **Pellet profile.** $\frac{d}{dx}\left[F(y_A)\frac{dy_A}{dx}\right] = 0$ with fixed end compositions, solved by
#   `newton` with the exact Jacobian; $F$ is taken at the face composition, the mean of the two cells (from
#   `construct_convflux_upwind_int` in both directions).
#
# `checks.find_roots` finds the crossings, and the page raises unless there is exactly one, and `checks.observed_orders` gives
# the self-convergence order. The upper bound of the resolved cubes is a trilinear finite-element matrix built with SciPy.
#
# Every row of the check table must agree within its tolerance before the first result.

# %%
B = {}
for name in ("data", "score", "power", "series", "routes", "ten percent", "macro series", "reuse", "bulk", "pellet", "span", "netcheck", "lateral", "network", "cubes", "cube runs", "cube fine"):
    _s = time.time()
    B.update(M.run(C0, (name,), T))
    TIMES[name] = time.time() - _s
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(C0, T, B), page=PAGE)
_same = [n for n in CHECK if n in ("vbar_N2_cm_s", "Dk_23A_cm2_s", "a_i_from_Eq16_A", "Dki_Eq16_cm2_s", "ratio_NB_NA_mean", "D1_Da_mean_y",
                                   "D1_Di_mean_y", "D1_Di_over_Da") or n.endswith("_observed") or "bulk_limit" in n or "bond_mean" in n]
print(f"{len(CHECK)} of {len(T['cv'])} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(T['cv'].name, T['cv'].rtol)):.2f})")
print(f"{len(_same)} rows use the same arithmetic as the page and guard the transcription:\n  " + ", ".join(_same))
print(f"{len(CHECK) - len(_same)} rows come from another numerical route: joints enumerated one by one with adaptive quadrature, "
      "another minimiser and root finder, a collocation solver for the profile, an incidence matrix with a direct solver for the network")
_top = int(np.argmax(B["cubes_up_over"]))
print(f"run D1, sample {_top}, upper bound over measured flux on {C0.m_fine[0]} and {C0.m_fine[-1]} elements per grain edge: "
      f"{B['cube_coarse_base']:.3f} and {B['cube_fine_base']:.3f}; D_ki times {C0.fine_dki}: {B['cube_coarse_dki']:.3f} and {B['cube_fine_dki']:.3f}")
B["c15_n"] = len(B["cubes_up_over"])
R0 = M.make_runs(T["t1"], T["t2"], C0)

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**The Wakao-Smith (1962) random-pore formula reproduces their <<k:d>> measured helium-nitrogen fluxes through alumina pellets to about "
    "<<r:.0f>> % rms, with one small-pore diffusivity read from some of those fluxes.** It adds three paths: large pores, porous powder, and both in series. "
    "The data support squaring the large-pore fraction, given the same rule inside the powder, but do not prove the series path: "
    "a better conducting powder with one fitted constant does about as well. It is not the diffusivity of a random grain "
    "network, which with one gas composition per grain passes only <<lo:.0f>> to <<hi:.0f>> % of the formula's flux. A finer grid, tried for one run, passes more.\n\n"
    "The measured fluxes span a factor <<span:.0f>>, and calculated over observed lies between <<a:.2f>> and <<b:.2f>>. The micropore diffusivity was read by "
    "the authors from the fluxes of pellets C, D and E (Fig. 3a, p. 830), and the adsorption radius gives nearly the same score; no other constant was "
    "fitted to a flux.",
    k=len(T["t2"]), span=B["span"], r=100 * B["rms_ws"], a=B["ws_min"], b=B["ws_max"], lo=100 * B["net_ratio_min"], hi=100 * B["net_ratio_max"])

# %% [markdown]
# The rms is that of $\ln(\text{calculated}/\text{observed})$ with equal weights.

# %% [markdown]
# ### R1. The measured fluxes

# %%
say("The observed group, recomputed from the raw rates, agrees with the printed column to <<w:.2f>> % at worst (22 runs). The mean flux ratio "
    "$-N_B/N_A$ is <<m:.3f>> with a standard error of <<s:.3f>>. The square root of the molecular-weight ratio is <<q:.4f>> (printed: 2.64); "
    "<<k:d>> of the 22 runs lie below it, and the mean plus two standard errors, <<u:.3f>>, does too. The paper calls the ratios \"close to this value\" (p. 828); "
    "the mean is <<g:.1f>> % below the square root.",
    w=100 * B["c1_obs_worst"], m=B["c18_ratio_mean"], s=B["ratio_se"], q=np.sqrt(M.M_N2 / M.M_HE), k=B["ratio_below"], u=B["c18_upper"],
    g=100 * (1 - B["c18_ratio_mean"] / np.sqrt(M.M_N2 / M.M_HE)))

# %% [markdown]
# ### R2. The printed predictions

# %%
_a = M.study_data(replace(C0, alpha=1 - 2.64), T)
say("**Which $\\alpha$.** With the measured flux ratio of each run, Eq. 9 gives the printed macropore column of pellets A, B, C and E to <<a:.2f>> % rms; "
    "with 2.64 for every run, to <<b:.2f>> %. The page uses the measured ratios.\n\n"
    "**Eq. 9 against Eq. 7.** The simplified form differs from the integrated one by at most <<g:.2f>> % over the 22 runs.\n\n"
    "**Entries of Table 2 that do not fit.** The three contributions miss the printed total by more than the rounding of the four entries in "
    "runs <<rows>>. For C1 (total 0.0584, micropore 0.00132) Eq. 9 gives <<mi:.5f>> for the micropore part and <<to:.4f>> in total. The ratio of run B2 is printed as 2.54 and "
    "its rates give <<b2:.3f>>. The calculated columns of pellet D do not follow from Table 1, as the next table shows. None of this touches the measured "
    "rates, which are what the page scores.",
    a=100 * B["c2_macro_rms"], b=100 * _a["c2_macro_rms"], g=up(100 * B["eq9_gap"], 2), rows=B["c4_rows"].replace(" ", " and "),
    mi=B["c1_eq9"][1], to=sum(B["c1_eq9"]), b2=B["b2_ratio"])
say("| pellet D: $\\varepsilon_a$, $\\varepsilon_i$ | macro | micro | series | total |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {k[0]:.2f}, {k[1]:.2f}{' (Table 1)' if k == (0.18, 0.39) else ''} | " + " | ".join(f"{x:.3f}" for x in v) + " |" for k, v in B["pellet_D"].items())
    + "\n\nEntries: Eq. 9 over the printed column, geometric mean of the six runs of pellet D. At $\\varepsilon_a$ = 0.185, the upper rounding limit "
    "of the printed 0.18, the macropore column stays low: the largest of the six ratios is <<m:.3f>>. None of the four pairs matches all three contributions. "
    "The page keeps Table 1 and scores the pair 0.19, 0.40 as a reading.", m=B["c3_macro_max"])

# %% [markdown]
# ### R3. The score on the 22 fluxes

# %%
_col = {"A": "C0", "B": "C1", "C": "C2", "D": "C3", "E": "C4"}
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
for p in "ABCDE":
    k = R0.pellet == p
    ax[0].loglog(R0.observed[k], (sum(M.terms(R0)))[k], "o", color=_col[p], label=f"pellet {p}")
    ax[1].semilogx(R0.observed[k], np.exp(B["ln"]["ws"][k]), "o", color=_col[p])
    ax[1].semilogx(R0.observed[k], np.exp(B["ln"]["noseries"][k]), "x", color=_col[p])
_x = np.array([5e-3, 0.35])
ax[0].loglog(_x, _x, "k-", lw=0.8)
ax[1].axhline(1, color="k", lw=0.8)
ax[0].set(xlabel="observed group, atm", ylabel="Eq. 7, atm", title="22 fluxes, no constant fitted by the page")
ax[1].set(xlabel="observed group, atm", ylabel="calculated / observed", title="Eq. 7 (dots) and without the series path (crosses)")
ax[0].legend()
fig.tight_layout()
plt.show()

# %%
_names = {"ws": "the formula", "noseries": "without the series path", "planes1": "arithmetic mean ($F_1$)",
          "planes3": "uniform on every third plane ($F_3$)", "macro": "macropore path alone", "emt": "effective-medium rule (Bruggeman)"}
say("| rms $\\ln$(calculated/observed) | base | $\\alpha = 1-2.64$ | pellet D as (0.19, 0.40) | $\\bar D_{ki}$ from adsorption | all readings and rounding |\n"
    "|---|---|---|---|---|---|\n"
    + "\n".join(f"| {_names[m]} | " + " | ".join(f"{B['table'][k, m]:.3f}" for k in M.READINGS)
                + (f" | {B[f'range_{m}'][0]:.3f} to {B[f'range_{m}'][1]:.3f} |" if f"range_{m}" in B else " | not computed |") for m in _names)
    + "\n\nThe last column adds, to the four readings, half a unit of the last printed place up or down in $\\varepsilon_a$, $\\varepsilon_i$, $\\bar a_a$ and "
    "$L$ of each pellet and in $\\bar D_{ki}$ and $D^\\circ_{AB}$ (every combination of minus, zero and plus, for the base reading). It does not contain the error of the measured rates, "
    "which the paper does not print.")
say("| mean calculated/observed | A | B | C | D | E |\n|---|---|---|---|---|---|\n"
    + "\n".join(f"| {_names[m]} | " + " | ".join(f"{B[f'mean_{m}_{p}']:.3f}" for p in "ABCDE") + " |" for m in ("ws", "noseries")))

# %%
say("**The power of the macroporosity.** With $\\varepsilon_a^m$ in the macropore term and the rest unchanged, the best $m$ is <<m:.3f>>. Over the four readings, "
    "the 32 rounding corners of the five macroporosities and the five fits with one pellet left out (<<n:d>> fits), it stays between <<a:.2f>> and <<b:.2f>>. "
    "With the micropore diffusivity fitted too it is <<m1:.2f>> without and <<m2:.2f>> with the series path. The square rule inside the powder was kept in all of these; "
    "the best power stays near the 2 of the paper (<<nm:.2f>> without the series path, see below).\n\n"
    "**The series path.** Its need rests on the micropore diffusivity and on the square rule inside the powder; the square of the macroporosity makes it look larger. At the authors' value the formula without it scores <<ns:.3f>>. A fitted power of the "
    "macroporosity (<<nm:.2f>>) brings that to <<nf:.3f>>, still above the unfitted formula. Two changes of the powder make the formula without a series path about as good as the formula. "
    "One is a micropore diffusivity <<fk:.2f>> times larger (<<fr:.3f>>). That is a pore radius of <<fa:.0f>> Angstrom, and nitrogen adsorption, which is independent of the fluxes, "
    "gives 23 to 25 (p. 829). The other keeps the radius and takes the power <<q:.2f>> instead of 2 on the powder's porosity $\\varepsilon_i/(1-\\varepsilon_a)$ in Eq. 6 (<<qr:.4f>>, inside the rounding "
    "range of the formula). Adsorption does not test that power.\n\n"
    "**How well its size is known.** Half the series term scores <<h:.3f>>, inside the rounding range of the formula (<<lo:.3f>> to <<hi:.3f>>); twice the term scores "
    "<<dd:.3f>>, outside it. The best multiplier is <<x:.2f>>, or <<xd:.2f>> with the other reading of pellet D. So at this micropore "
    "diffusivity and with both square rules, the data fix the size of the series path to about a factor 2; with the diffusivity fitted as "
    "well, the best multiplier is <<x2:.2f>> at <<f2:.2f>> times the diffusivity (rms <<r2:.3f>>).",
    m=B["best_m"], n=B["c6_n"], a=B["c6_min"], b=B["c6_max"], ns=B["rms_noseries"], nm=B["noseries_fit_m"], nf=B["noseries_fit_rms"],
    fk=B["noseries_Dki_factor"], fr=B["noseries_Dki_rms"], fa=B["noseries_Dki_factor"] * C0.Dki / M.knudsen(1), h=B["half"], lo=B["c5_ws_min"], hi=B["c5_ws_max"], dd=B["double"], x=B["mult"], xd=B["mult_D"],
    q=B["noseries_micropower"], qr=B["noseries_micropower_rms"], m1=B["noseries_Dki_m"], m2=B["series_Dki_m"], x2=B["mult_free"], f2=B["mult_free_Dki"], r2=B["mult_free_rms"])

# %% [markdown]
# ### R4. Which path carries the flux

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
_P = np.linspace(0.8, 13, 200)
for a, (p, k) in zip(ax, (("B", "B2"), ("D", "D4"), ("E", "E2"))):
    c = M.terms(M.one(R0, k), P=_P)
    for v, lab, col in zip((*c, sum(c)), ("macropore", "micropore", "series", "total"), ("C0", "C1", "C2", "k")):
        a.semilogy(_P, v, color=col, label=lab)
    a.semilogy(R0.P[R0.pellet == p], R0.observed[R0.pellet == p], "ko", mfc="none", label="measured")
    a.set(xlabel="pressure, atm", title=f"pellet {p} (compositions of run {k})")
ax[0].set_ylabel("group, atm")
ax[0].set_ylim(1e-3, 0.3)
ax[0].legend()
fig.tight_layout()
plt.show()

# %%
_i = {k: list(R0.run).index(k) for k in ("B1", "B2", "B3")}
say("The curves are Eq. 7; the paper's Fig. 5 draws the same three contributions from Eq. 9.\n\n"
    "**Pellet B.** The paper says of the low-density pellets, illustrated by pellet B: \"The contributions of the micro- and series mechanisms are 10 per cent or less of the total\" (p. 831). "
    "The paper does not say whether it means their sum or each of them. With the compositions of run B2 the sum is 10 % of the total at <<p:.2f>> atm "
    "(<<a:.2f>> to <<b:.2f>> over the rounding of the two porosities), and the series path alone at <<ps:.1f>> atm. In the "
    "paper's own table the two contributions together are <<s1:.0f>>, <<s2:.0f>> and <<s3:.0f>> % of the total at 1.26, 5.05 and 12.0 atm.\n\n"
    "**Pellet E.** \"the contribution of the macropore diffusion is least significant\" (p. 831) holds above <<q:.2f>> atm with the compositions of run E2 "
    "(<<c:.2f>> to <<d:.2f>> over the rounding of the porosities and the macropore radius; <<r1:.2f>> to <<r2:.2f>> with the compositions of the five runs). Below it the series path is the smallest. "
    "The paper's Fig. 5 draws this crossing as well.",
    p=B["c9_P"], ps=B["c9s_P"], a=B["c9_low"], b=B["c9_high"], s1=100 * B["printed_share"][_i["B1"]], s2=100 * B["printed_share"][_i["B2"]], s3=100 * B["printed_share"][_i["B3"]],
    q=B["c10_P"], c=B["c10_low"], d=B["c10_high"], r1=B["c10_runs"][0], r2=B["c10_runs"][1])

# %% [markdown]
# ### R5. The composition in the pellet

# %%
fig, ax = plt.subplots(figsize=(6, 3.8))
for k, c in (("A4", "C0"), ("D1", "C3")):
    q = M.one(R0, k)
    x, y = B[f"profile_{k}"]
    ax.plot(x, y - (q.y1 + (q.y2 - q.y1) * x), color=c, label=f"run {k}, pymrm, {len(x)} cells")
    ax.plot(B[f"departure_x_{k}"], -B[f"departure_{k}"], "o", color=c, mfc="none")
ax.set(xlabel="position, nitrogen side to helium side", ylabel="$y_A$ minus straight line", title="Departure from a linear profile (circles: from the integral of Eq. 4)")
ax.legend()
fig.tight_layout()
plt.show()
say("The diffusivity depends on the composition, so the profile is not straight. The largest departure is <<a:.4f>> in mole fraction for run A4 and "
    "<<d:.4f>> for run D1, from a root of $F(y_A) = \\langle F\\rangle$ in the integral of Eq. 4. The pymrm profiles have the same maxima to within <<g:.0e>>.",
    a=B["departure_A4"], d=B["departure_D1"], g=up(max(abs(B[f"departure_grid_{k}"] - B[f"departure_{k}"]) for k in ("A4", "D1")), 7))

# %% [markdown]
# ### R6. The same grains with the composition solved

# %%
_q = M.one(R0, "D1")
_rat = float(M.ratio_of(_q))
_mask = M.grains(33, float(_q.ea), 0)
_k, _u = M.box((33, 33, 33)).conductivity(np.where(_mask, 1.0, _rat), field=True)
fig, ax = plt.subplots(1, 3, figsize=(13, 4.1))
ax[0].imshow(_mask[:, :, 16].T, origin="lower", cmap="Greys", aspect="equal")
ax[0].contour(_u[:, :, 16].T, levels=np.linspace(0.05, 0.95, 19), cmap="viridis", linewidths=1)
ax[0].set(title="run D1: macropore grains, composition lines", xlabel="grain along the flux", ylabel="grain across")
ax[0].grid(False)
_b = B["net"]["base"]
for p in "ABCDE":
    k = R0.pellet == p
    ax[1].plot(R0.P[k], _b["ratio"][k], "o-", color=_col[p], label=f"pellet {p}")
ax[1].set(xlabel="pressure, atm", ylabel="network / formula", ylim=(0, 1), title="22 runs, mean of 4 samples")
ax[1].legend()
_l = [k for k in B["lateral"] if k > 0]
ax[2].semilogx(_l, [B["lateral"][k] for k in _l], "o-", color="C3")
for v, lab, ls in ((B["lateral_formula"], "formula $F/D_a$", "-"), (B["lateral_mean"], "joint mean of the sample", "--"), (B["lateral_series"], "grains in series", ":")):
    ax[2].axhline(v, color="k", ls=ls, lw=1, label=lab)
ax[2].set(xlabel="factor on the joints across the flux", ylabel="conductivity over $D_a$", title="run D1, 21 grains per side")
ax[2].legend()
fig.tight_layout()
plt.show()

# %%
say("With the composition solved, the network passes <<a:.3f>> (run C1) to <<b:.3f>> (run E5) of the formula. The rms on the 22 fluxes becomes <<r:.3f>>, against "
    "<<w:.3f>> for the formula. Over the five parameter sets (four readings, and all porosities half a unit up) the rms is at least <<rm:.3f>> and the ratio "
    "to the formula at most <<bm:.3f>>.\n\n"
    "**The cause, isolated in run D1.** Only the joints across the flux are changed. Without them the grains form separate columns and the network gives <<z:.4f>> $D_a$, close to the "
    "two materials in series (<<s:.4f>>). With the joints of the network it gives <<o:.4f>>. With the joints across the flux multiplied by $10^4$ it gives <<h:.4f>>, "
    "<<g:.1f>> % below the mean of the joints (<<u:.4f>>). The planes of 21 by 21 grains differ from each other, and planes with their own joint means in series give <<pl:.4f>>, "
    "<<g2:.1f>> % above that network. For wide samples both tend to the formula (<<f:.4f>> here), the limit of perfect mixing across the flux.\n\n"
    "**Paths.** In samples of 33 grains per side, connected macropore grains span the sample in <<so:d>> of 12 cases for pellets A, B and C and in <<sd:d>> of 8 for D and E.\n\n"
    "**One ratio per run.** Using $D_i/D_a$ at the mean composition costs at most <<me:.1f>> %, estimated with the effective-medium rule in place of the network.",
    a=B["net_ratio_min"], b=B["net_ratio_max"], r=B["net_rms"], w=B["rms_ws"], rm=down(B["c13_rms_min"], 3), bm=up(B["c13_ratio_max"], 3), z=B["lateral_zero"],
    s=B["lateral_series"], o=B["lateral"][1.0], h=B["lateral"][C0.lateral_test], g=100 * B["c14_gap"], pl=B["lateral_planes"], g2=100 * B["lateral_planes_gap"], u=B["lateral_mean"], f=B["lateral_formula"], so=B["c17_open"],
    sd=B["c17_dense"], me=up(100 * B["mean_y_error"], 1))
assert R0.run[_b["ratio"].argmin()] == "C1" and R0.run[_b["ratio"].argmax()] == "E5"
say("| run | A1 | B1 | C1 | D1 | E1 | E5 |\n|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {lab} | " + " | ".join(f"{v[list(R0.run).index(k)]:.3f}" for k in ("A1", "B1", "C1", "D1", "E1", "E5")) + " |"
                for lab, v in (("network / formula", _b["ratio"]), ("relative scatter of 4 samples", _b["sd"]), ("network / measured", _b["over_obs"]),
                               ("formula / measured", np.exp(B["ln"]["ws"])))))

# %% [markdown]
# ### R7. Numbers to reuse

# %%
say("Without Knudsen resistance in either pore class, the formula depends on the porosities alone:\n\n"
    "| pellet | A | B | C | D | E |\n|---|---|---|---|---|---|\n"
    "| $D_e/D_{AB}$, all three paths | " + " | ".join(f"{B[f'bulk_{p}']:.3f}" for p in "ABCDE") + " |\n"
    "| $\\varepsilon_a^2$ (Eq. 20, macropores alone) | " + " | ".join(f"{e ** 2:.3f}" for e in T["t1"].eps_a) + " |\n"
    "| implied tortuosity $\\varepsilon_t D_{AB}/D_e$ | " + " | ".join(f"{B[f'tau_{p}']:.2f}" for p in "ABCDE") + " |\n\n"
    "This is a limit of the formula, not a state of the experiments: in the 22 runs the Knudsen resistance is "
    "at least <<k:.0f>> % of the resistance in the micropores.", k=down(100 * B["knudsen_share_min"], 0))

# %% [markdown]
# ### R8. Resolved random cubes in run D1
#
# The network has one unknown per grain. Inside a real grain the composition varies as well, so the network alone does
# not say what random cubes would do: with several cells per edge even the lower bound lies above the network. The two
# bounds enclose the answer for each sample. *Random cubes* means here: a cubic lattice, one length scale (the grain
# edge), and one constant diffusivity in each grain. The six samples are for run D1, the run where the formula is
# furthest below the measured flux. For the other five runs of pellet D the upper bound is computed in one sample,
# the one with the highest bound in D1, with 4 elements per grain edge as in D1. The 5-cell lower bound is computed
# for the first two samples.

# %%
_o, _m = B["cubes_up_over"], B["cubes_measured"]
fig, ax = plt.subplots(figsize=(7, 3.9))
_n = np.arange(B["c15_n"])
for m in C0.m_fv:
    ax.plot(_n[:len(B["cubes_low"][m])], B["cubes_low"][m] / _m, "^", color="C0", alpha=0.3 + 0.14 * m, label=f"lower, {m} cell{'s' if m > 1 else ''} per edge")
for m in C0.m_fem:
    ax.plot(_n, B["cubes_up"][m] / _m, "v", color="C1", alpha=0.2 + 0.2 * m, label=f"upper, {m} elements per edge")
ax.axhline(1, color="k", label="measured flux")
ax.axhline(B["ws_min"], color="k", ls="--", label="formula")
ax.set(xlabel="sample", ylabel="over the measured flux", ylim=(0, 1.1), title="run D1: bounds for resolved random cubes")
ax.legend(ncol=2, fontsize=8)
fig.tight_layout()
plt.show()
print("sample   lower bounds (1, 3, 5 cells) / measured   upper bounds (2, 4 elements) / measured")
for s in _n:
    print(f"  {s}      " + "  ".join(f"{B['cubes_low'][m][s] / _m:.3f}" if s < len(B['cubes_low'][m]) else "  -  " for m in C0.m_fv) + "                     "
          + "  ".join(f"{B['cubes_up'][m][s] / _m:.3f}" for m in C0.m_fem))
for k, v in B["cubes_other"].items():
    print(f"  {k:9s} upper bound / measured: " + "  ".join(f"{x:.3f}" for x in v))

# %%
assert np.argmin(B["ln"]["ws"]) == list(R0.run).index("D1")
_d = list(B["cube_other"])
_P = {k: float(M.one(R0, k).P) for k in ("D1", "D5", "D6")}
say("In every one of the <<n:d>> samples (13 grains per side) of run D1 (<<p1:.2f>> atm) the upper bound is below the measured flux. The samples range from <<a:.3f>> to <<b:.3f>> of it, mean <<m:.3f>>; "
    "the statement rests on the largest. These are the bounds of <<e0:d>> elements per grain edge, and they still fall on finer grids: in the sample with "
    "the highest bound it is <<g0:.3f>> with <<e1:d>> elements, <<c:.1f>> % lower than with <<e0:d>>. So \"below the measured flux\" is safe, and no value "
    "between the bounds is quoted.\n\n"
    "**Rounding and reading.** With the two porosities, the macropore radius, the thickness and $\\bar D_{ki}$ half a unit towards agreement, the largest of 3 samples is <<r:.3f>>; with pellet D read as (0.19, 0.40), "
    "<<d:.3f>>.\n\n"
    "**A better conducting powder.** With $\\bar D_{ki}$ <<f:.1f>> times larger the bound in the same sample is <<g1:.3f>> of the measured flux with "
    "<<e1:d>> elements, close to it. So for run D1 this calculation does not settle whether the powder or the arrangement of the macropores makes up the gap.\n\n"
    "**The other runs of pellet D.** The bound over the measured flux is " + ", ".join(f"{k} {v:.3f}" for k, v in B["cube_other"].items())
    + ". At <<p5:.2f>> and <<p6:.1f>> atm (runs D5 and D6) it lies above the measurement. The bound falls on finer grids, so this is not a proof of anything "
    "beyond this grid; random cubes are not excluded for this pellet in general.\n\n"
    "What this shows is limited to the printed inputs and one geometry: at <<p1:.2f>> atm this pellet passes more than any of the <<n:d>> samples of random cubes "
    "with the same porosity and diffusivities. It does not show how the macropores are arranged.",
    n=B["c15_n"], a=B["c15_smallest"], b=B["c15_largest"], m=B["c15_mean"], r=B["cubes_other"]["rounding"].max(),
    d=B["cubes_other"]["reading"].max(), e0=C0.m_fine[0], e1=C0.m_fine[-1], g0=B["cube_fine_base"], g1=B["cube_fine_dki"],
    c=100 * (1 - B["cube_fine_base"] / B["cube_coarse_base"]), f=C0.fine_dki, p1=_P["D1"], p5=_P["D5"], p6=_P["D6"])

# %% [markdown]
# ## Validation

# %%
print("1-D pymrm pellet against Eq. 7, relative error of the flux on 20, 40, 80 cells")
for k in ("A4", "D1"):
    print(f"  {k}: " + " ".join(f"{e:.2e}" for e in B[f"err_{k}"]) + "   orders against Eq. 7: " + " ".join(f"{o:.3f}" for o in B[f"orders_{k}"])
          + f"   self-convergence order: {B[f'self_{k}']:.3f}")
say("**Formula.** Eq. 7 (three logarithms) agrees with a 20-point Gauss quadrature over the four joints enumerated one by one to below $10^{-12}$ (here <<c:.1e>>).\n\n"
    "**Pellet profile.** Two definitions of the order are printed. Against Eq. 7 the orders of run A4 are <<a:.3f>> and <<b:.3f>> (window 1.9 to 2.1, set for this definition from a planning calculation that gave 2.010 and "
    "2.005), and the error on 80 cells is <<e:.1e>> (threshold $10^{-5}$). From the three grids alone the order is <<s:.3f>>. The value extrapolated from the three "
    "grids agrees with Eq. 7 to below $10^{-6}$ for both runs (here <<l:.1e>>).\n\n"
    "**Network.** For four runs on 17 grains per side, the pymrm network agrees to below $10^{-7}$ (here <<n:.1e>>) with the check table, whose values come from an incidence matrix and a direct solver. "
    "In all <<t:d>> solves (33 grains per side for the measured reading, 21 for the others) the network is below the joint mean, as the theorem requires; the smallest margin is <<g:.1f>> %.\n\n"
    "**Resolved cubes.** In all <<k:d>> samples of D1 the bounds are in the order lower with 1, 3 and (first two samples) 5 cells, upper with 4, 2 elements; the smallest step between neighbours is <<o:.1f>> %. The two "
    "schemes share the sample, the end planes and the conjugate gradients, and nothing of the discretisation.\n\n"
    "**Identity.** $F_2 = F$ holds by construction (floor $10^{-12}$, here <<i:.1e>>) and tests the coding only.\n\n"
    "The thresholds were set after a separate planning calculation had given values for the same quantities, so passing them guards the computation "
    "and predicts nothing.",
    c=B["closed_gap"], a=B["orders_A4"][0], b=B["orders_A4"][1], e=B["c11_gap"], s=B["self_A4"], l=B["limit_gap"], n=B["netcheck_gap"], t=B["net_solves"],
    g=down(100 * B["c12_margin"], 1), k=B["c15_n"], o=down(100 * B["c16_gap"], 1), i=B["planes2_gap"])

# %% [markdown]
# ### Claims and break table
#
# Each claim below is registered with its check. The break table injects one defect or one competing reading at a time,
# through an argument of the same function, and shows which claims fail. Rows that name a smaller grid or fewer
# samples also run on it; the undefected values of these short versions are printed under the table.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_obs_worst", "bound", dict(max=0.01, basis=CH, note="raw rates against the printed observed column, 22 runs")),
    ("c18_ratio_mean", "value", V(1e-6)), ("ratio_se", "value", V(1e-6)),
    ("c18_upper", "bound", dict(max=float(np.sqrt(M.M_N2 / M.M_HE)), basis=CH, note="mean flux ratio + 2 standard errors against the root of the mass ratio")),
    ("ratio_below", "exact", dict(margin=B["ratio_below_margin"], min_margin=1e-3, note="of 22 runs")),
    ("c2_macro_rms", "bound", dict(max=0.01, basis=CH, note="macropore column of pellets A, B, C, E")),
    ("c2_macro_rms_value", "value", V(1e-6)), ("eq9_gap", "value", V(1e-6)), ("knudsen_share_min", "value", V(1e-6)), ("b2_ratio", "value", V(1e-6)),
    ("c3_macro_max", "bound", dict(max=0.985, basis=CH, note="pellet D at eps_a 0.185, recomputed over printed")),
    ("c4_rows", "exact", dict(margin=B["c4_margin"], min_margin=0.1, note="rows whose contributions miss their total beyond rounding")),
    ("span", "value", V(1e-6)),
    ("c5_ws_max", "bound", dict(max=0.15, basis=CH, note="rms ln of the formula, 4 readings and rounding")),
    ("c5_noseries_min", "bound", dict(min=0.15, basis=CH, note="rms ln without the series path, 4 readings and rounding")),
    *((k, "value", V(1e-6)) for k in ("rms_ws", "rms_noseries", "rms_planes1", "rms_planes3", "rms_macro", "rms_emt", "ws_min", "ws_max", "c5_ws_min",
                                      "c5_ws_max_value", "mean_noseries_D", "mean_noseries_E", "half", "double")),
    *((k, "value", V(1e-5)) for k in ("best_m", "mult", "mult_D", "noseries_fit_m", "noseries_fit_rms", "noseries_Dki_factor", "noseries_Dki_rms")),
    ("c6_min", "bound", dict(min=1.9, max=2.2, basis=CH, note="smallest best power over the 41 fits")),
    ("c6_max", "bound", dict(min=1.9, max=2.2, basis=CH, note="largest best power over the 41 fits")),
    ("c7_planes1_min", "bound", dict(min=0.35, basis=CH, note="rms ln of F_1, readings and rounding")),
    ("c7_planes3_min", "bound", dict(min=0.35, basis=CH, note="rms ln of F_3, readings and rounding")),
    ("c8_share_low", "bound", dict(min=0.10, basis=CH, note="printed micro + series share of B2 and B3, lower rounding corner")),
    ("c9_P", "bound", dict(min=4.0, max=5.0, basis=CH, note="atm, one root on 1 to 12 atm")),
    ("c9s_P", "bound", dict(min=6.0, max=7.0, basis=CH, note="atm, series path alone is 10 % of the total, run B2, one root on 1 to 12 atm")),
    ("c10_P", "bound", dict(min=3.0, max=4.5, basis=CH, note="atm, one root on 1 to 12 atm")),
    *((k, "value", V(1e-6)) for k in ("c9_P_value", "c9s_P_value", "c9_low", "c9_high", "c10_P_value", "c10_low", "c10_high", "departure_A4", "departure_D1")),
    ("closed_gap", "bound", dict(max=1e-12, basis="tolerance", note="Eq. 7 against quadrature over enumerated joints")),
    ("planes2_gap", "bound", dict(max=1e-12, basis="identity", note="F_2 = F")),
    ("c11_order_min", "bound", dict(min=1.9, max=2.1, basis="theory", note="order against Eq. 7, run A4")),
    ("c11_order_max", "bound", dict(min=1.9, max=2.1, basis="theory", note="order against Eq. 7, run A4")),
    ("c11_gap", "bound", dict(max=1e-5, basis=CH, note="80 cells against Eq. 7, run A4")),
    ("self_A4", "value", V(1e-3)),
    ("limit_gap", "bound", dict(max=1e-6, basis=CH, note="extrapolated limit against Eq. 7, runs A4 and D1")),
    ("netcheck_gap", "bound", dict(max=1e-7, basis="tolerance", note="pymrm network against an incidence matrix solved directly, 4 runs")),
    ("c12_margin", "bound", dict(min=0.0, basis="theory", note="1 - network/joint mean, smallest of all solves; theorem")),
    ("c13_rms_min", "bound", dict(min=0.35, basis=CH, note="rms ln of the network, smallest of 5 parameter sets")),
    ("c13_ratio_max", "bound", dict(max=0.95, basis=CH, note="network over formula, largest of 5 parameter sets")),
    *((k, "value", V(1e-5)) for k in ("net_rms", "net_ratio_min", "net_ratio_max", "mean_y_error", "lateral_zero")),
    ("c14_gap", "bound", dict(max=0.03, basis=CH, note="lateral factor 1e4 against the joint mean, D1, 21 grains per side")),
    ("c15_worst_mean", "bound", dict(max=0.9, basis=CH, note="upper bound over measured, largest mean of the 3 parameter sets of D1")),
    ("c15_below", "exact", dict(margin=B["c15_below_margin"], min_margin=0.05, note="samples of D1 with the upper bound below the measured flux, of 6")),
    *((k, "value", V(1e-5)) for k in ("c15_largest", "c15_smallest", "c15_mean", "c15_worst_sample", "low_mean")),
    ("c16_gap", "bound", dict(min=0.0, basis="theory", note="smallest step in the order of the five bounds, 6 samples")),
    ("c17_dense", "exact", dict(note="of 8 samples of D and E with a spanning macropore path")),
    ("c17_open", "exact", dict(note="of 12 samples of A, B and C with a spanning macropore path")),
    *((f"bulk_{p}", "value", V(1e-9)) for p in "ABCDE"), ("tau_A", "value", V(1e-9)), ("tau_E", "value", V(1e-9)),
    *((k, "value", V(1e-5)) for k in ("noseries_micropower", "noseries_micropower_rms", "noseries_Dki_m", "series_Dki_m", "mult_free", "mult_free_Dki")),
    *((k, "value", V(1e-6)) for k in ("reuse_de_min", "reuse_de_max", "reuse_pair_min", "reuse_pair_max", "low3_over_network")),
    ("net_worse", "exact", dict(margin=B["net_worse_margin"], min_margin=1e-3, note="runs where the network is further from the measured flux than the formula, of 22")),
    ("cube_D5", "bound", dict(min=1.0, basis=CH, note="upper bound over measured flux, run D5, one sample: above the measurement")),
    ("cube_D6", "bound", dict(min=1.0, basis=CH, note="upper bound over measured flux, run D6, one sample: above the measurement")),
    ("cube_fine_base", "value", V(1e-5)), ("cube_fine_dki", "value", V(1e-5)),
]


def derive(R):
    """Claim values from a result dictionary (some claims share a source with a verdict)."""
    D = dict(R)
    for a, b in (("c2_macro_rms_value", "c2_macro_rms"), ("c5_ws_max_value", "c5_ws_max"), ("c9_P_value", "c9_P"), ("c9s_P_value", "c9s_P"), ("c10_P_value", "c10_P")):
        if b in R:
            D[a] = R[b]
    return D


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, D0[name] if isinstance(D0[name], str) else int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

for _lit, _name in (("10%", "rms_ws"), ("2", "noseries_Dki_m"), ("2", "series_Dki_m"), ("1.4", "noseries_micropower"),
                    ("36%", "net_ratio_min"), ("89%", "net_ratio_max"), ("1.5", "reuse_de_min"), ("1.7", "reuse_de_max"),
                    ("0.57", "reuse_pair_min"), ("0.96", "reuse_pair_max"), ("1.2", "low3_over_network"), ("6.5", "c9s_P_value")):
    claims.says(_lit, _name)  # the rounded numbers of the opening paragraph

# %%
_net = dict(N=21, seeds=1, readings_net=("base",))
_short = M.run(replace(C0, **_net), ("network",), T)  # the undefected short network of the break rows
assert _short["c13_rms_min"] > 0.35 and _short["c13_ratio_max"] < 0.95 and _short["c12_margin"] > 0
_loose = M.run(replace(C0, m_fem=(2,), m_fv=(), seeds_corner=()), ("cubes",), T)  # the undefected looser bound of the break row
assert _loose["c15_below"] == len(C0.seeds_cubes)
ROWS = [  # (label, changes of the configuration, studies rerun, claims tested; None: every claim of the study)
    ("end area of a 2.5 cm disk, 4.909 cm2", dict(S=4.909), ("data", "score", "power", "series"), None),
    ("observed group without the composition difference", dict(drop_in_group=False), ("data",), ("span",)),
    ("helium rates 4 % high", dict(he_factor=1.04), ("data",), None),
    ("alpha = 1 - 2.64 in every run", dict(alpha=1 - 2.64), ("data", "pellet"), ("c2_macro_rms", "c2_macro_rms_value", "eq9_gap", "knudsen_share_min", "departure_A4", "departure_D1")),
    ("pellet D tried at eps_a = 0.19", dict(d_eps_a=0.19), ("data",), None),
    ("total of run C1 corrected to 0.0484", dict(c1_total=0.0484), ("data",), None),
    ("printed row B1 instead of B2 and B3", dict(b_runs=("B1",)), ("data",), None),
    ("micropore radius doubled (46 A)", dict(Dki=float(M.knudsen(46))), ("score", "power", "series"), None),
    ("no series path, power 1.81", dict(m_noseries=1.81), ("score",), None),
    ("half the series term", dict(series=0.5), ("score", "power", "series", "bulk"), None),
    ("power fitted with the macropore path alone", dict(m_macro_only=True), ("power",), None),
    ("two planes instead of one and three", dict(planes=(2, 2)), ("score",), None),
    ("enumerated route only: a joint counted as one half grain", dict(joint_faces=1.0), ("routes",), None),
    ("identity tested with three planes", dict(identity_planes=3), ("routes",), None),
    ("micropore Knudsen diffusivity halved", dict(Dki=0.0036), ("ten percent",), None),
    ("micropore Knudsen diffusivity doubled", dict(Dki=0.0144), ("ten percent",), None),
    ("alpha = -0.5 in every run: a gas pair with a mass ratio of 2.25", dict(alpha=-0.5), ("reuse",), ("reuse_de_min", "reuse_de_max")),
    ("helium-nitrogen alpha replaced by -0.5 in the reaction comparison", dict(alpha_pair=-0.5), ("reuse",), ("reuse_pair_min", "reuse_pair_max")),
    ("cubes: D_ki halved, sample 0, 1 and 3 cells per edge", dict(Dki=0.0036, m_fem=(2,), m_fv=(1, 3), seeds_cubes=(0,), seeds_corner=(), seeds_fine=(0,)), ("cubes",), ("low3_over_network",)),
    ("macropore radius of pellet E 1000 A", dict(aa_E=1000.0), ("macro series",), None),
    ("1-D pellet: composition of the upstream cell at a face", dict(face="upstream"), ("pellet",), None),
    ("1-D pellet: diffusivity at the mean composition", dict(De="mean"), ("pellet",), None),
    ("network: arithmetic mean at the faces (17 grains per side)", dict(faces="arithmetic"), ("netcheck",), None),
    ("network: arithmetic mean at the faces (21 grains per side)", dict(faces="arithmetic", **_net), ("network",), None),
    ("network: joints across the flux times 1e4 (21 grains per side)", dict(lateral=1e4, **_net), ("network",), None),
    ("network: micropore radius doubled (21 grains per side)", dict(Dki=float(M.knudsen(46)), **_net), ("network", "lateral"), ("mean_y_error", "net_rms", "lateral_zero")),
    ("large lateral factor replaced by 1", dict(lateral_test=1.0), ("lateral",), None),
    ("cubes: macroporosity 0.25, looser bound (2 elements), 6 samples", dict(cubes_eps_a=0.25, m_fem=(2,), m_fv=(), seeds_corner=()), ("cubes",), None),
    ("sensitivity: micropore D_ki halved, D5 and D6, looser bound", dict(Dki=0.0036, m_fem=(2,), seeds_cubes=(C0.seeds_cubes[_top],), other_runs=("D5", "D6")), ("cube runs",), None),
    ("cubes: highest-bound sample of D1 on 4 elements instead of 6", dict(m_fine=(4,)), ("cube fine",), None),
    ("cubes: arithmetic mean at the faces, sample 0", dict(faces="arithmetic", m_fem=(4,), m_fv=(5,), seeds_cubes=(0,), seeds_corner=()), ("cubes",), ("c16_gap", "low_mean")),
    ("spanning test: pellet D at eps_a = 0.45", dict(span_eps=(("D", 0.45),)), ("span",), None),
    ("spanning test: pellet C at eps_a = 0.18", dict(span_eps=(("C", 0.18),)), ("span",), None),
]
claims.define_rows([r_[0] for r_ in ROWS])
_s = time.time()
BREAK = []
for row, change, only, target in ROWS:
    Db = derive(M.run(replace(C0, **change), only, T))
    for name, kind, opt in SPEC:
        if name in Db and (target is None or name in target):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
_f = lambda x: x if isinstance(x, str) else f"{x:.4g}"   # noqa: E731
print(f"{'injected defect or competing reading':<64} {'failed':>6}  examples (claim: value with the defect)")
for r_ in [q[0] for q in ROWS]:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<64} {len(hit):6d}  " + "; ".join(f"{m_}: {_f(x_)}" for m_, x_ in hit[:3]))
print(f"undefected short versions of the break rows: network on 21 grains per side, one sample: rms {_short['net_rms']:.3f}, network over formula "
      f"{_short['net_ratio_min']:.3f} to {_short['net_ratio_max']:.3f}; cubes with 2 elements per edge: {_loose['c15_below']} of {_loose['c15_n'] if 'c15_n' in _loose else len(_loose['cubes_up_over'])} "
      f"samples below the measured flux, largest {_loose['c15_largest']:.3f}")
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the formula is wrong for these pellets: it predicts their fluxes, and the network
# does not. That the authors offered it for a solved network: they derive the weights for a random
# distribution of pores (pp. 826 and 827) and state the independence of the paths as an assumption. That the macropores of the pellets are shown to be connected. That random cubes are excluded for any pellet: the upper bound is below the measured flux in run D1 at the printed inputs, above it at the two highest
# pressures of pellet D, and other pellets were not computed. That the formula bounds the resolved cubes. That the weight of the series path is
# established by these data.

# %% [markdown]
# ## What pymrm adds
#
# The scores on the 22 fluxes (R1 to R3) and the bulk limits (R7) are arithmetic and need no pymrm;
# R4 finds its crossings with `checks.find_roots`. pymrm supplies the
# grain network and the lower bound of the resolved cubes, where `construct_grad` and `construct_div` on three axes with
# harmonic faces are the paper's joints; the pellet profile with a diffusivity that depends on the composition; and
# the root finder and order check. The upper bound is a finite-element matrix from SciPy. The comparison of the formula with
# a solved network is the page's own addition to the paper.

# %% [markdown]
# ## Reuse

# %%
_ea, _ei, _ai, _aa = 0.18, 0.34, 84, 4800  # the second alumina of the paper (p. 833), not one of the five pellets


def _f(P, Dki=None):
    """F with the micropore diffusivity of this powder over F with knudsen(radius), nitrogen-helium, alpha = 0, y_A = 0.5."""
    Da = 1 / (P / C0.D0 + 1 / M.knudsen(_aa))
    F = lambda Dki: M.joint(_ea, Da, (_ei / (1 - _ea)) ** 2 / (P / C0.D0 + 1 / Dki))
    return F(C0.Dki) / F(M.knudsen(_ai))


say("- **To estimate a pellet diffusivity** from two porosities and two mean radii, use `joint(ea, Da, Di)` with Eqs. 5 and 6 (`Runs.diffusivities`). "
    "It returns $F$ in $N_A = -(P/RT)\\,F\\,dy_A/dx$. The paper's $D_e$ (Eq. 17) is $(1-\\alpha y_A)F$. Eq. 18 gives one mean $D_e$ for a whole run. With $N_A$ calculated from the formula it is <<a:.1f>> to <<b:.1f>> times $F$ at the mean composition of that run, over the <<k:d>> runs. A pellet model with the flux law above takes $F$ at the local composition, with the $\\alpha$ of its reaction (see the reaction item below). "
    "Take both Knudsen diffusivities from `knudsen(a)` with the mean radius of that pore class, or the micropore value from a flux (next item); `Config.Dki`, 0.0072 cm²/s, is the value for the 23 Angstrom micropores of this powder. "
    "For another gas or temperature replace `D0` by $P D_{AB}$ of that pair (atm cm²/s) and multiply both Knudsen diffusivities by $\\sqrt{(28.01/M)(T/297.15)}$: `knudsen(a)` and 0.0072 are for nitrogen at 24 °C. "
    "Keeping 0.0072 for a powder with other micropores is an error: for the second alumina of the paper (p. 833: porosities <<ea:.2f>> and <<ei:.2f>>, radii <<ai:.0f>> and <<aa:.0f>> Angstrom), here with nitrogen-helium, $\\alpha = 0$, $y_A$ = 0.5 and <<P1:d>> atm, it gives $F$ <<f1:.2f>> times the value with `knudsen(<<ai:.0f>>)`, and <<f10:.2f>> times at <<P2:d>> atm. "
    "The formula worked to about <<r:.0f>> % for one powder pressed to five densities, one gas pair and one temperature. "
    "The authors report agreement for a second alumina with larger pores in isobutane-helium (p. 833); that is not recomputed here.\n"
    "- **Read the micropore diffusivity from adsorption or from a flux**, and state which. Here the two give nearly the same value; the case for the series path depends on that value.\n"
    "- **Do not read the formula as the conductivity of a random grain network**, and do not use `network` to predict a pellet: of the pore structure it knows only the macroporosity, "
    "and it lies further from the measured flux than the formula in <<w:d>> of the <<k:d>> runs. For a measured structure use `Box.conductivity` "
    "(any array of positive diffusivities, one end plane at 1 and the other at 0), on two or more refinements of the voxels: in run D1 its value rose with refinement "
    "in every sample (smallest step <<o:.1f>> %).\n"
    "- **For a reaction in the pellet**, the flux ratio follows from the reaction, not from these runs. For A → B at constant pressure, one mole of B per mole of A, "
    "set $\\alpha = 0$: then $F = D_e$, and it goes into a pellet model such as `B1.1` or `B1.4`. With the helium-nitrogen ratio $F$ would be <<c:.2f>> to <<d:.2f>> "
    "of that value (the five pellets, 1 to 12 atm, $y_A = 0.5$).\n"
    "- **Related pages:** `A4.3` (dusty gas), `A4.4` (Knudsen and bulk diffusion in one pore), `A4.8` (two vapours evaporating through stagnant air), "
    "`B1.1` (effectiveness factor), `B1.4` (diffusion limitation from a measured rate).",
    a=B["reuse_de_min"], b=B["reuse_de_max"], k=len(T["t2"]), ea=_ea, ei=_ei, ai=_ai, aa=_aa, P1=1, P2=10, f1=_f(1), f10=_f(10), r=100 * B["rms_ws"], w=B["net_worse"], o=down(100 * B["c16_gap"], 1),
    c=B["reuse_pair_min"], d=B["reuse_pair_max"])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Groppi-Tronconi honeycomb: the radial conductivity bound and the one-channel grid"
# description: "Groppi and Tronconi's resistance-network conductivity of a square-channel honeycomb (Eq. 12) is the isothermal-planes upper bound of the unit cell and exceeds the cell conductivity at the tested points. A pymrm solve of the cell measures the bias. In the paper's two-phase continuum model with constant properties, at the conditions of its Figs. 3 and 4 and solved with pymrm on (z, r), a radial grid one channel ring wide is the larger error at a solid-to-gas conductivity ratio of 5.4 and the bias at 1000."
# categories: [sec:I, struct:S6, struct:S7, tier:T1, data:tier2]
# date: 2026-12-21
# ---
#
# # Groppi-Tronconi honeycomb: the radial conductivity bound and the one-channel grid
#
# **Catalog ID:** `I1.4` · **Structures:** `S6`, `S7` · **Tier:** T1
#
# **The effective radial conductivity that Groppi and Tronconi (1996) derive for a honeycomb of square channels
# from a network of thermal resistances (their Eq. 12) is an upper bound of the exact value, because the network
# takes the temperature as uniform across the heat flow. At an open frontal area of 0.7 it is 2.86 % too high for a
# solid 5.4 times as conductive as the gas, and 10.45 % for one 1000 times as conductive. In the paper's
# example, a honeycomb 40 channel pitches in diameter and length, heated through its outer wall, this excess
# raises the heat taken up by the gas at the ratio 1000 by 4.11 % (constant properties, largest value
# found over the paper's range of Nusselt numbers). There it is a larger error than a radial grid with one cell
# per ring of channels, this page's stand-in for the paper's discrete model; at 5.4 the grid is the larger error.
# The order at 5.4 belongs to this length and flow rate: the paper itself finds significant differences between
# its two models at short length, fast flow, low solid conductivity and high open area.**
#
# A ceramic or metal honeycomb heated or cooled through its outer wall conducts heat radially through its
# connected walls and through the gas within each channel. Groppi and Tronconi (1996) write the honeycomb as two interpenetrating continua (gas in plug
# flow, solid with axial and radial conduction), derive the effective radial conductivity of the square-channel
# cell, and compare the continuum model with a discrete model that keeps
# one solid temperature per channel ring. They report no measurements (pp. 2382-2387): their Figs. 2-4 are model output.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.10"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.4-groppi-tronconi-honeycomb-conductivity"  # equals the page directory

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
# Imports. pymrm: construct_grad, construct_div, construct_coefficient_matrix (the unit cell), ConvFluxTVD and
# newton (the continuum), checks.find_roots and checks.observed_orders. numpy and scipy: the Bessel-mode and
# semi-discrete routes, the spline and the bounded search.
import re
import contextlib
import io
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M
import studies as S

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


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# In a nonadiabatic monolith (a steam reformer or a methanol reactor in a heat-conducting
# honeycomb) the heat crosses the cross-section by conduction, including through the gas within each channel, while
# gas in separate channels cannot mix radially. Two model families exist. A discrete model works with the temperatures
# of rings of channels, so its radial step is tied to the channel pitch; the paper's own keeps one solid temperature per
# ring (p. 2386). A continuum model smears the honeycomb into a gas and a solid
# continuum, which needs an effective radial conductivity of the solid. Groppi and Tronconi (1996) derive that
# conductivity for square channels and compare the two families over the ranges of their Table 1. Where the two
# disagree they blame the discrete model's grid: "The finite difference scheme with constant grid mesh (step =
# channel pitch) associated with the discrete model is likely to fail in representing accurately such steep
# profiles." (p. 2386). Their discrete model itself is described in words only and cited as "(Tronconi et al.,
# 1994)" (p. 2384); it is not on disk, and this page does not rebuild it.
#
# The page asks two questions the paper does not: what Eq. 12 is relative to the exact conduction problem of the
# cell it was derived for, and how its departure from that cell compares, in the paper's continuum model with constant properties, with
# the error of a radial grid one channel ring wide.

# %% [markdown]
# ## The published model
#
# **Continuum model** (p. 2383), dimensionless, with $T^*$ the gas and $W^*$ the solid temperature over the gas
# inlet temperature:
#
# $$Pe'\,\frac{\partial T^*}{\partial z^*} = 4\,Nu\,L^*\,(W^* - T^*) \qquad (1)$$
#
# $$k_{as}^*\left(\frac{1}{L^*}\right)^2\frac{\partial^2 W^*}{\partial z^{*2}} + 4\,k_{rs}^*\left(\frac{1}{D^*}\right)^2
# \left(\frac{\partial^2 W^*}{\partial r^{*2}} + \frac{1}{r^*}\frac{\partial W^*}{\partial r^*}\right) + 4\,Nu\,(T^* - W^*) = 0 \qquad (2)$$
#
# with $T^*(0, r^*) = 1$ and $\partial W^*/\partial z^*(0, r^*) = 0$ (3,4), $\partial W^*/\partial r^*(z^*, 0) = 0$ (5),
# $\partial W^*/\partial z^*(1, r^*) = 0$ (6), $W^*(z^*, 1) = T^*_{ext}$ (7), and $k_{as} = (1-\epsilon)\,k_s$, for which
# "the following expression is easily derived" (p. 2383).
#
# **Effective radial conductivity** (p. 2384). The cell of Fig. 1a has pitch $m$, walls of thickness $\delta$ shared
# by neighbouring cells (half of it, $\delta/2$, on each side of the cell) and a square channel of side
# $d = m\sqrt{\epsilon}$. Eq. 11 adds the two half-wall resistances ($2R_1$, Eq. 8) in series with a parallel branch
# containing both side walls ($R_2$ each, Eq. 9) and the gas ($R_3$, Eq. 10), and "eventually the following expression for $k_{rs}$ is
# derived" (p. 2384):
#
# $$k_{rs} = \frac{k_s}{1-\sqrt{\epsilon} + \dfrac{1}{\dfrac{k_g}{k_s} + \dfrac{1-\sqrt{\epsilon}}{\sqrt{\epsilon}}}} = k_s\,f(\epsilon, k_s^*) \qquad (12)$$
#
# The paper checks it by its two limits, "which preliminarily prove its physical consistency" (p. 2384), and calls
# it "A novel, physically consistent expression for the effective radial thermal conductivity" (p. 2386). Eq. 13
# (triangular cells) is printed without a sketch or a heat-flow direction and is not used here.
#
# | symbol | code | meaning |
# |---|---|---|
# | $\epsilon$ | `eps` | open frontal area |
# | $k_s^* = k_s/k_g$ | `ks` | solid-to-gas conductivity ratio |
# | $f$ | `M.eq12` | $k_{rs}/k_s$ by Eq. 12 |
# | $f_{cell}$ | `M.UnitCell` | $k_{rs}/k_s$ of the exact cell (this page) |
# | $a = 4 Nu L^*/Pe'$ | `a` | gas exchange group |
# | $\kappa_z = (1-\epsilon) k_s^*/L^{*2}$, $\kappa_r = 4 f k_s^*/D^{*2}$, $b = 4 Nu$ | `kz`, `kr`, `b` | solid groups |
# | $Q = \int_0^1 2 r^* (T^*(1, r^*) - 1)\,dr^*$ | `Q` | heat taken up by the gas (cup-mixing outlet rise) |

# %% [markdown]
# ## Parameters and assumptions
#
# The groups of Figs. 3 and 4 as printed (pp. 2385-2386): $\epsilon = 0.7$, $Pe'^0 = 202$, $L^* = 40$, $D^* = 40$,
# $T^*_{ext} = 1.76$, and for Fig. 4 $k_s^* = 5.4$. The page uses the paper's assumptions (p. 2383) with two
# changes: it chooses a constant Nu in place of the correlation in assumption 4 and uses constant gas properties
# (CHOSEN) in place of assumption 8, since the property laws are not printed.
#
# CHOSEN by the page, each labelled where it is used:
#
# - **Nu = 3** (not printed for Figs. 3-4; close to the fully developed square-duct value), with a 7-point geometric
#   scan for the ring comparison and the collocation sensitivity, using the bounds 0.3-30 from Table 1's $Nu_\infty$.
# - **z\* = 1** for the radial profiles (Fig. 4 does not print its axial position).
# - **The 20-ring surrogate:** 20 uniform radial cells, one per channel ring ($D^*/2$), with pymrm's wall closure
#   (the wall value and the two nearest cells); a two-point closure as a sensitivity. It is this page's
#   construction, not the paper's discrete model.
# - Q as the cup-mixing outlet rise (the paper does not print its normalisation; only ratios of Q enter a verdict).
# - Scan ranges: $\epsilon \in [0.1, 0.9]$ (Table 1), $k_s^* \in [5.4, 1000]$ (Fig. 4 to the end of Figs. 2-3).
# - The 1 % level of the wall layer; rounding corners at half a unit of the last printed digit; the margins of
#   every ordering; the spline check level 1e-5.

# %%
EPS, PE, LS, DS, TEXT = M.EPS_F4, M.PE0, M.LSTAR, M.DSTAR, M.TEXT   # Figs. 3-4 captions (pp. 2385-2386)
KS4 = M.KS_F4                                                       # Fig. 4 caption (p. 2386)
NU = S.NU_CHOSEN                                                    # CHOSEN
a_, kz_, kr_, b_ = M.groups(EPS, KS4, NU)
print(f"Fig. 4 point, Nu = {NU:g} (CHOSEN): a = {a_:.6f}, kz = {kz_:.6e}, kr = {kr_:.6e} (Eq. 12), b = {b_:g}")
print("Nu scan (CHOSEN, Table 1 range):", ", ".join(f"{v:.3g}" for v in S.NU_SCAN))

# %% [markdown]
# ## The data
#
# The paper reports no measurements (pp. 2382-2387). The page uses:
#
# - **Table 1** (p. 2385), the explored ranges, as printed (tier 2): the $\epsilon$ range of the sup of the bias and
#   the Nu range of the scans.
# - **Figs. 2, 3 and 4, DIGITISED** (tier 4) from page images: the $\epsilon = 0.9$ curve of Fig. 2, the Fig. 3
#   curve and the solid line $W^*$ of Fig. 4. They are model output, shown as scales only. The scan of Figs. 2 and 3 is tilted by
#   about 0.3°, so `studies.fig2_reads` and `studies.fig3_reads` read the stored pixels against the four frame
#   corners in the sidecars. The reading error is then about 1.6 % in $f$ for Fig. 2 (3 px; the drawn line is about
#   6 px wide), about 0.1 points for Fig. 3 right of $k_s^* = 100$ and about 0.3 points on its steep branch at 50, and
#   about 0.003 in $W^*$ for Fig. 4. Right of $k_s^* \approx 700$ the drawn line of Fig. 3 runs into the lower
#   frame line, and the page uses no read there. The only verdict that uses a
#   digitised read is a supporting count beside a closed-form verdict (C6), labelled so.
# - **Check values**, computed from the printed equations by an independent script (numpy and scipy, no pymrm and
#   no page code), asserted row by row before the first result.

# %%
DATA = {"fig2": load_data("groppi-tronconi-1996-fig2-eps09-curve.csv", page=PAGE),
        "fig3": load_data("groppi-tronconi-1996-fig3-curve.csv", page=PAGE),
        "fig4": load_data("groppi-tronconi-1996-fig4-W-curve.csv", page=PAGE),
        "table1": load_data("groppi-tronconi-1996-table1.csv", page=PAGE)}
_a2, _a3 = (load_meta(f"groppi-tronconi-1996-{n}.csv", page=PAGE)["acquisition"] for n in ("fig2-eps09-curve", "fig3-curve"))
DATA |= {"fig2_corners": _a2["frame_corners_px"], "fig3_corners": _a3["frame_corners_px"],
         "fig3_last_row": _a3["window_last_row_px"]}
CVT = load_data("check_values.csv", page=PAGE)
CVROWS = dict(zip(CVT["name"], CVT["value"]))
for f_ in ("groppi-tronconi-1996-table1.csv", "groppi-tronconi-1996-fig2-eps09-curve.csv",
           "groppi-tronconi-1996-fig3-curve.csv", "groppi-tronconi-1996-fig4-W-curve.csv", "check_values.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
t1 = DATA["table1"].set_index("symbol")
assert (t1.loc["eps", "low"], t1.loc["eps", "high"]) == S.EPS_RANGE
assert (t1.loc["Nu_inf", "low"], t1.loc["Nu_inf", "high"]) == (S.NU_SCAN[0], S.NU_SCAN[-1])

# %% [markdown]
# ## PyMRM implementation
#
# - **The unit cell** (`model.UnitCell`). By the mirror symmetries of the lattice, a quarter of the square cell
#   carries conduction across x exactly: $T = 0$ on the mid-wall plane $x = 0$, $T = 1/2$ on the centre line
#   $x = 1/2$, no flux on $y = 0$ and $y = 1/2$. Frame conductivity 1, gas core $1/k_s^*$. Grid `(n_x, n_y, 1)`,
#   $8m$ cells on the wall and $8m$ on the core segment of each axis, graded with power 3 toward the wall/core
#   interface, which is a face. `construct_grad` and `construct_div(..., nu=0)` (Cartesian); the face
#   conductivity is the distance-weighted harmonic mean of the two cells (two resistances in series), placed by
#   `construct_coefficient_matrix`. The arithmetic face mean is not a break row: on these graded grids the
#   interface cells are very thin, and it moves the extrapolated value only by an amount printed in R2.
#   $f_{cell} = 2 \times$ (heat flow through $x = 0$). Levels $m = 8, 16$ give the value by Richardson
#   extrapolation at order 2.
# - **The continuum** (`model.Continuum`). One monolithic Newton system on `(n_z, n_r, 2)` with fields $[W, T]$.
#   Solid: `construct_grad` with $\partial W/\partial z = 0$ at both ends (Eqs. 3,4 and 6), $\partial W/\partial r = 0$
#   at the axis (Eq. 5) and $W = T^*_{ext}$ at $r^* = 1$ (Eq. 7, the face gradient through the wall value and the two
#   nearest cells), `construct_div(..., nu=1)` (cylinder). Gas: `ConvFluxTVD` with a linear-upwind limiter
#   (CHOSEN; unbounded, so the non-monotone gas cells are counted), $T = 1$ at the inlet and `{"outflow": True}` at
#   the outlet. The model is linear: `newton` runs on the exact constant Jacobian, factorised once (`solver="splu"`).
#   Faces $z = (1 - \cos \pi\xi)/2$ and $r = 1 - (1-\xi)^2$, $50m \times 40m$ cells. Q is read from the transported
#   outlet face fluxes.
# - **Bessel modes** (`model.modal_q`, `model.modal_profiles`): $W$ and $T$ expanded in $J_0(\lambda_n r^*)$; each mode
#   solves a cubic exactly in z. For constant coefficients, the full series gives the exact solution, and the truncated series is the numerical reference.
# - **Semi-discrete routes** (`model.ring_q`, `model.collocation_q`): use the eigenvectors of the ring and
#   collocation operators to solve the radially discretized equations exactly in z. The 20-ring surrogate takes
#   pymrm's radial operator on 20 uniform cells; the collocation route follows the paper's radial Jacobi approach
#   using the page's choices $x = r^{*2}$ and Jacobi(1,0) (CHOSEN, since the weights are not printed), with an exact
#   axial solve of the radially discretized equations.
#
# The independent check table is asserted row by row before any claim.

# %%
_t = time.time()
BASE = S.run(S.C0, DATA, CVROWS)
TIMES["studies"] = time.time() - _t
B = BASE
CV = S.check_rows(BASE, list(CVT["name"]))
with contextlib.redirect_stdout(io.StringIO()):   # its summary line carries a round-off digit; printed below
    _dev = assert_check_values(CV, page=PAGE)
print(f"check values: {len(_dev)} of {len(CVT)} agree, each within its rtol "
      f"(here worst relative {max(_dev.values(), key=abs):.1e})")
print(f"Newton iterations per continuum solve: {B['newton_its_min']} to {B['newton_its_max']}")
assert B["c8_nonmono"] == 0, "non-monotone gas cells at baseline"
assert all(S.EPS_RANGE[0] < B[f"eps_at_bias_max_ks{k}"] < S.EPS_RANGE[1] for k in S.C0.sup_ks), "sup at an end"

# %% [markdown]
# ## Results
#
# ### R1: Eq. 12, its limits, Fig. 2 and the printed "0.35 to 0.035"

# %%
say("At $\\epsilon \\to 0$ and $\\epsilon \\to 1$ Eq. 12 gives $k_s$ and $k_g$ (deviation <<d:.1e>> at "
    "$\\epsilon = 10^{-12}$ and $1 - 10^{-12}$, $k_s^* = 5.4$): an IDENTITY of the formula, the paper's two limits. "
    "The paper's own reading is that the asymptote in $k_s^*$ is \"already approached for solid conductivities close "
    "to those of ceramic supports\" (p. 2384), with $k_s^* = 50$ as the example. Measured as $f(50)/f(\\infty) - 1$, "
    "the gap is <<e5:.2f>> %, <<e6:.2f>> %, <<e7:.2f>> %, <<e8:.2f>> % and <<e9:.2f>> % at "
    "$\\epsilon$ = 0.5, 0.6, 0.7, 0.8 and 0.9. The paper's \"approached\" is qualitative, so these are values, not a "
    "verdict.", d=B["c1_dev"], **{f"e{k}": 100 * B[f"f12_ks50_over_ksinf_minus1_eps0.{k}"] for k in range(5, 10)})
say("**The printed \"varying from 0.35 to 0.035 times the solid conductivity for ε growing from 0.5 to 0.9\" "
    "(p. 2384) is not Eq. 12.** Eq. 12 decreases in $k_s^*$ toward its infimum <<i5:.4f>> ($\\epsilon$ = 0.5) and "
    "<<i9:.5f>> (0.9). Even the upper rounding corners of the printed values stay below it: 0.355/<<i5:.4f>> = "
    "<<c5:.3f>> and 0.0355/<<i9:.5f>> = <<c9:.3f>>, so no $k_s^* \\ge 1$ gives either. Of the "
    "<<n:d>> DIGITISED reads of Fig. 2's $\\epsilon = 0.9$ curve ($k_s^*$ <<k1:.0f>> to <<k2:.0f>>; <<no:d>> outside "
    "the frame) <<na:d>> lie above 0.0355, the lowest at <<mn:.4f>>. They lie <<lo:+.1f>> to <<hi:+.1f>> % from "
    "Eq. 12, <<nin:d>> of them within the reading error of <<re:.1f>> % (the drawn line is about 6 px, <<lw:.1f>> %, wide): "
    "the drawn $\\epsilon = 0.9$ curve is Eq. 12 within that error, the printed range is not. 0.035 is the infimum of Eq. 12 at $\\epsilon$ = <<e35:.4f>>. One-digit repairs are "
    "windows, not values: Eq. 12 rounds to 0.055 at $\\epsilon = 0.9$ for $k_s^*$ from <<w1:.1f>> to <<w2:.1f>>, and to 0.37 at "
    "$\\epsilon = 0.5$ for $k_s^* \\ge$ <<w3:.1f>> (endpoints rounded for display). Both rounding windows include the right end of Fig. 2.",
    i5=B["f12_eps0.5_ksinf"], i9=B["f12_eps0.9_ksinf"], c5=B["printed_0.35_upper_corner_over_f12_eps0.5_ksinf"],
    c9=B["printed_0.035_upper_corner_over_f12_eps0.9_ksinf"], n=B["fig2_n"], no=B["fig2_n_outside_frame"],
    na=B["fig2_n_above_0.0355"], mn=B["fig2_min_read"], lo=100 * B["fig2_over_eq12_min"],
    nin=B["fig2_n_within_read_error"], re=100 * S.FIG2_READ_ERROR, k1=B["fig2_ks_range"][0], k2=B["fig2_ks_range"][1],
    lw=100 * B["fig2_line_width"],
    hi=100 * B["fig2_over_eq12_max"], e35=B["eps_where_f12_inf_equals_0.035"],
    w1=B["ks_where_f12_eps0.9_equals_0.055_hi"], w2=B["ks_where_f12_eps0.9_equals_0.055_lo"],
    w3=B["ks_where_f12_eps0.5_equals_0.37_hi"])

# %%
ksg = np.geomspace(1.0, 1000.0, 200)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for e in (0.5, 0.6, 0.7, 0.8, 0.9):
    ax.loglog(ksg, M.eq12(e, ksg), lw=1.2, label=f"Eq. 12, ε = {e}")
d2 = S.fig2_reads(DATA)
ax.loglog(d2["ks_star"], d2["f"], "k.", ms=3, label="Fig. 2, ε = 0.9 (DIGITISED)")
ksn = np.array(S.KS_NODES)
ax.loglog(ksn, [S.cell_rich(S.C0, 0.7, k) for k in ksn], "rs", ms=4, mfc="none", label="exact cell, ε = 0.7 (pymrm)")
ax.axhline(0.035, color="grey", ls=":", lw=1)
ax.axhline(0.35, color="grey", ls=":", lw=1)
ax.set(xlabel="$k_s^*$", ylabel="$f = k_{rs}/k_s$", ylim=(0.03, 1.05), title="Eq. 12 (Fig. 2 re-plotted), text values dotted")
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# ### R2: the unit cell, its two bounds and Eq. 12
#
# Eq. 11 sums the slice resistances in series along the heat flow, using the conductivity averaged across each
# slice. For a unit cell and unit temperature drop, minimizing the conduction energy over temperature fields that
# depend only on the flow coordinate (isothermal planes normal to the flow) gives the conductivity in Eq. 12. By the Dirichlet minimum principle the exact field, free to vary in both
# coordinates, conducts no better than this trial field allows: under the hypothesis $T = T(x)$, Eq. 12 is an
# **upper bound** $f_{up}$ of the exact cell conductivity. The dual construction (adiabatic lines along the flow)
# gives the lower bound $f_{low} = (1-s) + s/((1-s) + s k_s^*)$ with $s = \sqrt{\epsilon}$. Both bounds are classical;
# the paper does not state either reading.
#
# **Duality of the cell** (a known result for a rectangular lattice of parallel cylinders, as here: Keller, J. Math. Phys. 5,
# 548 (1964), cited, not consulted; short proof here). In two dimensions, a divergence-free flux $q = -k\nabla T$ rotated by 90° is a
# gradient: $q^\perp = \nabla \psi$, and $\nabla\cdot(\nabla\psi/k) = 0$, so $\psi$ is a temperature field in the
# medium of conductivity $1/k$. The square cell maps onto itself under the rotation, with isothermal faces
# becoming adiabatic and the reverse, so the conductivities of the cell with materials $(k_1, k_2)$ and with
# $(1/k_1, 1/k_2)$ multiply to one; scaling gives $f(k_1, k_2)\,f(k_2, k_1) = k_1 k_2$. The exact cell must meet this,
# with no solver involved; Eq. 12 put in the same product gives $f_{up}/f_{low}$.

# %%
rows_b = [(e, k, B[f"fcell_eps{e}_ks{k}"], M.f_low(e, 1.0, 1.0 / k), M.eq12(e, k)) for e, k in S.POINTS]
print(" eps    k_s*     f_low        f_cell       Eq. 12      Eq.12/f_cell - 1")
for e, k, fc, fl, fu in rows_b:
    print(f" {e:.1f} {k:8.1f}  {fl:.8f}  {fc:.8f}  {fu:.8f}  {100 * (fu / fc - 1):7.3f} %")
say("All <<n:d>> points satisfy $f_{low} < f_{cell} <$ Eq. 12 (smallest excesses are <<ml:.2f>> % for the cell over $f_{low}$ and "
    "<<mu:.3f>> % for Eq. 12 over the cell, the latter at $\\epsilon$ = <<ue:g>>, $k_s^*$ = <<uk:g>>). The relative deviation of Eq. 12 from the "
    "bound construction for the same geometry is <<idd:.1e>>, as expected for this identity. The duality product of the cell, "
    "$f(1, 1/k_s^*)\\,f(1/k_s^*, 1)\\,k_s^*$, is 1 within <<c4:.1e>> at the Fig. 4 point (an IDENTITY of the 2-D cell, "
    "met by the pymrm solve); with Eq. 12 in its place the product is <<p54:.4f>> ($k_s^*$ 5.4) and <<p1000:.4f>> "
    "(1000). At 5.4 it is the product of two factors, Eq. 12 over the cell (<<g1:.4f>>) and the upper bound of the cell "
    "with its materials swapped over that cell (<<g2:.4f>>); both factors exceed 1, so Eq. 12 cannot be the cell value "
    "for both, whatever solver one trusts.",
    n=len(S.POINTS), ml=100 * B["c2_low_margin"], mu=100 * B["c2_up_margin"], ue=B["c2_up_margin_at"][0],
    uk=B["c2_up_margin_at"][1], idd=B["c2_identity_dev"], c4=B["c4_dev"],
    p54=B["duality_product_of_eq12_times_ks_ks5.4"], p1000=B["duality_product_of_eq12_times_ks_ks1000.0"],
    g1=1 + B["bias_f12_over_fcell_minus1_eps0.7_ks5.4"], g2=1 + B["bias_f_up_over_cell_swapped_fig4_point"])
say("**Eq. 12 is <<b1:.2f>> % above the exact cell at the Fig. 4 point ($\\epsilon$ 0.7, $k_s^*$ 5.4), <<b2:.2f>> % at "
    "$k_s^*$ 50 and <<b3:.2f>> % at 1000.** The bias increases from the left node to the right node in all <<ninc:d>> "
    "intervals of the 13-node scan from 5.4 to 1000. The 9-point scan of Table 1's $\\epsilon$ range [0.1, 0.9] and its "
    "bounded refinement find peaks of <<s1:.2f>> % ($\\epsilon$ = <<e1:.3f>>, $k_s^*$ 1000) and <<s2:.2f>> % "
    "($\\epsilon$ = <<e2:.3f>>, $k_s^*$ 5.4).", b1=100 * B["bias_f12_over_fcell_minus1_eps0.7_ks5.4"],
    b2=100 * B["bias_f12_over_fcell_minus1_eps0.7_ks50.0"], b3=100 * B["bias_f12_over_fcell_minus1_eps0.7_ks1000.0"],
    ninc=B["c5_n_increasing"], s1=100 * B["bias_max_over_table1_eps_ks1000.0"], e1=B["eps_at_bias_max_ks1000.0"],
    s2=100 * B["bias_max_over_table1_eps_ks5.4"], e2=B["eps_at_bias_max_ks5.4"])
print("C3, pymrm cell against the independent finite-element route (Richardson of m = 8, 16):")
for e, k in S.C3_POINTS:
    o = B[f"c3_orders_eps{e}_ks{k}"]
    print(f"  eps {e}, k_s* {k:g}: orders (m = 2, 4, 8, 16) in [1.8, 2.2], gap below 2e-7 "
          f"(here {o[0]:.3f}, {o[1]:.3f}; {S.cell_rich(S.C0, e, k) / CVROWS[f'fcell_eps{e}_ks{k}'] - 1:+.1e})")
print(f"  flux in against flux out: below 1e-9 on m = 2 to 8 and 1e-8 at m = 16 "
      f"(here {B['c3_balance_m8']:.1e}, {B['c3_balance_m16']:.1e})")
print(f"  the window 1e-10 fixed before the run is MISSED (here {B['c3_balance_m8']:.1e} on m = 2 to 8, "
      f"{B['c3_balance_m16']:.1e} at m = 16); the imbalance is round-off: it stays below the round-off scale "
      f"eps sum|A||T| of each solve (here largest ratio {B['c3_balance_over_roundoff']:.2f})")
print(f"  arithmetic face mean instead of harmonic, shift of the extrapolated value: {B['arith_mean_shift']:.1e}")

# %% [markdown]
# ### R3: the continuum model by pymrm and by Bessel modes
#
# At the Fig. 4 groups with Nu = 3 (CHOSEN) and Eq. 12. Q from pymrm shows near-second-order convergence to the
# Bessel-mode reference on the tested grids. Q read from the outlet faces agrees with the discretized wall-flux
# integral $(2a/b)\,\kappa_r \int_0^1 \partial W/\partial r(z, 1)\,dz$ on those grids, as required by the discrete
# conservation identity of the conservative scheme. The profiles are compared with the DIGITISED Fig. 4 as a scale only:
# its Nu, its z\* and its property laws are not printed.

# %%
print(" k_s*    m   Q (pymrm)        Q / Q_modal - 1")
for ks in S.C0.cont_ks:
    for m, er in zip(S.C0.cont_levels, B[f"cont_err_ks{ks}"]):
        print(f" {ks:6g} {m:3d}   {B[f'cont_Q_ks{ks}_m{m}']:.10f}   {er:+.3e}")
say("Error orders of Q over the pairs of $m$ = 1, 2, 4, 8 are <<o1:.3f>> to <<o2:.3f>>. The largest Richardson error "
    "against the modes for $m$ = 4, 8 is <<rg:.1e>>. At the outlet the finest-grid $W$ face value has largest error "
    "<<wm:.1e>> and orders <<w1:.3f>> to <<w2:.3f>>. The Q balance, an identity of the scheme, holds below 1e-10 "
    "(here <<cs:.1e>>). The count of axial gas-temperature decreases larger than $10^{-12}$ is <<nm:d>>.", o1=B["c8_order_min"], o2=B["c8_order_max"], rg=B["c8_rich_gap_max"],
    wm=B["c8_wmax"], w1=B["c8_worder_min"], w2=B["c8_worder_max"], cs=B["c9_cons_max"], nm=B["c8_nonmono"])
say("The paper reads Fig. 4 as \"low heat-transfer rates result in steep radial temperature gradients confined in a "
    "narrow region close to the external monolith wall\" (p. 2386). At the outlet (z\\* = 1, CHOSEN), the solid is "
    "within 1 % of $T^*_{ext} - 1$ of the inlet temperature beyond <<lw:.2f>> channel pitches from the wall, the "
    "gas beyond <<lt:.2f>> pitches.", lw=B["layer_1pct_W_outlet_in_pitches_fig4_Nu3"],
    lt=B["layer_1pct_T_outlet_in_pitches_fig4_Nu3"])
print("DIGITISED Fig. 4 W* minus the modal outlet W at constant properties (scale only, not claimed):")
for nu, (mean, mx) in B["fig4_dev"].items():
    print(f"  Nu {nu:5g}: mean {mean:+.3f}, largest |deviation| {mx:.3f}")
print(f"Bessel-mode truncation, {S.C0.n_modes} against {4 * S.C0.n_modes} modes (k_s* 5.4, 50, 1000 and Nu 0.3, 3, 30): "
      f"Q changes by less than 5e-9 (here {B['modal_truncation_Q']:.1e}); the outlet profiles W and T "
      f"(r* 0.7 to 1, z* 1) at k_s* 5.4 and 1000, Nu 3, by less than 1e-7 (here {B['modal_truncation_profiles']:.1e})")

# %%
rr = np.linspace(0.7, 1.0, 301)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
Wm, Tm = M.modal_profiles(EPS, KS4, NU, rr)
ax.plot(rr, Wm, "C0-", label="W*, Bessel modes (Nu 3, z* 1)")
ax.plot(rr, Tm, "C1--", label="T*, Bessel modes")
ax.plot(DATA["fig4"]["r_star"], DATA["fig4"]["W_star"], "k.", ms=2, label="Fig. 4 W* (DIGITISED, scale only)")
ax.axvline(1 - 2 * B["layer_1pct_W_outlet_in_pitches_fig4_Nu3"] / DS, color="grey", ls=":", lw=1)
ax.set(xlabel="$r^*$", ylabel="dimensionless temperature", title="Outlet profiles at the Fig. 4 groups")
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# ### R4: the Eq. 12 bias against a radial grid one channel ring wide
#
# Two numbers at each $k_s^*$, both re-solves of the converged continuum model at Fig. 3's groups:
# the **effect** of the bias, $Q(\text{Eq. 12})/Q(f_{cell}) - 1$, and the **ring gap** of the CHOSEN 20-ring
# surrogate, $Q/Q_{20} - 1$ with Eq. 12 in both. The surrogate isolates the mechanism the paper names (a grid step of
# one channel pitch); it is not the paper's discrete model. The pymrm solve of the surrogate (20 uniform radial
# cells, $n_z$ = 400, 800, 1600, Richardson in z) is checked against the semi-discrete route, exact in z.

# %%
print(" k_s*   effect min..max over Nu   ring gap (pymrm closure)   ring gap (two-point)")
for ks in (5.4, 50.0, 1000.0):
    g = lambda n: (100 * B[f"{n}_min_over_Nu_ks{ks}"], 100 * B[f"{n}_max_over_Nu_ks{ks}"])
    print(f" {ks:6g}   {g('eq12_effect_on_Q')[0]:6.3f} .. {g('eq12_effect_on_Q')[1]:6.3f} %"
          f"       {g('ring_gap_quadratic')[0]:7.3f} .. {g('ring_gap_quadratic')[1]:7.3f} %"
          f"        {g('ring_gap_two_point')[0]:7.3f} .. {g('ring_gap_two_point')[1]:7.3f} %")
print("extremes over Nu 0.3 to 30: the scan extreme refined by a bounded search in ln Nu between its neighbours "
      f"(minima at an end of the range in {9 - B['n_scan_min_interior']} of 9 series); maxima, with their Nu:")
for ks in (5.4, 50.0, 1000.0):
    print(f" {ks:6g}   " + "; ".join(
        f"{lab} {100 * B[f'{n}_sup_over_Nu_ks{ks}']:.3f} % (Nu {B[f'Nu_at_{n}_sup_ks{ks}']:.2f}, scan "
        f"{100 * B[f'{n}_max_over_Nu_ks{ks}']:.3f} %)" for lab, n in (
            ("effect", "eq12_effect_on_Q"), ("ring gap, pymrm", "ring_gap_quadratic"),
            ("ring gap, two-point", "ring_gap_two_point"))))
say("pymrm ring solve against the semi-discrete route: largest gap <<rg:.1e>>. "
    "**At $k_s^*$ 5.4 the ring gap exceeds the Eq. 12 effect for both closures at the sampled Nu values "
    "(smallest gap over largest effect, minus 1, using the searched extremes: <<m1:.3f>> and <<m2:.3f>>). At "
    "$k_s^*$ 1000 the opposite ordering holds at the sampled values (<<m3:.1f>> and <<m4:.1f>> from the searched "
    "extremes).** A numerical root search of gap minus effect over Nu in [0.3, 30] at both $k_s^*$ and both "
    "closures finds <<nf:d>> crossings. Grid error dominates at the low end, the conductivity bias at the high end, "
    "read from the two errors printed side by side above.", rg=B["c10_route_gap_max"], m1=B["c10_margin_searched_ks5.4_quadratic"],
    m2=B["c10_margin_searched_ks5.4_two_point"], m3=B["c10_margin_searched_ks1000_quadratic"],
    m4=B["c10_margin_searched_ks1000_two_point"], nf=B["c10_n_nu_flips"])
print("orders in z of the pymrm ring solves (n_z 400, 800, 1600; k_s* 5.4 and 1000):",
      ", ".join(f"{o:.3f}" for o in B["c10_z_orders"]))
say("**The order at $k_s^*$ 5.4 belongs to the length and flow rate of the paper's Figs. 3 and 4** ($L^*$ = 40, $Pe'$ = 202). At "
    "$L^*$ = <<l:.0f>> (CHOSEN) and Nu 3 the Eq. 12 effect is <<e:.2f>> % and the ring gap <<q:.2f>> % with the pymrm closure, so the "
    "order is reversed, and <<t:.2f>> % with the two-point closure, where it is not. The paper finds significant differences "
    "between its two models \"at low values of the parameters\" $k_s^*$, $1/Pe'$, $L^*$ and $1-\\epsilon$ (p. 2385).",
    l=S.LSTAR_LONG, e=100 * B["long_effect"], q=100 * B["long_gap_quadratic"], t=100 * B["long_gap_two_point"])
say("The paper finds that \"D\\*, T\\*ext, and Nu do not affect significantly the deviations between continuous and "
    "discrete models\" (p. 2385). The 20-ring surrogate is the page's construction, not that discrete model. At $k_s^*$ 5.4 the gap "
    "from using the 20-ring grid changes by a factor <<s1:.2f>> (pymrm closure) and <<s2:.2f>> (two-point) in the "
    "Nu 0.3 to 30 search (the 7-point scan gives <<t1:.2f>> and <<t2:.2f>>).",
    s1=B["nu_spread_quadratic_sup_ks5.4"], s2=B["nu_spread_two_point_sup_ks5.4"],
    t1=B["nu_spread_quadratic_ks5.4"], t2=B["nu_spread_two_point_ks5.4"])
_iv = B["c11_intervals"]
_held0 = " and ".join(f"the {({'quadratic': 'pymrm-closure', 'two_point': 'two-point'})[cl]} crossover at Nu {nu:g}"
                      for (cl, nu), k_ in _iv.items() if k_ == 0)
_ivs = sorted(set(_iv.values()))
_xs, _xc = B["ks_crossover_quadratic_min_over_Nu_scan"], B["ks_crossover_quadratic_min_cell"]
say("**The effect equals the ring gap at $k_s^*$ = <<x1:.2f>> (pymrm closure) and <<x2:.2f>> (two-point) for Nu 3; "
    "over Nu 0.3 to 30 the search finds crossovers from <<a1:.2f>> to <<a2:.2f>> and from <<b1:.2f>> to "
    "<<b2:.2f>> (lowest sampled at Nu 0.3, the lower end of the range). The highest crossovers found by bounded "
    "search occur at Nu <<na:.2f>> and <<nb:.2f>>, with 7-point scan highs of <<a3:.2f>> and <<b3:.2f>>.** The cell value between the 13 nodes comes from a cubic spline "
    "of $\\log(f_{12}/f_{cell})$ in $\\log k_s^*$, checked against a new cell solve at the midpoint of every one of "
    "its <<ni:d>> intervals: at most <<sc:.1e>> from the second interval up, inside the 1e-5 window fixed before the "
    "run, and <<sf:.2e>> in the first interval, which holds <<held>>: that window is MISSED there. The crossovers "
    "of the scan lie in the intervals <<ivs>> (counted from 0, each root's interval by `np.searchsorted` on the "
    "nodes). With the cell solved at the lowest pymrm-closure root instead of read from the spline, the crossover "
    "is <<xc:.4f>> instead of <<xs:.4f>> (relative <<dx:+.1e>>), <<same>> to two decimals.",
    x1=B["ks_crossover_eq12_effect_equals_ring_gap_quadratic_Nu3"],
    x2=B["ks_crossover_eq12_effect_equals_ring_gap_two_point_Nu3"],
    a1=B["ks_crossover_quadratic_inf_over_Nu"], a2=B["ks_crossover_quadratic_sup_over_Nu"],
    b1=B["ks_crossover_two_point_inf_over_Nu"], b2=B["ks_crossover_two_point_sup_over_Nu"],
    na=B["Nu_at_ks_crossover_quadratic_sup"], nb=B["Nu_at_ks_crossover_two_point_sup"],
    a3=B["ks_crossover_quadratic_max_over_Nu_scan"], b3=B["ks_crossover_two_point_max_over_Nu_scan"],
    ni=len(B["c11_spline_checks"]), sc=B["c11_spline_check"], sf=B["c11_spline_check_first"], held=_held0,
    ivs=", ".join(str(k_) for k_ in _ivs), xc=_xc, xs=_xs, dx=B["ks_crossover_quadratic_min_cell_shift"],
    same="the same" if f"{_xc:.2f}" == f"{_xs:.2f}" else "different")
print("Fig. 3 (DIGITISED, scale only) over the surrogate's gap at Nu 3, printed, not claimed; the read is good to about "
      f"{S.FIG3_READ_ERROR:g} points from k_s* 100 up and 0.3 points at 50:")
for ks, gd, r1, r2 in B["fig3_ratios"]:
    print(f"  k_s* {ks:5g}: Fig. 3 reads {100 * gd:5.2f} %; ratio to the pymrm-closure gap {r1:5.2f}, "
          f"to the two-point gap {r2:5.2f}")

# %%
ksp = np.geomspace(5.4, 1000.0, 25)
fcell_spl = S.fcell_spline(S.C0)
eff = np.array([S.effect_and_gaps(S.C0, k, NU, fcell_spl(k)) for k in ksp])
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.loglog(ksp, 100 * eff[:, 1], "C3-", label="Eq. 12 effect on Q")
ax.loglog(ksp, 100 * eff[:, 2], "C0-", label="20-ring gap, pymrm closure")
ax.loglog(ksp, 100 * eff[:, 3], "C0--", label="20-ring gap, two-point closure")
d3 = S.fig3_reads(DATA)
ax.loglog(d3["ks_star"], d3["gap_percent"], "k.", ms=2, label="Fig. 3 (DIGITISED, scale only)")
ax.set(xlabel="$k_s^*$", ylabel="relative difference of Q, %", title="Fig. 3 groups, Nu 3 (CHOSEN)")
ax.legend(fontsize=7)
plt.show()
_df = np.log(d3["gap_percent"].to_numpy() / 100) - np.interp(np.log(d3["ks_star"]), np.log(ksp), np.log(eff[:, 1]))
_i = np.flatnonzero(np.diff(np.sign(_df)))
assert len(_i) == 1, "the Fig. 3 reads cross the Eq. 12 effect once"
_x3 = float(d3["ks_star"].iloc[_i[0]])
say("The paper says that the difference of the two models decreases \"to negligible values\" "
    "when $k_s^*$, $1/Pe'$, $L^*$ and $1-\\epsilon$ all increase (p. 2385). The last read used "
    "of its Fig. 3 is <<g:.1f>> % at $k_s^*$ = <<k:.0f>>. The reads of Fig. 3 fall below the Eq. 12 effect at Nu 3 near $k_s^*$ = "
    "<<x:.0f>>, to the right of both surrogate crossovers at Nu 3 (<<a:.1f>> and <<b:.1f>>). This is a scale only, since the paper's Nu, its gas properties and its "
    "discrete model are not those of the page.", g=d3["gap_percent"].iloc[-1], k=d3["ks_star"].iloc[-1], x=_x3,
    a=B["ks_crossover_eq12_effect_equals_ring_gap_quadratic_Nu3"],
    b=B["ks_crossover_eq12_effect_equals_ring_gap_two_point_Nu3"])

# %% [markdown]
# ### R5: radial Jacobi collocation in $x = r^{*2}$, the page's implementation of the published radial approach
#
# The paper reports "six to nine collocation points were generally sufficient to achieve convergence" (p. 2385).

# %%
say("At the Fig. 4 point (Nu 3) the relative error of Q is <<n3:+.2f>> % with 3 points, <<n6:+.3f>> % with 6 and "
    "<<n9:+.4f>> % with 9 (Jacobi(1,0), CHOSEN; with Jacobi(0,0) <<n90:+.4f>> % at 9). Over the Nu scan the largest "
    "error is <<x6:.2f>> % with 6 points and <<x9:.3f>> % with 9, both at Nu <<nu6:g>>.",
    n3=100 * B["collocation_rel_err_Q_N3_jacobi10_fig4_Nu3"], n6=100 * B["collocation_rel_err_Q_N6_jacobi10_fig4_Nu3"],
    n9=100 * B["collocation_rel_err_Q_N9_jacobi10_fig4_Nu3"], n90=100 * B["collocation_rel_err_Q_N9_jacobi00_fig4_Nu3"],
    x6=100 * B["collocation_max_abs_rel_err_Q_N6_over_Nu_fig4"], x9=100 * B["collocation_max_abs_rel_err_Q_N9_over_Nu_fig4"],
    nu6=B["collocation_Nu_at_max_err_N6_fig4"])

# %% [markdown]
# ## Validation
#
# - The independent check table (numpy and scipy, not this page's code) agrees row by row before any claim.
# - Identities, labelled so: the limits of Eq. 12 (C1), Eq. 12 equal to the isothermal-planes construction (C2),
#   the duality of the 2-D cell (C4), the conservation of Q (C9), the flux balance of the cell.
# - The page checks the pymrm cell against an independent finite-element route (C3); the
#   pymrm continuum against Bessel modes (C8); the pymrm ring solve against the semi-discrete route (C10).
# - The break table below: a named defect injected through the configuration moves each non-structural claim, and
#   each row reruns its selected studies. A row that applies a defect to one route only says so in its label.
#   The outlet row reads the gas by linear extrapolation of the last two cells: with an outflow outlet the face
#   value is the last cell value, so reading the last cell centre would not change anything and could not move C9.
#   The 10-ring row halves the surrogate's ring count and moves the lowest crossovers
#   ($k_s^\ast$ at the smallest Nu).

# %%
pct = lambda k: 100 * B[k]
SPEC = [  # (claim name, result key, kind, options)
    ("c1_limits_dev", "c1_dev", "bound", dict(max=1e-9, basis="identity", note="Eq. 12 at eps 1e-12 and 1 - 1e-12")),
    ("c2_identity_dev", "c2_identity_dev", "bound", dict(max=1e-12, basis="identity", note="Eq. 12 = isothermal-planes bound")),
    ("c2_low_margin", "c2_low_margin", "bound", dict(min=0.0, basis="theory", note="f_low < f_cell, 9 points")),
    ("c2_up_margin", "c2_up_margin", "bound", dict(min=0.0, basis="theory", note="f_cell < Eq. 12, 9 points")),
    ("c3_order_min", "c3_order_min", "bound", dict(min=1.8, max=2.2, basis="theory", note="smallest cell order")),
    ("c3_order_max", "c3_order_max", "bound", dict(min=1.8, max=2.2, basis="theory", note="largest cell order")),
    ("c3_rich_gap_max", "c3_rich_gap_max", "bound", dict(max=2e-7, basis="chosen", note="pymrm vs FEM rows, 4 points")),
    ("c3_balance_m8", "c3_balance_m8", "bound", dict(max=1e-9, basis="theory", structural=True,
                                                     note="flux in = flux out, m = 2 to 8: round-off")),
    ("c3_balance_m16", "c3_balance_m16", "bound", dict(max=1e-8, basis="theory", structural=True,
                                                       note="flux in = flux out, m = 16: round-off")),
    ("c3_balance_over_roundoff", "c3_balance_over_roundoff", "bound",
     dict(max=1.0, basis="identity", structural=True,
          note="flux in = flux out (an identity of the scheme) to within its round-off scale eps sum|A||T|")),
    ("arith_mean_shift", "arith_mean_shift", "bound", dict(max=2e-7, basis="chosen", note="arithmetic face mean, Fig. 4 point")),
    ("c4_dev", "c4_dev", "bound", dict(max=1e-7, basis="identity", note="duality product of the cell")),
    ("bias_swapped_5p4", "bias_f_up_over_cell_swapped_fig4_point", "value", dict(rtol=1e-5)),
    ("c4_eq12_product_5p4", "duality_product_of_eq12_times_ks_ks5.4", "value", dict(rtol=1e-9)),
    ("c4_eq12_product_1000", "duality_product_of_eq12_times_ks_ks1000.0", "value", dict(rtol=1e-9)),
    ("c5_bias_max_1000", "bias_max_over_table1_eps_ks1000.0", "value", dict(rtol=1e-5)),
    ("c5_bias_max_5p4", "bias_max_over_table1_eps_ks5.4", "value", dict(rtol=1e-5)),
    ("c5_eps_at_max_1000", "eps_at_bias_max_ks1000.0", "value", dict(rtol=2e-3)),
    ("c5_eps_at_max_5p4", "eps_at_bias_max_ks5.4", "value", dict(rtol=2e-3)),
    ("c6_corner_035", "printed_0.35_upper_corner_over_f12_eps0.5_ksinf", "value", dict(rtol=1e-9)),
    ("c6_corner_0035", "printed_0.035_upper_corner_over_f12_eps0.9_ksinf", "value", dict(rtol=1e-9)),
    ("c6_margin", "c6_margin", "bound", dict(min=0.0, basis="chosen", note="both corners below the infimum")),
    ("f12_inf_0p5", "f12_eps0.5_ksinf", "value", dict(rtol=1e-9)),
    ("f12_inf_0p9", "f12_eps0.9_ksinf", "value", dict(rtol=1e-9)),
    ("eps_035", "eps_where_f12_inf_equals_0.035", "value", dict(rtol=1e-9)),
    ("win_055_lo", "ks_where_f12_eps0.9_equals_0.055_hi", "value", dict(rtol=1e-6)),
    ("win_055_hi", "ks_where_f12_eps0.9_equals_0.055_lo", "value", dict(rtol=1e-6)),
    ("win_037", "ks_where_f12_eps0.5_equals_0.37_hi", "value", dict(rtol=1e-6)),
    ("fig2_n", "fig2_n", "exact", dict(structural=True, note="reads in the file")),
    ("fig2_n_outside_frame", "fig2_n_outside_frame", "exact", dict(structural=True, note="reads outside the frame")),
    ("fig2_n_above", "fig2_n_above_0.0355", "exact", dict(structural=True, note="DIGITISED reads above 0.0355")),
    ("fig2_min_read", "fig2_min_read", "value", dict(rtol=1e-6)),
    ("fig2_n_within_read_error", "fig2_n_within_read_error", "exact",
     dict(note="DIGITISED reads within the reading error (3 px, 1.6 %) of Eq. 12")),
    ("fig2_n_within_line_width", "fig2_n_within_line_width", "exact", {}),
    ("fig2_over_eq12_min", "fig2_over_eq12_min", "value", dict(rtol=1e-6)),
    ("fig2_over_eq12_max", "fig2_over_eq12_max", "value", dict(rtol=1e-6)),
    ("c8_order_min", "c8_order_min", "bound", dict(min=1.8, max=2.2, basis="theory", note="Q error orders")),
    ("c8_order_max", "c8_order_max", "bound", dict(min=1.8, max=2.2, basis="theory", note="Q error orders")),
    ("c8_rich_gap_max", "c8_rich_gap_max", "bound", dict(max=1e-6, basis="chosen", note="Richardson(4,8) vs modes")),
    ("c8_wmax", "c8_wmax", "bound", dict(max=5e-5, basis="chosen", note="outlet W error at m = 8")),
    ("c8_worder_min", "c8_worder_min", "bound", dict(min=1.8, max=2.2, basis="theory", note="outlet W orders")),
    ("c8_worder_max", "c8_worder_max", "bound", dict(min=1.8, max=2.2, basis="theory", note="outlet W orders")),
    ("c8_nonmono", "c8_nonmono", "exact", dict(structural=True, note="a count; asserted 0 at baseline")),
    ("c9_cons_max", "c9_cons_max", "bound", dict(max=1e-10, basis="identity", note="Q from faces = from wall flux")),
    ("newton_its_max", "newton_its_max", "exact", dict(structural=True, note="a count of iterations")),
    ("c10_route_gap_max", "c10_route_gap_max", "bound", dict(max=1e-8, basis="chosen", note="pymrm ring vs semi-discrete")),
    ("c10_margin_min", "c10_margin_min", "bound", dict(min=0.0, basis="chosen", note="both orderings, both closures")),
    ("c10_n_nu_flips", "c10_n_nu_flips", "exact", {}),
    ("c10_margin_searched_min", "c10_margin_searched_min", "bound",
     dict(min=0.0, basis="chosen", note="both orderings, both closures, from the searched extremes over Nu")),
    ("long_effect", "long_effect", "value", dict(rtol=1e-5)),
    ("long_gap_quadratic", "long_gap_quadratic", "value", dict(rtol=1e-5)),
    ("long_gap_two_point", "long_gap_two_point", "value", dict(rtol=1e-5)),
    ("nu_spread_q_5p4", "nu_spread_quadratic_ks5.4", "value", dict(rtol=1e-5)),
    ("nu_spread_2_5p4", "nu_spread_two_point_ks5.4", "value", dict(rtol=1e-5)),
    ("nu_spread_q_sup_5p4", "nu_spread_quadratic_sup_ks5.4", "value", dict(rtol=1e-5)),
    ("nu_spread_2_sup_5p4", "nu_spread_two_point_sup_ks5.4", "value", dict(rtol=1e-5)),
    ("modal_truncation_Q", "modal_truncation_Q", "bound",
     dict(max=5e-9, basis="chosen", note="Q with 4000 against 16000 Bessel modes, 9 (k_s*, Nu) points")),
    ("modal_truncation_profiles", "modal_truncation_profiles", "bound",
     dict(max=1e-7, basis="chosen", note="outlet W and T with 4000 against 16000 Bessel modes")),
    ("c11_spline_check", "c11_spline_check", "bound", dict(max=1e-5, basis="chosen",
                                                           note="spline midpoints of intervals 1 to 11")),
    ("c11_spline_check_first", "c11_spline_check_first", "value", dict(rtol=0.05)),
    ("x_q_nu3", "ks_crossover_eq12_effect_equals_ring_gap_quadratic_Nu3", "value", dict(rtol=1e-4)),
    ("x_2_nu3", "ks_crossover_eq12_effect_equals_ring_gap_two_point_Nu3", "value", dict(rtol=1e-4)),
    ("x_q_min", "ks_crossover_quadratic_min_over_Nu_scan", "value", dict(rtol=1e-4)),
    ("x_q_max", "ks_crossover_quadratic_max_over_Nu_scan", "value", dict(rtol=1e-4)),
    ("x_2_min", "ks_crossover_two_point_min_over_Nu_scan", "value", dict(rtol=1e-4)),
    ("x_2_max", "ks_crossover_two_point_max_over_Nu_scan", "value", dict(rtol=1e-4)),
    ("x_q_sup", "ks_crossover_quadratic_sup_over_Nu", "value", dict(rtol=1e-4)),
    ("x_2_sup", "ks_crossover_two_point_sup_over_Nu", "value", dict(rtol=1e-4)),
    ("x_q_min_cell", "ks_crossover_quadratic_min_cell", "value", dict(rtol=1e-4)),
    ("x_q_min_cell_shift", "ks_crossover_quadratic_min_cell_shift", "value", dict(rtol=0.05)),
    ("layer_W", "layer_1pct_W_outlet_in_pitches_fig4_Nu3", "value", dict(rtol=1e-6)),
    ("layer_T", "layer_1pct_T_outlet_in_pitches_fig4_Nu3", "value", dict(rtol=1e-6)),
    ("coll_n3", "collocation_rel_err_Q_N3_jacobi10_fig4_Nu3", "value", dict(rtol=1e-4)),
    ("coll_n6", "collocation_rel_err_Q_N6_jacobi10_fig4_Nu3", "value", dict(rtol=1e-3)),
    ("coll_n9", "collocation_rel_err_Q_N9_jacobi10_fig4_Nu3", "value", dict(rtol=1e-2)),
    ("coll_n9_00", "collocation_rel_err_Q_N9_jacobi00_fig4_Nu3", "value", dict(rtol=1e-2)),
    ("coll_max6", "collocation_max_abs_rel_err_Q_N6_over_Nu_fig4", "value", dict(rtol=1e-4)),
    ("coll_max9", "collocation_max_abs_rel_err_Q_N9_over_Nu_fig4", "value", dict(rtol=1e-3)),
]
for e in (5, 6, 7, 8, 9):
    SPEC.append((f"c7_eps0p{e}", f"f12_ks50_over_ksinf_minus1_eps0.{e}", "value", dict(rtol=1e-9)))
for e, k in S.POINTS:
    tag = f"{e}_{k:g}".replace(".", "p")
    SPEC.append((f"bias_{tag}", f"bias_f12_over_fcell_minus1_eps{e}_ks{k}", "value", dict(rtol=1e-5)))
for ks in (5.4, 50.0, 1000.0):
    tag = f"{ks:g}".replace(".", "p")
    for n in ("eq12_effect_on_Q", "ring_gap_quadratic", "ring_gap_two_point"):
        for mm in ("min", "max", "sup"):
            SPEC.append((f"{n}_{mm}_{tag}", f"{n}_{mm}_over_Nu_ks{ks}", "value", dict(rtol=1e-5)))


def register(name, key, kind, opt):
    x = B[key]
    if kind == "value":
        claims.value(name, float(x), **opt)
    elif kind == "bound":
        claims.bound(name, float(x), **opt)
    else:
        claims.exact(name, int(x) if float(x).is_integer() else float(x), **opt)


for spec in SPEC:
    register(*spec)
claims.exact("c5_n_increasing", B["c5_n_increasing"], note="intervals of the 13 nodes on which the bias grows (of 12)")

ROWS = [  # (label, configuration, studies rerun)
    ("Eq. 11 with R2 for R2/2", replace(S.C0, r2_div=1.0), ("eq12", "cell", "sup", "scan")),
    ("Eq. 11 without the gas resistance R3", replace(S.C0, kg_term=0.0), ("eq12",)),
    ("Fig. 2 read with a horizontal axis", replace(S.C0, fig_level=True), ("eq12",)),
    ("cell materials swapped (frame gas, core solid)", replace(S.C0, cell_swap=True), ("cell",)),
    ("cell on a uniform grid (p = 1)", replace(S.C0, cell_p=1.0), ("cell_ladder",)),
    ("cell half wall (1 - eps)/2 for (1 - sqrt(eps))/2", replace(S.C0, cell_wall="linear"), ("cell", "cell_ladder")),
    ("Eq. 12 in the duality product", replace(S.C0, duality="eq12"), ("cell",)),
    ("gas limiter zero (first-order upwind)", replace(S.C0, limiter="upwind", cont_ks=(5.4,)), ("continuum",)),
    ("pymrm continuum only: k_as = k_s", replace(S.C0, pymrm_kz_factor=1.0, cont_ks=(5.4,), cont_levels=(4, 8)),
     ("continuum",)),
    ("pymrm continuum only: nu = 0 (slab)", replace(S.C0, pymrm_nu_r=0, cont_ks=(5.4,), cont_levels=(4, 8)),
     ("continuum",)),
    ("outlet read by linear extrapolation of the last two cells",
     replace(S.C0, outlet_read="extrapolated", cont_ks=(5.4,), cont_levels=(1, 2, 4)), ("continuum",)),
    ("pymrm ring route only: k_as = k_s", replace(S.C0, ring_pymrm_kz_factor=1.0), ("ring",)),
    ("40 rings (D*, not D*/2)", replace(S.C0, n_rings=40, cross_nus=(3.0,)), ("scan", "crossover")),
    ("k_as = k_s in every modal and ring route", replace(S.C0, kz_factor=1.0), ("scan",)),
    ("linear interpolation between the spline nodes", replace(S.C0, spline="linear", cross_nus=()), ("crossover",)),
    ("10 rings (D*/4, not D*/2)", replace(S.C0, n_rings=10), ("crossover",)),
    ("Eq. 2 without its factor 4 (kr = k_rs*/D*^2)", replace(S.C0, kr_factor=1.0), ("layer",)),
    ("slab Laplacian in the collocation (4 x u'' + 2 u')", replace(S.C0, laplacian="slab"), ("collocation",)),
    ("250 Bessel modes (not 4000)", replace(S.C0, n_modes=250), ("truncation", "layer", "collocation")),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Rb = S.run(cfg, DATA, CVROWS, only)
    for name, key, kind, opt in SPEC + [("c5_n_increasing", "c5_n_increasing", "exact", {})]:
        if opt.get("structural") or key not in Rb:
            continue
        x_ = Rb[key]
        if not np.isfinite(x_):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<62} {'claims failed':>13}")
for r_, _, _ in ROWS:
    print(f"{r_[:62]:<62} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("structural claims (no row can move them): the numbers of DIGITISED Fig. 2 reads in the file, outside the frame and above 0.0355, "
      "the non-monotone gas cells (asserted 0), the Newton count, and the flux balance of the cell (an identity of "
      "the scheme, at round-off)")
print(f"\nrun time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That it reproduces Fig. 3, the paper's discrete model or that model's error:
# the 20-ring surrogate is this page's construction. That Nu = 3 or z\* = 1 are the paper's values. That the paper
# calls Eq. 12 exact: it says Eq. 12 "is derived" (p. 2384) and calls it "physically consistent" (p. 2386), and Eq. 12 is that, a bound with the right
# limits. That 0.055 or 0.37 are what the authors meant. Anything about Eq. 13 or about temperature-dependent
# properties. That the high-$k_s^*$ tail of Fig. 3 measures the bias of Eq. 12.

# %% [markdown]
# ## What pymrm adds
#
# Two solves the paper does not make. The conduction problem of the unit cell with its conductivity jump, on a
# graded 2-D grid with harmonic face conductivities (`construct_grad`, `construct_div`,
# `construct_coefficient_matrix`), which measures how far Eq. 12, an upper bound by the argument in R2, lies above the
# exact cell. And the
# two-phase continuum model on $(z, r)$ as one monolithic Newton system (`ConvFluxTVD` for the gas, `newton` on the
# exact Jacobian), from which the effect of the bias and the cost of a one-ring grid are re-solves of the same
# model. The Bessel-mode route used here relies on the linear constant-coefficient model, so the derivation does
# not cover the paper's temperature-dependent air properties (assumption 8). This page does not solve that case.

# %% [markdown]
# ## Reuse
#
# - `model.eq12(eps, ks)`, `model.f_up`, `model.f_low` give Eq. 12 and the two bounds.
#   `model.UnitCell(eps, m).solve(kf, kc)` computes the square-cell conductivity on a grid (change the geometry in `cell_faces` and the material map in `solve` for another
#   cell, for example a washcoat layer; pass a new length through `_cell_operators`, whose grid is cached on its
#   arguments).
# - `model.Continuum(eps, ks, nu, nz, nr, f=...)`: the two-phase continuum with any $k_{rs}/k_s$. $Pe'$, $L^*$, $D^*$ and
#   $T^*_{ext}$ are the module constants `PE0`, `LSTAR`, `DSTAR` and `TEXT`; set them first for another honeycomb. It is
#   a linear heat-transfer model. A reacting monolith also needs a reactant balance as a third field, since heat terms
#   alone put no limit on the heat released, and a new factorisation in every Newton step: `solve` factorises once, so
#   write the residual of the three fields and call `newton` on it with its default solver (`solver="splu"`, as in
#   `solve`, takes a ready factorisation). Newton can still fail when the reaction ignites. This page does not solve
#   that case.
# - `model.modal_q`, `model.ring_q`, `model.collocation_q`: exact and semi-discrete references for linear cases.
# - Related: `I1.3` (one channel, 1-D against 2-D, the channel Nu), `I1.2` (light-off in a monolith),
#   `A3.12` (effective conductivity of packed beds), `A3.15` (Graetz-Nusselt in a round tube; this model needs the Nu of
#   a square channel as input).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

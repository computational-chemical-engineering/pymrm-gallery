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
# title: "Dixon and Cresswell (1979): which effective parameter carries the contact between solid and wall in a packed bed"
# description: "The two-phase bed behind the formulas of Dixon and Cresswell, solved in full on pymrm: at Re = 50 to 1000 the contact between solid and wall shows up in the apparent wall Biot number, while the formulas put it into the radial Peclet number."
# categories: [sec:A, struct:S6, struct:S7, tier:T1, data:tier2]
# date: 2026-12-22
# ---
#
# # Dixon and Cresswell (1979): which effective parameter carries the contact between solid and wall in a packed bed
#
# **Catalog ID:** `A3.11` · **Structures:** `S6`, `S7` · **Tier:** T1
#
# A wall-heated packed bed is usually described with two numbers: an effective radial conductivity, written as a
# radial Peclet number (at a given flow, large when the bed conducts badly), and an apparent wall heat transfer
# coefficient, written as a wall Biot number (large when the wall resists little compared with the bed). Dixon and Cresswell derive both from a two-phase model, in which
# fluid and solid each have a temperature, a conductivity and a wall coefficient. They solve the two-phase
# bed and the one-phase bed with one radial collocation point and match the two solutions. This page solves the
# two-phase bed in full and asks which effective parameters it has.
#
# **In the two-phase bed at Re = 50 to 1000 the contact between the solid and the wall shows up in the apparent wall
# Biot number and hardly in the effective radial Peclet number. In the paper's formulas the Biot number is fixed and the
# contact enters through the radial Peclet number. The radial Peclet numbers that the paper fitted to its measurements
# (Fig. 5) lie with the formulas; the solid/wall coefficient was not measured, so they do not show which parameter
# carries the contact.** In terms of the wall coefficient $h_{w,eff} = Bi\,k_{r,eff}/R$ the formulas are not blind to the
# contact: it changes $h_{w,eff}$ as much as $k_{r,eff}$, while in the full bed $h_{w,eff}$ follows $Bi$ (numbers at the
# start of the Results).
#
# This is a result about the two-phase continuum model with these inputs, not about real beds.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A3.11-dixon-cresswell-effective-parameters"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_convflux_upwind,
# construct_coefficient_matrix, compute_boundary_values, checks.observed_orders and checks.find_roots.
# scipy: the sparse solve, the fits and the Bessel functions.
import contextlib
import io
import re
import time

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


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# The one-phase ("pseudohomogeneous") model needs an effective radial conductivity $k_{r,eff}$ and an
# apparent wall coefficient $h_{w,eff}$; `D1.1` takes both as given numbers. Dixon and Cresswell want to
# predict them from "a two-phase continuum model containing the essential underlying and independently
# measurable heat transfer processes" (p. 663). Two of their conclusions are tested here:
#
# - the wall coefficient, written as a Biot number, should have "a unique relationship with Reynolds number",
#   "independent of particle size or conductivity" (p. 664), because the apparent Biot number equals that of
#   the fluid;
# - the effective radial conductivity then follows from the two phases, the exchange between them and the contact
#   of each with the wall (their Eq. 24).
#
# The paper is open about the approximation. It avoids matching the first terms of the exact series, which it calls
# "in itself, an approximate procedure" (p. 665), derives approximate solutions of both models instead, and
# says that the resulting relations "must ultimately stand or fall by their agreement with reliable
# experimental data" (pp. 674-675). Its Appendix compares the collocation with the exact solution for the **one-phase** bed
# (Fig. A1) and the perturbation with the exact solution of the **collocated** two-phase bed (Fig. A2). The two-phase bed without
# radial collocation is not among those comparisons, and that is the case of this page.
#
# The two-phase model is, in the paper's words, "similar to that described by Olbrich (1970) but generalized to include
# axial conduction", and Olbrich "obtained an exact analytical solution of the two-phase model by neglecting axial
# conduction terms in both phases" (p. 665). That work was not consulted, so the page cannot say how far its deep-bed
# mode repeats it.

# %% [markdown]
# ## The published model
#
# With $x = z/R$, $y = r/R$ and temperatures $(T-T_o)/(T_w-T_o)$, fluid $T$ and solid $t$ obey (Eqs. 1 to 11,
# dimensionless A1 to A7)
#
# $$\frac{\partial T}{\partial x} = \frac{1}{Pe'_{RF}}\left(\frac{\partial^2 T}{\partial y^2} +
#   \frac1y\frac{\partial T}{\partial y}\right) + \frac{1}{Pe'_{AF}}\frac{\partial^2 T}{\partial x^2}
#   - \frac{N_F}{Pe'_{RF}}(T-t),$$
# $$0 = \frac{\partial^2 t}{\partial y^2} + \frac1y\frac{\partial t}{\partial y}
#   + K\frac{\partial^2 t}{\partial x^2} + N_S(T-t),$$
#
# on an infinite tube whose wall is at $T_o$ for $x<0$ and at $T_w$ for $x>0$. With $H$ the unit step, at the wall
# $\partial T/\partial y + Bi_f T = Bi_f H(x)$ and $\partial t/\partial y + Bi_s t = Bi_s H(x)$.
# The one-phase bed (Eqs. 13 to 20) has one temperature with $Pe'_R$, $Pe'_A$ and $Bi$.
#
# | symbol | meaning | in `model.py` |
# |---|---|---|
# | $Pe'_{RF}, Pe'_{AF}$ | $Gc_pR/k_{rf}$, $Gc_pR/k_{af}$, fluid phase | `PeRF`, `PeAF` |
# | $Bi_f, Bi_s$ | $h_{wf}R/k_{rf}$, $h_{ws}R/k_{rs}$, wall to fluid and wall to solid | `Bif`, `Bis` |
# | $N_S, N_F$ | $aR^2h/k_{rs}$, $aR^2h/k_{rf}$, exchange between the phases | `NS`, `NF` |
# | $K$ | $k_{as}/k_{rs}$ | `K` |
# | $Pe'_R, Pe'_A, Bi$ | effective parameters of the one-phase bed | `PeR`, `PeA`, `Bi` |
#
# A prime means "based on $R$"; without it the length is $d_p$. All conductivities are per total area, void and
# solid together (p. 671).
#
# **One collocation point.** With one point at $y_1 = 1/\sqrt2$ and the wall (A8, A9), the radial heat loss
# of a phase is $8Bi/(Bi+4)$ times the temperature difference at that point. A perturbation in $K/8$ then gives one exponential in
# $x$, and matching with the one-phase bed treated in the same way gives the paper's result (p. 666):
#
# $$Bi = Bi_f \quad (22), \qquad \frac{1}{Pe_A} = \frac{1}{Pe_{AF}} + \frac{k_{as}/k_g}
#   {Re\,Pr\,\{1 + \frac{1}{N_S}\frac{8Bi_s}{Bi_s+4}\}^2} \quad (23),$$
# $$\frac{1}{Pe_R} = \frac{1}{Pe_{RF}} + \frac{k_{rs}/k_g}{Re\,Pr}\;
#   \frac{(Bi_f+4)/Bi_f}{8/N_S + (Bi_s+4)/Bi_s} \quad (24).$$
#
# For $N_S \to \infty$ with $Bi_s \to Bi_f$ the last one becomes the sum of two parallel conductivities,
# $1/Pe_R = 1/Pe_{RF} + (k_{rs}/k_g)/(Re\,Pr)$ (44).
#
# **What the page adds (not in the paper).** (a) Deep in the bed the fluid profile is one mode,
# $1 - T \propto \phi(y)e^{-\mu x}$, a sum of two Bessel functions. (b) If $Bi_s = Bi_f$, that mode is
# $J_0(\lambda_1 y)$ in both phases, so Eq. 22 holds exactly there and $Pe'_R$ has a closed form. (c) The
# apparent parameters of the full bed are defined by a fit, below.

# %% [markdown]
# ## Parameters and assumptions
#
# **Worked case (1)** of the Appendix ($Re = 50$, $k_{rs}/k_g = 18$, $d_t/d_p = 7.5$, $Bi_s = \infty$; p. 675) is
# printed with every group, so the main result needs no correlation. The authors chose this packing because they
# "anticipate worst case conditions regarding accuracy when $N_S$ is small" (p. 675, said of the perturbation); in the scan of
# eight conditions below it has the largest factor on $Bi$. **Case (2)** ($Re = 1$) is printed without its
# groups: the page takes Eqs. 26, 28 and 31, $K = 1$ and $N_S = 10.16 - 8$ from the printed polynomial.
#
# **Correlations** for the other beds (pp. 667-669): Eqs. 26 (with $Pe_{RF}(\infty) = 10$), 28, 29, 30, 31, 36 and 43,
# with $Pr = 0.72$. The paper's recommended solid/wall Biot number is infinite: "we recommend that this
# limiting value of $Bi_s$ be used in computing $Pe_R$" (p. 670). Its estimate $Bi_s = 2.12 R/d_p$ (Eq. 34) is called "a lower bound" (p. 668).
# The relations are for steady state: the authors' reply to Vortmeyer and Berninger (Cresswell and Dixon 1982, p. 511) says that
# the case they considered "was that of *steady state* heat transfer in a packed tubular bed with heat exchange at the wall" and that the
# optimal relations between the effective parameters and those of the two-phase model "are *quite* different" for the transient adiabatic bed.
# The same reply says that Dixon (1980, a meeting paper, not consulted) "has provided a numerical comparison of the one-phase and
# two-phase models and presented experimental data tending to confirm the validity of the parameter relations" (p. 513).
#
# **CHOSEN by the page** (the paper does not print them):
#
# - *The apparent parameters.* $Bi$ and $Pe'_R$ of the full bed are those of the exact one-phase bed whose
#   profile at one depth is closest to the **fluid** profile, in least squares with weights $y\,dy$, with $Pe'_A$ held at
#   Eq. 23. (The paper also matches the fluid, p. 666.) Deep in the bed the same fit is made to the slowest
#   mode. Other weights, other $Pe'_A$ and the ratio rule of Eq. 49 are rerun below.
# - *The depth.* 10 particle diameters, the depth at which the paper judges its collocation (Fig. A1).
# - *The beds of Fig. 5 and Table 1.* Voidage 0.4, $k_p/k_g$ from Eq. 25 used backwards, Eq. 31 for the
#   wall, Eq. 30 also at $Re < 100$ and $d_t/d_p < 8$, outside its printed range (also in the eight conditions). Ten readings of these choices are scored.
# - *Thresholds and scan ranges,* stated where they are used.

# %%
case1, pe24 = M.CASE1, M.relations(M.CASE1)
print("case (1), printed:", {k: v for k, v in case1.items()})
print(f"  Eqs. 22-24: Bi = {pe24[2]}, Pe'_A = {pe24[1]:.4f}, Pe'_R = {pe24[0]:.4f};  Eq. 44: Pe'_R = {M.parallel_sum(case1):.4f}")
g50 = M.groups(50, 18.0, 7.5)
print("  the same groups from the correlations:", {k: round(float(v), 3) for k, v in g50.items()})
print("case (2), page's groups:", {k: round(float(v), 3) for k, v in M.case2().items()})
_wl = 1 / np.sqrt(case1["NF"] + case1["NS"])
print(f"width of the wall layer of the model, (N_F + N_S)^(-1/2) = {_wl:.3f} R = {_wl * 3.75:.2f} d_p")

# %% [markdown]
# ## The data
#
# - **Table 1 (p. 671), printed:** 11 runs with wall, axis and mean exit temperature, and the wall Biot number
#   by two reductions.
# - **Fig. 5 (p. 669), DIGITISED:** 22 radial Peclet numbers $Pe_R$ that the paper fitted to its temperature profiles, read to about 0.03; the ends of their 95 % confidence intervals, read to
#   about 0.03 (at five symbols one end is hidden by a drawn curve); and the two drawn curves of Eq. 24.
# - **Check values:** computed by an independent script, not by the page.
#
# The other measurements in the paper are in figures that this page does not digitise. Four bear on the formulas. Fig. 2 compares
# Eq. 37, which rests on $Bi = Bi_f$, with measured Biot numbers (R7). Fig. 3 replots data of Fig. 2 as Nusselt numbers against
# Eq. 39, which combines Eqs. 22 and 24 (p. 668). Fig. 6 compares the limit of Eq. 23 for large $d_t/d_p$ with axial Peclet
# numbers (p. 670). Fig. 4 compares Eq. 24 with the metallic packings of Gunn and Khalid
# ($d_t/d_p$ 13.6 to 14.9): the paper finds that the prediction "lies within the data", which "appear to have a greater slope" (p. 670).

# %%
_f5 = load_data("dixon-1979-fig5-symbols.csv", page=PAGE)
_ci = load_data("dixon-1979-fig5-intervals.csv", page=PAGE)
assert (_ci[["dp_mm", "krs_over_kg", "Re"]].values == _f5[["dp_mm", "krs_over_kg", "Re"]].values).all(), "rows of Fig. 5 differ"
_t1 = load_data("dixon-1979-table1.csv", page=PAGE, dtype=str)
_cu = load_data("dixon-1979-fig5-eq24-curves.csv", page=PAGE)
_cols = dict(dp="dp_mm", Re="Re", L="bed_depth_mm", Tw="T_w", Tbc="T_bc_L", Tb="T_b_L", ratio="ratio", lambda1="lambda_1",
             Bi_YW="Bi_YW", Bi_NLLS="Bi_NLLS")
DATA = dict(fig5=[(float(r.dp_mm), float(r.krs_over_kg), float(r.Re), float(r.Pe_R)) for r in _f5.itertuples()],
            bars=[(float(r.Pe_R_low), float(r.Pe_R_high)) for r in _ci.itertuples()],
            table1=[{k: float(r[c]) for k, c in _cols.items()} for _, r in _t1.iterrows()])
for f in ("dixon-1979-table1.csv", "dixon-1979-fig5-symbols.csv", "dixon-1979-fig5-intervals.csv",
          "dixon-1979-fig5-eq24-curves.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print(len(DATA["table1"]), "runs;", len(DATA["fig5"]), "symbols;", len(_cu), "points on the drawn curves")

# %% [markdown]
# ## PyMRM implementation
#
# pymrm solves the full two-phase field. `TwoPhaseBed` holds both temperatures in one array `(n_x, n_y, 2)`:
#
# - `construct_grad` and `construct_div` in $x$ (`nu = 0`) and $y$ (`nu = 1`, a cylinder), with a different
#   conductivity per field through `construct_coefficient_matrix`;
# - `construct_convflux_upwind` for the flow, which acts on the fluid only. Adding $v\,(x_f - x_c)\,\partial T/\partial x$ to the
#   upwind flux turns it into linear interpolation, which is second order;
# - the wall condition as one dictionary with an entry per field and a right side that steps at the face
#   $x = 0$. An infinite $Bi_s$ is a Dirichlet condition for the solid only;
# - the exchange as a 2 x 2 block per cell. The problem is linear: one sparse solve.
#
# The grid runs from $x = -4$ to 8 (14 for the runs of Table 1), graded towards $x = 0$ (ratio 20) and towards
# the wall (ratio 6), because the model has a thin layer there. With the outlet at 8, grid $m$ has $42m \times 15m$ cells: $m = 8$ for case (1), $m = 4$ for the runs.
#
# `SpectralBed` is the second route: collocation in $y^2$ with exact exponentials in $x$ on the infinite bed.
# With one point it is the paper's collocated bed. The scans over many beds use it, after the comparison with pymrm.
#
# Every row of the check table must agree within its tolerance before the first result.

# %%
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(M.C0, (name,), DATA))
    TIMES[name] = time.time() - _s
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(B), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol")
assert B["c1_rounded"] == 6 and 1.85 <= B["c6_order_min"] and B["c6_gap"] < 5e-5 and B["c7_Bi_off"] < 0.01, "stop rule"
assert B["runs_Bi_gap"] < 5e-3, "stop rule: finite volumes and collocation differ"
_bed = B["beds"][8]
print("grid m = 8:", _bed.shape, "cells and fields; innermost and outermost cell in y:",
      f"{_bed.y_f[1]:.4f}, {1 - _bed.y_f[-2]:.4f}")

# %% [markdown]
# ## Results
#
# ### The message in numbers

# %%
_d, _fit = B["deep"], B["fits"]
say("**In the two-phase bed at $Re$ = 50 to 1000 the contact between the solid and the wall shows up in the apparent wall Biot number and hardly in the effective radial Peclet number. "
    "In the paper's formulas the Biot number is fixed and the contact enters through the radial Peclet number. At the paper's case (1) ($Re$ = 50), when the solid/wall Biot number goes from the paper's lower bound, <<g:.2f>>, to infinity, "
    "the deep bed's wall Biot number changes by a factor <<b:.2f>> and its radial Peclet number by <<p:.3f>>; in the formulas the first is fixed and the second changes by <<q:.2f>>. "
    "The radial Peclet numbers that the paper fitted to its measurements (Fig. 5) lie with the formulas (with an infinite solid/wall Biot number Eq. 24 is off by a mean factor of <<f:.3f>> "
    "and the deep two-phase bed by <<h:.3f>>; with the paper's lower bound, Eq. 34, by <<f34:.3f>> and <<h34:.3f>>); the solid/wall coefficient was not measured, so they do not show which parameter carries the contact.**",
    g=M.C0.low_bis, b=B["bound_Bi"], p=B["bound_PeR"], q=B["bound_PeR24"], f=B["c12_eq24"], h=B["c12_full"], f34=B["read_24_max"], h34=B["read_full_max"])
say("In terms of the wall coefficient $h_{w,eff} = Bi\\,k_{r,eff}/R$ the formulas are not blind to the contact: in case (1) it changes $h_{w,eff}$ by <<q:.2f>>, like $k_{r,eff}$ "
    "(the paper says that its Nusselt number, Eq. 39, depends on the solid/wall coefficient, p. 669), against <<h:.2f>> for the full bed.", q=B["bound_PeR24"], h=B["bound_hw"])
say("At 10 particle diameters with an infinite solid/wall Biot number the full bed's wall Biot number is <<bi:.1f>> (area weights) against 3.97 for the fluid, "
    "and its radial Peclet number is <<p1:.2f>> to <<p2:.2f>> times Eq. 24 over three weightings. The paper prints the range 0.7 to 1.2 for the measured group $Bi\\,d_p/R$ at $Re$ 40 to 400 (p. 671). "
    "Eq. 36 lies in it at <<n:d>> of 3 Reynolds numbers. With an infinite solid/wall Biot number the deep full bed lies in it at <<k:d>> of <<m:d>> values. With the paper's lower bound, Eq. 34, "
    "it has <<l34:.2f>> to <<h34:.2f>> at $Re$ 50 to 400. It lies in the range for <<i4:d>> of 6 packings at $Re$ = 400, for about half of them at $Re$ = 200 and for <<i1:d>> of 6 at $Re$ = 100. "
    "Of the <<nb:d>> confidence intervals of Fig. 5 with two readable ends, <<ba:d>> hold Eq. 24 and <<bb:d>> hold the deep full bed. "
    "A wider range of the solid/wall Biot number and the decay rate along the bed follow.",
    bi=B["c8_Bi"], p1=B["c8_PeR_min"], p2=B["c8_PeR_max"], n=B["unique_eq36_inside"], k=B["unique_full_inside"], m=B["unique_n"],
    l34=B["unique34_low"], h34=B["unique34_high"], i4=B["unique34_in_400"], i1=B["unique34_in_100"], nb=B["bars_read"], ba=B["bars_eq24"], bb=B["bars_full"])
say("**A wider range.** From $Bi_s$ = 2, which is below the paper's lower bound, to infinity the factors (largest value over the smallest) are <<b:.2f>> for the full bed's $Bi$, <<p:.3f>> for its $Pe'_R$ and "
    "<<q:.2f>> for Eq. 24. At $Bi_s = \\infty$ the decay rate of the formulas is <<mu:.3f>> times that of the full bed. **Depth.** The factor on $Bi$ depends on the depth: with infinite $Bi_s$ it is "
    "<<n1:.1f>> to <<n2:.1f>> at 3.8 $d_p$, <<b1:.1f>> to <<b2:.1f>> at 10 $d_p$ over three weightings and <<bd:.1f>> far downstream (least squares; <<bdr:.1f>> by the ratio rule), and one fit "
    "over the depths $x$ = 0.1 to 5 gives <<j:.2f>>. The factor on $Pe'_R$ is <<r1:.2f>> to <<r2:.2f>> at 3.8 $d_p$ and <<pd:.2f>> far downstream. The split stays, its size does not.",
    b=B["c9_Bi"], p=B["c9_PeR"], q=B["c9_eq24"], mu=B["c10_pair"], n1=B["d4_Bi_min"], n2=B["d4_Bi_max"], b1=B["c8_Bi_min"], b2=B["c8_Bi_max"],
    bd=B["deep_Bi_ratio"], bdr=B["deep_Bi_ratio_rule"], j=B["joint_entry_Bi"], r1=B["d4_PeR_min"], r2=B["d4_PeR_max"], pd=B["deep_PeR_ratio"])
say("**Scope.** These factors are for case (1), $Re$ = 50 on the packing that the paper chose as a worst case for its perturbation (p. 675). At eight conditions chosen by the page ($Re$ 50 to 1000, $k_{rs}/k_g$ 7 to 18, $d_t/d_p$ 5 to 12; "
    "deep bed, $Bi_s = \\infty$; Eq. 30 is used at all of them, also outside its printed range) the full bed has <<a:.2f>> to <<b:.2f>> times $Bi_f$ and <<c:.2f>> to <<d:.2f>> times Eq. 24. "
    "For case (1) the verdict also needs a solid that touches the wall well enough: far downstream the full bed is within 10 % of Eq. 22 below $Bi_s$ = <<e:.2f>> "
    "and within 10 % of Eq. 24 below <<f:.2f>> (down to $Bi_s = Bi_f$); at 10 $d_p$ the two values are <<e10:.2f>> and <<f10:.2f>>. The paper's own lower bound, Eq. 34, is <<g:.2f>>. "
    "At the paper's case (2), $Re$ = 1, this does not hold in the same way: from $Bi_s$ = <<g:.2f>> to infinity the full bed's radial Peclet number rises by <<k:.2f>> while that of Eq. 24 falls by <<l:.2f>>, "
    "while its Biot number changes by <<m:.2f>>. Most of the <<k:.2f>> comes from $Pe'_A$, which the fit takes from Eq. 23: with one value of $Pe'_A$ at both ends (<<n:.2f>>) the change is <<o:.3f>>.",
    a=B["cond_f_Bi_min"], b=B["cond_f_Bi_max"], c=B["cond_f_PeR_min"], d=B["cond_f_PeR_max"], e=B["flip_Bi"], f=B["flip_PeR"], g=M.C0.low_bis,
    e10=B["flip_Bi_10"], f10=B["flip_PeR_10"], k=B["case2_PeR"], l=B["case2_PeR24"], m=B["case2_Bi"], n=B["case2_PeA"], o=B["case2_PeR_one_PeA"])
say("**Against measurements.** For an infinite $Bi_s$ the radial Peclet numbers of Fig. 5 and the range printed for the measured Biot numbers lie with the formulas, "
    "not with the full two-phase bed solved with the same inputs. The page gives no cause for this.")

# %% [markdown]
# ### R1. The two worked cases
#
# The paper prints the characteristic polynomial (A36), the solutions of the collocated bed and the perturbation solution for
# both cases (p. 675). It says of case (1) that "The roots are found graphically".

# %%
for k, g in ((1, case1), (2, M.case2())):
    p = M.polynomial(g)
    print(f"case ({k}): {p[0]:.4f} D^4 - D^3 {p[1]:+.4f} D^2 {p[2]:+.4f} D {p[3]:+.4f} = 0;  printed "
          + ("0.12, -6.70, 29.94, 26.82" if k == 1 else "0.13, -16.31, 10.16, 121.23"))
    for q, sym in ((0, "T1"), (1, "t1")):
        for side in "+-":
            a, r = M.SpectralBed(g, 1).branch(q, side)
            pa, pr = M.PRINTED[k][("T" if q == 0 else "t") + side]
            o = np.argsort(np.abs(pr))
            print(f"   {sym} (x {'>' if side == '+' else '<'} 0): " + "  ".join(f"{a[i]:+.4f} exp({r[i]:+.3f} x)" for i in (0, 1))
                  + "   printed " + "  ".join(f"{pa[i]:+g} exp({pr[i]:+g} x)" for i in o)
                  + f"   largest gap {B['gaps'][k, ('T' if q == 0 else 't') + side]:.4f}")
say("<<n:d>> of 6 printed coefficients round to the print. The seventh, 121.23, is a product with $N_S + 8$; the page gets <<d:.2f>>. The rounding "
    "of the printed 10.16 alone allows <<lo:.2f>> to <<hi:.2f>>, but the $N_S$ that returns 121.23 returns <<d2:.2f>> for the printed 16.31, so rounding does not explain all three. "
    "The groups of case (2) are not printed; the page leaves this open. The eight printed curves lie within <<g:.4f>> of the computed ones (threshold 0.02, CHOSEN for graphical roots).",
    n=B["c1_rounded"], d=B["c1_D0_case2"], lo=B["corners"][0][1], hi=B["corners"][1][1], g=B["c2_gap"], d2=B["c1_D2_at_NS"])
say("**Fig. A1.** The paper says that one collocation point is \"within 2% of the exact solution at a depth of 10 $d_p$\" (p. 675), "
    "for the one-phase bed with $Bi = 2$. Largest relative gap over the radius: <<a:.1f>> % at 5 $d_p$, <<b:.2f>> % at 10 $d_p$. The statement holds.",
    a=100 * B["fig_a1"][2.0], b=100 * B["c5_gap"])

# %% [markdown]
# ### R2. The perturbation solution of case (2)
#
# For $Re = 1$ the paper prints $1 - 0.69e^{-1.95x}$, and Eqs. A16 to A19 give something else. The table scores the four ways
# to confuse $Pe'_{AF}$ with the corrected number $\hat{Pe}_{AF}$ of Eq. A16.

# %%
print("reading                                 case (1): A, rate      case (2): A, rate")
print(f"{'printed':38s}  {0.88:.4f}  {0.77:.4f}        {0.69:.4f}  {1.95:.4f}")
for q, nm in (("derived", "Eqs. A16 to A19 as printed"), ("beta", "Pe'_AF for the corrected one in beta"),
              ("both", "in beta and in the exponent"), ("exponent", "in the exponent only")):
    print(f"{nm:38s}  " + "        ".join(f"{B['readings'][k, q][0]:.4f}  {B['readings'][k, q][1]:.4f}" for k in (1, 2)))
say("Case (1) follows the equations (rate <<r1:.4f>>, and <<k1:.4f>> to <<k2:.4f>> over the rounding of the five printed groups, which rounds to 0.78 at every corner; the printed 0.77 is that number cut after two digits or off by one unit, the paper does not say). Case (2) does not: the equations give $1 - <<a:.3f>>e^{-<<r:.2f>>x}$. "
    "With $Pe'_{AF}$ in $\\beta$ they give <<sa:.4f>> and <<sr:.4f>>, which round to the print. (Within the rounding of 10.16 that rate runs from "
    "<<lo:.4f>> to <<hi:.4f>>, so its last digit is at the edge.) The paper calls the agreement in this case \"not so good\" (p. 676). That stands, but the sign turns: "
    "the printed line lags the collocated bed by up to <<gp:.3f>>, the derived one runs ahead of it by up to <<gd:.3f>>. The four printed coefficients of the polynomial alone "
    "($K = 1$, $Bi_s = \\infty$) fix the derived rate at <<q1:.2f>> to <<q2:.2f>> within their rounding, so no rounding of the groups gives 1.95; Fig. A2 draws the printed line, "
    "which for $Re = 1$ starts near 0.3 and stays below the exact curve.", k1=B["c1_rate_low"], k2=B["c1_rate_high"], q1=B["c3_poly_low"], q2=B["c3_poly_high"],
    r1=B["readings"][1, "derived"][1], a=B["readings"][2, "derived"][0], r=B["readings"][2, "derived"][1], sa=B["c3_amp"], sr=B["c3_rate"],
    lo=B["corners"][1][3], hi=B["corners"][0][3], gp=-B["c4_printed"], gd=B["c4_derived"])

# %% [markdown]
# ### R3. The full two-phase bed at case (1)

# %%
e = pe24
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7))
k = (_bed.x_c > -1.5) & (_bed.x_c < 6)
for a_, p, nm in ((ax[0], 0, "fluid"), (ax[1], 1, "solid")):
    cs = a_.contourf(_bed.x_c[k], _bed.y_c, _bed.c[k, :, p].T, levels=np.linspace(0, 1, 11), cmap="viridis")
    a_.set(xlabel="x = z/R", title=f"{nm} temperature, full bed")
ax[0].set_ylabel("y = r/R")
fig.colorbar(cs, ax=ax[1])
yy = np.linspace(0, 1, 101)
for x, c in zip(M.DEPTHS, ("C0", "C1", "C2")):
    ax[2].plot(_bed.y_c, _bed.profile(x), c, lw=2, label=f"{3.75 * x:.1f} $d_p$")
    ax[2].plot(yy, M.one_phase(e[0], e[1], e[2], x, yy), c + "--", lw=1.2)
ax[2].plot([], [], "k", lw=2, label="full bed, fluid")
ax[2].plot([], [], "k--", lw=1.2, label="one phase, Eqs. 22-24")
ax[2].set(xlabel="y = r/R", title="fluid profiles", ylim=(0.05, 1.02))
ax[2].legend(fontsize=7, loc="lower right")
fig.tight_layout()
plt.show()
say("At 10 $d_p$ the one-phase bed with the printed formulas is too warm on the axis by <<g:.3f>> and its profile has another shape: the root mean square misfit over the section is "
    "<<rf:.4f>>. A fitted $Pe'_R$ with $Bi$ held at $Bi_f$ leaves <<rh:.4f>>; both parameters free leave <<rb:.4f>>.",
    g=B["r3_centre_gap"], rf=B["rms_formulas"], rh=B["held"]["rms"], rb=_fit["area"]["rms"])

# %%
print("apparent parameters of the full bed, case (1); formulas: Bi 3.97, Pe'_R %.3f" % pe24[0])
print("   depth       weights       Bi      Pe'_R    rms      correlation of ln Bi, ln Pe'_R")
for x in M.DEPTHS:
    for w in M.WEIGHTS:
        q = _fit[w] if x == M.DEPTHS[1] else M.apparent(_bed, x, pe24[1], w)
        print(f"  {3.75 * x:5.1f} d_p  {w:12s} {q['Bi']:7.3f}  {q['PeR']:7.4f}  {q['rms']:.4f}  {q['corr']:.3f}")
print("  deep       y dy         %7.3f  %7.4f;  ratio rule (Eq. 49) %.3f  %.4f" % (_d["Bi"], _d["PeR"], _d["Bi_ratio"], _d["PeR_ratio"]))
for f, q in B["free_fits"].items():
    print(f"  10 d_p, y dy, Pe'_A times {f:g}: Bi {q['Bi']:.2f}, Pe'_R {q['PeR']:.3f}")
q = B["point_fit"]
print(f"  10 d_p, y dy, the paper's one-point profile (A26) fitted instead of the series: Bi {q['Bi']:.1f}, Pe'_R {q['PeR']:.2f}, rms {q['rms']:.4f}")
print("one pair for several depths together, y dy, Pe'_A by Eq. 23 (over Bi_f; over Eq. 24)")
for k_, nm in (("x1to5", "9 depths, x = 1 to 5 (3.75 to 18.75 d_p)"), ("entry", "15 depths, x = 0.1 to 5 (0.375 to 18.75 d_p)"),
               ("to10dp", "20 depths, x = 0.13 to 2.67 (0.5 to 10 d_p)")):
    q = B["joint"][k_]
    print(f"  {nm:46s} Bi {q['Bi']:6.2f}, Pe'_R {q['PeR']:.3f}  ({B[f'joint_{k_}_Bi']:.2f}; {B[f'joint_{k_}_PeR']:.2f})   rms {q['rms']:.4f}")
say("At one depth of 10 $d_p$ or more, <<k:d>> of the <<n:d>> fits in this table (weightings, $Pe'_A$, fitting function, ratio rule) bring $Bi$ below twice $Bi_f$ or $Pe'_R$ below 1.25 times Eq. 24, the thresholds of the claims. "
    "**The entrance weakens the split.** A fit that takes the depths from $x$ = 0.1 to 5 together gives <<j1:.2f>> times $Bi_f$ and <<j2:.2f>> times Eq. 24, and from 0.5 to 10 $d_p$ <<j3:.2f>> and <<j4:.2f>>. The two parameters are strongly correlated "
    "(<<c:.2f>> at 10 $d_p$), and the paper notes that the one-phase solution \"becomes insensitive to $Bi$\" from about $Bi = 10$ (p. 671). So "
    "an apparent $Bi$ of <<b:.0f>> would be hard to measure; that it is not near 3.97 is what the misfit above shows.",
    k=B["back_count"], n=B["n_single"], j1=B["joint_entry_Bi"], j2=B["joint_entry_PeR"], j3=B["joint_to10dp_Bi"], j4=B["joint_to10dp_PeR"], c=_fit["area"]["corr"], b=B["c8_Bi"])

# %% [markdown]
# ### R4. Which parameter carries the contact between solid and wall

# %%
SC = [2.0, 3.97, 5.0, 7.95, 10.0, 15.9, 20.0, 50.0, 200.0, np.inf]
SD = [M.deep_parameters(M.C0.case1(Bis=b)) for b in SC]
print("deep bed, case (1)      full bed                         formulas              decay rate mu")
print("   Bi_s      Bi (lsq)  Bi (ratio)  Pe'_R (lsq)       Bi     Pe'_R (24)    full     formulas")
for b, q in zip(SC, SD):
    print(f"  {b:6.2f}   {q['Bi']:7.3f}   {q['Bi_ratio']:7.3f}    {q['PeR']:7.4f}         3.97    {q['PeR24']:7.4f}    {q['mu']:.4f}   {q['mu_formulas']:.4f}")
s_ = np.linspace(0, 0.5, 60)
qs = [M.deep_parameters(M.C0.case1(Bis=np.inf if v == 0 else 1 / v)) for v in s_]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
ax[0].plot(s_, [q["Bi"] for q in qs], "C0", lw=2, label="full bed")
ax[0].axhline(3.97, color="C3", ls="--", label="Eq. 22")
ax[0].set(xlabel=r"$1/Bi_s$", ylabel="apparent Bi", title="wall Biot number")
ax[1].plot(s_, [q["PeR"] for q in qs], "C0", lw=2, label="full bed")
ax[1].plot(s_, [q["PeR24"] for q in qs], "C3--", label="Eq. 24")
ax[1].axhline(M.parallel_sum(case1), color="0.5", ls=":", label="Eq. 44")
ax[1].set(xlabel=r"$1/Bi_s$", ylabel=r"$Pe'_R$", title="radial Peclet number", ylim=(0, 10))
for a_ in ax:
    a_.axvline(1 / 3.97, color="0.6", lw=1, label="$Bi_s = Bi_f$")
    a_.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_m = B["mu_pairs"]
say("The two pairs are close on one number, the decay rate: at an infinite $Bi_s$ the formulas give <<a:.3f>> times that of the full bed. They reach it with a different split. "
    "Taking over only the $Pe'_R$ of the full bed gives <<b:.3f>>, taking over only its $Bi$ gives <<c:.3f>>. **In case (1) the formulas are a consistent pair: one of them combined with the full bed's "
    "value of the other is further off.**", a=_m["formulas"], b=_m["PeR"], c=_m["Bi"])
say("The paper says that for $Bi_s$ of 10 and more its effect on Eqs. 22 to 24 is \"unusually small\" and that, \"unless $R/d_p$ is very small\", it should always be permissible to set $Bi_s = \\infty$ (p. 668). "
    "In case (1) Eq. 24 changes by a factor <<a:.2f>> between 10 and infinity and Eq. 22 not at all; the full bed's $Bi$ changes by <<b:.2f>>.", a=B["ten_PeR24"], b=B["ten_Bi"])
_h = [M.deep_parameters(M.C0.case1(Bis=b), hold_bi=True)["PeR"] for b in (2.0, np.inf)]
say("If $Bi$ is held at $Bi_f$ in the deep fit, as Eq. 22 requires, $Pe'_R$ must do the work: it runs from <<a:.2f>> at $Bi_s = 2$ to <<b:.2f>> at infinity, "
    "like Eq. 24 (<<c:.2f>> to <<d:.2f>>).", a=_h[0], b=_h[1], c=SD[0]["PeR24"], d=SD[-1]["PeR24"])
_x10 = []
for b in (3.97, 7.95, np.inf):
    g_ = M.C0.case1(Bis=b)
    _x10.append(M.apparent(M.SpectralBed(g_), M.DEPTHS[1], M.relations(g_)[1]))
say("The split is the same at 10 $d_p$. For $Bi_s$ = 3.97, 7.95 and infinity the full bed has $Bi$ = <<a:.2f>>, <<b:.2f>>, <<c:.2f>> and $Pe'_R$ = <<d:.2f>>, <<e:.2f>>, <<f:.2f>>.",
    a=_x10[0]["Bi"], b=_x10[1]["Bi"], c=_x10[2]["Bi"], d=_x10[0]["PeR"], e=_x10[1]["PeR"], f=_x10[2]["PeR"])
print("eight conditions, deep bed. Largest over smallest value for Bi_s from 2 to infinity, and the values at Bi_s = infinity over the formulas")
print("    Re  k_rs/k_g  d_t/d_p |  Pe'_R full  Bi full  Eq. 24 | mu formulas/full |  at infinity: Pe'_R/(24)  Bi/Bi_f  mu")
for r in B["cond"]:
    print(f"  {r[0]:5.0f}  {r[1]:6.1f}  {r[2]:6.1f}   |  {r[3]:8.3f}  {r[4]:8.2f}  {r[5]:7.2f} |  {r[6]:.3f} to {r[7]:.3f}  |  {r[8]:14.2f}  {r[9]:12.2f}  {r[10]:.3f}")
say("At <<n:d>> of 8 conditions the spread of the full bed's $Pe'_R$ (<<a:.3f>> to <<b:.3f>>) is smaller than that of Eq. 24 (<<c:.2f>> to <<d:.2f>>). Its $Bi$ varies by a factor "
    "<<e:.2f>> to <<f:.2f>>. The formulas' decay rate is <<g:.2f>> to <<h:.2f>> times that of the full bed over the scan, so the <<m:.0f>> % of case (1) is not a general number.", m=100 * (B["c10_pair"] - 1),
    n=B["cond_count"], a=B["cond_PeR_min"], b=B["cond_PeR_max"], c=B["cond_eq24_min"], d=B["cond_eq24_max"], e=B["cond_Bi_min"], f=B["cond_Bi_max"],
    g=B["cond_mu_min"], h=B["cond_mu_max"])

# %% [markdown]
# ### R5. Why: one parabola carries one radial number
#
# One collocation point at any radius $y_1$ gives each phase one parabola that meets that phase's own wall condition. With $y_2 = y_1^2$:
#
# 1. a phase at temperature difference $\theta$ at the point loses $L\theta$, with $L(Bi, y_2) = 4/(2/Bi + 1 - y_2)$;
# 2. the solid passes on what it takes from the fluid, $N_S(\theta_f - \theta_s) = L_s\theta_s$, so the fluid loses
#    $\{L_f + N_FL_s/(N_S + L_s)\}\theta_f$ in all, with $L_f = L(Bi_f, y_2)$ and $L_s = L(Bi_s, y_2)$ at the same point;
# 3. the one-phase bed with $Bi = Bi_f$ and the same point loses $(Pe'_{RF}/Pe'_R)L_f\theta_f$, hence
#    $Pe'_R = Pe'_{RF}/\{1 + N_FL_s/((N_S + L_s)L_f)\}$.
#
# At $y_2 = 1/2$ the loss is $8Bi/(Bi+4)$ and the last line is Eq. 24. That loss is the overall coefficient
# $1/U = 1/h_w + R/(4k_{r,eff})$ that `D1.1` takes as the single coefficient that stands for a radial profile. The exact first mode loses $\lambda_1^2$ with $\lambda_1J_1(\lambda_1) = Bi\,J_0(\lambda_1)$.

# %%
b_ = np.logspace(-1, 3, 120)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
ax[0].semilogx(b_, [M.loss_ratio(v) for v in b_], "C0", label="the paper's point")
ax[0].semilogx(b_, [M.loss_ratio(v, M.villadsen_point(v)) for v in b_], "C2--", label="point of Villadsen and Michelsen")
ax[0].plot([2, 3.97], [M.loss_ratio(2.0), M.loss_ratio(3.97)], "C3o")
ax[0].axhline(M.loss_ratio(np.inf), color="0.5", ls=":")
ax[0].set(xlabel="Bi", ylabel=r"$L\,/\,\lambda_1^2$", title="radial loss, one point over exact")
ax[0].legend(fontsize=7)
_lt = B["ladder_table"]
for p, c, nm in (("gauss", "C0", "Legendre zeros"), ("lobatto", "C1", "Chebyshev extrema")):
    ns = [n for q, n in _lt if q == p]
    ax[1].plot(ns, [_lt[p, n]["Bi"] for n in ns], c + "o-", label=nm + ", least squares")
    ax[1].plot(ns, [_lt[p, n]["Bi_ratio"] for n in ns], c + "s--", label=nm + ", ratio rule")
ax[1].axhline(3.97, color="C3", ls="--", label="Eq. 22")
ax[1].set(xlabel="collocation points in y", ylabel="deep apparent Bi", ylim=(0, 40), title="case (1), more points")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()
say("At $Bi = 2$, the case of Fig. A1, one point overstates the loss by <<a:.1f>> %; at 3.97 by <<b:.1f>> %; at an infinite Biot number, the value recommended for the solid, by <<c:.1f>> %. "
    "The paper notes the dependence on depth: the one-point solution \"is poor at bed entrance but improves rapidly with increasing bed depth\" (p. 675).",
    a=100 * (B["c11_loss_2"] - 1), b=100 * (B["loss_397"] - 1), c=100 * (B["c11_loss_inf"] - 1))
_y2 = B["point_y2"]
say("**Moving the point does not change the picture.** The fluid has one parabola that meets the fluid's own wall condition, so its Biot number is $Bi_f$ wherever the point lies. The paper cites the point of "
    "Villadsen and Michelsen, $y_1^2 = (Bi+6)/(3(Bi+4))$, and sets it aside because \"Numerically, these give very similar results\" (p. 675). Both phases share one point, so $Bi$ in it must be chosen. "
    "At $Bi_f$ the point is $y_1^2$ = <<ya:.3f>>: the loss at an infinite Biot number is <<la:.3f>> times the exact one instead of <<l0:.3f>>, and $Pe'_R$ = <<pa:.2f>> instead of <<p0:.2f>>. "
    "At $Bi_s = \\infty$ it is <<yb:.3f>>: the loss is <<lb:.3f>> times the exact one and $Pe'_R$ = <<pb:.2f>>. The deep full bed has <<pf:.2f>>. Over $y_1^2$ from 0.02 to 0.98 a single point gives at most <<pm:.2f>>, "
    "at the smallest value, and <<px:.2f>> on the axis itself. So the size of the loss error is not the cause.",
    ya=_y2["fluid"], la=B["point_loss_fluid"], l0=B["c11_loss_inf"], pa=B["point_PeR_fluid"], p0=_d["PeR24"], yb=_y2["solid"], lb=B["point_loss_solid"], pb=B["point_PeR_solid"],
    pf=_d["PeR"], pm=B["point_max"], px=B["point_axis"])
say("**More points do.** With the Legendre zeros, the family to which the paper's own point belongs, the error of the deep apparent $Bi$ (the larger of least squares and ratio rule) is <<b:.1f>> % with 4 points and <<c:.2f>> % with 6. "
    "The Chebyshev extrema have <<a:.1f>> % with 4 points. The threshold of 3 % with 4 points (CHOSEN) is met by the second set and **missed by the first**.", a=100 * B["c11_ladder"], b=100 * B["c11_ladder_gauss"],
    c=100 * max(abs(_lt["gauss", 6][k_] / _d[k_] - 1) for k_ in ("Bi", "Bi_ratio")))

# %% [markdown]
# ### R6. The measured radial Peclet numbers (Fig. 5, DIGITISED) and the runs of Table 1

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
RE = np.linspace(45, 540, 40)
for krs, c in ((8.3, "C0"), (17.8, "C3")):
    gs = [M.groups(r, krs, 7.5) for r in RE]
    ds = [M.deep_parameters(g) for g in gs]
    ax[0].plot(RE, [q["PeR24"] / 3.75 for q in ds], c + "--", label=f"Eq. 24, {krs}")
    ax[0].plot(RE, [q["PeR"] / 3.75 for q in ds], c, lw=2, label=f"full bed, {krs}")
    ax[0].plot(RE, [M.parallel_sum(g) / 3.75 for g in gs], c + ":", label=f"Eq. 44, {krs}")
for (nm, dp), mk in zip((("ceramic", 12.7), ("ceramic", 9.5), ("ceramic", 6.4), ("steel", 9.5)), "o^sD"):
    r = _f5[(_f5.packing == nm) & (_f5.dp_mm == dp)]
    ax[0].plot(r.Re, r.Pe_R, mk, color="k" if nm == "steel" else "w", mec="k", ms=5, label=f"{nm} {dp} mm (digitised)")
_lo, _hi = _ci.Pe_R_low.fillna(_f5.Pe_R), _ci.Pe_R_high.fillna(_f5.Pe_R)
ax[0].vlines(_f5.Re, _lo, _hi, color="k", lw=0.8, label="95 % intervals (digitised)")
ax[0].set(xlabel="Re", ylabel=r"$Pe_R$ (on $d_p$)", title=r"lines for $d_t/d_p$ = 7.5 and two $k_{rs}/k_g$")
ax[0].legend(fontsize=6, ncol=2)
R5 = B["fig5"]
_re = [r[2] for r in DATA["fig5"]]
ax[1].plot(_re, 1 / R5[:, 0], "C1o", label="Eq. 24 / measured")
ax[1].plot(_re, 1 / R5[:, 2], "C0s", label="full bed / measured")
ax[1].axhline(1, color="k", lw=0.8)
ax[1].set(xlabel="Re", ylabel=r"computed over measured $Pe_R$", title="22 symbols, each at its own $d_t/d_p$", ylim=(0.8, 2.2))
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
print("mean factor between 22 symbols and                          Eq. 24   Eq. 44   full bed   symbols closer to Eq. 24")
for t in B["readings_table"]:
    print(f"  {t[0]:52s}  {t[1]:.3f}    {t[2]:.3f}    {t[3]:.3f}      {t[4]:d} of 22")
for sh in (0.03, -0.03):
    m_ = M._score(M.fig5_scores(DATA["fig5"], shift=sh))
    print(f"  {'base, all reads %+.2f' % sh:52s}  {m_[0][0]:.3f}    {m_[0][1]:.3f}    {m_[0][2]:.3f}      {m_[1]:d} of 22")
S5 = M.fig5_scan(DATA)
print("full bed, Bi_f/Bi_s from 1 to 0:", "  ".join(f"{s:.3f}: {v:.3f}" for s, v in S5))
say("**Verdict for the printed correlations and the recommended $Bi_s = \\infty$.** Eq. 24 is closer than the deep full bed at <<n:d>> of 22 symbols, with mean factors <<a:.3f>> (threshold: less than 1.10) and <<b:.3f>> "
    "(threshold: more than 1.30). The full bed stays more than 1.30 away at the three solid/wall Biot numbers tested, $Bi_f$, Eq. 34 and infinity (smallest <<c:.3f>>), and at each of the <<k:d>> scanned values between "
    "$Bi_f$ and infinity (smallest <<d:.3f>>). The worst symbol for Eq. 24 ($Re$ = <<r:.0f>>, $d_p$ = <<p:.1f>> mm) is off by <<w:.2f>>.", n=B["c12_count"], a=B["c12_eq24"], b=B["c12_full"], c=B["c13_min"],
    k=len(S5), d=min(v for _, v in S5), r=B["c12_worst_Re"], p=B["c12_worst_dp"], w=B["c12_eq24_worst"])
say("**Depth.** The depths behind Fig. 5 are not printed. Fitted at 10 $d_p$ the full bed is off by <<a:.3f>>, at 178 and 204 mm, depths of Table 1, by <<b:.2f>> and <<c:.2f>>, and at 51 mm, its shallowest depth, by <<d:.2f>>; "
    "there Eq. 24 is closer at <<n:d>> of the 22 symbols.",
    a=B["fig5_10dp"], b=B["fig5_178"], c=B["fig5_204"], d=B["fig5_51"], n=B["fig5_51_closer"])
say("**Against the 95 % intervals.** The paper gives its data \"together with their 95% confidence intervals\" (p. 669). Of the <<n:d>> bars with two readable ends, <<a:d>> hold Eq. 24 and <<b:d>> hold the deep full bed; "
    "the number of bars with an end within the reading error, 0.03, of Eq. 24 is <<k:d>>. The full bed lies above the upper end of all <<u:d>> bars where that end can be read. So the full bed is outside the <<u:d>> intervals whose upper end can be read, and Eq. 24 is not inside all of them.",
    n=B["bars_read"], a=B["bars_eq24"], b=B["bars_full"], k=B["bars_eq24_near"], u=B["full_above"])
say("**The infinite $Bi_s$ is not independent of these data.** The paper finds the best agreement with Fig. 5 at an infinite $Bi_s$ and, in the absence of data on $h_{ws}$, recommends that value (p. 670). With the paper's own estimate of $Bi_s$, Eq. 34, Eq. 24 is off by <<a:.3f>>.",
    a=B["read_24_max"])
_out = [t for t in B["readings_table"] if t[1] >= 1.10]
say("**How far it carries.** Over <<n:d>> readings of the choices that the paper does not print the full bed is off by <<a:.3f>> to <<b:.3f>> and Eq. 24 is closer at all 22 symbols in <<k:d>> of them. Eq. 24 stays below 1.10 in <<m:d>>; it fails for "
    + "; ".join(f"{t[0]} ({t[1]:.3f})" for t in _out).replace("Bi_s = 2.12 R/d_p", "$Bi_s = 2.12R/d_p$").replace("Nu_fs x 1/4", "$Nu_{fs}$ times 1/4")
    + ". If both printed $k_{rs}/k_g$ (8.3 and 17.8) were <<f:.2f>> times larger, the two would be equally far from the data (mean factor <<g:.2f>> each).",
    n=len(M.READINGS), a=B["read_full_min"], b=B["read_full_max"], k=B["read_all22"], m=B["read_24_below"], f=B["krs_flip"], g=B["krs_flip_factor"])
say("The full bed stays close to Eq. 44, the parallel sum: <<a:.2f>> to <<b:.2f>> times it at the 22 symbols. The paper itself says that Eq. 44 is not expected to be \"so successful\" for its own data, and that Eq. 24 fits best for "
    "$Bi_s \\to \\infty$, \"to within a few percent\" (p. 670).", a=B["full_over_44"][0], b=B["full_over_44"][1])

# %%
print("drawn curves of Eq. 24 in Fig. 5 (DIGITISED, d_t/d_p = 7.5): rms relative gap, ceramic | steel")
for nm, kw in (("Eqs. 31, 26", {}), ("Eq. 31, Pe_RF 10", dict(rf="10")), ("Eqs. 32, 26", dict(fw="32")), ("Eq. 32, Pe_RF 10", dict(fw="32", rf="10")),
               ("Eq. 31, Pe_RF 10, Nu_fs = 10", dict(rf="10", nufs=10.0)), ("Eq. 31, Pe_RF 10, Nu_fs = 11", dict(rf="10", nufs=11.0)),
               ("Eq. 31, Pe_RF 10, Nu_fs = 12.4", dict(rf="10", nufs=12.4))):
    g_ = [np.sqrt(np.mean([(M.relations(M.groups(r.Re, k_, 7.5, **kw))[0] / 3.75 / r.Pe_R - 1) ** 2
                           for r in _cu[_cu.krs_over_kg == k_].itertuples()])) for k_ in (8.3, 17.8)]
    print(f"  {nm:32s} {100 * g_[0]:5.2f} % | {100 * g_[1]:5.2f} %")
print("which correlations the authors drew is not printed; no claim of the page rests on this table")

# %%
print("runs of Table 1 (k_rs/k_g 8.3): full bed on pymrm, fitted at the printed depth")
print("  d_p    Re   depth |   Bi_f   full bed   printed NLLS |  Pe_R: symbol  Eq. 24  Eq. 44  full bed")
for t in B["runs"]:
    print(f"  {t['dp']:4.1f}  {t['Re']:4.0f}  {t['L']:4.0f}  |  {t['Bif']:5.2f}   {t['Bi']:6.2f}   {t['NLLS']:8.2f}     |  {t['data']:8.2f}  {t['PeR24']:8.2f}  {t['PeR44']:6.2f}  {t['PeR']:7.2f}")
r0 = np.array([[t["Bi"], t["Bif"], t["NLLS"]] for t in B["runs"]])
r1, r2 = M.run_ratios(DATA, nufs_factor=0.25), M.run_ratios(DATA, Bis="34")
_far = [(M.mean_factor(r[:, 2], r[:, 1]), M.mean_factor(r[:, 2], r[:, 0])) for r in (r0, r1, r2)]
say("For these runs the full bed's $Bi$ is <<a:.2f>> to <<b:.2f>> times $Bi_f$. **This part is not robust, so the page draws no verdict from it:** with a quarter of $Nu_{fs}$ the ratio falls to <<c:.2f>> to <<d:.2f>>, and with Eq. 34 for $Bi_s$ "
    "to <<e:.2f>> to <<f:.2f>>. The mean factor between the printed NLLS values and $Bi_f$ or the full bed is <<g:.2f>> or <<h:.2f>> in the base case, but <<i:.2f>> or <<j:.2f>> with Eq. 34.",
    a=B["runs_Bi_min"], b=B["runs_Bi_max"], c=(r1[:, 0] / r1[:, 1]).min(), d=(r1[:, 0] / r1[:, 1]).max(), e=(r2[:, 0] / r2[:, 1]).min(), f=(r2[:, 0] / r2[:, 1]).max(),
    g=_far[0][0], h=_far[0][1], i=_far[2][0], j=_far[2][1])
_q = [t for t in B["runs"] if t["Re"] == 536]
print("Re 536, Bi against depth: full bed", " ".join(f"{t['Bi']:.2f}" for t in _q), "| printed NLLS", " ".join(f"{t['NLLS']:.2f}" for t in _q),
      f"| Eq. 22 {_q[0]['Bif']:.2f} at every depth")

# %% [markdown]
# ### R7. Is the Biot number a unique function of the Reynolds number?
#
# With Eq. 22 and a correlation for $Nu_{fw}$, the group $Bi\,d_p/R$ depends on $Re$ alone, by construction. In the full bed it is a property to be computed.

# %%
print("deep bed, Bi_s = infinity: Bi d_p/R for k_rs/k_g = 7 and 18, each at d_t/d_p = 5, 7.5, 12")
for Re, v in B["unique"].items():
    print(f"  Re {Re}: " + " ".join(f"{q:.3f}" for q in v) + f"   Eq. 36: {M.groups(Re, 7.0, 7.5)['Bif'] / 3.75:.3f}   largest over smallest {B['spread'][Re]:.2f}")
say("At one Reynolds number the full bed spreads by a factor <<a:.2f>> to <<b:.2f>> over these six packings. For $Bi_s = Bi_f$ the spread is 1 (an identity: Eq. 22 is then exact).",
    a=B["c16_min"], b=B["c16_max"])
say("**Against the measured Biot numbers.** The paper compares Eq. 37 with measured Biot numbers from several laboratories (Fig. 2) and calls it \"fairly close\" (p. 668). It states that for $40 \\le Re \\le 400$ "
    "\"the Biot number lies in the range (0.7 to 1.2)\" times $R/d_p$ (p. 671). Fig. 2 is not digitised here. Eq. 36 is inside that range at <<a:d>> of 3 Reynolds numbers, the full bed with $Bi_s = \\infty$ at <<b:d>> of <<n:d>> values "
    "(<<c:.2f>> to <<d:.2f>>). As for $Pe_R$, the measured values lie with the formula and not with the full bed at an infinite solid/wall Biot number. Some symbols of Fig. 2 between $Re$ 60 and 150 lie above the range, up to about 1.6 (read by eye). The paper calls its Biot numbers \"a relatively small body of data\" selected from the literature and says that the fit is insensitive to $Bi$ when $Bi \\ge 10$, so that data on beds of large $d_t/d_p$ \"should be rejected\" (p. 671); <<g:d>> of the <<n:d>> full-bed values are above 10. With Eq. 34 for $Bi_s$ the deep full bed has <<e:.2f>> to <<f:.2f>> ($Re$ 50 to 400).",
    a=B["unique_eq36_inside"], b=B["unique_full_inside"], n=B["unique_n"], c=B["unique_low"], d=B["unique_high"], e=B["unique34_low"], f=B["unique34_high"], g=B["unique_Bi_gt10"])

# %% [markdown]
# ### R8. Table 1: the reduction of Yagi and Wakao
#
# Eqs. 49 and 50 turn the ratio of the mean to the axial temperature difference at the exit into $\lambda_1$ and $Bi$. They keep the first term of the
# series and neglect axial conduction. The paper says that this appears to give "a large negative bias" against nonlinear least squares (p. 671).

# %%
print("                 ratio (T_w - T_b)/(T_w - T_bc)          lambda_1          Bi (Y/W)        Bi (Y/W) over Bi (NLLS)")
print("  Re  depth   from T   [rounding range]   printed   page  printed    page   printed    printed   noise-free one-phase bed")
for t in B["table1"]:
    print(f" {t['Re']:4.0f} {t['L']:4.0f}   {t['ratio_t']:.4f}  [{t['lo']:.4f}, {t['hi']:.4f}]  {t['ratio']:.3f}{' ' if t['ok'] else '*'}   {t['lam_c']:.3f}  {t['lambda1']:.3f}   {t['bi_c']:.3f}   {t['Bi_YW']:.2f}"
          f"        {t['printed']:.3f}     {t['rec']:.3f}  ({t['alt'][0]:.3f}, {t['alt'][1]:.3f})")
print("* outside the range allowed by the rounding of the temperatures; in brackets: Pe_R of Fig. 5, and plug flow")
_up = [t["Tb_up"] for t in B["table1"]]
say("**The arithmetic.** From the printed ratios the page finds $Bi$ within <<a:.4f>> and $\\lambda_1$ within <<b:.4f>> of the print, in <<m:d>> of <<r:d>> rows within the thresholds. The ratio itself follows from the printed temperatures in <<n:d>> of <<r:d>>; "
    "at $Re = 429$ they give <<q:.3f>>, not 0.793.", m=B["rows_ok"], r=len(B["table1"]), a=B["c14_Bi"], b=B["c14_lam"], n=B["c14_inside"], q=B["ratio_429"])
say("**The bias.** Take a noise-free one-phase bed with the printed NLLS $Bi$, Eqs. 23 and 24 for the Peclet numbers (CHOSEN), and reduce it with Eqs. 49 and 50. "
    "At 51 mm the method returns <<s:.0f>> % of the true $Bi$, so there the neglected terms matter. In the <<n:d>> deeper beds it returns <<d:.1f>> % or more. The printed ratio of the two estimates is <<p:.0f>> to <<r:.0f>> % over all runs. "
    "In such a bed the neglected terms therefore do not account for the printed bias at the <<n:d>> deeper runs. Put differently, the printed mean exit temperature is <<u1:.1f>> to <<u2:.1f>> K lower than this bed gives with the printed NLLS $Bi$ and axis temperature; the paper does not say why.",
    s=100 * B["c15_short"], n=B["n_deep"], d=100 * B["c15_deep"], p=100 * B["printed_deep"][0], r=100 * B["printed_deep"][1], u1=min(_up), u2=max(_up))

# %% [markdown]
# ## Validation
#

# %%
print("full bed on pymrm against collocation (another discretisation, infinite bed), case (1)")
print("largest gap over the cells in y at x = 1, 8/3, 5      order against the reference")
for i, m in enumerate((1, 2, 4, 8)):
    print(f"  m = {m} ({42 * m} x {15 * m}):  T {B['gaps_grid'][i, 0]:.2e}  t {B['gaps_grid'][i, 1]:.2e}" + ("" if i == 0 else f"     {B['orders'][i - 1, 0]:.3f}  {B['orders'][i - 1, 1]:.3f}"))
print(f"order from three grids alone, {B['n_spots']} fixed points: " + ", ".join(f"{o:.3f}" for o in B["self_orders"]))
say("**Order, two definitions.** Against the reference the six orders run from <<a:.3f>> to <<b:.3f>> (window 1.85 to 2.05, fixed for this definition). From the grids alone they are <<c:.3f>> and <<d:.3f>>. "
    "The limit is right as well: on the finest grid the gap is <<e:.1e>> (threshold 5e-5), and the values extrapolated from the grids agree with the reference to <<f:.1e>>. "
    "Round-off is no part of it: another elimination order of the same system changes the solution by less than 1e-11 (here <<g:.1e>>).",
    a=B["c6_order_min"], b=B["c6_order_max"], c=min(B["self_orders"]), d=max(B["self_orders"]), e=B["c6_gap"], f=B["extrapolated_gap"], g=B["c6_roundoff"])
say("**Outlet.** Moving the outlet from $x = 8$ to 14 changes the fluid profile at $x = 5$ by <<a:.1e>>.", a=B["outlet_change"])
say("**Slowest mode, second route.** The decay rate from a 2 x 2 determinant of Bessel functions, without any grid, agrees with collocation to better than 1e-9 at $Bi_s$ = 2, 3.97, 7.95 and infinity (here <<a:.0e>>).", a=B["route_bessel"])
say("**Equal wall Biot numbers.** For $Bi_s = Bi_f = 3.97$ Eq. 22 must hold far downstream, with $Pe'_R$ = <<p:.4f>> from the closed form. The collocation route returns both to better than 1e-8: an identity that holds by construction and tests the coding (here <<i:.0e>>). "
    "The finite-volume bed, fitted at $x = 5$ like any other profile, gives $Bi$ = <<b:.3f>> (off by <<bo:.2f>> %, threshold 1 %) and $Pe'_R$ = <<q:.4f>> (off by <<qo:.2f>> %, threshold 0.5 %). Here Eq. 24 is within <<fo:.1f>> % as well: <<f:.4f>>.", fo=100 * abs(B["formula_PeR"] / B["closed"][1] - 1),
    p=B["closed"][1], i=B["c7_deep_identity"], b=B["c7_Bi"], bo=100 * B["c7_Bi_off"], q=B["c7_PeR"], qo=100 * B["c7_PeR_off"], f=B["formula_PeR"])
say("**The runs of Table 1.** The <<n:d>> distinct beds were solved on pymrm ($m = 4$) and by collocation. The fitted $Bi$ differ by at most <<a:.2f>> %, the $Pe_R$ by at most <<b:.2f>> % (threshold 0.5 %).",
    n=B["n_beds"], a=100 * B["runs_Bi_gap"], b=100 * B["runs_PeR_gap"])
_gf = [n for n in CHECK if n.startswith(("full_", "run_"))]
_gm = [n for n in CHECK if n.startswith(("deep_", "ladder_"))]
say("**What the check table is worth.** Its <<a:d>> rows for the full bed and the runs come from a collocation script and are met by the finite-volume bed or by the printed correlations: for the fields and fits these are independent routes. "
    "Its <<b:d>> rows for the deep mode and the ladder come from the same kind of scheme as `SpectralBed` and guard the transcription; the independent route there is the Bessel determinant.",
    a=len(_gf), b=len(_gm))

# %% [markdown]
# ### Claims and break table
#
# Each number the page rests on is registered with its own check, and each has at least one injected defect that makes the check fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_rounded", "exact", dict(margin=B["c1_margin"], min_margin=0.05, note="of 6 printed coefficients; margin in half units")),
    ("c1_D0_case2", "bound", dict(min=121.03, max=121.57, basis="theory", note="printed 121.23; range from the rounding of 10.16 alone")),
    ("c1_D2_at_NS", "bound", dict(max=16.305, basis="theory", note="second coefficient at the N_S that returns 121.23; printed 16.31")),
    ("c1_rate_low", "bound", dict(min=0.775, basis="theory", note="rate of case (1), least over the rounding of its groups; 0.77 needs less")),
    ("c1_rate_high", "value", V(1e-5)),
    ("c3_poly_low", "value", V(1e-5)),
    ("c3_poly_high", "value", V(1e-5)),
    ("c2_gap", "bound", dict(max=0.02, basis=CH, note="largest gap of 8 printed curves")),
    ("c3_amp", "bound", dict(min=0.685, max=0.695, basis="theory", note="rounds to the printed 0.69")),
    ("c3_rate", "bound", dict(min=1.945, max=1.955, basis="theory", note="rounds to the printed 1.95")),
    ("c3_rate_off", "bound", dict(min=1.0, basis=CH, note="rate by Eqs. A16-A19 minus the printed 1.95")),
    ("c4_derived", "bound", dict(min=0.05, basis=CH, note="derived line minus collocated bed, case (2)")),
    ("c4_printed", "bound", dict(max=-0.05, basis=CH, note="printed line minus collocated bed, case (2)")),
    ("c5_gap", "bound", dict(max=0.02, basis="theory", note="the paper's 2 % at 10 d_p, one-phase bed, Bi = 2")),
    ("c6_order_min", "bound", dict(min=1.85, max=2.05, basis="theory", note="against the spectral reference, 6 orders")),
    ("c6_order_max", "bound", dict(min=1.85, max=2.05, basis="theory", note="the same, largest")),
    ("c6_gap", "bound", dict(max=5e-5, basis=CH, note="T and t, 336 x 120 cells")),
    ("c6_roundoff", "bound", dict(max=1e-11, basis="tolerance", note="another elimination order")),
    ("c6_gap_over_roundoff", "bound", dict(min=1e3, basis=CH, note="the orders are not fitted to round-off")),
    ("outlet_change", "bound", dict(max=5e-5, basis=CH, note="outlet at 8 or 14, profile at x = 5")),
    ("route_bessel", "bound", dict(max=1e-9, basis="tolerance", note="Bessel determinant against collocation")),
    ("c7_Bi_off", "bound", dict(max=0.01, basis=CH, note="finite volumes, x = 5, Bi_s = Bi_f")),
    ("c7_PeR_off", "bound", dict(max=0.005, basis=CH, note="the same against the closed form")),
    ("c7_deep_identity", "bound", dict(max=1e-8, basis="identity", note="Bi_s = Bi_f, deep mode")),
    ("c8_Bi_min", "bound", dict(min=2.0, basis=CH, note="Bi/Bi_f at 10 d_p, least of three weightings")),
    ("c8_PeR_min", "bound", dict(min=1.25, basis=CH, note="Pe'_R/(24) at 10 d_p, least of three weightings")),
    ("c8_Bi_max", "value", V(1e-3)),
    ("c8_PeR_max", "value", V(1e-3)),
    ("c8_Bi", "value", V(1e-3)),
    ("c8_PeR", "value", V(1e-3)),
    ("r3_centre_gap", "value", V(1e-3)),
    *[(n, "value", V(1e-3)) for n in ("d4_Bi_min", "d4_Bi_max", "d4_PeR_min", "d4_PeR_max", "joint_x1to5_Bi", "joint_x1to5_PeR", "joint_entry_Bi",
                                      "joint_entry_PeR", "joint_to10dp_Bi", "joint_to10dp_PeR", "flip_Bi_10", "flip_PeR_10")],
    ("back_count", "exact", dict(margin=B["back_margin"], min_margin=0.02, note="of the single-depth fits at 10 d_p or deeper, back within 2 Bi_f or 1.25 Eq. 24")),
    ("deep_Bi_ratio", "value", V(1e-6)),
    ("deep_Bi_ratio_rule", "value", V(1e-6)),
    ("deep_PeR_ratio", "value", V(1e-6)),
    ("flip_Bi", "value", V(1e-6)),
    ("flip_PeR", "value", V(1e-6)),
    ("c9_PeR", "bound", dict(max=1.10, basis=CH, note="largest over smallest, Bi_s 2 to infinity, deep")),
    ("c9_Bi", "bound", dict(min=5.0, basis=CH, note="the same for Bi")),
    ("c9_eq24", "bound", dict(min=1.5, basis=CH, note="the same for Eq. 24")),
    *[(n, "value", V(1e-5)) for n in ("bound_Bi", "bound_PeR", "bound_PeR24", "bound_hw", "case2_Bi", "case2_PeR", "case2_PeR24", "case2_PeR_one_PeA", "case2_PeA", "case2_set", "ten_Bi", "ten_PeR24")],
    ("c10_pair", "bound", dict(min=0.9, max=1.1, basis=CH, note="decay rate, formulas over full bed")),
    ("c10_only_PeR", "bound", dict(max=0.8, basis=CH, note="only Pe'_R taken from the full bed")),
    ("c10_only_Bi", "bound", dict(min=1.2, basis=CH, note="only Bi taken from the full bed")),
    ("cond_count", "exact", dict(margin=B["cond_margin"], min_margin=0.02, note="of 8 conditions with a smaller spread of Pe'_R than Eq. 24")),
    *[(n, "value", V(1e-5)) for n in ("cond_PeR_min", "cond_PeR_max", "cond_Bi_min", "cond_Bi_max", "cond_eq24_min", "cond_eq24_max",
                                      "cond_mu_min", "cond_mu_max", "cond_set_min", "cond_set_max", "cond_mix_min", "cond_mix_max", "cond_f_PeR_min", "cond_f_PeR_max", "cond_f_Bi_min", "cond_f_Bi_max")],
    ("c11_loss_inf", "bound", dict(min=1.3, basis=CH, note="one-point loss over exact, Bi infinite")),
    ("c11_loss_2", "bound", dict(max=1.05, basis=CH, note="the same at Bi = 2")),
    *[(n, "value", V(1e-6)) for n in ("point_loss_fluid", "point_loss_solid", "point_PeR_fluid", "point_PeR_solid", "point_max", "point_axis")],
    ("c11_ladder", "bound", dict(max=0.03, basis=CH, note="deep Bi with 4 points (Chebyshev extrema)")),
    ("c11_ladder_gauss", "value", V(1e-5)),
    ("c12_eq24", "bound", dict(max=1.10, basis=CH, note="mean factor to 22 DIGITISED symbols of Fig. 5")),
    ("c12_full", "bound", dict(min=1.30, basis=CH, note="the same for the deep full bed")),
    ("c12_eq24_worst", "value", V(1e-5)),
    ("c12_count", "exact", dict(margin=B["c12_margin"], min_margin=0.02, note="of 22 DIGITISED symbols closer to Eq. 24")),
    *[(n, "value", V(1e-4)) for n in ("fig5_10dp", "fig5_178", "fig5_204", "fig5_51", "krs_flip", "krs_flip_factor")],
    ("fig5_51_closer", "exact", dict(note="of 22 DIGITISED symbols, Eq. 24 closer than the full bed fitted at 51 mm")),
    ("bars_eq24", "exact", dict(note="of 17 DIGITISED 95 % intervals that hold Eq. 24")),
    ("bars_full", "exact", dict(margin=B["bars_full_margin"], min_margin=0.03, note="the same for the deep full bed; margin in Pe_R")),
    ("c13_min", "bound", dict(min=1.30, basis=CH, note="full bed, least of Bi_s = Bi_f, Eq. 34, infinity")),
    ("read_24_max", "value", V(1e-5)),
    ("read_full_min", "value", V(1e-5)),
    ("read_full_max", "value", V(1e-5)),
    ("read_24_below", "exact", dict(margin=B["read_24_margin"], min_margin=0.005, note="of 10 readings with Eq. 24 below 1.10")),
    ("read_all22", "exact", dict(note="of 10 readings with 22 of 22 symbols closer to Eq. 24")),
    ("runs_Bi_gap", "bound", dict(max=5e-3, basis=CH, note="finite volumes against collocation, 11 runs")),
    ("runs_PeR_gap", "bound", dict(max=5e-3, basis=CH, note="the same for Pe_R")),
    ("runs_Bi_min", "value", V(1e-3)),
    ("runs_Bi_max", "value", V(1e-3)),
    ("c14_Bi", "bound", dict(max=0.015, basis=CH, note="Table 1, Bi (Y/W) from the printed ratio, worst of 11")),
    ("c14_lam", "bound", dict(max=0.005, basis=CH, note="Table 1, lambda_1, worst of 11")),
    ("c14_inside", "exact", dict(margin=B["c14_margin"], min_margin=1e-4, note="of 11 printed ratios within rounding of the temperatures")),
    ("rows_ok", "exact", dict(note="of 11 rows with Bi (Y/W) and lambda_1 within the two thresholds")),
    ("ratio_429", "value", V(1e-6)),
    ("yw_share_min", "value", V(1e-6)),
    ("yw_share_max", "value", V(1e-6)),
    ("c15_deep", "bound", dict(min=0.95, basis=CH, note="recovered over true Bi, least of 10 deeper runs")),
    ("c15_short", "bound", dict(max=0.7, basis=CH, note="the same at 51 mm")),
    ("c16_min", "bound", dict(min=1.25, basis=CH, note="spread of Bi d_p/R at one Re, least of three Re")),
    ("c16_max", "value", V(1e-5)),
    ("unique_full_inside", "exact", dict(margin=B["unique_full_margin"], min_margin=0.02, note="of 18 full-bed values of Bi d_p/R in the printed range 0.7 to 1.2")),
    ("unique_Bi_gt10", "exact", dict(note="of 18 full-bed values of Bi (Bi_s infinite) above 10")),
    ("unique_eq36_inside", "exact", dict(margin=B["unique_eq36_margin"], min_margin=0.02, note="of 3 Reynolds numbers, Eq. 36 in the same range")),
    *[(f"unique34_in_{r}", "exact", dict(margin=B[f"unique34_in_{r}_margin"], min_margin=0.02, note=f"of 6 packings at Re {r} with Eq. 34, in the printed range 0.7 to 1.2")) for r in (100, 400)],
    *[(n, "value", V(1e-5)) for n in ("unique_low", "unique_high", "unique34_low", "unique34_high")],
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
D = M.variant
ROWS = [  # (label, configuration, studies rerun)
    ("Bi_f of both cases from Eq. 37", D(bif_from_37=True), ("cases", "scan")),
    ("sensitivity: solid/wall Biot number 7.95 (Eq. 34) instead of infinity", D(Bis=7.95), ("cases", "depth10", "scan")),
    ("the slip of case (2) scored on case (1)", D(slip_case=1), ("cases",)),
    ("derived lines of both cases with the slip", D(line_with_slip=True), ("cases",)),
    ("K of case (2) 10 % high", D(case2_K=1.1), ("cases", "case2")),
    ("sensitivity: Bi_s lower end 3.97 instead of 7.95 in case (2) and the scan", D(low_bis=3.97), ("case2", "scan")),
    ("derived line in place of the printed one", D(printed_line=False), ("cases",)),
    ("16 for 32 in Eq. A27", D(a27_number=16.0), ("cases",)),
    ("pymrm bed only: upwind convection without the central term", D(central=False), ("grid",)),
    ("pymrm bed only: nu = 0 (slab)", D(nu=0), ("grid",)),
    ("second elimination order in single precision", D(companion=np.float32), ("grid",)),
    ("Bessel route only: K 10 % low", D(bessel_k=0.9), ("routes",)),
    ("outlet at x = 5.5", D(outlet=5.5), ("outlet",)),
    ("equal Biot numbers: Bi_s twice Bi_f", D(equal_ratio=2.0), ("equal",)),
    ("equal Biot numbers: Bi_s half of Bi_f", D(equal_ratio=0.5), ("equal",)),
    ("sensitivity: case (1) with Bi_s = Bi_f", D(Bis=3.97), ("depth10", "joint", "scan")),
    ("deep fit with Bi held at Bi_f", D(hold_bi=True), ("scan",)),
    ("Eq. 24 without its Bi_s", D(use_bis=False), ("scan", "conditions")),
    ("decay rate with only Pe'_R replaced", D(pair="PeR"), ("scan",)),
    ("sensitivity: change of verdict at 20 % instead of 10 %", D(flip=1.2), ("scan", "flip10")),
    ("exchange N_S, N_F halved", D(NS=21.94 / 2), ("depth10", "scan")),
    ("eight conditions with Nu_fs x 1/4", D(scan_nufs=0.25), ("conditions",)),
    ("one-point loss at Bi = 3.97 instead of infinity and 2", D(loss_bi=(3.97, 3.97)), ("cause",)),
    ("sensitivity: the paper's point in place of Villadsen and Michelsen's", D(point="paper"), ("cause",)),
    ("solid's point fixed at y1^2 = 1/2 while the fluid's moves", D(solid_point=0.5), ("cause",)),
    ("2 collocation points instead of 4", D(ladder=2), ("cause",)),
    ("sensitivity: Fig. 5 and uniqueness with Bi_s = Bi_f", D(fig5_bis="Bif"), ("fig5", "bars", "readings", "unique")),
    ("k_rs/k_g 50 % high", D(krs_factor=1.5), ("fig5", "bars", "readings")),
    ("k_rs/k_g twice as high, 95 % intervals", D(krs_factor=2.0), ("bars",)),
    ("all reads of Fig. 5 0.3 high", D(fig5_shift=0.3), ("fig5_depth",)),
    ("sensitivity: Nu_fw by Eq. 32 in the uniqueness test", D(unique_fw="32"), ("unique",)),
    ("sensitivity: uniqueness test, lower Bi_s = Bi_f instead of Eq. 34", D(unique_low_bis="Bif"), ("unique",)),
    ("uniqueness test, lower Bi_s = infinity instead of Eq. 34", D(unique_low_bis=np.inf), ("unique",)),
    ("runs, pymrm bed only: upwind convection", D(runs_central=False), ("runs",)),
    ("parabola in place of J0 in Eqs. 49 and 50", D(parabola=True), ("table1",)),
    ("wall at 100 C instead of the printed T_w", D(t_wall=100.0), ("table1",)),
    ("all beds of Table 1 51 mm deep", D(depth=51.0), ("table1",)),
    ("all beds of Table 1 178 mm deep", D(depth=178.0), ("table1",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Q = M.run(cfg, only, DATA)
    for name, kind, opt in SPEC:
        if name in Q:
            BREAK.append((row, name, float(Q[name]), claims.breaks(row, name, int(Q[name]) if kind == "exact" else float(Q[name]))))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<74} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<74} {len(hit):6d}  " + "; ".join(f"{m_}: (here {x_:.1e})" if "roundoff" in m_ else f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the formulas are unsuitable for real beds: they follow the measured $Pe_R$ of Fig. 5 closely. That the two-phase continuum
# model is refuted: it was solved with one set of correlations and an unmeasured solid/wall coefficient. Why the data follow Eq. 24. That the thin wall layer
# of the model is physical: it is thinner than a particle radius. That the authors overlooked the approximation: they name it and refer to the data. Why the method of Yagi and Wakao
# is biased, or which digit of the row $Re = 429$ is misprinted. That any of this is new.

# %% [markdown]
# ## What pymrm adds
#
# A solution the paper does not use: the two-phase bed without radial collocation. In pymrm it is two coupled
# fields on a graded two-dimensional grid with a step in the wall temperature, second-order convection in one field, and a
# different wall condition per field, assembled from pymrm operators and solved in one linear solve. `checks.observed_orders` measures the order and `checks.find_roots` finds the crossings.
#
# pymrm is not essential to the main result. The deep bed is a small eigenvalue problem, and the second route here, collocation
# with exact exponentials, gives the same numbers and serves the scans. The finite-volume bed is the independent check on it, and the
# one that can be extended to variable properties, a velocity profile or a reaction.

# %% [markdown]
# ## Reuse

# %%
say("- **Take Eqs. 22 to 24 as a set, for steady state, and not at low $Re$.** At the page's eight conditions ($Re$ 50 to 1000, infinite $Bi_s$) their decay rate is "
    "<<a:.2f>> to <<b:.2f>> times that of the deep two-phase bed; at the paper's case (2) ($Re$ = 1) it is <<c:.2f>> times (the paper itself says that \"Nothing definite can be said at present on the Bi vs. Re relationship at low values of Re (say Re < 40)\", p. 668). Eq. 24 combined with the full bed's own Biot number "
    "gives <<d:.2f>> to <<e:.2f>> times at the eight conditions: further off than the set, except at $Re$ = 1000 and $k_{rs}/k_g$ = 8.3, where the two are equally far off (<<a:.2f>> and <<d:.2f>>). The two-phase model's own rate is `deep_parameters(g)[\"mu\"]`.",
    a=B["cond_set_min"], b=B["cond_set_max"], c=B["case2_set"], d=B["cond_mix_min"], e=B["cond_mix_max"])

# %% [markdown]
# - **To compare a two-phase model with one-phase parameters,** fit the one-phase bed to the profile of the full one
#   and say which phase, weights, depth and axial Peclet number were used. The last one matters at low $Re$ (case (2) at
#   the start of the Results). `apparent(bed, x, pe_a)` fits the fluid profile at one depth. `deep_parameters(g)` takes the
#   slowest mode of the fluid far downstream, with $Pe'_A$ from Eq. 23. Use the second one far downstream. Where the
#   profile is nearly flat, the fit at one depth stops with the error `Singular matrix` or returns a wrong pair without a
#   message. For `groups(1000, 8, 20)` it stops where the mean of $1-T$ is still 0.05.
# - **One collocation point** gives one parabola, whose Biot number is that of its own wall condition. For the shape of the profile near a wall with a
#   large Biot number use more points (`SpectralBed(g, n)`) or a grid.
# - **Another bed:** `g = groups(Re, krs, dtdp, ...)` gives the groups from the paper's correlations for air ($Pr$ = 0.72 is fixed in
#   `model.py`), with a voidage of 0.4 and an infinite $Bi_s$ unless you pass `eps` and `Bis`. Eq. 30 is printed for $Re$ > 100 and
#   $d_t/d_p$ > 8, Eq. 31 for $Re$ 1 to 2000. The paper says that Eq. 28 appears to overestimate $Pe_{AF}$ seriously for columns of
#   small diameter (p. 667). `TwoPhaseBed(g, m).solve()` solves a bed that ends at `x_out` = 8 tube radii. For a deeper bed set
#   `x_out` at least one tube radius beyond the last depth that you read; beyond the outlet the profile is extrapolated without a
#   warning. Keep cells inside the wall layer, whose width is about $(N_F + N_S)^{-1/2}$ tube radii.
# - **Related pages:** `A2.5`, `A2.6` (axial and radial Peclet numbers of the fluid), `A3.4` (particle to fluid transfer), `A3.12`
#   (stagnant bed conductivity), `A3.15` (one phase with a wall step), `D1.1` (a reactor that takes the two effective parameters as given).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

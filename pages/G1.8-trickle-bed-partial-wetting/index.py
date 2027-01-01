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
# title: "Trickle-bed reactor with partial catalyst wetting"
# description: "A partly dry catalyst pellet can work better than a fully wetted one when the gas supplies the reactant; in the published figure that calculates the gain, legend and curves are one row apart from the second row down."
# categories: [sec:G, struct:S8, tier:T1, data:tier6, phase:gas-liquid-solid]
# date: 2026-08-02
# ---
#
# # Trickle-bed reactor with partial catalyst wetting
#
# **Catalog ID:** `G1.8` · **Structures:** `S8` (diffusion–reaction in a particle
# with mixed external resistances) · **Tier:** T1
#
# In a trickle bed, a partly dry catalyst pellet can work better than a fully wetted
# one, when the gas brings the reactant to the dry part more easily than the liquid
# brings it to the wetted part. Figure 6 of Herskowitz and Smith (1983) is a
# calculation, not a measurement, of how much better, with the gas-side resistance
# taken as negligible. **From the second row down, the legend of that figure and its
# drawn curves disagree by one row: the paper's own equations give the first three
# curves, counted from the top, at the liquid rates 0.50, 2.0 and 7.0 kg/(m² s), the first, third and fourth
# values of the legend.** At a Thiele modulus of 10 they then meet the curves within
# the reading error of about 7 % with nothing fitted, while with the legend as printed they give about
# four times the value of the third curve. The fourth curve fits a rate of about 10, read back from the curve itself, and
# the figure cannot show whether the legend or the plotting is wrong.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.5"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "G1.8-trickle-bed-partial-wetting"  # equals the page directory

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
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.sparse import eye_array
from scipy.sparse.linalg import splu
from scipy.special import i0e, i1e
from IPython.display import Markdown, display

from pymrm import newton
from gallery_utils import load_data, load_meta, cite_data, Claims
from model import (Closures, PAPER, eta_sphere, eta_o_table1, chi_table1,
                   chi_collapsed, reconstruct_L, alpha_gs_for, WettedSphere)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


# Deviation convention, used EVERYWHERE on this page and nowhere reversed:
#     dev = (model - figure) / figure
def dev(model, figure):
    return (np.asarray(model, float) - np.asarray(figure, float)) / np.asarray(figure, float)


COL = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]   # one colour per drawn curve

# %% [markdown]
# ## Background
#
# Herskowitz & Smith (1983) review trickle-bed reactors. In their picture of the
# pellet, liquid covers a **wetted** fraction $f_e$ of the external surface; the
# rest is "dry", though it "may be covered by a very thin film of liquid" (page 4),
# and faces the gas.
#
# - A **nonvolatile** limiting reactant arrives only through the liquid, so partial
#   wetting costs supply area. For $0.6 < f_e < 1$ the paper calls the effect on the
#   overall effectiveness factor "not large" (page 8).
# - A **volatile** limiting reactant also reaches the dry part from the gas and
#   bypasses the gas–liquid and liquid–solid resistances. When the gas–solid
#   resistance is smaller than those two in series, partial wetting raises the
#   overall effectiveness factor. Without significant interphase resistance the
#   effect is negligible (page 8).
#
# The paper also reports measurements of the effect (page 2): in the hydrogenation of
# α-methyl styrene the rate passed through a minimum as the liquid rate changed, and
# at a low liquid rate it was several times the rate calculated for complete wetting.
# This page does not use those data.
#
# Figure 6 calculates the second case for a negligible gas-side resistance. Its
# ordinate is the fractional gain over a completely wetted pellet. This page gives that
# pellet the same $\alpha_{gLs}$; the paper does not say so on page 8, but with it the first
# curve is met at its printed $L_m$:
#
# $$
# \chi = \frac{\eta_o - \eta_o(f_e=1)}{\eta_o(f_e=1)} \tag{19}
# $$
#
# against the Thiele modulus $\phi$, for four liquid mass velocities $L_m$ in
# kg/(m² s). The gain rises with $\phi$ and falls with $L_m$; at $L_m = 0.5$ and
# $\phi = 45.5$ the equations give $\chi$ = 17.7. The paper draws a warning from it:
# testing for mass-transfer limitation by varying the liquid rate "may lead to
# pitfalls", because a lower rate dries more surface and at the same time slows the
# transfer to the wetted part.
#
# The interior equation is that of `B1.1`; what differs is the surface, with two
# Robin conditions on two parts of it. The paper superposes two whole-surface
# problems (its Eq. 6, from Ramachandran & Smith 1979), an **approximation** that
# this page uses and does not test. The paper reports the test (page 5): against
# exact solutions for slab, cylinder and sphere the discrepancy was less than 10 %
# over a wide range of parameters, larger only for $\phi < 1$, with the approximation
# on the low side. Its Figure 4, for a slab, shows the largest gaps at small
# $\alpha_{gLs}$, about 15 % at $\alpha_{gLs} = 1$ with $\phi = 1$ and a large $\alpha_{gs}$;
# the $\alpha_{gLs}$ of Figure 6 are of that size.

# %% [markdown]
# ## The published model
#
# Page numbers are journal pages; the equations were read on page images.
#
# **The particle problem** (page 4). For an isothermal, irreversible, $m$-th order
# reaction in a porous particle,
#
# $$
# \nabla^2 C - \phi^2 C^m = 0, \qquad
# \phi = \frac{V_p}{S_x}\sqrt{\frac{\rho_p k_v C_L^{m-1}}{D_e}}, \qquad
# C = C_i/C_L \tag{3}
# $$
#
# with $\nabla$ non-dimensionalised on the **characteristic length $V_p/S_x$**,
# for a sphere $R/3$. The external surface is divided into a wetted part $S_w$
# and a "dry" part $S_D$, carrying different Robin conditions:
#
# $$
# \frac{\partial C}{\partial n} = \alpha_{gLs}\,(C^*_L - C) \ \ \text{on } S_w,
# \qquad
# \frac{\partial C}{\partial n} = \alpha_{gs}\,(1 - C) \ \ \text{on } S_D
# \tag{4a, 4b}
# $$
#
# with $C^*_L = C_{L,b}/C_L$, and $\alpha_{gLs}$ the gas–liquid and liquid–solid
# resistances in series (Eq. 4d). The overall effectiveness factor is the volume
# average of the local rate, $\eta_o = V_p^{-1}\int_{V_p} C^m\,dV$ (Eq. 2a).
#
# **Table 1, sphere row** (page 4). For $m = 1$, superposing a fully wetted and a
# fully dry particle in the proportion $f_e : 1-f_e$ (Eq. 6) gives a closed form:
#
# $$
# \eta_o = \frac{f_e C^*_L}
#               {\dfrac{\phi^2}{\alpha_{gLs}} + \dfrac{3\phi^2}{3\phi\coth 3\phi - 1}}
#        + \frac{1 - f_e}
#               {\dfrac{\phi^2}{\alpha_{gs}} + \dfrac{3\phi^2}{3\phi\coth 3\phi - 1}}
# \tag{Table 1}
# $$
#
# **The two closures Figure 6 uses** (page 8):
#
# $$
# f_e = 0.77\,L_m^{0.1}
# \tag{20}
# $$
#
# $$
# \frac{1}{\alpha_{gLs}} = \frac{1}{1.05\,L_m^{0.3}} + \frac{1}{6.91\,L_m^{0.6}}
# \tag{21}
# $$
#
# Eq. 21 is Eq. 4d with the Goto & Smith (1975) and Specchia et al.
# (1978) correlations substituted at the operating conditions printed in the
# figure caption. The figure's two closing
# assumptions are $\alpha_{gs}$ "very large", taken here as $\alpha_{gs}\to\infty$,
# and $C^*_L = 1.0$.
#
# Page 8 says the solution for the sphere is "given in Table 2". Table 2 holds the
# constants of Eq. 10, the gas-liquid mass transfer correlations; the sphere is the third row of **Table 1**.
#
# ### The chain collapses
#
# With $\alpha_{gs}\to\infty$ the dry term loses its external resistance and
# becomes the plain sphere effectiveness factor
# $\eta_s(\phi) = (3\phi\coth 3\phi - 1)/(3\phi^2)$; with $C^*_L = 1$ the wetted
# term is exactly $\eta_o(f_e=1)$. So Table 1 reads
# $\eta_o = f_e\,\eta_o(f_e{=}1) + (1-f_e)\,\eta_s$, and Eq. 19 collapses to
#
# $$
# \chi = (1 - f_e)\,\eta_s(\phi)\,\frac{\phi^2}{\alpha_{gLs}}
# \tag{collapse}
# $$
#
# the dry fraction, the depth of the pellet and the resistance the dry part
# bypasses. It is used below for root finding. `model.py` holds one function per
# printed equation and no fitted quantity.

# %%
# --- check the transcription of Eq. 20 against the numbers printed IN the figure
L_LEGEND = np.array([0.50, 1.0, 2.0, 7.0])
FE_PRINTED = np.array([0.72, 0.77, 0.83, 0.94])
fe_eq20 = PAPER.f_e(L_LEGEND)

lines = ["Eq. 20 against the f_e column printed inside Figure 6",
         "  L_m    printed   Eq. 20    rounded   match"]
for L, p, c in zip(L_LEGEND, FE_PRINTED, fe_eq20):
    lines.append(f"  {L:<6.2f} {p:<9.2f} {c:<9.4f} {round(c, 2):<9.2f} "
                 f"{'OK' if abs(round(c, 2) - p) < 5e-3 else 'MISMATCH'}")

# and the collapse, as the identity it is
_phi = np.logspace(0, 1.7, 25)
IDENTITY = float(np.max(np.abs(chi_collapsed(_phi, 2.0) / chi_table1(_phi, 2.0) - 1.0)))
lines.append(f"\ncollapse vs full Table 1 chain (algebraic identity): "
             f"max rel diff (here {IDENTITY:.1e})")
print("\n".join(lines))

# %% [markdown]
# ## Parameters and assumptions
#
# | | source | what it is |
# |---|---|---|
# | $f_e$, $\alpha_{gLs}$ | Eqs. 20, 21, page 8 | printed closures |
# | $\eta_o$ | Table 1 sphere row, page 4 | printed closed form |
# | $\alpha_{gs}\to\infty$, $C^*_L = 1$ | page 8, figure caption | stated assumptions |
# | the four curve positions | `data/` | read from the figure |
# | $L_m \approx 10$ for the fourth curve | this page | read back from the curve |
#
# The caption's conditions ($Sc_L = 100$, $d_p = 1.5\times10^{-3}$ m,
# $\varepsilon_p = 0.5$, $\varepsilon_B = 0.4$, $\tau = 2$,
# $\mu_L = 8\times10^{-4}$ kg/(m·s)) are already inside the constants of Eq. 21.
#
# Assumptions, all of them the paper's:
#
# 1. **First order**, $m = 1$, in Table 1 and Figure 6.
# 2. **Isothermal.** The paper estimates 0.4 K between solid and liquid for a
#    hydrogenation (page 8). It also reports measured differences up to 15 °C at poor
#    wetting with extensive evaporation, where limiting reactant and solvent are
#    volatile and reaction can also occur in the vapour (pages 7 and 8); the model
#    does not cover that case.
# 3. **Eq. 6 superposition**, see Background.
# 4. **Infinite $\alpha_{gs}$.** Validation shows how large it has to be.

# %% [markdown]
# ## The data
#
# Figure 6 has four drawn curves and no markers: they are the authors' own
# calculation. Reproducing them tests a transcription and a chain of algebra, not the
# model against nature (**tier 6**).
#
# The CSV holds one straight line per drawn curve, fitted in $(\log\phi, \log\chi)$.
# This page reads only one number from each line, its $\chi$ at $\phi = 10$, near the
# middle of the traced range, with the rms residual of the fit as the reading error.
# Read between the printed gridlines at $\phi = 10$, the drawn curves lie about 4 to 8 %
# above these values.
# The data file reduces each drawn curve to a straight line, and the printed grid is
# slightly rotated in the scan, so the slopes of the fitted lines are not used.
#
# The gallery maintainer looked at the figure beside the reconstruction below and
# endorsed the reading; the sidecar records the review.

# %%
fig6 = load_data("herskowitz-smith-1983-fig6.csv", page=PAGE)
meta6 = load_meta("herskowitz-smith-1983-fig6.csv", page=PAGE)
print(cite_data(meta6))
print()
print(fig6[["L_m_kg_m2_s", "f_e", "chi_at_phi_10", "phi_min", "phi_max",
            "fit_rms_decades"]].to_string(index=False))
print()
print("estimated error:", meta6["acquisition"]["estimated_error"])

CHI10 = fig6["chi_at_phi_10"].to_numpy()          # position of each drawn curve
PHI_LO = float(fig6["phi_min"].iloc[0])
PHI_HI = float(fig6["phi_max"].iloc[0])
RMS_FIT = fig6["fit_rms_decades"].to_numpy()
CHI_ERR_PCT = 100.0 * (10.0 ** RMS_FIT - 1.0)      # the fit rms, expressed in chi

# %% [markdown]
# ## PyMRM implementation
#
# `WettedSphere` in `model.py` solves Eq. 3 with the Robin conditions 4a/4b: one
# spherical finite-volume problem per external condition, combined by Eq. 6. The
# length scale carries the risk:
#
# - $\phi$ is built on $V_p/S_x = R/3$, so on a grid $u = r/R$ the interior equation is
#   $\nabla_u^2 C = (3\phi)^2 C^m$;
# - $\partial C/\partial n$ in Eqs. 4a/4b is per unit $V_p/S_x$ too, so the Robin
#   condition in grid units is $\partial C/\partial u + 3\alpha C = 3\alpha C^*$.
#
# Conventions:
#
# - **Outward normal.** At $u=0$ symmetry is `{a:1, b:0, d:0}`; at $u=1$ the Robin
#   condition is `a=1, b=3α, d=3αC*`, and $\alpha\to\infty$ is the Dirichlet
#   `{a:0, b:1, d:C*}`.
# - **Constant operators assembled once** per boundary condition; `nu=2` in
#   `construct_div` is the sphere.
# - **Layout `(n_u, 1)`**: space first, the single field last, so `NumJac` builds the
#   diagonal Jacobian of the pointwise source.
# - **Newton** from a flat guess with `bounds=(0, None)`, because $C^m$ is undefined
#   below zero for a non-integer order. `solve` raises when `newton` does not converge.

# %%
sph = WettedSphere(n_u=800)
_y = sph.solve(10.0, float(PAPER.alpha_gLs(2.0)))
_r = sph.last_result
print(f"pymrm sphere, n_u = {sph.n_u}: eta = {sph.eta(_y):.8f}, newton status {_r.status} "
      f"(converged), backward error (here {_r.backward_error:.1e})")

# %% [markdown]
# ### The pymrm solve against Table 1
#
# The finite-volume route and the closed form share no code, so the comparison tests
# the length scales and the transcription of the sphere row. A second check needs no
# closed form: integrating Eq. 3 over the pellet gives
# $\eta = \phi^{-2}\,\partial C/\partial n$. `eta_surface` reads that gradient on the
# boundary face with `compute_boundary_values`. It guards the surface read only; a
# wrong geometry or length scale satisfies it as well.

# %%
PHI = np.logspace(np.log10(PHI_LO), np.log10(PHI_HI), 60)
L_CHECK = (0.5, 2.0, 7.0, 10.0)


def table1_devs(solver):
    """max |eta_FV / eta_Table1 - 1| over PHI: per Robin case, and for the Dirichlet one."""
    out = {}
    for L in L_CHECK:
        a = float(PAPER.alpha_gLs(L))
        num = np.array([solver.eta(solver.solve(p, a)) for p in PHI])
        out[L] = float(np.max(np.abs(num / (1.0 / (PHI ** 2 / a + 1.0 / eta_sphere(PHI))) - 1.0)))
    num = np.array([solver.eta(solver.solve(p, np.inf)) for p in PHI])
    out["dirichlet"] = float(np.max(np.abs(num / eta_sphere(PHI) - 1.0)))
    return out


def surface_identity(solver, surface="face"):
    """max |eta_surface / eta - 1| over PHI, Robin (L_m = 2) and Dirichlet."""
    gap = 0.0
    for alpha in (float(PAPER.alpha_gLs(2.0)), np.inf):
        for p in PHI:
            y = solver.solve(p, alpha)
            gap = max(gap, abs(solver.eta_surface(y, p, alpha, surface=surface) / solver.eta(y) - 1.0))
    return gap


DEVS = table1_devs(sph)
ETA_MAXDEV = max(DEVS.values())
SURF_GAP = surface_identity(sph)
lines = ["pymrm finite volume vs Table 1 sphere row, over the digitised phi window"]
for L in L_CHECK:
    lines.append(f"  Robin, a_gLs(L_m={L:<5}) = {float(PAPER.alpha_gLs(L)):5.3f}:  "
                 f"max |dev| = {DEVS[L]:.2e}")
lines.append(f"  Dirichlet (a_gs -> inf)          :  max |dev| = {DEVS['dirichlet']:.2e}")
lines.append(f"  worst anywhere                   :  {ETA_MAXDEV:.2e}")
lines.append(f"\neta from the surface flux vs the volume average, both conditions: "
             f"(here {SURF_GAP:.1e})")
print("\n".join(lines))

# %% [markdown]
# ## Results
#
# ### The figure does not reproduce as printed
#
# The chain is evaluated at the legend's four $L_m$ values and compared with the
# position of the four drawn curves at $\phi = 10$. Deviation is
# (model − figure)/figure throughout.

# %%
L_SHIFT = np.array([0.50, 2.0, 7.0, 10.0])       # 3 printed values reused + 1 reconstruction


def positions(closures=PAPER, length_ratio=3.0, chi10=None):
    """Everything the page derives from the four curve positions at phi = 10.

    Closed form only (no finite-volume solve), so it is cheap to re-run.
    """
    chi10 = CHI10 if chi10 is None else np.asarray(chi10, float)
    out = {"chi_print": chi_collapsed(10.0, L_LEGEND, closures, length_ratio)}
    out["d_printed"] = dev(out["chi_print"], chi10)
    # the L_m that puts each drawn curve where it sits (model.reconstruct_L: a direct
    # root on a bracket that ends where f_e = 1 and is widened until it brackets)
    out["L_rec"] = np.array([reconstruct_L(c, 10.0, closures, length_ratio) for c in chi10])

    # how tightly does chi pin L_m?  d log chi / d log L_m by a central difference
    def lchi(L):
        return np.log(chi_collapsed(10.0, L, closures, length_ratio))

    h = 1e-6
    out["sens"] = np.array([(lchi(L * (1 + h)) - lchi(L * (1 - h))) / (np.log1p(h) - np.log1p(-h))
                            for L in out["L_rec"]])
    out["L_tol_pct"] = CHI_ERR_PCT / np.abs(out["sens"])
    out["L_rec_reldiff_pct"] = (out["L_rec"] / L_SHIFT - 1.0) * 100.0

    # the gaps between adjacent curves, in decades, at phi = 10
    def gaps_for(Ls):
        c = chi_collapsed(10.0, np.asarray(Ls, float), closures, length_ratio)
        return np.log10(c[:-1] / c[1:])

    out["gaps_fig"] = np.log10(chi10[:-1] / chi10[1:])
    out["g_printed"], out["g_shifted"] = gaps_for(L_LEGEND), gaps_for(L_SHIFT)
    out["gap_miss_shift"] = float(np.max(np.abs(out["g_shifted"] - out["gaps_fig"])))
    out["gap_miss_print"] = float(np.max(np.abs(out["g_printed"] - out["gaps_fig"])))
    return out


POS = positions()
d_printed, L_rec = POS["d_printed"], POS["L_rec"]

lines = ["Reading the legend as printed - chi at phi = 10, dev = (model - figure)/figure",
         "  L_m     f_e      a_gLs    model     figure    dev"]
for L, cm, cf, d in zip(L_LEGEND, POS["chi_print"], CHI10, d_printed):
    lines.append(f"  {L:<7.2f} {float(PAPER.f_e(L)):<8.3f} {float(PAPER.alpha_gLs(L)):<8.3f} "
                 f"{cm:<9.4f} {cf:<9.4f} {d*100:+8.1f} %")
print("\n".join(lines))

# %%
display(Markdown(rf"""
The first curve lands at **{d_printed[0]*100:+.1f} %**; the other three are out by
**{d_printed[1]*100:+.0f} %**, **{d_printed[2]*100:+.0f} %** and
**{d_printed[3]*100:+.0f} %**, far outside the reading error of about
{CHI_ERR_PCT.max():.0f} %.
"""))

# %% [markdown]
# ### From the second row down, legend and curves are one row apart
#
# Solve, per drawn curve, for the $L_m$ that puts it where it sits at $\phi = 10$. On
# $0 < L_m < L_{m,1}$, where Eq. 20 reaches $f_e = 1$ at $L_{m,1}$, both $1-f_e$ and
# $1/\alpha_{gLs}$ fall with $L_m$, so $\chi$ falls monotonically to 0 and a positive
# target has exactly one root, which `reconstruct_L` brackets.

# %%
L_tol, sens = POS["L_tol_pct"], POS["sens"]
lines = [f"Bracket upper end, f_e = 1 at L_m = {PAPER.L_full_wetting():.2f}",
         "Reconstructing L_m from each drawn curve's position at phi = 10",
         "  curve  legend   reconstructed   shifted reading   diff     digitisation tol.  is it a test?"]
for i in range(4):
    is_test = "yes - vs a PRINTED value" if i < 3 else "no  - vs a rounded reconstruction"
    lines.append(f"  {i+1:<6} {L_LEGEND[i]:<8.2f} {L_rec[i]:<15.4f} {L_SHIFT[i]:<17.2f} "
                 f"{POS['L_rec_reldiff_pct'][i]:+6.1f} %  +/- {L_tol[i]:4.1f} %          {is_test}")
lines += ["",
          "  (tolerance = the fit's own rms residual, "
          f"{RMS_FIT.min():.3f}-{RMS_FIT.max():.3f} decades = "
          f"{CHI_ERR_PCT.min():.1f}-{CHI_ERR_PCT.max():.1f} % in chi,",
          "   propagated through d log chi / d log L_m = "
          f"{sens[0]:.2f}, {sens[1]:.2f}, {sens[2]:.2f}, {sens[3]:.2f})",
          "",
          "  Curve 4 carries no printed L_m, so its row compares the reconstruction with the",
          "  round number this page adopts for it. That is a rounding residual, not evidence."]
print("\n".join(lines))

# %%
within = np.abs(POS["L_rec_reldiff_pct"][:3]) < L_tol[:3]
display(Markdown(rf"""
Curves 1 to 3 return {L_rec[0]:.3f}, {L_rec[1]:.3f} and {L_rec[2]:.3f}: the legend's
**0.50, 2.0 and 7.0** to within {abs(POS['L_rec_reldiff_pct'][0]):.1f} %,
{abs(POS['L_rec_reldiff_pct'][1]):.1f} % and {abs(POS['L_rec_reldiff_pct'][2]):.1f} %,
{'all' if within.all() else 'not all'} inside the reading error
({L_tol[0]:.0f} %, {L_tol[1]:.0f} %, {L_tol[2]:.0f} % in $L_m$). The printed values
come back in the same order, with 1.0 skipped: no drawn curve belongs to the row
$L_m = 1.0$, and the fourth curve, at $L_m = {L_rec[3]:.2f}$, has no row.

**From the second row down, the legend and the drawn curves disagree by one row**;
the figure cannot show which of the two is wrong. The value 10 used for the fourth
curve below is {L_rec[3]:.2f} rounded, so its agreement is no evidence.
"""))

# %% [markdown]
# ### Both readings, side by side
#
# Lines are the pymrm solve; the markers are the positions of the four drawn curves at
# $\phi = 10$, the same in both panels, with the reading error. On the left the lines
# for $L_m$ = 2 and 7 pass through the markers of the second and third curves, which
# the legend labels 1.0 and 2.0.

# %%
chi_num_shift = {L: np.array([sph.chi(p, L) for p in PHI]) for L in L_SHIFT}
chi_num_print = {L: np.array([sph.chi(p, L) for p in PHI]) for L in L_LEGEND}

fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), sharey=True)
for ax, (title, curves, labels) in zip(
        axes,
        [("Legend as printed: $L_m$ = 0.50, 1.0, 2.0, 7.0", chi_num_print, L_LEGEND),
         ("Moved by one row: $L_m$ = 0.50, 2.0, 7.0, 10*", chi_num_shift, L_SHIFT)]):
    for i, L in enumerate(labels):
        ax.loglog(PHI, curves[L], color=COL[i], lw=1.5,
                  label=rf"pymrm, $L_m$ = {L:g}" + ("*" if L == 10.0 else ""))
        ax.errorbar(10.0, CHI10[i], yerr=[[CHI10[i] * (1 - 10 ** -RMS_FIT[i])],
                                          [CHI10[i] * (10 ** RMS_FIT[i] - 1)]],
                    fmt="o", color=COL[i], mfc="none", ms=8, capsize=3,
                    label=f"drawn curve {i+1}")
    ax.set_xlabel(r"Thiele modulus  $\phi$")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
axes[0].set_ylabel(r"$\chi = [\eta_o - \eta_o(f_e{=}1)]\,/\,\eta_o(f_e{=}1)$")
fig.suptitle("Herskowitz & Smith (1983) Figure 6, a calculation: positions of the drawn curves (markers)\n"
             "and the pymrm solve of the same model (lines).  * = read back from the curve, not printed",
             fontsize=9)
fig.tight_layout()
plt.show()

# %%
def dev10_shifted(closures=PAPER, solver=sph):
    """Finite-volume chi at phi = 10 against the drawn curves, legend moved by one row."""
    return dev([solver.chi(10.0, L, closures=closures) for L in L_SHIFT], CHI10)


d10_shift = dev10_shifted()
display(Markdown(rf"""
At $\phi = 10$ the moved legend gives
**{d10_shift[0]*100:+.1f} %, {d10_shift[1]*100:+.1f} %, {d10_shift[2]*100:+.1f} %**
and {d10_shift[3]*100:+.1f} %, against {d_printed[0]*100:+.0f} %,
{d_printed[1]*100:+.0f} %, {d_printed[2]*100:+.0f} % and {d_printed[3]*100:+.0f} % as
printed. Nothing is fitted for the first three. The {d10_shift[3]*100:+.1f} % of the
fourth is what rounding {L_rec[3]:.2f} to 10 costs.
"""))

# %% [markdown]
# ### Can the printed legend be kept?
#
# Four ways to keep the printed legend, each given its best chance:
#
# - **A mis-calibrated $\chi$ axis.** A constant factor on $\chi$ leaves the gaps
#   between adjacent curves, in decades, unchanged. The gaps are the same four
#   positions, not a second witness.
# - **ALT A, a finite $\alpha_{gs}$**, fitted per curve. $\chi$ rises monotonically with
#   $\alpha_{gs}$, from $f_e - 1$ to the collapsed value, so there is one root when a
#   curve sits below that limit (`alpha_gs_for`).
# - **ALT B, another $f_e$ per curve**, with Eq. 21 unchanged. The collapsed $\chi$ is
#   linear in $f_e$.
# - **ALT C, another $\alpha_{gLs}$ per curve**, with the $f_e$ printed in the figure.

# %%
def alternatives(closures=PAPER, fe_figure=FE_PRINTED):
    """ALT A (alpha_gs), ALT B (f_e) and ALT C (alpha_gLs) per curve, printed reading kept."""
    alt_a = []
    for L, c in zip(L_LEGEND, CHI10):
        # a root exists only below the alpha_gs -> inf limit (no root is a result, not a failure)
        alt_a.append(alpha_gs_for(c, 10.0, L, closures)
                     if float(closures.f_e(L)) < 1.0 and c < float(chi_collapsed(10.0, L, closures))
                     else np.nan)
    alt_a = np.array(alt_a)
    # chi = (1 - f_e) eta_s(10) 10^2 / a_gLs is linear in f_e
    alt_b = 1.0 - CHI10 * closures.alpha_gLs(L_LEGEND) / (float(eta_sphere(10.0)) * 100.0)
    alt_c = (1.0 - fe_figure) * float(eta_sphere(10.0)) * 100.0 / CHI10
    return {"alt_a": alt_a, "alt_b": alt_b, "alt_c": alt_c,
            "a_spread": float(np.nanmax(alt_a) / np.nanmin(alt_a))}


ALT = alternatives()
alt_a, alt_b, alt_c = ALT["alt_a"], ALT["alt_b"], ALT["alt_c"]
gaps_fig, g_printed, g_shifted = POS["gaps_fig"], POS["g_printed"], POS["g_shifted"]
GAP_MISS_SHIFT, GAP_MISS_PRINT = POS["gap_miss_shift"], POS["gap_miss_print"]

lines = ["Gaps between adjacent curves, in decades, at phi = 10",
         "                        1->2    2->3    3->4"]
for name, g in (("figure", gaps_fig), ("L_m = 0.5,1,2,7", g_printed), ("L_m = 0.5,2,7,10", g_shifted)):
    lines.append(f"  {name:<20}  {g[0]:6.3f}  {g[1]:6.3f}  {g[2]:6.3f}")
lines += ["", "What the printed legend needs, per curve",
          "  L_m     ALT A: alpha_gs   ALT B: f_e   Eq. 20    f_e printed   ALT C: alpha_gLs   Eq. 21"]
for k, L in enumerate(L_LEGEND):
    lines.append(f"  {L:<7.2f} {alt_a[k]:<17.1f} {alt_b[k]:<12.4f} {float(PAPER.f_e(L)):<9.4f} "
                 f"{FE_PRINTED[k]:<13.2f} {alt_c[k]:<18.2f} {float(PAPER.alpha_gLs(L)):.2f}")
print("\n".join(lines))

# %%
_e21 = PAPER.alpha_gLs(L_LEGEND)
display(Markdown(rf"""
- **Axis:** the printed legend misses the gaps by up to {GAP_MISS_PRINT:.3f} decades,
  the moved one by {GAP_MISS_SHIFT:.3f}. A constant factor on $\chi$ does not save it.
- **ALT A** needs $\alpha_{{gs}}$ = {alt_a[0]:.0f}, {alt_a[1]:.1f}, {alt_a[2]:.1f} and
  {alt_a[3]:.1f}, a spread of {ALT['a_spread']:.0f} times, where the paper assumes one
  very large value.
- **ALT B** needs $f_e$ = {alt_b[0]:.4f}, {alt_b[1]:.4f}, {alt_b[2]:.4f} and
  {alt_b[3]:.4f}, which is not the $f_e$ column printed in the figure.
- **ALT C** needs $\alpha_{{gLs}}$ = {alt_c[0]:.2f}, {alt_c[1]:.2f}, {alt_c[2]:.2f} and
  {alt_c[3]:.2f}: {alt_c[2] / alt_c[1]:.1f} times larger at $L_m$ = 2.0 than at 1.0, and not
  larger at 7.0. Eq. 21 rises by {100 * (_e21[2] / _e21[1] - 1):.0f} % and
  {100 * (_e21[3] / _e21[2] - 1):.0f} % over the same steps.

A different correlation could have the shape the printed legend asks for: the $f_e$
values of ALT B give it. So the gaps alone do not exclude the printed legend. The
figure and the paper do: the $f_e$ printed beside each $L_m$ is that of Eq. 20, the
$\alpha_{{gLs}}$ it then takes (ALT C) is not that of a mass transfer coefficient that rises
steadily with the liquid rate, and with Eqs. 20 and 21 as printed the second and third curves fall on the $L_m$ of the third and
fourth legend rows.
"""))

# %% [markdown]
# ## Validation
#
# Every check is followed by a deliberate break: a defect it should catch is injected
# and the number is measured again.
#
# | # | check | what it is |
# |---|---|---|
# | 1 | Eq. 20 vs the $f_e$ printed inside the figure | printed intermediate |
# | 2 | pymrm finite volume vs Table 1's sphere row | independent routes |
# | 3 | grid convergence of the pymrm solve | discretisation |
# | 4 | the reconstructed $L_m$ vs the printed 0.50, 2.0, 7.0 | reconstruction |
# | 5 | the size of $\alpha_{gs}$ | sweep |
#
# The collapse identity printed above is the same algebra written twice. It cannot
# fail for a wrong coefficient and is marked structural.
#
# ### 1, 2 and 4, and what breaks them

# %%
def check_eq20(closures=PAPER):
    """max |Eq. 20 - printed f_e| over the four legend rows."""
    return float(np.max(np.abs(closures.f_e(L_LEGEND) - FE_PRINTED)))


def check_pymrm_vs_table1(n_u=800, nu=2, n_scale=3.0, L=2.0, phis=None):
    """max relative deviation of the finite-volume eta from Table 1's sphere row."""
    s = WettedSphere(n_u=n_u, nu=nu, n_scale=n_scale)
    a = float(PAPER.alpha_gLs(L))
    ps = PHI if phis is None else np.asarray(phis, float)
    num = np.array([s.eta(s.solve(p, a)) for p in ps])
    ana = 1.0 / (ps ** 2 / a + 1.0 / eta_sphere(ps))
    return float(np.max(np.abs(num / ana - 1.0)))


def check_reconstruction(closures=PAPER, chi_scale=1.0):
    """The three reconstructed L_m that the shift hypothesis predicts to be 0.5/2/7.

    Returns the max relative distance from those printed values. `chi_scale`
    corrupts the ORDINATE calibration instead of the algebra.
    """
    return float(max(abs(reconstruct_L(c, 10.0, closures) / t - 1.0)
                     for c, t in zip(CHI10[:3] * chi_scale, [0.5, 2.0, 7.0])))


BASE = {"eq20": check_eq20(), "pymrm": check_pymrm_vs_table1(), "recon": check_reconstruction()}
print("baselines:", {k: f"{v:.3e}" for k, v in BASE.items()})

# %%
EQ20_DEFECTS = [("Eq. 20 exponent 0.1 -> 0.01", Closures(fe_expo=0.01), "mis-read superscript"),
                ("Eq. 20 exponent 0.1 -> 0.7", Closures(fe_expo=0.7), "mis-read superscript"),
                ("Eq. 20 coefficient 0.77 -> 0.87", Closures(fe_coef=0.87), "mis-read digit")]
EQ21_DEFECTS = [
    ("Eq. 21: 6.91 -> 6.31", Closures(c21=(1.05, 0.3, 6.31, 0.6)), "mis-read digit"),
    ("Eq. 21: 6.91 -> 6.71", Closures(c21=(1.05, 0.3, 6.71, 0.6)), "mis-read digit"),
    ("Eq. 21: 6.91 -> 7.91", Closures(c21=(1.05, 0.3, 7.91, 0.6)), "mis-read digit"),
    ("Eq. 21: 1.05 -> 1.95", Closures(c21=(1.95, 0.3, 6.91, 0.6)), "mis-read digit"),
    ("Eq. 21 exponent 0.6 -> 0.5", Closures(c21=(1.05, 0.3, 6.91, 0.5)), "mis-read superscript, 2nd term"),
    ("Eq. 21 exponent 0.6 -> 0.7", Closures(c21=(1.05, 0.3, 6.91, 0.7)), "mis-read superscript, 2nd term"),
    ("Eq. 21 exponents 0.3/0.6 -> 0.5/0.5", Closures(c21=(1.05, 0.5, 6.91, 0.5)), "mis-read superscripts")]
SOLVER_DEFECTS = [("nu = 0 (slab) not sphere", dict(nu=0), "wrong geometry"),
                  ("nu = 1 (cylinder) not sphere", dict(nu=1), "wrong geometry"),
                  ("Robin scale 3 -> 1 (n per R)", dict(n_scale=1.0), "length scale of dC/dn"),
                  ("Robin scale 3 -> 9", dict(n_scale=9.0), "length scale of dC/dn"),
                  ("n_u = 10", dict(n_u=10), "under-resolved grid"),
                  ("n_u = 50", dict(n_u=50), "under-resolved grid")]
SCALE_DEFECTS = [("chi axis calibration x1.05", 1.05), ("chi axis calibration x0.95", 0.95)]

rows = [("(baseline)", BASE["eq20"], BASE["pymrm"], BASE["recon"], "")]
for lab, cl, note in EQ20_DEFECTS:
    rows.append((lab, check_eq20(cl), None, check_reconstruction(cl), note))
for lab, kw, note in SOLVER_DEFECTS:
    rows.append((lab, None, check_pymrm_vs_table1(**kw), None, note))
for lab, cl, note in EQ21_DEFECTS:
    rows.append((lab, None, None, check_reconstruction(cl),
                 note + (" - IMPROVES the metric" if lab.endswith("7.91") else "")))
for lab, f in SCALE_DEFECTS:
    rows.append((lab, None, None, check_reconstruction(chi_scale=f),
                 "ordinate scale error, not a transcription defect"))

w = max(len(r[0]) for r in rows)
lines = [f"{'injected defect':<{w}}  {'check 1':>10}  {'check 2':>10}  {'check 4':>10}   note",
         "-" * (w + 50)]
for lab, a, b, c, n in rows:
    cells = [f"{v:10.3e}" if v is not None else " " * 10 for v in (a, b, c)]
    lines.append(f"{lab:<{w}}  {cells[0]}  {cells[1]}  {cells[2]}   {n}")
print("\n".join(lines))

# %%
# --- check 4's real limits, measured rather than asserted --------------------
def check4_limits(chi_scale=1.0):
    """The transcription defects check 4 would not reject, with the curve positions
    read at ordinate scale `chi_scale`. Returns the tolerance, the defect values,
    the best unrejected defect and the baseline."""
    tol = positions(chi10=CHI10 * chi_scale)["L_tol_pct"][:3]
    vals = {lab: check_reconstruction(cl, chi_scale) for lab, cl, _ in EQ20_DEFECTS + EQ21_DEFECTS}
    unrej = sorted((v, lab) for lab, v in vals.items() if v * 100 < tol.min())
    return {"tol_min": float(tol.min()), "tol_max": float(tol.max()), "values": vals,
            "unrejected": unrej, "best": unrej[0][0], "best_label": unrej[0][1],
            "base": check_reconstruction(chi_scale=chi_scale)}


C4 = check4_limits()
L_TOL_MIN = C4["tol_min"]
CHECK4_BEST_DEFECT = C4["best"]
# WHY: at L_m ~ 1 the first term of Eq. 21 carries almost all of 1/alpha_gLs


def share_first(closures=PAPER, L=1.0):
    c = closures.c21
    inv1, inv2 = 1.0 / (c[0] * L ** c[1]), 1.0 / (c[2] * L ** c[3])
    return inv1 / (inv1 + inv2)


SHARE_FIRST = share_first()
S_UP = check_reconstruction(chi_scale=1.05)
S_DN = check_reconstruction(chi_scale=0.95)

display(Markdown(rf"""
Checks 1 and 2 move by a large factor under every defect aimed at them. **Check 4 is
only as sharp as the reading of the figure**, {L_TOL_MIN:.1f} to {C4['tol_max']:.0f} %
in $L_m$. {len(C4['unrejected'])} of the injected defects stay below its tightest bar,
all in the $6.91\,L_m^{{0.6}}$ term of Eq. 21, and one, `{C4['best_label']}`, gives
{CHECK4_BEST_DEFECT*100:.2f} % where the undamaged chain gives {BASE['recon']*100:.2f} %.
At $L_m = 1$ the $1.05\,L_m^{{0.3}}$ term carries {SHARE_FIRST*100:.0f} % of
$1/\alpha_{{gLs}}$, so the figure says little about the other one. A +5 % or −5 %
error of the $\chi$ scale gives {S_UP*100:.1f} % or {S_DN*100:.1f} %, about the reading
error itself.
"""))

# %% [markdown]
# ### 3. Grid convergence
#
# Table 1 is the exact solution of the uniform Robin sphere at $m = 1$, so the
# difference is the discretisation error. The order is measured at three Thiele moduli,
# because the surface layer is thinnest at the largest one. The round-off floor is
# measured by solving the finest grid twice, through `newton` and by a direct LU with
# another column ordering; every error used lies at least 1e3 times above the declared
# bound on that gap.

# %%
GRIDS = (50, 100, 200, 400, 800, 1600, 3200)
PHI_GRID = (2.0, 10.0, PHI_HI)
NOISE_BOUND = 1e-11          # declared bound on the relative round-off of eta


def grid_errors(phi, grids=GRIDS, L=2.0, ref_factor=1.0):
    """|eta_FV / eta_Table1 - 1| on each grid (Robin, L_m = 2)."""
    a = float(PAPER.alpha_gLs(L))
    ana = ref_factor / (phi ** 2 / a + 1.0 / eta_sphere(phi))
    out = []
    for n in grids:
        s = WettedSphere(n_u=n)
        out.append(abs(s.eta(s.solve(phi, a)) / ana - 1.0))
    return np.array(out)


def orders(errs):
    """Observed orders between successive grids, read as doublings."""
    return np.log2(errs[:-1] / errs[1:])


def two_solver_gap(phi, n_u=GRIDS[-1], L=2.0):
    """|eta(newton) / eta(direct LU, natural ordering) - 1| on one grid."""
    s = WettedSphere(n_u=n_u)
    a = float(PAPER.alpha_gLs(L))
    lap, lap_bc = s.operators(a, 1.0)
    A = lap - (3.0 * phi) ** 2 * eye_array(n_u, format="csc")
    y_lu = splu(A, permc_spec="NATURAL").solve(-lap_bc.ravel())
    return abs(s.eta(s.solve(phi, a)) / s.eta(y_lu) - 1.0)


GRIDS_HI = GRIDS + (6400,)   # phi_max only: past the maximum of the observed rate
GRIDS_OF = {2.0: GRIDS, 10.0: GRIDS, PHI_HI: GRIDS_HI}
ERRS = {p: grid_errors(p, GRIDS_OF[p]) for p in PHI_GRID}
ORD = {p: orders(e) for p, e in ERRS.items()}
NOISE_GAP = max(two_solver_gap(p, GRIDS_OF[p][-1]) for p in PHI_GRID)
ERR_OVER_NOISE = min(e[-1] for e in ERRS.values()) / NOISE_BOUND
GRID_ORDER = float(max(ORD[PHI_HI]))          # the largest observed rate at phi_max
GRID_ORDER_AT = GRIDS_HI[int(np.argmax(ORD[PHI_HI]))]   # the coarser grid of that pair
GRID_ORDER_MIN = float(ORD[PHI_HI][0])

lines = ["|eta_FV / eta_Table1 - 1|, Robin, L_m = 2, and the observed order per doubling",
         "  n_u   " + "".join(f"   phi = {p:<5.4g}      " for p in PHI_GRID)]
for k, n in enumerate(GRIDS_HI):
    lines.append(f"  {n:<6}" + "".join(
        (f"  {ERRS[p][k]:.3e}  {'' if k == 0 else f'{ORD[p][k-1]:5.3f}':>5}    "
         if k < len(ERRS[p]) else " " * 23) for p in PHI_GRID).rstrip())
lines += ["",
          f"round-off floor: two-solver gap on each finest grid (here {NOISE_GAP:.1e}), "
          f"declared bound {NOISE_BOUND:.0e}",
          f"smallest finest-grid error over that bound: {ERR_OVER_NOISE:.2g}"]
print("\n".join(lines))

# %%
display(Markdown(rf"""
**The scheme is second order; the larger rates at large $\phi$ are pre-asymptotic.**
At $\phi = 2$ the observed order is **{ORD[2.0][-1]:.3f}** on the finest pair, at
$\phi = 10$ {ORD[10.0][-1]:.3f} and still falling. At $\phi = {PHI_HI}$ it rises from
{GRID_ORDER_MIN:.2f} to {GRID_ORDER:.2f} (between $n_u$ = {GRID_ORDER_AT} and
{2 * GRID_ORDER_AT}) and falls to {ORD[PHI_HI][-1]:.2f} on the finest pair. At
$n_u = {sph.n_u}$ the solve meets Table 1 to {ETA_MAXDEV:.1e}, and the smallest break of
check 2 moves that check by a factor of
{min(r[2] for r in rows[1:] if r[2] is not None) / BASE['pymrm']:.0f}.
"""))

# %% [markdown]
# ### 5. How large must the gas-solid Biot number be?
#
# The paper says "very large"; this page takes it as infinite. The sweep shows the
# gain at a finite $\alpha_{gs}$ and the $L_m$ that the four curves return with it.

# %%
def ags_cost(ags, phi=30.0, L=2.0, length_ratio=3.0):
    """chi at a finite alpha_gs relative to the alpha_gs -> inf limit, minus 1."""
    return float(chi_table1(phi, L, alpha_gs=ags, length_ratio=length_ratio)
                 / chi_collapsed(phi, L, length_ratio=length_ratio) - 1)


def L_rec_finite(ags):
    """The L_m that puts each drawn curve in its place at phi = 10, for a finite alpha_gs."""
    return np.array([brentq(lambda L: float(chi_table1(10.0, L, alpha_gs=ags)) - c,
                            1e-2, PAPER.L_full_wetting(), xtol=1e-12) for c in CHI10])


def L_rec_finite_worst(ags):
    """Largest distance (%) of the first three from the printed 0.50, 2.0 and 7.0."""
    return float(np.max(np.abs(L_rec_finite(ags)[:3] / L_SHIFT[:3] - 1.0))) * 100


lines = ["  a_gs    chi / chi(inf) - 1 at L_m = 2        L_m returned by the four curves",
         "          phi=2      phi=10     phi=30"]
for ags in (100.0, 300.0, 1000.0):
    lines.append(f"  {ags:<6.0f} " + "".join(f"{ags_cost(ags, p)*100:+9.2f}%" for p in (2.0, 10.0, 30.0))
                 + "      " + "".join(f"{v:8.3f}" for v in L_rec_finite(ags)))
AGS_1000_AT30 = ags_cost(1000.0)
AGS300_WORST = L_rec_finite_worst(300.0)
CHI_AGS_LOW = float(chi_table1(10.0, 2.0, alpha_gs=0.8))
lines += ["", f"a_gLs is {float(PAPER.alpha_gLs(0.5)):.2f} to {float(PAPER.alpha_gLs(10.0)):.2f} over the "
          "four curves"]
print("\n".join(lines))
display(Markdown(rf"""
The reconstruction needs a large $\alpha_{{gs}}$, not an infinite one: at 300 it still
returns the three printed values within {AGS300_WORST:.1f} %. At $\phi = 30$ and
$L_m = 2$ the gain itself is {abs(AGS_1000_AT30)*100:.1f} % lower for
$\alpha_{{gs}} = 1000$ than for the limit. The gain turns into a loss when
$\alpha_{{gs}}$ is below $\alpha_{{gLs}}$: at $L_m = 2$ and $\phi = 10$,
$\alpha_{{gs}} = 0.8$ against $\alpha_{{gLs}}$ = {float(PAPER.alpha_gLs(2.0)):.2f} gives
$\chi$ = {CHI_AGS_LOW:.2f}.
"""))

# %% [markdown]
# ### What none of this can detect
#
# - **An error of the Eq. 6 superposition.** Closed form, pymrm solve and
#   reconstruction all use it; for its accuracy the page relies on the comparisons the
#   paper reports (Background).
# - **An error in the constants of Eq. 21.** The Goto & Smith and Specchia correlations
#   behind them were not consulted.
# - **A truncated Newton iteration at $m = 1$.** The problem is linear and the first
#   step lands on the solution (below); `WettedSphere.solve` raises instead when
#   `newton` does not converge.
# - **Whether the model is right.** Figure 6 contains no measurements.

# %%
def first_step_dev(m, n_u=200, phi=10.0, L=2.0):
    """|eta(first Newton iterate) / eta(converged) - 1| for an integer reaction order m.

    Plain Newton without bounds, so that the first step is the full Newton step
    (an integer order needs no bound at 0).
    """
    s = WettedSphere(n_u=n_u)
    a = float(PAPER.alpha_gLs(L))
    iterates = []
    r = newton(lambda y: s.residual(y, phi, a, 1.0, m), np.ones(s.shape), tol=s.tol,
               maxfev=60, callback=lambda x, g: iterates.append(x.copy()))
    if not r.success:
        raise RuntimeError(f"first_step_dev at m = {m:g}: {r.message}")
    return abs(s.eta(iterates[0], m) / s.eta(r.x, m) - 1.0)


M1_FIRST = first_step_dev(1)
print(f"m = 1 is linear: the first Newton step's eta is the converged one to (here {M1_FIRST:.1e})")

# %% [markdown]
# ### Claims: what each number is, and how it is checked
#
# Every number the page states is registered once: a **value** is held to a relative
# tolerance of the committed baseline, a **bound** to its stated limits, an **exact**
# result is a count (`docs/claims-design.md` in the gallery repository).

# %%
# --- the finding: reconstruction and the two readings at phi = 10 -------------------------
for i in range(4):
    claims.value(f"L_rec_curve{i+1}", L_rec[i], rtol=1e-6, note="brentq, xtol 1e-12")
for i in range(3):
    claims.value(f"L_rec_tol_curve{i+1}_pct", L_tol[i], rtol=1e-6,
                 note="fit rms propagated through d log chi / d log L_m")
for i in range(4):
    claims.value(f"chi10_dev_printed_curve{i+1}_pct", d_printed[i] * 100, rtol=1e-6,
                 note="closed form")
    claims.value(f"chi10_dev_shifted_curve{i+1}_pct", d10_shift[i] * 100, rtol=1e-4,
                 note="finite volume, n_u = 800")
claims.value("chi10_dev_shifted_worst", float(np.max(np.abs(d10_shift))), rtol=1e-4)
claims.value("chi10_dev_printed_worst", float(np.max(np.abs(d_printed))), rtol=1e-6)
claims.value("gap_miss_shifted_decades", GAP_MISS_SHIFT, rtol=1e-6)
claims.value("gap_miss_printed_decades", GAP_MISS_PRINT, rtol=1e-6)
# --- check 1, check 4 and its limits ------------------------------------------------------------
claims.value("eq20_max_abs_err_vs_printed", BASE["eq20"], rtol=1e-6)
claims.value("recon_check_baseline", BASE["recon"], rtol=1e-6)
claims.value("recon_check_best_unrejected_defect", CHECK4_BEST_DEFECT, rtol=1e-6)
claims.count("recon_check_n_unrejected", list(C4["values"].values()), L_TOL_MIN / 100,
             min_margin=0.05, above=False,
             note="transcription defects below the tightest check-4 tolerance; margin relative")
claims.value("recon_check_chi_scale_up", S_UP, rtol=1e-6)
claims.value("recon_check_chi_scale_dn", S_DN, rtol=1e-6)
claims.value("eq21_first_term_resistance_share_at_Lm1", SHARE_FIRST, rtol=1e-9)
# --- check 2, the identities and the grid ------------------------------------------------------------
claims.value("pymrm_vs_table1_maxdev", ETA_MAXDEV, note="n_u = 800, Dirichlet at phi_max")
claims.value("pymrm_vs_table1_L2", BASE["pymrm"], note="n_u = 800, Robin, L_m = 2")
claims.bound("surface_flux_identity", SURF_GAP, max=1e-10, basis="identity",
             note="eta from the face gradient against the volume average, n_u = 800")
claims.bound("collapse_identity", IDENTITY, max=1e-12, basis="identity", structural=True,
             note="the same algebra written twice; a corrupted sphere term leaves it unmoved")
claims.value("grid_order", GRID_ORDER, note="largest observed rate at phi_max: pre-asymptotic")
claims.value("grid_order_coarsest_phimax", GRID_ORDER_MIN, note="phi_max, n_u 50 -> 100")
claims.bound("grid_order_finest_phi2", ORD[2.0][-1], min=1.95, max=2.05, basis="theory",
             note="second-order scheme, n_u 1600 -> 3200")
claims.bound("grid_order_finest_phi10", ORD[10.0][-1], min=2.0, max=3.0, basis="theory",
             note="a h^2 + b h^3 with a, b of one sign: orders between 2 and 3")
claims.bound("grid_order_finest_phimax", ORD[PHI_HI][-1], min=2.0, max=3.0, basis="theory",
             note="a h^2 + b h^3 with a, b of one sign: orders between 2 and 3")
claims.bound("grid_two_solver_gap", NOISE_GAP, max=NOISE_BOUND, basis="tolerance",
             note="newton against natural-ordering LU on each finest grid, three phi")
claims.bound("grid_finest_err_over_noise", ERR_OVER_NOISE, min=1e3, basis="tolerance",
             note="smallest finest-grid error over the declared round-off bound 1e-11")
claims.bound("m1_first_step_rel_dev", M1_FIRST, max=1e-7, basis="tolerance",
             note="m = 1 is linear: the first step is off only by NumJac's finite-difference "
                  "Jacobian, relative accuracy about 1e-8")
# --- the alpha_gs audit and the alternatives ----------------------------------------------------
claims.value("ags_1000_at_phi30_pct", abs(AGS_1000_AT30) * 100, rtol=1e-6)
for i in range(4):
    claims.value(f"alt_a_alpha_gs_curve{i+1}", alt_a[i], rtol=1e-6, note="brentq, xtol 1e-10")
for i in range(4):
    claims.value(f"alt_c_alpha_gLs_curve{i+1}", alt_c[i], rtol=1e-6, note="closed form, f_e as printed in the figure")
claims.value("alt_a_spread", ALT["a_spread"], rtol=1e-6)
claims.value("chi_reading_error_worst_pct", float(CHI_ERR_PCT.max()), rtol=1e-6, note="largest rms residual of the straight-line fits, in chi")
claims.value("L_rec_alpha_gs_300_worst_pct", AGS300_WORST, rtol=1e-6, note="closed form, brentq")
claims.value("chi_model_L05_phimax", float(chi_num_shift[0.5][-1]), rtol=1e-3,
             note="finite volume, L_m = 0.5, phi = 45.5")

# %% [markdown]
# ## What pymrm adds
#
# **For Figure 6 itself, nothing.** The figure is the evaluation of a closed form that
# the paper prints. The pymrm solve is an independent route to the same numbers, which
# makes the transcription of Table 1 a claim that can fail.
#
# **1. Reaction orders other than one, computed.** Table 1 is for $m = 1$. For other
# orders the paper prints the same superposition as its Eq. 7 and credits Goto et al.
# (1981) with a numerical solution for the sphere and explicit approximations for any
# kinetics (page 5). This page evaluates it with pymrm for $m$ = 1.5 and 2.

# %%
def order_ratios(m_hi=2.0, phis=(2.0, 5.0, 10.0, 20.0, PHI_HI), L=2.0):
    """chi at L_m = 2 for m = 1, 1.5 and m_hi, per phi."""
    return np.array([[sph.chi(p, L, m=mm) for mm in (1.0, 1.5, m_hi)] for p in phis])


ROWS_M = order_ratios()
lines = ["chi at L_m = 2 for three reaction orders",
         "  phi      m=1        m=1.5      m=2       (m=2)/(m=1)"]
for p, r in zip((2.0, 5.0, 10.0, 20.0, PHI_HI), ROWS_M):
    lines.append(f"  {p:<8.4g} {r[0]:<10.4f} {r[1]:<10.4f} {r[2]:<10.4f} {r[2]/r[0]:.3f}")
lines.append("(m=2)/(m=1) at phi = 2 and 45.5 for other L_m:")
for L in (0.5, 7.0):
    _q = order_ratios(phis=(2.0, PHI_HI), L=L)
    lines.append(f"  L_m = {L:<4g} " + "  ".join(f"{r[2]/r[0]:.3f}" for r in _q))
print("\n".join(lines))
M_RATIO_LO = ROWS_M[0][2] / ROWS_M[0][0]
M_RATIO_HI = ROWS_M[-1][2] / ROWS_M[-1][0]

# %%
display(Markdown(rf"""
At $L_m = 2$ and equal $\phi$, a second-order reaction gains
{(M_RATIO_LO-1)*100:.0f} % more from partial wetting than a first-order one at
$\phi = 2$ and {abs(M_RATIO_HI-1)*100:.0f} % less at $\phi = {PHI_HI}$. At the other two
$L_m$ of the table the sign changes in the same way and the size differs.
"""))
claims.value("m2_over_m1_excess_phi2_pct", (M_RATIO_LO - 1) * 100, rtol=1e-3)
claims.value("m2_over_m1_excess_phimax_pct", (M_RATIO_HI - 1) * 100, rtol=1e-3)

# %% [markdown]
# **2. The assumptions as arguments.** $\alpha_{gs}$, $C^*_L$ and the reaction order are
# arguments of one function.
#
# What pymrm does **not** add here: the page does not lift the Eq. 6 superposition. The
# paper cites exact solutions of the partly wetted pellet (pages 4 and 5).

# %% [markdown]
# ## Reuse
#
# | you want | change |
# |---|---|
# | a different pellet geometry | `WettedSphere(nu=0, n_scale=1)` slab, `WettedSphere(nu=1, n_scale=2)` cylinder: `n_scale` is $R/(V_p/S_x)$, that is `nu + 1`, so 3 only for the sphere (checked below). `eta` is then right for the shape; `chi` still takes $\alpha_{gLs}$ from Eq. 21, which is for spheres of 1.5 mm, so evaluate Eq. 4d for the shape and pass the result as `c21` of a `Closures` (see the row on correlations) |
# | a different reaction order, $m$ of 1 or more | `sph.chi(phi, L_m, m=...)`. Below one a deep pellet has a core without reactant and `solve` stops with an error (seen for $m$ = 0.5 from $\phi$ of about 1.2) |
# | a finite gas-side resistance | `sph.chi(..., alpha_gs=...)`; see the sweep in Validation |
# | a nonvolatile reactant | `sph.chi(..., alpha_gs=0)` returns $f_e - 1$ at every $\phi$ for $m$ = 1 (for $m$ = 2 `solve` stops with an error), the loss of a deep pellet; for this case the paper gives a separate expression, Eq. 8 (page 5) |
# | a liquid below saturation | `C_star_L` on `chi` (checked below); the reference is, as in this page's calculation of Figure 6, a pellet with $f_e = 1$ in the same liquid and with the same $\alpha_{gLs}$. Eq. 21 has the $f_e$ of Eq. 20 inside, so this is not the pellet of a fully wetted bed: that one has a different $\alpha_{gLs}$ |
# | a different wetting or mass-transfer correlation | a `Closures` with other constants (`fe_coef`, `fe_expo`, `c21`), passed as `closures=`; Eq. 21 also contains the $f_e$ of Eq. 20, so a new wetting correlation needs a new `c21` too, and it contains the caption's conditions, so another system needs Eq. 4d evaluated again |
# | the fully wetted pellet | `sph.solve(phi, alpha_gLs)` and `sph.eta`; with `alpha = np.inf` it is `B1.1`'s Dirichlet pellet |
#
# **Related pages.** `G1.7` (the hydrodynamics of the same reactor, including the
# hold-up), `B1.1` (the Dirichlet pellet), `B1.4` (the Weisz-Prater criterion),
# `F3.1` (the gas–liquid film that $\alpha_{gLs}$ lumps). `B1.1` and `B1.4` define the
# Thiele modulus on the radius $R$: for the sphere their $\phi$ is $3\phi$ of this page,
# and the $\Phi = r_\mathrm{obs}R^2/(D_ec_0)$ of `B1.4` equals $9\,\eta_o\,\phi^2$ here
# when its $c_0$ is the $C_L$ that scales the concentrations here.
#
# %%
# The limit of the wetting correlation, and what the paper asks for at low L_m.
L_LIM = PAPER.L_full_wetting()
try:
    sph.chi(10.0, 2.0 * L_LIM)
    GUARD_MSG = "no error"
except ValueError as err:
    GUARD_MSG = str(err)
_dfe = 0.05                                    # error in f_e at L_m = 2, Eq. 21 and the gas side unchanged
_shift = Closures(fe_coef=PAPER.fe_coef + _dfe / 2.0 ** PAPER.fe_expo)
CHI_FE_ERR = abs(float(chi_table1(10.0, 2.0, closures=_shift)) / float(chi_table1(10.0, 2.0)) - 1.0)
display(Markdown(rf"""
**Range.** `chi` and `chi_table1` take $f_e$ from Eq. 20, which reaches 1 at
$L_m$ = {L_LIM:.1f} kg/(m² s), and raise a `ValueError` above it (at
$L_m$ = {2.0*L_LIM:.1f}: `{GUARD_MSG}`). `eta_o_table1` and `chi_collapsed`
do not check this. For $L_m$ below 10 and $\phi \gg 1$ the paper asks for
a wetting efficiency measured in the reaction system (page 8): at $L_m = 2$ and
$\phi = 10$ an error of {_dfe} in $f_e$, with $\alpha_{{gLs}}$ held fixed, changes $\chi$ by {CHI_FE_ERR*100:.0f} %.
"""))

# %%
def geometry_reuse(nu, n_scale):
    """max |eta_FV / eta_exact - 1| over PHI for a Dirichlet slab (nu=0) or cylinder (nu=1)."""
    s = WettedSphere(n_u=800, nu=nu, n_scale=n_scale)
    num = np.array([s.eta(s.solve(p, np.inf)) for p in PHI])
    exact = np.tanh(PHI) / PHI if nu == 0 else i1e(2 * PHI) / (PHI * i0e(2 * PHI))
    return float(np.max(np.abs(num / exact - 1.0)))


REUSE = {"slab": geometry_reuse(0, 1.0), "cylinder": geometry_reuse(1, 2.0)}
REUSE_WRONG = {"slab": geometry_reuse(0, 3.0), "cylinder": geometry_reuse(1, 3.0)}
print("The Reuse geometries against Table 1's slab and cylinder rows (alpha -> inf), n_u = 800")
for k in REUSE:
    print(f"  {k:<9} n_scale as in the table: max |dev| = {REUSE[k]:.2e};   "
          f"with the sphere's n_scale = 3: {REUSE_WRONG[k]:.2e}")
claims.value("reuse_slab_vs_table1", REUSE["slab"], note="nu = 0, n_scale = 1")
claims.value("reuse_cylinder_vs_table1", REUSE["cylinder"], note="nu = 1, n_scale = 2")

CHI_HALF = sph.chi(10.0, 2.0, C_star_L=0.5)
print(f"\nliquid at half saturation, L_m = 2, phi = 10: chi = {CHI_HALF:.4f}, "
      f"Eq. 19 on Table 1 gives {float(chi_table1(10.0, 2.0, C_star_L=0.5)):.4f}")
claims.value("chi_half_saturation", CHI_HALF, rtol=1e-4, note="C*_L = 0.5, L_m = 2, phi = 10")

# %% [markdown]
# **References.** Herskowitz, M. and Smith, J. M. (1983). Trickle-bed reactors: a
# review. *AIChE Journal* **29**(1) 1–18. doi:10.1002/aic.690290102. Used here: pages 2,
# 4, 5, 7 and 8.
#
# Cited by that paper and not consulted here: Ramachandran, P. A. and Smith, J. M.
# (1979) for the Eq. 6 superposition; Goto, S. et al. (1981) for nonlinear kinetics;
# Goto, S. and Smith, J. M. (1975) and Specchia, V. et al. (1978) for the correlations
# condensed into Eq. 21.

# %% [markdown]
# ### The defect-injection table
#
# Each row breaks one thing, **re-runs** the computation behind a claim and hands the
# result to `claims.breaks`, which records whether the claim's own check catches it.
# Every claim that is not structural must be failed by at least one row; the last cell
# raises otherwise.

# %%
BREAK = []


def brk(name, metric, value):
    """One injected defect: ``value`` is what claim ``metric`` becomes with it."""
    caught = claims.breaks(name, metric, value)
    clean = claims[metric]
    if claims.metrics[metric]["kind"] == "bound":
        clean = f"(here {clean:.1e})"      # a bound's own value is not published: masked
        value = f"(here {value:.1e})" if isinstance(value, float) else value   # fixed width
    BREAK.append(dict(defect=name, metric=metric, clean=clean, broken=value, caught=caught))


# --- Eq. 20 coefficient: every root, deviation and gap of the finding -----------------------
ROW = "Eq. 20 coefficient 0.77 -> 0.67"
CL = Closures(fe_coef=0.67)
_p = positions(CL)
for i in range(4):
    brk(ROW, f"L_rec_curve{i+1}", _p["L_rec"][i])
    brk(ROW, f"chi10_dev_printed_curve{i+1}_pct", _p["d_printed"][i] * 100)
brk(ROW, "chi10_dev_printed_worst", float(np.max(np.abs(_p["d_printed"]))))
brk(ROW, "gap_miss_printed_decades", _p["gap_miss_print"])
brk(ROW, "eq20_max_abs_err_vs_printed", check_eq20(CL))
brk(ROW, "recon_check_baseline", check_reconstruction(CL))
_alt = alternatives(CL, CL.f_e(L_LEGEND))
for i in range(4):
    brk(ROW, f"alt_a_alpha_gs_curve{i+1}", _alt["alt_a"][i])
    brk(ROW, f"alt_c_alpha_gLs_curve{i+1}", _alt["alt_c"][i])

# --- the reading error from the best fitted curve instead of the worst -------------------------
brk("smallest fit residual in place of the largest", "chi_reading_error_worst_pct", float(CHI_ERR_PCT.min()))

# --- Eq. 21: 1.05 -> 1.95, the dominant resistance --------------------------------------------
ROW = "Eq. 21: 1.05 -> 1.95"
CL = Closures(c21=(1.95, 0.3, 6.91, 0.6))
_p = positions(CL)
for i in range(3):
    brk(ROW, f"L_rec_tol_curve{i+1}_pct", _p["L_tol_pct"][i])
brk(ROW, "gap_miss_shifted_decades", _p["gap_miss_shift"])
brk(ROW, "eq21_first_term_resistance_share_at_Lm1", share_first(CL))
brk(ROW, "recon_check_chi_scale_up", check_reconstruction(CL, 1.05))
brk(ROW, "recon_check_chi_scale_dn", check_reconstruction(CL, 0.95))
_alt = alternatives(CL)
brk(ROW, "alt_a_spread", _alt["a_spread"])
_d = dev10_shifted(CL)
for i in range(4):
    brk(ROW, f"chi10_dev_shifted_curve{i+1}_pct", _d[i] * 100)
brk(ROW, "chi10_dev_shifted_worst", float(np.max(np.abs(_d))))
brk(ROW, "chi_model_L05_phimax", sph.chi(PHI_HI, 0.5, closures=CL))

# --- the Thiele modulus on R instead of V/S ---------------------------------------------------------
ROW = "Thiele modulus on R instead of V/S (length ratio 1)"
brk(ROW, "ags_1000_at_phi30_pct", abs(ags_cost(1000.0, length_ratio=1.0)) * 100)

brk("alpha_gs = 100 instead of 300", "L_rec_alpha_gs_300_worst_pct", L_rec_finite_worst(100.0))
brk("Eq. 19 divided by the wetted pellet at C*_L = 1", "chi_half_saturation",
    float(eta_o_table1(10.0, 2.0, C_star_L=0.5)
          * (100.0 / PAPER.alpha_gLs(2.0) + 1.0 / eta_sphere(10.0))) - 1.0)

# --- the ordinate calibration: curve positions x 1.05 -------------------------------------------
ROW = "chi axis calibration x1.05 under every check-4 defect"
_c4 = check4_limits(1.05)
brk(ROW, "recon_check_best_unrejected_defect", _c4["best"])
brk(ROW, "recon_check_n_unrejected",
    int(sum(v < _c4["tol_min"] / 100 for v in _c4["values"].values())))

# --- the solver: geometry, grid, surface read --------------------------------------------------------
ROW = "nu = 1 (cylinder) not sphere"
_s1 = WettedSphere(n_u=800, nu=1)
brk(ROW, "pymrm_vs_table1_maxdev", max(table1_devs(_s1).values()))
brk(ROW, "pymrm_vs_table1_L2", check_pymrm_vs_table1(nu=1))
brk(ROW, "reuse_cylinder_vs_table1", geometry_reuse(1, 3.0))
brk("nu = 0 slab with the sphere's n_scale = 3", "reuse_slab_vs_table1", geometry_reuse(0, 3.0))
brk("surface gradient from the last two cell centres (pitfall P8)", "surface_flux_identity",
    surface_identity(sph, surface="cell"))
brk("reaction order 2 instead of 1", "m1_first_step_rel_dev", first_step_dev(2))
ROW = "reaction order 1.5 instead of 2"
_rm = order_ratios(m_hi=1.5, phis=(2.0, PHI_HI))
brk(ROW, "m2_over_m1_excess_phi2_pct", (_rm[0][2] / _rm[0][0] - 1) * 100)
brk(ROW, "m2_over_m1_excess_phimax_pct", (_rm[-1][2] / _rm[-1][0] - 1) * 100)

# --- the grid study ---------------------------------------------------------------------------------
brk("grids refined by 1.5 instead of 2, read as doublings", "grid_order",
    max(orders(grid_errors(PHI_HI, (50, 75, 112, 168, 252, 378, 567, 850, 1275)))))
brk("n_u = 100 replaced by 75, read as a doubling", "grid_order_coarsest_phimax",
    orders(grid_errors(PHI_HI, (50, 75)))[0])
ROW = "finest grid 1.5 times the one before, read as a doubling"
for p, name in ((2.0, "grid_order_finest_phi2"), (10.0, "grid_order_finest_phi10"),
                (PHI_HI, "grid_order_finest_phimax")):
    n0 = GRIDS_OF[p][-2]
    brk(ROW, name, orders(grid_errors(p, (n0, 3 * n0 // 2)))[0])
brk("second solve on one cell fewer", "grid_two_solver_gap",
    max(abs(grid_errors(p, (GRIDS_OF[p][-1] - 1,))[0] - ERRS[p][-1]) for p in PHI_GRID))
brk("finest grid refined to 25600 cells, into the round-off", "grid_finest_err_over_noise",
    min(grid_errors(p, (25600,))[0] for p in PHI_GRID) / NOISE_BOUND)

pd.set_option("display.width", 220)
print(pd.DataFrame(BREAK).to_string(index=False, formatters={
    "clean": lambda v: f"{v:.5g}" if isinstance(v, float) else str(v),
    "broken": lambda v: f"{v:.5g}" if isinstance(v, float) else str(v)}))

# %%
# prose numbers: README.md tags its own; these are the ones in meta.yaml and models.yaml
claims.says("+1.0", "chi10_dev_printed_curve1_pct")                 # meta.yaml agreement
claims.says("+69", "chi10_dev_printed_curve2_pct")
claims.says("+314", "chi10_dev_printed_curve3_pct")
claims.says("+152", "chi10_dev_printed_curve4_pct")
claims.says("+1.0", "chi10_dev_shifted_curve1_pct")
claims.says("+1.9", "chi10_dev_shifted_curve2_pct")
claims.says("+1.6", "chi10_dev_shifted_curve3_pct")
claims.says("+6.4", "chi10_dev_shifted_curve4_pct")
claims.says("0.508", "L_rec_curve1")
claims.says("2.046", "L_rec_curve2")
claims.says("7.061", "L_rec_curve3")
claims.says("10.18", "L_rec_curve4")
claims.says("11", "L_rec_tol_curve1_pct")
claims.says("8", "L_rec_tol_curve2_pct")
claims.says("4", "L_rec_tol_curve3_pct")
claims.says("3.8", "L_rec_tol_curve3_pct")
claims.says("3.1e-4", "pymrm_vs_table1_maxdev")                       # meta.yaml validation
claims.says("0.005", "eq20_max_abs_err_vs_printed")
claims.says("1057", "alt_a_alpha_gs_curve1")
claims.says("16.2", "alt_a_alpha_gs_curve2")
claims.says("4.6", "alt_a_alpha_gs_curve3")
claims.says("9.2", "alt_a_alpha_gs_curve4")
claims.says("230", "alt_a_spread")
claims.says("2.30 %", "recon_check_baseline")
claims.says("1.72 %", "recon_check_best_unrejected_defect")
claims.says("4", "recon_check_n_unrejected")
claims.says("87 %", "eq21_first_term_resistance_share_at_Lm1")
claims.says("6.3 %", "recon_check_chi_scale_up")
claims.says("10.6 %", "recon_check_chi_scale_dn")
claims.says("3.0", "ags_1000_at_phi30_pct")
claims.says("13", "m2_over_m1_excess_phi2_pct")
claims.says("-13", "m2_over_m1_excess_phimax_pct")
claims.says("2.00", "grid_order_finest_phi2")
claims.says("2.84", "grid_order")
claims.says("7", "chi_reading_error_worst_pct")                   # opening
for _lit, _i in (("0.72", 1), ("1.54", 2), ("4.64", 3), ("4.06", 4)):
    claims.says(_lit, f"alt_c_alpha_gLs_curve{_i}")                # README
claims.says("314", "chi10_dev_printed_curve3_pct")
claims.says("17.7", "chi_model_L05_phimax")                         # Background
claims.says("4.0", "L_rec_alpha_gs_300_worst_pct")                 # meta.yaml

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

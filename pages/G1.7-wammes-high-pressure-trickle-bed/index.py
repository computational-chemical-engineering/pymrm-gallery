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
# title: "High-pressure trickle-bed hydrodynamics"
# description: "Two coupled correlations, a pressure gradient that needs the hold-up and a hold-up that needs the pressure gradient, solved as a pair: 2.9 % mean deviation on the hold-ups and 10 % on the pressure gradients of the paper's own figures, at gas densities up to 73 kg/m³, which is nitrogen at 6.3 MPa."
# categories: [sec:G, struct:S3, tier:T1, data:tier4, phase:gas-liquid-solid]
# date: 2026-07-31
# ---
#
# # High-pressure trickle-bed hydrodynamics
#
# **Catalog ID:** `G1.7` · **Structures:** `S3` (1D steady plug-flow BVP) + algebraic
# closure pair · **Tier:** T1
#
# **The two trickle-bed correlations of Wammes and Westerterp each contain the quantity that the
# other one predicts, so the liquid hold-up and the pressure gradient have to be solved as a pair.
# Only where the pressure gradient is below about a tenth of the weight of the liquid per volume
# does the gas hardly change the hold-up. Solved as a pair, with nothing fitted, the correlations
# reproduce the 16 dynamic hold-ups of the paper's Fig. 7 (water on 3.2 mm cylinders) with a mean
# deviation of 2.9 % and the 20 pressure gradients of its Fig. 6 (ethanol on 3 mm spheres) with
# 10 %, almost all of it overprediction. The points come from the same experiments as the
# correlations, although 11 of the 20 pressure gradients lie below the gas Reynolds number of 200
# at which the printed fitting range of their correlation starts. The comparison therefore checks
# the printed equations and constants, not how well they predict another bed.**
#
# At a gas velocity of 0.05 m/s the measured hold-up rises by 9.2 % and the predicted one by
# 13.1 % when the gas density falls from 52.2 to 10.4 kg/m³. This is the size of the gas effect at
# that velocity, not a test of density against pressure. The gas densities go up to 73 kg/m³,
# which is nitrogen at 6.3 MPa.
#
# Industrial trickle-bed reactors operate at pressures of up to 20 to 30 MPa, while, the
# paper says, the published hydrodynamic studies had mostly been made at atmospheric
# pressure. Wammes and Westerterp pressurised a laboratory trickle bed to 7.5 MPa,
# switched between nitrogen and helium to separate pressure from gas density, and
# found that **the hydrodynamics depends on the gas density and not on the
# reactor pressure**; their evidence is the trickle-to-pulse transition of Fig. 2,
# where helium at 7.0 MPa and nitrogen at 1.0 MPa, equal in density, share one
# line. They then packaged the results as two correlations that need
# each other: the pressure gradient contains the liquid hold-up, and the hold-up
# contains the pressure gradient.
#
# This page closes that pair, with nothing fitted, against two of the paper's figures.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.2"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "G1.7-wammes-high-pressure-trickle-bed"  # equals the page directory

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
from scipy.sparse.linalg import splu
from pymrm import NewtonBreakdown
from gallery_utils import load_data, load_meta, cite_data, Claims
from model import (G, gas_viscosity, OperatingPoints, closure_residual,
                   HoldupPressureClosure, CO2PlugFlow, conversion_exact,
                   a_gl_from_conversion)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
R_GAS = 8.314

# %% [markdown]
# ## Background
#
# In a cocurrent downflow trickle-bed reactor the liquid films over the packing
# and the gas flows through the remaining voids. Two hydrodynamic quantities
# carry most of the design: the **total external liquid hold-up** $\beta_t$
# (liquid volume per unit void volume; residence time, wetting, and the liquid
# film thickness all follow from it) and the **pressure gradient** $\Delta P/L$.
#
# At elevated pressure the gas is no longer mechanically innocent. The pressure
# gradient scales with $\rho_g u_g^2$, and once $\Delta P/(\rho_l g L)$ becomes
# comparable to 1 the gas drag rivals gravity as the force driving the liquid
# film: the hold-up drops, the film thins, and the trickle-to-pulse
# transition moves to higher liquid throughput. That is the physical loop the
# paper's two correlations encode:
#
# - Eq. (8): $\Delta P/L$ from a two-phase friction factor, **containing
#   $\beta_t$**, because the hold-up narrows the channels the gas flows through;
# - Eq. (9): the dynamic hold-up $\beta_{dyn}$ from a Reynolds–Galileo power
#   product, **containing $\Delta P/(\rho_l g L)$**, because gas drag adds to
#   gravity.
#
# Neither correlation can be evaluated alone: given the operating point they form
# a 2-unknown algebraic system. The paper says exactly this ("By means of Eqs
# (6), (8) and (9) and the residual hold-up value, the total external liquid
# hold-up and pressure drop under trickle-flow conditions can be determined") but
# never shows the closed loop. Closing it is what this page adds.
#
# The same paper measures the gas–liquid interfacial area by chemically enhanced
# CO₂ absorption into amine solutions, using a plug-flow gas-phase balance:
# a genuine `S3` transport model, and the part of the paper pymrm's operators can
# actually discretise.
#
# **A note on the citation.** The paper built here is Wammes and Westerterp's
# *Chemical Engineering & Technology* **14** (1991) 406–413 synthesis paper, open
# access via the University of Twente repository. It derives both correlations,
# states their fitted ranges and error statistics, and carries the two figures
# used below. The same group's *Chem. Eng. Sci.* **46** (1991) 409–417 companion
# (Wammes, Mechielsen and Westerterp) treats the atmospheric limit; it is needed
# only for the zero-gas-flow limit, whose exponent the CET text quotes. Eq. (5) and
# the force balances behind both correlations come from the paper's reference [11],
# printed there as Wammes, Middelkamp and Westerterp, "submitted to AIChE J."; the
# article that appeared is Wammes, Middelkamp, Huisman, de Baas and Westerterp,
# *AIChE J.* **37** (1991) 1849–1862,
# [doi:10.1002/aic.690371210](https://doi.org/10.1002/aic.690371210). It
# was not consulted here beyond its abstract; it is the place to look for the
# porosity of the tall bed.

# %% [markdown]
# ## The published model
#
# **Interfacial area by chemical absorption** (Section 2.1). For an
# instantaneous-regime-free, pseudo-first-order fast reaction
# ($2 < Ha \ll E_{CO_2,\infty}$) and without gas-side resistance, the absorption flux is
#
# $$
# J_{CO_2} = m\,c_{CO_2,g}\,\sqrt{k_{1,p}\,c^p_{DEA,l}\,D_{CO_2,l}} \tag{1}
# $$
#
# and the gas phase moves in plug flow at constant velocity, so
#
# $$
# v_g\,\frac{dc_{CO_2,g}}{dx} = -J_{CO_2}\,a_{gl}. \tag{2}
# $$
#
# Integrating (2) with (1) over the bed length $L$ gives the working equation of
# the measurement, the interfacial area from the measured CO₂ conversion
# $\xi_{CO_2}$:
#
# $$
# a_{gl} = \frac{-v_g}{m L \sqrt{k_{1,p} c^p_{DEA,l} D_{CO_2,l}}}
#          \,\ln(1-\xi_{CO_2}). \tag{3}
# $$
#
# **Pressure gradient** (Section 3.3). From a force balance on the gas phase,
#
# $$
# \frac{\Delta P}{L} = f_{lg}\,\tfrac12 \rho_g u_g^2\,
# \frac{1-\varepsilon}{d_p\,\varepsilon\,(1-\beta_t)}, \qquad
# u_g = \frac{v_g}{\varepsilon(1-\beta_t)} \tag{5, 6}
# $$
#
# with the empirical two-phase friction factor fitted for $\beta_t > 0.25$ and
# $200 < Re_g < 5000$. The paper bases this Reynolds number on $u_g$ and on the
# "hydraulic diameter for a dry packing" $R_h = \varepsilon/a_s$ (p. 411 and the
# symbol list). With $a_s = 6(1-\varepsilon)/d_p$ per unit bed volume,
#
# $$
# Re_g = \frac{\rho_g u_g R_h}{\eta_g}
# = \frac{\rho_g u_g}{\eta_g}\,\frac{\varepsilon}{a_s}
# = \frac{1}{6}\,\frac{\rho_g u_g \varepsilon d_p}{\eta_g (1-\varepsilon)},
# $$
#
# one sixth of the group inside the resulting dimensionless correlation, Eq. (8).
# `solve()` returns both, as `Re_g_hyd` and `Re_g_eq8`; the range belongs to the
# first.
#
# $$
# \frac{\Delta P}{\tfrac12 \rho_g u_g^2}\left(\frac{d_p}{L}\right)
# = 155 \left(\frac{\rho_g u_g \varepsilon d_p}{\eta_g (1-\varepsilon)}\right)^{-0.37}
#   \left(\frac{1-\varepsilon}{\varepsilon(1-\beta_t)}\right). \tag{8}
# $$
#
# Mean relative error 12 %, standard deviation 0.14, per the paper.
#
# *A prefactor discrepancy worth recording:* the intermediate Eq. (7) is printed
# as $f_{lg} = Re_g^{-0.37}$ with **no prefactor**, with $Re_g$ on
# $\varepsilon/a_s$. Substituting that into Eq. (5) does *not* reproduce
# Eq. (8): the two printed forms differ by the factor
# $155 \times 6^{-0.37} \approx 80$. Eq. (8) is self-contained, is the form the
# error statistics are quoted for, and (as shown below) is the form the data
# follow, so this page implements Eq. (8) and treats Eq. (7) as shorthand for
# proportionality. The identity that *does* hold,
# $f_{lg} = 155\,[\rho_g u_g \varepsilon d_p / (\eta_g(1-\varepsilon))]^{-0.37}$
# in Eq. (5) reproducing Eq. (8) exactly, is verified numerically below.
#
# **Liquid hold-up** (Section 3.4). The total external hold-up splits into a
# residual part held at particle contact points by capillarity
# ($\varepsilon\beta_r = 0.06$ for all well-wetted systems here, following Van
# Swaaij's Eötvös-number relation) and a dynamic part correlated over 220
# experiments:
#
# $$
# \beta_{dyn} = 3.8\,
# \left(\frac{\rho_l v_l d_p}{\eta_l}\right)^{0.55}
# \left[\frac{d_p^3 \rho_l^2 g}{\eta_l^2}
# \left(1+\frac{\Delta P}{\rho_l g L}\right)\right]^{-0.42}
# \left(\frac{a_s d_p}{\varepsilon}\right)^{0.65} \tag{9}
# $$
#
# for $2 \le Re_l \le 55$, $3.2\times10^3 \le Ga_l \le 0.32\times10^6$,
# $0 \le \Delta P/\rho_l g L \le 16$. Mean relative error 8 %, standard
# deviation 0.1. The gas flow enters **only** through $\Delta P$: that is the
# paper's central mechanistic claim, and it is why Eqs. (8) and (9) must be
# solved together.
#
# **The closed system.** Given $(v_g, v_l, \rho_g, \eta_g)$, fluid properties and
# packing, with $\beta_t = \beta_r + \beta_{dyn}$:
# unknowns $(\beta_{dyn}, \Delta P/L)$, equations (8) and (9) coupled through
# (6). One scalar root per operating point.

# %% [markdown]
# ## Parameters and assumptions
#
# Everything is read from 600 dpi page renders; the scan's OCR layer mangles
# both tables and every equation (for example Table 1's exponents and all of Eqs. 5–9).
#
# **Fluids** (Table 2, 293 K): water (1000 kg/m³, 1.0 mPa·s), ethanol (790,
# 1.2), 40 % ethylene glycol (1050, 2.9). Gas densities are printed as
# $\rho_{N_2} = 1.15\,P_r$ and $\rho_{He} = 0.16\,P_r$ (bar); viscosities
# 0.017 to 0.019 mPa·s (N₂, 1 to 100 bar) and 0.019 to 0.020 (He).
#
# **Packing:** 3.2 × 3.2 mm porous alumina cylinders, $\varepsilon = 0.43$
# (Fig. 7 system, with water), and 3 ± 0.5 mm glass spheres,
# $\varepsilon = 0.39$ (Fig. 6 system, with ethanol). For an equilateral
# cylinder the surface-mean diameter equals its diameter, so $d_p = 3.2$ mm and
# $a_s = 6(1-\varepsilon)/d_p$ for both packings.
#
# **Assumptions this page must make, stated openly:**
#
# 1. The porosities 0.43 and 0.39 are printed for the 0.53 m absorption bed; the
#    2.70 m hydrodynamic bed is "basically the same" set-up with the same
#    packings, and its porosity is not separately printed. A sensitivity check
#    below quantifies what ±0.02 in $\varepsilon$ would do.
# 2. Fig. 6 does not say which gas each point used. Density forces helium below
#    1.15 kg/m³ and nitrogen above 12 kg/m³; the middle clusters, 8 of the 20
#    points, are ambiguous. Only the viscosity depends on the answer, and it
#    enters as $Re_g^{-0.37}$. The Validation section flips all eight to the
#    other gas and measures the consequence rather than bounding it by hand.
#    Fig. 7 does not name the gas of its 10.4 kg/m³ series either. It is computed
#    here with nitrogen; helium changes the predicted hold-up shift between the
#    two densities from 13.1 % to 12.6 %.
# 3. $a_s$ in Eq. (9) is the packing area per unit **bed** volume, making
#    $a_s d_p/\varepsilon = 6(1-\varepsilon)/\varepsilon$. The alternative
#    reading (per particle volume) multiplies the right-hand side of Eq. (9) by
#    1.44 at a given pressure gradient; in the coupled solve, where the higher
#    hold-up also raises the pressure gradient, it raises the hold-up
#    predictions by 21 % to 41 %. The data reject it below.
# 4. In Eq. (9), $\Delta P$ is the measured (here: co-predicted) two-phase
#    pressure drop of the same operating point: the coupled solve, not a
#    pre-computed table.

# %%
par = load_data("wammes-1991-parameters.csv", page=PAGE)
P = dict(zip(par.quantity, par.value.astype(float)))

EPS_C, DP_C = P["cylinder_bed_porosity"], P["cylinder_dp"]   # Fig. 7 packing (-, m)
EPS_S, DP_S = P["sphere_bed_porosity"], P["sphere_dp"]       # Fig. 6 packing (-, m)
EPS_BR = P["eps_beta_residual"]                               # eps * beta_r (-), Section 3.4.1
N2 = (P["n2_density_per_bar"], P["n2_viscosity_1bar"], P["n2_viscosity_100bar"])
HE = (P["he_density_per_bar"], P["he_viscosity_1bar"], P["he_viscosity_100bar"])
print(f"residual hold-up beta_r = 0.06/eps: {EPS_BR / EPS_C:.3f} (cylinders), "
      f"{EPS_BR / EPS_S:.3f} (spheres)")

# %% [markdown]
# ## The data
#
# Two digitised figures: 16 hold-up points (Fig. 7: water on the cylinders,
# linear axes) and 20 pressure-gradient points (Fig. 6: ethanol on the spheres,
# log-log). Each figure's legend prints the exact $(v_g, \rho_g)$ or
# $(v_l, v_g)$ of every series, so only the ordinate–abscissa pairs needed
# digitising. Marker centres were located by interior-hole centroid (open
# markers) or eroded-component centroid (filled), which is insensitive to the
# dotted guide lines; the four touching-marker pairs were split as the sidecars
# describe. **A maintainer has reviewed both extractions against the numbered
# overlays and confirmed them**: every cross on a real marker, one per marker,
# none missed, the four series correctly told apart by shape, and the four
# reconstructed centres in the touching pairs checked individually. No CSV row
# changed. The sidecar `review:` blocks carry the verdict, which the next cell
# prints. What the review could *not* settle is which gas each Fig. 6 point used:
# the figure carries no per-point label, so eight rows stay `ambiguous` and the
# consequence is measured below.
#
# These points come from the same experiments as the correlations (220 hold-up
# runs; this is a subset that made it into the figures). For 11 of the 20 Fig. 6
# points $Re_g$ is below the range printed for the fit of Eq. (8) (check 8), and the
# paper does not say whether they were used in it. So, exactly as on the
# `F1.4` page: agreement below tests that the correlations, as printed, describe
# their own data through our transcription and our closure of the coupled system.
# It is a reproduction test with experimental data, not independent
# validation on new conditions.

# %%
holdup = load_data("wammes-1991-fig7.csv", page=PAGE)
pgrad = load_data("wammes-1991-fig6.csv", page=PAGE)
m7 = load_meta("wammes-1991-fig7.csv", page=PAGE)
m6 = load_meta("wammes-1991-fig6.csv", page=PAGE)
N_AMBIGUOUS = int((pgrad.assumed_gas == "ambiguous").sum())

print(f"Fig. 7 (hold-up): {len(holdup)} points, "
      f"{holdup.marker.nunique()} series, v_l {holdup.v_l_m_s.min()*1e3:.1f}-"
      f"{holdup.v_l_m_s.max()*1e3:.1f} mm/s, rho_g "
      f"{sorted(float(r) for r in holdup.rho_g_kg_m3.unique())} kg/m3")
print(f"Fig. 6 (pressure gradient): {len(pgrad)} points, {pgrad.marker.nunique()} series, "
      f"rho_g {pgrad.rho_g_kg_m3.min():.2f}-{pgrad.rho_g_kg_m3.max():.1f} kg/m3 "
      f"({(pgrad.rho_g_kg_m3.max()/pgrad.rho_g_kg_m3.min()):.0f}x span), "
      f"{N_AMBIGUOUS} of them gas-ambiguous")
print(f"\n{cite_data(m7)}")
print(f"review status: fig7 '{m7['review']['verdict']}'")
print(f"               fig6 '{m6['review']['verdict']}'")

# %% [markdown]
# ## PyMRM implementation
#
# Two pieces, both in this page's `model.py`.
#
# **The `S3` transport model: Eqs. (1)–(2) with pymrm operators.** The CO₂
# balance is 1D steady plug-flow convection with a linear interfacial sink: the
# model behind every interfacial-area number in the paper. `CO2PlugFlow`
# discretises it with `construct_convflux_upwind` and `construct_div`, assembles
# the operator once, and solves the linear system with one sparse LU. The outlet
# value is read on the exit face with `compute_boundary_values`, the value the
# convective operator actually transports, not from the last cell centre. The
# paper's own closed form Eq. (3) is the exact solution it must converge to,
# which makes the discretisation error measurable rather than assumed.
#
# **The correlation pair: algebra closed with `newton` and `NumJac`.** Eqs. (8)
# and (9) contain no derivatives; dressing them as a PDE would be dishonest. But
# they do form a root-finding problem per operating point, and all 36 operating
# points are solved *simultaneously* as one vector residual in
# `HoldupPressureClosure`: `NumJac((n, 1))`, built once, gives the (diagonal)
# Jacobian and pymrm's `newton` drives the solve, at a step tolerance of 1e-10
# on hold-ups of order 0.1. An upper bound $\beta_t < 1$ keeps every iterate
# where Eq. (6) is defined, and a solve that does not converge raises instead of
# returning. The same equations are solved point by point with `brentq` as an
# independent route.

# %%
K_DEA, L_ABS, VG_ABS = P["K_2M_DEA"], P["bed_height_absorption"], 0.25  # m/s, m, m/s
A_S_CYL = 6.0 * (1.0 - EPS_C) / DP_C
A_GL_DEMO = 0.5 * A_S_CYL                      # paper: a_gl/a_s spans 0.25-0.80
N_DEMO = 200


def absorber(n_x=N_DEMO, K=K_DEA):
    """The plug-flow CO2 balance at the demonstration point, solved."""
    model = CO2PlugFlow(A_GL_DEMO, K, L_ABS, VG_ABS, n_x)
    model.solve()
    return model


ABS = absorber()
XI = ABS.conversion()
XI_EXACT = conversion_exact(A_GL_DEMO, K_DEA, L_ABS, VG_ABS)
A_GL_BACK = a_gl_from_conversion(XI, K_DEA, L_ABS, VG_ABS)     # Eq. (3)
print(f"plug-flow CO2 absorption, a_gl/a_s = 0.5 ({A_GL_DEMO:.0f} m2/m3), "
      f"v_g = {VG_ABS} m/s, L = {L_ABS} m:")
print(f"  conversion xi: pymrm {XI:.5f}   exact (integral of Eq. 2) {XI_EXACT:.5f}")
print(f"  Eq. (3) round trip: a_gl in {A_GL_DEMO:.1f} -> back out {A_GL_BACK:.1f} "
      f"({(A_GL_BACK/A_GL_DEMO-1)*100:+.2f} % at n = {N_DEMO}, first-order upwind)")


# %%
def eta_fig6(gas_labels, rho_g):
    """Table 2 viscosity per Fig. 6 point: helium where labelled, else nitrogen."""
    return np.where(np.asarray(gas_labels) == "helium", gas_viscosity(rho_g, *HE),
                    gas_viscosity(rho_g, *N2))


OP7 = OperatingPoints(holdup.v_g_m_s.values, holdup.v_l_m_s.values,
                      holdup.rho_g_kg_m3.values,
                      gas_viscosity(holdup.rho_g_kg_m3.values, *N2),
                      P["water_density"], P["water_viscosity"], EPS_C, DP_C, EPS_BR)
OP6 = OperatingPoints(pgrad.v_g_m_s.values, pgrad.v_l_m_s.values,
                      pgrad.rho_g_kg_m3.values,
                      eta_fig6(pgrad.assumed_gas.values, pgrad.rho_g_kg_m3.values),
                      P["ethanol_density"], P["ethanol_viscosity"], EPS_S, DP_S, EPS_BR)
sol7 = HoldupPressureClosure(OP7).solve()
sol6 = HoldupPressureClosure(OP6).solve()

print(f"coupled solve, {OP7.n + OP6.n} operating points: beta_t spans "
      f"{min(sol7['beta_t'].min(), sol6['beta_t'].min()):.3f}-"
      f"{max(sol7['beta_t'].max(), sol6['beta_t'].max()):.3f}, "
      f"dP/(rho_l g L) spans {sol7['dP_grav'].min():.2f}-{sol6['dP_grav'].max():.2f}")
print(f"newton: {sol7['result'].nit} and {sol6['result'].nit} iterations, status "
      f"{sol7['result'].status} and {sol6['result'].status}")

# %% [markdown]
# ## Results
#
# Both figures rebuilt from the extracted points, with the coupled-pair
# prediction drawn through them, computed from operating conditions alone:
# nothing fitted, nothing read off the curves.
#
# Deviation is **(model − measured)/measured** everywhere on this page, so a
# positive number always means the correlation pair predicts more hold-up, or
# more pressure drop, than was measured.

# %%
MK = {"open_circle": dict(marker="o", mfc="none"), "filled_circle": dict(marker="o"),
      "open_square": dict(marker="s", mfc="none"), "filled_square": dict(marker="s")}

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

# --- Fig. 7 rebuild ---
ax = axes[0]
vl_line = np.linspace(1.5e-3, 16e-3, 60)
for mk, g in holdup.groupby("marker", sort=False):
    vg, rho = g.v_g_m_s.iloc[0], g.rho_g_kg_m3.iloc[0]
    line = HoldupPressureClosure(OP7.with_(
        v_g=np.full_like(vl_line, vg), v_l=vl_line, rho_g=np.full_like(vl_line, rho),
        eta_g=gas_viscosity(np.full_like(vl_line, rho), *N2))).solve()
    col = f"C{list(MK).index(mk)}"
    ax.plot(vl_line * 1e3, line["beta_dyn"], "-", color=col, lw=1.4)
    ax.plot(g.v_l_m_s * 1e3, g.beta_dyn, ls="none", color=col, ms=7, mew=1.4,
            label=rf"$v_g$={vg}, $\rho_g$={rho}", **MK[mk])
ax.set(xlabel=r"$v_l \cdot 10^3$  [m/s]", ylabel=r"$\beta_{dyn}$  [-]",
       title="Fig. 7 rebuilt: water / 3.2 mm cylinders\n(markers digitised, lines = coupled Eqs. 8+9)")
ax.legend(fontsize=8, title="series (legend printed in paper)", title_fontsize=8)

# --- Fig. 6 rebuild ---
ax = axes[1]
rho_line = np.logspace(np.log10(0.4), np.log10(80), 60)
eta_line = np.where(rho_line < 1.15, gas_viscosity(rho_line, *HE), gas_viscosity(rho_line, *N2))
for mk, g in pgrad.groupby("marker", sort=False):
    vl, vg = g.v_l_m_s.iloc[0], g.v_g_m_s.iloc[0]
    line = HoldupPressureClosure(OP6.with_(
        v_g=np.full_like(rho_line, vg), v_l=np.full_like(rho_line, vl),
        rho_g=rho_line, eta_g=eta_line)).solve()
    col = f"C{list(MK).index(mk)}"
    ax.loglog(rho_line, line["dPL"], "-", color=col, lw=1.4)
    ax.loglog(g.rho_g_kg_m3, g.dP_L_N_m3, ls="none", color=col, ms=7, mew=1.4,
              label=f"$v_l$={vl*1e3:.0f}e-3, $v_g$={vg}", **MK[mk])
ax.set(xlabel=r"$\rho_g$  [kg/m$^3$]", ylabel=r"$\Delta P/L$  [N/m$^3$]",
       title="Fig. 6 rebuilt: ethanol / 3 mm spheres\n(markers digitised, lines = coupled Eqs. 8+9)")
ax.legend(fontsize=8, title="series (legend printed in paper)", title_fontsize=8)
fig.tight_layout()
plt.show()


def deviations(s7, s6):
    """(model - measured)/measured for the hold-up and pressure-gradient points."""
    return s7["beta_dyn"] / holdup.beta_dyn.values - 1.0, s6["dPL"] / pgrad.dP_L_N_m3.values - 1.0


dev7, dev6 = deviations(sol7, sol6)
print("deviation, (model - measured)/measured:")
print(f"  hold-up   (16 pts): mean |dev| {np.abs(dev7).mean()*100:5.1f} %   "
      f"bias {dev7.mean()*100:+5.1f} %   worst {np.abs(dev7).max()*100:5.1f} %")
print(f"  pressure  (20 pts): mean |dev| {np.abs(dev6).mean()*100:5.1f} %   "
      f"bias {dev6.mean()*100:+5.1f} %   worst {np.abs(dev6).max()*100:5.1f} %")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
ax = axes[0]
for mk, g in holdup.groupby("marker", sort=False):
    i = holdup.index.isin(g.index)
    col = f"C{list(MK).index(mk)}"
    ax.plot(g.v_l_m_s * 1e3, dev7[i] * 100, ls="none", color=col, ms=7, mew=1.4, **MK[mk])
ax.axhline(0, color="k", lw=1.2)
ax.axhspan(-8, 8, color="tab:green", alpha=0.10)
ax.text(2.0, 6.5, "paper's stated 8 % mean rel. error (Eq. 9)", fontsize=8, color="tab:green")
ax.set(xlabel=r"$v_l \cdot 10^3$  [m/s]", ylabel="(model $-$ measured)/measured  [%]",
       ylim=(-20, 20), title="hold-up residuals")

ax = axes[1]
for mk, g in pgrad.groupby("marker", sort=False):
    i = pgrad.index.isin(g.index)
    col = f"C{list(MK).index(mk)}"
    ax.semilogx(g.rho_g_kg_m3, dev6[i] * 100, ls="none", color=col, ms=7, mew=1.4, **MK[mk])
ax.axhline(0, color="k", lw=1.2)
ax.axhspan(-12, 12, color="tab:green", alpha=0.10)
ax.text(0.5, -10.5, "paper's stated 12 % mean rel. error (Eq. 8)", fontsize=8, color="tab:green")
ax.set(xlabel=r"$\rho_g$  [kg/m$^3$]", ylabel="(model $-$ measured)/measured  [%]",
       ylim=(-25, 30), title="pressure-gradient residuals")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Validation
#
# The checks are ordered from free internal identities to the data comparison.
# The transcription checks matter here as much as the agreement: every constant
# came off a scanned page whose OCR is unusable, so the paper is made to pay for
# its own proofreading wherever it can.

# %%
M_N2, M_HE = 28.0134e-3, 4.0026e-3     # kg/mol


def table2_checks(p):
    """Checks 1 to 3 on a parameter table ``p``: the transcription against itself."""
    out = {f"rho_relerr_{gas}": 1e5 * M / (R_GAS * 293.0) / p[key] - 1.0
           for gas, M, key in (("n2", M_N2, "n2_density_per_bar"),
                               ("he", M_HE, "he_density_per_bar"))}
    out["he_n2_ratio"] = p["n2_density_per_bar"] / p["he_density_per_bar"]
    out["equiv_relerr"] = (p["n2_density_per_bar"] * 10) / (p["he_density_per_bar"] * 70) - 1.0
    ga_w = p["cylinder_dp"] ** 3 * p["water_density"] ** 2 * G / p["water_viscosity"] ** 2
    out["ga_cap_relerr"] = ga_w / p["Ga_l_max"] - 1.0
    out["re_l_vlmax"] = p["water_density"] * 16e-3 * p["cylinder_dp"] / p["water_viscosity"]
    out["ga_min"] = min(p[f"{pack}_dp"] ** 3 * p[f"{liq}_density"] ** 2 * G
                        / p[f"{liq}_viscosity"] ** 2
                        for pack in ("cylinder", "sphere") for liq in ("water", "ethanol", "etg40"))
    return out


T2 = table2_checks(P)
print("1. Table 2's gas-density coefficients against the ideal gas law at 293 K")
for gas, key in (("N2", "n2"), ("He", "he")):
    calc = P[f"{key}_density_per_bar"] * (1.0 + T2[f"rho_relerr_{key}"])
    print(f"   {gas}: rho/P = {calc:.3f} kg/m3/bar computed, {P[f'{key}_density_per_bar']} printed "
          f"({T2[f'rho_relerr_{key}']*100:+.1f} %)")
print(f"   -> the transcribed coefficients are physical, and the He/N2 ratio "
      f"{T2['he_n2_ratio']:.2f} reproduces the paper's 'M_N2/M_He = 7' argument")

print("\n2. The paper's stated He-7.0-MPa == N2-1.0-MPa equivalence")
print(f"   rho(He, 7.0 MPa) = {P['he_density_per_bar']*70:.1f} kg/m3, "
      f"rho(N2, 1.0 MPa) = {P['n2_density_per_bar']*10:.1f} kg/m3 "
      f"({T2['equiv_relerr']*100:+.1f} %): 'the same' within the coefficients' 2 digits")

print("\n3. The two upper range caps are the operating envelope, recomputed")
print(f"   Ga_l(water, 3.2 mm) = {P['Ga_l_max']*(1+T2['ga_cap_relerr']):.3g} vs printed cap "
      f"0.32e6 ({T2['ga_cap_relerr']*100:+.1f} %)")
print(f"   Re_l(water, v_l max 16 mm/s) = {T2['re_l_vlmax']:.1f} vs printed cap 55")
print("   -> both printed range caps are reproduced by the printed operating")
print("      conditions; the transcriptions are mutually consistent")
print(f"   the printed floor Ga_l = {P['Ga_l_min']:.2g} is not reached by any Table 2 liquid on")
print(f"      these packings (lowest {T2['ga_min']:.2g}, 40 % ethylene glycol on the spheres)")


def eq5_vs_eq8(re_for_f="eq8", a_s_per_bed=True):
    """Check 4: Eq. (5) with a friction factor against Eq. (8) solved for dP/L.

    ``re_for_f="eq8"`` uses f_lg = 155 Re^-0.37 with Eq. (8)'s Reynolds group;
    ``"eq7"`` uses Eq. (7) as printed, f_lg = Re^-0.37 on the hydraulic diameter.
    ``a_s_per_bed`` sets the a_s of the hydraulic diameter eps/a_s: per unit bed
    volume, 6 (1 - eps)/d_p (the paper's convention), or per particle volume, 6/d_p.
    Returns the relative difference and the ratio of the two friction factors.
    """
    b0, vg0, rho0 = 0.25, 0.11, 52.2
    eta0 = float(gas_viscosity(rho0, *N2))
    bt0 = EPS_BR / EPS_C + b0
    u0 = vg0 / (EPS_C * (1 - bt0))
    re8 = rho0 * u0 * EPS_C * DP_C / (eta0 * (1 - EPS_C))
    a_s = 6 * (1 - EPS_C) / DP_C if a_s_per_bed else 6 / DP_C
    re7 = rho0 * u0 * (EPS_C / a_s) / eta0                          # hydraulic diameter eps/a_s
    f_lg = 155 * re8 ** -0.37 if re_for_f == "eq8" else re7 ** -0.37
    eq5 = f_lg * 0.5 * rho0 * u0 ** 2 * (1 - EPS_C) / (DP_C * EPS_C * (1 - bt0))
    eq8 = 155 * re8 ** -0.37 * (1 - EPS_C) / (EPS_C * (1 - bt0)) * 0.5 * rho0 * u0 ** 2 / DP_C
    return abs(eq5 / eq8 - 1.0), 155 * re8 ** -0.37 / re7 ** -0.37


EQ58_GAP, EQ78_FACTOR = eq5_vs_eq8()
print("\n4. Eq. (5) + friction factor vs Eq. (8): the printed prefactor discrepancy")
print(f"   f_lg = 155*Re^-0.37 in Eq. (5) vs Eq. (8) direct: |rel diff| below 1e-14 "
      f"(here {EQ58_GAP:.1e}), an identity")
print(f"   Eq. (7) as printed (f_lg = Re_g^-0.37 on the hydraulic diameter)")
print(f"   differs from Eq. (8)'s friction factor by {EQ78_FACTOR:.1f}x "
      f"(= 155 x 6^-0.37 = {155*6**-0.37:.1f})")
print("   -> Eq. (7) cannot be literal; Eq. (8), which carries the error")
print("      statistics and (checks 7-8) the data, is what this page implements")

# %%
GRIDS = (50, 100, 200, 400, 800)


def grid_study(grids=GRIDS, K=K_DEA, outlet="face"):
    """Errors of the pymrm conversion against Eq. (2) integrated, and the observed orders.

    ``outlet="cell"`` reads c(L) from the last cell centre instead of the exit face.
    """
    errs = []
    for n in grids:
        m = absorber(n, K)
        xi_n = m.conversion() if outlet == "face" else 1.0 - float(m.c[-1, 0])
        errs.append(abs(xi_n - XI_EXACT))
    errs = np.array(errs)
    return errs, np.log2(errs[:-1] / errs[1:])


ERRS, ORDERS = grid_study()
# round-off of the linear solve itself: the same n = 800 system solved by a second
# direct factorisation (natural ordering instead of COLAMD)
ABS800 = absorber(GRIDS[-1])
C_ALT = splu(ABS800.jac_const, permc_spec="NATURAL").solve(-ABS800.g_const.ravel())


def solver_gap(model, c_alt):
    """|conversion from c_alt - conversion from model.c| on the same grid."""
    ref = model.conversion()
    model.c = c_alt.reshape(model.shape)
    gap = abs(model.conversion() - ref)
    model.solve()
    return gap


SOLVER_GAP = solver_gap(ABS800, C_ALT)
NOISE_BOUND = 1e-12                       # declared upper bound on that round-off
ERR_OVER_NOISE = ERRS[-1] / NOISE_BOUND
BALANCE_GAP = max(absorber(n).balance_gap() for n in (50, 200, 800))
A_GL_800 = a_gl_from_conversion(ABS800.conversion(), K_DEA, L_ABS, VG_ABS)
CELL_ERR_200 = abs(ABS.c[:, 0] - np.exp(-K_DEA * A_GL_DEMO * ABS.x_c / VG_ABS)).max()

print("5. The pymrm S3 solve against the paper's own closed form, Eq. (3)")
for n, e in zip(GRIDS, ERRS):
    print(f"   n = {n:4d}: |xi - exact| = {e:.3e}")
print("   observed order per grid doubling: "
      + ", ".join(f"{o:.3f}" for o in ORDERS) + " (first-order upwind on pure convection)")
print(f"   two direct factorisations of the n = {GRIDS[-1]} system agree on xi to below "
      f"1e-12 (here {SOLVER_GAP:.0e}); the finest-grid error is "
      f"{ERR_OVER_NOISE:.1e} times that bound, so the orders are not fitted to noise")
print(f"   CO2 balance on the exit face, inlet = outlet + absorbed, on n = 50, 200, 800: "
      f"gap below 1e-12 (here {BALANCE_GAP:.0e});")
print("   the exit-face value is the one that closes it, so it is the model's outlet")
print(f"   largest cell-centre error of the n = {N_DEMO} profile against exp(-K a_gl x/v_g): "
      f"{CELL_ERR_200:.2e}, at the inlet where the profile is steepest")
print(f"   Eq. (3) round trip at n = {GRIDS[-1]}: a_gl in {A_GL_DEMO:.1f} -> "
      f"{A_GL_800:.1f} m2/m3 ({(A_GL_800/A_GL_DEMO-1)*100:+.3f} %); the residual is")
print("   exactly the discretisation error: Eqs. (2) and (3) are the same")
print("   statement, so the round trip is an identity check on both")

# %%
CL7, CL6 = HoldupPressureClosure(OP7), HoldupPressureClosure(OP6)
SCALAR7, SCALAR6 = CL7.solve_scalar(), CL6.solve_scalar()
ROUTE_GAP = max(np.abs(SCALAR7["beta_dyn"] - sol7["beta_dyn"]).max(),
                np.abs(SCALAR6["beta_dyn"] - sol6["beta_dyn"]).max())
ROOTS = np.concatenate([CL7.sign_changes(), CL6.sign_changes()])
N_UNIQUE = int(np.sum(ROOTS == 1))
print("6. The closure: newton on all points at once against brentq point by point")
print(f"   largest hold-up difference below 1e-9 (here {ROUTE_GAP:.0e})")
print(f"   uniqueness: the residual b - Eq. 9(b) increases with b (a larger hold-up")
print(f"   raises u_g and so dP/L, which lowers Eq. 9), so each point has one root;")
print(f"   a scan of 2000 hold-ups in [0, 1 - beta_r) finds exactly one sign change at "
      f"{N_UNIQUE} of {ROOTS.size} points")

# %%
def re_g_range(s, group="Re_g_hyd"):
    """Points of a solve inside the printed range 200 < Re_g < 5000 of Eq. (8).

    ``group`` names the Reynolds number the range is applied to: ``Re_g_hyd`` on
    eps/a_s, as printed on p. 411, or ``Re_g_eq8``, the group inside Eq. (8).
    """
    re_g, lo, hi = s[group], P["Re_g_min"], P["Re_g_max"]
    return {"inside": (re_g >= lo) & (re_g <= hi), "n_above": int(np.sum(re_g > hi)),
            "n_below": int(np.sum(re_g < lo)), "min": float(re_g.min()), "max": float(re_g.max()),
            "margin": float(min(np.min(np.abs(re_g - lo)) / lo, np.min(np.abs(re_g - hi)) / hi))}


def range_stats(s7):
    """Range checks of the Fig. 7 solve against the other printed validity ranges."""
    re_l, dp, bt = s7["Re_l"], s7["dP_grav"], s7["beta_t"]
    return {
        "n_re_l": int(np.sum((re_l >= P["Re_l_min"]) & (re_l <= P["Re_l_max"]))),
        "re_l_margin": float(min(np.min(np.abs(re_l - P["Re_l_min"])) / P["Re_l_min"],
                                 np.min(np.abs(re_l - P["Re_l_max"])) / P["Re_l_max"])),
        "dp_grav_max": float(dp.max()),
        "n_bt": int(np.sum(bt > P["beta_t_min"])),
        "bt_min": float(bt.min()),

    }


SER24 = (holdup.v_g_m_s == 0.24).values
SER10 = (holdup.rho_g_kg_m3 == 10.4).values
RS7, RG7, RG7_EQ8 = range_stats(sol7), re_g_range(sol7), re_g_range(sol7, "Re_g_eq8")
IN7 = RG7["inside"]
print("7. Hold-up: coupled pair vs the 16 digitised Fig. 7 points")
print(f"   mean |dev| {np.abs(dev7).mean()*100:.1f} %, bias {dev7.mean()*100:+.1f} %, "
      f"worst {np.abs(dev7).max()*100:.1f} %")
print(f"   paper's own statistics for Eq. (9) over all 220 runs: "
      f"mean rel. error {P['eq9_mean_rel_error']*100:.0f} %, std {P['eq9_error_std']}")
print("   -> comfortably inside. The range check, counted rather than asserted:")
print(f"      Re_l in [2,55]: {RS7['n_re_l']}/16;  dP/rho_l gL <= 16: "
      f"{int(np.sum(sol7['dP_grav'] <= P['dP_rho_gL_max']))}/16 (max {RS7['dp_grav_max']:.2f});  "
      f"beta_t > 0.25: {RS7['n_bt']}/16")
print(f"      -> {16 - RS7['n_bt']} of the 16 sits just below Eq. (8)'s beta_t > 0.25 floor "
      f"(min {RS7['bt_min']:.3f}); a mild extrapolation,")
print("         flagged rather than hidden: the paper says Eq. (8) underestimates there,")
print("         approaching the Ergun limits")
GA7 = DP_C ** 3 * P["water_density"] ** 2 * G / P["water_viscosity"] ** 2
print(f"      Ga_l = {GA7:.4g}: this system IS the printed range cap 0.32e6 "
      f"({(GA7/0.32e6-1)*100:+.1f} %, check 3)")
print(f"      Re_g (hydraulic diameter eps/a_s, p. 411) in [200,5000]: {IN7.sum()}/16; "
      f"{RG7['n_above']} above 5000,")
print(f"      {RG7['n_below']} below 200: {int(np.sum(SER10 & ~IN7))} of the {SER10.sum()} points of the "
      f"10.4 kg/m3 series ({sol7['Re_g_hyd'][SER10].min():.0f} to "
      f"{sol7['Re_g_hyd'][SER10].max():.0f})")
print(f"      and {int(np.sum(~SER10 & ~IN7))} other (at {sol7['Re_g_hyd'][~SER10 & ~IN7].max():.0f}). "
      "Eq. (8) is extrapolated downwards there; the hold-ups")
print(f"      do not suffer: mean |dev| {np.abs(dev7[~IN7]).mean()*100:.1f} % below 200, "
      f"{np.abs(dev7[IN7]).mean()*100:.1f} % inside")
print(f"      the v_g = 0.24 m/s series, at Re_g {sol7['Re_g_hyd'][SER24].min():.0f} to "
      f"{sol7['Re_g_hyd'][SER24].max():.0f}, is inside; its deviations run from "
      f"{dev7[SER24].min()*100:+.1f} % to {dev7[SER24].max()*100:+.1f} %")

# %%
RG6, RG6_EQ8 = re_g_range(sol6), re_g_range(sol6, "Re_g_eq8")
INR = RG6["inside"]
N_HI = int(np.sum(sol6["dP_grav"] > P["dP_rho_gL_max"]))
DPG_MARGIN = float(np.min(np.abs(sol6["dP_grav"] - P["dP_rho_gL_max"])) / P["dP_rho_gL_max"])
print("8. Pressure gradient: coupled pair vs the 20 digitised Fig. 6 points")
print(f"   all 20 points:      mean |dev| {np.abs(dev6).mean()*100:.1f} %, "
      f"bias {dev6.mean()*100:+.1f} %")
print(f"   Re_g in [200,5000] ({INR.sum()} pts, on eps/a_s): mean |dev| "
      f"{np.abs(dev6[INR]).mean()*100:.1f} %, bias {dev6[INR].mean()*100:+.1f} %")
print(f"   Re_g below 200 ({RG6['n_below']} pts, down to {RG6['min']:.1f}): mean |dev| "
      f"{np.abs(dev6[~INR]).mean()*100:.1f} %, bias {dev6[~INR].mean()*100:+.1f} %; "
      f"{RG6['n_above']} above 5000 (largest {RG6['max']:.0f})")
print(f"   the range is read as printed. Applied to the group inside Eq. (8) it would hold "
      f"{RG7_EQ8['inside'].sum()} of the 16")
print(f"      and {RG6_EQ8['inside'].sum()} of the 20 points instead; the symbol list (p. 413) defines Re_g on R_h as well")
print(f"   note: {N_HI} high-density point{'s' if N_HI != 1 else ''} "
      f"sit{'' if N_HI != 1 else 's'} above Eq. 9's fitted "
      f"dP/rho_l gL <= 16 (max {sol6['dP_grav'].max():.1f}); there the co-predicted")
print(f"   hold-up is an extrapolation of Eq. (9); the largest measured value, "
      f"{pgrad.dP_L_N_m3.max()/(P['ethanol_density']*G):.1f}, is")
print("   above the printed 16 as well")
print(f"   paper's own statistics for Eq. (8): mean rel. error "
      f"{P['eq8_mean_rel_error']*100:.0f} %, std {P['eq8_error_std']}")
print(f"   -> inside the stated error, but with a systematic {dev6.mean()*100:+.0f} % bias; the")
print("      candidates are the unprinted tall-bed porosity, d_p = 3 +/- 0.5 mm,")
print("      the gas-identity ambiguity and Eq. (8)'s own prefactor, each measured:")


def pgrad_bias(op):
    """Mean (model - measured)/measured of the Fig. 6 pressure gradients for ``op``."""
    s = HoldupPressureClosure(op).solve()
    return float((s["dPL"] / pgrad.dP_L_N_m3.values - 1.0).mean())


def eps_for_zero_bias(op, lo=0.38, hi=0.42):
    """Porosity at which the Fig. 6 bias vanishes: brentq on a bracket widened until it brackets."""
    f = lambda e: pgrad_bias(op.with_(eps=e))
    while f(lo) * f(hi) > 0:
        lo, hi = max(lo - 0.02, 0.2), min(hi + 0.02, 0.6)
        if (lo, hi) == (0.2, 0.6) and f(lo) * f(hi) > 0:
            raise RuntimeError("no porosity in [0.2, 0.6] zeroes the bias")
    return brentq(f, lo, hi, xtol=1e-10)


def eps_elasticity(op, h=1e-4):
    """Local exponent d ln(dP/L) / d ln(eps): at fixed beta_t (Eqs. 5 to 8 only),
    and in the coupled solve (beta_t and beta_r = 0.06/eps respond)."""
    s = HoldupPressureClosure(op).solve()
    def fixed(e):
        b = s["beta_t"] - op.eps_beta_r / e     # the same beta_t at the new eps
        return closure_residual(b, op.with_(eps=e))[1].ravel()
    def coupled(e):
        return HoldupPressureClosure(op.with_(eps=e)).solve()["dPL"]
    dl = np.log(op.eps + h) - np.log(op.eps - h)
    return ((np.log(fixed(op.eps + h)) - np.log(fixed(op.eps - h))) / dl,
            (np.log(coupled(op.eps + h)) - np.log(coupled(op.eps - h))) / dl)


BIAS_EPS = {e: pgrad_bias(OP6.with_(eps=e)) for e in (0.37, 0.41)}   # 0.41 = printed + 0.02
EPS_ZERO = eps_for_zero_bias(OP6)
EL_FIXED, EL_COUPLED = eps_elasticity(OP6)
for e in (0.37, EPS_S, 0.41):
    b = dev6.mean() if e == EPS_S else BIAS_EPS[e]
    print(f"      eps = {e:.2f}: bias {b*100:+5.1f} %")
print(f"      dP/L ~ eps^{EL_FIXED.mean():.1f} at fixed beta_t; in the coupled solve, where")
print(f"      beta_t and beta_r = 0.06/eps respond, the local exponent is "
      f"{EL_COUPLED.max():.1f} to {EL_COUPLED.min():.1f} over the 20 points: strong")
print(f"      the bias vanishes at eps = {EPS_ZERO:.4f}, i.e. "
      f"{EPS_ZERO - EPS_S:+.4f} on the printed {EPS_S}")
print("      -> under +0.01 in porosity, well inside packing-to-packing scatter,")
print("         would remove the bias. Note +0.02 OVERSHOOTS it, to")
print(f"         {BIAS_EPS[0.41]*100:+.1f} %: this is a sensitivity, not a fit, and the")
print("         page keeps the printed 0.39 rather than tuning to the data")

def dp_for_zero_bias(op, lo=3.0e-3, hi=3.4e-3):
    """Sphere diameter at which the Fig. 6 bias vanishes: brentq on a widened bracket."""
    f = lambda d: pgrad_bias(op.with_(d_p=d))
    while f(lo) * f(hi) > 0:
        lo, hi = max(lo - 0.2e-3, 1.0e-3), min(hi + 0.2e-3, 6.0e-3)
        if (lo, hi) == (1.0e-3, 6.0e-3) and f(lo) * f(hi) > 0:
            raise RuntimeError("no d_p in [1, 6] mm zeroes the bias")
    return brentq(f, lo, hi, xtol=1e-12)


BIAS_DP = {d: pgrad_bias(OP6.with_(d_p=d)) for d in (2.5e-3, 3.5e-3)}
DP_ZERO = dp_for_zero_bias(OP6)
# bias change for a small step in each candidate, in percentage points
STEP_DP = 100 * (pgrad_bias(OP6.with_(d_p=DP_S - 0.05e-3))
                 - pgrad_bias(OP6.with_(d_p=DP_S + 0.05e-3))) / 2
STEP_EPS = 100 * (pgrad_bias(OP6.with_(eps=EPS_S - 0.005))
                  - pgrad_bias(OP6.with_(eps=EPS_S + 0.005))) / 2
print(f"      d_p is printed as 3 +/- 0.5 mm: the +/- 0.5 mm is the spread of the size")
print(f"      fraction, not the uncertainty of its effective diameter. Across that whole")
print(f"      spread the bias would run from {BIAS_DP[2.5e-3]*100:+.1f} % (2.5 mm) to "
      f"{BIAS_DP[3.5e-3]*100:+.1f} % (3.5 mm);")
print(f"      the bias vanishes at d_p = {DP_ZERO*1e3:.2f} mm, inside the printed range, as it")
print(f"      does at eps = {EPS_ZERO:.4f}. Neither is fitted; the page keeps 3.0 mm and 0.39")
print(f"      per small step: 0.05 mm in d_p moves the bias by {STEP_DP:.1f} points, "
      f"0.005 in eps by {STEP_EPS:.1f}")


def prefactor_for_zero_bias(op, lo=80.0, hi=400.0):
    """Prefactor of Eq. (8) at which the Fig. 6 bias vanishes; ``brentq`` raises
    when the bias has one sign over the whole bracket."""
    return brentq(lambda c: pgrad_bias(op.with_(eq8_prefactor=c)), lo, hi, xtol=1e-9)


def fig6_and_fig7(prefactor, op7=OP7):
    """Mean |dev| of Fig. 6, and mean |dev| and bias of Fig. 7, with that prefactor."""
    d7, d6 = deviations(HoldupPressureClosure(op7.with_(eq8_prefactor=prefactor)).solve(),
                        HoldupPressureClosure(OP6.with_(eq8_prefactor=prefactor)).solve())
    return np.abs(d6).mean(), np.abs(d7).mean(), d7.mean()


C8_ZERO = prefactor_for_zero_bias(OP6)
C8_D6, C8_D7, C8_B7 = fig6_and_fig7(C8_ZERO)
EPS_D6, DP_D6 = (np.abs(HoldupPressureClosure(op).solve()["dPL"] / pgrad.dP_L_N_m3.values - 1).mean()
                 for op in (OP6.with_(eps=EPS_ZERO), OP6.with_(d_p=DP_ZERO)))
print(f"      Eq. (8)'s prefactor, fitted to more systems than this one: {C8_ZERO:.0f} instead of 155")
print(f"      also removes the bias, and brings the Fig. 7 hold-ups, on the other packing, from")
print(f"      {np.abs(dev7).mean()*100:.1f} % to {C8_D7*100:.1f} % mean |dev| "
      f"(bias {dev7.mean()*100:+.1f} % to {C8_B7*100:+.1f} %)")
print(f"      Fig. 6 cannot tell the three apart: mean |dev| {EPS_D6*100:.1f} % with eps, "
      f"{DP_D6*100:.1f} % with d_p, {C8_D6*100:.1f} % with")
print("      the prefactor at its zero-bias value. The page keeps the printed constants")


def gas_flip(op, he=HE, n2=N2):
    """Flip every gas-ambiguous Fig. 6 point (nitrogen by default) to helium.

    Returns the largest He/N2 viscosity ratio on those rows, the largest change
    of dP/L on them, and the overall bias after the flip.
    """
    amb = pgrad.assumed_gas.values == "ambiguous"
    rho = pgrad.rho_g_kg_m3.values
    eta_he, eta_n2 = gas_viscosity(rho, *he), gas_viscosity(rho, *n2)
    base = HoldupPressureClosure(op.with_(eta_g=np.where(amb, eta_n2, op.eta_g))).solve()
    alt = HoldupPressureClosure(op.with_(eta_g=np.where(amb, eta_he, op.eta_g))).solve()
    return (float((eta_he[amb] / eta_n2[amb]).max()),
            float(np.abs(alt["dPL"][amb] / base["dPL"][amb] - 1).max()),
            float((alt["dPL"] / pgrad.dP_L_N_m3.values - 1.0).mean()))


VISC_RATIO, FLIP_MAX, FLIP_BIAS = gas_flip(OP6)
print(f"      gas identity: {N_AMBIGUOUS} of 20 points are density-ambiguous. Their He/N2")
print(f"      viscosity ratio reaches {VISC_RATIO:.3f}, but it enters as Re_g^-0.37, so flipping all")
print(f"      {N_AMBIGUOUS} to the other gas moves dP/L by at most {FLIP_MAX*100:.1f} % "
      f"and the overall bias from")
print(f"      {dev6.mean()*100:+.1f} % to {FLIP_BIAS*100:+.1f} % "
      f"({(FLIP_BIAS - dev6.mean())*100:+.2f} points). It is the smallest of the candidates,")
print("      and it cannot explain the bias: it points the wrong way.")

# %% [markdown]
# ### The size of the gas effect on the hold-up, from one pair of series
#
# In Fig. 7 the open-circle and filled-square series share $v_g = 0.05$ m/s and
# the same four nominal $v_l$ settings, and differ in gas density (52.2 against
# 10.4 kg/m³). The figure does not name the gas. Within the 7.5 MPa of the
# apparatus 52.2 kg/m³ must be nitrogen; 10.4 kg/m³ is either nitrogen or helium, at
# the pressures printed below. In both cases the pressure changes with the
# density, so this pair measures the size of the gas effect. It cannot separate
# density from pressure. The paper separates the two in its Fig. 2, for the
# trickle-to-pulse transition: helium at 7.0 MPa and nitrogen at 1.0 MPa share one line.
#
# The model routes the entire effect through $\Delta P$ in Eq. (9), since $\rho_g$
# appears nowhere else in it: at higher $\rho_g$ the pressure gradient grows, the
# modified Galileo number grows, and the hold-up falls. The cell compares the
# size of that shift with the measured one. As a yardstick it also prints the same
# comparison for the two pairs of series at constant density, where only $v_g$
# differs. The digitised abscissae of the paired series are not bit-identical,
# because each was read off the figure separately; the cell prints how far apart
# they are and what that is worth.

# %%
def matched_pair(s7, low="filled_square", high="open_circle"):
    """Measured and model hold-up ratios of two Fig. 7 series, paired by v_l order."""
    a = holdup[holdup.marker == high].sort_values("v_l_m_s")
    b = holdup[holdup.marker == low].sort_values("v_l_m_s")
    r_meas = b.beta_dyn.values / a.beta_dyn.values
    r_model = s7["beta_dyn"][b.index.values] / s7["beta_dyn"][a.index.values]
    mismatch = np.abs(b.v_l_m_s.values / a.v_l_m_s.values - 1.0)
    return a, r_meas, r_model, mismatch


OC, R_MEAS, R_MODEL, VL_MISMATCH = matched_pair(sol7)
SHIFT_MEAS, SHIFT_MODEL = R_MEAS.mean() - 1.0, R_MODEL.mean() - 1.0
print(f"how well matched the two series are in v_l: worst mismatch "
      f"{VL_MISMATCH.max()*100:.1f} % (digitisation, not design)")
print(f"   beta_dyn ~ Re_l^0.55, so that is worth "
      f"{((1+VL_MISMATCH.max())**0.55 - 1)*100:.1f} % on the ratio, an order of")
print("   magnitude smaller than the effect being measured, so the pairing holds")


def pair_gap(s7, low, high):
    """Model over measured mean hold-up ratio of two Fig. 7 series, minus 1."""
    _, r_meas, r_model, _ = matched_pair(s7, low, high)
    return r_model.mean() / r_meas.mean() - 1.0


def helium_shift(op):
    """Predicted density shift of the hold-up with the 10.4 kg/m3 series in helium."""
    eta = np.where(SER10, gas_viscosity(op.rho_g, *HE), op.eta_g)
    return matched_pair(HoldupPressureClosure(op.with_(eta_g=eta)).solve())[2].mean() - 1.0


SHIFT_HE = helium_shift(OP7)
GAP_V1 = pair_gap(sol7, "open_circle", "filled_circle")     # v_g 0.05 against 0.11 m/s
GAP_V2 = pair_gap(sol7, "filled_circle", "open_square")     # v_g 0.11 against 0.24 m/s
REPRODUCIBILITY = 0.05     # p. 407: dynamic hold-ups "reproducible within a relative error of 5"
print("\nbeta_dyn(rho_g=10.4) / beta_dyn(rho_g=52.2), both at v_g = 0.05 m/s:")
print(pd.DataFrame({"v_l [mm/s]": OC.v_l_m_s.values * 1e3, "measured": R_MEAS,
                    "model": R_MODEL}).to_string(index=False, float_format="%.3f"))
print(f"   mean measured ratio {R_MEAS.mean():.3f}, mean model ratio {R_MODEL.mean():.3f}")
print(f"   gas and pressure (Table 2): 52.2 kg/m3 is nitrogen at {52.2/N2[0]:.0f} bar; "
      f"10.4 kg/m3 is nitrogen at {10.4/N2[0]:.0f} bar")
print(f"      or helium at {10.4/HE[0]:.0f} bar")
print(f"   -> between the two densities the measured hold-up changes by {SHIFT_MEAS*100:.1f} %; "
      f"Eq. (9), through the")
print(f"      pressure gradient alone, predicts {SHIFT_MODEL*100:.1f} % "
      f"({SHIFT_HE*100:.1f} % if the 10.4 kg/m3 gas is helium),")
print(f"      {SHIFT_MODEL/SHIFT_MEAS:.1f} times the measured shift")
print(f"      on the ratio itself that is {(R_MODEL.mean()/R_MEAS.mean()-1)*100:+.1f} %, against the "
      f"{REPRODUCIBILITY*100:.0f} % reproducibility of a dynamic hold-up (p. 407)")
print(f"      the same comparison at constant density: {GAP_V1*100:+.1f} % for v_g = 0.05 against "
      f"0.11 m/s, {GAP_V2*100:+.1f} % for 0.11 against 0.24")
print("      The pair gives no evidence for a density effect outside the pressure gradient.")


def as_reading(op):
    """The per-particle-volume reading of a_s in Eq. (9): its factor on Eq. (9) at a
    given pressure gradient, and the coupled hold-up ratios and bias it gives."""
    factor = (6.0 / op.eps / (6.0 * (1.0 - op.eps) / op.eps)) ** 0.65
    base = HoldupPressureClosure(op).solve()["beta_dyn"]
    alt = HoldupPressureClosure(op.with_(a_s_per_bed=False)).solve()["beta_dyn"]
    return factor, alt / base, float((alt / holdup.beta_dyn.values - 1.0).mean())


AS_FACTOR, AS_RATIO, AS_BIAS = as_reading(OP7)
print("\nthe a_s convention in Eq. (9)")
print(f"   reading a_s per particle volume multiplies Eq. (9) by {AS_FACTOR:.2f}x at a given")
print(f"   pressure gradient; coupled, the hold-up predictions rise by "
      f"{(AS_RATIO.min()-1)*100:.0f} % to {(AS_RATIO.max()-1)*100:.0f} %,")
print(f"   a bias of {AS_BIAS*100:+.1f} % against the data, where the per-bed-volume reading "
      f"gives {dev7.mean()*100:+.1f} %: the per-bed-volume reading is the paper's")

# %%
def no_gas_holdup(v_g, eps=EPS_C):
    """Dynamic hold-up of water at 8 mm/s on the cylinders at gas velocity ``v_g``."""
    op = OperatingPoints([v_g], [8e-3], [52.2], [float(gas_viscosity(52.2, *N2))],
                         P["water_density"], P["water_viscosity"], eps, DP_C, EPS_BR)
    return float(HoldupPressureClosure(op).solve()["beta_dyn"][0])


print("the limit of no gas flow (water at 8 mm/s on the cylinders)")
try:
    with np.errstate(all="ignore"):
        no_gas_holdup(0.0)
    print("   v_g = 0: solved")
except (NewtonBreakdown, RuntimeError) as err:
    print(f"   v_g = 0: raises {type(err).__name__}, because Eq. (8) contains Re_g^-0.37")
B_NO_GAS = no_gas_holdup(1e-6)
print(f"   v_g = 1e-6 m/s: beta_dyn = {B_NO_GAS:.4f}")
GAS_SIDE_BAR = 18.0 / P["n2_density_per_bar"]     # p. 410: 18 kg/m3, aqueous DEA
print(f"gas-side resistance of the CO2 absorption can no longer be neglected above 18 kg/m3 (p. 410),")
print(f"   which is nitrogen at {GAS_SIDE_BAR:.0f} bar")

# %%
# Inputs that an adaptation is likely to use: a hydrogenation, and a viscous liquid with almost no gas
def reuse_cases(eps=EPS_S):
    """Hydrogen at 7 MPa over the spheres, and 40 % ethylene glycol with almost no gas."""
    h2 = OperatingPoints([0.1], [5e-3], [7e6 * 2.016e-3 / (R_GAS * 300.0)], [9.0e-6],    # ideal gas, 300 K
                         P["ethanol_density"], P["ethanol_viscosity"], eps, DP_S, EPS_BR)
    gly = OperatingPoints([1e-6], [14e-3], [N2[0]], [N2[1]], P["etg40_density"], P["etg40_viscosity"],
                          eps, DP_S, EPS_BR)
    return [HoldupPressureClosure(op).solve() for op in (h2, gly)]


s_h2, s_gly = reuse_cases()
RE_G_H2, BT_GLY, RE_L_GLY = (float(v[0]) for v in (s_h2["Re_g_hyd"], s_gly["beta_t"], s_gly["Re_l"]))
print(f"hydrogen at 7 MPa, 300 K, 0.1 m/s with ethanol at 5 mm/s over 3 mm spheres: Re_g = {RE_G_H2:.0f} (the range starts at 200)")
print(f"40 % ethylene glycol at 14 mm/s, almost no gas: beta_t = {BT_GLY:.4f} at Re_l = {RE_L_GLY:.0f}, "
      f"Ga_l = {float(s_gly['Ga_l'][0]):.1e}: Re_l and Ga_l in range, Re_g not, bed full of liquid")

# %% [markdown]
# ### Claims: what each number is, and how it is checked
#
# Every number the page stands behind is registered once, in the cell below
# (`docs/claims-design.md` in the gallery repository):
#
# - a **value** is a result whose size is set by physics, the data or the
#   discretisation. CI holds it to a relative tolerance of the committed
#   baseline, 5 % unless the cell says otherwise. Closed-form and root-found
#   values carry tighter tolerances, so that a transcription defect fails them;
# - a **bound** is a quantity whose size is not physics: an identity, a
#   solver-tolerance gap, a convergence order. It is checked against its stated
#   limits on every run and states its basis;
# - an **exact** result is a count or a label, with its distance to the
#   threshold that decided it.

# %%
# --- agreement with the two figures ------------------------------------------------
claims.value("holdup_mean_abs_dev", np.abs(dev7).mean())
claims.value("holdup_bias", dev7.mean())
claims.value("holdup_worst_abs_dev", np.abs(dev7).max())
claims.value("pgrad_mean_abs_dev", np.abs(dev6).mean())
claims.value("fig6_max_n2_pressure_mpa", pgrad.rho_g_kg_m3.max() / N2[0] / 10, note="nitrogen, Table 2")
claims.value("pgrad_bias", dev6.mean())
claims.value("pgrad_worst_abs_dev", np.abs(dev6).max())
claims.value("pgrad_inrange_mean_abs_dev", np.abs(dev6[INR]).mean())
claims.value("pgrad_inrange_bias", dev6[INR].mean())
claims.value("pgrad_below200_mean_abs_dev", np.abs(dev6[~INR]).mean(), note="Re_g on eps/a_s")
claims.value("holdup_inrange_mean_abs_dev", np.abs(dev7[IN7]).mean(), note="Re_g on eps/a_s")
claims.value("holdup_below200_mean_abs_dev", np.abs(dev7[~IN7]).mean(), note="Re_g on eps/a_s")
claims.value("ser024_dev_min", dev7[SER24].min(), note="v_g = 0.24 m/s series")
claims.value("ser024_dev_max", dev7[SER24].max(), note="v_g = 0.24 m/s series")
# --- counts set by the data ------------------------------------------------------------
claims.exact("n_operating_points", OP7.n + OP6.n, structural=True,
             note="rows of the two digitised CSVs")
claims.exact("n_gas_ambiguous", N_AMBIGUOUS, structural=True,
             note="Fig. 6 rows whose density admits either gas; set by the data")
# --- ranges, counted with their margins ------------------------------------------------
# min_margin 0.01 (relative) covers round-off and the solver tolerance many times over;
# it does not cover the porosity or digitisation uncertainty, which the sensitivity
# rows of the Validation section measure separately.
claims.exact("fig7_n_re_l_in_range", RS7["n_re_l"], margin=RS7["re_l_margin"], min_margin=0.01,
             note="margin: closest Re_l to 2 or 55, relative")
claims.value("fig7_dp_grav_max", RS7["dp_grav_max"])
claims.count("fig7_n_beta_t_above_025", sol7["beta_t"], P["beta_t_min"], min_margin=0.01,
             note="beta_t > 0.25, Eq. 8's fitted floor")
claims.value("fig7_beta_t_min", RS7["bt_min"], rtol=0.01)
for fig, rg in (("fig7", RG7), ("fig6", RG6)):     # Re_g on eps/a_s, as printed on p. 411
    for name, n in (("in_range", int(rg["inside"].sum())), ("below_200", rg["n_below"]),
                    ("above_5000", rg["n_above"])):
        claims.exact(f"{fig}_n_re_g_{name}", n, margin=rg["margin"], min_margin=0.01,
                     note="Re_g on eps/a_s; margin: closest Re_g to 200 or 5000, relative")
    claims.value(f"{fig}_re_g_min", rg["min"])
    claims.value(f"{fig}_re_g_max", rg["max"])
claims.exact("fig6_n_dp_grav_above_16", N_HI, margin=DPG_MARGIN, min_margin=0.01,
             note="margin: closest dP/(rho_l g L) to 16, relative")
# --- the closure ---------------------------------------------------------------------
claims.bound("closure_newton_vs_brentq", ROUTE_GAP, max=1e-9, basis="tolerance",
             note="newton tol 1e-10 on hold-ups of order 0.1; brentq to 1e-14")
claims.exact("closure_unique_roots", N_UNIQUE, structural=True,
             note="the residual increases with the hold-up at every point: a property "
                  "of Eqs. 6, 8 and 9 (Eq. 9 decreases in dP/L, dP/L increases in beta_t)")
# --- transcription checks ------------------------------------------------------------------
claims.value("table2_n2_density_relerr", T2["rho_relerr_n2"], rtol=1e-6)
claims.value("table2_he_density_relerr", T2["rho_relerr_he"], rtol=1e-6)
claims.value("he_n2_density_coeff_ratio", T2["he_n2_ratio"], rtol=1e-9)
claims.value("he70_n2_10_equiv_relerr", T2["equiv_relerr"], rtol=1e-9)
claims.value("ga_l_cap_relerr", T2["ga_cap_relerr"], rtol=1e-6)
claims.value("re_l_at_vl_max", T2["re_l_vlmax"], rtol=1e-9)
claims.value("ga_l_table2_min", T2["ga_min"], rtol=1e-6)
claims.bound("eq5_eq8_identity", EQ58_GAP, max=1e-14, basis="identity",
             note="Eq. 5 with f_lg = 155 Re^-0.37 is Eq. 8 rearranged")
claims.value("eq7_eq8_factor", EQ78_FACTOR, rtol=1e-9, note="155 x 6^-0.37")
# --- the S3 absorption model -----------------------------------------------------------
claims.value("xi_n200", XI, rtol=1e-6)
claims.value("xi_upwind_err_n200", ERRS[2], note="exit-face value against Eq. 2 integrated")
claims.value("xi_upwind_err_n800", ERRS[-1])
claims.value("a_gl_roundtrip_n200_pct", (A_GL_BACK / A_GL_DEMO - 1) * 100)
claims.value("a_gl_roundtrip_n800_pct", (A_GL_800 / A_GL_DEMO - 1) * 100)
claims.value("xi_cell_err_n200", CELL_ERR_200, note="largest cell-centre error of the profile")
claims.bound("xi_order_finest", ORDERS[-1], min=0.95, max=1.05, basis="theory",
             note="first-order upwind, n = 400 and 800")
claims.bound("xi_order_coarsest", ORDERS[0], min=0.9, max=1.1, basis="theory",
             note="first-order upwind, n = 50 and 100")
claims.bound("xi_balance_gap", BALANCE_GAP, max=1e-12, basis="identity",
             note="1 - c_face - K a_gl sum(c dx)/v_g, n = 50, 200, 800")
claims.bound("xi_two_solver_gap", SOLVER_GAP, max=NOISE_BOUND, basis="tolerance",
             note="splu COLAMD against natural ordering, n = 800")
claims.bound("xi_finest_err_over_noise", ERR_OVER_NOISE, min=1e3, basis="tolerance",
             note="finest-grid error over the declared round-off bound 1e-12")
# --- the porosity, d_p and gas-identity candidates ----------------------------------------------
claims.value("pgrad_bias_eps037", BIAS_EPS[0.37])
claims.value("pgrad_bias_eps041", BIAS_EPS[0.41])
claims.value("eps_zero_bias", EPS_ZERO, rtol=1e-6, note="brentq to 1e-10")
claims.value("eps_zero_shift", EPS_ZERO - EPS_S, rtol=1e-4)
claims.value("dpl_eps_exponent_fixed_beta", EL_FIXED.mean(), rtol=1e-6,
             note="central difference h = 1e-4; at fixed beta_t it is -3 - 1.37 eps/(1-eps)")
claims.value("dpl_eps_exponent_coupled_min", EL_COUPLED.min(), rtol=1e-3)
claims.value("dpl_eps_exponent_coupled_max", EL_COUPLED.max(), rtol=1e-3)
claims.value("pgrad_bias_dp25", BIAS_DP[2.5e-3])
claims.value("dp_zero_bias_mm", DP_ZERO * 1e3, rtol=1e-6, note="brentq to 1e-12 m")
claims.value("bias_step_dp_005mm_pts", STEP_DP)
claims.value("bias_step_eps_0005_pts", STEP_EPS)
claims.value("eq8_prefactor_zero_bias", C8_ZERO, rtol=1e-3, note="brentq to 1e-9; 155 is printed")
claims.value("pgrad_mean_abs_dev_prefactor", C8_D6, note="Fig. 6 at the zero-bias prefactor")
claims.value("holdup_mean_abs_dev_prefactor", C8_D7, note="Fig. 7 at the zero-bias prefactor")
claims.value("holdup_bias_prefactor", C8_B7, note="Fig. 7 at the zero-bias prefactor")
claims.exact("gas_flip_smallest_candidate",
             bool(abs(FLIP_BIAS - dev6.mean()) * 100 < min(abs(STEP_DP), abs(STEP_EPS))),
             margin=min(abs(STEP_DP), abs(STEP_EPS)) - abs(FLIP_BIAS - dev6.mean()) * 100,
             min_margin=0.5, note="margin in percentage points of bias")
claims.value("pgrad_bias_dp35", BIAS_DP[3.5e-3])
claims.value("he_n2_viscosity_ratio_max", VISC_RATIO, rtol=1e-6)
claims.value("gas_flip_dpl_change_max", FLIP_MAX)
claims.value("gas_flip_bias", FLIP_BIAS)
claims.value("gas_flip_bias_shift_pts", (FLIP_BIAS - dev6.mean()) * 100, rtol=0.02)
# --- the matched pair and the a_s convention ---------------------------------------------
claims.value("gas_density_ratio_meas", R_MEAS.mean(), rtol=1e-3)
claims.value("gas_density_ratio_model", R_MODEL.mean(), rtol=1e-3)
claims.value("gas_density_shift_meas_pct", SHIFT_MEAS * 100)
claims.value("gas_density_shift_model_pct", SHIFT_MODEL * 100)
claims.value("gas_density_overprediction", SHIFT_MODEL / SHIFT_MEAS)
claims.value("gas_density_ratio_discrepancy_pct", (R_MODEL.mean() / R_MEAS.mean() - 1) * 100)
claims.value("gas_density_shift_model_he_pct", SHIFT_HE * 100, note="10.4 kg/m3 series in helium")
claims.value("vg_005_011_ratio_discrepancy_pct", GAP_V1 * 100, note="constant density")
claims.value("vg_011_024_ratio_discrepancy_pct", GAP_V2 * 100, note="constant density")
claims.value("matched_pair_vl_mismatch_max", VL_MISMATCH.max())
claims.value("as_alt_factor", AS_FACTOR, rtol=1e-9)
claims.value("as_alt_coupled_rise_min_pct", (AS_RATIO.min() - 1) * 100)
claims.value("as_alt_coupled_rise_max_pct", (AS_RATIO.max() - 1) * 100)
claims.value("as_alt_bias", AS_BIAS)
# --- limits quoted in Reuse and in What pymrm adds ----------------------------------------
claims.value("no_gas_beta_dyn", B_NO_GAS, rtol=0.01, note="v_g = 1e-6 m/s, water at 8 mm/s")
claims.value("h2_re_g", RE_G_H2, rtol=1e-3, note="hydrogen, 7 MPa, 300 K, 0.1 m/s, 3 mm spheres")
claims.value("glycol_beta_t_no_gas", BT_GLY, rtol=1e-4, note="v_g = 1e-6 m/s, v_l = 14 mm/s")
claims.value("gas_side_limit_n2_bar", GAS_SIDE_BAR, rtol=1e-6, note="18 kg/m3 of nitrogen")

# prose numbers
claims.says("80", "eq7_eq8_factor")                          # The published model
claims.says("1.44", "as_alt_factor")                         # Parameters, assumption 3
claims.says("21", "as_alt_coupled_rise_min_pct")
claims.says("41", "as_alt_coupled_rise_max_pct")
claims.says("2.9 %", "holdup_mean_abs_dev")                  # What pymrm adds
claims.says("10 %", "pgrad_mean_abs_dev")
claims.says("6.3", "fig6_max_n2_pressure_mpa")
claims.says("9.2", "gas_density_shift_meas_pct")
claims.says("13.1", "gas_density_shift_model_pct")
claims.says("1.4", "gas_density_overprediction")
claims.says("3.5", "gas_density_ratio_discrepancy_pct")
claims.says("12.6", "gas_density_shift_model_he_pct")         # assumption 2
claims.says("2.4", "vg_005_011_ratio_discrepancy_pct")
claims.says("-2.4", "vg_011_024_ratio_discrepancy_pct")
claims.says("16", "gas_side_limit_n2_bar")
claims.says("8.6 %", "pgrad_inrange_mean_abs_dev")           # meta.yaml agreement
claims.says("9", "fig6_n_re_g_in_range")
claims.says("5", "fig7_n_re_g_below_200")                    # meta.yaml caveats
claims.says("11", "fig6_n_re_g_below_200")
claims.says("135", "eq8_prefactor_zero_bias")                # meta.yaml agreement
claims.says("3.8 %", "pgrad_mean_abs_dev_prefactor")
claims.says("2.0 %", "holdup_mean_abs_dev_prefactor")
claims.says("96", "h2_re_g")                                 # Reuse
claims.says("0.999", "glycol_beta_t_no_gas")
claims.says("3.5e4", "ga_l_table2_min")                      # Reuse
claims.says("under 0.01", "eps_zero_shift")                  # printed and in meta.yaml
claims.says("0.3987", "eps_zero_bias")
claims.says("-11.8 %", "pgrad_bias_eps041")
claims.says("3.18", "dp_zero_bias_mm")                      # printed and in meta.yaml
claims.says("29.5 %", "as_alt_bias")                         # meta.yaml validation
claims.says("0.991", "xi_order_coarsest")
claims.says("0.999", "xi_order_finest")
claims.says("2.5e8", "xi_finest_err_over_noise")
claims.says("3.9 %", "gas_flip_dpl_change_max")              # meta.yaml caveats

# %% [markdown]
# ### The defect-injection table
#
# Each row breaks one thing on purpose, **re-runs** the computation behind a
# claim with the defect in place, and hands the result to `claims.breaks`, which
# records whether the claim's own check (its tolerance or its bound) catches it.
# Defects enter where they physically enter: a parameter of the table, a
# transcription of an equation, a solver setting. Every claim that is not
# structural must be failed by at least one row, and the last cell of the page
# raises otherwise.

# %%
BREAK = []


def brk(name, metric, value, note=""):
    """One injected defect: ``value`` is what claim ``metric`` becomes with it."""
    caught = claims.breaks(name, metric, value)
    clean = claims[metric]
    if claims.metrics[metric]["kind"] == "bound":
        clean = f"(here {clean:.3g})"      # a bound's own value is not published: masked
    BREAK.append(dict(defect=name, metric=metric, clean=clean, broken=value, caught=caught))


# --- the Fig. 7 packing: porosity 0.41 instead of the printed 0.43 --------------------------
ROW = "cylinder porosity 0.41 instead of 0.43"
_op7 = OP7.with_(eps=0.41)
_s7 = HoldupPressureClosure(_op7).solve()
_d7 = _s7["beta_dyn"] / holdup.beta_dyn.values - 1.0
_rs7 = range_stats(_s7)
for metric, val in (("holdup_mean_abs_dev", np.abs(_d7).mean()), ("holdup_bias", _d7.mean()),
                    ("holdup_worst_abs_dev", np.abs(_d7).max()),
                    ("ser024_dev_min", _d7[SER24].min()), ("ser024_dev_max", _d7[SER24].max()),
                    ("fig7_dp_grav_max", _rs7["dp_grav_max"]),
                    ("fig7_n_beta_t_above_025", _rs7["n_bt"]),
                    ("fig7_beta_t_min", _rs7["bt_min"]),
                    ("holdup_inrange_mean_abs_dev",
                     np.abs(_d7[re_g_range(_s7)["inside"]]).mean()),
                    ("holdup_below200_mean_abs_dev",
                     np.abs(_d7[~re_g_range(_s7)["inside"]]).mean()),
                    ("gas_density_shift_model_he_pct", helium_shift(_op7) * 100),
                    ("vg_005_011_ratio_discrepancy_pct",
                     pair_gap(_s7, "open_circle", "filled_circle") * 100),
                    ("vg_011_024_ratio_discrepancy_pct",
                     pair_gap(_s7, "filled_circle", "open_square") * 100),
                    ("no_gas_beta_dyn", no_gas_holdup(1e-6, eps=0.41)),
                    ("h2_re_g", reuse_cases(0.41)[0]["Re_g_hyd"][0]),
                    ("glycol_beta_t_no_gas", reuse_cases(0.41)[1]["beta_t"][0])):
    brk(ROW, metric, val)
_f, _r, _b = as_reading(_op7)
brk(ROW, "as_alt_factor", _f)
brk(ROW, "as_alt_coupled_rise_min_pct", (_r.min() - 1) * 100)
brk(ROW, "as_alt_coupled_rise_max_pct", (_r.max() - 1) * 100)
brk(ROW, "as_alt_bias", _b)
_, _rm, _rp, _ = matched_pair(_s7)
brk(ROW, "gas_density_ratio_model", _rp.mean())
brk(ROW, "gas_density_shift_model_pct", (_rp.mean() - 1) * 100)
brk(ROW, "gas_density_overprediction", (_rp.mean() - 1) / (_rm.mean() - 1))
brk(ROW, "gas_density_ratio_discrepancy_pct", (_rp.mean() / _rm.mean() - 1) * 100)

# --- the Reynolds number the printed range refers to ----------------------------------------
ROW = "range 200 to 5000 applied to the group inside Eq. 8"
for _fig, _rg in (("fig7", re_g_range(sol7, "Re_g_eq8")), ("fig6", re_g_range(sol6, "Re_g_eq8"))):
    for metric, val in (("n_re_g_in_range", int(_rg["inside"].sum())),
                        ("n_re_g_below_200", _rg["n_below"]), ("n_re_g_above_5000", _rg["n_above"]),
                        ("re_g_min", _rg["min"]), ("re_g_max", _rg["max"])):
        brk(ROW, f"{_fig}_{metric}", val)

# --- the Fig. 7 liquid: water viscosity 1.5 mPa s instead of 1.0 --------------------------------
ROW = "water viscosity 1.5 mPa s instead of 1.0"
_p = dict(P, water_viscosity=1.5e-3)
_t2 = table2_checks(_p)
brk(ROW, "ga_l_cap_relerr", _t2["ga_cap_relerr"])
brk(ROW, "re_l_at_vl_max", _t2["re_l_vlmax"])
_rs = range_stats(HoldupPressureClosure(OP7.with_(eta_l=0.5e-3)).solve())
brk("water viscosity 0.5 mPa s instead of 1.0", "fig7_n_re_l_in_range", _rs["n_re_l"])

# --- the Fig. 6 packing: sphere diameter 3.5 mm instead of 3.0 ------------------------------------
ROW = "sphere diameter 3.5 mm instead of 3.0"
_op6 = OP6.with_(d_p=3.5e-3)
_s6 = HoldupPressureClosure(_op6).solve()
_d6 = _s6["dPL"] / pgrad.dP_L_N_m3.values - 1.0
_inr = re_g_range(_s6)["inside"]
for metric, val in (("pgrad_mean_abs_dev", np.abs(_d6).mean()), ("pgrad_bias", _d6.mean()),
                    ("pgrad_worst_abs_dev", np.abs(_d6).max()),
                    ("pgrad_inrange_mean_abs_dev", np.abs(_d6[_inr]).mean()),
                    ("pgrad_inrange_bias", _d6[_inr].mean()),
                    ("pgrad_below200_mean_abs_dev", np.abs(_d6[~_inr]).mean()),
                    ("eq8_prefactor_zero_bias", prefactor_for_zero_bias(_op6)),
                    ("fig6_n_dp_grav_above_16",
                     int(np.sum(_s6["dP_grav"] > P["dP_rho_gL_max"]))),
                    ("pgrad_bias_eps037", pgrad_bias(_op6.with_(eps=0.37))),
                    ("pgrad_bias_eps041", pgrad_bias(_op6.with_(eps=0.41))),
                    ("eps_zero_bias", eps_for_zero_bias(_op6)),
                    ("eps_zero_shift", eps_for_zero_bias(_op6) - EPS_S)):
    brk(ROW, metric, val)
_vr, _fm, _fb = gas_flip(_op6)
brk(ROW, "gas_flip_bias", _fb)
brk(ROW, "gas_flip_bias_shift_pts", (_fb - _d6.mean()) * 100)
_ef, _ec = eps_elasticity(_op6)
brk(ROW, "dpl_eps_exponent_coupled_min", _ec.min())
brk(ROW, "dpl_eps_exponent_coupled_max", _ec.max())
ROW = "Eq. 8 prefactor left at 155"
for metric, val in zip(("pgrad_mean_abs_dev_prefactor", "holdup_mean_abs_dev_prefactor",
                        "holdup_bias_prefactor"), fig6_and_fig7(155.0)):
    brk(ROW, metric, val)
ROW = "sphere porosity 0.41 instead of 0.39"
brk(ROW, "pgrad_bias_dp25", pgrad_bias(OP6.with_(eps=0.41, d_p=2.5e-3)))
brk(ROW, "pgrad_bias_dp35", pgrad_bias(OP6.with_(eps=0.41, d_p=3.5e-3)))
brk(ROW, "dpl_eps_exponent_fixed_beta", eps_elasticity(OP6.with_(eps=0.41))[0].mean())
_op = OP6.with_(eps=0.41)
brk(ROW, "dp_zero_bias_mm", dp_for_zero_bias(_op) * 1e3)
brk(ROW, "bias_step_dp_005mm_pts", 100 * (pgrad_bias(_op.with_(d_p=DP_S - 0.05e-3))
                                          - pgrad_bias(_op.with_(d_p=DP_S + 0.05e-3))) / 2)
brk(ROW, "bias_step_eps_0005_pts", 100 * (pgrad_bias(_op.with_(eps=0.41 - 0.005))
                                          - pgrad_bias(_op.with_(eps=0.41 + 0.005))) / 2)
_vr, _fm, _fb = gas_flip(OP6, he=(HE[0], HE[1], 0.060e-3))
brk("He viscosity at 100 bar 0.060 mPa s instead of 0.020", "gas_flip_smallest_candidate",
    bool(abs(_fb - dev6.mean()) * 100 < min(abs(STEP_DP), abs(STEP_EPS))))

ROW = "sphere diameter 2.5 mm instead of 3.0"
_s6 = HoldupPressureClosure(OP6.with_(d_p=2.5e-3)).solve()
brk(ROW, "pgrad_worst_abs_dev", np.abs(_s6["dPL"] / pgrad.dP_L_N_m3.values - 1.0).max())
brk(ROW, "fig6_n_dp_grav_above_16", int(np.sum(_s6["dP_grav"] > P["dP_rho_gL_max"])))

# --- the a_s convention of Eq. 9: per particle volume instead of per bed volume ------------------
ROW = "a_s per particle volume in Eq. 9"
_s7 = HoldupPressureClosure(OP7.with_(a_s_per_bed=False)).solve()
_d7 = _s7["beta_dyn"] / holdup.beta_dyn.values - 1.0
brk(ROW, "holdup_bias", _d7.mean())
brk(ROW, "holdup_mean_abs_dev", np.abs(_d7).mean())
brk(ROW, "fig7_n_beta_t_above_025", range_stats(_s7)["n_bt"])

# --- the helium viscosity of Table 2 ----------------------------------------------------------------
ROW = "He viscosity at 100 bar 0.025 mPa s instead of 0.020"
_vr, _fm, _fb = gas_flip(OP6, he=(HE[0], HE[1], 0.025e-3))
brk(ROW, "he_n2_viscosity_ratio_max", _vr)
brk(ROW, "gas_flip_dpl_change_max", _fm)

# --- Table 2 transcription -------------------------------------------------------------------------
ROW = "N2 density coefficient 1.25 per bar instead of 1.15"
_t2 = table2_checks(dict(P, n2_density_per_bar=1.25))
brk(ROW, "gas_side_limit_n2_bar", 18.0 / 1.25)
brk(ROW, "fig6_max_n2_pressure_mpa", pgrad.rho_g_kg_m3.max() / 1.25 / 10)
brk(ROW, "table2_n2_density_relerr", _t2["rho_relerr_n2"])
brk(ROW, "he_n2_density_coeff_ratio", _t2["he_n2_ratio"])
brk(ROW, "he70_n2_10_equiv_relerr", _t2["equiv_relerr"])
ROW = "He density coefficient 0.18 per bar instead of 0.16"
_t2 = table2_checks(dict(P, he_density_per_bar=0.18))
brk(ROW, "table2_he_density_relerr", _t2["rho_relerr_he"])
brk("ethylene glycol viscosity 2.6 mPa s instead of 2.9", "ga_l_table2_min",
    table2_checks(dict(P, etg40_viscosity=2.6e-3))["ga_min"])

# --- Eqs. 5, 7 and 8 -------------------------------------------------------------------------------
brk("Eq. 7 as printed used as the friction factor of Eq. 5", "eq5_eq8_identity",
    eq5_vs_eq8("eq7")[0])
brk("hydraulic diameter eps/a_s with a_s per particle volume", "eq7_eq8_factor",
    eq5_vs_eq8(a_s_per_bed=False)[1])

# --- the matched pair: the wrong pair of series ----------------------------------------------------
ROW = "matched pair taken as open vs filled circles (v_g 0.05 vs 0.11)"
_, _rm, _rp, _mm = matched_pair(sol7, low="filled_circle")
brk(ROW, "gas_density_ratio_meas", _rm.mean())
brk(ROW, "gas_density_shift_meas_pct", (_rm.mean() - 1) * 100)
brk(ROW, "matched_pair_vl_mismatch_max", _mm.max())

# --- the S3 model ------------------------------------------------------------------------------------
ROW = "conversion read from the last cell centre (pitfall P8)"
_e, _o = grid_study(outlet="cell")
brk(ROW, "xi_upwind_err_n200", _e[2])
brk(ROW, "xi_upwind_err_n800", _e[-1])
brk(ROW, "xi_n200", 1.0 - float(ABS.c[-1, 0]))
brk(ROW, "a_gl_roundtrip_n200_pct",
    (a_gl_from_conversion(1.0 - float(ABS.c[-1, 0]), K_DEA, L_ABS, VG_ABS) / A_GL_DEMO - 1) * 100)
brk(ROW, "a_gl_roundtrip_n800_pct",
    (a_gl_from_conversion(1.0 - float(ABS800.c[-1, 0]), K_DEA, L_ABS, VG_ABS) / A_GL_DEMO - 1) * 100)
brk(ROW, "xi_balance_gap", max(absorber(n).balance_gap(outlet="cell") for n in (50, 200, 800)))
_abs_k = absorber(N_DEMO, K=1.1 * K_DEA)
brk("K of the 2 M DEA system 10 % high in the solve only", "xi_cell_err_n200",
    abs(_abs_k.c[:, 0] - np.exp(-K_DEA * A_GL_DEMO * _abs_k.x_c / VG_ABS)).max())
_e, _o = grid_study(grids=(50, 100, 200, 400, 600))
brk("finest grid 600 cells, read as a doubling", "xi_order_finest", _o[-1])
_e, _o = grid_study(grids=(50, 75, 200, 400, 800))
brk("second grid 75 cells, read as a doubling", "xi_order_coarsest", _o[0])
_abs799 = absorber(GRIDS[-1] - 1)
brk("second solve on 799 cells", "xi_two_solver_gap",
    abs(_abs799.conversion() - ABS800.conversion()))
brk("reference conversion taken from the n = 800 solve", "xi_finest_err_over_noise",
    abs(ABS800.conversion() - ABS800.conversion()) / NOISE_BOUND)

# --- the closure solver ---------------------------------------------------------------------------
brk("brentq stopped at xtol 1e-3", "closure_newton_vs_brentq",
    np.abs(CL7.solve_scalar(xtol=1e-3)["beta_dyn"] - sol7["beta_dyn"]).max())

pd.set_option("display.width", 200)
print(pd.DataFrame(BREAK).to_string(index=False, formatters={
    "clean": lambda v: f"{v:.5g}" if isinstance(v, float) else str(v),
    "broken": lambda v: f"{v:.5g}" if isinstance(v, float) else str(v)}))

# %% [markdown]
# ## What pymrm adds
#
# **To the correlations, honestly: a closure the paper states but never shows.**
# Eqs. (8) and (9) are printed as separate correlations with a sentence saying
# hold-up and pressure drop "can be determined" from them. This page combines them (36 operating points solved
# simultaneously with `NumJac` and `newton`, checked point by point with
# `brentq`) and shows the pair closes to 2.9 % on the hold-up figure and
# 10 % on the pressure-gradient figure with nothing fitted. That the *coupled*
# system, not each correlation fed measured inputs, reproduces both figures is a
# statement the paper never quite makes.
#
# **The S3 model is where the operators earn their place.** The plug-flow CO₂
# balance behind every interfacial-area measurement in the paper is a 1D steady
# convection–sink equation; pymrm discretises it with the same
# `construct_convflux_upwind` + `construct_div` + outward-normal `bc` pattern
# every reactor page uses, reads the outlet on the exit face with
# `compute_boundary_values`, and the paper's own Eq. (3) provides the exact
# solution that measures the discretisation error (first order, as upwind must
# be). Swap the linear sink for the real DEA kinetics with liquid-side balances
# and a gas-side resistance and this skeleton becomes an absorber model. The gas
# side is not optional at pressure: the paper (p. 410) estimates that for CO₂ it
# can no longer be neglected above 18 kg/m³ (nitrogen at about 16 bar) for the
# aqueous DEA solution used here and above 70 kg/m³ for the viscous one, and it has
# no $k_g$ data for trickle flow.
#
# **And a number for the gas effect on the hold-up.** The paper shows "density,
# not pressure" with the transition lines of its Fig. 2; this page does not test
# that. It measures the size of the gas effect on the hold-up: between 52.2 and
# 10.4 kg/m³, at a gas velocity of 0.05 m/s, the measured hold-up changes by 9.2 %, while routing the whole effect
# through the pressure gradient, as Eq. (9) does, predicts 13.1 %, larger by a
# factor of 1.4. On the ratio of the hold-ups that is 3.5 %, inside the 5 %
# reproducibility the paper gives for a dynamic hold-up (p. 407). At constant
# density the closure misses the hold-up ratios of the same figure by +2.4 % ($v_g$ =
# 0.05 against 0.11 m/s) and -2.4 % (0.11 against 0.24). The pair therefore gives no evidence for
# a density effect outside the pressure gradient.

# %% [markdown]
# ## Reuse
#
# **The closure is standalone.** `HoldupPressureClosure` in `model.py` takes an
# `OperatingPoints` record, $(v_g, v_l, \rho_g, \eta_g)$ per point, liquid
# properties and $(\varepsilon, d_p, \varepsilon\beta_r)$ in SI, and its
# `solve()` returns hold-up, pressure gradient, and the dimensionless groups for
# range checking; it raises when Newton does not converge. Use it as the
# hydrodynamic closure of a trickle-bed reactor model inside the ranges below. A
# hydrogenation can be outside them, because hydrogen is light: at 7 MPa, 300 K and
# $v_g$ = 0.1 m/s with ethanol at 5 mm/s over the 3 mm spheres $Re_g$ is 96, and a hot liquid of low viscosity can
# exceed the upper limit of $Ga_l$. Below $Re_g$ = 200 the pair still followed Fig. 6, with a mean
# deviation of 12 %, for ethanol on one packing. A gas velocity of exactly zero raises, because
# Eq. (8) contains $Re_g^{-0.37}$; pass a small one such as 1e-6 m/s instead (the cell
# above the claims shows both). Without gas flow the paper lowers the exponent
# on $Re_l$ from 0.55 to 0.36 as $Re_l$ falls from 15 to 11 (p. 412), which Eq. (9)
# does not contain.
#
# **Ranges, from the paper.** $\beta_t > 0.25$ and $200 < Re_g < 5000$ for the
# pressure gradient, with $Re_g$ on the hydraulic diameter $\varepsilon/a_s$
# (`Re_g_hyd`), one sixth of the group printed in Eq. (8) (`Re_g_eq8`). Below
# $\beta_t = 0.25$ Eq. (8) *underestimates*, approaching the Ergun limits. For the
# hold-up, $2 \le Re_l \le 55$, $3.2{\times}10^3 \le Ga_l \le
# 0.32{\times}10^6$, $\Delta P/\rho_l g L \le 16$ (`Re_l`, `Ga_l`, `dP_grav`).
# The paper names two packings, 3 mm spheres and 3.2 mm cylinders, with
# porosities of 0.39 and 0.43 (pp. 406-407). Another particle size or porosity can pass every one of these
# checks and is still an extrapolation.
# The lowest $Ga_l$ of a Table 2 liquid on these packings is 3.5e4, above the
# printed floor. Trickle-flow regime only: under stronger pulse flow the hold-up is overestimated and the
# pressure drop underestimated (the paper says so). Non-foaming liquids; the
# correlations carry no surface-tension term because none was observed on the
# dynamic hold-up. `solve()` does not check these ranges; the returned groups
# are there so that the caller can. They do not show the flow regime: 40 % ethylene glycol at
# 14 mm/s with almost no gas has $Re_l$ and $Ga_l$ in range and returns $\beta_t$ = 0.999, a bed
# full of liquid, without a warning. For this liquid on the 3 mm spheres
# the paper's Fig. 3 gives the `beta_t` at which pulses start, for gas velocities of about 0.06 to
# 0.31 m/s. Other liquids differ: with ethanol pulses start at lower hold-ups (p. 409).
#
# **Residual hold-up:** $\varepsilon\beta_r = 0.06$ for well-wetted packings (Van
# Swaaij's Eötvös relation); poorly wetted surfaces can halve it: the paper's
# antifoam-contaminated glass gave 0.03. Pass it as `eps_beta_r`. In that system the pressure
# drop also showed hysteresis (p. 409), which one solution per operating point cannot give.
#
# **Convention traps.** $\beta$ values are per unit **void** volume (multiply by
# $\varepsilon$ for per-bed); $a_s$ in Eq. (9) is per unit **bed** volume
# (`a_s_per_bed=True`, the default);
# $u_g$ in Eq. (8) is the **interstitial** velocity of Eq. (6), which itself
# contains $\beta_t$: forgetting that inner dependence breaks the coupling. Read
# the absorber's outlet with `CO2PlugFlow.conversion()`, which takes the exit-face
# value, not the last cell.
#
# **Related pages.** [`G1.8`](../G1.8-trickle-bed-partial-wetting/) (partially wetted catalyst
# pellet; a liquid hold-up is what its wetting efficiency would need),
# [`F1.4`](../F1.4-krishna-ellenberger-holdup/) (the template for testing a
# correlation on its own figure), [`F2.3`](../F2.3-slurry-bubble-column-ft/)
# (multiphase column with hydrodynamic closures), `F3.1` (the fast-reaction
# absorption regime behind Eq. 1).
#
# **Cite the source, not this page:** Wammes, W. J. A. and Westerterp, K. R.,
# *Hydrodynamics in a pressurized cocurrent gas–liquid trickle-bed reactor*,
# Chemical Engineering & Technology **14**(6) 406–413 (1991),
# [doi:10.1002/ceat.270140608](https://doi.org/10.1002/ceat.270140608). The
# atmospheric companion study is Wammes, Mechielsen and Westerterp, Chem. Eng.
# Sci. 46 (1991) 409–417; the force balances are from Wammes, Middelkamp, Huisman,
# de Baas and Westerterp, AIChE J. 37 (1991) 1849–1862,
# [doi:10.1002/aic.690371210](https://doi.org/10.1002/aic.690371210).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

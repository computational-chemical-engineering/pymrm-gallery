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
# title: "Bernardi and Verbrugge (1992): fuel-cell water flux and the thickness of the catalyst layers"
# description: "A polymer-electrolyte fuel cell in which pressure and potential drive the water: solved with its printed catalyst layers, the model needs no external water over a lower and narrower range of current than the paper's explicit formula, which treats the layers as interfaces."
# categories: [sec:J, struct:S3, struct:S10, tier:T1, data:tier6]
# date: 2026-12-22
# ---
#
# # Bernardi and Verbrugge (1992): fuel-cell water flux and the thickness of the catalyst layers
#
# **Catalog ID:** `J3.7` · **Structures:** `S3`, `S10` · **Tier:** T1
#
# In a hydrogen-air fuel cell with a saturated membrane, protons drag water to the cathode and a higher cathode
# pressure pushes it back; between two current densities water leaves on both sides and no liquid water has to be
# supplied. Bernardi and Verbrugge print a model with two catalyst layers, and an explicit formula that treats these
# layers as interfaces, which they call a minor assumption. **In their base case it is not minor: solved with the
# printed layers (10 µm thick, 40 % membrane), the model gives a range without external water of 166 to 417 mA/cm²,
# where the formula, with one sign corrected, gives 193 to 564 mA/cm².** The water velocities drawn in their Fig. 9
# lie much closer to the formula than to the model with its layers. The size of the shift rests on their fitted
# membrane permeability and on their porosity correction for the layers.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.7-bernardi-verbrugge-water-flux"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, interp_cntr_to_stagg, BlockLayout, newton,
# checks.check_jacobian, checks.find_roots and checks.observed_orders.
import contextlib
import io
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

# %% [markdown]
# ## Background
#
# The paper describes a hydrogen-air cell at 80 °C with a Nafion 117 membrane that is fully hydrated. Water moves
# by two forces: the electric field acts on the charged pore liquid (electro-osmosis) and the hydraulic pressure
# drives a Darcy flow. The model of Springer et al. (1991; gallery page `J3.6`) is the opposite choice. In the words of
# Bernardi and Verbrugge, in that model "the pressure-driven flow of water through the cell components is not taken into
# account" (p. 2478 of the 1992 paper), while the membrane may dry out.
#
# Appendix A of the paper derives explicit expressions for the water velocity "by making only two minor
# assumptions" (p. 2489). The first takes the catalyst layers "to be of vanishing thickness". The second takes the
# water vapour flux in the cathode diffuser as constant; of the resulting Eq. A-1 the paper says that it "is
# valid for typical fuel-cell operating conditions", with a variation of "less than 1%" (p. 2489). Elsewhere the
# paper calls these formulas "approximate equations" (p. 2486), and it prints that its expressions are "independent
# of the electrochemical reaction rate characteristics" (p. 2489). What this page adds is the same statement
# for the full model, computed from 0.05 to 1 A/cm². It holds where both gases are used up inside their layers, and that
# they are is the paper's own result: dissolved hydrogen and oxygen are "depleted at the membrane/catalyst-layer interface
# for current densities greater than 10 mA/cm²" (p. 2484). The paper
# prints no comparison of the formula with its full model. The question here: how large is the effect of each
# assumption in the paper's own base case?
#
# Two inputs are fits of the authors: the hydraulic
# permeability of the membrane $k_P$, "adjusted" to a measured water balance (p. 2482), and the cathode kinetic
# parameter $a_+i_0^{ref+}$, adjusted to the measured polarisation curve (p. 2483). The window found below rests
# on the first. It is a property of the model at its base case, not a prediction for a real cell.

# %% [markdown]
# ## The published model
#
# Fig. 2 (p. 2479) and Eqs. 1 to 23 (pp. 2480 and 2481), steady and one-dimensional. $z$ runs from the anode
# diffuser to the cathode diffuser. The paper takes the current $I<0$ in a fuel cell; the page writes $J=|I|$.
# $\epsilon=\epsilon_m^c$ in the catalyst layers and $\epsilon=1$ in the membrane, $v$ is the pore velocity,
# $q=\epsilon v$ and the superficial velocity is $v_s=\epsilon_w^m q$.
#
# | balance | equation | where printed |
# |---|---|---|
# | water flux (Schlögl) | $v=-\dfrac{k_\Phi c_f F}{\mu}\dfrac{d\phi}{dz}-\dfrac{k_P}{\mu}\dfrac{dp}{dz}$ (for $z_f=-1$) | Eq. 1 |
# | ionic current | $-\epsilon\kappa\,\dfrac{d\phi}{dz}=i-Fc_f\,\epsilon v$ | Fig. 2, Eq. 15 |
# | electrons, layers | $\sigma\,\dfrac{d\phi_s}{dz}=i-J$ | Fig. 2 |
# | reaction, layers | $\dfrac{di}{dz}=a i_0\left[e^{\alpha f(\phi_s-\phi)}-e^{-\alpha f(\phi_s-\phi)}\right]$, $\;i_0\propto c^{\gamma}$ | Fig. 2, Eqs. 3, 4 |
# | liquid water | $\rho\,\epsilon_w^m\dfrac{dq}{dz}=-\dfrac{1}{2F}\dfrac{di}{dz}$ (cathode layer), 0 elsewhere | Fig. 2 |
# | dissolved gas | $\dfrac{d}{dz}\left(qc-\epsilon D\dfrac{dc}{dz}\right)=\dfrac{1}{4F}\dfrac{di}{dz}$ (O$_2$), $-\dfrac{1}{2F}\dfrac{di}{dz}$ (H$_2$) | Fig. 2 |
# | water in the diffusers | $v_s^d=-\dfrac{k^d_{P,s}}{\mu}\dfrac{dp}{dz}$ and the water vapour fluxes | Eqs. 2, 5, 7, 10 |
#
# The layers carry $\epsilon_m^c$ in every membrane-phase law: "Only a porosity correction is used in defining
# effective membrane conductivity and diffusivities in the catalyst layers" (p. 2481), and Eq. 16 prints it for
# both permeabilities. **The size of the effect found below rests on this printed choice**: a layer of thickness
# $l_c$ resists water and current like $l_c/\epsilon_m^c$ of membrane.
#
# **The explicit formula (Eq. A-11).** With layers of zero thickness and a constant vapour flux, in $J>0$ and
# $\beta=F^2c_f^2k_\Phi/(\kappa\mu)$, $h=\mu l_d/k^d_{P,s}$:
#
# $$v=\frac{\dfrac{k_\Phi c_fF}{\kappa\mu}J-\dfrac{k_P}{\mu\, l_m}\left[p_+-p_-+\dfrac{h}{\rho}\left(\dfrac{J}{2F}+|N_w^{d+}|-N_w^{d-}\right)\right]}
# {1+\beta+2\epsilon_w^m k_P h/(\mu\, l_m)}$$
#
# The page corrects one sign: as printed, the middle term of Eq. A-11 has $+(N_w^{d+}/\rho+I/2F\rho)$, while Eqs. A-6
# and A-8 give a minus. The misprint is scored below.
#
# **The closed form with layers (the page's own derivation, not in the paper).** Integrating the pressure gradient
# over layers, membrane and layers gives, with $\theta_a$ and $\theta_c$ the means of $i/J$ in the two layers and
# $w=J/(2F\rho\,\epsilon_w^m)$ the water made,
#
# $$\frac{k_P}{\mu}\left[p(L_3)-p(0)\right]=\frac{k_\Phi c_fF}{\mu\kappa}J\left(l_m+\frac{\theta_al_c}{\epsilon_m}+\frac{\theta_cl_c}{\epsilon_m}\right)
# -(1+\beta)\left[q\left(l_m+\frac{2l_c}{\epsilon_m}\right)+w(1-\theta_c)\frac{l_c}{\epsilon_m}\right]$$
#
# This is exact for the model once $\theta_a$ and $\theta_c$ are known. For $\theta_a=\theta_c=1$ it is Eq. A-11 with $l_m$ replaced by $l_m+2l_c/\epsilon_m$.
# Moments of the two gas balances close it without kinetics: if each gas is used up inside its layer,
# $J(1-\theta_a)l_c=2F\epsilon_mD_{H_2}c_{H_2}^{sat}$ and $J(1-\theta_c)l_c=4F\epsilon_mD_{O_2}c_{O_2}^{sat}$ (convection of dissolved gas dropped).
# No rate constant and no reaction order appears.

# %% [markdown]
# ## Parameters and assumptions
#
# All inputs of the base case are printed in Tables I to III (pp. 2481 to 2483); `model.Params` lists each with its unit and
# table. CHOSEN by the page, because the paper does not print them or prints them differently:
#
# - **The cell potential.** The 1992 paper prints no equation for it. The page extends the definition that the authors
#   print for their 1991 half cell (Eqs. 63 and 64, pp. 1158 and 1159: the open-circuit potential less the magnitude of the total
#   overpotential) with the anode and the diffusers: $V=U+\phi_s(L_3)-\phi_s(0)-2Jl_d/\sigma$, which is
#   the open-circuit potential minus the losses in both reactions, both layers, the membrane and the diffusers.
# - $T$ = 353 K for the printed 80 °C.
# - The dissolved-gas balances in the conservative form above. The oxygen row of Fig. 2 has $c/\rho$ where the
#   water row implies $c/(\rho\,\epsilon_w^m)$, a small part of the reaction term.
# - $c^\gamma$ is replaced by $c\,(c^2+d^2)^{(\gamma-1)/2}$ with $c$ over its saturation value and $d=10^{-4}$, because both
#   gases vanish inside their layers and $c^\gamma$ with $\gamma<1$ has no finite slope there. The effect of $d$ is measured under Validation.
# - The reaction order in protons drops out in the base case: the proton concentration equals its reference value.
#
# Thresholds CHOSEN for verdicts are stated where they are used: 10 % for "the layers matter" and 25 mA/cm² for "agrees with
# a printed approximate current".

# %%
P = M.BASE
print(f"{'k_phi c_f F/mu':<34}{P.a:.4e} cm2/(V s)      {'k_P/mu':<22}{P.b:.4e} cm2/(s atm)")
print(f"{'beta':<34}{P.beta:.4f}                    {'kappa (1 + beta)':<22}{P.kappa * (1 + P.beta):.4f} S/cm")
print(f"{'one layer, l_c':<34}{1e4 * P.l_c:.0f} um                     {'l_c/eps_m':<22}{1e4 * M.equivalent(P):.0f} um of membrane")
print(f"{'membrane, l_m':<34}{1e4 * P.l_m:.0f} um                    {'one diffuser, h':<22}{P.h:.4e} atm s/cm")
print(f"{'membrane fraction of a layer':<34}{100 * P.eps_m:.0f} %")

# %% [markdown]
# ## The data
#
# Four small files hold readings of **the paper's own model curves**, not measurements: Fig. 3 (the model line between the
# dots), Fig. 4 (edges of the loss bands), Fig. 8 (pressure at the faces of the layers) and Fig. 9 (nine velocity levels).
# They are DIGITISED, each with its reading error in the sidecar. The measured dots in Fig. 3 are not used: the authors
# adjusted a parameter to them. Fig. 10 (water per proton in the membrane at four pressure differences, p. 2486) is not used in the claims; read by eye, its line for 2 atm crosses zero at
# about 440 mA/cm², where the formula does (439) and the model with its layers does not (341). A fifth file holds check values computed from the paper's equations by a second route
# (collocation, no pymrm and no code of this page).

# %%
FIG = {k: load_data(f"bernardi-1992-{n}.csv", page=PAGE) for k, n in
       (("fig3", "fig3-model"), ("fig4", "fig4-bands"), ("fig8", "fig8-layer-pressures"), ("fig9", "fig9-levels"))}
print(cite_data(load_meta("bernardi-1992-fig9-levels.csv", page=PAGE)))
for k, n in (("fig3", "fig3-model"), ("fig4", "fig4-bands"), ("fig8", "fig8-layer-pressures"), ("fig9", "fig9-levels")):
    print(f"{k}: {len(FIG[k]):2d} rows, reading error {load_meta(f'bernardi-1992-{n}.csv', page=PAGE)['acquisition']['estimated_error']}")

# %% [markdown]
# ## PyMRM implementation
#
# `model.FuelCell` solves layers and membrane on one grid; the two diffusers enter through boundary conditions.
#
# - **One domain, unknowns on parts of it.** `BlockLayout(axis=None)` names six blocks: a potential and the pressure on all
#   cells, the solid potential on each layer, hydrogen on anode layer and membrane, oxygen on membrane and cathode layer.
# - **A better potential.** Eqs. 1 and 15 couple both gradients in both fluxes. With $\psi=\phi+(Fc_fb/\kappa_t)\,p$, where $b=k_P/\mu$ and
#   $\kappa_t=\kappa(1+\beta)$, the current depends on $\psi$ alone, $i=-\epsilon\kappa_t\,d\psi/dz$. "No ionic current into the diffuser" is then a
#   plain zero gradient.
# - **Robin conditions for the pressure** (`construct_grad`, outward normal $n$). Darcy's law in a diffuser gives, at both outer faces,
#   $p+h\,\epsilon_w^m\epsilon b(\kappa/\kappa_t)\,dp/dn=p_{chamber}+h N_w/\rho$, with the vapour flux that condenses there.
# - **Harmonic face means** where $\epsilon$ jumps at the membrane, weighted by the half cells.
# - **Linear face values** (`interp_cntr_to_stagg`) for the convected dissolved gas.
# - **Newton with the exact Jacobian and `damping="monotone"`**, started from the closed forms. No continuation and no restart is used.
# - **Grid.** 60 + 30 + 80 cells for all results, stretched exponentially toward the diffusers, where the gases react.
#
# Every row of the check table must agree within its tolerance before the first result.

# %%
_t = time.time()
CV = M.check_rows()
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
REF = _tab.set_index("name").value
V_REF = {J: float(REF[f"full_J{1e3 * J:.0f}_V"]) for J in M.J_ORDER}
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol; largest |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f}")
T_CHECK = time.time() - _t

# %% [markdown]
# The rows named `full_` come from collocation on the two layers with the membrane and the diffusers eliminated exactly: another
# discretisation of the same equations. The rows named `a11_`, `layers_` and the constants are the same closed forms coded
# twice, so they guard the transcription only. What tests the reading of the paper is the comparison with its printed numbers
# and figures.

# %%
# All results: one dictionary of claim values, from the studies in model.py.
B = {}
B.update(M.printed_numbers())
B.update(M.fig9_score(M.eq_a11, FIG["fig9"]))
B.update(M.readings(FIG["fig9"]))
GAP = M.route_gap()
GRID = M.grid_study(V_REF)
EDGE = M.full_edges()
A11 = M.closed_edges()
B.update(M.edge_shifts())
B.update({f"edge_a11_{k}": 1e3 * v for k, v in A11.items()})
CORNER = M.corners()
CROSS = M.crossings_against_corners(FIG["fig9"])
PRESS = M.pressure_rounding(FIG["fig9"])
FIG8 = M.layer_pressures(FIG["fig8"])
FIG4 = M.anode_band(FIG["fig4"])
THICK = M.thick_membrane(EDGE)
KIN = M.kinetics_independence()
POL = M.polarisation(FIG["fig3"])
PERM = M.permeability_effect()
WIN_A, WIN_F = M.printed_window(A11, "a11"), M.printed_window(EDGE, "full")
for d in (GAP, GRID, CORNER, CROSS, FIG8, FIG4, THICK, M.anode_need(), KIN, M.tafel_shift(), M.vapour_variation(), POL, PERM,
          WIN_A, WIN_F, M.half_cell_1991(), M.thickness_for(), M.thickness_for_full(), M.balances(), M.regularisation(),
          M.jacobian_check(), M.a11_identity(), M.table_values(), M.bruggeman_window(), M.fig9_layer_fit(FIG["fig9"])):
    B.update({k: v for k, v in d.items() if np.isscalar(v)})
B.update(M.nafion_95_potential())
B.update(M.hand_formula())
assert B["c3_gap"] < 2e-4 and 1.95 <= B["c4_order_min"] <= B["c4_order_max"] <= 2.10 and B["c5_gap"] < 2e-6, "stop rule"
T_RESULTS = time.time() - _t - T_CHECK
_it = [n for _, _, n in M.SOLVES]
print(f"every solve of the full model converged from its one start (here {len(_it)} solves, {min(_it)} to {max(_it)} Newton iterations)")

# %% [markdown]
# ## Results
#
# ### The message

# %%
display(Markdown(f"""
**In the paper's base case the layers do not vanish: solved with them, the model moves the upper end of the current range that needs no
external water from {B['edge_a11_hi']:.0f} to {B['edge_full_hi']:.0f} mA/cm² and the lower end from {B['edge_a11_lo']:.0f} to {B['edge_full_lo']:.0f} mA/cm².**
The paper prints "approximately 150 and 550". Each {1e4 * P.l_c:.0f} µm layer holds {100 * P.eps_m:.0f} % membrane, so for water and current it counts
as $l_c/\\epsilon_m$ = {1e4 * M.equivalent(P):.0f} µm of membrane, against {1e4 * P.l_m:.0f} µm for the membrane itself. With $l_m+2l_c/\\epsilon_m$ in place
of $l_m$ the formula gives the three currents at which the water reverses in the full model to {100 * B['c11_worst']:.2f} %.

The other assumption of Appendix A is minor: the cathode vapour flux varies by at most {100 * B['c15_variation']:.2f} %, at the limiting current, within the
printed "less than 1%", and taking it constant moves the three reversal currents by at most a fraction {B['c15_edge']:.1e}.

The levels drawn in the paper's Fig. 9 (DIGITISED) follow the formula (rms {B['c2_rms']:.3f}, largest gap {B['c2_max']:.3f}, {B['c2_within']} of 9 within the
reading error of {M.READING_FIG9}, in 1e-5 cm/s), not the full equations ({B['read_full']:.3f}).

The full model shares a property the paper prints for its formula, "independent of the electrochemical reaction rate characteristics" (p. 2489): its
water flux changes by at most a fraction {B['c13_change']:.1e} under tenfold and hundredfold changes of the rate constants and a change of the
oxygen order, while both gases are used up inside their layers (checked from 0.05 to 1 A/cm²).

These currents rest on the authors' fitted $k_P$ and on the printed porosity correction. If the transport coefficients of the layers fell as
$\\epsilon_m^{{1.5}}$ (Bruggeman) instead of $\\epsilon_m$, the range would be {B['bruggeman_lo']:.0f} to {B['bruggeman_hi']:.0f} mA/cm²
(closed form with layers).
"""))

# %% [markdown]
# ### R1. The base case rebuilt

# %%
_J = np.linspace(0.03, 1.0, 40)
S = [M.full(float(J)) for J in _J]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
ax[0].plot(_J, [s["V"] for s in S], color="C0", label="page, full model")
ax[0].plot(FIG["fig3"].J_A_cm2, FIG["fig3"].V, "o", ms=4, mfc="none", color="k", label="Fig. 3, model line (DIGITISED)")
ax[0].set(xlabel="current density, A/cm²", ylabel="cell potential, V")
ax[0].legend(fontsize=8)
_low = np.full(len(_J), P.U)
for key, lab, col in (("eta_c", "cathode reaction", "C0"), ("V_m", "membrane", "C1"), ("V_el", "diffusers", "C2"),
                      ("V_c", "cathode layer drop", "C4"), ("anode", "anode reaction + layer drop", "C3")):
    y = np.array([-s["eta_c"] if key == "eta_c" else s["eta_a"] + s["V_a"] if key == "anode" else s[key] for s in S])
    ax[1].fill_between(_J, _low - y, _low, color=col, alpha=0.45, lw=0, label=lab)
    _low = _low - y
for c in ("V_below_cathode", "V_below_membrane", "V_below_electrodes", "V_cell"):
    ax[1].plot(FIG["fig4"].J_A_cm2, FIG["fig4"][c], "ko", ms=4, mfc="none", label="band edges of Fig. 4 (DIGITISED)" if c == "V_cell" else None)
ax[1].set(xlabel="current density, A/cm²", ylabel="potential, V", ylim=(0.5, 1.2))
ax[1].legend(fontsize=7, loc="upper right")
fig.suptitle("Cell potential and its losses, base case")
fig.tight_layout()
plt.show()

# %%
_rows = []
for r in FIG["fig4"].itertuples():
    s = M.full(r.J_A_cm2)
    _rows.append(f"| {r.J_A_cm2:.1f} | {1e3 * (P.U - r.V_below_cathode):.0f} | {-1e3 * s['eta_c']:.0f} | {1e3 * (r.V_below_cathode - r.V_below_membrane):.0f} | "
                 f"{1e3 * s['V_m']:.0f} | {1e3 * (r.V_below_membrane - r.V_below_electrodes):.0f} | {1e3 * s['V_el']:.0f} | "
                 f"{1e3 * (r.V_below_electrodes - r.V_cell):.1f} | {1e3 * s['eta_a']:.1f} | {1e3 * s['V_a']:.1f} |")
display(Markdown(f"""
The page's potential differs from the model line of Fig. 3 by {1e3 * B['c16_rms']:.1f} mV rms over {len(FIG['fig3'])} points
and is lower at {B['c16_negative']} of them. Leaving out the ohmic drop of both layers would reduce the difference to
{1e3 * B['fig3_rms_no_layer_drop']:.1f} mV. The losses in mV, Fig. 4 (DIGITISED) against the page:

| $J$, A/cm² | cathode, figure | page $-\\eta_c$ | membrane, figure | page | electrodes, figure | page | anode, figure | page $\\eta_a$ | page, drop of the anode layer |
|---|---|---|---|---|---|---|---|---|---|
""" + "\n".join(_rows) + """

The cathode band of the figure is smaller than the page's cathode overpotential at the outer face. The page does not know why:
the 1992 paper prints no equation for the potential or for its parts, and the page's sum extends Eqs. 63 and 64 of the 1991 paper.
"""))

# %% [markdown]
# ### R2. Eq. A-11 against the printed numbers and Fig. 9

# %%
display(Markdown(f"""
| quantity | printed (p.) | Eq. A-11, sign corrected | full model |
|---|---|---|---|
| $[1+F^2c_f^2k_\\Phi/(\\kappa\\mu)]^{{-1}}$ | 0.86 (2489) | {B['c1_factor']:.4f} | same |
| water per proton at zero pressure difference | 0.4 (2486) | {B['c1_ratio']:.4f} | {B['t_ratio_full']:.4f} at 600 mA/cm² |
| vapour absorbed at the anode, per proton | 0.09 (2486) | {B['c1_vapour']:.4f} | same |
| vapour absorbed at the cathode, per proton | <0.004 (2486, footnote f) | {B['t_vapour_c']:.4f} | same equation (Eq. 5; the printed number may be the net term of Eq. 25, see below) |
| water per proton, both diffusers very permeable (the paper names the cathode's; with that one alone the formula gives {B['t_drag_cathode']:.2f}) | 1.8 (2487) | {B['t_drag']:.3f} | not run |
| back pressure at 600 mA/cm², atm, at the diffuser face (membrane face) | 1.5 (2486) | {B['t_back_a11']:.2f} | {B['t_back_full']:.2f} ({B['t_back_full_membrane']:.2f}) |
| product water that leaves at the cathode, 400 mA/cm² | about 75 % (2486) | {B['t_share_a11']:.1f} % | {B['t_share_full']:.1f} % |
| current at which the ratio is -1.3, mA/cm² | approximately 100 (2486) | {B['t_J13_a11']:.0f} | {B['t_J13_full']:.0f} |
| range without external water, mA/cm² | approximately 150 and 550 (2486) | {B['edge_a11_lo']:.0f} to {B['edge_a11_hi']:.0f} | {B['edge_full_lo']:.0f} to {B['edge_full_hi']:.0f} |

The first three rows round to the printed values ({B['c1_count']} of 3). The full model exceeds the printed 0.4 of the second row.
Footnote f and Eq. 5 disagree, and the cause is not established. The footnote is attached to a citation of Eq. 25, whose last two terms sum to
{B['t_eq25_net']:.4f} water molecules per four electrons.
The paper speaks of the back pressure "at the membrane/cathode interface" (p. 2487): in the full model that is the membrane face, where the pressure is
{B['t_back_full_membrane']:.2f} atm above the chamber; at the outer face of the cathode layer, the diffuser face, it is {B['t_back_full']:.2f}.

**Fig. 9 (DIGITISED), nine levels.** Root mean square difference in $10^{{-5}}$ cm/s, where the reading error is 0.03:

| reading | rms |
|---|---|
| Eq. A-11 with the corrected sign (layers as interfaces) | {B['c2_rms']:.3f} (largest {B['c2_max']:.3f}; {B['c2_within']} of 9 within {M.READING_FIG9}) |
| layers as $l_c/\\epsilon_m$ of membrane, all reaction at the membrane side | {B['read_inner']:.3f} |
| layers without the porosity ($l_c$ instead of $l_c/\\epsilon_m$) | {B['read_no_eps']:.3f} |
| the full printed equations | {B['read_full']:.3f} |
| Eq. A-11 as printed | {B['read_printed']:.3f} |

Of these five readings the corrected Eq. A-11 is the closest: it follows the levels but does not reach all of them within the reading error. The layers that fit the nine levels best, with
all the current at the outer face, are {B['c2_best_layer']:.2f} µm of membrane each, that is none, against {1e4 * M.equivalent(P):.0f} µm for the printed layers (rms {B['c2_layer_rms']:.2f}). The reading with all reaction at the membrane side (second row) also contradicts Fig. 7 (p. 2485), where oxygen is used up
at the diffuser side. The page takes the full printed equations as "the model", because $\\epsilon_m^c$ is printed in Fig. 2 and Eq. 16 and
$l_c$ in Table I.

**The printed range.** Within 25 mA/cm² (CHOSEN) of the printed ends 150 and 550 lie {B['c18_a11']} of 2 ends for Eq. A-11 (off by
{WIN_A['off'][0]:.0f} and {WIN_A['off'][1]:.0f}) and {B['c18_full']} of 2 for the full model (off by {WIN_F['off'][0]:.0f} and {WIN_F['off'][1]:.0f}).
The lower printed end is nearer the full model, the upper one nearer the formula. Both counts stay at 1 for any threshold between
{max(min(WIN_A['off']), min(WIN_F['off'])):.0f} and {min(max(WIN_A['off']), max(WIN_F['off'])):.0f} mA/cm².
"""))

# %% [markdown]
# ### R3. The full model against Eq. A-11

# %%
fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), sharex=True)
for a, (reg, key, name) in zip(ax, (("anode", "va", "anode diffuser"), ("membrane", "vm", "membrane"), ("cathode", "vc", "cathode diffuser"))):
    a.plot(_J, [1e5 * s[key] for s in S], color="C0", label="full model (pymrm)")
    a.plot(_J, 1e5 * M.closed_form(_J)[key], color="C1", ls="--", label="Eq. A-11")
    f9 = FIG["fig9"][FIG["fig9"].region == reg]
    a.plot(f9.J_A_cm2, f9.vs_1e5_cm_s, "o", ms=5, mfc="none", color="k", label="Fig. 9 (DIGITISED)")
    a.axhline(0, color="k", lw=0.7)
    a.set(title=name, xlabel="current density, A/cm²")
ax[0].set_ylabel("superficial water velocity, 1e-5 cm/s")
ax[0].legend(fontsize=8)
fig.suptitle("Water velocity, positive toward the cathode")
fig.tight_layout()
plt.show()

# %%
_name = {"lo": "cathode side starts to give water ($v_s^{d+}=0$)", "mem": "membrane velocity zero", "hi": "anode side stops giving water ($v_s^{d-}=0$)"}
_tabJ = "\n".join(f"| {J:.3g} | " + " | ".join(f"{1e5 * M.closed_form(J)[k]:.3f} | {1e5 * M.full(J)[k]:.3f}" for k in ("va", "vm", "vc")) + " |" for J in M.J_PLAN)
_tabE = "\n".join(f"| {_name[k]} | {B[f'edge_a11_{k}']:.1f} | {B[f'edge_full_{k}']:.1f} | {100 * B[f'c6_shift_{k}']:.1f} % | "
                  f"{1e3 * CORNER['a11'][k].min():.0f} to {1e3 * CORNER['a11'][k].max():.0f} | {1e3 * CORNER['layers'][k].min():.0f} to {1e3 * CORNER['layers'][k].max():.0f} | "
                  f"{100 * B[f'c7_largest_{k}']:.1f} % | {B[f'fig9_zero_{k}']:.0f} |" for k in A11)
display(Markdown(f"""
Superficial velocities in $10^{{-5}}$ cm/s:

| $J$, A/cm² | anode, A-11 | anode, full | membrane, A-11 | membrane, full | cathode, A-11 | cathode, full |
|---|---|---|---|---|---|---|
{_tabJ}

The three currents (mA/cm²) at which a velocity changes sign. The corner columns take all {B['c7_corners']} combinations of half a unit
in the last printed digit of {len(M.HALF_UNITS)} inputs ({", ".join(f"`{k}`" for k in M.HALF_UNITS)}; `l_a` and `l_c` are the two layers), with the closed form with layers
standing in for the full model. The two chamber pressures, printed as 5 and 3 atm, are held exact:

| edge | A-11 | full | shift | A-11, corners | with layers, corners | smallest shift at one corner | Fig. 9 (DIGITISED) |
|---|---|---|---|---|---|---|---|
{_tabE}

- **The layers move each edge by more than 10 % (CHOSEN threshold).** At equal rounding of the inputs the smallest shift is
  {100 * abs(B['c7_largest_lo']):.1f} %, so half-unit rounding of these 14 inputs does not remove the effect; for the lower edge that verdict would change at a threshold above this value.
- **Pressures.** With half an atmosphere on both chamber pressures added to the corner inputs ({PRESS['p_corners']} corners) the smallest shifts are
  {100 * PRESS['p_largest_lo']:.1f} %, {100 * PRESS['p_largest_mem']:.1f} % and {100 * PRESS['p_largest_hi']:.1f} % (lower end, membrane zero, upper end), so the verdict stays. The
  count of the next item falls to 2 of 3 at a pressure difference of {PRESS['c8_flip_dp']:.3f} atm instead of {P.p_plus - P.p_minus:.0f}.
- **The zero crossings of Fig. 9** (straight lines between the drawn levels, CHOSEN; both forms are linear in $J$) lie above the whole corner range of the model with layers at {B['c8_above']} of 3 edges, and inside
  that of Eq. A-11 at {B['c8_inside']} of 3.
- **The need for water at the anode is underestimated by the formula.** At 600 mA/cm² the full model draws
  {B['c12_need']:.3f} more water molecules through the anode diffuser per molecule of water made.
"""))

# %% [markdown]
# ### R4. Why: the layers are membrane in series

# %%
_l = np.linspace(0, 0.003, 61)
_e = M.closed_edges(P, _l)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for a, J in zip(ax[:1], (0.6,)):
    s, c = M.full(J), M.closed_form(J)
    d, l = 1e4 * P.l_d, 1e4 * np.array([P.l_a, P.l_a + P.l_m, P.l_a + P.l_m + P.l_c])
    a.plot(np.r_[-d, 0, 1e4 * M.cell().x_c, l[2], l[2] + d], np.r_[P.p_minus, s["p0"], s["p"], s["p3"], P.p_plus], color="C0", label="full model")
    a.plot([-d, 0, l[0], l[1], l[2], l[2] + d], [P.p_minus, c["p0"], c["p0"], c["p3"], c["p3"], P.p_plus], color="C1", ls="--", label="Eq. A-11, layers as interfaces")
    f8 = FIG["fig8"][FIG["fig8"].J_A_cm2 == J].set_index("layer")
    a.plot([0, l[0], l[1], l[2]], [f8.p_atm_left["anode"], f8.p_atm_right["anode"], f8.p_atm_left["cathode"], f8.p_atm_right["cathode"]], "o", ms=5, mfc="none", color="k", label="Fig. 8 (DIGITISED)")
    for x0, x1 in ((0, l[0]), (l[1], l[2])):
        a.axvspan(x0, x1, color="0.85", lw=0)
    a.set(xlabel="distance from the anode layer, µm", ylabel="hydraulic pressure, atm", title="600 mA/cm² (layers shaded)")
    a.legend(fontsize=8)
for k, lab in (("lo", "lower end"), ("mem", "membrane zero"), ("hi", "upper end")):
    ax[1].plot(1e4 * _l, 100 * (_e[k] / A11[k] - 1), label=lab)
    ax[1].plot(1e4 * M.equivalent(), 100 * B[f"c6_shift_{k}"], "ks", ms=4, mfc="none", label="full model" if k == "hi" else None)
ax[1].axhline(-10, color="k", lw=0.8, ls=":")
ax[1].set(xlabel="each layer as µm of membrane, $l_c/\\epsilon_m$", ylabel="shift of the edge against A-11, %", title="cost of the zero-thickness assumption (closed form with layers)")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
K_PRINTED = 8.1e6                                   # atm cm3/mol, oxygen at 95 C, Table II; Eq. 30 contradicts it
N95_PRINTED = M.nafion_95_potential(K_PRINTED)
EDGE_MV = 2.0                                       # mV, reading error of a band edge of Fig. 4 (sidecar)
_small = lambda x: f"{x:.1e}" if x > 1e-6 else f"below 1e-6 (here {x:.0e})"  # noqa: E731
_r8 = "\n".join(f"| {1e3 * J:.0f} | {lay} | {f:.3f} | {m:.3f} |" for J, lay, f, m in FIG8["rows"])
display(Markdown(f"""
Inside a layer the ionic current still pumps water and the pressure still pushes it back, through {100 * P.eps_m:.0f} % of the cross-section. The formula
gives that path no length. In the closed form with layers, both layers count as $l_c/\\epsilon_m$ of membrane, and with
$l_m+2l_c/\\epsilon_m$ = {1e4 * (P.l_m + 2 * M.equivalent(P)):.0f} µm in place of {1e4 * P.l_m:.0f} µm Eq. A-11 gives the edges of the full model with deviations of
{100 * THICK['c11_dev_lo']:.2f}, {100 * THICK['c11_dev_mem']:.2f} and {100 * THICK['c11_dev_hi']:.2f} %.

**When is the assumption minor?** In the full model an edge moves by 10 % when each layer is worth {B['r4_full_lo']:.1f} µm of membrane (lower end),
{B['r4_full_mem']:.1f} µm (membrane zero) or {B['r4_full_hi']:.1f} µm (upper end); the closed form with layers and $\\theta_a=\\theta_c=1$ gives
{B['r4_thickness_lo']:.1f}, {B['r4_thickness_mem']:.1f} and {B['r4_thickness_hi']:.1f} µm (the curves of the right panel). The base case has {1e4 * M.equivalent(P):.0f} µm.

### R5. What the paper's figures contain

Pressure rise across each catalyst layer, atm:

| $J$, mA/cm² | layer | Fig. 8 (DIGITISED) | full model |
|---|---|---|---|
{_r8}

Fig. 8 draws the pressure flat in both layers; the full model exceeds the figure by more than 0.05 atm in {B['c9_count']} of {len(FIG8['rows'])} cases (smallest
excess {B['c9_least']:.3f} atm, reading error 0.01 atm).

**Fig. 4 (DIGITISED).** The paper labels the lowest band "Anode activation". That band exceeds the page's anode overpotential at the outer face by
{1e3 * B['c10_excess']:.1f} mV or more at the three currents read, and adding the potential drop of the anode layer leaves at most
{1e3 * B['c10_gap']:.1f} mV: the band fits the overpotential plus the drop. The margins against the rules of the verdict (CHOSEN) are
{1e3 * (M.C10_GAP_MAX - B['c10_gap']):.1f} and {1e3 * (B['c10_excess'] - M.C10_EXCESS_MIN):.1f} mV, while a band is the difference of two edges, each read to
{EDGE_MV:.0f} mV, so its reading error is {2 ** 0.5 * EDGE_MV:.1f} to {2 * EDGE_MV:.0f} mV. A second reading fits as well: the cathode band is
{1e3 * B['fig4_cathode_deficit']:.1f} mV or more smaller than the page's cathode overpotential, the two activation bands together equal the page's two
overpotentials within {1e3 * B['fig4_pair_gap']:.1f} mV, and the total loss of the figure equals the page's sum without either layer drop within
{1e3 * B['fig4_total_gap']:.1f} mV. The points do not decide between the readings. The page reports what the figures show; the paper does not say how they were computed.

### R6. What the water flux does not depend on

| kinetics changed | largest relative change of $v_s$ in the membrane, 0.05 to 1 A/cm² |
|---|---|
""" + "\n".join(f"| {n} | {_small(max(abs(c) for _, m, c in KIN['rows'] if m == n))} |" for n, _ in M.KINETICS) + f"""

The paper says of its explicit expressions that they are "independent of the electrochemical reaction rate characteristics" (p. 2489); the page finds the same for
the full model with its layers. At the {len(M.J_PLAN)} currents solved between 0.05 and 1 A/cm², a change of the rate constants by factors of 10 and 100 or of the oxygen order leaves the water flux
unchanged to {B['c13_change']:.1e}. The reason is the moment identity above, and its hypothesis is that both gases are used up inside their layers: at these currents the
larger of the two gas concentrations at the membrane is below 1e-3 of saturation (here {B['c13_left']:.0e}). At 2 mA/cm² the hypothesis fails and so does the independence (see the break table).
At that current Fig. 7 (p. 2485) draws hydrogen at about 0.27 of saturation at the membrane (own reading, ±0.01), where the page's full model gives {M.full(0.002)['H'][M.cell().na - 1]:.3f}; the cause is not established.
The kinetics do move the voltage: a hundredfold cathode rate constant gives {1e3 * B['c14_dV']:.2f} mV, which is $(RT/2F)\\ln 100$. That is an identity of the
Tafel limit, not a test.

The paper makes a statement about the voltage: the cell potential characteristics are "relatively unaffected by reasonable changes" in the permeabilities, "assuming dehydration conditions can be avoided" (p. 2487). Doubling and halving
$k_P$, $k_\\Phi$ and $k^d_{{P,s}}$ one at a time moves $V$ at 1 A/cm² by at most {1e3 * B['c17_dV']:.1f} mV, while $v_s$ in the membrane at 0.6 A/cm² runs from
{B['c17_vm_min']:.2f} to {B['c17_vm_max']:.2f} $\\times10^{{-5}}$ cm/s and changes sign.

### R7. The 95 °C cell and the oxygen Henry constant

Table II (p. 2482) prints {K_PRINTED:.1e} atm cm³/mol for oxygen in Nafion 117 at 95 °C. The paper's own Eq. 30 on the same page, $\\ln K=-666/T+14.1$, gives
{B['n95_K_O']:.3g} at 368 K. At 80 °C the two agree: {M.henry_oxygen(P.T):.2g} from Eq. 30 against the printed {P.K_O:.1e}. The table contradicts Eq. 30 at 95 °C, and the page uses Eq. 30.
For the Nafion 117 cell on pure oxygen with {M.nafion_95().p_minus:.0f} atm at the anode (the conditions of Fig. 12) the full model gives {B['n95_V']:.3f} V at 0.4 A/cm² with Eq. 30 and
{N95_PRINTED['n95_V']:.3f} V with the printed constant. The paper's own model line for this cell (Fig. 12a, 7 mil) reads 0.78 V there (own reading, ±0.01): it fits Eq. 30, not the printed constant.

### Why this page does not rest on the 1991 half cell

The authors' 1991 paper (AIChE J. 37, 1151) models a half cell (membrane and cathode, no anode) and prints a range of "approximately" 125 to 175 mA/cm² (p. 1162) for water leaving on both sides;
the page reads the upper end of that range as the current at which the membrane flux vanishes. From its Tables 2 to 4 the two ends are, in mA/cm² (lower end: the cathode side starts to give water; upper end: the
membrane flux vanishes), for the fitted and the estimated conductivity:

| conductivity, S/cm | lower end | against 125 | upper end | against 175 |
|---|---|---|---|---|
| 0.07 (fitted) | {B['c19_lo_07']:.1f} | {B['c19_lo_07'] - 125:+.1f} | {B['c19_up_07']:.1f} | {B['c19_up_07'] - 175:+.1f} |
| 0.17 (estimated) | {B['c19_lo_17']:.1f} | {B['c19_lo_17'] - 125:+.1f} | {B['c19_up_17']:.1f} | {B['c19_up_17'] - 175:+.1f} |

The ends include the diffuser of the 1991 cell (with the diffuser); leaving it out, 2 atm across the membrane alone, moves the upper end by at most {100 * B['c19_diffuser_shift']:.2f} %.

With the 25 mA/cm² that this page allows a printed approximate current (CHOSEN, as in C18), {B['c19_both_25']} of the 2 conductivities has both ends within the allowance; for the
estimated one the lower end is {B['c19_lo_17'] - 125:.1f} mA/cm² from 125, {25 - (B['c19_lo_17'] - 125):.1f} under the allowance. The paper does not say which conductivity its range belongs to, and the
page draws no conclusion from this comparison. The page rests on the 1992 cell because its catalyst layers are {1e4 * P.l_c:.0f} µm thick and the layer of the 1991 half cell is 0.1 µm: the
question of this page, what a layer worth {1e4 * M.equivalent(P):.0f} µm of membrane does, does not arise there.
"""))

# %% [markdown]
# ## Validation
#
# The independent routes are the collocation rows of the check table and the closed form with gas moments, which contains no
# kinetics and no grid. The balances are identities of the finite-volume scheme: they hold by construction and test the bookkeeping only.

# %%
_g = "\n".join(f"| {J:.3g} | {v1:.7f} | {v2:.7f} | {v4:.7f} | {o:.3f} | {oe:.3f} | (here {d:.1e}) |" for J, v1, v2, v4, o, oe, d in GRID["table"])
display(Markdown(f"""
**Order of the cell potential.** Grid levels 1, 2 and 4 (85, 170 and 340 cells). The window [1.95, 2.10] was fixed for the self-convergence order from the three levels;
the order against the collocation value is printed beside it. The last column compares the Richardson limit with that independent value.

| $J$, A/cm² | $V$, level 1 | level 2 | level 4 | order, three levels | order, against collocation | limit minus collocation, V |
|---|---|---|---|---|---|---|
{_g}

- Orders between {B['c4_order_min']:.3f} and {B['c4_order_max']:.3f}; the limits agree with collocation within 2e-6 V (here {B['c5_gap']:.1e} V). A second solve from a
  shifted start moves $V$ by less than 1e-3 of the finest grid difference (here {B['c4_noise_share']:.1e}), so the orders are not round-off.
- **Two routes for the water flux.** Finite volumes against the closed form with layers and gas moments: largest relative difference {B['c3_gap']:.1e} over
  {len(M.J_PLAN)} currents, at the lowest one. The moments drop the convection of dissolved gas; the finite volumes do not.
- **Eq. A-11 term by term** in the paper's signs equals the page's compact form (identity, below 1e-12; here {B['a11_identity']:.0e}).
- **Balances** of water, charge, hydrogen and oxygen over the cell at 0.4 A/cm² close below 1e-7 (identity; here {B['balance_gap']:.0e}). Tightening the Newton tolerance from
  1e-7 to 1e-10 lowers the gap only from {B['balance_gap']:.0e} to {B['balance_gap_tight']:.0e}: it does not follow the solver tolerance. The bound of 1e-7 was set after a first run.
- **Jacobian** against central differences (`check_jacobian`) at 0.4 A/cm², at the start of the Newton iteration: below 1e-4 (here {B['jacobian_error']:.0e}).
- **Regularisation:** $d=10^{{-5}}$ instead of $10^{{-4}}$ moves $V$ by less than 1e-6 V (here {B['regularisation_dV']:.0e} V).
"""))

# %%
# Claims (docs/claims-design.md): every number the page states, with its check.
CH = "chosen"
V = lambda rtol=1e-5: dict(rtol=rtol)  # noqa: E731
N = lambda **k: dict(basis=CH, **k)  # noqa: E731
X = lambda key, m: dict(margin=float(B[key]), min_margin=m)  # noqa: E731
SPEC = [
    ("c1_factor", "value", V()), ("c1_ratio", "value", V()), ("c1_vapour", "value", V()),
    ("c1_count", "exact", dict(X("c1_margin", 0.05), note="of 3 printed numbers; margin in half units")),
    ("c2_rms", "bound", N(max=0.10, note="Eq. A-11 on nine levels of Fig. 9, DIGITISED, 1e-5 cm/s; about three reading errors")),
    ("c2_max", "value", V(1e-4)),
    ("c2_within", "exact", dict(X("c2_within_margin", 0.01), note="of 9 levels of Fig. 9, DIGITISED, within the reading error 0.03 (1e-5 cm/s)")),
    ("c2_best_layer", "bound", N(min=-1.0, max=1.0, note="um of membrane per layer, best fit to Fig. 9, DIGITISED; the printed layers are worth 25 um")),
    ("c3_gap", "bound", N(max=2e-4, note="v_m, finite volumes against the closed form with gas moments; the moments drop gas convection")),
    ("c4_order_min", "bound", dict(min=1.95, max=2.10, basis="theory", note="order of V from three levels, second order")),
    ("c4_order_max", "bound", dict(min=1.95, max=2.10, basis="theory", note="order of V from three levels, second order")),
    ("c4_noise_share", "bound", dict(max=1e-3, basis="tolerance", note="change of V by a second solve over the finest grid difference")),
    ("c5_gap", "bound", N(max=2e-6, note="V, Richardson limit against collocation, volt")),
    *[(f"c6_shift_{k}", "bound", N(max=-0.10, note="edge of the full model against Eq. A-11")) for k in A11],
    *[(f"edge_full_{k}", "value", V()) for k in A11], *[(f"edge_a11_{k}", "value", V()) for k in A11],
    *[(f"c7_largest_{k}", "bound", N(max=-0.10, note="smallest shift at one corner of the printed half units")) for k in A11],
    ("c7_corners", "exact", dict(note="2 to the number of inputs")),
    ("c8_above", "exact", dict(X("c8_above_margin", 0.01), note="of 3 crossings of Fig. 9, DIGITISED")),
    ("c8_inside", "exact", dict(X("c8_inside_margin", 0.01), note="of 3 crossings of Fig. 9, DIGITISED")),
    *[(f"fig9_zero_{k}", "value", V(1e-4)) for k in A11],
    ("c9_count", "exact", dict(X("c9_margin", 0.1), note="of 4 layer pressure rises, full minus Fig. 8 above 0.05 atm, DIGITISED")),
    ("c9_least", "bound", N(min=0.05, note="atm; five reading errors")),
    ("c10_gap", "bound", N(max=M.C10_GAP_MAX, note="anode band of Fig. 4 minus eta_a and layer drop, V, DIGITISED; the reading error of a band at worst")),
    ("c10_excess", "bound", N(min=M.C10_EXCESS_MIN, note="anode band of Fig. 4 minus eta_a, V, DIGITISED; a reading that does not decide")),
    ("fig4_cathode_deficit", "value", V(1e-4)), ("fig4_pair_gap", "value", V(1e-4)), ("fig4_total_gap", "value", V(1e-4)),
    ("c11_worst", "bound", N(max=0.01, note="edges of A-11 with the thicker membrane against the full model")),
    ("c12_need", "bound", N(min=0.10, note="anode water, full minus A-11, per water made, 0.6 A/cm2")),
    ("c13_change", "bound", N(max=1e-4, note="relative change of v_m, five kinetic changes, 0.05 to 1 A/cm2")),
    ("c13_left", "bound", N(max=1e-3, note="hypothesis of c13: larger gas concentration at the membrane over saturation")),
    ("c14_gap", "bound", dict(max=1e-6, basis="identity", note="Tafel limit, V")), ("c14_dV", "value", V()),
    ("c15_variation", "bound", dict(max=0.01, basis="theory", note="the printed 'less than 1%'")),
    ("c15_edge", "bound", N(max=3e-5, note="relative change of the three edges of Eq. A-11 when the cathode vapour flux is taken constant")),
    ("c16_rms", "bound", N(max=0.020, note="V, 16 points of Fig. 3, DIGITISED")),
    ("c16_negative", "exact", dict(X("c16_margin_mV", 1.0), note="of 16 points; margin in mV")),
    ("c17_dV", "bound", N(max=0.010, note="V at 1 A/cm2, permeabilities doubled and halved")),
    ("c17_vm_min", "bound", N(max=0.0, note="1e-5 cm/s; the sign changes")), ("c17_vm_max", "bound", N(min=0.0, note="1e-5 cm/s; the sign changes")),
    ("c18_a11", "exact", dict(X("c18_a11_margin", 0.1), note="of 2 printed ends within 25 mA/cm2 (CHOSEN)")),
    ("c18_full", "exact", dict(X("c18_full_margin", 0.1), note="of 2 printed ends within 25 mA/cm2 (CHOSEN)")),
    ("c19_both_25", "exact", dict(X("c19_margin", 0.01), note="of 2 conductivities with both ends within 25 mA/cm2 (CHOSEN) of the printed 125 and 175")),
    ("c19_lo_07", "value", V()), ("c19_up_07", "value", V()), ("c19_lo_17", "value", V()), ("c19_up_17", "value", V()),
    ("c19_zero_07", "value", V()), ("c19_zero_17", "value", V()),
    ("c19_diffuser_shift", "bound", N(max=4e-4, note="relative move of the upper end of the 1991 range by the diffuser")),
    *[(f"r4_thickness_{k}", "value", V()) for k in A11], *[(f"r4_full_{k}", "value", V(1e-4)) for k in A11],
    *[(k, "value", V(1e-4)) for k in ("t_drag", "t_ratio_full", "t_share_a11", "t_share_full", "t_back_a11", "t_back_full", "t_J13_a11",
                                    "t_J13_full", "t_vapour_c", "t_back_full_membrane", "t_drag_cathode", "read_full", "read_no_eps", "read_inner", "read_printed",
                                    "fig3_rms_no_layer_drop", "bruggeman_lo", "bruggeman_hi")],
    ("t_eq25_net", "value", V()), ("n95_K_O", "value", V()), ("n95_V", "value", V()),
    *[(k, "value", V(1e-3)) for k in ("hand_offset_min", "hand_offset_max", "hand_vm_percent")],
    ("a11_identity", "bound", dict(max=1e-12, basis="identity", note="Eq. A-11 term by term against the compact form")),
    ("balance_gap", "bound", dict(max=1e-7, basis="identity", note="water, charge, hydrogen, oxygen; set after a first run")),
    ("balance_gap_tight", "bound", dict(max=1e-7, basis="identity", note="the same at Newton tolerance 1e-10; not set by the tolerance")),
    ("regularisation_dV", "bound", dict(max=1e-6, basis="tolerance", note="V; d = 1e-5 against 1e-4")),
    ("jacobian_error", "bound", dict(max=1e-4, basis="tolerance", note="central differences")),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)
for literal, name in (("166", "edge_full_lo"), ("417", "edge_full_hi"), ("193", "edge_a11_lo"), ("564", "edge_a11_hi")):
    claims.says(literal, name)                       # the opening

# %% [markdown]
# **The break table.** Each row injects one defect, or puts a competing reading in the place of the page's, and reruns the same
# functions. A claim that no row can fail would test nothing.

# %%
F3, F4, F8, F9 = (FIG[k] for k in ("fig3", "fig4", "fig8", "fig9"))
THIN = replace(P, l_a=1e-4, l_c=1e-4)
KP = replace(P, k_p=1.02 * P.k_p)
F9_HIGH = F9.assign(vs_1e5_cm_s=F9.vs_1e5_cm_s + 0.10)


def edges_a11(Q):
    """The three edges of Eq. A-11 as claims."""
    return {f"edge_a11_{k}": 1e3 * v for k, v in M.closed_edges(Q).items()}


ROWS = [
    ("k_phi of the 1991 paper", lambda: M.printed_numbers(replace(P, k_phi=1.13e-15))),
    ("anode pressure 1 % higher in the vapour flux", lambda: M.printed_numbers(replace(P, p_minus=3.03))),
    ("Eq. A-11 as printed (sign of the middle term)", lambda: {**M.fig9_score(lambda J: M.eq_a11(J, middle_sign=1), F9), **M.a11_identity(1)}),
    ("anode vapour flux left out of Eq. A-11 (step and pressure balance)", lambda: M.fig9_score(lambda J: M.closed_form(J, anode_vapour=False), F9)),
    ("eps_m left out of both flux laws, pymrm route only", lambda: M.route_gap(layer_flux_porosity=False)),
    ("gas wall value imposed at the first cell centre", lambda: M.grid_study(V_REF, wall="centre")),
    ("second solve with d = 1e-3", lambda: M.grid_study(V_REF, repeat_d=1e-3)),
    ("layers of 1 um", lambda: {**M.edge_shifts(THIN), **M.corners(THIN), **M.layer_pressures(F8, THIN), **M.anode_need(THIN)}),
    ("eps_m left out of the closed form with layers", lambda: {**M.corners(layer_porosity=False), **M.crossings_against_corners(F9, layer_porosity=False),
                                                         **M.printed_window(M.closed_edges(P, P.l_c), "a11"), **M.printed_window(M.closed_edges(P, P.l_c), "full")}),
    ("rounding of l_m left out", lambda: M.corners(leave_out=("l_m",))),
    ("k_phi of the 1991 paper in the corner ranges", lambda: M.crossings_against_corners(F9, replace(P, k_phi=1.13e-15))),
    ("levels of Fig. 9 read 0.10e-5 cm/s too high", lambda: {**M.crossings_against_corners(F9_HIGH), **M.readings(F9_HIGH), **M.fig9_score(M.eq_a11, F9_HIGH),
                                                    **M.fig9_layer_fit(F9_HIGH)}),
    ("drop of the anode layer left out of the anode band", lambda: M.anode_band(F4, with_drop=False)),
    ("anode a i0 ten times smaller", lambda: M.anode_band(F4, replace(P, ai0_a=0.1 * P.ai0_a))),
    ("one layer instead of two in the thicker membrane", lambda: M.thick_membrane(EDGE, layers=1)),
    ("kinetics changed at 2 mA/cm2, hydrogen not used up", lambda: M.kinetics_independence(currents=(0.002,))),
    ("cathode a i0 x 10 instead of x 100", lambda: M.tafel_shift(factor=10.0)),
    ("pD of water-oxygen doubled", lambda: {**M.vapour_variation(replace(P, pD_wO=2 * P.pD_wO)), **M.table_values(replace(P, pD_wO=2 * P.pD_wO))}),
    ("kappa = 0.07 S/cm (1991 fit)", lambda: M.polarisation(F3, replace(P, kappa=0.07))),
    ("cathode a i0 ten times larger", lambda: {**M.polarisation(F3, replace(P, ai0_c=10 * P.ai0_c)), **M.anode_band(F4, replace(P, ai0_c=10 * P.ai0_c))}),
    ("kappa halved instead of a permeability", lambda: M.permeability_effect(changes=(("kappa", 0.5),))),
    ("k_P doubled only", lambda: M.permeability_effect(changes=(("k_p", 2.0),))),
    ("k_P and k_phi of 1992 in the 1991 half cell", lambda: M.half_cell_1991(k_phi=P.k_phi, k_p=P.k_p)),
    ("k_P 2 % higher", lambda: {**M.edge_shifts(KP), **edges_a11(KP), **M.thickness_for(KP), **M.thickness_for_full(KP), **M.table_values(KP), **M.bruggeman_window(KP), **M.readings(F9, KP)}),
    ("eps_w 0.285 instead of 0.28", lambda: M.table_values(replace(P, eps_w=0.285))),
    ("expected water made taken as 1/4 per electron (balances at J = 0.4)", lambda: M.balances(water_per_electron=0.25)),
    ("d = 1e-3 against 1e-4", lambda: M.regularisation(d=1e-3)),
    ("oxygen Henry constant of Table II at 95 C instead of Eq. 30", lambda: M.nafion_95_potential(K_PRINTED)),
    ("eps_m left out of the hand formula, layers as l_c of membrane", lambda: M.hand_formula(layer=P.l_c)),
    ("dr/dc left out of the Jacobian", lambda: M.jacobian_check(exact_rate_jacobian=False)),
]
claims.define_rows([label for label, _ in ROWS])
_t = time.time()
BREAK = []
for label, study in ROWS:
    out = study()
    for name in (n for n, _, _ in SPEC if n in out):
        BREAK.append((label, name, float(out[name]), claims.breaks(label, name, float(out[name]))))
T_BREAK = time.time() - _t
NOISE = ("regularisation_dV", "c4_noise_share")      # differences near round-off: two digits
print(f"{'injected defect or competing reading':<56}{'failed':>6}  examples (claim: value with the defect)")
for label, _ in ROWS:
    hit = [(n, x) for q, n, x, c in BREAK if q == label and c]
    print(f"{label:<56}{len(hit):6d}  " + "; ".join(f"{n}: {x:.{2 if n in NOISE else 4}g}" for n, x in hit[:4]))
_caught = {n for _, n, _, c in BREAK if c}
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(sorted(set(claims.metrics) - _caught)) or 'none'}")
print(f"(here {len(M.SOLVES)} solves, {max(n for _, _, n in M.SOLVES)} Newton iterations at most; run time {time.time() - T_START:.0f} s: "
      f"check rows {T_CHECK:.0f}, results {T_RESULTS:.0f}, break table {T_BREAK:.0f})")

# %% [markdown]
# One row does less than one might expect. Leaving $\epsilon_m$ out of the layers brings the smallest corner shift of the lower edge and
# of the membrane zero above -10 %, but not that of the upper edge; the 1 µm layers fail all three.
#
# **What the page does not claim.** How the authors computed their figures, or that they made an error: the drawn levels follow
# the formula, and that is all the figures can show. That the range found here holds for a real cell: $k_P$ was fitted within this model, and
# the paper says that reported values "span almost two orders of magnitude" for a related membrane (p. 2482). That the model is validated: the page compares it with the paper's own model
# line. Anything about catalyst utilization, or about currents below 30 mA/cm², the lowest one shown, apart from the break row at 2 mA/cm². A cause for the gap in the cathode band.

# %% [markdown]
# ## What pymrm adds
#
# No new physics. The paper prints no comparison of Eq. A-11 with its full model, and this page makes it. pymrm supplies the
# operators (`construct_grad` with Robin conditions, `construct_div`, `interp_cntr_to_stagg`), `BlockLayout` for unknowns that live on
# different parts of one grid, `newton` with an exact Jacobian and `damping="monotone"`, and the checks `check_jacobian`,
# `find_roots` and `observed_orders`. Eq. A-11, the closed form with layers and the corner study are NumPy.

# %% [markdown]
# ## Reuse

# %%
display(Markdown(f"""
- **For the water flux alone, use `explicit(J, P)`,** the closed form with layers and gas moments. It needs no kinetics and lies within {B['c3_gap']:.1e}
  (relative) of the full model at the {len(M.J_PLAN)} currents of the validation. Its hypothesis, both gases used up inside their layers, was checked for the
  base case only (0.05 to 1 A/cm²): for other layers run `kinetics_independence(P)` first, and for a smaller current `kinetics_independence(P, currents=(J,))`:
  without `currents` it tests 0.05 to 1 A/cm² only. The hand formula
  `closed_form(J, P, la, lc)` with `la = lc = l_c/eps_m` and the layer currents taken at the outer face is simpler, but its three
  velocities are {B['hand_offset_min']:.4f} to {B['hand_offset_max']:.4f} (in 1e-5 cm/s) too high from 0.05 to 1 A/cm², which is {B['hand_vm_percent']:.1f} % of the membrane velocity at 0.4 A/cm² and more near its reversal.
- **For the voltage, or at small currents, solve the full model:** `FuelCell(P).solve(J)`.
- **Other membranes or layers:** change `Params`. The paper's Table II also lists a Nafion 117 and a Dow membrane at 95 °C.
  `nafion_95()` returns the first on pure oxygen (`n2_o2=0`) with 4 atm at the anode, as in Fig. 12. For both, take the oxygen Henry constant from Eq. 30
  (`henry_oxygen(T)`), not from the table (see R7): with the printed value the Nafion cell on oxygen loses {B['n95_V'] - N95_PRINTED['n95_V']:.2f} V at 0.4 A/cm²,
  and on air the solver stops with an error at 0.4 and 1 A/cm². Set `T`, `U` (Eq. 27, `open_circuit`), `p_w` and `mu` for the temperature as well (`mu` in g/(cm s) is ten times the number of Table II). If $c_f$ is not
  {P.c_f:.1e} mol/cm³, multiply `ai0_c` by $(c_f/0.0012)^{{1/2}}$ and `ai0_a` by $(c_f/0.0012)^2$ (proton orders of Table III). For the Dow membrane, start from
  `nafion_95(...)` with `kappa`, `c_f`, `k_phi` and `eps_w` of its column in Table II, multiply both `ai0_c` and `ai0_a` by a further 1.41 (its larger catalyst area, Eq. 34, p. 2488),
  and set `l_m = 0.023*5/7` cm: the ratio of wet to dry thickness that the paper takes as constant for Nafion (p. 2487), applied to 5 mil.
- **If the layers have a tortuosity,** replace $\\epsilon_m$ in the flux laws; the range above for $\\epsilon_m^{{1.5}}$ shows how sensitive the result is.
- **Do not use this model for a membrane that dries out.** It assumes full saturation; `J3.6` treats the water content instead.
- **Related pages:** `J3.6` (membrane hydration without pressure-driven flow), `J3.4`, `J3.1` and `J3.17` (porous electrodes with two
  potentials), `B1.3` (a reactant that is used up inside a porous layer).
"""))

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "The bubbling bed, and the conversion limit set by bubble-to-cloud exchange"
# description: "Kunii and Levenspiel's 1968 model of a fluidized bed reduces to one algebraic expression, and the numbers of their three worked appendices are reproduced. Without catalyst inside the bubbles the expression has a conversion limit, for their ozone bed 99.1 % with 3.7 cm bubbles and 94.5 % with 5.0 cm; with 1 % solids in the bubbles, the upper end of their range, the 99.1 % is passed at a rate group of about 109."
# categories: [sec:E, struct:S7, tier:T0, data:tier6, phase:gas-solid]
# date: 2026-07-30
# ---
#
# # The bubbling bed, and the conversion limit set by bubble-to-cloud exchange
#
# **Catalog ID:** `E2.1` · **Structures:** `S7` (multiphase coupling) · **Tier:** T0
#
# Gas crosses a fluidized bed mostly in bubbles that hold almost no catalyst, so a
# bed can convert less than a perfectly stirred tank with the same catalyst and
# feed. Kunii and Levenspiel's 1968 model describes this with one fitted parameter,
# the effective bubble diameter. **If the bubbles hold no catalyst, the model gives
# a first-order reaction a conversion limit that is set by the bed and its gas
# exchange and not by the catalyst: 99.1 % for the ozone bed of their worked
# example, with 3.7 cm bubbles, and 94.5 % with 5.0 cm, the size whose curve in the
# paper lies near most of the faster runs of Kobayashi and Arai.** With solids in the
# bubbles there is no such limit: at the ends of the paper's range for the volume of
# solids per volume of bubble, the limit of the 3.7 cm bubbles is passed when the rate group (rate constant times solids
# volume over gas flow) reaches 372 and 109, far beyond the 8 at which the paper's
# figure for this bed ends. This page reproduces the numbers of the worked examples,
# evaluates the paper's fast-reaction limit for that bed, and then puts back the gas
# flow in the cloud and the emulsion that the model neglects.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.6"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E2.1-kunii-levenspiel-bubbling-bed"  # equals the page directory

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
# Imports. The page's model.py is put on sys.path by setup().
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
from pymrm.checks import find_roots, observed_orders
from gallery_utils import load_data, load_meta, cite_data, Claims
from model import (KL, BubblingBed, Kf_closed, Kf_over_Km, Kr_of_Km, appendix_A,
                   appendix_B, backmix_crossing, ceiling_Kf, extended_exact,
                   hydrodynamics, velocities)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
EPS = np.finfo(float).eps
BREAK = []   # (injected defect, claim, clean value, broken value, caught)


def brk(row, metric, broken):
    """One injected defect: ``broken`` is what claim ``metric`` becomes with it."""
    caught = claims.breaks(row, metric, broken)
    BREAK.append((row, metric, claims[metric], broken, caught))

# %% [markdown]
# ## Background
#
# Above minimum fluidization the excess gas travels as **bubbles**. A fast bubble
# drags a thin shell of emulsion round with it, the **cloud**, plus a **wake** of
# solids behind it, and the whole assembly rises faster than the gas percolating
# through the emulsion. Fresh reactant therefore enters the bed almost entirely
# inside bubbles, which contain hardly any catalyst, and it can only react after
# crossing into the cloud and then into the emulsion.
#
# That gives a chain of resistances in series and parallel:
#
# | step | rate coefficient |
# |---|---|
# | reaction on the few solids dispersed *in* the bubble | $\gamma_b K_r$ |
# | interchange bubble $\to$ cloud+wake | $K_{bc}$ |
# | reaction on the solids in the cloud+wake | $\gamma_c K_r$ |
# | interchange cloud $\to$ emulsion | $K_{ce}$ |
# | reaction on the solids in the emulsion | $\gamma_e K_r$ |
#
# The two exchange coefficients follow from the effective bubble size $d_b$ and the
# measured properties and velocities of gas and bed; $\gamma_c$ and $\gamma_e$ also
# need the wake ratio $\alpha$, and $\gamma_b$ is an experimental estimate. The paper
# applies the model to gas–solid mass transfer, gas–solid heat transfer and
# catalytic conversion, with $d_b$ fitted to each set of data. For one bed,
# Kettenring's, the same sizes serve for heat and mass transfer. The model itself
# was proposed in a companion paper (Kunii and Levenspiel, Ind. Eng. Chem.
# Fundamentals 7, 446, 1968).
#
# The paper names two older explanations. Tanks-in-series and dispersion models can
# only produce conversions **between** plug flow and backmix flow, while fluidized
# beds often fall below backmix. And at least a dozen two-region models with one to
# six parameters had each been fitted only to the data of its own study.

# %% [markdown]
# ## The published model
#
# Everything below was read off 600 dpi renders of the printed pages, because the
# scan's text layer renders equations 49, 50 and 56 as loose fragments. Equation
# numbers are the paper's.
#
# **Flow.** With $u_0 > 2u_{mf}$ only large fast bubbles survive, and
#
# $$
# \delta = \frac{u_0-u_{mf}}{u_b},\qquad
# u_b = u_0 - u_{mf} + u_{br},\qquad
# u_{br} = 0.711\,(g d_b)^{1/2}
# \tag{2, 3, 51}
# $$
#
# $$
# 1-\delta = \frac{L_{mf}}{L_f} = \frac{1-\varepsilon_f}{1-\varepsilon_{mf}},
# \qquad
# \frac{L_{mf}}{L_m} = \frac{1-\varepsilon_m}{1-\varepsilon_{mf}}
# \tag{4}
# $$
#
# **Interchange**, per unit bubble volume per second:
#
# $$
# K_{bc} = 4.5\left(\frac{u_{mf}}{d_b}\right) + 5.85\,\frac{\mathfrak{D}^{1/2}g^{1/4}}{d_b^{5/4}},
# \qquad
# K_{ce} \cong 6.78\left(\frac{\varepsilon_{mf}\mathfrak{D}_e u_b}{d_b^{3}}\right)^{1/2}
# \tag{10, 12}
# $$
#
# Equation 12 is given for nonporous, nonabsorbing solids, and `hydrodynamics` uses
# one diffusivity for $\mathfrak{D}$ and $\mathfrak{D}_e$, as appendix C does.
#
# **Solids distribution**, as volume of solids per volume of bubble:
#
# $$
# \gamma_b \cong 0.001\text{–}0.01,
# \qquad
# \gamma_c = (1-\varepsilon_{mf})\left(\frac{3u_{mf}/\varepsilon_{mf}}{0.711(gd_b)^{1/2}-u_{mf}/\varepsilon_{mf}} + \alpha\right),
# $$
# $$
# \delta(\gamma_b+\gamma_c+\gamma_e) = (1-\varepsilon_{mf})(1-\delta)
# \tag{15, 16, 17}
# $$
#
# with $\alpha = V_w/V_b$ the wake-to-bubble volume ratio, 0.25–0.4 by equation 6.
#
# **Reaction.** For a first-order reaction the three regions balance as
#
# $$
# -u_b\frac{dC_{Ab}}{dl} = (K_r)_b C_{Ab} = \gamma_b K_r C_{Ab} + K_{bc}(C_{Ab}-C_{Ac})
# \tag{48a}
# $$
# $$
# K_{bc}(C_{Ab}-C_{Ac}) \cong \gamma_c K_r C_{Ac} + K_{ce}(C_{Ac}-C_{Ae}),
# \qquad
# K_{ce}(C_{Ac}-C_{Ae}) \cong \gamma_e K_r C_{Ae}
# \tag{48b, 48c}
# $$
#
# Equations 48b and 48c are **algebraic**: the cloud and the emulsion are assumed
# to be in local steady state, with no axial transport of their own. Eliminating
# $C_{Ac}$ and $C_{Ae}$ collapses the whole reactor to one number:
#
# $$
# \mathcal{K}_f = (K_r)_b\left(\frac{L_f}{u_b}\right)
# = K_r\left(\frac{L_f}{u_b}\right)
# \left[\gamma_b + \cfrac{1}{\cfrac{K_r}{K_{bc}} + \cfrac{1}{\gamma_c + \cfrac{1}{\cfrac{K_r}{K_{ce}}+\cfrac{1}{\gamma_e}}}}\right]
# \tag{49}
# $$
#
# $$
# K_r\left(\frac{L_f}{u_b}\right) = \frac{1}{1-\varepsilon_{mf}}\left(\frac{u_0}{u_{br}}\right)\mathcal{K}_m,
# \qquad
# \mathcal{K}_m = (1-\varepsilon_m)K_r L_m/u_0
# \tag{50, 45}
# $$
#
# and the exit gas, taken to be bubble gas only, gives
#
# $$
# 1 - X_A = e^{-\mathcal{K}_f}
# \tag{54}
# $$
#
# against $e^{-\mathcal{K}_m}$ for plug flow (eq. 42) and $1/(1+\mathcal{K}_m)$ for
# backmix flow (eq. 46).
#
# **This is algebra, not a differential equation.** The published model is a
# continued fraction, and evaluating it needs numpy and nothing else. The
# differential equation only comes back when the assumption behind equations 48b
# and 48c is relaxed, which is what the PyMRM section below does.
#
# ### Mass transfer, heat transfer and reaction
#
# The general mass-transfer result (eq. 26a) is the same continued fraction as
# equation 49, with $B_d$ for $K_r$ and the bubble term multiplied by
# $(\mathrm{Sh}^*)_t/(\mathrm{Sh}^*)_{mf}$. When absorption is fast it reduces to
# equation 27. Equation 38 is the heat-transfer analogue of equation 27, with
# $H_{bc}$ in the place of $K_{bc}$. The third expression, equation 55, is the
# paper's counterpart of these two for a very fast reaction:
#
# $$
# (\mathrm{Sh})_{\text{over-all}} \cong \frac{\delta}{1-\varepsilon_f}
# \left[\gamma_b(\mathrm{Sh}^*)_t + \frac{y\varphi_s d_p^2}{6\mathfrak{D}}K_{bc}\right],
# \tag{27}
# $$
# $$
# \mathrm{Nu}_{\text{apparent}} \cong \frac{1}{1-\varepsilon_f}
# \left[\gamma_b(\mathrm{Nu}^*)_t + \frac{\varphi_s d_p^2}{6k_g}H_{bc}\right],
# \tag{38}
# $$
# $$
# \mathcal{K}_f = \frac{1}{1-\varepsilon_{mf}}\left(\frac{u_0}{u_{br}}\right)
# \left[\gamma_b\mathcal{K}_m + \frac{(1-\varepsilon_m)L_mK_{bc}}{u_0}\right]
# \tag{55}
# $$
#
# The prefactors of equations 27 and 38 differ because the coefficients are defined
# differently (p. 486). $(\mathrm{Sh})_{\text{over-all}}$ takes the bubble gas for the
# driving force, $\mathrm{Nu}_{\text{apparent}}$ the mean gas in the bed, and
# equation 35 gives $\mathrm{Nu}_{\text{over-all}} = \delta\,\mathrm{Nu}_{\text{apparent}}$.
# Equation 38 also uses "replacing $u_b$ by $u_0/\delta$", which the paper
# calls reasonable for high $u_0/u_{mf}$; it multiplies the coefficient by
# $(u_0-u_{mf})/u_0$. The local coefficients come from the single-sphere correlation,
# equation 1, $\mathrm{Sh}^* = 2 + 0.6\,\mathrm{Sc}^{1/3}\mathrm{Re}^{1/2}$. Equations 27
# and 38 contain that of the solids in the bubbles, $(\mathrm{Sh}^*)_t$, at the terminal
# velocity of the particle. Equation 26 also contains that of the solids in the emulsion,
# $(\mathrm{Sh}^*)_{mf}$, at the slip velocity of minimum fluidization,
# $u_{mf}/\varepsilon_{mf}$ (pp. 482 to 483).

# %% [markdown]
# ## Parameters and assumptions
#
# Three worked examples are printed as appendices, and between them they exercise
# the main equations above. Their inputs, as printed, are in the dataset's sidecar and
# in the cell below; the one used throughout the reaction sections is
# **appendix C**, Kobayashi and Arai's ozone-decomposition bed.
#
# **Assumptions that matter.** The emulsion stays exactly at minimum fluidizing
# conditions at every gas velocity; all bubbles have one size; bubbles are
# solid-free apart from $\gamma_b$; the exit stream is bubble gas only. And
# $\alpha = 0.47$ here sits *outside* the 0.25–0.40 range equation 6 quotes: the
# paper takes it from a different source and says so.
#
# **Three printed slips in the appendices.** Appendix C prints
# $u_0 = (6.6+9.9+13.2+20)/5 = 13.2$, four terms over five. The value 13.2 is used
# everywhere downstream and is confirmed by the paper's own
# $u_b = 13.2-2.1+42.8 = 53.9$, so the value is not in doubt; the printed sum has one
# term less than its divisor. The legend of figure 9 lists a fifth velocity, 16.5 cm/s,
# and prints 12.3 where its own $u_0/u_{mf}$ = 6.28 needs 13.2. Appendix C
# also prints $K_r = 1.32\,\mathcal{K}_m/[(1-0.45)(34)] = 0.706\,\mathcal{K}_m$; the
# result needs 13.2, the value of $u_0$, where the numerator has 1.32. Appendix B prints $(1-\varepsilon_f)(u_0+5.8) = 8.70$ where its own
# stated $\varepsilon_{mf} = 0.50$ gives a different number. The dataset holds
# the printed results (13.2, 0.706 and 8.70), and the Validation section shows what
# the 8.70 implies.

# %%
# Appendix C: Kobayashi and Arai's ozone bed, CGS, as printed.
C = dict(u0=13.2,      # cm/s, superficial gas velocity (the printed mean)
         umf=2.1,      # cm/s, minimum fluidisation
         emf=0.50,     # -, voidage at minimum fluidisation
         em=0.45,      # -, fixed-bed voidage
         Lm=34.0,      # cm, fixed-bed height
         db=3.7,       # cm, effective bubble diameter (fitted by the authors)
         alpha=0.47,   # -, wake fraction (Rowe and Partridge, 1965)
         D=0.204,      # cm^2/s, ozone in air, also used for the emulsion
         gamma_b=0.0)  # -, no solids in the bubbles
# Appendix A: smallest solid of Resnick and White (1949), gas-solid mass transfer.
A = dict(dp=0.028, phis=0.40, ut=41.0, D=0.065, y=0.9, Sc=2.39,
         umf=1.21, emf=0.50, gb=0.005, db=0.35)
# Appendix B: smallest solid of Heertjes and McKibbins, gas-solid heat transfer.
B = dict(dp=0.036, phis=0.806, ut=86.0, kg=6.25e-5, Cpg=0.24, Pr=0.69,
         umf=10.0, emf=0.50, gb=0.001, db=0.5)
KM_LIST = (0.5, 1.0, 2.0, 4.0, 8.0)   # the K_m range of the paper's figure 9

# %% [markdown]
# ## The data
#
# There is **no experimental data on this page**, and that is a deliberate choice.
# The paper compares the model with measurements in figures 3, 5, 7, 8 and 9, and
# figure 4 shows measured heat-transfer data (Kothari, 1967). On figure 9, the sharpest
# of them, the markers below $\mathcal{K}_m$ of about 1.8 overlap and their centres
# cannot be located; about 15 markers above it stand apart (counted by eye on the
# page image). The paper finds that its curves fit figure 9 "extremely well" (p. 489).
# This page does not test that. The extraction is staged for maintainer review rather
# than published here.
#
# What *is* loaded is a tier-6 reference set: **the numbers Kunii and Levenspiel
# printed while working their own three appendices**, read off 600 dpi renders.
# Reproducing them tests this reimplementation and the reading of the equations. It
# does not test whether the model describes a real bed, and the page does not claim
# otherwise. The same file is loaded by `E1.2`, which rebuilds the `4.5` of
# equation 10 from a Davidson-bubble flow field.

# %%
ref = load_data("kunii_levenspiel_1968_appendix_values.csv", page=PAGE)
meta = load_meta("kunii_levenspiel_1968_appendix_values.csv", page=PAGE)
print(cite_data(meta))
print()
print(ref.to_string(index=False))


def printed(appendix, symbol):
    """The value as printed in the paper."""
    row = ref[(ref.appendix == appendix) & (ref.symbol == symbol)]
    return float(row.value.iloc[0])

# %% [markdown]
# ## PyMRM implementation
#
# Two layers, and they are different in character.
#
# **The published model is closed form.** `hydrodynamics`, `Kf_closed` and
# `ceiling_Kf` in `model.py` are equations 2, 3, 10, 12, 15, 17, 45, 49, 50 and 51
# transcribed. No solver is involved and none is needed.
#
# **The distributed model.** Equations 48b and 48c freeze the cloud and the
# emulsion: they carry no gas, they only exchange sideways. The paper derives them
# for downflow of emulsion gas and takes that downflow as comparatively small
# (equation 47c). With appendix C's numbers the emulsion gas flows down with both
# emulsion closures used here. The other case, upflow at $u_0/u_{mf} < 6\sim11$, the
# paper leaves to "an extension of the present analysis", with the remark that for
# $u_0/u_{mf} > 3$ the conversion can still be approximated by that of the bubble
# stream. It expects slight upflow in Kobayashi's runs ($u_0/u_{mf}$ = 3.1–9.6) and
# uses the downflow equations for them. The page reports no numbers for upflow.
#
# `BubblingBed` solves all three regions as a **1-D convection–exchange system**
# on the fluidized height, state `C` of shape `(n, 3)` (height first, then bubble,
# cloud+wake, emulsion), with
#
# * bubble gas at superficial velocity $v_b = u_0 - u_{mf}$ (equation 2),
# * cloud+wake gas carried up **with the bubble** at $u_b$, so
#   $v_c = \delta(V_c/V_b+\alpha)\varepsilon_{mf}u_b$,
# * emulsion gas at whatever is left, $v_e = u_{mf} - v_c$, which is **negative**
#   for these conditions: the emulsion gas flows down.
#
# The last line is a closure choice and is stated as one: the three superficial
# velocities are required to sum to $u_0$. The paper's own equations 5 and 7 give
# an emulsion velocity too, from the solids circulation, and it does *not* satisfy
# that balance; the Results section runs both.
#
# Downflow makes this a two-point problem: the emulsion enters at the **top**,
# carrying gas that has already been through the bed, and rejoins the feed at the
# bottom. That recirculation loop is the flow pattern of the paper's figure 6, and
# it is what the closed form cannot represent. The discretisation choices:
#
# * **Each region has its own upwind operator**, `construct_convflux_upwind` on
#   shape `(n, 1)` with that region's velocity, embedded in the `(n, 3)` system with
#   `kron`. The regions need different boundaries: an inlet where the gas enters,
#   `{"a": 0, "b": 1, "d": 1}` ($C = C_{\rm inlet}$), and `{"outflow": True}` where
#   it leaves, which takes the outlet face value from the last cell, the value that
#   the upwind flux carries. With no outlet dictionary at all the matrix is
#   singular; a zero-gradient outlet makes the upwind flux carry an extrapolated
#   face value, and the Validation section shows what that does to the balance.
# * **The recirculation is part of the linear system.** The inlet values enter
#   through `shapes_d` as two extra unknowns, $C_{\rm in}$ at the bottom (feed
#   mixed with the emulsion gas leaving there) and $C_{\rm top}$ at the top (the
#   mixing cup of the gas leaving upward), with the two mixing equations as two
#   extra rows. One `spsolve` gives profiles and loop together; nothing iterates.
# * **The problem is linear**, so there is no `newton` and no `NumJac`: the
#   transport operator is assembled once per grid in `__init__`, and each
#   $\mathcal{K}_m$ adds its constant exchange block (equations 48a–c per unit bed
#   volume) and solves once.
#
# A linear system of three first-order ODEs also has an exact solution:
# `extended_exact` writes it through the eigenmodes of $V^{-1}S$, each normalised
# at the end where it is largest so that no exponential overflows, and solves five
# linear equations for the mode amplitudes and the two loop values. It solves the
# same equations as `BubblingBed`, so it checks the discretisation and the
# assembly, not the model.

# %%
hC = hydrodynamics(**C)
print("Appendix C bed, recomputed from equations 2, 3, 10, 12, 15, 17, 51:")
for k in ("ubr", "ub", "delta", "Kbc", "Kce", "gc", "ge", "Lf"):
    print(f"  {k:6s} = {hC[k]:10.4f}")
print(f"  K_r    = {Kr_of_Km(1.0, hC):10.4f} x K_m")
v_bal = velocities(hC)
v_pap = velocities(hC, ve_mode="paper")
print(f"\nSuperficial velocities [cm/s]: bubble {v_bal[0]:.2f}, cloud+wake {v_bal[1]:.2f}, "
      f"emulsion {v_bal[2]:.2f}  (sum {v_bal.sum():.2f}, u_0 = {C['u0']})")
print(f"Equations 5 and 7 give emulsion {v_pap[2]:.2f} cm/s; the three then sum to "
      f"{v_pap.sum():.2f}, {100 * (v_pap.sum() / C['u0'] - 1):.1f} % above u_0.")
print(f"Cloud+wake gas is {100 * v_bal[1] / (v_bal[0] + v_bal[1]):.1f} % of the upward gas flow.")
claims.value("paper_ve_sum_excess", v_pap.sum() / C["u0"] - 1, rtol=1e-4,
             note="eqs. 5 and 7: (v_b + v_c + v_e)/u_0 - 1")
claims.value("cloud_wake_share_upflow", v_bal[1] / (v_bal[0] + v_bal[1]), rtol=1e-4)


def gamma_e_zero_u0(coef=None):
    """The u_0 [cm/s] above which equation 15 leaves no solids for the emulsion (gamma_b = 0)."""
    h = hydrodynamics(**C, coef=coef)
    return h["umf"] + h["ubr"] / h["fc"]      # gamma_e = 0: (1 - delta)/delta = V_c/V_b + alpha


claims.value("gamma_e_zero_u0", gamma_e_zero_u0(), rtol=1e-6)
print(f"gamma_e is positive for u_0 below {gamma_e_zero_u0():.1f} cm/s at this bubble size.")

# %% [markdown]
# ## Results

# %%
Km = np.linspace(1e-3, 8.0, 400)
fig, ax = plt.subplots(figsize=(6.8, 4.8))
for db, style in ((3.7, "-"), (4.2, "--"), (5.0, "-.")):
    h = hydrodynamics(**{**C, "db": db})
    ax.semilogy(Km, np.exp(-Kf_closed(Km, h)), style, color="C0", lw=1.8,
                label=f"bubbling bed, $d_b$ = {db} cm")
ax.semilogy(Km, np.exp(-Km), ":", color="0.35", lw=1.6, label="plug flow (eq. 42)")
ax.semilogy(Km, 1.0 / (1.0 + Km), color="C3", lw=1.6, label="backmix flow (eq. 46)")
ceil37 = ceiling_Kf(hC)
ax.axhline(np.exp(-ceil37), color="C1", lw=1.2, ls=(0, (1, 1)))
ax.text(5.05, np.exp(-ceil37) * 1.12, r"$d_b$ = 3.7 cm, $\gamma_b$ = 0: limit "
        f"{100 * (1 - np.exp(-ceil37)):.2f} %", color="C1", fontsize=8.5)
ax.set_xlim(0, 8); ax.set_ylim(0.006, 1.05)
ax.set_xlabel(r"$\mathcal{K}_m = (1-\varepsilon_m)L_m K_r/u_0$")
ax.set_ylabel(r"$1-X_A$")
ax.set_title("Kobayashi's ozone bed: the three curves of the paper's figure 9")
ax.legend(fontsize=8.5, loc="lower left")
fig.tight_layout(); plt.show()

# %% [markdown]
# The three blue curves are the ones printed on the paper's figure 9, at the
# bubble sizes the authors fitted. Two features are worth naming.
#
# **The bed falls below backmix flow.** Not asymptotically: it crosses. With no
# solids in the bubbles ($\gamma_b = 0$), beyond a finite $\mathcal{K}_m$ the bed
# converts less than a perfectly stirred tank of the same catalyst, which no
# dispersion model can reproduce at all. With solids in the bubbles it converts more
# than the tank again once $\mathcal{K}_m$ is large enough.
#
# **And it flattens.** With no solids in the bubbles ($\gamma_b = 0$, the paper's
# equation 56, used for all three curves) the bracket of equation 49 tends to
# $K_{bc}/K_r$ as $K_r \to \infty$, and $\mathcal{K}_f \to K_{bc}L_f/u_b$, a finite
# limit without the rate constant: bubble-to-cloud interchange controls. With
# $\gamma_b > 0$ there is no limit, because $\gamma_b K_r$ keeps growing. For this bed
# 99.13 % is passed at $\mathcal{K}_m$ = 372 for $\gamma_b$ = 0.001 and at 109 for
# $\gamma_b$ = 0.01, the ends of the paper's range (equation 16). The paper ignores
# $\gamma_b$ only for reactions that are slow enough, and says of equation 55 that it
# "rarely applies" (p. 488).
#
# With $\gamma_b = 0$ the limit is finite and $1/(1+\mathcal{K}_m)$ falls without
# bound, so every bed crosses backmix flow somewhere, though for the smaller bubbles
# only at a $\mathcal{K}_m$ far beyond the 8 of figure 9, where equation 54 is close to
# its limit and the paper shows no data. The crossing is a root of
# $\ln(1+\mathcal{K}_m) - \mathcal{K}_f$, located by `pymrm.checks.find_roots` on
# a logarithmic scan of $10^{-6}$ to $10^{9}$, which must find exactly one.

# %%
DB_LIST = (2.0, 3.0, 3.7, 4.2, 5.0, 7.0)
print("Where the bubbling bed becomes worse than a stirred tank, and its limit (gamma_b = 0):")
print(f"  {'d_b [cm]':>9}{'crosses backmix at K_m':>25}{'limit K_f':>14}{'limit conversion':>17}")
cross, ceil_conv = {}, {}
for db in DB_LIST:
    h = hydrodynamics(**{**C, "db": db})
    cross[db] = backmix_crossing(h)
    ceil_conv[db] = 1 - np.exp(-ceiling_Kf(h))
    print(f"  {db:9.1f}{cross[db]:25.4g}{ceiling_Kf(h):14.3f}{100 * ceil_conv[db]:16.4f} %")
print(f"\nWith no solids in the bubbles, equation 54 gives at most {100 * ceil_conv[3.7]:.2f} % "
      "for d_b = 3.7 cm.")
claims.value("ceiling_conversion_db37", ceil_conv[3.7], rtol=1e-6)
claims.value("ceiling_conversion_db50", ceil_conv[5.0], rtol=1e-6)
claims.value("ceiling_conversion_db70", ceil_conv[7.0], rtol=1e-6)
claims.value("backmix_crossing_db37", cross[3.7], rtol=1e-6,
             note="find_roots, xtol 1e-12")
claims.value("backmix_crossing_db30", cross[3.0], rtol=1e-6, note="find_roots, xtol 1e-12")
claims.value("backmix_crossing_db20", cross[2.0], rtol=1e-6, note="find_roots, xtol 1e-12")
KM_FIG7_END = 60.0    # the K_m axis of the paper's figure 7 ends here (read from the figure)
assert min(cross[2.0], cross[3.0]) > KM_FIG7_END
print(f"The crossings for d_b = 2 and 3 cm, at K_m = {cross[2.0]:.2g} and {cross[3.0]:.1f}, are "
      f"close to the limit of equation 54: {cross[2.0] / 8:.0f} and {cross[3.0] / 8:.0f} times the K_m = 8 "
      f"at the edge of figure 9, and beyond the {KM_FIG7_END:.0f} at which figure 7 ends. The paper shows "
      "no data there. They state a property of equation 54, not a prediction for a bed.")


def crossings_found(hi):
    """How many of the d_b values cross backmix flow below K_m = hi."""
    return sum(backmix_crossing(hydrodynamics(**{**C, "db": db}), hi=hi) is not None
               for db in DB_LIST)


claims.exact("backmix_crossings_found", crossings_found(1e9),
             note=f"of the {len(DB_LIST)} bubble sizes in the table")
print(f"{crossings_found(1e9)} of {len(DB_LIST)} bubble sizes cross backmix flow below K_m = 1e9 "
      "(gamma_b = 0).")
GB_CROSS = backmix_crossing(hydrodynamics(**{**C, "db": 3.0, "gamma_b": 0.001}))
print("With gamma_b = 0.001 the 3 cm bed "
      + ("does not cross backmix flow below K_m = 1e9." if GB_CROSS is None
         else f"crosses backmix flow at K_m = {GB_CROSS:.4g}."))


def limit_passed_Km(gamma_b, coef=None):
    """The K_m at which the appendix C bed with solids in its bubbles passes the gamma_b = 0 limit."""
    lim = ceiling_Kf(hydrodynamics(**C, coef=coef))
    h = hydrodynamics(**{**C, "gamma_b": gamma_b}, coef=coef)
    res = find_roots(lambda K: Kf_closed(K, h) - lim, 1.0, 1e6, n_scan=200, log=True)
    if len(res["roots"]) != 1 or res["failed"]:
        raise RuntimeError(res["message"])
    return res["roots"][0]


print("\nSolids in the bubbles remove the limit. The appendix C bed passes "
      f"{100 * ceil_conv[3.7]:.2f} % at")
for gb, name in ((0.001, "limit_passed_Km_gb001"), (0.01, "limit_passed_Km_gb01")):
    claims.value(name, limit_passed_Km(gb), rtol=1e-6, note=f"find_roots; gamma_b = {gb}")
    print(f"   K_m = {claims[name]:.0f} for gamma_b = {gb}")

# %% [markdown]
# The limit is the paper's equation 55 with $\gamma_b = 0$. Multiplied out, $u_0$
# cancels. The same follows by substituting equation 4 for $L_f$ and $(1-\delta)u_b = u_{br}$:
#
# $$
# \mathcal{K}_f^{\max} = \frac{K_{bc}L_f}{u_b}
# = \frac{K_{bc}(d_b)\,(1-\varepsilon_m)L_m}{(1-\varepsilon_{mf})\,u_{br}(d_b)}
# $$
#
# Both $K_{bc}$ and $u_{br}$ depend on the bubble size and not on the gas
# velocity, so **at a fixed bubble size, and with $\gamma_b = 0$, the limit is
# independent of $u_0$**.

# %%
db_grid = np.linspace(1.5, 8.0, 300)
fig, ax = plt.subplots(figsize=(6.6, 4.3))
for Lm, style in ((17.0, ":"), (34.0, "-"), (68.0, "--")):
    ceil = np.array([ceiling_Kf(hydrodynamics(**{**C, "db": db, "Lm": Lm})) for db in db_grid])
    ax.plot(db_grid, 100 * (1 - np.exp(-ceil)), style, lw=1.9,
            label=f"$L_m$ = {Lm:.0f} cm" + ("  (appendix C)" if Lm == 34 else ""))
ax.plot(C["db"], 100 * ceil_conv[3.7], "o", ms=7, color="C3")
ax.annotate(f"{100 * ceil_conv[3.7]:.2f} %", (C["db"], 100 * ceil_conv[3.7]),
            textcoords="offset points", xytext=(8, -12), color="C3")
ax.set_xlabel(r"effective bubble diameter $d_b$ [cm]")
ax.set_ylabel("conversion at the fast-reaction limit [%]")
ax.set_title("Fast-reaction limit with no solids in the bubbles")
ax.set_ylim(30, 101); ax.legend(fontsize=9)
fig.tight_layout(); plt.show()

U0_SET = (5.0, 13.2, 30.0, 50.0)   # cm/s; gamma_e stays positive for all four


def ceiling_u0_spread(hydro=hydrodynamics):
    """Relative spread of the limit K_f over U0_SET, at fixed d_b."""
    cs = np.array([ceiling_Kf(hydro(**{**C, "u0": u0})) for u0 in U0_SET])
    return float(np.ptp(cs) / np.mean(cs)), cs


spread, cs = ceiling_u0_spread()
print("limit K_f at u_0 =", ", ".join(f"{u:g}" for u in U0_SET), "cm/s:",
      ", ".join(f"{c:.10f}" for c in cs))
print(f"relative spread below 1e-14 (here {spread:.1e}): an algebraic identity, since")
print("K_bc(d_b) and u_br(d_b) contain no u_0 for any coefficient values.")
claims.bound("ceiling_u0_spread", spread, max=1e-14, basis="identity")


def deep_bed_limit(coef=None):
    """Conversion at the limit for d_b = 7 cm and twice the bed depth."""
    return 1 - np.exp(-ceiling_Kf(hydrodynamics(**{**C, "db": 7.0, "Lm": 2 * C["Lm"]}, coef=coef)))


claims.value("ceiling_conversion_db70_Lm68", deep_bed_limit(), rtol=1e-6)
print(f"d_b = 7 cm: the unconverted fraction at the limit falls from {100 * (1 - ceil_conv[7.0]):.1f} % "
      f"at L_m = {C['Lm']:.0f} cm to {100 * (1 - deep_bed_limit()):.1f} % at {2 * C['Lm']:.0f} cm")

# %% [markdown]
# This is a statement about equation 56 and about this bed's $L_m$,
# $\varepsilon_m$, $\varepsilon_{mf}$, $u_{mf}$ and gas diffusivity, not a universal chart. At the limit,
# larger bubbles cost conversion that a faster catalyst cannot give back as long as
# the bubbles hold no solids. At a fixed bubble size the limit is raised by a deeper
# bed: $\mathcal{K}_f^{\max}$ is proportional to $L_m$, so the unconverted fraction at
# the limit falls exponentially with depth. For $d_b$ = 7 cm the limit conversion
# rises from 81.40 % at 34 cm to 96.5 % at 68 cm, if the bubbles stay the same size.
#
# The bubble size itself is not predicted, and it grows with the velocity (p. 489:
# "the higher the velocity the larger the bubble size."). In figure 9 the curve for
# 3.7 cm is the lowest of the three and the points measured at 6.6 cm/s lie mostly
# near it; the curve for 5.0 cm is the highest and most of the points measured at
# 12.3 to 20 cm/s lie near it. Appendix C combines 3.7 cm with 13.2 cm/s, the mean
# of the five velocities. With the 5.0 cm of the faster runs the limit is 94.53 %. So $u_0$
# moves the limit through $d_b$.
#
# ### The distributed model: what the frozen cloud and emulsion leave out
#
# The table compares equation 54 with the distributed model, both emulsion
# closures, at the $\mathcal{K}_m$ of the paper's figure 9. The extended values are
# the exact eigenmode solution; the pymrm solve on 1600 cells is printed beside
# them and its error is measured in the Validation section.

# %%
N_REP = 1600
bed_bal = BubblingBed(hC, N_REP)
bed_pap = BubblingBed(hC, N_REP, ve_mode="paper")
change = {"balance": [], "paper": []}
print(f"  {'K_m':>5}{'1-X eq. 54':>12}{'exact':>10}{'pymrm':>10}{'change':>9}"
      f"   |{'exact':>9}{'pymrm':>10}{'change':>9}")
print(f"  {'':5}{'':12}{'v_e from overall balance':>29}   |{'v_e from eqs. 5 and 7':>28}")
for km in KM_LIST:
    base = np.exp(-Kf_closed(km, hC))
    line = f"  {km:5.1f}{base:12.4f}"
    for mode, bed in (("balance", bed_bal), ("paper", bed_pap)):
        ex = extended_exact(km, hC, mode)
        assert ex["imag"] < 1e-12
        change[mode].append(ex["c_exit"] / base - 1)
        line += ("   |" if mode == "paper" else "") + \
            f"{ex['c_exit']:10.4f}{bed.solve(km).c_exit:10.4f}{100 * change[mode][-1]:8.1f} %"
    print(line)
ch_b, ch_p = np.array(change["balance"]), np.array(change["paper"])


def fed_change(km, h, mode, flow="feed"):
    """Change against equation 54 of the fraction of the fed reactant that leaves unconverted.

    The reactant that leaves is the sum of the three flows times the exit
    concentration. ``flow="feed"`` divides it by u_0, the reactant fed;
    ``flow="exit"`` divides it by the sum of the three flows, which gives the
    exit concentration itself (defect injection).
    """
    v = velocities(h, True, mode)
    ref = h["u0"] if flow == "feed" else v.sum()
    return extended_exact(km, h, mode)["c_exit"] * v.sum() / ref / np.exp(-Kf_closed(km, h)) - 1


fed_p = np.array([fed_change(km, hC, "paper") for km in KM_LIST])
fed_b = np.array([fed_change(km, hC, "balance") for km in KM_LIST])
flows_excess = velocities(hC, ve_mode="paper").sum() / hC["u0"] - 1
assert np.allclose(fed_b, ch_b, rtol=1e-9)    # the overall balance: both measures agree
print(f"\nwith the overall balance the exit concentration and the fraction of the fed reactant "
      f"that leaves rise by {100 * ch_b.min():.1f} to {100 * ch_b.max():.1f} %; with eqs. 5 and 7 "
      f"the three flows add up to {100 * flows_excess:.1f} % more than u_0, the exit concentration "
      f"rises by {100 * ch_p.min():.2f} to {100 * ch_p.max():.1f} % and the fraction of the fed "
      f"reactant that leaves by {100 * fed_p.min():.1f} to {100 * fed_p.max():.1f} %")
fed_py = np.array([1 - bed_pap.solve(km).consumed() / hC["u0"] for km in KM_LIST]) \
    / np.exp(-Kf_closed(np.array(KM_LIST), hC)) - 1
print(f"the same fraction from the reaction integrated over the {N_REP}-cell solve, "
      f"1 - consumed / u_0: {100 * fed_py.min():.1f} to {100 * fed_py.max():.1f} % "
      "(the first-order error of that solve is not removed)")
claims.value("extension_paper_ve_fed_min_change", fed_p.min(), rtol=1e-6, note="exact eigenmode route")
claims.value("extension_paper_ve_fed_max_change", fed_p.max(), rtol=1e-6, note="exact eigenmode route")
claims.value("extension_min_change", ch_b.min(), rtol=1e-6, note="exact eigenmode route")
claims.value("extension_max_change", ch_b.max(), rtol=1e-6, note="exact eigenmode route")
claims.value("extension_paper_ve_min_change", ch_p.min(), rtol=1e-6)
claims.value("extension_paper_ve_max_change", ch_p.max(), rtol=1e-6)
IK4, IK8 = list(KM_LIST).index(4.0), list(KM_LIST).index(8.0)
claims.value("extension_exact_change_Km4", ch_b[IK4], rtol=1e-6)
claims.value("extension_exact_change_Km8", ch_b[IK8], rtol=1e-6)
claims.value("extension_paper_exact_change_Km8", ch_p[IK8], rtol=1e-6)
KM_PY = {"balance": bed_bal, "paper": bed_pap}


def pymrm_change(mode, km, **kw):
    """Change of 1 - X from the pymrm solve on N_REP cells."""
    return KM_PY[mode].solve(km, **kw).c_exit / np.exp(-Kf_closed(km, hC)) - 1


print(f"on {N_REP} cells the pymrm exit gives {100 * pymrm_change('balance', 4.0):.1f} % and "
      f"{100 * pymrm_change('balance', 8.0):.1f} % at K_m = 4 and 8 (overall balance), "
      f"{100 * pymrm_change('paper', 8.0):.1f} % at K_m = 8 (eqs. 5 and 7); the exact "
      f"values are {100 * ch_b[IK4]:.1f} %, {100 * ch_b[IK8]:.1f} % and {100 * ch_p[IK8]:.1f} %")
claims.value("extension_pymrm_change_Km4_n1600", pymrm_change("balance", 4.0), rtol=1e-4)
claims.value("extension_pymrm_change_Km8_n1600", pymrm_change("balance", 8.0), rtol=1e-4)
claims.value("extension_paper_pymrm_change_Km8_n1600", pymrm_change("paper", 8.0), rtol=1e-4)


def extension_change_db50(km, coef=None):
    """Exact change of 1 - X by the convection, for d_b = 5 cm at the same u_0."""
    h = hydrodynamics(**{**C, "db": 5.0}, coef=coef)
    return extended_exact(km, h)["c_exit"] / np.exp(-Kf_closed(km, h)) - 1


claims.value("extension_db50_change_Km1", extension_change_db50(1.0), rtol=1e-6)
claims.value("extension_db50_change_Km8", extension_change_db50(8.0), rtol=1e-6)
print("with d_b = 5.0 cm at the same u_0 (overall balance): "
      + ", ".join(f"{100 * extension_change_db50(km):+.1f} % at K_m = {km:g}" for km in KM_LIST))


def rest_change(km, h=None, **kw):
    """Change of 1 - X against equation 54 with the emulsion at rest.

    The bubble gas is u_0 - u_mf, cloud and wake carry the remaining u_mf, nothing
    flows down and nothing recycles. First-order upwind: the exit concentration is
    Richardson-extrapolated from 800 and 1600 cells.
    """
    h = hC if h is None else h
    c = [BubblingBed(h, n, ve_mode="rest").solve(km, **kw).c_exit for n in (800, 1600)]
    return (2 * c[1] - c[0]) / np.exp(-Kf_closed(km, h)) - 1


def eq54_stream_change(km, h=None, stream=None):
    """Equation 54 with ``stream`` cm/s of gas in the bubble stream, against equation 54.

    Equation 54 gives all the catalyst to ``u_0 - u_mf`` of the gas; the exponent
    scales with the inverse of the bubble-stream velocity. ``None``: all the gas fed.
    """
    h = hC if h is None else h
    stream = h["u0"] if stream is None else stream
    return np.exp(-Kf_closed(km, h) * (h["u0"] - h["umf"]) / stream) / np.exp(-Kf_closed(km, h)) - 1


rest_05, rest_4, rest_8 = (rest_change(km) for km in (0.5, 4.0, 8.0))
stream_05, stream_8 = eq54_stream_change(0.5), eq54_stream_change(8.0)
V_CW = hC["delta"] * hC["fc"] * hC["emf"] * hC["ub"]   # superficial velocity of cloud and wake with the recycle
claims.value("rest_change_Km05", rest_05, rtol=1e-4, note="Richardson from 800 and 1600 cells")
claims.value("rest_change_Km4", rest_4, rtol=1e-4, note="Richardson from 800 and 1600 cells")
claims.value("rest_change_Km8", rest_8, rtol=1e-4, note="Richardson from 800 and 1600 cells")
claims.value("eq54_all_gas_in_bubbles_change_Km05", stream_05, rtol=1e-6)
claims.value("eq54_all_gas_in_bubbles_change_Km8", stream_8, rtol=1e-6)
print(f"emulsion at rest, no recycle, bubble gas {hC['u0'] - hC['umf']:.1f} cm/s and cloud and wake "
      f"{hC['umf']:.1f} cm/s: the change of 1 - X is {100 * rest_05:.1f}, {100 * rest_4:.1f} and "
      f"{100 * rest_8:.1f} % at K_m = 0.5, 4 and 8, against {100 * ch_b[0]:.1f}, {100 * ch_b[IK4]:.1f} and "
      f"{100 * ch_b[IK8]:.1f} % with the recycle")
print(f"equation 54 with {hC['u0']:.1f} cm/s in the bubble stream: {100 * stream_05:.1f} % at K_m = 0.5, {100 * stream_8:.1f} % at 8")


def distributed_passes_limit_Km(h, gas="exit"):
    """The K_m at which the distributed model (gamma_b = 0) passes equation 54's limit.

    ``gas="exit"``: the mixed exit gas; ``gas="bubble"``: the bubble gas alone.
    """
    lim = np.exp(-ceiling_Kf(h))
    key = {"exit": "c_exit", "bubble": "c_bubble"}[gas]
    res = find_roots(lambda K: extended_exact(K, h)[key] - lim, 1.0, 1e4, n_scan=100, log=True)
    if len(res["roots"]) != 1 or res["failed"]:
        raise RuntimeError(res["message"])
    return res["roots"][0]


def feed_dilution(h, Km=1e5):
    """C_in/C_feed at a very large K_m: the feed diluted with converted emulsion gas."""
    return extended_exact(Km, h)["c_in"]


claims.value("distributed_passes_limit_Km", distributed_passes_limit_Km(hC), rtol=1e-6,
             note="exact eigenmode route, overall balance, gamma_b = 0")
claims.value("distributed_bubble_passes_limit_Km", distributed_passes_limit_Km(hC, "bubble"), rtol=1e-6,
             note="exact eigenmode route, overall balance, gamma_b = 0, bubble gas alone")
claims.value("feed_dilution_Cin_large_Km", feed_dilution(hC), rtol=1e-4,
             note="exact eigenmode route at K_m = 1e5")
print(f"the distributed model, also with gamma_b = 0, passes equation 54's {100 * ceil_conv[3.7]:.2f} % "
      f"at K_m = {distributed_passes_limit_Km(hC):.0f}: its exit gas is bubble gas mixed with cloud gas, "
      f"and its feed is diluted with recycled emulsion gas (C_in tends to {feed_dilution(hC):.2f} of "
      f"the feed). The bubble gas alone passes it at K_m = {distributed_passes_limit_Km(hC, 'bubble'):.0f}")
cond = max(extended_exact(km, hC, m)["cond"] for km in KM_LIST for m in ("balance", "paper"))
print(f"condition number of the 5 x 5 eigenmode system below 1e3 (here {cond:.0f})")
claims.bound("exact_route_condition", cond, max=1e3, basis="chosen",
             note="well below 1/eps: the scaled modes keep the route exact to round-off")

# %%
# What the profiles look like once the regions can carry gas.
r = BubblingBed(hC, 800).solve(2.0)
r0 = BubblingBed(hC, 800, convect=False).solve(2.0)
fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
labels = ("bubble", "cloud + wake", "emulsion")
for k in range(3):
    ax[0].plot(r0.C[:, k], r0.bed.x_c, lw=1.8, label=labels[k])
    ax[1].plot(r.C[:, k], r.bed.x_c, lw=1.8, label=labels[k])
ax[0].set_title("equations 48a-c as published\n(cloud and emulsion frozen)")
ax[1].set_title("with cloud-wake carried up and\nemulsion flowing down")
for a in ax:
    a.set_xlabel(r"$C_A/C_{Ai}$"); a.set_xlim(0, 1.02); a.legend(fontsize=9)
ax[0].set_ylabel("height above the distributor [cm]")
fig.suptitle(r"$\mathcal{K}_m = 2$, appendix C bed", y=1.0)
fig.tight_layout(); plt.show()
print(f"Feed mixed with recirculated emulsion gas at the bottom: C_in/C_Ai = {r.c_in:.4f} "
      f"(exact {extended_exact(2.0, hC)['c_in']:.4f})")

# %% [markdown]
# **Can the fitted bubble size absorb the extension?** For each $\mathcal{K}_m$, the
# bubble size at which equation 54 gives the extended model's exit (a root on
# $3 \le d_b \le 6$ cm, which must be unique):

# %%
def one_root(f, lo=0.05, hi=50.0, strict=True):
    """The single root of f on [lo, hi]; raises (or, not strict, gives nan) otherwise."""
    res = find_roots(f, lo, hi, n_scan=200, log=True)
    if len(res["roots"]) != 1 or res["failed"]:
        if strict:
            raise RuntimeError(res["message"])
        print(f"   not one root: {res['message']}")
        return np.nan
    return res["roots"][0]


def equivalent_db(coef=None, strict=True):
    """Per K_m, the d_b at which eq. 54 equals the extended exit at d_b = 3.7 cm."""
    h = hydrodynamics(**C, coef=coef)
    out = []
    for km in KM_LIST:
        try:
            c_ext = extended_exact(km, h)["c_exit"]
            if not c_ext > 0:
                raise ValueError(f"extended exit {c_ext:.3g} is not a concentration")
            target = np.log(c_ext)
        except ValueError:
            if strict:
                raise
            out.append(np.nan)
            continue
        out.append(one_root(lambda d: Kf_closed(km, hydrodynamics(**{**C, "db": d}, coef=coef))
                            + target, 3.0, 6.0, strict=strict))
    return np.array(out)


EQ_DB = equivalent_db()
for km, d in zip(KM_LIST, EQ_DB):
    print(f"   K_m = {km:3.1f}: equation 54 needs d_b = {d:.3f} cm")
print(f"   one bubble size absorbs the extension only at one K_m: {EQ_DB.min():.2f} to "
      f"{EQ_DB.max():.2f} cm over figure 9's range")
claims.value("equivalent_db_min", EQ_DB.min(), rtol=1e-6)
claims.value("equivalent_db_max", EQ_DB.max(), rtol=1e-6)
claims.value("equivalent_db_Km2", EQ_DB[list(KM_LIST).index(2.0)], rtol=1e-6)

# %% [markdown]
# ## Validation
#
# The checks are **not of equal weight**, and the break table at the end of this
# section measures it: every claim is re-evaluated with one defect injected.
#
# **The appendix comparisons have power.** They are the only checks on this page
# that can see a wrong *number*: each takes the coefficients transcribed out of
# equations 10, 12 and 51 and puts them against arithmetic the authors printed.
#
# **The identities do not.** The $K_r \to 0$ limit, the reactant balance of the
# distributed model and the limit's $u_0$-independence hold for any values of the
# printed coefficients, so they catch a wrong *formula* and never a wrong *number*.
# They are kept because a wrong formula is a real error class, each with the
# formula defect it catches.
#
# **The distributed model has its own ladder** against the exact eigenmode
# solution, on the branch the extension numbers are reported on.
#
# ### 1. Appendix C, every printed intermediate

# %%
PAIRS_C = (("u_br", "ubr"), ("u_b", "ub"), ("delta", "delta"), ("K_bc", "Kbc"),
           ("K_ce", "Kce"), ("gamma_c", "gc"), ("gamma_e", "ge"))


def appendix_C_devs(coef=None):
    """Relative deviation of each recomputed appendix C intermediate."""
    h = hydrodynamics(**C, coef=coef)
    got = {s: h[k] for s, k in PAIRS_C} | {"Kr_per_Km": Kr_of_Km(1.0, h)}
    return {s: abs(g - printed("C", s)) / abs(printed("C", s)) for s, g in got.items()}, got


devC, gotC = appendix_C_devs()
print(f"   {'quantity':>10}{'printed':>12}{'recomputed':>14}{'deviation':>12}")
for s in devC:
    print(f"   {s:>10}{printed('C', s):12.4g}{gotC[s]:14.6g}{100 * devC[s]:11.2f} %")
print(f"   worst deviation {100 * max(devC.values()):.2f} %, over {len(devC)} numbers, nothing fitted")
claims.value("appendixC_max_dev", max(devC.values()), rtol=1e-4)

# %% [markdown]
# ### 2. Appendix A: the same flow model, for gas–solid mass transfer

# %%
def appendix_A_dev(coef=None):
    got = appendix_A(A, coef)
    return max(abs(v - printed("A", s)) / abs(printed("A", s)) for s, v in got.items()), got


devA, gotA = appendix_A_dev()
print(f"   {'quantity':>22}{'printed':>12}{'recomputed':>14}{'deviation':>12}")
for s, val in gotA.items():
    want = printed("A", s)
    print(f"   {s:>22}{want:12.4g}{val:14.6g}{100 * abs(val - want) / abs(want):11.2f} %")
print(f"   (Sh)_over-all = {gotA['Sh_slope_Re']:.4f} Re - {-gotA['Sh_intercept']:.4f}"
      f"   against the printed 0.045 Re - 0.0101")
claims.value("appendixA_max_dev", devA, rtol=1e-4)

# %% [markdown]
# ### 3. Appendix B: the same flow model again, for gas–solid heat transfer

# %%
def appendix_B_line(b, x):
    """(Nu)_apparent = intercept + slope Re for (1 - eps_f)(u_0 + 5.8) = x."""
    return b["brack"] / x * b["ub_minus_u0"], b["brack"] / x / b["Re_per_u0"]


def appendix_B_dev(coef=None):
    b = appendix_B(B, coef)
    devs = [abs(b[s] - printed("B", s)) / abs(printed("B", s))
            for s in ("Re_t", "Nu_star_t", "H_bc", "ub_minus_u0")]
    inter, slope = appendix_B_line(b, printed("B", "one_minus_ef_times_ub"))
    devs += [abs(slope / printed("B", "Nu_slope_Re") - 1),
             abs(inter / printed("B", "Nu_intercept") - 1)]
    x_pr = printed("B", "one_minus_ef_times_ub")
    return max(devs), b, 1 - x_pr / b["ubr"], x_pr / b["one_minus_ef_own"] - 1


devB, b, emf_implied, own_shift = appendix_B_dev()
x_pr = printed("B", "one_minus_ef_times_ub")
print(f"   {'quantity':>22}{'printed':>12}{'recomputed':>14}{'deviation':>12}")
for s in ("Re_t", "Nu_star_t", "H_bc", "ub_minus_u0"):
    want = printed("B", s)
    print(f"   {s:>22}{want:12.4g}{b[s]:14.6g}{100 * abs(b[s] - want) / abs(want):11.2f} %")
for tag, x in ((f"as printed, {x_pr:.2f}", x_pr),
               ("from its own eps_mf = 0.50", b["one_minus_ef_own"])):
    inter, slope = appendix_B_line(b, x)
    print(f"   (Nu)_apparent = {inter:.4f} + {slope:.4f} Re   [{tag}]")
print(f"   the printed answer is        {printed('B', 'Nu_intercept'):.4f} + "
      f"{printed('B', 'Nu_slope_Re'):.4f} Re")
print(f"\n   Only the printed {x_pr:.2f} reproduces the printed answer, so it is what the")
print(f"   authors used. Their stated eps_mf = 0.50 gives {b['one_minus_ef_own']:.2f}, which would")
print(f"   move the line by {100 * own_shift:.1f} %. {x_pr:.2f} corresponds to "
      f"eps_mf = {emf_implied:.3f}. Recorded, not repaired.")
claims.value("appendixB_max_dev", devB, rtol=1e-4)
claims.value("appendixB_emf_implied", emf_implied, rtol=1e-4)
claims.value("appendixB_own_emf_shift", own_shift, rtol=1e-4)

# %% [markdown]
# ### 4. The frozen distributed solve against equation 54
#
# With $v_c = v_e = 0$ the cloud and emulsion rows are algebraic and the bubble row
# is first-order upwind with an exact inlet value and an outflow outlet: the
# discrete exit is then exactly the backward-Euler product
# $(1+\mathcal{K}_f/n)^{-n}$, an identity of the scheme. Its error against
# $e^{-\mathcal{K}_f}$ is first order, and a first-order Richardson step removes
# it. This branch never enters the recirculation loop, so it licenses the operator
# assembly and nothing about the extension numbers.

# %%
NS_FROZEN = (200, 400, 800, 1600)
KM_FROZEN = (0.5, 2.0, 8.0)


def frozen_metrics(outlet="outflow", kbc_asym=1.0, cap=None):
    """Frozen ladder: identity gap, errors against eq. 54, orders, Richardson."""
    gap, rows = 0.0, []
    for km in KM_FROZEN:
        base = np.exp(-Kf_closed(km, hC))
        cs = []
        for n in NS_FROZEN:
            m = n if cap is None else min(n, cap)
            c = BubblingBed(hC, m, convect=False, outlet=outlet).solve(km, kbc_asym).c_exit
            gap = max(gap, abs(c / (1 + Kf_closed(km, hC) / m) ** -m - 1))
            cs.append(c)
        err = np.abs(np.array(cs) / base - 1)
        rows.append((km, base, err, np.log2(err[:-1] / err[1:]),
                     abs((2 * cs[-1] - cs[-2]) / base - 1),
                     abs(cs[-1] - cs[-2]) / (NS_FROZEN[-1] * EPS)))
    return gap, rows


gap_be, rows_fr = frozen_metrics()
print(f"   {'K_m':>5}{'eq. 54':>10}" + "".join(f"{'n=' + str(n):>11}" for n in NS_FROZEN)
      + f"{'orders':>20}{'Richardson':>12}")
for km, base, err, orders, rich, _fl in rows_fr:
    print(f"   {km:5.1f}{base:10.5f}" + "".join(f"{e:11.2e}" for e in err)
          + "  " + " ".join(f"{o:.3f}" for o in orders) + f"{rich:12.1e}")
orders_fr = np.concatenate([r[3] for r in rows_fr])
print(f"   observed orders from {orders_fr.min():.3f} to {orders_fr.max():.3f}, within 0.02 of 1; "
      f"exit equals (1 + K_f/n)^-n to below 1e-11 (here {gap_be:.1e})")
fl_fr = min(r[5] for r in rows_fr)
print(f"   finest difference / (n eps): {fl_fr:.1e}, above 1e3")
claims.bound("frozen_vs_backward_euler", gap_be, max=1e-11, basis="identity")
claims.value("distributed_vs_eq54_n1600", max(r[2][-1] for r in rows_fr), rtol=1e-3)
claims.value("distributed_vs_eq54_richardson", max(r[4] for r in rows_fr), rtol=1e-3)
claims.bound("frozen_order_worst_dev", np.max(np.abs(orders_fr - 1)), max=0.02, basis="theory",
             note="first-order upwind; every consecutive pair at every K_m")
claims.bound("frozen_finest_over_roundoff", fl_fr, min=1e3, basis="theory")

# %% [markdown]
# ### 5. The slow-reaction limit (an identity)
#
# Equation 57 asserts $\mathcal{K}_f = \mathcal{K}_m$ for slow reaction. As
# $K_r \to 0$ the bracket of equation 49 collapses to
# $\gamma_b+\gamma_c+\gamma_e$, which equation 15 *defines* as
# $(1-\varepsilon_{mf})(1-\delta)/\delta$, and with $(1-\delta)u_b = u_{br}$ every
# coefficient cancels except $u_0/(u_0-u_{mf})$, because the exit stream is bubble
# gas only. `Kf_over_Km` is evaluated at $\mathcal{K}_m = 0$ exactly.

# %%
def eq57_dev(h):
    """Deviation of lim K_f/K_m (K_m -> 0) from u_0/(u_0 - u_mf)."""
    lim = h["u0"] / (h["u0"] - h["umf"])
    return abs(Kf_over_Km(0.0, h) / lim - 1)


print(f"   lim K_f/K_m = {Kf_over_Km(0.0, hC):.6f}, u_0/(u_0 - u_mf) = "
      f"{C['u0'] / (C['u0'] - C['umf']):.6f}; deviation below 1e-14 (here {eq57_dev(hC):.1e})")
print(f"   so in this limit equation 49 lies {100 * (Kf_over_Km(0.0, hC) - 1):.1f} % above equation 57's "
      "K_f = K_m for this bed; the two agree only as u_0/u_mf -> infinity.")
claims.bound("eq57_limit_dev", eq57_dev(hC), max=1e-14, basis="identity")
claims.value("eq49_excess_over_eq57", Kf_over_Km(0.0, hC) - 1, rtol=1e-6)

# %% [markdown]
# ### 6. The reactant balance of the distributed model (an identity)
#
# The reaction integrated over the bed must equal what the gas loses between feed
# and exit, $u_0(1-C_{\rm exit})$. With the outlet face values the operator
# transports, the discrete fluxes telescope, the exchange block has column sums
# $-\delta\gamma_k K_r$ (the $K_{bc}$ and $K_{ce}$ terms cancel pairwise), and the
# velocities sum to $u_0$ by the closure, so the balance closes to round-off on
# every grid. It is checked on every $\mathcal{K}_m$ of the table and every rung of
# the ladder below.

# %%
NS_EXT = (200, 400, 800, 1600, 3200, 6400)


def worst_balance(ns=NS_EXT, kms=KM_LIST, **bed_kw):
    """Largest |mass_balance_dev| over the grids and K_m."""
    solve_kw = {k: bed_kw.pop(k) for k in ("kbc_asym",) if k in bed_kw}
    return max(abs(BubblingBed(hC, n, **bed_kw).solve(km, **solve_kw).mass_balance_dev())
               for n in ns for km in kms)


mb = worst_balance()
s2 = BubblingBed(hC, N_REP).solve(2.0)
print(f"   K_m = 2, n = {N_REP}: consumed {s2.consumed():.8f}, u_0 (1 - C_exit) "
      f"{C['u0'] * (1 - s2.c_exit):.8f}")
print(f"   worst relative closure over {len(NS_EXT)} grids and {len(KM_LIST)} K_m: "
      f"below 1e-10 (here {mb:.1e})")
claims.bound("mass_balance_dev", mb, max=1e-10, basis="identity")


def zero_gradient_gap(n=2000, km=2.0, **kw):
    """Signed reactant-balance gap with zero-gradient outlets."""
    kb = {k: kw.pop(k) for k in ("kbc_asym",) if k in kw}
    return BubblingBed(hC, n, outlet="zero_gradient", **kw).solve(km, **kb).mass_balance_dev()


zg = zero_gradient_gap()
print(f"   zero-gradient outlets with the exit read from the last cells, K_m = 2, n = 2000: "
      f"gap {zg:.4e}, against {abs(BubblingBed(hC, 2000).solve(2.0).mass_balance_dev()):.1e} "
      "with outflow outlets")
claims.value("mass_balance_zero_gradient_n2000", zg, rtol=1e-3,
             note="signed gap with zero-gradient outlets")

# %% [markdown]
# ### 7. The distributed model against its exact solution
#
# The extension numbers are taken on the `convect=True` branch, so that branch gets
# its own ladder: the exit concentration on six nested grids at every
# $\mathcal{K}_m$ of the table, the observed order from
# `pymrm.checks.observed_orders` (no exact solution needed), and the error against
# the eigenmode solution. The finest difference is compared with a round-off floor
# $n\,\varepsilon$, so that the order is not fitted to noise.

# %%
def ext_ladder(ns=NS_EXT, cap=None, finest=None, **solve_kw):
    """Per K_m: observed_orders result and the exact exit, on the balance closure.

    ``cap`` solves every rung on at most that many cells; ``finest`` solves the
    finest rung alone on that many cells, still labelled ``ns[-1]``.
    """
    grid = {n: n if cap is None else min(n, cap) for n in ns}
    if finest is not None:
        grid[ns[-1]] = finest
    beds = {n: BubblingBed(hC, grid[n]) for n in ns}
    out = []
    for km in KM_LIST:
        oo = observed_orders(lambda n: beds[n].solve(km, **solve_kw).c_exit, ns)
        out.append((km, oo, extended_exact(km, hC)["c_exit"]))
    return out


def ext_metrics(lad, ns=NS_EXT):
    orders = np.concatenate([oo["orders"] for _, oo, _ in lad])
    err = [abs(oo["values"][ns.index(N_REP)] / ex - 1) for _, oo, ex in lad]
    rich = [abs(oo["extrapolated"] / ex - 1) for _, oo, ex in lad]
    finest = min(abs(oo["values"][-1] - oo["values"][-2]) for _, oo, _ in lad)
    return orders, max(err), max(rich), finest / (ns[-1] * EPS)


LAD = ext_ladder()
print(f"   {'K_m':>5}{'exact':>14}" + "".join(f"{'n=' + str(n):>10}" for n in NS_EXT[::2])
      + f"{'orders':>34}")
for km, oo, ex in LAD:
    errs = np.abs(np.array(oo["values"]) / ex - 1)
    print(f"   {km:5.1f}{ex:14.10f}" + "".join(f"{e:10.2e}" for e in errs[::2]) + "  "
          + " ".join(f"{o:.4f}" for o in oo["orders"]))
ord_e, err_e, rich_e, fl_e = ext_metrics(LAD)
print(f"   observed orders {ord_e.min():.4f} to {ord_e.max():.4f}, within 0.02 of 1; at n = {N_REP} the worst "
      f"error against the exact exit is {err_e:.2e}")
print(f"   Richardson limit of the finest triple against exact: {rich_e:.1e}; "
      f"finest difference / (n eps): {fl_e:.1e}")
claims.bound("extension_order_worst_dev", np.max(np.abs(ord_e - 1)), max=0.02, basis="theory",
             note="observed_orders, every triple at every K_m")
claims.value("extension_pymrm_vs_exact_n1600", err_e, rtol=1e-3)
claims.value("extension_richardson_vs_exact", rich_e, rtol=0.05)
claims.bound("extension_finest_over_roundoff", fl_e, min=1e3, basis="theory")

# %% [markdown]
# ### 8. Two claims the paper makes in passing
#
# Neither is worked out in the paper, and both are cheap to test once the model runs.
# Each limit is a root located by `find_roots`, which must find exactly one.

# %%
def gamma_b_change(km, coef=None):
    h0 = hydrodynamics(**C, coef=coef)
    h1 = hydrodynamics(**{**C, "gamma_b": 0.01}, coef=coef)
    return np.exp(-Kf_closed(km, h1)) / np.exp(-Kf_closed(km, h0)) - 1


def gamma_b_inlet_change(km, coef=None):
    """Change of the outlet concentration by gamma_b = 0 -> 0.01, as a fraction of the inlet concentration."""
    h0 = hydrodynamics(**C, coef=coef)
    h1 = hydrodynamics(**{**C, "gamma_b": 0.01}, coef=coef)
    return np.exp(-Kf_closed(km, h1)) - np.exp(-Kf_closed(km, h0))


def gamma_b_inlet_worst(coef=None, lo=1e-2, hi=1e6):
    """Largest |gamma_b_inlet_change| over K_m = lo to hi and where it occurs.

    A log scan locates the maximum, a bounded maximisation refines it; nan when
    the maximum sits on an end of the scan.
    """
    ks = np.logspace(np.log10(lo), np.log10(hi), 400)
    f = np.array([abs(gamma_b_inlet_change(k, coef)) for k in ks])
    i = int(f.argmax())
    if i in (0, len(ks) - 1):
        return np.nan, np.nan
    r = minimize_scalar(lambda lk: -abs(gamma_b_inlet_change(10 ** lk, coef)),
                        bounds=(np.log10(ks[i - 1]), np.log10(ks[i + 1])),
                        method="bounded", options={"xatol": 1e-10})
    return -r.fun, 10 ** r.x


def cloud_wake_change(km, coef=None):
    """Adding the cloud-wake gas (eqs. 48b, 48c) to the exit: relative change of 1 - X."""
    h = hydrodynamics(**C, coef=coef)
    Kr, Cb = Kr_of_Km(km, h), np.exp(-Kf_closed(km, h))
    ge_eff = h["Kce"] * h["ge"] * Kr / (h["Kce"] + h["ge"] * Kr)
    Cc = h["Kbc"] * Cb / (h["Kbc"] + h["gc"] * Kr + ge_eff)
    vb, vc = velocities(h)[:2]
    return (vb * Cb + vc * Cc) / (vb + vc) / Cb - 1


def passing_claims(coef=None, strict=True):
    gb = max(abs(gamma_b_change(km, coef)) for km in KM_LIST)
    cw = max(abs(cloud_wake_change(km, coef)) for km in KM_LIST)
    return (gb, one_root(lambda K: abs(gamma_b_change(K, coef)) - 0.01, strict=strict),
            cw, one_root(lambda K: abs(cloud_wake_change(K, coef)) - 0.10, strict=strict))


print("Claim 1 (appendix C): gamma_b anywhere in 0 to 0.01 changes the outlet")
print("concentration by less than 1 %.  Claim 2 (after eq. 53): adding the cloud-wake")
print("gas to the exit stream changes the fraction unconverted by 10 % at most.")
print(f"   {'K_m':>5}{'gamma_b 0 -> 0.01':>20}{'+ cloud-wake gas':>19}")
for km in KM_LIST:
    print(f"   {km:5.1f}{100 * gamma_b_change(km):19.2f} %{100 * cloud_wake_change(km):18.1f} %")
gb_w, gb_lim, cw_w, cw_lim = passing_claims()
gbi_8 = gamma_b_inlet_change(8.0)
gbi_max, gbi_at = gamma_b_inlet_worst()
print(f"   claim 1, as a relative change of the outlet concentration, holds up to K_m = {gb_lim:.2f}; "
      f"at K_m = 8 the change is {100 * gb_w:.1f} %")
print(f"   as a percentage of the inlet concentration the change is {100 * abs(gbi_8):.2f} % at K_m = 8 and "
      f"at most {100 * gbi_max:.2f} % (at K_m = {gbi_at:.0f}) over K_m = 0.01 to 1e6")
print(f"   claim 2 holds up to K_m = {cw_lim:.2f}; at K_m = 8 the change is {100 * cw_w:.1f} %")
claims.value("gamma_b_claim_worst", gb_w, rtol=1e-4)
claims.value("gamma_b_claim_Km_limit", gb_lim, rtol=1e-6)
claims.value("gamma_b_inlet_change_Km8", abs(gbi_8), rtol=1e-4)
claims.value("gamma_b_inlet_change_max", gbi_max, rtol=1e-4, note="bounded maximisation refined from a log scan")
claims.value("cloud_wake_claim_worst", cw_w, rtol=1e-4)
claims.value("cloud_wake_claim_Km_limit", cw_lim, rtol=1e-6)
cw_05 = cloud_wake_change(0.5)
print(f"   at K_m = 0.5 the cloud-wake gas alone changes the fraction unconverted by "
      f"{100 * cw_05:.1f} %, against {100 * ch_b.min():.1f} % for the whole extension")
claims.value("cloud_wake_change_Km05", cw_05, rtol=1e-4)

# %% [markdown]
# ### The break table
#
# **Transcription defects.** The model has four printed numerical coefficients, the
# `0.711` of equation 51, the `4.5` and `5.85` of equation 10 and the `6.78` of
# equation 12, and the error that happens when a number is read off a 1968 scan is
# a transposed digit. Each is perturbed through the `coef` argument and every
# closed-form claim recomputed. **Formula defects** are injected through an
# argument or a modified parameter set: an exchange block that does not conserve
# the reactant, the emulsion velocity of equations 5 and 7, zero-gradient outlets,
# $\gamma_e$ off equation 15's closure, a spurious $u_0$ dependence in $K_{bc}$, a
# backmix scan that stops at $\mathcal{K}_m = 50$, and a ladder whose finest rung is
# not refined.

# %%
INJECT = [(key, val) for key, val in (("c_kbc_visc", 3.5), ("c_kbc_diff", 5.58),
                                      ("c_kce", 8.76), ("c_ubr", 0.171))]
IDENTITY_STILL = []      # (row, eq57 inside its bound, balance inside its bound)
for key, val in INJECT:
    coef = {**KL, key: val}
    row = f"{key} {KL[key]} -> {val} (coef)"
    h = hydrodynamics(**C, coef=coef)
    brk(row, "appendixC_max_dev", max(appendix_C_devs(coef)[0].values()))
    brk(row, "appendixA_max_dev", appendix_A_dev(coef)[0])
    dB, _, emf_i, shift_i = appendix_B_dev(coef)
    brk(row, "appendixB_max_dev", dB)
    brk(row, "appendixB_emf_implied", emf_i)
    brk(row, "appendixB_own_emf_shift", shift_i)
    for db, name in ((3.7, "ceiling_conversion_db37"), (5.0, "ceiling_conversion_db50"),
                     (7.0, "ceiling_conversion_db70")):
        brk(row, name, 1 - np.exp(-ceiling_Kf(hydrodynamics(**{**C, "db": db}, coef=coef))))
    brk(row, "ceiling_conversion_db70_Lm68", deep_bed_limit(coef))
    brk(row, "gamma_e_zero_u0", gamma_e_zero_u0(coef))
    if key != "c_ubr":                   # 0.171 makes gamma_e negative: no bed to compare
        brk(row, "limit_passed_Km_gb001", limit_passed_Km(0.001, coef))
        brk(row, "limit_passed_Km_gb01", limit_passed_Km(0.01, coef))
        brk(row, "extension_db50_change_Km1", extension_change_db50(1.0, coef))
        brk(row, "extension_db50_change_Km8", extension_change_db50(8.0, coef))
        brk(row, "distributed_passes_limit_Km", distributed_passes_limit_Km(h))
        brk(row, "distributed_bubble_passes_limit_Km", distributed_passes_limit_Km(h, "bubble"))
        brk(row, "gamma_b_inlet_change_Km8", abs(gamma_b_inlet_change(8.0, coef)))
        brk(row, "gamma_b_inlet_change_max", gamma_b_inlet_worst(coef)[0])
    try:
        brk(row, "backmix_crossing_db37", backmix_crossing(h))
    except RuntimeError as err:          # more than one crossing: reported, and caught
        print(f"{row}: {err}")
        brk(row, "backmix_crossing_db37", np.nan)
    for db, name in ((3.0, "backmix_crossing_db30"), (2.0, "backmix_crossing_db20")):
        try:
            brk(row, name, backmix_crossing(hydrodynamics(**{**C, "db": db}, coef=coef)))
        except RuntimeError:
            brk(row, name, np.nan)
    brk(row, "eq49_excess_over_eq57", Kf_over_Km(0.0, h) - 1)
    vv = velocities(h)
    brk(row, "cloud_wake_share_upflow", vv[1] / (vv[0] + vv[1]))
    brk(row, "paper_ve_sum_excess", velocities(h, ve_mode="paper").sum() / C["u0"] - 1)
    gb_i, gbl_i, cw_i, cwl_i = passing_claims(coef, strict=False)
    brk(row, "cloud_wake_change_Km05", cloud_wake_change(0.5, coef))
    for name, x in (("gamma_b_claim_worst", gb_i), ("gamma_b_claim_Km_limit", gbl_i),
                    ("cloud_wake_claim_worst", cw_i), ("cloud_wake_claim_Km_limit", cwl_i)):
        brk(row, name, x)
    for mode, lo, hi in (("balance", "extension_min_change", "extension_max_change"),
                         ("paper", "extension_paper_ve_min_change",
                          "extension_paper_ve_max_change")):
        try:
            chg = [extended_exact(km, h, mode)["c_exit"] / np.exp(-Kf_closed(km, h)) - 1
                   for km in KM_LIST]
        except ValueError as err:        # the flow pattern itself changed: caught
            print(f"{row}, {mode}: {err}; velocities {np.round(velocities(h, ve_mode=mode), 2)}")
            chg = [np.nan]
        brk(row, lo, min(chg))
        brk(row, hi, max(chg))
        chg = chg if len(chg) == len(KM_LIST) else [np.nan] * len(KM_LIST)
        if mode == "balance":
            brk(row, "extension_exact_change_Km4", chg[IK4])
            brk(row, "extension_exact_change_Km8", chg[IK8])
        else:
            brk(row, "extension_paper_exact_change_Km8", chg[IK8])
    brk(row, "rest_change_Km05", rest_change(0.5, h))
    brk(row, "rest_change_Km4", rest_change(4.0, h))
    brk(row, "rest_change_Km8", rest_change(8.0, h))
    brk(row, "eq54_all_gas_in_bubbles_change_Km05", eq54_stream_change(0.5, h))
    brk(row, "eq54_all_gas_in_bubbles_change_Km8", eq54_stream_change(8.0, h))
    try:
        fed = [fed_change(km, h, "paper") for km in KM_LIST]
    except ValueError:                   # the flow pattern itself changed: caught above
        fed = [np.nan]
    brk(row, "extension_paper_ve_fed_min_change", min(fed))
    brk(row, "extension_paper_ve_fed_max_change", max(fed))
    eqd = equivalent_db(coef, strict=False)
    brk(row, "equivalent_db_min", np.min(eqd))
    brk(row, "equivalent_db_max", np.max(eqd))
    brk(row, "equivalent_db_Km2", eqd[list(KM_LIST).index(2.0)])
    mb_i = max(abs(BubblingBed(h, n).solve(km).mass_balance_dev())
               for n in (200, N_REP) for km in KM_LIST)
    IDENTITY_STILL.append((row, eq57_dev(h) <= 1e-14, mb_i <= 1e-10,
                           ceiling_u0_spread(lambda **p: hydrodynamics(**p, coef=coef))[0] <= 1e-14))

# formula defects
row = "K_bc x 1.1 in the cloud row only (kbc_asym)"
brk(row, "mass_balance_dev", worst_balance(ns=(200, N_REP), kbc_asym=1.1))
_, rows_a = frozen_metrics(kbc_asym=1.1)
brk(row, "distributed_vs_eq54_n1600", max(r[2][-1] for r in rows_a))
brk(row, "distributed_vs_eq54_richardson", max(r[4] for r in rows_a))
_o, err_a, rich_a, _f = ext_metrics(ext_ladder(kbc_asym=1.1))
brk(row, "extension_pymrm_vs_exact_n1600", err_a)
brk(row, "extension_pymrm_change_Km4_n1600", pymrm_change("balance", 4.0, kbc_asym=1.1))
brk(row, "extension_pymrm_change_Km8_n1600", pymrm_change("balance", 8.0, kbc_asym=1.1))
brk(row, "extension_paper_pymrm_change_Km8_n1600", pymrm_change("paper", 8.0, kbc_asym=1.1))
brk(row, "extension_richardson_vs_exact", rich_a)
brk("emulsion velocity from eqs. 5 and 7, sum != u_0 (ve_mode)", "mass_balance_dev",
    worst_balance(ns=(200, N_REP), ve_mode="paper"))
row = "unconverted fraction divided by the exit flow instead of the feed (flow)"
for _nm, _f in (("extension_paper_ve_fed_min_change", min), ("extension_paper_ve_fed_max_change", max)):
    brk(row, _nm, _f(fed_change(km, hC, "paper", flow="exit") for km in KM_LIST))
row = "bubble stream u_0 - u_mf instead of u_0 in equation 54 (stream)"
brk(row, "eq54_all_gas_in_bubbles_change_Km05", eq54_stream_change(0.5, stream=hC["u0"] - hC["umf"]))
brk(row, "eq54_all_gas_in_bubbles_change_Km8", eq54_stream_change(8.0, stream=hC["u0"] - hC["umf"]))
brk("K_m = 10 instead of 1e5 for the feed dilution (Km)", "feed_dilution_Cin_large_Km",
    feed_dilution(hC, Km=10.0))
row = "K_bc x 1.1 in the cloud row only, emulsion at rest (kbc_asym)"
brk(row, "rest_change_Km05", rest_change(0.5, kbc_asym=1.1))
brk(row, "rest_change_Km4", rest_change(4.0, kbc_asym=1.1))
brk(row, "rest_change_Km8", rest_change(8.0, kbc_asym=1.1))
row = "zero-gradient outlets, exit read from the last cells (outlet)"
brk(row, "mass_balance_dev", worst_balance(ns=(200, N_REP), outlet="zero_gradient"))
brk(row, "frozen_vs_backward_euler", frozen_metrics(outlet="zero_gradient")[0])
row = "K_bc x 1.1 in the cloud row only, zero-gradient outlets (kbc_asym, outlet)"
brk(row, "mass_balance_zero_gradient_n2000", zero_gradient_gap(kbc_asym=1.1))
brk("emulsion velocity from eqs. 5 and 7, zero-gradient outlets (ve_mode, outlet)",
    "mass_balance_zero_gradient_n2000", zero_gradient_gap(ve_mode="paper"))
h_ge = {**hC, "ge": hC["ge"] * 1.10}
row = "gamma_e x 1.10, off eq. 15's closure (parameter set)"
brk(row, "eq57_limit_dev", eq57_dev(h_ge))
brk(row, "eq49_excess_over_eq57", Kf_over_Km(0.0, h_ge) - 1)
h_sw = {**hC, "gc": hC["ge"], "ge": hC["gc"]}
brk("gamma_c and gamma_e swapped (parameter set)", "eq57_limit_dev", eq57_dev(h_sw))
brk("K_bc x (u_0/13.2)^0.1 (parameter set)", "ceiling_u0_spread",
    ceiling_u0_spread(lambda **p: (lambda h: {**h, "Kbc": h["Kbc"] * (p["u0"] / 13.2) ** 0.1})(
        hydrodynamics(**p)))[0])
brk("backmix scan stopped at K_m = 50 (hi)", "backmix_crossings_found", crossings_found(50.0))
row = f"finest rung solved on n = {NS_EXT[-2]} again (cap)"
ord_s, _e, _r, fl_s = ext_metrics(ext_ladder(cap=NS_EXT[-2]))
brk(row, "extension_order_worst_dev", np.max(np.abs(ord_s - 1)))   # equal rungs: 0/0, nan
brk(row, "extension_finest_over_roundoff", fl_s)
N_SHORT_EXT = 3 * NS_EXT[-1] // 4      # the finest rung refined by 1.5 while labelled 2
ord_t = ext_metrics(ext_ladder(finest=N_SHORT_EXT))[0]
brk(f"finest rung solved on n = {N_SHORT_EXT} but labelled n = {NS_EXT[-1]} (finest)",
    "extension_order_worst_dev", np.max(np.abs(ord_t - 1)))
row = f"frozen ladder with its finest rung on n = {NS_FROZEN[-2]} again (cap)"
_g, rows_s = frozen_metrics(cap=NS_FROZEN[-2])
orders_s = np.concatenate([r[3] for r in rows_s])
brk(row, "frozen_order_worst_dev", np.max(np.abs(orders_s - 1)))
brk(row, "frozen_finest_over_roundoff", min(r[5] for r in rows_s))
brk("eigenmodes left unscaled, exp(lam z) for every mode (scaled)", "exact_route_condition",
    max(extended_exact(km, hC, m, scaled=False)["cond"] for km in KM_LIST
        for m in ("balance", "paper")))

blind = sum(all(r[1:]) for r in IDENTITY_STILL)
print(f"Coefficient injections under which all three identities stay inside their bounds: "
      f"{blind} of {len(IDENTITY_STILL)}")
claims.exact("identities_blind_to_coefficients", blind, structural=True,
             note="the identities hold for any coefficient values; that is what this counts")

print(f"\n{'injected defect':<64} {'claim':<32} {'clean':>11} {'broken':>11}  caught")
for row, metric, clean, broken, caught in BREAK:
    if claims.metrics[metric]["kind"] == "bound":
        shown = f"(here {clean:.2g})"
        br = (f"(here {float(broken):.0e})" if abs(float(broken)) < 1e-12
              else f"{float(broken):.3g}")
    else:
        shown, br = f"{float(clean):11.5g}", f"{float(broken):11.5g}"
    print(f"{row[:64]:<64} {metric[:32]:<32} {shown:>11} {br:>11}  {'yes' if caught else 'NO'}")
_caught = {mt for _, mt, _, _, c in BREAK if c}
_open = sorted(k for k in claims.metrics if k not in _caught and not claims.metrics[k].get("structural"))
print(f"\n{len(BREAK)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least "
      f"one row; open: {', '.join(_open) or 'none'}")
print("rows that do not fail their claim: "
      + ("; ".join(f"{r} -> {mt}" for r, mt, _, _, c in BREAK if not c) or "none"))

# %% [markdown]
# **What the table shows.** The appendix comparisons fail on every transcription
# defect; the three identities stay inside their bounds under every one of them
# (the count above) and fail only on the formula defects. The swap of $\gamma_c$
# and $\gamma_e$ is the row the $K_r \to 0$ limit does not catch: only their sum
# survives the limit. The reactant balance closes to round-off only because the
# outlets carry the face values the operator transports: with zero-gradient
# outlets and the exit read from the last cells it does not close, and the frozen
# solve is no longer the backward-Euler product. That miss is a reading error at the
# outlet, not a discretisation error of the interior.
#
# ## What pymrm adds
#
# **Not a solver for the published model.** Equations 49, 50 and 54 are a continued
# fraction and an exponential; they need numpy and nothing else. What the
# reimplementation buys is that the three appendices become an executable
# regression test: appendix C's intermediates reproduced to 0.46 %, appendix A's
# chain to 0.57 %, and appendix B only when its printed 8.70 is used, which
# localises a slip in the printed arithmetic.
#
# **The fast-reaction limit, evaluated.** The paper's equation 55 gives
# $\mathcal{K}_f$ for very fast reaction; with $\gamma_b = 0$ it is $K_{bc}L_f/u_b$. For
# the appendix C bed that is 99.13 % conversion, 94.53 % at $d_b$ = 5 cm and 81.40 %
# at 7 cm, and $u_0$ cancels at a fixed bubble size. The page adds these numbers and
# the rate groups at which solids in the bubbles carry the bed past them, not the
# expression. The limit belongs to equation 54, with bubble gas as the only exit gas:
# the distributed model below, also with $\gamma_b = 0$, passes 99.13 % at
# $\mathcal{K}_m$ = 195: its exit gas is bubble gas mixed with cloud gas, and its feed
# is diluted with recycled emulsion gas. The bubble gas alone passes it at
# $\mathcal{K}_m$ = 595.

# %%
from IPython.display import Markdown, display
display(Markdown(
    f"**The convection the paper neglects.** Putting it back (bubble gas up at "
    f"$u_0-u_{{mf}}$, cloud-and-wake gas up with the bubble, emulsion gas taking the "
    f"rest, which is downward here, with the recirculation loop of the paper's "
    f"figure 6) raises the unconverted fraction of the appendix C bed "
    f"($u_0$ = {hC['u0']:.1f} cm/s, $d_b$ = {hC['db']:.1f} cm) by {100 * ch_b.min():.1f} % "
    f"to {100 * ch_b.max():.1f} % for $\\mathcal{{K}}_m$ = {KM_LIST[0]:g} to {KM_LIST[-1]:g}; "
    f"with $d_b$ = 5.0 cm at the same $u_0$ the change is "
    f"{100 * extension_change_db50(1.0):+.1f} % at $\\mathcal{{K}}_m$ = 1 and "
    f"{100 * extension_change_db50(8.0):+.1f} % at 8.\n\n"
    f"For the {hC['db']:.1f} cm bubbles the fraction also rises without recycled emulsion "
    f"gas. With the emulsion at rest, no recycle, {hC['u0'] - hC['umf']:.1f} cm/s in "
    f"the bubbles and {hC['umf']:.1f} instead of {V_CW:.1f} cm/s through cloud and wake, the "
    f"rise is {100 * rest_05:.1f} % at $\\mathcal{{K}}_m$ = 0.5, {100 * rest_4:.1f} % at 4 and "
    f"{100 * rest_8:.1f} % at 8, against {100 * ch_b[0]:.1f}, {100 * ch_b[IK4]:.1f} and "
    f"{100 * ch_b[IK8]:.1f} %. At "
    f"$\\mathcal{{K}}_m = 0.5$ the size of the rise is close to that of a change in "
    f"equation 54: it gives all the catalyst to the bubble gas, "
    f"{hC['u0'] - hC['umf']:.1f} of the {hC['u0']:.1f} cm/s, and with {hC['u0']:.1f} cm/s "
    f"in the bubble stream it lies {100 * stream_05:.1f} % higher (at 8 that change is "
    f"{100 * stream_8:.1f} %, far more than the rise). The cloud-wake gas in the "
    f"exit stream works the other way: at $\\mathcal{{K}}_m = 0.5$ it alone changes the "
    f"unconverted fraction by {100 * cw_05:.1f} % (claim 2 of section 8).\n\n"
    f"With the emulsion velocity of equations 5 and 7 the three flows add up to "
    f"{100 * flows_excess:.1f} % more than $u_0$, and the extra gas carries no reactant, so the exit "
    f"concentration is not the unconverted fraction. The exit concentration lies {100 * ch_p.min():.2f} % to "
    f"{100 * ch_p.max():.1f} % above equation 54. The fraction of the fed reactant that "
    f"leaves unconverted lies {100 * fed_p.min():.1f} % to {100 * fed_p.max():.1f} % above it.\n\n"
    f"The change is not a correction to the paper. It is the size of the assumption, set "
    f"against the one parameter the authors fitted: equation 54 reproduces the extended "
    f"exit at $d_b$ = {EQ_DB[list(KM_LIST).index(2.0)]:.2f} cm for $\\mathcal{{K}}_m = 2$, but the "
    f"bubble size it needs runs from {EQ_DB.max():.2f} cm at $\\mathcal{{K}}_m = 0.5$ down to "
    f"{EQ_DB.min():.2f} cm at $\\mathcal{{K}}_m = 8$. A fitted bubble size absorbs the extension "
    f"at one rate constant, not over the whole of figure 9."))

# %% [markdown]
# **What the pymrm solve adds to those numbers.** They are linear ODEs, and the
# eigenmode solution gives them exactly. The reported values are the exact ones, except
# the runs with the emulsion at rest, which are extrapolated from 800 and 1600 cells.
# The finite-volume model reproduces them at first order with the error measured
# (Validation, check 7), it closes the reactant balance to round-off, and it is the
# part that carries over to a rate law that is not first order, where no eigenmodes
# exist. There the same
# `(n, 3)` layout and operators stand, with `newton` and `NumJac` on the last axis
# for a pointwise rate.
#
# ## Reuse
#
# ```python
# from model import hydrodynamics, Kf_closed, BubblingBed, extended_exact
#
# h = hydrodynamics(u0=13.2, umf=2.1, emf=0.50, em=0.45, Lm=34.0,
#                   db=3.7, alpha=0.47, D=0.204)
# X = 1 - np.exp(-Kf_closed(2.0, h))           # the published model, eq. 54
# s = BubblingBed(h, n=1600).solve(2.0)        # with the convection put back
# s.c_exit, extended_exact(2.0, h)["c_exit"]   # pymrm and the exact route
# ```
#
# `extended_exact` needs downward emulsion gas and raises an error otherwise, as at
# the lowest velocity of figure 9, 6.6 cm/s; `BubblingBed` handles both directions.
#
# **What transfers.** `hydrodynamics` gives the flow quantities of equation 49 for a
# first-order gas-phase reaction on the solids, with $K_r$ per volume of solids. It checks nothing: use it only where
# $u_{br} > u_{mf}/\varepsilon_{mf}$ and the returned `ge` is positive. The paper's
# appendix B bed fails the first condition, and the appendix C bed fails the second
# above $u_0 \approx$ 56 cm/s. Give it `gamma_b` when the reaction is fast. For mass
# transfer use equation 26a, which `model.py` does not contain: put
# $B_d = 6\mathfrak{D}(\mathrm{Sh}^*)_{mf}/(y\varphi_s d_p^2)$ (equation 26b) for $K_r$,
# and $\gamma_b B_d (\mathrm{Sh}^*)_t/(\mathrm{Sh}^*)_{mf}$ for the bubble term.
# $(\mathrm{Sh}^*)_t$ is equation 1 at the terminal velocity and $(\mathrm{Sh}^*)_{mf}$
# equation 1 at the slip velocity of minimum fluidization, $u_{mf}/\varepsilon_{mf}$. The
# appendix A bed has a negative `ge` above about 13 to 15 cm/s ($\alpha$ = 0.47 to 0.25);
# use equation 27 there. For heat
# transfer $H_{bc}/(\rho_g C_{pg})$ takes the place of $K_{bc}$ (equations 11 and 37);
# `hydrodynamics` returns it as `Kbc` when `D` is the thermal diffusivity
# $k_g/(\rho_g C_{pg})$.
# `BubblingBed` is the pattern for any set of streams that move in opposite
# directions and are joined at the ends: one upwind operator per stream with its
# own inlet and `{"outflow": True}` outlet, the end mixing as extra unknowns through
# `shapes_d`, one sparse solve.
#
# **What does not.** $d_b$ is fitted, not predicted. The paper is explicit that
# relating its "effective bubble size" to bubbles anyone has measured is unfinished
# business; do not read $d_b$ = 3.7 cm as a physical diameter. The continued
# fraction and the eigenmode solution are first order only: equations 48a–c are
# linear in $C_A$. The distributed solve is not, once its linear solve is replaced
# by `newton` with the rate as a pointwise source.
#
# **Where else this structure appears.** A fast, catalyst-poor channel exchanging
# with a slow, catalyst-rich one is the same `S7` problem as the large/small bubble
# split in `F2.3`. The cloud of equation 9 and the `4.5` of equation 10 are derived on
# `E1.2`, which takes $u_{br}$ as given. `E1.1` works out how much bubble gas the
# two-phase split behind $\delta$ overstates if bubbling starts above $u_{mf}$; it does
# not test the split.

# %%
# Numbers stated in the Markdown cells, each checked against its claim.
PROSE = [("99.1 %", "ceiling_conversion_db37"), ("372", "limit_passed_Km_gb001"),
         ("109", "limit_passed_Km_gb01"), ("96.5 %", "ceiling_conversion_db70_Lm68"),
         ("195", "distributed_passes_limit_Km"), ("595", "distributed_bubble_passes_limit_Km"), ("56", "gamma_e_zero_u0"),
         ("0.46 %", "appendixC_max_dev"), ("0.57 %", "appendixA_max_dev"),
         ("8.70", None), ("99.13 %", "ceiling_conversion_db37"),
         ("94.53 %", "ceiling_conversion_db50"), ("94.5 %", "ceiling_conversion_db50"), ("81.40 %", "ceiling_conversion_db70")]
for _lit, _name in PROSE:
    if _name is None:
        assert float(_lit) == printed("B", "one_minus_ef_times_ub")   # a CSV value
        continue
    claims.says(_lit, _name)
print(f"{sum(n is not None for _, n in PROSE)} prose literals checked against claims; "
      f"{len(claims.metrics)} claims, {len(BREAK)} break rows")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

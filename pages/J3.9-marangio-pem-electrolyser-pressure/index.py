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
# title: "Marangio, Santarelli and Cali (2009): the pressure penalty of a PEM water electrolyser"
# description: "A 12-cell PEM electrolyser with up to 7 MPa at the cathode: at 1 A/cm2, with undiluted hydrogen and a near-atmospheric anode, most of the reported voltage penalty is not the Nernst term, and the one measured curve at 7 MPa that the paper shows does not identify the loss that carries it. A water balance over the membrane, with liquid water at the anode face and no water supply at the cathode, keeps the membrane fully wet while water leaves at the cathode. With the printed permeability, viscosity and drag, and with a membrane of 254 µm and an anode at 0.1 MPa (both chosen here), that is so at 1 MPa above 0.39 A/cm2, but nowhere in the 7 MPa test at 40 °C."
# categories: [sec:J, struct:S3, struct:S10, tier:T2, data:tier4]
# date: 2026-12-22
# ---
#
# # Marangio, Santarelli and Cali (2009): the pressure penalty of a PEM water electrolyser
#
# **Catalog ID:** `J3.9` · **Structures:** `S3`, `S10` · **Tier:** T2
#
# A water electrolyser with a proton-exchange membrane can deliver hydrogen at high pressure while the water
# side stays near atmospheric pressure. The cell then needs a higher voltage. This page asks what that extra
# voltage consists of: how much is thermodynamic, in which loss the paper's own fits put the rest, whether
# the measured curves can tell, and whether drying of the membrane can explain it.
#
# **At 1 A/cm², raising the hydrogen side (cathode) of the 12-cell electrolyser stack of Marangio, Santarelli and
# Cali (2009) from 1 to 7 MPa raises the voltage per cell by 130 mV at 40 °C and 100 mV at 55 °C on the paper's
# fitted curves, and most of that is not thermodynamic: the Nernst term is 26 and 28 mV if water does not dilute the
# hydrogen and the anode stays near atmospheric pressure.** In those fitted curves the ohmic loss leads at 40 °C and
# the cathode loss at 55 °C, the latter only because of one test, at 1 MPa. The one measured curve at 7 MPa that the
# paper shows (40 °C) does not settle which loss carries the rest: the paper shows no measured curve at 40 °C and a
# lower pressure to compare it with, and whether a fit finds a cathode loss in it depends on which of its end points
# are used. Drying of the membrane is neither shown nor
# excluded: in the page's water balance, with liquid water at the anode face, it adds no voltage while water leaves
# at the cathode, but with the permeability that the paper takes from the literature, pressure would push water back
# faster than the current drags it to the cathode, throughout that 7 MPa test.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.28.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.9-marangio-pem-electrolyser-pressure"  # equals the page directory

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
# Imports. pymrm (in model.py) solves the membrane water balance; the curve fits are numpy and scipy.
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


def say(text, **v):
    """Prose whose numbers are written by code (``<<name:format>>``), so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Making hydrogen at pressure in the electrolyser itself saves a compressor. The price is a higher cell
# voltage. Part of it is thermodynamic: the Nernst equation adds $(RT/2F)\ln(p_2/p_1)$ when the hydrogen
# pressure rises from $p_1$ to $p_2$. Per mole of hydrogen that part equals the work of an ideal isothermal
# compressor.
#
# Marangio, Santarelli and Cali tested a stack of 12 cells of 160 cm² with "unbalanced pressure across the
# membrane" (p. 1143): the anode chambers almost atmospheric, the cathode chambers at 1 to 7 MPa. They fitted a
# zero-dimensional voltage expression to each of 21 tests (40, 48 and 55 °C, seven pressures) and read the
# proton diffusivity of the membrane and the cathode exchange current density from the fits.
#
# Several observations below start from remarks in the paper: the fit misses at low current (p. 1156); the
# effect of the cathode pressure on the charge transfer is "not monotone and needs further investigation" and the
# pressure effect on the proton diffusivity is "less obvious" (p. 1158), although this diffusivity "decreases with increasing
# pressure" with some exceptions at low pressure (p. 1157); the paper expects a higher voltage because the cathode pressure
# "opposes the movement of the H+ ions", and names slower charge transfer under counter-pressure as one of two opposite
# effects at the cathode (p. 1157); the membrane is taken as fully hydrated (p. 1152); a numerical model should replace
# the "analytical 0D model" (p. 1158). So the paper itself points to an ohmic part of the penalty and leaves a cathode part open; the page puts
# numbers on these remarks.

# %% [markdown]
# ## The published model
#
# **Cell voltage (Eq. 65, p. 1155).** Per unit area, with $i$ in A/cm²:
#
# $$V = K_1 + \frac{RT}{\alpha_{an}F}\,\mathrm{arcsinh}\frac{i}{2 i_{0,an}}
#   + \frac{RT}{\alpha_{cat}F}\,\mathrm{arcsinh}\frac{i}{2 i_{0,cat}} + r\,i .$$
#
# $K_1 = E + \\eta_{diff}$ is a constant in each fit, $\alpha_{an} = 2$ and $\alpha_{cat} = 0.5$ (p. 1146). The paper
# fitted two constants per test: $i_{0,cat}$ and $r$, which it reads as the proton diffusivity $D_{H^+}$
# (p. 1155); in the paper $r$ also contains the resistances of the electrodes and plates,
# $r/A = K_6 = R_{eq,an} + R_{eq,cat} + \delta_m/(A\sigma_m)$ with $A$ the cell area. The anode constant is "the value which allowed the best experimental data fitting" (p. 1146); it
# is not printed.
#
# **Pressure term (Eqs. 2 and 4, p. 1145).** $\Delta E = (RT/2F)\ln(p_2/p_1)$ for the hydrogen side.
#
# **Membrane (Eqs. 60 to 63, p. 1152).** $\eta_{ohm,m} = \delta_m i/\sigma_m$ (Eq. 61) with
# $\sigma_m = F^2 C_{H^+}D_{H^+}/(RT)$ (Eq. 62). A second law makes it depend on the water content $\lambda$
# (Eq. 63): $\sigma_m = (0.005139\lambda - 0.00326)\exp[1268(1/303 - 1/T)]$ in S/cm. Equation 60 has a
# pressure term that Eq. 61 drops, after a comparison in Fig. 12.
#
# **Water (Eqs. 19 to 24, p. 1147).** Net water flux to the cathode = diffusion + electro-osmotic drag
# ($n_d i/F$) − Darcy back flow ($K_{darcy}\,\rho\,\Delta P/(\mu\,\delta_m M_w)$). All water that crosses the
# membrane leaves the cathode chamber (Eq. 21): the cathode has no water feed.
#
# **Written locally (this page).** With $w = \lambda/\lambda_0$ and $\zeta = z/\delta_m$ from the anode, and
# fluxes scaled with $C_0D_w/\delta_m$ ($C_0 = \rho/M_w$):
#
# $$N = Pe_{eo}\,w^p - Pe_{pe}\,w^m - \frac{dw}{d\zeta},\qquad \frac{dN}{d\zeta} = 0,\qquad w(0) = 1,
#   \qquad \min\left(N,\,1 - w(1)\right) = 0 .$$
#
# The last condition is Eq. 21 as an algebraic row: water may leave at the cathode ($N > 0$, liquid at the face, $w = 1$)
# but it cannot enter; if the back flow wins, $N = 0$ and the cathode side dries. The exponents $(p, m)$ say
# how drag and Darcy flow depend on the water content: (0, 0) is the paper's form, (1, 1), (1, 0) and
# (0, 1) are alternatives. The membrane resistance is $R_m = \delta_m\int_0^1 d\zeta/\sigma_m(\lambda_0 w)$ with Eq. 63.
#
# **Two states follow.** If drag exceeds back flow, $w = 1$ everywhere solves the balance for *every* pair of laws
# that depend on $w$ only and equal 1 at $w = 1$. With the anode face at $w = 1$ the resistance then depends on neither
# current nor pressure. The same holds if liquid water always touches the cathode face; the paper itself takes "liquid form" in the
# channels for its water concentrations (Eq. 33, p. 1148). If back flow exceeds drag and no water can enter,
# the profile falls towards the cathode, with a closed form for each of the four pairs ($q = Pe_{pe} - Pe_{eo}$):
#
# | laws $(p, m)$ | $w(\zeta)$ |
# |---|---|
# | (1, 1) | $e^{-q\zeta}$ |
# | (0, 0) | $1 - q\zeta$ |
# | (1, 0) | $u + (1-u)e^{Pe_{eo}\zeta}$, $u = Pe_{pe}/Pe_{eo}$ |
# | (0, 1) | $u + (1-u)e^{-Pe_{pe}\zeta}$, $u = Pe_{eo}/Pe_{pe}$ |
#
# **Misprints in the equations used here.** Eq. 2 has the wrong sign for electrolysis. Eq. 22 has diffusion
# from cathode to anode when the cathode is drier, against the text above it. Eq. 24 lacks $\Delta P/\delta_m$,
# which its units need and Eq. 60 contains. Eq. 60 prints $K_{texte}$ for the electric permeability $K_e$ of the
# symbol list (R5 scores this). Eq. 64 prints $\eta_{act,an}$ twice; one is $\eta_{act,cat}$. $K_2$ and $K_4$ below Eq. 65
# lack $F$. In Fig. 22 the labels of the 40 °C curves for 6 and 7 MPa are swapped (R3). Eqs. 7 and 8 with Table 1
# contain no formation terms and do not give a reversible voltage (R1), so Fig. 1 is not redrawn; the page needs its pressure term only.
#
# **The pressure in Fig. 1.** Fig. 1 varies one pressure of the cell, without naming a side; this page uses $RT/2F$ per unit of $\ln p$
# because only the hydrogen pressure rises in the tests. By the page's reading the surface of Fig. 1 rises with about $RT/4F$
# (at 353 and 274 K, within a reading error of about 5 %), as Eq. 4 gives when all three partial pressures rise in the same ratio.

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** $C_{H^+}$ 1000 mol/m³, $D_w$ 1.28e-10 m²/s, $K_{darcy}$ 1.58e-18 m², $K_e$ 1.13e-19 m², $n_d$ 7,
# $\rho$ 1000 kg/m³, $\mu$ 1.1e-3 Pa s, $F$ 96485 C/mol (p. 1144). $K_{darcy}$ and $D_w$ are
# literature values (p. 1147). $K_{darcy}$ comes from Bernardi and Verbrugge (1991, Table 3), who list it for Nafion 117 at 80 °C (credited there to Fales et al., 1986); the
# paper reports no measurement of it on its own membrane. The paper lists 0.27 as a literature value of $n_d$ and
# uses 7 because "a huge amount of water was transported to the cathodic side" (p. 1147); it does not say at
# which pressure this was seen.
#
# **Not printed:** the membrane thickness (only "Nafion 110", p. 1152), the anode exchange current density
# used, $K_1$, the anode pressure of the tests ("almost atmospheric", p. 1143; Table 4 gives 0 to 3.5 bar as the recommended range
# of the stack; it also recommends 0 to 35 bar at the cathode and 50 to 60 °C, so the tests above 3.5 MPa and those at 40 and 48 °C lie outside it), and any table of measured voltages or fitted constants.
#
# **CHOSEN by the page:** $\delta_m$ = 254 µm, the nominal 10 mil of Nafion 110 (typed in, no data sheet was read; R2
# supports it); anode at 0.1 MPa, so $\Delta P$ = 6.9 MPa in the 7 MPa tests; $\lambda_0$ = 22 for a membrane in liquid
# water, with 14 and 25 (the ends of the paper's range, p. 1152) beside it; $M_w$ = 0.018 kg/mol; the local laws and the cathode row; the
# anode face at $w$ = 1 (liquid water, Eq. 33), where the drop of the water concentration over the anode electrode (Eq. 28) is left out; the
# lower limit 0.03 A/cm² of the refits and the 0.25 A/cm² bound of the low-current group, and the upper limit 1.2 A/cm² where the last two points of test B are left out; a fall of the reversible voltage of 0.846 mV/K
# (163.3 J/(mol K) over $2F$, typed in as a standard value). **The verdict thresholds were fixed before this page was run, but with the
# results of a separate planning calculation known.** Thresholds added later are named where they are used.
#
# **Left out:** gas crossover, Faraday efficiency, heat, transients, and liquid held up in the cathode chamber.

# %%
C0 = M.C0
print(f"delta_m {C0.dm * 1e6:g} um, lambda0 {C0.lam0:g}, dP {C0.dP_low / 1e6:g} and {C0.dP_high / 1e6:g} MPa (CHOSEN)")
print(f"K_darcy {C0.K_darcy:g} m2, K_e {C0.K_e:g} m2, n_d {C0.nd:g}, D_w {C0.Dw:g} m2/s, C_H+ {C0.C_H:g} mol/m3 (printed)")
print(f"diffusion scale of the water flux C0 Dw/delta_m = {M.diffusion_scale(C0):.5f} mol/(m2 s)")
print(f"at 1 A/cm2 and {C0.dP_high / 1e6:g} MPa: Pe_eo = {M.peclet_drag(C0, 1.0):.2f}, Pe_pe = {M.peclet_darcy(C0, C0.K_darcy, C0.dP_high):.2f}")

# %% [markdown]
# ## The data
#
# The paper prints four results as numbers, all at 1 A/cm² (p. 1157): 40 to 55 °C lowers the voltage by 70 mV at
# 1 MPa and 100 mV at 7 MPa; 1 to 7 MPa raises it by 130 mV at 40 °C and 100 mV at 55 °C. **Everything else here is
# DIGITISED** (tier 4) from the line art of the figures, with a reading error of about 0.5 mV (about 1 mV for Fig. 22).
#
# Of the paper's 23 figures, **Fig. 19 alone shows measured points**, for two of the 21 tests: test A (55 °C, 1 MPa)
# and test B (40 °C, 7 MPa), 18 points each. Figs. 20 and 21 show the fitted constants, Figs. 22 and 23 fitted curves
# without points, Figs. 1 to 3 and 12 to 15 model curves; the others are drawings and photographs. The
# result on the measured points (R4) therefore cannot be scored on the other 19 tests.
#
# Figs. 2, 3, 14 and 15 are not used: their conditions are not printed. One row of a table in Carmo et al. (2013) is
# used in R2, typed in below.

# %%
NAMES = dict(fits="drawn-fits", grid="fig22-23", ends="curve-ends", points="fig19", markers="fig19-model",
             par="fig20-21", sigma="fig13", model="model-figs")
DATA = {k: load_data(f"marangio-2009-{v}.csv", page=PAGE) for k, v in NAMES.items()}
for v in NAMES.values():
    print(f"{v:<12} {len(load_data(f'marangio-2009-{v}.csv', page=PAGE)):5d} rows  {load_meta(f'marangio-2009-{v}.csv', page=PAGE)['title']}")
print(cite_data(load_meta("marangio-2009-fig19.csv", page=PAGE)))
print("Carmo et al. (2013), Table 6, p. 4922, row 'Marangio et al.': i0,an 1.0e-7, i0,cat 1.0e-3 A/cm2")
_p, _m = DATA["points"], DATA["markers"]
_d = 1e3 * np.abs(_p.V_fit.to_numpy() - _m.V_model.to_numpy())[_p.i_A_cm2.to_numpy() > 0.03]
print(f"Fig. 19: the paper's model markers lie on its drawn curves, largest gap {_d.max():.2f} mV above 0.03 A/cm2")
_f13 = DATA["sigma"]
_e63 = _f13[_f13.curve.str.startswith("Eq63")]
_calc = [M.sigma_lambda(C0, q.lam, 273.15 + float(q.curve[5:7])) for q in _e63.rename(columns={"lambda": "lam"}).itertuples()]
print(f"Fig. 13: Eq. 63 as printed gives its {len(_calc)} readings within {100 * np.max(np.abs(np.array(_calc) / _e63.sigma_S_cm - 1)):.2f} %")

# %% [markdown]
# ## PyMRM implementation
#
# **What pymrm does here is the resolved membrane.** The Nernst comparison is arithmetic, and the inversion of the drawn
# curves and the refits of the measured points are NumPy and SciPy (`numpy.linalg.lstsq` with a bounded
# search in $\ln i_{0,cat}$).
#
# `Membrane` in `model.py` discretises the water balance on uniform cells:
#
# - `construct_grad` with a Dirichlet value at both faces. The cathode value $w_c$ is an unknown, so it enters
#   through `shapes_d`: the gradient matrices are assembled once and stay constant;
# - `interp_cntr_to_stagg` for the face values in the drag and Darcy terms, `construct_div` (`nu=0`) for the balance;
# - `NumJac((n, 1), axes_diagonals=[0])` for the drag and Darcy terms, whose face values read
#   neighbouring cells; diffusion enters the Jacobian through the constant matrix;
# - one extra row, $\min(N_c, 1 - w_c) = 0$, which `newton` solves together with the profile. A second border adds
#   $Pe_{pe}$ as an unknown and prescribes $w_c$: one solve gives the permeability at which the cathode face dries.
#
# The closed forms above are the second route. Every row of the check table (another script, no pymrm) must agree within its
# tolerance before the first result.

# %%
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _s
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(C0, B), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
JAC = M.jacobian_errors(C0)
assert max(JAC.values()) < 1e-6
print("Jacobian against central differences (flat, starved and bordered systems): relative error below 1e-6 "
      f"(here {max(JAC.values()):.1e})")
assert B["c2_worst_mV"] < 5 and B["c3_rms_max_mV"] < 1 and max(B["c8_ratio_A"], B["c8_ratio_B"]) < 0.8, "stop rule"

# %% [markdown]
# ## Results
#
# ### What the message rests on

# %%
OP = B["open"]
S = B["split"]
assert B["c15_ratio"] > 1 and min(q["excluded"] for q in B["perm"].values()) >= 1
say("- **More than half of the penalty is not thermodynamic**, provided that water does not dilute the hydrogen and that the anode stays near atmospheric pressure: the Nernst share is then "
    "<<s4:.0f>> and <<s5:.0f>> % (40 and 55 °C). If both sides rose in pressure it would be <<t4:.0f>> and <<t5:.0f>> %, still less than half. If the hydrogen mole fraction rose from its Eq. 37 value with the drag water counted at 1 MPa to 1 at 7 MPa, it would be "
    "<<d4:.0f>> and <<d5:.0f>> %, and the statement would fail at 55 °C (R1).\n"
    "- **Which loss leads at 55 °C depends on the reference.** From 1 to 7 MPa the ohmic loss carries <<r4:.0f>> mV at 40 °C and the cathode loss <<c5:.0f>> mV at 55 °C; counted from 2 MPa the ohmic loss leads at both temperatures (R3).\n"
    "- **On the measured points** of the 40 °C, 7 MPa test above 0.03 A/cm², with two free constants each, a fit without a cathode loss misses by <<b:.0f>> mV and one with it by <<a:.0f>> mV; the fit without it has a free constant voltage or anode constant instead. "
    "Both fits are poor. With equal weights one point near zero current reverses the order; with weights from the drawn bars it does not. Without the last two points, which have the same voltage, a fit with a third free constant finds a cathode loss, although the two-constant comparison still favours none (R4).\n"
    "- **If the cathode side got no water back,** the printed permeability would cost more voltage than was measured, at least at low current (R6).",
    s4=100 * B["share_40"], s5=100 * B["share_55"], t4=100 * B["both_sides_share_40"], t5=100 * B["both_sides_share_55"],
    d4=100 * B["diluted_share_40"], d5=100 * B["diluted_share_55"], r4=S["10", 40]["ohmic"], c5=S["10", 55]["cathode"],
    a=B["rms_cat_B_mV"], b=B["rms_noc_B_mV"])

# %% [markdown]
# ### R1. The printed penalty against the Nernst term

# %%
say("| 1 to 7 MPa, 1 A/cm² | 40 °C | 55 °C |\n|---|---|---|\n| reported step (p. 1157) | 130 mV | 100 mV |\n"
    "| Nernst term | <<n4:.2f>> mV | <<n5:.2f>> mV |\n| ratio | <<r4:.2f>> | <<r5:.2f>> |\n"
    "| ratio with the printed step rounded to 10 mV | <<l4:.2f>> to <<h4:.2f>> | <<l5:.2f>> to <<h5:.2f>> |\n"
    "| ratio if the pressures are gauge | <<g4:.2f>> | <<g5:.2f>> |\n"
    "| Nernst term if both sides rose from 1 to 7 MPa | <<b4:.1f>> mV (ratio <<br4:.1f>>) | <<b5:.1f>> mV (ratio <<br5:.1f>>) |\n"
    "| electrical work of the step | <<w4:.1f>> kJ/mol | <<w5:.1f>> kJ/mol |\n| ideal isothermal compression | <<i4:.2f>> kJ/mol | <<i5:.2f>> kJ/mol |\n\n"
    "The step is more than three times the Nernst term at both temperatures (threshold 3, applied at the low rounding corner). The Nernst share is "
    "<<s4:.0f>> and <<s5:.0f>> %, so more than half of the step is not thermodynamic, under the two assumptions below. That $2F\\Delta E$ equals the ideal isothermal work is an identity (it holds to below $10^{-12}$); it says nothing about a real compressor. "
    "\n\n**The 130 and 100 mV are steps between fitted curves.** At 40 °C and 7 MPa the measured points lie <<gap:.0f>> mV below the fitted curve at 1 A/cm² (interpolated), which gives a step of "
    "<<ms:.0f>> mV and a ratio of <<mr:.1f>> (<<bl:.1f>> to <<bh:.1f>> over the bars at 7 MPa, interpolated to about <<hb:.0f>> mV each way between a long bar at 0.98 and a short one at 1.08 A/cm²; the paper does not define them; the Nernst share is then <<sl:.0f>> to <<sh:.0f>> %). At 55 °C and 7 MPa no points are shown; a misfit of 20 mV there would give a ratio of <<m5:.1f>>. Under those assumptions \"more than half\" survives both, \"more than three times\" does not."
    "\n\n**Two assumptions.** The paper's Eq. 37 counts liquid water in the hydrogen mole fraction. If that fraction rose from 1/<<y:.0f>> (its value for $n_d$ = <<nd:g>> without back flow) to 1, the term would be "
    "<<y4:.0f>> and <<y5:.0f>> mV: <<ys4:.0f>> % of the step at 40 °C, but <<ys5:.0f>> % at 55 °C. The verdict therefore assumes that hydrogen gas is not diluted by liquid water, so that its pressure is close to the cathode pressure. "
    "It also assumes an anode near atmospheric pressure; if the oxygen pressure rose by the same factor, the Nernst share would be <<bs4:.0f>> and <<bs5:.0f>> %, still less than half.",
    n4=B["nernst_40_mV"], n5=B["nernst_55_mV"], r4=B["c1_ratio_40"], r5=B["c1_ratio_55"], l4=B["c1_ratio_low_40"], l5=B["c1_ratio_low_55"],
    h4=B["ratio_high_40"], h5=B["ratio_high_55"], g4=B["gauge_ratio_40"], g5=B["gauge_ratio_55"], w4=B["work_40"], w5=B["work_55"],
    i4=B["ideal_work_40"], i5=B["ideal_work_55"], s4=100 * B["share_40"], s5=100 * B["share_55"],
    y=1 / M.hydrogen_fraction(C0), nd=C0.nd, y4=B["diluted_40_mV"], y5=B["diluted_55_mV"], ys4=100 * B["diluted_share_40"], ys5=100 * B["diluted_share_55"],
    b4=B["both_sides_40_mV"], b5=B["both_sides_55_mV"], br4=1 / B["both_sides_share_40"], br5=1 / B["both_sides_share_55"],
    bs4=100 * B["both_sides_share_40"], bs5=100 * B["both_sides_share_55"],
    gap=-B["gap_measured_B_mV"], ms=130 + B["gap_measured_B_mV"], mr=B["ratio_measured_40"], hb=B["half_bar_B_mV"],
    bl=B["ratio_bar_low_40"], bh=B["ratio_bar_high_40"], sl=100 / B["ratio_bar_high_40"], sh=100 / B["ratio_bar_low_40"], m5=(100 - 20) / B["nernst_55_mV"])
say("**This holds at 1 A/cm², not at every current.** Between the drawn curves of Fig. 23 (DIGITISED) the step is smaller than the Nernst term below "
    "<<a:.3f>> A/cm² at 40 °C and <<b:.3f>> A/cm² at 55 °C (from 0.03 A/cm² up), and it grows with current. The table in R3 has more currents. The measured 40 °C, 7 MPa points above 0.03 A/cm² all lie further above the drawn 1 MPa curve than the Nernst term, so this crossover is a property of the fitted curves.",
    a=B["i_equal_40"], b=B["i_equal_55"])
_x, _y = M.measured(C0, DATA, "B")[:2]; _gap = _y - np.interp(_x, *M.drawn(DATA, "23", 40, 10))
print(f"test B: the {len(_x)} points lie at least {1e3 * _gap.min():.1f} mV above the drawn 40 C, 1 MPa curve (Nernst term {B['nernst_40_mV']:.1f} mV)")
say("Eqs. 7 and 8 with Table 1 as printed give $|\\Delta G^*|/2F$ = <<e:.4f>> V at 298.15 K, far from a reversible voltage of about 1.2 V.", e=B["table1_V"])

# %% [markdown]
# ### R2. What the drawn curves say about the constants that are not printed (DIGITISED)

# %%
_r = ["| figure | °C | bar | $K_1$ = V(0), V | $-\\ln i_{0,an}$ | $i_{0,cat}$, A/cm² | same, Fig. 21 | $r$, Ω cm² | $\\delta_m$, µm | rms, mV |", "|---|---|---|---|---|---|---|---|---|---|"]
for k, v in B["inv"].items():
    i21 = M.fitted(DATA, "i0cat", k[1], k[2])
    _r.append(f"| {k[0]} | {k[1]} | {k[2]} | {v['K1']:.4f} | {v['mln_i0an']:.2f}{' (cut)' if k == M.CUT_BY_FRAME else ''} | {v['i0cat']:.4f} | "
              f"{'not drawn' if np.isnan(i21) else format(i21, '.4f')} | {v['r']:.4f} | {format(B['dm'][k], '.1f') if k in B['dm'] else 'no D'} | {1e3 * v['rms']:.2f} |")
display(Markdown("\n".join(_r)))
say("Eq. 65 with $\\alpha_{an}$ = 2 and $\\alpha_{cat}$ = 0.5 redraws all <<n:d>> curves of Figs. 19 and 23 to within <<m:.2f>> mV rms (three free constants per curve, threshold 1 mV). "
    "The zero-current voltage then gives $-\\ln i_{0,an}$ between <<a:.2f>> and <<b:.2f>> on <<nl:d>> curves, so one anode constant, about 1.5e-10 A/cm² "
    "(here mean <<i:.2e>>). The curve for 55 °C, 4 MPa is left out: its first vertex lies on the lower frame of the figure. "
    "The slopes with the $D_{H^+}$ of Fig. 20 and Eq. 62 give a thickness of <<c:.1f>> to <<d:.1f>> µm on <<nd:d>> curves, next to the nominal 254 µm; with "
    "$C_{H^+}$ = 1200 mol/m³ it would be more than 300 µm.",
    n=len(B["inv"]), m=B["c3_rms_max_mV"], a=B["c4_mln_min"], b=B["c4_mln_max"], nl=B["n_ln"], i=B["i0an_mean"], c=B["c4_dm_min_um"], d=B["c4_dm_max_um"], nd=B["n_dm"])
say("**The pair in a later review is another pair.** Carmo et al. list 1.0e-7 and 1.0e-3 A/cm² for Marangio et al., under a heading for 80 °C. "
    "At 40 °C, 7 MPa and 1 A/cm² that pair would move the voltage by <<s:.0f>> mV from the curve drawn in the paper. Both values also occur among the "
    "literature values that the paper quotes (p. 1146); its fitted curves do not follow from them.", s=B["c5_shift_mV"])
_v = {k: M.v0(DATA, k, 55, 10) for k in ("19", "22a", "23")}
say("**A limit of these readings.** The 55 °C, 1 MPa condition is drawn in three figures, and its zero-current voltage reads <<a:.4f>> V (Fig. 19), <<b:.4f>> V (Fig. 22) and "
    "<<c:.4f>> V (Fig. 23). The spread is larger than the reading error, so $K_1$ of that condition is known to about 7 mV only. This matters for test A in R4.",
    a=_v["19"], b=_v["22a"], c=_v["23"])

# %% [markdown]
# ### R3. Which loss carries the step in the paper's own curves (DIGITISED)

# %%
say("The steps between the drawn curves of Fig. 23 at 1 A/cm², against the printed numbers:\n\n| step | read | printed |\n|---|---|---|\n"
    "| 1 to 7 MPa, 40 °C | <<a:.1f>> mV | 130 mV |\n| 1 to 7 MPa, 55 °C | <<b:.1f>> mV | 100 mV |\n| 55 to 40 °C, 1 MPa | <<c:.1f>> mV | 70 mV |\n| 55 to 40 °C, 7 MPa | <<d:.1f>> mV | 100 mV |",
    a=B["c2_step_p40_mV"], b=B["c2_step_p55_mV"], c=B["c2_step_T10_mV"], d=B["c2_step_T70_mV"])
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for a, (ref, lab) in zip(ax, (("10", "1 to 7 MPa"), ("20", "2 to 7 MPa"))):
    for j, t in enumerate((40, 55)):
        q = S[ref, t]
        for m_, (key, c) in enumerate((("K1", "C7"), ("cathode", "C0"), ("ohmic", "C3"))):
            a.bar(j + 0.22 * (m_ - 1), q[key], 0.2, color=c, label={"K1": "constant $K_1$", "cathode": "cathode loss", "ohmic": "ohmic loss"}[key] if j == 0 else None)
        ner = 1e3 * M.nernst(C0, t + 273.15, 7.0 if ref == "10" else 3.5)
        a.plot([j - 0.4, j + 0.4], [ner, ner], "k--", lw=1.2, label="Nernst term" if j == 0 else None)
    a.axhline(0, color="k", lw=0.6)
    a.set(xticks=[0, 1], xticklabels=["40 °C", "55 °C"], title=f"{lab}, 1 A/cm² (from the fitted curves)")
ax[0].set_ylabel("contribution to the voltage step, mV")
ax[1].legend(loc="upper right", fontsize=8)
fig.tight_layout()
plt.show()

# %%
_k = lambda ref, t: [S[ref, t][q] for q in ("K1", "cathode", "ohmic")]   # noqa: E731
_r = ["| from | °C | constant $K_1$ | cathode | ohmic | sum, mV | Nernst |", "|---|---|---|---|---|---|---|"]
for ref, ratio in (("10", 7.0), ("20", 3.5)):
    for t in (40, 55):
        q = _k(ref, t)
        _r.append(f"| {int(ref) // 10} MPa | {t} | {q[0]:+.1f} | {q[1]:+.1f} | {q[2]:+.1f} | {sum(q):.1f} | {1e3 * M.nernst(C0, t + 273.15, ratio):.1f} |")
display(Markdown("\n".join(_r)))
say("From 1 MPa, the ohmic loss carries <<s:.0f>> % of the step at 40 °C, and at 55 °C the cathode loss leads the ohmic one by <<l:.0f>> mV. From 2 MPa the ohmic loss "
    "leads at both temperatures (by <<m:.0f>> mV at 55 °C and <<m4:.0f>> mV at 40 °C). **So the leader at 55 °C rests on one test, 55 °C and 1 MPa**, which "
    "the paper leaves out of Figs. 20 and 21. Its curve is redrawn within 1 mV rms by every $i_{0,cat}$ from <<i:.2f>> A/cm² upward ($K_1$ held), without any cathode loss "
    "included. Over that range the cathode step runs from <<a:.0f>> to <<b:.0f>> mV and the ohmic step from <<c:.0f>> to <<d:.0f>> mV, so the cathode still leads. "
    "At 48 °C, where Figs. 20 and 21 give the constants from 2 MPa on, the ohmic loss also leads from 2 MPa (<<o48:+.0f>> mV, cathode <<c48:+.0f>> mV). "
    "With the 1 MPa curves of Fig. 22 in place of Fig. 23 the parts change by less than 15 mV and no leader changes.",
    s=100 * B["c6_ohmic_share_40"], l=B["c7_cathode_lead_1MPa_mV"], m=B["c7_ohmic_lead_2MPa_mV"], m4=B["ohmic_lead_2MPa_40_mV"], i=OP["i0cat_low"],
    a=OP["cathode_low"], b=OP["cathode_high"], c=OP["ohmic_low"], d=OP["ohmic_high"], **dict(zip(("o48", "c48"), M.split_fitted(C0, DATA, 48, 20))))
say("From 1 to 7 MPa the constant $K_1$, which contains the Nernst term, *falls* by <<a:.0f>> and <<b:.0f>> mV in the drawn curves, where the pressure term of Eq. 4 rises by <<n4:.0f>> and <<n5:.0f>> mV. "
    "From 2 MPa it rises by <<c:.0f>> and <<d:.0f>> mV. The paper does not print $K_1$ and does not say how its diffusion part was evaluated, so the page draws no conclusion on the cause.",
    a=-S["10", 40]["K1"], b=-S["10", 55]["K1"], c=S["20", 40]["K1"], d=S["20", 55]["K1"], n4=B["nernst_40_mV"], n5=B["nernst_55_mV"])
_r = ["| °C | $i$, A/cm² | step read from Fig. 23, mV | cathode part | ohmic part |", "|---|---|---|---|---|"]
_r += [f"| {t} | {i:g} | {a:.1f} | {c:.1f} | {o:.1f} |" for t, i, a, c, o in M.penalty_scan(C0, DATA, B)]
display(Markdown("The split, 1 to 7 MPa, depends on the current. At 40 °C the cathode part is the larger one at 0.1 A/cm²:\n\n" + "\n".join(_r)))
_n = M.no_cathode_on_drawn(C0, DATA, B)
_q = [1e3 * v["rms"] for v in _n.values()]
_w = M.label_swap(C0, DATA)
_e = {p: float(DATA["ends"].query("figure == '22b' and T_C == 40 and p_label_bar == @p").i_end_A_cm2.iloc[0]) for p in (60, 70)}
say("**Without a cathode loss** ($K_1$ and $r$ free) the <<n:d>> drawn fits of Figs. 19, 22 and 23 are missed by <<a:.1f>> to <<b:.1f>> mV rms (above 0.05 A/cm²). That is less than the 20 mV by which the paper's form "
    "misses the measured points of test B (which, unlike drawn curves, carry scatter), and it would put the 1 to 7 MPa step almost wholly in the ohmic loss at both temperatures (<<r4:.0f>> and <<r5:.0f>> mV).",
    n=len(_q), a=min(_q), b=max(_q), r4=1e3 * (_n["23", 40, 70]["r"] - _n["23", 40, 10]["r"]), r5=1e3 * (_n["23", 55, 70]["r"] - _n["23", 55, 10]["r"]))
say("**Fig. 22, lower panel:** the 40 °C curve labelled 6 MPa ends at <<a:.3f>> A/cm², like test B at 7 MPa in Fig. 19 (<<c:.3f>>), and the one labelled 7 MPa at <<b:.3f>>. With the labels as printed, "
    "the slopes give a thickness of <<p:.0f>> and <<q:.0f>> µm; with the labels swapped, <<s:.0f>> and <<t:.0f>> µm, in line with R2.",
    a=_e[60], b=_e[70], c=B["i_max_B"], p=_w[60][60], q=_w[70][70], s=_w[60][70], t=_w[70][60])

# %% [markdown]
# ### R4. Can the measured points tell? (DIGITISED)
#
# Two forms with two free constants each are refitted to the points of Fig. 19 above 0.03 A/cm²:
#
# - **the paper's form**: $i_{0,cat}$ and $r$ free, $K_1$ kept at the zero-current voltage of the paper's curve for that test;
# - **no cathode loss**: $K_1$ and $r$ free.
#
# Both use the anode constant of R2 and equal weights.

# %%
FT = B["fits"]
_r = ["| test | form | $K_1$, V | $i_{0,cat}$, A/cm² | $r$, Ω cm² | rms, mV | below 0.25 A/cm² | leave-one-out, mV |", "|---|---|---|---|---|---|---|---|"]
for t in "AB":
    for key, lab in (("cat", "paper's form"), ("noc", "no cathode loss")):
        f = FT[t][key]
        _i = "none" if np.isinf(f["i0cat"]) else (f"{f['i0cat']:.0f} (end of the scan)" if f["edge"] else f"{f['i0cat']:.4f}")
        _r.append(f"| {t} | {lab} | {f['K1']:.4f}{' (given)' if key == 'cat' else ''} | {_i} | {f['r']:.4f} | {1e3 * f['rms']:.2f} | "
                  f"{B[f'low_{key}_{t}_mV']:.2f} | {B[f'held_{key}_{t}_mV']:.2f} |")
display(Markdown("\n".join(_r)))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
xx = np.linspace(0.02, 1.38, 300)
for t, c in (("A", "C3"), ("B", "C0")):
    f, T = FT[t], M.TK[t]
    pts = M.measured(C0, DATA, t, -1.0)
    ax[0].errorbar(pts[0], pts[1], pts[2], fmt="+", color=c, label=f"test {t}, measured")
    keep = xx < pts[0].max() + 0.03
    ax[0].plot(xx[keep], M.predict(C0, f["cat"], xx[keep], T), "-", color=c, lw=1, label="paper's form")
    ax[0].plot(xx[keep], M.predict(C0, f["noc"], xx[keep], T), "--", color="k", lw=1, label="no cathode loss" if t == "A" else None)
f = FT["B"]
ax[1].axhline(0, color="k", lw=0.6)
ax[1].plot(f["x"], 1e3 * f["cat"]["e"], "o-", color="C0", label=f"paper's form, {B['rms_cat_B_mV']:.1f} mV rms")
ax[1].plot(f["x"], 1e3 * f["noc"]["e"], "s--", color="k", mfc="none", label=f"no cathode loss, {B['rms_noc_B_mV']:.1f} mV rms")
ax[0].set(xlabel="current density, A/cm²", ylabel="cell voltage, V", title="Fig. 19: measured points (DIGITISED) and refits")
ax[1].set(xlabel="current density, A/cm²", ylabel="fit minus measured, mV", title="Test B (40 °C, 7 MPa), points above 0.03 A/cm²")
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_hi = FT["B"]["x"] > 1.0
say("**Test B is where the two forms differ.** Without a cathode loss the misfit is <<b:.1f>> mV against <<a:.1f>> mV (ratio <<q:.2f>>, threshold 0.8), it is smaller in <<w:d>> of <<n:d>> sets with one point left out, both forms refitted each "
    "time, and the left-out points are predicted to <<hb:.1f>> against <<ha:.1f>> mV. The gain is at low current: <<lb:.1f>> against <<la:.1f>> mV on the <<nl:d>> points below 0.25 A/cm². "
    "**<<b:.1f>> mV is still a poor fit**: at the <<nh:d>> points above 1 A/cm² its errors run from <<e0:.0f>> to <<e1:+.0f>> mV, and those of the paper's form from <<f0:.0f>> to <<f1:+.0f>> mV. "
    "A constant, a logarithm, a linear and a quadratic term, all free, still miss by <<sm:.1f>> mV, so most of the misfit is scatter that no smooth curve of this kind removes.",
    sm=M.smooth_misfit(C0, DATA, "B"),
    nh=int(_hi.sum()), e0=1e3 * FT["B"]["noc"]["e"][_hi].min(), e1=1e3 * FT["B"]["noc"]["e"][_hi].max(),
    f0=1e3 * FT["B"]["cat"]["e"][_hi].min(), f1=1e3 * FT["B"]["cat"]["e"][_hi].max(),
    a=B["rms_cat_B_mV"], b=B["rms_noc_B_mV"], q=B["c8_ratio_B"], w=B["c8_wins_B"], n=B["n_B"], ha=B["held_cat_B_mV"], hb=B["held_noc_B_mV"],
    la=B["low_cat_B_mV"], lb=B["low_noc_B_mV"], nl=B["n_low_B"])
_k1 = {k: M.ratio_over_K1(C0, DATA, "A", k) for k in (_v["19"], _v["22a"], _v["23"], 1.231)}
_b = M.find_roots(lambda k: M.ratio_over_K1(C0, DATA, "A", k)[0] - 0.8, 1.2266, 1.2344)["roots"]
say("**Test A says little.** There the paper's form already ends without a cathode loss ($i_{0,cat}$ at the end of the scan), so the two forms differ only in whether $K_1$ is free, and the free one cannot lose. "
    "The ratio <<r:.2f>> (<<b:.2f>> against <<a:.2f>> mV) uses $K_1$ of the Fig. 19 curve. With $K_1$ of the same condition in Fig. 22 the paper's form misses by <<c:.2f>> mV (ratio <<rc:.2f>>), with Fig. 23 by <<d:.2f>> mV (<<rd:.2f>>). "
    "Between <<lo:.4f>> and <<hi:.4f>> V the ratio is above the threshold 0.8.",
    r=B["c8_ratio_A"], a=B["rms_cat_A_mV"], b=B["rms_noc_A_mV"], c=_k1[_v["22a"]][1], rc=_k1[_v["22a"]][0], d=_k1[_v["23"]][1], rd=_k1[_v["23"]][0], lo=_b[0], hi=_b[1])
_r = ["| lowest current used, A/cm² | points | A: paper's form, mV | A: no cathode loss | B: paper's form, mV | B: no cathode loss | B: ratio |", "|---|---|---|---|---|---|---|"]
for a, b in zip(B["cuts"]["A"], B["cuts"]["B"]):
    _r.append(f"| {'all points' if a[0] < 0 else format(a[0], 'g')} | {a[1]} | {a[2]:.2f} | {a[3]:.2f} | {b[2]:.2f} | {b[3]:.2f} | {b[4]:.2f} |")
display(Markdown("**With equal weights, the point near zero current reverses the order for test B.** Each test has one more point, at about 0.001 A/cm²:\n\n" + "\n".join(_r)))
_x18 = M.measured(C0, DATA, "B", -1.0)[0]


def _above(cut):
    """Misfit ratio of test B, no cathode loss over the paper's form, for the points above ``cut``."""
    q = M.study_sets(replace(C0, i_cut=cut), DATA)
    return q["set_base_ratio"]


_3 = {(t, c): M.three_constants(C0, DATA, t, c) for t in "AB" for c in (None, -1.0)}
say("With equal weights and that point the paper's form is better for test B (ratio <<r:.2f>>). For each of the <<nc:d>> cuts from 0.03 to 0.35 A/cm² the form without a cathode loss is better, with a gain that shrinks as low points are dropped "
    "(ratio at most <<m:.2f>>; above 0.8 from the cut at 0.13). "
    "The paper says that at 7 MPa currents below 10 A (<<ten:.4f>> A/cm²) were not always possible, because the low hydrogen production stopped the process for safety reasons (p. 1155). "
    "The point near zero current of test B lies at <<i0:.4f>> A/cm². The bar drawn there is about <<hb:.0f>> mV each way. "
    "With weights from the drawn bars (<<fl:.0f>> mV added in quadrature) the form without a cathode loss stays the better one with this point included (ratio <<rb:.2f>>; weighted rms <<nb:.1f>> mV without and <<cb:.1f>> mV with a cathode loss), so the order changes with equal weights but not with these weights. "
    "With equal weights and the points above <<ten:.4f>> A/cm² only, the ratio is <<rt:.2f>>. With equal weights, three free constants each and all 18 points, $K_1$, $r$, $i_{0,cat}$ miss test B by <<a:.1f>> mV, and $i_{0,an}$, $\\alpha_{an}$, $r$ without "
    "a cathode loss by <<b:.1f>> mV (with $\\alpha_{an}$ = <<al:.2f>> instead of 2). So neither set of points shows that a cathode loss is needed, or that it is absent.",
    r=B["c8_ratio_all_B"], m=B["c8_ratio_cut_max_B"], nc=len(M.CUTS), ten=10 / 160, i0=_x18[0], rt=_above(10 / 160), a=_3["B", -1.0][0], b=_3["B", -1.0][1], al=_3["B", -1.0][2],
    hb=B["bar_low_B_mV"], fl=1e3 * C0.bar_floor, rb=B["c8_ratio_bar_B"], nb=B["c8_bar_noc_B_mV"], cb=B["c8_bar_cat_B_mV"])

# %%
_ts = {t: M.tafel_scan(C0, DATA, t) for t in "AB"}
say("**What stands in for the cathode loss is not identified either.** Above 0.03 A/cm² the anode term is a logarithm, so a change of $K_1$ and a change of $\\ln i_{0,an}$ are the same constant. "
    "With $K_1$ kept at the paper's value, no cathode loss and $i_{0,an}$ free, the misfit is the same (<<a:.2f>> and <<b:.2f>> mV; the relative gap is below $10^{-9}$), with $\\ln i_{0,an}$ = <<la:.2f>> (A) and <<lb:.2f>> (B). "
    "With $K_1$ and $i_{0,an}$ kept and the anode transfer coefficient free it is <<c:.2f>> and <<d:.2f>> mV ($\\alpha_{an}$ = <<sa:.2f>> and <<sb:.2f>>). "
    "So the statement is: a free constant voltage *or* anode constant fits better than a cathode loss, not that the zero-current voltage is wrong.",
    a=1e3 * FT["A"]["an"]["rms"], b=1e3 * FT["B"]["an"]["rms"], la=B["ln_i0an_A"], lb=B["ln_i0an_B"], c=1e3 * FT["A"]["sl"]["rms"], d=1e3 * FT["B"]["sl"]["rms"],
    sa=FT["A"]["sl"]["a_an"], sb=FT["B"]["sl"]["a_an"])
_ib, _vb, _ = M.measured(C0, DATA, "B")
_pi = B["inv"]["19", 40, 70]["i0cat"]
assert f"{_vb[-1]:.3f}" == f"{_vb[-2]:.3f}" and _ib[-3] < C0.i_max_drop < _ib[-2]
assert _pi < B["set_nolast_i0cat_low"] < B["set_nolast_i0cat"] < B["set_nolast_i0cat_high"] and _pi < B["i0cat_low_B"]
say("**With $K_1$, $r$ and $i_{0,cat}$ all free** the cathode loss goes to zero in both tests when all <<n:d>> points count (scan over $1/i_{0,cat}$ from 0.05 to 200 cm²/A); a misfit within 1.1 times the best then needs "
    "$i_{0,cat}$ above <<a:.2f>> A/cm² (A) and <<b:.2f>> A/cm² (B). In test B this rests on the last two points: <<i1:.2f>> and <<i2:.2f>> A/cm² have the same voltage, <<v:.3f>> V, and the paper says that at higher pressure "
    "the limit of the voltage supply was reached at lower currents (p. 1155). That these two points stand at that limit is an inference of this page; the paper does not say it of test B. "
    "Without them the best $i_{0,cat}$ is <<q:.2f>> A/cm² (<<f:.1f>> mV, against <<nc:.1f>> mV without a cathode loss), and <<lo:.2f>> to <<hi:.2f>> A/cm² lies within 1.1 times the best. "
    "The paper's <<p:.3f>> lies outside both ranges. With the paper's $K_1$ the comparison of the two forms becomes <<pc:.1f>> against <<nc:.1f>> mV.",
    n=B["n_B"], a=B["i0cat_low_A"], b=B["i0cat_low_B"], i1=_ib[-2], i2=_ib[-1], v=_vb[-1], q=B["set_nolast_i0cat"], f=B["set_nolast_free_mV"], nc=B["set_nolast_noc_mV"],
    lo=B["set_nolast_i0cat_low"], hi=B["set_nolast_i0cat_high"], p=_pi, pc=B["set_nolast_cat_mV"])
_r = ["| points of test B | number | paper's form, mV (2 constants: $i_{0,cat}$, $r$) | no cathode loss, mV (2: $K_1$, $r$) | all free, mV (3: $K_1$, $r$, $i_{0,cat}$) | $i_{0,cat}$ of the last fit, A/cm² |", "|---|---|---|---|---|---|"]
for key, lab in (("base", "above 0.03 A/cm²"), ("zero", "with the point near zero current"), ("nolast", "without the last two"), ("both", "both changes")):
    q = B["sets"][key]
    _r.append(f"| {lab} | {q['n']} | {B[f'set_{key}_cat_mV']:.1f} | {B[f'set_{key}_noc_mV']:.1f} | {B[f'set_{key}_free_mV']:.1f} | "
              f"{'no cathode loss (end of the scan)' if q['free']['edge'] else format(q['free']['i0cat'], '.3f')} |")
display(Markdown("**With equal weights, both ends of the data carry the verdict that the points do not settle the loss.** The point near zero current changes which two-constant form fits better, and that point as well as "
                 "the two points at equal voltage change whether a cathode loss is found:\n\n" + "\n".join(_r)))
say("**One prediction with less freedom.** Take $K_1$ of test A from the fit without a cathode loss (<<ka:.4f>> V), add 15 K of cooling (<<dt:.1f>> mV) and the Nernst term (<<n:.1f>> mV), and use it in test B with only $r$ free: "
    "<<c:.1f>> mV, better than the paper's form with two constants (<<a:.1f>> mV). Without the Nernst term it is <<c0:.1f>> mV.",
    ka=FT["A"]["noc"]["K1"], dt=1e3 * C0.dEdT * 15, n=B["nernst_40_mV"], c=B["c10_rms_mV"], a=B["rms_cat_B_mV"], c0=M.run(replace(C0, nernst_sign=0.0), ("refits",), DATA)["c10_rms_mV"])
_r = ["| test | choice | points | paper's form, mV | no cathode loss, mV |", "|---|---|---|---|---|"]
_r += [f"| {t} | {n} | {k} | {a:.2f} | {b:.2f} |" for t, n, k, a, b in M.refit_readings(C0, DATA) if "all points" not in n]
_r2 = ["| test | " + " | ".join(f"$\\alpha$ = {a:g}" for a in _ts["A"]) + " |", "|---|" + "---|" * len(_ts["A"])] + [f"| {t} | " + " | ".join(f"{v:.2f}" for v in _ts[t].values()) + " |" for t in "AB"]
display(Markdown("Other choices, rms in mV. Weights from the drawn error bars (weighted rms):\n\n" + "\n".join(_r)
                 + "\n\nOne Tafel term $RT/(\\alpha F)\\ln i$ with $K_1$ and $r$ free, against $\\alpha$: test B does not fix the slope. The paper also tried a Tafel term (Eq. 66, p. 1156), with its own constants: "
                 "a little better at low current, \"heavily worsened\" at higher currents.\n\n" + "\n".join(_r2)))

# %% [markdown]
# ### R5. Is the fitted diffusivity a membrane property? (DIGITISED)

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for t, c in ((40, "C0"), (48, "C2"), (55, "C3")):
    m = B["lam_T"] == t
    ax.plot(B["lam_p"][m] / 10, B["lam"][m], "o-", color=c, label=f"{t} °C, from the fitted $D_{{H^+}}$")
ax.axhspan(14, 25, color="0.85", label="assumed in the paper (14 to 25)")
ax.set(xlabel="cathode pressure, MPa", ylabel="water content $\\lambda$ that gives $\\sigma_m$ by Eq. 63", ylim=(0, 26), title="Fitted conductivity read as water content")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_eq = [B["inv"][k]["r"] * (1 - 1e6 * C0.dm / d) for k, d in B["dm"].items()]      # r minus delta_m/sigma_m with the nominal thickness
say("The <<n:d>> values of $D_{H^+}$ in Fig. 20 give conductivities that Eq. 63 assigns to a water content of <<a:.2f>> to <<b:.2f>>. The paper assumes 14 to 25 for this membrane, in liquid water (p. 1152). "
    "Equation 63 was fitted to Nafion 117; the paper names this as a reason to prefer Eq. 62 for its Nafion 110 (p. 1152). The lines of Eq. 62 in Fig. 13 correspond to 4.5e-9 m²/s if $C_{H^+}$ is 1200 mol/m³ "
    "(the page's reading; Fig. 13 prints neither value; both are the values of Bernardi and Verbrugge, 1991, Table 3), about three to four times the fitted diffusivities. So $r$ is larger than the resistance of a hydrated membrane by Eq. 63 "
    "(at 40 °C <<r1:.3f>> Ω cm² for $\\lambda$ = 14, against <<r2:.3f>> fitted for test B). In the paper $r$ also contains the electrode and plate resistances (p. 1155), "
    "but its $D_{H^+}$ and the nominal 254 µm leave only <<e0:.3f>> to <<e1:.3f>> Ω cm² for them on the curves of R2. The page does not say what the rest is.",
    e0=min(_eq), e1=max(_eq),
    n=B["n_D"], a=B["c12_lambda_min"], b=B["c12_lambda_max"], r1=M.resistance(C0, 1.0, 0.0, (1, 1), 313.15, 14.0), r2=FT["B"]["cat"]["r"])
say("**The term dropped from Eq. 60.** Fig. 12 supports dropping it: its two lines differ by <<i:.1f>> mV at zero current. With 70 °C, 1200 mol/m³ and 4.5e-9 m²/s the two equations give its slope "
    "(<<s:.4f>> Ω cm², read <<sr:.4f>>) and slope ratio (<<q:.4f>>, read <<qr:.4f>>), if $K_{texte}$ is $K_e$; $K_{darcy}$ would give a ratio of <<qk:.2f>>. The offset then corresponds to <<p:.2f>> MPa: **with the printed $K_{darcy}$, the comparison was made near 1 MPa.** "
    "With the printed $K_{darcy}$ and the fitted conductivities the same term is <<l4:.0f>> mV at 1 MPa and <<h4:.0f>> mV at 7 MPa (40 °C). It grows by <<g4:.0f>> mV at 40 °C and <<g5:.0f>> mV at 55 °C, "
    "more than the whole reported penalty of 130 and 100 mV. (At 55 °C the 2 MPa diffusivity stands in for 1 MPa, which Fig. 20 leaves out.) It does not depend on the thickness. The page does not claim that this term is the cause: "
    "it needs the printed permeability, which R6 questions.",
    i=B["fig12_intercept_mV"], s=B["fig12_slope"], sr=B["fig12_slope_read"], q=B["fig12_ratio"], qr=B["fig12_ratio_read"], qk=B["fig12_ratio_Kdarcy"], p=B["fig12_dP_MPa"],
    l4=B["drop_low_40_mV"], h4=B["drop_high_40_mV"], g4=B["c13_growth_40_mV"], g5=B["c13_growth_55_mV"])

# %% [markdown]
# ### R6. The membrane resolved: when can pressure dry it?

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
z = np.linspace(0, 1, 101)
for pair, c in zip(M.PAIRS, ("C0", "C1", "C2", "C3")):
    pe = M.STARVED[pair]
    m = M.Membrane(C0, 50, pair)
    x = m.solve(*pe)
    ax[0].plot(z, M.profile(*pe, pair, z), color=c, lw=1, label=f"{pair}, $Pe$ = {pe[0]:g}, {pe[1]:g}")
    ax[0].plot(np.r_[m.x_c[::5], 1], np.r_[x[:-1][::5], x[-1]], "o", color=c, mfc="none", ms=4)
    x = m.solve(*C0.flat_pe)
    ax[0].plot(m.x_c[::5], x[:-1][::5], "k.", ms=3, label="drag larger, all four" if pair == (1, 1) else None)
ax[0].axhline(M.w_dry(C0), color="0.5", ls=":", label="no conductivity (Eq. 63)")
ax[0].set(xlabel="$\\zeta$, anode to cathode", ylabel="$w = \\lambda/\\lambda_0$", title="Water content: pymrm (markers), closed form (lines)", ylim=(0, 1.5))
ax[0].legend(fontsize=7, ncol=2, loc="upper center")
ii = np.linspace(0, 3.4, 50)
for p, c in ((1, "C2"), (3, "C1"), (7, "C0")):
    dP = (p - 0.1) * 1e6
    ax[1].plot(ii, C0.nd * ii * 1e4 / M.F - M.darcy_flux(C0, C0.K_darcy, dP), color=c, label=f"cathode at {p} MPa")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].axvspan(0, B["i_max_B"], color="0.9", label="currents of test B")
ax[1].set(xlabel="current density, A/cm²", ylabel="drag minus Darcy flow at $w$ = 1, mol/(m² s)", title="Net water flux, printed $K_{darcy}$, $n_d$ = 7")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
MU_80 = 3.565e-4      # Pa s, water at 80 C, Bernardi and Verbrugge (1991), Table 3
_rf = {lam: M.resistance(C0, 1.0, 0.0, (1, 1), 313.15, lam) for lam in (14.0, 22.0, 25.0)}
say("**Water leaves at the cathode: no drying,** if liquid water touches the anode face. With drag larger than back flow the solve returns $w = 1$ in every cell for all four law pairs, to below $10^{-9}$. This is the theorem above, a property of all laws that depend on $w$ only, "
    "not a test of the paper. The resistance is then <<a:.3f>>, <<b:.3f>> and <<c:.3f>> Ω cm² at 40 °C for $\\lambda_0$ = 14, 22 and 25, whatever the pressure and the current. The same holds, also to below $10^{-9}$, "
    "if liquid water touches the cathode face and may enter.", a=_rf[14.0], b=_rf[22.0], c=_rf[25.0])
say("**No water can enter and back flow wins: the cathode side dries.** Examples at 40 °C, resistance over the flat value: " + "; ".join(f"{p}: {v:.2f}" for p, v in B["starved_over_flat"].items()) + ".")
say("**With the printed permeability back flow wins in test B.** Drag and back flow of a wet membrane cancel at <<i:.2f>> A/cm² for a cathode at 7 MPa, with the membrane of 254 µm and the anode at 0.1 MPa chosen here ($K_{darcy}$ = 1.58e-18 m², $n_d$ = 7), and test B ends at <<m:.2f>> A/cm². So the printed constants send "
    "water from the cathode to the anode over the whole of test B, where the paper reports water transported to the cathode without naming the pressure. The verdict changes at $K_{darcy}$ = <<k:.2e>> m² or $n_d$ = <<n:.1f>>. At 1 MPa, with the same two choices, the balance is at <<j:.2f>> A/cm², so there the printed constants let water leave above that current. "
    "The current is inversely proportional to the water viscosity: with <<mu:.4g>> Pa s, which Bernardi and Verbrugge (1991, Table 3) use at 80 °C, it is <<f:.1f>> times that with the printed 1.1e-3 Pa s.",
    mu=MU_80, f=M.current_zero_flux(replace(C0, mu=MU_80), C0.dP_high) / B["i_c"],
    i=B["i_c"], m=B["i_max_B"], k=B["K_flip"], n=B["nd_flip"], j=B["i_c_1MPa"])
_r = ["| laws (drag, Darcy) | permeability at which the starved cathode face is dry | at which the membrane loss equals the measured overvoltage | printed value over the latter | points of test B excluded by the printed value |", "|---|---|---|---|---|"]
for pair, q in B["perm"].items():
    dry = f"{B['dry'][pair]['exact']:.2f}e-20 m²" if pair in B["dry"] else "not computed"
    _r.append(f"| {pair} | {dry} | {q['K']:.2f}e-20 m² | {q['ratio']:.1f} | {q['excluded']} of {B['n_B']} |")
display(Markdown("At the lowest current of test B above 0.03 A/cm², **if no water enters at the cathode**, $\\Delta P$ = 6.9 MPa, 40 °C, $\\lambda_0$ = 22:\n\n" + "\n".join(_r)))
_pl = [M.run(replace(C0, lam0=lam), ("permeability",), DATA) for lam in (14.0, 22.0, 25.0)]
say("In a membrane that is starved in this way, the printed permeability is <<a:.1f>> to <<b:.0f>> times what the measured voltage of test B allows. So the printed $K_{darcy}$, $n_d$ = 7 and a cathode that gives no water back "
    "do not go together at 7 MPa under any of the four law pairs; with $\\lambda_0$ from 14 to 25 the factor runs from <<la:.1f>> to <<lb:.0f>>. Which of the three is off the page does not decide, and it does not estimate a permeability.",
    a=B["perm_ratio_min"], b=B["perm_ratio_max"], la=min(q["perm_ratio_min"] for q in _pl), lb=max(q["perm_ratio_max"] for q in _pl))

# %% [markdown]
# ## Validation
#
# The membrane solve is checked against the closed forms, a second route that shares the equations, the constants and Eq. 63 but no
# discretisation. Two orders are printed: against the closed form, and self-convergence from three grids (`observed_orders`). The window
# 1.9 to 2.1 applies to the last self-convergence order.

# %%
print("starved membrane, R_m in ohm cm2 at 40 C, grids", C0.ladder)
for pair, q in B["ladder"].items():
    print(f"  {pair}: " + " ".join(f"{v:.7f}" for v in q["values"]) + f"  extrapolated {q['limit']:.8f}  closed form {q['exact']:.8f}")
    print("          self-convergence orders " + " ".join(f"{o:.3f}" for o in q["orders"]) + "   against the closed form " + " ".join(f"{o:.3f}" for o in q["against"]))
print("permeability at which the starved face dries, 1e-20 m2 (one bordered solve per grid)")
for pair, q in B["dry"].items():
    o = "linear profile, exact on every grid" if q["orders"] is None else "orders " + " ".join(f"{v:.3f}" for v in q["orders"])
    print(f"  {pair}: " + " ".join(f"{v:.6f}" for v in q["values"]) + f"  extrapolated {q['limit']:.7f}  closed form {q['exact']:.7f}  {o}")
say("The last self-convergence orders lie between <<a:.3f>> and <<b:.3f>>. The extrapolated resistances agree with the closed forms to within 5e-7 relative (here <<g:.1e>>) and so do the dry-out permeabilities (here <<h:.1e>>). "
    "The step between the two finest grids is more than 1000 times the Newton tolerance.", a=B["c16_order_min"], b=B["c16_order_max"], g=B["c16_limit_gap"], h=B["c17_gap"])
print("the cathode row switches by itself: drag through the back flow Pe_pe = 2, laws (1, 1), 100 cells")
_m = M.Membrane(C0, 100, (1, 1))
for peo in (1.0, 1.9, 1.999, 2.0, 2.001, 2.1, 3.0):
    _x = _m.solve(peo, 2.0)
    _N = max(float(_m.flux(_x, peo, 2.0)[-1]), 0.0)
    print(f"  Pe_eo {peo:5.3f}: w_c = {_x[-1]:.4f} (closed form {float(M.profile(peo, 2.0, (1, 1), 1.0)):.4f}), N_c = {_N:.4f}")
_pd = M.peclet_darcy(C0, C0.K_darcy, C0.dP_high)
print(f"outside the range of the wet state: printed K_darcy at 7 MPa (Pe_pe = {_pd:.0f}), 200 cells; w_c below w_dry = {M.w_dry(C0):.4f} means dry, no steady wet state")
for pair in ((0, 0), (1, 0)):
    for i in (0.056834, 1.0):
        try:
            _wc = f"w_c = {M.Membrane(C0, 200, pair).solve(M.peclet_drag(C0, i), _pd)[-1]:.1f}"
        except RuntimeError:
            _wc = "no convergence"
        print(f"  laws {pair}, {i:.3f} A/cm2: {_wc}")
for pair, n in (((2, 1), 40), ((2, 0), 40), ((2, 0), 25)):
    try:
        _x = M.Membrane(C0, n, pair).solve(2.0, 4.0)
        _wc = f"w_c = {_x[-1]:.4f}, cell values {'inside' if _x.min() >= 0 and _x.max() <= 1 else 'far outside'} 0 to 1"
    except (RuntimeError, ValueError):                # NewtonBreakdown is a LinAlgError, hence a ValueError
        _wc = "stops with an error"
    _wc = _wc if n == 40 else f"round-off decides between an error and w_c = 1 beside cell values far outside 0 to 1 (here {_wc})"
    print(f"  laws {pair}, Pe_eo 2, Pe_pe 4, {n} cells: {_wc}")
print("One-line check rows (Nernst, conductivities, activation losses, i_c, Fig. 12) and the refit rows use the same formulas as the page "
      "and guard the transcription. Independent of the page's discretisation: the Rm_* and Kdry_* rows.")

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table then injects one defect or one competing reading at a time and
# shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
DG = "DIGITISED; "
SPEC = [  # (name, kind, options)
    ("table1_V", "value", V(1e-6)),
    ("nernst_40_mV", "value", V(1e-6)), ("nernst_55_mV", "value", V(1e-6)),
    ("c1_ratio_low_40", "bound", dict(min=3.0, basis=CH, note="printed step minus 5 mV over the Nernst term")),
    ("c1_ratio_low_55", "bound", dict(min=3.0, basis=CH, note="the same at 55 C")),
    ("c1_ratio_40", "value", V(1e-6)), ("c1_ratio_55", "value", V(1e-6)),
    ("both_sides_40_mV", "value", V(1e-6)), ("both_sides_55_mV", "value", V(1e-6)),
    ("both_sides_share_55", "bound", dict(max=0.5, basis=CH, note="Nernst share if both sides rose, the larger of 40 and 55 C; threshold set with the value known")),
    ("diluted_share_40", "value", V(1e-6)), ("diluted_share_55", "value", V(1e-6)),
    ("gap_measured_B_mV", "value", V(1e-4)), ("ratio_measured_40", "value", V(1e-4)),
    ("half_bar_B_mV", "value", V(1e-4)), ("ratio_bar_low_40", "value", V(1e-4)), ("ratio_bar_high_40", "value", V(1e-4)),
    ("i_equal_40", "value", V(1e-3)), ("i_equal_55", "value", V(1e-3)),
    ("id_energy", "bound", dict(max=1e-12, basis="identity", structural=True, note="2F dE = RT ln 7 by construction")),
    ("c2_worst_mV", "bound", dict(max=5.0, basis=CH, note=DG + "largest gap to the four printed steps")),
    ("c2_step_p40_mV", "value", V(1e-3)), ("c2_step_p55_mV", "value", V(1e-3)),
    ("c2_step_T10_mV", "value", V(1e-3)), ("c2_step_T70_mV", "value", V(1e-3)),
    ("c3_rms_max_mV", "bound", dict(max=1.0, basis=CH, note=DG + "Eq. 65 on 8 drawn curves")),
    ("c4_mln_min", "bound", dict(min=22.4, max=22.8, basis=CH, note=DG + "7 curves")),
    ("c4_mln_max", "bound", dict(min=22.4, max=22.8, basis=CH, note=DG + "7 curves")),
    ("c4_dm_min_um", "bound", dict(min=250.0, max=260.0, basis=CH, note=DG + "6 curves")),
    ("c4_dm_max_um", "bound", dict(min=250.0, max=260.0, basis=CH, note=DG + "6 curves")),
    ("c5_shift_mV", "bound", dict(min=50.0, basis=CH, note="Carmo et al. pair against the drawn curve")),
    ("c5_shift_value_mV", "value", V(1e-6)),
    ("c6_ohmic_share_40", "bound", dict(min=0.8, basis=CH, note=DG + "of the step 1 to 7 MPa, 1 A/cm2")),
    ("c6_share_value", "value", V(1e-4)),
    ("c7_cathode_lead_1MPa_mV", "bound", dict(min=0.0, basis=CH, note=DG + "55 C, cathode minus ohmic")),
    ("c7_ohmic_lead_2MPa_mV", "bound", dict(min=0.0, basis=CH, note=DG + "55 C, ohmic minus cathode")),
    ("c7_open_lead_mV", "bound", dict(min=0.0, basis=CH, note=DG + "at the smallest i0cat the 55 C, 1 MPa curve allows; threshold set after the planning run")),
]
SPEC += [(f"split_{r_}_{t}_{k}_mV", "value", V(1e-3)) for r_ in ("10", "20") for t in (40, 55) for k in ("K1", "cathode", "ohmic")]
SPEC += [
    ("c8_ratio_A", "bound", dict(max=0.8, basis=CH, note=DG + "K1 of the Fig. 19 curve; depends on that reading")),
    ("c8_ratio_B", "bound", dict(max=0.8, basis=CH, note=DG + "refit against refit")),
    ("c8_wins_A", "exact", dict(structural=True, note="of 17; the free K1 cannot lose, the paper's form has no cathode loss here")),
    ("c8_wins_B", "exact", dict(margin=B["c8_wins_margin_B"], min_margin=0.05, note="of 17 leave-one-out sets, both forms refitted")),
    ("c8_held_ratio_B", "bound", dict(max=1.0, basis=CH, note=DG + "leave-one-out errors; threshold set after the planning run")),
    ("c8_ratio_cut_max_B", "bound", dict(max=1.0, basis=CH, note=DG + "7 lower cuts, 0.03 to 0.35 A/cm2; threshold set after the run")),
    ("c8_ratio_all_B", "value", V(1e-5)),
    ("c8_ratio_bar_B", "bound", dict(max=1.0, basis=CH, note=DG + "all 18 points, weights from the drawn bars with 5 mV added; below 1 the form without a cathode loss is the better one")),
    ("c8_ratio_bar_value_B", "value", V(1e-5)), ("bar_low_B_mV", "value", V(1e-4)),
    ("rms_cat_A_mV", "value", V(1e-4)), ("rms_noc_A_mV", "value", V(1e-4)), ("rms_cat_B_mV", "value", V(1e-4)), ("rms_noc_B_mV", "value", V(1e-4)),
    ("held_cat_B_mV", "value", V(1e-4)), ("held_noc_B_mV", "value", V(1e-4)),
    ("c8_anode_gap", "bound", dict(max=1e-9, basis="theory", note="free K1 against free i0an; same logarithm above 0.03 A/cm2")),
    ("ln_i0an_A", "value", V(1e-5)), ("ln_i0an_B", "value", V(1e-5)),
    ("low_noc_B_mV", "bound", dict(max=5.0, basis=CH, note=DG + "4 points below 0.25 A/cm2")),
    ("low_noc_value_B_mV", "value", V(1e-4)), ("low_cat_B_mV", "value", V(1e-4)),
    ("c10_rms_mV", "bound", dict(max=20.29, basis=CH, note=DG + "one free constant, against the paper's form with two")),
    ("c10_rms_value_mV", "value", V(1e-4)), ("K1_carried", "value", V(1e-6)),
    ("c11_i0cat_low", "bound", dict(min=0.2, basis=CH, note=DG + "A/cm2, misfit within 1.1 times the best, K1 free, all 17 points")),
    ("i0cat_low_A", "value", V(1e-3)), ("i0cat_low_B", "value", V(1e-3)),
    ("c11_scan_min_mV", "bound", dict(min=0.0, basis=CH, note=DG + "misfit with any cathode loss minus misfit without, K1 free, all 17 points; threshold set after the planning run")),
    ("set_nolast_gain_mV", "bound", dict(min=0.5, basis=CH, note=DG + "test B without its last two points: gain by a cathode loss, K1 free; threshold set with the value known")),
    ("set_both_ratio", "bound", dict(min=1.0, basis=CH, note=DG + "without the last two, with the point near zero current; threshold set with the value known")),
    ("set_nolast_cat_mV", "value", V(1e-4)), ("set_nolast_noc_mV", "value", V(1e-4)), ("set_nolast_free_mV", "value", V(1e-4)),
    ("set_nolast_i0cat", "value", V(1e-3)), ("set_nolast_i0cat_low", "value", V(1e-3)), ("set_nolast_i0cat_high", "value", V(1e-3)),
    ("set_both_cat_mV", "value", V(1e-4)), ("set_both_noc_mV", "value", V(1e-4)), ("set_both_free_mV", "value", V(1e-4)),
    ("c12_lambda_max", "bound", dict(max=14.0, basis=CH, note=DG + "20 values of D_H+")),
    ("c12_lambda_max_value", "value", V(1e-5)), ("c12_lambda_min", "value", V(1e-5)),
    ("c13_excess_40_mV", "bound", dict(min=0.0, basis=CH, note=DG + "growth of the dropped term minus the printed penalty")),
    ("c13_excess_55_mV", "bound", dict(min=0.0, basis=CH, note=DG + "the same at 55 C, D_H+ of 2 MPa for 1 MPa")),
    ("c13_growth_40_mV", "value", V(1e-5)), ("c13_growth_55_mV", "value", V(1e-5)),
    ("fig12_ratio", "value", V(1e-6)), ("fig12_dP_MPa", "value", V(1e-4)),
    ("c14_flat", "bound", dict(max=1e-9, basis="theory", note="largest |w - 1|, four law pairs, Pe 3 and 1")),
    ("c14_wet", "bound", dict(max=1e-9, basis="theory", note="liquid at the cathode face, R_m over the flat value minus 1; threshold set after the planning run")),
    ("starved_11", "value", V(1e-6)),
    ("c15_ratio", "bound", dict(min=1.0, basis=CH, note="current of zero net flux at 7 MPa over the largest current of test B")),
    ("i_c", "value", V(1e-6)), ("i_c_1MPa", "value", V(1e-6)), ("K_flip", "value", V(1e-5)), ("nd_flip", "value", V(1e-5)),
    ("perm_ratio_min", "value", V(1e-5)), ("perm_ratio_max", "value", V(1e-5)),
    ("c16_order_dev", "bound", dict(max=0.1, basis="theory", note="last self-convergence order minus 2, largest of four pairs")),
    ("c16_limit_gap", "bound", dict(max=5e-7, basis=CH, note="extrapolated R_m against the closed form")),
    ("c16_step_over_tol", "bound", dict(min=1e3, basis=CH, note="finest grid step over the Newton tolerance; threshold set after the planning run")),
    ("c17_gap", "bound", dict(max=5e-7, basis=CH, note="dry-out permeability against the closed form, three pairs")),
]
ALIAS = {"c5_shift_value_mV": "c5_shift_mV", "c6_share_value": "c6_ohmic_share_40", "low_noc_value_B_mV": "low_noc_B_mV",
         "c10_rms_value_mV": "c10_rms_mV", "c12_lambda_max_value": "c12_lambda_max", "c8_ratio_bar_value_B": "c8_ratio_bar_B"}


def derive(q):
    """Claim values from a result dictionary; a value stated in the text next to its verdict is an alias."""
    return q | {a: q[b] for a, b in ALIAS.items() if b in q}


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)
for _t, _n in (("26", "nernst_40_mV"), ("28", "nernst_55_mV"), ("0.39", "i_c_1MPa")):      # typed in the opening and the description
    claims.says(_t, _n)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("one electron per H2 in the Nernst term", replace(C0, z=1.0), ("penalty", "curves")),
    ("one O2 per H2 in the term with both sides at pressure", replace(C0, o2_per_h2=1.0), ("penalty",)),
    ("Table 1 evaluated at 330 K", replace(C0, T_table=330.0), ("penalty",)),
    ("curves of Fig. 23 read at 0.9 A/cm2", replace(C0, i_read=0.9), ("curves",)),
    ("half length of the bars of Fig. 19 taken for the full length", replace(C0, bar_factor=0.5), ("curves",)),
    ("alpha_cat = 1 in the drawn curves", replace(C0, a_cat=1.0), ("curves",)),
    ("alpha_an = 1 in the drawn curves", replace(C0, a_an=1.0), ("curves",)),
    ("C_H+ = 1200 mol/m3 in the drawn curves", replace(C0, C_H=1200.0), ("curves",)),
    ("Carmo et al.: anode value only", replace(C0, carmo_an_only=True), ("curves",)),
    ("40 C: resistance of 4 MPa in place of 7 MPa", replace(C0, p_high_40=40), ("curves",)),
    ("55 C, 1 MPa: i0cat of 2 MPa forced on the curve", replace(C0, i0cat_55_10=True), ("curves",)),
    ("55 C: 1 MPa in place of 2 MPa as second reference", replace(C0, second_ref=10), ("curves",)),
    ("55 C, 1 MPa: misfit up to 12 mV accepted", replace(C0, open_tol=12e-3), ("curves",)),
    ("1 MPa curves of Fig. 22 in place of Fig. 23", replace(C0, fig_1MPa="22a"), ("curves",)),
    ("paper's K1 kept in the fit without a cathode loss", replace(C0, hold_K1=True), ("refits", "cuts")),
    ("i0an = 1.0e-10 A/cm2 in the refits", replace(C0, i0an=1.0e-10), ("refits", "cuts")),
    ("alpha_an = 1 in the fit with a free i0an only", replace(C0, a_an_anode_route=1.0), ("refits",)),
    ("K1 carried from A to B without the Nernst term", replace(C0, nernst_sign=0.0), ("refits",)),
    ("K1 carried from A to B, Nernst term with the wrong sign", replace(C0, nernst_sign=-1.0), ("refits",)),
    ("test B: the two points with equal voltage left out (sensitivity)", replace(C0, i_max_fit=1.2), ("refits",)),
    ("test B: the bar of the lowest point set to zero in the weights", replace(C0, low_bar_factor=0.0), ("cuts",)),
    ("reduced sets of B: the two points kept (sensitivity)", replace(C0, i_max_drop=np.inf), ("sets",)),
    ("reduced sets of B: no point near zero (sensitivity)", replace(C0, i_zero=0.03), ("sets",)),
    ("alpha_cat = 1 in the reduced sets of B", replace(C0, a_cat=1.0), ("sets",)),
    ("alpha_an = 1 in the reduced sets of B", replace(C0, a_an=1.0), ("sets",)),
    ("D_H+ = 4.5e-9 m2/s (read from Fig. 13) for all tests", replace(C0, D_all=4.5e-9), ("conductivity",)),
    ("K_e in place of K_darcy in the pressure term", replace(C0, K_drop=C0.K_e), ("conductivity",)),
    ("K_texte read as K_darcy in Eq. 60", replace(C0, K_e=C0.K_darcy), ("conductivity",)),
    ("flat-state test with back flow larger than drag", replace(C0, flat_pe=(1.0, 1.7)), ("water",)),
    ("wet-face test without liquid at the cathode face", replace(C0, wet_run="leave only"), ("water",)),
    ("1 MPa in place of 7 MPa in the zero-flux current", replace(C0, dP_ic=0.9e6), ("water",)),
    ("lambda0 = 14", replace(C0, lam0=14.0), ("water", "permeability")),
    ("n_d = 2.5", replace(C0, nd=2.5), ("penalty", "water", "permeability")),
    ("upwind face values in the drag and Darcy terms", replace(C0, face="upwind"), ("ladder",)),
    ("55 C in the finite-volume resistance only", replace(C0, T_fv=328.15), ("ladder",)),
    ("n_d = 2.5 in the finite-volume dry-out only", replace(C0, nd_fv=2.5), ("ladder",)),
    ("Newton tolerance 1e-6", replace(C0, tol=1e-6), ("ladder",)),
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
print(f"{'injected defect or competing reading':<66} {'failed':>6}  verdicts that fail first, then values")
_kind = {n: k for n, k, _ in SPEC}
for r_, _, _ in ROWS:
    hit = sorted([(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_], key=lambda q: _kind[q[0]] == "value")
    print(f"{r_:<66} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; structural: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That there is no cathode loss, or which loss is real. That the authors made an error in
# $K_1$, which they do not print. A cause of the extra resistance or of the penalty. A value of the permeability. Anything about crossover,
# Faraday efficiency, hydrogen drying, transients or liquid held in the cathode chamber, about other stacks, or about pressures
# outside 1 to 7 MPa. That electrolysis under pressure is better or worse than compression afterwards. That the table of Carmo et al. is
# wrong: it lists literature values.

# %% [markdown]
# ## What pymrm adds
#
# The paper asks for a numerical model in place of its zero-dimensional one and for a closer study of the water flows
# through the membrane (p. 1158). The page supplies one part of it, the water balance over the membrane, with
# a cathode row that switches between "water leaves" and "no water enters" inside one Newton solve. For the four law pairs used here closed forms
# exist, so pymrm adds no accuracy on this page; the same class accepts other exponents, which the page does not check, and from its start $w$ = 1 the solve does not converge for every pair (Validation). The Nernst comparison and
# all curve fits, on which the opening rests except its last sentence, are plain NumPy and SciPy.

# %% [markdown]
# ## Reuse
#
# %%
say("- **Budget the pressure penalty from data at your current density,** not from the Nernst term alone: on this stack the step on the fitted curves at 1 A/cm² is <<a:.1f>> times (40 °C) and <<b:.1f>> times (55 °C) "
    "the Nernst term, if water does not dilute the hydrogen and the anode stays near atmospheric pressure. Between the fitted curves the step is smaller than the Nernst term at low current, but the measured 40 °C, 7 MPa points there do not follow this, so do not rely on it.",
    a=B["c1_ratio_40"], b=B["c1_ratio_55"])
say("- **Do not read fitted constants as properties.** Above 0.03 A/cm², $K_1$ and $\\ln i_{0,an}$ act as one constant. $i_{0,cat}$ and $r$ depend on what is assumed beside them: for test B, $r$ is <<r1:.2f>> Ω cm² with the paper's form "
    "and <<r2:.2f>> Ω cm² without a cathode loss. A reference electrode can separate the anode from the cathode. Impedance gives the ohmic resistance. It also gives $i_{0,cat}$, if the arc of the cathode can be told from that of the anode and the current is not much above $2i_{0,cat}$: with the <<i0:.2f>> A/cm² of the paper's fit of test B, the charge-transfer resistance of the cathode at 1 A/cm² is only <<pc:.1f>> % below $RT/(\\alpha_{cat}Fi)$, which does not contain $i_{0,cat}$. "
    "Neither separates $K_1$ from $i_{0,an}$ at these currents: there the charge-transfer resistance of the anode is $RT/(\\alpha_{an}Fi)$, without $i_{0,an}$. For that, $K_1 = E + \\eta_{diff}$ must be known from elsewhere, for instance from the reversible voltage at the temperature and pressures of the cell if $\\eta_{diff}$ is small.",
    i0=_pi, pc=100 * (1 - 1 / np.hypot(1, 2 * _pi)),
    r1=FT["B"]["cat"]["r"], r2=FT["B"]["noc"]["r"])

# %% [markdown]
# - **Check the direction of the water flux first:** `current_zero_flux(cfg, dP)` gives the current at which drag and back flow of a wet membrane
#   cancel. Above it the membrane stays wet in this model, if liquid water touches the anode face.
# - **Other membranes:** change `dm`, `Dw`, `K_darcy`, `nd`, `lam0` and the water viscosity `mu` in `Config` (the default 1.1e-3 Pa s is the printed one;
#   at 80 °C water has about 3.6e-4 Pa s, which makes the zero-flux current about three times larger, see R6). For a membrane other than Nafion change the
#   conductivity law too: `s1` and `s2` in `Config`, and `s_T` for its temperature factor. The resistance uses all three and `w_dry` uses `s1` and `s2`. Pass `peclet_drag(cfg, i)` and `peclet_darcy(cfg, cfg.K_darcy, dP)` to
#   `solve`, and set the exponents in `Membrane(cfg, n, (p, m))`; other exponents are not checked on this page. Where back flow wins, some, such as (2, 1) or (2, 0),
#   can stop with an error or return $w_c$ = 1 beside cell values far outside 0 to 1; at 25 cells round-off decides which (Validation). Do not read $w_c$ alone: use a result
#   only if every value that `solve` returns lies between 0 and 1. Refine the grid when
#   $Pe_{pe}$ is large; the solves behind the claims have $Pe$ up to 15 on 25 to 400 cells. The default `K_darcy` is the printed one,
#   and at 7 MPa it gives the much larger $Pe_{pe}$ printed under Parameters. Where back flow wins, the laws (0, 0) and (1, 0) then return a negative
#   water content or do not converge (last lines of the Validation output). Read $w_c$ below `w_dry(cfg)` as "dry, no steady wet state", not as a result; the resistance
#   is then meaningless too, also when it is positive.
# - **Related pages:** `J3.6` (the same conductivity law in a fuel-cell membrane, with vapour on both sides and no pressure difference), `J3.1` (electrode
#   kinetics alone), `H1.7` (pressure-driven water transport through a dense membrane, without current).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

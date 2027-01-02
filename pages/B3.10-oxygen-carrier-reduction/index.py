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
# title: "Oxygen-carrier reduction kinetics and the fuel-reactor inventory (Abad et al. 2007)"
# description: "The printed reactivities of copper and iron oxygen carriers return the paper's carrier amounts at the stated gas conversion 0.995; in plug flow the step from 0.995 to 0.999 costs 6 to 30 % more of them; the paper's mean concentrations belong to 0.999, an inferred value; a porous particle resolved with pymrm sizes the neglect of pore diffusion."
# categories: [sec:B, struct:S3, struct:S12, tier:T1, data:tier2, phase:gas-solid]
# date: 2026-12-22
# ---
#
# # Oxygen-carrier reduction kinetics and the fuel-reactor inventory (Abad et al. 2007)
#
# **Catalog ID:** `B3.10` · **Structures:** `S3`, `S12` · **Tier:** T1
#
# Abad and co-workers measured how fast a copper, an iron and a nickel oxygen carrier are reduced by H₂ and CO
# (the copper constants are from another work that they cite), fitted shrinking-core grain kinetics, and turned them into the mass of carrier that the fuel reactor of a
# chemical-looping combustor needs per MW of fuel. This page recomputes the printed reactivities and inventories
# with the rounding of the printed inputs, shows what the last part of the fuel conversion costs and which gas
# conversion the copper and iron inventories, the mean concentrations and the text ranges belong to, and resolves the porous carrier particle with pymrm to size the
# neglect of pore diffusion.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B3.10-oxygen-carrier-reduction"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, NumJac, newton, checks.observed_orders and
# checks.find_roots. numpy and scipy: the closed forms, the quadratures and the ODE marches of the reactor.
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


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


def table(head, rows):
    """A Markdown table from a header list and rows of strings."""
    display(Markdown("\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])))


# %% [markdown]
# ## Background
#
# In chemical-looping combustion a metal oxide carries the oxygen from an air reactor to a fuel reactor, so that
# the fuel meets no nitrogen and the CO₂ comes out undiluted. The fuel reactor must hold enough carrier to
# oxidise nearly all the gas while it rises through the bed. The circulation rate of the solids sets how much oxygen is
# supplied; the reaction rate sets the amount held, the solids inventory in kg per MW of fuel, which therefore
# follows from the reduction kinetics. Abad et al. measured the kinetics by thermogravimetry on two carriers supported on
# alumina, Fe60Al-FG and Ni40Al-FG (freeze granulated); the constants of the third, Cu10Al-I (impregnated), are from a
# work of the same authors that the paper cites (its ref 16), and the reactivities at 2.0 MPa from another (its ref 21). They give the inventories for H₂, for CO and for a syngas.
#
# The paper calls its reactor estimate preliminary (pp. 1850 and 1853) and says that "higher solids inventories
# would be necessary" (p. 1852) where the gas exchange between bubbles and emulsion resists. Nothing on this
# page changes that: it tests the paper's printed numbers against each other, and one assumption behind them.

# %% [markdown]
# ## The published model
#
# **Grain kinetics.** The particle is an assembly of grains (Fe, Ni) or of layers on the pore walls (Cu). With
# reaction control in each grain (Eqs. 5 and 6, p. 1847)
#
# $$\text{spheres: } \frac{t}{\tau} = 1-(1-X_r)^{1/3},\quad \tau = \frac{\rho_m r_g}{b\,k\,(C^n-C_{eq}^n)};
# \qquad \text{plates: } \frac{t}{\tau} = X_r,\quad \tau = \frac{\rho_m L}{b\,k\,C^n},$$
#
# with $k = k_{0,p}\,e^{-E/R_gT}$ (Eq. 7) and $k_{0,p} = k_0 (P/P_0)^q$ (Eq. 11, p. 1848). The reactivity
# $dX_r/dt$ is $(3/\tau)(1-X_r)^{2/3}$ for spheres (Eq. 8) and $1/\tau$ for plates (Eq. 9). The equilibrium term
# $C_{eq}$ is used for nickel only (p. 1847). In a gas mixture the rates of H₂ and CO add on copper and iron
# (Eq. 13, p. 1849), while on nickel only the faster gas reacts.
#
# **Fuel reactor.** Solids perfectly mixed, gas in plug flow, no resistance between bubbles and emulsion
# (p. 1850). For one gas (Eq. 14)
#
# $$m^*_{OC} = y_g\,\Delta X_g\,\frac{2 d M_O}{R_{OC}\,\Delta H_c^\circ}\,\frac{\bar\tau}{\Phi},$$
#
# where $\bar\tau$ is taken at a mean gas concentration $\bar C$ (Table 4) and $\Phi$ is the characteristic
# reactivity of the mixed solids. For syngas the balances are integrated over the carrier mass (Eqs. 16a and 16b, p. 1851)
# up to the conversion $X_g$ of Eq. 17.
#
# | symbol | meaning | in the code |
# |---|---|---|
# | $k_0, E, n, q$ | rate constant, activation energy, order, pressure exponent (Table 3) | `Source.kin` |
# | $r_g$, $L$ | grain radius, layer thickness | `kin["l"]` |
# | $R_{OC}$ | oxygen transport capacity, kg O per kg carrier | `carrier["R_OC"]` |
# | $\Phi$ | characteristic reactivity | `characteristic_reactivity` |
# | $d$ | mol O₂ per mol fuel, 1/2 for H₂ and CO | `two_d` $= 2d$ |
# | $m^*_{OC}$ | carrier per MW of fuel, kg/MW | `inventory`, `Syngas` |
#
# **Three steps the paper does not print, derived here** (the characteristic reactivity is also published, see step 2).
#
# 1. *Mean concentration.* With the fuel mole fraction $y$, Eq. 16 for one gas gives
#    $m^* \propto I(n, X_g) = \int_{1-X_g}^{1} y^{-n}\,dy$. Eq. 14 equals this integral when
#    $\bar C/C_{in} = (X_g/I)^{1/n}$. The paper prints no formula for $\bar C$; it says that it "depends on the
#    reaction order of the reacting gas" (p. 1850).
# 2. *Characteristic reactivity.* $\Phi = \Delta X_r/\theta$, where $\theta$ is the mean residence time over $\tau$
#    at which perfectly mixed solids reach the mean conversion $\Delta X_r = 0.3$: $\theta(1-e^{-1/\theta})$ for
#    plates and $3\theta - 6\theta^2 + 6\theta^3(1-e^{-1/\theta})$ for spheres. Adánez et al. (2012, Table 12) print these formulas for any inlet
#    conversion of the solids (at zero they are the ones above), and credit the characteristic reactivity to Abad et al. (2007, Chem. Eng. Sci. 62, 533; ref 17 of the paper).
# 3. *The nickel mixture rule.* H₂ reacts alone until its rate has fallen to that of CO; from there both react
#    "with the same reactivity, corresponding to any of them" (p. 1851), read here as a total uptake equal to that
#    common rate.
#
# ### The resolved particle (the page's extension)
#
# The paper has no model of diffusion inside the particle. It states that "particle sizes in the range 90−250 μm did not affect the
# reaction rates" (p. 1847), adds that this agreed with the authors' own calculations of mass transfer (its ref 30, not
# consulted here), and works with the bulk gas concentration in every grain. The page puts the same
# grain kinetics into a porous sphere with quasi-steady diffusion in the pores:
#
# $$\frac{1}{x^2}\frac{d}{dx}\!\left(x^2\frac{dc}{dx}\right) = \phi^2\,g(\xi)\,c^n,\qquad
# \frac{\partial\xi}{\partial\theta} = -c^n,\qquad \phi^2 = \frac{R^2 S_0}{D_e C_0},$$
#
# with $c = C/C_0$, $\theta = t/\tau(C_0)$, $\xi$ the unreacted fraction of the grain radius ($g = \xi^2$,
# $X = 1-\xi^3$) or of the layer ($g = 1$, $X = 1-\xi$), and $S_0$ the initial fuel uptake per particle volume.
# The measure is the time to half conversion $t_{50}$ and its change from 90 to 250 µm.

# %% [markdown]
# ## Parameters and assumptions
#
# - All kinetic and particle numbers are the paper's Tables 1 and 3; $\Phi$, the maximum conversions on nickel and
#   the pattern syngas are its text (pp. 1851 and 1852).
# - **CHOSEN, heats of combustion:** 241.8 (H₂) and 283.0 (CO) kJ/mol, the standard values with steam as product.
#   The paper prints only 200 kJ/mol for the pattern syngas, which these two return.
# - **CHOSEN, start from the printed reactivities.** Inventories use the reactivities of Table 3, not
#   $k_0$, $E$ and $q$, whose rounding is coarser. The reaction order scales them from 20 % fuel to the bed.
#   On nickel this leaves the equilibrium term out at 20 % fuel, which is a choice: R4 puts it there too.
# - **CHOSEN, equilibrium on nickel:** a constant $y_{eq} = (1-X_{max})\times$ (fuel plus product), from the printed
#   maximum conversions 0.993 (H₂) and 0.989 (CO). The two together also give the water-gas shift constant, so no
#   equilibrium constant is imported.
# - **CHOSEN, particle:** 90 and 250 µm are diameters; 1223 K, 0.1 MPa and 20 % fuel at the surface (the paper does not
#   state the conditions of its size test); cylindrical pores with radius $2\varepsilon/[S_{BET}(1-\varepsilon)\rho_s]$
#   and Knudsen diffusion; oxygen uptake per volume from the measured $R_{OC}$; no gas film; an effect of 5 % on
#   $t_{50}$ as the measure. Three of these readings are changed in R6: the diffusion law, the fuel content and the oxygen uptake.
# - **Rounding.** A printed number *returns* when its half-unit interval overlaps the span of the recomputed value
#   over all half-unit corners of the inputs. Reactivities, $\Phi$, the maximum conversions, $k_0$, $E$, $r_g$, $L$ and
#   $q$ are varied. Orders $n$, $R_{OC}$, $\rho_m$, $T$ and the heats of combustion are taken as exact; R3 shows what
#   this hides for the orders, $R_{OC}$ and the heats.
# - Copper at 1223 K is the paper's extrapolation: its copper kinetics were measured up to 1073 K (p. 1845).

# %% [markdown]
# ## The data
#
# Tables 1 to 4 of the paper, transcribed as printed (tier 2). They are read as text, because the half unit of
# the last printed digit matters. No figure is digitised and no measured conversion curve is used: comparing
# Table 3 with Table 4 tests the paper against itself, not the kinetics against experiment. The check values
# are computed by an independent script, not by the page.

# %%
FILES = [f"abad2007-table{i}.csv" for i in (1, 2, 3, 4)]
TABLES = [load_data(f, page=PAGE, dtype=str) for f in FILES]
_tab = load_data("check_values.csv", page=PAGE)
for f in FILES + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
src = M.Source(*TABLES, reference=dict(zip(_tab.name, _tab.value)))
C0 = M.Config()

# %% [markdown]
# ## PyMRM implementation
#
# pymrm solves the particle; the kinetics, the mean concentrations and the reactor inventories are closed
# forms and quadratures in NumPy and SciPy. In `CarrierParticle`:
#
# - **operators once:** `construct_grad` with $dc/dx = 0$ at the centre and $c = 1$ at the surface, and
#   `construct_div(nu=2)` for the sphere;
# - **one field on shape `(n_r, 1)`** with `NumJac` for the pointwise uptake $\phi^2 g(\xi)c^n$;
# - **the cores are eliminated:** Crank-Nicolson gives $\xi$ at the new time as a function of the local $c$, so
#   `newton` solves for the gas alone in every step;
# - **$t_{50}$ is a root** of the cubic Hermite interpolant of the conversion in the last step, and the critical
#   $\phi^2$ is a root found by `checks.find_roots`, which must report exactly one.
#
# The Crank-Nicolson march and the interpolant are the page's own. Every row of the check table must agree
# within its tolerance before the first result.

# %%
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, src, (name,)))
    TIMES[name] = time.time() - _s
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(src, B), page=PAGE)
_part = [n for n in CHECK if n.startswith(("t50_", "phi2_star_", "slope_", "Dstar_", "tort_star_", "E_tort3_"))]
_syn = [n for n in CHECK if "_syn_" in n]
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
print(f"{len(_part)} rows rest on Chebyshev collocation of the particle, another discretisation than the page's; "
      f"{len(_syn)} are syngas rows by adaptive quadrature;\nthe other {len(CHECK) - len(_part) - len(_syn)} evaluate the "
      "same formulas in other code and guard the transcription only")
assert B["c3_count"] == 6 and B["c4_count"] == 8 and B["c13_gap"] < 1e-6, "stop rule"

# %% [markdown]
# ## Results
#
# ### The message

# %%
_P = {(q["o"], q["g"]): q for q in B["particle_rows"]}
_low = min(B["particle_rows"], key=lambda q: q["lowest"])
NAME = {"Cu": "copper", "Fe": "iron", "Ni": "nickel"}
say("**Abad et al. (2007) give copper and iron oxygen-carrier amounts for a chemical-looping fuel reactor; they follow from the reaction rates printed in the same paper, "
    "<<k:d>> of <<N:d>> for H₂ or CO alone, at 99.5 % fuel and 30 % carrier conversion.** "
    "In the paper's reactor model, with the gas in plug flow and no resistance between bubbles and emulsion, a fuel conversion of 99.9 % takes "
    "<<c:.1f>> to <<d:.1f>> % more copper or iron carrier than one of 99.5 %. "
    "In the page's particle model, going from 90 to 250 µm, which the paper found to have no effect (p. 1847), lengthens "
    "the time to half conversion by less than 5 % while the pore tortuosity factor is below about <<g:.1f>>, or <<j:.1f>> with molecular diffusion, "
    "5 % fuel and the rounded oxygen capacity taken unfavourably. "
    "For nickel only part of the printed amounts returns.",
    k=B["c4_count"], N=len(B["single_rows"]), c=100 * B["c6_cost_min"], d=100 * B["c6_cost_max"],
    g=_P["Fe", "CO"]["t_star"], j=B["r6_lowest_all"])

# %% [markdown]
# ### R1. Reactivities, characteristic reactivity and the mixture tests

# %%
table(["carrier, gas", "P, MPa", "recomputed, 1/s", "span over the corners", "printed", "deviation"],
      [[f"{NAME[q['o']]}, {q['g']}", f"{q['p'] / 1e6:g}", f"{q['value']:.4f}", f"{q['lo']:.4f} to {q['hi']:.4f}",
        q["text"], f"{100 * (q['value'] / q['printed'] - 1):+.1f} %"] for q in B["react_rows"]])
say("<<k:d>> of <<N:d>> printed reactivities return from the printed $k_0$, $E$, $n$ and $q$ (<<c:d>> corners each; "
    "deviations <<a:+.1f>> to <<b:+.1f>> %). Eq. 10 gives grain radii of <<rf:.3g>> m (iron) and <<rn:.3g>> m (nickel); both printed radii, 2.6e-7 and 6.9e-7 m, "
    "lie within the rounding of the BET area.\n\n"
    "Perfect mixing gives $\\Phi$ = <<p1:.4f>> for plates and <<p2:.4f>> for spheres; the paper prints 0.96 and 2.3. The chosen heats of combustion give "
    "<<dh:.1f>> kJ/mol for the pattern syngas (printed: 200).",
    k=B["c1_count"], N=len(B["react_rows"]), c=B["react_rows"][0]["n"], a=100 * B["c1_dev_min"], b=100 * B["c1_dev_max"],
    rf=B["c1_rg_Fe"], rn=B["c1_rg_Ni"], p1=B["c2_phi_plate"], p2=B["c2_phi_sphere"], dh=B["c2_dh_syngas"])
table(["rate with H₂ over rate with CO", "c1: H₂ faster", "c2: similar", "c3: H₂ slower", "c4 (1073 K, 2 MPa)"],
      [[f"{NAME[o]}, {T} K"] + [f"{B['mix'][o, c]:.2f}" for c in ("c1", "c2", "c3", "c4")] for o, T in (("Cu", 1073), ("Fe", 1223), ("Ni", 1223))])
_hot = M.study_mixtures(replace(C0, t_mix_cu=1223.0), src)["mix"]
say("The column heads c1 to c3 give the paper's design of the mixture tests (p. 1845). The printed kinetics reproduce that order for the three carriers. For c4 the paper reports a faster reaction "
    "with H₂ on copper and nickel and about equal rates on iron (p. 1849), in line with the last column. The caption of Fig. 6 gives 1223 K for all "
    "panels, the text and Table 2 give 1073 K for copper; at 1223 K the copper ratios at c2 and c3 would be <<a:.2f>> and <<b:.2f>>: at c2 the two rates would no longer be similar.",
    a=_hot["Cu", "c2"], b=_hot["Cu", "c3"])

# %% [markdown]
# ### R2. Which gas conversion the mean concentrations belong to

# %%
table(["carrier, gas", "order", "printed mean, %", "mean at note a, %", "mean at 0.999, %", "1 − X_g from the printed mean"],
      [[f"{NAME[q['o']]}, {q['g']}", f"{q['n']:g}", q["printed"], f"{q['stated']:.1f}", f"{q['alt']:.1f}",
        f"{q['slip']:.6f} ({q['lo']:.6f} to {q['hi']:.6f})"] for q in B["mean_rows"]])
say("All six slip windows contain 0.001 (<<k:d>> of 6), and they share the range <<a:.6f>> to <<b:.6f>>. The largest upper end is <<m:.5f>>, "
    "while note a of the table means 0.005 (copper, iron) and 0.02 (nickel). At the conversions of note a <<z:d>> of the 6 means round to the printed value. "
    "So the six numbers belong to a gas conversion of 0.999. This inference uses only the printed orders and the definition of the mean derived above; it "
    "does not depend on the reactivities, on $\\Phi$ or on the chosen heats of combustion. The nearest edge is <<e:.2f>> % of the slip away. For nickel, "
    "0.999 lies above the maximum conversion the paper gives (0.993 and 0.989), so a mean with the equilibrium term cannot belong to it; the formula without the term returns them.",
    k=B["c3_count"], a=B["c3_common_lo"], b=B["c3_common_hi"], m=B["c3_slip_max"], z=B["c3_mean_stated_count"], e=100 * B["c3_margin"])
_near = min(B["mean_rows"], key=lambda q: abs(q["alt"] - q["edge"]))
_need = min((q for q in B["mean_rows"]), key=lambda q: abs(q["n_need"] - q["n"]))
say("In units of the printed means the closest is <<g>> on <<o>>, <<a:.2f>> % against an edge of <<b:.2f>> %. The orders are taken as exact; to belong "
    "to the conversions of note a they would have to differ from the printed ones by at least <<d:.2f>> (<<h>> on <<p>>, <<m:.2f>> instead of <<n:g>>).",
    g=_near["g"], o=NAME[_near["o"]], a=_near["alt"], b=_near["edge"], d=abs(_need["n_need"] - _need["n"]), h=_need["g"], p=NAME[_need["o"]],
    m=_need["n_need"], n=_need["n"])
table(["range in the text (p. 1851), kg/MW", "copper or iron cell it matches", "cell scaled from 0.995 to 0.999", "span of the scaled cell"],
      [[f"{q['end']} ({('0.1', '2.0')[q['i']]} MPa)", f"{NAME[q['o']]}, {q['g']}: {src.inventory[q['o'], q['g'], q['i']]}", f"{q['value']:.1f}",
        f"{q['lo']:.1f} to {q['hi']:.1f}"] for q in B["text_rows"]])
say("The text quotes inventories \"ranging from 17 to 41 kg MW$^{-1}$ at atmospheric pressure and from 14 to 43 at 2.0 MPa\" (p. 1851). The copper and iron "
    "cells of Table 4 for one gas run from 15 to 34 and from 13 to 38. Scaled to 0.999 with the ratio $I(n, 0.999)/I(n, 0.995)$, the smallest and the largest scaled cell "
    "return all four ends (<<k:d>> of 4). Nickel is left out of this comparison; its H₂ entry at 0.1 MPa, 16 kg/MW, lies outside the quoted range.", k=B["c5_count"])

# %% [markdown]
# ### R3. Inventories for one gas, and the cost of the last part of the fuel

# %%
table(["carrier, gas", "P, MPa", "printed", "at 0.995", "span", "at 0.999", "span"],
      [[f"{NAME[q['o']]}, {q['g']}", ("0.1", "2.0")[q["i"]], q["printed"], f"{q['value']:.2f}", f"{q['lo']:.2f} to {q['hi']:.2f}",
        f"{q['alt']:.2f}", f"{q['alt_lo']:.2f} to {q['alt_hi']:.2f}"] for q in B["single_rows"]])
_R = B["single_rows"]
_f = {g: (max((float(q["printed"]) - 0.5) / q["hi"] for q in _R if q["g"] == g), min((float(q["printed"]) + 0.5) / q["lo"] for q in _R if q["g"] == g)) for g in M.GASES}
_dh = {"H2": C0.dh_h2, "CO": C0.dh_co}
_miss = max((q for q in _R if q["alt_overlap"] < 0), key=lambda q: q["alt_overlap"])
_edge = float(_miss["printed"]) + M.half_unit(_miss["printed"])
_n = src.order(_miss["o"], _miss["g"])
# inventory goes as 1/dH and as the slip integral of the order
assert _miss["alt_lo"] > _edge and _miss["alt_lo"] * M.Y_REF ** -C0.dn * M.slip_integral(_n - C0.dn, 1 - C0.x_alt) / M.slip_integral(_n, 1 - C0.x_alt) < _edge
say("At the conversion of note a, <<k:d>> of <<N:d>> entries return (kg/MW; <<c:d>> corners each), with deviations of <<a:+.1f>> to <<b:+.1f>> %. At 0.999 "
    "<<k2:d>> of <<N:d>> return, and the values are <<a2:.1f>> to <<b2:.1f>> % above the table. The nearest of these, <<mg>> on <<mo>> at <<mp>> MPa, misses by "
    "<<gap:.2f>> kg/MW: a heat of combustion of <<dh:.1f>> instead of <<dh0:g>> kJ/mol, or an order <<dn:g>> lower at the same reactivity at 20 % fuel, would return it. The first-order and order 0.8 "
    "entries carry the distinction between 0.995 and 0.999. The count of 8 holds for a heat of combustion between <<h1:.0f>> and "
    "<<h2:.0f>> kJ/mol for H₂ and between <<c1:.0f>> and <<c2:.0f>> kJ/mol for CO, cell by cell. The value of H₂ with liquid water as product, 285.8 kJ/mol, lies outside.",
    k=B["c4_count"], N=len(_R), c=_R[0]["n"], a=100 * B["c4_dev_min"], b=100 * B["c4_dev_max"], k2=B["c4_count_alt"], a2=100 * B["c4_alt_dev_min"],
    b2=100 * B["c4_alt_dev_max"], mg=_miss["g"], mo=NAME[_miss["o"]], mp=("0.1", "2.0")[_miss["i"]], gap=_miss["alt_lo"] - _edge,
    dh=_dh[_miss["g"]] * _miss["alt_lo"] / _edge, dh0=_dh[_miss["g"]], dn=C0.dn, h1=_dh["H2"] / _f["H2"][1], h2=_dh["H2"] / _f["H2"][0], c1=_dh["CO"] / _f["CO"][1], c2=_dh["CO"] / _f["CO"][0])
_o = {k: (a, b) for k, a, b in B["order_rows"]}
say("**What the exact inputs hide.** Changing the order by ±0.05 at a fixed reactivity at 20 % fuel moves the inventories by <<a:+.1f>> to <<b:+.1f>> % for CO on iron and by "
    "<<c:+.1f>> to <<d:+.1f>> % for H₂ on copper. $R_{OC}$ enters as $1/R_{OC}$: the half unit of the copper value 0.02 alone is "
    "<<r:.0f>> % of it. The close return is agreement between printed numbers; it does not measure $R_{OC}$ or the order.",
    a=100 * _o["Fe", "CO"][0], b=100 * _o["Fe", "CO"][1], c=100 * _o["Cu", "H2"][0], d=100 * _o["Cu", "H2"][1], r=100 * 0.005 / src.carrier["Cu"]["R_OC"])
table(["carrier, gas (order)", "more carrier from 0.995 to 0.999", "Eq. 14 at 0.995 with the printed mean, over the integral"],
      [[f"{NAME[o]}, {g} ({src.order(o, g):g})", f"{100 * B['cost'][o, g]:.1f} %", f"{B['eq14'][o, g]:.3f}"] for o, g in B["cost"]])

# %%
COL = {0.5: "C4", 0.6: "C1", 0.8: "C0", 1.0: "C3"}
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
x = np.arange(len(_R))
ax[0].errorbar(x, [q["value"] for q in _R], yerr=[[q["value"] - q["lo"] for q in _R], [q["hi"] - q["value"] for q in _R]], fmt="o", color="C0",
               capsize=3, label="recomputed, $X_g$ = 0.995")
ax[0].errorbar(x, [q["alt"] for q in _R], yerr=[[q["alt"] - q["alt_lo"] for q in _R], [q["alt_hi"] - q["alt"] for q in _R]], fmt="^", color="C3",
               capsize=3, label="recomputed, $X_g$ = 0.999")
ax[0].plot(x, [float(q["printed"]) for q in _R], "k_", ms=18, mew=2, label="Table 4")
ax[0].set_xticks(x, [f"{q['o']} {q['g']}\n{('0.1', '2.0')[q['i']]} MPa" for q in _R], fontsize=7)
ax[0].set(ylabel="carrier, kg/MW", ylim=(0, 50), title="Inventories for one gas")
ax[0].legend(fontsize=8)
s = np.geomspace(5e-4, 5e-2, 200)
for n in (0.5, 0.6, 0.8, 1.0):
    ax[1].plot(s, [100 * M.mean_fraction(n, v) for v in s], color=COL[n], label=f"order {n:g}")
    ax[2].plot(s, [M.slip_integral(n, v) / M.slip_integral(n, 5e-3) for v in s], color=COL[n], label=f"order {n:g}")
for q in B["mean_rows"]:
    ax[1].plot(1e-3, float(q["printed"]), "o", mfc="none", color=COL[q["n"]])
ax[1].plot([], [], "ko", mfc="none", label="Table 4, drawn at 0.001")
for a in ax[1:]:
    a.set_xscale("log")
    a.invert_xaxis()
    a.axvline(5e-3, color="0.5", ls=":")
    a.set_xlabel("unconverted fuel $1 - X_g$ (dotted: 0.005)")
ax[1].set(ylabel="mean fuel fraction, %", title="Mean concentration")
ax[2].set(ylabel="carrier over carrier at 0.995", title="Cost of the last fuel")
ax[1].legend(fontsize=8)
ax[2].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R4. Nickel with one gas

# %%
_N = {(q["g"], q["i"], q["label"]): q for q in B["nickel_rows"]}
table(["gas", "P, MPa", "printed", "with $C_{eq}$", "span", "without $C_{eq}$", "span", "with, as $(C-C_{eq})^n$", "span", "with $C_{eq}$ also at 20 % fuel", "span"],
      [[g, ("0.1", "2.0")[i], _N[g, i, "with"]["printed"]] + [t for lab in ("with", "without", "with_pow", "both") for t in
        (f"{_N[g, i, lab]['value']:.1f}", f"{_N[g, i, lab]['lo']:.1f} to {_N[g, i, lab]['hi']:.1f}")] for g in M.GASES for i in (0, 1)])
say("Eq. 5 prints the equilibrium term as $C^n - C_{eq}^n$. In that form <<a:d>> of 2 H₂ entries and <<b:d>> of 2 CO entries return with the term, and "
    "<<c:d>> of 2 and <<d:d>> of 2 without it. Written as $(C - C_{eq})^n$, which the paper does not print, the term returns <<x:d>> of 4 with one "
    "treatment for both gases. The page records this and does not "
    "decide which form was used. Here the term acts in the bed only; the reactivity of Table 3 at 20 % fuel is scaled with $C^n$. "
    "With the term in both places (last two columns) <<y:d>> of 4 entries return (<<h1:.1f>>, <<h2:.1f>>, <<c1:.1f>> and <<c2:.1f>> kg/MW), but the printed $k_0$, $E$ and $n$ "
    "then give <<rb:.3f>> 1/s for the H₂ reactivity of Table 3 at 0.1 MPa, against <<rp>> printed and <<rf:.3f>> without the term. "
    "The page keeps the term in the bed only because of H₂: at 0.1 MPa its reactivity without the term is closer to the printed one. For CO at 0.1 MPa the constants give <<cf:.4f>> without and <<cb:.4f>> with the term, and the printed <<cp>> lies between them.",
    a=B["c7_H2_with"], b=B["c7_CO_with"], c=B["c7_H2_without"], d=B["c7_CO_without"], x=B["c7_pow_count"], y=B["c7_both_count"],
    h1=B["nib_H2_0.1"], h2=B["nib_H2_2.0"], c1=B["nib_CO_0.1"], c2=B["nib_CO_2.0"], rb=B["c7_react_H2_both"], rf=B["c7_react_H2_free"],
    rp=src.react_text["Ni", "H2"][0], cf=B["c7_react_CO_free"], cb=B["c7_react_CO_both"], cp=src.react_text["Ni", "CO"][0])

# %% [markdown]
# ### R5. Syngas at 2.0 MPa

# %%
LABEL = {"Cu": "copper, rates add", "Fe": "iron, rates add", "Cu_wgs": "copper, rates add, shift equilibrium", "Fe_wgs": "iron, rates add, shift equilibrium",
         "Ni_wgs": "nickel, faster gas, shift equilibrium", "Ni_added": "nickel, if the rates added (text, p. 1852)", "Ni": "nickel, faster gas"}
table(["case", "recomputed, kg/MW", "span", "printed", "returns"],
      [[LABEL[q["key"]], f"{q['value']:.1f}", f"{q['lo']:.1f} to {q['hi']:.1f}", q["printed"], "yes" if q["overlap"] >= 0 else "**no**"] for q in B["syngas_rows"]])
say("<<k:d>> of the first 6 numbers return (<<c:d>> corners each). The seventh, 49 kg/MW for nickel without the shift, does not: its lowest corner is <<l:.1f>>. "
    "The maximum conversion of the syngas on nickel is <<x:.5f>> (printed: 0.988). H₂ and CO react equally fast on nickel from <<s:.1f>> kg/MW on; the paper says about 4. On copper "
    "<<y:.2f>> % H₂ is left at 10 kg/MW, beyond which the paper has only CO reacting. The shift constant from the two maximum conversions is <<w:.3f>>.",
    k=B["c8_count"], c=B["syngas_rows"][0]["n"], l=B["c9_low"], x=B["c10_xmax"], s=B["syn_switch"], y=100 * B["syn_h2_at_10"], w=B["k_wgs"])
table(["equilibrium term for", "faster gas (49)", "span", "equal rates from (about 4)", "rates added (36)", "with shift (34)", "maximum conversion (0.988)", "returned", "equal rates agree with Fig. 8a"],
      [[q["name"], f"{q['total']:.1f}", f"{q['lo']:.1f} to {q['hi']:.1f}", f"{q['switch']:.1f}", f"{q['added']:.1f}", f"{q['wgs']:.1f}", f"{q['xmax']:.4f}", f"{q['hits']} of 4", "yes" if q["fig8a"] >= 0 else "no"]
       for q in B["reading_rows"]])
_Q = {q["name"]: q for q in B["reading_rows"]}
assert _Q["both"]["hits_switch"] == _Q["CO only"]["hits_switch"]
say("The table scores five readings of the equilibrium term of Eq. 5 on nickel; the last puts the term also into the reactivity of Table 3 at 20 % fuel (R4). "
    "None of the five returns all four numbers; the best returns <<m:d>>. With the term for CO only, <<t>> does return (<<lo:.1f>> to <<hi:.1f>>) and the rates become equal at <<s:.1f>> kg/MW, "
    "close to the paper's \"about <<u>>\", but <<v>> and <<w>> do not. With the \"about <<u>>\" counted, both readings return <<k:d>> of 5. "
    "Fig. 8a draws the change at about <<f:.1f>> kg/MW (a hand read, $\\pm$ <<fh:.1f>>), which agrees with the term for both gases (<<sb:.1f>>, span <<sbl:.1f>> to <<sbh:.1f>>) and not with CO only "
    "(<<sc:.1f>>, span <<scl:.1f>> to <<sch:.1f>>). The page uses the term for both gases, as Eq. 5 is printed.",
    m=max(q["hits"] for q in B["reading_rows"]), t=src.syngas["Ni", False], lo=_Q["CO only"]["lo"], hi=_Q["CO only"]["hi"],
    s=_Q["CO only"]["switch"], u=M.TEXT["ni_switch"], v=src.syngas["Ni", True], w=M.TEXT["xmax_syngas"], k=_Q["both"]["hits_switch"],
    f=M.FIG8A_SWITCH[0], fh=M.FIG8A_SWITCH[1], sb=_Q["both"]["switch"], sbl=_Q["both"]["switch_lo"], sbh=_Q["both"]["switch_hi"],
    sc=_Q["CO only"]["switch"], scl=_Q["CO only"]["switch_lo"], sch=_Q["CO only"]["switch_hi"])

# %% [markdown]
# ### R6. The porous particle: what would make its size matter

# %%
table(["carrier, gas", "pore radius, nm", "Knudsen $D_K$, m²/s", "critical $\\phi^2$", "critical $D_e$, m²/s", "tortuosity for 5 %", "size effect at tortuosity 3"],
      [[f"{NAME[q['o']]}, {q['g']}", f"{1e9 * q['r_pore']:.0f}", f"{q['d_k']:.2e}", f"{B['phi2_' + M.law_tag(src.order(q['o'], q['g']), q['o'] != 'Cu')]:.4f}",
        f"{q['d_star']:.2e}", f"{q['t_star']:.1f}", f"{100 * q['effect']:.2f} %"] for q in B["particle_rows"]])
say("The critical $\\phi^2$ is that of the 250 µm particle at which $t_{50}$ is 5 % longer than at 90 µm. The tortuosity that gives it is smallest for CO on iron and on copper "
    "(at most <<a:.2f>>) and at least <<b:.2f>> for the other four. At a tortuosity factor of 3 the largest size effect is <<c:.2f>> % (threshold 5 %); that verdict turns over at "
    "<<t:.1f>>, the smallest value in the table.", a=B["c15_small_max"], b=B["c15_large_min"], c=100 * B["c16_effect_max"], t=min(q["t_star"] for q in B["particle_rows"]))
table(["tortuosity for 5 %", "as chosen", "molecular diffusion in series", "5 % fuel at the surface", "uptake from $(1-\\varepsilon)\\rho_m$", "first two together"],
      [[f"{NAME[q['o']]}, {q['g']}", f"{q['t_star']:.1f}", f"{q['series']:.1f}", f"{q['dilute']:.1f}", f"{q['grain']:.1f}" if q["o"] != "Cu" else "same", f"{q['lowest']:.1f}"] for q in B["particle_rows"]])
_gr = min((q for q in B["particle_rows"] if q["o"] != "Cu"), key=lambda q: q["lowest"] * q["grain"] / q["t_star"])
# the critical tortuosity goes as 1/R_OC; half unit of the printed R_OC: 0.005
_two = [[_P[o, "CO"]["t_star"] / (1 + h / src.carrier[o]["R_OC"]) for h in (0.005, -0.005)] for o in ("Fe", "Cu")]
say("The last table changes one reading at a time and then the first two together. Molecular diffusion uses binary diffusivities in N₂ of 7.8e-5 (H₂) and 2.0e-5 m²/s (CO) at 298 K, scaled with $T^{1.75}$ (CHOSEN "
    "round values, not from the paper); 5 % fuel is the lowest content in the paper's kinetic tests (p. 1845); $\\rho_m$ is the printed molar density of the grains, so this reading counts all the solid of the iron and nickel carriers as active oxide (Table 1: 60 and 40 wt %), an upper bound on the uptake; it is not applied to copper. The order of the six cases depends on these readings: "
    "with molecular diffusion and 5 % fuel together, <<jg>> on <<jo>> comes out lowest, at <<j:.1f>>. The rounding of $R_{OC}$ alone spreads the chosen values over <<f0:.1f>> to <<f1:.1f>> (CO on iron) and <<c0:.1f>> to <<c1:.1f>> (CO on copper), so these two "
    "are not ranked against each other. With the rounding of $R_{OC}$ taken the unfavourable way as well (the printed capacity rounded up), the lowest of all becomes <<ja:.1f>>; the uptake from the grain density is not included in it, and together with molecular diffusion and 5 % fuel it gives <<gu:.1f>> for <<gg>> on <<go>>. Gas stored in the pores is at most <<s:.1e>> of the oxygen in the solid, which justifies the quasi-steady gas. A gas film is left out; the paper found no effect of gas flow rate or "
    "sample weight (p. 1847). A film would lower these values.",
    jg=_low["g"], jo=NAME[_low["o"]], j=_low["lowest"], ja=B["r6_lowest_all"], f0=_two[0][0], f1=_two[0][1], c0=_two[1][0], c1=_two[1][1], s=B["r6_storage"],
    gu=_gr["lowest"] * _gr["grain"] / _gr["t_star"], gg=_gr["g"], go=NAME[_gr["o"]])

# %%
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
_part40 = M.CarrierParticle(1.0, True, 40)
_ph3, _pcrit = _P["Fe", "CO"]["phi2"], B["phi2_sph1.0"]
for p2, col, lab in ((_ph3, "C0", "tortuosity 3"), (_pcrit, "C3", f"tortuosity {_P['Fe', 'CO']['t_star']:.1f}"), (4 * _pcrit, "C2", f"tortuosity {4 * _P['Fe', 'CO']['t_star']:.0f}")):
    _, c, xi = _part40.march(p2, 40)
    ax[0].plot(_part40.x_c, c[:, 0], color=col, label=lab)
    ax[1].plot(_part40.x_c, 1 - xi[:, 0] ** 3, color=col, label=lab)
ax[0].set(xlabel="$r/R$", ylabel="pore gas $C/C_0$", ylim=(0, 1.02), title="CO in the iron carrier, 250 µm, near $t_{50}$")
ax[1].set(xlabel="$r/R$", ylabel="solid conversion", ylim=(0, 1), title="Solid at the same instant")
for a in ax[:2]:
    a.legend(fontsize=8)
_T = np.geomspace(1, 100, 13)
for (o, g), q in _P.items():
    n, sp = src.order(o, g), o != "Cu"
    p2 = q["phi2"] / C0.tortuosity * _T
    ok = p2 < 4
    ax[2].loglog(_T[ok], [100 * M.size_effect(v, n, sp, 20) for v in p2[ok]], {"Cu": "C1", "Fe": "C3", "Ni": "C2"}[o] + ("-" if g == "CO" else "--"),
                 label=f"{NAME[o]}, {g}")
ax[2].axhline(5, color="0.4", ls=":")
ax[2].set(xlabel="tortuosity factor", ylabel="$t_{50}$ at 250 µm over 90 µm, minus 1, %", title="Size effect (dotted: 5 %)", ylim=(0.05, 30))
ax[2].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## Validation
#
# Three routes are independent of the page's main ones: an ODE march of the reactor balances, Chebyshev
# collocation of the particle (in the check table), and the particle's behaviour at small $\phi^2$.

# %%
say("**Reactor.** Eqs. 16a and 16b integrated in $m^*$ give the four single-gas inventories at 0.1 MPa within $10^{-8}$ (here <<a:.1e>>) and the six syngas numbers with an "
    "explicit rate law within $10^{-6}$ (here <<b:.1e>>). For nickel with the faster gas only, the march is told that only the faster gas reacts, with the choice smoothed over "
    "$10^{-4}$ of the CO inlet rate, and nothing about what follows when the rates meet; it gives the page's value within $10^{-3}$ (here <<c:.1e>>). So the common rate after that point follows from the rule. "
    "Both routes share the rate laws, $\\Phi$ and the heats of combustion.", a=B["march_gap_single"], b=B["march_gap"], c=B["march_gap_faster"])
table(["order, grains", "N = 10", "20", "40", "80", "order from three grids", "order against Chebyshev", "limit minus Chebyshev, relative"],
      [[f"{q['n']:g}, {'spheres' if q['sphere'] else 'plates'}"] + [f"{v:.8f}" for v in q["values"]] + [", ".join(f"{v:.3f}" for v in q["orders"]),
        ", ".join(f"{v:.3f}" for v in q["reference_orders"]), f"{CHECK['t50_phi2_1_' + M.law_tag(q['n'], q['sphere'])]:+.1e}"] for q in B["order_table"]])
say("**Particle.** The table gives $t_{50}/\\tau$ at $\\phi^2 = 1$ on $N$ cells and $N$ steps to the kinetic half time. The orders from three successive grids run from <<a:.3f>> to <<b:.3f>>; the window "
    "1.95 to 2.05 was fixed for this definition before the run. Against the Chebyshev values they run from <<c:.3f>> to <<d:.3f>>. The limit from $N$ = 40 and 80 agrees with Chebyshev collocation "
    "within <<e:.1e>> (window $10^{-6}$), and the critical $\\phi^2$ from $N$ = 20 and 40 within <<f:.1e>> (window $10^{-5}$). The smallest relative difference between the two finest grids is "
    "<<g:.1e>>, far above the round-off.",
    a=B["c12_order_min"], b=B["c12_order_max"], c=B["c12_ref_order_min"], d=B["c12_ref_order_max"], e=B["c13_gap"], f=B["c14_gap"], g=B["c12_finest"])
say("**Limits.** For small $\\phi^2$ the derived slopes of $\\ln t_{50}$ are $n/15$ (plates) and $n/[90(1-2^{-1/3})]$ (spheres); the particle returns the five slopes within <<s:.1e>> relative at $\\phi^2 = 10^{-3}$. "
    "Without diffusion resistance $t_{50}/\\tau$ is 1/2 or $1-2^{-1/3}$. The scheme returns these to below $10^{-10}$ (here <<k:.1e>>), an identity: the cores then move linearly in time and the interpolant is exact.",
    s=B["r6_slope_gap"], k=B["r6_kinetic_gap"])

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time
# and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_count", "exact", dict(margin=B["c1_margin"], min_margin=0.05, note="of 12 reactivities; margin in half units")),
    ("c1_dev_max", "bound", dict(max=0.07, basis=CH, note="recomputed over printed reactivity, minus 1")),
    ("c1_dev_min", "bound", dict(min=-0.07, basis=CH, note="the same, smallest")),
    ("c1_rg_Fe", "value", V(1e-9)), ("c1_rg_Ni", "value", V(1e-9)),
    ("c1_rg_count", "exact", dict(note="of 2 grain radii of Eq. 10 within the rounding of the BET area")),
    ("c2_phi_plate", "value", V(1e-9)), ("c2_phi_sphere", "value", V(1e-9)),
    ("c2_rounds", "exact", dict(note="of 2, Phi rounds to the printed 0.96 and 2.3")),
    ("c2_dh_syngas", "value", V(1e-6)),
    ("c3_count", "exact", dict(margin=B["c3_margin"], min_margin=1e-3, note="of 6 slip windows that contain 0.001; margin relative to the slip")),
    ("c3_slip_max", "bound", dict(max=2e-3, basis=CH, note="largest slip any printed mean allows; note a means 5e-3")),
    ("c3_common_lo", "value", V(1e-6)), ("c3_common_hi", "value", V(1e-6)),
    ("c3_mean_stated_count", "exact", dict(note="of 6 means at the conversion of note a that round to the printed one")),
    ("c5_count", "exact", dict(margin=B["c5_margin"], min_margin=0.05, note="of 4 ends of the ranges in the text; margin in half units")),
    *[(f"m_{o}_{g}_{p}", "value", V(1e-6)) for p in ("0.1", "2.0") for o, g in M.PAIRS[:4]],
    ("c4_count", "exact", dict(margin=B["c4_margin"], min_margin=0.05, note="of 8 copper and iron inventories at 0.995; margin in half units")),
    ("c4_absdev", "bound", dict(max=0.04, basis=CH, note="largest deviation; half a unit of the printed 13 is 3.8 %")),
    ("c4_dev_min", "value", V(1e-4)), ("c4_dev_max", "value", V(1e-4)),
    ("c4_count_alt", "exact", dict(margin=B["c4_margin_alt"], min_margin=0.02, note="of 8 at 0.999")),
    ("c4_alt_dev_min", "value", V(1e-4)), ("c4_alt_dev_max", "value", V(1e-4)),
    ("c6_cost_min", "value", V(1e-6)), ("c6_cost_max", "value", V(1e-6)),
    ("c6_eq14_CuH2", "value", V(1e-6)), ("c6_eq14_FeCO", "value", V(1e-6)),
    ("r3_order_min", "value", V(1e-4)), ("r3_order_max", "value", V(1e-4)),
    *[(f"c7_{g}_{w}", "exact", dict(margin=B[f"c7_{g}_{w}_margin"], min_margin=0.05, note=f"of 2 nickel {g} entries that return {w} Ceq; margin in half units"))
      for g in M.GASES for w in ("with", "without")],
    ("c7_pow_count", "exact", dict(margin=B["c7_pow_margin"], min_margin=0.05, note="of 4 nickel entries that return with (C - Ceq)^n; margin in half units")),
    *[(f"c7_{g}_{w}_dev", "value", V(1e-4)) for g in M.GASES for w in ("with", "without")],
    ("c7_both_count", "exact", dict(margin=B["c7_both_margin"], min_margin=0.05, note="of 4 nickel entries that return with Ceq also in the reactivity at 20 % fuel; margin in half units")),
    *[(f"nib_{g}_{p}", "value", V(1e-4)) for g in M.GASES for p in ("0.1", "2.0")],
    ("nib_syn_faster", "value", V(1e-6)), ("nib_syn_wgs", "value", V(1e-6)),
    ("nib_syn_faster_ok", "exact", dict(margin=B["nib_syn_faster_margin"], min_margin=0.05, note="1 if the nickel syngas number 49 returns with Ceq also at 20 % fuel; margin in half units")),
    ("nib_syn_wgs_ok", "exact", dict(margin=B["nib_syn_wgs_margin"], min_margin=0.05, note="1 if the nickel syngas number 34 returns with Ceq also at 20 % fuel; margin in half units")),
    ("c7_react_H2_free", "value", V(1e-4)), ("c7_react_H2_both", "value", V(1e-4)),
    ("fig8a_both", "exact", dict(margin=B["fig8a_both_margin"], min_margin=0.05, note="1 if the equal-rate window with the term for both gases contains the hand read of Fig. 8a; margin in reading errors")),
    ("fig8a_co", "exact", dict(margin=B["fig8a_co_margin"], min_margin=0.05, note="1 if the equal-rate window with the term for CO only contains the hand read of Fig. 8a; margin in reading errors")),
    *[(f"syn_{k}", "value", V(1e-6)) for k in ("Cu", "Fe", "Cu_wgs", "Fe_wgs", "Ni_wgs", "Ni_added", "Ni")],
    ("c8_count", "exact", dict(margin=B["c8_margin"], min_margin=0.05, note="of 6 syngas numbers; margin in half units")),
    ("c9_low", "bound", dict(min=49.5, basis=CH, note="lowest corner of the entry printed as 49, kg/MW")),
    ("c9_high", "value", V(1e-6)),
    ("syn_switch", "value", V(1e-6)), ("syn_h2_at_10", "value", V(1e-6)), ("k_wgs", "value", V(1e-6)),
    ("c10_xmax", "value", V(1e-6)), ("c10_rounds", "exact", dict(note="1: rounds to the printed 0.988")),
    *[(f"read_{k}_hits", "exact", dict(note="of 4 printed nickel syngas numbers returned under this reading")) for k in ("both", "co", "h2", "none")],
    ("march_gap_single", "bound", dict(max=1e-8, basis="tolerance", note="ODE march against the closed form, 4 inventories")),
    ("march_gap", "bound", dict(max=1e-6, basis="tolerance", note="ODE march against the quadratures, 6 syngas numbers")),
    ("march_gap_faster", "bound", dict(max=1e-3, basis="tolerance", note="the same for the faster gas, choice smoothed over 1e-4")),
    ("c11_c1_min", "bound", dict(min=1.5, basis=CH, note="H2 over CO rate at c1, smallest of 3 carriers")),
    ("c11_c2_absdev", "bound", dict(max=0.2, basis=CH, note="distance of the ratio from 1 at c2, largest of 3")),
    ("c11_c3_max", "bound", dict(max=0.6, basis=CH, note="ratio at c3, largest of 3")),
    *[(f"c11_c4_{o}", "value", V(1e-6)) for o in M.CARRIERS],
    ("c12_order_dev", "bound", dict(max=0.05, basis="theory", note="distance from 2 of the orders from three grids, 5 laws, 2 orders each")),
    ("c12_order_min", "value", V(1e-4)), ("c12_order_max", "value", V(1e-4)),
    ("c12_ref_order_min", "value", V(1e-3)), ("c12_ref_order_max", "value", V(1e-3)),
    ("c12_finest", "bound", dict(min=1e-7, basis=CH, note="smallest relative change of t50 from N = 40 to 80, against round-off")),
    ("c13_gap", "bound", dict(max=1e-6, basis="tolerance", note="t50 limit against Chebyshev collocation, 5 laws")),
    ("c14_gap", "bound", dict(max=1e-5, basis="tolerance", note="critical phi2 against Chebyshev collocation, 5 laws")),
    ("r6_slope_gap", "bound", dict(max=1e-3, basis="theory", note="small-phi2 slope against the derived one, 5 laws")),
    ("r6_kinetic_gap", "bound", dict(max=1e-10, basis="identity", note="t50 without diffusion resistance; exact by construction")),
    *[(f"tstar_{o}_{g}", "value", V(1e-5)) for o, g in M.PAIRS],
    ("c15_small_max", "bound", dict(max=5.0, basis=CH, note="critical tortuosity, CO on iron and copper")),
    ("c15_large_min", "bound", dict(min=8.0, basis=CH, note="critical tortuosity, the other four")),
    ("c16_effect_max", "bound", dict(max=0.05, basis=CH, note="largest size effect at tortuosity 3, six cases")),
    ("r6_series_FeCO", "value", V(1e-5)), ("r6_lowest", "value", V(1e-5)),
    ("r6_round_FeCO", "value", V(1e-5)), ("r6_lowest_all", "value", V(1e-5)), ("r6_storage", "value", V(1e-6)),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("no pressure factor (q = 0)", replace(C0, use_q=False), ("kinetics", "mixtures")),
    ("reactivities of Table 3 at 1123 K", replace(C0, t_kinetics=1123.0), ("kinetics", "nickel")),
    ("Eq. 10 with 2 instead of 3 (cylinders)", replace(C0, eq10_factor=2.0), ("kinetics",)),
    ("solids in plug flow instead of mixed", replace(C0, solids="plug"), ("kinetics",)),
    ("heat of combustion of H2 with liquid water", replace(C0, dh_h2=285.8), ("kinetics", "single")),
    ("mean concentrations read with order 1 for all", replace(C0, cbar_order=1.0), ("mean",)),
    ("mean concentrations read with order 0.9 for all", replace(C0, cbar_order=0.9), ("mean",)),
    ("text ranges at 0.998 instead of 0.999", replace(C0, x_text=0.998), ("mean",)),
    ("note a read as 0.999", replace(C0, x_stated=0.999), ("mean", "single")),
    ("competing conversion 0.995 instead of 0.999", replace(C0, x_alt=0.995), ("single",)),
    ("d = 1 instead of 1/2", replace(C0, two_d=2.0), ("single", "nickel", "syngas", "readings")),
    ("Eq. 14 with the mean concentration of 0.995", replace(C0, printed_cbar=False), ("single",)),
    ("order varied by 0.1 instead of 0.05", replace(C0, dn=0.1), ("single",)),
    ("nickel: maximum conversion 0.9999", replace(C0, x_max=0.9999), ("nickel",)),
    ("Phi = 2.0 for spherical grains", replace(C0, phi_sphere=2.0), ("nickel", "readings")),
    ("Phi = 3.0 for spherical grains", replace(C0, phi_sphere=3.0), ("readings",)),
    ("copper: only the faster gas reacts", replace(C0, cu_rule="max"), ("syngas",)),
    ("water-gas shift constant upside down", replace(C0, k_wgs_power=-1.0), ("syngas",)),
    ("nickel syngas: equilibrium term for CO only", replace(C0, eq_gases=("CO",)), ("syngas",)),
    ("ODE march only: Phi 1 % too high", replace(C0, march_phi=1.01), ("march",)),
    ("copper mixture tests at 1223 K (caption of Fig. 6)", replace(C0, t_mix_cu=1223.0), ("mixtures",)),
    ("H2 and CO contents of c1 exchanged", replace(C0, swap_c1=True), ("mixtures",)),
    ("particle: backward Euler for the cores", replace(C0, implicitness=1.0), ("orders", "limits")),
    ("particle: divergence of a slab", replace(C0, nu=0), ("orders", "limits", "particle")),
    ("particle: refinement study at phi2 = 1e-6", replace(C0, phi2_orders=1e-6), ("orders",)),
    ("particle: time to 55 % against the closed form for 50 %", replace(C0, x_target=0.55), ("limits",)),
    ("particle: tortuosity 5 instead of 3", replace(C0, tortuosity=5.0), ("particle",)),
    ("particle: pure fuel at the surface", replace(C0, y_particle=1.0), ("particle",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = M.run(cfg, src, only)
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<58} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** Where the 0.999 came from, or that anything is amiss in the copper and iron inventories, the mean
# concentrations or the text ranges: each belongs to its own conversion. That the kinetics are tested against
# data: Table 3 against Table 4 is the paper against itself. That the size test contradicts the particle model, or
# that a carrier has a tortuosity of 3. Why only the faster gas reacts on nickel: the paper calls that behaviour
# "difficult to explain at this point" (p. 1849). Anything about the oxidation of the carrier or about a temperature
# rise in the particle, for which the paper prints no heat of reaction.

# %% [markdown]
# ## What pymrm adds
#
# To the inventories, the mean concentrations and the reactivities (R1 to R5): nothing. They are arithmetic, closed forms and
# quadratures. pymrm solves the porous particle of R6, which the paper does not have: `construct_grad`,
# `construct_div(nu=2)`, `NumJac` and `newton` for the pore gas, `checks.find_roots` for the critical $\phi^2$ and
# `checks.observed_orders` for the refinement study. The time march of the grain cores is the page's own code.

# %% [markdown]
# ## Reuse
#
# - **Size a fuel reactor for the conversion you need.** For a feed of pure H₂ or CO, `inventory(a1, n, x_gas, roc, phi, dh)` integrates
#   the balance directly, so no mean concentration is needed. `a1` is $1/\tau$ in pure fuel (`rate_at_unity`), not the printed reactivity.
#   Set `phi` with `characteristic_reactivity(sphere, dx=...)` for your own solid conversion: it follows from the circulation rate by the oxygen
#   balance (Adánez et al. 2012, Eq. 4), which this page does not treat. The function assumes a fully oxidised feed. If you use Eq. 14 with a tabulated mean, check which conversion the mean belongs
#   to (`slip_of_mean`).
# - **The estimate has no bubble-emulsion resistance** and, for copper, extrapolates the kinetics by 150 K. Adánez et
#   al. (2012, p. 264) write that this exchange resistance can multiply the inventory needed for full conversion by 2
#   to 10 (citing their ref 200). A bubbling-bed model such as the one of `E2.1` is the place to add it; `E2.1` treats
#   a first-order reaction on a catalyst, so the grain orders of this page and the solid conversion have to be put in.
# - **Another carrier:** the tables hold only the paper's three carriers, and a new column is ignored, so call the
#   functions directly. `a1 = rate_at_unity(react, "Fe", n)` takes a reactivity at 20 % fuel and 30 % solid conversion
#   for spherical grains (`"Cu"` for plates); `phi = characteristic_reactivity(sphere, dx=...)` takes the solid
#   conversion of your reactor and raises an error outside the range of its root search (printed below the list); then
#   call `inventory`. Take the reactivity at the temperature and the total pressure of your reactor: at 20 % fuel the
#   pressure alone changes it (Table 3); the paper says the same of its kinetic parameters (p. 1844).
# - **If equilibrium limits the gas conversion,** as on nickel, give `inventory` the equilibrium mole fraction of the
#   fuel as `ye` (for a pure feed 1 minus the maximum conversion). Without `ye` the amount is too small, and the
#   function also returns one above that maximum, without a message. With `ye` it returns `nan` there. If your test
#   gas contained product, the measured reactivity holds the term too. Then give `rate_at_unity` its own `ye`: (1
#   minus the maximum conversion) times the sum of the fuel and product fractions of the test gas. R4 shows how much
#   the nickel result depends on where the term is used.
# - **The particle:** `t50(phi2, n, sphere, size)` needs $\phi^2$, the order and the grain shape. `phi2_star(n,
#   sphere)[2]` is the critical $\phi^2$ of a 250 µm particle against a 90 µm one at an effect of 5 %, and $D_e = R^2
#   S_0/(\phi^2 C_0)$ follows with R = 125 µm. `size` in `t50` is the number of grid cells, not the particle size; the
#   particle size enters through $\phi^2 \propto R^2$. 40 cells are enough where `t50` runs. For orders below 1 it
#   stops with the error `pore gas not converged` at large $\phi^2$: in our trials with 40 cells it ran up to 18 for
#   order 0.5, 30 for order 0.65 and 60 for order 0.8, and stopped at 20, 35 and 70. That it runs does not make the
#   value valid: for plates $t_{50}/\tau$ passes 1 near 29 for order 0.65 and near 26 for order 0.8 (next item). For
#   diameters $d_1 < d_2$ the size effect is `t50(phi2, n, sphere, 40) / t50(phi2*(d1/d2)**2, n, sphere, 40) - 1`,
#   with `phi2` that of $d_2$.
# - **Do not run either grain shape past the point where the outer grains are used up** ($\theta = 1$, so check that the returned
#   $t_{50}/\tau$ is below 1): the uptake $g$ is then wrong, and the code gives no message.
# - **Related pages:** `B3.1` (shrinking core), `B3.2` (grain model), `B3.4` (additive reaction times), `B3.5` (loss of capacity over
#   cycles), `E2.1` (bubbling bed).

# %%
def _dx_range(sphere):
    # mean conversion of perfectly mixed solids at theta = 0.05 and 1, the ends of the root search of characteristic_reactivity
    f = lambda a: 3 * a - 6 * a**2 + 6 * a**3 * -np.expm1(-1 / a) if sphere else a * -np.expm1(-1 / a)
    return f(0.05), f(1.0)
_s, _p = _dx_range(True), _dx_range(False)
say("`characteristic_reactivity(sphere, dx=...)` accepts `dx` from <<a:.2f>> to <<b:.2f>> for spheres and from <<c:.2f>> to <<d:.2f>> for plates.",
    a=_s[0], b=_s[1], c=_p[0], d=_p[1])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

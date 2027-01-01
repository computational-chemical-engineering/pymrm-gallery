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
# title: "Weng, Bell and Weber (2018): loss of CO2 to hydroxide, or local pH, in planar and gas-diffusion electrodes for CO2 reduction"
# description: "The one-dimensional model of Weng, Bell and Weber for CO2 reduction to CO on silver, rebuilt with six departures from the printed text that follow the paper's figures, for a flooded and a wetted catalyst layer and for a planar electrode, with switches that test which term makes the maximum of the planar CO current and which one the reversal of the half-loading curve."
# categories: [sec:J, struct:S3, struct:S10, struct:S7, tier:T3, data:tier6]
# date: 2026-12-23
# ---
#
# # Weng, Bell and Weber (2018): loss of CO2 to hydroxide, or local pH, in planar and gas-diffusion electrodes for CO2 reduction
#
# **Catalog ID:** `J3.11` · **Structures:** `S3`, `S10`, `S7` · **Tier:** T3
#
# Weng, Bell and Weber simulate electrodes that reduce CO2 to CO on silver and trace two features of the CO current to
# one loss: CO2 reacts with the hydroxide that the electrode makes. **In a model rebuilt from their paper and adjusted
# to follow its figures, that loss makes the maximum of the CO current at a planar electrode, but not the turn that they
# find when the catalyst loading of a gas-diffusion electrode is halved: that turn needs the effect of the rising pH on
# the speed of the electrode reactions.** With half the loading, that is half the silver, the electrode loses a share of its CO
# current; this share shrinks as the potential becomes more negative, until near -1 V it grows again, which is the
# turn. In a catalyst layer with gas in its pores it grows by 25 percentage points, by 24 without the reaction of CO2 with hydroxide, and not at all when the electrode
# reactions do not feel the rise of the pH. That a higher pH slows the CO reaction, 2.75 times per pH unit at a fixed
# potential against the standard hydrogen electrode, is an assumption of the model, and nothing here tests it for a real
# electrode.
#
# The -1 V is against the reversible hydrogen electrode (RHE), as on the paper's axis. In the adjusted model six
# terms or values depart from the printed text; they were chosen or fitted with the figures in view. For the planar
# electrode, where the article does not say which electrolyte and layer thickness its curve uses, the electrolyte is
# also chosen and the thickness fitted to Fig. 4. With the six set back to the printed text, the turn in the layer with
# gas in its pores is 10.3 percentage points deep, 27.0 without the reaction and 0 when the electrode reactions do not
# feel the rise of the pH, and it starts near -0.7 V and not near -1 V.
#
# In a catalyst layer whose pores are full of liquid the three numbers of the adjusted model are 3.1, 6.7 and 0. There
# the loss first turns into a small gain, returns near -1.1 V, and beyond about -1.2 V half the loading gives more CO
# current again: 9 % more at -1.7 V in Fig. 9 of the paper, 12 % in the model. The paper gives the poor use of the
# catalyst in such a layer as the reason (p. 16982); the page does not test that. In the layer with gas in its pores the
# loss shrinks again beyond about -1.2 V, to 8 % at -1.7 V in Fig. 9 and 7 % in the model.
#
# The paper is right that the rise of the pH makes the turn (p. 16982); the page adds through which term it does so. The
# turn comes where the total current, 210 mA/cm2 (pores full of liquid) or 203 mA/cm2 (gas in the pores), approaches the
# 236 mA/cm2 whose hydroxide the bicarbonate from the electrolyte can bind (with the electrolyte-side coefficient FITTED
# to the figures; 8.3 mA/cm2 with Eq. 34 of the paper). The bicarbonate concentration in the layer is then about 5 % of
# its bulk value, on average. In the model the turn follows that supply also when the electrolyte is 0.25 or 1.0 M KHCO3
# and not the 0.5 M of the paper, a change that played no part in the adjustment. It does not keep up with a supply that is
# raised through the electrolyte-side coefficient: with twice the coefficient, which is a four times higher flow rate in this
# model, the total current at the turn is 0.73 times the supply (0.73 also with gas in the pores); with the fitted
# coefficient it is 0.89 (0.86) times.
#
# **How to read this.** Fig. 9 of the paper shows the change of the CO current when the catalyst loading is halved. *Flooded*
# means that liquid fills all pores of the catalyst layer; *wetted* means that a 10 nm liquid film covers the pore walls and gas
# fills the rest. **Every pair of numbers on this page is flooded / wetted, in that order.** The *depth of the turn* is the largest
# fall of the Fig. 9 curve, in percentage points, on going to more negative potential, read at the 23 potentials of the figure. The *overpotential* is the part of the
# potential that drives a reaction (Eq. 29 of the paper). The *bicarbonate supply* is the current at which all bicarbonate that
# can cross the liquid boundary layer is consumed. The paper draws its curves against the reversible hydrogen electrode (RHE); this page uses the standard hydrogen electrode (SHE). The -1 V of Fig. 9 is
# about -1.5 V against SHE.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.8"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.11-weng-bell-weber-gas-diffusion-electrode"  # equals the page directory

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
# Imports. pymrm is used in model.py: construct_grad, construct_div, interp_cntr_to_stagg, NumJac, BlockLayout, newton.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, observed_orders
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
LAYERS, TAG = ("flooded", "wetted"), {"flooded": "f", "wetted": "w"}
COLOUR = {"flooded": "#1f5a99", "wetted": "#c8641b"}


def say(text, **v):
    """Prose with ``<<name:format>>`` filled by code, so that its numbers cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def table(head, rows):
    """A Markdown table from ready strings."""
    display(Markdown("\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                               + ["| " + " | ".join(r) + " |" for r in rows])))


def pair(a, b, fmt):
    """Flooded / wetted."""
    return f"{a:{fmt}} / {b:{fmt}}"

# %% [markdown]
# ## Background
#
# A silver cathode reduces dissolved CO2 to CO, with hydrogen as the by-product. Both reactions make hydroxide. In a planar cell
# CO2 must cross a liquid layer of the order of 100 µm; in a gas-diffusion electrode it comes through the pores of a carbon
# layer and dissolves within micrometres of the catalyst, so the current can be much larger. The hydroxide then makes the liquid
# in the catalyst layer strongly alkaline.
#
# This acts on the CO current in two ways. Hydroxide consumes CO2 (to bicarbonate and carbonate), and in the model a higher
# local pH lowers the overpotential of the CO reaction at a given electrode potential. The paper names the first. About the fall of the CO current and of
# the CO Faradaic efficiency after their maximum it writes: "This is due to the reaction of CO2 with OH$^-$" (p. 16979). About the turn in Fig. 9: "The trend reverses around -1 V vs.
# RHE, showing the balance between current density and pH: high current density increases CL pH, which can suppress CO current
# density by the reaction of CO2 and OH$^-$" (p. 16982; CL is the catalyst layer). So the paper says that the rise of the pH makes the
# turn, and its Eq. 29 contains the pH term. This page adds one step: it switches each of the two off and looks which one the turn needs.

# %% [markdown]
# ## The published model
#
# One dimension, steady state, isothermal: a catalyst layer $0<x<L_{CL}$ with the electrolyte at $x=0$, and a dry carbon layer
# (the diffusion medium) up to the gas channel. The paper writes mass fluxes; divided by the molar masses they read:
#
# **Liquid (Eqs. 6, 12, 19 to 21).** For CO2, HCO3$^-$, CO3$^{2-}$, OH$^-$, H$^+$ and K$^+$, with $\Phi = F\phi_l/(RT)$:
#
# $$N_j = -D_j\,\varepsilon_l^{3/2}\left(\frac{dc_j}{dx} + z_j c_j \frac{d\Phi}{dx}\right),\qquad
# \frac{dN_j}{dx} = R_{CT,j} + \varepsilon_l R_{B,j} + R_{PT,j},\qquad \sum_j z_j c_j = 0 .$$
#
# Eq. 19 is printed with a plus sign before the migration term. That sign mirrors $\phi_l$ and leaves the concentrations of a
# given current unchanged; the page uses the usual sign.
#
# **Homogeneous reactions (Eqs. 5, 30, 31).** CO2 + H2O and CO2 + OH$^-$ to bicarbonate ($k_1$, $k_3$: *the reaction* on this page),
# bicarbonate to carbonate ($k_2$, $k_4$: *the buffer*), all reversible.
#
# **Charge transfer (Eqs. 27 to 29).**
#
# $$i_{CO} = -i_{0}\,\frac{c_{CO_2}}{c_{ref}}\,e^{-\alpha F\eta_{CO}/RT},\qquad
# \eta_k = \phi_s-\phi_l-\left(U_k-\frac{2.303RT}{F}\,\mathrm{pH}\right),$$
#
# and two such terms for hydrogen, one proportional to $c_{H^+}$. Two electrons make one CO or H2 and two OH$^-$. The solid follows
# Ohm's law (Eqs. 22, 23) with $\phi_s$ given at the gas channel and $\phi_l=0$ at $x=0$.
#
# **Gas (Eqs. 7 to 18).** CO, H2 and CO2 diffuse (mixture-averaged and Knudsen resistances in series) and flow by Darcy's law with
# the total pressure as an unknown.
#
# **CO2 uptake (Eqs. 32, 33).** $a_v k_{GL}(H p_G y_{CO_2} - c_{CO_2})$ in every cell of a wetted layer; for a flooded layer the
# same film stands at the boundary with the diffusion medium. **Electrolyte side (Eqs. 34, 35):** $N_j = k_{MT,j}(c_j^b-c_j)$ at $x=0$.
#
# The page leaves out the catalyst layer with a saturation curve (Figs. 7, 8 and the grey line of Fig. 4), because the article
# does not print that curve. The electronic supplement was not read; items that the article does not print may be in it. Fig. 8, the change of the CO current with the
# wettability, also reverses near -1 V; that reversal is not tested here.

# %% [markdown]
# ## Parameters and assumptions
#
# The parameters are those of Table 1 (p. 16977) and of the text, except in six places. With the printed values the rebuilt model does not redraw the figures;
# the set below does, and the table in *The rebuilt figures* gives the score of every step. The page gives no cause: it says only that the drawn curves
# coincide with this set.

# %%
BASE, PRINTED = M.Params(), M.PRINTED
SIX = [  # (short name, quantity, printed, used, change that puts the printed one back)
    ("k", "electrolyte-side coefficient", "Eq. 34 per species, 1.5e-6 to 6.9e-6 m/s", "5.0e-5 m/s for all species, times sqrt(q/0.5)", dict(k_one=0.0)),
    ("R_B", "homogeneous source, Eq. 30", "per total volume", "times the liquid volume fraction", dict(rb_eps=False)),
    ("eps", "porosity in Eq. 16, catalyst layer", "gas fraction eps0 (1 - S) = 0.18", "eps0 = 0.5", dict(ck_eps0=False)),
    ("acid", "acid term of Eq. 28", "reference concentration 1 M", "1e8 times larger (as with 1e-8 M)", dict(acid=1.0)),
    ("sigma", "solid conductivity", "times porosity^1.5 (p. 16978)", "100 and 220 S/m as in Table 1", dict(sigma_brugg=True)),
    ("T", "temperature", "293.15 K", "298.15 K", dict(T=293.15)),
]
table(["quantity", "printed", "used here"], [[q, a, b] for _, q, a, b, _ in SIX])

# %% [markdown]
# The coefficient 5.0e-5 m/s and the factor 1e8 are FITTED to the figures; the other four are CHOSEN with the
# figures in view, against the printed text.

# %% [markdown]
# **Not printed in the article, CHOSEN here.** Henry's constant 34 mol/(m³ atm) (the flooded curves of Fig. 5a end near 34 mM; the text says 33 mM, p. 16974);
# silver density 10490 kg/m³; gas viscosity 1.47e-5 Pa s; liquid kinematic viscosity 1.0e-6 m²/s (only in Eq. 34); water at equilibrium,
# $c_{H^+}c_{OH^-}=K_w$ (the paper treats it with a rate constant that it does not print); no Knudsen term in the diffusion medium; CO2 as the gas
# species found by difference; the binary gas diffusivities at every pressure as printed. K$^+$ has no sink, so its steady flux is zero and Eq. 35 is not applied to it (Fig. 6b
# draws up to 9.96 M there, not the 0.5 M of the bulk).
#
# **Potentials.** The model works in V against the standard hydrogen electrode (SHE), as the paper does for its range of -0.6 to -2.2 V (p. 16978). Its figures use the reversible
# hydrogen electrode (RHE). The conversion is not printed; the symbols of Fig. 9 lie at SHE + 0.492 V for multiples of 0.05 V, and the states labelled
# -0.5, -0.8, -1.1, -1.4 and -1.7 V in Figs. 5 and 6 are taken at SHE -1.0, -1.3, -1.6, -1.9 and -2.2 V. The planar line bends at SHE + 0.400 V.
#
# **Planar electrode, CHOSEN and FITTED.** The article prints 0.5 M KHCO3 as its bulk electrolyte (p. 16975) and does not say
# whether the planar line uses it, nor its boundary layer. CHOSEN: 0.1 M KHCO3 saturated with CO2 and one stagnant layer.
# FITTED to the planar line of Fig. 4: a thickness of 130 µm (the paper gives a range of 60 to 160 µm, p. 16979).
#
# **The switches.** *Reaction off*: $k_1=k_3=0$. *pH held*: the pH in Eq. 29 is the bulk pH, for both reactions; the pH in the liquid still rises. *Buffer off*: $k_2=k_4=0$.
# Holding the pH is a thought experiment and not a condition that a cell can have.

# %%
_rt = 2.303 * M.R * BASE.T / M.F
say("""Both shifts between SHE and the axes are close to $2.303RT/F$ times a bulk pH: <<a:.3f>> V for 0.5 M KHCO3 without added CO2, <<b:.3f>> V for
0.1 M saturated with CO2 (<<c:.3f>> V for 0.5 M saturated).""", a=_rt * M.bulk(500.0)[0], b=_rt * M.bulk(100.0, BASE.henry)[0], c=_rt * M.bulk(500.0, BASE.henry)[0])

# %% [markdown]
# ## The data
#
# The article has no table of results. Its Figs. 4 to 6 and 9 to 11 were digitised from the 300 ppi images. **They are the authors' simulated curves, not measurements**, except
# the five measured points of a gas-diffusion electrode in Fig. 4a, which are drawn below without a verdict. Left out: the measured points of a planar electrode in Fig. 4 (Hatsukade et al.), and Figs. S2 and S3 of the supplement, which was not read. Each file has a provenance sidecar. The check values come from an
# independent script (collocation with an adaptive mesh), not from the page.

# %%
FILES = dict(fig4="fig4_polarisation", planar="fig4_planar", gde="fig4a_gde_measured", fig5a="fig5a_co2_flooded", fig5b="fig5b_co2_wetted",
             fig5c="fig5c_ico_flooded", fig5d="fig5d_ico_wetted", fig6a="fig6a_ph", fig6b="fig6b_k", fig9="fig9_half_loading",
             fig10="fig10_porosity", fig11="fig11_flow_rate")
DATA = {k: load_data(f"{f}.csv", page=PAGE) for k, f in FILES.items()}
print(cite_data(load_meta("fig9_half_loading.csv", page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "points per file")

# %% [markdown]
# ## PyMRM implementation
#
# Three domains are stacked with `BlockLayout`: the liquid (`ln c` of four species and $\Phi$, so that concentrations from 1e-7 to 2e4 mol/m³ keep their relative accuracy), the solid ($\phi_s$) and
# the gas ($y_{CO}$, $y_{H_2}$, $p$). One Newton system holds them all.
#
# - **`construct_grad`, `construct_div`** give the diffusive fluxes and their divergence. Boundary conditions use the outward normal; the CO2 film of a flooded layer is a Robin condition whose external
#   value is the gas composition (`shapes_d`), so the operators are assembled once.
# - **`interp_cntr_to_stagg`** gives the face concentrations of the migration term. The same face fluxes enter the species rows and the charge row.
# - **`NumJac`** differentiates the gas flux through one face with respect to the states on both sides. The kinetics have exact derivatives.
# - **`newton`**, with continuation in the potential from SHE -0.9 V and a secant predictor, in steps of at most 0.05 V (0.175 V where a run of the page asks for five potentials or fewer). A failed step is halved and counted.
#
# Electroneutrality, the zero flux of K$^+$, Eq. 35 and the kinetics are the page's own code in `model.py`. The grid is refined towards both ends of the catalyst layer: 60 cells for sweeps, 120 for the
# profiles, 160 for states that are compared with the check values, and 240 for the planar layer.

# %%
_t = time.time()
RUNS = M.Runs()
CHECK = assert_check_values(M.check_rows(RUNS), page=PAGE)
base_halvings = sum(h for key, h in RUNS.halvings.items() if BASE in key)
assert base_halvings == 0, "a base run needed a halved continuation step"
print(f"continuation steps halved in the base runs: {base_halvings}")
TIMES["check values"] = time.time() - _t

# %% [markdown]
# The check values come from another discretisation of the same equations. Both share the assumptions named above (water at equilibrium, no flux of K$^+$, $\phi_l=0$ at $x=0$, Henry's constant, no Knudsen term in
# the diffusion medium, constant viscosity, dilute solution), so the comparison does not test those.
#
# ## Results
#
# ### Fig. 9 with the switches

# %%
_t = time.time()
E9, E_HELD = M.E9, M.E9[:14]                 # held-pH verdicts to SHE -1.75 V: the turn of the base curves ends before
SW = M.SWITCH
BOTH = dict(reaction=0.0, ph_co=0.0, ph_h2=0.0)


def depths(p, switch, potentials=None):
    """Depth of the turn in Fig. 9 (points), flooded and wetted, for the set ``p`` with a switch."""
    held = "ph_co" in switch and switch["ph_co"] == 0.0
    return [M.fall(RUNS.half_loading(layer, replace(p, **switch), potentials or (E_HELD if held else E9)))[0] for layer in LAYERS]


def printed_depths(switch):
    """The same for the set as printed, down to SHE -1.70 V."""
    return [M.fall(RUNS.half_loading(layer, replace(PRINTED, **switch), E9[:13]))[0] for layer in LAYERS]


V = {}                                        # every claim value, by name
def put(name, two):
    V[name + "_f"], V[name + "_w"] = (float(x) for x in two)


for name, key in (("base", "base"), ("off", "reaction_off"), ("held", "pH_term_frozen"), ("half", "pH_term_half"),
                  ("buffer", "buffer_off")):
    put(f"depth_{name}", depths(BASE, SW[key]))
H2_ONLY = dict(ph_h2=0.0)
put("depth_co_all", depths(BASE, SW["pH_term_frozen_CO_only"], E9))          # one reaction held, over the whole range
put("depth_h2_all", depths(BASE, H2_ONLY, E9))
for name, key in (("base", "base"), ("off", "reaction_off"), ("held", "pH_term_frozen")):
    put(f"printed_{name}", printed_depths(SW[key]))
put("held_full", depths(BASE, SW["pH_term_frozen"], E9))


def printed_start(switch):
    """Potential at which the fall of the set as printed starts, and the total current there (mA/cm2), per layer."""
    out = []
    for layer in LAYERS:
        p = replace(PRINTED, **switch)
        e = E9[M.fall(RUNS.half_loading(layer, p, E9[:13]))[1]]
        out.append((e, RUNS.gde(layer, p, E9[:13])[e]["J"]))
    return [a for a, _ in out], [b for _, b in out]


_start, _j = printed_start({})
put("printed_start", _start)
PRINTED_OFF_START, _j_off = printed_start(SW["reaction_off"])
PRINTED_J = _j + _j_off
DEEP = {(l, src): (M.drawn_fig9(DATA, l) if src == "drawn" else RUNS.half_loading(l, BASE)) for l in LAYERS for src in ("drawn", "deep")}


def deep_end(e):
    """Fig. 9 at the potential ``e``: gain of the flooded and loss of the wetted layer (%), as drawn and in the model."""
    i = E9.index(e)
    return {f"{src}_{n}": float(s * DEEP[l, src][i]) for src in ("drawn", "deep") for n, l, s in (("gain_f", "flooded", 1), ("loss_w", "wetted", -1))}


V.update(deep_end(-2.2))
GAIN_FROM = next(e for i, e in enumerate(E9) if all(y > 0 for y in DEEP["flooded", "deep"][i:]))
put("depth_drawn", [M.fall(M.drawn_fig9(DATA, layer))[0] for layer in LAYERS])

fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3), sharex=True)
for ax, layer in zip(axs, LAYERS):
    c = COLOUR[layer]
    ax.plot(E9, M.drawn_fig9(DATA, layer), "o", ms=5, mfc="none", color="k", label="Fig. 9, digitised")
    for key, style, colour, label in (("base", "-", c, "model"), ("reaction_off", "--", "#777777", "reaction off"),
                                      ("pH_term_frozen", "-.", "#8b2fa0", "pH held"), ("pH_term_half", ":", "#8b2fa0", "half the pH term"),
                                      ("buffer_off", ":", "#2a8a4a", "buffer off")):
        es = E9
        ax.plot(es, RUNS.half_loading(layer, replace(BASE, **SW[key]), es), style, color=colour, label=label, lw=1.6)
    ax.set(title=f"{layer} layer", xlabel="potential (V vs SHE)")
axs[0].set_ylabel("change of CO current at half loading (%)")
axs[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

table(["depth of the turn, points (flooded / wetted)", "baseline set", "set as printed"],
      [["Fig. 9 as drawn", pair(V["depth_drawn_f"], V["depth_drawn_w"], ".1f"), ""]]
      + [[label, pair(V[f"depth_{n}_f"], V[f"depth_{n}_w"], ".2f"), pair(V[f"printed_{n}_f"], V[f"printed_{n}_w"], ".1f") if f"printed_{n}_f" in V else "not run"]
         for label, n in (("model, all terms", "base"), ("reaction off", "off"), ("pH held (both reactions)", "held"), ("half the pH term", "half"),
                          ("pH held for CO only, to -2.2 V", "co_all"), ("pH held for H2 only, to -2.2 V", "h2_all"), ("buffer off", "buffer"))])
TIMES["Fig. 9"] = time.time() - _t

# %%
_t = time.time()
E_FINE = tuple(round(-1.35 - 0.01 * k, 2) for k in range(46))      # SHE -1.35 to -1.80 V, where the falls of these three cases lie
FINE_CASES = (("base", "base", "model, all terms"), ("off", "reaction_off", "reaction off"), ("half", "pH_term_half", "half the pH term"))


def depths_fine(p, switch):
    """Depth of the turn read every 0.01 V, flooded and wetted."""
    return [M.fall(RUNS.half_loading(layer, replace(p, **switch), E_FINE))[0] for layer in LAYERS]


for n, key, _ in FINE_CASES:
    put(f"depth_fine_{n}", depths_fine(BASE, SW[key]))
table(["depth of the turn, points (flooded / wetted)", "at the potentials of the figure", "every 0.01 V, SHE -1.35 to -1.80 V"],
      [[label, pair(V[f"depth_{n}_f"], V[f"depth_{n}_w"], ".2f"), pair(V[f"depth_fine_{n}_f"], V[f"depth_fine_{n}_w"], ".2f")] for n, _, label in FINE_CASES])
TIMES["finer spacing"] = time.time() - _t

# %%
at = {(layer, key): RUNS.gde(layer, replace(BASE, **SW[key]), (-1.6,))[-1.6] for layer in LAYERS
      for key in ("base", "reaction_off", "pH_term_frozen", "pH_term_half")}
put("k_base", [at[l, "base"]["K0"] for l in LAYERS])
put("j16_base", [at[l, "base"]["J"] for l in LAYERS])
PH_FIX = dict(flooded=12.5, wetted=12.9)          # CHOSEN: held pH with about the total current of the model with all terms at SHE -1.6 V


def fixed(layer, ph):
    """Parameters with the pH in Eq. 29 held at ``ph`` for both reactions."""
    return replace(BASE, ph_co=0.0, ph_h2=0.0, ph_fix=ph)


put("j_fix", [RUNS.gde(l, fixed(l, PH_FIX[l]), (-1.6,))[-1.6]["J"] for l in LAYERS])
put("depth_fix", [M.fall(RUNS.half_loading(l, fixed(l, PH_FIX[l]), E9))[0] for l in LAYERS])


def switch_cost(layer, load_x, e):
    """CO current without the reaction below that with it (%), at ``load_x`` times the loading."""
    p = replace(BASE, load=BASE.load * load_x)
    on, off_ = (RUNS.gde(layer, q, E9)[e]["JCO"] for q in (p, replace(p, reaction=0.0)))
    return 100 * (1 - off_ / on)


COSTS = [(f"cost_{n}_{v}", x, e) for n, x in (("full", 1.0), ("half", 0.5)) for v, e in (("155", -1.55), ("165", -1.65))]
V.update({name: switch_cost("flooded", x, e) for name, x, e in COSTS})
put("ratio_off", [at[l, "reaction_off"]["JCO"] / at[l, "base"]["JCO"] for l in LAYERS])
put("ratio_held", [at[l, "pH_term_frozen"]["JCO"] / at[l, "base"]["JCO"] for l in LAYERS])
put("k_held", [at[l, "pH_term_frozen"]["K0"] for l in LAYERS])
put("ph_base", [at[l, "base"]["pHL"] for l in LAYERS])
put("ph_off", [at[l, "reaction_off"]["pHL"] for l in LAYERS])
V["per_ph"] = 10 ** (0.44 * 2.303 / np.log(10))
say("""**The turn does not need the reaction, and it does need the pH term.** Switching the reaction off changes one thing, $k_1$ and $k_3$, and leaves a turn
of <<depth_off_f:.1f>> / <<depth_off_w:.0f>> points. Holding the pH in Eq. 29 at its bulk value removes the turn: the curves then rise at every step down to SHE -1.75 V, beyond the end of
the turn of the model with all terms, and also from there to -2.2 V (largest fall <<held_full_f:.0f>> / <<held_full_w:.0f>> points over the whole range). With half of the pH term <<depth_half_f:.2f>> / <<depth_half_w:.1f>> points are left
at the potentials of the figure and <<depth_fine_half_f:.2f>> / <<depth_fine_half_w:.1f>> when read every 0.01 V. With the pH held for CO only, <<depth_co_all_f:.1f>> / <<depth_co_all_w:.0f>> points are left down to SHE -2.2 V; held for hydrogen only, <<depth_h2_all_f:.0f>> / <<depth_h2_all_w:.0f>>.
So in the wetted layer the term in the CO reaction makes the turn, and the CO reaction carries the effect there; in the flooded layer holding either one leaves less than 1 point.

**Beyond the turn** the curves rise again. In the flooded layer half the loading gives more CO current at every computed potential from SHE <<gain_from:.2f>> V (axis <<gain_axis:.1f>> V) on, up to <<deep_gain_f:.1f>> % more at -2.2 V (<<drawn_gain_f:.1f>> % in Fig. 9).
The paper says so for potentials below -1.2 V vs. RHE and gives the "poor catalyst utilization in flooded GDEs" as the reason (p. 16982). That reason is not tested here. In the wetted layer half the loading costs CO current at every potential of the figure, at SHE -2.2 V still <<deep_loss_w:.1f>> % (<<drawn_loss_w:.1f>> % in Fig. 9).

Without the reaction the flooded turn is deeper. The reaction removes hydroxide and so softens the rise of the pH, first at full loading and at a slightly more negative potential at half loading: in the flooded layer, switching it off
lowers the CO current at SHE -1.55 V by <<cost_full_155:.1f>> % at full and <<cost_half_155:.1f>> % at half loading, and at -1.65 V by <<cost_full_165:.1f>> % and <<cost_half_165:.1f>> %. So the reaction lowers the top of the curve and raises its bottom, and the turn is shallower with it.

With the parameters as printed the two switches act in the same way (last column, all curves down to SHE -1.70 V), but on a turn at another place: it starts at SHE <<printed_start_f:.2f>> / <<printed_start_w:.2f>> V with all terms
and at <<ps_off_f:.2f>> / <<ps_off_w:.2f>> V without the reaction (about <<axis_f:.1f>> V on the axis of the paper with all terms), at a total current below <<pj_max:.0f>> mA/cm2, and not near -1.5 V.
With the pH held that set gives salt concentrations beyond any real solution, so its last column tests the equations and nothing else.

At SHE -1.6 V (label -1.1 V) holding the pH raises the CO current <<ratio_held_f:.1f>> / <<ratio_held_w:.1f>> times. Switching the reaction off *lowers* it, by
<<lo_f:.0f>> % / <<lo_w:.0f>> %: the reaction removes hydroxide, and without it the pH at the gas side rises from <<ph_base_f:.2f>> to <<ph_off_f:.2f>> / from <<ph_base_w:.2f>> to <<ph_off_w:.2f>>.
With the pH held, K$^+$ at the electrolyte side is <<k_held_f:.1f>> / <<k_held_w:.1f>> M at this potential, against <<k_base_f:.1f>> / <<k_base_w:.1f>> M with all terms.

The held-pH run above compares at a current several times larger. Another held value changes nothing but the potential axis, because one pH for both reactions is a constant in Eq. 29.
Held at <<fix_f:.1f>> / <<fix_w:.1f>> (CHOSEN so that the total current at SHE -1.6 V, <<j_fix_f:.0f>> / <<j_fix_w:.0f>> mA/cm2, is about the <<j16_base_f:.0f>> / <<j16_base_w:.0f>> mA/cm2 of the model with all terms),
the curve is the same one moved by <<sh_f:.2f>> / <<sh_w:.2f>> V, again without a turn (<<depth_fix_f:.0f>> / <<depth_fix_w:.0f>> points down to -2.2 V). This is an identity and not a second test.

The size of the pH term is a kinetic assumption. With a constant exchange current density, Eqs. 27 and 29 divide the CO current by <<per_ph:.2f>> for each pH unit at a fixed potential against SHE.
Whether silver behaves like that is not tested here. The paper takes the first electron transfer to CO2 as the rate-limiting step (p. 16976). That step contains neither a proton nor hydroxide, so by itself it gives no
dependence on pH at a fixed potential against SHE; the factor comes from Eq. 29 with an exchange current density that does not change with pH.""", lo_f=100 * (1 - V["ratio_off_f"]), lo_w=100 * (1 - V["ratio_off_w"]), gain_from=GAIN_FROM, gain_axis=GAIN_FROM + M.AXIS,
    ps_off_f=PRINTED_OFF_START[0], ps_off_w=PRINTED_OFF_START[1], axis_f=V["printed_start_f"] + M.AXIS, pj_max=10 * np.ceil(max(PRINTED_J) / 10),
    fix_f=PH_FIX["flooded"], fix_w=PH_FIX["wetted"], sh_f=_rt * (PH_FIX["flooded"] - M.bulk(500.0)[0]), sh_w=_rt * (PH_FIX["wetted"] - M.bulk(500.0)[0]), **V)

# %% [markdown]
# ### The two switches along the curve

# %%
_t = time.time()
off = {l: np.array([RUNS.gde(l, replace(BASE, reaction=0.0), E9)[e]["JCO"] / RUNS.gde(l, BASE, E9)[e]["JCO"] for e in E9]) for l in LAYERS}
held = {l: np.array([RUNS.gde(l, replace(BASE, **SW["pH_term_frozen"]), E_HELD)[e]["JCO"] / RUNS.gde(l, BASE, E9)[e]["JCO"] for e in E_HELD]) for l in LAYERS}
V["cost_from"], V["cost_max"], V["cost_at"] = M.reaction_cost(RUNS, BASE)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9))
for l in LAYERS:
    axs[0].plot(E9, off[l], "o-", ms=3.5, color=COLOUR[l], label=l)
    axs[1].semilogy(E_HELD, held[l], "o-", ms=3.5, color=COLOUR[l], label=l)
axs[0].axhline(1, color="k", lw=0.8)
axs[0].set(xlabel="potential (V vs SHE)", ylabel="CO current without / with the reaction")
axs[1].set(xlabel="potential (V vs SHE)", ylabel="CO current with the pH held / with all terms")
axs[0].legend()
fig.tight_layout()
plt.show()
say("""**Where the reaction does cost CO current.** In the flooded layer the ratio is below 1 down to SHE <<cost_from:.3f>> V and above 1 from there to the end of the computed range at -2.2 V
(<<n_f>> of the <<n>> potentials). There the reaction takes CO2 that the electrode could use: without it the current would be at most <<gain:.1f>> % larger
(at SHE <<cost_at:.2f>> V), so it costs at most <<cost:.1f>> %. In the wetted layer, where CO2 dissolves everywhere, the ratio is lowest at <<w_min:.3f>> (SHE <<w_at:.2f>> V, among the computed potentials) and
passes 1 only at the last one, <<w_end:.4f>> at -2.2 V.""",
    n=len(E9), n_f=int(np.sum(off["flooded"] > 1)), gain=100 * (V["cost_max"] - 1), cost=100 * (1 - 1 / V["cost_max"]),
    w_min=off["wetted"].min(), w_at=E9[int(np.argmin(off["wetted"]))], w_end=off["wetted"][-1], **V)
TIMES["along the curve"] = time.time() - _t

# %% [markdown]
# ### Where the curve turns: the bicarbonate supply

# %%
_t = time.time()
TURN = {(l, x): RUNS.turn(l, replace(BASE, k_one=x * BASE.k_one)) for l in LAYERS for x in (0.5, 1.0, 2.0)}
V["supply"] = 0.1 * M.F * BASE.k_one * M.bulk(500.0)[1][1]
put("j_turn", [TURN[l, 1.0][1] for l in LAYERS])


def share_left(layer, key, e=None):
    """Bicarbonate over its bulk value (%), at potential ``e`` or where the Fig. 9 curve turns."""
    e = TURN[layer, 1.0][0] if e is None else e
    return 100 * RUNS.gde(layer, BASE, (e,))[e][key]


put("hco3_av", [share_left(l, "hco3_av") for l in LAYERS])
put("hco3_0", [share_left(l, "hco3_0") for l in LAYERS])
K34 = M.k_eq34(PRINTED)
SUPPLY_34 = 0.1 * M.F * K34[1] * M.bulk(500.0)[1][1]          # Eq. 34, the coefficient of bicarbonate
TURN_34 = {l: RUNS.turn(l, replace(BASE, k_one=0.0), K34[1]) for l in LAYERS}
SALT = {0.25: "c025", 1.0: "c100"}                             # M KHCO3 in place of 0.5 M, all else as in the baseline
TURN_C = {(l, c): RUNS.turn(l, BASE, c_salt=1000 * c) for l in LAYERS for c in SALT}
SUPPLY_C = {c: 0.1 * M.F * BASE.k_one * M.bulk(1000 * c)[1][1] for c in SALT}
for c, n in SALT.items():
    put(f"turn_{n}", [TURN_C[l, c][2] for l in LAYERS])
TURN_OFF = {l: RUNS.turn(l, replace(BASE, reaction=0.0)) for l in LAYERS}
for x, n in ((0.5, "half"), (1.0, "one"), (2.0, "two")):
    put(f"turn_{n}", [TURN[l, x][2] for l in LAYERS])
fig, ax = plt.subplots(figsize=(6.6, 4.0))
for l in LAYERS:
    r = RUNS.gde(l, BASE, E9)
    ax.plot([r[e]["J"] / V["supply"] for e in E9], [r[e]["pHL"] for e in E9], "o-", ms=3.5, color=COLOUR[l], label=f"{l}, gas side")
    ax.axvline(TURN[l, 1.0][2], color=COLOUR[l], ls=":", lw=1.4)
ax.set(xscale="log", xlabel="total current / bicarbonate supply", ylabel="pH")
ax.legend(title="dotted: Fig. 9 curve turns")
fig.tight_layout()
plt.show()
table(["electrolyte-side coefficient", "supply F k c(HCO3), mA/cm2", "total current at the turn (flooded / wetted)", "over the supply (flooded / wetted)"],
      [[f"{x:g} times", f"{x * V['supply']:.0f}", pair(TURN["flooded", x][1], TURN["wetted", x][1], ".0f"), pair(TURN["flooded", x][2], TURN["wetted", x][2], ".2f")] for x in (0.5, 1.0, 2.0)]
      + [["Eq. 34, each species its own", f"{SUPPLY_34:.1f}", pair(TURN_34["flooded"][1], TURN_34["wetted"][1], ".1f"), pair(TURN_34["flooded"][2], TURN_34["wetted"][2], ".2f")]])
table(["KHCO3 in the electrolyte", "supply F k c(HCO3), mA/cm2", "potential of the turn, V vs SHE", "total current at the turn (flooded / wetted)", "over the supply (flooded / wetted)"],
      [[f"{c:g} M", f"{s:.0f}"] + [pair(t["flooded"][i], t["wetted"][i], fmt) for i, fmt in ((0, ".2f"), (1, ".0f"), (2, ".2f"))] for c, s, t in (
          (0.25, SUPPLY_C[0.25], {l: TURN_C[l, 0.25] for l in LAYERS}), (0.5, V["supply"], {l: TURN[l, 1.0] for l in LAYERS}), (1.0, SUPPLY_C[1.0], {l: TURN_C[l, 1.0] for l in LAYERS}))])
assert round(SUPPLY_34, 1) == 8.3, "the text below the opening prints this supply"
PH_PAIR = {(l, e, x): RUNS.gde(l, replace(BASE, load=BASE.load * x), E9)[e]["pHL"] for l in LAYERS for e in (-1.45, -1.7) for x in (1.0, 0.5)}
say("""Each electron makes one hydroxide ion, and bicarbonate takes it up by turning into carbonate. The electrolyte can deliver bicarbonate at a rate that corresponds to <<supply:.0f>> mA/cm2.
The curve turns (maximum of the cubic spline through the computed points) at a total current, at full loading, of <<j_turn_f:.0f>> / <<j_turn_w:.0f>> mA/cm2, close to that supply, and there the pH climbs steeply.
At that potential bicarbonate is at <<hco3_0_f:.0f>> / <<hco3_0_w:.0f>> % of its bulk value at the electrolyte side and at <<hco3_av_f:.0f>> / <<hco3_av_w:.0f>> % on average in the layer.
When the coefficient is halved or doubled, the turn moves with the supply, though not in proportion, and with Eq. 34, at a supply of <<supply34:.1f>> mA/cm2, the curve turns close to the supply again. With the reaction off, and all else as above, it turns at <<off_r_f:.2f>> / <<off_r_w:.2f>> times the supply.

**Another electrolyte.** The coefficient was fitted to the figures; the concentration of the bicarbonate was not. With 0.25 and 1.0 M KHCO3 in place of 0.5 M, and nothing else changed, the curve turns at <<turn_c025_f:.2f>> / <<turn_c025_w:.2f>>
and <<turn_c100_f:.2f>> / <<turn_c100_w:.2f>> times the supply of that electrolyte. So in the model the current at the turn follows the bicarbonate supply nearly in proportion. In the flooded layer the ratio to the supply falls slowly; it falls faster when the coefficient is raised. This is not compared with a measurement.

With the buffer off ($k_2=k_4=0$) the pH rises from the start, there is no steep climb, and there is no turn (<<depth_buffer_f:.0f>> / <<depth_buffer_w:.0f>> points). So in this model the turn needs both the pH term and the buffer.

**Why the loading matters.** At one potential the electrode with full loading passes at least as much current as the half-loaded one and comes near the supply first. At SHE -1.45 V the pH at the gas side is <<a_f:.2f>> with full and <<b_f:.2f>> with half loading
in the flooded layer, <<a_w:.2f>> and <<b_w:.2f>> in the wetted one; at -1.70 V it is <<c_f:.2f>> and <<d_f:.2f>>, <<c_w:.2f>> and <<d_w:.2f>>. The difference has nearly closed at -1.70 V, and the Fig. 9 curve turns in between.""", supply34=SUPPLY_34,
    off_r_f=TURN_OFF["flooded"][2], off_r_w=TURN_OFF["wetted"][2],
    **{f"{n}_{TAG[l]}": PH_PAIR[l, e, x] for l in LAYERS for n, e, x in (("a", -1.45, 1.0), ("b", -1.45, 0.5), ("c", -1.7, 1.0), ("d", -1.7, 0.5))}, **V)
TIMES["supply"] = time.time() - _t

# %% [markdown]
# ### The planar electrode
#
# Inputs: 0.1 M KHCO3 saturated with CO2 and one stagnant layer (CHOSEN), 130 µm thick (FITTED to the red line of Fig. 4).

# %%
_t = time.time()
E_P = tuple(round(-1.0 - 0.05 * k, 2) for k in range(20))
E_DRAWN = [round(e - M.AXIS_PLANAR, 2) for e in DATA["planar"].E_axis_V_RHE]


def planar_scores(p):
    """Distance from the red line of Fig. 4: rms of log10 J_CO, rms of the Faradaic efficiency (points)."""
    r, t = RUNS.planar(p, E_DRAWN), DATA["planar"]
    j, fe = (np.array([r[e][k] for e in E_DRAWN]) for k in ("JCO", "FE"))
    a, b = t.j_co_mA_cm2.notna(), t.fe_co_pct.notna()
    return M.rms(np.log10(j[a] / t.j_co_mA_cm2[a])), M.rms(fe[b] - t.fe_co_pct[b])


def planar_case(p, second=SW["reaction_off"]):
    """Maximum of the CO current and the fall after it, and the largest fall in a second run (reaction off)."""
    top, q = M.planar_maximum(p), replace(p, **second)
    r, s = RUNS.planar(p, E_P), RUNS.planar(q, E_P)
    end, lim = s[-1.95], M.Planar(q).j_lim
    return dict(top=top, fall=1 - r[-1.95]["JCO"] / top[0] if top else 0.0, end=r[-1.95]["JCO"], drop_off=M.largest_drop([s[e]["JCO"] for e in E_P]),
                over_lim=end["JCO"] / lim, identity=abs(end["JCO"] / (lim * (1 - end["c_s"] / p.henry)) - 1), j_off=end["JCO"], lim=lim)


PL = planar_case(BASE)
top_held = M.planar_maximum(replace(BASE, **SW["pH_term_frozen"]))
FE_E = E_P
pl_off = RUNS.planar(replace(BASE, reaction=0.0), FE_E)


def fe_top(r, potentials):
    """Largest CO Faradaic efficiency (%) of a run and its potential."""
    e = max(potentials, key=lambda v: r[v]["FE"])
    return r[e]["FE"], e


V["pl_fe_off"], V["pl_fe_off_at"] = fe_top(pl_off, FE_E)
V["pl_fe_off_end"] = pl_off[-1.95]["FE"]
V["pl_fe_on"], V["pl_fe_on_at"] = fe_top(RUNS.planar(BASE, FE_E), FE_E)
V["pl_fe_on_end"] = RUNS.planar(BASE, FE_E)[-1.95]["FE"]
for l in LAYERS:
    on_, off_ = RUNS.gde(l, BASE, E9), RUNS.gde(l, replace(BASE, reaction=0.0), E9)
    V[f"fe_top_{TAG[l]}"], V[f"fe_at_{TAG[l]}"] = fe_top(off_, E9)
    V[f"fe_end_off_{TAG[l]}"], V[f"fe_end_on_{TAG[l]}"] = off_[-2.2]["FE"], on_[-2.2]["FE"]
V.update(pl_max=PL["top"][0], pl_at=PL["top"][1], pl_fall=PL["fall"], pl_drop_off=PL["drop_off"], pl_over_lim=PL["over_lim"], pl_identity=PL["identity"],
         pl_held_gap=abs(top_held[0] / PL["top"][0] - 1))
V["pl_rms_j"], V["pl_rms_fe"] = planar_scores(BASE)
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9))
runs = [("model", {}, "-", "#b3202a"), ("reaction off", SW["reaction_off"], "--", "#777777"), ("pH held", SW["pH_term_frozen"], "-.", "#8b2fa0")]
for label, sw, style, colour in runs:
    r = RUNS.planar(replace(BASE, **sw), E_P)
    axs[0].semilogy(E_P, [r[e]["JCO"] for e in E_P], style, color=colour, label=label)
    if label != "pH held":
        axs[1].plot(E_P, [r[e]["FE"] for e in E_P], style, color=colour, label=label)
axs[0].plot(E_DRAWN, DATA["planar"].j_co_mA_cm2, "ko", mfc="none", ms=5, label="Fig. 4a, digitised")
axs[1].plot(E_DRAWN, DATA["planar"].fe_co_pct, "ko", mfc="none", ms=5, label="Fig. 4b, digitised")
axs[0].set(ylim=(5e-3, 20), xlabel="potential (V vs SHE)", ylabel="CO current density (mA/cm2)")
axs[1].set(xlabel="potential (V vs SHE)", ylabel="CO Faradaic efficiency (%)")
axs[0].legend(fontsize=8)
fig.tight_layout()
plt.show()

VARIANTS = [(100.0, d) for d in (60, 110, 120, 130, 140, 160)] + [(500.0, d) for d in (60, 150, 170)]


def variant_rows(second=SW["reaction_off"], first={}):
    """The planar verdicts for every electrolyte and thickness."""
    return [(c, d, planar_case(replace(BASE, c_salt=c, delta=d * 1e-6, **first), second)) for c, d in VARIANTS]


VR = variant_rows()
V["pl_n_max"], V["pl_n_none"] = sum(q["top"] is not None for _, _, q in VR), sum(q["drop_off"] <= 0.01 for _, _, q in VR)
V["pl_fall_min"], V["pl_fall_max"] = (100 * f(q["fall"] for _, _, q in VR) for f in (min, max))
table(["KHCO3 (CHOSEN)", "layer, um", "largest CO current, mA/cm2", "at, V vs SHE", "fall after it at -1.95 V", "reaction off: largest fall", "reaction off: at -1.95 V over the limiting current"],
      [[f"{c / 1000:g} M", f"{d}" + (" (FITTED)" if (c, d) == (100.0, 130) else ""), f"{q['top'][0]:.2f}", f"{q['top'][1]:.3f}", f"{100 * q['fall']:.0f} %",
        f"{100 * q['drop_off']:.0f} %", f"{q['over_lim']:.3f}"] for c, d, q in VR])
fe = RUNS.planar(BASE, (-1.0, -1.2, -1.45, -1.7))
drawn_fe = DATA["planar"].set_index(DATA["planar"].E_axis_V_RHE.round(2)).fe_co_pct
say("""**For the current the paper's cause is the cause in the model.** The CO current has a maximum of <<pl_max:.2f>> mA/cm2 at SHE <<pl_at:.2f>> V and falls by <<fall:.0f>> % to <<end:.3f>> mA/cm2 at -1.95 V. Without the
reaction it keeps rising, to <<j_off:.2f>> mA/cm2 at -1.95 V, which is <<lim_pct:.1f>> % of the diffusion limit 2 F D c/δ = <<lim:.2f>> mA/cm2. In all <<n>> combinations of the table there is a maximum with the reaction and none without it; the fall at -1.95 V ranges from <<pl_fall_min:.0f>> to <<pl_fall_max:.0f>> %.
The drawn line is followed with an rms distance of <<pl_rms_j:.3f>> in log10 J (after the fit of the thickness), but its largest digitised value is <<drawn_max:.2f>> mA/cm2, lower than the model's maximum (the points at SHE -1.60 and -1.65 V could not be read); the Faradaic efficiencies at axis -0.6, -0.8, -1.05 and -1.3 V are <<fe_m>> % against <<fe_d>> % drawn.

The paper gives the same cause for the fall of the CO Faradaic efficiency after its maximum. In the model the reaction is part of that cause: with it the planar efficiency falls from <<pl_fe_on:.0f>> % at SHE <<pl_fe_on_at:.2f>> V to <<pl_fe_on_end:.1f>> % at -1.95 V,
without it from <<pl_fe_off:.0f>> % at <<pl_fe_off_at:.2f>> V to <<pl_fe_off_end:.0f>> %, because the CO current approaches its diffusion limit while the hydrogen current keeps growing. In the flooded layer the reaction matters less: without it the efficiency falls from <<fe_top_f:.0f>> % at SHE <<fe_at_f:.2f>> V to <<fe_end_off_f:.0f>> % at -2.2 V, and with it to <<fe_end_on_f:.0f>> %.
For that layer the paper also gives another reason: catalyst sites that are short of CO2 go on making hydrogen (p. 16980).

Holding the pH leaves the maximum at <<held:.2f>> mA/cm2 and moves it to SHE <<held_at:.2f>> V. **This is an identity and not a test:** at a flat surface both reactions see one pH, so the switch only shifts the
potential axis.""", drawn_max=DATA["planar"].j_co_mA_cm2.max(), fall=100 * PL["fall"], end=PL["end"], j_off=PL["j_off"], lim_pct=100 * PL["over_lim"], lim=PL["lim"], n=len(VR), held=top_held[0], held_at=top_held[1],
    fe_m=", ".join(f"{q['FE']:.1f}" for q in fe.values()), fe_d=", ".join(f"{drawn_fe[a]:.1f}" for a in (-0.6, -0.8, -1.05, -1.3)), **V)
TIMES["planar"] = time.time() - _t

# %% [markdown]
# ### The rebuilt figures

# %%
_t = time.time()
STATE_E = tuple(round(v - 0.5, 2) for v in M.STATES)
E_LINE = tuple(round(-1.10 - 0.05 * k, 2) for k in range(23))
fig, axs = plt.subplots(3, 4, figsize=(14.5, 10))
ax4a, ax4b, ax10, ax11 = axs[0]
for l in LAYERS:
    r, d = RUNS.gde(l, BASE, E_LINE), DATA["fig4"][DATA["fig4"].case == l]
    for ax, col, q in ((ax4a, "JCO", "j_co_mA_cm2"), (ax4b, "FE", "fe_co_pct")):
        s = d[d.quantity == q]
        ax.plot(np.array(E_LINE) + M.AXIS, [r[e][col] for e in E_LINE], color=COLOUR[l], label=l)
        ax.plot(s.E_V_RHE, s.value, "o", mfc="none", ms=4, color=COLOUR[l])
    for ax, key, field, col, grid in ((ax10, "fig10", "eps0", "porosity", (0.3, 0.4, 0.5, 0.6, 0.7)), (ax11, "fig11", "q", "q_ml_min", (0.05, 0.25, 0.5, 0.75, 5.0))):
        s = DATA[key][DATA[key].case == l]
        ax.plot(grid, [RUNS.gde(l, replace(BASE, **{field: g}), (-1.6,))[-1.6]["JCO"] for g in grid], color=COLOUR[l])
        ax.plot(s[col], s.j_co_mA_cm2, "o", mfc="none", ms=4, color=COLOUR[l])
ax4a.plot(DATA["gde"].E_V_RHE, DATA["gde"].j_co_mA_cm2, "k^", ms=5, label="measured (Verma et al.)")
ax4a.set(yscale="log", title="Fig. 4a: CO current (mA/cm2)", xlabel="V vs RHE (axis)")
ax4b.set(title="Fig. 4b: Faradaic efficiency (%)", xlabel="V vs RHE (axis)")
ax10.set(title="Fig. 10: CO current (mA/cm2)", xlabel="porosity")
ax11.set(title="Fig. 11: CO current (mA/cm2)", xlabel="flow rate (ml/min)", xscale="log")
ax4a.legend(fontsize=7)
shade = plt.cm.viridis(np.linspace(0, 0.85, 5))
panels = [(axs[1, 0], "fig5a", "flooded", "c_co2_mM", "cCO2"), (axs[1, 1], "fig5b", "wetted", "c_co2_mM", "cCO2"),
          (axs[1, 2], "fig5c", "flooded", "log10_i_co_mA_cm2", "i_co"), (axs[1, 3], "fig5d", "wetted", "log10_i_co_mA_cm2", "i_co"),
          (axs[2, 0], "fig6a", "flooded", "ph", "pH"), (axs[2, 1], "fig6a", "wetted", "ph", "pH"),
          (axs[2, 2], "fig6b", "flooded", "c_k_M", "cK"), (axs[2, 3], "fig6b", "wetted", "c_k_M", "cK")]
for ax, key, l, col, field in panels:
    r, t = RUNS.gde(l, BASE, STATE_E, 120), DATA[key]
    for label, e, colour in zip(M.STATES, STATE_E, shade):
        s = t[(t.case == l) & (t.label_V_RHE == label)]
        if len(s):
            ax.plot(r[e]["x"], np.log10(r[e][field]) if field == "i_co" else r[e][field], color=colour, label=f"{label} V")
            ax.plot(s.position, s[col], "o", mfc="none", ms=3, color=colour)
    name = {"cCO2": "CO2 (mM)", "i_co": "log10 local current", "pH": "pH", "cK": "K+ (M)"}[field]
    ax.set(title=f"Fig. {key[3:]}, {l}: {name}", xlabel="position in the layer")
    if field == "i_co":
        ax.set_ylim(-4.2, 4)
axs[1, 0].legend(fontsize=7, loc="center left")
fig.suptitle("Lines: model. Circles: digitised points of the authors' simulated curves. Local CO current in Figs. 5c, 5d: log10 of mA/cm2")
fig.tight_layout()
plt.show()

SETS = [("baseline", BASE)] + [(f"{short}: printed value put back", replace(BASE, **change)) for short, _, _, _, change in SIX] + [("all as printed", PRINTED)]
KEYS = ("4a", "4b", "5ab", "5cd", "6a", "6b", "9", "1011")
SCORE = {n: {l: M.score(RUNS, l, p, DATA) for l in LAYERS} for n, p in SETS}
FINE = {l: M.score(RUNS, l, BASE, DATA, ("56",), 120) for l in LAYERS}
table(["set (flooded / wetted)", "4a, rms log10 J", "4b, points", "5a, 5b, mM", "5c, 5d, rms log10 i", "6a, pH", "6b, relative", "9, points", "10 and 11, relative"],
      [[n] + [pair(SCORE[n]["flooded"][k], SCORE[n]["wetted"][k], ".2g") for k in KEYS] for n, _ in SETS])
for k, name in (("4a", "s4a"), ("4b", "s4b"), ("9", "s9"), ("1011", "s1011")):
    put(name, [SCORE["baseline"][l][k] for l in LAYERS])
for k, name in (("5ab", "s5ab"), ("5cd", "s5cd"), ("6a", "s6a"), ("6b", "s6b")):
    put(name, [FINE[l][k] for l in LAYERS])
LIMITS = {"4a": (0.04, 0.04), "5cd": (0.10, 0.03), "9": (1.5, 1.5), "1011": (0.03, 0.03)}      # verdict rules C2 to C5


def worst(sc):
    """Largest score over its limit in the verdicts on Figs. 4a, 5c and 5d, 9, 10 and 11, both layers."""
    return max(sc[l][k] / LIMITS[k][i] for k in LIMITS for i, l in enumerate(LAYERS))


OVER = [worst(SCORE[n]) for n, _ in SETS[1:7]]
V["n_needed"] = int(sum(x > 1 for x in OVER))
say("""The set was chosen by comparing readings with all these figures, so the distances say how well it describes them; they are not predictions. It follows Fig. 4a to <<s4a_f:.3f>> / <<s4a_w:.3f>> in log10 J, Fig. 9 to <<s9_f:.2f>> / <<s9_w:.2f>> points and the end points of Figs. 10 and 11 to
<<a:.1f>> % / <<b:.1f>> %. Each row of the table changes one thing and refits nothing: putting back any one of the printed values makes at least one of the scores on Figs. 4a, 5c, 5d, 9, 10 and 11 miss
the limit that the page sets below (<<n_needed>> of <<six>>; the closest call is <<close>>, at <<margin:.2f>> times its limit). Another combination of changes could do as well; this was not searched.
What still differs by eye: the flooded Faradaic efficiency at the most negative potentials lies below the drawn one, and the wetted CO2 profile at the label -1.7 V above it.
Profiles in the table are on 60 cells; the verdict on Figs. 5c and 5d uses 120.""", a=100 * V["s1011_f"], b=100 * V["s1011_w"], six=len(SIX), margin=min(OVER),
    close=f"the {SIX[int(np.argmin(OVER))][1]}", **V)
TIMES["figures and readings"] = time.time() - _t

# %% [markdown]
# ### The two switches at every set of the table

# %%
_t = time.time()


def reading_depths(first=SW["reaction_off"], second=SW["pH_term_frozen"]):
    """Depth with the first and with the second switch, for every set."""
    out = {}
    for n, p in SETS:
        if p is PRINTED:
            out[n] = printed_depths(first), printed_depths(second)
        else:
            out[n] = depths(p, first), depths(p, second, E_HELD)
    return out


RD = reading_depths()
V["min_off_all"] = min(min(a) for a, _ in RD.values())
V["max_held_all"] = max(max(b) for _, b in RD.values())
table(["set (flooded / wetted)", "all terms", "reaction off", "pH held"],
      [[n, pair(*(printed_depths({}) if p is PRINTED else depths(p, {})), ".1f"), pair(*RD[n][0], ".1f"), pair(*RD[n][1], ".1f")] for n, p in SETS])
K34_START = [E9[M.fall(RUNS.half_loading(l, replace(BASE, k_one=0.0), E9))[1]] for l in LAYERS]       # printed electrolyte-side coefficient only
assert K34_START == [-1.25, -1.25] and [round(e, 2) for e in _start] == [-1.2, -1.2], "the text prints these potentials"
assert max([RUNS.gde(l, replace(BASE, k_one=0.0), E9)[-1.25]["J"] for l in LAYERS] + _j) < 10, "the text prints this bound"
say("""In every set the turn stays without the reaction (at least <<min_off_all:.1f>> points) and is gone with the pH held (at most <<max_held_all:.1f>> points). In the two sets with the printed electrolyte-side coefficient this is not the turn of Fig. 9: with all terms it starts at SHE -1.25 V or -1.20 V, at a total current below 10 mA/cm2. The curves with the pH held run to SHE -1.75 V, those of the printed set to -1.70 V.""", **V)
TIMES["verdicts on all sets"] = time.time() - _t

# %% [markdown]
# ### One coefficient behind the figures
#
# Summing Eq. 35 over the charges gives an exact relation at $x=0$, whatever the chemistry: $i/F=\sum_j |z_j|\,k_j\,(c_j-c_j^b)$ over the anions, less the H$^+$ term. If all species share one coefficient $k$, electroneutrality turns this into
# $c_{K}(0) = 0.5\,\mathrm{M} + i/(Fk)$. So the drawn K$^+$ concentration (Fig. 6b) and the drawn current (Figs. 4b, 5c, 5d) give $k$ without any solver.

# %%
FIVE = [("flooded", -0.8), ("flooded", -1.1), ("flooded", -1.4), ("wetted", -1.1), ("wetted", -1.4)]


def five_k(other=False):
    """The five coefficients (m/s); ``other``: with the current of the other layer (break row)."""
    swap = {"flooded": "wetted", "wetted": "flooded"}
    return [M.coefficient(DATA, l, v, swap[l] if other else None) for l, v in FIVE]


def co2_line_k(eps=0.5):
    """The same coefficient from the straight CO2 line of Fig. 5a at the label -0.5 V: D eps^1.5 dc/dx = k (c(0) - c_b)."""
    t = DATA["fig5a"][DATA["fig5a"].label_V_RHE == -0.5]
    slope, c0 = np.polyfit(t.position, t.c_co2_mM, 1)
    g = M.GDE("flooded")
    return eps**1.5 * M.D_LIQ[0] * slope / g.l_cl / (c0 - g.c_b[0])


def coefficient_claims(ks):
    return dict(k_ratio=max(ks) / min(ks), k_over_34=min(ks) / K34.max(), k_first=ks[0], k_second=ks[1])


KS = five_k()
V.update(coefficient_claims(KS), k_co2=co2_line_k())
table(["state (label)", "k from the drawn curves, m/s"], [[f"{l}, {v} V", f"{k:.2e}"] for (l, v), k in zip(FIVE, KS)] + [["flooded, -0.5 V, slope of the CO2 line", f"{V['k_co2']:.2e}"]])
say("""The five states agree within a factor <<k_ratio:.2f>>, and the CO2 line, which carries no charge, gives <<k_co2:.2e>> m/s. Eq. 34 (p. 16978) with the printed flow rate, length and area gives <<lo:.1e>> to <<hi:.1e>> m/s, different for each species;
the smallest value from the figures is <<k_over_34:.1f>> times the largest of these. The drawn curves coincide with one coefficient near 5.0e-5 m/s for all species. The page does not say where it comes from, and Eq. 34 as a
correlation is not in question.""", lo=K34.min(), hi=K34.max(), **V)

# %% [markdown]
# ### What the CO current is sensitive to

# %%
_t = time.time()
DOUBLE = [("CO2 solubility", "henry", dict(henry=2 * BASE.henry)), ("electrolyte-side coefficient", "k", dict(x_k=2.0)), ("catalyst area", "area", dict(x_area=2.0)),
          ("CO2 diffusivity in the layer (not in the film)", "dco2", dict(x_dco2=2.0)), ("solid conductivity", "sigma", dict(x_sigma=2.0)), ("reaction (k1 and k3)", "reaction", dict(reaction=2.0)),
          ("pH term, halved", "ph", dict(ph_co=0.5, ph_h2=0.5))]


def ratio_at(p, change, e=-1.6):
    """CO current with a change over that of ``p`` at one potential, flooded and wetted."""
    return [RUNS.gde(l, replace(p, **change), (e,))[e]["JCO"] / RUNS.gde(l, p, (e,))[e]["JCO"] for l in LAYERS]


for _, n, change in DOUBLE:
    put(f"x_{n}", ratio_at(BASE, change))
put("loss", [at[l, "base"]["loss"] for l in LAYERS])
table(["doubled at SHE -1.6 V", "CO current, times (flooded / wetted)"], [[label, pair(V[f"x_{n}_f"], V[f"x_{n}_w"], ".2f")] for label, n, _ in DOUBLE])
gain_eps = [RUNS.gde(l, replace(BASE, eps0=0.6), (-1.6,))[-1.6]["JCO"] - RUNS.gde(l, replace(BASE, eps0=0.3), (-1.6,))[-1.6]["JCO"] for l in LAYERS]
gain_q = [RUNS.gde(l, replace(BASE, q=5.0), (-1.6,))[-1.6]["JCO"] - at[l, "base"]["JCO"] for l in LAYERS]
V["gain_eps_w"] = gain_eps[1]
V["gain_eps2_w"] = (RUNS.gde("wetted", replace(BASE, eps0=0.7), (-1.6,))[-1.6]["JCO"] - RUNS.gde("wetted", replace(BASE, eps0=0.35), (-1.6,))[-1.6]["JCO"])
put("gain_q", gain_q)
say("""At this potential a faster reaction *helps* a little, for the reason given above. The CO2 diffusivity in a wetted layer does not matter, because CO2 enters the liquid in every cell there. Of the CO2 that the layer takes up, <<a:.1f>> % / <<b:.1f>> % leaves with the liquid, as CO2, bicarbonate or carbonate. That share is set by the electrolyte-side coefficient, which
is inferred from the figures, so it is a result of the model and not a prediction for a cell.

Two statements that the paper prints for the label -1.1 V: "doubling the CL porosity can improve the current density by about 100 mA cm$^{-2}$" for a wetted layer (p. 16982); the model gives <<gain_eps_w:.0f>> mA/cm2 from a porosity of 0.3 to 0.6 (the drawn points: <<drawn:.0f>>) and <<gain_eps2_w:.0f>> mA/cm2 from 0.35 to 0.7.
And 100 mA/cm2 more needs a flow rate higher "by an order of magnitude" (p. 16982); ten times the flow gives <<gain_q_f:.0f>> / <<gain_q_w:.0f>> mA/cm2 more.""",
    a=100 * V["loss_f"], b=100 * V["loss_w"], drawn=float(DATA["fig10"].set_index(["case", "porosity"]).j_co_mA_cm2[("wetted", 0.6)] - DATA["fig10"].set_index(["case", "porosity"]).j_co_mA_cm2[("wetted", 0.3)]), **V)
TIMES["sensitivity"] = time.time() - _t

# %% [markdown]
# ## Validation
#
# Which test is independent of what:
#
# - **Second route.** Collocation on an adaptive mesh (the check values) against the page's finite volumes on 160 cells.
# - **Order.** Self-convergence on 40, 80 and 160 cells (successive differences), and the extrapolated limit against the second route.
# - **Potential.** $\phi_l$ is solved from the zero flux of K$^+$; integrating that by hand gives $\phi_l=-(RT/F)\ln[c_K/c_K(0)]$. This tests the discrete migration term.
# - **Balances.** The charge and carbon balances and the planar limit $J_{CO}=J_{lim}(1-c_s/c_b)$ hold by construction of the scheme. They are identities, printed with their floor, and test the coding only.
# - **Printed numbers.** Roughness factor 114 and 481 mesh elements (p. 16979), about 5 mM CO2 in the bulk (p. 16980).

# %%
_t = time.time()
CV = load_data("check_values.csv", page=PAGE).set_index("name").value


def second_route(p, n=160):
    """Relative distance of J_CO from the check values at SHE -1.3 and -1.6 V, flooded and wetted."""
    out = {}
    for l in LAYERS:
        r = RUNS.gde(l, p, (-1.3, -1.6), n)
        out.update({f"route_{e}_{TAG[l]}": abs(r[-e / 10]["JCO"] / CV[f"F2_{l}_{-e / 10:g}_JCO_mAcm2"] - 1) for e in (13, 16)})
    return out


def grid_order(stretch=3.0, layer="flooded"):
    """Observed order of J_CO at SHE -1.6 V on 40, 80 and 160 cells."""
    return observed_orders(lambda n: RUNS.gde(layer, BASE, (-1.6,), n, stretch=stretch)[-1.6]["JCO"], (40, 80, 160))


def two_paths(end=-1.6):
    """Round-off companion: J_CO on 160 cells reached by two different continuation paths."""
    out = []
    for l in LAYERS:
        a, b = (M.GDE(l, BASE, 160, 40).sweep(path)[path[-1]]["JCO"] for path in ((-1.6,), (-1.57, end)))
        out.append(abs(b / a - 1))
    return out


def identities(p):
    """Gap of phi_l (mV) and the charge and carbon residuals at SHE -1.6 V."""
    q = [RUNS.gde(l, p, (-1.6,))[-1.6] for l in LAYERS]
    return {f"{n}_{t}": abs(s[k]) for n, k in (("phi", "phi_gap"), ("charge", "charge"), ("carbon", "carbon")) for t, s in zip("fw", q)}


def jacobian_error(shift=0.0):
    """Largest relative error of the coded Jacobians against central differences; ``shift`` takes them at another state (break row)."""
    out = {}
    for name, g in (("flooded", M.GDE("flooded")), ("wetted", M.GDE("wetted")), ("planar", M.Planar(BASE))):
        v = g.guess() + 0.02 * np.random.default_rng(0).standard_normal(g.guess().size)
        out["jac_" + name] = check_jacobian(lambda x: (g.system(x, -1.3)[0], g.system(x * (1 + shift), -1.3)[1]), v, rtol=1e-3)["max_rel_error"]
    return out


V.update(second_route(BASE), **identities(BASE), **jacobian_error())
ORDER = grid_order()
V["order"] = ORDER["orders"][-1]
V["limit_gap"] = abs(ORDER["extrapolated"] / CV["F2_flooded_-1.6_JCO_mAcm2"] - 1)
put("path", two_paths())
wet = [RUNS.gde("wetted", BASE, (-1.6,), n, stretch=3.0)[-1.6]["JCO"] for n in (40, 80, 160)]
V["wet_span"] = (max(wet) - min(wet)) / wet[-1]
THICK = replace(BASE, load=4.0)


def grid_error(n=60):
    """Relative error of J_CO on n cells against 160, flooded layer with 4 mg/cm2, SHE -1.6 and -2.2 V."""
    a, b = RUNS.gde("flooded", THICK, (-1.6, -2.2), n), RUNS.gde("flooded", THICK, (-1.6, -2.2), 160)
    return dict(grid_16=abs(a[-1.6]["JCO"] / b[-1.6]["JCO"] - 1), grid_22=abs(a[-2.2]["JCO"] / b[-2.2]["JCO"] - 1))


V.update(grid_error())
g = M.GDE("flooded")
V["roughness"], V["mesh"], V["c_co2_bulk"] = g.a_v * g.l_cl, g.l_cl / 0.01e-6 + 325 / 3.25, g.c_b[0]
print("J_CO at SHE -1.6 V on 40, 80, 160 cells: flooded " + ", ".join(f"{v:.4f}" for v in ORDER["values"]) + "; wetted " + ", ".join(f"{v:.4f}" for v in wet) + " mA/cm2")
print(f"second route: flooded {CV['F2_flooded_-1.6_JCO_mAcm2']:.4f}, wetted {CV['F2_wetted_-1.6_JCO_mAcm2']:.4f} mA/cm2")
say("""**Against the second route** the CO current at SHE -1.3 and -1.6 V differs by <<route_13_f:.1e>> and <<route_16_f:.1e>> (flooded), <<route_13_w:.1e>> and <<route_16_w:.1e>> (wetted). **Order** from the successive differences of the flooded layer:
<<order:.2f>>; its extrapolated limit differs from the second route by <<limit_gap:.1e>>. The wetted values on the three grids lie within <<wet_span:.1e>> of each other and do not approach their limit from one side, so no order is quoted for them.
Two continuation paths to the same state agree to better than 1e-7 (here <<path_f:.0e>> / <<path_w:.0e>>), so round-off and the Newton tolerance do not enter the order.
**Grid of the sweeps:** on 60 cells the CO current of a flooded layer with 4 mg/cm² differs from that on 160 cells by <<g16:.2f>> % at SHE -1.6 V and <<g22:.2f>> % at -2.2 V.

**Potential:** largest gap below 0.05 mV (here <<phi_f:.0e>> / <<phi_w:.0e>> mV). **Identities:** charge and carbon close below 1e-9 (here at most <<c_max:.0e>>); the planar limit below 1e-6 (here <<pl_identity:.0e>>).

**Printed numbers:** roughness <<roughness:.1f>> (printed 114); catalyst-layer and medium length over the printed largest element sizes, <<mesh:.1f>> (printed 481 elements); CO2 in the bulk electrolyte <<c_co2_bulk:.2f>> mM (printed "approximately 5 mM").
The first two support the layer thickness that follows from the CHOSEN silver density.""", g16=100 * V["grid_16"], g22=100 * V["grid_22"], c_max=max(V["charge_f"], V["charge_w"], V["carbon_f"], V["carbon_w"]), **V)
TIMES["validation"] = time.time() - _t

# %% [markdown]
# ### Claims and the defects that break them
#
# All limits below were set with the planning values of the same quantities known, so passing them is no surprise; they guard the results against change. The table after them injects one defect at a time.

# %%
CH = "chosen"
val = lambda tol=2e-3: dict(rtol=tol)
SPEC = [("k_ratio", "bound", dict(max=1.10, basis=CH, note="DIGITISED: largest over smallest of five k")), ("k_over_34", "bound", dict(min=5.0, basis=CH, note="DIGITISED: least k over the largest of Eq. 34")),
        ("k_first", "value", val()), ("k_second", "value", val()), ("k_co2", "value", val())]


def both(name, kind, **opt):
    """One claim for each layer; a tuple limit is (flooded, wetted)."""
    for i, t in enumerate("fw"):
        SPEC.append((f"{name}_{t}", kind, {k: (v[i] if isinstance(v, tuple) else v) for k, v in opt.items()}))


for name, k in (("s4a", "4a"), ("s5cd", "5cd"), ("s9", "9"), ("s1011", "1011")):
    both(name, "bound", max=LIMITS[k], basis=CH, note=f"DIGITISED: distance from Fig. {k}")
for name in ("s4b", "s5ab", "s6a", "s6b"):
    both(name, "value", rtol=5e-3)
SPEC += [("n_needed", "exact", dict(margin=min(OVER) - 1, min_margin=0.02, note="of 6 printed values: put back alone, a score misses its limit"))]
both("depth_off", "bound", min=2.0, basis=CH, note="points: the turn stays without the reaction")
both("printed_off", "bound", min=2.0, basis=CH, note="the same, set as printed")
both("depth_held", "bound", max=1.0, basis=CH, note="points: no turn with the pH held")
both("printed_held", "bound", max=1.0, basis=CH, note="the same, set as printed")
both("held_full", "bound", max=1.0, basis=CH, note="points: the same down to SHE -2.2 V")
both("depth_buffer", "bound", max=1.0, basis=CH, note="points: no turn without the buffer")
SPEC += [("min_off_all", "bound", dict(min=2.0, basis=CH, note="least depth without the reaction over 8 sets and 2 layers")),
         ("max_held_all", "bound", dict(max=1.0, basis=CH, note="largest depth with the pH held over 8 sets and 2 layers"))]
for name in ("depth_base", "depth_half", "printed_base"):
    both(name, "value", rtol=5e-3)
both("off_size", "value", rtol=2e-3)
both("printed_off_size", "value", rtol=2e-3)
SPEC += [("depth_co_all_f", "value", val(5e-3)), ("depth_co_all_w", "bound", dict(max=1.0, basis=CH, note="points: pH held for CO only, to SHE -2.2 V")),
         ("depth_h2_all_f", "bound", dict(max=1.0, basis=CH, note="points: pH held for H2 only, to SHE -2.2 V")), ("depth_h2_all_w", "value", val(5e-3))]
both("depth_fix", "bound", max=1.0, basis=CH, note="points: another held pH, an identity: the held curve moved along the potential axis")
for name in ("depth_fine_base", "depth_fine_off", "depth_fine_half"):
    both(name, "value", rtol=1e-3)
both("printed_start", "value", rtol=1e-3)
both("printed_start_rhe", "value", rtol=1e-3)
both("hco3_av", "value", rtol=5e-3)
both("ratio_off", "bound", max=1.0, basis=CH, note="SHE -1.6 V: without the reaction the CO current is lower")
both("ratio_held", "bound", min=3.0, basis=CH, note="SHE -1.6 V: with the pH held it is much higher")
both("ratio_off_size", "value", rtol=1e-3)
both("ratio_held_size", "value", rtol=2e-3)
both("k_held", "value", rtol=2e-3)
both("ph_rise", "value", rtol=5e-3)
SPEC += [("per_ph", "value", val(1e-6)), ("off_165", "bound", dict(max=1.0, basis=CH, note="flooded, SHE -1.65 V, ratio without/with the reaction")),
         ("off_185", "bound", dict(min=1.0, basis=CH, note="flooded, SHE -1.85 V")), ("cost_max", "bound", dict(max=1.10, basis=CH, note="flooded, largest ratio to SHE -2.2 V")),
         ("cost_size", "value", val(1e-3)), ("cost_from", "value", val(1e-3)),
         ("cost_count", "exact", dict(margin=float(np.abs(off["flooded"] - 1).min()), min_margin=1e-4, note="flooded potentials of 23 with a ratio above 1"))]
both("x_reaction", "bound", min=1.0, basis=CH, note="SHE -1.6 V: a doubled reaction raises the CO current")
for n in ("henry", "k", "area", "dco2", "sigma", "ph"):
    both(f"x_{n}", "value", rtol=1e-3)
both("loss", "value", rtol=2e-3)
SPEC += [("supply", "value", val(1e-6))]
both("j_turn", "value", rtol=2e-3)
for n in ("half", "one", "two"):
    both(f"turn_{n}", "bound", min=0.6, max=1.1, basis=CH, note="current at the turn over F k c_HCO3")
for n, c in (("c025", 0.25), ("c100", 1.0)):
    both(f"turn_{n}", "bound", min=0.6, max=1.1, basis=CH, note=f"the same with {c} M KHCO3 in the electrolyte")
SPEC += [(n, "value", val(5e-3)) for n in ("deep_gain_f", "deep_loss_w")] + [(n, "value", val(1e-3)) for n in ("drawn_gain_f", "drawn_loss_w")]
SPEC += [("gain_eps_w", "value", val(5e-3))]
both("gain_q", "value", rtol=5e-3)
SPEC += [("pl_fall", "bound", dict(min=0.90, basis=CH, note="planar, 130 um: fall after the maximum")), ("pl_drop_off", "bound", dict(max=0.01, basis=CH, note="planar: largest fall without the reaction")),
         ("pl_max", "value", val(1e-3)), ("pl_at", "value", val(1e-3)), ("pl_over_lim", "value", val(1e-4)), ("pl_rms_j", "bound", dict(max=0.05, basis=CH, note="DIGITISED, after the fit of the thickness")),
         ("pl_rms_fe", "value", val(1e-2)), ("pl_n_max", "exact", dict(note="of 9 electrolytes and layers: a maximum with the reaction")),
         ("pl_n_none", "exact", dict(note="of 9: no fall above 1 % without the reaction")),
         ("pl_held_gap", "bound", dict(max=1e-6, basis="identity", note="planar: the pH held only shifts the potential")),
         ("pl_identity", "bound", dict(max=1e-6, basis="identity", note="J = J_lim (1 - c_s/c_b) without the reaction"))]
for e in (13, 16):
    both(f"route_{e}", "bound", max=2e-4, basis=CH, note=f"finite volumes against collocation, SHE -{e / 10} V")
SPEC += [("order", "bound", dict(min=1.8, max=2.2, basis="theory", note="self-convergence, flooded, 40, 80, 160 cells"))]
SPEC += [("limit_gap", "bound", dict(max=2e-5, basis=CH, note="extrapolated limit against collocation"))]
SPEC += [("grid_16", "value", val(2e-2)), ("grid_22", "value", val(2e-2))]
both("path", "bound", max=1e-7, basis="tolerance", note="two continuation paths")
both("phi", "bound", max=0.05, basis=CH, note="mV, solved against integrated potential")
for n in ("charge", "carbon"):
    both(n, "bound", max=1e-9, basis="identity", note="residual over the total")
SPEC += [(f"jac_{n}", "bound", dict(max=1e-4, basis="tolerance", note="coded Jacobian against central differences")) for n in ("flooded", "wetted", "planar")]
SPEC += [("roughness", "value", val(1e-3)), ("mesh", "value", val(1e-3)), ("c_co2_bulk", "value", val(1e-3))]


def derived(d):
    """Claims that quote the size of a quantity whose verdict is another claim, and differences."""
    d = dict(d)
    for t in "fw":
        for new, old in ((f"off_size_{t}", f"depth_off_{t}"), (f"printed_off_size_{t}", f"printed_off_{t}"), (f"ratio_off_size_{t}", f"ratio_off_{t}"), (f"ratio_held_size_{t}", f"ratio_held_{t}")):
            if old in d:
                d[new] = d[old]
        if f"printed_start_{t}" in d:
            d[f"printed_start_rhe_{t}"] = d[f"printed_start_{t}"] + M.AXIS
        if f"ph_off_{t}" in d:
            d[f"ph_rise_{t}"] = d[f"ph_off_{t}"] - d[f"ph_base_{t}"]
    if "cost_max" in d:
        d["cost_size"] = d["cost_max"]
    return d


V.update(off_165=off["flooded"][E9.index(-1.65)], off_185=off["flooded"][E9.index(-1.85)], cost_count=int(np.sum(off["flooded"] > 1)))
V = derived(V)
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, V[name] if kind == "exact" else float(V[name]), **opt)
for literal, name in (("0.73", "turn_two_f"), ("0.73", "turn_two_w"), ("0.89", "turn_one_f"), ("0.86", "turn_one_w"), ("25", "depth_base_w"), ("24", "off_size_w"), ("2.75", "per_ph"), ("3.1", "depth_base_f"), ("6.7", "off_size_f"),
                      ("0", "depth_held_f"), ("210", "j_turn_f"), ("203", "j_turn_w"), ("236", "supply"), ("5", "hco3_av_f"), ("5", "hco3_av_w"),
                      ("10.3", "printed_base_w"), ("27.0", "printed_off_size_w"), ("0", "printed_held_w"), ("-0.7", "printed_start_rhe_w"),
                      ("9", "drawn_gain_f"), ("12", "deep_gain_f"), ("8", "drawn_loss_w"), ("7", "deep_loss_w")):
    claims.says(literal, name)                 # the numbers of the opening and of the paragraphs under it

# %%
_t = time.time()


def two(name, pair_):
    return {f"{name}_{t}": float(x) for t, x in zip("fw", pair_)}


def everything(p):
    """Every quantity of the gas-diffusion electrode for another parameter set (one physical defect)."""
    d = {}
    for name, key in (("base", "base"), ("off", "reaction_off"), ("half", "pH_term_half")):
        d.update(two(f"depth_{name}", depths(p, SW[key])))
    d.update(two("depth_co_all", depths(p, SW["pH_term_frozen_CO_only"], E9)))
    d.update(two("depth_h2_all", depths(p, H2_ONLY, E9)))
    for l, t in TAG.items():
        s, fine = M.score(RUNS, l, p, DATA), M.score(RUNS, l, p, DATA, ("56",), 120)
        d.update({f"{n}_{t}": s[k] for n, k in (("s4a", "4a"), ("s4b", "4b"), ("s9", "9"), ("s1011", "1011"))})
        d.update({f"{n}_{t}": fine[k] for n, k in (("s5ab", "5ab"), ("s5cd", "5cd"), ("s6a", "6a"), ("s6b", "6b"))})
        q = {k: RUNS.gde(l, replace(p, **SW[k]), (-1.6,))[-1.6] for k in ("base", "reaction_off", "pH_term_frozen")}
        d.update({f"ratio_off_{t}": q["reaction_off"]["JCO"] / q["base"]["JCO"], f"ratio_held_{t}": q["pH_term_frozen"]["JCO"] / q["base"]["JCO"], f"k_held_{t}": q["pH_term_frozen"]["K0"],
                  f"ph_base_{t}": q["base"]["pHL"], f"ph_off_{t}": q["reaction_off"]["pHL"], f"loss_{t}": q["base"]["loss"], f"j_turn_{t}": RUNS.turn(l, p)[1]})
    for _, n, change in DOUBLE:
        d.update(two(f"x_{n}", ratio_at(p, change)))
    d["cost_from"], d["cost_max"], _ = M.reaction_cost(RUNS, p)
    current = lambda l, **c: RUNS.gde(l, replace(p, **c), (-1.6,))[-1.6]["JCO"]
    d["gain_eps_w"] = current("wetted", eps0=0.6) - current("wetted", eps0=0.3)
    d.update(two("gain_q", [current(l, q=5.0) - current(l) for l in LAYERS]))
    return d


def ratio_row(e_f, e_w):
    """The verdict on the reaction taken at other potentials."""
    return dict(ratio_off_f=off["flooded"][E9.index(e_f)], ratio_off_w=off["wetted"][E9.index(e_w)])


QUARTER = dict(ph_co=0.75, ph_h2=0.75)
LAYER_120 = replace(BASE, delta=120e-6)


def planar_row(p, second=SW["reaction_off"]):
    q, (j, fe_) = planar_case(p, second), planar_scores(p)
    return dict(pl_fall=q["fall"], pl_drop_off=q["drop_off"], pl_max=q["top"][0], pl_at=q["top"][1], pl_over_lim=q["over_lim"], pl_rms_j=j, pl_rms_fe=fe_)


def held_planar(change):
    return abs(M.planar_maximum(replace(BASE, **change))[0] / V["pl_max"] - 1)


def flooded_off(e):
    return off["flooded"][E9.index(e)]


ROWS = {
    "temperature 293.15 K as printed": lambda: everything(replace(BASE, T=293.15)),
    "k from the current of the other layer": lambda: coefficient_claims(five_k(other=True)),
    "CO2 line of Fig. 5a without the porosity factor": lambda: dict(k_co2=co2_line_k(eps=1.0)),
    "no printed value put back": lambda: dict(n_needed=int(sum(worst(SCORE["baseline"]) > 1 for _ in SIX))),
    "reaction off and pH held together": lambda: two("depth_off", depths(BASE, BOTH)),
    "printed set: pH held in place of the reaction off": lambda: two("printed_off", printed_depths(SW["pH_term_frozen"])),
    "all terms in place of a held pH or an absent buffer": lambda: {**two("depth_held", depths(BASE, {})), **two("printed_held", printed_depths({})), **two("depth_buffer", depths(BASE, {})),
                                                                  **two("depth_co_all", depths(BASE, {})), **two("depth_h2_all", depths(BASE, {})), **two("held_full", depths(BASE, {})),
                                                                  **two("depth_fix", depths(BASE, {}))},
    "all sets: pH held in place of the reaction off, and the reverse": lambda: (lambda a: dict(min_off_all=min(min(x) for x, _ in a.values()), max_held_all=max(max(y) for _, y in a.values())))(
        {n: (RD[n][1], RD[n][0]) for n in RD}),
    "printed set: reaction off in place of all terms": lambda: {**two("printed_base", printed_depths(SW["reaction_off"])), **two("printed_start", PRINTED_OFF_START)},
    "0.01 V depths read on the potentials of the figure": lambda: {f"depth_fine_{n}_{t}": V[f"depth_{n}_{t}"] for n, _, _ in FINE_CASES for t in "fw"},
    "bicarbonate read at SHE -1.1 V in place of the turn": lambda: two("hco3_av", [share_left(l, "hco3_av", -1.1) for l in LAYERS]),
    "three quarters of the pH term in place of a held pH": lambda: {**two("ratio_held", ratio_at(BASE, QUARTER)), "per_ph": 10 ** (0.44 * 0.75 * 2.303 / np.log(10))},
    "reaction off judged at SHE -1.9 V flooded, -2.2 V wetted": lambda: ratio_row(-1.9, -2.2),
    "flooded ratios judged at SHE -1.8 and -1.6 V": lambda: dict(off_165=flooded_off(-1.8), off_185=flooded_off(-1.6)),
    "wetted layer in place of the flooded one": lambda: dict(off_185=off["wetted"][E9.index(-1.85)], cost_count=int(np.sum(off["wetted"] > 1))),
    "coefficients of Eq. 34": lambda: dict(cost_max=max(RUNS.gde("flooded", replace(BASE, k_one=0.0, reaction=0.0), E9)[e]["JCO"]
                                                        / RUNS.gde("flooded", replace(BASE, k_one=0.0), E9)[e]["JCO"] for e in E9),
                                           **two("turn_one", [TURN[l, 1.0][1] / (0.1 * M.F * K34[1] * M.bulk(500.0)[1][1]) for l in LAYERS])),
    "reaction halved in place of doubled": lambda: two("x_reaction", ratio_at(BASE, dict(reaction=0.5))),
    "supply of the baseline kept for the other coefficients": lambda: {**two("turn_half", [TURN[l, 0.5][1] / V["supply"] for l in LAYERS]), **two("turn_two", [TURN[l, 2.0][1] / V["supply"] for l in LAYERS])},
    "supply of 0.5 M kept for the other electrolytes": lambda: {k: v for c, n in SALT.items() for k, v in two(f"turn_{n}", [TURN_C[l, c][1] / V["supply"] for l in LAYERS]).items()},
    "far end of Fig. 9 read at SHE -1.7 V in place of -2.2 V": lambda: deep_end(-1.7),
    "supply with twice the coefficient": lambda: dict(supply=2 * V["supply"]),
    "planar layer 120 um": lambda: planar_row(LAYER_120),
    "planar layer 60 um": lambda: planar_row(replace(BASE, delta=60e-6)),
    "planar: pH held in place of the reaction off": lambda: {"pl_drop_off": planar_case(BASE, SW["pH_term_frozen"])["drop_off"],
                                                             "pl_n_none": sum(q["drop_off"] <= 0.01 for _, _, q in variant_rows(second=SW["pH_term_frozen"]))},
    "planar: reaction off in place of all terms": lambda: dict(pl_n_max=sum(M.planar_maximum(replace(BASE, c_salt=c, delta=d * 1e-6, reaction=0.0)) is not None for c, d in VARIANTS)),
    "planar: pH held for CO only": lambda: dict(pl_held_gap=held_planar(dict(ph_co=0.0))),
    "planar: 1 % of the reaction left on": lambda: dict(pl_identity=planar_case(BASE, dict(reaction=0.01))["identity"]),
    "page route with Henry's constant 34.1": lambda: second_route(replace(BASE, henry=34.1)),
    "uniform grid": lambda: (lambda u: dict(order=u["orders"][-1], limit_gap=abs(u["values"][-1] / CV["F2_flooded_-1.6_JCO_mAcm2"] - 1)))(grid_order(0.0)),
    "flow rate 2.5 in place of 5 ml/min": lambda: two("gain_q", [RUNS.gde(l, replace(BASE, q=2.5), (-1.6,))[-1.6]["JCO"] - at[l, "base"]["JCO"] for l in LAYERS]),
    "CO2 diffusivity doubled, the two layers exchanged": lambda: two("x_dco2", (V["x_dco2_w"], V["x_dco2_f"])),
    "sweep grid of 40 cells": lambda: grid_error(40),
    "second path stopped 1 uV further": lambda: two("path", two_paths(-1.600001)),
    "Eq. 19 with the sign as printed": lambda: {k: v for k, v in identities(replace(BASE, migration_sign=-1.0)).items() if k.startswith("phi")},
    "hydroxide made with H2 left out of the charge row": lambda: {k: v for k, v in identities(replace(BASE, h2_hydroxide=0.0)).items() if k.startswith("charge")},
    "CO2 used by the electrode left out of the carbon row": lambda: {k: v for k, v in identities(replace(BASE, co_carbon=0.0)).items() if k.startswith("carbon")},
    "Jacobian taken 1 % away from the state": lambda: jacobian_error(0.01),
    "porosity 0.6 in the closed forms": lambda: (lambda g_: dict(mesh=g_.l_cl / 0.01e-6 + 100))(M.GDE("flooded", replace(BASE, eps0=0.6))),
    "half loading in the roughness factor": lambda: (lambda g_: dict(roughness=g_.a_v * g_.l_cl))(M.GDE("flooded", replace(BASE, load=1.0))),
    "bulk saturated with CO2": lambda: dict(c_co2_bulk=M.bulk(500.0, BASE.henry)[1][0]),
}
claims.define_rows(list(ROWS))
FAILED = {}
for row, run in ROWS.items():
    got = derived(run())
    FAILED[row] = [(n, got[n]) for n, _, _ in SPEC if n in got and claims.breaks(row, n, got[n])]
table(["injected defect", "claims that fail", "examples"], [[row, str(len(f)), "; ".join(f"{n} = {x:.3g}" for n, x in f[:4])] for row, f in FAILED.items()])
open_ = sorted(set(claims.metrics) - {n for f in FAILED.values() for n, _ in f})
print(f"{len(ROWS)} rows; {len(claims.metrics) - len(open_)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(open_) or 'none'}")
TIMES["break table"] = time.time() - _t
print(f"(here {time.time() - T_START:.0f} s in all, {RUNS.sweeps} sweeps, {RUNS.iterations} Newton iterations; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the paper or its code is in error, or where 5.0e-5 m/s and 298.15 K come from. That the pH term is right for silver. That the planar inputs are the paper's. That the reaction with
# hydroxide is harmless: it takes CO2, makes the planar maximum, and costs CO current in the flooded layer at the most negative potentials. That the set as printed describes a real cell. Anything about the measured points in Fig. 4a.
#
# ## What pymrm adds
#
# pymrm supplies the operators, the stacked layout of three domains, the numerical Jacobian of the gas flux, Newton's method and the checks. Migration, electroneutrality, the K$^+$ condition, Eq. 35 and the kinetics are the page's own code, and the numerical
# method is a standard finite-volume one. What the page adds to the paper is the test with the switches, the bicarbonate supply as the place of the turn, and the coefficient that the drawn curves share. The rise of the pH as the origin of the turn, the
# reaction and the pH term are in the paper.

# %% [markdown]
# ## Reuse
#
# - **Other electrodes of this kind.** `Params(load=..., eps0=..., q=...)` and `GDE("flooded" or "wetted", p).sweep([-1.6])`. Tried for loadings of 1 to 4 mg/cm², porosities of 0.3 to 0.7 and flow rates of 0.05 to 5 ml/min, down to SHE -2.2 V.
#   The electrolyte is an argument of `GDE` itself: `GDE("flooded", p, c_salt=1000.0)` is 1.0 M KHCO3, and the default is 0.5 M. Tried for 0.1 to 1.5 M with the other parameters at their defaults, down to SHE -2.2 V.
#   `Params.c_salt` and `Params.delta` are read by `Planar` only and do nothing in `GDE`.
#   These runs solve, but at the most negative potentials the concentrations are far beyond what a dilute-solution model can describe (the values of the base set and of the paper's
#   warning about precipitation are printed below). The largest grid error found
#   is that of the flooded layer with 4 mg/cm², printed in *Validation*; use 160 cells when that matters. The flow rate enters through its square root, which was compared with Fig. 11 only.
# - **Look for the cause with switches.** `reaction`, `buffer`, `ph_co` and `ph_h2` are factors; 0, 0.5 and 1 were tried for each. Change one cause at a time, and compare at the same potential.
#   The pH is one cause with two factors: set `ph_co` and `ph_h2` to 0 together, as in the runs that this page calls *pH held (both reactions)*. With `ph_h2=0` alone the turn of
#   the wetted layer becomes deeper, and that of the flooded layer disappears (the depths with one factor at 0 are printed above).
# - **Stop a curve with a held pH early.** Its K$^+$ concentration grows without the brake of the pH term, to the values printed above at SHE -1.6 V and more beyond it, where a dilute-solution model says nothing. All held curves of this page solve to SHE -1.75 V.
# - **A flat electrode.** `Planar(Params(c_salt=..., delta=...))`. Tried for 0.1 M KHCO3 with 60 to 160 µm and 0.5 M with 60 to 170 µm.
# - **Related pages:** `J3.1` (Tafel kinetics), `J3.4` (a porous electrode with an electrolyte), `J3.6` (transport with a coupled potential in a fuel cell), `B1.1` (diffusion with reaction in a pellet).

# %%
_deep = {l: RUNS.gde(l, BASE, E9) for l in LAYERS}
put("k_deep", [_deep[l][-2.2]["K0"] for l in LAYERS])
PRECIPITATE = 1500.0          # mA/cm2 of CO current, p. 16980
put("j_cross", [next(e for e in E9 if _deep[l][e]["JCO"] > PRECIPITATE) for l in LAYERS])
say("""In the base runs K$^+$ at the electrolyte side reaches <<k_deep_f:.0f>> / <<k_deep_w:.0f>> M at SHE -2.2 V. The paper says that K$_2$CO$_3$ may precipitate above <<limit:.1f>> A/cm2 of CO current (p. 16980),
which the model exceeds from SHE <<j_cross_f:.2f>> / <<j_cross_w:.2f>> V on.""", limit=PRECIPITATE / 1000, **V)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

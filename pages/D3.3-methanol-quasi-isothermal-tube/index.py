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
# title: "Methanol synthesis tube: does a cooled tube beat the best isothermal tube?"
# description: "Graaf's methanol kinetics (page C2.4) at Vanden Bussche and Froment's Table 1 feed and 9.8 MPa: the best isothermal tube against a chosen wall-cooled tube fed at its coolant temperature, at equal catalyst, solved with pymrm and decided by roots of derivatives of the discrete model."
# categories: [sec:D, struct:S2, tier:T1, data:tier2, phase:gas-solid]
# date: 2026-12-14
# ---
#
# # Methanol synthesis tube: does a cooled tube beat the best isothermal tube?
#
# **Catalog ID:** `D3.3` · **Structures:** `S2` (a steady wall-cooled plug-flow tube, one sparse finite-volume Newton system) · **Tier:** T1
#
# **At equal catalyst, a wall-cooled methanol tube can make more methanol than the best isothermal tube: 4 % more with the rate law of
# Graaf et al. (1988), 1 % more with that of Vanden Bussche and Froment (page C2.5).** This holds for one tube, cooling and catalyst load
# chosen here, at the feed composition and 9.8 MPa of Vanden Bussche and Froment (1996), the feed entering at the coolant temperature, set at
# its best value for each rate law and cooling. With a third of that cooling, or with the coolant 10 K colder, the cooled tube falls behind; 10 K hotter it falls behind
# with the second rate law. The best temperature falling with conversion is textbook knowledge; the page gives the size of the gain. Both
# rate laws are extrapolated: the pressure and the hot spot (267 and 285 °C) exceed their data (to 245 and 280 °C).
#
# Vanden Bussche and Froment set two methanol reactors against the usual multibed adiabatic one: multitubular reactors "provide quasi isothermal
# conditions, yielding higher conversions" (p. 729), and in their reversed-flow reactor "the temperature decrease towards the reactor exit allows for a
# higher carbon conversion to methanol than in the traditional multibed adiabatic reactor" (p. 730). This page asks a question the paper does not
# compute: at equal catalyst, does the best isothermal tube or a wall-cooled tube give more methanol? The feed and pressure are those of the paper's
# Table 1, and Graaf's rate law comes from page C2.4.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.7"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.3-methanol-quasi-isothermal-tube"  # equals the page directory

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
# Imports. pymrm contributes the tube (construct_convflux_upwind, construct_div, NumJac, newton, compute_boundary_values in model.py),
# find_roots for every optimum, crossing and edge, observed_orders, and the equilibrium through page C2.4's equilibrium_composition (newton).
import importlib.util
import math
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as D

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def page_module(page):
    """Import another page's model.py: from the checkout, else from GitHub at GALLERY_REF."""
    src = next((p / "pages" / page / "model.py" for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "pages" / page / "model.py").is_file()), None)
    if src is None:
        src = _shared / f"{page}-model.py"
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/computational-chemical-engineering/"
            f"pymrm-gallery/{GALLERY_REF}/pages/{page}/model.py", src)
    name = page.split("-")[0].replace(".", "_") + "_model"
    spec = importlib.util.spec_from_file_location(name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses look their module up while defining
    spec.loader.exec_module(mod)
    return mod


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


C24 = page_module("C2.4-graaf-methanol-synthesis")
from_c24 = (C24.GraafKinetics, C24.equilibrium_constants, C24.GRAAF1988, C24.EQUIL_VBF,
            C24.equilibrium_composition, C24.R_GAS, C24.NU, C24.SPECIES)
kin = C24.GraafKinetics()             # par GRAAF1988, eq EQUIL_VBF, std "bar", activity 1
NU, SPECIES = C24.NU, C24.SPECIES

# %% [markdown]
# ## Background
#
# **Sources.** K. M. Vanden Bussche and G. F. Froment, *The STAR configuration for methanol synthesis in reversed flow reactors*, Can. J. Chem. Eng.
# **74**, 729-734 (1996), doi 10.1002/cjce.5450740524 (VB), read in full from the page images (journal page = PDF page + 728); and G. H. Graaf,
# E. J. Stamhuis and A. A. C. M. Beenackers, *Kinetics of low-pressure methanol synthesis*, Chem. Eng. Sci. **43**(12), 3185-3195 (1988),
# doi 10.1016/0009-2509(88)85127-3, used through page C2.4, which reads its rate law (model A3B2C3, eqs 43-51) and the equilibrium constants;
# this page imports them and does not retype them. Two other rate laws test the result: the constants that Graaf's group published in 1990, as
# reprinted by Nestler et al. (2020), Table 6 (p. 10), and the rate law of Vanden Bussche and Froment (J. Catal. 161, 1996) from page C2.5.
#
# **What VB print** (each statement attributed to where it is printed):
#
# - Table 1 (p. 730), the process conditions of their MBAR and RFR simulations: a vessel of 4 m diameter and 8.4 m length,
#   feed at 513.2 K and 9.8 MPa, 59.9 kg/s, and the feed composition in mol% (CO, H2O, MeOH, H2, CO2 and "Inert");
# - that the plant's multibed adiabatic reactor (MBAR) gives an effluent with 5.1 mol% methanol and that their model with Graaf's kinetics gave 5.0 mol%
#   (p. 730), used outside Graaf's "original experimental pressure window" (1.5 to 5 MPa);
# - Table 2 (p. 731): the computed exit methanol of the MBAR and of two reversed-flow cases (5.0, 5.04 and 5.26 mol%), and in the text a
#   time-averaged 5.6 mol% for the STAR configuration (p. 734);
# - two sentences on temperature profiles, both against the multibed adiabatic reactor: multitubular reactors "provide quasi isothermal conditions,
#   yielding higher conversions" (p. 729), and "the temperature decrease towards the reactor exit allows for a higher carbon conversion to methanol than
#   in the traditional multibed adiabatic reactor" (p. 730). They do not compare an isothermal tube with a cooled one.
#
# **What VB do not print:** the reactor model (it is "described elsewhere (Vanden Bussche et al., 1993)", p. 730, not consulted), any catalyst or bed
# property, heat of reaction or heat capacity, any multitubular design, the MBAR design, or the STAR recycle fraction and phase times. Their MBAR, RFR
# and STAR results therefore cannot be rebuilt here, and the page does not try; it quotes them.
#
# **Published tube designs exist.** Nestler et al. (2020), Table 1 (p. 3), print the dimensions and temperatures of a steam-cooled methanol tube taken
# from other papers (0.038 m inside diameter, 7.022 m of catalyst, inlet 230 °C, coolant 252 °C). They print no plant data, bulk density or value of the
# wall coefficient, and this page does not use their tube. In their simulations of it (65 bar, COR 0.75, SN 2.0, a feed richer in CO$_2$, p. 6) the hot
# spots are 265 and 268 °C (p. 7) over the 252 °C coolant, 13 to 16 K above it; the rise of this page's tube is computed in R3 below. A test against a plant
# would need a design with those values and measured temperatures.
#
# **What this page chooses** (each labelled CHOSEN below, with why): the inert's molar mass, the bulk density, the tube, the wall coefficient,
# the molar heat capacity of the feed, the inlet temperature, the coolant window and the verdict threshold. With these the Table 1 vessel fixes the catalyst
# per mol of feed, and Graaf's kinetics decide, without any design, the best isothermal tube; with a chosen cooling they decide the question above.

# %% [markdown]
# ## The published model
#
# Graaf's three reactions (eqs 1-3, through page C2.4's `NU`): A: CO + 2 H$_2$ = CH$_3$OH; B: CO$_2$ + H$_2$ = CO + H$_2$O; C: CO$_2$ + 3 H$_2$ =
# CH$_3$OH + H$_2$O, with the rates $r_A, r_B, r_C$ of model A3B2C3 (eqs 43-51) in mol/(s kg$_{cat}$) from fugacities in bar
# (C2.4's `GraafKinetics.rates`). The equilibrium constants are the two-term forms $\log_{10} K_{p3} = 3066/T - 10.592$ and $\log_{10} K_{p2} =
# -2073/T + 2.029$, $K_{p1} = K_{p3}/K_{p2}$ (C2.4's `EQUIL_VBF`). Neither VB nor Graaf (1988) print a reactor model for this page; the tube below is
# the page's (equation numbers E of the page):
#
# | id | equation | symbol in the code |
# |---|---|---|
# | E4 | heats from the van 't Hoff slopes: $\Delta H_A = -R \ln 10\,(3066 + 2073)$, $\Delta H_B = R \ln 10 \cdot 2073$, $\Delta H_C = -R \ln 10 \cdot 3066 = \Delta H_A + \Delta H_B$ | `D.heats` |
# | E7 | $dn_j/d\tau = \sum_i \nu_{ji} r_i(f, T)$, $f = p\, n/(\sum n + n_I)$; $C\, dT/d\tau = \sum_i (-\Delta H_i) r_i - a (T - T_c)$; $n(0) = y_{feed}$, $T(0) = T_c$ | `D.CooledTube` |
# | E7' | isothermal tube: $T = T_c$ everywhere | `isothermal=True` |
# | E8 | finite volumes in $\tau$, upwind convection with unit velocity, the source averaged over the two faces of each cell (implicit trapezoidal rule, order 2) | `scheme="trapezoid"` |
# | E9 | $\tau_{T1} = \rho_b (V/\dot m) M_{mix}$, $V = \pi D^2 L/4$ | `cf.table1_anchor` |
# | E10 | equilibrium of A and B with the inert: $n = y_{feed} + \nu_{:,AB}\, x$, $y = n/(1 - 2 x_A)$ | `cf.y_from_extents` |
# | E11 | adiabatic equilibrium: $C (T - T_{in}) = (-\Delta H_A) x_A + (-\Delta H_B) x_B$ | `T_ad_eq` |
# | E13 | $dy_{out}/dT_c$ and $dy_{out}/da$ from the converged Jacobian, $J\, du/d\phi = -\partial g/\partial \phi$ | `CooledTube.sensitivity` |
# | E14 | optimum: $T_c^*$ = the one root of $dy_{out}/dT_c$ on the coolant window | `D.optimum` |
# | E15 | $\Delta(\mathrm{NTU}) = y^*_{cooled} - y^*_{iso}$ at equal $\tau$, $\mathrm{NTU} = a \tau/C$; BEATS if $\Delta \ge 5\times10^{-4}$, LOSES if $\Delta \le -5\times10^{-4}$, else EVEN | `r4_level` |
# | E16 | minimum isothermal catalyst for a target fraction: the $\tau$ at which $\max_T y_{iso}(T; \tau) = y_t$ | `tau_min` |
# | E17 | $T_{eq}(y)$: the temperature at which the equilibrium of the feed leaves exactly the fraction $y$ | `T_eq` |
#
# Units: T in K, p in bar, $\tau = W/F_0$ in kg$_{cat}$ s per mol of feed, amounts per mol of feed, $a$ in W/(kg$_{cat}$ K), $C$ in J/(K mol$_{feed}$).
# With $s = \tau$ the tube depends on the cooling only through NTU and on the heats only through $(-\Delta H)/C$ (E7).

# %% [markdown]
# ## Parameters and assumptions
#
# Printed (VB Table 1, read as strings from the page's CSV): the feed, 9.8 MPa, 513.2 K, 59.9 kg/s, the 4 m by 8.4 m vessel. Graaf's constants
# through page C2.4. Everything else is CHOSEN, none of it printed:
#
# - CHOSEN: inert = Ar (VB's Nomenclature lists Ar among the model's components, p. 734; the text names methane and nitrogen as the loop inerts, p. 730):
#   only its molar mass matters (mass flow to molar flow). N$_2$ and CH$_4$ are corners of the verdict.
# - CHOSEN: CIAAW standard atomic weights for the molar masses; bulk density $\rho_b$ = 1200 kg/m$^3$ (neither paper prints one); the whole Table 1 vessel holds catalyst.
# - CHOSEN: tube diameter 0.040 m and wall coefficient U = 200 W/(m$^2$ K), so $a = 4U/(d_t \rho_b)$: both are chosen values, not a published design.
# - CHOSEN: $C$ = 30 J/(K mol$_{feed}$), constant (neither paper prints a heat capacity); corners 27 and 33.
# - CHOSEN: the feed enters at the coolant temperature (a preheated feed); corner: the feed at Table 1's 513.2 K.
# - CHOSEN: isobaric, ideal gas $f_j = y_j p$ and fugacities in bar in $K_{p1}, K_{p3}$ (page C2.4's readings F1 and E1); activity 1 (Graaf's intrinsic rates; corner 0.5).
# - CHOSEN: heats from the slopes of the equilibrium correlation (E4), so the heats and the equilibrium are consistent.
# - CHOSEN, fixed before the run: coolant window 460 to 580 K, NTU window 1.5 to 2000, verdict threshold 5e-4 in mole fraction (half the last printed
#   digit of the MBAR's computed 5.0 mol%).
# - Graaf fitted 15 to 50 bar and 483.15 to 518.15 K; VB use the kinetics at 98 bar (p. 730). Every result at 98 bar, and every temperature above
#   518.15 K, is an extrapolation of Graaf's kinetics: the page says so where it uses one. Graaf et al. observed intra-particle diffusion limitation
#   above 245 °C (518.15 K) and left those runs out (p. 3189), so the intrinsic rates used in the hot zone are an upper estimate.

# %%
T1 = load_data("vandenbussche-1996-table1.csv", page=PAGE, dtype=str)
T1S = dict(zip(T1["item"], T1["printed"]))
PR = load_data("vandenbussche-1996-printed.csv", page=PAGE, dtype=str)
PRS = dict(zip(PR["item"], PR["printed"]))
G88 = load_data("graaf-1988-printed.csv", page="C2.4-graaf-methanol-synthesis", dtype=str)
G88S = dict(zip(G88["item"], zip(G88["printed"], G88["pm_printed"])))


def half_unit(s):
    """Half a unit of the last printed digit of the string ``s``."""
    return 0.5 * 10.0 ** (-len(s.split(".")[1]) if "." in s else 0)


Y_FEED = np.array([float(T1S[k]) / 100.0 for k in ("y_CO", "y_CO2", "y_H2", "y_MeOH", "y_H2O")])   # C2.4 order
Y_I = float(T1S["y_inert"]) / 100.0
P_BAR = float(T1S["feed_pressure"]) * 10.0          # MPa -> bar
T_FEED = float(T1S["feed_temperature"])              # K (MBAR inlet; a corner of the verdict)
MOLAR = {"CO": 28.010, "CO2": 44.009, "H2": 2.016, "CH3OH": 32.042, "H2O": 18.015,   # g/mol, CHOSEN: CIAAW
         "Ar": 39.948, "N2": 28.014, "CH4": 16.043}
RHO_B = 1200.0          # kg/m3, CHOSEN
D_TUBE = 0.040          # m, CHOSEN
U_WALL = 200.0          # W/(m2 K), CHOSEN
C_FEED = 30.0           # J/(K mol_feed), CHOSEN
A_D = 4.0 * U_WALL / (D_TUBE * RHO_B)                 # W/(kg_cat K)
WINDOW = (460.0, 580.0)                               # K, coolant window, CHOSEN before the run
NTU_WINDOW = (1.5, 2000.0)                            # CHOSEN before the run
Y_MBAR = float(PRS["MBAR_T2"]) / 100.0
THRESH = half_unit(PRS["MBAR_T2"]) / 100.0            # 5e-4: half the last printed digit of 5.0 mol%
T_GRAAF = tuple(float(t) + 273.15 for t in G88S["T_window"][0].split("-"))   # K, Graaf's fitted range (page C2.4's CSV)
P_GRAAF = tuple(float(v) for v in G88S["p_window"][0].split("-"))             # bar
DH = D.heats(C24.EQUIL_VBF, C24.R_GAS)


def anchor(inert="Ar"):
    """E9 for an inert reading."""
    y = dict(zip(SPECIES, Y_FEED))
    y[inert] = Y_I
    return cf.table1_anchor(float(T1S["diameter"]), float(T1S["length"]), float(T1S["mass_flow_rate"]), y, MOLAR, RHO_B)


ANC = {k: anchor(k) for k in ("Ar", "N2", "CH4")}
TAU_T1 = ANC["Ar"]["tau"]
NTU_D = A_D * TAU_T1 / C_FEED
print(f"feed sum {Y_FEED.sum() + Y_I:.4f}; p {P_BAR:g} bar; tau_T1 {TAU_T1:.4f} kg s/mol (N2 {ANC['N2']['tau']:.4f}, CH4 {ANC['CH4']['tau']:.4f}); "
      f"a {A_D:.4f} W/(kg K); NTU {NTU_D:.4f}; threshold {THRESH:g}")
print(f"heats (J/mol): A {DH[0]:.1f}, B {DH[1]:.1f}, C {DH[2]:.1f}; (-dH_A)/C = {-DH[0] / C_FEED:.1f} K per mol methanol per mol feed")

# %% [markdown]
# ## The data
#
# Two tables read from the page images of VB, as strings (`dtype=str`), each with a `.meta.yaml` sidecar: `vandenbussche-1996-table1.csv` (the 11
# cells of Table 1) and `vandenbussche-1996-printed.csv` (the five printed exit methanol fractions: Table 2's MBAR, RFR 1 and RFR 2, the plant value of
# p. 730 and the STAR value of p. 734). Nothing is digitised from a figure. From page C2.4 the page loads `graaf-1988-printed.csv` for one row, the
# printed interval of $k_{B2}$ (eq 47, the kB2 corners). C2.4's findings about that table: its entries are kept as printed strings; the $\pm$ column
# is the printed confidence interval of one parameter at a time. Neither affects this page beyond the corners, which use the interval as printed.
# From page C2.5 it loads `vandenbussche-1996-table2.csv`, the constants of the second rate law. C2.5's findings about that table: the pre-exponentials
# follow from the paper's Table 1 only with a gas constant between 8.31405 and 8.31471 J/(mol K), so this page takes C2.5's gas constant; the
# pre-exponentials of the water adsorption constant and of the lump $k_5$ are not significant; and the authors' data are not printed, so the constants are used as printed.
# `check_values.csv` holds the check values of a second route (sidecar), asserted before the first claim.

# %%
for name in ("vandenbussche-1996-table1.csv", "vandenbussche-1996-printed.csv", "check_values.csv"):
    print(cite_data(load_meta(name, page=PAGE)))
print(T1.to_string(index=False))
print(PR[["item", "printed", "units", "page", "location"]].to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# `model.py` holds `CooledTube`: the state per cell is the five species amounts per mol of feed and T, shape `(n, 6)`, spatial axis first. Convection
# with unit velocity in $\tau$ is `construct_convflux_upwind` with the inlet as a Dirichlet value passed through `shapes_d` (outward normal $-\tau$:
# $u = u_{in}$, `{"a": 0, "b": 1, "d": 1}`) and `{"outflow": True}` at the outlet, followed by `construct_div` (`nu = 0`). First-order upwind stores in
# each cell the value at its downstream face; averaging the source over the two faces of each cell makes the scheme the implicit trapezoidal rule
# (order 2). `pymrm.newton` solves it, with the source Jacobian by `NumJac`, continued in the coolant temperature from 460 K in steps of at most 5 K
# (a failed step is retried in 0.5 K steps; no temperature is skipped). The outlet is read with `compute_boundary_values`. The sensitivities
# $dy_{out}/dT_c$ and $dy_{out}/da$ solve $J\,du/d\phi = -\partial g/\partial\phi$ once by `splu` on the Jacobian at the converged state, with the
# source blocks by complex step (exact to round-off; the forward differences of `NumJac` move $dy_{out}/dT_c$ in its fifth digit: the break row "NumJac forward differences in the sensitivities" fails its claims).
# Every optimum is the one root of that exact derivative on the coolant window (`find_roots`, an error unless exactly one root). Values quoted at a
# condition are Richardson extrapolations of two grids (order 2), and every ladder is printed.

# %%
# Other rate laws. The 1990 constants of Graaf's group: Nestler et al. (2020), Table 6 (p. 10); their k1, k2, k3 are k_C3, k_B2, k_A3 here.
GRAAF1990 = {"k_A3": (4.89e7, -113000.0), "k_B2": (9.64e11, -152900.0), "k_C3": (1.09e5, -87500.0),
             "K_CO": (2.16e-5, 46800.0), "K_CO2": (7.05e-7, 61700.0), "K_H2O_sqrtK_H2": (6.37e-9, 84000.0)}
C25_PAGE = "C2.5-vandenbussche-froment-methanol-co2-route"
C25 = page_module(C25_PAGE)
PAR_VBF = C25.table2(load_data("vandenbussche-1996-table2.csv", page=C25_PAGE, dtype=str))


def vbf(**edit):
    """The rate law of page C2.5 (reactions C and B) with C2.4's equilibrium constants, which are the same correlation."""
    return D.CO2RouteKinetics(dict(PAR_VBF, **edit), C24.equilibrium_constants, C25.R_GAS)


BASE = dict(kin=kin, p=P_BAR, dH=DH, C=C_FEED, tau=TAU_T1, T_in=None, nu=NU)


def cfg_of(**kw):
    c = dict(BASE)
    c.update(kw)
    return c


def cfg_vbf(**edit):
    """The configuration of the rate law of page C2.5: two reactions (C, B), the same equilibrium and heats."""
    return cfg_of(kin=vbf(**edit), nu=C25.NU[:5], dH=DH[[2, 1]])


def formed(y):
    """Methanol formed per mol of feed from the outlet fraction: y = (y0 + x)/(1 - 2 x)."""
    return (y - Y_FEED[3]) / (1.0 + 2.0 * y)


def more_pct(y, y_iso):
    """Methanol formed in excess of the isothermal tube's, in per cent of the latter."""
    return 100.0 * (formed(y) / formed(y_iso) - 1.0)


def make_tube(n, a=A_D, iso=False, cfg=BASE, scheme="trapezoid", tau=None, T_c=WINDOW[0]):
    """The page's tube (E7, E8) for a configuration ``cfg``."""
    return D.CooledTube(cfg["kin"], cfg["nu"], Y_FEED, Y_I, cfg["p"], cfg["dH"], cfg["C"], 0.0 if iso else a,
                        cfg["tau"] if tau is None else tau, n, T_c, T_in=None if iso else cfg["T_in"],
                        isothermal=iso, scheme=scheme)


def best(n, a=A_D, iso=False, cfg=BASE, scheme="trapezoid", tau=None, jac="complex", profile=False):
    """Optimum (E14) on ``n`` cells: ``T`` (K), ``y``, ``dy_da``; with ``profile`` also the outlet T and the hot spot."""
    tb = make_tube(n, a, iso, cfg, scheme, tau)
    o = D.optimum(tb, *WINDOW, jac=jac)
    out = {"T": o["T"], "y": o["y"], "dy_da": o.get("dy_da", np.nan)}
    if profile:
        out["T_out"] = float(tb.outlet()[5])
        out["tau_max"], out["T_max"] = tb.hot_spot()
        out["faces"], out["x_f"] = tb.faces, tb.x_f
    return out


def rich(levels, key):
    """Richardson (order 2, ratio 2) of ``key`` from the two finest of ``levels`` (a list of dicts)."""
    return D.richardson(levels[-2][key], levels[-1][key])


def eq_x(T, kin_=kin, p=P_BAR, guess=(0.05, 0.01)):
    """Equilibrium extents (x_A, x_B) per mol of feed by page C2.4's equilibrium_composition (pymrm newton).
    Its returned y omits the inert (A6), so only its extents are used."""
    return C24.equilibrium_composition(Y_FEED, T, p, kin_, guess=guess)[1]


def y_eq(T, kin_=kin, p=P_BAR, inert=True):
    """Equilibrium methanol fraction of the feed at T (E10); ``inert=False`` is the A6 trap (y over the five species)."""
    x = eq_x(T, kin_, p)
    if inert:
        return cf.y_from_extents(Y_FEED, Y_I, NU, x)[3]
    n = Y_FEED + NU[:, :2] @ x
    return n[3] / n.sum()


def one_root(f, lo, hi, what, **kw):
    r = find_roots(f, lo, hi, **kw)
    if len(r["roots"]) != 1 or r["failed"]:
        raise RuntimeError(f"{what}: {len(r['roots'])} roots, {len(r['failed'])} failed points on [{lo}, {hi}]")
    return r["roots"][0]


def T_eq(y_t, kin_=kin, inert=True):
    """E17: the one root of y_eq(T) - y_t on 480-600 K."""
    return one_root(lambda T: y_eq(T, kin_, inert=inert) - y_t, 480.0, 600.0, f"T_eq({y_t})", n_scan=25)


def T_ad_eq(T_in=T_FEED, C=C_FEED, dH=DH, kin_=kin):
    """E11: the one root on 530-620 K of C (T - T_in) - (-dH_A) x_A - (-dH_B) x_B."""
    def g(T):
        x = eq_x(T, kin_)
        return C * (T - T_in) + dH[0] * x[0] + dH[1] * x[1]
    T = one_root(g, 530.0, 620.0, "T_ad,eq", n_scan=19)
    return T, cf.y_from_extents(Y_FEED, Y_I, NU, eq_x(T, kin_))[3]


def key_of(x):
    return float(f"{x:.12e}")


def r4_level(n, cfg=BASE, mode="full", ntu_d=None, tau_iso=None, jac="complex"):
    """E15 on n cells: the best isothermal tube, Delta at the design NTU (``mode="design"``), NTU Delta at large NTU
    (``mode="v7"``), the design and the BEATS window (``mode="window"``), and in ``mode="full"`` also the 13-point NTU scan, the BEATS window edges, the break-even and the
    peak (envelope root). ``tau_iso`` sets the isothermal reference's length (a break row); ``jac`` the sensitivity Jacobian."""
    iso = best(n, iso=True, cfg=cfg, tau=tau_iso)
    memo = {}

    def at(ntu):
        k = key_of(ntu)
        if k not in memo:
            memo[k] = best(n, a=ntu * cfg["C"] / cfg["tau"], cfg=cfg, jac=jac)
        return memo[k]

    def delta(ntu):
        return at(ntu)["y"] - iso["y"]

    out = {"T_iso": iso["T"], "y_iso": iso["y"]}
    if mode in ("design", "window", "full"):
        nd = NTU_D * (C_FEED / cfg["C"]) * (cfg["tau"] / TAU_T1) if ntu_d is None else ntu_d   # the design a = A_D
        out.update(Delta_design=delta(nd), Tc_design=at(nd)["T"], ntu_design=nd)
    if mode in ("v7", "full"):
        out["v7"] = [N * delta(N) for N in (500.0, 1000.0, 2000.0)]
    if mode not in ("window", "full"):
        return out
    edges = find_roots(lambda N: delta(N) - THRESH, *NTU_WINDOW, n_scan=13, log=True, xtol=1e-6 if mode == "window" else 1e-10)
    if len(edges["roots"]) != 2 or edges["failed"]:
        raise RuntimeError(f"BEATS window on {n} cells: {len(edges['roots'])} edges")
    out["lo"], out["hi"] = edges["roots"]
    if mode == "window":
        return out
    out["even"] = one_root(delta, *NTU_WINDOW, f"break-even on {n} cells", n_scan=13, log=True, xtol=1e-10)
    out["peak"] = one_root(lambda N: N * cfg["C"] / cfg["tau"] * at(N)["dy_da"], *NTU_WINDOW, f"peak on {n} cells",
                           n_scan=13, log=True, xtol=1e-10)
    out["Delta_peak"], out["Tc_peak"] = delta(out["peak"]), at(out["peak"])["T"]
    grid = np.geomspace(*NTU_WINDOW, 13)
    out["scan"] = [delta(N) for N in grid]
    k = int(np.argmax(out["scan"]))
    out["peak_bracket"] = (grid[k - 1], grid[k + 1])
    out["n_optima"] = len(memo) + 1
    return out


def tau_min(n, y_t, cfg=BASE):
    """E16 route 1 on n cells: the one root in tau on [1, 8] of max_T y_iso(T; tau) - y_t, and T there."""
    last = {}

    def g(tau):
        o = best(n, iso=True, cfg=cfg, tau=tau)
        last[key_of(tau)] = o["T"]
        return o["y"] - y_t
    t = one_root(g, 1.0, 8.0, f"tau_min({y_t})", n_scan=8, xtol=1e-11)
    return {"tau": t, "T": best(n, iso=True, cfg=cfg, tau=t)["T"]}


def tc_point(n, scheme="trapezoid", jac="complex"):
    """The test condition on n cells: isothermal tube at 513.2 K and the design cooled tube with coolant and inlet at 513.2 K."""
    iso = make_tube(n, iso=True, scheme=scheme).solve_at(T_FEED)
    tb = make_tube(n, scheme=scheme)
    tb.solve_at(WINDOW[0])
    tb.solve_at(T_FEED)
    so, si = tb.outlet(), iso.outlet()
    tau_max, T_max = tb.hot_spot()
    out = {"iso_y": iso.y_out(), "iso_dy": iso.sensitivity("T_c", jac=jac)[0], "y": tb.y_out(),
           "dy": tb.sensitivity("T_c", jac=jac)[0], "T_out": so[5], "T_max": T_max, "tau_max": tau_max}
    for j, s in enumerate(SPECIES):
        out[f"iso_n_{s}"], out[f"n_{s}"] = si[j], so[j]
    inv = tb.invariants()
    out["inv_C"], out["inv_H"], out["inv_O"] = (float(np.ptp(inv[k]) / np.abs(inv[k]).max()) for k in ("C", "H", "O"))
    return out


def ladder_level(n, scheme="trapezoid", tol_pair=False):
    """One level of the V5 ladder: the test condition, the design optimum with its profile, the best isothermal tube."""
    out = {f"tc_{k}": v for k, v in tc_point(n, scheme).items()}
    d = best(n, profile=True, scheme=scheme)
    out.update({"Tc": d["T"], "y": d["y"], "T_out": d["T_out"], "T_max": d["T_max"], "tau_max": d["tau_max"]})
    i = best(n, iso=True, scheme=scheme)
    out.update({"T_iso": i["T"], "y_iso": i["y"], "Delta": d["y"] - i["y"]})
    if n == max(NS_V5):
        out["faces"], out["x_f"] = d["faces"], d["x_f"]
    else:
        d.pop("faces"), d.pop("x_f")
    return out


NS_V5 = (500, 1000, 2000, 4000)       # V5 ladder (TC, design optimum): the orders
N_CHECK = 8000                        # with 4000 the Richardson pair of the check rows (the hot spot's parabola needs it)
NS_R4 = (250, 500, 1000)              # R4 ladder for the scan and its roots; Richardson from the two finest
NS_LAW = (250, 500)                   # the other rate laws with their window edges: Richardson of two levels
NS_RICH = (500, 1000)                 # corners, tau_min, pressure and break-row optima: Richardson of two levels
print(f"model ready (here {time.time() - T_START:.1f} s)")

# %% [markdown]
# The heavy work runs here once, in independent jobs (forked worker processes where the machine has several cores; a serial run gives the same
# numbers): the V5 ladder, the R4 ladder, the two other rate laws, the eight corners, the pressure half-units and the minimum isothermal catalyst.

# %%
t0 = time.time()
CORNERS = {
    "inert_N2": cfg_of(tau=ANC["N2"]["tau"]),
    "inert_CH4": cfg_of(tau=ANC["CH4"]["tau"]),
    "activity_0.5": cfg_of(kin=replace(kin, activity=0.5)),
    "C_27": cfg_of(C=27.0),
    "C_33": cfg_of(C=33.0),
    "Tin_513.2": cfg_of(T_in=T_FEED),
}
_kb2, _pm = (float(s) for s in G88S["A_kps_B2"])
CORNERS["kB2_lo"] = cfg_of(kin=kin.edited("k_B2", A=_kb2 - _pm))     # eq 47's printed interval, from C2.4's CSV
CORNERS["kB2_hi"] = cfg_of(kin=kin.edited("k_B2", A=_kb2 + _pm))
PRESS = {"p97.5": cfg_of(p=P_BAR - 10 * half_unit(T1S["feed_pressure"])), "p98.5": cfg_of(p=P_BAR + 10 * half_unit(T1S["feed_pressure"]))}
TARGETS = {"MBAR": Y_MBAR, "lo_edge": Y_MBAR - THRESH, "hi_edge": Y_MBAR + THRESH}

LAWS = {"g90": cfg_of(kin=replace(kin, par=dict(GRAAF1990))), "vbf": cfg_vbf()}

jobs, tags = [], []
for n in NS_R4[::-1]:                 # the longest jobs first
    jobs.append(lambda n=n: r4_level(n)); tags.append(("R4", n))
for k, c in LAWS.items():
    for n in NS_LAW[::-1]:
        jobs.append(lambda n=n, c=c: r4_level(n, cfg=c, mode="window")); tags.append((k, n))
for n in NS_V5 + (N_CHECK,):
    jobs.append(lambda n=n: ladder_level(n)); tags.append(("V5", n))
for k, c in {**CORNERS, **PRESS}.items():
    for n in NS_RICH:
        jobs.append(lambda n=n, c=c: r4_level(n, cfg=c, mode="design")); tags.append((k, n))
for k, y_t in TARGETS.items():
    for n in NS_RICH:
        jobs.append(lambda n=n, y_t=y_t: tau_min(n, y_t)); tags.append(("taumin_" + k, n))
with np.errstate(all="ignore"):
    RES = dict(zip(tags, D.pmap(jobs)))
T_MAIN = time.time() - t0
V5 = [RES[("V5", n)] for n in NS_V5]
R4L = [RES[("R4", n)] for n in NS_R4]
print(f"{len(jobs)} jobs in (here {T_MAIN:.0f} s)")

# %% [markdown]
# ### Check values
#
# The page's functions against the second route's values (`check_values.csv`, sidecar): tube rows are Richardson values of 4000 and 8000 cells: the planned 2000/4000 pair misses the rtol of the hot-spot position rows.
# The hot spot is read by a parabola through three faces, as the plan fixed before the run; its position error depends on where the maximum falls between faces,
# so the 4000/8000 agreement is not evidence of order-2 behaviour of that read-off. Every row must agree within its own rtol before the first claim.

# %%
def rich_pair(tag, key):
    return D.richardson(RES[(tag, NS_RICH[0])][key], RES[(tag, NS_RICH[1])][key])


R1V = {}
R1V["x_tc"] = eq_x(T_FEED)
R1V["y_tc"] = cf.y_from_extents(Y_FEED, Y_I, NU, R1V["x_tc"])
kp = C24.equilibrium_constants(T_FEED)
f_feed = P_BAR * Y_FEED / (Y_FEED.sum() + Y_I)
r_feed = kin.rates(f_feed, T_FEED)
T_EQ = {k: {"T": T_eq(float(s) / 100), "lo": T_eq(float(s) / 100 + half_unit(s) / 100), "hi": T_eq(float(s) / 100 - half_unit(s) / 100)}
        for k, s in PRS.items()}
T_AD, Y_AD = T_ad_eq()
RR4 = {k: rich(R4L, k) for k in ("lo", "hi", "even", "peak", "Delta_peak", "Tc_peak", "Delta_design")}
SCAN = [D.richardson(a_, b_) for a_, b_ in zip(R4L[-2]["scan"], R4L[-1]["scan"])]
V7 = [D.richardson(a_, b_) for a_, b_ in zip(R4L[-2]["v7"], R4L[-1]["v7"])]
TAUMIN = {k: {q: rich_pair("taumin_" + k, q) for q in ("tau", "T")} for k in TARGETS}


def approach(y_star, T):
    return (y_star - Y_FEED[3]) / (y_eq(T) - Y_FEED[3])


# long tubes (V1, V2): one solve each, 1000 cells
def long_iso(n=1000, tau=2000.0, inert=True):
    tb = make_tube(n, iso=True, tau=tau).solve_at(T_FEED)
    if inert:
        return tb.y_out()
    st = tb.outlet()
    return st[3] / st[:5].sum()


def long_adiabatic(n=1000, tau=4000.0, dH=DH):
    """a = 0 with the feed at 513.2 K: the design tube continued from 460 K to 513.2 K, then in the cooling coefficient
    down to 0 (a cold start of the adiabatic tube fails)."""
    tb = make_tube(n, cfg=cfg_of(dH=dH), tau=tau)
    tb.solve_at(WINDOW[0])
    tb.solve_at(T_FEED)
    return tb.continue_cooling(A_D * np.array([0.5, 0.25, 0.1, 0.03, 0.01, 0.0]))


CHECK = {
    "TC_V_bed_m3": ANC["Ar"]["V"], "TC_V_per_mdot_m3s_per_kg": ANC["Ar"]["V_per_mdot"],
    "TC_M_mix_Ar_g_per_mol": ANC["Ar"]["M_mix"], "TC_M_mix_N2_g_per_mol": ANC["N2"]["M_mix"], "TC_M_mix_CH4_g_per_mol": ANC["CH4"]["M_mix"],
    "TC_F0_Ar_mol_per_s": ANC["Ar"]["F0"], "TC_tau_T1_Ar": TAU_T1, "TC_tau_T1_N2": ANC["N2"]["tau"], "TC_tau_T1_CH4": ANC["CH4"]["tau"],
    "TC_a_design_W_per_kgK": A_D, "TC_NTU_design": NTU_D,
    "R1_dH_A_J_per_mol": DH[0], "R1_dH_B_J_per_mol": DH[1], "R1_dH_C_J_per_mol": DH[2],
    "TC_Kp1_bar-2": kp[0], "TC_Kp2": kp[1], "TC_Kp3_bar-2": kp[2],
    "TC_rate_A_feed": r_feed[0], "TC_rate_B_feed": r_feed[1], "TC_rate_C_feed": r_feed[2],
    "TC_heat_release_feed_W_per_kg": float(r_feed @ (-DH)), "TC_Q2_over_Kp2_feed": kin.approach(f_feed, T_FEED)[1],
}
for j, s in enumerate(SPECIES):
    CHECK[f"TC_yeq_{s}"] = R1V["y_tc"][j]
CHECK["TC_xeq_A"], CHECK["TC_xeq_B"] = R1V["x_tc"]
for T in (480.0, 500.0, 520.0, 540.0, 560.0):
    CHECK[f"R1_yeq_CH3OH_T{T:.0f}"] = y_eq(T)
CHECK["BRK_R1_yeq_CH3OH_TC_std_atm"] = y_eq(T_FEED, replace(kin, std="atm"))
for k, v in T_EQ.items():
    CHECK[f"R1_Teq_{k}"], CHECK[f"R1_Teq_{k}_lo_edge"], CHECK[f"R1_Teq_{k}_hi_edge"] = v["T"], v["lo"], v["hi"]
for k in ("RFR2_T2", "RFR1_T2", "MBAR_T2"):
    CHECK[f"R1_ratio_STAR_over_{k}"] = float(PRS["STAR_p734"]) / float(PRS[k])
CHECK["V2_T_ad_eq_from_T1_feed"], CHECK["V2_y_CH3OH_ad_eq"] = T_AD, Y_AD
print(f"check rows so far (here {time.time() - T_START:.0f} s)")


# %%
# Parts: each returns {claim name: value} and takes its defect as an argument; the baseline and every break row call the same parts.
def part_r1(ln10=np.log(10.0), kin_=kin, inert=True):
    dH_ = D.heats(kin_.eq, C24.R_GAS, ln10)
    out = {"r1_dH_A": dH_[0], "r1_dH_B": dH_[1], "r1_dH_C": dH_[2], "r1_yeq_TC": y_eq(T_FEED, kin_, inert=inert)}
    for k, s in (("MBAR", "MBAR_T2"), ("plant", "plant_p730"), ("STAR", "STAR_p734")):
        out[f"r1_Teq_{k}"] = T_eq(float(PRS[s]) / 100.0, kin_, inert)
    out["r1_Teq_MBAR_lo"] = T_eq(Y_MBAR + THRESH, kin_, inert)
    out["r1_Teq_MBAR_hi"] = T_eq(Y_MBAR - THRESH, kin_, inert)
    out["r1_T_ad_eq"], out["r1_y_ad_eq"] = T_ad_eq(dH=dH_, kin_=kin_)
    return out


def part_r2(cfg=BASE, tau=None):
    lv = [best(n, iso=True, cfg=cfg, tau=tau) for n in NS_RICH]
    T, y = rich(lv, "T"), rich(lv, "y")
    return {"r2_T_iso_star": T, "r2_y_iso_star": y, "r2_approach_iso": (y - Y_FEED[3]) / (y_eq(T, cfg["kin"], cfg["p"]) - Y_FEED[3]),
            "r2_T_iso_inside_graaf": bool(T < T_GRAAF[1]), "_margin": T_GRAAF[1] - T}


def part_taumin(y_t=Y_MBAR, cfg=BASE, levels=None):
    tm = {}
    for k, yy in (("MBAR", y_t), ("lo_edge", y_t - THRESH), ("hi_edge", y_t + THRESH)):
        lv = levels[k] if levels else [tau_min(n, yy, cfg) for n in NS_RICH]
        tm[k] = {q: D.richardson(lv[0][q], lv[1][q]) for q in ("tau", "T")}
    return {"r2_tau_min": tm["MBAR"]["tau"], "r2_T_opt_tau_min": tm["MBAR"]["T"], "r2_tau_min_ratio": tm["MBAR"]["tau"] / TAU_T1,
            "r2_tau_min_lo": tm["lo_edge"]["tau"], "r2_tau_min_hi": tm["hi_edge"]["tau"]}


def part_r3(cfg=BASE, a=A_D):
    lv = [best(n, a=a, cfg=cfg, profile=True) for n in NS_RICH]
    for l_ in lv:
        l_["rise"] = l_["T_max"] - l_["T"]
    r = {k: rich(lv, k) for k in ("T", "y", "T_max", "rise", "tau_max", "T_out")}
    return {"r3_Tc_star": r["T"], "r3_y_star": r["y"], "r3_T_max": r["T_max"], "r3_rise": r["rise"], "r3_tau_max": r["tau_max"],
            "r3_T_max_C": r["T_max"] - 273.15, "r3_T_out": r["T_out"], "r3_approach": (r["y"] - Y_FEED[3]) / (y_eq(r["T_out"], cfg["kin"], cfg["p"]) - Y_FEED[3]),
            "r3_hot_zone_above_graaf": bool(r["T_max"] > T_GRAAF[1]), "_margin": abs(r["T_max"] - T_GRAAF[1])}


def part_u3(factor=3.0, cfg=BASE):
    """The best tube with ``factor`` times the chosen wall coefficient."""
    lv = [best(n, a=factor * A_D, cfg=cfg, profile=True) for n in NS_RICH]
    y, y_iso = rich(lv, "y"), rich([best(n, iso=True, cfg=cfg) for n in NS_RICH], "y")
    return {"r3_U600_rise": rich(lv, "T_max") - rich(lv, "T"), "r3_U600_Delta": y - y_iso, "r3_U600_more_pct": more_pct(y, y_iso)}


def part_offset(d=10.0, cfg=BASE, ns=NS_RICH, tag="r3"):
    """The chosen tube with its coolant ``d`` K below and above the best one, and the isothermal tube ``d`` K below its
    best temperature: outlet methanol minus that of the best isothermal tube. Keys ``<tag>_Delta_10K_low`` and ``_high``."""
    lv = []
    for n in ns:
        i, c = best(n, iso=True, cfg=cfg), best(n, cfg=cfg)
        ti, tc = make_tube(n, iso=True, cfg=cfg), make_tube(n, cfg=cfg)
        ti.solve_at(WINDOW[0]), tc.solve_at(WINDOW[0])
        lv.append({"lo": tc.solve_at(c["T"] - d).y_out() - i["y"], "hi": tc.solve_at(c["T"] + d).y_out() - i["y"],
                   "iso": ti.solve_at(i["T"] - d).y_out() - i["y"]})
    out = {f"{tag}_Delta_10K_low": rich(lv, "lo"), f"{tag}_Delta_10K_high": rich(lv, "hi")}
    if tag == "r3":
        out["r3_iso_10K_low"] = rich(lv, "iso")
    return out


def part_hot(cfg, ns=NS_LAW, tag="r5_vbf"):
    """The hot spot (deg C) of the chosen tube at its best coolant temperature, for the rate law of ``cfg``."""
    lv = [best(n, cfg=cfg, profile=True) for n in ns]
    return {f"{tag}_T_max_C": rich(lv, "T_max") - 273.15, "_Tc": rich(lv, "T")}


def part_weak(factor=1.0 / 3.0, ns=NS_LAW, **edit):
    """The rate law of page C2.5 with ``factor`` times the chosen cooling, each tube at its best temperature: outlet
    methanol minus that of the best isothermal tube."""
    cfg = cfg_vbf(**edit)
    lv = [{"d": best(n, a=factor * A_D, cfg=cfg)["y"] - best(n, iso=True, cfg=cfg)["y"]} for n in ns]
    return {"r5_vbf_Delta_third": rich(lv, "d")}


def part_cross(ns=NS_LAW):
    """Each rate law's tube at the best coolant temperature of the other: outlet methanol minus that of its own best isothermal tube."""
    cv, out = cfg_vbf(), {}
    for key, cfg, other in (("graaf_at_vbf", BASE, cv), ("vbf_at_graaf", cv, BASE)):
        lv = []
        for n in ns:
            t = make_tube(n, cfg=cfg)
            t.solve_at(WINDOW[0])
            lv.append({"d": t.solve_at(best(n, cfg=other)["T"]).y_out() - best(n, iso=True, cfg=cfg)["y"]})
        out[key] = rich(lv, "d")
    return out


def part_law(tag, cfg=None, levels=None, ns=NS_LAW):
    """Another rate law: Delta of the chosen tube, the extra methanol formed and the BEATS window."""
    lv = levels or [r4_level(n, cfg, mode="window") for n in ns]
    d, y_iso = rich(lv, "Delta_design"), rich(lv, "y_iso")
    return {f"r5_{tag}_Delta": d, f"r5_{tag}_more_pct": more_pct(y_iso + d, y_iso), f"r5_{tag}_NTU_lo": rich(lv, "lo"), f"r5_{tag}_NTU_hi": rich(lv, "hi")}


def verdict(d):
    return "BEATS" if d >= THRESH else ("LOSES" if d <= -THRESH else "EVEN")


def part_r4_design(cfg=BASE, ntu_d=None, levels=None):
    lv = levels or [r4_level(n, cfg, mode="design", ntu_d=ntu_d) for n in NS_RICH]
    d = rich(lv, "Delta_design")
    y_iso = rich(lv, "y_iso")
    return {"r4_Delta_design": d, "r4_more_pct": more_pct(y_iso + d, y_iso), "r4_margin_design": d - THRESH, "r4_verdict_design": verdict(d),
            "_margin": min(abs(d - THRESH), abs(d + THRESH))}


def part_r4_roots(cfg=BASE, levels=None, n=500):
    """The window edges, break-even and peak: Richardson of the R4 ladder (baseline), or one level of ``n`` cells (break rows)."""
    if levels is None:
        r = r4_level(n, cfg)
        r["scan0"] = r["scan"][0]
    else:
        r = {k: rich(levels, k) for k in ("lo", "hi", "even", "peak", "Delta_peak", "Tc_peak")}
        r["scan0"] = D.richardson(levels[0]["scan"][0], levels[1]["scan"][0])
    return {"r4_NTU_lo": r["lo"], "r4_NTU_hi": r["hi"], "r4_NTU_even": r["even"], "r4_NTU_peak": r["peak"],
            "r4_Delta_peak": r["Delta_peak"], "r4_Tc_peak": r["Tc_peak"], "r4_Delta_ntu_min": r["scan0"]}


def part_corners(dH=None, levels=None):
    deltas, tcs = {}, {}
    for k, c in CORNERS.items():
        c2 = c if dH is None else dict(c, dH=dH)
        lv = levels[k] if levels else [r4_level(n, c2, mode="design") for n in NS_RICH]
        deltas[k], tcs[k] = rich(lv, "Delta_design"), rich(lv, "Tc_design")
    dv = np.array(list(deltas.values()))
    return {"r4_corners_beats": int(np.sum(dv >= THRESH)), "r4_corner_min_margin": float(np.min(dv - THRESH)),
            "_deltas": deltas, "_tcs": tcs, "_margin": float(np.min(np.abs(dv - THRESH)) / THRESH)}


def part_press(p0=P_BAR, levels=None):
    hu = 10.0 * half_unit(T1S["feed_pressure"])                                 # bar
    if levels is None:
        levels = {k: [r4_level(n, cfg_of(p=p), mode="design") for n in NS_RICH] for k, p in (("lo", p0 - hu), ("mid", p0), ("hi", p0 + hu))}
    d = {k: rich(v, "Delta_design") for k, v in levels.items()}
    return {"r4_dDelta_p_halfunit": max(abs(d["lo"] - d["mid"]), abs(d["hi"] - d["mid"]))}


def part_v1(inert=True):
    return {"v1_gap": abs(long_iso() - y_eq(T_FEED, inert=inert))}


def part_v2(dH_tube=DH):
    tb = long_adiabatic(dH=dH_tube)
    E = tb.invariants(dH_energy=DH)["energy"]
    return {"v2_gap_K": abs(tb.outlet()[5] - T_AD), "v3_energy": float(np.ptp(E) / np.abs(E).max())}


def part_v3(nu=NU, n=500):
    tb = make_tube(n, cfg=cfg_of(nu=nu))
    tb.solve_at(WINDOW[0])
    inv = tb.solve_at(T_FEED).invariants()
    return {f"v3_{k}": float(np.ptp(inv[k]) / np.abs(inv[k]).max()) for k in ("C", "H", "O")}


V5_Q = {"tc_y": "TC y_out", "tc_T_out": "TC T_out", "tc_T_max": "TC T_max", "tc_tau_max": "TC tau at T_max",
        "y": "design y*", "T_out": "design T_out", "T_max": "design T_max", "tau_max": "design tau at T_max", "Tc": "design T_c*", "Delta": "Delta"}


def v5_orders(levels, ns=NS_V5):
    return {k: observed_orders(lambda n: levels[ns.index(n)][k], ns)["orders"] for k in V5_Q}


def part_v5(scheme="trapezoid", levels=None):
    lv = levels or [ladder_level(n, scheme) for n in NS_V5]
    o = np.concatenate([np.atleast_1d(v) for v in v5_orders(lv).values()])
    return {"v5_orders_inside": int(np.sum(np.abs(o - 2.0) <= 0.05)), "_orders": o, "_margin": float(np.min(np.abs(np.abs(o - 2.0) - 0.05)))}


def companion(n_tol=max(NS_V5)):
    tb = make_tube(n_tol)
    tb.solve_at(WINDOW[0], tol=1e-10)
    y10 = tb.solve_at(T_FEED, tol=1e-10).y_out()
    return y10


def part_companion(n_tol=max(NS_V5), y10=None):
    y10 = companion(n_tol) if y10 is None else y10
    return {"v5_companion": abs(y10 - V5[-1]["tc_y"]) / abs(V5[-1]["tc_y"] - V5[-2]["tc_y"])}


def part_v6(jac="complex", n=1000, h=0.01):
    tb = make_tube(n)
    tb.solve_at(WINDOW[0])
    d = tb.solve_at(T_FEED).sensitivity("T_c", jac=jac)[0]
    yp, ym = tb.solve_at(T_FEED + h).y_out(), tb.solve_at(T_FEED - h).y_out()
    return {"v6_dy_gap": abs(d / ((yp - ym) / (2 * h)) - 1.0)}


def part_v7(tau_iso=None, levels=None):
    lv = levels or [r4_level(n, mode="v7", tau_iso=tau_iso) for n in NS_RICH]
    v = [D.richardson(a_, b_) for a_, b_ in zip(lv[0]["v7"], lv[1]["v7"])]
    return {"v7_NTU_Delta_500": v[0], "v7_NTU_Delta_1000": v[1], "v7_NTU_Delta_2000": v[2]}


def part_v8_opt(jac="complex", n=1000):
    gaps = []
    for iso in (True, False):
        o = best(n, iso=iso, jac=jac)
        tb = make_tube(n, iso=iso)
        tb.solve_at(WINDOW[0])
        T2, _ = cf.bounded_max(lambda T: tb.solve_at(T).y_out(), o["T"] - 5.0, o["T"] + 5.0, xatol=1e-8)
        gaps.append(abs(o["T"] - T2))
    return {"v8_opt_gap_K": max(gaps)}


def part_v8_peak(n2=500, n=500, r=None):
    """Envelope root of the peak (on n cells) against a bounded maximisation of Delta on n2 cells."""
    r = r or r4_level(n)
    iso_y = r["y_iso"] if n2 == n else best(n2, iso=True)["y"]
    N2, _ = cf.bounded_max(lambda N: best(n2, a=N * C_FEED / TAU_T1)["y"] - iso_y, *r["peak_bracket"], xatol=1e-6)
    return {"v8_peak_gap": abs(N2 / r["peak"] - 1.0)}


def part_v8_taumin(p_route2=P_BAR, tm=None):
    tm = tm or part_taumin(levels=TM_LEVELS)
    t2, T2 = cf.tau_min_route2(kin, NU, Y_FEED, Y_I, p_route2, Y_MBAR, tm["r2_T_opt_tau_min"] - 4.0, tm["r2_T_opt_tau_min"] + 4.0)
    return {"v8_taumin_gap": abs(t2 / tm["r2_tau_min"] - 1.0), "_T2": T2, "_t2": t2}


def part_r4_orders(levels=None, ns=NS_R4):
    lv = levels or R4L
    o = np.array([observed_orders(lambda n: lv[ns.index(n)][k], ns)["orders"][0] for k in ("lo", "hi", "even", "peak", "Delta_peak")])
    return {"r4_root_orders_inside": int(np.sum(np.abs(o - 2.0) <= 0.05)), "_orders": o, "_margin": float(np.min(np.abs(np.abs(o - 2.0) - 0.05)))}


TM_LEVELS = {k: [RES[("taumin_" + k, n)] for n in NS_RICH] for k in TARGETS}

# %%
# Second batch: the baseline parts that need solves, and the break-row values the check table holds.
t0 = time.time()
DH0B = np.array([DH[0], 0.0, DH[0]])               # shift heat dropped (dH_B = 0, dH_C = dH_A)
ATM = cfg_of(kin=replace(kin, std="atm"))
jobs2 = {
    "r2": part_r2, "r3": part_r3, "u3": part_u3, "off": part_offset, "v1": part_v1, "v2": part_v2, "v3": part_v3, "v6": part_v6, "v8opt": part_v8_opt,
    "v8peak": lambda: part_v8_peak(r=R4L[1]), "v8tau": part_v8_taumin, "comp": lambda: companion(),
    "longiso": long_iso, "longad": lambda: float(long_adiabatic().outlet()[5]),
    "brk_atm_iso": lambda: part_r2(ATM), "brk_atm_d": lambda: part_r4_design(ATM),
    "brk_dh0b": lambda: part_r4_design(cfg_of(dH=DH0B)), "brk_dh0b_r3": lambda: part_r3(cfg_of(dH=DH0B)),
    "brk_p98": lambda: part_r2(cfg_of(p=P_BAR / 10.0)), "brk_a64": lambda: part_r3(a=64.0),
    "brk_dh0": lambda: part_r4_design(cfg_of(dH=np.zeros(3))),
    "vbf_hot": lambda: part_hot(cfg_vbf()), "vbf_off": lambda: part_offset(cfg=cfg_vbf(), ns=NS_LAW, tag="r5_vbf"), "cross": part_cross,
    "vbf_weak": part_weak,
}
with np.errstate(all="ignore"):
    B2 = dict(zip(jobs2, D.pmap(list(jobs2.values()))))
T_BATCH2 = time.time() - t0
print(f"{len(jobs2)} jobs in (here {T_BATCH2:.0f} s)")

# %%
LAD = {k: rich([V5[-1], RES[("V5", N_CHECK)]], k) for k in V5[0] if k not in ("faces", "x_f")}
CHECK.update({
    "V2_long_adiabatic_tube_T_out_tau4000": B2["longad"], "V1_iso_long_tube_yCH3OH_tau2000_T513.2": B2["longiso"],
    "TC_iso_tube_yCH3OH_out": LAD["tc_iso_y"], "TC_iso_tube_dy_dT_out": LAD["tc_iso_dy"],
    "TC_cooled_tube_yCH3OH_out": LAD["tc_y"], "TC_cooled_tube_dy_dTc_out": LAD["tc_dy"], "TC_cooled_tube_T_out": LAD["tc_T_out"],
    "TC_cooled_tube_T_max": LAD["tc_T_max"], "TC_cooled_tube_tau_at_T_max": LAD["tc_tau_max"],
    "R2_T_iso_star": LAD["T_iso"], "R2_y_iso_star": LAD["y_iso"], "R2_yeq_at_T_iso_star": y_eq(LAD["T_iso"]),
    "R2_approach_iso_star": approach(LAD["y_iso"], LAD["T_iso"]),
    "R2_tau_min_MBAR_T2": TAUMIN["MBAR"]["tau"], "R2_T_opt_tau_min_MBAR_T2": TAUMIN["MBAR"]["T"],
    "R2_tau_min_over_tau_T1_MBAR_T2": TAUMIN["MBAR"]["tau"] / TAU_T1,
    "R2_tau_min_MBAR_T2_lo_edge": TAUMIN["lo_edge"]["tau"], "R2_tau_min_MBAR_T2_hi_edge": TAUMIN["hi_edge"]["tau"],
    "R3_Tc_star_design": LAD["Tc"], "R3_y_star_design": LAD["y"], "R3_T_max_design": LAD["T_max"],
    "R3_hot_spot_rise_design": LAD["T_max"] - LAD["Tc"], "R3_tau_at_T_max_design": LAD["tau_max"], "R3_T_out_design": LAD["T_out"],
    "R3_yeq_at_T_out_design": y_eq(LAD["T_out"]), "R3_approach_design": approach(LAD["y"], LAD["T_out"]),
    "R4_Delta_design": LAD["Delta"], "R4_margin_design_over_threshold": LAD["Delta"] - THRESH,
    "R4_NTU_beats_lo": RR4["lo"], "R4_NTU_beats_hi": RR4["hi"], "R4_NTU_break_even": RR4["even"], "R4_NTU_peak": RR4["peak"],
    "R4_Delta_peak": RR4["Delta_peak"], "R4_Tc_star_at_peak": RR4["Tc_peak"],
    "R4_Delta_design_p97.5": rich_pair("p97.5", "Delta_design"), "R4_Delta_design_p98.5": rich_pair("p98.5", "Delta_design"),
    "BRK_R2_T_iso_star_std_atm": B2["brk_atm_iso"]["r2_T_iso_star"], "BRK_R4_Delta_design_std_atm": B2["brk_atm_d"]["r4_Delta_design"],
    "BRK_R4_Delta_design_shift_heat_dropped": B2["brk_dh0b"]["r4_Delta_design"], "BRK_R3_T_max_shift_heat_dropped": B2["brk_dh0b_r3"]["r3_T_max"],
    "BRK_R2_y_iso_star_p_9.8bar": B2["brk_p98"]["r2_y_iso_star"], "BRK_R3_T_max_a64": B2["brk_a64"]["r3_T_max"],
    "BRK_R3_Tc_star_a64": B2["brk_a64"]["r3_Tc_star"], "BRK_V2_T_ad_eq_shift_heat_dropped": T_ad_eq(dH=DH0B)[0],
    "BRK_V1_yeq_CH3OH_TC_inert_dropped": y_eq(T_FEED, inert=False),
})
for s_ in SPECIES:
    CHECK[f"TC_iso_tube_n_{s_}_out"], CHECK[f"TC_cooled_tube_n_{s_}_out"] = LAD[f"tc_iso_n_{s_}"], LAD[f"tc_n_{s_}"]
for k_, v_ in enumerate(SCAN):
    CHECK[f"R4_Delta_scan_{k_:02d}"] = v_
for N_, v_ in zip((500, 1000, 2000), V7):
    CHECK[f"V7_NTU_times_Delta_{N_}"] = v_
for k_ in CORNERS:
    CHECK[f"R4_corner_{k_}_Delta"], CHECK[f"R4_corner_{k_}_Tc_star"] = rich_pair(k_, "Delta_design"), rich_pair(k_, "Tc_design")
CHECK_DEV = assert_check_values(CHECK, page=PAGE)
print(f"check values: worst relative deviation (here {max(abs(v) for v in CHECK_DEV.values()):.1e}); run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## Results
#
# ### R1. What the printed feed allows: the heats, the equilibrium, the printed exits and one adiabatic bed

# %%
R1 = part_r1()
TG = np.linspace(460.0, 600.0, 57)
YG = np.array([y_eq(T) for T in TG])
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(TG, 100 * YG, "k-", label="equilibrium of the Table 1 feed at 98 bar (E10)")
for k_, s_ in PRS.items():
    ax.plot(T_EQ[k_]["T"], float(s_), "o", label=f"{k_.split('_')[0]} {s_} mol% (printed) at its $T_{{eq}}$")
ax.plot(R1["r1_T_ad_eq"], 100 * R1["r1_y_ad_eq"], "s", color="C3", label="adiabatic equilibrium from 513.2 K (E11)")
ax.axvspan(*T_GRAAF, color="0.85", alpha=0.6, label="Graaf's fitted temperature range")
ax.set_xlabel("T (K)")
ax.set_ylabel("methanol (mol%)")
ax.legend(fontsize=7.5)
ax.set_title("Equilibrium methanol of the Table 1 feed and the printed exit fractions")
plt.tight_layout()
plt.show()
say("The van 't Hoff slopes of the equilibrium correlation give $\\Delta H_A$ = <<a:.1f>>, $\\Delta H_B$ = <<b:.1f>> and $\\Delta H_C$ = <<c:.1f>> J/mol "
    "(E4; neither paper prints a heat of reaction). At 513.2 K and 98 bar the Table 1 feed has an equilibrium methanol fraction of <<y:.6f>> (E10, inert included). "
    "Equilibrium leaves exactly the MBAR's computed <<m>> mol% at <<tm:.3f>> K (half-unit interval <<tlo:.3f>> to <<thi:.3f>> K), the plant's <<p>> mol% at <<tp:.3f>> K "
    "and the STAR's <<s>> mol% at <<ts:.3f>> K. These are the temperatures at which full equilibrium of the Table 1 feed gives each printed fraction; "
    "reading them as bounds on the reactors' exit temperatures would need the exits at or below equilibrium, so the page draws no "
    "such inference. One adiabatic bed fed at 513.2 K ends, in the long-tube limit, at its adiabatic equilibrium, <<ta:.3f>> K and <<ya:.3f>> mol% (with the chosen C), "
    "below the MBAR's printed <<m>> mol%.",
    a=R1["r1_dH_A"], b=R1["r1_dH_B"], c=R1["r1_dH_C"], y=R1["r1_yeq_TC"], m=PRS["MBAR_T2"], tm=R1["r1_Teq_MBAR"], tlo=R1["r1_Teq_MBAR_lo"],
    thi=R1["r1_Teq_MBAR_hi"], p=PRS["plant_p730"], tp=R1["r1_Teq_plant"], s=PRS["STAR_p734"], ts=R1["r1_Teq_STAR"], ta=R1["r1_T_ad_eq"], ya=100 * R1["r1_y_ad_eq"])

# %% [markdown]
# ### R2. The best isothermal tube at the chosen catalyst load

# %%
R2 = B2["r2"]
TM = part_taumin(levels=TM_LEVELS)
TI = np.arange(460.0, 580.0 + 1e-9, 2.5)
curves = {}
for lab, tau_ in (("tau_T1", TAU_T1), ("tau_min", TM["r2_tau_min"])):
    tb_ = make_tube(500, iso=True, tau=tau_)
    curves[lab] = np.array([tb_.solve_at(T).y_out() for T in TI])
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.plot(TI, 100 * curves["tau_T1"], "C0-", label=f"isothermal tube, chosen catalyst load ({TAU_T1:.2f} kg s/mol)")
ax.plot(TI, 100 * curves["tau_min"], "C1-", label=f"isothermal tube, minimum catalyst for {PRS['MBAR_T2']} mol% ({TM['r2_tau_min']:.3f} kg s/mol)")
ax.plot(TG, 100 * YG, "k--", label="equilibrium (E10)")
ax.plot(R2["r2_T_iso_star"], 100 * R2["r2_y_iso_star"], "C0o")
ax.plot(TM["r2_T_opt_tau_min"], 100 * Y_MBAR, "C1o")
ax.axvspan(*T_GRAAF, color="0.85", alpha=0.6, label="Graaf's fitted temperature range")
ax.set_xlim(460, 600)
ax.set_xlabel("tube temperature T (K)")
ax.set_ylabel("outlet methanol (mol%)")
ax.legend(fontsize=7.5)
ax.set_title("Isothermal tubes (500 cells) and the equilibrium")
plt.tight_layout()
plt.show()
say("At the chosen catalyst load of the Table 1 vessel, <<tau:.4f>> kg s/mol (Ar inert, CHOSEN $\\rho_b$), the best isothermal tube runs at $T^*_{iso}$ = <<T:.3f>> K "
    "(the one root of the derivative on 460 to 580 K; <<ins>> Graaf's fitted range, <<g0:.2f>> to <<g1:.2f>> K) and gives <<y:.6f>>, an approach "
    "<<ap:.4f>> to the equilibrium at that temperature (methanol formed over methanol formable). The smallest isothermal catalyst that reaches the MBAR's computed "
    "<<m>> mol% is <<tm:.4f>> kg s/mol, <<r:.4f>> of that load, at <<to:.3f>> K, <<ins2>> Graaf's range<<ex>>; the printed digit of "
    "<<m>> moves it between <<tlo:.4f>> and <<thi:.4f>> kg s/mol. This ratio is not VB's MBAR catalyst: their design is not printed, and the bulk density and "
    "the inert are this page's choices.",
    tau=TAU_T1, T=R2["r2_T_iso_star"], ins="inside" if R2["r2_T_iso_inside_graaf"] else "outside",
    ins2="above" if TM["r2_T_opt_tau_min"] > T_GRAAF[1] else "inside", ex=" (extrapolated kinetics)" if TM["r2_T_opt_tau_min"] > T_GRAAF[1] else "", g0=T_GRAAF[0], g1=T_GRAAF[1], y=R2["r2_y_iso_star"],
    ap=R2["r2_approach_iso"], m=PRS["MBAR_T2"], tm=TM["r2_tau_min"], r=TM["r2_tau_min_ratio"], to=TM["r2_T_opt_tau_min"], tlo=TM["r2_tau_min_lo"], thi=TM["r2_tau_min_hi"])

# %% [markdown]
# ### R3. The chosen cooled tube at its best coolant temperature

# %%
R3, U3, OFF = B2["r3"], B2["u3"], B2["off"]
tbi = make_tube(1000, iso=True)
tbi.solve_at(R2["r2_T_iso_star"])
FI, FC, XF = tbi.faces, V5[-1]["faces"], V5[-1]["x_f"]
yfc = FC[:, 3] / (FC[:, :5].sum(axis=1) + Y_I)
yfi = FI[:, 3] / (FI[:, :5].sum(axis=1) + Y_I)
sub = slice(None, None, 40)
yeq_loc = np.array([y_eq(T) for T in FC[sub, 5]])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(XF, FC[:, 5], "C3-", label=f"cooled, $T_c^*$ = {R3['r3_Tc_star']:.2f} K")
ax1.plot(tbi.x_f, FI[:, 5], "C0-", label=f"isothermal, $T^*_{{iso}}$ = {R2['r2_T_iso_star']:.2f} K")
ax1.axhspan(*T_GRAAF, color="0.85", alpha=0.6, label="Graaf's fitted range")
ax1.set_xlabel(r"$\tau$ (kg$_{cat}$ s/mol$_{feed}$)")
ax1.set_ylabel("T (K)")
ax1.legend(fontsize=8)
ax2.plot(XF, 100 * yfc, "C3-", label="cooled")
ax2.plot(tbi.x_f, 100 * yfi, "C0-", label="isothermal")
ax2.plot(XF[sub], 100 * yeq_loc, "C3--", label="equilibrium at the cooled tube's local T")
ax2.set_xlabel(r"$\tau$ (kg$_{cat}$ s/mol$_{feed}$)")
ax2.set_ylabel("methanol (mol%)")
ax2.legend(fontsize=8)
fig.suptitle("The chosen cooled tube (4000 cells) against the best isothermal tube (1000 cells), equal catalyst")
plt.tight_layout()
plt.show()
say("The chosen tube (0.040 m, U = 200 W/(m$^2$ K), NTU <<ntu:.3f>>) fed at its coolant temperature does best at $T_c^*$ = <<tc:.3f>> K (<<ins>> Graaf's range) "
    "with <<y:.6f>> methanol at the exit. Its temperature rises to a hot spot of <<tm:.3f>> K at $\\tau$ = <<tt:.3f>> kg s/mol, <<rise:.2f>> K above the coolant "
    "and <<over:.1f>> K above the top of Graaf's fitted range, so the hot zone runs on extrapolated kinetics "
    "(and on intrinsic rates, where Graaf et al. observed intra-particle diffusion limitation, p. 3189), and falls back to <<to:.3f>> K at the exit, where the "
    "methanol reaches an approach of <<ap:.4f>> to the equilibrium at the exit temperature. With this rate law the hot spot, <<tmc:.0f>> °C, lies inside the operating window of 220 to 280 °C that "
    "Nestler et al. (2020, p. 3) give for methanol synthesis, with fast catalyst deactivation above 300 °C.\n\n"
    "With Graaf's rate law and the feed at the coolant temperature, the chosen wall coefficient lies close to the best one (R4). With U = 600 W/(m$^2$ K) the "
    "hot spot is <<ur:.1f>> K above the coolant and the gain is <<ud:.4f>> in methanol fraction, <<um:.1f>> % more methanol formed.\n\n"
    "The gain holds near the best coolant temperature only. With Graaf's rate law and the coolant 10 K lower the chosen tube gives <<ol:.4f>> less than the best isothermal "
    "tube; 10 K higher it still gives <<oh:.4f>> more. With the rate law of page C2.5 (R4 below) the chosen tube falls behind on both sides, by <<vl:.4f>> and <<vh:.4f>>. An isothermal tube run 10 K below its own best temperature loses <<oi:.4f>>.",
    tmc=R3["r3_T_max_C"], ur=U3["r3_U600_rise"], ud=U3["r3_U600_Delta"], um=U3["r3_U600_more_pct"],
    ol=-OFF["r3_Delta_10K_low"], oh=OFF["r3_Delta_10K_high"], oi=-OFF["r3_iso_10K_low"],
    vl=-B2["vbf_off"]["r5_vbf_Delta_10K_low"], vh=-B2["vbf_off"]["r5_vbf_Delta_10K_high"],
    ntu=NTU_D, tc=R3["r3_Tc_star"], ins="inside" if T_GRAAF[0] < R3["r3_Tc_star"] < T_GRAAF[1] else "outside", y=R3["r3_y_star"], tm=R3["r3_T_max"], tt=R3["r3_tau_max"], rise=R3["r3_rise"], over=R3["r3_T_max"] - T_GRAAF[1],
    to=R3["r3_T_out"], ap=R3["r3_approach"])

# %% [markdown]
# ### R4. The verdict: the cooled tube against the best isothermal tube, over the cooling number

# %%
R4D = part_r4_design(levels=[RES[("R4", n)] for n in NS_R4[-2:]])
R4R = part_r4_roots(levels=R4L[-2:])
COR = part_corners(levels={k: [RES[(k, n)] for n in NS_RICH] for k in CORNERS})
PRE = part_press(levels={"lo": [RES[("p97.5", n)] for n in NS_RICH], "mid": [RES[("R4", n)] for n in NS_R4[-2:]],
                         "hi": [RES[("p98.5", n)] for n in NS_RICH]})
GRID = np.geomspace(*NTU_WINDOW, 13)
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.semilogx(GRID, 1e3 * np.array(SCAN), "ko-", ms=4, label="13-point scan (Richardson)")
ax.axhspan(-1e3 * THRESH, 1e3 * THRESH, color="0.85", alpha=0.7, label=r"EVEN band $\pm 5\times10^{-4}$")
for x_ in (R4R["r4_NTU_lo"], R4R["r4_NTU_hi"]):
    ax.axvline(x_, color="C2", ls=":")
ax.plot(R4R["r4_NTU_peak"], 1e3 * R4R["r4_Delta_peak"], "C2^", label="peak (envelope root)")
ax.plot(NTU_D, 1e3 * R4D["r4_Delta_design"], "C3*", ms=12, label="the chosen tube")
for k_, c_ in CORNERS.items():
    ax.plot(A_D * c_["tau"] / c_["C"], 1e3 * COR["_deltas"][k_], "x", label=f"corner {k_}")
ax.set_xlabel(r"NTU = $a\,\tau/C$")
ax.set_ylabel(r"$\Delta = y^*_{cooled} - y^*_{iso}$ ($\times 10^{3}$)")
ax.legend(fontsize=7, ncol=2)
ax.set_title("Cooled minus best isothermal tube at equal catalyst")
plt.tight_layout()
plt.show()
say("At Vanden Bussche and Froment's Table 1 feed and 9.8 MPa on Graaf's kinetics, the exactly isothermal tube is not the best tube: at the chosen catalyst load of the Table 1 vessel "
    "per feed a wall-cooled tube fed at its coolant temperature beats the best isothermal tube by at least 5e-4 in methanol mole fraction for every cooling number "
    "between NTU <<lo:.4f>> and <<hi:.3f>> (roots), by up to <<dp:.6f>> at NTU <<pk:.3f>>, and the chosen tube <<v>> it by <<dd:.6f>> at its best coolant "
    "temperature (margin <<mg:.6f>> over the threshold). It forms <<mp:.1f>> % more methanol. On the scanned window, weaker cooling falls behind the isothermal tube, $\\Delta$ changing sign at NTU <<ev:.4f>> "
    "(down to NTU <<n0:g>>, $\\Delta$ = <<d0:.5f>>); stronger cooling approaches it, "
    "with NTU $\\Delta$ equal to <<v5:.4f>>, <<v10:.4f>> and <<v7:.4f>> at NTU 500, 1000 and 2000. At the design tube, "
    "<<nb:d>> of <<nc:d>> corners BEAT (inert N$_2$ or CH$_4$, activity 0.5, C 27 or 33, feed at 513.2 K, $k_{B2}$ with its pre-exponential at either end of the interval in eq 47), "
    "the smallest margin <<cm:.6f>>. The printed half-unit of 9.8 MPa moves $\\Delta$ by <<dpr:.1e>>, far inside the margin.",
    lo=R4R["r4_NTU_lo"], hi=R4R["r4_NTU_hi"], dp=R4R["r4_Delta_peak"], pk=R4R["r4_NTU_peak"], v=R4D["r4_verdict_design"], dd=R4D["r4_Delta_design"],
    mg=R4D["r4_margin_design"], mp=R4D["r4_more_pct"], ev=R4R["r4_NTU_even"], n0=NTU_WINDOW[0], d0=R4R["r4_Delta_ntu_min"], v5=V7[0], v10=V7[1], v7=V7[2], nb=COR["r4_corners_beats"], nc=len(CORNERS), cm=COR["r4_corner_min_margin"],
    dpr=PRE["r4_dDelta_p_halfunit"])
G90 = part_law("g90", levels=[RES[("g90", n)] for n in NS_LAW])
VBF = part_law("vbf", levels=[RES[("vbf", n)] for n in NS_LAW])
say("The gain depends on the rate law. With the constants that Graaf's group published in 1990 (Nestler et al., 2020, Table 6) the chosen tube gains "
    "<<gd:.5f>> (<<gm:.1f>> % more methanol formed), and it exceeds 5e-4 from NTU <<gl:.2f>> to <<gh:.1f>>. With the CO$_2$-route rate law of Vanden Bussche "
    "and Froment (J. Catal. 161, 1996; page C2.5) it gains <<vd:.5f>> (<<vm:.1f>> %), and it exceeds 5e-4 only between NTU <<vl:.2f>> and <<vh:.1f>>. "
    "With a third of the chosen cooling (NTU <<n3:.2f>>) that tube falls behind its best isothermal tube (<<v3:+.4f>>). "
    "With the rate law of page C2.5 the hot spot is <<vhot:.0f>> °C, above the 280 °C and the 51 bar at which its data end (J. Catal. 161, p. 1), so that gain is an "
    "extrapolation too. Equilibrium, heats, feed and catalyst are the same in all three; the best coolant temperature is not: it is <<tcg:.1f>> K with Graaf's constants "
    "of 1988 and <<tcv:.1f>> K with the rate law of page C2.5. At the best coolant temperature of the other rate law, the tube gives, against its own best isothermal tube, <<xg:+.4f>> with Graaf's constants (at <<tcv:.1f>> K) "
    "and <<xv:+.4f>> with the rate law of page C2.5 (at <<tcg:.1f>> K).",
    gd=G90["r5_g90_Delta"], gm=G90["r5_g90_more_pct"], gl=G90["r5_g90_NTU_lo"], gh=G90["r5_g90_NTU_hi"],
    vd=VBF["r5_vbf_Delta"], vm=VBF["r5_vbf_more_pct"], vl=VBF["r5_vbf_NTU_lo"], vh=VBF["r5_vbf_NTU_hi"],
    n3=NTU_D / 3.0, v3=B2["vbf_weak"]["r5_vbf_Delta_third"],
    vhot=B2["vbf_hot"]["r5_vbf_T_max_C"], tcg=R3["r3_Tc_star"], tcv=B2["vbf_hot"]["_Tc"], xg=B2["cross"]["graaf_at_vbf"], xv=B2["cross"]["vbf_at_graaf"])

# %% [markdown]
# ## Validation
#
# Each check could fail; its number is printed and registered.

# %%
VAL = {**B2["v1"], **B2["v2"], **B2["v3"], **B2["v6"], **B2["v8opt"], **B2["v8peak"]}
V8T = B2["v8tau"]
V5P = part_v5(levels=V5)
CMP = part_companion(y10=B2["comp"])
V7P = part_v7(levels=R4L[-2:])
R4O = part_r4_orders()
print(f"V1 long isothermal tube (tau 2000, 513.2 K, 1000 cells) against C2.4's equilibrium (E10): gap (here {VAL['v1_gap']:.1e})")
print(f"V2 long adiabatic tube (tau 4000, a = 0) against the root of E11: gap (here {VAL['v2_gap_K']:.1e} K); E11 route 2 (one 3-unknown root): "
      f"(here {abs(cf.adiabatic_equilibrium_root(Y_FEED, T_FEED, P_BAR, C_FEED, DH, C24.equilibrium_constants, (0.03, 0.01, 570.0))[2] - T_AD):.1e} K)")
print(f"E10 route 2 (nested brentq) against C2.4's newton at 513.2 K: extents (here {np.max(np.abs(cf.extents_nested(Y_FEED, T_FEED, P_BAR, *C24.equilibrium_constants(T_FEED)[:2]) - R1V['x_tc'])):.1e})")
print(f"V3 invariants on every face (relative spread): C (here {VAL['v3_C']:.1e}), H (here {VAL['v3_H']:.1e}), O (here {VAL['v3_O']:.1e}); "
      f"adiabatic energy (here {VAL['v3_energy']:.1e})")
OR5 = v5_orders(V5)
for k_, lab_ in V5_Q.items():
    vals_ = [l_[k_] for l_ in V5]
    print(f"V5 {lab_:<22} " + "  ".join(f"{v_:.10g}" for v_ in vals_) + "   orders " + ", ".join(f"{o_:.2f}" for o_ in np.atleast_1d(OR5[k_])))
V5_MISS = [lab_ for k_, lab_ in V5_Q.items() if np.any(np.abs(np.atleast_1d(OR5[k_]) - 2.0) > 0.05)]
print(f"V5 quantities with an order outside the window (recorded, not re-windowed): {', '.join(V5_MISS)}")
print(f"V5 orders inside [1.95, 2.05]: {V5P['v5_orders_inside']} of {V5P['_orders'].size}; round-off companion (newton tol 1e-10 against 1e-12 at 4000 cells) "
      f"over the finest difference (here {CMP['v5_companion']:.1e})")
print("R4 roots on 250, 500, 1000 cells (orders): " + "; ".join(f"{k_} " + ", ".join(f"{l_[k_]:.8g}" for l_ in R4L) + f" ({o_:.2f})"
                                                       for k_, o_ in zip(("lo", "hi", "even", "peak", "Delta_peak"), R4O["_orders"])))
print(f"R4 root orders inside [1.95, 2.05]: {R4O['r4_root_orders_inside']} of {R4O['_orders'].size}")
print(f"V6 dy/dT_c from the Jacobian against a central difference (+-0.01 K, 1000 cells): relative gap (here {VAL['v6_dy_gap']:.1e})")
print(f"V7 NTU Delta at NTU 500, 1000, 2000: " + ", ".join(f"{v_:.5f}" for v_ in V7))
print(f"V8 optimum: root of the exact derivative against bounded maximisation, same grid (1000 cells), largest gap (here {VAL['v8_opt_gap_K']:.1e} K); "
      f"peak: envelope root against bounded maximisation of Delta (500 cells), relative (here {VAL['v8_peak_gap']:.1e}); "
      f"tau_min: route 1 against the solve_ivp event route 2, relative (here {V8T['v8_taumin_gap']:.1e}), T (here {abs(V8T['_T2'] - TM['r2_T_opt_tau_min']):.1e} K)")

# %%
# Claims: every number the page states, with how it is checked. Temperatures to 1e-7 relative (about 0.05 mK), fractions to 1e-6,
# roots of the R4 scan to 1e-4 (the undefected 500-cell values used by the break rows pass at that tolerance, printed below).
CL = {}
CL.update(U3); CL.update(OFF); CL.update(B2["vbf_hot"]); CL.update(B2["vbf_off"]); CL.update(B2["vbf_weak"]); CL.update(G90); CL.update(VBF)
CL.update(R1); CL.update(R2); CL.update(TM); CL.update(R3); CL.update(R4D); CL.update(R4R); CL.update(COR); CL.update(PRE)
CL.update(VAL); CL.update(V5P); CL.update(CMP); CL.update(V7P); CL.update(V8T); CL.update(R4O)
for k_ in ("r1_dH_A", "r1_dH_B", "r1_dH_C"):
    claims.value(k_, CL[k_], rtol=1e-6, unit="J/mol")
claims.bound("r1_dH_C_identity", abs(CL["r1_dH_C"] - CL["r1_dH_A"] - CL["r1_dH_B"]) / abs(CL["r1_dH_C"]), max=1e-14, basis="identity",
             structural=True, note="dH_C = dH_A + dH_B: Kp1 = Kp3/Kp2 makes the slopes add")
claims.value("r1_yeq_TC", CL["r1_yeq_TC"], rtol=1e-5)
for k_ in ("r1_Teq_MBAR", "r1_Teq_MBAR_lo", "r1_Teq_MBAR_hi", "r1_Teq_plant", "r1_Teq_STAR", "r1_T_ad_eq"):
    claims.value(k_, CL[k_], rtol=1e-7, unit="K")
claims.value("r1_y_ad_eq", CL["r1_y_ad_eq"], rtol=1e-5)
claims.value("r2_T_iso_star", CL["r2_T_iso_star"], rtol=1e-7, unit="K")
claims.value("r2_y_iso_star", CL["r2_y_iso_star"], rtol=1e-6)
claims.value("r2_approach_iso", CL["r2_approach_iso"], rtol=1e-6)
claims.exact("r2_T_iso_inside_graaf", CL["r2_T_iso_inside_graaf"], margin=R2["_margin"], min_margin=1.0, note="margin in K to 518.15 K")
for k_ in ("r2_tau_min", "r2_tau_min_ratio", "r2_tau_min_lo", "r2_tau_min_hi"):
    claims.value(k_, CL[k_], rtol=1e-6)
claims.value("r2_T_opt_tau_min", CL["r2_T_opt_tau_min"], rtol=1e-7, unit="K")
for k_, r_ in (("r3_Tc_star", 1e-7), ("r3_y_star", 1e-6), ("r3_T_max", 1e-7), ("r3_T_max_C", 1e-6), ("r3_rise", 1e-6), ("r3_tau_max", 1e-5), ("r3_T_out", 1e-7), ("r3_approach", 1e-6)):
    claims.value(k_, CL[k_], rtol=r_)
claims.exact("r3_hot_zone_above_graaf", CL["r3_hot_zone_above_graaf"], margin=R3["_margin"], min_margin=1.0, note="margin in K to 518.15 K")
claims.value("r4_Delta_design", CL["r4_Delta_design"], rtol=1e-4)
claims.value("r4_margin_design", CL["r4_margin_design"], rtol=1e-4)
claims.value("r4_more_pct", CL["r4_more_pct"], rtol=1e-4, unit="%")
for k_ in ("r3_U600_rise", "r3_U600_Delta", "r3_U600_more_pct", "r3_Delta_10K_low", "r3_Delta_10K_high", "r3_iso_10K_low"):
    claims.value(k_, CL[k_], rtol=1e-4)
claims.value("r5_vbf_T_max_C", CL["r5_vbf_T_max_C"], rtol=1e-4, unit="degC")
for k_ in ("Delta_10K_low", "Delta_10K_high", "Delta_third"):
    claims.value("r5_vbf_" + k_, CL["r5_vbf_" + k_], rtol=1e-3)
for k_ in ("Delta", "more_pct", "NTU_lo", "NTU_hi"):
    claims.value("r5_g90_" + k_, CL["r5_g90_" + k_], rtol=1e-4)
    claims.value("r5_vbf_" + k_, CL["r5_vbf_" + k_], rtol=1e-4)
claims.exact("r4_verdict_design", CL["r4_verdict_design"], margin=R4D["_margin"], min_margin=1e-4, note="distance of Delta to the nearer of +-5e-4")
for k_ in ("r4_NTU_lo", "r4_NTU_hi", "r4_NTU_even", "r4_NTU_peak", "r4_Delta_peak", "r4_Tc_peak", "r4_Delta_ntu_min"):
    claims.value(k_, CL[k_], rtol=1e-4)
claims.exact("r4_corners_beats", CL["r4_corners_beats"], margin=COR["_margin"], min_margin=0.5, note="smallest |Delta - 5e-4| over the corners, relative to 5e-4")
claims.value("r4_corner_min_margin", CL["r4_corner_min_margin"], rtol=1e-3)
claims.value("r4_dDelta_p_halfunit", CL["r4_dDelta_p_halfunit"], rtol=0.05)
claims.bound("v1_gap", CL["v1_gap"], max=1e-12, basis="theory", note="the trapezoidal scheme's fixed point is the equilibrium; tau 2000 is far beyond the approach length")
claims.bound("v2_gap_K", CL["v2_gap_K"], max=1e-6, basis="theory", unit="K", note="tau 4000 is far beyond the approach length; root tolerance 1e-12 K")
for k_ in ("v3_C", "v3_H", "v3_O", "v3_energy"):
    claims.bound(k_, CL[k_], max=1e-12, basis="identity", note="a linear invariant of E7 that both schemes keep to round-off")
claims.exact("v5_orders_inside", CL["v5_orders_inside"], margin=V5P["_margin"], min_margin=1e-3,
             note=f"orders inside [1.95, 2.05] of {V5P['_orders'].size}; margin: the nearest order's distance to a window edge")
claims.exact("v5_orders_total", int(V5P["_orders"].size), structural=True,
             note="design count: quantities times ladder pairs, fixed by the plan; no defect changes it")
claims.bound("v5_companion", CL["v5_companion"], max=1e-2, basis="tolerance", note="newton tol 1e-10 against 1e-12, over the finest grid difference")
claims.exact("r4_root_orders_inside", CL["r4_root_orders_inside"], margin=R4O["_margin"], min_margin=1e-3,
             note=f"orders inside [1.95, 2.05] of {R4O['_orders'].size}; margin: the nearest order's distance to a window edge")
claims.bound("v6_dy_gap", CL["v6_dy_gap"], max=1e-6, basis="theory", note="central difference of +-0.01 K: truncation and round-off of two solves")
for k_ in ("v7_NTU_Delta_500", "v7_NTU_Delta_1000", "v7_NTU_Delta_2000"):
    claims.value(k_, CL[k_], rtol=1e-3)
claims.bound("v8_opt_gap_K", CL["v8_opt_gap_K"], max=1e-4, basis="tolerance", unit="K", note="bounded maximisation xatol 1e-8 K on a flat maximum")
claims.bound("v8_peak_gap", CL["v8_peak_gap"], max=1e-6, basis="tolerance", note="bounded maximisation xatol 1e-6 in NTU on a flat maximum")
claims.bound("v8_taumin_gap", CL["v8_taumin_gap"], max=1e-6, basis="tolerance", note="route 2 solve_ivp rtol 1e-12, bounded minimisation xatol 1e-7 K")
STRUCT = {"r1_dH_C_identity": "Kp1 = Kp3/Kp2 makes the van 't Hoff slopes add (E4)",
          "v5_orders_total": "quantities times ladder pairs, fixed by the plan"}
print(f"{len(claims.metrics)} claims registered (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ### Break table
#
# Each row injects one defect through a call argument and reruns the parts that use it; a claim is caught when its own check fails. Rows that need the
# NTU scan run it on 500 cells (the undefected 500-cell values pass the claims, printed below), those of the two other rate laws on 125 and 250 cells.

# %%
DH_INC = np.array([DH[0], DH[1], DH[0]])            # dH_C = dH_A: inconsistent with the equilibrium
NU_BAD = NU.copy()
NU_BAD[0, 0], NU_BAD[2, 2] = 0.0, -2.0              # CO dropped from reaction A, 2 H2 in reaction C
DEFECTS = [
    ("heats from the log10 slopes read as ln", [lambda: part_r1(ln10=1.0)]),
    ("Kp1 and Kp3 at the 1.013 bar standard state (E2)", [lambda: part_r1(kin_=replace(kin, std="atm")), lambda: B2["brk_atm_iso"], lambda: B2["brk_atm_d"]]),
    ("C2.4's returned y used, inert dropped (A6)", [lambda: part_r1(inert=False), lambda: part_v1(inert=False)]),
    ("shift heat dropped (dH_B = 0, dH_C = dH_A)", [lambda: {"r1_T_ad_eq": T_ad_eq(dH=DH0B)[0], "r1_y_ad_eq": T_ad_eq(dH=DH0B)[1]},
                                                   lambda: B2["brk_dh0b"], lambda: B2["brk_dh0b_r3"], lambda: part_r4_roots(cfg_of(dH=DH0B))]),
    ("pressure read as 9.8 bar", [lambda: B2["brk_p98"], lambda: part_press(p0=P_BAR / 10.0)]),
    ("minimum catalyst for the plant's 5.1 mol% instead of 5.0", [lambda: part_taumin(y_t=float(PRS["plant_p730"]) / 100.0)]),
    ("wall coefficient times 3.84 (a = 64 W/(kg K))", [lambda: B2["brk_a64"]]),
    ("wall coefficient 700 instead of 600 W/(m2 K)", [lambda: part_u3(factor=3.5)]),
    ("temperature offset 8 K instead of 10 K", [lambda: part_offset(d=8.0), lambda: part_offset(d=8.0, cfg=cfg_vbf(), ns=(125, 250), tag="r5_vbf")]),
    ("1990 constants with k_A3 of 1988", [lambda: part_law("g90", cfg_of(kin=replace(kin, par=dict(GRAAF1990, k_A3=C24.GRAAF1988["k_A3"]))), ns=(125, 250))]),
    ("C2.5 rate law without its water term over f_H2", [lambda: part_law("vbf", cfg_vbf(A_Kw=0.0), ns=(125, 250)),
                                                         lambda: part_hot(cfg_vbf(A_Kw=0.0), ns=(125, 250)), lambda: part_offset(cfg=cfg_vbf(A_Kw=0.0), ns=(125, 250), tag="r5_vbf"),
                                                         lambda: part_weak(ns=(125, 250), A_Kw=0.0)]),
    ("half of the chosen cooling instead of a third", [lambda: part_weak(factor=0.5, ns=(125, 250))]),
    ("no heat of reaction (dH = 0)", [lambda: B2["brk_dh0"]]),
    ("design tube at NTU 1.5", [lambda: part_r4_design(ntu_d=NTU_WINDOW[0])]),
    ("no heat of reaction in every corner", [lambda: part_corners(dH=np.zeros(3))]),
    ("C = 33 J/(K mol) in the NTU scan", [lambda: part_r4_roots(cfg_of(C=33.0))]),
    ("catalyst activity 0.15 in the isothermal tube", [lambda: part_r2(cfg_of(kin=replace(kin, activity=0.15)))]),
    ("inconsistent heats in the tube (dH_C = dH_A)", [lambda: part_v2(dH_tube=DH_INC)]),
    ("stoichiometry: CO dropped from A, 2 H2 in C", [lambda: part_v3(nu=NU_BAD)]),
    ("source in the cell (implicit Euler, order 1)", [lambda: part_v5(scheme="cell")]),
    ("round-off companion on 3000 cells", [lambda: part_companion(n_tol=3000)]),
    ("NumJac forward differences in the sensitivities", [lambda: part_v6(jac="numjac"), lambda: part_v8_opt(jac="numjac")]),
    ("peak by bounded maximisation on 250 cells (envelope on 500)", [lambda: part_v8_peak(n2=250, r=R4L[1])]),
    ("isothermal reference 1 % longer", [lambda: part_v7(tau_iso=1.01 * TAU_T1)]),
    ("R4 roots from the 240, 500, 1000 ladder", [lambda: part_r4_orders(levels=[r4_level(240), R4L[1], R4L[2]])]),
    ("minimum-catalyst route 2 at 97.5 bar", [lambda: part_v8_taumin(p_route2=97.5, tm=TM)]),
]


def run_row(parts):
    out, err = {}, []
    for fn in parts:
        try:
            with np.errstate(all="ignore"):
                out.update(fn())
        except (RuntimeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as e_:
            err.append(f"{type(e_).__name__}: {str(e_)[:80]}")
    return out, err


claims.define_rows([r_ for r_, _ in DEFECTS])
T_BREAK = time.time()
ROWS = D.pmap([lambda p=p: run_row(p) for _, p in DEFECTS[::-1]])[::-1]      # from the last row on; the order does not change a value
BREAK = []
for (row, _), (Mb, err) in zip(DEFECTS, ROWS):
    for name in claims.metrics:
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        BREAK.append((row, name, claims.breaks(row, name, Mb[name])))
    if err:
        print(f"  row '{row}' raised: {'; '.join(err)}")
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))
T_BREAK = time.time() - T_BREAK

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append((m_, c_))
print(f"{'injected defect':<58} {'recorded':>8} {'failed':>7}  claims failed")
for r_, _ in DEFECTS:
    got = by_row.get(r_, [])
    print(f"{r_[:58]:<58} {len(got):8d} {sum(c_ for _, c_ in got):7d}  {', '.join(m_ for m_, c_ in got if c_)}")
_caught = {m_ for _, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims failed by at least one row; open: {', '.join(_open) or 'none'}")
print("claims no row can move (structural): " + "; ".join(f"{k_}: {v_}" for k_, v_ in STRUCT.items()))
U500 = {k_: R4L[1][q_] for k_, q_ in (("r4_NTU_lo", "lo"), ("r4_NTU_hi", "hi"), ("r4_NTU_even", "even"),
                                                                                       ("r4_NTU_peak", "peak"), ("r4_Delta_peak", "Delta_peak"), ("r4_Tc_peak", "Tc_peak"))}
U500["r4_Delta_ntu_min"] = R4L[1]["scan"][0]
print("undefected 500-cell R4 roots against their claims (relative): " + ", ".join(f"{k_} (here {v_ / CL[k_] - 1:.1e})" for k_, v_ in U500.items()))
print(f"break table (here {T_BREAK:.0f} s); total run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# **What the page does not claim.** A Lurgi reactor, a plant or a published design (the tube and its cooling are the page's own); that the chosen
# tube is optimal (the optimal temperature progression is not computed; only that it beats the best isothermal tube at equal catalyst); VB's MBAR, RFR or STAR results or the STAR's gain of "at least 5 percent" over the single reversed-flow reactor (abstract; their model is not
# printed; the page quotes them); that the ratio of the minimum isothermal catalyst to the chosen load measures VB's MBAR catalyst; that the hot zone is
# inside Graaf's ranges (it lies above 518.15 K, and 98 bar lies above Graaf's 50 bar, as in VB's own use); that intrinsic rates hold in industrial
# pellets; fugacity effects (ideal gas); a rule beyond these conditions (that an isothermal tube is never best); anything about reversed flow beyond VB's
# printed numbers (page I1.7); the economics of VB's Tables 3 and 5.

# %% [markdown]
# ## What pymrm adds
#
# The tube is `construct_convflux_upwind` with `construct_div`, the source by `NumJac` averaged over the faces of each cell, and a checked `newton`
# continued in the coolant temperature; the outlet is read with `compute_boundary_values`. The sensitivities $dy_{out}/dT_c$ and
# $dy_{out}/da$ are one scipy `splu` solve each on pymrm's convection operator minus a complex-step source Jacobian written in `model.py` (NumJac's forward
# differences move $dy_{out}/dT_c$ in its fifth digit; the break row "NumJac forward differences in the sensitivities" fails its claims), so every optimum is a root of an exact derivative of the discrete model (`find_roots`, one root or an error)
# and the peak of $\Delta$ is an envelope root; `find_roots` also gives the equilibrium temperatures, the adiabatic equilibrium, the minimum catalyst, the
# window edges and the break-even, and `observed_orders` the ladders. Page C2.4's `equilibrium_composition` (a pymrm `newton`) gives the equilibrium.
# **pymrm adds no capability this problem needs:** scipy's `solve_ivp` with forward sensitivities does the whole computation (it is how the check
# values were made); pymrm provides the operators, `NumJac` for the solve, `newton` with continuation, `find_roots` and `observed_orders`. That the best temperature
# path of a reversible exothermic reaction falls as the conversion rises is textbook knowledge (Levenspiel, 1999, p. 220 and Fig. 9.5). The page adds
# the size of the gain at these conditions, the best isothermal tube against a cooled tube at equal catalyst, with the verdict rule fixed before the run.

# %% [markdown]
# ## Reuse
#
# `model.py` holds a cooled plug-flow tube for the five species CO, CO$_2$, H$_2$, CH$_3$OH, H$_2$O (in this order) and an inert:
# `CooledTube(kin, nu, y_feed, y_inert, p, dH, C, a, tau_L, n, T_c)` takes another methanol rate law with `rates(f, T)`, its stoichiometric matrix and its
# heats. The rate law must accept complex `f` and `T`, because the derivatives are taken by complex step. The `Kinetics` class of page C2.5 casts T to a
# real number and makes `optimum` fail; `CO2RouteKinetics` is its formula without the cast, with two reactions. The number of species and the product
# (CH$_3$OH, the fourth) are written into the class, so another reaction needs an edited copy. `optimum` finds the best coolant or isothermal temperature
# as the root of an exact derivative; `heats` gives the heats of the three methanol reactions from Kp3 and Kp2.
#
# To adapt, write your own script on `model.py`: the cooling enters as `a` = $4U/(d_t\rho_b)$ in W/(kg$_{cat}$ K), the catalyst load as
# `tau_L` in kg$_{cat}$ s per mol of feed and the pressure `p` in bar; the feed enters at `T_c` unless `T_in` is given. `dH` is in J/mol in
# the order of the columns of `nu`, `C` in J/(K mol of feed). `GraafKinetics`, `NU`, `EQUIL_VBF` and `R_GAS` are in the `model.py` of
# page C2.4: save that file under another name. The notebook itself
# runs only with its own feed and choices (`RHO_B`, `D_TUBE`, `U_WALL`, `C_FEED`): with other values its check values stop it. Give
# `optimum` a window that holds the best temperature but is not much wider: 420 to 600 K works for the tubes of this page with both rate
# laws (tried on 60 to 1000 cells), 380 to 700 K stops with failed points.
#
# Related pages: `C2.4` (the kinetics, imported), `D3.5` and `D3.7` (multitubular runaway, not repeated here), `D3.1` (a tube on imported kinetics), `C2.5`
# (the CO$_2$-route methanol kinetics of Vanden Bussche and Froment), `I1.7` (reversed flow).
#
# ## References
#
# Vanden Bussche, K. M. and Froment, G. F. (1996). *The STAR configuration for methanol synthesis in reversed flow reactors.* The Canadian Journal of
# Chemical Engineering **74**, 729-734, doi 10.1002/cjce.5450740524. Read in full for this page.
#
# Graaf, G. H., Stamhuis, E. J. and Beenackers, A. A. C. M. (1988). *Kinetics of low-pressure methanol synthesis.* Chemical Engineering Science
# **43**(12), 3185-3195, doi 10.1016/0009-2509(88)85127-3. Used through page C2.4.
#
# Vanden Bussche, K. M. and Froment, G. F. (1996). *A steady-state kinetic model for methanol synthesis and the water gas shift reaction on a commercial
# Cu/ZnO/Al$_2$O$_3$ catalyst.* Journal of Catalysis **161**, 1-10, doi 10.1006/jcat.1996.0156. Used through page C2.5.
#
# Nestler, F. et al. (2020). Chemical Engineering Journal **394**, 124881. Read for Table 1 and the temperature window (p. 3) and Table 6 (p. 10).
#
# Levenspiel, O. (1999). *Chemical Reaction Engineering*, 3rd ed., Wiley, p. 220 and Fig. 9.5.
#
# Not consulted: Vanden Bussche, K. M., Neophytides, S. G., Zolotarskii, I. A. and Froment, G. F. (1993), Chem. Eng. Sci. 48, 3335 (the reactor model);
# Graaf et al. (1986) (the equilibrium constants, through page C2.4); Graaf et al. (1990) (the updated constants, through Nestler et al., 2020).

# %%
# Prose literals of README.md, meta.yaml and models.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r4_Delta_design": ["0.00276"], "r4_margin_design": ["0.00226"], "r4_NTU_lo": ["4.151"], "r4_NTU_hi": ["78.59"], "r4_NTU_peak": ["10.79"],
    "r4_Delta_peak": ["0.00277"], "r4_NTU_even": ["3.821"], "r3_Tc_star": ["494.58"], "r3_T_max": ["540.56"], "r3_rise": ["46.0"],
    "r2_T_iso_star": ["508.19"], "r2_y_iso_star": ["0.06848"], "r3_y_star": ["0.07125"], "r2_tau_min_ratio": ["0.165"], "r4_corners_beats": ["8"],
    "r4_more_pct": ["4", "3.9"], "r5_vbf_more_pct": ["1", "1.2"], "r3_T_max_C": ["267"], "r3_U600_rise": ["15.0"], "r3_U600_Delta": ["0.0013"],
    "r3_U600_more_pct": ["1.9"], "r3_Delta_10K_low": ["-0.0055"], "r3_Delta_10K_high": ["0.0012"], "r5_vbf_T_max_C": ["285"], "r5_vbf_Delta_10K_low": ["-0.0010"], "r5_vbf_Delta_10K_high": ["-0.0009"], "r5_vbf_Delta_third": ["-0.0008"], "r5_g90_Delta": ["0.0031"],
    "r5_g90_NTU_lo": ["4.1"], "r5_g90_NTU_hi": ["84"], "r5_vbf_Delta": ["0.00075"], "r5_vbf_NTU_lo": ["8.0"], "r5_vbf_NTU_hi": ["55"],
    "r4_corner_min_margin": ["0.00180"], "v5_orders_inside": [str(CL["v5_orders_inside"])], "r1_Teq_MBAR": ["549.41"], "r1_T_ad_eq": ["578.58"],
    "r1_y_ad_eq": ["0.03246"], "r2_T_opt_tau_min": ["541.60"], "v5_orders_total": ["20"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
print(f"run times: main jobs (here {T_MAIN:.0f} s), second batch (here {T_BATCH2:.0f} s), break table (here {T_BREAK:.0f} s); total (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

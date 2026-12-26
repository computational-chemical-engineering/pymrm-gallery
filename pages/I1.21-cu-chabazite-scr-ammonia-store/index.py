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
# title: "Olsson et al. (2015): how much of the ammonia stored on an SCR catalyst removes NO when the catalyst heats up"
# description: "A Cu-chabazite catalyst stores ammonia while it is cool and gives it off when it heats up. With the constants of Olsson et al. the page stops the dosing, heats the catalyst and finds a ceiling: above it, more stored ammonia hardly removes more NO, most of it leaves as ammonia."
# categories: [sec:I, struct:S4, struct:S7, struct:S8, tier:T1, data:tier4]
# date: 2026-12-25
# ---
#
# # Olsson et al. (2015): how much of the ammonia stored on an SCR catalyst removes NO when the catalyst heats up
#
# **Catalog ID:** `I1.21` · **Structures:** `S4`, `S7`, `S8` · **Tier:** T1
#
# An SCR catalyst removes nitrogen monoxide (NO) from exhaust gas by a reaction with ammonia, and it stores ammonia
# while it is cool. This page calculates what becomes of that store when the ammonia dosing has stopped, gas with 400
# ppm NO flows on, and the whole catalyst is heated evenly from 200 to 400 °C at 1 K/s and kept there, with the
# constants that Olsson et al. (2015) determined for one Cu-chabazite catalyst on a monolith (a honeycomb of channels).
# **Whether 45 or 90 mol of ammonia per m³ of monolith had been stored, nearly the same amount, about 35, removes NO,
# and most of the rest leaves as ammonia.** The larger store leaves at a higher concentration, so the catalyst is empty
# after nearly the same time, and only the NO that arrives in that time can use it; more NO, more gas or a slower ramp
# raises the amount. The paper has no such run to compare with, and in its run with NO, where the dosing stays on, more
# ammonia leaves on heating through most of this range than the model gives.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.21-cu-chabazite-scr-ammonia-store"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_grad_int, construct_div, NumJac, newton.
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.interpolate import CubicSpline, PchipInterpolator
from pymrm.checks import check_jacobian, find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta, rmse
import model as M
from model import Case, Kinetics, Monolith

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code (``<<name:format>>``), so they cannot drift."""
    def fill(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", fill, text)))


# %% [markdown]
# ## Background
#
# **SCR.** Selective catalytic reduction removes nitrogen monoxide (NO) from the exhaust gas of a diesel engine: ammonia
# is dosed into the gas and reacts with NO on a catalyst to nitrogen and water. The catalyst here is a copper-exchanged
# zeolite, Cu/SSZ-13 (chabazite), in a thin porous layer, the **washcoat**, on the walls of a **monolith**, a ceramic
# block with straight parallel channels.
#
# **Store and slip.** The zeolite holds ammonia. In this page the **store** is the ammonia held by the catalyst, in mol
# per m³ of monolith. The **dose** is the ammonia in the feed per NO in the feed. Ammonia that leaves the catalyst
# unreacted is the **slip**; it is unwanted.
#
# **The question.** A cool catalyst holds much ammonia, a hot one little. That a filled SCR catalyst slips ammonia when it
# is heated is common knowledge. How much of the store still removes NO on the way, if the dosing has stopped? A store
# that is used is a reserve; a store that slips is a problem. The group's 2008 paper shows the reserve at work: on a
# Cu-ZSM-5 monolith at 175 °C the NO conversion stayed almost constant during steps of 2 min in the ammonia feed, and at
# 350 °C, with little ammonia stored, the NO changed at once (Olsson et al., 2008, p. 215). Olsson et al. (2015) call
# ammonia storage and release "a crucial function for the transient operation of an SCR catalyst" (p. 214), and they
# measured the ammonia that leaves on heating: on a ramp after the dosing had stopped, in gas without NO (Fig. 6), and in
# steps with the dosing on (Figs. 8, 10 and 11). A division of the store into a used and a lost part was not found in the two
# papers read for this page.
#
# **New in the gallery.** This page adds a reactant that is stored on the catalyst and released by heating: `I1.2` has
# a converter that heats up but stores nothing, `I1.3` compares descriptions of one monolith channel, `I1.9` treats a
# sorbent at equilibrium in a batch, and `D3.11` has a front driven by the heat of reaction.

# %% [markdown]
# ## The published model
#
# **Balances (Eqs. 1 to 4, p. 214).** One channel, plug flow, a film and a washcoat with pore diffusion. With $F$ the gas
# flow in mol/(m³ s), $c = P/RT$, $z$ from 0 to 1 along the monolith, $x$ from 0 to $\delta$ into the washcoat, and
# amounts per m³ of monolith:
#
# $$\varepsilon c\,\frac{\partial y_k}{\partial t} = -F\frac{\partial y_k}{\partial z} - S\,q_k(0),\qquad
#   \varepsilon_w S c\,\frac{\partial y_k}{\partial t} = -S\frac{\partial q_k}{\partial x} + \frac1\delta\sum_i\nu_{ik}r_i,\qquad
#   \Psi_s\frac{\partial\theta}{\partial t} = \sum_i\nu_i r_i .$$
#
# Here $q_k = -cD_{e}\,\partial y_k/\partial x$, $q_k(0) = c\,k_m(y_k - y_k(x{=}0))$ is the flux through the film, and
# $S = 4\,n_c d_h$ is the wall area per volume (Eq. 3, $n_c$ the cell density). The temperature is given, not solved: "In the
# simulations, the temperature measured in the catalyst was used" (p. 214).
#
# **Rates (Table 1, p. 215)** with $k = A\,e^{-E/RT}$, three sites S1, S2, S3 and four coverages: ammonia on each site
# ($\theta_1, \theta_2, \theta_3$) and the pair NH$_3$-NO on S2 ($\theta_X$).
#
# | | reaction | rate |
# |---|---|---|
# | 1 | NH$_3$ + S1 ⇌ S1-NH$_3$ | $\Psi_1(k_{1f}\,y_{NH3}(1-\theta_1) - k_{1b}\theta_1)$, $E_{1b} = 149.0\,(1 - 0.20\,\theta_1)$ kJ/mol |
# | 2 | NH$_3$ + S2 ⇌ S2-NH$_3$ | $\Psi_2(k_{2f}\,y_{NH3}(1-\theta_2-\theta_X) - k_{2b}\theta_2)$ |
# | 3 | NH$_3$ + S3 ⇌ S3-NH$_3$ | $\Psi_3(k_{3f}\,y_{NH3}(1-\theta_3) - k_{3b}\theta_3)$ |
# | 4, 5 | 2 S-NH$_3$ + 1.5 O$_2$ → N$_2$, on S1, S2 | $\Psi_1k_4\,y_{O2}^{0.6}\theta_1$, $\Psi_2k_5\,y_{O2}^{0.6}\theta_2$ |
# | 6, 7 | 4 S-NH$_3$ + 4 NO + O$_2$ → 4 N$_2$, on S1, S2 | $\Psi_1k_6\,y_{NO}\,y_{O2}^{0.5}\theta_1$, $\Psi_2k_7\,y_{NO}\,y_{O2}^{0.5}\theta_2$ |
# | 8 | S2-NH$_3$ + NO ⇌ S2-NH$_3$-NO | $\Psi_2(k_{8f}\,y_{NO}\theta_2 - k_{8b}\theta_X)$ |
# | 9 | 2 S2-NH$_3$-NO + O$_2$ → N$_2$O + N$_2$ | $\Psi_2k_9\,y_{O2}\theta_X$ |
# | 10 | 2 S2-NH$_3$ + 2 NO + O$_2$ → N$_2$O + N$_2$ | $\Psi_2k_{10}\,y_{O2}\,y_{NO}\theta_2$ |
#
# The constants are those of Table 2 (p. 215) and the site densities 81.1, 7.84 and 129 mol/m³ are those of p. 219; both
# stand in `Kinetics` of `model.py`. The desorption energies of S1 (with its coverage dependence) and S2 come from
# micro-calorimetry on the powder, $E_4$ and $E_6$ from Arrhenius plots (footnotes of Table 2), and the O$_2$ orders from
# runs on Cu/BEA (pp. 221, 222). The site densities and constants of S2,
# S3 and the oxidation were tuned to the storage and oxidation runs (pp. 218 to 222), and the SCR run "was used to
# develop the model" (p. 222). The paper does not say how the constants of reactions 7 to 10 were set.
#
# **What the authors say of it.** "The updated model well describes the NO, NH3 and N2O concentrations" (p. 223, on
# Fig. 11).
#
# **Slips of the print that change no result.** Eq. 1 is printed without a minus sign before the convective term. With
# the symbols as the nomenclature defines them (p. 213), Eq. 4 has the difference between the gas bulk and the reaction
# layer the wrong way round for the signs of Eqs. 1 and 2; the equation or the two definitions are interchanged. The
# measured line in Figs. 10a and 11a is labelled "NH3 Exp."; the caption and the curve say NO.
#
# | symbol | meaning | code |
# |---|---|---|
# | $y_k$ | mole fraction of NH$_3$, NO, N$_2$O (ppm in the code) | fields 0 to 2 |
# | $\theta_1,\theta_2,\theta_3,\theta_X$ | coverages | fields 3 to 6 |
# | $\Psi_s$ | site density, mol/(m³ monolith) | `Kinetics.psi1` to `psi3` |
# | $F$ | gas flow, mol/(m³ monolith s) | `Case.G` |
# | $S$, $\delta$ | wall area per volume, washcoat thickness | `Monolith.gsa`, `Monolith.delta` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (p. 214):** 400 cells per square inch; 2 cm long, 2.1 cm in diameter; 67 mg alumina and 780 mg zeolite layer;
# 3500 ml/min, 30,300 1/h; 8 % O$_2$, 5 % H$_2$O; $D_e = 5\times10^{-6}$ m²/s; 20 axial and five washcoat grid points.
#
# **Not printed in the 2015 paper, and what the page takes:**
#
# - the film: $k_m = Sh\,D_m/d_h$ with $Sh = 3$, printed in the group's earlier paper (Olsson et al., 2008, p. 206);
# - CHOSEN: channel diameter 1.1 mm, washcoat density 1000 kg/m³, one gas diffusivity
#   $2.0\times10^{-5}(T/298\,\mathrm{K})^{1.75}$ m²/s, open fraction 0.7 and washcoat voidage 0.5 (gas hold-up only), 1 atm;
# - CHOSEN: the flow is counted at 0 °C. The printed rate lines of Figs. 7 and 9 over the printed conversions leave 0
#   and 25 °C both open (printed below); R1 scores both on Fig. 11, where 0 °C comes closer to the drawn lines;
# - r6 and r7 are read as events of 4 NO, as their stoichiometry is printed; R1 scores the other reading.
#
# **The page's own problem (CHOSEN).** The catalyst is first brought to the steady state of a feed with 400 ppm NO and a
# given dose at 200 °C. At $t = 0$ the ammonia feed stops; NO goes on. The whole catalyst is heated evenly at 1 K/s to
# 400 °C and stays there for 900 s. Then
#
# $$\text{used} = F\int(y_{NO,in} - y_{NO,out})\,dt,\qquad \text{slip} = F\int y_{NH3,out}\,dt,$$
#
# and the rest is oxidised by O$_2$. "Used" counts all NO that disappears, also the small part that ends as N$_2$O.
#
# **How far this is from the paper's runs.** The temperatures lie inside the 100 to 600 °C of the SCR run. The feed of
# 400 ppm NO is that of the paper; 200 and 800 ppm, and doses other than 1, are not in it, so there the rates are
# extrapolated. The paper heats at 10 K/min in Fig. 6 and at about 20 K/min between the steps of Fig. 11 (read from the
# drawing); the 1 K/s of this page is three times as fast as the latter.
#
# **Heat.** The model has none. The authors left it out because of the low heat of reaction and the low concentrations
# (p. 214). Release of ammonia cools the catalyst and the reaction with NO warms it; the size is
# printed below.

# %%
KIN, BED = Kinetics(), Monolith()
print(f"gas flow {BED.flow:.2f} mol/(m3 s) ({BED.flow_mol * 1e3:.3f} mmol/s); NO fed at 400 ppm {BED.flow * 4e-4:.4f} mol/(m3 s)")
print(f"wall area {BED.gsa:.0f} m2/m3, washcoat {BED.delta * 1e6:.1f} um, 3500 ml/min is {3500e-6 * 60 / BED.volume:.0f} 1/h (printed 30,300, which the page uses)")
IMPLIED = {f"{f}_{e}": np.exp(a - b / (T + 273.15)) / X / 4e-4 for f, e, a, b, T, X in (   # line, conversion: pp. 220, 221
    ("fig9", "low", 4.50, 8215, 102.9, 0.027), ("fig9", "high", 4.50, 8215, 124.4, 0.088),
    ("fig7", "low", 0.301, 8739, 207.5, 0.018), ("fig7", "high", 0.301, 8739, 259.8, 0.101))}
print("flow implied by Figs. 7 and 9, mmol/s: " + ", ".join(f"{v * 1e3:.2f}" for v in IMPLIED.values())
      + f"; 30,300 1/h is {BED.flow_mol * 1e3:.2f} counted at 0 C and {replace(BED, flow_T=298.15).flow_mol * 1e3:.2f} at 25 C")
say("**Scale for the reader.** <<a:.0f>> mol/m³ is the NO that <<b:.0f>> s of gas with 400 ppm brings; a store of 90 is "
    "<<c:.0f>> minutes of ammonia dosing at 400 ppm. A gas of 30 J/(mol K) that takes up <<d:.0f>> ppm of ammonia "
    "desorbing with 149 kJ/mol cools by <<e:.0f>> K, and the reaction of 400 ppm NO (407 kJ per mol NO, from "
    "enthalpies of formation) warms it by <<f:.0f>> K. The two nearly cancel, and the page leaves both out.",
    a=35.0, b=35 / (BED.flow * 4e-4), c=90 / (BED.flow * 4e-4) / 60, d=800.0, e=149e3 * 8e-4 / 30, f=407e3 * 4e-4 / 30)

# %% [markdown]
# ## The data
#
# The paper prints its results as figures. Figs. 6, 8b, 10 and 11 were DIGITISED (tier 4) from the 300 ppi images; each
# file has a sidecar with the reading error, about 2 ppm (4 ppm for Fig. 8b), 0.4 min and 1 °C. Each figure has two
# lines: **measured** and **drawn**, the authors' own simulation. The drawn lines show whether the page solves the
# authors' equations; the measured lines show what the catalyst did.
#
# **Not used:** Figs. 1a and 2 (calorimetry and one desorption ramp); Figs. 1b, 3, 4, 5 and 8a show earlier stages of the
# authors' model, with other constants or fewer reactions; Figs. 7 and 9 are Arrhenius plots at low conversion and serve
# only for the flow state. Fig. 10 is used with reactions 1 to 6 only, as its caption says.
#
# The check values are computed by an independent script (`data/check_values.meta.yaml`), not by the page. **The message
# rests on no digitised point**; R1, R2 and R7 do.

# %%
def data(stem):
    return load_data(f"olsson2015-{stem}.csv", page=PAGE)


PLAT, FIG8B, STEPS, RELEASE = (data(s) for s in ("fig10-fig11-plateaus", "fig8b-plateaus", "fig11-temperature", "fig11b-release"))
CURVE = {"NH3": data("fig11b-nh3-curves"), "NO": data("fig11a-no-curves"), "6a": data("fig6a-curves"), "6b": data("fig6b-curves")}
CHECK = load_data("check_values.csv", page=PAGE).set_index("name")
print(cite_data(load_meta("olsson2015-fig11b-nh3-curves.csv", page=PAGE)))


def line(curve, which, t):
    """A digitised line at the times ``t`` (min); where its pixels are hidden by the axis it is read as 0."""
    d = curve[curve.curve == which].sort_values("time_min")
    x = d.time_min.to_numpy()
    y = np.interp(t, x, d.value_ppm)
    y[np.abs(x[None] - t[:, None]).min(1) > 1.2] = 0.0
    return np.maximum(y, 0)


# %% [markdown]
# ## PyMRM implementation
#
# `Channel` in `model.py` solves the channel gas, the washcoat layers and the coverages in one Newton system per time stage.
# The unknowns have the shape (case, z, node, field): node 0 is the channel gas, the other nodes are washcoat layers,
# and the seven fields are three mole fractions and four coverages. Several cases march together, each with its own time
# step.
#
# - `construct_convflux_upwind` with a velocity on node 0 and the gas fields only: first-order upwind, inlet $y$ = feed,
#   outlet `{"outflow": True}`. The feed is an external unknown (`shapes_d`), so the matrix is built once.
# - `construct_grad_int` and `construct_div` along the nodes: the difference between neighbouring nodes times a
#   conductance per face. The first face is the film in series with half a layer, $c/(1/k_m + \delta_1/2D_e)$; the
#   conductances follow the temperature.
# - `NumJac` on the last axis for the ten rates, which couple only the fields of one node.
# - `newton` with bounds that keep the coverages on the physical branch. The time scheme is SDIRK2: 80 equal steps over
#   the ramp and 60 growing steps after it. The steady state comes from implicit steps that grow to $10^7$ s.
#
# Three washcoat layers are used on 24, 48 and 96 cells for the headline, which is extrapolated to fine cells; 24 cells
# with two layers for the map, the variations and the break table; the paper's 20 cells with five layers for its own runs.

# %%
_ch = M.Channel([Case(1.0), Case(0.8, no=800.0)], 6, 2)
_T, _h = np.full((2, 6), 520.0), np.array([2.0, 5.0])
_f = np.array([c.feed for c in _ch.cases])
_x = np.zeros(int(np.prod(_ch.shape)))
_x = _ch.stage(_x, _x, _h, _T, _f)
JAC = check_jacobian(_ch.system(0.9 * _x, _h, _T, _f), _x)
assert JAC["ok"]
print(f"check_jacobian on two cases, 6 cells, 2 layers: relative mismatch below 1e-4 (here {JAC['max_rel_error']:.0e})")

# %%
# The runs behind the results. Each case is solved once per grid.
CACHE = {}


def solve(cases, nz, nl, chunk=18, **kw):
    """`model.ramp` with a memory: one result per case, solved in groups of at most ``chunk`` cases."""
    opt = (nz, nl, *sorted(kw.items()))
    new = [c for c in dict.fromkeys(cases) if (c, opt) not in CACHE]
    for i in range(0, len(new), chunk):
        part = new[i:i + chunk]
        CACHE.update(zip(((c, opt) for c in part), M.ramp(part, nz, nl, **kw)))
    return [CACHE[c, opt] for c in cases]


def col(rs, name):
    return np.array([getattr(r, name) for r in rs])


def with_kin(**k):
    return lambda c: replace(c, kin=replace(c.kin, **k))


def with_bed(**k):
    return lambda c: replace(c, bed=replace(c.bed, **k))


def with_case(**k):
    return lambda c: replace(c, **k)


def sites(f):
    return with_kin(psi1=f * KIN.psi1, psi2=f * KIN.psi2, psi3=f * KIN.psi3)


def washcoat(f):
    """``f`` times the washcoat with its sites: the coating and the three site densities together."""
    return lambda c: replace(c, **dict(zip(("kin", "bed"), M.scaled_washcoat(f, c.kin, c.bed))))


DOSES = (0.75, 0.8, 1.0, 1.2)            # stores of about 45 to 92 mol/m3
NEAR = (0.57, 0.59, 0.61, 0.63)          # doses around the one with a 10 ppm peak
LIMIT_PPM = 10.0                         # CHOSEN limit for the NH3 peak

_t = time.time()
LADDER = [Case(d) for d in DOSES + (0.6, 1.14) + NEAR] + [Case(1.0, b) for b in (0.25, 0.5, 5.0)]
FINE = [Case(d) for d in NEAR + (1.0,)]
GRID = {24: solve(LADDER, 24, 3), 48: solve(LADDER, 48, 3), 96: solve(FINE, 96, 3)}
TIMES["ladder"] = time.time() - _t


def limit(case, name, grids=(24, 48)):
    """Value of a run at the limit of fine cells, from the given grids."""
    return float(M.richardson(*(getattr(CACHE[case, (n, 3)], name) for n in grids)))


def dose_at_limit(grids, change=lambda c: c):
    """Dose, store and conversion at which the NH3 peak is LIMIT_PPM, on each grid and extrapolated."""
    rows = []
    for n in grids:
        rs = solve([change(Case(d)) for d in NEAR], n, 3)
        peak = CubicSpline(NEAR, np.log(col(rs, "peak") / LIMIT_PPM))
        root = find_roots(lambda d: float(peak(d)), 0.55, 0.65)["roots"]
        assert len(root) == 1
        rows.append([root[0]] + [float(CubicSpline(NEAR, col(rs, k))(root[0])) for k in ("store", "conversion")])
    return np.array(rows), M.richardson(*np.array(rows))


TEN_ROWS, TEN = dose_at_limit((24, 48, 96))

# the paper's own steady states on its grid, 20 cells and five layers
_t = time.time()
SCR, AMMONIA = (400.0, 400.0, 0.0), (400.0, 0.0, 0.0)
FIG10 = dict(A7=0.0, A8f=0.0, A9=0.0, A10=0.0)      # Fig. 10 is drawn with reactions 1 to 6
P11, X11 = M.plateaus([(KIN, BED)], PLAT.T_C, SCR)
P10, X10 = M.plateaus([(replace(KIN, **FIG10), BED)], PLAT.T_C, SCR)
P8, X8 = M.plateaus([(KIN, BED)], FIG8B.T_C, AMMONIA)
TIMES["steady states"] = time.time() - _t

computed = {
    "gas_flow_mol_m3_s": BED.flow, "NO_feed_mol_m3_s": BED.flow * 4e-4, "gsa_1_m": BED.gsa, "washcoat_um": BED.delta * 1e6,
    "space_velocity_1_h": 3500e-6 * 60 / BED.volume, "flow_0C_mol_s": BED.flow_mol,
    "store_equilibrium_200C_400ppm": float(M.equilibrium_coverages(473.15, KIN, y=4e-4)[0] @ [KIN.psi1, KIN.psi2, KIN.psi3])}
computed |= {f"implied_flow_{k}_mol_s": v for k, v in IMPLIED.items()}
for ppm in (200, 400, 800):   # S1 half full in equilibrium with the gas: closed form
    computed[f"t_half_{ppm}ppm_C"] = KIN.E1b * (1 - KIN.alpha / 2) / (M.R * np.log(KIN.A1b / (KIN.A1f * ppm * 1e-6))) - 273.15
for i, T_ in enumerate(PLAT.T_C):
    for j, k in enumerate(("NH3", "NO", "N2O")):
        computed[f"up20_{k}_{T_:g}C_ppm"] = P11[0, i, j]
for d in (0.6, 0.8, 1.0, 1.2):
    c = Case(d)
    computed |= {f"used_dose{d:g}_1Ks": limit(c, "used"), f"slip_dose{d:g}_1Ks": limit(c, "slip"),
                 f"store_200C_dose{d:g}": limit(c, "store"), f"X_NO_200C_dose{d:g}": limit(c, "conversion")}
for b in (0.25, 0.5, 5.0):
    computed |= {f"{k}_dose1_{b:g}Ks": limit(Case(1.0, b), k) for k in ("used", "slip")}
computed |= {"peak_dose1_1Ks_ppm": limit(Case(1.0), "peak"), "dose_for_10ppm_peak_1Ks": TEN[0], "store_for_10ppm_peak_1Ks": TEN[1]}
DEV = assert_check_values(computed, page=PAGE)

# %% [markdown]
# ## Results
#
# ### R1. The printed equations return the drawn lines (DIGITISED)
#
# Steady states on the paper's grid, with the printed constants; nothing fitted, and the flow is counted at 0 °C because
# that comes closer to these lines than 25 °C. The steps at 258 and 308 °C are left out of the scores: their drawn lines are
# not steady at the end of the step (the numbers are printed in R7).

# %%
USE = ~PLAT.T_C.isin([258.3, 308.0]).to_numpy()
READ = {   # reading or defect: (kinetics, monolith)
    "no film and no pore resistance": (KIN, replace(BED, sherwood=3e3, d_eff=5e-3)),
    "film only": (KIN, replace(BED, d_eff=5e-3)),
    "pores only": (KIN, replace(BED, sherwood=3e3)),
    "flow counted at 25 C": (KIN, replace(BED, flow_T=298.15)),
    "r6 and r7 count single NO": (replace(KIN, no_scale=0.25), BED),
    "orders in O2 exchanged": (replace(KIN, n_ox=0.5, n_scr=0.6), BED),
    "alpha = 0": (replace(KIN, alpha=0.0), BED),
    "channel diameter 0.9 mm": (KIN, replace(BED, d_h=0.9e-3)),
    "channel diameter 1.25 mm": (KIN, replace(BED, d_h=1.25e-3)),
    "eleven constants refitted (R7)": (M.REFITTED, BED)}


def score(p11, p10, p8):
    """rms in ppm against the drawn lines of Figs. 11, 10 and 8b."""
    q = PLAT[USE]
    return {"c1_nh3": rmse(p11[USE, 0], q.fig11b_NH3_drawn), "c1_no": rmse(p11[USE, 1], q.fig11a_NO_drawn),
            "c1_n2o": rmse(p11[USE, 2], q.fig11c_N2O_drawn), "c2_fig10_nh3": rmse(p10[USE, 0], q.fig10b_NH3_drawn),
            "c2_fig10_no": rmse(p10[USE, 1], q.fig10a_NO_drawn), "c2_fig8b": rmse(p8[:, 0], FIG8B.NH3_drawn_ppm)}


_t = time.time()
_v = list(READ.values())
_a = M.plateaus(_v, PLAT.T_C, SCR, X11)[0]
_b = M.plateaus([(replace(k, **FIG10), b) for k, b in _v], PLAT.T_C, SCR, X10)[0]
_c = M.plateaus(_v, FIG8B.T_C, AMMONIA, X8)[0]
SCORES = {"as the page reads it": score(P11[0], P10[0], P8[0])} | {k: score(*x) for k, x in zip(READ, zip(_a, _b, _c))}
P8_REFIT, P8_ALPHA0 = _c[-1], _c[list(READ).index("alpha = 0")]
TIMES["readings"] = time.time() - _t
B = dict(SCORES["as the page reads it"])
print("rms against the drawn lines, ppm    Fig. 11: NH3    NO   N2O | Fig. 10: NH3    NO | Fig. 8b: NH3")
for k, s in SCORES.items():
    print(f"  {k:<36}{s['c1_nh3']:8.1f}{s['c1_no']:6.1f}{s['c1_n2o']:6.2f} |{s['c2_fig10_nh3']:12.1f}{s['c2_fig10_no']:6.1f} |{s['c2_fig8b']:10.1f}")
_q = PLAT
B["meas_page"] = [rmse(P11[0, USE, 0], _q.fig11b_NH3_measured[USE]), rmse(P11[0, USE, 1], _q.fig11a_NO_measured[USE])]
B["meas_drawn"] = [rmse(_q.fig11b_NH3_drawn[USE], _q.fig11b_NH3_measured[USE]), rmse(_q.fig11a_NO_drawn[USE], _q.fig11a_NO_measured[USE])]
B["fig8b_measured"] = rmse(P8[0, :, 0], FIG8B.NH3_measured_ppm)

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for k, c, j in (("NO", "C0", 1), ("NH3", "C1", 0)):
    f = "fig11a_NO" if k == "NO" else "fig11b_NH3"
    ax[0].plot(PLAT.T_C, PLAT[f + "_measured"], "o", color=c, label=f"{k} measured")
    ax[0].plot(PLAT.T_C, PLAT[f + "_drawn"], "x", color=c, ms=8, label=f"{k} drawn by the authors")
    ax[0].plot(PLAT.T_C, P11[0, :, j], color=c, lw=1.2, label=f"{k} this page")
ax[0].set(xlabel="catalyst temperature, °C", ylabel="leaving, ppm", title="Fig. 11: 400 ppm NH$_3$ and NO")
ax[0].legend(fontsize=7)
ax[1].plot(FIG8B.T_C, FIG8B.NH3_measured_ppm, "o", color="C1", label="measured")
ax[1].plot(FIG8B.T_C, FIG8B.NH3_drawn_ppm, "x", color="C1", ms=8, label="drawn by the authors")
ax[1].plot(FIG8B.T_C, P8[0, :, 0], color="C1", lw=1.2, label="this page")
ax[1].plot(FIG8B.T_C, P8_REFIT[:, 0], color="0.5", ls="--", lw=1.2, label="constants refitted in R7")
ax[1].set(xlabel="catalyst temperature, °C", ylabel="NH$_3$ leaving, ppm", title="Fig. 8b: 400 ppm NH$_3$, no NO")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
say("The page's lines lie <<a:.1f>> (NH$_3$), <<b:.1f>> (NO) and <<c:.2f>> ppm (N$_2$O) rms from the drawn lines of Fig. 11. "
    "Film and pore resistance, the 0 °C of the flow and the factor of 4 in r6 and r7 can each be seen in these scores; the "
    "chosen channel diameter hardly can. Against the measured lines, at the same ten steps, the page is as far off as the authors' own lines "
    "(NH$_3$ <<d:.1f>> and <<e:.1f>> ppm, NO <<f:.1f>> and <<g:.1f>> ppm). This same run was used to develop the model (p. 222), "
    "so R1 tests the reading of the equations, not the model.",
    a=B["c1_nh3"], b=B["c1_no"], c=B["c1_n2o"], d=B["meas_page"][0], e=B["meas_drawn"][0], f=B["meas_page"][1], g=B["meas_drawn"][1])

# %% [markdown]
# ### R2. Ammonia that leaves on heating, without NO (Fig. 6, DIGITISED)
#
# In these two runs of the paper the catalyst is filled with 400 ppm NH$_3$ for 90 min, flushed for 80 min and heated at
# 10 K/min, without O$_2$ and NO. The number compared is the temperature at which half of the ammonia of the ramp has left.

# %%
_t = time.time()
HOT = replace(KIN, E1b=159e3)            # break row: S1 holds ammonia 10 kJ/mol more strongly
_runs = [(k, T0) for k in (KIN, M.REFITTED, replace(KIN, alpha=0.0), HOT) for T0 in (49.0, 157.0)]
_tm, _y = M.store_and_heat(_runs)
HALF = np.array([M.half_release(_tm, y, T0) for y, (_, T0) in zip(_y, _runs)]).reshape(4, 2)
_g = np.linspace(168, 220, 2081)
HALF_FIG = {w: [M.half_release(_g, line(CURVE[f], w, _g), T0) for f, T0 in (("6a", 49.0), ("6b", 157.0))] for w in ("measured", "drawn")}
TIMES["Fig. 6"] = time.time() - _t
B |= {"c3_gap_49": abs(HALF[0, 0] - HALF_FIG["drawn"][0]), "c3_gap_157": abs(HALF[0, 1] - HALF_FIG["drawn"][1])}
print("half of the ammonia has left at (C)    filled at 49 C   filled at 157 C")
for k, v in (("measured", HALF_FIG["measured"]), ("drawn by the authors", HALF_FIG["drawn"]), ("this page", HALF[0]), ("refitted constants (R7)", HALF[1])):
    print(f"  {k:<34}{v[0]:12.0f}{v[1]:17.0f}")
assert all(HALF[0] > np.array(HALF_FIG["drawn"]))     # the page lies above the drawn lines
say("This page lies <<a:.0f>> and <<b:.0f>> °C above the drawn lines; <<c:.0f>> and <<d:.0f>> °C against <<e:.0f>> and <<f:.0f>> °C measured.",
    a=B["c3_gap_49"], b=B["c3_gap_157"], c=HALF[0, 0], d=HALF[0, 1], e=HALF_FIG["measured"][0], f=HALF_FIG["measured"][1])

# %% [markdown]
# ### R3. The useful store has a ceiling

# %%
MAIN = [Case(d) for d in DOSES]
SHOW = [Case(0.75), Case(1.0), Case(1.14), Case(1.2)]
T50 = {c: float(M.richardson(*(M.breakthrough(CACHE[c, (n, 3)]) for n in (24, 48)))) for c in MAIN + [Case(1.14)]}


def main_numbers(value):
    """Verdict numbers of the headline from ``value(name)``: one array over DOSES per quantity."""
    u, s, slip = value("used"), value("store"), value("slip")
    return {"c4_spread": (u.max() - u.min()) / u.mean(), "c6_slope": np.polyfit(s, slip, 1)[0],
            "c5_gap": abs(u[2] / CHECK.value["used_dose1_1Ks"] - 1)}


B |= main_numbers(lambda k: np.array([limit(c, k) for c in MAIN]))
B |= {"used_low": limit(Case(0.75), "used"), "store_low": limit(Case(0.75), "store"), "used_high": limit(Case(1.14), "used"),
      "store_high": limit(Case(1.14), "store"), "used_full": limit(Case(1.0), "used"), "store_full": limit(Case(1.0), "store"),
      "slip_full": limit(Case(1.0), "slip"), "ox_full": limit(Case(1.0), "oxidised"), "X_full": limit(Case(1.0), "conversion"),
      "time_low": T50[Case(0.75)], "time_high": T50[Case(1.14)], "peak_low": limit(Case(0.75), "peak"), "peak_high": limit(Case(1.14), "peak")}
B["time_spread"] = max(T50.values()) / min(T50.values()) - 1
B["n2o_share"] = GRID[48][2].n2o_out / GRID[48][2].used
print("filled at 200 C with 400 ppm NO, dosing stopped, 1 K/s to 400 C; mol per m3 of monolith, limit of fine cells")
print("  dose   store    used    slip  oxidised | NO breaks through (s)   NH3 peak (ppm)")
for c in [Case(0.6)] + sorted(MAIN + [Case(1.14)], key=lambda q: q.dose):
    v = [limit(c, k) for k in ("store", "used", "slip", "oxidised", "peak")]
    print(f"  {c.dose:4.2f}{v[0]:8.1f}{v[1]:8.1f}{max(v[2], 0):8.1f}{v[3]:9.1f}  |" + (f"{T50[c]:14.0f}" if c in T50 else f"{'-':>14}") + f"{v[4]:20.0f}")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for c, color in ((Case(0.75), "C0"), (Case(1.0), "C1"), (Case(1.14), "C3")):
    r = CACHE[c, (48, 3)]
    ax[0].plot(r.t, r.no, color=color, label=f"store {r.store:.0f} mol/m³")
    ax[1].plot(r.t, r.nh3, color=color, label=f"store {r.store:.0f} mol/m³")
ax[0].axhline(200, color="0.6", lw=0.8, ls=":")
ax[0].set(xlabel="time after the dosing stops, s", ylabel="NO leaving, ppm", xlim=(0, 420), title="The catalyst is empty after about the same time")
ax[1].set(xlabel="time after the dosing stops, s", ylabel="NH$_3$ leaving, ppm", xlim=(0, 420), title="A larger store leaves at a higher concentration")
ax[0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**The ceiling.** With <<a:.1f>> mol/m³ at the start <<b:.1f>> remove NO; with <<c:.1f>> it is <<d:.1f>>. Of each further mol "
    "stored <<e:.2f>> mol slips. At a dose of 1 the store is <<f:.1f>>: <<g:.1f>> used, <<h:.1f>> slip, <<i:.1f>> oxidised. "
    "Below the ceiling it is different: at a dose of 0.6 nearly the whole store of <<j:.1f>> is used (<<k:.1f>>).\n\n"
    "**Why.** NO is removed as long as there is ammonia on the catalyst. The NO leaving passes half of the feed after "
    "<<t1:.0f>> s with the small store and after <<t2:.0f>> s with the large one, while the peak of ammonia rises from "
    "<<p1:.0f>> to <<p2:.0f>> ppm. The NO that arrives in that time, <<n:.1f>> mol/m³ at a dose of 1, is close to the used amount.\n\n"
    "Per mol of NO removed, <<q:.3f>> mol of N$_2$O leaves.",
    a=B["store_low"], b=B["used_low"], c=B["store_high"], d=B["used_high"], e=B["c6_slope"], f=B["store_full"], g=B["used_full"],
    h=B["slip_full"], i=B["ox_full"], j=limit(Case(0.6), "store"), k=limit(Case(0.6), "used"), t1=B["time_low"], t2=B["time_high"],
    p1=B["peak_low"], p2=B["peak_high"], n=T50[Case(1.0)] * BED.flow * 4e-4, q=B["n2o_share"])

# %% [markdown]
# **The same result by hand, for fast rates.** Let all rates be fast and leave out film and pores. Then NH$_3$ and NO
# cannot exist side by side: behind a front the catalyst is empty ($S = 0$) and the gas carries NO; ahead of it the store
# $S$ is in equilibrium with its gas, $y_{eq}(S, T)$, and there is no NO. Three steps give the used amount.
#
# 1. Ahead of the front $\partial S/\partial t + F\,\partial y_{eq}/\partial z = 0$. The whole bed has one temperature,
#    so each value $S$ travels unchanged from the inlet at the speed $F\,\partial y_{eq}/\partial S$. The store is spread
#    evenly at the start, and the isotherm is concave, so larger values travel faster. A large store is a fan of such
#    values, and the fan is the same whatever the store at the start.
# 2. Follow the value $S$ that meets the front just at the outlet, at time $t_e$. Along its path the balance is: its own
#    $S$, minus the ammonia that the gas carried past it, is what the front has met: $S - F\int_0^{t_e} y_{eq}(S,T)\,dt$.
# 3. The front takes in the NO fed, $F y_{NO}t_e$. So
#
# $$\text{used} = F\,y_{NO}\,t_e = \max_{S\le S_0}\Big[S - F\int_0^{t_e} y_{eq}(S,T(t))\,dt\Big].$$
#
# The maximum lies at the **critical store**. If the store at the start, $S_0$, is larger, $S_0$ drops out of the equation:
# the used amount is exactly flat. At constant temperature, with one Langmuir site of capacity $Q$ and equilibrium
# constant $K$, the maximum gives $\text{used} = Q\,\theta^2$ with $\theta = r/(1+r)$ and $r = \sqrt{K y_{NO}}$. No number
# is fitted.

# %%
FRONT = M.front_theory()
SITE1 = replace(KIN, alpha=0.0, psi2=1e-9, psi3=1e-9)
FAST = [Case(start="even", store=s, bed=replace(BED, sherwood=3e3, d_eff=5e-3),
             kin=replace(KIN, A6=100 * KIN.A6, A3f=100 * KIN.A3f, A3b=100 * KIN.A3b, A4=0.0, A5=0.0, A7=0.0, A8f=0.0, A10=0.0)) for s in (45.0, 90.0)]
_t = time.time()
FAST_USED = col(solve(FAST, 120, 1, n_ramp=320, n_hold=30, hold=300.0, euler=True), "used")
PRINTED_EVEN = col(solve([Case(start="even", store=s) for s in (45.0, 90.0)], 24, 2), "used")
TIMES["fast rates"] = time.time() - _t
_lang = [M.langmuir_front(n, 673.15, SITE1) for n in (200, 400, 800)]
_num = [M.front_theory(n, rate=1e6, kin=SITE1).used for n in (200, 400, 800)]
B |= {"front_used": FRONT.used, "front_critical": FRONT.critical, "front_langmuir": max(abs(a / b - 1) for a, b in zip(_num, _lang)),
      "fast_gap": max(abs(FAST_USED / FRONT.used - 1)), "front_low20": M.front_theory(store=20.0).used, "front_low30": M.front_theory(store=30.0).used}
print("one Langmuir site at 400 C, 200 / 400 / 800 ppm NO: closed form " + ", ".join(f"{x:.3f}" for x in _lang) + "; the formula solved numerically "
      + ", ".join(f"{x:.3f}" for x in _num))
say("For the isotherm of the paper, 400 ppm NO and 1 K/s the front gives <<a:.1f>> mol/m³ and a critical store of <<b:.0f>>; below "
    "it the used amount follows the store (<<c:.1f>> of 20, <<d:.1f>> of 30). `Channel` with fast rates (k6 and S3 times 100, no film, no "
    "oxidation, 120 cells) gives <<e:.1f>> and <<f:.1f>> for even stores of 45 and 90, and with the printed rates <<g:.1f>> and <<h:.1f>>. So the front "
    "explains why the amount is flat.",
    a=FRONT.used, b=FRONT.critical, c=B["front_low20"], d=B["front_low30"], e=FAST_USED[0], f=FAST_USED[1], g=PRINTED_EVEN[0], h=PRINTED_EVEN[1])

# %%
CAUSES = {"film and pores left out": with_bed(sherwood=3e3, d_eff=5e-3), "S3 exchange 100 times as fast": with_kin(A3f=100 * KIN.A3f, A3b=100 * KIN.A3b),
          "r6 100 times as fast": with_kin(A6=100 * KIN.A6), "no oxidation by O2": with_kin(A4=0.0, A5=0.0)}
_t = time.time()
EVEN = Case(start="even", store=90.0)          # the same store whatever the term: the filling by steady dosing would change with r6
_base, *_each = solve([f(EVEN) for f in (lambda c: c, *list(CAUSES.values())[:2], CAUSES["no oxidation by O2"])], 24, 2)    # r6 alone: its own group, so that no other run shares its time steps
_each.insert(2, solve([CAUSES["r6 100 times as fast"](EVEN)], 24, 2)[0])
TIMES["causes"] = time.time() - _t
GAIN = {k: _base.used - r.used for k, r in zip(CAUSES, _each)}      # what the term adds to the used amount of the printed rates
print(f"used amount from an even store of {EVEN.store:.0f} on 24 cells with the printed rates {_base.used:.2f}; one term of the paper changed at a time:")
for (k, r), g in zip(zip(CAUSES, _each), GAIN.values()):
    print(f"  {k:<34}{r.used:8.2f}   the term adds {g:+.2f}   (time steps made with implicit Euler: {r.replaced})")
_g = list(GAIN.values())
say("The step from <<f:.0f>> to about <<u:.0f>> has several parts. From an even store of <<s:.0f>> the printed rates give <<b:.1f>> on 24 cells; "
    "leaving out film and pores lowers this by <<ga:.1f>>, making the exchange at S3 100 times as fast by <<gb:.1f>>, making r6 100 times as fast by <<gc:.1f>>, and leaving out oxidation "
    "raises it by <<gd:.1f>>. Each term is changed alone; all taken out together, as above, the amount is <<v:.1f>> (120 cells).",
    f=FRONT.used, u=B["used_full"], s=EVEN.store, b=_base.used, ga=_g[0], gb=_g[1], gc=_g[2], gd=-_g[3], v=FAST_USED[1])

# %% [markdown]
# ### R4. Each NO level, ramp rate and flow has its own ceiling
#
# In this map (24 cells, two layers) **ceiling** means the used amount when the catalyst was filled at a dose of 1.

# %%
_t = time.time()
COND = {"400 ppm, 1 K/s": {}, "400 ppm, 0.25 K/s": dict(rate=0.25), "400 ppm, 0.5 K/s": dict(rate=0.5), "400 ppm, 2 K/s": dict(rate=2.0),
        "400 ppm, 5 K/s": dict(rate=5.0), "200 ppm, 1 K/s": dict(no=200.0), "800 ppm, 1 K/s": dict(no=800.0), "400 ppm, 1 K/s, twice the flow": dict(flow=2.0)}
MAP_DOSES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 2.0, 6.0)
_all = [Case(d, **k) for k in COND.values() for d in MAP_DOSES]
_res = solve(_all, 24, 2)
MAP = {k: _res[i * len(MAP_DOSES):(i + 1) * len(MAP_DOSES)] for i, k in enumerate(COND)}
TIMES["map"] = time.time() - _t


def ceiling_numbers(rs, doses=MAP_DOSES):
    """Ceiling, its growth up to a dose of 6, and the share used of a store of two thirds of the ceiling."""
    top = rs[doses.index(1.0)].used
    out = {"ceiling": top}
    if 6.0 in doses:
        out["rise"] = rs[doses.index(6.0)].used / top - 1
    if 0.3 in doses:
        s = 2 / 3 * top
        out["share"] = float(PchipInterpolator(col(rs, "store"), col(rs, "used"))(s)) / s
    return out


CEIL = {k: ceiling_numbers(rs) for k, rs in MAP.items()}
FT = {k: M.front_theory(no=q.get("no", 400.0), rate=q.get("rate", 1.0), flow=q.get("flow", 1.0)) for k, q in COND.items()}
assert all(FT[k].used < CEIL[k]["ceiling"] for k in COND)      # stated in Reuse
print("condition                          ceiling | store and used at doses 0.8, 1, 2, 6           | rise to dose 6 | share used at 2/3 of the ceiling | front: used, critical")
for k, rs in MAP.items():
    pairs = "  ".join(f"{r.store:5.0f} {r.used:5.1f}" for r in rs[5:])
    print(f"{k:<34}{CEIL[k]['ceiling']:8.1f} | {pairs} |{CEIL[k]['rise']:10.3f}      |{CEIL[k]['share']:16.3f}{'':18}|{FT[k].used:7.1f}{FT[k].critical:7.0f}")
_n = [f"ceil_{k}" for k in ("400_1", "400_025", "400_05", "400_2", "400_5", "200_1", "800_1", "flow2")]
CEIL_NAME = dict(zip(COND, _n))
CEIL_KEPT = [n for n in _n if n not in ("ceil_400_05", "ceil_400_2")]      # the others are printed in R4 only
B |= {CEIL_NAME[k]: v["ceiling"] for k, v in CEIL.items()}
B |= {"c4_rise_max": max(v["rise"] for v in CEIL.values()), "share_min": min(v["share"] for v in CEIL.values()),
      "c4_800_share": MAP["800 ppm, 1 K/s"][4].used / MAP["800 ppm, 1 K/s"][4].store,
      "store_800_07": MAP["800 ppm, 1 K/s"][4].store}

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), sharex=True)
for k, color in zip(list(COND)[1:3] + list(COND)[:1] + list(COND)[3:5], ("#08306b", "#2171b5", "k", "#fb6a4a", "#a50f15")):
    rs = [r for r in MAP[k] if r.store < 125]
    ax[0].plot(col(rs, "store"), col(rs, "used"), "o-", ms=4, color=color, label=k.split(", ")[1])
    ax[1].plot(col(rs, "store"), col(rs, "slip"), "o-", ms=4, color=color, label=k.split(", ")[1])
    ax[0].plot([FT[k].critical, 122], [FT[k].used] * 2, ls=":", lw=1.2, color=color)
ax[0].plot([0, 75], [0, 75], color="0.6", lw=0.8)
ax[0].set(xlabel="store at the start, mol/m³", ylabel="used for NO, mol/m³", ylim=(0, 78), title="400 ppm NO: used (dotted: front, fast rates)")
ax[1].set(xlabel="store at the start, mol/m³", ylabel="slip, mol/m³", title="400 ppm NO: slip")
ax[0].legend(fontsize=8, title="ramp")
fig.tight_layout()
plt.show()

# %%
say("The ceiling runs from <<a:.0f>> mol/m³ at 5 K/s to <<b:.0f>> at 0.25 K/s, and from <<c:.0f>> at 200 ppm to <<d:.0f>> at 800 ppm; at twice the flow it is <<m:.0f>>. Above it the "
    "used amount still creeps up, by at most <<e:.0f>> % from a dose of 1 to a dose of 6 in the eight conditions. Below it the store is used: of a store of "
    "two thirds of the ceiling at least <<f:.0f>> % removes NO. The number 45 is therefore not special: at 800 ppm a store of <<g:.0f>> lies "
    "below the ceiling and <<h:.0f>> % of it is used.",
    a=CEIL["400 ppm, 5 K/s"]["ceiling"], b=CEIL["400 ppm, 0.25 K/s"]["ceiling"], c=CEIL["200 ppm, 1 K/s"]["ceiling"], d=CEIL["800 ppm, 1 K/s"]["ceiling"], m=CEIL["400 ppm, 1 K/s, twice the flow"]["ceiling"],
    e=np.ceil(100 * B["c4_rise_max"]), f=np.floor(100 * B["share_min"]), g=B["store_800_07"], h=100 * B["c4_800_share"])

# %% [markdown]
# ### R5. The price of a small store
#
# The store and the conversion of NO before the ramp both follow from the dose. A small dose avoids the slip and leaves
# more NO in the gas while the catalyst is cool. The limit of 10 ppm for the NH$_3$ peak is CHOSEN.

# %%
print("dose at which the NH3 peak of the ramp is 10 ppm (roots on three grids, then extrapolated)")
print("  cells     dose    store   conversion of NO at 200 C")
for n, r in zip((24, 48, 96), TEN_ROWS):
    print(f"  {n:5d}{r[0]:9.4f}{r[1]:9.2f}{r[2]:12.4f}")
print(f"  limit{TEN[0]:9.4f}{TEN[1]:9.2f}{TEN[2]:12.4f}")
B |= {"c7_dose": TEN[0], "c7_store": TEN[1], "c7_X": TEN[2]}
say("At steady dosing at 200 °C the dose sets the conversion: a dose of <<a:.2f>> gives a conversion of <<b:.2f>>, a store of <<c:.0f>> mol/m³ and a peak of 10 ppm on "
    "the ramp. A dose of 1 gives a conversion of <<d:.2f>>, a store of <<e:.0f>> and a peak of <<f:.0f>> ppm. The choice of 10 ppm matters little: the "
    "peak goes from <<g:.1f>> ppm at a dose of 0.59 to <<h:.0f>> ppm at 0.63 on 96 cells. The used amount needs no fine grid (24 cells: <<i:.1f>> % high); the 10 ppm "
    "peak does, which is why its dose is extrapolated.",
    a=TEN[0], b=TEN[2], c=TEN[1], d=B["X_full"], e=B["store_full"], f=limit(Case(1.0), "peak"), g=GRID[96][1].peak, h=GRID[96][3].peak,
    i=100 * (GRID[24][2].used / B["used_full"] - 1))

# %% [markdown]
# ### R6. What moves the ceiling
#
# One change at a time, on 24 cells with two layers. In a **heat wave** only the inlet gas follows the ramp and the
# catalyst is heated by the gas (heat capacity of the bed $5.4\times10^5$ J/(m³ K), gas 30 J/(mol K), both CHOSEN). In a
# **jump** the inlet gas is at 400 °C from the start: the hard case in use.

# %%
_t = time.time()


CONSTANTS = {"S1 holds 2 kJ/mol more": with_kin(E1b=151e3), "S1 holds 2 kJ/mol less": with_kin(E1b=147e3), "alpha 0.1": with_kin(alpha=0.1),
             "alpha 0.3": with_kin(alpha=0.3), "all site densities x 1.2": sites(1.2), "all site densities x 0.8": sites(0.8),
             "k6 x 0.7": with_kin(A6=0.7 * KIN.A6), "k6 x 1.4": with_kin(A6=1.4 * KIN.A6), "no oxidation by O2": with_kin(A4=0.0, A5=0.0),
             "film coefficient halved": with_bed(sherwood=1.5), "washcoat twice as thick, same sites": with_bed(rho_w=500.0)}
RAMPS = {"end at 280 C": with_case(T_end=280.0), "end at 300 C": with_case(T_end=300.0), "end at 350 C": with_case(T_end=350.0),
         "end at 500 C": with_case(T_end=500.0), "start at 150 C": with_case(T0=150.0), "heat wave": with_case(heating="wave"),
         "heat wave, bed with twice the heat capacity": lambda c: with_bed(c_solid=2 * BED.c_solid)(with_case(heating="wave")(c)),
         "jump of the inlet gas to 400 C": with_case(heating="jump")}
VARY = {"base": lambda c: c, **CONSTANTS, **RAMPS, "flow counted at 25 C": with_bed(flow_T=298.15), "washcoat twice as thick with its sites": washcoat(2.0),
        "dosing not stopped": with_case(dosing_on=True)}
PAIR = (0.8, 1.0)
_r = solve([f(Case(d)) for f in VARY.values() for d in PAIR], 24, 2)
MOVE = {k: _r[2 * i:2 * i + 2] for i, k in enumerate(VARY)}
PLACED = {p: solve([Case(start=p, store=s) for s in (53.7, 75.0)], 24, 2) for p in ("even", "inlet", "outlet")}
TIMES["variations"] = time.time() - _t
print("change                                          store    used    slip |  store    used    slip     (doses 0.8 and 1)")
for k, rs in MOVE.items():
    print(f"  {k:<44}" + " |".join(f"{r.store:7.1f}{r.used:8.1f}{r.slip:8.1f}" for r in rs))
print("the same store placed by hand")
for k, rs in PLACED.items():
    print(f"  {({'even': 'spread evenly', 'inlet': 'at the inlet end', 'outlet': 'at the outlet end'})[k]:<44}" + " |".join(f"{r.store:7.1f}{r.used:8.1f}{r.slip:8.1f}" for r in rs))
_c = np.array([col(MOVE[k], "used") for k in CONSTANTS])
B |= {"r6_min": _c.min(), "r6_max": _c.max(), "r6_wave_1": MOVE["heat wave"][1].used, "r6_jump_08": MOVE["jump of the inlet gas to 400 C"][0].used,
      "r6_jump_1": MOVE["jump of the inlet gas to 400 C"][1].used, "r6_jump_peak": min(r.peak for r in MOVE["jump of the inlet gas to 400 C"]),
      "r6_outlet_min": col(PLACED["outlet"], "used").min(), "r6_outlet_max": col(PLACED["outlet"], "used").max()}
FRONT_TIME = BED.c_solid / (BED.flow * BED.cp_gas)      # s, the heat front crosses the bed


def wave_numbers(even, wave):
    """Gain of a heat wave over even heating at a dose of 1, over the NO fed in half the passage time; spread over 3 doses."""
    u = col(wave, "used")
    return {"c9_ratio": (u[1] - even.used) / (BED.flow * 4e-4 * FRONT_TIME / 2), "c9_spread": (u.max() - u.min()) / u.mean()}


WAVE = [Case(d, heating="wave") for d in (0.8, 1.0, 1.2)]
B |= wave_numbers(MOVE["base"][1], solve(WAVE, 24, 2)) | {"front_time": FRONT_TIME}

# %%
U = {k: [r.used for r in MOVE[k]] for k in VARY}          # used amount at doses 0.8 and 1
say("**The number 35 moves with the constants.** Over the eleven changes of constants and transport above (24 cells, base <<z:.1f>>), the used amount runs from <<a:.0f>> to <<b:.0f>>.\n\n"
    "**The way of heating.** A heat wave gives <<c:.1f>> and <<d:.1f>>, also flat. The gain at a dose of 1 is <<e:.2f>> times the NO fed in half of the <<f:.0f>> s that the heat "
    "front takes to cross the bed: the catalyst is hot that much later on average. A jump of the inlet gas gives <<g:.0f>> at both doses, with ammonia peaks "
    "above <<h:.0f>> ppm. A ramp that ends at 280 °C gives <<i0:.1f>>, at 300 °C <<i1:.1f>>, at 350 °C <<i:.1f>> and at 500 °C <<j:.1f>>; a ramp that starts at 150 °C gives <<s0:.1f>>. "
    "The flow counted at 25 °C instead of 0 °C gives <<f25:.1f>>.\n\n"
    "**Where the ammonia sits.** A store placed at the outlet end by hand gives less, <<k:.0f>> to <<l:.0f>>. Steady dosing does "
    "not make such a store: the ammonia in the gas, and with it the store, falls from the inlet to the outlet.\n\n"
    "**Another catalyst.** The site densities are per m³ of monolith and do not follow the coating. At a dose of 1, twice the washcoat with the same sites uses <<w1:.0f>> of a store of <<ws1:.0f>>; "
    "twice the washcoat with its sites (the coating and the three site densities) uses <<w2:.0f>> of <<ws2:.0f>>.\n\n"
    "**Dosing left on.** The slip during ramp and hold is then <<m:.0f>> instead of <<n:.0f>> mol/m³ at a dose of 1.\n\n"
    "**In practice, in this model and for these conditions:** the part of a store above the ceiling of the ramp to be expected is hardly a reserve against NO: most of it slips. "
    "The ceiling is lower when hot gas arrives at once (<<g:.0f>>) and when the store sits at the outlet end (<<k:.0f>> to <<l:.0f>>), see the rows above.",
    z=MOVE["base"][1].used, a=np.floor(B["r6_min"]), b=np.ceil(B["r6_max"]), c=U["heat wave"][0], d=B["r6_wave_1"], e=B["c9_ratio"], f=FRONT_TIME, g=B["r6_jump_1"],
    h=100 * np.floor(B["r6_jump_peak"] / 100), i0=U["end at 280 C"][1], i1=U["end at 300 C"][1], i=U["end at 350 C"][1], j=U["end at 500 C"][1], s0=U["start at 150 C"][1],
    f25=U["flow counted at 25 C"][1], k=np.floor(B["r6_outlet_min"]), l=np.ceil(B["r6_outlet_max"]), m=MOVE["dosing not stopped"][1].slip, n=MOVE["base"][1].slip,
    w1=U["washcoat twice as thick, same sites"][1], ws1=MOVE["washcoat twice as thick, same sites"][1].store, w2=U["washcoat twice as thick with its sites"][1],
    ws2=MOVE["washcoat twice as thick with its sites"][1].store)

# %% [markdown]
# ### R7. What the paper's run says about it, and a rival set of constants (DIGITISED)
#
# The run of Fig. 11 kept the dosing on and heated in steps. The ammonia that leaves at each step can be compared: with
# the measured line, with the authors' drawn line, and with this page. The steps from 208 to 258, 258 to 308 and 308 to
# 358 °C lie in the range of temperature that the ramp of this page passes.
#
# The model gives off less there than was measured. Would the message change with constants that give off more? The
# makers of this page refitted **eleven constants** to the measured NH$_3$ and NO lines of Fig. 11 up to 284 min, outside
# the notebook; they are typed in as `REFITTED`. The notebook runs them forward and fits nothing.

# %%
_t = time.time()
TM, GAS, _ = M.step_run([(KIN, BED), (M.REFITTED, BED)], STEPS.T_plateau_C, STEPS.mid_time_of_rise_to_this_plateau_min[1:].to_numpy(), 284.0)
TIMES["Fig. 11 run"] = time.time() - _t
WINDOWS = list(zip(RELEASE.window_start_min, RELEASE.window_end_min))


def left_in(window, t, y, flow=BED.flow):
    """Ammonia that leaves in a time window (min), mol/m3."""
    g = np.linspace(*window, 3001)
    return float(np.trapezoid(np.interp(g, t, y), g)) * 60e-6 * flow


def release_numbers(t, gas, tag):
    """Release at the two steps for one simulated run."""
    return {f"{tag}_208": left_in(WINDOWS[4], t, gas[:, 0]), f"{tag}_258": left_in(WINDOWS[5], t, gas[:, 0])}


B |= release_numbers(TM, GAS[0], "rel_page") | release_numbers(TM, GAS[1], "rel_refit")
print("ammonia leaving during a step, mol/m3 (dosing on)")
print("  step, C            measured   drawn   this page   refitted constants")
for i, r in enumerate(RELEASE.itertuples()):
    print(f"  {r.T_before_C:5.0f} to {r.T_after_C:3.0f}{r.NH3_out_measured:13.1f}{r.NH3_out_drawn:9.1f}{left_in(WINDOWS[i], TM, GAS[0, :, 0]):10.1f}{left_in(WINDOWS[i], TM, GAS[1, :, 0]):15.1f}")
_g = np.arange(3.0, 284.0, 0.5)
RMS11 = {k: [rmse(np.interp(_g, TM, GAS[i, :, j]), line(CURVE[s], "measured", _g)) for j, s in enumerate(("NH3", "NO"))] for i, k in enumerate(("printed", "refitted"))}
RMS11["drawn"] = [rmse(line(CURVE[s], "drawn", _g), line(CURVE[s], "measured", _g)) for s in ("NH3", "NO")]
REFIT8 = rmse(P8_REFIT[:, 0], FIG8B.NH3_measured_ppm)
B |= {"refit_fig8b": REFIT8, "page_fig8b": B["fig8b_measured"]}


def measured_over_drawn(offset, i):
    """Measured release over drawn release at step ``i`` when the measured line is read ``offset`` ppm too high."""
    g = np.linspace(*WINDOWS[i], 1501)
    low = np.maximum(line(CURVE["NH3"], "measured", g) - offset, 0)
    return left_in(WINDOWS[i], g, low) / left_in(WINDOWS[i], g, line(CURVE["NH3"], "drawn", g))


B |= {"c11_ratio_208": measured_over_drawn(0.0, 4), "c11_ratio_258": measured_over_drawn(0.0, 5)}
FLIP = [find_roots(lambda o, i=i: measured_over_drawn(o, i) - 1.2, 0.0, 60.0)["roots"] for i in (4, 5)]
assert [len(f) for f in FLIP] == [1, 1]
RIVAL_DOSES = (0.8, 1.0, 1.2, 2.0)
_t = time.time()
RIVAL = solve([Case(d, kin=M.REFITTED) for d in RIVAL_DOSES], 24, 2)
SAME = solve([Case(d) for d in RIVAL_DOSES], 24, 2)
TIMES["rival ramps"] = time.time() - _t


def rival_numbers(rs):
    u = col(rs, "used")
    return {"rival_spread": (u.max() - u.min()) / u.mean(), "rival_gap": max(abs(u / col(SAME, "used") - 1)), "rival_used": u[1]}


B |= rival_numbers(RIVAL)
print("rms against the measured lines, 3 to 284 min, ppm (NH3, NO): " + "; ".join(f"{k} {v[0]:.1f}, {v[1]:.1f}" for k, v in RMS11.items()))
print("rms against the measured line of Fig. 8b, ppm: " + f"printed {B['page_fig8b']:.1f}, refitted {REFIT8:.1f}")
print("ramp at 1 K/s, 24 cells, used amount at stores: printed " + ", ".join(f"{r.used:.1f} ({r.store:.0f})" for r in SAME)
      + "; refitted " + ", ".join(f"{r.used:.1f} ({r.store:.0f})" for r in RIVAL))

print("steps left out of the scores of R1, NO leaving in ppm at the middle of the plateau: steady state of the page | transient run of the page | drawn")
for i in np.flatnonzero(~USE):
    r = PLAT.iloc[i]
    print(f"  {r.T_C:5.1f} C{P11[0, i, 1]:30.1f}{np.interp((r.window_start_min + r.window_end_min) / 2, TM, GAS[0, :, 1]):26.1f}{r.fig11a_NO_drawn:10.1f}")
ERR = float(re.search(r"is ([\d.]+) mol/m3", load_meta("olsson2015-fig11b-release.csv", page=PAGE)["acquisition"]["estimated_error"]).group(1))   # reading error of a release, mol/m3
REL_PAGE = np.array([left_in(w, TM, GAS[0, :, 0]) for w in WINDOWS])
EXCESS = RELEASE.NH3_out_measured.to_numpy() - REL_PAGE
IN_RANGE = [i for i, r in enumerate(RELEASE.itertuples()) if r.T_before_C >= 207 and r.T_after_C <= 358]
assert len(IN_RANGE) == 3 and all(EXCESS[IN_RANGE] > ERR)       # stated in the text: all three steps of the range of the ramp


def level_numbers(i, last=8.0):
    """Measured and drawn NH3 line at step ``i``: mean level in the last ``last`` min, release above that level (mol/m3)."""
    a, b = WINDOWS[i]
    g = np.linspace(a, b, 3001)
    out = {}
    for w in ("measured", "drawn"):
        y = line(CURVE["NH3"], w, g)
        lvl = y[g > b - last].mean()
        out[w] = (lvl, left_in((a, b), g, y - lvl), left_in((a, b), g, y))
    return out


LEVEL = level_numbers(4)
_share = ((LEVEL["measured"][2] - LEVEL["measured"][1]) - (LEVEL["drawn"][2] - LEVEL["drawn"][1])) / (LEVEL["measured"][2] - LEVEL["drawn"][2])
assert _share > 0.5 and LEVEL["measured"][1] / LEVEL["drawn"][1] < 1.2       # "most of the excess", "under the 1.2 of the verdict"

fig, ax = plt.subplots(figsize=(8.6, 3.9))
_w = np.linspace(180, 260, 1601)
for y, fmt, lab in ((line(CURVE["NH3"], "measured", _w), dict(color="C1", lw=2), "measured"), (line(CURVE["NH3"], "drawn", _w), dict(color="C0", lw=1.2, ls=":"), "drawn by the authors"),
                    (np.interp(_w, TM, GAS[0, :, 0]), dict(color="k", lw=1.2), "this page, printed constants"), (np.interp(_w, TM, GAS[1, :, 0]), dict(color="0.5", lw=1.2, ls="--"), "this page, refitted constants")):
    ax.plot(_w, y, label=lab, **fmt)
ax.set(xlabel="time, min", ylabel="NH$_3$ leaving, ppm", title="Fig. 11b: heating steps from 208 to 258 °C and from 258 to 308 °C")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**Measured against this page.** At <<ns:d>> of the <<ms:d>> steps the measured release lies more than the reading error of <<er:.1f>> mol/m³ above this page's, and at all three steps "
    "between 208 and 358 °C. At the third, from 308 to 358 °C, it is <<x:.1f>> mol/m³ against <<y:.1f>> drawn and <<z:.1f>> on this page.\n\n"
    "**Measured against drawn.** At the two steps the measured line gives <<a:.2f>> and <<b:.1f>> times the ammonia of the drawn line. The verdict \"more than 1.2 times\" (CHOSEN) would fall if "
    "the measured line had been read <<c:.1f>> ppm too high at the first step, or <<d:.1f>> ppm at the second; the reading error is about 2 ppm. At the first two steps "
    "of the run, where much ammonia passes unused, the measured line gives <<u:.0f>> and <<v:.0f>> % more than the drawn one.\n\n"
    "**The first step.** In the last 8 min of the step from 208 to 258 °C the measured line stands at <<l1:.1f>> ppm (drawn <<l2:.1f>>). Above that level the release is <<r1:.1f>> measured "
    "against <<r2:.1f>> drawn, a ratio of <<rr:.2f>>, under the 1.2 of the verdict. Most of the excess (<<sh:.0f>> %) is a level of about <<l1:.0f>> ppm that lasts to the end of the step; "
    "the figure does not say whether it is stored ammonia or ammonia of the feed.\n\n"
    "**The rival.** The refitted constants release <<e:.1f>> and <<f:.1f>> mol/m³ at the two steps (measured <<g:.1f>> and <<h:.1f>>, printed constants <<i:.1f>> and <<j:.1f>>). On the ramp of this "
    "page they give a ceiling of <<k:.0f>> to <<l:.0f>> on 24 cells, where the printed constants give <<m:.0f>> to <<n:.0f>>, and it is as flat. They are no better model: on the ammonia oxidation of Fig. 8b "
    "they miss the measured line by <<o:.0f>> ppm rms against <<p:.0f>>, and in Fig. 6 they release half of the ammonia at <<q:.0f>> and <<r:.0f>> °C, where <<s:.0f>> and <<t:.0f>> °C were measured. They serve as a "
    "test of the message, and the message stands with them.",
    a=B["c11_ratio_208"], b=B["c11_ratio_258"], c=FLIP[0][0], d=FLIP[1][0], e=B["rel_refit_208"], f=B["rel_refit_258"],
    g=RELEASE.NH3_out_measured[4], h=RELEASE.NH3_out_measured[5], i=B["rel_page_208"], j=B["rel_page_258"], k=col(RIVAL, "used").min(), l=col(RIVAL, "used").max(),
    m=col(SAME, "used").min(), n=col(SAME, "used").max(), o=REFIT8, p=B["page_fig8b"], q=HALF[1, 0], r=HALF[1, 1], s=HALF_FIG["measured"][0], t=HALF_FIG["measured"][1],
    u=100 * (RELEASE.NH3_out_measured[0] / RELEASE.NH3_out_drawn[0] - 1), v=100 * (RELEASE.NH3_out_measured[1] / RELEASE.NH3_out_drawn[1] - 1),
    ns=int((EXCESS > ERR).sum()), ms=len(RELEASE), er=ERR, x=RELEASE.NH3_out_measured[6], y=RELEASE.NH3_out_drawn[6], z=REL_PAGE[6],
    l1=LEVEL["measured"][0], l2=LEVEL["drawn"][0], r1=LEVEL["measured"][1], r2=LEVEL["drawn"][1], rr=LEVEL["measured"][1] / LEVEL["drawn"][1], sh=100 * _share)

# %% [markdown]
# ## Validation
#
# None of these checks uses the paper's figures. The check values come from another program (cells solved one after
# another, a scheme of second order along the bed, an exact Jacobian). Its rows named `up20_*` use the same upwind cells
# as the page and guard the transcription only; the rows of the ramp are a second route along the bed, with the same
# time scheme. That program was cross-checked against an integrator of scipy.

# %%
_t = time.time()
C1 = Case(1.0)
LEVELS = [CACHE[C1, (n, 3)] for n in (24, 48, 96)]
ORDER = {k: observed_orders(lambda n: getattr(CACHE[C1, (n, 3)], k), (24, 48, 96))["orders"][0] for k in ("used", "slip", "peak", "store")}
WINDOW = (0.85, 1.15)


def in_window(orders):
    """How many orders lie in the window, and the smallest distance of an order to an edge of it."""
    o = np.array(list(orders.values()))
    return int(np.sum((o >= WINDOW[0]) & (o <= WINDOW[1]))), float(np.abs(o[:, None] - np.array(WINDOW)).min())


LIM3 = float(M.richardson(*(r.used for r in LEVELS)))
BASE = MOVE["base"][1]
STEP = {k: solve([C1], 24, 2, n_ramp=a, n_hold=b)[0].used / BASE.used - 1 for k, a, b in (("twice as long", 40, 30), ("half as long", 160, 120))}
TIGHT = solve([C1], 24, 2, tol=1e-9)[0].used
LAYERS = {n: solve([C1], 24, n)[0].used for n in (2, 3, 5)}


def equilibrium_gap(k):
    """Uptake of a clean catalyst from 400 ppm NH3 at 200 C, without reactions, over the store of the equilibrium."""
    q = replace(k, A4=0.0, A5=0.0)
    ch = M.Channel([Case(kin=q)], 6, 2)
    x = ch.steady([473.15], np.array([AMMONIA]))
    psi = np.array([KIN.psi1, KIN.psi2, KIN.psi3])
    return abs(float(ch.store(x)[0]) / float(M.equilibrium_coverages(473.15, KIN, y=4e-4)[0] @ psi) - 1)


B |= {"c10_orders_in": in_window(ORDER)[0], "c10_limit_gap": abs(LIM3 / CHECK.value["used_dose1_1Ks"] - 1), "c10_step": abs(STEP["half as long"]),
      "c10_roundoff": abs(TIGHT - BASE.used) / abs(LEVELS[1].used - LEVELS[2].used), "c10_layers": abs(LAYERS[3] / LAYERS[5] - 1),
      "c12_uptake": equilibrium_gap(KIN), "balance": max(abs(r.gap) for (c, o), r in CACHE.items())}
TIMES["validation"] = time.time() - _t
print("cells along the bed (three layers, dose 1)      24        48        96     order")
for k, o in ORDER.items():
    print(f"  {k:<38}" + "".join(f"{getattr(r, k):10.3f}" for r in LEVELS) + f"{o:9.2f}")
print(f"used amount: limit of the three grids {LIM3:.3f}, check value {CHECK.value['used_dose1_1Ks']:.3f} (second-order scheme)")
print("used amount with time steps " + ", ".join(f"{k}: {v:+.1e} relative" for k, v in STEP.items()))
print(f"time steps that SDIRK2 could not make within the bounds, made with implicit Euler: {max(r.replaced for (c, o), r in CACHE.items() if c.kin == KIN)} in the runs with the printed "
      f"constants, {RIVAL[0].replaced} of 140 in the runs with the refitted ones")
print("used amount on 24 cells with " + ", ".join(f"{n} layers {v:.3f}" for n, v in LAYERS.items()))
say("**Grid.** Orders from three grids, window <<w0:.2f>> to <<w1:.2f>> set before the run: <<n:d>> of <<m:d>> quantities lie inside. The store at the start misses the window (order <<s:.2f>>); its "
    "total change over the three grids is <<c:.2f>> %, so the miss does not reach the results.\n\n"
    "**Uptake.** A clean catalyst takes up the equilibrium store of <<q:.1f>> mol/m³ at 200 °C from 400 ppm to within a relative gap of $10^{-3}$ (here <<g:.0e>>).\n\n"
    "**Identity (holds by construction).** NH$_3$ minus NO is conserved: store at the start = used + slip + oxidised + left, summed with the weights of the time scheme. The largest "
    "residue over all runs is below $10^{-8}$ mol/m³ (here <<r:.0e>>). The tables use the trapezoidal rule over the step values instead, which closes the split to <<z:.2f>> mol/m³ at a dose of 1.",
    w0=WINDOW[0], w1=WINDOW[1], n=B["c10_orders_in"], m=len(ORDER), s=ORDER["store"], c=100 * abs(LEVELS[2].store / LEVELS[0].store - 1),
    q=CHECK.value["store_equilibrium_200C_400ppm"], g=B["c12_uptake"], r=B["balance"], z=abs(BASE.store - BASE.used - BASE.slip - BASE.oxidised - BASE.left))

# %% [markdown]
# ### Reuse on another case
#
# The two functions of the Reuse section, run at another NO level and another ramp rate, and with inputs that they refuse.

# %%
with warnings.catch_warnings(record=True) as _w:
    warnings.simplefilter("always")
    NEW = M.split_store(no=250.0, dose=1.0, rate=0.5)
    NEW_FAST = M.fast_limit(no=250.0, rate=0.5)
print("split_store(no=250, dose=1, rate=0.5):", {k: round(v, 3) for k, v in NEW.items()})
print("fast_limit(no=250, rate=0.5):", {k: round(v, 1) for k, v in NEW_FAST.items()})
print("warning given:", str(_w[0].message))
REFUSED = 0
for _kw in (dict(dose=0.0), dict(dose=-1.0), dict(T_end=150.0), dict(T_end=700.0), dict(T0=50.0), dict(rate=0.0), dict(T_end=230.0, hold=60.0), dict(rate=0.005)):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            M.split_store(**_kw)
        print("accepted:", _kw)
    except ValueError as err:
        REFUSED += 1
        print(f"  {_kw}: {err}")
try:
    M.fast_limit(store=1000.0)
except ValueError as err:
    REFUSED += 1
    print(f"  fast_limit(store=1000): {err}")
assert REFUSED == 9
SMALL = M.fast_limit(store=20.0)
print(f"fast_limit(store=20): used {SMALL['used']:.1f}, critical store {SMALL['critical']:.1f} (that of a store that is not limited: {FRONT.critical:.1f})")
with warnings.catch_warnings(record=True) as _lw:
    warnings.simplefilter("always")
    _low = [M.split_store(flow=0.4, nz=n) for n in (24, 48, 96)]
_euler = [re.match(r"(\d+)", str(w.message)).group(1) for w in _lw if "implicit Euler" in str(w.message)]
print(f"time steps that were made with implicit Euler in the three low-flow runs, and warned about (here {', '.join(_euler) or 'none'})")
LOW = {k: M.richardson(*(x[k] for x in _low)) for k in ("store", "slip", "used")}
LOWGAP = {n: {k: 100 * (x[k] / LOW[k] - 1) for k in ("store", "slip", "used")} for n, x in zip((24, 96), (_low[0], _low[2]))}
say("**Low flow.** At 0.4 of the flow, 24 cells give a store <<a:.0f>> % and a slip <<b:.0f>> % above the limit of fine cells (used <<c:+.0f>> %); `nz=96` gives <<d:.0f>> and <<e:.0f>> % (used <<f:+.0f>> %).",
    a=LOWGAP[24]["store"], b=LOWGAP[24]["slip"], c=LOWGAP[24]["used"], d=LOWGAP[96]["store"], e=LOWGAP[96]["slip"], f=LOWGAP[96]["used"])
B |= {"reuse_used": NEW["used"], "reuse_store": NEW["store"], "reuse_front": NEW_FAST["used"]}

# %% [markdown]
# ### Claims and break table
#
# Every verdict and every number of the message is registered with its check. The thresholds marked "chosen" were set by a
# planning calculation with the values known, apart from the 10 ppm limit, the ramp of 1 K/s and the bound on the breakthrough time, set after the run. Then one defect at a time is put into the model, and the table shows which
# checks fail. The rows run on 24 cells with two layers unless they say otherwise; the first line shows that this grid
# without a defect passes the same verdicts.

# %%
def V(r):
    return dict(rtol=r)


CH = "chosen"
SPEC = [   # (name, kind, options)
    ("c1_nh3", "bound", dict(max=3.0, basis=CH, note="ppm rms, DIGITISED Fig. 11, 10 steps")),
    ("c1_no", "bound", dict(max=3.0, basis=CH, note="ppm rms, DIGITISED Fig. 11, 10 steps")),
    ("c1_n2o", "bound", dict(max=0.3, basis=CH, note="ppm rms, DIGITISED Fig. 11, 10 steps")),
    ("c2_fig10_nh3", "bound", dict(max=4.0, basis=CH, note="ppm rms, DIGITISED Fig. 10, 10 steps")),
    ("c2_fig10_no", "bound", dict(max=4.0, basis=CH, note="ppm rms, DIGITISED Fig. 10, 10 steps")),
    ("c2_fig8b", "bound", dict(max=8.0, basis=CH, note="ppm rms, DIGITISED Fig. 8b, 8 steps")),
    ("c3_gap_49", "bound", dict(max=10.0, basis=CH, note="C, half release against the drawn line, DIGITISED Fig. 6a")),
    ("c3_gap_157", "bound", dict(max=10.0, basis=CH, note="C, half release against the drawn line, DIGITISED Fig. 6b")),
    ("c4_spread", "bound", dict(max=0.10, basis=CH, note="(max - min)/mean of the used amount, stores 45 to 92")),
    ("c4_rise_max", "bound", dict(max=0.10, basis=CH, note="growth of the used amount from dose 1 to 6, largest of 8 conditions; its row moves the 400 ppm case")),
    ("c4_800_share", "bound", dict(min=0.95, basis=CH, note="share used at 800 ppm and dose 0.7, below the ceiling")),
    ("share_min", "bound", dict(min=0.90, basis=CH, note="share used of a store of 2/3 of the ceiling, 8 conditions")),
    ("c5_gap", "bound", dict(max=0.03, basis=CH, note="used amount at dose 1 against the check value")),
    ("c6_slope", "bound", dict(min=0.88, basis=CH, note="mol slip per mol stored")),
    ("time_spread", "bound", dict(max=0.06, basis=CH, note="time of NO breakthrough, longest over shortest of 5 stores, minus 1; set after the run")),
    ("used_low", "value", V(3e-3)), ("used_high", "value", V(3e-3)), ("used_full", "value", V(3e-3)), ("slip_full", "value", V(3e-3)),
    ("store_low", "value", V(3e-3)), ("store_high", "value", V(3e-3)), ("store_full", "value", V(3e-3)), ("X_full", "value", V(3e-3)),
    ("time_low", "value", V(3e-3)), ("time_high", "value", V(3e-3)), ("peak_low", "value", V(1e-2)), ("peak_high", "value", V(1e-2)),
    ("c7_dose", "bound", dict(min=0.60, max=0.64, basis=CH, note="dose with a 10 ppm peak, limit of three grids")),
    ("c7_store", "bound", dict(min=29.5, max=32.0, basis=CH, note="mol/m3, store of that dose")),
    ("c7_X", "value", V(5e-3)),
    ("front_used", "value", V(1e-3)), ("front_critical", "value", V(5e-3)),
    ("front_langmuir", "bound", dict(max=1e-4, basis="tolerance", note="formula solved numerically against the closed form, 3 NO levels")),
    ("fast_gap", "bound", dict(max=0.10, basis=CH, note="Channel with fast rates on 120 cells against the front, stores 45 and 90")),
    *[(n, "value", V(3e-3)) for n in CEIL_KEPT],
    ("r6_min", "value", V(3e-3)), ("r6_max", "value", V(3e-3)), ("r6_wave_1", "value", V(3e-3)), ("r6_jump_1", "value", V(3e-3)),
    ("r6_outlet_min", "value", V(3e-3)), ("r6_outlet_max", "value", V(3e-3)),
    ("c9_ratio", "bound", dict(min=0.85, max=1.15, basis=CH, note="gain of the heat wave over the NO fed in half the passage time")),
    ("c9_spread", "bound", dict(max=0.10, basis=CH, note="(max - min)/mean, heat wave, doses 0.8, 1, 1.2")),
    ("rel_page_208", "value", V(5e-3)), ("rel_page_258", "value", V(2e-2)), ("rel_refit_208", "value", V(5e-3)), ("rel_refit_258", "value", V(2e-2)),
    ("c11_ratio_208", "bound", dict(min=1.2, basis=CH, note="measured over drawn release, 208 to 258 C, DIGITISED Fig. 11b")),
    ("c11_ratio_258", "bound", dict(min=1.2, basis=CH, note="measured over drawn release, 258 to 308 C, DIGITISED Fig. 11b")),
    ("rival_spread", "bound", dict(max=0.05, basis=CH, note="refitted constants, doses 0.8 to 2")),
    ("rival_gap", "bound", dict(max=0.10, basis=CH, note="refitted against printed constants, used amount, doses 0.8 to 2")),
    ("rival_used", "value", V(3e-3)), ("refit_fig8b", "value", V(1e-2)), ("page_fig8b", "value", V(1e-2)),
    ("c10_orders_in", "exact", dict(margin=in_window(ORDER)[1], min_margin=0.02, note="of 4 orders in [0.85, 1.15]; the store misses")),
    ("c10_limit_gap", "bound", dict(max=5e-3, basis=CH, note="used amount, limit of three grids against the check value")),
    ("c10_step", "bound", dict(max=1e-3, basis=CH, note="relative change of the used amount with halved time steps")),
    ("c10_roundoff", "bound", dict(max=1e-2, basis="tolerance", note="change by a 100 times tighter Newton tolerance over the last grid difference")),
    ("c10_layers", "bound", dict(max=5e-3, basis=CH, note="used amount, 3 against 5 layers")),
    ("c12_uptake", "bound", dict(max=1e-3, basis="theory", note="uptake of a clean bed against the equilibrium store")),
    ("balance", "bound", dict(max=1e-8, basis="identity", structural=True, note="NH3 minus NO, mol/m3, every run; no row can move it")),
    ("reuse_used", "value", V(3e-3)), ("reuse_store", "value", V(3e-3)), ("reuse_front", "value", V(1e-3)),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, int(B[name]) if kind == "exact" else float(B[name]), **opt)

# %%
_t = time.time()


def headline(change, wave=False, high=False):
    """Verdicts of the headline with a defect in every run, 24 x 2."""
    rs = solve([change(c) for c in MAIN], 24, 2)
    out = main_numbers(lambda k: col(rs, k))
    try:
        t = [M.breakthrough(r) for r in rs]
        out["time_spread"] = max(t) / min(t) - 1
    except ValueError:         # the catalyst is not emptied: NO does not break through
        pass
    if wave:
        out |= wave_numbers(rs[2], solve([change(c) for c in WAVE], 24, 2))
    if high:
        top = solve([change(Case(6.0))], 24, 2)
        out |= {"c4_rise_max": top[0].used / rs[2].used - 1}
    return out


def ladder(change):
    """The headline values and the 10 ppm dose with a defect, extrapolated from 24 and 48 cells."""
    pair = (0.75, 1.0, 1.14)
    lo, hi = (solve([change(Case(d)) for d in pair], n, 3) for n in (24, 48))
    q = {k: [M.richardson(getattr(a, k), getattr(b, k)) for a, b in zip(lo, hi)] for k in ("used", "store", "slip", "conversion", "peak")}
    t = [M.richardson(M.breakthrough(a), M.breakthrough(b)) for a, b in zip(lo, hi)]
    ten = dose_at_limit((24, 48), change)[1]
    return {"used_low": q["used"][0], "used_full": q["used"][1], "used_high": q["used"][2], "store_low": q["store"][0], "store_full": q["store"][1],
            "store_high": q["store"][2], "slip_full": q["slip"][1], "X_full": q["conversion"][1], "peak_low": q["peak"][0], "peak_high": q["peak"][2],
            "time_low": t[0], "time_high": t[2], "c7_dose": ten[0], "c7_store": ten[1], "c7_X": ten[2],
            "c10_limit_gap": abs(q["used"][1] / CHECK.value["used_dose1_1Ks"] - 1)}


def flow_25(c):
    return with_bed(flow_T=298.15)(c)


def flow_rows():
    """Flow counted at 25 C in the map, the variations, the front and the reuse case."""
    keep = [k for k in COND if CEIL_NAME[k] in CEIL_KEPT]
    ceil = solve([flow_25(Case(1.0, **COND[k])) for k in keep], 24, 2)
    keys = ("heat wave", "jump of the inlet gas to 400 C")
    var = solve([flow_25(VARY[k](Case(1.0))) for k in keys]
                + [flow_25(CONSTANTS[k](Case(d))) for k in CONSTANTS for d in PAIR if k in ("alpha 0.3", "all site densities x 0.8", "all site densities x 1.2", "alpha 0.1")], 24, 2)
    placed = col(solve([flow_25(Case(start="outlet", store=s)) for s in (53.7, 75.0)], 24, 2), "used")
    c = col(var[2:], "used")
    f = M.front_theory(bed=replace(BED, flow_T=298.15))
    new = solve([flow_25(Case(1.0, 0.5, 250.0))], 24, 2)[0]
    return ({CEIL_NAME[k]: r.used for k, r in zip(keep, ceil)} | {"r6_wave_1": var[0].used, "r6_jump_1": var[1].used}
            | {"r6_min": c.min(), "r6_max": c.max(), "r6_outlet_min": placed.min(), "r6_outlet_max": placed.max(),
               "front_used": f.used, "front_critical": f.critical, "reuse_used": new.used, "reuse_store": new.store,
               "reuse_front": M.front_theory(250.0, 0.5, bed=replace(BED, flow_T=298.15)).used})


def oxidation_3(c):
    return replace(c, kin=replace(c.kin, A4=3 * c.kin.A4, A5=3 * c.kin.A5))


def oxidation_rows():
    rs = solve([oxidation_3(Case(d, 5.0)) for d in MAP_DOSES[:7]], 24, 2)
    return headline(oxidation_3) | {"share_min": ceiling_numbers(rs, MAP_DOSES[:7])["share"]}


def coarse_96():
    """The run on 96 cells with 5 steps over the ramp, in the orders only."""
    r = solve([C1], 96, 3, n_ramp=5)[0]
    return {"c10_orders_in": in_window({k: observed_orders(lambda n: getattr(r if n == 96 else CACHE[C1, (n, 3)], k), (24, 48, 96))["orders"][0] for k in ORDER})[0]}


def step_run_hot():
    t, gas, _ = M.step_run([(HOT, BED), (replace(M.REFITTED, E1b=M.REFITTED.E1b + 1e4), BED)], STEPS.T_plateau_C, STEPS.mid_time_of_rise_to_this_plateau_min[1:].to_numpy(), 251.0)
    return release_numbers(t, gas[0], "rel_page") | release_numbers(t, gas[1], "rel_refit")


def stuck(c):
    return with_kin(A1b=0.0)(c)


A0 = SCORES["alpha = 0"]
ROWS = [   # (label, numbers with the defect)
    ("no film and no pore resistance (20 x 5)", lambda: SCORES["no film and no pore resistance"]),
    ("flow counted at 25 C (20 x 5)", lambda: {k: SCORES["flow counted at 25 C"][k] for k in ("c1_nh3", "c1_no")}),
    ("r6 and r7 count single NO (20 x 5)", lambda: SCORES["r6 and r7 count single NO"]),
    ("alpha = 0 (20 x 5)", lambda: A0 | {"c3_gap_49": abs(HALF[2, 0] - HALF_FIG["drawn"][0]), "c3_gap_157": abs(HALF[2, 1] - HALF_FIG["drawn"][1]),
                                 "page_fig8b": rmse(P8_ALPHA0[:, 0], FIG8B.NH3_measured_ppm)}),
    ("S1 holds 10 kJ/mol more", lambda: headline(with_kin(E1b=159e3)) | step_run_hot()
     | {"c3_gap_49": abs(HALF[3, 0] - HALF_FIG["drawn"][0]), "c3_gap_157": abs(HALF[3, 1] - HALF_FIG["drawn"][1])}),
    ("S1 does not desorb", lambda: headline(stuck, wave=True, high=True) | rival_numbers(solve([stuck(Case(d, kin=M.REFITTED)) for d in RIVAL_DOSES], 24, 2))),
    ("the catalyst stays at 200 C", lambda: headline(with_case(T_end=200.0001), high=True)),
    ("flow counted at 25 C (24 x 2)", lambda: headline(flow_25) | flow_rows()),
    ("site densities x 0.8 (24 and 48 cells x 3, extrapolated)", lambda: ladder(sites(0.8))),
    ("S3 left out", lambda: headline(with_kin(A3f=0.0)) | {"c12_uptake": equilibrium_gap(replace(KIN, A3f=0.0))}),
    ("oxidation by O2 three times as fast", oxidation_rows),
    ("800 ppm and dose 0.7 heated at 5 K/s", lambda: {"c4_800_share": (lambda r: r.used / r.store)(solve([Case(0.7, 5.0, 800.0)], 24, 2)[0])}),
    ("closed form at 1.01 times the NO level", lambda: {"front_langmuir": max(abs(a / M.langmuir_front(1.01 * n, 673.15, SITE1) - 1) for a, n in zip(_num, (200, 400, 800)))}),
    ("front compared with the printed rates", lambda: {"fast_gap": max(abs(PRINTED_EVEN / FRONT.used - 1))}),
    ("bed with twice the heat capacity against the single front time", lambda: wave_numbers(MOVE["base"][1], solve([with_bed(c_solid=2 * BED.c_solid)(c) for c in WAVE], 24, 2))),
    ("measured line 10 ppm lower", lambda: {f"c11_ratio_{k}": measured_over_drawn(10.0, i) for k, i in (("208", 4), ("258", 5))}),
    ("measured line 25 ppm lower", lambda: {f"c11_ratio_{k}": measured_over_drawn(25.0, i) for k, i in (("208", 4), ("258", 5))}),
    ("rival with k4 of Table 2", lambda: {"refit_fig8b": rmse(M.plateaus([(replace(M.REFITTED, A4=KIN.A4), BED)], FIG8B.T_C, AMMONIA, X8)[0][0, :, 0], FIG8B.NH3_measured_ppm)}),
    ("5 steps over the ramp on the 96 cells only", coarse_96),
    ("half a layer left out of the film resistance (24 and 48 cells x 3)", lambda: {"c10_limit_gap": abs(M.richardson(*(solve([with_bed(half_cell=0.0)(C1)], n, 3)[0].used for n in (24, 48))) / CHECK.value["used_dose1_1Ks"] - 1)}),
    ("time steps ten times as long", lambda: {"c10_step": abs(solve([C1], 24, 2, n_ramp=8, n_hold=6)[0].used / BASE.used - 1)}),
    ("one Newton step per stage", lambda: {"c10_roundoff": abs(solve([C1], 24, 2, maxfev=1)[0].used - BASE.used) / abs(LEVELS[1].used - LEVELS[2].used)}),
    ("one washcoat layer instead of three", lambda: {"c10_layers": abs(solve([C1], 24, 1)[0].used / LAYERS[5] - 1)}),
]
claims.define_rows([r[0] for r in ROWS])
_kind = {n: (k, o) for n, k, o in SPEC}
_plain = headline(lambda c: c, wave=True, high=True)
_bad = [k for k, v in _plain.items() if not (_kind[k][1].get("min", -np.inf) <= v <= _kind[k][1].get("max", np.inf))]
assert not _bad, _bad
BREAK = {}
for label, numbers in ROWS:
    BREAK[label] = [(n, v) for n, v in numbers().items() if n in claims.metrics and claims.breaks(label, n, v)]
TIMES["break table"] = time.time() - _t

# %%
print("undefected on 24 cells with 2 layers: " + ", ".join(f"{k} {v:.3g}" for k, v in _plain.items()) + "; all pass")
print(f"{'injected defect':<68}{'failed':>6}  examples (claim: value with the defect)")
for k, hit in BREAK.items():
    print(f"{k:<68}{len(hit):6d}  " + "; ".join(f"{n}: {v:.3g}" for n, v in hit[:3]))
_open = sorted(n for n, k, o in SPEC if not o.get("structural") and not any(n == m for hit in BREAK.values() for m, _ in hit))
print(f"\n{len(ROWS)} rows, {len(SPEC)} claims; claims that no row fails: {', '.join(_open) or 'none but the identity'}")
print(f"margins of the two tightest verdicts: slope of the slip {B['c6_slope']:.3f} against 0.88, with oxidation three times as fast "
      f"{dict(BREAK['oxidation by O2 three times as fast'])['c6_slope']:.3f}; "
      f"measured over drawn release at the first step {B['c11_ratio_208']:.2f} against 1.2, reached when the measured line is {FLIP[0][0]:.1f} ppm lower")
for _lit, _name in (("35", "used_full"), ("34", "used_low"), ("35", "used_high"), ("45", "store_low"), ("90", "store_high")):
    claims.says(_lit, _name)
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the 35 mol/m³ is measured, or that it holds for another catalyst, another NO
# level, flow, start or end temperature, for NO$_2$ or hydrocarbons in the gas, or for a store that sits at the outlet
# end. It is per m³ of this monolith (847 mg of coating in 6.9 cm³) at 30,300 1/h. Agreement with the figures does not test the model
# independently, since many of the constants were tuned to them. The slip of this page is no bound on the real one.

# %% [markdown]
# ## What pymrm adds
#
# pymrm carries the transient channel with its resolved washcoat: three gas species and four coverages in one Newton
# system per time stage, with `construct_convflux_upwind`, `construct_grad_int`, `construct_div`, `NumJac` and `newton`.
# It is not needed for the message: the program behind the check values uses numpy and scipy and gives the same numbers.
# It saves the assembly and makes film, layers and constants one-line changes.
#
# What the page adds to the two papers read is the run with the dosing stopped and NO in the gas, the ceiling with its conditions, the front
# formula for fast rates applied to this isotherm, and the test with refitted constants. No search for earlier uses of
# such a formula for SCR was made.

# %% [markdown]
# ## Reuse
#
# - **What becomes of a store:** `split_store(no, dose, rate, T0, T_end, bed, kin, flow)` in `model.py` returns the store, the used, slipped and oxidised
#   ammonia, the peak and the conversion before the ramp. The run above uses it at 250 ppm NO and 0.5 K/s. `no` is in ppm,
#   `dose` is NH3 per NO, `rate` in K/s, `T0` and `T_end` in °C, and `flow` is a multiple of the flow of `bed` (1 is the 30,300 1/h of the paper), not mol/(m³ s). It uses 24 cells: good to about
#   3 % for the used amount from 0.4 of the flow upwards. At 0.4 the store and the slip are already too high (the low-flow case above prints the numbers; `nz=96` helps). It is not meant for a lower
#   flow: there even `nz=96` gives too much slip and too high a peak. A peak near 10 ppm needs the extrapolation of R5.
# - **A quick estimate:** `fast_limit(no, rate, T0, T_end, store, bed, kin, flow)` returns the used amount and the critical store for fast rates in a fraction
#   of a second. It needs the isotherm only. Left out, `store` is taken as larger than the critical one; pass the real store when it is smaller, or the result is too high. In the eight conditions of R4 it lies below the ceiling of the full model; use it for trends. It leaves out oxidation, so at a low flow, where oxidation takes much of the store, it is too high.
# - **Another catalyst:** put its rate constants and site densities in `Kinetics` and its size, coating and flow in `Monolith`. The site densities are per m³ of monolith
#   and do not follow `coating`: twice the washcoat needs twice `psi1`, `psi2` and `psi3`. `washcoat=2.0` of `split_store`, or `scaled_washcoat`, scales the coating and the three
#   site densities together (R6). The rates have the form of Table 1; other reactions go in `reaction_rates` and `production`.
# - **Refusals and warnings.** Both functions stop on a dose, rate, flow or NO level that is not positive, on an end temperature that is not above the
#   start, and outside 100 to 600 °C, the range of the SCR run of the paper. `fast_limit` also stops on a store that the sites cannot hold. `split_store` also stops when the run ends before the
#   catalyst is empty and when the solver stops (rates from 0.02 to 100 K/s were run), and warns outside that range and when time steps had to be made with
#   implicit Euler. Both warn when the feed is not the 400 ppm of the paper.
# - **What the page does not know:** another catalyst, NO$_2$ or hydrocarbons in the gas, ageing, another water content, and a catalyst in a vehicle, where the temperature,
#   the flow and the NO level change together.
# - **Related pages:** `I1.2` (a converter that heats up), `I1.3` (film and radial resistance in a monolith channel), `I1.9` (a sorbent filled to equilibrium),
#   `D3.11` (a front driven by the heat of reaction).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

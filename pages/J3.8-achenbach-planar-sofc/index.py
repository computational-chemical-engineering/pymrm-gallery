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
# title: "Achenbach (1994): a planar solid oxide fuel cell with internal reforming in cross-, co- and counter-flow"
# description: "Achenbach's adiabatic planar solid oxide fuel cell with methane reforming, rebuilt as three coupled temperature fields under one voltage. With an ohmic law read from the paper's cross-flow maps, the rebuilt cell gives at 300 mA/cm² the voltage order of the paper's table and the most even current in co-flow for all 14 tested combinations of the inputs that the paper does not print; the co- and counter-flow rows agree within 5 mV, 5 °C and 10 % of the current spread for only 4 of them."
# categories: [sec:J, struct:S6, struct:S7, struct:S10, tier:T1, data:tier6]
# date: 2026-12-22
# ---
#
# # Achenbach (1994): a planar solid oxide fuel cell with internal reforming in cross-, co- and counter-flow
#
# **Catalog ID:** `J3.8` · **Structures:** `S6`, `S7`, `S10` · **Tier:** T1
#
# Achenbach simulates a planar solid oxide fuel cell that reforms methane inside its fuel channel, and compares
# three arrangements of the fuel and air streams (air across, along or against the fuel) at 300 mA/cm². The
# paper prints its rate laws and a table of results, but no ohmic resistance, no heat transfer coefficients of
# the channels and no effective in-plane conductivity, so the table cannot be recomputed from the paper alone.
# **With an ohmic law read from the paper's cross-flow maps, the rebuilt cell gives the voltage order of the
# table (counter-, cross-, co-flow) and the most even current in co-flow for all 14 tested combinations of the
# other missing inputs (heat transfer coefficients, in-plane conduction, and the area on which the reforming
# rate acts).** The co- and counter-flow rows agree within 5 mV, 5 °C and 10 % of the current spread for only 4
# <!-- claim: s_inside --> of them. With the page's base inputs the printed largest temperature gradient of co-flow
# is not met; in counter-flow the result depends on the length over which a gradient is taken, which the paper does
# not print.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.8-achenbach-planar-sofc"  # equals the page directory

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
# Imports. pymrm (in model.py and studies.py): the operators, NumJac, newton, continuation and checks.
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
import studies as S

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
# A planar cell is a sandwich of cathode, electrolyte and anode between two gas channels. Fuel flows along one
# side and air along the other. At about 900 °C the anode also reforms methane. Reforming takes up heat near the
# fuel inlet, the electrochemical oxidation releases heat further on, and the air carries the surplus away. The
# local resistance falls steeply with temperature, so the temperature field decides where the current flows, and
# the current decides the temperature field. One voltage holds over the whole cell.
#
# The direction of the air relative to the fuel therefore matters. At 300 mA/cm² the paper finds the highest voltage for
# counter-flow, the most even current for co-flow and the steepest temperature gradient for cross-flow
# (discussion on p. 340 and Table 2 on p. 342).

# %% [markdown]
# ## The published model
#
# **Reactions (Eqs. 1 to 6, pp. 334, 335).** Hydrogen and carbon monoxide are oxidised at the anode, methane is
# reformed by steam with a finite rate, and the shift reaction is always at equilibrium.
#
# **Kinetics (Eqs. 9 to 12, pp. 335, 336).** In the electrode laws $m = 0.25$ and the pressures are relative to $p^0$; the reforming law uses methane partial pressure in bar,
#
# $$\frac1{R_c} = \frac{4F}{RT}k_c\Big(\frac{p_{O_2}}{p^0}\Big)^m e^{-E_c/RT},\qquad
#   \frac1{R_{A,i}} = \frac{2F}{RT}k_{A,i}\Big(\frac{p_i}{p^0}\Big)^m e^{-E_A/RT}\ (i = H_2, CO),\qquad
#   \dot r_{CH_4} = k_{CH_4}\,p_{CH_4}\,e^{-E_{CH_4}/RT}.$$
#
# The paper warns about the electrode data: "The evaluation of the data is based on assumptions and therefore they cannot be
# considered as reliable experimental results" (p. 335).
#
# **Voltage (Eqs. 14 to 17, p. 336).** The open-circuit potential is
# $U^0 = U^\infty - (RT/2F)\ln[p_{H_2O}/(p_{H_2}p_{O_2}^{1/2})]$, the same for both fuels. The total current passes the
# cathode and the ohmic resistance and splits over two parallel anode paths, so
# $j = (U^0 - U)/(R_{OHM} + R_c + R_A)$ with $1/R_A = 1/R_{A,H_2} + 1/R_{A,CO}$.
#
# **Balances (Eqs. 18 to 21, pp. 336, 337).** Species along each channel; fuel and air temperature with heat transfer
# from the solid, reaction products entering at the solid temperature and educts leaving at the gas temperature;
# and conduction in the solid, which receives all reaction enthalpies minus the electric power.
#
# **Written for this page.** With $c$ the methane flux, $e$ the oxidised fuel in hydrogen equivalents, $o$ the
# oxygen flux, all per metre of active cell width transverse to the respective flow, let $x$ run along the fuel and $s$ along the air:
#
# $$\frac{\partial c}{\partial x} = -r,\quad \frac{\partial e}{\partial x} = \frac{j}{2F},\quad
#   \frac{\partial o}{\partial s} = -\frac{j}{4F},\quad
#   \frac{\partial H_f}{\partial x} = Q_f + r_{sh}\,\Delta h_{sh},\quad \frac{\partial H_a}{\partial s} = Q_a,$$
#
# $$\ell\,\nabla^2T_s - \frac{\partial H_f}{\partial x} - \frac{\partial H_a}{\partial s} - Uj = 0,\qquad
#   \frac1A\int j\,dA = 300\ \mathrm{mA/cm^2}.$$
#
# $H$ is an enthalpy flux including formation, so the solid row is the total balance and needs no separate
# reaction heat; $\ell$ is the in-plane conductivity times the cell thickness, in W/K. The last equation fixes $U$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $c, e, T_f, o, T_a, T_s$ | the six fields, last axis of `u` | `Cell.physical` |
# | $U$ | cell voltage, one unknown for the whole cell | last entry of `x` |
# | $R_{OHM}$ | ohmic resistance, not printed | `R_ohmic` |
# | $f_r$ | effective area multiplier on the Eq. 12 reforming rate | `Config.f_r` |
# | $a_f, a_a$ | heat transfer coefficients per cell area, not printed | `Config.a_f`, `Config.a_a` |
# | $\ell$ | in-plane conduction number, not printed | `Config.ld` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** the constants of Eqs. 9 to 12; a cell of 130 mm × 130 mm with 100 mm × 100 mm active area and a
# 15 mm frame (p. 337); inlets at 900 °C and 1 bar; 300 mA/cm²; and the streams of Table 1 (p. 340).
#
# **Not printed:** any value or law of the ohmic resistance; the heat transfer coefficients of the channels; the channel
# heights; the effective conductivity in the plane (Eq. 21 has one for each coordinate, without values; p. 341 prints a
# conductivity of 2 W/(m K) for the ceramic design, see R6); the area to which the reforming rate refers; the grid; the source of the
# thermodynamic data; the temperature (solid or gas) at which the rate laws are evaluated. The paper sends the
# reader to a report for details (Rechenauer and Achenbach 1993, its reference 15), which was not consulted.
#
# **READ OFF the paper's cross-flow figures by the page:** the ohmic law (R2) and the area factor $f_r$ (R3).
#
# **SET on the cross-flow row of Table 2:** $\ell$ = 0.006 W/K, to one digit, on the printed minimum temperature.
#
# **CHOSEN by the page:**
#
# - $a_f$ = 600 and $a_a$ = 200 W/(m² K) per cell area, the size of a Nusselt number near 4 in millimetre channels;
# - the same $\ell$ in the frame as in the active area, no gas reaction or transfer in the frame;
# - all rate laws and $U^0$ at the solid temperature, the shift equilibrium at the fuel temperature;
# - $p^0$ = 1 bar, which reproduces the printed cathode resistance (C4);
# - air as 21 % oxygen and 79 % nitrogen, and the NIST-JANAF thermodynamic data;
# - for the map readings: the six lines and the x points, a monotone cubic between contours, methane decaying over
#   0.63 cm, oxygen use linear in the stack width, a two-parameter Arrhenius form with unweighted least squares,
#   and a 3 °C fall between the first drawn isotherm and the edge of the active area (for Eq. 12);
# - for the balances of R1: a fuel outlet between air outlet and hottest solid in co-flow (1008 to 1013 °C) and
#   within 10 °C of the coldest solid in counter-flow;
# - the temperatures at which R5 freezes the resistances;
# - the ranges of the scan in R6, and every threshold used in a verdict.
#
# The windows and thresholds of claims C1 to C19 were fixed from a separate planning calculation before this page was run. The bounds on the
# edge fall, on the near tie at $f_r$ = 1 and on the margins of counts were set while the page was built. The planning calculation, like
# this page, had all printed rows of Table 2 in view while the CHOSEN values were picked.

# %%
C0 = M.BASE
print(f"printed: k_c {C0.k_c:.3g}, k_A,H2 {C0.k_H2:.3g}, k_A,CO {C0.k_CO:.3g} A/m2; E_c {C0.E_c / 1e3:g}, E_A {C0.E_A / 1e3:g} kJ/mol; "
      f"m {C0.m}; k_CH4 {C0.k_CH4:g} mol/(m2 bar s), E_CH4 {C0.E_CH4 / 1e3:g} kJ/mol")
print(f"fitted to estimates from Figs. 2 and 3(a), rounded: R_OHM {C0.R_o} ohm cm2 at 1000 degC, {C0.E_o / 1e3:g} kJ/mol; f_r {C0.f_r}")
print(f"set on the cross-flow minimum temperature: l = {C0.ld} W/K")
print(f"CHOSEN: a_f {C0.a_f:g}, a_a {C0.a_a:g} W/(m2 K) per cell area; O2 in air {C0.x_O2}")
print("grids (active cells + frame cells per side):", ", ".join(f"{a}x{b}+{c}" for a, b, c in M.GRIDS))

# %% [markdown]
# ## The data
#
# - `achenbach-1994-tables.csv`: Tables 1 and 2 as printed.
# - `achenbach-1994-maps.csv`: contour crossings of Figs. 2(a), 2(d), 2(e) and 3(a) to 3(c), **DIGITISED** on
#   horizontal lines from the 300 ppi page scans.
# - `check_values.csv`: computed by an independent script, not by this page.
#
# The tabulated and digitised reference results used here **come from the paper's simulations, not from measurements**. The paper compares
# with no measured cell, so nothing on this page tests the model against an experiment.
#
# **Borrowed:** the NIST Shomate rows of page `D3.8`. That page states two things about them. The temperature ranges
# meet with small enthalpy steps (methane 12.9 J/mol at 1300 K): this matters here, because
# the solid crosses 1200 K and 1300 K, so the page shifts the upper rows to make enthalpy and entropy continuous. And
# `D3.8` advises to carry enthalpy instead of temperature in the balances; the finite-volume cell does.

# %%
FILES = ("achenbach-1994-tables.csv", "achenbach-1994-maps.csv", "check_values.csv")
T1, T2 = S.printed_tables(load_data(FILES[0], page=PAGE, dtype=str))
MAPS = load_data(FILES[1], page=PAGE)
SHOMATE = "D3.8-degroote-froment-cpox-adiabatic-reformer"
TH = M.Thermo(load_data("nist-webbook-shomate.csv", page=SHOMATE))
for f in FILES:
    print(cite_data(load_meta(f, page=PAGE)))
print(cite_data(load_meta("nist-webbook-shomate.csv", page=SHOMATE)))
print("crossings per figure:", MAPS.groupby("figure").size().to_dict())
print("steps removed (J/mol):", ", ".join(f"{k[0]} {v:+.2f} at {k[1]:g} K" for k, v in TH.steps.items() if k[1] < 1500))
_tab = load_data(FILES[2], page=PAGE)
CTX = S.Context(TH, M.Maps(MAPS), T1, T2, M.Runner(TH), dict(zip(_tab.name, _tab.value)))

# %% [markdown]
# ## PyMRM implementation
#
# The unknown is a field of shape `(n_x, n_y, 6)` and one scalar, the voltage. pymrm supplies the coupled solve:
#
# - **`construct_convflux_upwind`** and **`construct_div`** for the enthalpy and species fluxes. The operators have unit
#   velocity and act on the pointwise fluxes, so they are constant. Fuel and air get one operator each; the air one
#   runs along $+x$, $-x$ or $+y$. Inlets are Dirichlet values, outlets `{"outflow": True}`.
# - **`construct_grad`** and **`construct_div`** for conduction in the solid, frame included.
# - **`NumJac`** for the pointwise laws: seven inputs (six fields and $U$), fifteen fluxes and sources, coupled within a
#   cell only. The voltage column of the Jacobian comes out of the same call.
# - **`newton`** on the system bordered by the voltage. Its linear solver keeps the dense last row and column out of the
#   sparse factorisation.
# - **`continuation`** in three steps from an easy cell (constant ohmic resistance of 0.3 Ω cm², $f_r$ = 1,
#   $\ell$ = 0.0125 W/K) to the coarse-grid base case, and starts coarse-grid parameter variants from the corresponding base case.
#   Refined grids use Newton solves started from the interpolated coarser solution.
# - **`checks.observed_orders`**, **`checks.check_jacobian`** and **`checks.find_roots`**.
#
# The map readings, the table balances and the second route (`solve_bvp`) are SciPy.
#
# First-order upwind on one grid is not accurate enough here, so **the main scalar finite-volume results use Richardson extrapolation**,
# $2\,q_{fine} - q_{coarse}$. The three base cells and the framed $f_r$ = 1 comparison use 48x24+4 and 96x48+8. The shorter framed ladder uses
# 24x12+2 and 48x24+4. Extremes over the active area are found on a cubic interpolant by a scan and a bounded search.
#
# Every row of the check table must agree within its tolerance before the Results section. The rows of the cells come
# from another discretisation (Chebyshev collocation). The rows of the map readings take the same reading steps as the
# page, so they guard the transcription only.

# %%
STUDIES = (("tables", S.tables), ("law", S.law), ("area", S.area), ("cells", S.cells), ("map gradient", S.map_gradient), ("chords", S.chords), ("1000 mA/cm2", S.high_load),
           ("energy", S.energy), ("frozen", S.frozen), ("freezing range", S.freeze_range), ("mean temperature", S.mean_temperature), ("scan", S.scan), ("printed conductivity", S.printed_conductivity),
           ("reset scan", S.reset_scan),
           ("constant law", S.other_law), ("f_r = 1", S.near_tie), ("1-D route", S.one_d), ("orders", S.framed_orders),
           ("Jacobian", S.jacobian), ("flips", S.flips))
B = {}
for name, study in STUDIES:
    _s = time.time()
    B.update(study(CTX))
    TIMES[name] = time.time() - _s
_s = time.time()
LAW80 = S.other_law(CTX, 80e3)
ALT = {"base": C0, "ohmic law with a constant part": replace(C0, R_add=0.1458, R_o=0.0944, E_o=99.0e3),
       "shift equilibrium at the solid temperature": replace(C0, shift_at="solid"),
       "no frame": replace(C0, frame=False), "20.95 % oxygen in air": replace(C0, x_O2=0.2095)}
ALT = {n: {f: (S.deviations(CTX, c, f, 1), CTX.run.limit(c, f)) for f in M.FLOWS} for n, c in ALT.items()}
TIMES["alternatives"] = time.time() - _s
_s = time.time()
CV = S.check_rows(CTX, B)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
TIMES["check rows"] = time.time() - _s
_worst = max((abs(CHECK[n]) / r, n) for n, r in zip(_tab.name, _tab.rtol))
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (largest |deviation|/rtol {_worst[0]:.2f}, {_worst[1]})")
_c = CTX.run.solution(C0, "cross", 2).cell
print(f"finest cross-flow grid: field shape {_c.shape}, {6 * _c.N + 1} unknowns; {CTX.run.solves} cells solved so far")

# %% [markdown]
# ## Results
#
# ### The message

# %%
_co, _cn, _cr = (B["dev"][f] for f in ("co", "counter", "cross"))
_tw = max(abs(B[f"c9_{f}_{k}"]) for f in S.COMPARED for k in S.TEMPS)
_uw = max(abs(B["c8_co"]), abs(B["c8_counter"]))
_jw = max(abs(B["c10_co"]), abs(B["c10_counter"]))
assert B["s_counter_grad_min"] < T2["counter", "grad"] < B["s_counter_grad_max"] and T2["co", "grad"] > B["c11_cell"]
assert B["fz_lead_1000"] < 0 < B["fz_lead"] < 0.2 * B["v_lead"] and B["fz_lead_ohmic"] > 0.5 * B["v_lead"]
assert B["hl_order"] == "counter > cross > co" and abs(B["gl_co_10"] - B["v_co_grad"]) < 0.05
assert max(S.FREEZE_AT) == max(T2[f, "Tsmax"] for f in M.FLOWS) == 1061
say("**The paper never prints the ohmic resistance of its cell. Under Eqs. 9 to 17 and the chosen map-reading assumptions, a two-parameter "
    "Arrhenius curve fits the resistance estimates from its cross-flow maps: <<R:.3f>> Ω cm² at 1000 °C with <<E:.1f>> kJ/mol "
    "(rms residual <<rms:.4f>> Ω cm²). With that law, the printed kinetics, a reforming area factor fitted to the methane map and one conduction "
    "number set on the cross-flow row, the page computes co- and counter-flow without directly fitting either row. At the base inputs they agree "
    "with Table 2 within <<u:.1f>> mV, <<t:.1f>> °C (solid extremes and air outlet) and <<j:.1f>> % (current spread). Over the <<n>> combinations "
    "of the unprinted inputs all windows of these two rows hold together in <<k>>. At 300 mA/cm² the voltage order is counter-, cross-, co-flow in all <<n>>, and co-flow has "
    "the most even current.** In the paper's Fig. 7 (p. 344), where the air flow changes with the load, co-flow lies above cross-flow beyond about 900 mA/cm². "
    "At 1000 mA/cm², with 85 % fuel utilisation and an air temperature rise of 100 K as in that figure, the rebuilt cell still has cross-flow (<<h1:.3f>> V) above co-flow (<<h2:.3f>> V). "
    "Counter-flow is highest in both (<<h3:.3f>> V in the cell). For this rise the cell needs an air ratio of <<l1:.1f>> in cross-, <<l2:.1f>> in co- and <<l3:.1f>> in counter-flow; the curves of Fig. 7 are at about 14.0, 13.8 and 13.1 (read by eye).",
    h1=B["hl_cross_U"], h2=B["hl_co_U"], h3=B["hl_counter_U"], l1=B["hl_air"]["cross"], l2=B["hl_air"]["co"], l3=B["hl_air"]["counter"], R=B["c5_Ro"], E=B["c5_Eo"], rms=B["c5_rms"], u=_uw, t=_tw, j=_jw, n=len(B["scan"]), k=B["s_inside"])
say("The ohmic law, the conduction number and the area factor were set on the cross-flow case; the other inputs were chosen with all of Table 2 in view. "
    "A constant resistance is closer on co-flow voltage, current spread and isotherms (<<ku:+.1f>> mV, <<kj:+.1f>> %, <<ki:.1f>> °C rms) and misses the counter-flow voltage by <<kc:.1f>> mV. "
    "In the rebuilt cell counter-flow leads by <<l0:.1f>> mV. With the temperature dependence of all three resistances (their Arrhenius factors) frozen at 900 to 1000 °C it has no lead; "
    "frozen at 1061 °C, the highest solid temperature in Table 2, it leads by <<l1:.1f>> mV. With only the ohmic resistance frozen it keeps most of its lead. "
    "The printed co-flow gradient is not met: <<g:.2f>> °C/mm in the table, <<gc:.1f>> in the cell at a point and over 10 mm alike, <<g1:.1f>> to <<g2:.1f>> at a point over the scan, and <<gm:.1f>> on the sampled map. "
    "The counter-flow one depends on the length over which it is taken, which the paper does not print: <<h:.2f>> °C/mm in the table, <<hc:.1f>> in the cell at a point and <<hl:.1f>> over 10 mm. "
    "At a point it runs from <<h1:.1f>> to <<h2:.1f>> over the scan.",
    ku=B["k_co_U"], kj=B["k_co_dj"], ki=B["k_iso_co"], kc=abs(B["k_counter_U"]), h1=B["s_counter_grad_min"], h2=B["s_counter_grad_max"],
    g1=B["s_co_grad_min"], g2=B["c11_cell"], l0=B["v_lead"], l1=B["fz_lead"],
    g=T2["co", "grad"], gc=B["v_co_grad"], gm=B["c11_map"], h=T2["counter", "grad"], hc=B["v_counter_grad"], hl=B["gl_counter_10"])

# %% [markdown]
# ### R1. What the printed tables say by themselves
#
# These checks use adiabatic material and energy balances with the stated composition and fuel-outlet assumptions. They test the printed numbers, not the model.

# %%
_cl = B["closure"]
say("- **Inlet gas.** The text gives a mixture of H₂O/CH₄ = 2.5 with 30 % pre-reforming (p. 337); the ratio is the one before pre-reforming (Table 1 has <<w:.2f>> after it). The printed methane fraction corresponds to <<x:.2f>> %, and at "
    "shift equilibrium at 900 °C all five printed fractions follow to <<d:.4f>> % (percentage points), inside half a unit of the last digit.\n"
    "- **Air outlet.** A current of 30 A takes <<a:.3f>> mol/h of air to the outlet by Faraday's law; Table 1 prints <<p:.2f>>. "
    "Complete oxidation of the fuel would give <<b:.3f>>. The printed outlet matches complete oxidation, not the "
    "stated 85 % utilisation. The page does not know why. The fuel outlet of the same table has taken up <<up:.3f>> mol/h of oxygen (from its flow and composition), "
    "against <<fa:.3f>> by Faraday's law: the fuel side of the table agrees with the current, the air side does not.\n"
    "- **Energy.** Air outlet temperatures that close the adiabatic balance at the tested rounding corners of voltage and inlet flows and the endpoints of the fuel-outlet range:\n\n"
    "| arrangement | closing air outlet, °C | printed | ranges |\n|---|---|---|---|\n"
    + "\n".join(f"| {f}-flow | {_cl[f][1]:.1f} to {_cl[f][2]:.1f} | {T2[f, 'Taout']:.0f} | "
                + ("meet" if B[f"c3_{f}_gap"] <= 0 else f"miss by {B[f'c3_{f}_gap']:.1f} °C") + " |" for f in M.FLOWS)
    + "\n\nThe printed co- and counter-flow air outlets fall within the closure ranges for the assumed fuel-outlet temperatures. "
    "For the printed cross-flow inlets, voltage and fuel-outlet temperature, the balance with Faraday oxygen consumption and the calculated "
    "fuel-outlet composition needs an air outlet near <<c:.1f>> °C.",
    w=T1["inlet", "H2O"] / T1["inlet", "CH4"], x=100 * B["extent"], d=B["c1_max_dev"], a=B["air_faraday"], p=T1["outlet", "n_air"], b=B["air_burnt"], c=B["c3_cross_closing"], up=B["fuel_uptake"], fa=B["o2_faraday"])
say("The cathode law with $p^0$ = 1 bar gives <<r:.4f>> Ω cm² at 1000 °C and 0.21 bar oxygen; the paper prints 0.1 (p. 335). "
    "Power and efficiency in Table 2 are proportional to the voltage at a fixed current, so they add no test.", r=B["c4_Rc"])

# %% [markdown]
# ### R2. The ohmic resistance from the paper's maps
#
# At a point of the cross-flow cell, Figs. 2(d), 2(e) and 3(a) give $U^0$, $j$ and $T_s$. With the chosen methane and oxygen-use profiles and the fuel
# composition inferred from $U^0$, Eqs. 9 to 17 give $R_{OHM} = (U^0 - 0.682\,\mathrm V)/j - R_c - R_A$.

# %%
_l = B["law"]
_all = np.vstack(list(_l["points"].values()))
_tl = np.linspace(_all[:, 0].min(), _all[:, 0].max(), 100)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
for (y, p), mk in zip(_l["points"].items(), "osv^Dx"):
    ax[0].plot(p[:, 0] - M.T0C, p[:, 1], mk, ms=4, label=f"y = {y} cm")
for c, ls, lb in ((C0, "k-", "fitted law"), (B["law_cfg"], "0.5", "constant, set on 0.682 V"), (LAW80["law_cfg"], "k:", "80 kJ/mol, set on 0.682 V")):
    ax[0].plot(_tl - M.T0C, 1e4 * M.R_ohmic(c, _tl) * np.ones_like(_tl), ls, label=lb)
ax[0].set(xlabel="solid temperature (°C)", ylabel="ohmic resistance (Ω cm²)", title="Estimated from Figs. 2(d), 2(e), 3(a)")
ax[0].legend(fontsize=7)
for y, col in ((8.6, "C0"), (9.6, "C1")):
    a, xx = CTX.maps.raw["2a", y], np.linspace(1.5, 4.0, 80)
    ax[1].plot(a[:, 0], a[:, 1] / B["area"][y]["scale"], "o", color=col, ms=4, label=f"Fig. 2(a), y = {y} cm")
    ax[1].plot(xx, M.methane_along(C0, CTX.maps, y, B["area"][y]["f_r"], xx), color=col, label=f"Eq. 12, f_r = {B['area'][y]['f_r']:.3f}")
ax[1].plot(xx, M.methane_along(C0, CTX.maps, 8.6, 1.0, xx), "k--", label="Eq. 12, f_r = 1 (y = 8.6 cm)")
ax[1].axvline(3.0, color="0.6", lw=0.8)
ax[1].set(xlabel="stack length (cm)", ylabel="methane flux / inlet", title="Methane along two lines (15 mm marked)")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.show()
say("A two-parameter Arrhenius curve fits <<n>> resistance estimates on six lines, from <<a:.0f>> to <<b:.0f>> °C, with $R_{OHM}$ = <<R:.4f>> Ω cm² × exp[(<<E:.2f>> kJ/mol/$R$)(1/$T$ - 1/1273.15 K)], "
    "rms <<r:.4f>> and largest residual <<m:.4f>> Ω cm². Leaving out one line at a time, the largest changes of the two constants are <<dr:.4f>> Ω cm² and "
    "<<de:.2f>> kJ/mol. Fitted separately on the points below and above the median temperature, the activation energy is <<e1:.1f>> and <<e2:.1f>> kJ/mol, "
    "and a constant plus an Arrhenius term fits a little better (rms <<r3:.4f>> Ω cm², <<e3:.0f>> kJ/mol): the two-parameter form is a description of the points. "
    "The best constant leaves an rms of <<rc:.4f>> Ω cm². The cells use the rounded values 0.243 and 44.5. Below <<a:.0f>> °C the law is extrapolated; the coldest solid of the "
    "co-flow cell is at <<cold:.0f>> °C.\n\n"
    "This fit uses the digitised points, Eqs. 9 to 17 and the chosen map-reading assumptions. The paper lists "
    "\"temperature-dependent ohmic resistances\" among the features of its model (p. 334), but it does not print its input law; the report it refers to for details (its reference 15) was not consulted.",
    n=_l["n"], a=_all[:, 0].min() - M.T0C, b=_all[:, 0].max() - M.T0C, R=B["c5_Ro"], E=B["c5_Eo"], r=B["c5_rms"], m=B["c5_max"],
    dr=B["c5_loo_Ro"], de=B["c5_loo_Eo"], e1=B["c5_E_low"], e2=B["c5_E_high"], r3=B["c5_rms3"], e3=B["c5_E3"], rc=B["c5_rms_const"], cold=B["v_co_Tsmin"])

# %% [markdown]
# ### R3. The area on which the reforming rate acts
#
# The paper does not say to which area Eq. 12 refers. The caption of Fig. 2(a) calls the drawn quantity the "molar distribution" of
# methane, without a unit. The page reads it as a flux: the labels of Fig. 2(c), for steam, reach 1.25, so they are not mole fractions. The page
# integrates Eq. 12 along two lines at the temperatures of Fig. 3(a) and fits the label scale and an area factor $f_r$.

# %%
say("The two lines give $f_r$ = <<a:.4f>> and <<b:.4f>>, and the larger rms residual is <<r:.4f>> label units. With $f_r$ = 1, the whole active area, "
    "the residual is at least <<q:.0f>> times larger. The CHOSEN 3 °C fall before the first isotherm hardly matters: with 0 or 10 °C instead, the largest change of $f_r$ is <<e:.4f>>. "
    "The page uses 0.533 and does not know what it stands for.\n\n"
    "The text says that \"methane is completely converted in the first 15 mm of the cell (Fig. 2(a))\" (p. 339). Normalising the Fig. 2(a) readings "
    "with the fitted label scales gives <<l:.1f>> and <<l2:.1f>> % of the inlet flux remaining there on the two lines (y = 8.6 and 9.6 cm, in that order). The rebuilt cell gives <<c:.1f>> % (mean over the width).",
    a=B["c6_fr_y86"], b=B["c6_fr_y96"], r=B["c6_rms"], q=B["c6_rms_full_ratio"], e=B["c6_edge"], l=100 * B["area"][8.6]["left"], l2=100 * B["area"][9.6]["left"], c=100 * B["c7_left_cell"])

# %% [markdown]
# ### R4. The three cells against Table 2
#
# The cross-flow row is **calibration**: the law is fitted at its printed voltage, $\ell$ is set on its minimum temperature and
# $f_r$ on its methane map. The co- and counter-flow rows are **computed without directly fitting either row**. Their printed
# values were known while the CHOSEN inputs were picked, and $a_a$ = 200 W/(m² K) lies inside the interval in which the windows
# hold (R6). The table below therefore shows consistency at the base inputs; R6 says what does not rest on the choice.

# %%
_q = (("U", "voltage, V", ".3f", ".4f"), ("Tsmax", "highest solid temperature, °C", ".0f", ".1f"),
      ("Tsmin", "lowest solid temperature, °C", ".0f", ".1f"), ("Taout", "mean air outlet, °C", ".0f", ".1f"),
      ("grad", "largest gradient, °C/mm", ".2f", ".2f"), ("dj", "current spread, mA/cm²", ".0f", ".1f"))
display(Markdown("| quantity | cross: table | cell | co: table | cell | counter: table | cell |\n|---|---|---|---|---|---|---|\n" + "\n".join(
    f"| {lab} | " + " | ".join(f"{T2[f, k]:{p}} | {B['cells'][f][k]:{c}}" for f in M.FLOWS) + " |" for k, lab, p, c in _q)))
fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=True)
for a, f in zip(axs, M.FLOWS):
    s = CTX.run.solution(C0, f, 2)
    c = s.cell
    T = 1e3 * s.u[..., 5] - M.T0C
    lv = np.arange(780, 1090, 10)
    a.contourf(1.5 + 10 * c.x_c, 1.5 + 10 * c.y_c, T.T, levels=lv, cmap="inferno")
    a.contour(1.5 + 10 * c.x_c, 1.5 + 10 * c.y_c, T.T, levels=lv, colors="w", linewidths=0.5)
    p = CTX.maps.isotherms(S.FIG[f])
    a.scatter(p[:, 0], p[:, 1], c=p[:, 2], cmap="inferno", vmin=780, vmax=1080, edgecolors="c", s=18, linewidths=0.8)
    a.plot([1.5, 11.5, 11.5, 1.5, 1.5], [1.5, 1.5, 11.5, 11.5, 1.5], "c-", lw=0.8)
    a.set(title=f"{f}-flow, 10 °C steps", xlabel="stack length (cm)", aspect="equal")
    a.grid(False)
axs[0].set_ylabel("stack width (cm)")
plt.tight_layout()
plt.show()
_c10 = [S.chords(CTX, replace(C0, **change), fine=1)["gl_counter_10"] for _, change in S.SCAN]
say("Colours: solid temperature on the finest grid; circles: contour crossings of Figs. 3(a) to 3(c) with the same colour scale (DIGITISED); the square is the active area. "
    "rms difference between cell and contour value: cross <<a:.1f>> °C (<<na>> points), co <<b:.1f>> °C (<<nb>>), counter <<c:.1f>> °C (<<nc>>).\n\n"
    "**Co- and counter-flow.** Voltage <<u1:+.1f>> and <<u2:+.1f>> mV from the table, the largest of six temperature deviations <<t:.1f>> °C, current spread <<j1:+.1f>> % "
    "and <<j2:+.1f>> %. All ten are inside the page's windows of 5 mV, 5 °C and 10 %. **Cross-flow** is not better, although it is calibrated: "
    "<<u3:+.1f>> mV, <<t3:+.1f>> °C on the maximum and <<t4:+.1f>> °C on the air outlet, the number that R1 finds out of balance.\n\n"
    "**Gradients.** The paper describes this column of Table 2 only as \"maximum temperature gradients occurring in the solid materials\" (p. 340). It gives no direction and no "
    "length over which a gradient is taken, and it names a region (steam reforming) for cross-flow only. The page takes the magnitude of the in-plane gradient at a point of the active area. "
    "For comparison it also takes the largest temperature difference between two points 1, 5 or 10 mm apart, along or across the fuel, divided by that distance (°C/mm):\n\n"
    "| arrangement | Table 2 | at a point | over 1 mm | over 5 mm | over 10 mm |\n|---|---|---|---|---|---|\n"
    + "\n".join(f"| {f}-flow | {T2[f, 'grad']:.2f} | {B[f'v_{f}_grad']:.2f} | " + " | ".join(f"{B[f'gl_{f}_{L:g}']:.2f}" for L in S.CHORDS_MM) + " |" for f in M.FLOWS)
    + "\n\nOver 10 mm, the pitch of the channels (ten on 100 mm, p. 337), the cross- and counter-flow values are within 2 % of the table. "
    "Whether the paper took this length is not known; it says of its spatial increments in the cell plane that they \"must not coincide with the stack sub-geometry\" (p. 337). "
    "Over the scan of R6 the counter-flow value over 10 mm runs from <<s1:.1f>> to <<s2:.1f>>. The co-flow value is missed on every length.\n\n"
    "**The counter-flow gradient** has no window: the cell gives <<h:.2f>> °C/mm at a point, <<hp:.0f>> % above the printed <<ht:.2f>>. On Fig. 3(b), line y = 7.8 cm, the steepest stretch read from the map is at the fuel inlet. "
    "From 1010 to 1040 °C the map gives <<m30:.2f>> (DIGITISED), so on this basis the paper's map agrees with its table; between the same two isotherms the cell gives <<c30:.1f>>. "
    "A single contour spacing is no basis: the three steps give <<m0:.1f>>, <<n1:.1f>> and <<n2:.1f>>, and the first alone <<m1:.1f>> to <<m2:.1f>> with the reading error of 0.02 cm per crossing. "
    "Over the scan of R6 the predicted pointwise gradient varies from <<h1:.1f>> to <<h2:.1f>>.\n\n"
    "**The co-flow gradient.** Table 2 prints <<g:.2f>> °C/mm. The cell gives <<gc:.2f>> (<<z1:.1f>> to <<z2:.1f>> over the scan), and the closest isotherms of Fig. 3(c) give <<g1:.2f>> and <<g2:.2f>> on two lines.",
    a=B["c12_cross"], b=B["c12_co"], c=B["c12_counter"], na=B["n_iso"]["cross"], nb=B["n_iso"]["co"], nc=B["n_iso"]["counter"],
    u1=B["c8_co"], u2=B["c8_counter"], t=_tw, j1=B["c10_co"], j2=B["c10_counter"], u3=_cr["U"], t3=_cr["Tsmax"], t4=_cr["Taout"],
    g=T2["co", "grad"], gc=B["v_co_grad"], g1=B["map_gradients"][0], g2=B["map_gradients"][1],
    h=B["v_counter_grad"], ht=T2["counter", "grad"], hp=100 * (B["v_counter_grad"] / T2["counter", "grad"] - 1),
    m0=B["counter_map"][0], m1=B["counter_map"][1], m2=B["counter_map"][2], n1=B["counter_steps"][1], n2=B["counter_steps"][2],
    s1=min(_c10), s2=max(_c10), m30=B["g_counter_map30"], c30=B["gl_counter_map30"],
    h1=B["s_counter_grad_min"], h2=B["s_counter_grad_max"], z1=B["s_co_grad_min"], z2=B["c11_cell"])

# %%
_rows = [("fitted law, 44.5 kJ/mol", B["dev"], (B["c12_co"], B["c12_counter"]))]
for lab, q in (("constant", B), ("80 kJ/mol", LAW80)):
    _rows.append((f"{lab}, {q['k_Ro']:.4f} Ω cm² set on 0.682 V", q["law_dev"], (q["k_iso_co"], q["k_iso_counter"])))
display(Markdown("**How much the co- and counter-flow rows depend on the ohmic law**\n\n| ohmic law | co: mV | counter: mV | co: spread % | counter: spread % | co: isotherms rms °C | counter: rms °C |\n"
                 "|---|---|---|---|---|---|---|\n" + "\n".join(
                     f"| {n} | {d['co']['U']:+.1f} | {d['counter']['U']:+.1f} | {d['co']['dj']:+.1f} | {d['counter']['dj']:+.1f} | {i[0]:.1f} | {i[1]:.1f} |" for n, d, i in _rows)))
say("**This limits what the agreement shows.** A constant ohmic resistance, set on the cross-flow voltage alone, fits the co- and counter-flow isotherms "
    "better than the fitted law: <<a:.1f>> and <<b:.1f>> °C rms against <<c:.1f>> and <<d:.1f>>. It misses the counter-flow voltage by <<u:.1f>> mV "
    "and its current spread by <<j:.0f>> %. In co-flow it is closer than the fitted law on all three scores of the table. On the cross-flow maps it is worse: the best constant leaves an rms of "
    "<<rc:.3f>> Ω cm² on the <<n>> map points against <<rr:.4f>>, and the cell with a constant <<kx:.1f>> °C rms on the cross-flow isotherms against <<cx:.1f>>. The cross-flow maps and the counter-flow "
    "voltage and current favour the fitted law; the co-flow voltage and spread and the co- and counter-flow isotherms favour the constant.",
    a=B["k_iso_co"], b=B["k_iso_counter"], c=B["c12_co"], d=B["c12_counter"], u=abs(B["k_counter_U"]), j=abs(B["k_counter_dj"]),
    rc=B["c5_rms_const"], n=B["c5_points"], rr=B["c5_rms"], kx=B["k_iso_cross"], cx=B["c12_cross"])
assert all(abs(a) < abs(b) for a, b in ((B["k_co_U"], B["c8_co"]), (B["law_dev"]["co"]["dj"], B["c10_co"]), (B["k_iso_co"], B["c12_co"]), (B["k_iso_counter"], B["c12_counter"]),
                                         (B["c12_cross"], B["k_iso_cross"]), (B["c8_counter"], B["k_counter_U"]), (B["c10_counter"], B["k_counter_dj"])))

# %% [markdown]
# ### R5. Why counter-flow gives the highest voltage
#
# The paper explains it by temperature: "Therefore the mean cell temperature is highest and the internal ohmic resistances
# lowest" (p. 340). Two experiments with the rebuilt cell test this. In the first, all activation energies of the three resistances are set to
# zero with the rate constants at their values at one temperature, which is CHOSEN and therefore varied from 900 to 1061 °C, the highest solid temperature in Table 2. The factor $T$ in front of Eqs. 9 to 11 stays, so "frozen" means
# without the exponential. In the second, each cell is replaced by an isothermal one at its own mean solid temperature.

# %%
_rows = [("base case", {f: B["cells"][f]["U"] for f in M.FLOWS}), ("ohmic resistance frozen at 1000 °C", B["freeze_ohmic"])]
_rows += [(f"all three frozen at {T:.0f} °C", q["frozen"]) for T, q in B["freeze"].items()]
_order = lambda u: " > ".join(sorted(u, key=u.get, reverse=True))
display(Markdown("| voltage, V | cross | co | counter | spread, mV | order |\n|---|---|---|---|---|---|\n" + "\n".join(
    f"| {n} | " + " | ".join(f"{u[f]:.4f}" for f in M.FLOWS) + f" | {1e3 * (max(u.values()) - min(u.values())):.1f} | {_order(u)} |" for n, u in _rows)))
_fz = {T: q["frozen"] for T, q in B["freeze"].items()}
assert all(max(u, key=u.get) == "co" for T, u in _fz.items() if T < 1000) and max(_fz[1061.0], key=_fz[1061.0].get) == "counter" and abs(B["cells"]["co"]["Tsmean"] - 941) < 0.5
assert _order(B["freeze_ohmic"]) == _order(_rows[0][1])
say("With all three resistances frozen, the spread and the order depend on the freezing temperature. At 941 °C, the mean of the co-flow cell, the spread is <<s9:.1f>> mV; at 1000 °C it is <<s:.1f>> mV. "
    "Co-flow is highest at every freezing temperature of the table below 1000 °C. Up to 1000 °C counter-flow stays at least <<w:.1f>> mV behind the best of the other two; at 1061 °C it is ahead by <<l1:.1f>> mV. With only the ohmic resistance frozen, "
    "<<o:.1f>> of the <<g:.1f>> mV between counter- and co-flow and the order remain. **With all three resistances frozen, counter-flow has no lead at 900 to 1000 °C and leads by <<l1:.1f>> mV at 1061 °C, "
    "against <<l0:.1f>> mV in the base case. With only the ohmic resistance frozen it keeps <<l2:.1f>> mV.**\n\n"
    "The mean solid temperatures are <<a:.0f>> °C (co) and <<b:.0f>> °C (counter). Isothermal cells at these temperatures give <<h:.0f>> % of the <<g:.1f>> mV counter-flow gain in the non-isothermal calculation.",
    s=B["c15_spread"], s9=B["fz_941"], w=-B["fz_lead_1000"], l0=B["v_lead"], l1=B["fz_lead"], l2=B["fz_lead_ohmic"], o=B["fz_ohmic"], a=B["cells"]["co"]["Tsmean"], b=B["cells"]["counter"]["Tsmean"], h=100 * B["c16_share"], g=1e3 * B["gain"])

# %% [markdown]
# ### R6. What survives the inputs that the paper does not print
#
# The scan covers $a_f$ 300 to 1200, $a_a$ 100 to 400 W/(m² K), $\ell$ 0.004 to 0.0125 W/K and $f_r$ 0.4 to 1, one at a time and at four corners of $a_a$ and $\ell$. The upper end of $\ell$ corresponds to a
# slab about 6.3 mm thick, using the pitch read by eye from Fig. 4 with the drawn axis taken in cm and the ceramic-design conductivity of 2 W/(m K) (p. 341). In this scan $\ell$ is not reset
# on the cross-flow minimum; the last table resets it in each case. The paper does not say that this conductivity holds in the plane.

# %%
print(f"{'case':22s} {'voltage, mV from Table 2':>28s} {'worst |dT|, C':>16s} {'spread, %':>16s} {'co gradient':>12s} {'windows':>8s}")
print(f"{'':22s} {'cross':>10s}{'co':>9s}{'counter':>9s} {'co':>8s}{'counter':>8s} {'co':>8s}{'counter':>8s} {'C/mm':>12s}")
for q, z in zip(B["scan"], B["size"]):
    d = q["dev"]
    tw = [max(abs(d[f][k]) for k in S.TEMPS) for f in S.COMPARED]
    print(f"{q['name']:22s} {d['cross']['U']:10.1f}{d['co']['U']:9.1f}{d['counter']['U']:9.1f} {tw[0]:8.1f}{tw[1]:8.1f} "
          f"{d['co']['dj']:8.1f}{d['counter']['dj']:8.1f} {q['co']['grad']:12.2f} {'inside' if z < 1 else 'left':>8s}")
print("\nother CHOSEN steps, one at a time:")
for n, d in ALT.items():
    tw = [max(abs(d[f][0][k]) for k in S.TEMPS) for f in S.COMPARED]
    print(f"{n:44s} U {d['cross'][0]['U']:6.1f}{d['co'][0]['U']:6.1f}{d['counter'][0]['U']:6.1f}  |dT| {tw[0]:4.1f}{tw[1]:5.1f}  "
          f"spread {d['co'][0]['dj']:6.1f}{d['counter'][0]['dj']:5.1f}")
print("\nconduction number reset on the printed cross-flow minimum of 823 degC in each case (largest miss in units of the window, below 1: all inside):")
for n, q in B["reset"].items():
    d = q["dev"]
    tw = [max(abs(d[f][k]) for k in S.TEMPS) for f in S.COMPARED]
    print(f"{n.replace('aa', 'a_a ').replace('fr', 'f_r ').replace('p', '.'):10s} l {q['ld']:.4f} W/K  U {d['co']['U']:6.1f}{d['counter']['U']:6.1f}  |dT| {tw[0]:5.1f}{tw[1]:5.1f}  "
          f"spread {d['co']['dj']:6.1f}{d['counter']['dj']:5.1f}  largest miss {B[f'rs_{n}']:.2f}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
for i, (f, mk) in enumerate(zip(M.FLOWS, "s^o")):
    ax[0].plot([q[f]["U"] for q in B["scan"]], range(len(B["scan"])), mk, label=f"{f}-flow")
    ax[0].axvline(T2[f, "U"], color=f"C{i}", lw=0.8, ls=":")
ax[0].set_yticks(range(len(B["scan"])), [q["name"] for q in B["scan"]], fontsize=7)
ax[0].set(xlabel="cell voltage (V)", title="Voltages over the scan (dotted: Table 2)")
ax[0].legend(fontsize=7, loc="center", bbox_to_anchor=(0.74, 0.5))
for f, mk, col in zip(S.COMPARED, "^o", ("C1", "C2")):
    ax[1].plot([q["dev"][f]["U"] for q in B["scan"]], [q["dev"][f]["dj"] for q in B["scan"]], mk, color=col, label=f"{f}-flow")
ax[1].add_patch(plt.Rectangle((-5, -10), 10, 20, fill=False, ls="--", label="page's window"))
ax[1].set(xlabel="voltage deviation (mV)", ylabel="current spread deviation (%)", title="Co- and counter-flow rows over the scan")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.show()
_t, _rs = B["tie"], list(B["reset"].values())
say("**What survives.** The voltage order counter > cross > co holds in all <<n>> cases; the smallest steps are <<a:.1f>> mV (counter over cross) and <<b:.1f>> mV (cross over co). Co-flow has the smallest "
    "current spread in all <<n>>. The largest co-flow gradient over the scan is <<g:.2f>> °C/mm. All cases are at 300 mA/cm².\n\n"
    "**The printed conductivity.** The value $\\ell$ = 0.006 W/K set on the cross-flow minimum is about half of 2 W/(m K) times 6.3 mm, <<pl:.4f>> W/K. With that value the rebuilt cross-flow minimum is <<pt:.0f>> °C, <<pr:.0f>> °C above Table 2, "
    "and the cross-flow isotherms are off by <<pi:.0f>> °C rms, against <<pb:.1f>> °C in the base case.\n\n"
    "**What does not.** The agreement in R4 rests on the choices. Every deviation of the co- and counter-flow rows stays inside the windows in <<k>> of <<n>> cases. Changing only $\\ell$ from the base case, "
    "the co-flow current spread leaves its window below <<l0:.4f>> W/K, the counter-flow minimum above <<l1:.4f>> and the co-flow voltage above <<l2:.4f>>. Changing only $a_a$, the co-flow minimum leaves below <<a1:.0f>> W/(m² K) "
    "and the co-flow current spread above <<a2:.0f>>. With $\\ell$ reset on 823 °C in each case, the largest miss at $a_a$ = 100, 146, 251 and 400 is <<r1:.2f>>, <<r2:.2f>>, <<r3:.2f>> and <<r4:.2f>> windows, respectively, and each of the four cases still misses a window. Over these four cases and $f_r$ = 0.4 and 1, the co- and counter-flow voltages stay within <<w1:.1f>> and <<w2:.1f>> mV of Table 2, while a temperature misses by up to <<w3:.1f>> °C and a current spread by up to <<w4:.0f>> %. Without the frame the co-flow current spread is <<nf:.0f>> % off. Over the scan the voltage deviates by <<c1:.1f>> to <<c2:+.1f>> mV in co-flow and <<c3:.1f>> to <<c4:+.1f>> mV in counter-flow.\n\n"
    "**Gradient order.** At the base case it is cross <<x:.2f>>, counter <<y:.2f>>, co <<z:.2f>> °C/mm, the order of Table 2. With $f_r$ = 1 cross- and counter-flow nearly tie, <<x1:.2f>> and <<y1:.2f>>. "
    "The page makes no claim on whether cross- or counter-flow has the larger current spread: at $\\ell$ = 0.004 W/K and $a_a$ = 100 W/(m² K) they are <<p1:.0f>> and <<p2:.0f>> mA/cm².",
    n=len(B["scan"]), a=B["c13_counter_cross"], b=B["c13_cross_co"], g=B["c11_cell"], k=B["s_inside"], l0=B["f_ld_co_dj"], l1=B["f_ld_counter_Tsmin"], l2=B["f_ld_co_U"],
    a1=B["f_aa_co_Tsmin"], a2=B["f_aa_co_dj"], nf=abs(ALT["no frame"]["co"][0]["dj"]), c1=B["s_co_U_min"], c2=B["s_co_U_max"], c3=B["s_counter_U_min"], c4=B["s_counter_U_max"],
    w1=max(abs(q["dev"]["co"]["U"]) for q in _rs), w2=max(abs(q["dev"]["counter"]["U"]) for q in _rs),
    w3=max(abs(q["dev"][f][k]) for q in _rs for f in S.COMPARED for k in S.TEMPS), w4=max(abs(q["dev"][f]["dj"]) for q in _rs for f in S.COMPARED),
    r1=B["rs_aa100"], r2=B["rs_aa146"], r3=B["rs_aa251"], r4=B["rs_aa400"],
    x=B["v_cross_grad"], y=B["v_counter_grad"], z=B["v_co_grad"], x1=_t["cross"], y1=_t["counter"],
    pl=B["lam_ld"], pt=B["lam_Tsmin"], pr=B["lam_Tsmin"] - T2["cross", "Tsmin"], pi=B["lam_iso"], pb=B["c12_cross"],
    p1=B["scan"][10]["cross"]["dj"], p2=B["scan"][10]["counter"]["dj"])

# %% [markdown]
# ## Validation
#
# **A second route.** Without the frame, co- and counter-flow are one-dimensional. `solve_bvp` solves them with the solid
# balance integrated once and the gas balances written for temperature. It shares the pointwise laws and the thermodynamic data with the
# finite volumes, not the discretisation or the form of the energy balances. **Orders** are given in two definitions: from three
# grids alone (self-convergence, the definition of the window 0.9 to 1.1) and against the `solve_bvp` voltage, where that exists.

# %%
print("1-D cells without the frame, 100, 200, 400 cells:")
for f in S.COMPARED:
    d = B["one_d"][f]
    print(f"  {f:8s} U {d['U'][0]:.6f} {d['U'][1]:.6f} {d['U'][2]:.6f}, limit {d['limit']['U']:.6f}, solve_bvp {d['bvp']['U']:.6f}; "
          f"order {d['self']:.3f} (three grids), {d['exact'][0]:.3f}, {d['exact'][1]:.3f} (against solve_bvp)")
    print(f"           relative gap in U below 1e-5 (here {B[f'c17_U_{f}']:.1e}), extremes of T_s below 0.05 degC (here {B[f'c17_T_{f}']:.1e})")
print("cells with the frame, 24x12+2, 48x24+4, 96x48+8:")
for f in M.FLOWS:
    U = [CTX.run.solution(C0, f, k).U for k in range(3)]
    ref = float(_tab.set_index("name").loc[f"{f}_U", "value"])
    print(f"  {f:8s} U {U[0]:.5f} {U[1]:.5f} {U[2]:.5f}, limit {B[f'v_{f}_U']:.5f}, collocation {ref:.5f}; order {B[f'c18_{f}']:.3f} (three grids)")
print(f"largest differences between the finite volumes and the collocation: voltage {B['rt_U']:.2f} mV, solid extremes and air outlet {B['rt_T']:.2f} degC; "
      f"co-flow spread {B['v_co_dj']:.1f} against {CTX.ref['co_dj']:.1f} mA/cm2 ({B['c10_co']:+.1f} against {100 * (CTX.ref['co_dj'] / T2['co', 'dj'] - 1):+.1f} % from Table 2)")
_g = CTX.run.summary(C0, "cross", 0)["Tsmin"] - B["v_cross_Tsmin"]
print(f"one grid is not enough: on 24x12+2 the cross-flow minimum is {_g:.1f} degC above its extrapolated value")
print(f"energy: |enthalpy in - out - power| / power below 1e-10 on all nine grids (here {B['c19_energy']:.1e}); an identity of the conservative scheme")
print(f"Jacobian against central differences, largest relative mismatch below 1e-4 (here {B['j_jacobian']:.1e})")

# %% [markdown]
# The Jacobian is tested at a state away from the solution. At the solution the methane flux near the outlet is
# many orders of magnitude below its inlet value and whole rows nearly cancel, so near the solution, small methane fluxes
# and cancellation can make a relative Jacobian test sensitive to round-off.
#
# The independent route for the framed cells is the collocation in the check table: the same equations, another discretisation. The
# check rows of the map readings guard the transcription only.

# %% [markdown]
# ### Claims and break table
#
# Every number that CI follows is registered below with its check. Then defects and competing readings are put in through
# the arguments of the same functions, and each must fail the claims it concerns. The ordinary framed-cell comparison breaks use 24x12+2 and 48x24+4; the one-dimensional and convergence breaks use their validation ladders. The undefected
# cells on the shorter framed ladder are checked first and must fail none of the claims recomputed on that ladder.

# %%
CH, FL = "chosen", M.FLOWS
V = lambda rtol, unit=None, note=None: dict(rtol=rtol, unit=unit, note=note)
W = lambda lo=None, hi=None, basis=CH, note=None: dict(min=lo, max=hi, basis=basis, note=note)
SPEC = [
    ("c1_max_dev", "bound", W(hi=0.0051, note="percentage points; half a unit of the last printed digit is 0.005")),
    ("c2_faraday_gap", "bound", W(lo=0.010, note="mol/h, printed air outlet against 30 A")),
    ("c2_oxidation_gap", "bound", W(hi=0.010, note="mol/h, printed air outlet against complete oxidation")),
    ("c2_fuel_gap", "bound", W(hi=0.005, note="mol/h, oxygen taken up by the printed fuel stream against the current")),
    ("c3_cross_gap", "bound", W(lo=0.0, note="degC between printed range and closing range, positive when apart")),
    ("c3_co_gap", "bound", W(hi=0.0, note="as c3_cross_gap; negative: the ranges meet")),
    ("c3_counter_gap", "bound", W(hi=0.0, note="as c3_cross_gap; negative: the ranges meet")),
    ("c3_cross_closing", "value", V(1e-5, "degC")),
    ("c4_Rc", "bound", W(0.095, 0.105, note="ohm cm2, rounds to the printed 0.1")),
    ("c5_Ro", "value", V(1e-4, "ohm cm2", "DIGITISED maps")), ("c5_Eo", "value", V(1e-4, "kJ/mol", "DIGITISED maps")),
    ("c5_rms", "bound", W(hi=0.012, note="ohm cm2, DIGITISED")), ("c5_max", "bound", W(hi=0.03, note="ohm cm2, DIGITISED")),
    ("c5_points", "exact", {}),
    ("c5_loo_Ro", "bound", W(hi=0.003, note="ohm cm2, leaving out one line")), ("c5_loo_Eo", "bound", W(hi=2.5, note="kJ/mol, leaving out one line")),
    ("c5_rms_const", "value", V(1e-3, "ohm cm2", "best constant on the map points")),
    ("c5_E_low", "value", V(1e-3, "kJ/mol", "map points up to the median temperature")), ("c5_E_high", "value", V(1e-3, "kJ/mol", "map points above it")),
    ("c5_rms3", "value", V(1e-3, "ohm cm2", "constant plus Arrhenius term")), ("c5_E3", "value", V(1e-3, "kJ/mol", "constant plus Arrhenius term")),
    ("c6_fr_y86", "bound", W(0.50, 0.57, note="area factor, DIGITISED line y = 8.6 cm")),
    ("c6_fr_y96", "bound", W(0.50, 0.57, note="area factor, DIGITISED line y = 9.6 cm")),
    ("c6_rms", "bound", W(hi=0.003, note="label units, larger of two lines")), ("c6_edge", "bound", W(hi=0.005, note="change of f_r for 0 or 10 degC edge fall")),
    ("c7_left_map", "bound", W(lo=0.05, note="fraction of the inlet methane 15 mm from the inlet, smaller of two lines")),
    ("c7_left_cell", "bound", W(lo=0.05, note="the same in the cross-flow cell, mean over the width")),
    *[(f"c8_{f}", "bound", W(-5.0, 5.0, note="mV from Table 2")) for f in S.COMPARED],
    *[(f"c9_{f}_{k}", "bound", W(-5.0, 5.0, note="degC from Table 2")) for f in S.COMPARED for k in S.TEMPS],
    *[(f"c10_{f}", "bound", W(-10.0, 10.0, note="% from Table 2")) for f in S.COMPARED],
    ("c11_cell", "bound", W(hi=3.0, note="degC/mm, largest co-flow gradient over the 14 scan cases")),
    ("c11_map", "bound", W(hi=2.5, note="degC/mm, DIGITISED Fig. 3(c), steeper of two lines")),
    ("c12_cross", "bound", W(hi=5.0, note="degC rms, DIGITISED Fig. 3(a)")), ("c12_co", "bound", W(hi=8.0, note="degC rms, DIGITISED Fig. 3(c)")),
    ("c12_counter", "bound", W(hi=8.0, note="degC rms, DIGITISED Fig. 3(b)")),
    ("c13_exceptions", "exact", dict(note="scan cases of 14 without the order counter > cross > co")),
    ("c13_dj_exceptions", "exact", dict(note="scan cases of 14 in which co-flow has not the smallest current spread")),
    ("c13_counter_cross", "bound", W(lo=5.0, note="mV, smallest over the scan")), ("c13_cross_co", "bound", W(lo=5.0, note="mV, smallest over the scan")),
    ("c14_order", "exact", dict(margin=B["c14_margin"], min_margin=0.03, note="base case; margin is the smallest relative step")),
    ("c15_spread", "bound", W(hi=3.0, note="mV, all three resistances without their exponentials, at their 1000 degC values")),
    ("fz_lead", "bound", W(hi=5.0, note="mV, largest counter-flow lead with all three frozen at 900, 941, 964, 983, 1000 or 1061 degC")),
    ("fz_lead_1000", "bound", W(hi=0.0, note="mV, the same without 1061 degC")),
    ("fz_lead_ohmic", "value", V(1e-2, "mV", "counter-flow lead, only the ohmic resistance frozen, at 1000 degC")),
    ("v_lead", "value", V(1e-2, "mV", "counter-flow lead over the better of the two others, base case")),
    ("fz_900", "value", V(1e-2, "mV")), ("fz_941", "value", V(1e-2, "mV")), ("fz_ohmic", "value", V(1e-2, "mV", "only the ohmic resistance frozen, at 1000 degC")),
    ("c16_share", "bound", W(0.60, 0.75, note="isothermal cells at the mean temperatures, share of the gain")),
    *[(f"c17_U_{f}", "bound", W(hi=1e-5, note="relative, 200 and 400 cells extrapolated against solve_bvp")) for f in S.COMPARED],
    *[(f"c17_T_{f}", "bound", W(hi=0.05, note="degC, the same for the extremes")) for f in S.COMPARED],
    *[(f"c18_1d_{f}", "bound", W(0.9, 1.1, "theory", "self-convergence of U, 100 to 400 cells")) for f in S.COMPARED],
    *[(f"c18_{f}", "bound", W(0.9, 1.1, "theory", "self-convergence of U on the three framed grids")) for f in FL],
    ("c19_energy", "bound", W(hi=1e-10, basis="identity", note="conservative scheme, solver tolerance")),
    ("j_jacobian", "bound", W(hi=1e-4, basis="tolerance", note="step of NumJac")),
    *[(f"v_{f}_{k}", "value", V(t, u)) for f in FL for k, t, u in (("U", 1e-3, "V"), ("Tsmax", 1e-3, "degC"), ("Tsmin", 1e-3, "degC"),
                                                                   ("Taout", 1e-3, "degC"), ("grad", 2e-2, "degC/mm"), ("dj", 1e-2, "mA/cm2"))],
    ("s_inside", "exact", dict(margin=B["s_margin"], min_margin=0.03, note="scan cases of 14 with the co- and counter-flow rows inside all windows")),
    *[(f"s_{f}_U_{e}", "value", V(2e-2, "mV")) for f in S.COMPARED for e in ("min", "max")],
    *[(f"s_{f}_T_worst", "value", V(1e-2, "degC")) for f in S.COMPARED],
    *[(f"s_{f}_dj_{e}", "value", V(2e-2, "%")) for f in S.COMPARED for e in ("min", "max")],
    ("s_counter_grad_min", "value", V(2e-2, "degC/mm")), ("s_counter_grad_max", "value", V(2e-2, "degC/mm")), ("s_co_grad_min", "value", V(1e-2, "degC/mm")),
    ("lam_Tsmin", "value", V(1e-3, "degC", "cross-flow minimum with l = 2 W/(m K) times 6.3 mm")),
    ("lam_iso", "value", V(1e-2, "degC", "rms, DIGITISED Fig. 3(a), the same cell")),
    ("g_counter_map30", "value", V(1e-3, "degC/mm", "DIGITISED Fig. 3(b), 1010 to 1040 degC")),
    *[(f"gl_{f}_10", "value", V(2e-2, "degC/mm", "largest temperature difference over 10 mm, divided by it")) for f in FL],
    ("gl_counter_map30", "value", V(2e-2, "degC/mm", "counter-flow cell from 1010 to 1040 degC on the line of g_counter_map30")),
    *[(f"hl_{f}_U", "value", V(2e-3, "V", "at 1000 mA/cm2, 85 % utilisation, air temperature rise 100 K")) for f in FL],
    ("hl_order", "exact", dict(margin=B["hl_margin"], min_margin=0.03, note="voltage order at 1000 mA/cm2; margin is the smallest relative step")),
    *[(f"rs_{n}", "value", V(2e-3, "windows", "largest miss, conduction number reset on 823 degC")) for n, _ in S.RESET],
    ("rt_U", "bound", W(hi=0.2, note="mV, finite volumes against collocation")), ("rt_T", "bound", W(hi=1.0, note="degC, the same")),
    ("rt_co_dj", "bound", W(hi=2.0, note="mA/cm2, the same, co-flow spread")),
    ("k_co_U", "value", V(1e-2, "mV")), ("k_co_dj", "value", V(1e-2, "%")), ("k_iso_cross", "value", V(2e-2, "degC")),
    ("k_Ro", "value", V(1e-3, "ohm cm2", "constant ohmic resistance that gives cross-flow 0.682 V")),
    ("k_counter_U", "value", V(1e-2, "mV")), ("k_counter_dj", "value", V(1e-2, "%")),
    ("k_iso_co", "value", V(2e-2, "degC")), ("k_iso_counter", "value", V(2e-2, "degC")),
    ("t_ratio", "bound", W(-0.01, 0.01, note="counter over cross gradient minus 1 at f_r = 1: a near tie")),
]


def register(name, kind, opt, x):
    """Register one claim of SPEC."""
    if kind == "exact":
        claims.exact(name, x if isinstance(x, str) else int(x), **opt)
    else:
        getattr(claims, kind)(name, float(x), **opt)


for name, kind, opt in SPEC:
    register(name, kind, opt, B[name])

# the undefected cells on the shorter ladder fail no claim
_short = S.cells(CTX, C0, fine=1)
_probe = Claims("probe")
for name, kind, opt in SPEC:
    if name in _short:
        register_kind = dict(opt)
        if kind == "exact":
            _probe.exact(name, B[name], note="probe")
        else:
            getattr(_probe, kind)(name, float(B[name]), **register_kind)
SHORT_FAILS = [n for n in _probe.metrics if _probe.breaks("short ladder", n, _short[n])]
assert not SHORT_FAILS, SHORT_FAILS
print(f"undefected cells on 24x12+2 and 48x24+4: {len(_probe.metrics)} claims recomputed, {len(SHORT_FAILS)} fail")

# %%
_arr = float(np.exp(-C0.E_CH4 / (M.R * 1273.15)))
AIR5 = replace(C0, n_air=C0.n_air * 5 / 7)
ROWS = [  # (label, study with the defect)
    ("inlet gas with exactly 30 % pre-reforming", lambda: S.tables(CTX, extent=0.30)),
    ("current for 100 % utilisation, 35.26 A", lambda: S.tables(CTX, I=35.26)),
    ("methane fraction 0.160 instead of 0.171", lambda: S.tables(CTX, replace(C0, x_in=(0.2626, 0.160, 0.4934, 0.0294, 0.0436)))),
    ("table voltages 18 mV higher in the energy balance", lambda: S.tables(CTX, dU=0.018)),
    ("order m = 0.5 in Eq. 9", lambda: S.tables(CTX, replace(C0, m=0.5))),
    ("maps read with U = 0.700 V", lambda: S.law(CTX, U=0.700)),
    ("maps read with U = 0.650 V", lambda: S.law(CTX, U=0.650)),
    ("map points every 0.8 cm from the inlet edge", lambda: S.law(CTX, xs=np.arange(1.6, 11.3, 0.8))),
    ("reforming on the whole area on the map", lambda: S.area(CTX, f_r=1.0)),
    ("E_CH4 = 92 kJ/mol on the map", lambda: S.area(CTX, replace(C0, E_CH4=92e3))),
    ("map read 19 mm from the inlet instead of 15", lambda: S.area(CTX, x_left=3.4)),
    ("edge fall of 40 degC", lambda: S.area(CTX, drops=(40.0,))),
    ("air ratio 5 instead of 7", lambda: S.cells(CTX, AIR5, 1)),
    ("reforming on the whole area in the cell", lambda: S.cells(CTX, replace(C0, f_r=1.0), 1)),
    ("constant ohmic resistance, set on cross-flow", lambda: S.cells(CTX, B["law_cfg"], 1)),
    ("80 kJ/mol ohmic law, set on cross-flow", lambda: S.cells(CTX, LAW80["law_cfg"], 1)),
    ("E_CH4 = 164 kJ/mol, same rate at 1000 degC", lambda: S.cells(CTX, replace(C0, E_CH4=164e3, k_CH4=C0.k_CH4 / _arr), 1)),
    ("ohmic resistance 15 % higher", lambda: S.cells(CTX, replace(C0, R_o=1.15 * C0.R_o), 1)),
    ("a_a = 60 added to the scan", lambda: S.scan(CTX, [("a_a 60", dict(a_a=60.0))])),
    ("two cases beyond the range added to the scan", lambda: S.scan(CTX, [("a", dict(a_a=60.0, ld=0.02)), ("b", dict(a_a=800.0, ld=0.003))])),
    ("a_f = 900 added to the scan", lambda: S.scan(CTX, [("a_f 900", dict(a_f=900.0))])),
    ("l = 0.02 W/K added to the scan", lambda: S.scan(CTX, [("ld 0.02", dict(ld=0.02))])),
    ("cell with frozen resistances added to the scan", lambda: S.scan(CTX, [("frozen", M.frozen(C0))])),
    ("reforming on the whole area, differences over 10 mm", lambda: S.chords(CTX, replace(C0, f_r=1.0), fine=1)),
    ("base case, differences over half the length", lambda: S.chords(CTX, scale=0.5)),
    ("1000 mA/cm2 with all resistances frozen", lambda: S.high_load(CTX, M.frozen(C0))),
    ("1000 mA/cm2 with the air ratio of 300 mA/cm2", lambda: S.high_load(CTX, rise=None)),
    ("Fig. 3(c) axis taken as 100 mm wide", lambda: S.map_gradient(CTX, 10.0)),
    ("only the ohmic resistance frozen", lambda: S.frozen(CTX, "ohmic")),
    ("only the ohmic frozen where all are, and the reverse", lambda: S.freeze_range(CTX, "ohmic", "all", (900.0, 941.0))),
    ("conductivity of the metallic design, 27 W/(m K)", lambda: S.printed_conductivity(CTX, lam=27.0)),
    ("conduction number not reset", lambda: S.reset_scan(CTX, reset=False)),
    ("isothermal cells at the maximum temperatures", lambda: S.mean_temperature(CTX, "Tsmax")),
    ("a_a = 220 in the finite volumes only", lambda: S.one_d(CTX, replace(C0, a_a=220.0))),
    ("another stretching on the finest grid, 1-D", lambda: S.one_d(CTX, last_stretch=2.5)),
    ("another stretching on the coarsest grid, framed", lambda: S.framed_orders(CTX, first_stretch=2.5)),
    ("inlet enthalpy of the printed, not equilibrated, gas", lambda: S.energy(CTX, printed_inlet=True)),
    ("NumJac step 1e-3", lambda: S.jacobian(CTX, 1e-3)),
    ("sensitivity: 80 kJ/mol instead of the constant law", lambda: LAW80),
    ("near tie evaluated at f_r = 0.533", lambda: S.near_tie(CTX, C0.f_r)),
]
claims.define_rows([r_ for r_, _ in ROWS])
_s = time.time()
BREAK = []
for row, study in ROWS:
    Db = study()
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<56} {'failed':>6}  examples (claim: value with the defect)")
for r_, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<56} {len(hit):6d}  " + "; ".join(f"{m_}: {x_ if isinstance(x_, str) else format(x_, '.4g')}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the ohmic law or the area factor is the author's input. Why the area factor is near
# one half. That the co-flow gradient in Table 2 is a misprint, or what it should be. Over which length the paper took its gradients. What caused the printed air outlet flow or the
# cross-flow air outlet temperature. Any agreement with a measured cell: the paper itself calls its kinetics "preliminary" (p. 346). Anything
# at another load than 300 mA/cm², apart from the voltages and air ratios of the one run at 1000 mA/cm², or about stack ends, radiation, load changes or gas recycling (Figs. 4 to 9).

# %% [markdown]
# ## What pymrm adds
#
# No new physics: the paper solves the same balances with its own program, and in three dimensions and time as well. pymrm supplies the
# coupled steady solve: six fields in two dimensions and the voltage in one Newton system, built from the upwind, gradient and divergence operators, `NumJac`,
# `newton` and `continuation`, with `observed_orders`, `check_jacobian` and `find_roots` for the checks. That makes the scan over the unprinted inputs cheap. The
# reading of the maps and the table balances are the page's own and use SciPy.

# %% [markdown]
# ## Reuse
#
# - **Another flow arrangement:** `solve_cell(th, cfg, flow, nx, ny, n_frame)` with `flow` one of `"cross"`, `"co"`, `"counter"`; the streams, the load,
#   the kinetics and the heat transfer numbers are fields of `Config`.
# - **Another load:** scale `n_fuel` and `n_air` with `j_mean`; the utilisation then stays 85 % and the air ratio 7. With the fuel flow of Table 1 the
#   limit is 353 mA/cm²: above it the solve stops, and below it the utilisation changes with the load. The ohmic law was read at 300 mA/cm². At 1000 mA/cm² the
#   cell has cross-flow above co-flow, the reverse of the paper's Fig. 7; `high_load` in `studies.py` is this case, with the air flow set for a temperature rise.
# - **Another size:** the cell is square. Make the case with `replace(M.BASE, side=..., frame_width=..., n_fuel=..., n_air=...)` (m and mol/s), with both flows scaled
#   with the active area to keep the utilisation and the air ratio. Keep `ld` for a cell of the same build: it is conductivity times thickness. At twice the side and frame
#   width the solid temperatures then spread further in all three flows. Scaling `ld` with the area as well returns the voltages of the base case, which is a check and
#   not a larger cell of the same build.
# - **The stop "Non-finite residual: at the initial guess"** has five known causes. The gas has no carbon monoxide and no carbon dioxide (hydrogen and
#   steam, also with methane). The gas has no hydrogen and no carbon monoxide (methane and steam, also with carbon dioxide). The gas has too little steam for its
#   methane: with 0.65 mol of steam per mol of methane the tested gases solve, with 0.45 they do not. The current needs more fuel than the gas brings: check
#   `n_fuel` for the new composition. Or the solve starts from a cell with another gas, as `Runner` does: call `solve_cell` without `start`, or make
#   `Runner(th, base=cfg)`.
# - **Replace the ohmic law first.** `R_ohmic` uses an Arrhenius fit to resistance estimates from the paper's maps. For a real cell use its measured ohmic resistance with its temperature
#   dependence, contact resistances included.
# - **Choose the thermal inputs with care.** At 300 mA/cm² counter-flow has the highest voltage in every scan case, and the temperature extremes vary with the chosen inputs. They
#   need the real heat transfer coefficients and in-plane conductivity.
# - **Carry enthalpy fluxes including formation.** The solid balance is then the total balance and the conservative discretisation closes to the reported solver tolerance on the tested grids.
# - **Do not quote one grid.** The voltage converges at first order, and the coarse-grid cross-flow temperature minimum is sensitive to resolution. Use `richardson` on the
#   summaries (`Solution(cell, x).summary()`) of two grids, the second with twice the `nx`, `ny` and `n_frame` of the first; another ratio gives a wrong value without a message.
# - **The methane flux needs no lower bound.** It falls to nearly zero along the cell, and the solves of this page converge without a bound.
# - **Related pages:** `J3.1` (electrode kinetics), `J3.6` (membrane of a PEM fuel cell), `D3.1` and `D3.8` (methane reforming in packed beds), `C2.1` (kinetics of
#   steam methane reforming).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

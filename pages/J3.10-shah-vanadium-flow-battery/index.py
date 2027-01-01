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
# title: "Shah, Watt-Smith and Walsh (2008): a vanadium flow battery and what its vanadium balance allows"
# description: "A transient two-dimensional vanadium flow cell with two tanks. With the drawn charge times and a start at 5 % state of charge, a one-line vanadium balance derived on this page meets the discharge times the paper draws at 10 A and 1, 2 and 3 mL/s within 1.1 %. Eq. 34 of the paper allows one charge time for one state of charge where the paper prints three for three porosities."
# categories: [sec:J, struct:S4, struct:S6, struct:S7, struct:S10, tier:T2, data:tier4]
# date: 2026-12-22
# ---
#
# # Shah, Watt-Smith and Walsh (2008): a vanadium flow battery and what its vanadium balance allows
#
# **Catalog ID:** `J3.10` · **Structures:** `S4`, `S6`, `S7`, `S10` · **Tier:** T2
#
# A vanadium redox-flow battery stores its charge in two tanks and pumps the liquid through two porous
# electrodes. Shah, Watt-Smith and Walsh model one charge and discharge of such a cell in two dimensions. This
# page solves the charge and vanadium balances of that model with pymrm, without its water, pressure and proton
# balances and without migration and the diffusion current, and asks what sets the charge and discharge times, and whether the paper's
# statements on flow rate and porosity follow from them.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.10-shah-vanadium-flow-battery"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_convflux_upwind, BlockLayout and
# newton for the cell; checks.check_jacobian, checks.find_roots and checks.observed_orders.
import math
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


def up(x, digits=1):
    """Round up, for a bound in prose."""
    return math.ceil(x * 10**digits) / 10**digits


# %% [markdown]
# ## Background
#
# The negative electrolyte holds V(III) and V(II), the positive one V(IV) and V(V). Charging turns V(III)
# into V(II) and V(IV) into V(V); discharging does the reverse. The electrodes are porous carbon, and a proton
# conducting membrane separates them. Two numbers matter to a user: how long the battery can be charged and
# discharged at a given current, and at which voltage.
#
# The authors compare their model with one laboratory cell (10 cm by 10 cm, 250 mL per side) and then vary the
# pump and the porosity in the model. They report that a faster pump raises the coulombic efficiency, and that
# a lower porosity "significantly increases the time taken to reach an equivalent state of charge, as well as
# the coulombic efficiency" (p. 8097). Both are statements about times. A closed amount of vanadium and a fixed
# current leave little freedom for times, so they can be tested with a balance.

# %% [markdown]
# ## The published model
#
# Equation numbers are the paper's. Geometry (Fig. 1): collector 6 mm, negative electrode 4 mm, membrane
# 180 μm, positive electrode 4 mm, collector 6 mm across $x$; the liquid flows along $y$ from 0 to
# $h$ = 10 cm; the cell is 10 cm wide.
#
# **Reactions (1), (2).** V(III) + e⁻ ⇌ V(II) in the negative, VO²⁺ + H₂O ⇌ VO₂⁺ + 2 H⁺ + e⁻ in the positive
# electrode. The transfer current per volume $i$ is positive when anodic.
#
# **Vanadium (4), (5).** With the superficial velocity $v$ and $D^{eff}=\epsilon^{3/2}D$:
#
# $$\epsilon\,\frac{\partial c}{\partial t} + v\,\frac{\partial c}{\partial y}
#   - \nabla\cdot\left(D^{eff}\nabla c\right) = \pm\frac{i}{F},$$
#
# plus for V(III) and V(V), minus for V(II) and V(IV). The paper gives both species of one electrode the same
# $D$, so each pair adds up to a constant and one unknown per electrode is enough.
#
# **Charge (8), (9), (10), (13), (19).** $\nabla\cdot(\sigma^{eff}\nabla\phi_s) = i$ in the carbon,
# $\nabla\cdot(\kappa^{eff}\nabla\phi_e) = -i$ in the liquid, with $\sigma^{eff}=(1-\epsilon)^{3/2}\sigma_s$ and
# $\kappa^{eff}=(F^2/RT)\sum_i z_i^2 D_i^{eff}c_i$. Sulphate follows from electroneutrality (7). The membrane
# (17) is an ionic resistance.
#
# **Kinetics (20) to (24).** $i=\epsilon A F k\,(c_{ox}^s c_{red}^s)^{1/2}\left[e^{F\eta/2RT}-e^{-F\eta/2RT}\right]$
# with $\eta=\phi_s-\phi_e-E_0$ and the Nernst potential $E_0$. Inserting $E_0$ (with ln) removes the square root.
# With $u=F(\phi_s-\phi_e-E'_0)/RT$ and the film velocities $\gamma=D/d$ of (24):
#
# $$i=\frac{\epsilon A F k\left(c_{red}\,e^{u/2}-c_{ox}\,e^{-u/2}\right)}
#   {1+\epsilon k\left(e^{u/2}/\gamma_{red}+e^{-u/2}/\gamma_{ox}\right)}.$$
#
# **Tanks (33).** $V\,dc^{in}/dt=\omega\,(c^{out}-c^{in})$, with $c^{out}$ the outlet mean and
# $V=V_T-\epsilon h L_t L_w$ (p. 8093).
#
# **Current (31).** $I/(hL_w)$ enters uniformly at the outer collector faces, is zero during the 2 min of rest
# and is reversed in the discharge. The voltage is read between the two collector-electrode corners at $y=h$
# (p. 8093), and "The entire cell voltage curve in each calculation was shifted vertically upwards" by 131 mV
# (p. 8094), a fitted contact resistance.
#
# **Faraday's law (34).** With the state of charge SOC $=1-c_{av}/c_{III}^0$ over electrode and tank:
#
# $$c_{III}^0-c_{av}=\frac{I\,t_c}{F\,V_T}.$$
#
# The paper concludes: "The time to reach a given SOC (or 1 − c/c0) for a given current and volume is therefore
# directly proportional to the initial concentration" (p. 8094). Porosity and flow rate are not in it.
#
# **What the page derives (not in the paper).** In a slow discharge, electrode and tank fall together and the
# liquid leaves the electrode poorer in V(II) than it enters, by
# $\Delta=\dfrac{I}{F\omega}(1-b)$ with $b=\epsilon hL_tL_w/V_T$. The current can no longer be carried
# everywhere once the outlet has no V(II) left, so
#
# $$t_d=t_c+\frac{F V_T}{I}\left[c_{II}^0-\Delta\left(1-\frac b2\right)\right].$$
#
# It is an estimate and no upper bound: liquid that is still in the electrode can be used a little further.
#
# | symbol | code (`Case`) | symbol | code (`Case`) |
# |---|---|---|---|
# | $c_{III}^0=c_{IV}^0$ | `c_ox` | $k_1$, $k_2$ | `k1`, `k2` |
# | $c_{II}^0=c_V^0$ | `c_ch` | $\sigma_s$, $\sigma_{coll}$ | `sigma_s`, `sigma_coll` |
# | $\omega$, $I$ | `flow`, `current` | $D_{H^+}$ in the liquid, in the membrane | `D_H`, `D_Hm` |
# | $\epsilon$, $A$, $V_T$ | `eps`, `A`, `V_T` | $E'_{0,1}$, $E'_{0,2}$, shift | `E01`, `E02`, `shift` |

# %% [markdown]
# ## Parameters and assumptions
#
# The values of Tables 2 to 5 (p. 8091) that the model uses are the defaults of `Case` in `model.py`, each with its table. Two of
# the defaults are fits of the authors to a measured curve, "fitted only once (in the first simulation)" (p. 8094): $k_1$ and the
# 131 mV shift.
#
# **How the page reads the paper.** Most choices below have competing readings, scored further on.
#
# - **Pump.** The paper prints $\omega=v_{in}\epsilon A_{out}$ (p. 8093) while $v$ in Eqs. 5 and 6 is superficial.
#   The page uses $v=\omega/A_{out}$, with the tank at $\omega$.
# - **Eq. 22** prints $\log_{10}$ with the prefactor $RT/F$, and $c_{IV}/c_{IV}$. The page uses ln and
#   $c_V/c_{IV}$.
# - **Start.** Table 2 prints 1053 and 27 mol/m³ and a footnote: "This value is based on an initial state of
#   charge of 5%". 27 of 1080 is 2.5 %. The page uses the table for R1, R2 and R4, and tests the footnote in R3
#   with the 1053 mol/m³ of V(III) of the table and 55.42 mol/m³ of V(II), 5 % of the total. The V(II) of the start does not
#   enter the state of charge or a charge time; for the efficiencies of R4 both starts are printed.
# - **$V_T$** is 250 mL (Table 3 prints the unit m).
#
# **CHOSEN by the page, because the paper does not print it.**
#
# - The proton diffusivity in the electrolyte, needed in Eq. 10. The base value is 1.4e-9 m²/s, the only proton
#   value in the paper (for the membrane). Verdicts on voltages and times are repeated at 0 and at 9.31e-9 m²/s, the usual
#   infinite-dilution value at 25 °C of data handbooks (from general knowledge; no handbook was consulted).
# - The end of a discharge: 0.6 V. The paper gives "typically 0.8 V" for its experiments (p. 8088) and prints no
#   end voltage for the simulations. Of the run of Figs. 6 and 7 it says that at the end of the discharge "the initial state of
#   charge is recovered" (p. 8096), which takes a discharge as long as the charge; the drawn curves do not all end there (R4).
#   Where the drawn curves are scored, the last voltage read of each curve is used.
# - The ionic diffusivities of HSO₄⁻ and SO₄²⁻, which Table 5 lists "in the membrane", are used in the electrolyte.
#
# **Left out.** Water, pressure and proton balances, the migration of vanadium and the diffusion current of Eq. 9; the last
# two and the protons are estimated in R2. None of these changes the total vanadium of a side. Side reactions are absent from the paper's model too. The diffusive flux
# through the inlet plane is set to zero, so that Eq. 33 closes the vanadium balance exactly.

# %% [markdown]
# ## The data
#
# Everything read from a figure is DIGITISED for this page from the native 200 ppi images. Only
# `shah2008-measured-voltage` holds measurements. The drawn voltage curves, their end times, the contour
# crossings, the points taken from them and the concentration maps are **model results of the paper**: agreement
# with them tests a reading of the model, not the model.

# %%
def table(name, **kw):
    return load_data(f"shah2008-{name}.csv", page=PAGE, **kw)


DATA = {"points": table("electrode-maps", dtype={"map": str}), "contours": table("map-contours"),
        "conc": table("concentration-maps", dtype={"panel": str}).set_index("panel"),
        "events": table("drawn-events", dtype={"series": str}), "voltage": table("drawn-voltage", dtype={"series": str}),
        "measured": table("measured-voltage")}
for name in ("measured-voltage", "drawn-voltage", "drawn-events", "map-contours", "electrode-maps", "concentration-maps"):
    meta = load_meta(f"shah2008-{name}.csv", page=PAGE)
    print(f"{name:20s} reading error: {meta['acquisition']['estimated_error']}")
print(cite_data(meta))

# %% [markdown]
# ## PyMRM implementation
#
# One Newton system per time step holds everything (`FlowCell` in `model.py`), laid out with `BlockLayout`: the
# electronic potential of each collector plus electrode, V(III) and V(IV) over the total vanadium, the ionic
# potential of both electrodes and the two tank concentrations.
#
# - `construct_grad` and `construct_div` (`nu=0`, both axes) build the two charge balances and the diffusion.
#   Face conductivities are harmonic means; the membrane is an extra resistance on the one face between the
#   electrodes.
# - The current enters through the outward normal: in charge $\sigma\,d\phi_s/dx=+J$ at both outer faces, so
#   $d\phi/dn=-J/\sigma$ on the left and $+J/\sigma$ on the right.
# - `construct_convflux_upwind` carries vanadium along $y$. With `shapes_d` its inlet value is an unknown, the
#   tank, so recirculation is part of the constant matrix; the outlet is `{"outflow": True}`.
# - The charge balances fix the potentials up to a constant, so one $\phi_s$ is tied to zero.
# - `newton` gets the exact Jacobian, written by hand and checked against central differences (`check_jacobian`). Constant operators are assembled once; each iteration adds one sparse product with the local derivatives.
#
# Grid: 16 cells per electrode across, widths growing by 1.12 from both faces, 8 along the flow, 6 per
# collector. Time: variable-step BDF2, 0.5 s after each change of current, growing 1.5-fold up to 100 s,
# shortened where the voltage falls steeply.
#
# Before any result, the functions are checked against 271 values computed without this page's code.

# %%
_s = time.time()
RUNS = M.Runs()
CASES = M.check_cases(DATA)
SOLVED = {name: RUNS(p) for name, p in CASES.items()}
TIMES["13 check cycles"] = time.time() - _s
_s = time.time()
CV = {**M.closed_form_rows(), **M.start_rows(), **M.map_table(DATA),
      **M.cycle_rows(CASES, {k: v[0] for k, v in SOLVED.items()}, {k: v[1] for k, v in SOLVED.items()}, DATA)}
CHECK = assert_check_values(CV, page=PAGE)
TIMES["check rows"] = time.time() - _s
_fam = {"cycle rows (same kind of scheme)": [k for k in CHECK if k.startswith(("cycle_", "swap_"))],
        "t = 0+ (solve_bvp)": [k for k in CHECK if k.startswith(("E_start", "eta_neg", "eta_pos"))],
        "electrode of the maps (solve_bvp against pymrm)": [k for k in CHECK if k.startswith(("map_rms", "eta_x61"))]}
_fam["closed forms and arithmetic"] = [k for k in CHECK if not any(k in v for v in _fam.values())]
for label, names in _fam.items():
    print(f"{label:50s} {len(names):4d} rows, largest relative gap {max(abs(CHECK[k]) for k in names):.1e}")

# %% [markdown]
# The `cycle` rows come from a separate finite-volume cell (scipy, no pymrm), a scheme of the same kind as this one. They
# guard the transcription and are no independent evidence. The rows at t = 0+ and those of the map electrode
# come from `solve_bvp`, which shares no grid with pymrm.

# %%
# All studies, one function per group (model.py); the break table calls the same functions with a defect.
_s = time.time()
SIGMA_FIT, EPS_FIT = M.fit_maps(DATA)
STUDY = {
    "jac": (M.study_jacobian, {}), "soc": (M.study_soc, {}), "literal": (M.study_literal, {}),
    "closed": (M.study_closed, {}), "closed_0": (M.study_closed, {"D_H": 0.0}),
    "closed_93": (M.study_closed, {"D_H": 9.31e-9}), "closed_08": (M.study_closed, {"E": 0.8}),
    "closed_08_0": (M.study_closed, {"E": 0.8, "D_H": 0.0}), "closed_08_93": (M.study_closed, {"E": 0.8, "D_H": 9.31e-9}),
    "closed_0_fine": (M.study_closed, {"D_H": 0.0, "only": "porosity 0.6", "nx": 24, "ny": 16, "dt_max": 20.0}),
    "balance": (M.study_balance_drawn, {}), "balance_table": (M.study_balance_drawn, {"start": {}}),
    "current": (M.study_current, {}), "current_low": (M.study_current_low, {}), "current_low_0": (M.study_current_low, {"D_H": 0.0}),
    "current_low_93": (M.study_current_low, {"D_H": 9.31e-9}), "short": (M.study_short_charge, {}), "limit": (M.study_charge_limit, {}), "gap_protons": (M.study_gap_protons, {}), "defaults": (M.study_start_defaults, {}), "charge_only": (M.study_charge_only, {}), "measured": (M.study_measured, {}), "ratio": (M.study_drawn_ratio, {}),
    "start": (M.study_start, {}), "drawn": (M.study_drawn_times, {}), "soc5": (M.study_start_soc, {}),
    "cell": (M.study_start_cell, {"names": ("w1", "w2", "w3", "c1440"), "check": True}),
    "cell_0": (M.study_start_cell, {"D_H": 0.0}), "cell_93": (M.study_start_cell, {"D_H": 9.31e-9}),
    "printed": (M.study_drawn_times, {"t_first": 2017.0}), "printed_table": (M.study_drawn_times, {"t_first": 2017.0, "start": {}}),
    "drawn_table": (M.study_drawn_times, {"start": {}}), "drawn_0": (M.study_drawn_times, {"D_H": 0.0}),
    "drawn_93": (M.study_drawn_times, {"D_H": 9.31e-9}), "flow": (M.study_flow, {}),
    "ce": (M.study_efficiency, {}), "ce_0": (M.study_efficiency, {"D_H": 0.0}),
    "ce_93": (M.study_efficiency, {"D_H": 9.31e-9}), "ce_08": (M.study_efficiency, {"E": 0.8}), "ce_1016": (M.study_efficiency, {"E": 1.016}),
    "ce_drawn": (M.study_efficiency_drawn, {}), "ce_drawn_0": (M.study_efficiency_drawn, {"D_H": 0.0}),
    "ce_drawn_93": (M.study_efficiency_drawn, {"D_H": 9.31e-9}),
    "ce_5": (M.study_efficiency, {"start": M.START5}), "meanings": (M.study_soc_meanings, {}), "dis08": (M.study_discharge_08, {}),
    "maps": (M.study_map_balance, {}), "scaled": (M.study_tank_scaled, {}),
    "scaled_2": (M.study_tank_scaled, {"flow": 2e-6, "t": 2045.0}), "protons": (M.study_protons, {}), "mapflow": (M.study_map_flow, {}),
    "mapk": (M.study_map_k, {}), "recovered": (M.study_map_recovered, {"sigma_s": SIGMA_FIT}),
    "tables": (M.study_map_tables, {}), "swap": (M.study_swap, {}), "swap_0": (M.study_swap, {"D_H": 0.0}),
    "swap_93": (M.study_swap, {"D_H": 9.31e-9}), "both": (M.study_swap, {"k2": 3e-9}), "times": (M.study_times_kinetics, {}),
    "times_08": (M.study_times_kinetics, {"E": 0.8}), "rest": (M.study_rest, {}),
    "vstart": (M.study_voltage_start, {}), "order": (M.study_start_order, {}), "order_y": (M.study_order_y, {}),
    "grid": (M.study_grid, {}), "height": (M.study_reading_height, {}),
    "height_2": (M.study_reading_height, {"flow": 2e-6}),
}
S = {name: f(RUNS, DATA, **kw) for name, (f, kw) in STUDY.items()}
S["closure"] = M.study_closure(RUNS, DATA)
if RUNS.retries:
    raise RuntimeError(f"{RUNS.retries} Newton solves had to be repeated with a shorter step")
TIMES["studies"] = time.time() - _s
print(f"{len(RUNS.store)} marches, Newton solves repeated with a shorter step: {RUNS.retries}")

# %%
_t = [abs(S["drawn_table"][f"c5_gap_{k}"]) for k in (1, 2, 3)]
say("""
**At 10 A, a count of the vanadium gives the discharge times that this paper draws for three pump rates, but only one charge
time where the paper prints three for three porosities.** A vanadium flow battery stores its charge in dissolved vanadium, pumped
from two tanks through a cell with porous electrodes. In the count, derived on this page, a discharge ends when the liquid leaving
the cell has no charged vanadium left: with the charge times read from the paper's curves and a start at 5 % state of charge (a
footnote of the paper), its largest gap to the discharge times drawn for 1, 2 and 3 mL/s is <<bal:.2f>> %. For the charge, the
paper's Eq. 34 gives one time for one state of charge at the same current, volume and concentration, whatever the porosity. The
paper prints 1796 s at porosity 0.8, 2017 s at 0.68 and 2311 s at 0.6 for "an equivalent state of charge".

- **The balance.** This count contains no kinetics, no conductivity and no end voltage. From the 2.5 % of the paper's table instead of the
  5 % of the footnote its gaps are <<bl:.1f>> to <<bh:.1f>> % (R3). It is not a prediction of a real cell: it is <<ml:.0f>> to <<mh:.0f>> % longer than
  the discharges measured at 1 mL/s (R3).
- **The 2-D cell** solved here checks the balance at 10 A in five cases, 1 to 3 mL/s and porosity 0.6 to 0.8: the two agree within
  <<c3:.1f>> % down to 0.6 V and within <<c308b:.1f>> % down to 0.8 V, the paper's typical minimum. Run to the last voltage of
  each drawn curve, the cell meets the drawn times within <<c5:.1f>> % from the 5 % start and misses them by <<lo:.1f>> to <<hi:.1f>> % from the
  2.5 % start. At the printed charge time of 2017 s its gap at 1 mL/s is <<g17:.1f>> %.
- The cell's numbers hold for the CHOSEN proton diffusivity, 1.4e-9 m²/s. At 0 the balance is within <<c30:.1f>> % of the cell and
  the cell within <<c50:.1f>> % of the drawn times; at 9.31e-9 m²/s within <<c393:.1f>> % and <<c593:.1f>> %.
- The end voltage and the current matter. To 0.8 V the balance is off by up to <<c308:.1f>> % (porosity 0.6, proton diffusivity 0), and
  tenfold smaller rate constants change the discharge time about as much as the step from 1 to 2 mL/s does (R3). At 20 A, after the
  same charge in half the time, the cell reaches 0.6 V <<i20:.1f>> % before the balance.
- The paper's maps at 2311 s and 1796 s show nearly the same state of charge, <<m6:.3f>> and <<m8:.3f>> (R4).
- With the printed specific area, the paper's maps contain a rate constant near <<k:.0f>>e-9 m/s in the negative
  electrode, where Table 4 prints 1.75e-7 m/s (R5). Interchanging the two constants of the table moves the voltage by at
  most <<swap:.1f>> mV between 60 and 3700 s over the three proton diffusivities (<<sw:.1f>> mV at 1.4e-9 m²/s), so the voltage does not tell which electrode is slow; 3e-9 m/s in both
  electrodes moves it by up to <<both:.0f>> mV (proton diffusivity 1.4e-9 m²/s).
""", bal=S["balance"]["c22_balance_max_gap"], bl=S["balance_table"]["c22_balance_min_gap"], bh=S["balance_table"]["c22_balance_max_gap"],
    ml=S["measured"]["c24_measured_min"], mh=S["measured"]["c24_measured_max"], i20=-S["current"]["c23_gap_20A"],
    m6=S["maps"]["soc"][list(M.MAPS).index("11 left")], m8=S["maps"]["soc"][list(M.MAPS).index("11 right")],
    c3=up(100 * S["closed"]["c3_max_gap"]), c308b=up(100 * S["closed_08"]["c3_max_gap"]), both=up(S["both"]["c13_max_dE"], 0),
    c5=up(S["drawn"]["c5_max_gap"]), lo=min(_t), hi=max(_t),
    c30=up(100 * S["closed_0"]["c3_max_gap"]), c50=up(S["drawn_0"]["c5_max_gap"]),
    c393=up(100 * S["closed_93"]["c3_max_gap"]), c593=up(S["drawn_93"]["c5_max_gap"]),
    c308=up(100 * max(S[k]["c3_max_gap"] for k in ("closed_08", "closed_08_0", "closed_08_93"))),
    k=(S["mapk"]["c10_k_min"] + S["mapk"]["c10_k_max"]) / 2,
    swap=up(max(S[k]["c13_max_dE"] for k in ("swap", "swap_0", "swap_93"))), sw=up(S["swap"]["c13_max_dE"]),
    g17=S["printed"]["c5_gap_1"])

# %% [markdown]
# ## Results
#
# ### R1. The balances
#
# The paper reports SOC 0.794 after 2017 s, "identical to the simulated value of 0.794" (p. 8094), for
# $c_{III}^0$ = 1080 mol/m³.

# %%
P0 = M.Case()
print(f"{'SOC after 2017 s':58s} porosity 0.6     0.68      0.8")
_tank = M.study_soc(RUNS, DATA, tank=lambda e: e)
for label, o in (("v = omega/A_out, tank at omega (used)", S["soc"]), ("tank at eps omega, electrode at omega", _tank)):
    print(f"{label:58s}          {o['soc_0.6']:.4f}   {o['soc_0.68']:.4f}   {o['soc_0.8']:.4f}")
print(f"{'literal: v = omega/(eps A_out), tank at omega':58s}                   {S['literal']['c2_soc_literal']:.4f}")
print(f"\nEq. 34 for 2017 s: {M.soc_faraday(P0):.4f} with 1053 mol/m3 (Table 2), {CV['soc_faraday_c1080']:.4f} with 1080 mol/m3 (text)")
print(f"charge passed {CV['faraday_moles_2017s']:.4f} mol (printed 0.209)")
say("""
- The printed 0.794 follows from the 1053 mol/m³ of Table 2. With the 1080 of the text Eq. 34 gives <<s80:.3f>>.
- With $v=\\omega/A_{out}$ the cell returns <<s:.4f>> for all three porosities. That is an identity: any model that
  passes on all converted V(III) between electrode and tank does. The literal pump equation sends $\\omega/\\epsilon$ through the
  electrode and $\\omega$ through the tank: part of the converted V(III) is not passed on, Eq. 34 fails and the SOC is <<l:.3f>>.
""", s80=CV["soc_faraday_c1080"], s=S["soc"]["c2_soc_superficial"], l=S["literal"]["c2_soc_literal"])

# %% [markdown]
# ### R2. The two-dimensional cell

# %%
cell, run = RUNS(P0)
xs = run["state"]["charge"]
c3 = cell.layout.view(xs, "c_neg") * P0.c_tot
x_mm = 6 + 1e3 * (cell.x_ion[1:17] + cell.x_ion[:16]) / 2
y_cm = 100 * (cell.y_f[1:] + cell.y_f[:-1]) / 2
i_all = cell.rate(cell.P_c @ xs, cell.P_u @ xs)[0].reshape(32, 8)[:16]
u_neg = (cell.P_u @ xs).reshape(32, 8)[:16]
eta = 1e3 * (u_neg - np.log(c3 / (P0.c_tot - c3))) / P0.f
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, layout="constrained")
for a, z, t in zip(ax, (c3, -i_all * 1e-6, eta), ("V(III), mol/m³", "transfer current |i|, A/cm³", "overpotential, mV")):
    m = a.contourf(x_mm, y_cm, z.T, 14, cmap="viridis")
    fig.colorbar(m, ax=a)
    a.set(title=t, xlabel="x, mm (6: collector, 10: membrane)")
ax[0].set_ylabel("y, cm (0: inlet)")
fig.suptitle("Negative electrode at the end of the charge, values of Tables 2 to 5")
plt.show()
print(f"V(III) in electrode: {c3.min():.0f} to {c3.max():.0f} mol/m3; tank {P0.c_tot * cell.layout.view(xs, 'tank')[0]:.0f} mol/m3")
print(f"|i| in the cell next to the collector / next to the membrane, inlet row: {-i_all[0, 0] * 1e-6:.3f} / {-i_all[-1, 0] * 1e-6:.3f} A/cm3")
_field = P0.J / M.kappa(P0, P0.c_ox)
_shift = P0.eps**1.5 * P0.D_neg * 3 * P0.f * _field / P0.eps * (P0.eps * P0.V_e / P0.flow)
_grad = np.abs(np.diff(c3, axis=0) / np.diff(x_mm * 1e-3)[:, None]).max()
_idiff = M.F * P0.eps**1.5 * P0.D_neg * _grad / P0.J
say("""
V(III) falls along the flow, from the tank value at the inlet. With the printed parameters the reaction is strongest next
to the membrane; in the paper's maps it is strongest next to the collector (R5). Where the voltage is read matters: between the
corners at $y=h$, as the paper does, it is <<a:.0f>> mV higher than at $y=0$ at the end of the charge at 1 mL/s
and <<b:.0f>> mV higher at 2 mL/s.

Three estimates of what is left out. Migration in a field of <<fi:.0f>> V/m moves V(III) by <<sh:.2f>> mm while the liquid passes
the electrode, against 4 mm of thickness; the vanadium part of the diffusion current reaches <<di:.1f>> % of the current density where the
concentration gradient is steepest at the end of the charge. These two concern the vanadium balance, not the voltage.

The third is the proton balance. Table 1 (p. 8089) lists the proton source, two per electron,
under the negative electrode and none under the positive one; reaction (2) frees the protons in the positive electrode, and the page
follows the reaction. With one proton crossing the membrane per electron, each side
gains <<dp:.0f>> mol/m³ of protons on 1200 during the charge. In Eq. 10 that raises the ionic conductivity at the end of the
charge by <<r1:.0f>> % in the negative and <<r2:.0f>> % in the positive electrode. With that composition during the whole cycle the voltage changes
by <<e1:+.0f>> mV at the end of the charge and by <<e2:+.0f>> mV 60 s into the discharge, and the discharge takes <<t8:.0f>> s longer to 0.8 V and
<<t6:.0f>> s longer to 0.6 V. For the discharge times this is probably an upper bound, because the protons are used up again.
""", dp=S["protons"]["c21_protons"], r1=100 * S["protons"]["c21_kappa_neg"], r2=100 * S["protons"]["c21_kappa_pos"],
    e1=S["protons"]["c21_dE_end"], e2=S["protons"]["c21_dE_dis"], t8=S["protons"]["c21_dt_08"], t6=S["protons"]["c21_dt_06"], a=S["height"]["c19_height"], b=S["height_2"]["c19_height"], fi=_field, sh=1e3 * _shift, di=100 * _idiff)

# %% [markdown]
# ### R3. The flow rate
#
# The paper: "These results suggest that as the flow rate is increased the coulombic efficiency improves", and
# "the relative gain in coulombic efficiency decreases as the flow rate is increased" (p. 8096). The comparison
# uses the drawn curves of Figs. 2 and 8 (DIGITISED, model curves).

# %%
EV = M.drawn_events(DATA["events"])
w = np.linspace(0.6, 4, 200)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4), layout="constrained")
for start, color, lab in (({}, "tab:blue", "start of Table 2 (2.5 %)"), (M.START5, "tab:orange", "start at 5 %")):
    ax[0].plot(w, [M.discharge_time(replace(P0, flow=q * 1e-6, **start)) for q in w], color=color, label=f"balance, {lab}")  # no end voltage in it
    ax[0].plot([1, 2, 3], [RUNS.t_d(replace(P0, flow=k * 1e-6, t_charge=EV[f"w{k}"][0], **start), EV[f"w{k}"][2])
                           + P0.t_charge - EV[f"w{k}"][0] for k in (1, 2, 3)], "o", color=color, label=f"2-D cell, {lab}")
ax[0].plot([1, 2, 3], [EV[f"w{k}"][1] + P0.t_charge - EV[f"w{k}"][0] for k in (1, 2, 3)], "kx", ms=9,
           label="drawn in the paper (digitised)")
ax[0].set(xlabel="flow rate, mL/s", ylabel="discharge time, s (referred to 2017 s of charge)",
          title="cell and drawn curve to the last voltage read:\n"
          + ", ".join(f"{EV[f'w{k}'][2]:.2f}" for k in (1, 2, 3)) + " V; balance to an empty outlet")
ax[0].legend(fontsize=8)
for k, color in ((1, "tab:blue"), (2, "tab:green"), (3, "tab:red")):
    p = replace(P0, flow=k * 1e-6, t_charge=EV[f"w{k}"][0], **M.START5)
    r_ = RUNS(p)[1]
    ax[1].plot(r_["t"] / 60, r_["E"], color=color, label=f"2-D cell, {k} mL/s")
    q = DATA["voltage"][(DATA["voltage"]["figure"] == 8) & (DATA["voltage"]["series"] == f"flow {k}")]
    ax[1].plot(q["t_min"], q["E_V"], "x", color=color)
ax[1].plot([], [], "kx", label="drawn in Fig. 8 (digitised)")
ax[1].set(xlabel="time, min", ylabel="cell voltage, V", ylim=(0.55, 1.9), title="start at 5 %")
ax[1].legend(fontsize=8)
plt.show()

print("discharge time to 0.6 V, 2-D cell over balance, minus 1 (%)")
for key, lab in (("closed_0", "D_H+ 0"), ("closed", "D_H+ 1.4e-9"), ("closed_93", "D_H+ 9.31e-9"), ("closed_08", "D_H+ 1.4e-9, to 0.8 V"),
                 ("closed_08_0", "D_H+ 0, to 0.8 V"), ("closed_08_93", "D_H+ 9.31e-9, to 0.8 V")):
    print(f"  {lab:24s}", "  ".join(f"{n} {100 * g:+.2f}" for n, g in S[key]["gaps"].items()))
print("  porosity 0.6, D_H+ 0, to 0.6 V: "
      f"{-100 * S['closed_0']['c3_max_gap']:+.2f} on the page grid, {-100 * S['closed_0_fine']['c3_max_gap']:+.2f} on 24 x 16 cells with 20 s steps")
print("\ndrawn curves               " + "".join(f"{lab:>12s}" for lab in ("1 mL/s", "2 mL/s", "3 mL/s", "1440 mol/m3")))
for j, (lab, fmt) in enumerate((("charge time, s", ".0f"), ("discharge time, s", ".0f"), ("last voltage read, V", ".2f"))):
    print(f"  {lab:25s}" + "".join(f"{format(EV[n][j], fmt):>12s}" for n in ("w1", "w2", "w3", "c1440")))
print("\nbalance (no end voltage in it) at the drawn charge times: discharge time at 1, 2, 3 mL/s (s), gap to the drawn time (%), steps (s)")
for key, lab in (("balance", "start 5 %"), ("balance_table", "start of Table 2")):
    o = S[key]
    print(f"  {lab:28s}", "  ".join(f"{t:.0f}" for t in o["t"]), "  ", "  ".join(f"{g:+.2f}" for g in o["gaps"]), f"   {o['steps'][0]:.0f}, {o['steps'][1]:.0f}")
print(f"  {'drawn':28s}", "  ".join(f"{t:.0f}" for t in S["balance"]["drawn"]))
print("\ndischarge time to the last voltage read, 2-D cell over drawn, minus 1 (%), at 1, 2, 3 mL/s; steps 1 to 2 and 2 to 3 mL/s (s)")
for key, lab in (("drawn", "start 5 %"), ("drawn_0", "start 5 %, D_H+ 0"), ("drawn_93", "start 5 %, D_H+ 9.31e-9"), ("drawn_table", "start of Table 2"),
                 ("printed", "start 5 %, 2017 s at 1 mL/s"), ("printed_table", "Table 2, 2017 s at 1 mL/s")):
    print(f"  {lab:28s}", "  ".join(f"{S[key][f'c5_gap_{k}']:+.2f}" for k in (1, 2, 3)), f"   {S[key]['c6_cell_12']:.0f}, {S[key]['c6_cell_23']:.0f}")
print(f"  {'drawn':28s}                       {S['drawn']['c6_drawn_12']:.0f}, {S['drawn']['c6_drawn_23']:.0f}")
print("\nstart V(II) that the drawn times need, % of the V(III) (1080 or 1440 mol/m3), at 1, 2, 3 mL/s and for the 1440 case")
print(f"  {'balance (empty outlet)':34s}", "  ".join(f"{S['start']['start'][n]:.2f}" for n in ("w1", "w2", "w3", "c1440")))
for key, lab in (("cell_0", "D_H+ 0"), ("cell", "D_H+ 1.4e-9"), ("cell_93", "D_H+ 9.31e-9")):
    print(f"  {'cell to last voltage, ' + lab:34s}", "  ".join(f"{S[key][f'c4_cell_{n}']:.2f}" for n in ("1", "2", "3", "1440") if f"c4_cell_{n}" in S[key]))
print(f"  marched from these starts, the cell meets the drawn times within 0.1 s (here {S['cell']['miss']:.0e} s)")
if S["cell"]["miss"] > 0.1:
    raise RuntimeError("the start read backwards does not return the drawn time")
for key, lab in (("times", "0.6 V"), ("times_08", "0.8 V")):
    print(f"\nchange of the discharge time to {lab}, s: flow 1 to 2 mL/s {S[key]['flow']:+.0f}; " +
          ", ".join(f"{n} {v:+.0f}" for n, v in S[key]["change"].items()))

# %%
say("""
- **The balance meets the drawn times.** This is the closed form derived on this page, not Eq. 34 of the paper. At the drawn charge times and from the 5 % start it gives <<t1b:.0f>>, <<t2b:.0f>> and <<t3b:.0f>> s
  against <<t1d:.0f>>, <<t2d:.0f>> and <<t3d:.0f>> s drawn at 1, 2 and 3 mL/s, gaps of <<g1b:+.2f>>, <<g2b:+.2f>> and <<g3b:+.2f>> %. Its steps are <<s1b:.0f>> and
  <<s2b:.0f>> s against <<d1:.0f>> and <<d2:.0f>> s: a small gap in a time is a large one in a step.
  Most of the discharge time is simply the charge time, the first term of the balance: taken alone it misses the drawn times by
  <<co1:+.1f>>, <<co2:+.1f>> and <<co3:+.1f>> %.
- **Measured discharges are shorter.** At 1 mL/s the measured voltage (Figs. 2 and 8, DIGITISED) falls to 0.6 V between <<ms:.0f>> and
  <<mm:.0f>> s after the rest; the end of the rest lies between two points. The balance gives <<bt:.0f>> s from the start of Table 2 and <<bf:.0f>> s
  from the 5 % start after the printed 2017 s, <<ml:.0f>> to <<mh:.0f>> % longer. The page did not test the cause.
- **Higher current.** At 20 A, after the same charge in half the time, the discharge time of the cell to 0.6 V differs from the balance
  by <<i20:+.1f>> %; at a proton diffusivity of 0 and 9.31e-9 m²/s by <<i0:+.1f>> and <<i9:+.1f>> %. The voltage is lower at 20 A and passes
  0.6 V before the vanadium runs out: to 0.4 and 0.2 V the gap is <<l4:+.1f>> and <<l2:+.1f>> % (<<l40:+.1f>> and <<l20:+.1f>> % at a proton
  diffusivity of 0, <<l49:+.1f>> and <<l29:+.1f>> % at 9.31e-9 m²/s).
- **Short charges.** At 10 A and 1 mL/s the cell runs <<sg3:.0f>> s longer to 0.6 V than the balance (<<sg9:.0f>> s at a proton diffusivity
  of 9.31e-9 m²/s, after 2017 s), after a charge of 300 s as after 2017 s. After 300 s that is <<sh:.0f>> % of the discharge.
- **The balance carries the effect.** After the same charge, the cell gains <<g1:.0f>> s of discharge from 1 to 2 mL/s
  and <<g2:.0f>> s from 2 to 3 mL/s. Their ratio is <<r:.2f>>; the balance gives exactly 3, because the loss goes as
  $1/\\omega$. In the model the diminishing gain is this $1/\\omega$. The drawn curves of Fig. 8 gain <<d1:.0f>> and <<d2:.0f>> s; they also
  differ in charge time and in the last voltage read. Run the same way from the 5 % start, the cell gains <<m1:.0f>> and
  <<m2:.0f>> s (<<a1:.0f>> and <<a2:.0f>> s at a proton diffusivity of 0, <<b1:.0f>> and <<b2:.0f>> s at 9.31e-9 m²/s).
- **The balance against the cell.** The CHOSEN 1.5 % window (to 0.6 V, five cases) holds at proton diffusivities of 1.4e-9 and
  9.31e-9 m²/s. At 0 the largest gap (porosity 0.6) is <<c30:.2f>> % on the page grid and <<c30f:.2f>> % on 24 x 16 cells with 20 s steps:
  on the window, so no verdict.
- **One start for the state of charge and the drawn times.** The 1053 mol/m³ of V(III) of Table 2 with 55.42 mol/m³ of V(II), 5 %
  of the total, gives the printed 0.794 (<<soc:.4f>>) and meets the drawn times at 1, 2 and 3 mL/s with gaps of <<e1:+.2f>>, <<e2:+.2f>> and
  <<e3:+.2f>> %, inside the CHOSEN 2 %. At a proton diffusivity of 0 the gaps at 2 and 3 mL/s are <<z2:+.2f>> and <<z3:+.2f>> %, the first
  on the edge of it and the second outside.
  The V(III) label 1111.8 of Fig. 3d lies above the total of this start, <<tot:.1f>> mol/m³.
- **The start read backwards.** Starts are given here in % of the V(III), 1080 or 1440 mol/m³ as the paper names the cases. Taken to the
  last voltage read of each drawn curve (<<v1:.2f>>, <<v2:.2f>> and <<v3:.2f>> V, and <<v4:.2f>> V for the 1440 case of Fig. 2), the 2-D cell needs a
  start at <<n1:.1f>>, <<n2:.1f>>, <<n3:.1f>> and <<n4:.1f>> %. At a proton diffusivity of 0 it is <<y1:.1f>>, <<y2:.1f>> and <<y3:.1f>> % at 1, 2 and
  3 mL/s, at 9.31e-9 m²/s <<h1:.1f>>, <<h2:.1f>> and <<h3:.1f>> %. All lie nearer to the 5 % of the footnote than to the 2.5 % of the table; at 0 the
  starts at 2 and 3 mL/s leave the CHOSEN window of 3.75 to 6.25 %. The balance alone, which runs to an empty outlet whatever the end voltage, gives
  <<s1:.1f>> to <<s2:.1f>> %. Reading the event times to 0.1 min is worth about 0.25 %.
- **The charge time.** The comparison uses the charge times as drawn, <<t1:.0f>>, <<t2:.0f>> and <<t3:.0f>> s. The paper prints 2017 s for
  1 mL/s; with it the gap at 1 mL/s is <<p1:+.1f>> % from the 5 % start and <<p2:+.1f>> % from the table's, so the evidence for the 5 %
  comes from the curves at 2 and 3 mL/s.
- **Kinetics and conductivity.** Down to 0.6 V, dividing or multiplying both rate constants by ten, interchanging them, or
  taking either bound of the proton diffusivity moves the discharge time by at most <<q6:.0f>> % of what the step from 1 to
  2 mL/s does. Down to 0.8 V that becomes <<q8:.0f>> %: they mainly shift the voltage, and a higher end voltage turns that
  shift into time.
""", **{f"t{k}b": S["balance"]["t"][k - 1] for k in (1, 2, 3)}, **{f"t{k}d": S["balance"]["drawn"][k - 1] for k in (1, 2, 3)},
    **{f"g{k}b": S["balance"]["gaps"][k - 1] for k in (1, 2, 3)}, s1b=S["balance"]["steps"][0], s2b=S["balance"]["steps"][1],
    ms=S["measured"]["t_short"], mm=S["measured"]["t_long"], bt=S["measured"]["t_table"], bf=S["measured"]["t_five"],
    ml=S["measured"]["c24_measured_min"], mh=S["measured"]["c24_measured_max"],
    **{f"co{k}": S["charge_only"][f"c27_charge_only_{k}"] for k in (1, 2, 3)}, sh=S["short"]["c26_short_300s"], sg3=S["short"]["c26_gap_s_300"], sg9=S["gap_protons"]["gap6_1"],
    **{f"l{v}{t}": S[f"current_low{k}"][f"c23_gap_20A_0{v}V"] for v in (4, 2) for t, k in (("", ""), ("0", "_0"), ("9", "_93"))},
    i20=S["current"]["c23_gap_20A"], i0=S["current"]["c23_gap_20A_dh0"], i9=S["current"]["c23_gap_20A_dh93"],
    g1=S["flow"]["c6_gain_12"], g2=S["flow"]["c6_gain_23"], r=S["flow"]["c6_ratio"], s1=S["start"]["c4_min_start"],
    s2=S["start"]["c4_max_start"], z2=S["drawn_0"]["c5_gap_2"], z3=S["drawn_0"]["c5_gap_3"],
    d1=S["drawn"]["c6_drawn_12"], d2=S["drawn"]["c6_drawn_23"], m1=S["drawn"]["c6_cell_12"], m2=S["drawn"]["c6_cell_23"],
    a1=S["drawn_0"]["c6_cell_12"], a2=S["drawn_0"]["c6_cell_23"], b1=S["drawn_93"]["c6_cell_12"], b2=S["drawn_93"]["c6_cell_23"],
    soc=S["soc5"]["c5_soc_start"], tot=sum(M.START5.values()), p1=S["printed"]["c5_gap_1"], p2=S["printed_table"]["c5_gap_1"],
    n4=S["cell"]["c4_cell_1440"], v4=EV["c1440"][2], **{f"e{k}": S["drawn"][f"c5_gap_{k}"] for k in (1, 2, 3)},
    **{f"{a}{k}": S[key][f"c4_cell_{k}"] for a, key in (("n", "cell"), ("y", "cell_0"), ("h", "cell_93")) for k in (1, 2, 3)},
    **{f"t{k}": EV[f"w{k}"][0] for k in (1, 2, 3)}, **{f"v{k}": EV[f"w{k}"][2] for k in (1, 2, 3)},
    c30=100 * S["closed_0"]["c3_max_gap"], c30f=100 * S["closed_0_fine"]["c3_max_gap"], q6=up(100 * S["times"]["c20_time_ratio"], 0), q8=up(100 * S["times_08"]["c20_time_ratio"], 0))

# %% [markdown]
# ### R4. The porosity
#
# Section 4.3 of the paper varies the porosity and says: "Note that the total volume of electrolyte was the same in all
# cases" (p. 8097). It then attributes the times to the reaction rate: "the lower bulk reaction rate in going from
# ϵ = 0.8 to ϵ = 0.6 significantly increases the time taken to reach an equivalent state of charge, as well as the
# coulombic efficiency (the charge times are 2311 s for ϵ = 0.6, 2017 s for ϵ = 0.68 and 1796 s for ϵ = 0.8)"
# (p. 8097). The result below rests on the first sentence.

# %%
PRINTED = {0.6: 2311.0, 0.68: 2017.0, 0.8: 1796.0}
print("porosity   printed charge time   Eq. 34 for the SOC of 2017 s   SOC by Eq. 34 at the printed time")
for e, t in PRINTED.items():
    print(f"{e:8.2f} {t:17.0f} s {2017.0:23.0f} s {M.soc_faraday(P0, t):30.3f}")
print("\nconcentration maps at the end of charge (DIGITISED)   Fig. 11a   Fig. 9a   Fig. 11b")
_o = ("11 left", "9", "11 right")
print("porosity, printed time                                " + "".join(f"  {M.MAPS[m][2]:.2f}, {M.MAPS[m][3]:.0f} s" for m in _o))
_soc = dict(zip(M.MAPS, S["maps"]["soc"]))
print(f"{'state of charge of the map (1053 mol/m3)':52s}" + "".join(f"{_soc[m]:11.3f}" for m in _o))
for c0 in (1053.0, 1080.0):
    print(f"{f'V(III) lost / supplied by the current, start {c0:.0f}':52s}" + "".join(f"{S['maps']['closure'][m, c0]:11.3f}" for m in _o))
print("\ncoulombic efficiency after 2017 s of charge, porosity 0.6, 0.68, 0.8")
for key, lab in (("ce_0", "D_H+ 0"), ("ce", "D_H+ 1.4e-9"), ("ce_93", "D_H+ 9.31e-9"), ("ce_08", "D_H+ 1.4e-9, to 0.8 V"),
                 ("ce_1016", "D_H+ 1.4e-9, to 1.016 V"), ("ce_5", "D_H+ 1.4e-9, start 5 %")):
    print(f"  {lab:24s}", "  ".join(f"{v:.4f}" for v in S[key]["ce"]))
print("\nthe cell after the drawn charge times of Fig. 10 (" + ", ".join(f"{t:.0f}" for t in S["ce_drawn"]["t_charge"]) + " s): discharge over charge time")
print(f"  {'porosity 0.6, 0.68, 0.8':32s}{'to 1.016 V':>24s}{'to 0.8 V':>24s}{'to 0.6 V':>24s}")
for key, lab in (("ce_drawn_0", "D_H+ 0"), ("ce_drawn", "D_H+ 1.4e-9"), ("ce_drawn_93", "D_H+ 9.31e-9")):
    print(f"  {lab:32s}" + "".join(f"{'  '.join(f'{S[key][n.format(k)]:.3f}' for k in ('06', '068', '08')):>24s}"
                                    for n in ("c28_cell_{}_1016", "to_08V_{}", "c28_cell_{}_06V")))
_r = S["ratio"]
print("\ndrawn curves of Fig. 10: discharge over charge time, each after its own charge (DIGITISED, +-0.01)")
print(f"  {'to 1.016 V':24s}", "  ".join(f"{_r[f'c25_drawn_{k}']:.2f}" for k in ("06", "068", "08")))
print(f"  {'to 0.8 V':24s}", "  ".join(["none", *(f"{_r[f'c25_drawn_{k}_08V']:.2f}" for k in ("068", "08"))]))
print(f"last point of all drawn curves (Figs. 2, 8, 10): discharge over charge time {_r['ends'][0]:.2f} to {_r['ends'][1]:.2f}")
print("\ncharge time (s) after which a quantity has the value of porosity 0.68 after 2017 s      0.6     0.8")
for tag, lab in (("outlet", "V(III) at the outlet"), ("mean", "V(III), mean of the electrode"), ("tank", "V(III) in the tank"), ("voltage", "cell voltage")):
    print(f"  {lab:80s}{S['meanings'][f'c8_{tag}_06']:8.0f}{S['meanings'][f'c8_{tag}_08']:8.0f}")
print(f"  {'V(III) at the outlet, porosity 0.68 at 2 mL/s':80s}{S['meanings']['c8_outlet_2mL']:8.0f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
e = np.array(list(PRINTED))
ax[0].plot(e, list(PRINTED.values()), "ks", label="printed in the paper")
ax[0].plot(e, 0 * e + 2017, "o-", color="tab:blue", label="Eq. 34 and the 2-D cell")
ax[0].set(xlabel="porosity", ylabel="charge time to the same state of charge, s", ylim=(1500, 2500))
ax[0].legend(fontsize=8)
for c0, mark in ((1053.0, "o"), (1080.0, "^")):
    ax[1].plot(e, [S["maps"]["closure"][m, c0] for m in _o], mark, label=f"start {c0:.0f} mol/m³")
ax[1].axhline(1, color="k", lw=0.8)
ax[1].axhspan(0.95, 1.05, color="0.85", label="CHOSEN window")
ax[1].set(xlabel="porosity", ylabel="V(III) lost in the map / supplied by the current", ylim=(0.75, 1.2))
ax[1].legend(fontsize=8)
plt.show()

# %%
say("""
- **One time, not three.** Eq. 34 contains the current, the volume and the concentration. With all three the same, the same
  state of charge takes the same time at every porosity, in the closed form and in the 2-D cell. It gives one time for every flow
  rate as well, while the paper prints 2045 s at 2 mL/s against 2017 s at 1 mL/s.
- **Other meanings of an equal state of charge.** The paper explains its longer charge at 2 mL/s by the time "for the exit solution to
  reach the desired state of charge" (p. 8097). Read at the outlet, the state of charge of 2017 s takes <<o6:.0f>> s at porosity 0.6 and
  <<o8:.0f>> s at 0.8; the electrode mean takes <<a6:.0f>> and <<a8:.0f>> s, the tank <<k6:.0f>> and <<k8:.0f>> s, the same cell voltage <<v6:.0f>> and
  <<v8:.0f>> s. None gives 2311 and 1796 s. At 2 mL/s the outlet reading gives <<o2:.0f>> s.
- **The maps of Fig. 11 show nearly the same state of charge**, <<m6:.3f>> at porosity 0.6 after 2311 s and <<m8:.3f>> at 0.8 after
  1796 s; the caption says "corresponding to the same state of charge" (p. 8098). No map of the 2017 s charge at 0.68 with its time
  is printed; Fig. 9 (2 mL/s, 2045 s) shows <<m68:.3f>>. Divided by the V(III) that the current
  supplies in the printed time, the loss is <<l06:.2f>> at 0.6 and <<l08:.2f>> at 0.8 (start at 1053 mol/m³), and close to one
  at 0.68. The printed times and maps for 0.6 and 0.8 do not satisfy Eq. 34 at 10 A, 250 mL and the printed concentrations.
- **A possibility.** If the tank exchange were scaled by $\\epsilon/0.68$, the cell would need <<t6:.0f>> and
  <<t8:.0f>> s for the state of charge that 0.68 reaches in 2017 s: near the printed 2311 and 1796 s, not equal to them. At
  2 mL/s, the flow rate that Fig. 11 shows (R5), and for the state of charge of 2045 s it would need <<u6:.0f>> and <<u8:.0f>> s. The
  page does not know how the times were computed.
- **The drawn discharge at porosity 0.8** (Fig. 10) lasts <<dd:.0f>> s to <<de:.2f>> V after a charge of <<dc:.0f>> s. From
  the 5 % start the balance gives <<db:.0f>> s at 1 mL/s and <<db2:.0f>> s at 2 mL/s; the 2-D cell, run to the same voltage, gives <<dx:.0f>> and
  <<dx2:.0f>> s. The 1 mL/s is the flow rate by the caption, which refers to Tables 2 to 5; the 2 mL/s is the page's reading of the maps of
  Fig. 11 (R5). The drawn time fits 2 mL/s better.
- **What porosity does here.** After the same charge of 2017 s, the coulombic efficiency to 0.6 V rises with porosity by <<ce:.3f>>
  from 0.6 to 0.8. The paper compares different charge times: with the drawn ones the cell gives <<n6:.3f>>, <<n68:.3f>> and <<n8:.3f>>, no
  rise. The end voltage matters for the comparison: the drawn curve for porosity 0.6 stops at 1.02 V. To that voltage the drawn
  discharges last <<r6:.2f>>, <<r68:.2f>> and <<r8:.2f>> of their own charge at porosity 0.6, 0.68 and 0.8. The cell gives <<d6:.3f>>, <<d68:.3f>> and <<d8:.3f>> with
  those three charge times and <<q6:.2f>>, <<q68:.2f>> and <<q8:.2f>> after one charge of 2017 s. It does not reproduce the fall. To 0.8 V the two other
  drawn curves give <<v68:.2f>> and <<v80:.2f>>, the cell after the same charge times <<e68:.2f>> and <<e80:.2f>>.
- **After one charge of 2017 s** the closed form has the same order as the cell, through the share of the electrolyte that sits in the
  electrode. The order holds at both bounds of the proton diffusivity and at 0.8 V. The CHOSEN window of 0.02 for the rise holds to 0.6 V at
  1.4e-9 m²/s; the rise is <<ce0:.3f>> at zero proton diffusivity and <<ce8:.4f>> to 0.8 V, both outside it. From the 5 % start it is <<ce5:.3f>>.
- **What this leaves open.** Side reactions, compression of the felt and the pump power are outside this model, so
  nothing here says that porosity is unimportant in a real cell.
""", m68=_soc["9"], m6=_soc["11 left"], m8=_soc["11 right"], ce8=S["ce_08"]["c7_total"], ce5=S["ce_5"]["c7_total"],
    u6=S["scaled_2"]["c8_time_scaled_06"], u8=S["scaled_2"]["c8_time_scaled_08"], o2=S["meanings"]["c8_outlet_2mL"],
    dd=S["dis08"]["c8_drawn_08"], de=S["dis08"]["E_last"], dc=S["dis08"]["t_charge"], db=S["dis08"]["c8_balance_08"],
    db2=S["dis08"]["c8_balance_08_2mL"], dx=S["dis08"]["c8_cell_08"], dx2=S["dis08"]["c8_cell_08_2mL"],
    r6=_r["c25_drawn_06"], r68=_r["c25_drawn_068"], r8=_r["c25_drawn_08"], v68=_r["c25_drawn_068_08V"], v80=_r["c25_drawn_08_08V"],
    **dict(zip(("q6", "q68", "q8"), S["ce_1016"]["ce"])), e68=S["ce_drawn"]["to_08V_068"], e80=S["ce_drawn"]["to_08V_08"],
    **{f"{a}{k}": S["ce_drawn"][f"c28_cell_0{k}_{t}"] for a, t in (("d", "1016"), ("n", "06V")) for k in (6, 68, 8)},
    **{f"{a}{e}": S["meanings"][f"c8_{tag}_0{e}"] for a, tag in (("o", "outlet"), ("a", "mean"), ("k", "tank"), ("v", "voltage")) for e in (6, 8)},
    l06=S["maps"]["c8_eps06"], l08=S["maps"]["c8_eps08"],
    t6=S["scaled"]["c8_time_scaled_06"], t8=S["scaled"]["c8_time_scaled_08"], ce=S["ce"]["c7_total"], ce0=S["ce_0"]["c7_total"])

# %% [markdown]
# ### R5. What the maps say about the rate constant
#
# Figures 9 and 11 give V(III), current density and overpotential in the negative electrode at the same places, so
# Eq. 20 can be solved for $k$ at each point, with no transport model. The units are not printed; A/cm³ and mV follow
# from the mean of 10 A over 40 cm³ and from the size of the result.

# %%
print("k from Eq. 20, 1e-9 m/s, at x = 6.1 to 8.9 mm (c_tot 1080 mol/m3)")
for (m, y), k in M.map_rate_constants(DATA["points"], 1080.0).items():
    print(f"  Fig. {m:9s} y = {y:4.2f} cm:", " ".join(f"{1e9 * v:.2f}" for v in k))
print(f"over {S['mapk']['c10_points'] // 2} points and two total concentrations: {S['mapk']['c10_k_min']:.2f} to {S['mapk']['c10_k_max']:.2f}; "
      f"Table 4: k1 = {1e9 * P0.k1:.0f}, k2 = {1e9 * P0.k2:.0f}")
print(f"\nin-out difference of V(III) over its quasi-steady value at 1 mL/s: Fig. 3a {S['mapflow']['c9_fig3a']:.3f}, "
      f"Fig. 11 {S['mapflow']['c9_fig11_min']:.3f} and {S['mapflow']['c9_fig11_max']:.3f}")
print(f"fitted by the page, without ionic drop: sigma_s = {SIGMA_FIT:.1f} S/m (Fig. 11), porosity {EPS_FIT:.4f} in the conductivity of Fig. 9")

fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharex=True, layout="constrained")
x = np.linspace(6.02, 9.98, 200)
print("\npymrm electrode against the inlet row of the maps:  rms of i (A/cm3)   rms of eta (mV)")
for j, m in enumerate(M.MAPS):
    xp, _, ip, ep = M.map_rows(DATA["points"], m, 0.15)
    ax[0, j].plot(xp, ip, "ko", label="map (digitised)")
    ax[1, j].plot(xp, ep, "ko")
    for lab, k, s, D, color in (("k = 3e-9 m/s, fitted σ, no ionic drop", 3e-9, SIGMA_FIT, None, "tab:blue"),
                                ("Tables 4 and 5", P0.k1, 500.0, 1.4e-9, "tab:orange")):
        o = M.map_electrode(DATA, m, k, s, D)
        ax[0, j].plot(x, -o["current"]((x - 6) * 1e-3) * 1e-6, color=color, label=lab)
        ax[1, j].plot(x, 1e3 * o["eta"]((x - 6) * 1e-3), color=color)
        print(f"  Fig. {m:9s} {lab:40s} {o['rms_i']:10.4f} {o['rms_eta']:18.2f}")
    ax[0, j].set(title=f"Fig. {m}, porosity {M.MAPS[m][2]}", ylim=(0, 1.2))
    ax[1, j].set_xlabel("x, mm")
ax[0, 0].set_ylabel("|i|, A/cm³")
ax[1, 0].set_ylabel("overpotential, mV")
ax[0, 0].legend(fontsize=8)
plt.show()

# %%
say("""
- **The rate constant.** All <<n:d>> points give $k$ between <<k1:.2f>> and <<k2:.2f>>e-9 m/s, for a total vanadium of 1080 or
  1137 mol/m³. Table 4 prints 1.75e-7 m/s for this electrode and 3e-9 m/s for the other one. The maps fix the product
  $\\epsilon A k$; the number follows with the printed area. The only maps of the positive electrode show water (Fig. 6), so its rate
  constant is open.
- **A 1-D electrode built with it redraws Fig. 11** (`Electrode1D`, pymrm) to <<ri:.4f>> A/cm³ and <<re:.2f>> mV rms, when the
  ionic drop is left out and $\\sigma_s$ is fitted (one number for two maps; Table 5 prints 500 S/m). Fig. 9 is redrawn less
  well, and better with a second fitted number, printed above.
- **The printed values do not redraw the maps**, for any of the three proton diffusivities: rms <<ti:.2f>> A/cm³ or
  more, and an overpotential of at most <<te:.1f>> mV at 6.1 mm, where the maps show 61 to 76 mV in the inlet row.
- **Fig. 11 shows the in-out difference of 2 mL/s**, about half that of 1 mL/s. The caption of Fig. 10, with the same three runs,
  refers to Tables 2 to 5, hence 1 mL/s. Fig. 3a has the difference of 1 mL/s. The flow rate does not enter Eq. 34, so the one charge time and
  the vanadium balance of the maps in R4 stay as they are; the discharge at porosity 0.8 does depend on it (R4).
""", n=S["mapk"]["c10_points"] // 2, k1=S["mapk"]["c10_k_min"], k2=S["mapk"]["c10_k_max"], ri=up(S["recovered"]["c11_rms_i"], 4),
    re=up(S["recovered"]["c11_rms_eta"], 2), ti=math.floor(100 * S["tables"]["c12_min_rms_i"]) / 100, te=up(S["tables"]["c12_max_eta"]))

# %% [markdown]
# ### R6. The voltage
#
# The measured points come from Figs. 2 and 8. The authors fitted two parameters to a measured curve in their
# first simulation (p. 8094), so agreement with it is not an independent test of the model. They attribute the differences to side reactions: "The small discrepancies in cell voltage between
# the experiments and simulations are likely to be due to the known presence of side reactions" (p. 8094).

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
q = DATA["measured"][(DATA["measured"]["figure"] == 2) & (DATA["measured"]["c_total_mol_m3"] == 1080)]
ax.plot(q["t_min"], q["E_V"], "o", mfc="none", color="0.4", label="measured (digitised)")
q = DATA["voltage"][(DATA["voltage"]["figure"] == 10) & (DATA["voltage"]["series"] == "eps 0.68")]
ax.plot(q["t_min"], q["E_V"], "kx", label="drawn model curve (digitised)")
READ = {"Tables 2 to 5, D_H+ 1.4e-9": P0, "D_H+ 0": replace(P0, D_H=0.0), "D_H+ 9.31e-9": replace(P0, D_H=9.31e-9),
        "k1 and k2 interchanged": replace(P0, k1=P0.k2, k2=P0.k1), "3e-9 m/s in both electrodes": replace(P0, k1=P0.k2),
        "3e-9 m/s in both, D_H+ 0": replace(P0, k1=P0.k2, D_H=0.0), "film resistance (Eq. 24) off": replace(P0, film=False)}
SCORE = {}
print("reading                          E(60 s), V   rms to the drawn curve, mV: charge   discharge to 58 min")
for (lab, p), style in zip(READ.items(), ("-", "--", "--", None, "-", None, None)):
    r_ = RUNS(p)[1]
    SCORE[lab] = [1e3 * v for v in M.voltage_scores(p, r_, DATA)]
    print(f"{lab:32s} {M.voltage_at(r_, 60.0):9.4f} {SCORE[lab][0]:32.0f} {SCORE[lab][1]:22.0f}")
    if style:
        ax.plot(r_["t"] / 60, r_["E"], style, label=lab)
ax.set(xlabel="time, min", ylabel="cell voltage, V", ylim=(0.55, 1.95))
ax.legend(fontsize=8)
plt.show()

# %%
say("""
- **Eq. 22 with ln.** At rest there is no kinetics and no ohmic drop. The composition of Table 2 then gives <<gl:.0f>> mV
  relative to the drawn rest voltage with ln and <<gg:.0f>> mV with the printed $\\log_{10}$. The drawn rest voltage is close to the ln value.
- **The shift does not reach the measured rest.** The measured <<me:.2f>> V lies <<mi:.0f>> mV above the model at rest,
  with the 131 mV included. The shift was chosen "to match the potential at the beginning of charge" (p. 8094).
  The left-out proton balance does not enter this number: at rest there is no ohmic drop, and in the
  open-circuit potentials the paper has "neglected changes in proton concentration" (p. 8091), as the page does.
- **The start of the charge is too low.** With Tables 2 to 5 the drawn curve lies <<v0:.0f>>, <<v1:.0f>> and <<v2:.0f>> mV above the
  cell at 60 s, for a proton diffusivity of 0, 1.4e-9 and 9.31e-9 m²/s. Zero gives the highest voltage of the three.
  The left-out protons do not explain it: a better conducting liquid lowers the voltage of the charge. With the protons of the full charge
  present from the start, the smallest of the three gaps is <<pg:.0f>> mV.
- **3e-9 m/s in both electrodes** comes closest to the drawn curve among the readings in the table (<<b1:.0f>> mV on
  charge, <<b2:.1f>> mV on discharge). No map of current or overpotential shows the positive electrode, so this is a score and not a finding.
- **Interchanging $k_1$ and $k_2$** moves the voltage by at most <<sw:.1f>> mV at the CHOSEN proton diffusivity (<<sw0:.1f>> and <<sw9:.1f>> mV at the two bounds of the
  proton diffusivity). The two half cells are close to mirror images, so the terminal voltage does not tell which
  electrode is slow. The maps of R5 do.
""", gl=1e3 * S["rest"]["c14_gap_ln"], gg=1e3 * S["rest"]["c14_gap_log10"], pg=1e3 * S["protons"]["c21_start_gap"], me=S["rest"]["measured"], mi=1e3 * S["rest"]["c16_missing"],
    v0=1e3 * S["vstart"]["start_gap"][0], v1=1e3 * S["vstart"]["start_gap"][1], v2=1e3 * S["vstart"]["start_gap"][2],
    b1=SCORE["3e-9 m/s in both electrodes"][0], b2=SCORE["3e-9 m/s in both electrodes"][1],
    sw=up(S["swap"]["c13_max_dE"]), sw0=up(S["swap_0"]["c13_max_dE"]), sw9=up(S["swap_93"]["c13_max_dE"]))

# %% [markdown]
# ## Validation
#
# **Independent of any grid.** At t = 0+ the composition is uniform and the cell is a boundary value problem across its
# thickness. `solve_bvp` solves it for both electrodes (`cell_bvp`); the pymrm cell must converge to that value.

# %%
o = S["order"]
print("cells per electrode          12        24        48        96")
print("E(t = 0+) - solve_bvp, mV " + "".join(f"{g:10.4f}" for g in o["gap"]))
print("order against solve_bvp              " + "".join(f"{g:10.3f}" for g in o["against"]))
print("order from three levels (self-convergence)     " + "".join(f"{g:10.3f}" for g in o["three"]))
print(f"solve_bvp {o['ref']:.7f} V; Richardson limit of the ladder {o['extrapolated']:.7f} V")
g = S["order_y"]
print("\ncells along the flow          4         8        16        32")
print("E(1000 s), V             " + "".join(f"{v:10.5f}" for v in g["E"]))
print("order from three levels                       " + "".join(f"{v:10.3f}" for v in g["orders"]) + f"   limit {g['extrapolated']:.5f} V")
print(f"\npage grid (16 x 8, 100 s) against 24 x 16 cells and 20 s: discharge time {S['grid']['c18_dt_d']:.1f} s; "
      "E at 60 s, 1000 s and the end of charge " + ", ".join(f"{v:.1f}" for v in S["grid"]["dE"]) + " mV")
print(f"vanadium: largest departure from Eq. 34 at any step below 1e-8 of the total (here {S['closure']['c0_closure']:.0e})")
print(f"Jacobian against central differences: below 1e-6 (here {S['jac']['c0_jacobian']:.0e})")

# %% [markdown]
# - **Across the thickness** the order is 2 by both definitions: the error against `solve_bvp`, and the differences of
#   three successive grids. The limit of the ladder is the `solve_bvp` value.
# - **Along the flow** the first-order upwind scheme approaches order 1. This ladder has no independent reference: the limit
#   printed beside it is its own.
# - **The closed form for the discharge time** is the second route for the marches (R3): it uses neither the grid nor
#   the kinetics.
# - **Vanadium** closes by construction, because the tanks and the flow are in the same matrix and the
#   reaction adds up to the current. This identity holds for any parameters.

# %%
_ok = {}
SPEC = [
    # name, kind, options
    ("c0_closure", "bound", dict(max=1e-8, basis="identity", note="conservative scheme, tanks in the same system")),
    ("c0_jacobian", "bound", dict(max=1e-6, basis="tolerance", note="central differences")),
    ("c1_soc_gap", "bound", dict(max=1e-6, basis="identity", note="Eq. 34 holds for any conservative model")),
    ("c2_soc_superficial", "bound", dict(min=0.7935, max=0.7945, basis="chosen", note="rounds to the printed 0.794")),
    ("c2_soc_literal", "bound", dict(max=0.60, basis="chosen", note="literal pump equation")),
    ("c3_max_gap", "bound", dict(max=0.015, basis="chosen", note="five cases, to 0.6 V, D_H+ 1.4e-9")),
    ("c4_min_start", "bound", dict(min=3.75, max=6.25, basis="chosen", note="DIGITISED event times")),
    ("c4_max_start", "bound", dict(min=3.75, max=6.25, basis="chosen", note="DIGITISED event times")),
    ("c5_max_gap", "bound", dict(max=2.0, basis="chosen", note="DIGITISED; %, start at 5 %, D_H+ 1.4e-9; missed at D_H+ 0")),
    ("c6_ratio", "bound", dict(min=2.5, max=3.5, basis="theory", note="the balance gives 3")),
    ("c7_total", "bound", dict(min=0.0, max=0.02, basis="chosen", note="D_H+ 1.4e-9")),
    ("c7_min_step", "bound", dict(min=0.0, basis="chosen", note="efficiency rises with porosity")),
    ("c5_soc_start", "value", dict(rtol=0.002, note="Eq. 34 for the 5 % start after 2017 s")),
    *((f"c5_gap_{k}", "value", dict(rtol=0.02, atol=0.05, note="DIGITISED; %, start at 5 %")) for k in (1, 2, 3)),
    *((f"c4_cell_{k}", "value", dict(rtol=0.02, note="DIGITISED; % of the V(III), cell to the last voltage read")) for k in (1, 2, 3, 1440)),
    *((n, "value", dict(rtol=0.02, unit="s", note="DIGITISED")) for n in ("c6_drawn_12", "c6_drawn_23", "c6_cell_12", "c6_cell_23")),
    *((f"c8_{q}_{e}", "value", dict(rtol=0.005, unit="s")) for q in ("outlet", "mean", "tank", "voltage") for e in ("06", "08")),
    ("c8_outlet_2mL", "value", dict(rtol=0.005, unit="s")),
    ("c8_drawn_08", "value", dict(rtol=0.01, unit="s", note="DIGITISED")),
    ("c8_balance_08", "value", dict(rtol=0.01, unit="s", note="DIGITISED charge time")),
    *((f"c21_{n}", "value", dict(rtol=0.02, note=u)) for n, u in (
        ("protons", "mol/m3 per side"), ("kappa_neg", "relative"), ("kappa_pos", "relative"), ("dE_end", "mV"), ("dE_dis", "mV"),
        ("dt_08", "s"), ("dt_06", "s"), ("start_gap", "V, smallest over three D_H+"))),
    ("c8_balance_08_2mL", "value", dict(rtol=0.01, unit="s", note="DIGITISED charge time")),
    *((n, "value", dict(rtol=0.01, unit="s", note="DIGITISED charge time and end voltage")) for n in ("c8_cell_08", "c8_cell_08_2mL")),
    ("c22_balance_max_gap", "value", dict(rtol=0.02, atol=0.05, note="DIGITISED; %, balance against drawn, start at 5 %")),
    *((f"c23_gap_20A{t}", "value", dict(rtol=0.02, note="%, cell over balance minus 1, to 0.6 V")) for t in ("", "_dh0", "_dh93")),
    *((f"c23_gap_20A_{t}", "value", dict(rtol=0.02, note="%, cell over balance minus 1, to the voltage in the name")) for t in ("04V", "02V")),
    ("c26_short_300s", "value", dict(rtol=0.02, note="%, balance shorter than the cell after 300 s of charge")),
    *((f"c26_gap_s_{t}", "value", dict(rtol=0.02, unit="s", note=f"cell minus balance to 0.6 V after {t} s of charge")) for t in (300, 2017)),
    *((f"c27_charge_only_{k}", "value", dict(rtol=0.02, note="DIGITISED; %, charge time over discharge time minus 1")) for k in (1, 2, 3)),
    *((f"c22_step_{k}", "value", dict(rtol=0.02, unit="s", note="DIGITISED charge times; steps of the balance")) for k in (12, 23)),
    *((f"c28_cell_{k}_{t}", "value", dict(rtol=0.002, note="DIGITISED charge times; cell, discharge over charge time"))
      for t in ("1016", "06V") for k in ("06", "068", "08")),
    *((f"c24_measured_{t}", "value", dict(rtol=0.02, note="MEASURED, DIGITISED; %, balance over measured minus 1")) for t in ("min", "max")),
    *((f"c25_drawn_{t}", "value", dict(rtol=0.02, note="DIGITISED; discharge over charge time")) for t in ("06", "068", "08", "068_08V", "08_08V")),
    ("c8_fig9_min", "bound", dict(min=0.95, basis="chosen", note="DIGITISED")),
    ("c8_fig9_max", "bound", dict(max=1.05, basis="chosen", note="DIGITISED")),
    ("c8_eps06_max", "bound", dict(max=0.95, basis="chosen", note="DIGITISED")),
    ("c8_eps08_min", "bound", dict(min=1.05, basis="chosen", note="DIGITISED")),
    ("c8_soc_spread", "bound", dict(max=0.03, basis="chosen", note="DIGITISED; state of charge of the three maps")),
    ("c8_time_scaled_06", "value", dict(rtol=0.01, unit="s")),
    ("c8_time_scaled_08", "value", dict(rtol=0.01, unit="s")),
    ("c9_fig11_min", "bound", dict(min=0.45, max=0.58, basis="chosen", note="DIGITISED")),
    ("c9_fig11_max", "bound", dict(min=0.45, max=0.58, basis="chosen", note="DIGITISED")),
    ("c9_fig3a", "bound", dict(min=0.9, max=1.1, basis="chosen", note="DIGITISED")),
    ("c10_k_min", "bound", dict(min=2.7, max=3.3, basis="chosen", note="DIGITISED; 1e-9 m/s")),
    ("c10_k_max", "bound", dict(min=2.7, max=3.3, basis="chosen", note="DIGITISED; 1e-9 m/s")),
    ("c11_rms_i", "bound", dict(max=0.005, basis="chosen", note="DIGITISED; sigma_s fitted; A/cm3")),
    ("c11_rms_eta", "bound", dict(max=1.0, basis="chosen", note="DIGITISED; sigma_s fitted; mV")),
    ("c12_min_rms_i", "bound", dict(min=0.15, basis="chosen", note="DIGITISED; A/cm3")),
    ("c12_max_eta", "bound", dict(max=6.0, basis="chosen", note="mV")),
    ("c13_max_dE", "bound", dict(max=10.0, basis="chosen", note="mV")),
    ("c14_gap_ln", "bound", dict(min=-0.015, max=0.015, basis="chosen", note="DIGITISED; V")),
    ("c14_gap_log10", "bound", dict(max=-0.04, basis="chosen", note="DIGITISED; V")),
    ("c15_min_gap", "bound", dict(min=0.05, basis="chosen", note="DIGITISED; V, smallest over three D_H+")),
    ("c16_missing", "bound", dict(min=0.05, basis="chosen", note="MEASURED, DIGITISED; V")),
    ("c17_order_12_24", "bound", dict(min=1.9, max=2.15, basis="theory", note="against solve_bvp")),
    ("c17_order_24_48", "bound", dict(min=1.9, max=2.15, basis="theory", note="against solve_bvp")),
    ("c17_gap_48", "bound", dict(max=0.2, basis="chosen", note="mV at 48 cells")),
    ("c17_limit_gap", "bound", dict(max=0.01, basis="tolerance", note="mV, Richardson limit against solve_bvp")),
    ("c18_max_dE", "bound", dict(max=3.0, basis="chosen", note="mV")),
    ("c18_dt_d", "bound", dict(max=5.0, basis="chosen", note="s")),
    ("c19_height", "bound", dict(min=50.0, basis="chosen", note="mV at 1 mL/s")),
    ("c20_time_ratio", "bound", dict(max=0.25, basis="chosen", note="to 0.6 V")),
]
MAIN = ("balance", "current", "current_low", "short", "charge_only", "ce_drawn", "measured", "ratio", "closure", "jac", "soc", "literal", "closed", "start", "drawn", "flow", "ce", "soc5", "cell", "meanings", "dis08", "protons", "maps", "scaled", "mapflow", "mapk",
        "recovered", "tables", "swap", "rest", "vstart", "order", "grid", "height", "times")
VAL = {k: v for key in MAIN for k, v in S[key].items()}
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, VAL[name], **opt)
# values stated in the text beside a verdict; each carries the condition in its name
QUOTED = {
    "c3_max_gap_dh0": S["closed_0"]["c3_max_gap"], "c3_max_gap_dh93": S["closed_93"]["c3_max_gap"],
    "c3_max_gap_08V": max(S[k]["c3_max_gap"] for k in ("closed_08", "closed_08_0", "closed_08_93")),
    "c5_table_min": S["drawn_table"]["c5_min_gap"], "c5_table_max": S["drawn_table"]["c5_max_gap"],
    "c5_max_gap_dh0": S["drawn_0"]["c5_max_gap"], "c5_max_gap_dh93": S["drawn_93"]["c5_max_gap"],
    "c6_gain_12": S["flow"]["c6_gain_12"], "c6_gain_23": S["flow"]["c6_gain_23"], "c7_total_dh0": S["ce_0"]["c7_total"],
    "c8_eps06": S["maps"]["c8_eps06"], "c8_eps08": S["maps"]["c8_eps08"], "c13_max_dE_dh0": S["swap_0"]["c13_max_dE"],
    "c19_height_2mL": S["height_2"]["c19_height"], "c20_time_ratio_08V": S["times_08"]["c20_time_ratio"],
    "c3_max_gap_08V_base": S["closed_08"]["c3_max_gap"], "c3_gap_dh0_fine": S["closed_0_fine"]["c3_max_gap"],
    "c5_gap_1_2017s": S["printed"]["c5_gap_1"], "c5_gap_1_2017s_table": S["printed_table"]["c5_gap_1"],
    **{f"c4_cell_{k}_{tag}": S[key][f"c4_cell_{k}"] for key, tag in (("cell_0", "dh0"), ("cell_93", "dh93")) for k in (1, 2, 3)},
    **{f"c6_cell_{k}_{tag}": S[key][f"c6_cell_{k}"] for key, tag in (("drawn_0", "dh0"), ("drawn_93", "dh93")) for k in (12, 23)},
    "c7_total_08V": S["ce_08"]["c7_total"], "c7_total_5pct": S["ce_5"]["c7_total"], "c13_both_slow": S["both"]["c13_max_dE"],
    "c8_time_scaled_06_2mL": S["scaled_2"]["c8_time_scaled_06"], "c8_time_scaled_08_2mL": S["scaled_2"]["c8_time_scaled_08"]}
QUOTED.update({f"c25_cell_{k}": v for k, v in zip(("06", "068", "08"), S["ce_1016"]["ce"])})
QUOTED.update(c22_table_min=S["balance_table"]["c22_balance_min_gap"], c22_table_max=S["balance_table"]["c22_balance_max_gap"])
for name, x_ in QUOTED.items():
    claims.value(name, x_, rtol=0.02)

# %% [markdown]
# **Break table.** Each row repeats a study with one defect or one competing reading, through the same function, and
# lists the claims it fails.

# %%
def drawn_q(tag):
    """Names under which the drawn-time study is quoted."""
    return {"c5_max_gap": f"c5_max_gap_{tag}"}


def tagged(names, tag):
    """Claims of a study under the name that carries its condition."""
    return {n: f"{n}_{tag}" for n in names}


def cell_ratio(runs, data, E):
    """Discharge over charge time of the cell at the three porosities, by claim name."""
    return {f"c25_cell_{k}": v for k, v in zip(("06", "068", "08"), M.study_efficiency(runs, data, E=E)["ce"])}


STEPS, STARTS = ("c6_cell_12", "c6_cell_23"), ("c4_cell_1", "c4_cell_2", "c4_cell_3")
SCALED = ("c8_time_scaled_06", "c8_time_scaled_08")
OUT0 = {"tank": lambda e: e}
ROWS = [
    ("tank at eps omega, electrode at omega", [(M.study_soc, OUT0, None), (M.study_efficiency, OUT0, None),
                                              (M.study_closure, {"tank_factor": 0.68}, None)]),
    ("start of 1080 instead of 1053 mol/m3 of V(III)", [(M.study_soc, {"c0": 1080.0}, None)]),
    ("literal case run with v = omega/A_out", [(M.study_literal, {"factor": 1.0}, None)]),
    ("Jacobian without the film term of Eq. 24", [(M.study_jacobian, {"film_in_jacobian": False}, None)]),
    ("closed form without the electrode hold-up (b = 0)", [
        (M.study_closed, {"holdup": False}, None), (M.study_closed, {"holdup": False, "D_H": 0.0}, {"c3_max_gap": "c3_max_gap_dh0"}),
        (M.study_closed, {"holdup": False, "D_H": 9.31e-9}, {"c3_max_gap": "c3_max_gap_dh93"}),
        (M.study_closed, {"holdup": False, "D_H": 0.0, "only": "porosity 0.6", "nx": 24, "ny": 16, "dt_max": 20.0}, {"c3_max_gap": "c3_gap_dh0_fine"})]),
    ("sensitivity: 0.8 V cases run to 0.6 V", [(M.study_closed, {"E": 0.6, "D_H": 0.0}, {"c3_max_gap": "c3_max_gap_08V"}),
                                  (M.study_closed, {"E": 0.6}, {"c3_max_gap": "c3_max_gap_08V_base"}),
                                  (M.study_efficiency, {"E": 0.6}, {"c7_total": "c7_total_08V"}),
                                  (M.study_times_kinetics, {"E": 0.6}, {"c20_time_ratio": "c20_time_ratio_08V"})]),
    ("closed form without the outlet limit (Delta = 0)", [(M.study_start, {"outlet_limit": False}, None), (M.study_balance_drawn, {"outlet_limit": False}, None)]),
    ("drawn curves started at the 2.5 % of Table 2", [
        (M.study_drawn_times, {"start": {}}, None), (M.study_drawn_times, {"start": {}, "D_H": 0.0}, drawn_q("dh0")),
        (M.study_drawn_times, {"start": {}, "D_H": 9.31e-9}, drawn_q("dh93"))]),
    ("balance started at the 2.5 % of Table 2", [(M.study_balance_drawn, {"start": {}}, None)]),
    ("10 A where 20 A is meant", [(M.study_current, {"current": 10.0}, None), (M.study_current_low, {"current": 10.0}, None)]),
    ("charge of 600 s where 300 s is meant", [(M.study_short_charge, {"t": 600.0}, None)]),
    ("proton diffusivity 9.31e-9 m2/s where 1.4e-9 is meant, short charges", [(M.study_short_charge, {"D_H": 9.31e-9}, None)]),
    ("rest counted as charge in the drawn charge times", [(M.study_charge_only, {"with_rest": True}, None)]),
    ("one charge of 2017 s for all porosities", [(M.study_efficiency_drawn, {"same": True}, None)]),
    ("measured discharge read to 0.9 V instead of 0.6 V", [(M.study_measured, {"E": 0.9}, None)]),
    ("rest counted as discharge in the drawn curves of Fig. 10", [(M.study_drawn_ratio, {"with_rest": True}, None)]),
    ("cell run to 0.8 V where 1.016 V is meant", [(cell_ratio, {"E": 0.8}, None)]),
    ("cell run to 0.8 V where 1.016 V or 0.6 V is meant, drawn charge times", [(M.study_efficiency_drawn, {"levels": (0.8, 0.8)}, None)]),
    ("table start replaced by the 5 % start", [(M.study_balance_drawn, {}, {"c22_balance_min_gap": "c22_table_min", "c22_balance_max_gap": "c22_table_max"}),
        (M.study_drawn_times, {}, {"c5_min_gap": "c5_table_min", "c5_max_gap": "c5_table_max"})]),
    ("start at 5 % with the 1080 mol/m3 of the text", [(M.study_start_soc, {"start": M.START_1080}, None)]),
    ("cell started at 27 mol/m3 where the 5 % start is meant, 2017 s of charge", [
        (M.study_drawn_times, {"start": {}, "t_first": 2017.0}, {"c5_gap_1": "c5_gap_1_2017s"}),
        (M.study_discharge_08, {"start": {}}, None)]),
    ("drawn charge time of 1 mL/s where the printed 2017 s is meant", [
        (M.study_drawn_times, {"start": {}}, {"c5_gap_1": "c5_gap_1_2017s_table"})]),
    ("printed 2017 s where the drawn charge time of 1 mL/s is meant", [
        (M.study_drawn_times, {"t_first": 2017.0, "D_H": 9.31e-9}, tagged(("c6_cell_12",), "dh93"))]),
    ("cell run to 0.6 V instead of the last voltage read", [
        (M.study_drawn_times, {"E": 0.6}, None), (M.study_drawn_times, {"E": 0.6, "D_H": 0.0}, tagged(STEPS, "dh0")),
        (M.study_drawn_times, {"E": 0.6, "D_H": 9.31e-9}, tagged(STEPS, "dh93"))]),
    ("start read backwards at 0.9 V instead of the last voltage read", [
        (M.study_start_cell, {"E": 0.9, "names": ("w1", "w2", "w3", "c1440")}, None),
        (M.study_start_cell, {"E": 0.9, "D_H": 0.0}, tagged(STARTS, "dh0")),
        (M.study_start_cell, {"E": 0.9, "D_H": 9.31e-9}, tagged(STARTS, "dh93"))]),
    ("drawn discharge counted from the start of the charge", [(M.study_drawn_times, {"from_zero": True}, None),
                                                              (M.study_discharge_08, {"from_zero": True}, None)]),
    ("third flow rate 2.2 instead of 3 mL/s", [(M.study_flow, {"third": 2.2e-6}, None)]),
    ("first flow rate 1.1 instead of 1 mL/s", [(M.study_flow, {"first": 1.1e-6}, None)]),
    ("sensitivity: discharge read to 0.9 V instead of 0.6 V", [
        (M.study_times_kinetics, {"E": 0.9}, None), (M.study_efficiency, {"E": 0.9, "start": M.START5}, {"c7_total": "c7_total_5pct"})]),
    ("electrode and tank both at omega/eps", [(M.study_efficiency, {"tank": lambda e: 1 / e, "velocity": lambda e: 1 / e}, None)]),
    ("volume of the maps scaled by 0.68/eps", [(M.study_map_balance, {"volume": lambda e: 0.68 / e}, None)]),
    ("volume of the maps without the electrode hold-up", [(M.study_map_balance, {"volume": lambda e: 1 - 40 * e / 250}, None)]),
    ("volume of the maps 10 % high", [(M.study_map_balance, {"volume": lambda e: 1.1}, None)]),
    ("state of charge of the maps by Eq. 34 at the printed times", [(M.study_map_balance, {"faraday": True}, None)]),
    ("tank exchange not scaled with porosity", [
        (M.study_tank_scaled, {"tank": lambda e: 1.0}, None),
        (M.study_tank_scaled, {"tank": lambda e: 1.0, "flow": 2e-6, "t": 2045.0}, tagged(SCALED, "2mL"))]),
    ("other meanings with the tank exchange scaled, outlet at 3 mL/s", [
        (M.study_soc_meanings, {"tank": lambda e: e / 0.68, "second": 3e-6}, None)]),
    ("two protons gained per electron on each side", [(M.study_protons, {"gain": 2.0}, None)]),
    ("maps read with v = omega/(eps A_out)", [(M.study_map_flow, {"factor": lambda e: e}, None)]),
    ("porosity left out of Eq. 20", [(M.study_map_k, {"with_eps": False}, None)]),
    ("recovered electrode with sigma_s = 500 S/m", [(M.study_map_recovered, {"sigma_s": 500.0}, None)]),
    ("table electrode with k = 3e-9 m/s and no ionic drop", [(M.study_map_tables, {"k": 3e-9, "D_list": (None,)}, None)]),
    ("3e-9 m/s in both electrodes instead of the interchange", [
        (M.study_swap, {"k2": 3e-9}, None), (M.study_swap, {"k2": 3e-9, "D_H": 0.0}, {"c13_max_dE": "c13_max_dE_dh0"}),
        (M.study_voltage_start, {"k1": 3e-9, "D_list": (0.0,)}, None)]),
    ("interchange where 3e-9 m/s in both electrodes is meant", [(M.study_swap, {}, {"c13_max_dE": "c13_both_slow"})]),
    ("131 mV shift left out", [(M.study_rest, {"shift": 0.0}, None)]),
    ("ln used where log10 is scored", [(M.study_rest, {"slope_printed": 1.0}, None)]),
    ("drawn instead of measured rest voltage", [(M.study_rest, {"use_drawn": True}, None)]),
    ("cell-centre potential read as the face value", [(M.study_start_order, {"cells": True}, None)]),
    ("2 x 2 cells per electrode", [(M.study_grid, {"nx": 2, "ny": 2}, None)]),
    ("collectors of 1e6 S/m", [(M.study_reading_height, {"sigma_coll": 1e6}, None),
                               (M.study_reading_height, {"sigma_coll": 1e6, "flow": 2e-6}, {"c19_height": "c19_height_2mL"})]),
    ("sensitivity: efficiency quoted at D_H+ 0 computed at 9.31e-9", [(M.study_efficiency, {"D_H": 9.31e-9}, {"c7_total": "c7_total_dh0"})]),
]
claims.define_rows([r_ for r_, _ in ROWS])
_s = time.time()
ALL, BREAK = set(VAL) & {n for n, _, _ in SPEC} | set(QUOTED), []
for row, calls in ROWS:
    got = {}
    for f, kw, rename in calls:
        o = f(RUNS, DATA, **kw)
        got.update({n: o[n] for n in o if n in ALL} if rename is None else {new: o[old] for old, new in rename.items()})
    for n, v in got.items():
        BREAK.append((row, n, v, claims.breaks(row, n, v)))
TIMES["break table"] = time.time() - _s
print(f"{'defect or competing reading':<66} {'failed':>6}  examples (claim: value with the defect)")
for row, _ in ROWS:
    hit = [(n, v) for r_, n, v, c in BREAK if r_ == row and c]
    print(f"{row:<66} {len(hit):6d}  " + "; ".join(f"{n}: {v:.4g}" for n, v in hit[:3]))
_open = sorted(set(claims.metrics) - {n for _, n, _, c in BREAK if c})
print(f"\n{len(ROWS)} rows; claims failed by no row: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the authors' code has an error, or which one: the printed times and maps for the
# porosities 0.6 and 0.8 do not satisfy Eq. 34, and that is all they show. That $k_1$ and $k_2$ were interchanged in the
# computation. That the model is tested by the measured curve to which two parameters were fitted. What causes the 131 mV. Why the
# measured discharges are shorter than the balance. Anything about water transport.

# %% [markdown]
# ## What pymrm adds
#
# pymrm does the central computation. Its operators give a transient 2-D cell that conserves vanadium, with both tanks, both
# potentials and both electrodes in one Newton system; `BlockLayout` keeps the unlike domains apart and
# `shapes_d` makes the recirculation part of the matrix. `check_jacobian`, `find_roots` and `observed_orders` supply the
# checks. The balance test itself needs no pymrm: Eq. 34 and the closed form for the discharge time, derived on this page, are one line each. The
# cell shows how far that line can be trusted. The independent route at t = 0+ is scipy's `solve_bvp`.
#
# Compared with the paper, the page leaves out water, pressure, the proton balance, migration and the diffusion current. It adds the closed form for the discharge time, the scores
# of the unprinted choices, the vanadium balance of the maps and the rate constant they contain.

# %% [markdown]
# ## Reuse

# %%
_sh, _lim, _dflt, _gp = S["short"], S["limit"], S["defaults"], S["gap_protons"]
_gaps6 = [_sh["c26_gap_s_300"], _sh["c26_gap_s_1000"], _sh["c26_gap_s_2017"]]
_gaps8 = [_sh["gap_s_08V_300"], _sh["gap_s_08V_1000"], _sh["gap_s_08V_2017"]]
if max(_gaps6) - min(_gaps6) > 0.5 or max(_gaps8) - min(_gaps8) > 0.5:
    raise RuntimeError("the gap between cell and balance changes by more than 0.5 s with the charge time")
try:
    M.discharge_time(replace(P0, t_charge=100.0))
    raise RuntimeError("the balance gives a time after a charge of 100 s")
except ValueError:
    pass
if _lim["done"] != [0.927] or _lim["failed"] != [0.945]:
    raise RuntimeError(f"the cell completes {_lim['done']} and stops at {_lim['failed']}")
say(r"""
- **Do the balance first.** `discharge_time(Case(...))` gives the discharge time of this model from the charge time, the current,
  the volume, the flow rate, the electrode and the start composition. Set `t_charge` yourself: its default is the paper's 2017 s.
  When the charge needs more V(III) than `charge_limit(p)` allows, the function raises a `ValueError`. Keep the 2-D cell
  below this limit too (a state of charge of <<lim:.3f>> with the defaults). `FlowCell(p).cycle()` runs a little further, but
  hardly any V(III) leaves the electrode any more and the voltage climbs, to <<emax:.1f>> V at <<ok:.3f>>; at <<bad:.3f>> it stops with an error.
  After charges of 300, 1000 and 2017 s the balance misses the cell by the same number of seconds. With the defaults the cell runs about <<g6:.0f>> s
  longer to 0.6 V and about <<g8:.0f>> s shorter to 0.8 V. These seconds depend on the proton diffusivity: after 2017 s they are
  <<p60:+.0f>> and <<p69:+.0f>> s to 0.6 V at 0 and 9.31e-9 m²/s, and <<p80:+.0f>> and <<p89:+.0f>> s to 0.8 V. With the defaults the gap to 0.6 V is <<s3:.0f>> % of the discharge after 300 s and <<s20:.1f>> %
  after 2017 s. A charge of 100 s is too short for the quasi-steady balance: it gives no positive time and the function raises a
  `ValueError`.
  The page checks the balance against the cell at 10 A on <<area:.0f>> cm² (<<jd:.1f>> A/cm²) and 1 to 3 mL/s.
- **What the balance leaves out.** Crossover, side reactions and the voltage are not in it, and the discharges measured in the
  paper are shorter (R3). Use the 2-D cell for the voltage, for end voltages well above the final collapse and for current densities
  above the <<jd:.1f>> A/cm² of the page: at 20 A on the same electrode the gap depends on the end voltage and the proton diffusivity (R3).
- **Another cell or vanadium electrolyte:** change `Case` and call `FlowCell(p).cycle()`. The defaults `shift` (<<shv:.0f>> mV) and `k1`
  are fits to the paper's cell: set your own. With `shift=0` the discharge of the page's cell to 0.8 V is <<dsh:.0f>> s shorter. The
  start needs some V(II) and V(V): `c_ch=0` gives an error (`<<err>>`). Keep $v=\omega/A_{out}$ with the tank
  at $\omega$; a different flow in electrode and tank breaks Eq. 34.
- **State the start composition and the proton diffusivity** with every result. The first moves the discharge time by
  percents, the second the voltage by tens of millivolts and the discharge time to 0.8 V by tens of seconds.
- **Fitting a rate constant** to the terminal voltage alone does not tell which electrode it belongs to.
- **Unequal diffusivities** within one electrode need a second vanadium unknown.
- **Related pages:** `J3.1` (the rate law), `J3.4` (porous electrodes with two potentials), `J3.6` (a proton-conducting
  membrane), `J3.17` (a full lithium-ion cell).
""", lim=_lim["limit"], ok=_lim["done"][0], bad=_lim["failed"][0], emax=_lim["E_max"], p60=_gp["gap6_0"], p69=_gp["gap6_1"], p80=_gp["gap8_0"], p89=_gp["gap8_1"], g6=_gaps6[0], g8=-_gaps8[0], s3=_sh["c26_short_300s"], s20=_sh["share_2017"],
    area=P0.h * P0.L_w * 1e4, jd=P0.current / (P0.h * P0.L_w * 1e4), shv=1e3 * P0.shift, dsh=_dflt["dt_shift"], err=_dflt["c_ch_error"])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

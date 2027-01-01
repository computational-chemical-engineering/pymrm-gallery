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
# title: "Aguiar et al. (2005): why keeping the outlet hot at low load cools most of a long, methane-fed, co-flow fuel cell"
# description: "A co-flow solid oxide fuel cell that reforms methane inside, rebuilt from the printed equations with its outlet temperature controller: at low load, less cooling air makes the outlet hotter and most of the cell colder; where the voltage loss ends, and that the cell alone is stable where the cell with a controller read from the paper's curves swings. A calculation; no stack was measured."
# categories: [sec:J, struct:S4, struct:S7, struct:S10, tier:T1, data:tier6]
# date: 2026-12-29
# ---
#
# # Aguiar et al. (2005): why keeping the outlet hot at low load cools most of a long, methane-fed, co-flow fuel cell
#
# **Catalog ID:** `J3.28` · **Structures:** `S4`, `S7`, `S10` · **Tier:** T1
#
# A solid oxide fuel cell is a thin ceramic plate at 700 to 850 °C that makes electricity and heat from a fuel gas on one side and air on the
# other; the air also cools it.
#
# **By calculation, in a long, methane-fed solid oxide fuel cell with fuel and air in co-flow, cutting the cooling air at low load to keep the
# outlet hot makes most of the cell colder and lowers its voltage. In the cell of Aguiar et al. (2005), 0.4 m long and here calculated at 40 % of its design load, the first 84 % of
# the length is then colder than when the air simply follows the load, the voltage is 27 mV lower, and the temperature climbs three times as
# steeply towards the outlet. Less air brings less heat to the inlet, where the reforming takes heat up; the colder part then passes less current,
# and the current moves with its heat to the hot end. The authors report the lower voltage, the lower mean temperature and the steeper
# climb at 60 % load and growing oscillations at 40 %, and propose a lower outlet temperature at low load; in this calculation the cell alone is stable at 40 % load, and it
# swings once the controller, as read from their curves, is connected. In a cell of 0.1 m, or with half of the methane reformed
# upstream, the voltage loss at this load is gone, but the steeper climb is not.**

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.28-aguiar-sofc-outlet-temperature-control"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_grad, construct_div, NumJac, newton and
# checks.check_jacobian, checks.observed_orders, checks.find_roots.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

ID_BOUND = 1e-6      # mV, round-off bound of the identity check of R4

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
LET, HELD, GREY = "#1f6fb4", "#c8401e", "0.45"


def say(text, **v):
    """Prose whose numbers are written by code: fills ``<<name:fmt>>``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# The cell of Aguiar, Adjiman and Brandon is a ceramic sandwich of two electrodes and an electrolyte, called PEN in the papers and **cell
# plate** here, with a metal plate, the interconnect, on the other side of the gas channels. Fuel and air enter at the same end and flow in the
# same direction (co-flow). The fuel is mostly methane and steam. On the hot nickel of the cell plate they react to hydrogen and carbon monoxide
# (**reforming**), which takes up a great deal of heat. The hydrogen is then oxidised, which gives the current and heat.
#
# An operator who lowers the load (the current) keeps the fuel and the air in proportion to it. The cell then makes less heat per unit of gas
# and its outlet cools. The papers' answer is a controller: it measures the outlet temperature of the fuel, compares it with the wanted value
# (the **set-point**, 1123 K here) and changes the air flow. The air flow is given as the **air ratio**, the oxygen fed over the oxygen that the
# current needs.
#
# The paper of 2005 applies this controller to its calculated cell. After a step from 0.5 to 0.3 A/cm² it works. After a step to 0.2 or 0.1 A/cm²
# the authors report that "irreversible and progressively increasing oscillations are observed instead" (p. 144) and turn to a lower set-point.
# This page asks what the fixed set-point does to the cell at 0.2 A/cm², and what swings: the cell, or the cell with its controller.
#
# **What the authors already say.** At 0.3 A/cm² the voltage with the fixed set-point is lower than with a lower set-point, "as the average cell
# temperature for the former case is lower (even though the outlet cell temperature is higher)" (p. 146). Less air makes "the temperature profiles
# steeper" (p. 144), and Fig. 8 (p. 143) draws them. They give two reasons for the oscillations (p. 144). The first: "a PID controller can only guarantee a good
# performance if any introduced disturbance does not imply a significant change in the operating point". The second: the controller "reduces the air ratio
# to an extent where the cell operation becomes very sensitive to any further changes". They write that the controller "has not been
# comprehensively tuned" (p. 142), and that for economic reasons the cell is not expected to run at 0.3 A/cm² or less "for a long period" (p. 144).
# If temperature gradients caused by the reforming prove harmful, they name the degree of upstream reforming and the activity of the anode as
# factors that may be changed (p. 141). Their remedy for the oscillations and for the steep gradients is a set-point that goes down with the load (pp. 144 to 146); they also suggest a table that sets the air ratio after a load change,
# beside the controller (p. 146). **The advice to run with a cooler outlet at low load is theirs.** The page adds how the cooling comes about,
# and where along the cell the sign turns. It adds the size at 0.2 A/cm², the length and the feed at which the voltage loss ends there, and the
# stability of the cell without its controller.

# %% [markdown]
# ## The published model
#
# Part I (2004) prints the equations, part II (2005) the controller. All quantities depend on the position $x$ and, for the two plates, on time.
#
# **Gases** (part I, Eqs. 1 to 16; quasi-steady here). Along the cell, with $q$ the share of the current collected up to $x$ and $m$ the methane
# left per methane fed,
#
# $$\frac{dq}{dx} = \frac{j}{\bar j L}, \qquad 0.9\,N_C\frac{dm}{dx} = -R_1, \qquad R_1 = k_0\,p_{CH_4}\,e^{-E_a/RT_f},$$
#
# where $j$ is the local and $\bar j$ the mean current density, $N_C$ the carbon fed per width and 0.9 the methane left after 10 % reforming upstream.
# Carbon monoxide and steam are in equilibrium with carbon dioxide and hydrogen (the shift reaction, Eq. 10). The heat balances of the fuel and
# the air are
#
# $$N_C c_f\frac{dT_f}{dx} = k_f\,(T_P + T_I - 2T_f) - \Delta H_1 R_1 - \Delta H_2 R_2, \qquad N_a c_a\frac{dT_a}{dx} = k_a\,(T_P + T_I - 2T_a).$$
#
# **Plates** (Eqs. 17 to 21), with $T_P$ the cell plate, $T_I$ the interconnect, zero gradient at both ends and $s$ the radiation factor:
#
# $$\rho c\tau_P\frac{\partial T_P}{\partial t} = \lambda_P\tau_P\frac{\partial^2T_P}{\partial x^2} - k_f(T_P-T_f) - k_a(T_P-T_a)
#   + \Big(\frac{-\Delta H_{cell}}{2F} - U\Big)j + s\,(T_I^4 - T_P^4),$$
#
# $$\rho c\tau_I\frac{\partial T_I}{\partial t} = \lambda_I\tau_I\frac{\partial^2T_I}{\partial x^2} - k_f(T_I-T_f) - k_a(T_I-T_a) - s\,(T_I^4 - T_P^4).$$
#
# **Voltage** (Eqs. 22 to 37). One voltage $U$ holds along the cell: the open-circuit voltage less the ohmic, concentration and activation
# losses. It follows from the given current, $q(L) = 1$.
#
# **Controller** (part II, pp. 140 and 142). The fuel and the air follow the load at once; the temperature controller adds to the air ratio
#
# $$\lambda = 8.93 + K\Big[e + \frac{1}{\tau_i}\int e\,dt + \frac{\tau_d}{\tau_f}(T - f)\Big], \qquad e = T_f(L) - T_{set},\quad \tau_f\frac{df}{dt} = T - f,$$
#
# kept between 2 and 14 (Table 2, p. 141). The form with the filtered derivative is a common one; the paper prints four constants, "controller gain = 0.5
# (reverse action), reset time = 100, derivative time = 100, and derivative time limit = 100" (p. 142), without units. In the drawn curves a colder outlet gets less air (Fig. 5), and the page's law has that
# sign, whatever "reverse action" stands for in the authors' program. The paper describes the
# derivative action as acting on the rate of change of the error signal (p. 140); the page lets it act on the measured temperature, which is the
# same while the set-point is constant. R6 shows what the other reading does to the count of controllers.
#
# | symbol | meaning | code |
# |---|---|---|
# | $T_f, T_a, T_P, T_I$ | temperature of fuel, air, cell plate, interconnect, K | fields `TF`, `TA`, `TP`, `TI` |
# | $q$, $m$, $j$ | share of the current, methane left, current density | fields `Q`, `M`, `J` |
# | $U$, $\lambda$ | cell voltage, V; air ratio | the last two unknowns |
# | $R_1$, $R_2$ | reforming and shift, mol/(m² s) | `rate`, `shift` in `Cell.local` |
# | $K, \tau_i, \tau_d, \tau_f$ | gain (1/K), reset, derivative and filter time (s) | `Controller` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed** (part I, Tables 5 and 7, pp. 124 to 129): all properties and sizes of the plates, the electrode kinetics, the reforming rate, the
# Nusselt number 3.09, the feed (steam/carbon 2, 10 % reformed), 75 % fuel utilisation, both inlets at 1023 K, 1 bar. Part II (p. 141) sets the air ratio to 8.93
# instead of 8.5, so that the fuel leaves at 1123 K at the design load of 0.5 A/cm².
#
# **Not printed, and what the page takes.** Part I (p. 128) describes the method for the gas properties: values at the inlet conditions, for an ideal gas,
# kept constant; the values themselves are not printed. Every agreement with the paper below rests on the following, chosen or inferred here.
#
# - The heat capacities, the reaction enthalpies and the standard potential: NIST data (page `D3.8`).
# - The thermal conductivities of the gases: 0.15 W/(m K) for the fuel and 0.07 for the air, round handbook sizes (CHOSEN).
# - How a partial pressure follows from a concentration: $p = CRT$ with the inlet velocity kept constant. Fig. 8 of part I decides it (R1).
#   The pressures then no longer add up to 1 bar near the outlet.
# - The temperature in the reforming rate: that of the fuel (CHOSEN).
# - The units of the controller constants: read from the drawn curves (R5).
#
# **Assumptions of the papers:** the repeating cell in the middle of a large stack, no heat loss, gas flows and heat capacities constant at their
# inlet values (p. 128), one voltage. **CHOSEN by the page:** quasi-steady gases (they pass in about a second or less, the plates need minutes); the integral of the
# controller is held while the air ratio is at a bound; lower heating values of 802.3, 241.8 and 283.0 kJ/mol for methane, hydrogen and carbon monoxide.
# The thresholds of the verdicts come from a separate preliminary calculation, so their values were known; none was changed after this page was run.
#
# "Let go" below means that the air ratio stays at 8.93 and the outlet cools; "held" means that the air ratio is cut until the fuel leaves at 1123 K.

# %%
O = M.Options()
B = O.base
SHOMATE = "D3.8-degroote-froment-cpox-adiabatic-reformer"
_table = load_data("nist-webbook-shomate.csv", page=SHOMATE)
TH = M.Thermo(_table)
RUN = M.Runner(TH)
_c = M.Cell(TH, B, 2)
print(f"feed per mol carbon: " + ", ".join(f"{k} {v:.4f}" for k, v in _c.feed.items()) + f"; sum {_c.n_feed:.3f} mol")
print(f"heat capacities (NIST, inlet, constant): fuel {_c.c_fuel:.3f} J/(K mol C), air {_c.c_air:.4f} J/(mol K)")
print(f"heat transfer: fuel {_c.k_f:.1f}, air {_c.k_a:.1f} W/(m2 K); radiation factor {_c.rad:.3e} W/(m2 K4)")
print("fuel residence time: " + ", ".join(f"{M.residence_time(TH, M.at_load(B, j)):.2f} s at {j} A/cm2" for j in (0.3, 0.7))
      + "  (printed: 0.71 to 0.30 s, part II p. 143)")

# %% [markdown]
# ## The data
#
# **Neither paper has a measurement of this cell.** Everything it tabulates or draws is calculated by the authors' own program, so an agreement
# below says that the page solves the same equations, not that a cell behaves so. Part I says it itself: "no data is yet available to allow for the
# validation of developed models" (p. 130).
#
# - `aguiar2005-tables3-4.csv`: the twelve different steady states of Tables 3 and 4, as printed.
# - `aguiar2004-fig7-fig8.csv` and `aguiar2005-fig4.csv`, `-fig5`, `-fig7` to `-fig11`: drawn model curves, DIGITISED (tier 6 in the sense of the catalogue:
#   simulations). Of Fig. 8 only the curve for 0.3 A/cm² was read, over its length and again over the first 1.2 cm from the inlet (key `8_0.3_inlet`). Fig. 6 (voltage and power against time) was not digitised.
# - `check_values.csv`: values from an independent script (another discretisation, no pymrm).
# - The NIST coefficients are borrowed from page `D3.8`. That page notes small enthalpy steps between the temperature ranges (+0.18 J/mol for hydrogen at
#   1000 K). This page uses one range per species, so no step is crossed; hydrogen uses the range above 1000 K also below it, and the message
#   is printed with the lower range beside it (R2).

# %%
FILES = ["aguiar2004-fig7-fig8.csv"] + [f"aguiar2005-fig{k}.csv" for k in (4, 5, 7, 8, 9, 10, 11)]
D = {}
for f in FILES[1:]:
    for key, g in load_data(f, page=PAGE).groupby("panel_curve"):
        D[key] = g.iloc[:, 1:].to_numpy(float)
D["part1"] = {k: g.iloc[:, 1:].to_numpy(float) for k, g in load_data(FILES[0], page=PAGE).groupby("curve")}
D["fig8"] = D["8_0.3"]
D["states"] = load_data("aguiar2005-tables3-4.csv", page=PAGE)
_check = load_data("check_values.csv", page=PAGE)
D["check"] = _check.set_index("name").value.to_dict()
_runs = [("4b_0.3", "5_0.3", 1123.1, 0.3), ("4b_0.4", "5_0.4", 1123.1, 0.4), ("4b_0.6", "5_0.6", 1123.1, 0.6),
         ("4b_0.7", "5_0.7", 1123.1, 0.7), ("9_ASP0.3", "10_ASP0.3", 1098.1, 0.3), ("9_ASP0.2", "10_ASP0.2", 1073.1, 0.2)]
D["runs"], D["loads"] = [M.drawn_run(D[a], D[b], s) for a, b, s, _ in _runs], [r[3] for r in _runs]
for f in FILES + ["aguiar2005-tables3-4.csv", "check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
print(cite_data(load_meta("nist-webbook-shomate.csv", page=SHOMATE)))

# %% [markdown]
# ## PyMRM implementation
#
# Seven fields per finite volume, the shape `(n, 7)`: the temperatures of the fuel, the air, the cell plate and the interconnect, the share of the current,
# the methane left and the current density. Two unknowns belong to the whole cell: the voltage and the air ratio.
#
# - `construct_convflux_upwind` carries the four gas-side fields: the inlet value is given, the outlet is `{"outflow": True}`.
# - `construct_grad` and `construct_div` conduct the heat along the two plates, with `{"a": 1, "b": 0, "d": 0}` at both ends ($dT/dn = 0$).
# - `NumJac` differentiates the local laws of one volume; the operators are constant and assembled once.
# - `newton` solves the bordered system. The last equation is either "the air ratio is given" or "the fuel leaves at the set-point".
#
# The same Jacobian serves three purposes: the steady state, the time steps, and, after the fields without storage are eliminated, the matrix $A$ of
# $dy/dt = Ay$ for the two plate temperatures. An **eigenvalue** of $A$ says how fast a small disturbance grows (positive real part) or dies out
# (negative real part), and its imaginary part how fast it swings. With the two memories of the controller added, the same matrix gives the
# stability of the controlled cell, the **loop**.
#
# Every deciding number is computed on 100 and on 200 equal volumes and extrapolated (first-order upwind, so the limit is twice the fine value minus the coarse one). What
# redraws the paper is computed on 100 volumes. Time runs use BDF2.

# %%
_cell = M.Cell(TH, M.at_load(B, 0.2), 20)
_z = _cell.guess() * (1 + 0.01 * np.sin(np.arange(_cell.k + 2)))
_j = [check_jacobian(lambda y, last=last: _cell.residual(y, last), _z) for last in (("air", 8.93), ("outlet", 1123.0))]
print(f"Jacobian against central differences: {'ok' if all(q['ok'] for q in _j) else 'FAILED'}, "
      f"largest relative error below 1e-4 (here {max(q['max_rel_error'] for q in _j):.0e})")
_s = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(RUN, list(_check.name)), page=PAGE)
_worst = max(((abs(CHECK[n]) / r, n) for n, r in zip(_check.name, _check.rtol)))
print(f"{len(CHECK)} of {len(_check)} check values reproduced, each within its rtol "
      f"(here worst |deviation|/rtol {_worst[0]:.2f}, {_worst[1]})")
TIMES["check values"] = time.time() - _s
A = {}
for _name in M.STUDIES:
    _s = time.time()
    A.update(M.STUDIES[_name](RUN, O, D))
    TIMES[_name] = time.time() - _s
assert A["c17_restarts"] == 0 and A["c1_plate_max"] < 1136.5 and A["c2_T_rms"] < 2, "stop rule"

# %% [markdown]
# ## Results
#
# ### R1. The published cell, rebuilt
#
# Nothing is fitted here. The gas conductivities, the heat capacities, the standard potential and the pressure rule are not printed and are taken as stated above.

# %%
st = D["states"]
print("steady states of part II, Tables 3 and 4 (pp. 143, 145); 100 volumes")
print("load A/cm2  air ratio  outlet K printed  rebuilt - printed, K   voltage V printed  rebuilt - printed, mV")
for r, a, b in zip(st.itertuples(), A["states_dT"], A["states_dU"]):
    print(f"   {r.load_A_cm2:.1f}       {r.air_ratio:5.2f}        {r.T_fuel_out_K:6.1f}            {a:+5.2f}                  {r.voltage_V:.3f}               {b:+5.1f}")
_yP = M.study_rebuilt(RUN, replace(O, base=replace(B, pressure="yP")), D)
say("""| calculated quantity | printed | rebuilt | with $p = yP$ |
|---|---|---|---|
| cell plate, highest and lowest, K (part I, p. 131) | 1135 and 981 | <<a:.1f>> and <<b:.1f>> | <<ya:.1f>> and <<yb:.1f>> |
| lowest fuel temperature, K (54 K below the inlet) | 969 | <<c:.1f>> | <<yc:.1f>> |
| twelve states: outlet temperature, rms and largest gap, K | | <<d:.2f>> and <<e:.2f>> | <<yd:.2f>> and <<ye:.2f>> |
| twelve states: largest gap in voltage, mV | | <<f:.1f>> | <<yf:.1f>> |
| Fig. 7 of part I, rms: plate, fuel, interconnect, air, K | drawn | <<g1:.2f>>, <<g2:.2f>>, <<g3:.2f>>, <<g4:.2f>> | <<h1:.1f>>, <<h2:.1f>>, <<h3:.1f>>, <<h4:.1f>> |
| Fig. 8 of part I, current density, rms, A/cm² | drawn | <<g5:.4f>> | <<h5:.4f>> |
| Fig. 8 of part II, plate at 0.3 A/cm² held, rms, K | drawn | <<g6:.1f>> | <<h6:.1f>> |
| six efficiencies of part I, largest gap, points of % | 40.2 to 59.8 | <<i:.2f>> | <<yi:.2f>> |""",
    a=A["c1_plate_max"], b=A["c1_plate_min"], c=A["c1_fuel_min"], d=A["c2_T_rms"], e=A["c2_T_max"], f=A["c2_U_max"],
    g1=A["c3_T_PEN"], g2=A["c3_T_fuel"], g3=A["c3_T_I"], g4=A["c3_T_air"], g5=A["c3_j"], g6=A["c3_fig8"], i=A["c4_gap"],
    ya=_yP["c1_plate_max"], yb=_yP["c1_plate_min"], yc=_yP["c1_fuel_min"], yd=_yP["c2_T_rms"], ye=_yP["c2_T_max"], yf=_yP["c2_U_max"],
    h1=_yP["c3_T_PEN"], h2=_yP["c3_T_fuel"], h3=_yP["c3_T_I"], h4=_yP["c3_T_air"], h5=_yP["c3_j"], h6=_yP["c3_fig8"], yi=_yP["c4_gap"])
_s1 = RUN.state(replace(B, air=8.5), 100)
_h = _s1.heats()
_p = M.voltage_parts(TH, _s1.cell.cfg, _h["j"], _h["T_p"], _h["p"]["H2"], _h["p"]["H2O"], _h["p_O2"])
_sum = sum(v.mean() for k, v in _p.items() if k != "open circuit")
_c = {k: 100 * v.mean() / _sum for k, v in _p.items()}
print("efficiencies, %, rebuilt (printed): " + ", ".join(f"{x:.1f} ({y})" for x, y in A["efficiencies"]))
say("""**The pressure rule.** At the outlet of part I the drawn loss lines give a concentration loss of 0.016 V and an activation loss of 0.055 V at the anode. With
$p = CRT$ the printed equations give <<a:.4f>> and <<b:.4f>> V, with $p = yP$ <<c:.4f>> and <<d:.4f>> V. The page therefore uses $CRT$ for the published cell. The mean losses
divide into <<e1:.0f>> % cathode activation, <<e2:.0f>> % anode activation, <<e3:.0f>> % ohmic and <<e4:.0f>> % anode concentration (printed on p. 132: 45, 31, 22 and 2 %).""",
    a=D["check"]["fig8_outlet_conc_CRT"], b=D["check"]["fig8_outlet_anode_act_CRT"], c=D["check"]["fig8_outlet_conc_yP"],
    d=D["check"]["fig8_outlet_anode_act_yP"], e1=_c["act cathode"], e2=_c["act anode"], e3=_c["ohmic"], e4=_c["conc anode"])
_s2 = RUN.state(B, 100)
_box = [RUN.state(replace(c, scheme="box"), 800) for c in (replace(B, air=8.5), B)]
_printed = (5.64, 2.98, 1.83)                    # part I, p. 130
_lim = A["limits"]
_drop = [A["inlet_drop"], M.inlet_drop(_s2)] + [M.inlet_drop(s) for s in _box]
_sh1, _sh2 = A["shares"], M.heat_shares(TH, _s2)
_all = list(_sh1.values())
say("""**Three printed results are not met.** The causes are not established, and nothing below uses these numbers.

- The anode limiting current density of part I (p. 130, Fig. 5: 1073 K, a fully reformed fuel mixture) is printed as 5.64, 2.98 and 1.83 A/cm² at 50, 75 and 85 % fuel utilisation. The rebuilt cell gives <<l1:.2f>>, <<l2:.2f>> and <<l3:.2f>>. That is <<p1:.0f>> to <<p2:.0f>> % lower. At 0 % utilisation the printed 10.1 is met (<<l0:.1f>>).
- The fall of the plate temperature at the inlet is "only 18 K" in part I (p. 131, air ratio 8.5) and "around 17 K" in part II (p. 141, air ratio 8.93). Here it is <<d1:.0f>> and <<d2:.0f>> K on 100 volumes, and <<e1:.0f>> and <<e2:.0f>> K with 800 volumes of the second-order scheme. The fall is the plate at the inlet face less its lowest value. On 100 volumes the gap to the printed values is 1 to 2 K.
- Both papers say that the heat consumed by the reforming is 45 % of "the total heat produced in the cell" (part I, p. 131; part II, p. 141). The page's definition, the reforming heat over the heat released in the cell plate, gives <<r1:.0f>> % at the air ratio of part I and <<r2:.0f>> % at that of part II. Five definitions give <<lo:.0f>> to <<hi:.0f>> %: they net the shift reaction off, count it as produced, or add the heat of condensing the product water. The nearest to 45 is <<nr:.1f>> %. The papers do not say how their share is formed.""",
    l0=M.limiting_current(TH, B, 0.0), l1=_lim[0], l2=_lim[1], l3=_lim[2], p1=100 * (1 - _lim[0] / _printed[0]), p2=100 * (1 - _lim[2] / _printed[2]), d1=_drop[0], d2=_drop[1], e1=_drop[2], e2=_drop[3],
    r1=_sh1["page"], r2=_sh2["page"], lo=min(_all), hi=max(_all), nr=min(_all, key=lambda v: abs(v - 45)))

# %% [markdown]
# ### R2. Held against let go at 0.2 A/cm²

# %%
let, held = (RUN.state(M.at_load(B, 0.2), 200, T) for T in (None, 1123.0))
fig, ax = plt.subplots(2, 1, figsize=(8.4, 6.6), sharex=True, height_ratios=[1.7, 1])
xx = let.x * 40
ax[0].plot(xx, let.T_P, color=LET, lw=2, label="let go: air ratio stays 8.93")
ax[0].plot(xx, held.T_P, color=HELD, lw=2, label=f"held: air cut to {held.air:.2f}, fuel leaves at 1123 K")
_cold = held.T_P < let.T_P
ax[0].fill_between(xx, held.T_P, let.T_P, where=_cold, color=LET, alpha=0.18, lw=0)
ax[0].fill_between(xx, held.T_P, let.T_P, where=~_cold, color=HELD, alpha=0.18, lw=0)
ax[0].annotate("held cell is colder", (15, 0.5 * (np.interp(15, xx, held.T_P) + np.interp(15, xx, let.T_P))), ha="center", va="center", fontsize=11)
ax[0].annotate("hotter", (37.4, 1085), xytext=(31.5, 1112), arrowprops=dict(arrowstyle="->", color=HELD), color=HELD, fontsize=11)
ax[0].axvline(40 * A["c5_cross"], color=GREY, ls=":")
ax[0].set(ylabel="cell plate temperature, K", title="Holding the outlet hot cools most of the cell (0.2 A/cm², calculated)")
ax[0].legend(loc="upper left")
ax[1].plot(xx, let.j / 1e4, color=LET, lw=2)
ax[1].plot(xx, held.j / 1e4, color=HELD, lw=2)
ax[1].axvline(40 * A["c5_cross"], color=GREY, ls=":")
ax[1].set(xlabel="distance from the inlet, cm", ylabel="current density, A/cm²", xlim=(0, 40))
ax[1].annotate("inlet of\nfuel and air", (0.4, 0.42), fontsize=9)
ax[1].annotate("outlet", (39.7, 0.12), ha="right", fontsize=9)
ax[1].annotate("the current moves to the hot end", (35.5, np.interp(35.5, xx, held.j / 1e4)), xytext=(13, 0.42), arrowprops=dict(arrowstyle="->", color=HELD), color=HELD)
fig.tight_layout()
plt.show()

# %%
m2, m3 = A["message"], A["at03"]
_fall = {n: [RUN.state(M.at_load(B, 0.2), n, T).report()["fall"] for T in (None, 1123.0)] for n in (100, 200, 400)}
_fine = [RUN.state(replace(M.at_load(B, 0.2), scheme="box"), 1600, T).report()["fall"] for T in (None, 1123.0)]
_paper = [(0.5, None), (0.3, 1123.0)]                       # the two states that the paper draws: 0.5 A/cm2, and 0.3 held
_f40, _f100 = ([-RUN.state(M.at_load(B, j), n, T).report()["fall"] for j, T in _paper] for n in (40, 100))
_f800 = [RUN.state(replace(M.at_load(B, 0.2), scheme="box"), 800, T).report()["fall"] for T in (None, 1123.0)]
_pap800, _pap1600 = ([RUN.state(replace(M.at_load(B, j), scheme="box"), n, T).report()["fall"] for j, T in _paper] for n in (800, 1600))
_fig8 = D["8_0.3_inlet"]
_dQ = (B.air - m2["air_held"]) * 2000 * B.L * B.W / (4 * M.F) / M.O2 * sum(
    y * (TH.H(s, 1023.0) - TH.H(s, 298.15)) for s, y in (("O2", M.O2), ("N2", 1 - M.O2)))
_bl = [M.blower(M.at_load(B, 0.2), a) for a in (B.air, m2["air_held"])]
_gain, _dW = A["c5_loss"] * 1e-3 * 2000 * B.L * B.W, _bl[0]["power"] - _bl[1]["power"]
say("""| 0.2 A/cm², calculated | let go | held | difference |
|---|---|---|---|
| air ratio | 8.93 | <<lh:.3f>> | |
| fuel outlet, K | <<Tl:.1f>> | 1123 | <<dr:.1f>> |
| voltage, V | <<Ul:.4f>> | <<Uh:.4f>> | <<dU:.1f>> mV |
| mean cell plate temperature | | | <<dT:.1f>> K |
| largest local cooling | | | <<lg:.1f>> K |
| part of the length that is colder when held | | <<cr:.1f>> % | |
| steepest rise of the plate temperature towards the outlet, K/cm | <<rl:.2f>> | <<rh:.2f>> | times <<ra:.2f>> |

The paper prints no state at 0.2 A/cm² with the fixed set-point. At 0.3 A/cm² it does (Table 4, p. 145): 0.733 V let go and 0.722 V held, so 11 mV given up. The rebuilt cell gives <<l3:.1f>> mV
there, a colder first <<c3:.0f>> % and a steepest rise of <<r3a:.1f>> against <<r3b:.1f>> K/cm. Their Fig. 7 (p. 143) draws the steepest rise at this load, in the new steady state, at <<g1:.1f>> K/cm without temperature control and <<g2:.1f>> with it (digitised), above their limit of 10 K/cm.""",
    lh=m2["air_held"], Tl=m2["T_let"], dr=m2["drop"], Ul=m2["U_let"], Uh=m2["U_held"], dU=m2["dU"], dT=m2["dT"], lg=m2["largest"],
    cr=100 * m2["cross"], rl=m2["rise_let"], rh=m2["rise_held"], ra=A["c5_ratio"], l3=A["c6_loss"], c3=100 * m3["cross"],
    r3a=m3["rise_let"], r3b=m3["rise_held"], g1=D["7a_0.3"][-1, 1], g2=D["7b_0.3"][-1, 1])
say("""**The word "rise".** The authors follow only the gradient towards the outlet. On p. 141: "as the PEN temperatures gradients due to DIR never exceed the maximum defined in Table 2, only the
temperature gradients due to the heat accumulation along the gas flow direction are monitored" (DIR is the reforming inside the cell, the maximum is 10 K/cm). On p. 144: "temperature gradients caused by DIR do
not exceed 10 K cm⁻¹". The page follows the same rise.

**The fall behind the inlet.** On p. 141 the authors call the cooling at the entrance slight (53 K in the fuel, around 17 K in the plate) and write that, "while this is true for the operating conditions and kinetic data used in the present model, temperature gradients due to DIR should always be carefully monitored".
Behind the inlet the calculated plate falls, and how steeply depends on the grid. In the two states that the paper draws, 0.5 A/cm² and 0.3 A/cm² with the outlet held, it is <<s1:.0f>> and <<s2:.0f>> K/cm on 40 volumes and <<t1:.0f>> and <<t2:.0f>> K/cm on 100. With 1600 volumes of a second-order scheme it is <<v1:.0f>> and <<v2:.0f>> K/cm.
At 0.2 A/cm² it is <<a1:.0f>> K/cm let go and <<a2:.0f>> held on 100 volumes, <<b1:.0f>> and <<b2:.0f>> on 200, and <<c1:.0f>> and <<c2:.0f>> on 400. With 1600 volumes of that scheme it is <<d1:.0f>> and <<d2:.0f>>,
close to the limit: the values with 800 and with 1600 volumes of that scheme differ by up to about <<x:.0f>> % in these four states. The papers do not give their grid; they name "the finite difference integration method" (p. 140). In their Fig. 8 (p. 143) the curve for 0.3 A/cm² falls by <<fz:.0f>> K between <<x0:.1f>> and <<x1:.1f>> cm
from the inlet (read on the embedded image, one pixel is 0.5 K and 0.08 cm).

**What the voltage is worth.** The let-go cell takes <<f:.2f>> times as much air. In the air channel alone, laminar flow and a blower of 60 % efficiency (CHOSEN) cost <<dW:.2f>> W more, against <<G:.2f>> W from the higher voltage: about <<pc:.0f>> % of the gain. The extra air must also
be preheated from 298 K to 1023 K, which takes <<q:.0f>> W, to be recovered from the exhaust. Whether a plant gains is not calculated.""",
    a1=-_fall[100][0], a2=-_fall[100][1], b1=-_fall[200][0], b2=-_fall[200][1], c1=-_fall[400][0], c2=-_fall[400][1], d1=-_fine[0], d2=-_fine[1], v1=-_pap1600[0], v2=-_pap1600[1],
    f=B.air / m2["air_held"], dW=_dW, G=_gain, pc=100 * _dW / _gain, q=_dQ, s1=_f40[0], s2=_f40[1], t1=_f100[0], t2=_f100[1],
    x=100 * max(abs(a / b - 1) for a, b in zip(_fine + _pap1600, _f800 + _pap800)), x0=40 * _fig8[0, 0], x1=40 * _fig8[-1, 0], fz=_fig8[0, 1] - _fig8[-1, 1])

# %%
_loads = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
SCAN = [M.extrapolate(O, lambda n, j=j: M.compare(RUN, M.at_load(B, j), n)) for j in _loads]
print("held at 1123 K against air ratio 8.93, extrapolated")
print("load A/cm2   air ratio held   voltage, mV   mean plate, K   colder up to x/L   steepest rise, K/cm: let go, held")
for j, q in zip(_loads, SCAN):
    print(f"   {j:.1f}          {q['air_held']:6.2f}        {q['dU']:+6.1f}         {q['dT']:+6.1f}      "
          + (f"     {q['cross']:.2f}    " if j < 0.45 else "       -     ") + f"        {q['rise_let']:5.1f} {q['rise_held']:5.1f}")
print("At 0.5 A/cm2 both are nearly the same state (air ratio 8.94 and 8.93); above it, holding the outlet means more air, and the signs turn.")
_b = A["sets"]
_h2 = M.study_message(M.Runner(M.Thermo(_table, h2_low=True)), O)
_tot = [sum(s.heats()["p"].values())[-1] for s in (RUN.state(M.at_load(B, 0.2)), RUN.state(M.at_load(B, 0.2), 100, 1123.0))]
_loop = {"paper": A["c11_ref_02"], **{k: v["loop"] for k, v in _b.items()}}
say("""**Does it depend on the heat balance?** The paper keeps the gas flows and heat capacities at their inlet values, and with $p = CRT$ the partial pressures of the fuel add up to <<p1:.2f>> (let go) and <<p2:.2f>> bar (held) at the outlet
of a cell at 1 bar. The page also solves the cell with a closed balance: local flows and heat capacities, pressures that add up to 1 bar. The third row lets the reforming run backwards too, which Eq. 7 leaves out. In these two rows the let-go air ratio is set as the authors
set 8.93: the fuel leaves at 1123 K at 0.5 A/cm².

| balance | let-go air ratio | outlet cools by | voltage | mean plate | colder up to x/L | steepest rise, K/cm (ratio) | loop, real part, 1/ks |
|---|---|---|---|---|---|---|---|
| the paper's | 8.93 | <<g0:.1f>> K | <<a:.1f>> mV | <<b:.1f>> K | <<c:.2f>> | <<d1:.1f>> to <<d2:.1f>> (<<q0:.1f>>) | <<l0:+.2f>> |
| closed | <<e0:.2f>> | <<g1:.1f>> K | <<e1:.1f>> mV | <<e2:.1f>> K | <<e3:.2f>> | <<e4:.1f>> to <<e5:.1f>> (<<q1:.1f>>) | <<l1:+.2f>> |
| closed, reforming reversible | <<f0:.2f>> | <<g2:.1f>> K | <<f1:.1f>> mV | <<f2:.1f>> K | <<f3:.2f>> | <<f4:.1f>> to <<f5:.1f>> (<<q2:.1f>>) | <<l2:+.2f>> |

The finding stands in all three, with <<v1:.0f>> to <<v2:.0f>> mV given up. With the NIST range of hydrogen below 1000 K the first row gives <<h:.1f>> mV.""",
    **{f"g{i}": q["drop"] for i, q in enumerate((m2, _b["closed"], _b["reversible"]))},
    **{f"q{i}": q["rise_held"] / q["rise_let"] for i, q in enumerate((m2, _b["closed"], _b["reversible"]))},
    p1=_tot[0], p2=_tot[1], a=m2["dU"], b=m2["dT"], c=m2["cross"], d1=m2["rise_let"], d2=m2["rise_held"], l0=_loop["paper"], h=-_h2["c5_loss"],
    **{f"e{i}": _b["closed"][k] for i, k in enumerate(("air_let", "dU", "dT", "cross", "rise_let", "rise_held"))},
    **{f"f{i}": _b["reversible"][k] for i, k in enumerate(("air_let", "dU", "dT", "cross", "rise_let", "rise_held"))},
    l1=_loop["closed"], l2=_loop["reversible"], v1=A["loss_reversible"], v2=A["c5_loss"])

# %%
_gas = {"fuel 0.06": dict(lam_fuel=0.06), "fuel 0.30": dict(lam_fuel=0.30), "air 0.05": dict(lam_air=0.05), "air 0.10": dict(lam_air=0.10)}
_s0 = M.sensitivity(RUN, O, D)
SENS = {k: M.sensitivity(RUN, O, D, **v) for k, v in _gas.items()}
print("the two chosen gas conductivities, W/(m K): fuel 0.15, air 0.07 (chosen); four other states")
print("state         voltage given up, mV   loop at 0.2, 1/ks   loop at 0.3, 1/ks   outlet rms on the 12 printed states, K")
for k, v in {"chosen": _s0, **SENS}.items():
    print(f"  {k:10s}  {v['loss']:14.1f} {v['loop_02']:18.2f} {v['loop_03']:18.2f} {v['T_rms']:22.1f}")
_turn = [k for k, v in SENS.items() if v["loop_03"] > 0]
say("""**How much rests on the two chosen gas conductivities?** Four other states were computed: the fuel at 0.06 and 0.30 W/(m K) (chosen: <<cf:.2f>>) and the air at 0.05 and 0.10 (chosen: <<ca:.2f>>). The voltage given up at 0.2 A/cm² stays between <<lo:.1f>> and <<hi:.1f>> mV (chosen values: <<b:.1f>>).
The loop at 0.2 A/cm² grows in <<n2>> (<<a2:+.2f>> to <<b2:+.2f>> 1/ks). The loop at 0.3 A/cm², damped with the chosen values (<<c3:+.2f>> 1/ks), is damped in <<n3>> of the four. It grows for <<turn>> (<<t3:+.2f>> 1/ks), where the rms of the outlet temperature on the twelve printed states is <<r1:.1f>> K,
against <<r0:.1f>> K with the chosen values.""",
    cf=B.lam_fuel, ca=B.lam_air, lo=min(v["loss"] for v in SENS.values()), hi=max(v["loss"] for v in SENS.values()), b=_s0["loss"],
    n2="all four" if all(v["loop_02"] > 0 for v in SENS.values()) else "not all of the four", a2=min(v["loop_02"] for v in SENS.values()), b2=max(v["loop_02"] for v in SENS.values()), c3=_s0["loop_03"],
    n3={2: "two", 3: "three", 4: "all"}[sum(v["loop_03"] <= 0 for v in SENS.values())], turn=" and ".join(_turn), t3=max(SENS[k]["loop_03"] for k in _turn), r1=max(SENS[k]["T_rms"] for k in _turn), r0=_s0["T_rms"])

# %% [markdown]
# ### R3. Why: two steps that both cool the cell, in no fixed shares
#
# The change is taken apart in two steps. First only the air is cut, and every part of the cell keeps the current it had when let go. Then the current may move too.

# %%
_x = np.array([2, 6, 10, 14, 20, 28, 36]) / 40


def _steps(n):
    a, k, b = M.kept_profile(RUN, M.at_load(B, 0.2), n)
    d = [np.interp(_x, a.x, s.T_P - a.T_P) for s in (k, b)]
    heats = []
    for s in (a, b):
        h, dx = s.heats(), B.L / n * B.W
        heats.append([[np.interp(x, np.linspace(0, 40, n + 1), np.append(0, np.cumsum(h[key]) * dx)) for x in (5, 10, 20)]
                      for key in ("to_plates", "heat")] + [[np.interp(0.5, np.linspace(0, 1, n + 1), np.append(0, s.q))] * 3])
    return np.array(d), np.array(heats)


_two = [_steps(n) for n in (100, 200)]
_d, _hh = (M.richardson(p, q) for p, q in zip(*_two))
print("change of the cell plate temperature, K (0.2 A/cm2, extrapolated)")
print("distance from the inlet, cm      " + "".join(f"{40 * x:7.0f}" for x in _x) + "     mean")
print("less air, current profile kept   " + "".join(f"{v:7.0f}" for v in _d[0]) + f"  {A['cause_air']:7.1f}")
print("less air, current free to move   " + "".join(f"{v:7.0f}" for v in _d[1]) + f"  {A['cause_all']:7.1f}")
print("\nheat to the plates, W, in the first      5 cm   10 cm   20 cm")
for lab, row in zip(("let go", "held"), _hh):
    print(f"  {lab:7s} from the air                 " + "".join(f"{v:7.1f}" for v in row[0]))
    print(f"  {lab:7s} made by the cell itself      " + "".join(f"{v:7.1f}" for v in row[1]))
say("""**Step one.** The air enters hotter than the plate where the methane reforms, and heats it. With less air the first 5 cm get <<a:.1f>> instead of <<b:.1f>> W from it. With the current profile kept, the plate becomes colder over the first 20 cm and beyond, and hotter near the outlet; the mean falls by <<c:.1f>> K.
**Step two.** A colder part of the cell conducts and reacts less well, so under one common voltage the current leaves it for the hot end: the first half of the cell carries <<e:.0f>> % of the current instead of <<d:.0f>> %. Its own heat goes along: <<g:.1f>> instead of <<f:.1f>> W in the first 20 cm. That
brings the mean to <<h:.1f>> K. Over the first 20 cm the held cell even receives more heat from the air (<<k:.1f>> against <<i:.1f>> W), because its plate is colder; what it lacks there is its own heat.""",
    a=_hh[1, 0, 0], b=_hh[0, 0, 0], c=-A["cause_air"], d=100 * _hh[0, 2, 0], e=100 * _hh[1, 2, 0], f=_hh[0, 1, 2], g=_hh[1, 1, 2],
    h=A["cause_all"], i=_hh[0, 0, 2], k=_hh[1, 0, 2])
say("""**In the other order**, with the current moving first at the let-go air ratio, the mean falls by <<x:.1f>> K, and the air then takes it <<y:.1f>> K further. Each of the four steps makes the plate colder over at least <<m:.0f>> % of the length. So each step cools most of the cell, and the steps have no fixed shares:
the air alone gives <<s1:.0f>> % of the <<t:.1f>> K when it comes first and <<s2:.0f>> % when it comes second.""",
    x=-A["cause_cur1"], y=A["cause_cur1"] - A["cause_all"], m=100 * A["steps_colder_min"], t=-A["cause_all"], s1=100 * A["cause_air"] / A["cause_all"],
    s2=100 * (A["cause_all"] - A["cause_cur1"]) / A["cause_all"])
say("""**For small changes too.** At the held state, one more unit of air ratio changes the fuel outlet by <<a:.1f>> K, the mean of the cell plate by <<b:+.1f>> K and the mean of three thermocouples in the plate at a quarter, half and three quarters of the length (CHOSEN) by <<c:+.1f>> K. More air cools the
outlet and warms the rest.""", a=A["c7_outlet"], b=A["c7_mean"], c=A["c7_three"])

# %% [markdown]
# ### R4. Where the voltage loss at 0.2 A/cm² ends: short cells, and methane reformed upstream
#
# The 0.4 m of the model are, in the authors' words, "four individual cells in series, each of 10 cm × 10 cm" (part II, p. 138). Heat conducted along the plates works against the effect, and it counts more in a
# short cell. In each variant the let-go air ratio is set by the authors' rule: the fuel leaves 100 K above the inlet at 0.5 A/cm². The **conduction number** compares the two:
#
# $$\Lambda = \frac{\lambda_P\tau_P + \lambda_I\tau_I}{(\text{heat capacity flow of the let-go air per width})\times L}.$$

# %%
_one = replace(O, grids=(100,))
_s = time.time()
PATHS = M.R4_PATHS
CUT = {k: [(M.number_at(RUN, O, **c), M.voltage_change(RUN, _one, **c), c) for c in v] for k, v in PATHS.items()}
UP = [(u, M.voltage_change(RUN, _one, upstream=u)) for u in M.R4_UPSTREAM]
fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.1), sharey=True)
for (k, v), mk, c in zip(CUT.items(), "osv", (LET, HELD, GREY)):
    ax[0].plot([q[0] for q in v], [q[1] for q in v], mk + ("-" if k != "length, half the conductivity" else ""), color=c, label="changed: " + k)
ax[0].annotate("0.4 m", (CUT["length"][0][0], CUT["length"][0][1]), xytext=(0.07, -24.5), va="center", arrowprops=dict(arrowstyle="->", color=GREY))
ax[0].annotate("0.1 m", (CUT["length"][-1][0], CUT["length"][-1][1]), xytext=(0.165, 15.5), va="center", arrowprops=dict(arrowstyle="->", color=GREY))
ax[1].plot([100 * u for u, _ in UP], [v for _, v in UP], "o-", color=LET)
for a in ax:
    a.axhline(0, color="k", lw=0.8)
ax[0].axvline(A["c18_length"], color=GREY, ls=":")
ax[1].axvline(100 * A["c20_upstream"], color=GREY, ls=":")
ax[0].set(xlabel="conduction number, let-go air", ylabel="voltage, held minus let go, mV", title="heat conduction along the plates")
ax[1].set(xlabel="methane reformed before the cell, %", title="upstream reforming (cell of 0.4 m)")
ax[0].legend(fontsize=8.5, loc="upper left")
fig.suptitle("Where holding the outlet stops costing voltage (0.2 A/cm², calculated)", y=1.0)
fig.tight_layout()
plt.show()
_short = A["short"]
_cl = [M.voltage_change(RUN, replace(O, base=replace(B, balance="closed")), **k) for k in (dict(L=0.1), dict(upstream=0.5))]
_k = lambda j, **c: M.extrapolate(O, lambda n: M.compare(RUN, M.at_load(B, j, **c), n, 1123.0, 100.0))
_low, _half = {"L": _k(0.1, L=0.1), "up": _k(0.1, upstream=0.5)}, _k(0.2, upstream=0.5)
say("""**One cell of 0.1 m** gives <<a:.1f>> mV more when held at this load, and its plate is <<b:.1f>> K warmer on average. The first <<s1:.0f>> % of its length is still colder, by up to <<m1:.0f>> K; with half of the methane reformed upstream it is the first <<s2:.0f>> %, by up to <<m2:.0f>> K.
Held or let go, the temperature of the cell of 0.1 m climbs steeply: <<e:.0f>> and <<f:.0f>> K/cm at the steepest.

**The voltage loss vanishes at a conduction number of <<c:.3f>>** when the length is changed (at <<L:.3f>> m) and at <<d:.3f>> when the conductivity of the interconnect is changed (at <<k:.0f>> W/(m K)). **Upstream reforming** ends it at <<u:.0f>> % of the methane; with half of the methane reformed upstream the held cell gives <<h:.1f>> mV more.
With the closed balance the two cases give <<z1:+.1f>> and <<z2:+.1f>> mV.

**The voltage loss and the cooling do not end together.** At <<L:.3f>> m, where the voltage difference is zero, the held plate is still <<zd:.0f>> K colder on average and its first <<zc:.0f>> % is colder. In every one of the <<nv:d>> variants computed here at 0.2 A/cm² the held cell has the steeper rise (smallest ratio <<rm:.2f>>).""",
    a=A["c19_dU"], b=A["c19_dT"], c=A["c18_length"], d=A["c18_conductivity"], L=A["zero_L"], k=A["zero_lam_I"], u=100 * A["c20_upstream"],
    z1=_cl[0], z2=_cl[1], h=A["c20_half"], e=_short["rise_held"], f=_short["rise_let"], s1=100 * _short["cross"], m1=-_short["largest"], s2=100 * _half["cross"], m2=-_half["largest"],
    zd=-A["zero_dT"], zc=100 * A["zero_cross"], nv=A["n_variants"], rm=A["rise_ratio_min"])

# %%
_joint = [(L, [M.voltage_change(RUN, _one, L=L, upstream=u) for u in M.R4_JOINT_U]) for L in M.R4_JOINT_L]
_byload = [(j, M.voltage_change(RUN, _one, j, L=0.1), M.voltage_change(RUN, _one, j, upstream=0.5)) for j in (0.1, 0.2, 0.3, 0.4)]
print("voltage, held minus let go, mV (100 volumes)")
print("both changed, 0.2 A/cm2    10 %    30 %    50 % reformed upstream")
for L, v in _joint:
    print(f"  length {L:.1f} m          " + "".join(f"{x:8.1f}" for x in v))
print("other loads, A/cm2     cell of 0.1 m    half reformed upstream (0.4 m)")
for j, a, b in _byload:
    print(f"  {j:.1f}                    {a:+6.1f}            {b:+6.1f}")
_other = {"base": {}, "0.3 A/cm2": dict(load=0.3), **{k: dict(v) for k, v in M.R4_OTHER.items() if k != "base"}}
ZERO = {}
for name, k in _other.items():
    load = k.pop("load", 0.2)
    if "balance" in k:
        oo, k = replace(_one, base=replace(B, **k)), {}
    else:
        oo = _one
    ZERO[name] = [M.number_at(RUN, oo, load, **k, **{f: M.zero_of(RUN, oo, f, lo, hi, load, **k)}) for f, lo, hi in (("L", 0.08, 0.4), ("lam_I", 25.0, 400.0))]
print("\nconduction number at which the voltage difference is zero (100 volumes): by length, by conductivity")
for k, v in ZERO.items():
    print(f"  {k:24s} {v[0]:.3f}  {v[1]:.3f}")
_spread = max(abs(a / b - 1) for a, b in ZERO.values())
say("""**What the number can and cannot do.** Every gas flow is proportional to the length, so the length enters the equations through the conduction term alone: length and conduction act through one number by construction.
Half the length gives the same voltage difference as the full length with <<f:.0f>> times the conduction, to within <<bd:.0e>> mV (here <<g:.0e>>). The two paths of the table differ by up to <<s:.0f>> % in the number at the zero, because the conductivity path changes the interconnect only.
The critical value moves with the conditions, from <<lo:.3f>> to <<hi:.3f>> here.

**At 0.1 A/cm²** both the cell of 0.1 m and the cell with half of the methane reformed upstream lose voltage when held (table above), although their plates are then <<w1:.0f>> and <<w2:.0f>> K warmer on average. In the cell of 0.1 m the plate is warmer everywhere; in the other the first <<q:.0f>> % is still colder, by up to <<m:.0f>> K.
In both, the open-circuit voltage, averaged over the length, falls when held, by <<o1:.0f>> and <<o2:.0f>> mV, and the losses, averaged in the same way, by <<l1:.0f>> and <<l2:.0f>> mV. That is not the cooling of R3, and its cause is not established.

So the number sorts cells of different length or interconnect under the same feed and load; for another feed or load compute the difference itself (Reuse).""",
    f=O.identity_factor, bd=ID_BOUND, g=A["c18_identity"], s=np.ceil(100 * _spread), lo=min(min(v) for v in ZERO.values()), hi=max(max(v) for v in ZERO.values()),
    w1=_low["L"]["dT"], w2=_low["up"]["dT"], q=100 * _low["up"]["cross"], m=-_low["up"]["largest"], o1=-_low["L"]["d_open"], o2=-_low["up"]["d_open"], l1=-_low["L"]["d_loss"], l2=-_low["up"]["d_loss"])
TIMES["variants"] = time.time() - _s

# %% [markdown]
# ### R5. The controller, read from the drawn curves (DIGITISED)
#
# The paper prints four constants without units. Its drawn curves tell more, without any cell model. When a run has settled, only the integral still holds the air ratio away from 8.93, so the
# integral gain $K/\tau_i$ is that distance over the time integral of the temperature error.

# %%
print("run (figures of part II)       integral gain, 1/(K s)     per load, 1/(K s) per A/cm2")
for lab, (j, k) in zip(("4b, 5: 0.3 A/cm2", "4b, 5: 0.4", "4b, 5: 0.6", "4b, 5: 0.7", "9, 10: 0.3, set-point 1098 K", "9, 10: 0.2, set-point 1073 K"), A["integral"]):
    print(f"  {lab:30s} {k:.2e}                   {k / j:.2e}")
_ref = M.reference_controller(TH, B)
_J = M.JUMPED
_mis = {"reference": M.controller_misfit(D["runs"], D["loads"], _ref.gain, _ref.reset, _ref.derivative, _ref.filter)[:, 0],
        "fitted": M.controller_misfit(D["runs"], D["loads"], M.FITTED["gain"], *(2 * M.FITTED[k] for k in ("reset", "derivative", "filter")))[:, 0],
        "gain from the jump, times as reference": M.controller_misfit(D["runs"], D["loads"], A["c8_jump_gain"], _ref.reset, _ref.derivative, _ref.filter)[:, 0],
        "gain from the jump, other times": M.controller_misfit(D["runs"], D["loads"], _J["gain"], _J["reset"], _J["derivative"], _J["filter"])[:, 0],
        "times 100 s, gain 0.0275, PID": np.array([M.controller_misfit([r], [0.5], M.SECONDS_PID.gain, 100, 100, 100)[0, 0] for r in D["runs"]]),
        "times 100 s, gain 0.0275, PI": np.array([M.controller_misfit([r], [0.5], M.SECONDS_PID.gain, 100, 0, 100)[0, 0] for r in D["runs"]])}
print("\nrms of the air ratio on the six drawn runs, with the drawn temperature (same order)")
for k, v in _mis.items():
    print(f"  {k:34s}" + " ".join(f"{x:.3f}" for x in v))
say("""On the four runs with the fixed set-point the integral gain changes by a factor <<a:.2f>>, but per load by <<b:.2f>> only: it is proportional to the load. A reset time of 100 s would not do that. The residence time of the fuel in the channel is proportional to one over the load, and 100 residence times with a gain of 0.021 1/K follow the six curves
(the **reference** controller of this page; at 0.5 A/cm² its three times are <<t:.1f>> s). That the authors' program works so is an inference from the figures; the reason is not established. The **fitted** controller has a gain of 0.022 1/K and times of 24, 21 and 31 s times one over the load in A/cm².

The jump of the air ratio at time zero in Fig. 10 asks for a gain of about <<g:.3f>> 1/K. With 100 residence times that gain does not follow the curves (third row). With other times, fitted with the jump as extra data, it follows all six (fourth row; worst rms <<w:.2f>>, against <<w0:.2f>> for the reference).
Its loop grows at 0.2 A/cm² too (<<x:+.2f>> 1/ks) and is damped at 0.3 (<<y:+.2f>>). The curves fix the integral gain better than the four constants one by one.""",
    a=A["c8_ratio"], b=A["c8_per_load"], t=_ref.reset, g=A["c8_jump_gain"], w=_mis["gain from the jump, other times"].max(), w0=_mis["reference"].max(), x=A["c11_jump_02"], y=A["c11_jump_03"])

# %%
_s = time.time()
ALL = [("4b_0.3", "5_0.3", "7b_0.3", 0.3, 1123.0), ("4b_0.4", "5_0.4", None, 0.4, 1123.0), ("4b_0.6", "5_0.6", None, 0.6, 1123.0),
       ("4b_0.7", "5_0.7", None, 0.7, 1123.0), ("9_ASP0.3", "10_ASP0.3", "11_ASP0.3", 0.3, 1098.0), ("9_ASP0.2", "10_ASP0.2", "11_ASP0.2", 0.2, 1073.0),
       ("4a_0.3", None, "7a_0.3", 0.3, None), ("4a_0.4", None, "7a_0.4", 0.4, None), ("4a_0.6", None, "7a_0.6", 0.6, None),
       ("4a_0.7", None, "7a_0.7", 0.7, None), ("9_OL0.2", None, "11_OL0.2", 0.2, None)]
DONE = {(0.3, 1123.0): "c9_03", (0.7, 1123.0): "c9_07", (0.2, 1073.0): "c9_02"}
STEP, STEPS_CLIPPED = {}, 0
print("load steps from 0.5 A/cm2, reference controller, 100 volumes, 20 s steps; rms against the drawn curves")
print("load  set-point K    outlet temperature, K    air ratio    steepest rise, K/cm")
for a, b, c, j, sp in ALL:
    r = A["runs"][DONE[j, sp]] if (j, sp) in DONE else M.load_step(
        RUN, O, j, sp, None if sp is None else M.reference_controller(TH, M.at_load(B, j)), t_end=1800.0 if sp or j == 0.2 else 900.0)
    STEP[a] = r
    t, y = r["table"][:, 0], r["table"]
    e = [M.rms(np.interp(D[k][:, 0], t, y[:, i]) - (r["shift"] if i == 1 else 0) - D[k][:, 1]) if k else np.nan for k, i in ((a, 1), (b, 2), (c, 4))]
    print(f"{j:.1f}   {'none' if sp is None else format(sp, '.0f'):>6s}              {e[0]:6.2f}             " + "      ".join("  -  " if np.isnan(v) else f"{v:.3f}" for v in e[1:]))
_half = M.study_redraw(RUN, replace(O, dt=10.0), D, only=("c9_02",))
print(f"time step 10 s instead of 20 s, 0.2 A/cm2 with set-point 1073 K: {_half['c9_02']:.2f} K")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, c in (("4b_0.3", LET), ("4b_0.7", HELD), ("9_ASP0.2", "#3a8f4d")):
    y = STEP[a]["table"]
    lab = {"4b_0.3": "0.3 A/cm², set-point 1123 K", "4b_0.7": "0.7 A/cm², set-point 1123 K", "9_ASP0.2": "0.2 A/cm², set-point 1073 K"}[a]
    ax[0].plot(y[:, 0], y[:, 1] - STEP[a]["shift"], color=c, label=lab)
    ax[0].plot(D[a][::3, 0], D[a][::3, 1], "o", color=c, mfc="none", ms=4)
    k = {"4b_0.3": "5_0.3", "4b_0.7": "5_0.7", "9_ASP0.2": "10_ASP0.2"}[a]
    ax[1].plot(y[1:, 0], y[1:, 2], color=c)
    ax[1].plot(D[k][::3, 0], D[k][::3, 1], "o", color=c, mfc="none", ms=4)
ax[0].set(xlabel="time after the step, s", ylabel="fuel outlet temperature, K", title="Figs. 4b and 9 of the paper")
ax[1].set(xlabel="time after the step, s", ylabel="air ratio", title="Figs. 5 and 10")
ax[0].legend(title="rebuilt (lines), drawn in the paper (circles)", fontsize=8.5)
fig.tight_layout()
plt.show()
TIMES["load steps"] = time.time() - _s

# %% [markdown]
# The circles are model curves of the paper, not measurements. The lines rest on the unprinted values named above and on the controller read from the same curves.

# %% [markdown]
# ### R6. At 0.2 A/cm² the cell is stable, the cell with the controller as read is not

# %%
_s = time.time()
_jj = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7])
_cell_w = [1e3 * M.extrapolate(O, lambda n, j=j: M.Linear(RUN.state(M.at_load(B, j), n, 1123.0)).cell_eigenvalue()) for j in _jj]
_loop_w = [1e3 * M.extrapolate(O, lambda n, j=j: M.loop_value(RUN, O, j, M.reference_controller(TH, M.at_load(B, j)), n)) for j in _jj]
BIG = M.load_step(RUN, O, 0.2, 1123.0, M.reference_controller(TH, M.at_load(B, 0.2)), t_end=4500.0)
_q = M.reference_controller(TH, M.at_load(B, 0.2))
SOFT = M.load_step(RUN, O, 0.2, 1123.0, replace(_q, gain=_q.gain / 4), t_end=4000.0)
JUMP = M.load_step(RUN, O, 0.2, air=RUN.state(M.at_load(B, 0.2), 100, 1123.0).air, t_end=4000.0)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1.15, 1])
ax[0].plot(_jj, [w.real for w in _cell_w], "o-", color=LET, label="cell alone (air flow fixed)")
ax[0].plot(_jj, [w.real for w in _loop_w], "s-", color=HELD, label="cell with controller")
ax[0].axhline(0, color="k", lw=0.8)
ax[0].axvline(A["c12_load"], color=GREY, ls=":")
ax[0].set(xlabel="load, A/cm²", ylabel="real part of the leading eigenvalue, 1/ks", ylim=(-6, 1.6), title="above zero a small swing grows (outlet at 1123 K)")
ax[0].legend(loc="lower left")
for r, c, lab in ((BIG, HELD, "controller as read"), (SOFT, "#3a8f4d", "a quarter of its gain"), (JUMP, LET, "no controller, air set at once")):
    ax[1].plot(r["table"][:, 0], r["table"][:, 1] - r["shift"], color=c, label=lab)
ax[1].axhline(1123, color="k", lw=0.8, ls="--")
ax[1].set(xlabel="time after the step from 0.5 to 0.2 A/cm², s", ylabel="fuel outlet temperature, K", title="time runs (100 volumes)")
ax[1].legend(fontsize=8.5)
fig.tight_layout()
plt.show()


def turns(r, count=9):
    """Turning points of the outlet temperature in a time run, K."""
    T = r["table"][:, 1] - r["shift"]
    return [T[i] for i in range(1, len(T) - 1) if (T[i] - T[i - 1]) * (T[i + 1] - T[i]) < 0][:count]


_w2 = A["cell_eigenvalues"][1]
_soft = 1e3 * M.extrapolate(O, lambda n: M.loop_value(RUN, O, 0.2, replace(_q, gain=_q.gain / 4), n))
_sec = {(nm, j): 1e3 * M.extrapolate(O, lambda n, c=c, j=j: M.loop_value(RUN, O, j, c, n)) for nm, c in (("PID", M.SECONDS_PID), ("PI", M.SECONDS_PI)) for j in (0.2, 0.3)}
_sq = 1e3 * M.extrapolate(O, lambda n: M.loop_value(RUN, O, 0.2, replace(M.SECONDS_PID, gain=M.SECONDS_PID.gain / 4), n))
_froz = M.study_loop(RUN, replace(O, frozen=True))
print("0.2 A/cm2, controller as read, turning points of the outlet, K: " + ", ".join(f"{v:.0f}" for v in turns(BIG)))
say("""At 0.2 A/cm² a steady state with the outlet at 1123 K exists, at an air ratio of <<l:.2f>>, well inside the allowed 2 to 14. **The cell alone is stable there**: its leading eigenvalue is <<a:.2f>> ± <<b:.1f>>i 1/ks, so a disturbance dies out. The largest real part over 0.1, 0.2, 0.3, 0.5 and 0.7 A/cm² is <<c:.2f>> 1/ks. Set at once to this air flow, without a controller,
the cell settles after an overshoot to <<j1:.0f>> K and a steepest rise of <<j2:.0f>> K/cm (blue line).

**With the controller the swing grows**: <<d:+.2f>> ± <<e:.1f>>i 1/ks at 0.2 A/cm² with the reference and <<f:+.2f>> with the fitted controller; at 0.3 A/cm², where the paper's run settles, <<g:+.2f>> and <<h:+.2f>>. With the chosen gas conductivities the reference loop starts to grow below <<k:.3f>> A/cm²; for <<turn>> W/(m K) it already grows at 0.3 (R2). With a quarter of the reference gain it is damped, slowly (<<m:+.2f>> 1/ks, green line).

The paper says of this case: "No FSP case is shown for the case of a step load change of 0.5 to 0.2 A cm⁻² as no stable solution exists for this case" (p. 145; FSP is the fixed set-point). In the rebuilt cell that holds for the cell with this controller; the cell with the same air flow and no controller is stable, and so is the loop with a quarter of the gain. The page has the
paper's program only through its figures.

**The moving current takes part in the swing.** With the current profile kept, the same loop at 0.2 A/cm² is damped (<<n:.2f>> 1/ks; the voltage is then the current-weighted mean of the local voltages).""",
    l=m2["air_held"], a=_w2.real, b=abs(_w2.imag), c=A["c10_worst"], j1=(JUMP["table"][:, 1] - JUMP["shift"]).max(), j2=JUMP["table"][:, 4].max(), d=A["c11_ref_02"], e=A["im_ref_02"],
    f=A["c11_fit_02"], g=A["c11_ref_03"], h=A["c11_fit_03"], k=A["c12_load"], turn=" and ".join(_turn), m=_soft.real, n=_froz["c11_ref_02"])

# %%
_real, _wr = A["count_real"], A["count_worst"]
_tight = _wr < 0.2
_seeds = [M.study_count(RUN, replace(O, seed=s), D) for s in (2, 3)]
_ten = {n: 1e3 * M.loop_value(RUN, O, 0.2, _q, n).real for n in (10, 20, 25, 50, 100, 200)}
_air = replace(O, base=replace(B, T_air=943.0))
_cold = 1e3 * M.extrapolate(O, lambda n: M.Linear(RUN.state(M.at_load(_air.base, 0.2), n, 1123.0)).cell_eigenvalue())
_d3 = M.study_count(RUN, replace(O, count_load=0.3), D)
_err = M.study_count(RUN, replace(O, error_derivative=True), D)
say("""**How much rests on the reading of the controller?** <<N:d>> controllers were drawn at random with a fixed seed and scored on the six drawn air ratios. Their gain is 0.008 to 0.06 1/K, their reset time 15 to 300 s, their derivative and filter times 5 to 300 s at 0.5 A/cm², all times proportional to one over the load, and a fifth have no derivative action. <<k:d>> of them stay below an rms of 0.25 on
every run.

We had expected none of them to be damped at 0.2 A/cm². **<<m:d>> of the <<k:d>> are damped**, with real parts <<x1:.2f>> and <<x2:.2f>> 1/ks; the other <<g:d>> grow, up to <<mx:+.2f>>. The paper reports growing oscillations for this load (p. 144), so these two do not describe its program, and they redraw the curves poorly, with an rms of <<w1:.2f>> and <<w2:.2f>> on their worst run.
A second remark, made after the fact: all <<t:d>> controllers below an rms of 0.20 grow (at least <<tm:+.2f>>), and two other seeds give <<s1:d>> of <<k1:d>> and <<s2:d>> of <<k2:d>> damped. At 0.3 A/cm² <<d3:d>> of the <<k:d>> are damped, as the paper's run is.

With the derivative on the error signal, as p. 140 describes it, <<ek:d>> controllers redraw the curves and <<ed:d>> of them are damped at 0.2 A/cm².

With the three times read as 100 s and a gain of <<sg:.4f>> 1/K (near the <<jg:.3f>> that the jump of Fig. 10 asks for; the printed 0.5 has no unit) the controller does not redraw the paper (R5) and is not in this count. With it the loop at 0.2 A/cm² grows too (PID <<p2:+.2f>>, without derivative <<i2:+.2f>> 1/ks); at 0.3 the PID is damped (<<p3:+.2f>>) and the PI controller just grows (<<i3:+.2f>>), and a quarter of the PID gain is not enough at 0.2 (<<sq:+.2f>>).

**Two limits.** The cell alone is not stable for every input: with the air entering at 943 K instead of 1023 K and the outlet at 1123 K its own eigenvalue is <<c:+.2f>> 1/ks. And a coarse grid hides the growing swing: the loop at 0.2 A/cm² gives <<n10:+.2f>>, <<n20:+.2f>>, <<n25:+.2f>>, <<n50:+.2f>>, <<n100:+.2f>> and <<n200:+.2f>> 1/ks on 10, 20, 25, 50, 100 and 200 volumes.
The first-order upwind scheme acts like extra mixing of the gas; the second-order scheme gives <<bx:+.2f>> already on 25 volumes. For the reference controller the verdict holds from 50 upwind volumes up. In the ammonia converter of `D3.11` too, dispersion supplied by the grid moves the limit of stability.""",
    N=O.draws, k=A["c11_kept"], m=A["c11_not_growing"], x1=np.sort(_real)[0], x2=np.sort(_real)[1], g=int(np.sum(_real > 0)), mx=_real.max(),
    w1=_wr[np.argsort(_real)[0]], w2=_wr[np.argsort(_real)[1]], t=int(_tight.sum()), tm=_real[_tight].min(), ek=_err["c11_kept"], ed=_err["c11_not_growing"], s1=_seeds[0]["c11_not_growing"], k1=_seeds[0]["c11_kept"],
    s2=_seeds[1]["c11_not_growing"], k2=_seeds[1]["c11_kept"], d3=_d3["c11_not_growing"], p2=_sec["PID", 0.2].real, i2=_sec["PI", 0.2].real, p3=_sec["PID", 0.3].real,
    bx=1e3 * M.loop_value(RUN, replace(O, base=replace(B, scheme="box")), 0.2, _q, 25).real, i3=_sec["PI", 0.3].real, sq=_sq.real, sg=M.SECONDS_PID.gain, jg=A["c8_jump_gain"], c=_cold.real, **{f"n{n}": v for n, v in _ten.items()})
assert _real[_tight].min() > 0 and int(np.sum(_real <= 0)) == 2
_opp = M.study_thermocouples(RUN, replace(O, signal_sign=-1.0))
_tc = [M.extrapolate(O, lambda n, j=j: (lambda q: q.gain(q.mean_plate((0.25, 0.5, 0.75))))(M.Linear(RUN.state(M.at_load(B, j), n, 1123.0)))) for j in _loads]
assert min(_tc) > 0
say("""**A mean of thermocouples needs the opposite action here.** The authors remark that in practice the stack temperature "could be taken as the average reading of several thermocouples placed at different locations" (p. 140). At this state the mean of the three thermocouples of R3 rises with more air. So it does at every load from 0.1 to 0.7 A/cm²
with the outlet held, by <<t1:.1f>> to <<t2:.1f>> K per unit of air ratio. A controller that answers a hot reading with more air then runs away, at any of the gains tried: <<a:+.2f>>, <<b:+.2f>> and <<c:+.3f>> 1/ks with the full reference gain, a tenth and a hundredth of it.
With the opposite action (a hot reading gives less air) the loop is damped at a tenth of the gain, <<d:+.2f>> 1/ks, and grows at the full gain, <<e:+.2f>>. Integral action needs the right sign of the steady gain; this is textbook control.""",
    a=A["c14_full"], b=A["c14_tenth"], c=A["c14_hundredth"], d=_opp["c14_tenth"], e=_opp["c14_full"], t1=min(_tc), t2=max(_tc))
TIMES["stability"] = time.time() - _s

# %% [markdown]
# ### R7. A map for the operator of this cell: set-point against load

# %%
_s = time.time()
_L, _T = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]), np.array([1063.0, 1075.0, 1087.0, 1099.0, 1111.0, 1123.0])
_rise, _grow = np.zeros((2, len(_T), len(_L)))
for i, T in enumerate(_T):
    for k, j in enumerate(_L):
        _rise[i, k] = RUN.state(M.at_load(B, j), 100, T).report()["grad"]
        _grow[i, k] = 1e3 * M.loop_value(RUN, O, j, M.reference_controller(TH, M.at_load(B, j)), 100, T).real
fig, ax = plt.subplots(figsize=(7.4, 4.3))
_cs = ax.contourf(_L, _T, _rise, levels=[2, 4, 6, 8, 10, 12, 14, 16, 18, 20], cmap="YlOrBr", extend="max")
fig.colorbar(_cs, label="steepest rise of the plate temperature, K/cm")
ax.contour(_L, _T, _rise, levels=[10], colors="k", linewidths=1.6)
ax.contour(_L, _T, _grow, levels=[0], colors=[LET], linewidths=2.2, linestyles="--")
ax.plot([], [], color="k", label="10 K/cm, the authors' limit")
ax.plot([], [], color=LET, ls="--", lw=2.2, label="loop grows above this line")
ax.plot([0.2, 0.3], [1073, 1098], "o", color="k", mfc="w", ms=8, label="set-points the authors chose")
ax.set(xlabel="load, A/cm²", ylabel="set-point of the fuel outlet, K", title="Set-point against load, controller as read from the curves (100 volumes)")
ax.legend(fontsize=8.5, loc="lower right")
fig.tight_layout()
plt.show()
say("""At 0.2 A/cm² the reference loop (controller read from the curves) is damped for set-points up to <<a:.0f>> K, and the steepest rise stays below 10 K/cm up to <<b:.0f>> K (both extrapolated). The set-point of 1073 K that the authors chose for this load lies below both. The map covers the rise and small swings of one controller on one cell. It leaves out the fall behind the inlet (R2) and what a large load step does on its way.""",
    a=A["set_damped"], b=A["set_rise"])
TIMES["map"] = time.time() - _s

# %% [markdown]
# ## Validation
#
# The check values are a second route: the steady rows come from a boundary-value solver and the eigenvalues from roots of the linearised cell at a complex frequency, without pymrm and without a matrix eigenvalue. The rows of thermochemistry,
# the isothermal curves and the loss terms come from the same closed formulas and guard the transcription only. Both routes share the physical choices (NIST data, gas conductivities, quasi-steady gases, equilibrium shift), so no row tests those.

# %%
_s = time.time()
_keys = (("U", "voltage held, V", ".5f"), ("lam", "air ratio held", ".4f"), ("Tmean", "mean plate held, K", ".2f"), ("grad", "steepest rise held, K/cm", ".2f"))
print("held state at 0.2 A/cm2          50 vol.     100         200     extrapolated   check value")
for k, lab, f in _keys:
    v = [RUN.state(M.at_load(B, 0.2), n, 1123.0).report()[k] for n in (50, 100, 200)]
    print(f"  {lab:28s}" + "".join(f"{x:>11{f}}" for x in v) + f"{2 * v[2] - v[1]:>13{f}}{D['check']['S02_' + k]:>14{f}}")
for lab, fun in (("voltage given up, mV", lambda n: -M.compare(RUN, M.at_load(B, 0.2), n)["dU"]), ("colder up to x/L", lambda n: M.compare(RUN, M.at_load(B, 0.2), n)["cross"]),
                 ("outlet, K per unit of air", lambda n: M.Linear(RUN.state(M.at_load(B, 0.2), n, 1123.0)).gain()),
                 ("mean plate, K per unit of air", lambda n: (lambda q: q.gain(q.mean_plate()))(M.Linear(RUN.state(M.at_load(B, 0.2), n, 1123.0)))),
                 ("loop, real part, 1/ks", lambda n: 1e3 * M.loop_value(RUN, O, 0.2, _q, n).real),
                 ("cell, real part, 1/ks", lambda n: 1e3 * M.Linear(RUN.state(M.at_load(B, 0.2), n, 1123.0)).cell_eigenvalue().real)):
    v = [fun(n) for n in (50, 100, 200)]
    ref = {"outlet, K per unit of air": D["check"]["S02_gain_outlet"], "mean plate, K per unit of air": D["check"]["S02_gain_mean"], "loop, real part, 1/ks": 1e3 * D["check"]["S02_loop_ref_re"],
           "cell, real part, 1/ks": 1e3 * D["check"]["S02_pole_re"], "voltage given up, mV": 1e3 * (D["check"]["OL02_U"] - D["check"]["S02_U"])}.get(lab)
    print(f"  {lab:28s}" + "".join(f"{x:11.4f}" for x in v) + f"{2 * v[2] - v[1]:13.4f}" + (f"{ref:14.4f}" if ref else "             -"))
_rate, _freq, _eig = A["growth"]
_g20 = M.study_growth(RUN, replace(O, dt_growth=20.0))
_gap = {b: [M.enthalpy_gap(RUN.state(replace(M.at_load(B, 0.2), balance=b, scheme=s), n, 1123.0)) for s, n in (("upwind", 200), ("box", 100), ("box", 200))] for b in ("closed", "paper")}
say("""**Grid.** The real part of the loop at 0.2 A/cm² converges with an order of <<o:.2f>> on 50, 100 and 200 volumes (self-convergence, accepted from 0.85 to 1.15), and its limit differs from the check value by <<re:.1f>> % (real part) and <<im:.2f>> % (imaginary part).

**Time run against eigenvalue.** A run on 100 volumes that starts on the growing swing with an amplitude of 0.02 K grows at <<r1:.4f>> 1/ks and swings at <<f1:.3f>> 1/ks; the eigenvalue of the same grid is <<e1:.4f>> ± <<e2:.3f>>i. The gaps are <<g1:.1f>> % and <<g2:.2f>> % with steps of 10 s, and <<h1:.1f>> % and <<h2:.2f>> % with 20 s.

**Energy.** With the closed balance the enthalpy of the gases equals the electric power to within <<c1:.0e>> of the power on 200 upwind volumes, and to <<c2:.0e>> with the second-order scheme (<<c3:.0e>> on 100). With the paper's balance <<p:.2f>> % of the power is not accounted for, which is the price of the constant flows and heat capacities.

**Solver.** The five controlled steady states from 0.1 to 0.7 A/cm² needed <<rs:d>> halved continuation steps.""",
    o=A["c15_order"], re=100 * A["c16_re"], im=100 * A["c16_im"], r1=1e3 * _rate, f1=1e3 * _freq, e1=1e3 * _eig.real, e2=1e3 * abs(_eig.imag), g1=100 * A["c13_rate"], g2=100 * A["c13_frequency"],
    h1=100 * _g20["c13_rate"], h2=100 * _g20["c13_frequency"], c1=abs(_gap["closed"][0]), c2=abs(_gap["closed"][2]), c3=abs(_gap["closed"][1]), p=100 * abs(_gap["paper"][2]), rs=A["c17_restarts"])
TIMES["validation"] = time.time() - _s

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and shows which claims fail.

# %%
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_plate_max", "bound", dict(min=1133.5, max=1136.5, basis=CH, note="K; printed 1135 (part I, p. 131)")),
    ("c1_plate_min", "bound", dict(min=979.5, max=982.5, basis=CH, note="K; printed 981")),
    ("c1_fuel_min", "bound", dict(min=967.5, max=970.5, basis=CH, note="K; printed 54 K below 1023 K")),
    ("c2_T_rms", "bound", dict(max=2.0, basis=CH, note="K, 12 printed states")),
    ("c2_T_max", "bound", dict(max=4.0, basis=CH, note="K")),
    ("c2_U_max", "bound", dict(max=6.0, basis=CH, note="mV")),
    ("c3_T_PEN", "bound", dict(max=1.5, basis=CH, note="K rms, DIGITISED Fig. 7 of part I")),
    ("c3_T_fuel", "bound", dict(max=1.5, basis=CH, note="K rms, DIGITISED")),
    ("c3_T_I", "bound", dict(max=1.5, basis=CH, note="K rms, DIGITISED")),
    ("c3_T_air", "bound", dict(max=1.5, basis=CH, note="K rms, DIGITISED")),
    ("c3_j", "bound", dict(max=0.01, basis=CH, note="A/cm2 rms, DIGITISED Fig. 8 of part I")),
    ("c3_fig8", "value", dict(rtol=1e-3, note="K rms, DIGITISED Fig. 8 of part II, 0.3 A/cm2; no threshold")),
    ("c4_gap", "bound", dict(max=0.4, basis=CH, note="points of %, six efficiencies of part I")),
    ("c5_loss", "bound", dict(min=20.0, basis=CH, note="mV given up at 0.2 A/cm2")),
    ("c5_rise_let", "bound", dict(max=6.0, basis=CH, note="K/cm")),
    ("c5_rise_held", "bound", dict(min=10.0, basis=CH, note="K/cm")),
    ("c5_cross", "bound", dict(min=0.80, max=0.90, basis=CH, note="x/L up to which the held cell is colder")),
    ("c5_drop", "value", dict(rtol=1e-3, note="K, outlet cools when let go")),
    ("c5_ratio", "value", dict(rtol=1e-3, note="steepest rise, held over let go")),
    ("c5_dT", "value", dict(rtol=1e-3, note="K, mean cell plate")),
    ("cause_air", "value", dict(rtol=1e-3, note="K, less air with the current profile kept")),
    ("c6_loss", "value", dict(rtol=1e-3, note="mV at 0.3 A/cm2")),
    ("c6_gap", "bound", dict(max=3.0, basis=CH, note="mV from the printed 11 mV")),
    ("c7_outlet", "bound", dict(max=-15.0, basis=CH, note="K per unit of air ratio")),
    ("c7_mean", "bound", dict(min=5.0, basis=CH, note="K per unit of air ratio")),
    ("c7_three", "bound", dict(min=5.0, basis=CH, note="K per unit of air ratio, three thermocouples")),
    ("c8_ratio", "bound", dict(min=2.0, basis=CH, note="DIGITISED: largest over smallest integral gain")),
    ("c8_per_load", "bound", dict(max=1.3, basis=CH, note="DIGITISED: the same per load")),
    ("c9_03", "bound", dict(max=1.5, basis=CH, note="K rms, DIGITISED")),
    ("c9_07", "bound", dict(max=1.5, basis=CH, note="K rms, DIGITISED")),
    ("c9_02", "bound", dict(max=1.5, basis=CH, note="K rms, DIGITISED, set-point 1073 K")),
    ("c10_worst", "bound", dict(max=0.0, basis=CH, note="1/ks, cell alone, largest of 0.1, 0.2, 0.3, 0.5, 0.7 A/cm2")),
    ("c10_air", "value", dict(rtol=1e-3, note="air ratio held at 0.2 A/cm2; allowed 2 to 14")),
    ("c11_ref_02", "bound", dict(min=0.0, basis=CH, note="1/ks, reference controller, 0.2 A/cm2")),
    ("c11_fit_02", "bound", dict(min=0.0, basis=CH, note="1/ks, fitted controller, 0.2 A/cm2")),
    ("c11_ref_03", "bound", dict(max=0.0, basis=CH, note="1/ks, reference controller, 0.3 A/cm2")),
    ("c11_fit_03", "bound", dict(max=0.0, basis=CH, note="1/ks, fitted controller, 0.3 A/cm2")),
    ("c11_not_growing", "exact", dict(margin=A["count_margin"], min_margin=1e-3, note="expected 0, MISSED; margin in 1/ks")),
    ("c11_kept", "exact", dict(margin=A["kept_margin"], min_margin=1e-7, note="of 4000, worst rms below 0.25; seed 1")),
    ("c12_load", "bound", dict(min=0.2, max=0.3, basis=CH, note="A/cm2")),
    ("c13_rate", "bound", dict(max=0.02, basis=CH, note="time run against eigenvalue, relative")),
    ("c13_frequency", "bound", dict(max=0.005, basis=CH, note="relative")),
    ("c14_least", "bound", dict(min=0.0, basis=CH, note="1/ks, three gains, controller on three thermocouples")),
    ("c14_full", "value", dict(rtol=1e-3, note="1/ks")),
    ("c15_order", "bound", dict(min=0.85, max=1.15, basis="theory", note="first-order upwind, self-convergence")),
    ("grid_25", "value", dict(rtol=1e-3, note="1/ks on 25 volumes")),
    ("grid_50", "value", dict(rtol=1e-3, note="1/ks on 50 volumes")),
    ("c16_re", "bound", dict(max=0.008, basis="tolerance", note="against the check value")),
    ("c16_im", "bound", dict(max=0.002, basis="tolerance", note="against the check value")),
    ("c16_gain", "bound", dict(max=0.002, basis="tolerance", note="against the check value")),
    ("c16_U", "bound", dict(max=2e-4, basis="tolerance", note="V, against the check value")),
    ("c17_restarts", "exact", dict(note="halved continuation steps, five controlled states")),
    ("c18_length", "bound", dict(min=0.10, max=0.15, basis=CH, note="conduction number at zero voltage difference")),
    ("c18_conductivity", "bound", dict(min=0.10, max=0.15, basis=CH, note="the same, interconnect conductivity changed; same equations as c18_length, not a second confirmation")),
    ("c19_dU", "value", dict(rtol=2e-3, note="mV, cell of 0.1 m, held minus let go")),
    ("c19_dT", "value", dict(rtol=2e-3, note="K")),
    ("c20_upstream", "bound", dict(min=0.40, max=0.50, basis=CH, note="fraction of the methane")),
    ("c20_half", "bound", dict(min=0.0, basis=CH, note="mV, half of the methane reformed upstream")),
    ("loss_closed", "value", dict(rtol=1e-3, note="mV, closed balance")),
    ("loss_reversible", "value", dict(rtol=1e-3, note="mV, closed balance, reversible reforming")),
    ("gap_closed", "bound", dict(max=1e-3, basis="tolerance", note="enthalpy gap over power, 200 volumes")),
    ("gap_reversible", "bound", dict(max=1e-3, basis="tolerance", note="the same, reversible reforming")),
    ("set_damped", "value", dict(rtol=1e-4, note="K, highest set-point with a damped loop at 0.2 A/cm2")),
    ("set_rise", "value", dict(rtol=1e-4, note="K, set-point with a steepest rise of 10 K/cm")),
    ("pct_02", "value", dict(rtol=1e-3, note="% of the design load of 0.5 A/cm2")),
    ("pct_03", "value", dict(rtol=1e-3, note="% of the design load")),
    ("len_base", "value", dict(rtol=1e-3, note="m, the long cell")),
    ("len_short", "value", dict(rtol=1e-3, note="m, the short cell of R4")),
    ("cause_cur1", "value", dict(rtol=1e-3, note="K, mean plate when only the current moves, at the let-go air")),
    ("steps_colder_min", "value", dict(rtol=1e-2, note="smallest share of the length that gets colder in one of the four steps of R3")),
    ("rise_ratio_min", "bound", dict(min=1.0, basis=CH, note="steepest rise, held over let go, smallest over every variant of R4 at 0.2 A/cm2 (100 volumes)")),
    ("c18_identity", "bound", dict(max=ID_BOUND, basis="tolerance", note="mV, half the length against four times the conduction")),
    ("c19_cross", "value", dict(rtol=2e-3, note="x/L up to which the held cell of 0.1 m is colder")),
    ("c19_rise_held", "value", dict(rtol=2e-3, note="K/cm, cell of 0.1 m held")),
    ("zero_L", "value", dict(rtol=1e-2, note="m, length at which the voltage difference is zero")),
    ("zero_dT", "value", dict(rtol=5e-2, note="K, mean plate difference at that length")),
    ("c8_jump_gain", "value", dict(rtol=1e-3, note="1/K, gain that the jump of the air ratio at the start of the two runs with a lowered set-point asks for")),
    ("jump_worst", "bound", dict(max=0.25, basis=CH, note="rms of the air ratio on the six drawn runs, controller with that gain; the limit of the 4000 controllers")),
    ("c11_jump_02", "bound", dict(min=0.0, basis=CH, note="1/ks, controller with the gain of the jump, 0.2 A/cm2")),
    ("c11_jump_03", "bound", dict(max=0.0, basis=CH, note="1/ks, the same, 0.3 A/cm2")),
    ("lim_75", "value", dict(rtol=1e-3, note="A/cm2, anode limiting current at 75 % utilisation (printed 2.98)")),
    ("inlet_drop", "value", dict(rtol=1e-3, note="K, fall of the plate behind the inlet, 100 volumes (printed 18)")),
    ("share_reform", "value", dict(rtol=1e-3, note="% of the heat produced, taken by the reforming (printed 45)")),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(A[name]), **opt)
    else:
        getattr(claims, kind)(name, float(A[name]), **opt)
for text, name in (("0.4", "len_base"), ("40", "pct_02"), ("60", "pct_03"), ("0.1", "len_short"), ("0.84", "c5_cross"), ("27", "c5_loss"), ("3", "c5_ratio")):
    claims.says(text, name)     # the numbers typed in the opening

# %%
ROWS = [  # (label, options, studies rerun)
    ("partial pressures from mole fractions", dict(base=replace(B, pressure="yP")), ("rebuilt", "set_point")),
    ("entropy of the cell reaction 4 J/(mol K) higher", dict(base=replace(B, dS_extra=4.0)), ("rebuilt",)),
    ("feed with half of the methane reformed", dict(base=replace(B, upstream=0.5)), ("message", "cause", "sign", "balances")),
    ("the 100 s law instead of the drawn air ratio", dict(law_only=True), ("curves",)),
    ("time runs with times of 100 s, gain 0.0275", dict(seconds=True), ("redraw",)),
    ("plates twice as heavy", dict(base=replace(B, rc_P=2 * B.rc_P, rc_I=2 * B.rc_I)), ("redraw",)),
    ("air enters at 943 K", dict(base=replace(B, T_air=943.0)), ("cell", "message")),
    ("loop with the current profile kept", dict(frozen=True), ("loop", "jump")),
    ("controller gain doubled", dict(gain_factor=2.0), ("loop", "set_point", "jump")),
    ("redrawing controllers tested at 0.3 A/cm2", dict(count_load=0.3), ("count",)),
    ("another seed (2) for the controllers", dict(seed=2), ("count",)),
    ("25 volumes, not extrapolated", dict(grids=(25,)), ("critical",)),
    ("25 and 50 volumes instead of 100 and 200", dict(grids=(25, 50)), ("check",)),
    ("growth run with steps of 20 s", dict(dt_growth=20.0), ("growth",)),
    ("sign of the thermocouple controller reversed", dict(signal_sign=-1.0), ("thermocouples",)),
    ("second-order gas scheme in the order study", dict(order_scheme="box"), ("order",)),
    ("oxygen pressure left out of the linearisation", dict(oxygen=False), ("check",)),
    ("newton stopped after 5 iterations", dict(maxfev=5), ("restarts",)),
    ("half the conduction in the cell, not in the number", dict(base=replace(B, conduct=0.5), number_conduct=2.0, grids=(100,)), ("ends",)),
    ("no conduction along the plates", dict(base=replace(B, conduct=0.0)), ("short",)),
    ("fuel utilisation 0.60", dict(base=replace(B, use=0.6), grids=(100,)), ("upstream",)),
    ("(sensitivity) design load 0.6 A/cm2", dict(design=0.6), ("message",)),
    ("(sensitivity) long cell of 0.3 m", dict(base=replace(B, L=0.3)), ("identity",)),
    ("(sensitivity) short cell of 0.12 m", dict(short_length=0.12), ("short",)),
    ("conduction along the plates 400 times, first six variants", dict(base=replace(B, conduct=400.0), rises_first=6), ("rises",)),
    ("equivalent cell with 3 times the conduction, not 4", dict(identity_factor=3.0), ("identity",)),
    ("anode diffusivity 10 % lower", dict(base=replace(B, D_anode=0.9 * B.D_anode)), ("rebuilt",)),
    ("enthalpy gap taken from the paper's balance", dict(keep_balance=True), ("balances",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, opt, only in ROWS:
    Db = {}
    for name in only:
        Db.update(M.STUDIES[name](RUN, replace(O, **opt), D))
    for name, kind, _ in SPEC:
        if name in Db:
            x = int(Db[name]) if kind == "exact" else float(Db[name])
            BREAK.append((row, name, x, claims.breaks(row, name, x)))
TIMES["break table"] = time.time() - _s
print(f"{'injected defect or competing reading':<52} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<52} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.0f}" if abs(x_) >= 100 else f"{m_}: {x_:.3g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")

# %% [markdown]
# **What the page does not claim.** That a cell or a stack behaves so: nothing here was measured. That the authors are wrong: their remedy works in the rebuilt cell too. That holding the outlet is bad at high load. That every cell with internal reforming behaves so: counter-flow (part I, pp. 133 and 134,
# at 0.5 A/cm²) and cross-flow were not computed here, and a cell of 0.1 m gains voltage at this load. That no controller can hold 1123 K at 0.2 A/cm². That the authors' program contains the controller read here. Anything about plant efficiency, gas storage or load ramps.

# %% [markdown]
# ## What pymrm adds
#
# One Jacobian, from the operators and `NumJac`, serves the steady state, the time steps and the linearised cell; with the two memories of the controller it gives the stability of the loop without a time run. `newton` solves for the voltage and the air ratio together with the fields.
# Nothing in the numerics is new: finite volumes, BDF2 and matrix eigenvalues are textbook. The page adds to the papers the split of the cooling into two steps, the length and the upstream reforming at which the voltage loss at 0.2 A/cm² ends, and the eigenvalues of the cell and of the loop.

# %% [markdown]
# ## Reuse
#
# For another cell use `Config` with **SI units**: load in A/m² (0.2 A/cm² is 2000), lengths in m, temperatures in K, fractions from 0 to 1. The functions raise an error when the load, the air ratio, the fuel utilisation, the upstream reforming, the length, an inlet temperature, or the conductivity or thickness of the interconnect is outside the range that was tried;
# when any other number in `Config` whose default is not zero is more than a factor of 5 from its default (the pressure is in bar, lengths and thicknesses in m); and when a set-point or a resulting air ratio is out of range. They do not check that a combination of inputs is physical, nor a result.
# They take the **closed** heat balance (`OWN`), not the paper's. They describe **co-flow only** (fuel and air enter at the same end): do not use them for a counter-flow or cross-flow cell.
# They describe a cell in the middle of a large stack, without heat loss, and were not compared with a measurement.
#
# - `reuse_steady(run, cfg, outlet)`: voltage (V), air ratio, temperatures (K) and steepest rise (K/cm), for the air ratio in `cfg` or for a fuel outlet held at `outlet` (K). It leaves the fall behind the inlet out.
# - `reuse_conduction_number(run, cfg)`: the number of R4 (dimensionless) and its let-go air ratio. Use it to compare lengths and interconnects under one feed and load; its critical value is not a constant (R4).
# - `reuse_loop(run, controller, cfg, outlet)`: leading eigenvalue (1/s) of the cell with your controller, gain in 1/K and times in s. A positive real part means that a small swing grows. It says nothing about large swings.
#
# %%
_adv = {}
for _j in (2000.0, 1000.0):                                    # 0.2 and 0.1 A/cm2, in A/m2
    _c0 = replace(M.OWN, j_mean=_j, L=0.1)
    _lam0 = M.reuse_conduction_number(RUN, _c0)[1]
    _l0, _h0 = M.reuse_steady(RUN, replace(_c0, air=_lam0)), M.reuse_steady(RUN, _c0, 1123.0)
    _adv[_j] = dict(dU=1e3 * (_h0["U"] - _l0["U"]), dT=_h0["Tmean"] - _l0["Tmean"], r0=_l0["grad"], r1=_h0["grad"])
say("""**Before you hold the outlet of a methane-fed, co-flow cell at low load,** compare the held state with the let-go one in `reuse_steady`. For the let-go state put in `cfg.air` the air ratio at which your cell runs at its design load. If you do not know it, `reuse_steady` at the design load,
with the outlet held at its design temperature, returns it (`lam`). The air ratio from `reuse_conduction_number` is that number only for a design load of 0.5 A/cm² and a fuel outlet 100 K above the inlet. Look at the voltage and at the steepest rise.
The mean temperature alone can mislead: at 0.1 A/cm² a cell of 0.1 m is <<dT1:.0f>> K warmer when held and gives <<u1:.0f>> mV less. A higher voltage alone can mislead too: at 0.2 A/cm² that cell gives <<u2:.0f>> mV more, and its steepest rise goes from <<a:.0f>> to <<b:.0f>> K/cm, where the authors allow 10.
**Before you use a mean of thermocouples as the signal,** check the sign of its settled change, not of its first minutes: more air has to lower it.""",
    dT1=_adv[1000.0]["dT"], u1=-_adv[1000.0]["dU"], u2=_adv[2000.0]["dU"], a=_adv[2000.0]["r0"], b=_adv[2000.0]["r1"])

# %% [markdown]
# An example with several inputs changed at once, against the second-order scheme on the same laws:

# %%
_own = replace(M.OWN, j_mean=2500.0, L=0.2, upstream=0.25)      # A/m2, m, fraction
_a = M.reuse_steady(RUN, _own, 1110.0)                          # fuel outlet held at 1110 K
_b2 = RUN.value(replace(_own, scheme="box"), 1110.0)
_num, _lam = M.reuse_conduction_number(RUN, _own)
_ct = M.Controller(gain=0.01, reset=80.0, derivative=30.0, filter=50.0)     # 1/K, s, s, s
_w = M.reuse_loop(RUN, _ct, _own, 1110.0)
_wb = M.richardson(*[M.Linear(RUN.state(replace(_own, scheme="box"), n, 1110.0)).loop_eigenvalue(_ct) for n in (100, 200)], 2)
print(f"0.25 A/cm2, 0.2 m, 25 % reformed upstream, outlet 1110 K: {_a['U']:.4f} V, air ratio {_a['lam']:.3f}, mean plate {_a['Tmean']:.1f} K, rise {_a['grad']:.2f} K/cm")
print(f"  second-order scheme:                                    {_b2['U']:.4f} V, air ratio {_b2['lam']:.3f}, mean plate {_b2['Tmean']:.1f} K, rise {_b2['grad']:.2f} K/cm")
print(f"  conduction number {_num:.4f} at a let-go air ratio of {_lam:.2f}; loop {1e3 * _w.real:+.2f} 1/ks (second-order scheme {1e3 * _wb.real:+.2f})")
for _bad, _T_set in ((dict(j_mean=0.25), None), (dict(L=20.0), None), (dict(P=101325.0), None), (dict(air=0.9), None), (dict(upstream=25.0), None), ({}, 1000.0)):
    try:
        M.reuse_steady(RUN, replace(_own, **_bad), _T_set)
        raise AssertionError("no error raised")
    except ValueError as err:
        print("  refused:", err)
TIMES["total"] = time.time() - T_START
print(f"run time (here {TIMES['total']:.0f} s: " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items() if v > 1 and k != 'total') + ")")

# %% [markdown]
# **Related pages:** `J3.8` (Achenbach: a planar cell in co-, counter- and cross-flow, steady), `J3.26` (the electrolysis cell of Udagawa, Aguiar and Brandon, nearly the same equations, steady), `J3.27` (the chemistry inside the anode), `D3.11` (an ammonia converter that oscillates; the numerics of its stability), `D3.8` (the NIST data).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

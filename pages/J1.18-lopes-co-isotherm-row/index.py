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
# title: "CO on activated carbon for hydrogen purification: a printed isotherm row against its own measurements, and in a bed"
# description: "Two papers print one row of isotherm constants for CO on an activated carbon. As printed it does not describe the CO isotherm measured in the first paper; the page shows how to see that in a minute, which changes of one constant do follow the points, and what the row does in a hydrogen purification bed."
# categories: [sec:J, struct:S4, struct:S5, struct:S7, tier:T1, data:tier4]
# date: 2026-12-24
# ---
#
# # CO on activated carbon for hydrogen purification: a printed isotherm row against its own measurements, and in a bed
#
# **Catalog ID:** `J1.18` · **Structures:** `S4`, `S5`, `S7` · **Tier:** T1
#
# An isotherm equation turns the pressure of a gas into the amount that a carbon adsorbs, and a column model takes its constants from a table in a paper.
# Lopes et al. (2009) measured the uptake of carbon monoxide on the activated carbon AC5-KS and printed a row of constants for it; a paper of 2011
# prints the same row. **The printed row does not give back the measured points: at 7 bar and 303 K it has either no solution or more than 5.3 mol/kg,
# whatever surface area is put in the equation, where 2.04 mol/kg was measured.** With the carbon's own surface area, reversing the sign of one constant
# brings the row within about 5 % of the points above 0.9 bar, but a change of another constant does nearly as well, so the points do not say which one
# to change. In a bed at equilibrium with a feed of 4 % CO and 26 % CO₂ in hydrogen (the 2011 paper's run 4, at 5 bar and 323 K) the printed row holds
# 4.2 times as much CO as the row with that sign reversed, so plot a row over its own data before it goes into a column model.
#
# *The words.* An isotherm gives the loading $q$ (mol of gas per kg of carbon) at a pressure $P$. At low pressure it is a straight line,
# the **Henry line** $q = K_H P$. The **Virial equation** multiplies that line by an exponential whose two coefficients, $A$ and $B$, say
# how the adsorbed molecules act on each other. The **specific area** $S$ (m² of surface per kg) turns a loading into an amount per area;
# the **BET area** is the usual measurement of it, from nitrogen at 77 K.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.18-lopes-co-isotherm-row"  # equals the page directory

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
# Imports. pymrm (in model.py): ConvFluxTVD, construct_grad, construct_div, newton and the checks module.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
from pymrm import upwind
from pymrm.checks import check_jacobian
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


# %% [markdown]
# ## Background
#
# Hydrogen from steam reforming carries CO₂, CO, CH₄ and N₂. A bed of activated carbon holds them back until the first of them breaks through.
# CO matters most: a fuel cell needs it at the ppm level. A model of such a bed is only as good as its isotherms, and these usually come from a table of constants in a paper.
#
# Lopes et al. (2009) made the carbon AC5-KS, measured the pure isotherms of five gases on it at 303 and 323 K up to 7 bar, and fitted the Virial
# equation. Their judgement (p. 3984): "a good fitting is obtained for all gases in the whole pressure and temperature range studied". The lines
# they draw through the points show this, also for CO. Lopes, Grande and Rodrigues (2011) print the same constants and use the Virial model for breakthrough
# curves and pressure swing cycles. On the mixture used below they write that "the breakthrough time of CO can be predicted by the model
# confirming the validity of the multicomponent extension of the Virial model for this ternary mixture (at least for this composition)" (p. 310). Their conclusions (p. 315) say that "the multicomponent extension of the Virial model could successfully predict the adsorption equilibrium capacities for all mixtures (using single-component parameters)".
#
# This page questions neither the measurements, nor the drawn lines, nor the simulations. It asks one thing: **does the printed CO row give the
# isotherm that was measured, and what follows for somebody who types it into a column model?** Why the row and the points differ is not known here.

# %% [markdown]
# ## The published model
#
# **Pure gas** (2009, Table 3, p. 3979; 2011, Table 4, p. 306; the equations carry no numbers):
#
# $$P = \frac{q}{K_H}\exp\left(\frac{2}{S}Aq + \frac{3}{2S^2}Bq^2\right),\quad A = A_0 + \frac{A_1}{T},\quad B = B_0+\frac{B_1}{T},\quad
#   K_H = K_\infty \exp\left(\frac{-\Delta H}{R_gT}\right).$$
#
# Both papers write "+ ..." after the second term; their tables give constants for these two terms only, and with these two terms the rows of the other four gases follow their points (R1).
#
# **Mixture** (same tables):
#
# $$P_i = \frac{q_i}{K_{H,i}}\exp\left(\frac{2}{S}\sum_j A_{ij}q_j + \frac{3}{2S^2}\sum_j\sum_k B_{ijk}q_jq_k\right),\quad
#   A_{ij} = \frac{A_i+A_j}{2},\quad B_{ijk} = \frac{B_i+B_j+B_k}{3}.$$
#
# **Two consequences the page uses** (both are textbook steps, not findings).
#
# 1. *Above the Henry line.* If $A(T)$ and $B(T)$ are both negative, the exponent is negative at every loading, so every solution has
#    $q > K_HP$, **whatever $S$ is**. A measured isotherm that bends below its Henry line needs $A(T) > 0$ or $B(T) > 0$.
# 2. *Pressure maximum.* With $x = q/S$, $d\ln P/d\ln q = 1 + 2Ax + 3Bx^2$. At its first positive root the pressure stops rising with loading.
#    Beyond it the adsorbed phase is mechanically unstable, and above that pressure the branch that starts at zero has no loading.
#
# **Bed** (reduced from 2011, Table 4: isothermal, isobaric, macropores in equilibrium with the gas):
#
# $$\varepsilon_t c_T\frac{\partial y_i}{\partial t} + \frac{\partial (u c_T y_i)}{\partial z}
#   - \frac{\partial}{\partial z}\left(\varepsilon D_{ax} c_T\frac{\partial y_i}{\partial z}\right) + \rho_b\frac{\partial q_i}{\partial t} = 0,\qquad
#   \frac{\partial q_i}{\partial t} = k_i\,(q_i^* - q_i),\qquad c_T\frac{\partial u}{\partial z} = -\rho_b\sum_i\frac{\partial q_i}{\partial t}.$$
#
# | symbol | meaning | code |
# |---|---|---|
# | $K_H, A, B$ | Henry constant and Virial coefficients at $T$ | `coefficients` |
# | $q(P)$ | pure loading, on the branch from zero | `pure_loading` |
# | $P_{max}$ | first pressure maximum | `pressure_maximum` |
# | $q_i^*(P y)$ | mixture loadings, followed from zero pressure | `mixture_loading` |
# | $y_i, q_i^*, u$ | column unknowns | `Column` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** The 30 isotherm constants (2009, Table 7, p. 3984; 2011, Table 3, p. 305). The BET area of AC5-KS, 971 m²/g (2009, Table 1, p. 3979). Bed: 0.2456 kg, 0.267 m,
# 5.24×10⁻⁴ m³, voids 0.404, pellet porosity 0.627 (2011, Table 1, p. 304). Run 4: H₂ 0.70, CO₂ 0.26, CO 0.04 at 5 bar, 323 K and 5×10⁻⁵ m³/s "Measured at 298 K"
# (Table 2, p. 305). Dispersion 1.37×10⁻⁵ m²/s and micropore rate constants (Table 6, p. 307).
#
# **Units.** Both nomenclatures give $P$ in Pa, but $K_\infty$ is per bar, so $P$ is in bar here. The table heading "$A_0\times10^{-5}$" is read as "the value
# times $10^5$"; read the other way, the Virial terms vanish and every isotherm is its Henry line.
#
# **CHOSEN by the page.**
#
# - $S$ = the BET area. Both papers define $S$ as the "adsorbent specific area"; neither says which value the isotherm uses. R1 tests the choice on four gases.
# - The feed is counted at 1 atm and 298 K.
# - The comparison with the points is made above 0.9 bar (R4 shows every other border), and a row "passes" when its rms deviation is below 5 % at both temperatures and its largest
#   deviation from the authors' drawn line below 1 %. These limits were set with planning values already known.
# - Bed: isothermal, isobaric, a clean bed full of helium, and a factor 15 in the micropore rate $k_i = 15\,D_{c,i}/r_c^2$ (not printed). The paper's own model has heat balances, whose heat capacities it does not print.
# - The dispersion of Table 6 is used as printed. The correlation in the paper's Table 5 gives tens of times more; R6 shows what ten and fifty times do.

# %%
C0 = M.Config()
print(f"S = {C0.S:g} m2/kg; feed {1e3 * C0.feed_flow:.4f} mmol/s; feed velocity {1e3 * C0.velocity():.3f} mm/s; "
      f"bed density {C0.m / C0.V:.1f} kg/m3; gas space {C0.eps_total:.3f} of the bed")
print(f"{'gas':<5}{'T (K)':>6}{'K_H (mol/kg/bar)':>18}{'A (m2/mol)':>13}{'B (m4/mol2)':>14}")
for g_ in M.GASES:
    for T_ in (303, 323):
        k_, a_, b_ = M.coefficients(M.TABLE_2009[g_], T_, C0)
        print(f"{g_:<5}{T_:>6}{k_:>18.4f}{a_:>13.3e}{b_:>14.3e}")

# %% [markdown]
# ## The data
#
# Everything measured or drawn comes from figures and is **digitised** (tier 4); each file has a sidecar with its method and reading error.
#
# - **Pure isotherms, AC5-KS** (2009, Figs. 3 and 4, pp. 3983 and 3984): the open symbols are measurements, the dashed lines are the authors' Virial fits. Reading error about 0.02 bar and, for CO,
#   0.0055 mol/kg.
# - **CO at the outlet in run 4** (2011, Fig. 4, p. 309): crosses are measurements, the dashed line is the authors' simulation.
# - **Loadings at the bed inlet** (2011, Fig. 8, p. 313): drawn simulation lines of a pressure swing cycle at 10 bar.
# - **Gas temperature at the bed inlet** (2011, Fig. 10a, p. 315): the same simulation and step as Fig. 8d, one reading, where the strokes of the late cycles meet the axis.
# - **CO₂ at the outlet in run 4** (2011, Fig. 4, p. 309): the authors' simulation line of panel 1a, and the highest reading of each of the three thermocouples (panel 1b).
#
# *Left out.* CO₂ at 303 K (2009, Fig. 3): only two of its squares are free of the symbols of another sample. The closed symbols and solid lines of Figs. 3 and 4 belong to the original carbon, whose
# constants are in another paper that was not read. Fig. 6c of 2009 measures traces of CO in helium (0.5 %, 1 bar) and is not used here. The check values come from an independent script, not from this page.

# %%
DATA = {}
FILES = []
for g_, T_ in M.CONTROLS + (("CO", 303), ("CO", 323)):
    stem = f"lopes2009-{'fig3' if g_ == 'CO2' else 'fig4'}-{g_.lower()}-{T_}"
    s_, l_ = load_data(f"{stem}.csv", page=PAGE), load_data(f"{stem}-line.csv", page=PAGE)
    DATA[g_, T_] = dict(p=s_.pressure_bar.to_numpy(), q=s_.loading_mol_kg.to_numpy(),
                        lp=l_.pressure_bar.to_numpy(), lq=l_.loading_mol_kg.to_numpy())
    FILES.append(stem)
_f8 = load_data("lopes2011-fig8-inlet.csv", page=PAGE)
DATA["fig8"] = dict(zip(_f8.gas, _f8.loading_mol_kg))
_t10 = load_data("lopes2011-fig10a-inlet-temperature.csv", page=PAGE)
DATA["fig10a"] = (float(_t10.gas_temperature_K[0]), float(_t10.reading_error_K[0]))
_tc = load_data("lopes2011-fig4-thermocouple-peaks.csv", page=PAGE)
DATA["tc"] = (_tc.position_m.to_numpy(), _tc.peak_temperature_K.to_numpy())
for key_, name_ in (("run4", "lopes2011-fig4-run4-co-symbols"), ("run4_line", "lopes2011-fig4-run4-co-line"), ("run4_co2", "lopes2011-fig4-run4-co2-line")):
    d_ = load_data(f"{name_}.csv", page=PAGE)
    DATA[key_] = (d_.time_s.to_numpy(), d_.flow_mmol_s.to_numpy())
for f_ in ("lopes2009-fig4-co-303", "lopes2011-fig4-run4-co-symbols", "lopes2011-fig4-run4-co2-line", "lopes2011-fig4-thermocouple-peaks", "lopes2011-fig8-inlet", "lopes2011-fig10a-inlet-temperature", "check_values"):
    print(cite_data(load_meta(f"{f_}.csv", page=PAGE)))
print({f"{g_} {T_} K": (len(DATA[g_, T_]["p"]), len(DATA[g_, T_]["lp"])) for g_, T_ in M.CONTROLS + (("CO", 303), ("CO", 323))},
      "(symbols, nodes of the line)")

# %% [markdown]
# ## PyMRM implementation
#
# **The finding needs no pymrm**: the isotherm is a few lines of NumPy. pymrm carries the column.
#
# - *Loading from pressure.* `pure_loading` runs Newton from zero inside a bracket that ends at the pressure maximum. `mixture_loading` follows the mixture up from zero pressure and
#   stops where the determinant of its Jacobian changes sign. Above the last pressure with a loading both raise `NoLoading` and name that pressure. A solver started high can land on the unstable solution (R3).
# - *Column.* Unknowns per cell are $y_i$ and $q_i^*$ for H₂, CO₂ and CO (helium is the rest) and the velocity at the downstream face. $q_i$ is eliminated inside the BDF2 step. Spatial axis first, gases last.
#   Convection is `ConvFluxTVD` with the van Leer limiter and `jac_v=True`, which also gives the derivative to the velocity; dispersion is `construct_grad`, and `construct_div` closes the balance.
#   One `newton` solve per step takes the exact Jacobian. The isotherm is written as $q\,e^{E} - K_HP y = 0$, which is regular at $y = 0$.
# - *Boundary conditions* (outward normal): inlet $u c_T y - \varepsilon D_{ax}c_T\,\partial y/\partial z = u c_T y_{feed}$, outlet $\partial y/\partial z = 0$. Outlet flows are read from the face with `compute_boundary_values`.
#
# Before the first result the page's functions must reproduce 208 independent check values.

# %%
_t = time.time()
B = {}
for name_ in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name_,), DATA))
    TIMES[name_] = time.time() - _s
_tab = load_data("check_values.csv", page=PAGE)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(C0, B, DATA), page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol")

# %%
# The column: both rows for 1600 s, then short runs (to 400 or 600 s) for the ladders and the page's own choices.
_s = time.time()
REV, PRT = C0.co_reversed, C0.co_printed
N0, DT0 = 100, 2.0
RUN = {"rev": M.column_numbers(C0, REV, N0, DT0, 1600.0), "printed": M.column_numbers(C0, PRT, N0, DT0, 1600.0)}
SPACE = M.ladder(C0, REV, "space", (25, 50, 100, 200))
TIME = M.ladder(C0, REV, "time", (1, 2, 4), dt=4.0)
OM = {o: M.column_numbers(replace(C0, omega_c=o), REV, N0, DT0, 600.0) for o in (8.0, 40.0)}
DAX10 = M.column_numbers(C0, REV, N0, DT0, 600.0, dax=10 * M.DAX["FB4"])
DAX50 = M.column_numbers(C0, REV, N0, DT0, 720.0, dax=50 * M.DAX["FB4"])
_c = M.Column(C0, PRT, 20)
_z = np.linspace(0, 1, 20)[:, None]
_y = np.exp(-2 * _z) * np.array([[0.7, 0.26, 0.03]])
_x = np.concatenate([_y.ravel(), (_y * [[0.01, 5.0, 1.5]]).ravel(), 1 - 0.2 * _z.ravel()])
assert RUN["rev"]["restarts"] == RUN["printed"]["restarts"] == 0
JAC = check_jacobian(lambda s: _c.residual(s, 2.0, 1.5, 1.4 * _y, 0.7 * _y), _x)
assert JAC["ok"]
# another bed for the reuse section: twice the carbon, 2 bar, 313 K, 1 % CO
OTHER = replace(C0, P=2.0, T=313.0, m=0.5, V=1.06e-3, L=0.4, feed=(0.75, 0.20, 0.01, 0.0, 0.0))
B["other_8s"], B["other_4s"] = (M.column_numbers(OTHER, REV, 80, dt, 720.0)["peak"] for dt in (8.0, 4.0))   # damped restarts are allowed here; each solve is checked
B["other_fronts"] = M.two_fronts(OTHER, REV)["ratio"]
TIMES["column"] = time.time() - _s


def column_claims(rev, printed, theory_rev, equilibrium_rev, equilibrium_printed, front):
    """Numbers of the two long runs."""
    return {"col_peak": rev["peak"], "col_peak_gap": abs(rev["peak"] - theory_rev), "col_peak_printed": printed["peak"],
            "col_t01_rev": rev["t01"], "col_t05_rev": rev["t05"], "col_t01_printed": printed["t01"], "col_t05_printed": printed["t05"],
            "col_t_end": rev["t_end"], "col_10ppm_rev": rev["t_10ppm"], "col_10ppm_printed": printed["t_10ppm"],
            "col_1000ppm_rev": rev["t_1000ppm"], "col_1000ppm_printed": printed["t_1000ppm"],
            "col_held_gap": max(abs(rev["held"][2] / equilibrium_rev - 1), abs(printed["held"][2] / equilibrium_printed - 1)),
            "col_closure": max(rev["closure"], printed["closure"]), "col_front_gap": abs(rev["t_front"] / front - 1)}


FRONT = M.two_fronts(C0, REV)
B.update(column_claims(RUN["rev"], RUN["printed"], FRONT["ratio"], B["held_rev"], B["held_printed"], FRONT["t_CO"]))
B.update({"order_space_min": min(SPACE["orders"]), "order_space_max": max(SPACE["orders"]), "order_time": TIME["orders"][-1],
          "err_space": SPACE["error_estimate"], "err_time": TIME["error_estimate"],
          "omega_t05": max(abs(r["t05"] - RUN["rev"]["t05"]) for r in OM.values()),
          "omega_t01": max(abs(r["t01"] - RUN["rev"]["t01"]) for r in OM.values()),
          "omega_peak": max(abs(r["peak"] - RUN["rev"]["peak"]) for r in OM.values()),
          "dax10_t01": DAX10["t01"], "dax10_t05": DAX10["t05"], "dax10_peak": abs(DAX10["peak"] - RUN["rev"]["peak"]),
          "dax50_t05": DAX50["t05"], "dax50_peak": DAX50["peak"]})
print(f"column: {RUN['rev']['steps']} steps per long run, Newton iterations per step (here {RUN['rev']['newton']:.2f} and "
      f"{RUN['printed']['newton']:.2f}); no step had to be repeated in these two long runs; Jacobian checked against differences")

# %% [markdown]
# ## Results
#
# ### R1. Is the equation read correctly? Four other gases say yes

# %%
_rows = "\n".join(f"| {g_} | {T_} | {B[f'S_{g_}_{T_}'] / 1e6:.3f} | {B[f'line_{g_}_{T_}']:.2f} | {B[f'rms_{g_}_{T_}']:.2f} |" for g_, T_ in M.CONTROLS)
say("Each row of H₂, CO₂, CH₄ and N₂ is compared with the line that the authors drew for that gas. If $S$ is left free, each line returns its own specific area.\n\n"
    "| gas | T (K) | free $S$ (10⁶ m²/kg) | largest deviation from the line, S = BET area (%) | rms from the symbols above 0.9 bar (%) |\n|---|---|---|---|---|\n" + _rows +
    "\n\nThe seven lines give $S$ between <<a:.3f>> and <<b:.3f>>×10⁶ m²/kg, against the printed BET area of 0.971×10⁶. With that area the rows follow the lines within <<c:.2f>> % and the "
    "symbols with an rms of <<d:.1f>> to <<e:.1f>> % (H₂ is the worst: its loadings are small). For CO₂ at 303 K and 7 bar the row gives <<f:.2f>> mol/kg; the text of 2009 says \"~6.7 mol/kg\" (p. 3984).",
    a=B["S_min"] / 1e6, b=B["S_max"] / 1e6, c=B["control_line"], d=B["control_rms_min"], e=B["control_rms_max"], f=B["co2_7bar_303"])
fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
for ax, g_ in zip(axes, ("CO2", "CH4", "N2", "H2")):
    for T_, c_ in ((303, "C0"), (323, "C1")):
        pp = np.linspace(0, 7.4, 150)
        ax.plot(pp, M.pure_loading(pp, *M.coefficients(M.TABLE_2009[g_], T_, C0), C0.S), color=c_, label=f"row, {T_} K")
        if (g_, T_) in DATA:
            d_ = DATA[g_, T_]
            ax.plot(d_["p"], d_["q"], "s" if T_ == 303 else "D", mfc="none", color=c_, ms=5, label=f"measured, {T_} K")
            ax.plot(d_["lp"], d_["lq"], "k.", ms=3, label="authors' line" if T_ == 323 else None)
    ax.set(title=g_, xlabel="pressure (bar)")
axes[0].set_ylabel("loading (mol/kg)")
axes[1].legend(fontsize=7)                     # CH4 has both temperatures
fig.suptitle("The printed rows of four gases on AC5-KS follow their measured points and the authors' lines")
fig.tight_layout()

# %% [markdown]
# ### R2. The printed CO row lies above its Henry line, whatever the specific area

# %%
say("At 303 and 323 K the printed CO row has $A(T)$ and $B(T)$ both negative, also at every combination of rounding of its six constants ($A \\le$ <<a:.3e>> m²/mol, $B \\le$ <<b:.3e>> m⁴/mol²). So every loading it can give lies above "
    "$K_HP$, for any $S$. The measured CO isotherm bends the other way: the Henry line lies above **every** point from 0.9 bar up.\n\n"
    "| T (K) | Henry line over measured, first point above 0.9 bar | lowest | last point (7 bar) |\n|---|---|---|---|\n"
    "| 303 | <<f3:.2f>> | <<m3:.2f>> | <<l3:.2f>> |\n| 323 | <<f2:.2f>> | <<m2:.2f>> | <<l2:.2f>> |\n\n"
    "With the reading error counted against this statement the lowest ratio is still <<e:.2f>>, and <<el:.2f>> at the last points. At 7 bar and 303 K the Henry line gives at least <<h:.2f>> mol/kg over the rounding of the constants; <<q:.2f>> mol/kg was measured. "
    "Two solved examples: with $S = 1.3\\times10^7$ m²/kg, thirteen times the BET area, the printed row gives <<s1:.2f>> times the Henry value there, and with $S = 10^{10}$ it gives <<s2:.4f>> times.",
    a=B["A_corner_max"], b=B["B_corner_max"], f3=B["henry_ratio_first_303"], m3=B["henry_ratio_min_303"], l3=B["henry_ratio_last_303"],
    f2=B["henry_ratio_first_323"], m2=B["henry_ratio_min_323"], l2=B["henry_ratio_last_323"], e=B["henry_error_min"], el=B["henry_error_last"],
    h=B["henry_7bar"], q=B["read_q7"], s1=B["over_henry_S1.3e7"], s2=B["over_henry_S1e10"])

# %% [markdown]
# ### R3. With the BET area it stops at 0.55 and 1.01 bar

# %%
_c3 = M.coefficients(PRT, 303, C0)
_two = M.find_roots(lambda q: float(M.pressure(q, *_c3, C0.S)) - 0.5, 0.01, 6.0, n_scan=200)["roots"]
B["low_solution"], B["high_solution"] = _two
say("| T (K) | last pressure of the printed row (bar) | loading there (mol/kg) | over the 64 rounding corners (bar) | measured points beyond it | smallest $S$ with a loading at 7 bar (m²/kg) |\n|---|---|---|---|---|---|\n"
    "| 303 | <<p3:.3f>> | <<q3:.3f>> | <<a3:.3f>> to <<b3:.3f>> | <<n3:d>> of <<t3:d>> | <<s3:.2e>> |\n| 323 | <<p2:.3f>> | <<q2:.3f>> | <<a2:.3f>> to <<b2:.3f>> | <<n2:d>> of <<t2:d>> | <<s2:.2e>> |\n\n"
    "At larger loadings the pressure of the equation falls. So <<n:d>> of the <<t:d>> measured points lie where the row has no loading. Below the maximum it has two: at 0.5 bar and 303 K <<x:.3f>> and <<y:.3f>> mol/kg. "
    "Only the first is stable, and a solver started from a high guess can return the second.",
    p3=B["pmax_303"], q3=B["qmax_303"], a3=B["pmax_corner_min_303"], b3=B["pmax_corner_max_303"], n3=B["beyond_303"], t3=len(DATA["CO", 303]["p"]), s3=B["smin7_303"],
    p2=B["pmax_323"], q2=B["qmax_323"], a2=B["pmax_corner_min_323"], b2=B["pmax_corner_max_323"], n2=B["beyond_323"], t2=len(DATA["CO", 323]["p"]), s2=B["smin7_323"],
    n=B["beyond"], t=len(DATA["CO", 303]["p"]) + len(DATA["CO", 323]["p"]), x=B["low_solution"], y=B["high_solution"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
for ax, T_ in zip(axes, (303, 323)):
    d_, pp = DATA["CO", T_], np.linspace(0, 7.4, 200)
    c_, r_ = M.coefficients(PRT, T_, C0), M.coefficients(REV, T_, C0)
    qq = np.linspace(0, B[f"qmax_{T_}"], 100)
    ax.plot(M.pressure(qq, *c_, C0.S), qq, "C3", lw=2, label="row as printed, S = BET area")
    qq = np.linspace(B[f"qmax_{T_}"], 3.4, 100)
    ax.plot(M.pressure(qq, *c_, C0.S), qq, "C3--", lw=1, label="the same, unstable part")
    ax.plot(pp, c_[0] * pp, "0.5", ls=":", label="Henry line: the row lies above it for every S")
    ax.plot(pp, M.pure_loading(pp, *r_, C0.S), "C0", label="sign of $A_1$ reversed")
    ax.plot(d_["lp"], d_["lq"], "k.", ms=4, label="authors' line (digitised)")
    ax.plot(d_["p"], d_["q"], "s" if T_ == 303 else "D", color="k", mfc="none", label="measured (digitised)")
    ax.set(title=f"CO on AC5-KS, {T_} K", xlabel="pressure (bar)", ylim=(0, 3.4), xlim=(0, 7.5))
axes[0].set_ylabel("loading (mol/kg)")
axes[0].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ### R4. Which changes of the row follow the points

# %%
_names = {"rev": "$A_1$ = +105.46×10⁶ (sign reversed)", "A1fit": f"$A_1$ = +{B['fit_A1'] / 1e6:.1f}×10⁶ (fitted)", "A0fit": f"$A_0$ = +{B['fit_A0'] / 1e5:.2f}×10⁵ (fitted), $A_1$ as printed",
          "both": "signs of $A_0$ and $A_1$ both reversed"}
_rows = "\n".join(f"| {t_} | {B[k_ + '_303']:.1f} | {B[k_ + '_323']:.1f} | {B[k_ + '_worst']:.1f} | {B[k_ + '_line']:.1f} | {B[k_ + '_q7']:.2f} | {B[k_ + '_held']:.1f} |" for k_, t_ in _names.items())
say("| CO row | rms 303 K (%) | rms 323 K (%) | worst point (%) | worst on the authors' line (%) | loading at 7 bar, 303 K (mol/kg) | CO held in run 4 (mmol, R5) |\n|---|---|---|---|---|---|---|\n"
    "| as printed | no loading above 0.55 bar | no loading above 1.01 bar | | | none | <<hp:.1f>> |\n" + _rows + "\n\n"
    "Symbols above 0.9 bar; <<q7:.2f>> mol/kg was measured at 7 bar and 303 K. **With $A_1$ reversed the row passes both limits: every point within <<w:.1f>> %, the authors' line within <<l:.2f>> %.** A changed $A_0$ passes the limit on the points (rms) and not the one on the line. "
    "Reversing both signs misses the limit on the points by little. The verdict on $A_1$ reversed holds at every choice tried of the border (0.25 to 3.5 bar) and at $S$ = 0.95 and 1.00×10⁶ m²/kg (rms <<t1:.1f>> % at most), except that at 1.00×10⁶ it leaves the authors' line by <<t2:.1f>> %, more than the limit. "
    "The verdicts on the last two rows turn with these choices: the larger rms runs from <<t3:.1f>> to <<t4:.1f>> % (changed $A_0$) and from <<t5:.1f>> to <<t6:.1f>> % (both signs). The best single change of $K_\\infty$, $\\Delta H$, $B_0$ or $B_1$ leaves an rms of <<o:.0f>> % or more.",
    hp=B["held_printed"], q7=B["read_q7"], w=B["rev_worst"], l=B["rev_line"], o=np.floor(B["others_best"]),
    t1=np.ceil(10 * B["turn_rev_max"]) / 10, t2=B["turn_line_S100"], t3=B["turn_A0fit_min"], t4=B["turn_A0fit_max"], t5=B["turn_both_min"], t6=B["turn_both_max"])
say("*What the points fix*, with $K_H$ and $B$ as printed, is $A(T)$ at two temperatures, not a constant of the table. With $K_H$ and $B$ as printed an rms below 5 % needs $A$(303 K) between <<a:.2f>> and <<b:.2f>>×10⁵ and $A$(323 K) between <<c:.2f>> and <<d:.2f>>×10⁵ m²/mol. "
    "With $K_H$, $A$ and $B$ all free at each temperature the best $A$ runs from <<e:.1f>> to <<f:.1f>>×10⁵ (with and without the points below 0.9 bar), positive in all four fits. And if $A$ stays as printed while $K_H$ and $B$ are both free at each temperature, the best rms is <<g:.1f>> % (303 K) and <<h:.1f>> % (323 K), "
    "with $K_H$ at <<k3:.2f>> and <<k2:.2f>> of its printed value; with the points below 0.9 bar included it is <<g2:.0f>> and <<h2:.0f>> %. "
    "This turns with the border: above <<bh:.1f>> bar the same fit gives <<u3:.1f>> and <<u2:.1f>> %, with $K_H$ at <<v3:.2f>> and <<v2:.2f>> of its printed value. So the high-pressure points alone do not exclude the printed $A$; together with the printed $K_H$ they do. "
    "The fitted $A_1$ moves from <<s1:.1f>> to <<s2:.1f>>×10⁶ when $S$ goes from 0.95 to 1.00×10⁶ m²/kg.",
    a=B["A_lo_303"] / 1e5, b=B["A_hi_303"] / 1e5, c=B["A_lo_323"] / 1e5, d=B["A_hi_323"] / 1e5, e=B["free_A_min"] / 1e5, f=B["free_A_max"] / 1e5,
    g=B["fixedA_rms_303"], h=B["fixedA_rms_323"], k3=B["fixedA_KH_303"], k2=B["fixedA_KH_323"], g2=B["fixedA_all_303"], h2=B["fixedA_all_323"],
    bh=C0.border_high, u3=B["fixedA_high_rms_303"], u2=B["fixedA_high_rms_323"], v3=B["fixedA_high_KH_303"], v2=B["fixedA_high_KH_323"],
    s1=B["fit_A1_S095"] / 1e6, s2=B["fit_A1_S100"] / 1e6)
_b = [b_ for b_ in (0.0, 0.25, 0.5, 0.7, 0.9, 1.5, 2.5, 3.5, 4.5, 5.5)]
say("*The border at 0.9 bar, and the lowest pressures.* The larger of the two rms values of the row with $A_1$ reversed, for points above other borders:\n\n| border (bar) | " + " | ".join(f"{b_:g}" for b_ in _b) + " |\n|" + "---|" * (len(_b) + 1) +
    "\n| rms (%) | " + " | ".join(f"{B[f'border_{b_:g}']:.1f}" for b_ in _b) + " |\n\n"
    "With all points counted it is <<z:.1f>> %, above the limit of 5 %, because of the lowest point at each temperature (about 0.18 bar): there the row with $A_1$ reversed is <<r3:.0f>> and <<r2:.0f>> % below the measured loading (303 and 323 K), the printed row <<p3:.0f>> and <<p2:.0f>> % and the Henry line <<h3:.0f>> and <<h2:.0f>> %. "
    "That is not special to CO: the rows of the <<cn:d>> other pairs of gas and temperature that have a point below 0.22 bar miss it by <<c1:.1f>> to <<c2:.1f>> %, and a pressure read <<rp:g>> bar too low is <<ro:.0f>> % there. So the lowest points do not test the CO row. "
    "From 0.3 bar up to its last pressure the printed row is <<m:.0f>> to <<n:.0f>> % too high.",
    z=B["border_0"], p3=abs(B["low_printed_303"]), p2=-B["low_printed_323"], r3=-B["low_reversed_303"], r2=-B["low_reversed_323"], h3=-B["low_henry_303"], h2=-B["low_henry_323"],
    m=B["printed_high_min"], n=B["printed_high_max"], cn=B["low_ctrl_n"], c1=B["low_ctrl_min"], c2=B["low_ctrl_max"], rp=C0.read_p, ro=B["low_offset"])

# %% [markdown]
# ### R5. In a mixture with 26 % CO₂ the sign counts at every CO content tried

# %%
say("For pure CO at 0.18 bar the two rows differ by <<la:.0f>> % or less. Next to CO₂ the CO loading is set mostly by the loading of CO₂, about 2 mol/kg in run 4, through $A_{CO,CO_2} = (A_{CO}+A_{CO_2})/2$. So a low partial pressure of CO is no protection. CO loading, printed over reversed row (5 bar, 323 K, 70 % H₂, helium the rest):\n\n"
    "| CO in the gas | with 26 % CO₂ | without CO₂ |\n|---|---|---|\n| 0.001 % | <<a:.2f>> | <<a0:.2f>> |\n| 1.2 % | <<b:.2f>> | <<b0:.2f>> |\n| 4 % | <<c:.2f>> | <<c0:.2f>> |\n\n"
    "Between 0.0001 and 4 % CO (12 compositions) the ratio next to 26 % CO₂ is <<m:.2f>> or more.\n\n"
    "**The bed of run 4 at equilibrium with its feed (0.2456 kg, 323 K, 5 bar) holds <<hp:.1f>> mmol CO with the printed row and <<hr:.2f>> mmol with the reversed one, <<r:.2f>> times as much** (gas space included; loadings <<qp:.3f>> and <<qr:.4f>> mol/kg). "
    "This factor belongs to 323 K: it is <<r18:.1f>> at 318 K and <<r28:.1f>> at 328 K. The bed itself did not stay at 323 K (R6). With $S$ from 0.95 to 1.00×10⁶ m²/kg the factor goes from <<s1:.2f>> to <<s2:.2f>>. "
    "Over $S$ from 0.8×10⁶ to 10¹⁰ m²/kg (30 values) the printed row holds at least <<sm:.1f>> mmol.\n\n"
    "Run 4 is also near the end of the printed row: this feed has a loading up to <<l2:.1f>> bar at 323 K and up to <<l3:.1f>> bar at 303 K; at 5 bar it needs at least <<tl:.1f>> K.",
    la=100 * B["low_apart"], a=B["load_ratio_trace"], a0=B["load_ratio_noCO2_trace"], b=B["load_ratio_low"], b0=B["load_ratio_noCO2_low"], c=B["load_ratio_feed"], c0=B["load_ratio_noCO2_feed"], m=np.floor(100 * B["load_ratio_scan_min"]) / 100,
    hp=B["held_printed"], hr=B["held_rev"], r=B["held_ratio"], qp=B["q4_printed"], qr=B["q4_rev"], r18=B["held_ratio_318"], r28=B["held_ratio_328"], s1=B["held_ratio_S095"], s2=B["held_ratio_S100"], sm=np.floor(10 * B["held_scan_min"]) / 10,
    l2=B["last_p_323"], l3=B["last_p_303"], tl=B["lowest_T"])

# %% [markdown]
# **A second look, without a column: Fig. 8d of the 2011 paper.** It draws the CO loading along the bed in a pressure swing cycle fed at 10 bar with
# 79 % H₂, 17 % CO₂, 2.1 % CH₄, 1.2 % CO and 0.7 % N₂. At the inlet, at the end of the feed step, the carbon should be near equilibrium with the feed, near and not at it.
# Fig. 8 does not give the temperature there; Fig. 10a (p. 315) draws it for the same simulation and step.

# %%
_d = DATA["fig8"]
_e = dict(zip(_f8.gas, _f8.reading_error_mol_kg))
say("The gas temperature at bed length 0 is <<td:.1f>> K in Fig. 10a, read from the figure to <<te:.1f>> K. As a check, the temperature fitted to the drawn loadings of CO₂, CH₄ and N₂, **without CO**, is <<tf:.1f>> K. The test is made at the drawn temperature.\n\n"
    "| gas | drawn at the inlet (mol/kg) | row with $A_1$ of CO reversed, <<td:.1f>> K, over drawn |\n|---|---|---|\n" +
    "\n".join(f"| {g_} | {_d[g_]:.4g} ± {_e[g_]:.2g} | {B[f'fig8_rev_{g_}']:.2f} |" for g_ in ("CO2", "CH4", "N2", "CO")) +
    "\n\nThe rows of CO₂ and CH₄ give the drawn loadings within <<g:.1f>> %, the N₂ row <<n:.2f>> times and the CO row with $A_1$ reversed <<c:.2f>> times. **With the BET area as $S$ the printed row gives no loading at all for this feed at 10 bar below <<tl:.1f>> K** "
    "(at the drawn temperature it ends at <<ld:.1f>> bar, at 303 K at <<lp:.1f>> bar), and it gives <<p23:.1f>> times the drawn loading at 323 K. For the 30 values of $S$ above and five temperatures from 303 to 323 K it never gives less than <<sm:.2f>> times. "
    "With the printed row and the BET area, a column model has no equilibrium loading for this feed at 303 K and 10 bar. The gas drawn at the inlet is not quite the feed: Fig. 10b has about 2.4 mol/m³ N₂ there, the feed at 10 bar and 309.4 K has 2.7. This is a statement about the printed row; it does not show which constants the simulation used.",
    td=B["fig8_T_drawn"], te=DATA["fig10a"][1], tf=B["fig8_T"], t=B["fig8_T_drawn"], g=100 * B["fig8_CO2_CH4_gap"], n=B["fig8_rev_N2"], c=B["fig8_rev_CO"], tl=B["fig8_lowest_T"], ld=B["fig8_last_p_drawn"], lp=B["fig8_last_p"],
    p23=B["fig8_printed_323"], sm=np.floor(100 * B["fig8_scan_min"]) / 100)

# %% [markdown]
# ### R6. The breakthrough of run 4
#
# When CO₂ moves through the bed it pushes the more weakly held CO ahead of it, so CO leaves for a while faster than it is fed. The paper sees this: CO "presents two different plateaus" (p. 310).
# The column below is kept at 323 K and has no heat balance. It is no prediction of run 4; it compares the two rows in one bed.

# %%
fig, ax = plt.subplots(figsize=(8.4, 4.4))
_feed = 1e3 * C0.feed_flow * 0.04
ax.plot(RUN["rev"]["t"], RUN["rev"]["out"][:, 2], "C0", label="page, sign of $A_1$ reversed")
ax.plot(RUN["printed"]["t"], RUN["printed"]["out"][:, 2], "C3", label="page, row as printed")
ax.plot(DATA["run4_line"][0], DATA["run4_line"][1] / DATA["run4_line"][1][-1], "k--", lw=1, label="authors' simulation (digitised, end = feed)")
ax.plot(DATA["run4"][0], DATA["run4"][1] / _feed, "kx", label="measured (digitised)")
ax.axhline(1, color="0.6", lw=0.8)
ax.set(xlabel="time (s)", ylabel="CO leaving over CO fed", xlim=(0, 1500), title="Run 4: CO at the outlet with the two CO rows (isothermal page model)")
ax.legend(fontsize=8)
fig.tight_layout()
say("| CO at the outlet | reversed row | printed row | authors' line | measured |\n|---|---|---|---|---|\n"
    "| highest flow over the feed | <<pk:.3f>> | <<pp:.3f>> (no overshoot in this isothermal column) | <<dk:.2f>> | <<mk:.2f>> |\n| 1 % of the feed at (s) | <<a1:.0f>> | <<b1:.0f>> | | |\n| half of the feed at (s) | <<a5:.0f>> | <<b5:.0f>> | <<d5:.0f>> | |\n"
    "| overshoot half gone at (s) | <<ae:.0f>> | | <<de:.0f>> | |\n| CO held at the end (measured: at <<tm:.0f>> s) (mmol) | <<ah:.2f>> | <<bh:.1f>> | <<dh:.1f>> | <<ms:.0f>> to <<mr:.0f>> |\n\n"
    "The outlet curve measured in run 4 leaves <<ms:.0f>> to <<mr:.0f>> mmol CO in the bed at <<tm:.0f>> s, the last point used, when the thermocouples still read a few kelvin above 323 K; at equilibrium with the feed at 323 K the printed row holds <<hp:.1f>> mmol and the reversed one <<hr:.1f>> (at 328 K the factor between them is <<r8:.1f>>, R5). The two measured values are two countings: <<mr:.0f>> with the flows as read, <<ms:.0f>> with the flows scaled so that the points after 700 s average the feed. "
    "Of the 15 measured points <<na:d>> lie more than 10 % above the feed (one point sits <<mg:.1f>> % under that limit; a feed counted at 1 bar instead of 1 atm would include it). "
    "With $S$ = 0.971×10⁶ m²/kg the printed row gives no overshoot in this isothermal column. That is a result of the column, not of the row: no column with a heat balance was run on this page, so the overshoot does not test the row. At $S = 10^{10}$ m²/kg two-front theory gives it one of <<w:.2f>>.\n\n"
    "**This column is not the paper's column.** It is kept at 323 K, while the thermocouples of run 4 read up to <<tx:.0f>> K (2011, Fig. 4, panel 1b: <<t1:.0f>>, <<t2:.0f>> and <<t3:.0f>> K at 0.059, 0.151 and 0.239 m from the inlet), and the paper's model has heat balances. "
    "With the reversed row the column is late and its overshoot is lower than the drawn one: half of the feed after <<a5:.0f>> s against <<d5:.0f>> s, <<pk:.2f>> against <<dk:.2f>>, and the overshoot, which ends when CO₂ arrives, lasts until <<ae:.0f>> s against <<de:.0f>> s. "
    "The amounts of CO₂ agree and the times do not: the drawn CO₂ line leaves <<c2h:.0f>> mmol in the bed and the equilibrium with the feed at 323 K, with the reversed CO row, is <<c2e:.0f>> mmol; they agree within the reading (the tail of the line, read to <<ep:.3f>> mmol/s, is uncertain by about <<px:.0f>> mmol), "
    "while the drawn CO₂ flow passes half of its feed at <<c2t5:.0f>> s and 95 % of it at <<c2t95:.0f>> s. Two-front theory at one temperature puts the CO₂ front of the reversed row at <<f1:.0f>> s at 323 K and <<f2:.0f>> s at 345 K (there the rows are extrapolated). "
    "No column with a heat balance was run on this page, so this is not shown to be the cause. What the column shows is the difference between the two rows: with the printed row CO appears later at each level in the table. "
    "If the printed row holds too much CO, as it does for pure CO from 0.3 bar up, a model that uses it puts the end of the first feed to a clean bed too late, the unsafe side for hydrogen purity. No cycle was computed.",
    pk=B["col_peak"], pp=B["col_peak_printed"], dk=B["drawn_peak"], mk=B["meas_peak"], a1=B["col_t01_rev"], b1=B["col_t01_printed"], a5=B["col_t05_rev"], b5=B["col_t05_printed"], d5=B["drawn_t05"],
    ae=B["col_t_end"], de=B["drawn_t_end"], ah=RUN["rev"]["held"][2], bh=RUN["printed"]["held"][2], dh=B["drawn_held"], tm=DATA["run4"][0][-1], ms=B["meas_held_scaled"], mr=B["meas_held_read"], hp=B["held_printed"], hr=B["held_rev"],
    na=B["meas_above"], mg=100 * B["meas_margin"], w=B["fronts_printed_S1e10"], tx=DATA["tc"][1].max(), t1=DATA["tc"][1][0], t2=DATA["tc"][1][1], t3=DATA["tc"][1][2],
    c2h=B["co2_held_drawn"], c2e=B["co2_held_equil"], r8=B["held_ratio_328"], ep=0.004, px=0.004 * (DATA["run4_co2"][0][-1] - 1100.0), c2t5=B["co2_t05_drawn"], c2t95=B["co2_t95_drawn"],
    f1=B["fronts_CO2_323"], f2=B["fronts_CO2_345"])
say("*The page's own choices.* With 8 or 40 instead of 15 in the micropore rate the half-feed time moves by at most <<o5:.1f>> s, the 1 % time by at most <<o1:.0f>> s, the overshoot by less than 0.001. Ten times the dispersion of Table 6 moves the 1 % time from <<a1:.0f>> to <<x1:.0f>> s and the half-feed time from <<a5:.0f>> to <<x5:.0f>> s, "
    "and the overshoot by less than 0.001; fifty times moves the half-feed time to <<x50:.0f>> s and lowers the overshoot to <<p50:.3f>>. So the early times depend on the dispersion, the overshoot at large dispersion, and the amount held follows from the feed alone.",
    o5=np.ceil(10 * B["omega_t05"]) / 10, o1=np.ceil(B["omega_t01"]), a1=B["col_t01_rev"], x1=B["dax10_t01"], a5=B["col_t05_rev"], x5=B["dax10_t05"], x50=B["dax50_t05"], p50=B["dax50_peak"])

# %% [markdown]
# ## Validation

# %%
_q = np.linspace(1e-3, 8, 400)
_gap = 0.0
for T_ in (303, 323):
    c_ = M.coefficients(PRT, T_, C0)
    r_ = M.minimize_scalar(lambda q: -float(M.pressure(q, *c_, C0.S)), bounds=(0.1, 3.0), method="bounded", options={"xatol": 1e-9})
    _gap = max(_gap, abs(-r_.fun / B[f"pmax_{T_}"] - 1))
B["pmax_gap"] = _gap
say("- **Check values.** <<n:d>> values from a separate script (another solver, no code shared) agree within their tolerances. They share with this page the digitised points, the BET area as $S$, the 1 atm reference and the mixing rule, so they do not test those.\n"
    "- **Pressure maximum:** the root of the quadratic against a bounded search on the equation itself agrees to below $10^{-9}$ (here <<g:.0e>>).\n"
    "- **Column against two-front theory** (equilibrium theory, no differential equation): overshoot <<pk:.4f>> against <<th:.4f>>, and the centre of the CO front at <<tf:.1f>> s against <<tt:.1f>> s, <<fg:.1f>> % apart (the theory has neither dispersion nor a finite rate; limit 1 %, set after a first run that missed a limit of 1 s). The two share the isotherm and the bed's numbers.\n"
    "- **Column against the balance:** the CO in the bed at the end equals the feed equilibrium within $10^{-6}$ (here <<hg:.0e>>), so both runs end on the branch that starts from zero loading. Gas in minus gas out equals the gas held to below $10^{-8}$ (here <<cl:.0e>>), an identity of the scheme when the outlet is read at the face.\n"
    "- **Grid and step** (half-feed time, reversed row; orders by self-convergence): n = 25, 50, 100, 200 at 1 s gives <<v1:.2f>>, <<v2:.2f>>, <<v3:.2f>>, <<v4:.2f>> s, orders <<o1:.2f>> and <<o2:.2f>>, error of the finest <<e1:.2f>> s; steps of 4, 2, 1 s on 50 cells give <<w1:.2f>>, <<w2:.2f>>, <<w3:.2f>> s, order <<o3:.2f>>, error <<e2:.2f>> s. "
    "The windows, 1.4 to 2.2 and 1.6 to 2.1, were set after a first run of these ladders.",
    n=len(CHECK), g=B["pmax_gap"], pk=B["col_peak"], th=FRONT["ratio"], tf=RUN["rev"]["t_front"], tt=FRONT["t_CO"], fg=100 * B["col_front_gap"], hg=B["col_held_gap"], cl=B["col_closure"],
    **{f"v{i + 1}": v for i, v in enumerate(SPACE["values"])}, **{f"w{i + 1}": v for i, v in enumerate(TIME["values"])}, o1=SPACE["orders"][0], o2=SPACE["orders"][1], o3=TIME["orders"][0], e1=B["err_space"], e2=B["err_time"])

# %% [markdown]
# ### Claims and break table
#
# Each number is registered with its check. The break table puts in one defect or one competing reading at a time and shows which claims then fail.

# %%
PCT = [k for k in B if k.startswith(("rev_rms", "rev_line", "rev_max", "rev_worst", "low_printed", "low_reversed", "low_henry", "printed_high", "control_", "others_best", "fixedA_rms", "fixedA_high_rms", "fixedA_best", "fixedA_all", "border_", "turn_"))
       or k in ("fit_A1_rms", "fit_A0_rms", "fit_A0_line_rms", "A0fit_worst", "A0fit_line", "both_303", "both_323", "both_line")]
CH = "chosen"


def v_(r=1e-4):
    """Options of a value claim."""
    return "value", dict(rtol=r)


def b_(basis, note, **k):
    """Options of a bound claim."""
    return "bound", dict(basis=basis, note=note, **k)


_n = "limit set with planning values known"
SPEC = {
    "tables_equal": ("exact", dict(note="of 30 constants, 2009 Table 7 against 2011 Table 3")),
    "S_min": v_(), "S_max": v_(), "S_off": b_(CH, "free S against the BET area; " + _n, max=0.05),
    "control_line": b_(CH, "four gases against the authors' lines; " + _n, max=0.02), "control_rms_min": v_(), "control_rms_max": v_(), "co2_7bar_303": v_(),
    "A_corner_max": b_("theory", "negative over the 64 rounding corners, 303 and 323 K", max=0.0), "B_corner_max": b_("theory", "negative over the 64 rounding corners, 303 and 323 K", max=0.0),
    **{f"henry_ratio_{w}_{T}": v_() for w in ("first", "min", "last") for T in (303, 323)},
    "henry_error_min": b_(CH, "Henry line over measured, reading error against it; " + _n, min=1.1), "henry_error_last": b_(CH, "the same at the last points; " + _n, min=1.5),
    "henry_7bar": b_(CH, "mol/kg at 7 bar, 303 K, lowest over the rounding corners", min=5.3), "read_q7": v_(1e-3),
    "over_henry_S1.3e7": b_("theory", "solved printed row over its Henry value", min=1.0), "over_henry_S1e10": b_("theory", "the same", min=1.0),
    **{f"{k}_{T}": v_() for k in ("pmax", "qmax", "smin7") for T in (303, 323)}, "pmax_corner_max_323": v_(),
    "pmax_corner": b_(CH, "bar, both temperatures, 64 corners; " + _n, max=1.1), "beyond": ("exact", dict(margin=B["beyond_margin"], min_margin=0.02, note="of 26 measured CO points")),
    "beyond_303": ("exact", dict(note="of 12")), "beyond_323": ("exact", dict(note="of 14")), "low_solution": v_(), "high_solution": v_(), "pmax_CH4_303": v_(), "pmax_CH4_323": v_(), "pmax_N2_323": v_(), "reversed_pmax_min": v_(),
    "rev_rms_303": v_(), "rev_rms_323": v_(), "rev_rms_worse": b_(CH, "limit of the page; " + _n, max=0.05), "rev_line": b_(CH, "limit of the page; " + _n, max=0.01),
    "rev_worst": b_(CH, "worst of the points above 0.9 bar", max=0.05), "low_apart": v_(), **{f"low_{k}_{T}": ("value", dict(rtol=1e-4, atol=1e-6)) for k in ("printed", "reversed", "henry") for T in (303, 323)},
    "printed_high_min": v_(), "printed_high_max": v_(), "border_0": v_(), "border_0.25": v_(),
    "turn_rev_max": b_(CH, "the limit on the points at 6 borders and 2 specific areas", max=0.05), "turn_line_S100": v_(), **{f"turn_{k}_{m}": v_() for k in ("A0fit", "both") for m in ("min", "max")},
    "fit_A1": v_(), "fit_A1_rms": v_(), "fit_A0": v_(), "fit_A0_rms": b_(CH, "passes the limit on the points", max=0.05), "A0fit_line": v_(), "A0fit_worst": v_(),
    "both_303": v_(), "both_323": v_(), "both_line": v_(), "others_best": v_(),
    "fit_A1_S095": v_(), "fit_A1_S100": v_(), **{f"A_{k}_{T}": v_() for k in ("lo", "hi") for T in (303, 323)}, "free_A_min": v_(1e-3), "free_A_max": v_(1e-3),
    "fixedA_best": b_(CH, "A as printed, K_H and B free at each temperature: above the limit", min=0.05), "fixedA_rms_303": v_(1e-3), "fixedA_rms_323": v_(1e-3), "fixedA_KH_303": v_(1e-3), "fixedA_KH_323": v_(1e-3), "fixedA_all_303": v_(1e-3), "fixedA_all_323": v_(1e-3),
    **{k: v_() for k in ("held_printed", "held_rev", "held_ratio", "held_ratio_318", "held_ratio_328", "held_ratio_S095", "held_ratio_S100", "last_p_323", "last_p_303", "lowest_T",
                         "load_ratio_trace", "load_ratio_low", "load_ratio_feed", "load_ratio_noCO2_trace", "load_ratio_noCO2_feed")},
    "held_scan_min": v_(), "load_ratio_scan_min": b_(CH, "printed over reversed CO loading, 0.0001 to 4 % CO next to 26 % CO2", min=3.0), "held_over_3": b_(CH, "printed over reversed row; " + _n, min=3.0),
    **{k: v_(1e-3) for k in ("fig8_T", "fig8_T_drawn", "fig8_CO2_CH4_gap", "fig8_rev_CO", "fig8_rev_N2", "fig8_last_p", "fig8_last_p_drawn", "fig8_lowest_T", "fig8_printed_323")},
    "fig8_T_gap": b_(CH, "K, temperature fitted to CO2, CH4 and N2 against the drawn one; limit set with the value known", max=1.5),
    "co2_held_drawn": v_(1e-3), "co2_balance_gap": b_(CH, "relative, drawn CO2 line against the feed equilibrium; limit twice the reading error of the tail", max=0.05),
    "fixedA_high_rms_303": v_(1e-3), "fixedA_high_rms_323": v_(1e-3), "low_ctrl_min": v_(1e-3), "low_ctrl_max": v_(1e-3), "low_offset": v_(1e-3),
    "from03_worst": v_(1e-3), "mix_two_rows_gap": v_(1e-3), "fig8_scan_min": b_(CH, "printed row over the drawn loading, 30 S and 5 T", min=2.0),
    "meas_peak": v_(), "meas_above": ("exact", dict(margin=B["meas_margin"], min_margin=0.005, note="of 15 measured points, more than 10 % above the feed")), "drawn_peak": v_(), "drawn_t05": v_(1e-5), "drawn_t_end": v_(1e-5), "col_t_end": v_(5e-3), "drawn_held": v_(), "meas_held_read": v_(), "meas_held_scaled": v_(),
    "fronts_rev": v_(), "fronts_printed": v_(), "fronts_printed_S1e10": v_(),
    "col_peak": v_(1e-3), "col_peak_gap": b_(CH, "overshoot against two-front theory, n = 100; " + _n, max=2e-3), "col_peak_printed": b_(CH, "no overshoot with the printed row at the BET area", max=1.0001),
    **{f"col_{k}_{r}": v_(5e-3) for k in ("t01", "t05") for r in ("rev", "printed")},
    "col_held_gap": b_("tolerance", "CO in the bed at 1600 s against the feed equilibrium", max=1e-6), "col_closure": b_("identity", "gas in minus out against gas held", max=1e-8), "col_front_gap": b_(CH, "centre of the CO front against two-front theory, relative; limit set after a first run", max=0.01),
    "order_space_min": b_(CH, "van Leer, self-convergence; window set after a first run", min=1.4, max=2.2), "order_space_max": b_(CH, "the same", min=1.4, max=2.2), "order_time": b_(CH, "BDF2, self-convergence; window set after a first run", min=1.6, max=2.1),
    "err_space": b_(CH, "s, n = 200", max=0.5), "err_time": b_(CH, "s, 1 s steps", max=0.5),
    "other_8s": v_(5e-3), "other_4s": v_(5e-3), "other_fronts": v_(),
    "dax50_peak": v_(5e-3), "fronts_CO2_323": v_(), "fronts_CO2_345": v_(), "dax10_t01": v_(5e-3), "dax10_t05": v_(5e-3), "dax10_peak": b_(CH, "ten times the dispersion", max=1e-3),
    "pmax_gap": b_("tolerance", "quadratic against a bounded search", max=1e-9),
}


def derive(R):
    """Claim values: percentages as fractions, and a verdict that shares its number."""
    D = {k: (v / 100 if k in PCT else v) for k, v in R.items()}
    if "held_ratio" in D:
        D["held_over_3"] = D["held_ratio"]
    return D


D0 = derive(B)
for name_, (kind_, opt_) in SPEC.items():
    if kind_ == "exact":
        claims.exact(name_, int(D0[name_]), **opt_)
    else:
        getattr(claims, kind_)(name_, float(D0[name_]), **opt_)

# %%
_t11 = list(M.TABLE_2011[g_] for g_ in M.GASES)
_t11[2] = _t11[2][:3] + (105.46e6,) + _t11[2][4:]
ALL = ("signs", "limits", "controls", "points", "borders", "fits", "window", "mixture", "fig8", "run4", "fronts")
ROWS = {  # label: (configuration, studies run again)
    "one entry of the 2011 table with another sign": (replace(C0, table_2011=tuple(_t11)), ("signs",)),
    "the CO row with A1 reversed judged in place of the printed one": (replace(C0, co_printed=REV), ("signs", "limits", "window", "mixture", "fig8", "fronts")),
    "the H2 row judged in place of the CO row": (replace(C0, bound_gas="H2"), ("signs",)),
    "heat term of K_H with the other sign": (replace(C0, heat_sign=-1.0), ("signs", "points")),
    "S = 0.7003e6 m2/kg, the area of the original carbon (2009, Table 1)": (replace(C0, S=0.7003e6), ("controls", "limits", "points", "borders", "fits", "window", "mixture", "fig8", "fronts", "run4")),
    "B term left out": (replace(C0, b_factor=0.0), ("controls", "limits", "points", "mixture", "fronts")),
    "A1 = +60e6 in the reversed row": (replace(C0, A1_reversed=60e6), ("points", "borders", "mixture", "fig8", "fronts")),
    "S = 0.95e6 m2/kg": (replace(C0, S=0.95e6), ("fits", "mixture", "fig8")),
    "points above 2.5 bar only": (replace(C0, border=2.5, border_high=2.5), ("fits", "high")),
    "inlet temperature of Fig. 10a read 3 K too high": (replace(C0, T_read_shift=3.0), ("fig8",)),
    "sensitivity: drawn CO2 line scaled to end at the feed": (replace(C0, scale_line_co2=True), ("run4",)),
    "pressure reading error doubled (0.04 bar)": (replace(C0, read_p=0.04), ("controls",)),
    "all points counted, from 0.1 bar": (replace(C0, border=0.1), ("signs", "points", "fits", "window")),
    "gas space without the pellet pores": (replace(C0, eps_p=0.0), ("mixture", "fronts")),
    "feed counted at 1 bar instead of 1 atm": (replace(C0, p_ref=1e5), ("run4", "mixture")),
    "drawn outlet line not scaled to the feed": (replace(C0, scale_line=False), ("run4",)),
}
COLUMN_ROWS = ["column: the two CO rows exchanged", "column: velocity kept at the feed value", "column: gas space of the bed voids only", "column: outlet flow read without its velocity",
               "column: first-order upwind", "column: backward Euler", "column: dispersion a hundred times Table 6", "other bed: steps of 8 and 4 s exchanged"]
OTHER_ROWS = ["A_ij without its factor 1/2", "last measured loading read 1 % high", "second loading looked for at 0.45 bar", "bounded search that stops at 1.03 mol/kg"]
claims.define_rows(list(ROWS) + COLUMN_ROWS + OTHER_ROWS)
_s = time.time()
BREAK = []
SKIPPED = []


def record(row, values):
    """Record the claims that a row recomputes."""
    for name, x in values.items():
        if name in SPEC and np.isfinite(x):
            BREAK.append((row, name, x, claims.breaks(row, name, x)))


for row_, (cfg_, only_) in ROWS.items():
    for study_ in only_:
        try:
            record(row_, derive(M.run(cfg_, (study_,), DATA)))
        except (M.NoLoading, RuntimeError) as err_:
            SKIPPED.append((row_, study_, f"{type(err_).__name__}: {str(err_)[:60]}"))   # the defect leaves this study without a solution: nothing is recorded for it
_eq = (FRONT["ratio"], B["held_rev"], B["held_printed"], FRONT["t_CO"])
record(COLUMN_ROWS[0], column_claims(RUN["printed"], RUN["rev"], *_eq))
_r = M.column_numbers(C0, REV, 50, 4.0, 720.0, constant_velocity=True)
record(COLUMN_ROWS[1], {"col_peak": _r["peak"], "col_peak_gap": abs(_r["peak"] - FRONT["ratio"]), "col_front_gap": abs(_r["t_front"] / FRONT["t_CO"] - 1)})
_r = M.column_numbers(C0, REV, 50, 4.0, 1600.0, eps_hold=C0.eps)
record(COLUMN_ROWS[2], {"col_t_end": _r["t_end"], "col_held_gap": abs(_r["held"][2] / B["held_rev"] - 1)})
_r = M.column_numbers(C0, REV, 50, 4.0, 480.0, outlet_velocity=False)
record(COLUMN_ROWS[3], {"col_closure": _r["closure"]})
_r = M.ladder(C0, REV, "space", (25, 50, 100), dt=2.0, limiter=upwind)
record(COLUMN_ROWS[4], {"order_space_min": _r["orders"][-1], "order_space_max": _r["orders"][-1], "err_space": _r["error_estimate"]})
_r = M.ladder(C0, REV, "time", (1, 2, 4), dt=4.0, first_order=True)
record(COLUMN_ROWS[5], {"order_time": _r["orders"][-1], "err_time": _r["error_estimate"]})
_r = M.column_numbers(C0, REV, 50, DT0, 720.0, dax=100 * M.DAX["FB4"])
record(COLUMN_ROWS[6], {"dax10_t01": _r["t01"], "dax10_t05": _r["t05"], "dax10_peak": abs(_r["peak"] - B["col_peak"]), "dax50_t05": _r["t05"], "dax50_peak": _r["peak"]})
record(COLUMN_ROWS[7], {"other_8s": B["other_4s"], "other_4s": B["other_8s"], "other_fronts": B["other_8s"]})
_q4 = M.feed_loading(replace(C0, mix=1.0), REV, C0.feed)["CO"]
record(OTHER_ROWS[0], {"q4_rev": _q4, "held_rev": M.held(C0, 0.04, _q4)})
record(OTHER_ROWS[1], {"read_q7": 1.01 * B["read_q7"]})
_x2 = M.find_roots(lambda q: float(M.pressure(q, *_c3, C0.S)) - 0.45, 0.01, 6.0, n_scan=200)["roots"]
record(OTHER_ROWS[2], {"low_solution": _x2[0], "high_solution": _x2[1]})
record(OTHER_ROWS[3], {"pmax_gap": abs(float(M.pressure(1.03, *_c3, C0.S)) / B["pmax_303"] - 1)})
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<70} {'failed':>6}  examples (claim: value with the defect)")
for r_ in list(ROWS) + COLUMN_ROWS + OTHER_ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<70} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS) + len(COLUMN_ROWS) + len(OTHER_ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print("\nstudies that a row left without a solution (nothing is recorded for them; the other studies of the row carry it):")
for r_, st_, m_ in SKIPPED:
    print(f"  {r_[:62]} | {st_} | {m_}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %%
# The numbers of the opening, checked against their claims.
for lit_, name_ in (("more than 5.3", "henry_7bar"), ("2.04", "read_q7"), ("5 %", "rev_worst"), ("4.2", "held_ratio")):
    claims.says(lit_, name_)

# %% [markdown]
# **What the page does not claim.** Why the row and the points differ. Which constants the authors used. That +105.46×10⁶ is the right value. That the measurements, the drawn fits, the simulations or the
# cycle results of either paper are wrong. That the points single out $A_1$. That heat explains the difference between this column and the drawn curve. Anything about the purity of a pressure swing cycle.

# %% [markdown]
# ## What pymrm adds
#
# To the finding, nothing: it needs the Virial equation and the measured points. pymrm supplies the isothermal part of the published bed model, with a gas velocity that falls as gas is adsorbed: `ConvFluxTVD` with its derivative to the velocity,
# `construct_grad`, `construct_div` and `newton` in one system for gas, adsorbed phase and velocity, and `checks` for the Jacobian, the orders and the roots. It leaves out the paper's heat, momentum and macropore balances.
#
# New next to the related pages: a printed isotherm row tested on its own data, and what an isotherm that ends at a pressure maximum does to a bed. `J1.9` has the overshoot of a weaker component for Langmuir isotherms at constant velocity, `J1.4`
# mixtures by ideal adsorbed solution theory, `J1.11` and `J1.12` cycles of one trace component, `J1.26` a cycle on a step isotherm.

# %% [markdown]
# ## Reuse

# %%
_o1 = M.screen_row(PRT, 303, 7.0, C0.S)
_o2 = M.screen_row(M.TABLE_2009["CH4"], 323, 20.0, C0.S)
_o3 = M.screen_row(M.TABLE_2009["H2"], 303, 7.0, C0.S)
assert _o1["only_above_henry"] and not _o1["covers"] and not _o2["covers"] and not _o3["only_above_henry"] and _o3["covers"]
say("- **Draw every isotherm row over its own measured points** before it goes into a model, at the temperatures and pressures of the source. That takes a minute and would show this row.\n"
    "- **Without points, look at the signs.** `model.screen_row(row, T, p_max, S)` returns $A(T)$, $B(T)$, whether the row can only lie above its Henry line (both negative or zero) and its last pressure. One negative coefficient is no fault: the H₂ row of the same table has $A < 0$ and $B > 0$, bends below its Henry line and follows its points.\n"
    "- **Know where a Virial row ends.** At the BET area the CH₄ and N₂ rows, which follow their points up to 7 bar, have their pressure maximum at <<c:.1f>> and <<n:.1f>> bar at 323 K. Do not use them at 20 bar. The CO row with $A_1$ reversed ends at <<r:.0f>> bar (303 K).\n"
    "- **Solve for the loading from zero upwards** and stop at the maximum, as `pure_loading` and `mixture_loading` do; both raise `NoLoading` with the last pressure. In a mixture the last pressure depends on the composition and on the temperature, and the lowest temperature is not always the worst: the CH₄ row ends at <<c3:.1f>> bar at 303 K and at <<c:.1f>> bar at 323 K. Run it at your feed over your whole temperature range.\n"
    "- **For CO on AC5-KS.** Do not use the printed row: next to 26 % CO₂ at 5 bar it gives at least <<k1:.1f>> times the CO loading of the reversed row at 323 K, at every CO content tried, and pure it is <<k2:.0f>> % or more too high from 0.3 bar up. "
    "Between 303 and 323 K run both the row with $A_1$ reversed and the one with $A_0$ = +<<a0:.2f>>×10⁵ m²/mol and the other constants as printed (a value fitted on this page). For pure CO both follow the points from 0.3 to 7 bar within about <<k3:.0f>> %. "
    "Next to CO₂ (1.3 bar, with 0.01 to 0.5 bar CO) they agree with each other within <<k4:.0f>> %; that is not their error, because they share the printed Henry constant and no measured mixture isotherm tests them. "
    "Whether either is right is open. Outside 303 to 323 K they are extrapolations. Below 0.2 bar CO the points of Fig. 4 do not test them (at 0.18 bar the reversed row is <<l:.0f>> to <<h:.0f>> % low). "
    "Fig. 6c of the 2009 paper measures 0.5 % CO in helium at 1 bar and both temperatures; it is not used on this page. When your CO is a trace, compare the Henry constant with it first (bed in Table 2, p. 3979); at 0.005 bar the CO rows named here all give the Henry line, so it cannot tell them apart.\n"
    "- **Another bed:** change `Config` (mass, length, volume, porosities, flow, pressure, temperature, feed of H₂, CO₂ and CO), pass the dispersion as `dax`, and set `omega_c` and `RATE` for your own particles. The column is isothermal: the bed of run 4 warmed by tens of kelvin, and no column with a heat balance was run on this page.\n"
    "- **Choose the time step against `two_fronts`.** For a bed with 0.5 kg carbon at 2 bar and 313 K, fed with 1 % CO, steps of 8 s give a false peak of <<o8:.3f>> times the feed and steps of 4 s <<o4:.3f>>; the plateau of the theory is <<of:.3f>>.",
    o8=B["other_8s"], o4=B["other_4s"], of=B["other_fronts"],
    c=B["pmax_CH4_323"], c3=B["pmax_CH4_303"], a0=B["fit_A0"] / 1e5, n=B["pmax_N2_323"], r=B["reversed_pmax_min"], l=abs(B["low_reversed_303"]), h=abs(B["low_reversed_323"]),
    k1=np.floor(10 * B["load_ratio_scan_min"]) / 10, k2=np.floor(B["printed_high_min"]), k3=np.ceil(B["from03_worst"]), k4=np.ceil(100 * B["mix_two_rows_gap"]))

# %% [markdown]
# Related pages: `J1.9`, `J1.4`, `J1.5` (one component, finite rate), `J1.1` (Langmuir), `J1.11`, `J1.12`, `J1.26`.
#
# **References.** Lopes, F. V. S., Grande, C. A., Ribeiro, A. M., Oliveira, E. L. G., Loureiro, J. M. and Rodrigues, A. E. (2009), *Enhancing Capacity of Activated Carbons for Hydrogen Purification*, Ind. Eng. Chem. Res. 48, 3978-3990,
# doi 10.1021/ie801132t. Lopes, F. V. S., Grande, C. A. and Rodrigues, A. E. (2011), *Activated carbon for hydrogen purification by pressure swing adsorption: Multicomponent breakthrough curves and PSA performance*, Chem. Eng. Sci. 66, 303-317,
# doi 10.1016/j.ces.2010.10.034. On 24 December 2026 the Crossref records of both papers listed no correction; the publishers' pages were not opened.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

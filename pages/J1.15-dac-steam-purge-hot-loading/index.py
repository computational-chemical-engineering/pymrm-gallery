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
# title: "Steam purge in direct air capture: what it brings depends on the hot isotherm"
# description: "In a simulated cycle that captures CO2 from air, a little steam in the hot step adds 3 to 6 % CO2 per hour with one printed isotherm of the sorbent, 60 to 90 % with another, and 10 to 30 % in two variants of the page's own in which water still binds extra CO2 when hot. Both isotherms are extrapolated to 95 degC, from 70 degC for dry and from 50 degC or less for humid sorbent. In the simulation a test with steam on the hot bed shows whether the gain is large or small."
# categories: [sec:J, struct:S4, struct:S6, struct:S7, struct:S10, tier:T2, data:tier4]
# date: 2026-12-29
# ---
#
# # Steam purge in direct air capture: what it brings depends on the hot isotherm
#
# **Catalog ID:** `J1.15` · **Structures:** `S4`, `S6`, `S7`, `S10` · **Tier:** T2
#
# **What a steam purge (a little steam led through the hot bed) brings depends on how much CO2 the hot, humid sorbent gives up when
# steam dilutes the gas; both isotherms used here, for one amine on cellulose, are extrapolated to that state.** In a simulated cycle
# at 95 °C and 50 mbar, the smallest steam flow of Stampi-Bombelli et al. (2020) adds 3 to 6 % CO2 per hour with their isotherm (the
# equilibrium loading) for half as much heat again per kg. With the sorbent developers' isotherm it gives 1.6 to 1.9 times the CO2 for
# 0.7 to 0.8 times the heat per kg; in two variants of the page's own, where water still binds extra CO2 when hot, 1.1 to 1.3 times for
# about the same heat per kg or more. The smaller gains hold when diffusion mixes the gas along the bed, as it should at 50 mbar. The
# measurements used here do not settle which isotherm is right, so test the bed: hold it hot under vacuum until the CO2 stops, open a
# little steam for an hour, and see whether the extra CO2 is a large part of what came before (this says nothing about heat).
#
# Both isotherms rest on dry data up to 70 °C and on humid data up to 50 °C (paper) and 23 °C (developers). At 95 °C and 50 mbar of
# CO2 the developers' isotherm leaves about eight times as much CO2 on the dry sorbent. The paper's isotherm is run with the paper's
# uptake rate, 2e-4 1/s. The developers' isotherm and the two variants (rivals A and B) get a chosen 2e-3 1/s in the hot steps, because
# in a nitrogen run at 90 °C (Gebald et al. 2014) CO2 left the same kind of sorbent faster than 2e-4 1/s allows; the 1.9 is at the
# paper's rate. Of the measurements, a dry heating run is closer to the developers' isotherm if its start loading is that of a small
# sample; the dry loadings at 70 °C, to which both isotherms were fitted, are closer to the paper's, and so are the humid loadings up to
# 50 °C, to which the paper's was fitted;
# and the humid cycles do not decide. All of this is simulated.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.15-dac-steam-purge-hot-loading"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, construct_grad,
# construct_coefficient_matrix, newton; here checks.check_jacobian and checks.observed_orders.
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
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def up(x, digits):
    """Round away from zero, for "within" and "at most"."""
    return np.ceil(abs(x) * 10 ** digits - 1e-9) / 10 ** digits


def rms(e):
    return float(np.sqrt(np.mean(np.square(e))))


# %% [markdown]
# ## Background
#
# Direct air capture takes CO2 out of ordinary air. The sorbent of this page is an amine (a base that binds CO2)
# on cellulose fibres. Air flows through a thin bed of it for some hours at 20 °C. The bed is then closed, pumped
# down and heated: this is a **temperature-vacuum swing**, and the CO2 that comes off is the product. A **steam purge**
# is a small flow of steam through the bed during the hot step. It dilutes the CO2 in the gas, so that more of it leaves
# the sorbent, but the steam costs heat. The **loading** is the CO2 held per kg of sorbent; an **isotherm** gives the
# loading at equilibrium for a temperature, a CO2 pressure and an amount of adsorbed water.
#
# Stampi-Bombelli, van der Spek and Mazzotti (2020) simulate this cycle with and without steam. In their simulation at
# 50 mbar the cycle without steam gives 9 % less CO2 per hour than the one with the largest steam flow and takes 70 %
# less heat per kg (p. 1194). Setting electricity against heat, they write that this suggests "that a steam purge might not be
# convenient", and add that "Steam could therefore become a valuable option, when low vacuums are not industrially
# feasible and when there is low-quality waste heat available" (p. 1195). Their conclusion for the
# design is: weak vacuum and low steam flows or none for a low production, and a high production "at deep vacuum levels or alternatively
# by increasing the steam purge" (p. 1196). At the highest production rate of their Fig. 7 no point without steam exists, not even at 30 mbar (p. 1195).
#
# The authors write that their parameters are "plausible, but not necessarily accurate in describing any of the three specific
# adsorbents", in a work "where the focus is on the effect of operating conditions on DAC performance" (p. 1185).
#
# What the steam brings depends on what the hot sorbent still holds. That this matters is known. Young et al. (2021), one of them an author of the
# 2020 paper, put four treatments of the CO2-water isotherm in a vacuum cycle without steam, for another amine sorbent (Lewatit VP OC 1065). One was the
# form for water of the 2020 paper. The working capacity, the CO2 recovered per cycle, changed with the choice (p. 5388): about 50 % more than without
# an effect of water with two of the forms, about the same as without it with the form of 2020. They explain the latter by an effect of
# water that in this form does not depend on temperature, so that it "also predicts higher loadings at desorption conditions".
# They "cautiously rejected"
# the form of 2020 for "its failure to predict the capacity of the sorbent at higher temperatures" (p. 5390), and add: "However, it does present itself as a valuable option if only
# the adsorption at one temperature is subject of study." Stampi-Bombelli and Mazzotti
# (2024, p. 19740) write that "steam modeling necessitates accurate CO2-H2O binary isotherms, particularly at elevated
# temperatures". This page asks how large the effect is in the cycle of 2020, with two isotherms printed for the same sorbent,
# and how one could find out on a real bed.

# %% [markdown]
# ## The published model
#
# **Bed (Eqs. 1 to 5 of the paper).** For $i$ = CO2 and water, along the bed ($z$):
#
# $$\varepsilon\frac{\partial c_i}{\partial t}+\frac{\partial (u c_i)}{\partial z}+\rho_b\frac{\partial q_i}{\partial t}=0,\qquad
#   \varepsilon\frac{\partial c}{\partial t}+\frac{\partial (u c)}{\partial z}+\rho_b\sum_j\frac{\partial q_j}{\partial t}=0,\qquad
#   \frac{\partial q_i}{\partial t}=k_i\,(q_i^*-q_i)$$
#
# $$(\varepsilon c C_g+\rho_b C_s+\rho_b\sum_j C_j q_j)\frac{\partial T}{\partial t}-\varepsilon\frac{\partial p}{\partial t}
#   +u c\,C_g\frac{\partial T}{\partial z}+\rho_b\sum_j\Delta H_j\frac{\partial q_j}{\partial t}=-\frac{2h_L}{R_{in}}(T-T_w)$$
#
# $$\frac{\partial T_w}{\partial t}=\frac{2}{C_w(R_{out}^2-R_{in}^2)}\left[h_LR_{in}(T-T_w)-h_WR_{out}(T_w-T_{jacket})\right]$$
#
# Axial dispersion is left out, as in the paper (p. 1185); R2 shows what mixing along the bed changes. Further, $c=p/RT$ and the pressure is uniform in the bed (the paper prints a drop under 1 mbar, p. 1191). The nitrogen is not adsorbed.
#
# **Cycle.** Adsorption (air at 1 bar and 20 °C), blowdown (inlet closed, the pressure falls exponentially), heating
# (inlet closed, jacket at 95 °C) and desorption (jacket at 95 °C, inlet closed or steam at 95 °C). Only the CO2 of the last step is product.
# There is no cooling step: the air of the next cycle enters a hot bed. The cycle repeats until the bed returns to the same state.
#
# **Isotherms.** Water follows the GAB equation (Eq. 6). All CO2 isotherms of the page are of the Toth form,
#
# $$q^*=\frac{n\,b\,p}{\left[1+(b p)^{t}\right]^{1/t}},\quad n=n_{s0}e^{\chi(1-T/T_0)},\quad
#   b=b_0\,e^{\frac{\Delta H_0}{RT_0}\left(\frac{T_0}{T}-1\right)},\quad t=t_0+\alpha\left(1-\frac{T_0}{T}\right),$$
#
# and differ in the constants and in what adsorbed water does:
#
# | name on this page | origin | water |
# |---|---|---|
# | the paper's isotherm | Table 2 of the paper, Eqs. 7 to 14 | $n\to n/(1-\gamma q_w)$, $b\to b(1+\beta q_w)$ |
# | the developers' isotherm | Wurzbacher et al. (2016), Table S2, Eqs. 5 to 10; the group that made the sorbent | loading times $1+x\,(0.6-0.47\,p/59\,\mathrm{mbar})$, $x$ the relative humidity |
# | rival A | **the page's own combination, in none of the papers used here**: the developers' dry isotherm with the paper's form for water | $\gamma$ and $\beta$ fitted to humid loadings (the form that Young et al. found too high at 50 and 70 °C for another sorbent) |
# | rival B | **the page's own combination, in none of the papers used here**: as A, $\beta$ rising with temperature | the same |
#
# The paper considered the developers' factor for water and set it aside: "Although the relation holds for some data
# points, it fails to describe the behavior of others." (p. 1188). The rivals are there for this reason. **Both printed
# isotherms are extrapolations at 95 °C, and more so for humid sorbent.** The paper fitted dry data at 296, 323 and 343 K (p. 1188)
# and humid data at 296 and 323 K (Fig. 1). The developers write that theirs "were only measured up to 70 °C" and were extrapolated to
# approx. 90 °C (supporting information, p. S3). Their factor for water comes from four loadings at 23 °C (p. 1332, supporting information, Table S3),
# and they call it "only a very rough approximation" (p. 1332).
#
# Gebald et al. (2014, supporting information, Table S3) print Toth constants for each of 296, 323 and 343 K, and Eqs. 2 and 3 there give the
# form of the temperature dependence without constants for it. The page does not use the three sets: these constants would have to be fitted
# before they can be carried to 95 °C.

# %% [markdown]
# ## Parameters and assumptions
#
# From the paper (Tables 1, 2 and 5): bed 1 cm long and 8 cm wide, 55.4 kg/m³ (2.8 g of sorbent); uptake rates
# 2e-4 1/s (CO2) and 2e-3 1/s (water); $h_L$ = 3 and $h_W$ = 26 W/m²/K; wall 4e6 J/m³/K, sorbent 2070 J/kg/K; heats of adsorption
# -57 and -49 kJ/mol, used for all isotherms; air 50 cm³/s with 400 ppm CO2 and 1.15 % water; adsorption 13,772 s,
# blowdown 30 s, heating 477 to 1732 s for 30 to 200 mbar.
# The authors corrected three constants of Table 2 in 2022; the page uses the corrected ones ($b_0$ = 70.7 1/kPa, $\gamma$ = 0.0016 and $\beta$ = 59.1 kg/mol).
#
# **Readings of the paper.** The radii of Eqs. 4 and 5 are 0.040 and 0.041 m, so that the bed is 8 cm wide (p. 1191).
# Eq. 9 is taken as it stands, with the negative $\Delta H_0$ of Table 2: $b$ then rises with temperature, and the loading falls
# because $t$ falls. The drawn curves correspond to a steam flow of 8.9e-6 mol/s behind the label "25 cm³/s", at every pressure; the
# label read at 50 mbar and 95 °C would be 4.1e-5 mol/s. The page names flows in mol/s; the smallest one, labelled "5 cm³/s", is 1.78e-6 mol/s.
# The drawn heat corresponds to the first term of Eq. 18, the heat that passes from the jacket to the wall.
#
# **CHOSEN by the page.**
#
# - The developers' isotherm and the rivals get a hot uptake rate of 2e-3 1/s in the heating and desorption steps (R7 gives the reason), 2e-4 1/s in the cold steps. One
#   extra case keeps the paper's 2e-4 1/s everywhere, so that only the isotherm changes.
# - Amine content: the developers' isotherm is for a batch with 3.40 mmol N/g; for the 4.2 mmol N/g of the paper it is multiplied by 1.18, their own factor between the batches.
#   All isotherms are taken as proportional to the amine content.
# - Rival A has $\gamma$ = 0.00278 and $\beta$ = 60.14 kg/mol; rival B has 0.00578, 76.18 and $E$ = -81.6 kJ/mol in $\beta(T)=\beta\exp[(E/R)(1/T-1/323\ \mathrm{K})]$. They were fitted to
#   the eight humid loadings of Gebald et al. (2014).
# - The steam test (R6): steam for one hour, after two hours of waiting at the hot step.
# - Decay time of the blowdown pressure 5 s; heat capacity of the gas 29.1 J/mol/K; the gas in the bed is replaced by air at the start of a cycle; steam costs 46.7 kJ/mol (heating
#   water from 20 °C, evaporation, superheating to 95 °C).
#
# **Not printed in the paper:** the heat capacity of the gas, the decay time of the pressure, how the bed is brought back to 1 bar, the number of cells, the desorption times at
# the tops of Figs. 5 and 6, and the numbers in the steam heat of Eq. 19.

# %% [markdown]
# ## The data
#
# Measured on the same kind of sorbent: loadings of Gebald et al. (2014, Table 1, and dry points as re-plotted in the
# paper), closed cycles without steam of Wurzbacher et al. (2012), and two thermocouple curves of Wurzbacher et al. (2016). Drawn by the
# paper, so model results: the dashed isotherms of Fig. 1 and the tops of the curves of Figs. 5b and 6b. Drawn by the
# developers: four loadings of their Fig. 4. Everything read from a figure is DIGITISED.
#
# The sweeps over isotherms, flows, vacuum and times take about half an hour. They are stored in tables made by
# `data/make_tables.py` with the model of this page: COMPUTED values, not measurements. The notebook recomputes the runs behind the
# headline and compares them with the tables.

# %%
g14 = load_data("gebald2014-table1.csv", page=PAGE)
dashed = load_data("stampi2020-fig1a-dashed.csv", page=PAGE)
markers = load_data("stampi2020-fig1a-markers.csv", page=PAGE)
drawn = load_data("stampi2020-fig5-fig6-peaks.csv", page=PAGE)
w12 = load_data("wurzbacher2012-cycles.csv", page=PAGE)
fig2 = load_data("wurzbacher2016-fig2.csv", page=PAGE)
fig4 = load_data("wurzbacher2016-fig4.csv", page=PAGE)
CY = load_data("cycles.csv", page=PAGE)
LAB = load_data("closed-cycles.csv", page=PAGE)
TESTS = load_data("steam-tests.csv", page=PAGE)
SCAN = load_data("dry-scan.csv", page=PAGE)
GRID = load_data("orders.csv", page=PAGE)
FIXED = load_data("fixed-time.csv", page=PAGE)
for f in ("gebald2014-table1", "stampi2020-fig5-fig6-peaks", "wurzbacher2012-cycles", "wurzbacher2016-fig2"):
    print(cite_data(load_meta(f + ".csv", page=PAGE)))

LOW, FULL = 0.2 * M.STEAM_FULL, M.STEAM_FULL       # mol/s
NAMES = ["paper", "developers", "rival A", "rival B"]
LONG = {"paper": "the paper's isotherm", "developers": "the developers' isotherm",
        "rival A": "rival A (page's own)", "rival B": "rival B (page's own)"}
COLOUR = {"paper": "C0", "developers": "C1", "rival A": "C2", "rival B": "C4"}
RATE = {"paper": 2e-4, "developers": 2e-3, "rival A": 2e-3, "rival B": 2e-3}
QUANT = {"co2": "production_kg_h", "heat": "heat_J_kg", "bare": "heat_no_wall_J_kg"}


def peak(study, law, flow, cells=(10, 20), **where):
    """Stored cycle at its best desorption time; two grids are extrapolated, one is taken as it is."""
    t = CY[(CY.study == study) & (CY.law == law) & np.isclose(CY.steam_mol_s, flow, rtol=1e-6, atol=0)]
    for k, v in where.items():
        t = t[np.isclose(t[k], v)]
    r = [t[t.cells == n] for n in cells]
    assert all(len(x) == 1 for x in r), (study, law, flow, where, [len(x) for x in r])
    get = lambda c: M.limit(*[float(x[c].iloc[0]) for x in r]) if len(r) == 2 else float(r[0][c].iloc[0])   # noqa: E731
    return {k: get(c) for k, c in QUANT.items()} | {"t4": float(r[-1].t4_s.iloc[0])}


def ratio(study, law, flow=LOW, **kw):
    """CO2 per hour, heat per kg and heat per kg without the wall, with steam over without."""
    a, b = peak(study, law, 0.0, **kw), peak(study, law, flow, **kw)
    return {k: b[k] / a[k] for k in QUANT}


# %% [markdown]
# ## PyMRM implementation
#
# `model.Bed` solves the four steps on upwind cells for many cases at once: the array is `(case, z, field)` with the mole fractions of
# CO2 and water, the temperature and the **molar flux** leaving each cell as fields. The inlet is closed in three of the four steps, so the flow is not
# given: it follows from the total balance, and it is an unknown of the same Newton system. The convected quantities (flux times
# mole fraction, flux times temperature, flux) are products of fields in one cell, so one constant pymrm operator, `construct_div` times `construct_convflux_upwind`
# with unit velocity, convects them, and it is assembled once. Boundary conditions: at the inlet the convected quantities are given (zero when it is
# closed); at the outlet `{"outflow": True}`.
#
# The loadings and the wall temperature are linear in their own rates and are eliminated cell by cell. The Jacobian is exact, with the slopes of the isotherm by complex step. The time scheme is
# a two-stage implicit Runge-Kutta scheme of second order with step sizes that grow geometrically within each step of the cycle. `best_time` looks for the desorption time with the highest production: a scan,
# whose best value must lie inside the range, then a parabola through three runs.

# %%
_bed = M.Bed([M.Case(M.LAWS[n], k_hot=2e-3) for n in NAMES], 3)
_sh, _g = (4, 3), np.random.default_rng(1)
_o = {k: v * np.ones(_sh) for k, v in dict(qc=0.5, qw=1.0, T=330.0, Tw=335.0).items()}
_o["m"] = _bed.c["eps"] * 8000.0 / (M.R * _o["T"])
_o.update(mc=0.3 * _o["m"], mw=0.4 * _o["m"])
_u = np.stack((0.2 + 0.1 * _g.random(_sh), 0.3 + 0.1 * _g.random(_sh), 340 + 5 * _g.random(_sh),
               1e-3 * (1 + _g.random(_sh))), -1)
_in = np.ones((4, 1, 4)) * np.array([0, 1e-3, 0.36, 1e-3])
_chk = check_jacobian(lambda x: _bed._stage(x.reshape(_bed.shape), _o, 20.0, 8000.0, -5.0, 2e-3, 368.15, _in), _u)
assert _chk["ok"] and _chk["max_rel_error"] < 1e-6
print(f"exact Jacobian against differences, four isotherms: below 1e-6 (here {_chk['max_rel_error']:.0e})")

_s = time.time()
LIVE = {}
_cases = [M.Case(M.LAWS[n], k_hot=RATE[n], steam=f) for n in ("paper", "developers") for f in (0.0, LOW)]
_a = M.best_time(_cases, 10, scan=(3000.0, 24000.0, 6))
_b = M.best_time(_cases, 20, guess=[r["t4"] for r in _a])
for c, a, b in zip([(n, f) for n in ("paper", "developers") for f in (0.0, LOW)], _a, _b):
    LIVE[c] = {k: M.limit(a[q], b[q]) for k, q in (("co2", "production"), ("heat", "heat"), ("bare", "heat_no_wall"))}
TIMES["cycles"] = time.time() - _s


def live_gap(flow=None):
    """Largest relative difference between the runs just made and the stored table (``flow``: a wrong row)."""
    return max(abs(peak("main", n, f if flow is None or f == 0 else flow)[k] / v[k] - 1)
               for (n, f), v in LIVE.items() for k in QUANT)


print(f"runs of this notebook against the stored table, 12 quantities: below 0.2 % (here {live_gap():.1e})")

# %%
# The other solvers: the dry heating run, the steam test and one closed cycle for each isotherm.
CURVE = {k: (g.t_min.to_numpy(float), g.T_C.to_numpy(float)) for k, g in fig2.groupby("curve")}
KELVIN = {k: (t * 60, T + 273.15) for k, (t, T) in CURVE.items()}
PAPER_BATCH = replace(M.PAPER, scale=3.40 / 4.20)       # the paper's isotherm at the 3.40 mmol N/g of the dry run
_s = time.time()
DRY_RUNS = [("developers", 2e-3, 0.94), ("developers", 2e-4, 0.94), ("paper", 1.1e-4, 0.94), ("paper", 2e-4, 0.94),
            ("paper", 2e-3, 0.94), ("paper", 2e-3, 0.33), ("paper", 2e-2, 0.34), ("paper", 8e-5, 0.94), ("paper", 1.5e-4, 0.94)]
_t, _T, _q = M.DryBed([(PAPER_BATCH if n == "paper" else M.DEVELOPERS_BATCH, k, q) for n, k, q in DRY_RUNS],
                      KELVIN["wall"]).solve()
DRY = {r: dict(T=_T[:, i], rms=M.score(_t, _T[:, i], *KELVIN["dry"]), whole=M.score(_t, _T[:, i], *KELVIN["dry"], after=0.0),
               released=_q[0, i] - _q[-1, i], T60=_T[120, i] - 273.15) for i, r in enumerate(DRY_RUNS)}
_t, _T, _ = M.DryBed([(None, 0.0, 0.0)], KELVIN["wall"]).solve()
INERT = dict(T=_T[:, 0], rms=M.score(_t, _T[:, 0], *KELVIN["inert"]), T60=_T[120, 0] - 273.15)
TIMES["dry run"] = time.time() - _s
_s = time.time()
TEST_RUNS = [("paper", 2e-4), ("paper", 2e-3), ("rival B", 2e-3), ("rival A", 2e-3), ("developers", 2e-3)]
TEST = M.steam_test([M.Case(M.LAWS[n], k_hot=k) for n, k in TEST_RUNS])
TIMES["steam test"] = time.time() - _s
_s = time.time()
_r = M.Bed([M.lab_case(M.LAWS[n], RATE[n], 20.0, 40.0) for n in NAMES], 8).steady()[1]["released"]
LAB_LIVE = dict(zip(NAMES, _r))
TIMES["closed cycles"] = time.time() - _s
_c = M.DryBed([(M.DEVELOPERS_BATCH, 2e-3, 0.94), (PAPER_BATCH, 1.1e-4, 0.94)], KELVIN["wall"], n=6).solve()
DRY_COARSE = [M.score(_c[0], _c[1][:, i], *KELVIN["dry"]) for i in (0, 1)]
print("rms after 30 min of the inert run, no CO2, no fitted number: "
      f"{INERT['rms']:.2f} K; on a grid of half the cells the first and third dry run have {DRY_COARSE[0]:.2f} and {DRY_COARSE[1]:.2f} K; dry runs: " + ", ".join(f"{n} {k:g} {q:g}: {v['rms']:.2f} K" for (n, k, q), v in DRY.items()))

# %% [markdown]
# **Check values.** Before the first result every function is compared with numbers from another code (numpy, scipy, an adaptive time integrator, written by
# another author from the same equations). The rows on cycles come from the same kind of scheme, first-order upwind cells, so they guard the transcription and the time integration and are no independent
# test of the scheme; the isotherms, the heat balance and the dry run are separate routes.

# %%
X_FEED = 1150.0 / M.p_sat(293.15)
W_FEED = M.gab(X_FEED)
W_EXP = {T: M.gab(2550.0 / M.p_sat(T)) for T in (296.0, 323.0)}      # 2.55 kPa of water


def dashed_rms(law):
    """Distance (mol/kg) of a law from the dashed curves of Fig. 1."""
    return rms([law(T, p * 1e3, W_EXP[T]) - q for T, p, q in dashed.itertuples(index=False)])


def humid_rms(law):
    """Distance (mol/kg) of a law from the eight humid loadings of Gebald et al."""
    return rms([law(T, p * 1e3, W_EXP[T]) - q for T, col in ((296.0, "q_humid_296K"), (323.0, "q_humid_323K"))
                for p, q in zip(g14.p_CO2_kPa, g14[col])])


def fig4_loadings(law):
    """The four loadings of Fig. 4 of the developers."""
    w = [M.gab(r.RH if r.RH == r.RH else 3600.0 / M.p_sat(r.T_K)) if r.RH != 0 else 0.0 for r in fig4.itertuples()]
    return np.array([law(r.T_K, float(r.p_CO2_Pa), x) for r, x in zip(fig4.itertuples(), w)])


HOT = 368.15
AREA = {k: M.area_between(*CURVE["wall"], *CURVE[k]) for k in ("inert", "dry")}
CP = M.heat_capacity(AREA["inert"])
C_ADS = {"88": M.C_ADS_W16, "42.46": 42.46, "0": 0.0}
ISO = [(296, 0.9), (323, 0.9), (343, 0.7), (365, 0.5)]
one = M.Case()


def lab_rms(law, h=6.1, cells=8, table=LAB):
    t = table[(table.law == law) & np.isclose(table.h_L_W_m2_K, h) & (table.cells == cells)]
    return rms(t.released_mol_kg.to_numpy() - w12.dq_CO2_mol_kg.to_numpy())


def test_reading(i, cold=False):
    """(extra fraction, wrong reading) of run ``i``; ``cold``: steam opened before the bed is hot."""
    a, b, c = ((TEST[k][i] for k in ("cold_before", "cold_with", "cold_without")) if cold
               else (TEST[k][i] for k in ("before", "with_steam", "without")))
    return M.steam_test_extra(a, b, c), b / a


def gain10(n, k):
    study = "fast" if (n, k) == ("paper", 2e-3) else "main"
    return ratio(study, n, cells=(10,))["co2"] - 1


def shorter(law):
    """Gain of the smallest steam flow when the adsorption time is chosen too (best of four times, 10 cells)."""
    t1 = (4000.0, 6000.0, 8000.0, 10500.0)
    best = [max(peak("shorter adsorption", law, f, cells=(10,), t1_s=t)["co2"] for t in t1) for f in (LOW, 0.0)]
    return best[0] / best[1]


V = {"psat_293K_Pa": M.p_sat(293.15), "RH_feed": X_FEED, "gab_feed_mol_kg": W_FEED, "gab_RH_0.80": M.gab(0.8),
     "gab_inverse_of_2.0": M.gab_inverse(2.0), "paper_feed": M.PAPER(293.15, 40.0, W_FEED),
     "table2020_feed": M.TABLE2_2020(293.15, 40.0, W_FEED), "paper_368K_5000Pa_w0.2": M.PAPER(HOT, 5e3, 0.2),
     "hot_dry_ratio_developers_over_paper": M.DEVELOPERS(HOT, 5e3, 0.0) / M.PAPER(HOT, 5e3, 0.0),
     "tableS2_293K_40Pa_dry": M.DEVELOPERS_BATCH(293.15, 40.0, 0.0),
     "tableS2_365.6K_6040Pa_dry": M.DEVELOPERS_BATCH(365.6, 6040.0, 0.0),
     "tableS2_293K_40Pa_RH0.583": M.DEVELOPERS_BATCH(293.15, 40.0, M.gab(0.583)),
     "tableS2_365.6K_2600Pa_pw3600Pa": M.DEVELOPERS_BATCH(365.6, 2600.0, M.gab(3600 / M.p_sat(365.6))),
     "tableS2_365.6K_6040Pa_sign_of_b_reversed": replace(M.DEVELOPERS_BATCH, dh=-60e3)(365.6, 6040.0, 0.0),
     "rms_dashed_fig1_corrected": dashed_rms(M.PAPER), "rms_dashed_fig1_table2020": dashed_rms(M.TABLE2_2020),
     "returned_60min_at_2e-4_of_1.11": 1.11 * -np.expm1(-2e-4 * 3600),
     "returned_60min_at_2e-3_of_1.11": 1.11 * -np.expm1(-2e-3 * 3600),
     "sorbent_mass_kg": one.mass, "steam_label_literal_mol_s": 25e-6 * 5e3 / (M.R * HOT),
     "heat_capacity_wall_J_K": one.wall_capacity, "heat_capacity_sorbent_J_K": one.C_s * one.mass,
     "poisson_centre": M.square_factor(), "area_inert_K_min": AREA["inert"], "area_dry_K_min": AREA["dry"],
     "cp_from_area": CP, "dry_run_inert_rms_after_30min_K": INERT["rms"], "dry_run_inert_T_60min_C": INERT["T60"]}
V |= {f"paper_dry_{T}K_100kPa": M.PAPER(float(T), 1e5, 0.0) for T in (296, 323, 343)}
V |= {f"paper_isosteric_heat_{T}K_at_{q}_kJ_mol": M.isosteric_heat(PAPER_BATCH, float(T), q) / 1e3 for T, q in ISO}
V |= {f"net_release_dry_run_cads_{k}": M.net_release(AREA["dry"], CP, c) for k, c in C_ADS.items()}
TAG = {"paper": "paper", "developers": "developers", "rival A": "rivalA", "rival B": "rivalB"}
for n in NAMES:
    law, g = M.LAWS[n], TAG[n]
    V |= {f"{g}_dry_368K_5000Pa": law(HOT, 5e3, 0.0), f"{g}_dry_368K_200Pa": law(HOT, 200.0, 0.0),
          f"{g}_368K_200Pa_RH0.06": law(HOT, 200.0, M.gab(0.06)), f"rms_8_humid_loadings_{g}": humid_rms(law),
          f"rms_11_closed_cycles_{g}_N8": lab_rms(n), f"closed_cycle_20C_RH40_{g}_N8": LAB_LIVE[n]}
FLOW = {0.0: "no_steam", LOW: "smallest_steam", FULL: "largest_steam"}
for (n, f), t in FIXED.groupby(["law", "steam_mol_s"]):
    t, tag = t.sort_values("cells"), f"{TAG[n]}_{next(v for k, v in FLOW.items() if np.isclose(k, f))}_fixed_t4"
    V |= {f"{tag}_production_1e-5kg_h": 1e5 * M.limit(*t.production_kg_h), f"{tag}_heat_MJ_kg": M.limit(*t.heat_J_kg) / 1e6,
          f"{tag}_swing_mol_kg": M.limit(*t.swing_mol_kg)}
for study, n, g in [("main", n, TAG[n]) for n in NAMES] + [("one change", "developers", "developers_cold_rate")]:
    p0 = peak(study, n, 0.0)
    V |= {f"{g}_no_steam_peak_production_1e-5kg_h": 1e5 * p0["co2"], f"{g}_no_steam_peak_heat_MJ_kg": p0["heat"] / 1e6}
    for f in (LOW, FULL):
        r = ratio(study, n, f)
        V |= {f"{g}_{FLOW[f]}_over_none_production": r["co2"], f"{g}_{FLOW[f]}_over_none_heat": r["heat"],
              f"{g}_{FLOW[f]}_over_none_heat_without_wall": r["bare"]}
for n in ("paper", "developers"):
    V[f"{n}_smallest_steam_over_none_production_stirred_cell"] = ratio("stirred", n, cells=(1,))["co2"]
for n in ("paper", "developers", "rival A"):
    V[f"{TAG[n]}_smallest_steam_over_none_production_best_of_four_t1_N10"] = shorter(n)
for i, (n, k) in enumerate(TEST_RUNS):
    g = f"steam_test_{TAG[n]}_k{k:g}"
    V |= {f"{g}_extra_fraction_N10": test_reading(i)[0], f"{g}_gain_N10": gain10(n, k),
          f"{g}_still_coming_without_steam_N10": TEST["without"][i] / TEST["before"][i]}
for (n, k, q), v in list(DRY.items())[:7]:
    g = f"dry_run_{n}_k{k:g}_start{q:g}"
    V |= {f"{g}_rms_after_30min_K": v["rms"], f"{g}_T_60min_C": v["T60"], f"{g}_released": v["released"]}
_tab = load_data("check_values.csv", page=PAGE)
assert set(V) == set(_tab.name) and len(_tab) == 170, sorted(set(V) ^ set(_tab.name))
CHECK = assert_check_values({k: float(v) for k, v in V.items()}, page=PAGE)
_use = [(abs(V[n] / v - 1) / r, n) for n, v, r in _tab.itertuples(index=False)]
print(f"{len(_tab)} check values met; the closest to its tolerance uses {max(_use)[0]:.2f} of it ({max(_use)[1]})")

# %% [markdown]
# ## Results
#
# ### R1. The paper's isotherm and its cycle, rebuilt

# %%
B = {}                                   # every number of the page, by claim name
B["c1_rms_dashed"], B["c1_capacity"] = dashed_rms(M.PAPER), M.PAPER(293.15, 40.0, W_FEED)


def nine_peaks(change=None):
    """Drawn tops of Figs. 5b and 6b with the computed ones; ``change = (study, row)`` replaces one computed top."""
    out = []
    for i, r in enumerate(drawn.itertuples()):
        p_L, flow = r.p_L_mbar, FULL * r.F_s_cm3_s / 25
        study = "main" if p_L == 50 else "pressure"
        if change and i == change[1]:
            f = {"steam in proportion to p_L": 4 * FULL}.get(change[0], flow)
            v = peak(change[0], "paper", f, p_L_mbar=p_L)
        else:
            v = peak(study, "paper", flow, p_L_mbar=p_L)
        out.append((p_L, r.F_s_cm3_s, r.figure, getattr(r, "_3"), r.heat_MJ_kg, 1e5 * v["co2"], v["heat"] / 1e6, v["t4"]))
    return out


NINE = nine_peaks()


def peak_gaps(rows):
    return max(abs(r[5] / r[3] - 1) for r in rows), max(abs(r[6] / r[4] - 1) for r in rows)


B["c3_production_gap"], B["c3_heat_gap"] = peak_gaps(NINE)
print(" p_L   label   figure   CO2 per hour (1e-5 kg/h)     heat (MJ/kg)        best t4 (s)")
print("mbar   cm3/s             drawn   computed           drawn   computed")
for r in NINE:
    print(f"{r[0]:4.0f} {r[1]:7.1f}   {r[2]:>4}   {r[3]:8.3f} {r[5]:9.3f}   {r[4]:12.1f} {r[6]:9.1f}   {r[7]:12.0f}")
say("The corrected constants redraw the dashed curves of Fig. 1 of the paper to <<a:.4f>> mol/kg (rms over <<n:d>> points) and give <<b:.3f>> mol/kg for the capacity "
    "that the paper prints as 2.02 (p. 1191). The nine tops of its curves in Figs. 5b and 6b (one of them is drawn in both) come back within <<c:.1f>> % in the CO2 per hour and <<d:.1f>> % in the "
    "heat per kg; no number was fitted for this except the steam flow behind the labels, and the heat is counted by the one term of Eq. 18 that gives the drawn values. The tops are DIGITISED model results of the paper, so this tests the rebuild and not the sorbent. "
    "At a temperature the paper did not have data for, its isotherm falls very steeply: at 95 °C its exponent $t$ is <<t:.2f>>. At 50 mbar its isosteric heat, dry, is "
    "<<h0:.0f>>, <<h1:.0f>>, <<h2:.0f>> and <<h3:.0f>> kJ/mol at 296, 323, 343 and 368 K; that of the developers' isotherm is <<g0:.0f>>, <<g1:.0f>>, <<g2:.0f>> and <<g3:.0f>>. The heat balance uses 57 kJ/mol for both.",
    a=B["c1_rms_dashed"], n=len(dashed), b=B["c1_capacity"], c=up(100 * B["c3_production_gap"], 1), d=up(100 * B["c3_heat_gap"], 1),
    t=M.PAPER.t0 + M.PAPER.alpha * (1 - 296 / HOT), **{f"{v}{i}": M.isosteric_heat(law, T, law(T, 5e3, 0.0)) / 1e3 for v, law in (("h", M.PAPER), ("g", M.DEVELOPERS)) for i, T in enumerate((296.0, 323.0, 343.0, HOT))})

# %%
B["c2_ratio"] = M.DEVELOPERS(HOT, 5e3, 0.0) / M.PAPER(HOT, 5e3, 0.0)
B["c2_ratio_equal"] = M.DEVELOPERS_BATCH(HOT, 5e3, 0.0) / PAPER_BATCH(HOT, 5e3, 0.0)


def fig4_gap(law):
    return float(np.abs(fig4_loadings(law) - fig4.q_CO2_mol_kg).max())


B["c2_fig4_gap"] = fig4_gap(M.DEVELOPERS_BATCH)
_mk = lambda T: markers[markers.T_K == T]      # noqa: E731
DRYPTS = {296.0: (np.r_[_mk(296.0).p_CO2_kPa, g14.p_CO2_kPa], np.r_[_mk(296.0).q_CO2_mol_kg, g14.q_dry_296K]),
          323.0: (np.r_[_mk(323.0).p_CO2_kPa, g14.p_CO2_kPa], np.r_[_mk(323.0).q_CO2_mol_kg, g14.q_dry_323K]),
          343.0: (_mk(343.0).p_CO2_kPa.to_numpy(float), _mk(343.0).q_CO2_mol_kg.to_numpy(float))}     # measured dry loadings, by temperature


def dry_error(law, T):
    """Law minus the measured dry loading (mol/kg) at the points of temperature ``T`` (K)."""
    p, q = DRYPTS[T]
    return law(T, 1e3 * p, 0.0) - q


def dry_rms(law, T):
    return rms(dry_error(law, T))


def dry_low_in_air(law):
    """Measured dry loading at 23 °C and 0.04 kPa (Table 1 of Gebald et al.) minus the law (mol/kg)."""
    return float(g14.q_dry_296K[np.isclose(g14.p_CO2_kPa, 0.04)].iloc[0]) - float(law(296.0, 40.0, 0.0))


for n in ("paper", "developers"):
    g = {"paper": "paper", "developers": "developers"}[n]
    B[f"dry_rms_70_{g}"], B[f"dry_rms_23_{g}"], B[f"dry_low_air_{g}"] = dry_rms(M.LAWS[n], 343.0), dry_rms(M.LAWS[n], 296.0), dry_low_in_air(M.LAWS[n])
print("measured dry loadings: rms distance of each isotherm (mol/kg), and how far below the measured value at 0.04 kPa and 23 °C")
print(" " * 26 + "".join(f"{T - 273.15:3.0f} °C ({len(DRYPTS[T][0])} points)  " for T in DRYPTS) + "low by in air")
for n in ("paper", "developers"):
    print(f"{LONG[n]:<26}" + "".join(f"{dry_rms(M.LAWS[n], T):14.3f}      " for T in DRYPTS) + f"{dry_low_in_air(M.LAWS[n]):10.3f}")
p = np.geomspace(3e-2, 100, 200)                     # kPa
fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.1), sharey=True)
for ax, T, name in zip(axs, (296.0, 343.0, HOT), ("23 °C", "70 °C", "95 °C")):
    for n in ("paper", "developers"):
        ax.semilogx(p, M.LAWS[n](T, p * 1e3, 0.0), color=COLOUR[n], lw=2, label=LONG[n])
    m = markers[markers.T_K == T]
    if len(m):
        ax.plot(m.p_CO2_kPa, m.q_CO2_mol_kg, "ko", ms=4, label="measured (Gebald et al. 2014)")
    if T == 296.0:
        ax.plot(g14.p_CO2_kPa, g14.q_dry_296K, "ko", ms=4)
    ax.axvline(5, color="0.4", ls=":")
    ax.set(xlabel="CO2 pressure (kPa)", title=f"{name}, dry")
axs[2].set_facecolor("0.9")
axs[2].text(0.035, 2.2, "above 70 °C:\nboth extrapolated,\nno measured points here", fontsize=9, va="top")
axs[2].annotate(f"× {B['c2_ratio']:.1f}\nat 50 mbar", (5, M.DEVELOPERS(HOT, 5e3, 0.0)), (12, 1.35), fontsize=10)
axs[0].set_ylabel("CO2 loading (mol/kg)")
axs[0].legend(fontsize=8, loc="lower right")
_r70 = M.DEVELOPERS(343.0, 5e3, 0.0) / M.PAPER(343.0, 5e3, 0.0)
fig.suptitle(f"Two printed isotherms of one sorbent: {100 * (_r70 - 1):.0f} % apart at 70 °C, a factor of {B['c2_ratio']:.0f} at 95 °C (at 50 mbar)")
fig.tight_layout()
plt.show()
say("**The second isotherm.** The constants that the developers printed return the four loadings drawn in their Fig. 4 within <<a:.3f>> mol/kg, so they are read as meant. "
    "At 95 °C and 50 mbar of CO2 the dry sorbent holds <<d:.3f>> mol/kg by their isotherm and <<p:.3f>> by the paper's, <<r:.1f>> times as much (<<e:.1f>> times when "
    "both are scaled in proportion to the amine content instead of by the developers' factor): about eight times. Both numbers are extrapolations. "
    "Both isotherms were fitted to the dry isotherms of Gebald et al. (2014). At 70 °C, the highest measured temperature, the paper's isotherm follows the <<n70:d>> digitised points between <<p0:.0f>> and "
    "<<p1:.0f>> kPa to <<a70:.2f>> mol/kg (rms), and the developers' lies above <<k70>> of them, by <<d70:.2f>> mol/kg (rms). At 23 °C the developers' isotherm is the closer one (<<d23:.2f>> against <<a23:.2f>> mol/kg), "
    "and at the CO2 pressure of air it is low by <<ld:.2f>> mol/kg against <<lp:.2f>> for the paper's. In the figure the dotted line marks 50 mbar.",
    a=up(B["c2_fig4_gap"], 3), d=M.DEVELOPERS(HOT, 5e3, 0.0), p=M.PAPER(HOT, 5e3, 0.0), r=B["c2_ratio"], e=B["c2_ratio_equal"],
    n70=len(DRYPTS[343.0][0]), p0=DRYPTS[343.0][0].min(), p1=DRYPTS[343.0][0].max(), a70=B["dry_rms_70_paper"], d70=B["dry_rms_70_developers"],
    k70="all" if (dry_error(M.DEVELOPERS, 343.0) > 0).all() else int((dry_error(M.DEVELOPERS, 343.0) > 0).sum()), d23=B["dry_rms_23_developers"], a23=B["dry_rms_23_paper"], ld=B["dry_low_air_developers"], lp=B["dry_low_air_paper"])

# %% [markdown]
# ### R2. The paper's comparison in its own terms
#
# The paper compares the cycle without steam with that at the largest flow, each at its best desorption time.

# %%
for f, k in ((LOW, "small"), (FULL, "large")):
    r = ratio("main", "paper", f)
    B[f"c4_{k}_co2"], B[f"c4_{k}_heat"] = r["co2"], r["heat"]
B["c4_large_less"] = 100 * (1 - 1 / B["c4_large_co2"])
B["c4_large_heat_less"] = 100 * (1 - 1 / B["c4_large_heat"])
B["small_gain_pct"] = 100 * (B["c4_small_co2"] - 1)
_d = drawn[drawn.figure == "6b"].set_index("F_s_cm3_s")
say("With the paper's isotherm the page finds <<a:.1f>> % less CO2 per hour and <<b:.1f>> % less heat per kg without steam than with the largest flow; the paper prints 9 % and 70 % (p. 1194). "
    "The smallest flow is the other end of the comparison: it adds <<c:.1f>> % CO2 per hour and takes <<d:.2f>> times the heat per kg (from the drawn tops: <<e:.1f>> % and <<g:.2f>> times). "
    "More than half of the gain that the largest flow brings in this simulation comes with the smallest one, and most of the added heat with the larger ones.",
    a=B["c4_large_less"], b=B["c4_large_heat_less"], c=B["small_gain_pct"], d=B["c4_small_heat"],
    e=100 * (_d["production_1e-5_kg_h"][5] / _d["production_1e-5_kg_h"][0] - 1), g=_d.heat_MJ_kg[5] / _d.heat_MJ_kg[0])


def stirred_gap(law, flow, cells=1):
    """CO2 per hour of a bed of ``cells`` cells over that of the resolved bed, minus 1."""
    study = {1: "stirred", 20: "main"}[cells]
    return peak(study, law, flow, cells=(cells,))["co2"] / peak("main", law, flow)["co2"] - 1


B["c5_paper_none"], B["c5_developers_none"] = -stirred_gap("paper", 0.0), -stirred_gap("developers", 0.0)
B["c5_developers_steam"], B["c5_paper_steam"] = -stirred_gap("developers", LOW), -stirred_gap("paper", LOW)
say("**Does the length of the bed matter?** It is 1 cm. One stirred cell in its place gives <<a:.1f>> % less CO2 per hour without steam for the paper's isotherm and <<b:.1f>> % for the developers'. "
    "The page had set 3 % as the limit for \"the same\": the first is inside it, the second is not. With the smallest steam flow the stirred cell is <<c:.1f>> % low for the paper's isotherm and <<d:.0f>> % for the developers'.",
    a=100 * B["c5_paper_none"], b=100 * B["c5_developers_none"], c=100 * B["c5_paper_steam"], d=100 * B["c5_developers_steam"])
MIXED = {n: ratio("stirred", n, cells=(1,)) for n in NAMES}
B |= {"mixed_paper_pct": 100 * (MIXED["paper"]["co2"] - 1), "mixed_dev_co2": MIXED["developers"]["co2"], "mixed_dev_heat": MIXED["developers"]["heat"], "mixed_dev_bare": MIXED["developers"]["bare"],
      "mixed_A_co2": MIXED["rival A"]["co2"], "mixed_B_co2": MIXED["rival B"]["co2"]}
D_HOT = 0.202e-4 * 1.013e5 / 5e3 * (HOT / 307) ** 1.5          # m2/s, CO2 in steam (Wurzbacher et al. 2016, p. 1332 and Eq. 11)
U_LOW = LOW * M.R * HOT / 5e3 / one.area                       # m/s, superficial, smallest steam flow
say("**Is the gas mixed along the bed?** The paper assumes that axial dispersion is negligible (p. 1185), and the cycles of this page follow it. But at 50 mbar and 95 °C CO2 diffuses in steam at about <<d:.1e>> m²/s "
    "(0.202 cm²/s at 1 atm and 307 K, scaled with pressure and temperature as in Eq. 11 of Wurzbacher et al. 2016, p. 1332). For the smallest steam flow and a bed of 1 cm the Péclet number $uL/D$ is then about <<pe:.3f>>, "
    "so the gas in the hot step should be mixed, and one stirred cell is the better picture there. It gives <<a:.2f>>, <<b:.2f>>, <<c:.2f>> and <<e:.2f>> times the CO2 per hour and <<f:.2f>>, <<g:.2f>>, <<h:.2f>> and <<k:.2f>> times "
    "the heat per kg for the paper's isotherm, the developers', rival A and rival B. The order of the isotherms stays; the gains are smaller than in the tables below, which leave this mixing out. "
    "Without the heat of the wall metal the developers' isotherm then takes <<w:.2f>> times the heat per kg. This is an estimate: no cycle with diffusion is run on this page. Wurzbacher et al. (2016, p. 1335) write of their modelled bed that \"mass transfer by diffusion is fast in relation to the overall heating and desorption process\".",
    d=D_HOT, pe=U_LOW * one.L / D_HOT, w=B["mixed_dev_bare"], **dict(zip("abce", (MIXED[n]["co2"] for n in NAMES))), **dict(zip("fghk", (MIXED[n]["heat"] for n in NAMES))))

# %% [markdown]
# ### R5. The same cycle with the other isotherms
#
# This is the main result. Only the isotherm and its hot uptake rate change; bed, heater, times and flows stay those of the paper, and each point has its own best
# desorption time. Mixing along the bed is left out here (see the end of R2).

# %%
FLOWS = np.array([0, 0.2, 0.4, 0.7, 1.0]) * FULL
fig, axs = plt.subplots(2, 4, figsize=(13, 6.4), sharex=True, sharey="row")
for j, n in enumerate(NAMES):
    P = [peak("main", n, f) for f in FLOWS]
    y1, y2 = [1e5 * q["co2"] for q in P], [q["heat"] / 1e6 for q in P]
    axs[0, j].plot(1e6 * FLOWS, y1, "o-", color=COLOUR[n], label="computed")
    axs[1, j].plot(1e6 * FLOWS, y2, "o-", color=COLOUR[n], label="computed")
    if n == "paper":
        axs[0, j].plot(0.356 * _d.index, _d["production_1e-5_kg_h"], "kx", ms=8, label="drawn in Fig. 6b")
        axs[1, j].plot(0.356 * _d.index, _d.heat_MJ_kg, "kx", ms=8, label="drawn in Fig. 6b")
        axs[0, j].legend(fontsize=8, loc="lower right")
    for ax, y in ((axs[0, j], y1), (axs[1, j], y2)):
        ax.axhline(y[0], color="0.5", ls=":", lw=1)
        ax.annotate(f"× {y[1] / y[0]:.2f}", (1.78, y[1]), (2.6, y[1] - 0.12 * (axs[0, 0] is ax or ax in axs[0]) * 2.5 - 3 * (ax in axs[1])),
                    fontsize=11, weight="bold", color=COLOUR[n])
    axs[0, j].set_title({"paper": "the paper's isotherm", "developers": "the developers' isotherm",
                         "rival A": "rival A\n(the page's own combination)", "rival B": "rival B\n(the page's own combination)"}[n], fontsize=10)
    axs[1, j].set_xlabel("steam flow (µmol/s)")
axs[0, 0].set(ylabel="CO2 per hour (1e-5 kg/h)", ylim=(0, 3.1))
axs[1, 0].set(ylabel="heat per kg CO2 (MJ/kg)", ylim=(0, None))
fig.suptitle("What a little steam brings depends on the hot isotherm (95 °C, 50 mbar, no mixing along the bed; bold: smallest flow over none)")
fig.tight_layout()
plt.show()

# %%
CASES = [("main", n) for n in NAMES] + [("one change", "developers"), ("fast", "paper")]
TEXT = {("one change", "developers"): "developers' isotherm, paper's rate 2e-4 1/s", ("fast", "paper"): "paper's isotherm, hot rate 2e-3 1/s"}
print("with steam over without                          smallest flow (1.78e-6 mol/s)       largest flow (8.9e-6 mol/s)")
print("                                                 CO2/h  heat/kg  without wall        CO2/h  heat/kg  without wall")
for s, n in CASES:
    a, b = ratio(s, n, LOW), ratio(s, n, FULL)
    print(f"{TEXT.get((s, n), LONG[n]):<48} {a['co2']:5.2f} {a['heat']:8.2f} {a['bare']:10.2f}      {b['co2']:12.2f} {b['heat']:8.2f} {b['bare']:10.2f}")
R = {n: ratio("main", n) for n in NAMES}
B["c12_A_heat_slow"], B["c12_B_heat_slow"] = (ratio("hot rate", n, cells=(10,), k_hot_1_s=2e-4)["heat"] for n in ("rival A", "rival B"))
ONE = ratio("one change", "developers")
B |= {"c11_co2": R["developers"]["co2"], "c11_heat": R["developers"]["heat"], "c11_one_change_co2": ONE["co2"], "c11_one_change_heat": ONE["heat"],
      "c13_developers": R["developers"]["bare"], "c13_paper": R["paper"]["bare"]}
for n, k in (("rival A", "A"), ("rival B", "B")):
    B |= {f"c12_{k}_co2": R[n]["co2"], f"c12_{k}_heat": R[n]["heat"], f"c13_{k}": R[n]["bare"]}
say("**The headline.** With the developers' isotherm the smallest steam flow gives <<a:.2f>> times the CO2 per hour for <<b:.2f>> times the heat per kg. If only the isotherm changes and the paper's uptake rate stays, "
    "it is <<c:.2f>> times the CO2 for <<d:.2f>> times the heat per kg. The two rivals share the developers' dry isotherm but keep more CO2 when water is present: <<e:.2f>> and <<f:.2f>> times the CO2 for <<g:.2f>> and "
    "<<h:.2f>> times the heat per kg. Without steam the developers' isotherm and rival B give about half the CO2 per hour of the paper's isotherm or less (<<p0:.2f>>, <<p1:.2f>> and <<p2:.2f>>e-5 kg/h; rival A <<p3:.2f>>), "
    "because more stays on the sorbent. With steam part of that comes off. "
    "With the hot rate of 2e-3 1/s for the paper's isotherm too, its gain is <<f1:.2f>> times and its heat per kg <<f2:.2f>> times, not <<f3:.2f>>. The hot rate of the rivals matters for their heat: with 2e-4 1/s instead of 2e-3 the heat per kg with steam is <<q1:.2f>> and <<q2:.2f>> times that without (table below).",
    a=B["c11_co2"], b=B["c11_heat"], c=B["c11_one_change_co2"], d=B["c11_one_change_heat"], e=B["c12_A_co2"], f=B["c12_B_co2"], g=B["c12_A_heat"], h=B["c12_B_heat"],
    p0=1e5 * peak("main", "developers", 0.0)["co2"], p1=1e5 * peak("main", "rival B", 0.0)["co2"], p2=1e5 * peak("main", "paper", 0.0)["co2"], p3=1e5 * peak("main", "rival A", 0.0)["co2"],
    q1=B["c12_A_heat_slow"], q2=B["c12_B_heat_slow"], f1=ratio("fast", "paper")["co2"], f2=ratio("fast", "paper")["heat"], f3=ratio("main", "paper")["heat"])
say("**The metal of the wall.** The wall can store <<w:.1f>> J/K, the dry sorbent <<s:.1f>> J/K. Part of the heat per kg is therefore a fixed amount per cycle, and more CO2 per cycle dilutes it. Without the heat that the "
    "wall takes up the ratios of the heat are <<a:.2f>> for the developers' isotherm, <<b:.2f>> and <<c:.2f>> for the rivals and <<d:.2f>> for the paper's: a plant with little metal gains less in heat.",
    w=one.wall_capacity, s=one.C_s * one.mass, a=B["c13_developers"], b=B["c13_A"], c=B["c13_B"], d=B["c13_paper"])
HADS = {n: (ratio("heat of adsorption", n, cells=(10,)), ratio("main", n, cells=(10,))) for n in ("developers", "paper")}
say("**The heat of adsorption.** The heat balance uses the heats of the paper (-57 kJ/mol for CO2) for every isotherm. With -90 kJ/mol for the developers' isotherm the smallest flow gives <<a:.2f>> times the CO2 and "
    "<<b:.2f>> times the heat per kg, instead of <<c:.2f>> and <<d:.2f>>. With -200 kJ/mol for the paper's isotherm it gives <<e:.2f>> and <<f:.2f>> instead of <<g:.2f>> and <<h:.2f>> (10 cells).",
    a=HADS["developers"][0]["co2"], b=HADS["developers"][0]["heat"], c=HADS["developers"][1]["co2"], d=HADS["developers"][1]["heat"],
    e=HADS["paper"][0]["co2"], f=HADS["paper"][0]["heat"], g=HADS["paper"][1]["co2"], h=HADS["paper"][1]["heat"])

# %%
# Do the ratios stand at other vacuum levels, times, heaters and hot rates? (10 cells, so slightly lower for the developers' isotherm)
VAC = {n: [ratio("other vacuum", n, cells=(10,), p_L_mbar=q) for q in (30, 100, 200)] for n in NAMES}
VAC = {n: [v[0], ratio("main", n, cells=(10,)), *v[1:]] for n, v in VAC.items()}
T1 = {n: shorter(n) for n in NAMES}
HEATER = {n: [ratio("bed heater", n, cells=(10,), h_L_W_m2_K=h) for h in (2.1, 3.9)] for n in NAMES}
KHOT = {n: [ratio("hot rate", n, cells=(10,), k_hot_1_s=k) for k in (2e-4, 5e-4, 1e-2)] for n in NAMES[1:]}
print("smallest flow over none:   CO2 per hour (heat per kg)")
print("                        30 mbar       50 mbar       100 mbar      200 mbar     t1 chosen too   h_L 2.1       h_L 3.9")
for n in NAMES:
    print(f"{LONG[n]:<23} " + "  ".join(f"{v['co2']:.2f} ({v['heat']:.2f})" for v in VAC[n]) + f"      {T1[n]:.2f}       "
          + "  ".join(f"{v['co2']:.2f} ({v['heat']:.2f})" for v in HEATER[n]))
print("hot rate (1/s)          2e-4          5e-4          1e-2")
for n in NAMES[1:]:
    print(f"{LONG[n]:<23} " + "  ".join(f"{v['co2']:.2f} ({v['heat']:.2f})" for v in KHOT[n]))
_am = ratio("amine scale 4.2/3.4", "developers", cells=(10,))
B |= {"c14_paper": T1["paper"], "c14_developers": T1["developers"], "c14_A": T1["rival A"], "c14_B": T1["rival B"],
      "vacuum_developers_min": min(v["co2"] for v in VAC["developers"]), "vacuum_paper_max": max(v["co2"] for v in VAC["paper"][:3])}
_cols = list(zip(*([x["co2"] for x in VAC[n] + HEATER[n]] + [T1[n]] for n in NAMES)))
assert all(max(v) == v[1] for v in _cols) and [v.index(min(v)) for v in _cols] == [0, 0, 0, 3, 0, 0, 0]
say("The developers' isotherm gains most from steam in every column of this table, and the paper's least except at 200 mbar, where rival B gains less (<<r:.2f>> times). "
    "The size changes: with the developers' isotherm the gain runs from <<a:.2f>> times at 30 mbar to <<b:.2f>> times at 200 mbar, with the paper's from <<c:.2f>> to "
    "<<d:.2f>>. With the two printed isotherms a weaker vacuum makes steam more valuable, in line with the paper's remark on weak vacuum; with rival B it does not. When the adsorption time is chosen too (the best of 4000, 6000, 8000 and 10,500 s), the gains are <<e:.2f>>, <<f:.2f>>, "
    "<<g:.2f>> and <<h:.2f>> times in the order of the table. Scaling the developers' isotherm by the ratio of the amine contents (1.235) instead of 1.18 gives <<i:.2f>> times.",
    r=VAC["rival B"][3]["co2"],
    a=VAC["developers"][0]["co2"], b=VAC["developers"][3]["co2"], c=VAC["paper"][0]["co2"], d=VAC["paper"][3]["co2"],
    e=T1["paper"], f=T1["developers"], g=T1["rival A"], h=T1["rival B"], i=_am["co2"])

# %% [markdown]
# ### R3. A dry heating run speaks for the developers' isotherm if its start loading is that of a sample; the loadings at 70 °C speak for the paper's
#
# Wurzbacher et al. (2016) heated a square bed (72 x 72 mm) from its walls at 62 mbar and measured the temperature of the wall and
# of the bed centre: once without CO2 (inert), once loaded from dry air. CO2 that leaves takes up heat, so the centre lags. The amount
# that left was not measured. The authors modelled the run with their isotherm at equilibrium: the loading of the centre goes from about 0.95 through 1.3 to
# 0.82 mol/kg (Fig. 4a), and they call the agreement of the temperatures "very good for M1 and M2" (p. 1335), M1 being the inert and M2 the dry
# run. They also state that a variation of the capacity of ±20 % "has practically no influence on the modeled temperature evolution in the
# reactor" (p. 1332). The page repeats the step with both isotherms and adds a balance that needs no isotherm.

# %%
B["c6_cp"] = CP
REL = [M.net_release(AREA["dry"], CP, c) for c in C_ADS.values()]
B["c7_low"], B["c7_mid"], B["c7_high"] = REL


def shifted(minutes=0.0, kelvin=0.0, cp=1.0):
    """Net release when the dry clock, the start temperature or the heat capacity is a little wrong."""
    t, T = CURVE["dry"]
    rise = M.T_END - M.T_START + kelvin
    return M.net_release(M.area_between(*CURVE["wall"], t + minutes, T), CP * cp, C_ADS["42.46"], rise=rise)


say("**Balance.** For a square bed heated from its walls the area between the wall and the centre curve gives the heat taken up per kg, whatever the rate, if the heat sink is uniform over the section (an estimate where it is not). "
    "The inert run gives a heat capacity of <<cp:.0f>> J/kg/K; the authors fitted 2070. The dry run then gives a net release of <<a:.2f>>, <<b:.2f>> or <<c:.2f>> mol/kg, for a heat capacity of the adsorbed CO2 of "
    "88 (Wurzbacher et al.), 42.46 (the paper) or 0 J/mol/K. The sorbent of this batch held 0.94 mol/kg, measured on a sample of 1 g at 23 °C and 0.4 mbar (supporting information, Table S3), not on the bed that was heated. So <<d:.1f>> to <<e:.1f>> mol/kg stay on it at 92 °C and about 60 mbar. "
    "Hidden errors are of the same size as the result: one minute of the clock is <<m:.2f>> mol/kg, 5 % of the heat capacity <<h:.2f>>, 1 K of the start temperature <<k:.2f>>.",
    cp=CP, a=REL[0], b=REL[1], c=REL[2], d=0.94 - REL[2], e=0.94 - REL[0], m=abs(shifted(1.0) - shifted()), h=abs(shifted(cp=1.05) - shifted()), k=abs(shifted(kelvin=1.0) - shifted()))

# %%
B["c8_developers"] = DRY["developers", 2e-3, 0.94]["rms"]
_ks = [8e-5, 1.1e-4, 1.5e-4, 2e-4]                            # the scan table has its lowest value at 1e-4
_sc = SCAN[(SCAN.law == "paper") & np.isclose(SCAN.start_mol_kg, 0.94)].sort_values("k_1_s")
assert 0 < int(np.argmin(_sc.rms_K)) < len(_sc) - 1
_v = np.array([DRY["paper", k, 0.94]["rms"] for k in _ks])
_j = int(np.argmin(_v))
assert 0 < _j < len(_ks) - 1
_x = np.log(_ks[_j - 1:_j + 2])
_k_best = float(np.exp(M._parabola(_x, _v[_j - 1:_j + 2])))
B["c8_paper_best"] = float(M._parabola(_x, _v[_j - 1:_j + 2], np.log(_k_best)))
B["c8_paper_free"] = DRY["paper", 2e-2, 0.34]["rms"]
_free = {n: SCAN[SCAN.law == n].sort_values("rms_K").iloc[0] for n in ("paper", "developers")}
_same = {n: SCAN[(SCAN.law == n) & np.isclose(SCAN.k_1_s, 2e-3)].sort_values("rms_K").iloc[0] for n in ("paper", "developers")}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
tm = np.arange(len(_T)) * 0.5
ax = axs[0]
ax.plot(*CURVE["wall"], color="0.6", label="wall, measured")
ax.plot(*CURVE["inert"], "s", ms=3, color="0.4", label="centre, inert, measured")
ax.plot(*CURVE["dry"], "ko", ms=3, label="centre, dry, measured")
ax.plot(tm, INERT["T"] - 273.15, color="0.4", lw=1)
ax.plot(tm, DRY["developers", 2e-3, 0.94]["T"] - 273.15, color="C1", label="the developers' isotherm, start 0.94 mol/kg (sample)")
ax.plot(tm, DRY["paper", 1.1e-4, 0.94]["T"] - 273.15, color="C0", label="the paper's isotherm, start 0.94 (sample), best rate")
ax.set(xlabel="time (min)", ylabel="temperature (°C)", title="Dry heating run at 62 mbar")
ax.legend(fontsize=8)
ax = axs[1]
s = CURVE["dry"][0]
for r, c, ls, lab in ((("developers", 2e-3, 0.94), "C1", "-", "developers', start 0.94 (sample), 2e-3 1/s"),
                      (("paper", 1.1e-4, 0.94), "C0", "-", "paper's, start 0.94 (sample), 1.1e-4 1/s"),
                      (("paper", 2e-2, 0.34), "C0", "--", "paper's, start 0.34 (free), 2e-2 1/s")):
    ax.plot(s, np.interp(s, tm, DRY[r]["T"] - 273.15) - np.interp(s, *CURVE["dry"]), c + ls, label=lab)
ax.axhspan(-0.4, 0.4, color="0.85", zorder=0, label="reading error of the curve")
ax.axvspan(0, 30, color="0.93", zorder=0, hatch="//", label="first 30 min: left out of the score")
ax.set(xlabel="time (min)", ylabel="computed minus measured (K)", title="Difference at the bed centre", ylim=(-6, 6))
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
_m = np.arange(0.0, CURVE["dry"][0].max() + 1.0)
_ahead = np.interp(_m, *CURVE["dry"]) - np.interp(_m, *CURVE["inert"])
_mod = {k: (DRY[k]["T"] - INERT["T"]).max() for k in (("developers", 2e-3, 0.94), ("paper", 1.1e-4, 0.94))}
B["c8_developers_whole"], B["c8_paper_whole"] = DRY["developers", 2e-3, 0.94]["whole"], DRY["paper", 1.1e-4, 0.94]["whole"]
B["c8_developers_k2e4"], B["c8_paper_k2e4"] = DRY["developers", 2e-4, 0.94]["rms"], DRY["paper", 2e-4, 0.94]["rms"]
say("**Simulated run.** The first 30 min are left out of this score: there the loaded centre warms faster than the inert one, by up to <<ah:.1f>> K at <<at:.0f>> min. The authors explain this by \"a combination of fast diffusion and re-adsorption\" "
    "(pp. 1334 and 1335), and the model follows it only in part (up to <<md:.1f>> K ahead of the inert run with the developers' isotherm, <<mp:.1f>> K with the paper's). Over the whole run the two isotherms miss by <<w1:.1f>> K "
    "(developers', 2e-3 1/s) and <<w2:.1f>> K (paper's, best rate). "
    "With the start held at 0.94 mol/kg, as measured on a sample, the developers' isotherm follows the dry curve to <<a:.2f>> K (rms after 30 min) at 2e-3 1/s and releases <<ra:.2f>> mol/kg. "
    "The paper's isotherm reaches <<b:.2f>> K at its best rate, <<k:.1e>> 1/s, where it releases <<rb:.2f>> mol/kg (run at 1.1e-4 1/s), and <<c:.2f>> K at its own 2e-4 1/s. With the paper's rate of 2e-4 1/s for both, the order reverses: <<c2:.2f>> K for the developers' isotherm "
    "against <<c:.2f>> K for the paper's. R7 shows that the hot rate is above 2e-4 1/s, so the comparison at 2e-3 1/s counts more; that is an argument, not a measurement of this run. The inert run alone, with nothing to choose, has <<i:.2f>> K. "
    "**The start loading carries this conclusion.** With a free start and a rate a hundred times the paper's (start 0.34 mol/kg, 2e-2 1/s) the paper's isotherm fits better than the developers', to <<d:.2f>> K. "
    "In the stored scan over starts from 0.28 to 1.12 mol/kg and rates from 5e-5 to 2e-2 1/s the best values are <<e:.2f>> K for the paper's isotherm (start <<e1:.2f>>, <<e2:.0e>> 1/s) and <<f:.2f>> K for the developers' (start "
    "<<f1:.2f>>, <<f2:.0e>> 1/s); at 2e-3 1/s they are <<g:.2f>> and <<h:.2f>> K. The authors describe one filling of the reactor (85.9 g) but do not say that all runs used it. "
    "The dry run was loaded for 18 h, until the outlet CO2 was within 15 ppm of the inlet (p. 1331): this supports a held start loading, which was itself measured on a sample of 1 g at 23 °C. The run is dry, so it says nothing about what water does.",
    ah=_ahead.max(), at=_m[_ahead.argmax()], md=_mod["developers", 2e-3, 0.94], mp=_mod["paper", 1.1e-4, 0.94], w1=B["c8_developers_whole"], w2=B["c8_paper_whole"], c2=B["c8_developers_k2e4"],
    a=B["c8_developers"], ra=DRY["developers", 2e-3, 0.94]["released"], b=B["c8_paper_best"], k=_k_best, rb=DRY["paper", 1.1e-4, 0.94]["released"], c=B["c8_paper_k2e4"], i=INERT["rms"], d=B["c8_paper_free"],
    e=_free["paper"].rms_K, e1=_free["paper"].start_mol_kg, e2=_free["paper"].k_1_s, f=_free["developers"].rms_K, f1=_free["developers"].start_mol_kg, f2=_free["developers"].k_1_s,
    g=_same["paper"].rms_K, h=_same["developers"].rms_K)

# %% [markdown]
# ### R4. The humid data up to 50 °C and the humid cycles do not decide

# %%
for n in NAMES:
    k = TAG[n]
    B[f"humid_rms_{k}"], B[f"c9_rms_{k}"] = humid_rms(M.LAWS[n]), lab_rms(n)
print("                         rms, 8 humid loadings   rms, 11 closed cycles (mol/kg), bed-to-wall coefficient      cycle at 20 °C, 40 %")
print("                         (mol/kg, 23 and 50 °C)   3        6.1 (CHOSEN)   12       18.3 W/m2/K                 (measured 0.44 mol/kg)")
for n in NAMES:
    print(f"{LONG[n]:<24} {B[f'humid_rms_{TAG[n]}']:12.3f}          " + "    ".join(f"{lab_rms(n, h):.3f}" for h in (3, 6.1, 12, 18.3))
          + f"  {LAB_LIVE[n]:24.2f}")
_g = lambda n, T: LAB[(LAB.law == n) & (LAB.h_L_W_m2_K == 6.1) & (LAB.cells == 8) & (LAB.T_ads_C == T)].released_mol_kg     # noqa: E731
_w10 = w12[w12.T_ads_C == 10].dq_CO2_mol_kg
say("**Closed cycles.** Wurzbacher et al. (2012) ran the cycle without steam on 10 g of sorbent at eleven combinations of temperature and humidity and measured the CO2 that came off. The bed-to-wall coefficient of that bed is not in the article (its supporting information was not seen); the page CHOSE 6.1 W/m²/K. "
    "With it rival B misses the eleven amounts by <<b:.3f>> mol/kg (rms), the paper's isotherm by <<p:.3f>>, the developers' by <<d:.3f>> and rival A by <<a:.3f>>; the measured amounts run from <<m0:.2f>> to <<m1:.2f>> mol/kg. "
    "The order of the printed two depends on the CHOSEN coefficient: at 3 W/m²/K the developers' isotherm is closer than the paper's (<<d3:.3f>> against <<p3:.3f>>), at 12 it is not (<<d12:.3f>> against <<p12:.3f>>). "
    "Twice the cells move these four numbers by at most <<gg:.3f>> mol/kg. At 10 °C the developers' isotherm gives <<c0:.2f>> to <<c1:.2f>> against a measured <<w0:.2f>> to <<w1:.2f>> mol/kg. All four are taken in proportion to the amine content.",
    gg=up(max(abs(lab_rms(n, cells=16) - lab_rms(n)) for n in NAMES), 3), b=B["c9_rms_rivalB"], p=B["c9_rms_paper"], d=B["c9_rms_developers"], a=B["c9_rms_rivalA"], m0=w12.dq_CO2_mol_kg.min(), m1=w12.dq_CO2_mol_kg.max(),
    d3=lab_rms("developers", 3), p3=lab_rms("paper", 3), d12=lab_rms("developers", 12), p12=lab_rms("paper", 12),
    c0=_g("developers", 10).min(), c1=_g("developers", 10).max(), w0=_w10.min(), w1=_w10.max())
_w2012 = w12[(w12.T_ads_C == 20) & (w12.RH_pct == 40)].dq_CO2_mol_kg.iloc[0]
say("**A purge, measured.** The same paper gives one comparison with dilution. At 20 °C and 40 % humidity the sorbent took up 0.94 mol/kg in 10 h after it had been desorbed with a nitrogen purge, against <<a:.2f>> mol/kg in 5 h in the closed cycle "
    "(p. 9193, Fig. 1b). The authors write that \"desorption under TVS conditions ... is known to yield lower capacities than desorption under inert purge gas\". They cite their work on an amine on silica gel for this, and give it as one of two reasons why their amine efficiencies are lower than reported elsewhere. "
    "How much a small steam flow brings does not follow: the adsorption times differ, and the conditions of the purge are not in the article.", a=_w2012)
say("**Humid loadings.** On the eight loadings of Gebald et al. (2014) measured with water, at 296 and 323 K, the paper's isotherm is the closest (<<p:.3f>> mol/kg rms) and the developers' factor for water the farthest (<<d:.3f>>); "
    "the rivals have <<a:.3f>> and <<b:.3f>>. The paper's constants for water were fitted to these data, and so were those of the rivals. None of the loadings is above 50 °C.",
    p=B["humid_rms_paper"], d=B["humid_rms_developers"], a=B["humid_rms_rivalA"], b=B["humid_rms_rivalB"])
say("**Other humid runs.** The humid heating run of Wurzbacher et al. (2016, run M3) also gives temperatures only, and the page does not score it. The developers write of it: \"For M3, the temperature level of the plateau is precisely predicted, but towards the end of the process, the modeled temperature is "
    "overestimated presumably due to the inaccuracy of the binary adsorption capacities and neglected kinetics\" (p. 1335). The 0.9 mol/kg per cycle over 100 cycles of Gebald et al. (2013) belong to another amine and to a cycle without a purge. What run M3 says about the two isotherms was not tested here.")

# %% [markdown]
# ### R6. A test on the bed itself
#
# The question is what the hot, humid bed still gives up when the gas is diluted. A bed can be asked directly: hold the hot step until no more CO2 comes, then open the smallest steam flow for
# an hour. In the simulated test the bed first runs its cycle without steam to a steady state (one hour of desorption), then stays hot for two more hours, then gets steam for one hour.

# %%
EXTRA = [test_reading(i) for i in range(5)]
GAIN = [gain10(n, k) for n, k in TEST_RUNS]
STILL = TEST["without"] / TEST["before"]
B["c10_largest_gap"] = max(abs(e[0] - g) for e, g in zip(EXTRA, GAIN))
B["c10_wrong_reading"] = EXTRA[0][1]
B["c10_paper"], B["c10_developers"] = EXTRA[0][0], EXTRA[4][0]
B["c10_still"] = STILL[0]
print("isotherm and hot rate              CO2 before   hour with steam   same hour without   extra fraction   gain of the cycle")
print("                                    (mol/kg)      (mol/kg)          (mol/kg)")
for (n, k), a, b, c, e, g in zip(TEST_RUNS, TEST["before"], TEST["with_steam"], TEST["without"], EXTRA, GAIN):
    print(f"{LONG[n]:<24} {k:g}  {a:9.3f} {b:15.3f} {c:18.3f} {e[0]:18.3f} {g:16.3f}")


def others(name):
    t = TESTS[TESTS.bed == name]
    e = (t.with_steam_mol_kg - t.without_mol_kg) / t.before_mol_kg
    return e.to_numpy(), t.gain.to_numpy()


OTHER = [b for b in TESTS.bed.unique() if not b.startswith(("page", "leak", "steam for", "adsorption"))]
PERIODS = [("steam for 0.5 h", 0.5), ("page", 1.0), ("steam for 2 h", 2.0), ("steam for 4 h", 4.0)]
SHORT = ("adsorption 4000 s", "adsorption 8000 s")
print("variants of the test: extra fraction and gain of the cycle, for the five cases of the table above")
for b in [p for p, _ in PERIODS if p != "page"] + list(SHORT):
    e, g = others(b)
    print(f"  {b:<20} extra fraction " + " ".join(f"{x:6.3f}" for x in e) + "   gain " + " ".join(f"{x:6.3f}" for x in g))
fig, ax = plt.subplots(figsize=(6.6, 4.8))
ax.plot([0, 1.35], [0, 1.35], color="0.6", ls=":")
MARK = dict(zip(OTHER, "s^Dvph"))
for i, (n, k) in enumerate(TEST_RUNS):
    ax.plot(GAIN[i], EXTRA[i][0], "o", ms=10, color=COLOUR[n], mfc="none" if k == 2e-3 and n == "paper" else COLOUR[n], label=f"{LONG[n]}, {k:g} 1/s")
    for b in OTHER:
        e, g = others(b)
        ax.plot(g[i], e[i], MARK[b], ms=5, color=COLOUR[n], alpha=0.55)
for b in OTHER:
    ax.plot([], [], MARK[b], color="0.4", ms=5, label=b)
ax.set(xlabel="gain in CO2 per hour of the cycle with steam", ylabel="extra CO2 in the test / CO2 before", title="The steam test against the gain of the cycle")
for b, mk in zip(SHORT, "*P"):
    e, g = others(b)
    for i, (n, k) in enumerate(TEST_RUNS):
        ax.plot(g[i], e[i], mk, ms=11 if mk == "*" else 8, color=COLOUR[n], mec="k", mew=0.6, label=b if i == 0 else None)
ax.legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
print("largest distance between the extra fraction and the gain, and the two values for the developers' isotherm:")
for b in OTHER:
    e, g = others(b)
    print(f"  {b:<45} {np.abs(e - g).max():6.3f}      {e[4]:.2f} and {g[4]:.2f}")
B["other_small_max"] = max(others(b)[0][:2].max() for b in OTHER)
B["other_large_min"] = min(others(b)[0][4] for b in OTHER)
TEST1 = M.steam_test([M.Case(M.LAWS[n], k_hot=k) for n, k in TEST_RUNS], n=1)      # one stirred cell
MIXED_TEST = [M.steam_test_extra(*(TEST1[k][i] for k in ("before", "with_steam", "without"))) for i in range(5)]
_leak, _ = others("leak: a tenth of the smallest flow")
B["leak_extra"] = _leak[4]
_e4, _g4 = others(SHORT[0])
_i4 = int(np.argmax(_e4 - _g4))
B["c10_short4000_extra"], B["c10_short4000_gain"] = _e4[_i4], _g4[_i4]
B["c10_dev_half_hour"], B["c10_dev_four_hours"] = others("steam for 0.5 h")[0][4], others("steam for 4 h")[0][4]
_e8, _g8 = others(SHORT[1])
_rng = lambda x: (min(x[2:4]), max(x[2:4]))      # noqa: E731  the two rivals
say("**What the test shows.** For the five cases the extra CO2, as a fraction of all that came before, lies within <<a:.2f>> of the gain in CO2 per hour of the cycle with the same flow: <<e0:.2f>> against <<g0:.2f>> for the paper's isotherm, "
    "<<e4:.2f>> against <<g4:.2f>> for the developers'. So the test separates a bed where steam brings much more CO2 from one where it brings little. In the <<no:d>> other sets of conditions of the figure the extra fraction is at most <<s:.2f>> with the paper's isotherm at either rate and "
    "at least <<l:.2f>> with the developers', and differs from the gain by up to <<om:.2f>>. All these beds are nearly saturated in the adsorption step (13,772 s or longer). "
    "With a shorter step the fraction lies far above the gain. The reason that fits the trend with the length of the step is that the bed takes up in one step only part of what the steam brought out; no other route tested it. "
    "With 8000 s the fraction is <<d8e:.2f>> against <<d8g:.2f>> for the developers' isotherm and <<r8a:.2f>> to <<r8b:.2f>> against <<r8c:.2f>> to <<r8d:.2f>> for the rivals, "
    "with 4000 s it is <<d4e:.2f>> against <<d4g:.2f>> and <<r4a:.2f>> to <<r4b:.2f>> against <<r4c:.2f>> to <<r4d:.2f>> (the figure shows 4000 s as stars and 8000 s as plus signs). Read it as large or small, not as the gain itself. It says nothing about the heat per kg. "
    "These numbers are for 10 cells; with 20 the extra fraction is <<f0:.2f>> and <<f4:.2f>> for the first and the last case and the largest distance from the gain <<fg:.2f>>. In one stirred cell, the better picture when the gas mixes along the bed (R2), the five fractions are " + ", ".join(f"{v:.2f}" for v in MIXED_TEST[:-1]) + f" and {MIXED_TEST[-1]:.2f}" + ", in the same order.",
    f0=others("page, 20 cells")[0][0], f4=others("page, 20 cells")[0][4], fg=np.abs(np.subtract(*others("page, 20 cells"))).max(),
    no=len(OTHER), om=up(max(np.abs(np.subtract(*others(b))).max() for b in OTHER), 2),
    a=up(B["c10_largest_gap"], 2), e0=EXTRA[0][0], g0=GAIN[0], e4=EXTRA[4][0], g4=GAIN[4], s=up(B["other_small_max"], 2), l=np.floor(100 * B["other_large_min"]) / 100,
    d8e=_e8[4], d8g=_g8[4], r8a=_rng(_e8)[0], r8b=_rng(_e8)[1], r8c=_rng(_g8)[0], r8d=_rng(_g8)[1],
    d4e=_e4[4], d4g=_g4[4], r4a=_rng(_e4)[0], r4b=_rng(_e4)[1], r4c=_rng(_g4)[0], r4d=_rng(_g4)[1])
_per = {b: others(b)[0] for b, _ in PERIODS}
say("**The hour is chosen.** With steam for 0.5, 1, 2 or 4 h the extra fraction of the developers' isotherm is <<d0:.2f>>, <<d1:.2f>>, <<d2:.2f>> and <<d3:.2f>> (the gain of its cycle is <<g:.2f>>), and that of the paper's isotherm lies between "
    "<<p0:.2f>> and <<p1:.2f>>. So the test ranks beds and does not measure the gain. Test and gain come from the same model: uneven steam, condensation in cold parts, dead volume and a pump that cannot hold the vacuum are in neither. "
    "The smallest flow is about <<m:.0f>> g of steam per hour and kg of sorbent.",
    d0=_per["steam for 0.5 h"][4], d1=_per["page"][4], d2=_per["steam for 2 h"][4], d3=_per["steam for 4 h"][4], g=GAIN[4],
    p0=min(v[:2].min() for v in _per.values()), p1=max(v[:2].max() for v in _per.values()), m=round(LOW * 18.015e-3 * 3600 / one.mass * 1e3, -1))
say("**Wait, or subtract.** With the paper's slow rate two hours of waiting do not stop the CO2: another <<w:.0f>> % of what had come before would leave in the next hour without steam. Counting everything that comes with the steam then reads <<x:.2f>> instead of <<y:.2f>>. "
    "So wait until the CO2 has stopped, or measure what still comes and subtract it (`steam_test_extra`). Check the bed for leaks first: a flow ten times smaller than the smallest steam flow (1.8e-7 mol/s) already brings out a fraction of <<k:.2f>> in "
    "an hour with the developers' isotherm, and a leak of air dilutes the gas as steam does. What the fraction does not see: a sorbent that holds CO2 which neither the vacuum nor this steam flow removes in an hour. ",
    w=100 * STILL[0], x=EXTRA[0][1], y=EXTRA[0][0], k=B["leak_extra"])

# %% [markdown]
# ### R7. Why a faster uptake rate when hot
#
# The paper fitted one rate, 2e-4 1/s, to a breakthrough curve of air at ambient temperature and uses it in every step.

# %%
B["c15_fraction"] = -np.expm1(-2e-4 * 3600)
say("Gebald et al. (2014, p. 2498) desorbed the same kind of sorbent for 60 min in nitrogen at 363 K and recovered 1.19 mol/kg, against 1.11 by volumetry. At 2e-4 1/s no more than a fraction <<a:.2f>> comes off in 60 min, <<b:.2f>> of the 1.11 mol/kg, "
    "even if the gas holds no CO2 at all. So the hot rate is higher than that. This is a lower bound, not a value: the 2e-3 1/s of the page is CHOSEN. Between 5e-4 and 1e-2 1/s the developers' isotherm gives <<c:.2f>> and <<d:.2f>> times the CO2 with the smallest flow (R5).",
    a=B["c15_fraction"], b=1.11 * B["c15_fraction"], c=KHOT["developers"][1]["co2"], d=KHOT["developers"][2]["co2"])

# %% [markdown]
# ## Validation
#
# The check values above compare every function with a second code. Here: the grid and the time steps for the ratios of the two printed isotherms,
# the balance of the cycle, and the rebuilt tops against the drawn ones (R1).

# %%
def grid(law, quantity, share=0.0, refine=1, cells=(5, 10, 20, 40)):
    """Ratio of the smallest steam flow over none at 8000 s of desorption, on several grids."""
    t = GRID[(GRID.law == law) & np.isclose(GRID.downwind_share, share) & np.isclose(GRID.refine, refine)]
    v = {n: t[t.cells == n].sort_values("steam_mol_s")[quantity].to_numpy() for n in cells}
    return {n: x[1] / x[0] for n, x in v.items()}


print("ratio smallest flow over none, 8000 s of desorption     5        10        20        40 cells   orders (three levels)   limit 10/20   limit 20/40")
ORDER, LIMIT_GAP = {}, {}
for n in ("paper", "developers"):
    for k, c in QUANT.items():
        v = grid(n, c)
        o = observed_orders(lambda m: v[m], (5, 10, 20, 40))["orders"]        # noqa: B023
        ORDER[n, k], LIMIT_GAP[n, k] = o, abs(M.limit(v[10], v[20]) / M.limit(v[20], v[40]) - 1)
        name = {"co2": "CO2 per hour", "heat": "heat per kg", "bare": "heat without wall"}[k]
        print(f"{LONG[n]:<24} {name:<20} " + " ".join(f"{v[m]:9.5f}" for m in v) + "       "
              + " ".join(f"{x:5.2f}" for x in o) + f"          {M.limit(v[10], v[20]):.4f}       {M.limit(v[20], v[40]):.4f}")
B["c16_order"] = ORDER["developers", "co2"][-1]
B["c16_limit_gap"] = max(LIMIT_GAP.values())


def time_gap(refine):
    """Largest relative change of production and heat between ``refine`` and four times the time steps."""
    a, b = (GRID[np.isclose(GRID.downwind_share, 0) & (GRID.cells == 10) & np.isclose(GRID.refine, r)] for r in (refine, 4))
    return {c: float(np.abs(a[c].to_numpy() / b[c].to_numpy() - 1).max()) for c in QUANT.values()}


B["c16_time_gap"], B["c16_time_gap_heat"] = time_gap(1)["production_kg_h"], max(time_gap(1).values())
_g40 = {n: peak("cells", n, LOW, cells=(40,))["co2"] / peak("cells", n, 0.0, cells=(40,))["co2"] for n in ("paper", "developers")}
_bal = max(float(np.abs(M.Bed(_cases[:1] + _cases[3:], 5).steady(tol=1e-7)[1]["balance"]).max()), 0.0)
B["c16_balance"] = _bal
B["live_gap"] = live_gap()
say("**Grid.** Orders are self-convergence orders from three levels. The CO2 per hour with the developers' isotherm converges with order <<o:.2f>> on 10, 20 and 40 cells, at the lower edge of the window 0.8 to 1.2 of the page; the orders rise towards 1, the order of upwind cells, as the grid is refined. The printed ratios are extrapolated from 10 and 20 cells; the limits from "
    "20 and 40 cells differ from them by at most <<l:.2f>> % over the six quantities. At the best desorption times 40 cells give <<d:.3f>> times the CO2 for the developers' isotherm and <<p:.3f>> for the paper's, against the extrapolated <<dl:.3f>> and <<pl:.3f>>. "
    "**Time steps.** Four times as many steps change the CO2 per hour by at most <<t:.2f>> % and the heat by <<h:.2f>> %. "
    "**Balance (an identity: it holds by construction and tests the coding).** CO2 in and out over a steady cycle agree to better than 1e-6 (here <<b:.0e>>). No Newton solve failed: `model.Bed` stops with an error when one does.",
    o=B["c16_order"], l=up(100 * B["c16_limit_gap"], 2), d=_g40["developers"], p=_g40["paper"], dl=B["c11_co2"], pl=B["c4_small_co2"], t=up(100 * B["c16_time_gap"], 2), h=up(100 * B["c16_time_gap_heat"], 2), b=_bal)

# %% [markdown]
# ### Claims and break table
#
# Every computed number of the README and those behind the verdicts of the page are claims with their own checks. The break table replaces one input by a defect or by a competing
# reading and shows which claims then fail. The thresholds marked "chosen" were set before the runs of this page, with the results of a first study known.

# %%
VAL = lambda r=0.02: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("live_gap", "bound", dict(max=2e-3, basis="tolerance", note="runs of the notebook against the stored table")),
    ("c1_rms_dashed", "bound", dict(max=0.01, basis=CH, note="mol/kg, DIGITISED dashed curves of Fig. 1")),
    ("c1_capacity", "bound", dict(min=2.005, max=2.035, basis=CH, note="printed 2.02 mol/kg")),
    ("c2_ratio", "value", VAL()), ("c2_ratio_equal", "bound", dict(min=7, max=9, basis=CH, note="equal amine content, 95 degC, 50 mbar, dry")),
    ("c2_fig4_gap", "bound", dict(max=0.01, basis=CH, note="mol/kg, four DIGITISED loadings of the developers' Fig. 4")),
    ("c3_production_gap", "bound", dict(max=0.02, basis=CH, note="nine DIGITISED tops of Figs. 5b, 6b")),
    ("c3_heat_gap", "bound", dict(max=0.04, basis=CH, note="the same, heat")),
    ("c4_small_co2", "bound", dict(min=1.04, max=1.07, basis=CH, note="paper's isotherm, smallest flow over none")),
    ("small_gain_pct", "value", dict(rtol=0.05)),
    ("c4_small_heat", "bound", dict(min=1.44, max=1.52, basis=CH, note="the same, heat per kg")),
    ("c4_large_less", "bound", dict(min=8.5, max=9.5, basis=CH, note="% less without steam; printed 9 %")),
    ("c4_large_heat_less", "bound", dict(min=69, max=72, basis=CH, note="% less heat without steam; printed 70 %")),
    ("c5_paper_none", "bound", dict(max=0.03, basis=CH, note="stirred cell low by, paper's isotherm, no steam")),
    ("c5_developers_none", "value", dict(rtol=0.05, note="planned limit 0.03: MISSED")),
    ("c5_developers_steam", "bound", dict(min=0.10, basis=CH, note="stirred cell low by, smallest flow")),
    ("mixed_paper_pct", "value", dict(rtol=0.05)), ("mixed_dev_co2", "value", VAL()), ("mixed_dev_heat", "value", VAL()), ("mixed_dev_bare", "value", VAL()), ("mixed_A_co2", "value", VAL()), ("mixed_B_co2", "value", VAL()),
    ("c6_cp", "bound", dict(min=2070 * 0.98, max=2070 * 1.02, basis=CH, note="J/kg/K, against the authors' 2070")),
    ("c7_low", "bound", dict(min=0.08, max=0.22, basis=CH, note="mol/kg, adsorbed CO2 88 J/mol/K")),
    ("c7_mid", "bound", dict(min=0.08, max=0.22, basis=CH, note="mol/kg, 42.46 J/mol/K")),
    ("c7_high", "bound", dict(min=0.08, max=0.22, basis=CH, note="mol/kg, 0 J/mol/K")),
    ("c8_developers", "bound", dict(max=0.6, basis=CH, note="K, start 0.94 mol/kg, 2e-3 1/s, DIGITISED curve")),
    ("c8_paper_best", "bound", dict(min=0.9, basis=CH, note="K, start 0.94 mol/kg, best rate")),
    ("c8_paper_free", "value", dict(rtol=0.05)),
    *[(n, "value", dict(rtol=0.03)) for n in ("c8_developers_whole", "c8_paper_whole", "c8_developers_k2e4", "c8_paper_k2e4")],
    *[(f"dry_rms_{T}_{n}", "value", VAL()) for T in (70, 23) for n in ("paper", "developers")], ("dry_low_air_paper", "value", VAL()), ("dry_low_air_developers", "value", VAL()),
    *[(f"humid_rms_{TAG[n]}", "value", VAL()) for n in NAMES], *[(f"c9_rms_{TAG[n]}", "value", dict(rtol=0.03)) for n in NAMES],
    ("c10_largest_gap", "bound", dict(max=0.10, basis=CH, note="extra fraction minus gain, five cases")),
    ("c10_wrong_reading", "value", dict(rtol=0.05)), ("c10_paper", "value", dict(rtol=0.05)), ("c10_developers", "value", dict(rtol=0.05)), ("c10_still", "value", dict(rtol=0.05)),
    *[(n, "value", dict(rtol=0.05)) for n in ("c10_short4000_extra", "c10_short4000_gain", "c10_dev_half_hour", "c10_dev_four_hours")],
    ("leak_extra", "value", dict(rtol=0.05)), ("other_small_max", "value", dict(rtol=0.05)), ("other_large_min", "value", dict(rtol=0.05)),
    ("c11_co2", "bound", dict(min=1.6, basis=CH, note="developers' isotherm, smallest flow over none")),
    ("c11_heat", "bound", dict(max=0.85, basis=CH, note="the same, heat per kg")),
    ("c11_one_change_co2", "bound", dict(min=1.6, basis=CH, note="only the isotherm changed")),
    ("c11_one_change_heat", "bound", dict(max=0.85, basis=CH, note="only the isotherm changed")),
    ("c12_A_co2", "bound", dict(min=1.05, max=1.45, basis=CH, note="rival A")), ("c12_B_co2", "bound", dict(min=1.05, max=1.45, basis=CH, note="rival B")),
    ("c12_A_heat", "bound", dict(min=0.95, basis=CH, note="rival A")), ("c12_B_heat", "bound", dict(min=0.95, basis=CH, note="rival B")),
    ("c12_A_heat_slow", "value", VAL()), ("c12_B_heat_slow", "value", VAL()),
    ("c13_developers", "bound", dict(max=1.0, basis=CH, note="heat without the wall")), ("c13_A", "bound", dict(min=1.15, basis=CH, note="the same, rival A")),
    ("c13_paper", "value", VAL()), ("c13_B", "bound", dict(min=1.15, basis=CH, note="the same, rival B")),
    ("c14_paper", "bound", dict(max=1.10, basis=CH, note="adsorption time chosen too")), ("c14_developers", "bound", dict(min=1.5, basis=CH, note="the same")),
    ("c14_A", "bound", dict(min=1.1, max=1.4, basis=CH, note="the same, rival A")), ("c14_B", "value", VAL()),
    ("vacuum_developers_min", "value", VAL()), ("vacuum_paper_max", "value", VAL()),
    ("c15_fraction", "bound", dict(max=0.6, basis=CH, note="released in 60 min at 2e-4 1/s")),
    ("c16_order", "bound", dict(min=0.8, max=1.2, basis=CH, note="the page's own window for first-order upwind; self-convergence on 10, 20, 40 cells")),
    ("c16_limit_gap", "bound", dict(max=0.01, basis=CH, note="limits from 10/20 and 20/40 cells, six quantities")),
    ("c16_time_gap", "bound", dict(max=3e-3, basis=CH, note="production against four times the time steps")),
    ("c16_balance", "bound", dict(max=1e-6, basis="identity", structural=True, note="CO2 in over out, steady cycle")),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(B[name]), **opt)


def paper_ratios(study):
    """C4 with the steam flows of another study."""
    lit = 25e-6 * 5e3 / (M.R * HOT)
    p0, a, b = peak("main", "paper", 0.0), peak(study, "paper", 0.2 * lit), peak(study, "paper", lit)
    return dict(c4_small_co2=a["co2"] / p0["co2"], small_gain_pct=100 * (a["co2"] / p0["co2"] - 1), c4_small_heat=a["heat"] / p0["heat"],
                c4_large_less=100 * (1 - p0["co2"] / b["co2"]), c4_large_heat_less=100 * (1 - p0["heat"] / b["heat"]))


def nine(study, row):
    a, b = peak_gaps(nine_peaks((study, row)))
    return dict(c3_production_gap=a, c3_heat_gap=b)


def cold_tests():
    e = [test_reading(i, cold=True)[0] for i in range(5)]
    return dict(c10_largest_gap=max(abs(x - g) for x, g in zip(e, GAIN)), c10_wrong_reading=test_reading(0, True)[1], c10_paper=e[0], c10_developers=e[4],
                c10_still=TEST["cold_without"][0] / TEST["cold_before"][0])


_rev = replace(M.DEVELOPERS_BATCH, dh=-60e3)
_warm = M.area_between(*CURVE["wall"], *CURVE["dry"], shift=1.0)
_p, _d1 = ratio("main", "paper"), ratio("main", "developers")
_scaled = {n: replace(M.LAWS[n], scale=M.LAWS[n].scale * 1.05) for n in NAMES}
_rows = [i for i, r in enumerate(NINE) if r[0] == 200], [i for i, r in enumerate(NINE) if r[2] == "5b" and r[0] == 50]
_cen = {n: grid(n, "production_kg_h", share=0.5) for n in ("paper", "developers")}
ROWS = {
    "stored rows of twice the steam flow": lambda: dict(live_gap=live_gap(0.4 * FULL)),
    "constants of the 2020 table for the effect of water": lambda: dict(c1_rms_dashed=dashed_rms(M.TABLE2_2020), c1_capacity=M.TABLE2_2020(293.15, 40.0, W_FEED), humid_rms_paper=humid_rms(M.TABLE2_2020)),
    "developers' isotherm with the sign of the exponent of b reversed": lambda: dict(c2_fig4_gap=fig4_gap(_rev), c2_ratio=1.18 * _rev(HOT, 5e3, 0.0) / M.PAPER(HOT, 5e3, 0.0), c2_ratio_equal=_rev(HOT, 5e3, 0.0) / PAPER_BATCH(HOT, 5e3, 0.0)),
    "all isotherms 5 % higher": lambda: {f"humid_rms_{TAG[n]}": humid_rms(_scaled[n]) for n in NAMES} | {
        f"dry_rms_{T}_{n}": dry_rms(_scaled[n], 273.0 + T if T == 70 else 296.0) for T in (70, 23) for n in ("paper", "developers")} | {
        f"dry_low_air_{n}": dry_low_in_air(_scaled[n]) for n in ("paper", "developers")},
    "steam flow in proportion to the pressure (200 mbar)": lambda: nine("steam in proportion to p_L", _rows[0][0]),
    "radii of 0.08 and 0.082 m in Eqs. 4 and 5": lambda: nine("radii 0.08 and 0.082 m", _rows[1][0]),
    "steam flow read literally from the label": lambda: paper_ratios("steam read at p_L"),
    "20 cells in place of the stirred cell": lambda: dict(c5_developers_none=-stirred_gap("developers", 0.0, 20), c5_developers_steam=-stirred_gap("developers", LOW, 20)),
    "10 cells in place of the stirred cell, the gains": lambda: dict(zip(("mixed_paper_pct", "mixed_dev_co2", "mixed_dev_heat", "mixed_dev_bare", "mixed_A_co2", "mixed_B_co2"), (
        100 * (gain10("paper", 2e-4)), 1 + gain10("developers", 2e-3), *(ratio("main", "developers", cells=(10,))[k] for k in ("heat", "bare")), 1 + gain10("rival A", 2e-3), 1 + gain10("rival B", 2e-3)))),
    "paper's and developers' isotherms exchanged": lambda: dict(
        c5_paper_none=B["c5_developers_none"], c11_co2=_p["co2"], c11_heat=_p["heat"], c11_one_change_co2=_p["co2"], c11_one_change_heat=_p["heat"], c13_developers=_p["bare"], c13_paper=_d1["bare"],
        c14_paper=T1["developers"], c14_developers=T1["paper"], vacuum_developers_min=min(v["co2"] for v in VAC["paper"]), vacuum_paper_max=max(v["co2"] for v in VAC["developers"][:3]),
        other_small_max=max(others(b)[0][4] for b in OTHER), other_large_min=min(others(b)[0][0] for b in OTHER), leak_extra=_leak[0]),
    "slab factor 1/8 for the square bed": lambda: dict(c6_cp=M.heat_capacity(AREA["inert"], slab=True)),
    "dry curve 1 K low from 25 min on": lambda: dict(zip(("c7_low", "c7_mid", "c7_high"), (M.net_release(_warm, CP, c) for c in C_ADS.values()))),
    "dry run at the paper's hot rate, 2e-4 1/s": lambda: dict(c8_developers=DRY["developers", 2e-4, 0.94]["rms"]),
    "dry run scored from 30 min on": lambda: dict(c8_developers_whole=DRY["developers", 2e-3, 0.94]["rms"], c8_paper_whole=DRY["paper", 1.1e-4, 0.94]["rms"]),
    "dry run at the page's hot rates, in place of 2e-4 for both": lambda: dict(c8_developers_k2e4=DRY["developers", 2e-3, 0.94]["rms"], c8_paper_k2e4=DRY["paper", 1.1e-4, 0.94]["rms"]),
    "hot rate 2e-3 in place of 2e-4 for the two rivals": lambda: dict(c12_A_heat_slow=R["rival A"]["heat"], c12_B_heat_slow=R["rival B"]["heat"]),
    "steam for 1 h in place of 0.5 and 4 h (sensitivity: the hour is CHOSEN)": lambda: dict(c10_dev_half_hour=EXTRA[4][0], c10_dev_four_hours=EXTRA[4][0]),
    "adsorption step of 13,772 s in place of 4000 s (sensitivity)": lambda: dict(c10_short4000_extra=EXTRA[4][0], c10_short4000_gain=GAIN[4]),
    "paper's isotherm with a free start, 0.34 mol/kg at 2e-2 1/s": lambda: dict(c8_paper_best=DRY["paper", 2e-2, 0.34]["rms"]),
    "paper's isotherm with a free start at a rate of 2e-3 1/s": lambda: dict(c8_paper_free=DRY["paper", 2e-3, 0.33]["rms"]),
    "closed cycles with three times the heater coefficient": lambda: {f"c9_rms_{TAG[n]}": lab_rms(n, 18.3) for n in NAMES},
    "steam test started at the end of the heating step": cold_tests,
    "the developers' factor for water in place of the paper's form": lambda: dict(c12_A_co2=_d1["co2"], c12_B_co2=_d1["co2"], c12_A_heat=_d1["heat"], c12_B_heat=_d1["heat"], c14_A=T1["developers"], c14_B=T1["developers"]),
    "wall metal kept in the heat": lambda: dict(c13_A=R["rival A"]["heat"], c13_B=R["rival B"]["heat"]),
    "60 min at 2e-3 1/s": lambda: dict(c15_fraction=-np.expm1(-2e-3 * 3600)),
    "half of the carried value from the next cell": lambda: dict(c16_order=observed_orders(lambda m: _cen["developers"][m], (10, 20, 40))["orders"][-1]),
    "no extrapolation: 10 cells against 40": lambda: dict(c16_limit_gap=max(abs(grid(n, c)[10] / grid(n, c)[40] - 1) for n in ("paper", "developers") for c in QUANT.values())),
    "half the number of time steps": lambda: dict(c16_time_gap=time_gap(0.5)["production_kg_h"]),
}
claims.define_rows(list(ROWS))
BREAK = [(row, k, float(x), claims.breaks(row, k, float(x))) for row, f in ROWS.items() for k, x in f().items()]
print(f"{'defect or competing reading':<66} failed  claim: value with the defect")
for row in ROWS:
    hit = [(k, x) for r, k, x, c in BREAK if r == row and c]
    n = sum(r == row for r, *_ in BREAK)
    print(f"{row:<66} {len(hit):2d} of {n:2d}  " + "; ".join(f"{k}: {x:.4g}" for k, x in hit[:4]))
print(f"\n{len(ROWS)} rows, {len(claims.metrics)} claims; no row moves: "
      + (", ".join(sorted(set(claims.metrics) - {k for _, k, _, c in BREAK if c})) or "none") + " (structural)")

# %%
# Numbers typed in the opening, tied to their claims.
claims.says("6", "small_gain_pct")
claims.says("1.5", "c4_small_heat")          # "half as much heat again"
claims.says("8", "c2_ratio")                 # "about eight times", with the developers' factor
claims.says("8", "c2_ratio_equal")           # and at equal amine content
claims.says("3", "mixed_paper_pct")          # "3 to 6 %"
claims.says("1.6", "mixed_dev_co2")          # "1.6 to 1.9 times the CO2 per hour"
claims.says("0.8", "mixed_dev_heat")
claims.says("1.1", "mixed_B_co2")            # "1.1 to 1.3 times"
claims.says("1.9", "c11_one_change_co2")
claims.says("0.7", "c11_heat")
claims.says("0.7", "c11_one_change_heat")
claims.says("1.3", "c12_A_co2")
claims.says("1.0", "c12_A_heat")             # "about the same heat"
claims.says("1.0", "c12_B_heat")

# %% [markdown]
# **What the page does not claim.** That the paper made an error: with its own isotherm its result comes back. That either isotherm is right for hot sorbent, or for hot humid
# sorbent. That steam gives 1.6 or 1.8 times the CO2 in a plant. That the dry run says anything about humid sorbent, or that the thermocouple runs favour one isotherm there.
# Anything about electricity, cost, how the sorbent stands steam, or other sorbents. The cycles are simulations throughout.

# %% [markdown]
# ## What pymrm adds

# %%
say("The cycle, its equations and its comparison with and without steam are those of the paper. That the choice of the CO2-water isotherm changes the predicted cycle was shown by Young et al. (2021) for another sorbent and without steam; "
    "that steam needs binary isotherms at high temperature was said by Stampi-Bombelli and Mazzotti (2024). The page adds the size of the effect in the cycle of 2020 for two printed isotherms, the size of the part that water plays, and the test with steam on a hot bed. "
    "Other publications beyond the sources named here were not searched for them. pymrm supplies the operators, `newton` with an exact sparse Jacobian for a hundred cases at once, and the checks. "
    "The resolved column repeats the paper's assumption of no axial dispersion, and adds little for this short bed: without steam one stirred cell gives <<a:.0f>> to <<b:.0f>> % less CO2 per hour. With steam the column gives <<d:.1f>> times the CO2 and "
    "the stirred cell <<c:.1f>> times (developers' isotherm), and in a bed of 1 cm at 50 mbar diffusion should mix the gas (R2).",
    a=100 * min(B["c5_paper_none"], B["c5_developers_none"]), b=100 * max(B["c5_paper_none"], B["c5_developers_none"]), c=B["mixed_dev_co2"], d=B["c11_co2"])

# %% [markdown]
# ## Reuse
#
# - **Your own isotherm:** `model.steam_gain(law, k_hot, steam, n, case)` returns the CO2 per hour and the heat per kg with steam over those without, each at its best
#   desorption time (default `steam`: the smallest flow of this page, scaled with the mass of the bed). `law(T, p, w)` takes T in K, the CO2 **pressure in Pa** and the water loading in mol/kg, as arrays, and returns mol/kg; `k_hot` is in 1/s, `steam` in mol/s for the bed of `case`.
#   It stops when the law gives a negative or non-finite loading, or one that falls with pressure or rises with temperature, between the air and the jacket temperature. It cannot see a pressure
#   taken in kPa: look at the two loadings that it returns first. `p_L` in `Case` is in Pa too: 200 mbar is 20,000, and an entry of 200 gives a plausible ratio for the wrong vacuum. `k_hot` per hour passes unseen as well.
# - **Your own test:** `model.steam_test_extra(before, with_steam, without)` takes three amounts of CO2 in the same unit and returns the extra fraction.
#   It cannot see amounts in different units or in the wrong order. A value far above 1 is a sign of different units or of a short adsorption step, a value far below 0.04 of
#   different units; with the first two amounts swapped the value can look normal.
#   Scale the steam with the bed: the smallest flow of this page is 1.78e-6 mol/s for 2.8 g of sorbent.
# - **Another bed or operation:** change the fields of `model.Case` (SI units in the source).
#
# An example with a made-up Langmuir isotherm that water does not touch; its number describes no sorbent:

# %%
def my_law(T, p, w):
    """A made-up isotherm: 2 mol/kg, affinity 0.05 1/Pa at 296 K, 65 kJ/mol. T in K, p in Pa, result in mol/kg."""
    b = 0.05 * np.exp(65e3 / M.R * (1 / T - 1 / 296.0))
    return 2.0 * b * p / (1 + b * p) + 0 * w


_s = time.time()
mine = M.steam_gain(my_law, k_hot=1e-3, n=5)
TIMES["example"] = time.time() - _s
print(f"made-up isotherm, smallest steam flow over none: CO2 per hour x {mine['production']:.2f}, heat per kg x {mine['heat']:.2f}, "
      f"without the wall x {mine['heat_no_wall']:.2f}; best desorption times {mine['t4'][0]:.0f} and {mine['t4'][1]:.0f} s")
print(f"its loading at the feed {mine['loading_feed']:.2f} and hot at 50 mbar {mine['loading_hot']:.2f} mol/kg")
print(f"test with 1.20 mol before, 0.35 mol in the hour with steam, 0.02 mol without: extra fraction {M.steam_test_extra(1.20, 0.35, 0.02):.2f}")
try:
    M.steam_gain(lambda T, p, w: 1.4 - 0.004 * T + 1e-5 * p, k_hot=1e-3)
except ValueError as e:
    print("a straight line in T:", e)
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
say("**Wrong uses.** The ratio of the heat holds for a bed with this much wall metal; use `heat_no_wall` for a plant with little. An isotherm fitted below 70 °C and used at 95 °C is an extrapolation: say so, or measure the loading under steam at the desorption temperature. "
    "A bed that leaks, or that still gives CO2 by itself, passes for one that gains from steam (R6). `steam_gain` leaves out mixing along the bed: for a short bed under vacuum ($uL/D$ below about 1) run `best_time` with `n=1` as well; with the developers' isotherm that gives <<m:.2f>> instead of <<m0:.2f>> times the CO2. The heat of adsorption in `Case` does not follow the isotherm; set `dH_c` when it matters. With -90 kJ/mol for the developers' isotherm the heat ratio of the smallest flow is "
    "<<a:.2f>> instead of <<b:.2f>>, and with -200 kJ/mol for the paper's isotherm <<c:.2f>> instead of <<d:.2f>> (R5).",
    a=HADS["developers"][0]["heat"], b=HADS["developers"][1]["heat"], c=HADS["paper"][0]["heat"], d=HADS["paper"][1]["heat"], m=B["mixed_dev_co2"], m0=B["c11_co2"])

# %% [markdown]
# **Related pages:** `J1.16` (vacuum swing for flue gas: pump and compressor efficiency), `J1.26` (heat of adsorption in a temperature swing), `J1.12` (the least hot purge when one isotherm
# is known), `J1.21` (metal of a laboratory column), `J1.11` (pressure swing), `J1.5` (breakthrough with a linear driving force).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

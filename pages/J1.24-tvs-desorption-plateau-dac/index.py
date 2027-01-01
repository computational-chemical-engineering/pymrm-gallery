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
# title: "Wurzbacher et al. (2016): why the middle of a humid bed stays at 42 °C during vacuum desorption"
# description: "A square bed of CO2 sorbent that has taken up CO2 and water from humid air is heated from its walls at 62 mbar. Its middle warms within minutes and then stands still between 41 and 43 °C. A heat balance by hand puts that temperature 1 to 2 °C above the measured one."
# categories: [sec:J, struct:S4, struct:S6, struct:S10, tier:T2, data:tier4]
# date: 2027-01-01
# ---
#
# # Wurzbacher et al. (2016): why the middle of a humid bed stays at 42 °C during vacuum desorption
#
# **Catalog ID:** `J1.24` · **Structures:** `S4`, `S6`, `S10` · **Tier:** T2
#
# **In the run of Wurzbacher et al. (2016) a 72 mm square bed of a porous sorbent, loaded with CO2 and water from humid air at 20 °C, was pumped down to 62 mbar and heated from its walls: its middle warmed within minutes and then stood still between 41 and 43 °C for about half an hour.** The authors measured and modelled this, and explain it by water that the cold middle first takes up and later gives off. The page adds why it stops there: the uptake warms the sorbent until it is in equilibrium with vapour at the pump pressure, and a heat balance by hand puts that temperature 1 to 2 °C above the measured one. In the model the pump pressure and the loading air set the temperature at which the standstill starts; at the conditions of that run a hotter wall, a narrower bed or a better conductor hardly changes it, but ends the standstill sooner. That end is not the end of the desorption: in the model about a third of the CO2 that the run releases is then still in the bed.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.8"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.24-tvs-desorption-plateau-dac"  # equals the page directory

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
# Imports. pymrm is used in model.py (construct_grad, construct_div, NumJac, newton) and here for its checks.
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
say = lambda text: display(Markdown(text))    # prose whose numbers are written by code

# %% [markdown]
# ## Background
#
# CO2 can be taken out of ordinary air with a **sorbent**, a porous solid that binds it; here cellulose fibre with amine groups. Air is blown through a bed of it until the sorbent holds its share of CO2 and, if the air is humid, several times more water. The amount held, in mol per kg of dry sorbent, is the **loading**; sorbent that took it up from air of 20 °C is *loaded at 20 °C*. To get the CO2 back, the bed is closed, pumped down and heated from its walls: a **temperature-vacuum swing**. The bed conducts heat poorly, so its middle lags behind.
#
# Wurzbacher, Gebald, Brunner and Steinfeld (2016) put a thermocouple in the middle of such a bed, 72 mm square, and wrote a model of it. In dry runs the middle warms smoothly. After loading from humid air (their run M3, at 58.3 % relative humidity) it does something odd: it reaches 40 °C after 7 min, almost twice as fast as in the inert heating run (13 min; thesis, p. 100), and then it stands still between 41 and 43 °C.
#
# The question of this page: why that temperature, and not 30 or 60?

# %% [markdown]
# ## The published model
#
# **In words.** One quarter of the cross section is divided into cells. In each cell gas and solid have one temperature and are in equilibrium at once. Heat enters by conduction from the wall. Water vapour and CO2 that come off the sorbent near the wall spread through the cross section by diffusion, which is fast at low pressure, and can be taken up again elsewhere. The pump keeps the pressure the same everywhere, so each cell lets just enough gas out along the bed to hold it.
#
# **Loadings** (Eqs. 1 to 10, p. 1332). Water follows the GAB isotherm, with $x = K(T)\,p_w/p_{vap}(T)$:
#
# $$q_w = C_m(T)\,\frac{C(T)\,x}{(1-x)\,\bigl(1+(C(T)-1)\,x\bigr)}$$
#
# CO2 on dry sorbent follows the Toth isotherm, $q = n_s\,b\,p_c\,/\,(1+(b\,p_c)^t)^{1/t}$; humidity multiplies it by $1+\varphi\,(0.6-0.47\,p_c/59\ \mathrm{mbar})$ with $\varphi = p_w/p_{vap}$. The constants are in Tables S1 and S2 of the supporting information.
#
# **Balances** (Eqs. 12 to 26, p. 1333), per volume of bed, for water, CO2 and air ($i$), with $c_i$ the gas concentration, $V_g$ the gas volume fraction, $\rho_s$ the bulk density and $V$ the volume of gas that leaves a cell along the bed per time:
#
# $$\frac{\partial}{\partial t}\bigl(V_g c_i + \rho_s q_i\bigr) + \nabla\cdot J_i + c_i V = 0, \qquad J_i = -D\,\nabla (V_g c_i)$$
#
# $$C\,\frac{\partial T}{\partial t} = k\,\nabla^2 T + \rho_s\sum_i \Delta h_i\,\frac{\partial q_i}{\partial t} + \sum_i c_{p,i} M_i\,D\,\nabla (V_g c_i)\cdot\nabla T$$
#
# $C$ is the heat capacity of sorbent, adsorbed species and gas together. The flux is written as the paper prints it (Eqs. 17 and 20), with the gradient of a density. That density is the gas mass per volume of bed, not per volume of gas: the thesis writes the law with the gas mass per control volume (Eq. 4.20, p. 86), "slightly different from" the density of the gas itself (p. 87), and Eq. S1 of the supporting information implies the same for the article. The thesis prints the last term of the heat balance in discretised form (Eq. 4.47, p. 94). The page also solves the model with a second form of the flux, $J_i = -D\,c\,\nabla(p_i/p)$, the gradient of the mole fraction.
#
# **At the edges.** At the walls $T = T_{wall}(t)$ and no gas passes; at the two symmetry planes nothing passes. At the start the bed is uniform.

# %% [markdown]
# ## Parameters and assumptions
#
# Everything is printed in Table 1 (p. 1334) and in Tables S1 and S2, except the wall temperature, read from Fig. 2, and three things marked CHOSEN below. The conductivity was measured on a hot plate (thesis, p. 74). The heat capacity of the sorbent was fitted by the authors to a run with inert gas, not to the run studied here, and the isotherms of water and of CO2 on dry sorbent were fitted by the authors to earlier measurements by Gebald et al. (2014), cited here from the supporting information (pp. S2 and S3): nothing in this page is fitted to run M3.

# %%
BASE = M.Case()              # run M3, all values from Table 1 of the paper
S = BASE.sorbent
print(f"pressure {BASE.p:g} mbar; square {1e3 * BASE.width:g} x {1e3 * BASE.width:g} mm, length {1e3 * BASE.length:g} mm; start at {BASE.T0 - M.ZERO_C:g} °C")
print(f"loading gas: water {BASE.p_w0:g} mbar, CO2 {BASE.p_c0:g} mbar -> {float(S.water(BASE.T0, BASE.p_w0)):.2f} mol/kg water, "
      f"{float(S.co2(BASE.T0, BASE.p_w0, BASE.p_c0)):.2f} mol/kg CO2")
print(f"sorbent: {S.rho_s:g} kg/m3, {S.c_s:g} J/kg/K, conductivity {1e3 * S.k:g} mW/m/K; heats of adsorption {S.dh_w / 1e3:g} (water) and {S.dh_c / 1e3:g} (CO2) kJ/mol")
print(f"diffusivity {1e4 * BASE.D0:g} cm2/s at 310 K and ambient pressure")
say(f"""**CHOSEN by the page.** (1) The vapour pressure of water: the paper prints no formula; the page uses the formula of Wagner and Pruss (1993) in its commonly quoted form, without having consulted that paper. (2) The start at a water pressure of {BASE.p_w0:g} mbar, as in Table 1; the humidity of 58.3 % in the text gives {M.humid(0.583):.2f} mbar. (3) "Start of the standstill" is the moment at which the air in the middle is down to 1 % of the pump pressure. The end of the standstill, in run M3 (measured and modelled) and in the runs of R3 with another wall, width or conductivity, is the moment at which the middle passes 43 °C. Molar masses are standard values.

The CO2 isotherm was measured up to 70 °C and extrapolated by the authors to about 90 °C (supporting information, p. S3); its humidity factor rests on loadings at 23 °C (Table S3).

**Assumptions of the paper** (p. 1332 and 1333): uniform and constant pressure, flow only along the bed, equilibrium at once, one conductivity, no change along the bed. **Read by the page from Eq. 18:** gas that enters a cell from the length direction ($V<0$) has that cell's own composition; the paper describes the flow that leaves a cell (p. 1333).

**A limit of the water isotherm.** It has a pole at $x=1$: at {BASE.p:g} mbar of vapour it gives no loading below {M.pole(S, BASE.p) - M.ZERO_C:.1f} °C. The start state has less vapour and lies clear of it.""")

# %% [markdown]
# ## The data
#
# All data are curves or markers read from figures; each file has a provenance sidecar. Three files belong to this page: the wall temperature of Fig. 2 (the boundary condition), the times at which the modelled centre passes 17 temperatures in Fig. S7, and the four markers of Fig. 5-26 of the thesis of Wurzbacher (2015).
#
# **Borrowed from `J1.15`:** the measured and the simulated centre temperature of run M3, in `wurzbacher2016-fig2.csv`. What `J1.15` says about those rows: it does not use the humid curves and does not score that run; the reading error is 0.4 K, and 1 K where the line is steep or touches another; the inert and dry lines touch in places, which does not affect the humid ones. The measured and the simulated humid lines touch between about 12 and 29 min, so the measured standstill is read there to 1 K at worst. Its wall points are used here only as a comparison.

# %%
J115 = "J1.15-dac-steam-purge-hot-loading"
wall_tab = load_data("wurzbacher2016-fig2-wall.csv", page=PAGE)
s7 = load_data("wurzbacher2016-figS7-crossings.csv", page=PAGE)
widths = load_data("wurzbacher2015-fig526-width.csv", page=PAGE)
fig2 = load_data("wurzbacher2016-fig2.csv", page=J115)
for name in ("wurzbacher2016-fig2-wall.csv", "wurzbacher2016-figS7-crossings.csv", "wurzbacher2015-fig526-width.csv"):
    print(cite_data(load_meta(name, page=PAGE)))
WALL = (wall_tab.t_min.to_numpy(float), wall_tab.T_C.to_numpy(float))
curve = lambda k: tuple(fig2[fig2.curve == k][c].to_numpy(float) for c in ("t_min", "T_C"))
MEAS, DRAWN, W15 = curve("humid"), curve("humid_simulated"), curve("wall")
_d = np.interp(W15[0], *WALL) - W15[1]
print(f"wall curve here minus the wall points of J1.15: rms {np.sqrt(np.mean(_d**2)):.2f} K, largest {_d[np.argmax(np.abs(_d))]:+.2f} K at {W15[0][np.argmax(np.abs(_d))]:g} min")

# %% [markdown]
# ## PyMRM implementation
#
# Each cell has four unknowns, on the last axis after the two space axes: temperature, water pressure, CO2 pressure (all scaled) and the outflow $V$. The balances are solved together by `newton` with implicit Euler steps (2.5 s up to 15 min, 7.5 s afterwards) on 10 by 10 cells for a quarter of the square, the paper's grid.
#
# - **Operators once.** `construct_grad` and `construct_div` per axis, Cartesian (`nu = 0`), for all four fields. At the walls the gas has zero gradient and $T$ equals the wall temperature; it changes every step, so it enters through `shapes_d`.
# - **Jacobian.** `NumJac` differentiates what happens inside a cell (isotherms, storage, outflow), with a perturbation of 1e-8 because the unknowns come close to a pole of the water isotherm. The fluxes, with the temperature dependence of $D$ and the last term of the heat balance, are differentiated by hand.
# - **The last term of the heat balance** is averaged over the two faces of a cell as the mean of the products. The thesis (Eq. 4.47) multiplies two means instead; both averages are of second order, and the one used here lies closer to the limit on 10 by 10 cells.
# - **The pole.** A trial state beyond the pole has no loading; `newton` then shortens the step. Each step starts from a straight-line prediction.

# %%
_m = M.BedModel(BASE, WALL)
JAC = {}
for form, t in (("density", 5.0), ("density", 40.0), ("fraction", 5.0), ("fraction", 40.0)):
    _m = M.BedModel(replace(BASE, form=form), WALL)
    _m.run(t)
    _old, _U = _m.state(_m.last), _m.last.copy()
    _U[..., 0] += 2e-3 * np.linspace(0, 1, _m.n)[:, None]           # a little off the solution
    _dt = _m.dt[0] if t < 15 else _m.dt[1]
    _r = check_jacobian(lambda u: _m.residual(u, _old, _dt, _m.wall_at(60 * t + _dt)), _U)
    JAC[form, t] = _r["max_rel_error"]
    print(f"{form:<9} at {t:2.0f} min: Jacobian agrees with central differences: {_r['ok']}")

# %% [markdown]
# **The hand balance.** Take a piece of sorbent that no conducted heat has reached. It takes up vapour, and the heat of adsorption warms it. Warmer sorbent holds less water, so the uptake stops at the temperature $T^*$ at which its loading is in equilibrium with the vapour around it, taken as pure vapour at the pump pressure $p$:
#
# $$\bigl(c_s + M_w c_w\,q_w^* + M_c c_c\,q_{c,0}\bigr)\,(T^*-T_0) = \Delta h_w\,(q_w^*-q_{w,0}), \qquad q_w^* = q_w(T^*, p)$$
#
# One unknown, one root. It is the heat balance of the model without conduction, added up over time, with three simplifications CHOSEN here: no CO2 in the gas, an unchanged CO2 loading, and the heat capacity at the final loading for the whole rise.
#
# **The uniform-gas limit.** A second route in `scipy`: one gas composition for the whole cross section, only conduction between the cells. It contains no diffusivity and does not say where the gas leaves.

# %%
# All runs of the page.
t_ = time.time()
hot, air = M.run_to_hot, M.run_to_air_out
with_ = lambda **k: replace(BASE, **k)
sorb = lambda **k: replace(BASE, sorbent=replace(S, **k))
STEP = (np.array([0.0, 1e4]), np.array([92.46, 92.46]))             # wall at its final temperature at once
R = {"M3": M.BedModel(BASE, WALL).run(180.0), "D zero": M.BedModel(with_(D0=0.0), WALL).run(155.0)}
R["fraction", 1.0] = M.BedModel(with_(form="fraction"), WALL).run(155.0)
R["density", 1.0] = R["M3"]
for form, f in (("density", 0.5), ("density", 2.0), ("density", 4.0), ("fraction", 0.5), ("fraction", 2.0), ("fraction", 4.0)):
    R[form, f] = hot(with_(form=form, D0=f * BASE.D0), WALL)
for f in (1.0, 2.0):
    R["no term", f] = hot(with_(heat_term=False, D0=f * BASE.D0), WALL, 80.5, dt=(5.0, 15.0))
# (pump pressure in mbar, humidity of the loading air, loading temperature in degC): the nine cases, one step beyond, other loading temperatures
SCAN = [(p, rh, 20.0) for p, rh in M.NINE] + [(20.0, 0.4, 20.0), (20.0, 0.583, 20.0), (20.0, 0.8, 20.0), (25.0, 0.9, 20.0), (62.0, 0.9, 20.0), (62.0, 0.3, 20.0),
        (100.0, 0.3, 20.0), (150.0, 0.4, 20.0), (150.0, 0.583, 20.0), (200.0, 0.4, 20.0), (200.0, 0.583, 20.0), (62.0, 0.583, 10.0), (62.0, 0.4, 10.0), (100.0, 0.4, 10.0), (62.0, 0.583, 30.0)]
for p, rh, T in SCAN + [(100.0, 0.2, 20.0)]:
    R["air", (p, rh, T)] = air(M.Case(p=p, T0=T + M.ZERO_C, p_w0=M.humid(rh, T + M.ZERO_C)), WALL, n=10 if (p, rh) in M.NINE else 5,
                               minutes_after=10.5 if rh == 0.2 else 0.1)
R["scan"] = SCAN
VARY = {"half the diffusivity": (with_(D0=0.5 * BASE.D0), WALL), "twice the diffusivity": (with_(D0=2 * BASE.D0), WALL),
        "four times the diffusivity": (with_(D0=4 * BASE.D0), WALL), "fraction form": (with_(form="fraction"), WALL),
        "conductivity 42.5 mW/m/K": (sorb(k=0.0425), WALL), "conductivity 46.5 mW/m/K": (sorb(k=0.0465), WALL),
        "conductivity 89 mW/m/K": (sorb(k=0.089), WALL), "width 36 mm": (with_(width=0.036), WALL), "width 144 mm": (with_(width=0.144), WALL),
        "wall to 75 °C": (BASE, M.scaled_wall(WALL, 75.0)), "wall to 110 °C": (BASE, M.scaled_wall(WALL, 110.0)), "as printed": (BASE, WALL)}
BEYOND = {"an eighth of the diffusivity": (with_(D0=BASE.D0 / 8), WALL), "eight times the diffusivity": (with_(D0=8 * BASE.D0), WALL),
          "conductivity 30 mW/m/K": (sorb(k=0.030), WALL), "conductivity 178 mW/m/K": (sorb(k=0.178), WALL), "width 24 mm": (with_(width=0.024), WALL),
          "width 288 mm": (with_(width=0.288), WALL), "wall to 60 °C": (BASE, M.scaled_wall(WALL, 60.0)), "wall to 130 °C": (BASE, M.scaled_wall(WALL, 130.0))}
R["vary"] = {k: air(c, w, n=5) for k, (c, w) in VARY.items()}
R["beyond"] = {k: air(c, w, n=5) for k, (c, w) in BEYOND.items()}
R["end"] = {k: hot(*VARY[k], 43.5, dt=(5.0, 15.0)) for k in ("as printed", "wall to 75 °C", "wall to 110 °C", "width 36 mm", "conductivity 89 mW/m/K")}
COOL = M.Case(p=100.0, p_w0=M.humid(0.4))            # inside the tested range, with a wall to 60 °C
R["cool"] = M.BedModel(COOL, M.scaled_wall(WALL, 60.0), n=5, dt=(5.0, 15.0)).run(80.0)
R["narrow"] = M.BedModel(replace(COOL, width=0.036), WALL, n=10, dt=(2.5, 7.5)).run(20.0)      # the same pressure and air, half the width, the printed wall
R["width", 72.0] = R["M3"]
for w, t_end, dt in ((18.0, 60.0, (5.0, 15.0)), (36.0, 90.0, (2.5, 7.5)), (54.0, 130.0, (5.0, 15.0))):     # until nothing more leaves
    R["width", w] = M.BedModel(with_(width=1e-3 * w), WALL, dt=dt).run(t_end)
# a stepped wall: a quarter of the time step for half the width keeps the scheme the same in scaled time
R["step 72"] = M.BedModel(BASE, STEP, dt=(5.0, 15.0)).run(150.0)
R["square"] = (R["step 72"], hot(with_(width=0.036), STEP, 80.5, dt=(1.25, 3.75), t_fine=225.0))
R["ladder"] = {n: hot(BASE, WALL, 80.5, n=n, dt=(5.0, 15.0)) for n in (5, 10, 20)}
R["coarse step"] = R["ladder"][10]
R["uniform"] = M.uniform_gas(BASE, WALL, 150.0)
R["inert"] = M.BedModel(M.Case(p_w0=1e-6, p_c0=1e-6, D0=0.0, sorbent=M.Sorbent(Cm0=1e-12, ns0=1e-12)), STEP).run(30.0)
R["T_step"] = 92.46
T_RUNS = time.time() - t_

# %%
# Check values from a second code (finite volumes and BDF, the uniform-gas limit, closed forms); each row has its own tolerance.
def check_rows():
    """The page's value for every row of data/check_values.csv."""
    C = M.ZERO_C
    lev = lambda c=BASE, *a, **k: M.hand_level(c, *a, **k) - C
    v = dict(pvap_20C_mbar=M.p_vap(20 + C), qw0_mol_kg=S.water(20 + C, 13.5), qc0_mol_kg=S.co2(20 + C, 13.5, 0.4), qw_30C_RH48_mol_kg=S.water(30 + C, M.humid(0.48, 30 + C)),
             qw_30C_RH73_mol_kg=S.water(30 + C, M.humid(0.73, 30 + C)), qc_dry_23C_0p4mbar=S.co2_dry(23 + C, 0.4), qc_dry_23C_59mbar=S.co2_dry(23 + C, 59.0),
             air_at_start_mlN=R["M3"].held[0, 2] * BASE.volume * M.ML_N, Tsat_62mbar_C=M.boiling_point(62.0) - C, level_62_C=lev(), level_62_model_gas_C=lev(BASE, 59.22, 2.76),
             level_62_heat45_C=lev(dh_w=45e3), level_62_heat53_C=lev(dh_w=53e3), level_62_cs_plus10_C=lev(c_s=1.1 * S.c_s), level_62_cs_minus10_C=lev(c_s=0.9 * S.c_s))
    for p, rh in M.NINE:
        tag = f"{p:.0f}_RH{100 * rh:.0f}"
        v[f"level_{tag}_C"] = lev(M.Case(p=p, p_w0=M.humid(rh)))
        t_air, v[f"model_{tag}_airout_C"] = M.air_out(R["air", (p, rh, 20.0)])
        if tag not in ("25_RH58", "25_RH80", "62_RH80"):        # no check value: these times do not converge on 5, 10 and 20 cells
            v[f"model_{tag}_airout_min"] = t_air
    for m in (10, 20, 30):
        v[f"inert_step_wall_centre_{m}min_C"] = M.square_centre(60.0 * m, BASE.T0, 92.46 + C, S.k, S.rho_s * S.c_s, BASE.width) - C
    for tag, h in (("printed", R["M3"]), ("noD", R["D zero"])):
        v.update({f"{tag}_T{m}_C": h.at("T_C", m) for m in (7, 20, 30, 60)})
        v.update({f"{tag}_t80_min": h.passes(80.0), f"{tag}_CO2_150min_mlN": h.released(1, 150.0), f"{tag}_H2O_150min_mlN": h.released(0, 150.0)})
    v.update(printed_pw_end_mbar=R["M3"].at("p_w", 150.0), printed_pc_end_mbar=R["M3"].at("p_c", 150.0), printed_qw_centre_7min=R["M3"].at("q_w", 7.0),
             centre_conduction_share_7min=M.conduction_share(R["M3"]))
    for form in ("density", "fraction"):
        for f in (0.5, 2.0, 4.0) if form == "density" else (0.5, 1.0, 2.0, 4.0):
            v[f"t80_{form}_D{f:g}_min"], v[f"T7_{form}_D{f:g}_C"] = R[form, f].passes(80.0), R[form, f].at("T_C", 7.0)
    v.update(step_wall_72mm_t80_min=R["square"][0].passes(80.0), step_wall_36mm_t80_min=R["square"][1].passes(80.0), real_wall_36mm_t80_min=R["width", 36.0].passes(80.0))
    u = R["uniform"]
    v.update({f"uniform_T{m}_C": u(float(m))[0] for m in (7, 20, 30, 60)})
    v.update(uniform_t80_min=M.one_root(lambda t: u(t)[0] - 80.0, 40.0, 110.0), uniform_CO2_150min_mlN=u(150.0)[2], uniform_H2O_150min_mlN=u(150.0)[1])
    return v


CHECK = assert_check_values(check_rows(), page=PAGE)
say("The closed-form rows and the uniform-gas rows come from other equations or another formula than the two-dimensional model. "
    "The rows of the full model come from a second code for the **same** equations, extrapolated from 5, 10 and 20 cells a side to zero cell size: they guard the transcription and the grid, not the physics.")

# %%
# The numbers of the page, each from a function that the break table calls again with a defect.
LEVELS = s7.T_C.to_numpy(float)
S7 = s7[["t_D0zero_min", "t_D0_min", "t_2D0_min"]].to_numpy(float).T
W_MM, W_T95 = widths.width_mm.to_numpy(float), widths.t95_min.to_numpy(float)
GROUPS = {
    "run": lambda R, **k: M.numbers_run(R), "hand": lambda R, **k: M.numbers_hand(R, **k), "level": lambda R, **k: M.numbers_level(R),
    "measured": lambda R, **k: M.numbers_measured(R, MEAS, DRAWN, k.pop("level", B["c3_level"]), **k),
    "diffusion": lambda R, **k: M.numbers_diffusion(R, LEVELS, S7), "width": lambda R, **k: M.numbers_width(R, W_MM, W_T95),
    "numerics": lambda R, **k: M.numbers_numerics(R)}
B = {}
for g in GROUPS:
    B.update(GROUPS[g](R))

# %% [markdown]
# ## Results
#
# ### R1. The run comes back
#
# The bands below are centred on the numbers in the paper's text. Their widths, and those of the bands on the hand balance, the measured standstill, Fig. S7 and the effect of diffusion, were set with computed values known.

# %%
TEXT = [("c1_level", "level of the standstill (°C)", 42, 41, 43), ("c1_p_c", "CO2 pressure at the end (mbar)", 26, 25, 27), ("c1_p_w", "water pressure at the end (mbar)", 36, 35, 37),
        ("c1_co2", "CO2 released (ml, normal)", 1100, 1045, 1155), ("c1_peak", "largest water flow (ml/min, normal)", 380, 342, 418), ("c1_t_peak", "time of that flow (min)", 7, 6, 8),
        ("c1_recovery", "share of the CO2 above 99 % purity", 0.974, 0.954, 0.994), ("c1_t_air", "air below 0.001 mbar after (min)", 7, 6, 8)]
print(f"{'quantity (run M3)':<42}{'text':>8}{'page':>9}   band")
for n, what, printed, lo, hi in TEXT:
    print(f"{what:<42}{printed:>8g}{B[n]:>9.4g}   {lo:g} to {hi:g}: {'met' if lo <= B[n] <= hi else 'missed'}")
say(f"""The page's curve follows the authors' drawn one to {B['c6_drawn_rms']:.1f} K (rms, 8 to 170 min).

**Against the thermometer.** The measured middle stands between {B['c6_low']:.1f} and {B['c6_high']:.1f} °C from 10 to 32 min, the model within {B['c6_model']:.1f} K of it. Counted as the time between 41 and 43 °C, the measured standstill lasts from {B['c6_enter']:.0f} to {B['c6_leave']:.0f} min and the modelled one from {B['c1_enters']:.0f} to {B['c1_leaves']:.0f} min; the paper's "25 min" comes without a definition. The model's waiting time is off in both directions: the measured centre leaves the standstill about {B['c1_leaves'] - B['c6_leave']:.0f} min earlier than the model, and the measured one reaches 80 °C about {B['c6_t80'] - R['M3'].passes(80.0):.0f} min later. The authors write of this run that "the temperature level of the plateau is precisely predicted, but towards the end of the process, the modeled temperature is overestimated presumably due to the inaccuracy of the binary adsorption capacities and neglected kinetics" (p. 1335); the page does not test that.""")

# %%
M3, UNI = R["M3"], R["uniform"]
T_boil, T_loaded = M.boiling_point(62.0) - M.ZERO_C, M.loaded_boiling_point(BASE) - M.ZERO_C
fig, ax = plt.subplots(figsize=(8.4, 4.8))
ax.axhline(B["c3_level"], color="C3", lw=2, label=f"heat balance by hand, {B['c3_level']:.1f} °C")
ax.axhline(T_boil, color="0.55", ls=":", lw=1.8, label=f"boiling point of water at 62 mbar, {T_boil:.1f} °C")
ax.plot(*WALL, color="0.7", lw=1.2, label="wall")
ax.plot(M3.t, M3.T_C, "C0", lw=2, label="middle, this page's model")
ax.plot(*DRAWN, "k--", lw=1.1, label="middle, authors' model (digitised)")
ax.plot(*MEAS, "ko", ms=4.5, mfc="w", label="middle, measured (digitised)")
ax.annotate("the middle stands still", (21, 41.2), (26, 25), arrowprops=dict(arrowstyle="->"))
ax.set(xlim=(0, 120), ylim=(18, 95), xlabel="time after the start of heating (min)", ylabel="temperature (°C)", title="The middle stands still within 2 K of the hand balance")
ax.legend(fontsize=8, loc="lower right")
plt.show()

# %% [markdown]
# ### R2. Why it stands still, and why there
#
# **What the authors say.** The standstill is "due to the heat sink caused by the enthalpy of H2O desorption and evaporation" (p. 1334). The jump before it is re-adsorption, which "releases heat and causes the initial, counterintuitive, steep temperature increase, as seen in Fig. 2 for M3" (p. 1336). The thesis adds: "It can be interpreted as heat transport by desorbed and re-adsorbed species from the reactor walls to its center", and, on the slow fall, "The temperature stagnation and even marginal, temporary decrease in the center of the bed during this phase is thereby explained by the heat of H2O desorption that is withdrawn from the sorbent material, since desorption during this phase is not induced by heating but rather by the partial pressure decrease" (p. 107).
#
# **What the page adds** is a reason for the temperature: the heat sink says why the middle does not warm further, the balance of uptake and heat where it stops.

# %%
_lv = lambda c=BASE, **k: M.hand_level(c, **k) - M.ZERO_C
_inputs = [_lv(replace(BASE, p=p)) for p in (60.0, 64.0)] + [_lv(replace(BASE, sorbent=replace(S, Cm0=f * S.Cm0))) for f in (0.8, 1.2)] + [_lv(dh_w=45e3), _lv(dh_w=53e3)]
_q30 = [float(S.water(303.15, M.humid(rh, 303.15))) for rh in (0.48, 0.73)]
say(f"""In the first 7 min adsorption brings {100 * (1 - B['c5_share']):.0f} % of the heat that reaches the centre cell, conduction {100 * B['c5_share']:.0f} %. So the centre moves along a straight line in the plane of temperature and water loading, the heat line, until it meets the equilibrium line of sorbent with vapour at 62 mbar. The hand balance puts that crossing at **{B['c3_level']:.1f} °C**; the modelled centre tops out at {B['c1_level']:.1f} °C, and its water loading peaks at {R['M3'].q_w.max():.1f} mol/kg (about 5.0 in Fig. 4(b)).

Two simpler guesses miss. The boiling point of pure water at 62 mbar, {T_boil:.1f} °C, is too low, because the sorbent holds its water more tightly (the thesis uses this approximation for another question, why substantially all water leaves at 95 °C at every pressure from 10 to 150 mbar: "water desorption is therefore approximatively determined by the vapor pressure of the water", p. 62). The temperature at which sorbent with its *start* loading would be in equilibrium with that vapour, {T_loaded:.1f} °C, is too high, because the middle takes up water on the way.

Inputs move the hand value by at most {max(abs(x - B['c3_level']) for x in _inputs):.1f} K: 2 mbar more or less (the paper's bound on the pressure drop, p. 1332), 20 % more or less water capacity, or a heat of adsorption of 45 or 53 instead of 49 kJ/mol keep it between {min(_inputs):.1f} and {max(_inputs):.1f} °C. The water isotherm was fitted to an earlier batch of the sorbent (supporting information, pp. S2 and S3). For the batch of this study Table S3 lists 3.0 and 5.4 mol/kg at 30 °C with 48 and 73 % humidity; the isotherm gives {_q30[0]:.1f} and {_q30[1]:.1f}, inside those 20 %.""")

# %%
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.6))
T_ = np.linspace(18, 60, 300) + M.ZERO_C
for p, c in ((13.5, "0.75"), (30.0, "0.6"), (62.0, "C3")):
    ax.plot(T_ - M.ZERO_C, S.water(T_, p), color=c, lw=2.2 if p == 62 else 1.2, label=f"equilibrium with vapour at {p:g} mbar")
T_star = B["c3_level"] + M.ZERO_C
q_star, q_0 = float(S.water(T_star, 62.0)), float(S.water(BASE.T0, BASE.p_w0))
ax.plot([20, B["c3_level"]], [q_0, q_star], "k--", label="heat line of the hand balance")
ax.plot(B["c3_level"], q_star, "k*", ms=13)
_i = M3.t <= 45
ax.plot(M3.T_C[_i], M3.q_w[_i], "C0", lw=2, label="centre in the model, 0 to 45 min")
for t in (7, 30, 45):
    ax.plot(M3.at("T_C", t), M3.at("q_w", t), "C0o", ms=5)
    ax.annotate(f"{t} min", (M3.at("T_C", t), M3.at("q_w", t)), (-34, 5) if t == 7 else (6, -3), textcoords="offset points", fontsize=8)
ax.set(xlim=(18, 60), ylim=(1.5, 6.5), xlabel="temperature (°C)", ylabel="water loading (mol/kg)", title="Water uptake ends where the heat line meets the equilibrium")
ax.legend(fontsize=7.5, loc="upper right")
_i = M3.t <= 50
for key, lab, c in (("heat", "released by adsorption (negative: used by desorption)", "C2"), ("cond", "conducted from the walls", "C1"), ("stored", "stored in the cell", "0.4")):
    bx.plot(M3.t[_i], np.cumsum(getattr(M3, key))[_i] / 1e3, c, lw=2, label=lab)
bx.set(xlabel="time (min)", ylabel="heat since the start (kJ per m³ of bed)", title="Heat budget of the centre")
bx.legend(fontsize=7.5)
fig.tight_layout()
plt.show()
print("heat since the start, kJ per m3 of bed, centre cell")
_cum = lambda k, t: float(np.interp(t, M3.t, np.cumsum(getattr(M3, k)))) / 1e3          # kJ per m3 of bed
_co2 = lambda t: _cum("heat", t) - _cum("water", t)                                       # heat of the CO2 uptake: all uptake minus water uptake
print(f"{'time (min)':>10}{'T (°C)':>9}{'conducted':>11}{'water uptake':>14}{'CO2 uptake':>12}{'all uptake':>12}{'stored':>9}")
for t in (7, 20, 25, 28, 30, 35, 40, 45):
    print(f"{t:>10}{M3.at('T_C', t):>9.1f}{_cum('cond', t):>11.0f}{_cum('water', t):>14.0f}{_co2(t):>12.0f}{_cum('heat', t):>12.0f}{_cum('stored', t):>9.0f}")
say(f"""**The middle stands still for two reasons in turn.** Up to nearly 30 min hardly any heat arrives from the walls. CO2 that comes off displaces vapour, so the vapour pressure falls and water leaves the middle and takes heat, as the authors say (p. 1336; thesis, p. 107). The middle still takes up CO2, for about 35 min (p. 1335, Fig. 4(b)), and that gives most of the heat back: {_co2(30) - _co2(7):.0f} of the {_cum('water', 7) - _cum('water', 30):.0f} kJ/m³ that the water takes between 7 and 30 min. So the temperature only sags; the hand balance with the model's gas, CO2 uptake included, at 20 and 30 min gives {M.hand_level(BASE, M3.at('p_w', 20), M3.at('p_c', 20)) - M.ZERO_C:.1f} and {M.hand_level(BASE, M3.at('p_w', 30), M3.at('p_c', 30)) - M.ZERO_C:.1f} °C. Then, from a little before 30 min, conducted heat does arrive and drives water off instead of warming the sorbent: about {round(B['c14_cond_40'] - B['c14_cond_30'], -2):.0f} kJ/m³ between 30 and 40 min in the centre cell of the 10 by 10 grid, while the centre goes from {M3.at('T_C', 30):.1f} to {M3.at('T_C', 40):.1f} °C.

**Without diffusion it stands still too, but higher.** No vapour reaches the middle, which waits for conduction: {R['D zero'].at('T_C', 7):.0f} °C at 7 min, {R['D zero'].at('T_C', 30):.1f} °C at 30 min, close to the {T_loaded:.1f} °C of sorbent that kept its start loading (Fig. S7 draws the same).

**Where the early water comes from.** Of the water that the centre cell gains up to 7 min, {100 * B['c16_z_share']:.0f} % comes along the bed and the rest by diffusion in the cross section, on this reading of Eq. 18. The uniform-gas limit, which does not say where gas enters, gives {UNI(7.0)[0]:.2f} °C at 7 min, against {M3.at('T_C', 7):.2f} °C.""")

# %% [markdown]
# ### R3. Where the hand balance holds
#
# The balance is the model's own heat balance with conduction left out. That it agrees with the model therefore follows whenever conduction is small up to that moment (R2); the scan tests only that, the CO2 left out of the gas, and how fast vapour fills the bed. **The only test against a measurement on this page is one thermocouple curve of one run.**

# %%
print("loaded at 20 °C unless noted: temperature (°C) by hand, and in the model at the start of the standstill (air in the middle down to 1 %), on 10 x 10 cells for 25, 62 and 100 mbar with 40, 58.3 and 80 %, else 5 x 5")
print(f"58.3 % is {M.humid(0.583):.2f} mbar of water; run M3 starts at {BASE.p_w0:.1f} mbar, by hand {B['c3_level']:.1f}")
print(f"{'mbar':>5}{'humidity':>10}{'loaded at':>11}{'hand':>8}{'model':>8}{'hand - model':>14}   boiling water, sorbent at its start loading")
for k in SCAN:
    c = R["air", k].case
    print(f"{k[0]:>5.0f}{100 * k[1]:>9.1f}%{k[2]:>9.0f}°C{M.hand_level(c) - M.ZERO_C:>8.1f}{M.air_out(R['air', k])[1]:>8.1f}{B['gaps'][k]:>14.2f}   "
          f"{M.boiling_point(c.p) - M.ZERO_C:.1f}, {M.loaded_boiling_point(c) - M.ZERO_C:.1f}")
say(f"""**In the nine cases** of 25, 62 and 100 mbar and 40, 58.3 and 80 % humidity, for sorbent loaded at 20 °C, the hand value lies {B['c2_min']:.1f} to {B['c2_max']:.1f} K above the start of the standstill. The authors call pressures up to 100 mbar and humidities from 40 % typical (p. 1337). Deeper vacuum and more humid air both lower the temperature of the standstill in the model; the page tests neither against a measurement. For the pressure the thesis has one, on another sorbent (a diaminosilane-grafted silica gel, loaded from air of 40 % humidity at 25 °C, in a steel cylinder 40 mm wide and high; pp. 15 and 16): "at a temperature between 40 and 60 °C, depending on desorption pressure, the profiles in the humid case flatten dramatically until the temperature reaches approximately 75 °C" (p. 38; Fig. 3-11, 50 to 150 mbar). The curves bend at a higher temperature for a higher pressure and go on rising. The page does not test the hand balance on them: it searched the text of the thesis for "SI-AEATPMS", "isotherm", "GAB" and "water adsorption" and found no water isotherm for that sorbent. A heat of adsorption of water (47 kJ/mol) and a heat capacity (0.9 kJ/kg/K) are there, as assumptions of an energy estimate (Table 3-5, pp. 43 and 44).

**Beyond that range.** At 20 mbar, and at 90 % humidity, the gap stays inside the same range; at 100 mbar and 30 % it is {B['gaps'][100.0, 0.3, 20.0]:.1f} K. At 150 and 200 mbar it grows to {B['c15_high_min']:.1f} to {B['c15_high_max']:.1f} K. Sorbent loaded at 10 °C lies {min(B['c15_cold']):.1f} to {max(B['c15_cold']):.1f} K off in the two runs at 62 mbar and {B['c15_cold_100']:.1f} K at 100 mbar and 40 % humidity, sorbent loaded at 30 °C {B['c15_warm']:.1f} K (62 mbar). At 100 mbar and 20 % humidity the middle does not stand still: it warms by another {B['c15_rise']:.1f} K in the 10 min after the air has gone; by then conduction has brought {100 * M.conduction_share(R['air', (100.0, 0.2, 20.0)], M.air_out(R['air', (100.0, 0.2, 20.0)])[0]):.0f} % of its heat.""")

# %%
fig, ax = plt.subplots(figsize=(7.6, 4.6))
p_ = np.linspace(20, 110, 60)
for rh, c in ((0.4, "C1"), (0.583, "C0"), (0.8, "C2")):
    ax.plot(p_, [M.hand_level(M.Case(p=p, p_w0=M.humid(rh))) - M.ZERO_C for p in p_], c, lw=2, label=f"by hand, {100 * rh:g} % humidity")
    ax.plot([25, 62, 100], [M.air_out(R["air", (p, rh, 20.0)])[1] for p in (25.0, 62.0, 100.0)], c + "o", label=f"model, {100 * rh:g} %")
ax.plot(p_, [M.boiling_point(p) - M.ZERO_C for p in p_], "0.55", ls=":", label="boiling point of water")
ax.errorbar([62], [0.5 * (B["c6_low"] + B["c6_high"])], yerr=[0.5 * (B["c6_high"] - B["c6_low"]) + 0.4], fmt="ks", ms=5, capsize=3, label="measured, 58.3 %, 10 to 32 min (spread and 0.4 K)")
ax.set(xlabel="pressure in the bed (mbar)", ylabel="temperature of the standstill (°C)", title="In the model the standstill follows the pressure and the humidity (loaded at 20 °C)")
ax.legend(fontsize=7.5, ncol=2)
plt.show()

# %% [markdown]
# **What hardly moves its start.** Eleven runs, besides the printed one, change the wall temperature, the width, the conductivity and the diffusivity one at a time. In the model the conductivity and the width mostly stretch time, so for them a fixed start is close to an identity; the wall temperature is the real variation.

# %%
print("run (5 x 5 cells)                start (°C)   air down to 1 % after about (min)")
for name, (t, T) in B["at"].items():
    print(f"{name:<32}{T:>9.2f}{t:>14.0f}")
print("one step beyond:")
for name, h in R["beyond"].items():
    print(f"{name:<32}{M.air_out(h)[1]:>9.2f}{M.air_out(h)[0]:>14.0f}")
_b = [M.air_out(h)[1] for h in R["beyond"].values()]
say(f"""The start stays between {B['c4_low']:.2f} and {B['c4_high']:.2f} °C in the twelve runs and between {min(_b):.2f} and {max(_b):.2f} °C one step further out. What changes is the **end**. The centre passes 43 °C after {B['end']['as printed']:.0f} min as printed, {B['end']['wall to 75 °C']:.0f} min with the wall at 75 °C, {B['end']['wall to 110 °C']:.0f} min with the wall at 110 °C, {B['end']['conductivity 89 mW/m/K']:.0f} min with twice the conductivity and {B['end']['width 36 mm']:.0f} min at half the width.

The later part does move: until that moment the middle sags to {B['low']['as printed']:.1f} °C as printed, {B['low']['wall to 75 °C']:.1f} °C with the wall at 75 °C and {B['low']['wall to 110 °C']:.1f} °C at 110 °C. At 18 mm it does not stand still: it goes from 41 to 43 °C in {R['width', 18.0].passes(43.0) - R['width', 18.0].passes(41.0):.1f} min.

The moment at which the air is gone is the same on 10 and 20 cells in run M3 ({M.air_out(R['ladder'][10])[0]:.1f} and {M.air_out(R['ladder'][20])[0]:.1f} min); at 25 mbar it depends on the grid and carries no claim.""")

# %% [markdown]
# ### R4. What diffusion does in the model
#
# The supporting information (Fig. S7) draws the centre temperature for no diffusion, half, once and twice the printed diffusivity. The authors read from it that "the temperature profile for the case of zero diffusion differs significantly, which indicates that heat transfer is strongly controlled by diffusion and underlines its importance for process design", and that the three others "do not differ significantly from each other, justifying the simplifications aforementioned" (p. 1335).

# %%
fig, ax = plt.subplots(figsize=(7.6, 4.4))
for (k, off, lab), c in zip((((1, 0), 0, "no diffusion to $D_0$"), ((2, 1), 1, "$D_0$ to $2 D_0$")), ("C0", "C3")):
    ax.plot(LEVELS, S7[k[0]] - S7[k[1]], c + "o", ms=5, label=f"{lab}: drawn in Fig. S7 (digitised)")
    ax.plot(LEVELS, B["curves"]["density"][off], c + "-", label=f"{lab}: printed law")
    ax.plot(LEVELS, B["curves"]["fraction"][off], c + "--", label=f"{lab}: mole fraction form")
ax.set(xlabel="temperature passed by the centre (°C)", ylabel="extra time (min)", title="The printed law gives the gaps of Fig. S7", ylim=(-0.4, 7.4))
ax.legend(fontsize=7.5, ncol=2, loc="upper center")
plt.show()
say(rf"""**The drawn curves correspond to the printed law.** Over the 17 temperatures read from the figure the gap between $D_0$ and $2D_0$ differs by {B['c7_density']:.2f} min (rms) with the density form and by {B['c7_fraction']:.1f} min with the mole fraction form; the gap between no diffusion and $D_0$ by {B['c7_zero_density']:.2f} and {B['c7_zero_fraction']:.1f} min. The reading error of a gap is 0.2 min. On 20 by 20 cells, in one run outside this notebook, the two numbers are 0.11 and 1.5 min. The fourth curve, $D_0/2$, touches the one for $D_0$ over most of its length and is not scored.

**Which term makes the gap.** In vapour of one species at one pressure the density falls where the temperature rises, so the printed law has a flux in it, and the last term of the heat balance is then a heat sink that grows with $D$. With that term left out, $D_0$ and $2D_0$ pass 80 °C within {B['c7_no_term']:.2f} min of each other.

The two forms differ by a flux of the gas as a whole: $D\,\nabla(c\,y_i) = D\,c\,\nabla y_i + y_i\,D\,\nabla c$, with $c = p/(RT)$ and $y_i = p_i/p$ (the gas volume fraction left aside). In the model gas moves within the cross section by diffusion only (assumption 1, p. 1332), so in the printed law this part stays; a free flow there would take it up, and both forms would then give the same fluxes. The page does not compute that case. The effect is small beside the run: {R['density', 2.0].passes(80.0) - R['density', 1.0].passes(80.0):.1f} of {R['density', 1.0].passes(80.0):.0f} min between $D_0$ and $2D_0$.

**It does not touch the message.** The level at 7 min is {R['density', 1.0].at('T_C', 7):.2f} °C in one form and {R['fraction', 1.0].at('T_C', 7):.2f} °C in the other. With mole fractions the curves for half, once and twice $D_0$ pass 80 °C within {B['c8_fraction']:.2f} min, which supports the authors' statement that the exact value of $D_0$ matters little; with the printed law they are {B['c8_density']:.1f} min apart.

**What the vapour is worth.** With diffusion the middle is warm early but passes 80 °C {B['c9_delay_fraction']:.1f} min (mole fractions) to {B['c9_delay_density']:.1f} min (printed law) *later* than without, which Fig. S7 draws too: the early warmth is no gain. Up to 80 °C the centre takes the same conducted heat with and without diffusion ({B['c9_cond_80']:.1f} MJ per m³ of bed), since what the uptake released is taken back when the water leaves; but with diffusion that heat arrives later, {B['c9_cond_30']:.1f} against {B['c9_cond_30_zero']:.1f} MJ/m³ by 30 min (in the centre cell of this grid, whose size sets the first number). So diffusion "strongly" controls the heat transfer (p. 1335), as the authors write: at 7 min the middle is at {R['M3'].at('T_C', 7):.0f} °C with it and {R['D zero'].at('T_C', 7):.0f} °C without, but the gain turns into a delay. In return {100 * B['c9_co2_fraction']:.1f} % (mole fractions) or {100 * B['c9_co2_density']:.1f} % (printed law) more CO2 has left after 150 min, and the air is purged within minutes.""")

# %% [markdown]
# ### R5. The waiting time
#
# How long the whole desorption takes for other widths is in the thesis (section 5.3.4, p. 120 and Fig. 5-26), from the same model: the time after which "95% of the total CO2 desorption capacity was reached", which "increases from 16 minutes for a side length of 18 mm to 81 minutes for a side length of 72 mm". The page finds the four points again. Here 95 % is taken of the CO2 that has left at the end of each run, when the release has died out.

# %%
print("side (mm)   thesis, Fig. 5-26 (min)   this page (min)")
for w, t in zip(W_MM, W_T95):
    print(f"{w:>8.0f}{t:>18.1f}{B[f'c10_t{w:.0f}']:>22.1f}")
say(f"""The largest difference is {B['c10_gap']:.1f} min. From 18 to 72 mm the time grows {B['c10_t72'] / B['c10_t18']:.1f} times, not 16 times: the wall itself needs 10 to 20 min to get hot. With the same wall curve for every width, the time goes with the square of the width only if the wall is hot at once: an identity of the equations, so that with such a wall the middle of the 72 mm bed reaches 80 °C after 4 times the time of the 36 mm bed. The model lets CO2 leave the sorbent at once, which the authors justify by heating times "in the order of hours" (p. 1333); the narrowest beds are outside that.""")

# %% [markdown]
# ## Validation
#
# 1. **Conduction alone.** Sorbent that holds nothing, with a wall that is hot at once, has a closed form: the product of two slab solutions.
# 2. **Another set of equations.** With mole fractions and four times the diffusivity the model should approach the uniform-gas limit, which has no diffusivity and no outflow per cell. Both routes use the same functions for the isotherms and the heat capacity; only the check values guard those.
# 3. **Grid, time step and amounts.** Orders are from three levels (self-convergence). What leaves equals what was there minus what is left: an identity of the scheme, not a test.

# %%
CV80 = float(load_data("check_values.csv", page=PAGE).set_index("name").value["printed_t80_min"])
B["c12_limit"] = abs(B["limit_t80"] - CV80)
print("grid ladder, run M3, steps of 5 and 15 s")
print(f"{'cells a side':>12}{'T at 7 min':>12}{'T at 30 min':>13}{'80 °C after':>13}{'CO2 at 75 min':>15}")
for n, v in B["ladder"].items():
    print(f"{n:>12}{v[0]:>12.3f}{v[1]:>13.3f}{v[2]:>13.1f}{v[3]:>15.1f}")
say(f"""Conduction alone: within {B['c11_inert']:.2f} K of the closed form at 10, 20 and 30 min. Uniform-gas limit: within {B['c11_T']:.3f} K at 7, 20 and 30 min and {B['c11_t80']:.2f} min at 80 °C; released CO2 within {100 * B['c11_co2']:.2f} % (mole fractions at $D_0$). Observed order of the 80 °C time: {B['c12_order']:.1f}; from 10 to 20 cells it changes by {B['c12_change']:.2f} min. The change allowed before the run was 0.1 min: **{'met' if B['c12_change'] < 0.1 else 'missed'}**. Extrapolated to zero cell size and zero time step the time is {B['limit_t80']:.1f} min; the second code gives {CV80:.1f} min (a difference of {B['c12_limit']:.2f} min; the limit of 0.1 min was chosen after the run). The run used on this page gives {R['M3'].passes(80.0):.1f} min, so its times to 80 °C are good to about {abs(R['M3'].passes(80.0) - B['limit_t80']):.1f} min, and no sentence on this page hangs on less than 0.5 min, except differences between two runs on the same grid. Steps of 5 and 15 s instead of 2.5 and 7.5 s change the top of the standstill by {B['c12_level']:.3f} K and the 80 °C time by {abs(R['M3'].passes(80.0) - R['ladder'][10].passes(80.0)):.2f} min. Amounts close to round-off (below 1e-10 of the content).""")

# %%
# Reuse: another sorbent, with MADE-UP constants, first by hand and then in the full model.
OTHER = M.Case(p=40.0, p_w0=M.humid(0.6), sorbent=M.Sorbent(Cm0=0.0150, c_s=1500.0, dh_w=46e3))
_o = OTHER.sorbent
T_hand = M.standstill(40.0, 20.0, OTHER.p_w0, _o.water, _o.dh_w, _o.c_s, float(_o.co2(OTHER.T0, OTHER.p_w0, OTHER.p_c0)))
T_full = M.air_out(air(OTHER, WALL))[1]
REUSE = lambda q: abs(M.standstill(62.0, 20.0, 13.5, S.water, S.dh_w, S.c_s, q) - B["c3_level"])
B["c18_same"], B["c18_example"] = REUSE(float(S.co2(BASE.T0, 13.5, 0.4))), T_hand - T_full
print(f"made-up sorbent, 40 mbar, loaded at 20 °C and 60 % humidity: {T_hand:.1f} °C by hand, {T_full:.1f} °C in the full model")
for bad in (dict(p=10.0), dict(p_w_load=30.0), dict(dh_w=-1.0)):
    try:
        M.standstill(**{**dict(p=62.0, T_load=20.0, p_w_load=13.5, water_loading=S.water, dh_w=S.dh_w, c_s=S.c_s), **bad})
    except ValueError as e:
        print(f"{bad}: refused ({str(e)[:72]}...)")

# %%
# Claims, each with its rule.
chosen = lambda note: dict(basis="chosen", note=note)
for n, what, printed, lo, hi in TEXT:
    claims.bound(n, B[n], min=lo, max=hi, **chosen(f"text of the paper: {printed:g}; width set with the value known"))
claims.bound("c2_rule_min", B["c2_min"], min=0.0, max=1.5, **chosen("hand minus model in nine cases; follows from Eq. 26 when conduction is small"))
claims.bound("c2_rule_max", B["c2_max"], min=0.0, max=1.5, **chosen("as c2_rule_min"))
claims.bound("c4_spread", B["c4_spread"], max=0.2, **chosen("K, over twelve runs"))
claims.bound("c4_sag", B["c4_sag"], min=0.5, **chosen("K, lowest temperature of the middle with the wall at 75 minus with the wall at 110 °C"))
claims.bound("c4_sooner", B["c4_sooner"], min=1.0, **chosen("min; hotter wall, narrower bed, better conductor each end the standstill sooner"))
claims.bound("c5_share", B["c5_share"], max=0.05, **chosen("conducted share of the centre's heat up to 7 min"))
claims.bound("c6_model", B["c6_model"], max=1.5, **chosen("K, measured points from 10 to 32 min; set with the value known"))
claims.bound("c6_over_min", B["c6_over_min"], min=-1.5, max=1.5, **chosen("K, hand level minus highest measured point; set with the value known"))
claims.bound("c7_density", B["c7_density"], max=0.25, **chosen("min, rms over 17 levels; set with the value known"))
claims.bound("c7_zero_density", B["c7_zero_density"], max=0.25, **chosen("min, rms over 17 levels"))
claims.bound("c7_fraction", B["c7_fraction"], min=1.0, **chosen("min, rms over 17 levels"))
claims.bound("c7_no_term", B["c7_no_term"], max=0.2, **chosen("min, gap at 80 °C without the heat term"))
claims.bound("c8_fraction", B["c8_fraction"], max=0.3, **chosen("min, spread at 80 °C from D0/2 to 2 D0"))
for f in ("density", "fraction"):
    claims.bound(f"c9_delay_{f}", B[f"c9_delay_{f}"], min=3.0, max=6.0, **chosen("min; set with the value known"))
    claims.bound(f"c9_co2_{f}", B[f"c9_co2_{f}"], min=0.05, max=0.11, **chosen("extra CO2 at 150 min; set with the value known"))
claims.bound("c9_cond_80_gap", B["c9_cond_80_gap"], max=0.03, **chosen("relative, conducted heat up to 80 °C with and without diffusion"))
claims.bound("c10_gap", B["c10_gap"], max=2.0, **chosen("min, each of the four points of Fig. 5-26"))
claims.bound("c10_square", B["c10_square"], max=1e-3, basis="identity", note="stepped wall: width enters only as its square")
claims.bound("c11_T", B["c11_T"], max=0.1, **chosen("K, against the uniform-gas limit"))
claims.bound("c11_t80", B["c11_t80"], max=0.2, **chosen("min, against the uniform-gas limit"))
claims.bound("c11_co2", B["c11_co2"], max=0.01, **chosen("relative, against the uniform-gas limit"))
claims.bound("c11_inert", B["c11_inert"], max=0.2, **chosen("K, against the closed form of conduction"))
claims.bound("c12_order", B["c12_order"], min=1.5, max=2.5, basis="theory", note="self-convergence on 5, 10 and 20 cells")
claims.bound("c12_limit", B["c12_limit"], max=0.1, **chosen("min, 80 degC time extrapolated to zero cell size and zero step against the second code; set after the run"))
claims.value("c12_change", B["c12_change"], rtol=0.1, unit="min", note="80 degC time, 10 to 20 cells")
claims.bound("c12_level", B["c12_level"], max=0.03, **chosen("K, doubling the time step"))
claims.bound("c13_closure", B["c13_closure"], max=1e-9, basis="identity", structural=True, note="holds by construction of the scheme")
claims.bound("c18_same", B["c18_same"], max=1e-6, basis="tolerance", note="K, the reusable function against the page's hand balance")
claims.value("c3_level", B["c3_level"], rtol=1e-6, unit="degC")
for n, x, tol in (("c2_min", B["c2_min"], 0.06), ("c2_max", B["c2_max"], 0.06), ("c6_gap_low", B["c6_over_min"], 0.06), ("c6_gap_high", B["c6_over_max"], 0.06), ("c6_low", B["c6_low"], 0.01),
                  ("c6_high", B["c6_high"], 0.01), ("c6_enter", B["c6_enter"], 0.05), ("c6_leave", B["c6_leave"], 0.02), ("c6_band", B["c6_band"], 0.02), ("c6_t80", B["c6_t80"], 0.01),
                  ("c6_cross", B["c6_cross"], 0.01), ("c1_leaves", B["c1_leaves"], 0.02), ("c1_band", B["c1_band"], 0.02), ("c4_low", B["c4_low"], 0.002), ("c4_high", B["c4_high"], 0.002),
                  ("c14_cond_30", B["c14_cond_30"], 0.1), ("c14_cond_40", B["c14_cond_40"], 0.1), ("c14_water_7", B["c14_water_7"], 0.02), ("c15_cold_max", max(B["c15_cold"]), 0.05),
                  ("c15_cold_min", min(B["c15_cold"]), 0.05), ("c15_cold_100", B["c15_cold_100"], 0.05), ("c19_pass", B["c19_pass"], 0.05), ("c19_after", B["c19_after"], 0.1),
                  ("c9_cond_80", B["c9_cond_80"], 0.03), ("c9_cond_30", B["c9_cond_30"], 0.1), ("c9_cond_30_zero", B["c9_cond_30_zero"], 0.03), ("c15_warm", B["c15_warm"], 0.1), ("c15_high_min", B["c15_high_min"], 0.05), ("c15_high_max", B["c15_high_max"], 0.03),
                  ("c15_rise", B["c15_rise"], 0.1), ("c16_z_share", B["c16_z_share"], 0.05), ("c10_t18", B["c10_t18"], 0.02), ("c10_t36", B["c10_t36"], 0.02), ("c10_t54", B["c10_t54"], 0.02),
                  ("c10_t72", B["c10_t72"], 0.02), ("c18_dp", B["c18_dp"], 0.03), ("c18_drh", B["c18_drh"], 0.03), ("c18_example", B["c18_example"], 0.1), ("c20_released", B["c20_released"], 0.03), ("c20_co2", B["c20_co2"], 0.03), ("c20_water", B["c20_water"], 0.03)):
    claims.value(n, x, rtol=tol)
# numbers typed in the opening
claims.says("between 1 and 2", "c6_gap_low"), claims.says("between 1 and 2", "c6_gap_high"), claims.says("30", "c6_band")

# %% [markdown]
# **Break table.** Each row puts one defect or one rival reading into the runs or the balance and recomputes the claims. `c13_closure` (what leaves equals what was there minus what is left) holds by construction, so no row can fail it.

# %%
t_ = time.time()
spoil = lambda **k: {**R, **k}
ZERO, RH40 = R["D zero"], M.BedModel(with_(p_w0=M.humid(0.4)), WALL, dt=(5.0, 15.0)).run(180.0)
_swap = {**R, **{("density", f): R["fraction", f] for f in (0.5, 1.0, 2.0)}, **{("fraction", f): R["density", f] for f in (0.5, 1.0, 2.0)}}
_boil = T_boil - B["c3_level"]
ROWS = [
    ("no diffusion", ["run"], spoil(M3=ZERO), {}),
    ("diffusion in the run called no diffusion", ["run"], {**R, "D zero": R["M3"]}, {}),
    ("loaded from air of 40 % humidity", ["run", "measured"], spoil(M3=RH40), {}),
    ("no diffusion, in the curve 'with diffusion'", ["diffusion"], {**R, ("density", 1.0): ZERO, ("fraction", 1.0): ZERO}, {}),
    ("the two forms of the diffusion law swapped", ["diffusion"], _swap, {}),
    ("the heat term kept in the run without it", ["diffusion"], {**R, ("no term", 2.0): R["density", 2.0], ("no term", 1.0): R["density", 1.0]}, {}),
    ("heat capacity of the sorbent doubled, by hand only", ["hand"], R, dict(c_s=2 * S.c_s)),
    ("heat of adsorption halved, by hand only", ["hand"], R, dict(dh_w=0.5 * S.dh_w)),
    ("loaded dry, by hand only", ["hand"], R, dict(start_dry=True)),
    ("boiling point of water as the level", ["measured"], R, dict(level=T_boil)),
    ("thermometer 1 K high", ["measured"], R, dict(shift=1.0)),
    ("air of 58.3 % humidity in the run called 20 %", ["hand"], {**R, ("air", (100.0, 0.2, 20.0)): air(M.Case(p=100.0, p_w0=M.humid(0.583)), WALL, n=5, minutes_after=10.5)}, {}),
    ("runs at 25 mbar and at 40 % humidity among the twelve", ["level"], spoil(vary={**R["vary"], "25 mbar": R["air", (25.0, 0.583, 20.0)], "40 %": R["air", (62.0, 0.4, 20.0)]}), {}),
    ("loaded at 40 % humidity and held at 100 mbar in all twelve runs", ["level"], spoil(vary={k: R["air", (100.0, 0.4, 20.0)] for k in R["vary"]}), {}),
    ("a cooler wall called hotter", ["level"], spoil(end={**R["end"], "wall to 110 °C": hot(*VARY["wall to 75 °C"], 43.5, dt=(5.0, 15.0))}), {}),
    ("wall hot at once in the width study", ["width"], {**R, **{("width", w): None for w in W_MM}}, {}),
    ("drawn wall in the square law", ["width"], spoil(square=(R["M3"], R["width", 36.0])), {}),
    ("conductivity 5 % higher in the uniform-gas route", ["numerics"], spoil(uniform=M.uniform_gas(BASE, WALL, 150.0, k_factor=1.05)), {}),
    ("CO2 loading 20 % lower in the uniform-gas route", ["numerics"], spoil(uniform=M.uniform_gas(BASE, WALL, 150.0, co2_law=0.8)), {}),
    ("heat of adsorption 5 % higher in the uniform-gas route", ["numerics"], spoil(uniform=M.uniform_gas(sorb(dh_w=1.05 * S.dh_w), WALL, 150.0)), {}),
    ("closed form with a wall 1 K hotter", ["numerics"], spoil(T_step=93.46), {}),
    ("wall a whole cell away on the grid ladder", ["numerics"], spoil(ladder={n: hot(with_(half_wall=False), WALL, 80.5, n=n, dt=(5.0, 15.0)) for n in (5, 10, 20)}), {}),
    ("steps of 60 s", ["numerics"], {**R, "coarse step": M.BedModel(BASE, WALL, dt=(60.0, 60.0)).run(80.5)}, {}),
    ("the printed wall in the run with a wall to 60 °C", ["hand"], spoil(cool=M.BedModel(COOL, WALL, n=5, dt=(5.0, 15.0)).run(80.0)), {}),
]
EXTRA = ("CO2 loading forgotten in the reusable function", "twice the heat of adsorption in the full model of the example",
         "80 °C time of the uniform-gas limit taken for the limit of the grid")
claims.define_rows([r[0] for r in ROWS] + list(EXTRA))
RENAME = {"c2_rule_min": "c2_min", "c2_rule_max": "c2_max", "c6_gap_low": "c6_over_min", "c6_gap_high": "c6_over_max"}
BREAK = []
for label, groups, runs, kw in ROWS:
    new = {}
    for g in groups:
        if label.startswith("wall hot at once"):       # the stepped run at 72 mm, scaled by the square
            t = np.array([M.time_of_co2(R["step 72"]) * (w / 72.0) ** 2 for w in W_MM])
            new = {f"c10_t{w:.0f}": x for w, x in zip(W_MM, t)} | {"c10_gap": float(np.abs(t - W_T95).max())}
        else:
            new.update(GROUPS[g](runs, **kw))
    if "limit_t80" in new:
        new["c12_limit"] = abs(new["limit_t80"] - CV80)
    if "c15_cold" in new:
        new["c15_cold_min"], new["c15_cold_max"] = min(new["c15_cold"]), max(new["c15_cold"])
    for name in claims.metrics:
        x = new.get(RENAME.get(name, name))
        if x is not None and name != "c13_closure":
            BREAK.append((label, name, x, claims.breaks(label, name, x)))
BREAK.append((EXTRA[0], "c18_same", REUSE(0.0), claims.breaks(EXTRA[0], "c18_same", REUSE(0.0))))
_x = T_hand - M.air_out(air(replace(OTHER, sorbent=replace(_o, dh_w=2 * _o.dh_w)), WALL))[1]
BREAK.append((EXTRA[1], "c18_example", _x, claims.breaks(EXTRA[1], "c18_example", _x)))
_x = abs(B["limit_t80"] - M.one_root(lambda t: UNI(t)[0] - 80.0, 40.0, 110.0))
BREAK.append((EXTRA[2], "c12_limit", _x, claims.breaks(EXTRA[2], "c12_limit", _x)))
print(f"{'defect or rival reading':<58}{'fails':>6}  examples (claim: value with the defect)")
for label in [r[0] for r in ROWS] + list(EXTRA):
    hit = [(n, x) for l, n, x, c in BREAK if l == label and c]
    print(f"{label:<58}{len(hit):>6}  " + "; ".join(f"{n}: {x:.3g}" for n, x in hit[:3]))
_open = sorted(set(claims.metrics) - {n for _, n, _, c in BREAK if c})
print(f"\n{len(ROWS) + len(EXTRA)} rows; claims that no row fails: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s, of which runs {T_RUNS:.0f} s and break table {time.time() - t_:.0f} s)")

# %% [markdown]
# **What the page does not claim.** That other sorbents stand still at 42 °C. That the temperature of the standstill of this sorbent is measured at any other pressure or humidity than those of run M3. That the waiting times of the model are right: in the one run they are not, and the page does not establish why (the authors' presumption is quoted in R1). That vapour does no good: more CO2 leaves with it. Anything about cost or ageing. Figs. 3(b), 4(b) (but for its peak in R2), S6 and S8 to S10 show the same run and are not scored; Fig. 5 gives no temperature.
#
# **Sources read.** The article and its supporting information in full; of the thesis, pages 15, 16, 38, 39, 43, 44, 62, 74, 86, 87, 94, 100, 107, 120 and 121. The text of the whole thesis was searched for "plateau", "stagnation", "standstill" and "flatten": none of the passages calculates that temperature. Not consulted: Gebald et al. (2014), Environ. Sci. Technol. 48, 2497-2504, and Wagner and Pruss (1993).

# %% [markdown]
# ## What pymrm adds
#
# The coupled model: four fields in two space directions, isotherms that couple all fields in every cell, an outflow fixed only by the constant pressure and a wall temperature that changes every step, in one Newton system. What does not need pymrm is the message: the hand balance is one root, and the uniform-gas limit is a short `scipy` function.
#
# New compared with the paper and the thesis pages read: the temperature at which the standstill starts, from a balance by hand, the range in which it holds (that the middle stops warming fast at a higher temperature when the pressure is higher is measured in the thesis, on another sorbent, pp. 38 and 39), and the term behind the gap between two curves of Fig. S7.

# %% [markdown]
# ## Reuse
#
# **1. The level for another bed.** `standstill` in `model.py` takes the pump pressure, the loading temperature and water pressure, a water isotherm as a function, the heat of adsorption and the heat capacity:
#
# ```python
# from model import standstill, humid
# T = standstill(p=40, T_load=20, p_w_load=humid(0.6, 293.15), water_loading=my_isotherm, dh_w=46e3, c_s=1500, q_co2=1.0)
# ```
#
# It refuses a heat of adsorption or a heat capacity in the wrong unit, a pump pressure not above the water pressure of the loading air and other impossible inputs, and it warns outside 25 to 100 mbar, loading between 19.5 and 21 °C and 40 to 80 % humidity, and it warns when `water_loading` at the loading state gives less than 0.5 or more than 30. `water_loading(T, p_w)` is called with `T` in K and `p_w` in mbar and must return mol per kg of dry sorbent, and nan where the law has no value (a GAB law beyond its pole); `T_load` is in °C, `p` and `p_w_load` in mbar, and `q_co2` is in mol/kg of dry sorbent. `humid(rh, T0)` gives the water pressure of air of relative humidity `rh` (0 to 1) at the temperature `T0` in K, unlike `T_load`; without `T0` it takes 20 °C, whatever `T_load` is. The function `standstill` does not know whether your bed fills with vapour before heat arrives.

# %%
_c = lambda **k: M.hand_level(BASE, **k) - B["c3_level"] - M.ZERO_C
_T_meas = 0.5 * (B['c6_low'] + B['c6_high'])                  # the measured middle, to read the hand balance backwards
_p_back = M.one_root(lambda p: _lv(replace(BASE, p=p)) - _T_meas, 30.0, 100.0)
_rh_back = M.one_root(lambda rh: _lv(replace(BASE, p_w0=M.humid(rh))) - _T_meas, 0.3, 0.85)
_sl = lambda iso, q_co2=float(S.co2(BASE.T0, BASE.p_w0, BASE.p_c0)): M.standstill(BASE.p, 20.0, BASE.p_w0, iso, S.dh_w, S.c_s, q_co2=q_co2)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _kg, _g = (_sl(lambda T, p, f=f: f * S.water(T, p)) for f in (M.M_W, 1e3 * M.M_W))
    _co2_g = _sl(S.water, q_co2=1e3 * M.M_C * float(S.co2(BASE.T0, BASE.p_w0, BASE.p_c0)))
_pass, _a = R["narrow"].passes(B["c19_hand"]), M.air_out(R["narrow"])
say(f"""A wrong unit of the isotherm or of `q_co2` gives a plausible temperature, not an error. For run M3 ({B['c3_level']:.1f} °C): an isotherm in kg/kg gives {_kg:.1f} °C and one in g/kg {_g:.1f} °C, both warned about; `q_co2` in g/kg gives {_co2_g:.1f} °C, unwarned.

Tried above on a sorbent with made-up constants: {T_hand:.1f} °C by hand against {T_full:.1f} °C in the full model. Around run M3 one mbar more moves the temperature by {B['c18_dp']:+.2f} K, one point of humidity by {B['c18_drh']:+.2f} K and a heat capacity 10 % higher by {_c(c_s=1.1 * S.c_s):+.2f} K.

The range was checked with one wall curve (to {WALL[1].max():.1f} °C) and one width ({1e3 * BASE.width:.0f} mm); the function knows neither. At {COOL.p:.0f} mbar and 40 % humidity with the wall scaled to 60 °C the middle never stands still in the model: it passes the hand value of {B['c19_hand']:.0f} °C after {B['c19_pass']:.0f} min and is {B['c19_after']:.1f} K above it at {R['cool'].t[-1]:.0f} min. In a narrow bed the standstill is short: at the same pressure and humidity, with the printed wall, the middle of a bed of 36 mm is at {_a[1]:.1f} °C when its air is gone after {_a[0]:.0f} min, passes the hand value after about {_pass:.0f} min and is at {R['narrow'].at('T_C', _pass + 5.0):.0f} °C 5 min later.

**2. Reading a thermocouple in the middle of such a bed.**

- *The temperature of the standstill* depends on the pressure in the bed and on the humidity **and temperature** of the air the bed was loaded from. One reading cannot tell these causes apart, and the hand balance read backwards is biased: the measured {_T_meas:.1f} °C of run M3 would give about {_p_back:.0f} mbar instead of 62, or about {100 * _rh_back:.0f} % humidity instead of 58.3.
- *Its end* tells that heat from the walls now outruns what desorption takes up in the middle. It is not the end of the desorption. Of the CO2 that the run releases (all that has left by its end, {R['M3'].t[-1]:.0f} min, the 1100 ml of the paper's text), {100 * (1 - B['c20_released']):.0f} % is still in the bed when the middle passes 43 °C in run M3, and the middle holds {100 * B['c20_water']:.0f} % of its start loading of water and {B['c20_co2']:.2f} times its start loading of CO2.
- *What this page does not know.* One run with one sorbent is all that it tests the hand balance on (the curves of the thesis, p. 38, are another sorbent's), and in that run the model's waiting times are off.""")

# %% [markdown]
# **Related pages:** `J1.15` (steam purge on the same sorbent), `J1.21` (a bed that keeps its heat), `J1.12`, `J1.16` and `J1.26` (columns in thermal and vacuum swing), `J8.1` (drying under vacuum).

# %%
claims.report();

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
# title: "Flame front in a bed of bark (Tinaut et al. 2008): what the bed behind the flame tells"
# description: "A flame front travels down a bed of bark against the air. A model with the front speed as an unknown meets the measured speed with and without heat loss to the tube wall; the measured cooling of the bed behind the flame asks for some loss, but does not fix its size."
# categories: [sec:D, struct:S5, struct:S7, struct:S10, struct:S4, tier:T2, data:tier4]
# date: 2026-12-31
# ---
#
# # Flame front in a bed of bark (Tinaut et al. 2008): what the bed behind the flame tells
#
# **Catalog ID:** `D3.12` · **Structures:** `S5`, `S7`, `S10`, `S4` · **Tier:** T2
#
# **The speed of a flame in a packed bed does not tell how much heat the tube wall takes; the cooling of the bed
# behind the flame tells more.** In a 50 mm tube fed with 0.10 m/s of air, the flame moved down a bed of 9 mm bark
# at 13.5 mm/min (Tinaut et al. 2008). A one-dimensional model of the front meets that speed with no heat to the
# wall and also with 43 % of the heat lost to it, but 145 mm behind the flame these two put the bed at 1142 and
# 657 K, where the thermocouples read about 900 K. Fitted to the speed and that reading, the wall takes about a
# quarter of the heat with the base inputs of this page. The paper does not print all inputs: over the other
# values tried here, with the heat transfer from gas to particles inside the range that the paper names, the share
# runs from 6 to 48 %, so the reading asks for some heat loss but does not fix its size.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.12-tinaut-bark-flame-front"  # equals the page directory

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
import contextlib
import io
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gallery_utils import (Claims, assert_check_values, cite_data, load_data,
                           load_meta)
import model as M
from model import (BarkFront, Closures, fit_to_tail, fit_without_wall,
                   gasification_cooling, heat_left, make_faces, make_tube)

T_START = time.time()
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])

# %% [markdown]
# ## Background
#
# A **top-lit bed** is a packed bed of solid fuel that is lit on top while air enters at the bottom. The flame then
# travels down, against the air. Its **front speed** is the speed at which it moves into the fresh fuel. Heated bark first
# dries, then gives off combustible gas and tar, here called **volatiles**, and leaves **char**, a solid that is nearly pure
# carbon. The volatiles burn with the oxygen; behind the flame there is no oxygen left, and the hot char can only react
# with the CO2 and the steam (**gasification**), which takes up heat.
#
# Tinaut, Melgar, Pérez and Horrillo (2008) burned pine bark in such a tube, 50 mm wide and 700 mm long, at three particle
# sizes and three air flows, and built a one-dimensional steady model of it. Eight thermocouples, 30 mm apart, stick
# "only 5 mm" into the bed (p. 1081). The drawing of the apparatus (Fig. 3, p. 1082) shows insulation around the tube.
#
# The question of this page: what do the front speed and the bed behind the flame tell about the heat that the tube wall
# takes? The paper itself says that behind the flame "the solid and gas temperatures diminish, mainly due to the heat losses
# at the gasifier wall" (p. 1085, of its model), and names "the energy consumption by the chemical reduction reactions and
# the heat loss through the wall of the gasifier" together (p. 1086). It explains that the measured temperature is lower than
# the computed one "because the temperature was measured very near to the gasifier wall (5 mm deep)" (p. 1083). It gives no
# number for the loss, and does not discuss whether the speed fixes it.

# %% [markdown]
# ## The published model
#
# Table 1 of the paper (p. 1078) has balances for each species, for the pressure and for the energy of solid and gas; Tables 2
# to 5 give reactions and rate constants, Table 6 (p. 1081) the properties. **The paper does not print** the void fraction and
# the density of the bed, the absorption coefficient for radiation and the emissivity, the coefficients to the wall, the
# inlet temperature, the composition of the volatiles, the front-speed condition of its steady model, or the spread of the
# repeated runs. The heat transfer between gas and particles is "multiplied by empirical factors with values in the range
# 0.02-1" (p. 1084); the factor used is not given. So the authors' model cannot be rebuilt, and this page does not try. It uses a
# smaller front model with the printed kinetics and properties, and lists every input that it had to choose.
#
# **The model of this page.** The frame moves with the front, $x$ runs from the fresh fuel to the char, and solid and gas both
# flow towards $+x$; the solid with the front speed $V$. With $T_s$, $T_g$ the temperatures of particles and gas:
#
# $$\frac{d(V H_s)}{dx} = \frac{d}{dx}\Big(k_s\frac{dT_s}{dx}\Big) + k_a\,(I^+ + I^- - 2\sigma T_s^4) - Q - q_{w,s} - X$$
#
# $$\frac{d}{dx}\sum_i n_i h_i(T_g) = \frac{d}{dx}\Big(\varepsilon K_g\frac{dT_g}{dx}\Big) + Q - q_{w,g} + X, \qquad
# \pm\frac{dI^\pm}{dx} = k_a(\sigma T_s^4 - I^\pm)$$
#
# - $H_s$ and $h_i$ are total enthalpies, formation included, so the heats of reaction need no separate term; complete
#   burning gives the two printed heating values. $X$ is the enthalpy that passes from the particles to the gas with the
#   steam, the volatiles and the products of the char.
# - $Q = \zeta\,(Nu\,K_g/d_p)\,a\,(T_s - T_g)$ is the heat from particles to gas; $\zeta$ is the empirical factor mentioned above.
# - $q_{w,s} + q_{w,g}$ is the heat to the wall, with one coefficient $u$ split between particles (36.4 %) and gas (63.6 %, in proportion to the air flux).
# - $I^+$ and $I^-$ are the two streams of thermal radiation through the bed.
# - Mass balances for moisture, dry fuel and char, for O2, CO2, H2O, CO and H2, and for the unburnt volatiles. Char burns to
#   CO, as Table 2 prints it. The gas burns as fast as fuel and oxygen mix, over a **mixing length** $l_m$.
# - The front speed is one more unknown, with one more equation: $T_s = 500$ K at $x = 0.05$ m. That point is "the front" below.
#
# | symbol | code | symbol | code |
# |---|---|---|---|
# | $V$ | `BarkFront.speed` (mm/min) | $\zeta$ | `zeta` |
# | $u$ | `wall` | $l_m/d_p$ | `Closures.mixing` |
# | $\varepsilon$ | `Closures.void` | $k_a d_p$ | `Closures.ka_dp` |
#
# **Reading.** Table 3 multiplies the gasification rates by ratios of molar masses. Read as mass rates of char they give the
# molar rates $k_{g1}$ and $1.67\,k_{g1}$ used here; the other reading is a row of the scan. **Oddities in print:** Fig. 5
# shows the same panel twice, as (b) and (c), both labelled C2, and C12 is missing; the Stefan-Boltzmann constant is printed as
# 5.76e-8 (the page uses 5.67e-8); the rate of R-c1 in Table 3 has the concentration of biomass where Table 2 has the tar.

# %% [markdown]
# ## Parameters and assumptions
#
# Printed: rate constants (Table 5), heat capacities, conductivities, $Nu$ and $Sh$ (Table 6), composition and heating value of the
# bark (Table 8), air flows (Table 7). The bulk density is the printed fuel flux over the front speed (Fig. 7). **Chosen** by this page:

# %%
CHOSEN = pd.DataFrame([
    ("void fraction", "0.5", "0.4"),
    ("absorption coefficient x particle size, ka dp", "0.63 (decay of a curve in Fig. 12, by eye)", "0.35, 1"),
    ("mixing length of the gas flame, lm/dp", "0.5", "1 to 5"),
    ("gasification rates", "as printed", "x 1/3, x 3, other reading of Table 3"),
    ("product of char and oxygen", "CO (printed)", "CO2"),
    ("pyrolysis rate", "as printed", "x 0.3, x 3"),
    ("heat of pyrolysis", "0", "0.3 MJ/kg taken up"),
    ("solid conduction", "printed Ks (Eq. 13 has no such term)", "0.1 W/m/K"),
    ("factor zeta on gas-particle heat transfer", "fitted", "0.02 to 1 is the paper's range"),
    ("wall coefficient u, W/m2/K", "0, or fitted", "cold wall, or a tube that stores heat"),
    ("wall, inlet and room temperature", "293 K", "-"),
    ("Prandtl and Schmidt number", "0.7", "-"),
    ("viscosity and diffusivity of the gas", "1.85e-5 Pa s and 2e-5 m2/s at 298 K, T^0.7 and T^1.75", "-"),
    ("volatiles: molar flow and heat capacity", "30 mol per kg fuel, 2100 J/kg/K", "-"),
], columns=["input", "base value", "range tried, each time refitted"])
print(CHOSEN.to_string(index=False))
print("\nNIST enthalpy, h(1000 K) - h(298 K) in kJ/mol: "
      + ", ".join(f"{k} {(M.enthalpy(k, 1000.0) - M.enthalpy(k, 298.15)) / 1e3:.2f}" for k in ("CO2", "N2")))

# %% [markdown]
# ## The data
#
# All results of the paper are figures. They were digitised; each file has a sidecar with the method and the reading error.
# Figs. 4 and 5 are the readings that matter here. Fig. 4 shows the eight thermocouples of one run and calls it typical; its
# air flow is 12 l/min and its front speed is that of condition C5 (9 mm, 0.10 m/s), so it is taken as the C5 run. Fig. 5 shows the same kind of
# traces for eight of the nine conditions, drawn against distance with the front at 0.15 m. "145 mm behind the front" is
# 0.295 m in that figure, near its right end.

# %%
fig4 = load_data("tinaut-2008-fig4.csv", page=PAGE)
fig5 = load_data("tinaut-2008-fig5.csv", page=PAGE)
bars = load_data("tinaut-2008-fig6-fig7-fig8.csv", page=PAGE).set_index("condition")
fig10 = load_data("tinaut-2008-fig10.csv", page=PAGE).iloc[0]
scan = load_data("scan.csv", page=PAGE)
for f in ("tinaut-2008-fig4.csv", "tinaut-2008-fig5.csv", "tinaut-2008-fig6-fig7-fig8.csv"):
    print(cite_data(load_meta(f, page=PAGE)))

SPEED = bars.Vfront_exp_mm_min.to_dict()                       # mm/min
_tail = fig5[fig5.z_m == 0.295].set_index("condition")
BAND = {c: (r.T_low_C + 273, r.T_high_C + 273) for c, r in _tail.iterrows()}   # K
MIDDLE = {c: sum(b) / 2 for c, b in BAND.items()}
V5, TARGET = SPEED["C5"], 898.0        # K; the target is fixed, 1 K below the middle of the band of Fig. 5
OTHERS = [c for c in M.CONDITIONS if c != "C5"]


def fig4_front(level="t_400C_s", spacing=30.0):
    """Front speed in mm/min from the first and last arrival time."""
    t = fig4[level]
    return spacing * 7 / (t.iloc[-1] - t.iloc[0]) * 60


V_FIG4 = fig4_front()
BEHIND4 = V_FIG4 / 60 * (2690 - fig4.t_400C_s.to_numpy())      # mm behind the front at 2690 s
T4 = fig4.T_at_2690s_C.to_numpy() + 273.0
SLOPE4 = -np.polyfit(BEHIND4 / 1e3, T4, 1)[0]                  # K/m
T4_145, T4_240 = (np.interp(d, BEHIND4[::-1], T4[::-1]) for d in (145, 240))
PEAKS = fig4.T_highest_C.to_numpy() + 273.0
print(f"Fig. 4: front speed {V_FIG4:.2f} mm/min (Fig. 7b, C5: {V5:.2f}); highest values {PEAKS.min():.0f} to "
      f"{PEAKS.max():.0f} K, mean {PEAKS.mean():.0f} K")
print(f"        bed at 2690 s: {T4_145:.0f} K at 145 mm, {T4_240:.0f} K at 240 mm behind the front, falling by {SLOPE4:.0f} K/m")
print(f"Fig. 5, C5, 145 mm behind the front: {BAND['C5'][0]:.0f} to {BAND['C5'][1]:.0f} K")
print(pd.DataFrame({"mm/min, Fig. 7b": SPEED, "mm/min, paper's model": bars.Vfront_mod_mm_min,
                    "bed at 145 mm, low K": {c: b[0] for c, b in BAND.items()},
                    "high K": {c: b[1] for c, b in BAND.items()}}).round(2).to_string())

# %% [markdown]
# ## PyMRM implementation
#
# `model.py` holds the front model. Every balance has the form "divergence of a carried quantity = source", and the carried
# quantity (enthalpy flux, molar flux) is a nonlinear but pointwise function of the 13 fields in a cell.
#
# - **Constant operators, assembled once:** `construct_convflux_upwind` with velocity $+1$ for solid, gas and $I^+$ and $-1$ for
#   $I^-$, `construct_grad` for conduction, `construct_div` for the divergence. The solid part is multiplied by the unknown $V$.
# - **`NumJac((n, 13))`** differentiates the carried quantities, the conduction potential $\int k_s\,dT$ and the sources, all local to a
#   cell. The Jacobian is operator times block-diagonal matrix.
# - **The front speed as an unknown:** the sparse matrix gets one more column (the derivative to $V$) and one more row
#   ($T_s = 500$ K at $x = 0.05$ m). In a fit $V$ is given instead, and $\zeta$, or $\zeta$ and $u$, take the extra columns; the bed
#   temperature behind the front is then the second extra row. So a fit is one Newton solve, not a search around the model.
# - **Path to the steady state:** implicit steps that grow by 1.6, each solved by `newton` with bounds on the temperatures, then one
#   steady solve. A solved neighbour is a good enough start for Newton alone.
# - **Boundaries** (outward normal): $x = 0$ has the fresh fuel, the air and radiation of a surface at 293 K; $x = L$ is a free outlet, where
#   $I^-$ enters as $\sigma T_s^4$ of the last cell.
#
# The grid has cells of 1 mm up to 0.10 m and then stretched ones up to 6 mm, 150 in a bed of 0.30 m.

# %%
t0 = time.time()
none = fit_without_wall("C5", V5)                              # zeta fitted, no heat loss
both = fit_to_tail("C5", V5, TARGET)                           # zeta and u fitted
strong = BarkFront(*M.CONDITIONS["C5"], 0.5, 32.0).solve(both).fit(V5, vary=[2])   # zeta 0.5, u fitted
FITS = {"fit without wall loss": none, "fit with a strong wall loss": strong,
        "fit to speed and temperature": both}


def jacobian_gap(front, zeta=1.0, step=1e-6):
    """Jacobian times a random direction against central differences, over the largest entry.

    `zeta` multiplies the constant in the Jacobian only (a defect)."""
    z = np.append(front.y.ravel(), front.par[0])
    v = np.random.default_rng(0).choice([-1.0, 1.0], z.size) * np.abs(z)
    target = [(M.X_FRONT, M.T_FRONT)]
    up, down = (front.residual(z + s * step * v, [0], target)[0] for s in (1, -1))
    par, front.par = front.par, front.par * np.array([1.0, zeta, 1.0, 1.0])
    jac = front.residual(z, [0], target)[1]
    front.par = par
    return np.abs(jac @ v - (up - down) / (2 * step)).max() / (np.abs(up - down).max() / (2 * step))


JAC = jacobian_gap(both)
print(f"Jacobian against central differences: agrees to better than 1e-4 of the largest entry (here {JAC:.0e})")
print(pd.DataFrame({k: {
    "zeta": f.zeta, "u, W/m2/K": f.wall, "speed, mm/min": f.speed, "highest Ts, K (bed 0.30 m)": f.highest(),
    "Ts at 145 mm, K": f.behind(0.145), "Tg at 145 mm, K": f.behind(0.145, M.TG), "Ts at 240 mm, K": f.behind(0.24),
    "wall share": f.wall_share(), "char gone at 240 mm": f.char_gone()} for k, f in FITS.items()}).round(3).to_string())
TIMES = {"C5": time.time() - t0}

# %% [markdown]
# **Wall share** is the heat that the wall takes up to 60 mm behind the front, divided by the heat that the oxygen in the air can
# release with this fuel. The names of the three fits are used below without further explanation.
#
# Before any result: 122 check values from a second program and from arithmetic on the digitised points. The rows of the front model
# come from a program without pymrm, on the same grid and with the same upwind scheme and closures, so they guard the
# transcription and the solver and nothing else.

# %%
def nine(front, speeds=None):
    """The front of all nine conditions with the constants of one front."""
    out, last = {"C5": front}, {9: front}
    for name in ("C10", "C11", "C6", "C3", "C4", "C2", "C9", "C12"):
        size, air = M.CONDITIONS[name]
        f = BarkFront(size, air, front.zeta, front.wall, front.closures).solve(last.get(size, front))
        out[name] = f
        if f.converged:
            last.setdefault(size, f)
    return out


CV = load_data("check_values.csv", page=PAGE).set_index("name").value
AT_CHECK = {"E1": (CV.par_zeta_E1, 0.0), "E2": (0.5, CV.par_u_E2), "M": (CV.par_zeta_M, CV.par_u_M)}
t0 = time.time()
at_check = {k: BarkFront(*M.CONDITIONS["C5"], *c).solve(both) for k, c in AT_CHECK.items()}
NINE = {k: nine(f) for k, f in at_check.items()}
bare = {k: BarkFront(*M.CONDITIONS["C5"], AT_CHECK[k][0]).solve(none) for k in ("E2", "M")}
hot = fit_to_tail("C5", V5, 1000.0, start=both)
tube = fit_to_tail("C5", V5, TARGET, tube=make_tube(24e3), wall=40.0)
TIMES["nine conditions, three fits"] = time.time() - t0


def check_rows(shift=0.0):
    """Every row of the check table with the page's functions."""
    c = {"st_char_of_dry_fuel": M.Y_CHAR, "st_o2_per_dry_fuel_kg_kg": M.O2_FUEL * M.M_GAS["O2"],
         "st_o2_for_volatiles_per_dry_fuel": M.O2_VOL * M.M_GAS["O2"]}
    air_need = c["st_o2_per_dry_fuel_kg_kg"] / 0.2314
    c["st_air_per_dry_fuel_kg_kg"] = air_need
    c["st_heat_per_kg_air_MJ"] = M.LHV_BARK / air_need / 1e6
    for size, names in ((4, ("C9", "C2", "C12")), (9, ("C10", "C5", "C11")), (15, ("C3", "C6", "C4"))):
        for tag in ("exp", "mod"):
            v = bars.loc[list(names), f"Vfront_{tag}_mm_min"].to_numpy()
            c[f"dig_V10_over_V05_{tag}_{size}mm"], c[f"dig_V15_over_V10_{tag}_{size}mm"] = v[1] / v[0], v[2] / v[1]
        b = bars.loc[list(names)]
        c[f"dig_bulk_density_{size}mm"] = (b.mbms_exp_kg_m2_s / (b.Vfront_exp_mm_min / 6e4)).mean()
    rule = {t: bars[f"mbms_{t}_kg_m2_s"] * air_need / bars[f"mair_{t}_kg_m2_s"] for t in ("exp", "mod")}
    for tag, r in (("Frg_mod_rule", rule["mod"] / bars.Frg_mod), ("Frg_exp_over_rule", bars.Frg_exp / rule["exp"])):
        c[f"dig_{tag}_min"], c[f"dig_{tag}_max"] = r.min(), r.max()
    for name, r in bars.iterrows():
        c[f"bal_volatile_o2_ratio_{name}"] = (M.DRY * r.mbms_exp_kg_m2_s * c["st_o2_for_volatiles_per_dry_fuel"]
                                              / (0.2314 * r.mair_exp_kg_m2_s))
        c[f"bal_left_share_{name}"] = heat_left(r.mair_exp_kg_m2_s, r.mbms_exp_kg_m2_s, r.Tmax_exp_K)
    c |= {"c5_C_out_over_in": PAPER["C"], "c5_O_out_over_in": PAPER["O"], "c5_H_out_over_in": PAPER["H"],
          "c5_heat_released_W": PAPER["released"], "c5_heat_left_W": PAPER["left"], "c5_left_share": PAPER["share"],
          # 39.1 W under a curve of Fig. 12, read by hand by the planner; used in these two rows only
          "c5_gas_wall_if_true_is_6_times_curve_W": 6 * 39.1, "c5_gas_wall_if_curve_is_magnified_W": 39.1 / 6,
          "use_C5_feed_kg_m2_h": bars.mbms_exp_kg_m2_s["C5"] * 3600}
    for k, runs in NINE.items():
        for name, f in runs.items():
            if f.converged:
                c[f"fr_{name}_{k}_V"], c[f"fr_{name}_{k}_T145"] = f.speed, f.behind(0.145 + shift)
        f = runs["C5"]
        c |= {f"fr_C5_{k}_Tsmax": f.highest(), f"fr_C5_{k}_T240": f.behind(0.24),
              f"fr_C5_{k}_wallshare60": f.wall_share(), f"fr_C5_{k}_chargone240": f.char_gone()}
    c |= {f"fr_C5_{k}_V_wall_removed": f.speed for k, f in bare.items()}
    c |= {"fr_C5_bias1000_wallshare60": hot.wall_share(), "fr_C5_S_wallshare60": tube.wall_share(),
          "fr_C5_S_T240": tube.behind(0.24), "par_zeta_E1": none.zeta, "par_u_E2": strong.wall,
          "par_zeta_M": both.zeta, "par_u_M": both.wall}
    return {n: float(c[n]) for n in CV.index}


PAPER = M.profile_balance(fig10.CO2_mmol_s, fig10.steam_mmol_s, fig10.H2_mmol_s, fig10.CO_mmol_s,
                          fig10.char_mmol_s, fig10.Tg_K, fig10.Ts_K)
COMPUTED = check_rows()
with contextlib.redirect_stdout(io.StringIO()):
    assert_check_values(COMPUTED, page=PAGE)


def check_gap(rows, ending):
    """Largest relative gap to the check rows of the front model with one ending."""
    return max(abs(v / CV[n] - 1) for n, v in rows.items() if n.startswith("fr_") and n.endswith(ending))


print(f"{len(COMPUTED)} check values met; front model: speeds within {check_gap(COMPUTED, '_V'):.1e}, "
      f"Ts at 145 mm within {check_gap(COMPUTED, '_T145'):.1e} (relative)")

# %% [markdown]
# ## Results
#
# ### R1. The measured speeds and the paper's model
#
# The page starts from the front speeds of Fig. 7b. Of its own model the paper says "A good agreement between the experimental
# measurements and model simulations can be observed" (p. 1084), and that for low diameters it underestimates the results; it names the
# wide range of the empirical factor as a possible reason why not all points are simulated adequately. The arrival times in Fig. 4 give the same speed as
# Fig. 7b for C5.
#
# ### R2. A heat balance by hand
#
# Let the oxygen burn as much bark as it can, and heat everything that leaves the flame to the highest temperature measured
# (Fig. 6). The heat that is then still missing is in neither gas nor particles. It holds the loss to the wall, but also the heat
# that is not released because CO and H2 leave unburnt, and the heat that gasification takes up; so it is not a wall loss.

# %%
def left_shares(dry=False, warmer=0.0):
    """Heat that is in neither gas nor particles, nine conditions, at Tmax of Fig. 6."""
    return {c: heat_left(r.mair_exp_kg_m2_s, r.mbms_exp_kg_m2_s * (M.DRY if dry else 1.0), r.Tmax_exp_K + warmer)
            for c, r in bars.iterrows()}


LEFT = left_shares()
_r = bars.loc["C5"]
LEFT_MEAN = heat_left(_r.mair_exp_kg_m2_s, _r.mbms_exp_kg_m2_s, PEAKS.mean())
CHAR_MADE = M.Y_CHAR / 0.5549 * 3.12                     # mmol C/s, from the dry fuel in Fig. 10a
CHAR_BURNT = 1 - 0.55 / CHAR_MADE                        # 0.55 mmol C/s left right behind the flame, Fig. 10b
print("share of the heat in neither gas nor particles: " + ", ".join(f"{c} {v:.2f}" for c, v in LEFT.items()))
print(f"C5 at the mean of the eight highest values ({PEAKS.mean():.0f} K) instead of the highest one: {LEFT_MEAN:.2f}")
print(f"the paper's own computed C5 profile, 30 mm behind the flame (Fig. 10): {PAPER['share']:.2f} of the heat released has gone; "
      f"{CHAR_BURNT:.2f} of the char burned in the flame")

# %% [markdown]
# ### R3. One speed, three different heat losses

# %%
print(f"at the measured speed of {V5} mm/min:")
for k, f in FITS.items():
    print(f"  {k:<30} wall share {f.wall_share():.2f}, highest Ts {f.highest():.0f} K, 145 mm behind the front {f.behind(0.145):.0f} K")
print(f"  thermocouples of C5: highest values {PEAKS.min():.0f} to {PEAKS.max():.0f} K, 145 mm behind the front "
      f"{BAND['C5'][0]:.0f} to {BAND['C5'][1]:.0f} K")
print("speed when the wall is taken away: " + ", ".join(
    f"{k} {f.speed:.1f}" for k, f in zip(("strong wall loss", "speed and temperature"), bare.values())) + " mm/min")

x = np.linspace(-0.04, 0.249, 600)
fig, ax = plt.subplots(figsize=(7.6, 4.4))
for (k, f), c in zip(FITS.items(), ("tab:red", "tab:blue", "k")):
    ax.plot(1e3 * x, f.behind(x), color=c, lw=2, label=f"{k} (wall share {f.wall_share():.2f})")
_p = fig5[fig5.condition == "C5"].sort_values("z_m")


def distances_in_band(front):
    """Number of the distances read in Fig. 5 (C5) where Ts lies inside the band of the traces."""
    ts = front.behind(_p.z_m.to_numpy() - 0.15) - 273
    return int(((ts >= _p.T_low_C) & (ts <= _p.T_high_C)).sum())


INSIDE = distances_in_band(both)
_near = both.behind(0.06) - (_p.T_high_C.iloc[0] + 273)
print(f"fit to speed and temperature: inside the band of Fig. 5 at {INSIDE} of {len(_p)} distances read; at 60 mm it is {_near:.0f} K above the band")
ax.vlines(1e3 * (_p.z_m - 0.15), _p.T_low_C + 273, _p.T_high_C + 273, color="tab:orange", lw=5, alpha=0.7,
          label="thermocouples, Fig. 5 (band of the traces)")
ax.plot(BEHIND4, T4, "o", color="tab:green", ms=6, label="thermocouples at 2690 s, Fig. 4")
ax.set(xlim=(-40, 250), ylim=(250, 1300), xlabel="distance behind the front (mm)", ylabel="bed temperature (K)",
       title="Condition C5: three fits with the same front speed")
ax.legend(fontsize=8, loc="lower right")
plt.show()

# %% [markdown]
# All three curves have the same front speed, and their highest temperatures lie within the spread of the eight thermocouples. Behind
# the flame they part. At 145 mm the fit without wall loss lies far above the measured band and the fit with a strong wall loss far
# below it. The third curve goes through the band there because it was fitted there. Its shape is not met: closer to the flame it lies above the
# measured band, by the number printed above, and further back it is too cold (R7). The points of Fig. 4 beyond 250 mm lie outside the modelled bed.
#
# **The sensors sit 5 mm from the wall.** If the wall takes heat, they read at most the mean of the cross-section. Then the
# fit with the strong loss, whose mean is already below the readings, is out by even more, and the fit to speed and temperature takes too much loss.
# If the wall takes no heat there is no difference across the tube, and the fit without wall loss cannot be saved by the place of the
# sensor. The model has no radial direction; the effect is estimated by rows with a hotter mean bed in R6.
#
# ### R4. The other eight speeds favour the fit without wall loss
#
# The constants of the three fits come from C5 alone. Applied to the other conditions:

# %%
def speed_errors(runs, measured=SPEED):
    """ln(computed/measured speed) of the conditions other than C5 that burn."""
    return {c: np.log(runs[c].speed / measured[c]) for c in OTHERS if runs[c].converged}


def temperature_errors(runs):
    """Computed minus measured bed temperature at 145 mm (K), the same conditions."""
    return {c: runs[c].behind(0.145) - MIDDLE[c] for c in OTHERS if c in MIDDLE and runs[c].converged}


def rms(errors, keys=None):
    return float(np.sqrt(np.mean([errors[k]**2 for k in (keys or errors)])))


NAMES = dict(zip(("E1", "E2", "M"), FITS))
DV = {k: speed_errors(r) for k, r in NINE.items()}
DT = {k: temperature_errors(r) for k, r in NINE.items()}
COMMON_V = [c for c in OTHERS if all(c in d for d in DV.values())]
COMMON_T = [c for c in COMMON_V if c in MIDDLE]
print(pd.DataFrame({"measured": SPEED} | {NAMES[k]: {c: f.speed if f.converged else np.nan for c, f in r.items()}
                                          for k, r in NINE.items()}).round(2).to_string(), " (mm/min; NaN: the front goes out)")
for k in NINE:
    print(f"{NAMES[k]:<30} rms of ln(speed ratio): {rms(DV[k]):.3f} over {len(DV[k])} of 8 conditions, "
          f"{rms(DV[k], COMMON_V):.3f} over the {len(COMMON_V)} where all three burn")

# %% [markdown]
# **Speeds alone favour the fit without wall loss.** This is the strongest point against the message of the page. The same fit is the
# one that puts the bed behind the flame far too hot, at C5 and, as the next result shows, at the other conditions.
#
# ### R5. The bed temperature 145 mm behind the front, eight conditions

# %%
print(pd.DataFrame({"measured, low": {c: b[0] for c, b in BAND.items()}, "high": {c: b[1] for c, b in BAND.items()}}
                   | {NAMES[k]: {c: f.behind(0.145) if f.converged else np.nan for c, f in r.items() if c in BAND}
                      for k, r in NINE.items()}).round(0).to_string(), " (K)")
for k in NINE:
    print(f"{NAMES[k]:<30} rms error {rms(DT[k]):.0f} K, mean {np.mean(list(DT[k].values())):+.0f} K over {len(DT[k])} of 7 conditions; "
          f"{rms(DT[k], COMMON_T):.0f} K over the {len(COMMON_T)} where all three burn")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for (k, r), c, m in zip(NINE.items(), ("tab:red", "tab:blue", "k"), "^vo"):
    ok = [n for n in BAND if r[n].converged]
    axes[0].plot([MIDDLE[n] for n in ok], [r[n].behind(0.145) for n in ok], m, color=c, label=NAMES[k])
    ok = [n for n in SPEED if r[n].converged]
    axes[1].plot([SPEED[n] for n in ok], [r[n].speed for n in ok], m, color=c, label=NAMES[k])
axes[1].plot(list(SPEED.values()), bars.Vfront_mod_mm_min, "x", color="0.5", label="model of the paper")
for a, lim, t in ((axes[0], (450, 1250), "bed temperature 145 mm behind the front (K)"), (axes[1], (4, 25), "front speed (mm/min)")):
    a.plot(lim, lim, "0.6", lw=1)
    a.set(xlim=lim, ylim=lim, xlabel="measured", ylabel="computed", title=t)
    a.legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Could gasification cool the bed instead of the wall?** By hand, with the printed rates on the whole outer area of the particles, no
# resistance in the gas film and 12 % each of CO2 and steam (CHOSEN; the gas computed behind the flame has more steam, see the second bound), it can
# cool the bed by the number of kelvins per metre printed below. Above about 1000 K the bound is no longer small. The model says the same: with
# faster gasification the fit without wall loss does not come down into the measured band, because the char is used up.

# %%
COOL = {t: float(gasification_cooling(t, both)) for t in (850.0, 900.0, 1000.0, 1050.0)}
_tot = both.n_n2 + sum(both.behind(0.145, k) for k in (M.CO2, M.H2O, M.CO, M.H2)) + 30 * both.behind(0.145, M.VOL)
print("gasification cools the bed by at most " + ", ".join(f"{v:.0f} K/m at {t:.0f} K" for t, v in COOL.items()))
print(f"measured fall, Fig. 4: {SLOPE4:.0f} K/m; gas computed at 145 mm: CO2 {both.behind(0.145, M.CO2) / _tot:.2f}, "
      f"steam {both.behind(0.145, M.H2O) / _tot:.2f}")
COOL_GAS = float(gasification_cooling(900.0, both, both.behind(0.145, M.CO2) / _tot, both.behind(0.145, M.H2O) / _tot))
print(f"with that gas the bound at 900 K is {COOL_GAS:.0f} K/m, {COOL_GAS / SLOPE4:.2f} of the measured fall; with 12 % each {COOL[900.0] / SLOPE4:.2f}")
FASTER = {g: BarkFront(*M.CONDITIONS["C5"], none.zeta, 0.0, Closures(f_co2=g, f_steam=g)).solve(none) for g in (3.0, 10.0, 30.0)}
for g, f in FASTER.items():
    print(f"fit without wall loss, gasification x {g:.0f}: {f.behind(0.145):.0f} K at 145 mm, {f.speed:.1f} mm/min, char gone {f.char_gone():.2f}")

# %% [markdown]
# ### R6. How firm is the quarter?
#
# Not firm. The table repeats both fits for other values of the inputs that the paper does not print. It comes from
# `make_scan.py` in the page directory; three rows are computed again below. A blank means that the solver found no fit, which is no
# proof that there is none.

# %%
_cols = {"label": "input", "zeta_no_wall": "zeta, no wall", "T145_no_wall_K": "its Ts 145", "zeta": "zeta",
         "wall_W_m2_K": "u", "outer_W_m2_K": "outer", "wall_share": "wall share", "Tgas145_K": "Tg 145", "T240_K": "Ts 240",
         "char_gone": "char gone", "speed_wall_removed_mm_min": "V, no wall", "rms_T145_others_K": "rms T others"}
for kind, title in (("closure", "one input changed"), ("together", "several inputs changed together"),
                    ("edge", "zeta 0.02, the low end of the paper's range; mixing length fitted"),
                    ("lowest", "no wall loss, zeta 0.02; mixing length fitted to the speed"),
                    ("mean bed", "mean bed hotter or colder than the sensors read"), ("tube", "a tube that stores heat"),
                    ("condition", "the other conditions, each fitted to its own speed and temperature")):
    t = scan[scan.kind == kind][list(_cols)].rename(columns=_cols).dropna(axis=1, how="all")
    print(f"--- {title}\n{t.round(3).astype(object).where(lambda d: d.notna(), '-').to_string(index=False)}")


def scan_numbers(table):
    """The numbers of the scan that the text uses."""
    fits = table[table.kind.isin(["closure", "together", "edge"]) & (table.zeta >= 0.02 - 1e-9)]
    inside = table[table.kind.isin(["closure", "together", "lowest"]) & (table.zeta_no_wall >= 0.02 - 1e-9)]
    tubes, cond = table[table.kind == "tube"], table[table.kind == "condition"]
    above = np.array([r.T145_no_wall_K - BAND[r.condition][1] for r in cond.itertuples()])
    return {"share_low": fits.wall_share.min(), "share_high_cold": fits.wall_share.max(),
            "share_high": max(fits.wall_share.max(), tubes.wall_share.max()),
            "Tgas_low": fits.Tgas145_K.min(), "Tgas_high": fits.Tgas145_K.max(),
            "char_low": fits.char_gone.min(), "char_high": fits.char_gone.max(),
            "T145_no_wall_low": inside.T145_no_wall_K.min(), "above_band": above,
            "share_cond_low": cond.wall_share.min(), "share_cond_high": cond.wall_share.max(),
            "bare_low": fits.speed_wall_removed_mm_min.min(), "bare_high": fits.speed_wall_removed_mm_min.max()}


SCAN = scan_numbers(scan)
_row = scan[scan.kind != "lowest"].set_index("label")
print(f"\nfits with zeta of at least 0.02, the range that the paper names:\nwall share over all fits at C5 with a cold wall: {SCAN['share_low']:.3f} to {SCAN['share_high_cold']:.3f}; with a tube that stores "
      f"heat up to {SCAN['share_high']:.3f}")
print(f"no wall loss, zeta at or above 0.02: lowest bed temperature at 145 mm {SCAN['T145_no_wall_low']:.0f} K, upper edge of the band "
      f"{BAND['C5'][1]:.0f} K")

# %% [markdown]
# What the scan shows (fits with $\zeta$ of at least 0.02, the range that the paper names, unless said otherwise):
#
# - **The wall share depends on inputs that the paper does not print.** With a gas flame that mixes slowly (a long mixing length) less
#   heat goes from gas to particles, and the fit asks for less wall loss: the share falls to 6 % at $\zeta$ = 0.02. In those fits the
#   gas 145 mm behind the front is several hundred kelvins hotter than the bed, so the heat leaves with the gas. A sensor in the bed
#   would then read between gas and particles; that is not modelled here.
# - **Zero loss is not met inside that range.** All fits without wall loss with $\zeta$ of at least 0.02 leave the bed above the
#   measured band at C5. **Below 0.02 this fails:** with char burning to CO and a mixing length of 4.4 particle sizes the fit without wall
#   loss puts the bed at 922 K, inside the band, and with char burning to CO2 and 2 particle sizes at 843 K, below it. So the need for a loss rests on
#   the lower limit of $\zeta$.
# - **The bed temperatures of the other conditions** are met less well by a slow flame, with all constants carried over from C5: the rms error is 69 K
#   with the base inputs and 118 to 137 K at $\zeta$ = 0.02. That is an argument for the higher shares, not a measurement of the mixing length: the
#   fit at 4.6 particle sizes, with $\zeta$ near 0.001 and almost no loss, has an rms error of 64 K, and the largest errors in the speeds of all
#   scored fits.
# - **The char left over stays open** (from a tenth to about two thirds of it is gone at 240 mm, at the same speed and temperature). The
#   wall loss cannot be read from the char.
# - **A hotter mean bed** than the sensors read lowers the share. This is a scan, not a result: the paper gives no radial profile. The last row
#   is near the bed temperature that the paper's own model has there (Fig. 5).
# - **Each condition fitted by itself** also gives a share of its own. At C4 (15 mm, the highest air flow) the fit without wall loss lies at the
#   upper edge of the measured band, so there the temperature does not tell the two apart.

# %%
t0 = time.time()
LIVE = {
    "void fraction 0.4": fit_to_tail("C5", V5, TARGET, Closures(void=0.4), both),
    "mixing length 2 dp": fit_to_tail("C5", V5, TARGET, Closures(mixing=2.0), both),
    "condition C10": fit_to_tail("C10", SPEED["C10"], MIDDLE["C10"], start=both)}


def scan_gap(fronts):
    """Largest relative gap between live fits and their stored rows."""
    return max(max(abs(f.wall_share() / _row.wall_share[k] - 1), abs(f.zeta / _row.zeta[k] - 1),
                   abs(f.behind(0.24) / _row.T240_K[k] - 1)) for k, f in fronts.items())


SLOW_MIX = LIVE["mixing length 2 dp"]
print(f"three rows computed again: largest relative difference {scan_gap(LIVE):.1e}")
print(f"mixing length 0.5 and 2 particle sizes, both fitted to speed and temperature: wall share {both.wall_share():.3f} and "
      f"{SLOW_MIX.wall_share():.3f}, char gone at 240 mm {both.char_gone():.2f} and {SLOW_MIX.char_gone():.2f}")
TIMES["scan rows"] = time.time() - t0

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
for kind, c, m, lab in (("closure", "k", "o", "one input changed"), ("together", "tab:purple", "s", "several inputs"),
                        ("edge", "tab:red", "D", "zeta 0.02"), ("tube", "tab:green", "^", "tube that stores heat")):
    t = scan[scan.kind == kind]
    axes[0].plot(t.wall_share, t.T240_K, m, color=c, label=lab)
    if kind != "tube":
        axes[1].plot(t.wall_share, t.char_gone, m, color=c, label=lab)
axes[0].axhline(T4_240, color="tab:orange", label="thermocouples, Fig. 4")
axes[0].set(xlabel="wall share", ylabel="bed temperature at 240 mm (K)", title="All points: same speed, 898 K at 145 mm")
axes[1].set(xlabel="wall share", ylabel="char gone at 240 mm", title="The char stays open")
axes[0].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R7. Further back: a second temperature does not settle it either
#
# The fit to speed and temperature is too cold at 240 mm (left panel). Two changes repair this. A tube wall that stores heat, warms
# up as the flame passes and gives heat back, with **chosen** heat capacity and coefficients, meets both temperatures with a larger share. A slowly mixing flame (4.4 particle
# sizes) meets the first and comes close to the second with a smaller share. The paper prints neither the tube material nor its thickness.

# %%
print(f"tube that stores heat (24 kJ/m2/K, 40 W/m2/K inside, fitted {tube.outer:.1f} W/m2/K outside): wall share {tube.wall_share():.2f}, "
      f"{tube.behind(0.145):.0f} K at 145 mm, {tube.behind(0.24):.0f} K at 240 mm")
print(f"slowly mixing flame, 4.4 dp: wall share {_row.wall_share['mixing length 4.4 dp']:.2f}, {_row.T240_K['mixing length 4.4 dp']:.0f} K at 240 mm")
print(f"measured at 240 mm (Fig. 4): {T4_240:.0f} K; fit to speed and temperature: {both.behind(0.24):.0f} K")

# %% [markdown]
# ## Validation
#
# - **Check rows** of a second program (above). They share scheme and closures with the page.
# - **Balances** of C, H, O and heat over the bed. They hold by construction in a conservative scheme; they catch a term that is left out.
# - **Grid:** cells halved twice at fixed constants. The scheme is first order, no order is promised.
# - **Bed length:** 0.60 m instead of 0.30 m. The highest temperature of the fit without wall loss is not given without the length of the bed, because
#   the gas heats the bed again once the char is used up.
# - **By hand, independent of the front model:** the bound on gasification (R5) and the balance of R2.

# %%
t0 = time.time()
LONG = {k: BarkFront(*M.CONDITIONS["C5"], f.zeta, f.wall, faces=make_faces(0.6)).solve(f) for k, f in FITS.items()}
HALF = {k: BarkFront(*M.CONDITIONS["C5"], f.zeta, f.wall, faces=make_faces(fine=5e-4, growth=1.03, coarsest=3e-3)).solve(f)
        for k, f in FITS.items()}
QUARTER = {k: BarkFront(*M.CONDITIONS["C5"], f.zeta, f.wall, faces=make_faces(fine=2.5e-4, growth=1.015, coarsest=1.5e-3)).solve(HALF[k])
           for k, f in FITS.items()}
REFIT = fit_to_tail("C5", V5, TARGET, start=QUARTER["fit to speed and temperature"],
                    faces=make_faces(fine=2.5e-4, growth=1.015, coarsest=1.5e-3))
REFIT_LONG = fit_to_tail("C5", V5, TARGET, start=LONG["fit to speed and temperature"], faces=make_faces(0.6))


def changes(new, old, what):
    """Largest relative change of a reading over the three fits."""
    return max(abs(what(new[k]) / what(old[k]) - 1) for k in old)


READ = {"front speed": lambda f: f.speed, "Ts at 145 mm": lambda f: f.behind(0.145), "Ts at 240 mm": lambda f: f.behind(0.24),
        "highest Ts": lambda f: f.highest(), "char gone": lambda f: f.char_gone()}
print(pd.DataFrame({"cells halved": {k: changes(HALF, FITS, r) for k, r in READ.items()},
                    "halved again": {k: changes(QUARTER, HALF, r) for k, r in READ.items()},
                    "bed 0.60 m": {k: changes(LONG, FITS, r) for k, r in READ.items()}}).mul(100).round(2).to_string(),
      " (largest change over the three fits, %)")
print(f"highest Ts of the fit without wall loss: {none.highest():.0f} K in a bed of 0.30 m, {LONG['fit without wall loss'].highest():.0f} K in 0.60 m")
print(f"fitted again on the finest grid: wall share {REFIT.wall_share():.3f}, u {REFIT.wall:.1f}, zeta {REFIT.zeta:.3f}, Ts at 240 mm "
      f"{REFIT.behind(0.24):.0f} K, char gone {REFIT.char_gone():.3f}; in a bed of 0.60 m: wall share {REFIT_LONG.wall_share():.3f}")
BAL = {k: f.balances() for k, f in FITS.items()}
ELEMENTS = max(b[e] for b in BAL.values() for e in "CHO")
HEAT = max(b["heat"] for b in BAL.values())
print(f"element balances and heat balance close to better than 1e-9 (here {ELEMENTS:.0e} and {HEAT:.0e})")
TIMES["grid and length"] = time.time() - t0

# %% [markdown]
# ### Claims and break rows
#
# **The rules below were set after the planning values of the three fits were known**, so passing them is no surprise; they guard the
# statements. Each number of the page is registered, with at least one defect that moves it past its tolerance.

# %%
F0, F1, F2 = none, strong, both


def fit_claims(none, strong, both):
    """Claims on the three fits at C5."""
    low, high = BAND["C5"]
    s0, s1, s2 = (f.wall_share() for f in (none, strong, both))
    return {"c1_speed_gap": max(abs(f.speed / V5 - 1) for f in (none, strong, both)),
            "c1_share_from_none": min(s1, s2) - s0, "c1_share_strong_minus_both": s1 - s2,
            "c2_none_above_band": none.behind(0.145) - high, "c2_strong_below_band": low - strong.behind(0.145),
            "T145_none": none.behind(0.145), "T145_strong": strong.behind(0.145), "T240_both": both.behind(0.24),
            "share_strong": s1, "share_both": s2, "c6_share_quarter": s2, "zeta_none": none.zeta,
            "zeta_both": both.zeta, "wall_both": both.wall, "wall_strong": strong.wall,
            "distances_in_band": distances_in_band(both), "Tgas145_both": both.behind(0.145, M.TG), "Tgas145_none": none.behind(0.145, M.TG)}


def nine_claims(runs, measured=SPEED):
    """Claims on the scores at the other conditions."""
    dt = {k: temperature_errors(r) for k, r in runs.items()}
    dv = {k: speed_errors(r, measured) for k, r in runs.items()}
    v = [c for c in OTHERS if all(c in d for d in dv.values())]
    t = [c for c in v if c in MIDDLE]
    return {"c3_ratio_to_none": rms(dt["M"], t) / rms(dt["E1"], t), "c3_ratio_to_strong": rms(dt["M"], t) / rms(dt["E2"], t),
            "rms_T_none": rms(dt["E1"]), "rms_T_strong": rms(dt["E2"]), "rms_T_both": rms(dt["M"]),
            "c4_both_minus_none": rms(dv["M"], v) - rms(dv["E1"], v),
            "c4_strong_minus_none": rms(dv["E2"], v) - rms(dv["E1"], v),
            "rms_lnV_none": rms(dv["E1"]), "rms_lnV_strong": rms(dv["E2"]), "rms_lnV_both": rms(dv["M"])}


def scan_claims(table):
    """Claims on the stored scan."""
    s = scan_numbers(table)
    r = table[table.kind != "lowest"].set_index("label")
    count = int((s["above_band"] > 50).sum())
    return {"share_low": s["share_low"], "share_high": s["share_high"], "share_high_cold": s["share_high_cold"],
            "T145_no_wall_low": s["T145_no_wall_low"], "no_wall_above_band_low": s["T145_no_wall_low"] - BAND["C5"][1],
            "T145_co2_2dp": r.T145_no_wall_K["mixing 2 dp, char burns to CO2"],
            "share_cond_low": s["share_cond_low"], "share_cond_high": s["share_cond_high"], "conditions_above_50K": count,
            "char_low": s["char_low"], "char_high": s["char_high"],
            "bare_low": s["bare_low"], "bare_high": s["bare_high"], "share_hot_bed": r.wall_share["mean bed 1043 K"],
            "share_slow_44": r.wall_share["mixing length 4.4 dp"], "T240_slow_44": r.T240_K["mixing length 4.4 dp"],
            "T145_no_wall_44": r.T145_no_wall_K["mixing length 4.4 dp"], "Tgas_low": s["Tgas_low"], "Tgas_high": s["Tgas_high"],
            "rms_T_base": r.rms_T145_others_K["base"], "rms_T_edge": r.rms_T145_others_K["zeta 0.02, char to CO"],
            "rms_T_edge_co2": r.rms_T145_others_K["zeta 0.02, char to CO2"],
            "rms_T_no_exchange": r.rms_T145_others_K["mixing length 4.6 dp"]}


def left_claims(shares):
    """Claims on the hand balance of R2."""
    return {"c9_left_low": min(shares.values()), "c9_left_high": max(shares.values())}


def char_claims(fast, slow):
    """Claims on the char left over at two mixing lengths."""
    return {"c7_char_differs": slow.char_gone() - fast.char_gone(),
            "c7_share_differs": abs(slow.wall_share() - fast.wall_share())}


ABOVE = SCAN["above_band"]
VALUES = (fit_claims(none, strong, both) | nine_claims(NINE) | scan_claims(scan) | left_claims(LEFT)
          | char_claims(both, SLOW_MIX) | {
    "speed_fig4": V_FIG4, "slope_fig4": SLOPE4, "T145_fig4": T4_145, "T240_fig4": T4_240, "peaks_mean": PEAKS.mean(),
    "left_C5_mean_peak": LEFT_MEAN, "paper_left_share": PAPER["share"], "paper_char_burnt": CHAR_BURNT,
    "bare_both": bare["M"].speed, "bare_strong": bare["E2"].speed,
    "c5_cooling_over_slope": COOL[900.0] / SLOPE4, "cooling_900": COOL[900.0], "cooling_900_gas": COOL_GAS,
    "T145_gasification_3": FASTER[3.0].behind(0.145), "T145_gasification_30": FASTER[30.0].behind(0.145),
    "share_tube": tube.wall_share(), "T240_tube": tube.behind(0.24),
    "c8_check_speed": check_gap(COMPUTED, "_V"), "c8_check_T145": check_gap(COMPUTED, "_T145"),
    "c8_halved_speed": changes(HALF, FITS, READ["front speed"]), "c8_halved_T145": changes(HALF, FITS, READ["Ts at 145 mm"]),
    "c8_long_speed": changes(LONG, FITS, READ["front speed"]), "c8_long_T145": changes(LONG, FITS, READ["Ts at 145 mm"]),
    "Tmax_none_long": LONG["fit without wall loss"].highest(), "share_finest": REFIT.wall_share(),
    "c8_elements": ELEMENTS, "c8_heat": HEAT, "jacobian_gap": JAC, "scan_live_gap": scan_gap(LIVE)})

CH = "chosen"
BOUNDS = {
    "c1_speed_gap": dict(max=0.005, basis=CH, note="the speed is fitted, so this is small by construction"),
    "c1_share_from_none": dict(min=0.2, basis=CH, note="rule set with the planning values known"),
    "c1_share_strong_minus_both": dict(min=0.1, basis=CH, note="rule set with the planning values known"),
    "c2_none_above_band": dict(min=100, basis=CH, unit="K", note="rule set with the planning values known"),
    "c2_strong_below_band": dict(min=100, basis=CH, unit="K", note="rule set with the planning values known"),
    "c3_ratio_to_none": dict(max=0.5, basis=CH, note="rms of Ts at 145 mm, conditions where all three burn"),
    "c3_ratio_to_strong": dict(max=0.5, basis=CH, note="rms of Ts at 145 mm, conditions where all three burn"),
    "c4_both_minus_none": dict(min=0.0, basis=CH, note="rms ln V, conditions where all three burn"),
    "c4_strong_minus_none": dict(min=0.0, basis=CH, note="rms ln V, conditions where all three burn"),
    "c5_cooling_over_slope": dict(max=0.2, basis=CH, note="12 % CO2 and 12 % steam, 900 K"),
    "c6_share_quarter": dict(min=0.2, max=0.3, basis=CH, note="base inputs, 898 K"),
    "c7_char_differs": dict(min=0.2, basis=CH, note="mixing length 0.5 and 2 dp, both refitted"),
    "c7_share_differs": dict(max=0.08, basis=CH, note="mixing length 0.5 and 2 dp, both refitted"),
    "c9_left_low": dict(min=0.42, basis=CH, note="nine conditions"),
    "c9_left_high": dict(max=0.58, basis=CH, note="nine conditions"),
    "no_wall_above_band_low": dict(min=0.0, basis=CH, unit="K", note="fits without wall loss with zeta of at least 0.02"),
    "c8_check_speed": dict(max=0.01, basis=CH, note="same scheme and closures as the page"),
    "c8_check_T145": dict(max=0.01, basis=CH, note="same scheme and closures as the page"),
    "c8_long_speed": dict(max=0.01, basis=CH, note="bed 0.60 m, three fits"),
    "c8_long_T145": dict(max=0.01, basis=CH, note="bed 0.60 m, three fits"),
    "c8_elements": dict(max=1e-9, basis="identity", note="holds by construction in a conservative scheme"),
    "c8_heat": dict(max=1e-9, basis="identity", note="holds by construction in a conservative scheme"),
    "jacobian_gap": dict(max=1e-4, basis="tolerance", note="forward differences in NumJac"),
    "scan_live_gap": dict(max=0.01, basis=CH, note="three stored fits repeated; the void fraction, C10 and mixing rows"),
}
for name, x_ in VALUES.items():
    if name in BOUNDS:
        claims.bound(name, x_, **BOUNDS[name])
    elif name == "distances_in_band":
        claims.exact(name, x_, note="of the nine distances read in Fig. 5 for C5")
    elif name == "conditions_above_50K":
        claims.count(name, ABOVE, 50.0, min_margin=0.2, note="fit without wall loss above the band of its own condition by more than 50 K")
    else:
        claims.value(name, x_, rtol=0.01)

# %%
t0 = time.time()
C5 = M.CONDITIONS["C5"]


def at_c5(zeta, wall, start=both, faces=None, **closures):
    return BarkFront(*C5, zeta, wall, Closures(**closures), faces=faces).solve(start)


hot_fit = fit_to_tail("C5", V5, 1043.0, start=both)
weak = at_c5(0.5, both.wall)                         # strong fit with the wall coefficient of the other fit
no_wall_nine = nine(at_c5(both.zeta, 0.0))
no_exchange = at_c5(both.zeta, both.wall, gas_exchange=0.0)
coarse = make_faces(fine=2e-3, growth=1.12, coarsest=12e-3)
coarse_fits = {k: at_c5(f.zeta, f.wall, f, coarse) for k, f in FITS.items()}
short = {k: at_c5(f.zeta, f.wall, f, make_faces(0.2)) for k, f in FITS.items()}
stub = {k: at_c5(f.zeta, f.wall, f, make_faces(0.12)) for k, f in FITS.items()}
no_oxygen = [fit_to_tail("C5", V5, TARGET, Closures(f_char_oxygen=0.0), both), SLOW_MIX]
for part in (0.5, 0.1, 0.0):                         # in steps, or the front goes out on the way
    no_oxygen[1] = fit_to_tail("C5", V5, TARGET, Closures(mixing=2.0, f_char_oxygen=part), no_oxygen[1])
mix3 = fit_to_tail("C5", V5, TARGET, Closures(mixing=3.0), SLOW_MIX)
half_tube = fit_to_tail("C5", V5, TARGET, tube=make_tube(12e3), wall=40.0, start=tube)
half_rate = {g: at_c5(none.zeta, 0.0, none, f_co2=g / 2, f_steam=g / 2).behind(0.145) for g in (3.0, 30.0)}
model_speed = bars.Vfront_mod_mm_min.to_dict()


def without(rows, tubes=True):
    """The scan with the fits of some rows blanked, and the tubes on request."""
    keep = scan.assign(zeta=scan.zeta.where(~rows))
    return keep if tubes else keep.assign(wall_share=scan.wall_share.where(scan.kind != "tube"))


colder = scan.assign(T145_no_wall_K=scan.T145_no_wall_K - 100.0)
_shift = check_rows(shift=0.006)
_paper = M.profile_balance(fig10.CO2_mmol_s, fig10.steam_mmol_s, fig10.H2_mmol_s, fig10.CO_mmol_s, fig10.char_mmol_s,
                           fig10.Tg_K - 100, fig10.Ts_K - 100)
_t4 = fig4.T_at_2690s_C.to_numpy() + 273.0
_late = V_FIG4 / 60 * (2690 + 100 - fig4.t_400C_s.to_numpy())


def coarse_check():
    """Largest speed gap to the check rows when the page uses cells of 2 mm."""
    return max(abs(at_c5(*AT_CHECK[k], at_check[k], coarse).speed / CV[f"fr_C5_{k}_V"] - 1) for k in AT_CHECK)


def pick(values, *names):
    return {n: values[n] for n in names}


ROWS = {
    "strong fit given the wall coefficient of the fit to speed and temperature": pick(
        fit_claims(none, weak, both), "c1_speed_gap", "c1_share_strong_minus_both", "c2_strong_below_band", "T145_strong",
        "share_strong", "wall_strong"),
    "fit without wall loss given the constants of the fit to speed and temperature": pick(
        fit_claims(both, strong, both), "c1_share_from_none", "c2_none_above_band", "T145_none", "zeta_none", "Tgas145_none"),
    "fit to 1043 K instead of 898 K": pick(
        fit_claims(none, strong, hot_fit), "c1_share_from_none", "c6_share_quarter", "share_both", "T240_both", "zeta_both", "distances_in_band",
        "wall_both", "Tgas145_both") | {"share_finest": hot_fit.wall_share(),
                                       "bare_both": at_c5(hot_fit.zeta, 0.0).speed},
    "nine conditions: wall taken away from the fit to speed and temperature": pick(
        nine_claims(NINE | {"M": no_wall_nine}), "c3_ratio_to_none", "c3_ratio_to_strong", "rms_T_both", "rms_lnV_both"),
    "nine conditions: that front used as the fit without wall loss": pick(
        nine_claims(NINE | {"E1": no_wall_nine}), "c4_both_minus_none", "rms_T_none", "rms_lnV_none"),
    "nine conditions: fit without wall loss and strong fit exchanged": pick(
        nine_claims(NINE | {"E1": NINE["E2"], "E2": NINE["E1"]}), "c4_strong_minus_none", "rms_T_strong", "rms_lnV_strong"),
    "speeds of the paper's model used as measured": pick(
        nine_claims(NINE, model_speed), "rms_lnV_none", "rms_lnV_strong", "rms_lnV_both", "c4_both_minus_none"),
    "strong fit with zeta 0.29 before the wall is taken away": {"bare_strong": bare["M"].speed},
    "bound on gasification at 1050 K instead of 900 K": {
        "c5_cooling_over_slope": COOL[1050.0] / SLOPE4, "cooling_900": COOL[1050.0],
        "cooling_900_gas": COOL_GAS * COOL[1050.0] / COOL[900.0]},
    "gasification rates half of the factor named": {"T145_gasification_3": half_rate[3.0], "T145_gasification_30": half_rate[30.0]},
    "char does not burn with oxygen, mixing length 0.5 and 2 dp": pick(char_claims(*no_oxygen), "c7_char_differs"),
    "mixing length 3 dp with 0.5 dp, wall share of the strong fit": {
        "c7_share_differs": abs(mix3.wall_share() - strong.wall_share())},
    "products of the char and steam left out of the gas energy balance": {"c8_heat": no_exchange.balances()["heat"]},
    "moisture left out of the element balances": {"c8_elements": max(both.balances(count_moisture=False)[e] for e in "CHO")},
    "cells of 2 mm instead of 1 mm": {
        "c8_check_speed": coarse_check(), "c8_halved_speed": changes(HALF, coarse_fits, READ["front speed"]),
        "c8_halved_T145": changes(HALF, coarse_fits, READ["Ts at 145 mm"])},
    "temperature read one cell (6 mm) further back, this program only": {"c8_check_T145": check_gap(_shift, "_T145")},
    "bed of 0.20 m instead of 0.60 m": {
        "c8_long_T145": changes(short, FITS, READ["Ts at 145 mm"]), "Tmax_none_long": short["fit without wall loss"].highest()},
    "bed of 0.12 m instead of 0.60 m": {"c8_long_speed": changes(stub, FITS, READ["front speed"])},
    "dry instead of wet fuel flux in the hand balance": left_claims(left_shares(dry=True)) | {
        "left_C5_mean_peak": heat_left(_r.mair_exp_kg_m2_s, M.DRY * _r.mbms_exp_kg_m2_s, PEAKS.mean())},
    "highest temperatures 40 K higher in the hand balance": {"c9_left_low": min(left_shares(warmer=40.0).values())},
    "temperatures of the paper's profile 100 K lower": {"paper_left_share": _paper["share"]},
    "char left behind the flame 0.45 instead of 0.55 mmol/s": {"paper_char_burnt": 1 - 0.45 / CHAR_MADE},
    "thermocouples 28 mm apart": {"speed_fig4": fig4_front(spacing=28.0)},
    "Fig. 4 read 100 s later": {
        "T145_fig4": np.interp(145, _late[::-1], _t4[::-1]), "T240_fig4": np.interp(240, _late[::-1], _t4[::-1])},
    "slope of Fig. 4 without the last thermocouple": {"slope_fig4": -np.polyfit(BEHIND4[:-1] / 1e3, T4[:-1], 1)[0]},
    "only the highest value of the eight traces": {"peaks_mean": PEAKS.max()},
    "tube with half the heat capacity": {"share_tube": half_tube.wall_share(), "T240_tube": half_tube.behind(0.24)},
    "scan without slow flames and tubes": pick(scan_claims(without(scan.mixing_over_dp > 0.5, tubes=False)),
                                               "share_low", "share_high", "char_high"),
    "scan with 100 K less in every fit without wall loss": pick(
        scan_claims(colder), "T145_no_wall_low", "no_wall_above_band_low", "T145_co2_2dp", "T145_no_wall_44", "conditions_above_50K"),
    "scan with the stored shares, char and speeds of the row below": pick(
        scan_claims(scan.assign(wall_share=scan.wall_share.shift(-1), T240_K=scan.T240_K.shift(-1),
                                rms_T145_others_K=scan.rms_T145_others_K.bfill().shift(-1).bfill())),
        "share_hot_bed", "share_slow_44", "T240_slow_44", "rms_T_base", "rms_T_edge", "rms_T_edge_co2", "rms_T_no_exchange"),
    "scan without gasification at a third of its rate": pick(
        scan_claims(without(scan.label.str.contains("1/3"))), "share_high_cold", "char_low", "bare_high"),
    "scan without the fits at zeta 0.02": pick(scan_claims(without(scan.kind == "edge")), "bare_low", "Tgas_high"),
    "scan without the heat of pyrolysis": pick(scan_claims(without(scan.label.str.contains("heat 0.3|heat of"))), "Tgas_low"),
    "conditions C3 and C4 left out": {
        "share_cond_low": scan[(scan.kind == "condition") & (scan.condition != "C4")].wall_share.min(),
        "share_cond_high": scan[(scan.kind == "condition") & (scan.condition != "C3")].wall_share.max()},
    "Jacobian with 1.5 times the zeta of the residual": {"jacobian_gap": jacobian_gap(both, zeta=1.5)},
    "live fit with the base void fraction against the stored row of 0.4": {
        "scan_live_gap": scan_gap(LIVE | {"void fraction 0.4": both})},
}
claims.define_rows(list(ROWS))
_failed = {row: [n for n, x_ in moved.items() if claims.breaks(row, n, float(x_))] for row, moved in ROWS.items()}
for row, moved in ROWS.items():
    print(f"{row}: " + "; ".join(f"{n} {float(x_):.4g}{'' if n in _failed[row] else ' (within tolerance)'}" for n, x_ in moved.items()))
_open = sorted(set(claims.metrics) - {n for v in _failed.values() for n in v})
print(f"{len(ROWS)} rows; claims that no row fails: {', '.join(_open) or 'none'}")
TIMES["break rows"] = time.time() - t0

# %% [markdown]
# **What the page does not claim.** That the authors' model is rebuilt or that its agreement is wrong; that the wall loss of this tube is
# measured; that a wide bed runs at any given speed (taking the wall away gives 16 to 20 mm/min **in this model** at C5, over the
# inputs tried); a cause for the fall of the measured speed at 4 mm between 0.10 and 0.15 m/s, which stays open.

# %% [markdown]
# ## What pymrm adds
#
# The operators (`construct_convflux_upwind`, `construct_grad`, `construct_div`), `NumJac` for the pointwise functions, and `newton` with bounds
# for the 13 coupled fields with the front speed, or the fitted constants, as extra unknowns. The extra row and column are added
# with SciPy. The balances, the closures and the hand checks are this page's; the kinetics and properties are the paper's. The
# paper itself names the wall as the main cause of the cooling behind the flame; what this page adds is the test that the speed does not show it, and the size of
# what stays open.

# %% [markdown]
# ## Reuse
#
# Speeds alone favour the fit without wall loss (R4), the one that is far too hot behind the flame. So:
#
# - **Do not read the wall loss from the front speed, or from the char that is left.** At C5, and at the seven other
#   conditions with a temperature, a fit without any wall loss meets the measured speed too.
# - **Keep the thermocouples logging after the front has passed** and compare the bed about 150 mm behind it with a model without
#   loss. With the base inputs this separated loss from no loss by more than 50 K at six of the seven other conditions, each fitted to
#   its own speed, and not at C4 (15 mm particles, 0.15 m/s). It needs a heat transfer from gas to particles that is not far below the
#   correlation, and it does not give the size of the loss. In the fits of R6, equal in speed and in this temperature,
#   the gas 145 mm behind the front runs from 954 to 1679 K, so in this model a gas temperature would tell a slow flame from a fast one;
#   the paper has no such measurement to try it on.
#
# `heat_left(air, fuel, temp)` is the hand balance of R2. It raises an error outside the range of the nine conditions, and when the air
# could burn more than the fuel that arrives. It does not see how much CO and H2 leaves, so its result is no wall loss.
#
# **Another fuel or bed:** change the constants at the top of `model.py`, and `Closures`. **Related pages:** `B3.9` and `B3.14`
# (pyrolysis of wood without a flame), `D2.6` (a thermal front in a packed bed), `D3.10` (moving fronts in a fixed catalyst bed).

# %%
print(f"new case, 0.15 kg/m2/s of air, 0.045 kg/m2/s of bark, 1100 K: {heat_left(0.15, 0.045, 1100.0):.2f}")
print(f"ends of the range: {heat_left(0.05, 0.02, 900.0):.2f}, {heat_left(0.2, 0.07, 1300.0):.2f}")
for bad in ((-0.12, 0.043, 1100.0), (0.12, 0.043, 500.0), (0.2, 0.02, 1100.0)):
    try:
        heat_left(*bad)
    except ValueError as err:
        print(f"heat_left{bad}: {err}")

# %%
# Numbers typed in the text, tied to their claims.
for literal, name in (
        ("43 %", "share_strong"), ("1142", "T145_none"), ("657", "T145_strong"), ("6 %", "share_low"), ("48 %", "share_high"),
        ("843", "T145_co2_2dp"), ("922", "T145_no_wall_44"), ("69", "rms_T_base"), ("118", "rms_T_edge"),
        ("137", "rms_T_edge_co2"), ("64", "rms_T_no_exchange"), ("954", "Tgas_low"), ("1679", "Tgas_high"), ("6", "conditions_above_50K"), ("16", "bare_low"), ("20", "bare_high")):
    claims.says(literal, name)
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

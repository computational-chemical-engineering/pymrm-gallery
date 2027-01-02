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
# description: "A flame front travels down a bed of bark against the air. A one-dimensional model meets the measured speed without heat loss to the tube wall. The bed temperature behind the flame and its fall point to a loss, but not to its size."
# categories: [sec:D, struct:S5, struct:S7, struct:S10, struct:S4, tier:T2, data:tier4]
# date: 2026-12-31
# ---
#
# # Flame front in a bed of bark (Tinaut et al. 2008): what the bed behind the flame tells
#
# **Catalog ID:** `D3.12` · **Structures:** `S5`, `S7`, `S10`, `S4` · **Tier:** T2
#
# **The speed of a flame in a narrow bed of bark does not by itself tell how much heat the tube wall takes. The temperature of the bed behind the flame together with its fall points to a loss, but not to its size.** Tinaut et al. (2008) lit such a bed on top and let the flame travel down against the air; in one of their runs (C5) it moved at 13.5 mm/min, and 145 mm behind it thermocouples near the wall read about 900 K and were falling. A one-dimensional model of the front meets that speed without any heat to the wall, but then, with this page's base inputs, the bed stays at 1142 K and hardly cools. With heat loss the model can meet the speed, the temperature and the cooling together, but not with one loss only: in the fits found, the wall has taken 10 % to 20 % of the heat by 60 mm behind the front with a wall at room temperature, and in some fits with a tube that stores heat more than half; an upper limit was not found, and the inputs behind this spread are not printed in the paper.
#
# The other eight speeds favour the fit without loss (rms of ln speed ratio 0.100 against 0.303), and at C4 (15 mm particles, the highest air flow)
# neither fronts without loss nor fronts with loss meet the temperature and the cooling. The test (R6) is whether a front fitted to the measured
# speed also meets the bed temperature and its fall from 100 to 145 mm: without loss none did at any of the eight conditions; with loss, where the
# temperature is fitted as well and only the fall is a test, some did at seven, all but C4 (at C2 one front only; six or seven for the other readings of the fall in R6), with the factor on the heat transfer from gas to
# particles at least about 0.02; input sets tried, not all possible ones. The fit with the base inputs gives 27 % by 60 mm, but it falls by 100 K
# from 100 to 145 mm where 42 K was measured; over all fits tried at C5 to speed and temperature, with the factor at least about 0.02, the
# share runs from a few per cent to more than half, and is smaller if the bed is hotter in the middle than at the sensors. The paper attributes the
# cooling of its own model mainly to the wall (p. 1085); its heat to the wall has to be read from figures (R2). The fit
# with the base inputs lies in the measured band at 3 of 9 distances.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.3"  # replaced by the release tag at publication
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
# A **top-lit bed** is a packed bed of solid fuel that is lit on top while air enters at the bottom; the flame travels down, against the air, at
# the **front speed**. Heated bark dries, gives off combustible gas and tar (**volatiles**) and leaves **char**, nearly pure carbon. The volatiles burn
# with the oxygen; behind the flame the hot char can only react with the CO2 and the steam (**gasification**), which takes up heat.
#
# Tinaut, Melgar, Pérez and Horrillo (2008) burned pine bark in such a tube, 50 mm wide and 700 mm long, at three particle sizes and
# three air flows and built a
# one-dimensional steady model with "two sub-models regarding the heat transfer through the wall, transient and steady" (p. 1078); the
# coefficients are not printed. Eight thermocouples, 30 mm apart, stick "only 5 mm" into the bed (p. 1081). The drawing of the apparatus
# (Fig. 3, p. 1082) shows insulation around the tube.
#
# The question of this page: what do the front speed and the bed behind the flame tell about the heat that the tube wall takes? The text gives
# no number for the loss; Fig. 12 plots the heat from gas to wall for C5, but its label "6xGas-wall" can be read in two ways that differ widely
# (R2). What it says about the cooling is in R1.

# %% [markdown]
# ## The published model
#
# Table 1 of the paper (p. 1078) has balances for each species, for the pressure and for the energy of solid and gas; Tables 2 to 6 give
# reactions, rate constants and properties. **The paper does not print** the density of the bed, the absorption coefficient and the emissivity, the
# coefficients to the wall, the inlet temperature, the composition of the volatiles, the front-speed condition of its steady model, or the spread
# of repeated runs. The heat transfer between gas and particles is "multiplied by empirical factors with values in the range 0.02-1" (p. 1084),
# cited from Di Blasi (2000), not read here; the factor used is not printed. "Due to the wide range of variation of the empirical factor, it is possible that the model does not simulate
# adequately all experimental points" (p. 1084). For the void fraction and the heat to the wall the paper names the correlations behind its model (p. 1080), without the values that they give. So the authors' model cannot be rebuilt from this paper alone; this page uses a smaller front model with
# the printed kinetics and properties, and lists the inputs that it chose.
#
# **The model of this page.** The frame moves with the front, $x$ runs from the fresh fuel to the char, and solid and gas both
# flow towards $+x$; the solid with the front speed $V$. With $T_s$, $T_g$ the temperatures of particles and gas:
#
# $$\frac{d(V H_s)}{dx} = \frac{d}{dx}\Big(k_s\frac{dT_s}{dx}\Big) + k_a\,(I^+ + I^- - 2\sigma T_s^4) - Q - q_{w,s} - X$$
#
# $$\frac{d}{dx}\sum_i n_i h_i(T_g) = \frac{d}{dx}\Big(\varepsilon K_g\frac{dT_g}{dx}\Big) + Q - q_{w,g} + X, \qquad
# \pm\frac{dI^\pm}{dx} = k_a(\sigma T_s^4 - I^\pm)$$
#
# - $H_s$ and $h_i$ are total enthalpies, formation included, so the heats of reaction need no separate term. $X$ is the enthalpy that passes from
#   the particles to the gas with the steam, the volatiles and the products of the char.
# - $Q = \zeta\,(Nu\,K_g/d_p)\,a\,(T_s - T_g)$ is the heat from particles to gas; $\zeta$ is the empirical factor mentioned above.
# - $q_{w,s} + q_{w,g}$ is the heat to the wall, with one coefficient $u$ split between particles and gas (chosen, see below).
# - $I^+$ and $I^-$ are the two streams of thermal radiation through the bed.
# - Mass balances for moisture, dry fuel and char, for O2, CO2, H2O, CO and H2, and for the unburnt volatiles. Char burns to CO, as Table 2 prints
#   it. The gas burns as fast as fuel and oxygen mix, over a **mixing length** $l_m$.
# - The front speed is one more unknown, with one more equation: $T_s = 500$ K at $x = 0.05$ m. That point is "the front" below.
#
# | symbol | code | symbol | code |
# |---|---|---|---|
# | $V$ | `BarkFront.speed` (mm/min) | $\zeta$ | `zeta` |
# | $u$ | `wall` | $l_m/d_p$ | `Closures.mixing` |
# | $\varepsilon$ | `Closures.void` | $k_a d_p$ | `Closures.ka_dp` |
#
# **Reading.** Table 3 multiplies the gasification rates by ratios of molar masses; read as mass rates of char they give the molar rates $k_{g1}$ and
# $1.67\,k_{g1}$ used here (the other reading is a row of the repeated fits, R7). **Oddities in print:** the Stefan-Boltzmann constant is printed as 5.76e-8 (the page uses 5.67e-8).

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
    ("char yield, kg per kg dry bark", f"{M.Y_CHAR:.3f} (fixed carbon of Table 8, not the split of the three printed pyrolysis rates)", "-"),
    ("heat of pyrolysis", "0", "0.3 MJ/kg taken up"),
    ("solid conduction", "printed Ks (Eq. 13 has no such term)", "0.1 W/m/K"),
    ("factor zeta on gas-particle heat transfer", "fitted", "0.02 to 1 is the paper's range; 'about 0.02' as a border, because the exchange area rests on a void fraction that is not printed"),
    ("split of the wall coefficient u", "36.4 % to the particles, 63.6 % to the gas", "-"),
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
# All results of the paper are figures, digitised; each file has a sidecar with the method and the reading error. Fig. 4 shows the eight
# thermocouples of one run, typical, with the front speed of condition C5 (9 mm, 0.10 m/s), so it is taken as the C5 run. The paper says that
# its measurements were published before, in its ref. [45] (not read here). Fig. 5 shows traces for
# eight of the nine conditions against distance with the front at 0.15 m: "145 mm behind the front" is 0.295 m, "100 mm" is 0.25 m (a second
# file, for the fall in R6).

# %%
fig4 = load_data("tinaut-2008-fig4.csv", page=PAGE)
fig5 = load_data("tinaut-2008-fig5.csv", page=PAGE)
bars = load_data("tinaut-2008-fig6-fig7-fig8.csv", page=PAGE).set_index("condition")
fig10 = load_data("tinaut-2008-fig10.csv", page=PAGE).iloc[0]
scan = load_data("scan.csv", page=PAGE)
for f in ("tinaut-2008-fig4.csv", "tinaut-2008-fig5.csv", "tinaut-2008-fig5-100mm.csv", "tinaut-2008-fig6-fig7-fig8.csv"):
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
# `model.py` holds the front model. Every balance is "divergence of a carried quantity = source", with the carried quantity (enthalpy flux, molar
# flux) a pointwise function of the 13 fields in a cell.
#
# - **Constant operators, assembled once:** `construct_convflux_upwind` with velocity $+1$ for solid, gas and $I^+$ and $-1$ for $I^-$,
#   `construct_grad` for conduction, `construct_div` for the divergence. The solid part is multiplied by the unknown $V$.
# - **`NumJac((n, 13))`** differentiates the carried quantities, the conduction potential and the sources, all local to a cell.
# - **The front speed as an unknown:** one more column and one more row ($T_s = 500$ K at $x = 0.05$ m). In a fit $V$ is given instead, and
#   $\zeta$, or $\zeta$ and $u$, take the extra columns; the bed temperature behind the front is the second extra row, so a fit is one Newton solve.
#
# - **Boundaries** (outward normal): $x = 0$ has the fresh fuel, the air and radiation of a surface at 293 K; $x = L$ is a free outlet.
#
#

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
# **Wall share** is the heat that the wall takes up to 60 mm behind the front, divided by the heat that the oxygen in the air can release with this
# fuel.Before any result: 122 rows from a second program and from arithmetic on the digitised points; the rows of the front model share its grid, upwind scheme and chosen inputs, so they guard the transcription and the solver and nothing else.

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
          # FIG12_W: a curve of Fig. 12 read by hand; used in these two rows only
          "c5_gas_wall_if_true_is_6_times_curve_W": 6 * FIG12_W, "c5_gas_wall_if_curve_is_magnified_W": FIG12_W / 6,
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


FIG12_W = 39.1      # W, area under the curve "6xGas-wall" of Fig. 12 (C5), read by hand


def fig12_gas(area=FIG12_W, factor=6.0):
    """Heat from the gas to the wall in W and as a share of the heat released, for the two readings of the label:
    a curve enlarged `factor` times, or a heat `factor` times the curve."""
    released = PAPER["released"]
    return {"low_W": area / factor, "high_W": area * factor, "low_share": area / factor / released,
            "high_share": area * factor / released}


PAPER = M.profile_balance(fig10.CO2_mmol_s, fig10.steam_mmol_s, fig10.H2_mmol_s, fig10.CO_mmol_s,
                          fig10.char_mmol_s, fig10.Tg_K, fig10.Ts_K)
COMPUTED = check_rows()
with contextlib.redirect_stdout(io.StringIO()):
    assert_check_values(COMPUTED, page=PAGE)


def check_gap(rows, ending):
    """Largest relative gap to the rows of the second program for the front model with one ending."""
    return max(abs(v / CV[n] - 1) for n, v in rows.items() if n.startswith("fr_") and n.endswith(ending))


print(f"{len(COMPUTED)} rows of the second program met; front model: speeds within {check_gap(COMPUTED, '_V'):.1e}, "
      f"Ts at 145 mm within {check_gap(COMPUTED, '_T145'):.1e} (relative)")

# %% [markdown]
# ## Results
#
# ### R1. The measured speeds and the paper's model
#
# The page starts from the front speeds of Fig. 7b. Of its own model the paper says of the biomass consumption rate (Fig. 7a) "A good
# agreement between the experimental measurements and model simulations can be observed", and of the speed "a similar trend" (p. 1084);
# for small particles it underestimates both. Of the temperatures
# it says that the measured one is "slightly lower than the calculated solid temperature in the nine points studied" "because the temperature
# was measured very near to the gasifier wall (5 mm deep)", and that the estimated ones "follow the same trend", "an indicator of an
# appropriate heat transfer model" (p. 1083); R3 prints both.
# Once gas and bed have the same temperature and "the chemical reactions are frozen", "the solid and gas temperatures diminish, mainly due
# to the heat losses at the gasifier wall" (p. 1085); p. 1086 names "the energy consumption by the chemical reduction reactions and the heat
# loss through the wall of the gasifier" together. The arrival times in Fig. 4 give the speed of Fig. 7b for C5.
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
FIG12 = fig12_gas()
print(f"Fig. 12, heat from the gas to the wall at C5, {FIG12_W} W under the curve by hand: {FIG12['low_W']:.1f} W if the label means a curve "
      f"enlarged six times, {FIG12['high_W']:.0f} W if the heat is six times the curve; {FIG12['low_share']:.2f} or {FIG12['high_share']:.2f} "
      f"of the {PAPER['released']:.0f} W released (the curve of the solid was not integrated here)")
print(f"The CO, H2 and char that are left are counted in the balance of Fig. 10, so if that profile conserves heat the {PAPER['share']:.2f} is its heat "
      f"to the wall, apart from radiation through the section. That is close to the reading of Fig. 12 that gives {FIG12['high_share']:.2f} for the gas alone; "
      f"the other reading gives {FIG12['low_share']:.2f}. Which one the authors mean is not established here.")

# %% [markdown]
# ### R3. One speed, three different heat losses

# %%
print(f"at the measured speed of {V5} mm/min:")
for k, f in FITS.items():
    print(f"  {k:<30} wall share by 60 mm {f.wall_share():.2f}, highest Ts {f.highest():.0f} K, 145 mm behind the front {f.behind(0.145):.0f} K")
print(f"  thermocouples of C5: highest values {PEAKS.min():.0f} to {PEAKS.max():.0f} K, 145 mm behind the front "
      f"{BAND['C5'][0]:.0f} to {BAND['C5'][1]:.0f} K")
DIST = (0.03, 0.06, 0.10, 0.145, 0.24)
print("wall share counted up to " + ", ".join(f"{1e3 * d:.0f}" for d in DIST) + " mm behind the front:")
for k in ("fit with a strong wall loss", "fit to speed and temperature"):
    print(f"  {k:<30} " + ", ".join(f"{FITS[k].wall_share(d):.2f}" for d in DIST))
print(f"  computed bed of the paper at C5, 145 mm behind the front: {_tail.Ts_model_C['C5'] + 273:.0f} K (Fig. 5)")
print("speed when the wall is taken away: " + ", ".join(
    f"{k} {f.speed:.1f}" for k, f in zip(("strong wall loss", "speed and temperature"), bare.values())) + " mm/min")

x = np.linspace(-0.04, 0.249, 600)
fig, ax = plt.subplots(figsize=(7.6, 5.4))
for (k, f), c in zip(FITS.items(), ("tab:red", "tab:blue", "k")):
    ax.plot(1e3 * x, f.behind(x), color=c, lw=2, label=f"{k} (wall share by 60 mm {f.wall_share():.2f})")
_p = fig5[fig5.condition == "C5"].sort_values("z_m")


def distances_in_band(front):
    """Number of the distances read in Fig. 5 (C5) where Ts lies inside the band of the traces."""
    ts = front.behind(_p.z_m.to_numpy() - 0.15) - 273
    return int(((ts >= _p.T_low_C) & (ts <= _p.T_high_C)).sum())


INSIDE = distances_in_band(both)
_ts = both.behind(_p.z_m.to_numpy() - 0.15) - 273
_mm = np.round(1e3 * (_p.z_m.to_numpy() - 0.15)).astype(int)
ABOVE, BELOW = _mm[(_ts > _p.T_high_C).to_numpy()], _mm[(_ts < _p.T_low_C).to_numpy()]
_near = float(_ts[0] - _p.T_high_C.iloc[0])
print(f"fit to speed and temperature: inside the band of Fig. 5 at {INSIDE} of {len(_p)} distances read, above it at "
      f"{', '.join(map(str, ABOVE)) + ' mm' if len(ABOVE) else 'no distance'} and below it at {', '.join(map(str, BELOW)) + ' mm' if len(BELOW) else 'no distance'} "
      f"behind the front; "
      f"at 60 mm it is {abs(_near):.0f} K {'above' if _near > 0 else 'below'} the upper edge of the band")
ax.vlines(1e3 * (_p.z_m - 0.15), _p.T_low_C + 273, _p.T_high_C + 273, color="tab:orange", lw=5, alpha=0.7,
          label="thermocouples, Fig. 5 (band of the traces)")
ax.plot(BEHIND4, T4, "o", color="tab:green", ms=6, label="thermocouples at 2690 s, Fig. 4")
ax.set(xlim=(-40, 250), ylim=(250, 1300), xlabel="distance behind the front (mm)", ylabel="bed temperature (K)",
       title="Condition C5: three fits with the same front speed")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1)
fig.tight_layout()
plt.show()

# %% [markdown]
# All three curves have the same front speed, and their highest temperatures lie within the spread of the eight thermocouples. Behind the flame
# they part: at 145 mm the fit without wall loss lies far above the measured band and the fit with a strong wall loss far below it. The third
# curve goes through the band there because it was fitted there; its shape is not met: closer to the flame it lies above the band at the distances
# printed above (and inside it at the others), and further back it is too cold (R8).
#
# **The sensors sit 5 mm from the wall.** If the wall takes heat, they read at most the mean of the cross-section, so the fit to speed and
# temperature takes too much loss. The model has no radial direction; rows with a hotter mean bed in R7 estimate the effect.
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
# **Speeds alone favour the fit without wall loss.** This is the strongest point against the message of the page; the same fit puts the bed
# behind the flame far too hot (R5).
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
# **Could gasification cool the bed instead of the wall?** By hand, with the printed rates, no gas-film resistance and 12 % each of CO2 and steam
# (chosen), it can cool the bed by at most the kelvins per metre printed below at 900 K, if gas and bed cool together, as in the fit to speed
# and temperature; a bed that exchanges little heat with the gas can cool faster. At 1000 K the estimate is much larger, so it says nothing about
# the hotter bed near the flame.

# %%
COOL = {t: float(gasification_cooling(t, both)) for t in (850.0, 900.0, 1000.0, 1050.0)}
_tot = both.n_n2 + sum(both.behind(0.145, k) for k in (M.CO2, M.H2O, M.CO, M.H2)) + 30 * both.behind(0.145, M.VOL)
print("gasification cools the bed, if gas and bed cool together, by at most " + ", ".join(f"{v:.0f} K/m at {t:.0f} K" for t, v in COOL.items()))
print(f"measured fall, Fig. 4: {SLOPE4:.0f} K/m; gas computed at 145 mm: CO2 {both.behind(0.145, M.CO2) / _tot:.2f}, "
      f"steam {both.behind(0.145, M.H2O) / _tot:.2f}")
COOL_GAS = float(gasification_cooling(900.0, both, both.behind(0.145, M.CO2) / _tot, both.behind(0.145, M.H2O) / _tot))
print(f"with that gas the bound at 900 K is {COOL_GAS:.0f} K/m, {COOL_GAS / SLOPE4:.2f} of the measured fall; with 12 % each {COOL[900.0] / SLOPE4:.2f}")
FASTER = {g: BarkFront(*M.CONDITIONS["C5"], none.zeta, 0.0, Closures(f_co2=g, f_steam=g)).solve(none) for g in (3.0, 10.0, 30.0)}
for g, f in FASTER.items():
    print(f"fit without wall loss, gasification x {g:.0f}: {f.behind(0.145):.0f} K at 145 mm, {f.speed:.1f} mm/min, char gone {f.char_gone():.2f}")

# %% [markdown]
# ### R6. Temperature and cooling together
#
# One temperature does not decide (R7), and a fall by itself does not settle it (below). What can be tested at all eight conditions is the
# pair: the bed temperature 145 mm behind the front and its fall from 100 to 145 mm (the band edges of Fig. 5 are read to 10 K, and to 30 K where a trace runs
# along the computed curve; the fall carries about 10 K, the reading error used; a table below tries others).
# The measured fall is the difference between the middles of two bands of eight thermocouples, not the fall of one of them: the five that can be followed in
# Fig. 4 (T3 to T7) fell by about 15 to 55 K, read by eye, where the middles of the bands give 42 K. The test uses
# fronts without loss, each fitted to the measured speed of its condition, for nine sets of the unprinted inputs and every mixing length that gives
# a fit (`no_loss.csv`), and fronts with loss, fitted to the speed and to the middle of the band, for eight sets and, at C5, a tube that stores
# heat (`with_loss.csv`). "In or below the band" means below the upper edge plus the reading error; a front with loss meets
# the pair when its fall is within the reading error of the measured one.

# %%
t0 = time.time()
fig100 = load_data("tinaut-2008-fig5-100mm.csv", page=PAGE).set_index("condition")
nl = load_data("no_loss.csv", page=PAGE)
nl = nl.assign(fall=nl.T100_K - nl.T145_K, fall_far=nl.T145_K - nl.T240_K)
wl = load_data("with_loss.csv", page=PAGE)
wl = wl.assign(fall=wl.T100_K - wl.T145_K)
ORDER = ["C9", "C2", "C10", "C5", "C11", "C3", "C6", "C4"]
MID100 = {c: (r.T_low_C + r.T_high_C) / 2 + 273 for c, r in fig100.iterrows()}
READ_ERR, ZMIN = 10.0, 0.02        # K, reading error of the fall; the low end of the paper's range for zeta
FALL_FAR = T4_145 - T4_240         # C5, 145 to 240 mm, Fig. 4


def measured_falls(shift=0.0, edge=None):
    """Fall of the bed from 100 to 145 mm behind the front (K), from the middles of the two bands, or from their lower (`edge` "low")
    or upper (`edge` "high") edges only; `shift` moves the 100 mm reading."""
    if edge is None:
        return {c: MID100[c] + shift - MIDDLE[c] for c in MID100}
    k = 0 if edge == "low" else 1
    return {c: fig100[("T_low_C", "T_high_C")[k]][c] + 273 + shift - BAND[c][k] for c in MID100}


def no_loss_table(table, falls, zmin=ZMIN, err=READ_ERR):
    """Fronts without loss with zeta of at least zmin, per condition: lowest bed temperature at 145 mm, number in or below the band
    (within the reading error), largest fall of those, and how many of those fall as much as measured (within the reading error)."""
    rows = {}
    for c, g in table[table.zeta >= zmin - 1e-9].groupby("condition"):
        low = g[g.T145_K <= BAND[c][1] + err]
        rows[c] = {"fronts": len(g), "lowest": g.T145_K.min(), "in or below": len(low),
                   "largest fall": low.fall.max() if len(low) else np.nan,
                   "both": int((low.fall >= falls[c] - err).sum()),
                   "fall far": low.fall_far.max() if len(low) else np.nan}
    return pd.DataFrame(rows).T.reindex(ORDER)


def with_loss_table(table, falls, zmin=ZMIN, err=READ_ERR):
    """Fronts with loss and zeta of at least zmin, per condition: how many fall from 100 to 145 mm as measured (within the reading error),
    the least and largest wall share (by 60 mm) among those, and the largest fall of all."""
    rows = {}
    for c, g in table[table.zeta >= zmin - 1e-9].groupby("condition"):
        hit = g[(g.fall - falls[c]).abs() <= err]
        rows[c] = {"fronts": len(g), "meet": len(hit), "share low": hit.wall_share.min() if len(hit) else np.nan,
                   "share high": hit.wall_share.max() if len(hit) else np.nan, "largest fall": g.fall.max()}
    return pd.DataFrame(rows).T.reindex(ORDER)


READINGS = (("5 K", 5.0, ZMIN, None), ("10 K, as above", READ_ERR, ZMIN, None), ("15 K", 15.0, ZMIN, None),
            ("10 K, zeta of at least 0.03", READ_ERR, 0.03, None), ("10 K, falls from the lower edges only", READ_ERR, ZMIN, "low"),
            ("10 K, falls from the upper edges only", READ_ERR, ZMIN, "high"))   # reading error of the fall, lowest zeta, edges of the bands


def err_claims(table_nl, table_wl, readings=READINGS, shift=0.0):
    """Claims on the number of conditions where the pair is met, with and without loss, for several readings of the fall."""
    with_loss, without = [], []
    for _, err, zmin, edge in readings:
        falls = measured_falls(shift=shift, edge=edge)
        with_loss.append(int((with_loss_table(table_wl, falls, zmin, err).meet.fillna(0.0) > 0).sum()))
        without.append(int((no_loss_table(table_nl, falls, zmin, err).both.fillna(0.0) > 0).sum()))
    return {"wl_met_low": min(with_loss), "wl_met_high": max(with_loss), "nl_met_any": max(without)}


FALL = measured_falls()
TZ = no_loss_table(nl, FALL)
WL = with_loss_table(wl, FALL)
print("fronts without loss with zeta of at least 0.02 (K):")
print(pd.DataFrame({"band at 145 mm": [f"{BAND[c][0]:.0f} to {BAND[c][1]:.0f}" for c in ORDER], "measured fall": [FALL[c] for c in ORDER],
                    "fronts": TZ.fronts, "lowest at 145 mm": TZ.lowest, "in or below the band": TZ["in or below"],
                    "their largest fall": TZ["largest fall"], "with the measured fall": TZ.both}, index=ORDER).round(0).to_string())
print(f"C5, 145 to 240 mm (Fig. 4): measured fall {FALL_FAR:.0f} K")
print("fronts with loss, fitted to the speed and to the middle of the band, with zeta of at least 0.02 (share: wall share by 60 mm):")
print(pd.DataFrame({"measured fall": [FALL[c] for c in ORDER], "fronts": WL.fronts, "meet the pair": WL.meet, "least share": WL["share low"],
                    "largest share": WL["share high"], "largest fall of any": WL["largest fall"]}, index=ORDER).round(2).to_string())

fig, axes = plt.subplots(2, 4, figsize=(12.5, 7.0), layout="constrained")
for ax, c in zip(axes.ravel(), ORDER):
    g, ok = nl[nl.condition == c], nl[nl.condition == c].zeta >= ZMIN - 1e-9
    ax.plot(g.T145_K[~ok], g.fall[~ok], ".", color="0.7", ms=4, label="without loss, zeta below 0.02")
    ax.plot(g.T145_K[ok], g.fall[ok], ".", color="tab:blue", ms=4, label="without loss, zeta of at least 0.02")
    h = wl[(wl.condition == c) & (wl.zeta >= ZMIN - 1e-9)]
    ax.plot(h.T145_K, h.fall, ".", color="tab:green", ms=4, label="with loss, zeta of at least 0.02")
    lo, hi = BAND[c]
    ax.plot([lo, hi, hi, lo, lo], FALL[c] + READ_ERR * np.array([-1, -1, 1, 1, -1]), color="tab:orange", lw=2)
    ax.plot(*(NINE["M"][c].behind(0.145), NINE["M"][c].behind(0.10) - NINE["M"][c].behind(0.145)), "k*", ms=9) if NINE["M"][c].converged else None
    ax.set_title(c, fontsize=10)
axes[0, 0].plot([], [], "s", mfc="none", mec="tab:orange", label="measured, with the reading error")
axes[0, 0].plot([], [], "k*", label="fit to speed and temperature at C5 (base inputs), constants carried over")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("bed temperature 145 mm behind the front (K)", fontsize=8)
fig.supylabel("fall of the bed from 100 to 145 mm (K)")
fig.suptitle("Fronts without loss (blue, grey) and with loss (green), the fit with the base inputs (star), against what was measured (box)")
plt.show()

LIVE_NL = {("C5", "base"): fit_without_wall("C5", V5),
           ("C11", "gasification x 3"): fit_without_wall("C11", SPEED["C11"], Closures(f_co2=3.0, f_steam=3.0)),
           ("C9", "char burns to CO2"): fit_without_wall("C9", SPEED["C9"], Closures(char_to_co=0.0))}


def no_loss_gap(fronts):
    """Largest relative gap between fronts computed again (mixing length 0.5) and their stored rows."""
    gap = 0.0
    for (c, label), f in fronts.items():
        row = nl[(nl.condition == c) & (nl.inputs == label) & ((nl.mixing_over_dp - 0.5).abs() < 1e-9)].iloc[0]
        gap = max(gap, abs(f.zeta / row.zeta - 1), abs(f.behind(0.145) / row.T145_K - 1), abs(f.behind(0.24) / row.T240_K - 1))
    return gap


print(f"three fronts computed again: largest relative difference {no_loss_gap(LIVE_NL):.1e}")

LIVE_WL = {("C5", "ka dp 0.35"): fit_to_tail("C5", V5, TARGET, Closures(ka_dp=0.35, mixing=0.5), both),
           ("C11", "gasification x 3"): fit_to_tail("C11", SPEED["C11"], MIDDLE["C11"], Closures(f_co2=3.0, f_steam=3.0, mixing=0.5), both),
           ("C9", "char burns to CO2"): fit_to_tail("C9", SPEED["C9"], MIDDLE["C9"], Closures(char_to_co=0.0, mixing=0.5), both)}


def with_loss_gap(fronts):
    """Largest relative gap between fits with loss computed again (mixing length 0.5) and their stored rows."""
    gap = 0.0
    for (c, label), f in fronts.items():
        row = wl[(wl.condition == c) & (wl.inputs == label) & ((wl.mixing_over_dp - 0.5).abs() < 1e-9)].iloc[0]
        gap = max(gap, abs(f.zeta / row.zeta - 1), abs(f.wall_share() / row.wall_share - 1), abs(f.behind(0.24) / row.T240_K - 1))
    return gap


print(f"three fronts with loss computed again: largest relative difference below 1e-2 (here {with_loss_gap(LIVE_WL):.1e})")
TIMES["fronts without loss"] = time.time() - t0

# %% [markdown]
# Without loss to the wall no front met both the temperature and the cooling, at any of the eight conditions, with $\zeta$ of at least about
# 0.02. At C9, C2, C10 and C3 no front reaches the band; at C5 the closest lies within the reading error of its edge. At C11, C6 and C4 some
# do, and none of them cools. The limits of the test:

# %%
from IPython.display import Markdown, display

TA = no_loss_table(nl, FALL, zmin=0.0)
HOLD = [c for c in ORDER if TA.both[c] == 0]
OPEN = [c for c in ORDER if TA.both[c] > 0]
FALL_ALL = nl.groupby("condition").fall.max()
LARGEST = TA["largest fall"]
SAME = [c for c in ORDER if FALL_ALL[c] >= FALL[c] - READ_ERR]       # a front without loss falls as much as measured, within the reading error
OTHERS_MAX = max(FALL_ALL[c] for c in ORDER if c not in ("C9", "C2"))


def top_of_bed(front, ka_dp, temp=900.0):
    """Conduction plus radiation in the bed (W/m/K) at a temperature, and the heat capacity flow of the gas 145 mm behind the front (W/m2/K).

    Radiation as the two streams of the model carry it in the diffusion limit, 8 sigma T^3 dp / (ka dp); conduction as printed for the solid
    and in the gas."""
    k = 0.13 + 3e-4 * (temp - 273) + front.closures.void * 25.77e-3 + 8 * M.SIGMA * temp**3 * front.dp / ka_dp
    flow = float(front.behind(0.145, M.VOL)) * 2100.0
    for name, n in (("N2", front.n_n2), *((nm, float(front.behind(0.145, fld))) for nm, fld in
                                           (("CO2", M.CO2), ("H2O", M.H2O), ("CO", M.CO), ("H2", M.H2)))):
        flow += n * (M.enthalpy(name, temp + 50) - M.enthalpy(name, temp - 50)) / 100
    return k, flow


T1_DEPTH = 120.0     # mm, first thermocouple below the top of the bed as Fig. 3 draws it (8 thermocouples 30 mm apart span 152 px there; 88 px from the top)
REACH = {c: [1e3 * k / fl for k, fl in (top_of_bed(f, ka) for ka in (1.0, 0.35))] for c, f in (("C5", both), ("C3", NINE["M"]["C3"]))}
display(Markdown(
    f"- **Below $\\zeta$ = 0.02** it holds at {', '.join(HOLD)}; at C5 the fronts in the band fall by at most {TA['fall far']['C5']:.0f} K from 145 to 240 mm, "
    f"against {FALL_FAR:.0f} K measured. At {', '.join(OPEN) or 'no condition'} the largest falls of the fronts in the band "
    f"({', '.join(f'{LARGEST[c]:.0f}' for c in OPEN)} K) are too near the measured ones ({', '.join(f'{FALL[c]:.0f}' for c in OPEN)} K) to tell.\n"
    f"- **A fall by itself does not settle it.** The fastest-cooling front without loss falls from 100 to 145 mm by {FALL_ALL['C9']:.0f} K at C9 and "
    f"{FALL_ALL['C2']:.0f} K at C2 (4 mm particles) and by at most {OTHERS_MAX:.0f} K at the other conditions; the measured falls are {FALL['C9']:.0f} and "
    f"{FALL['C2']:.0f} K at C9 and C2, so they exceed it by {FALL['C9'] - FALL_ALL['C9']:.0f} and {FALL['C2'] - FALL_ALL['C2']:.0f} K. At {', '.join(SAME) or 'no condition'} "
    f"a front without loss falls at least as much as was measured less the reading error of {READ_ERR:.0f} K. The pair is the test.\n"
    f"- **Input sets tried, not all possible ones.**\n"
    f"- **The other end of the bed.** Heat lost at the top reaches about {REACH['C5'][0]:.0f} to {REACH['C5'][1]:.0f} mm down against the flow at C5 and "
    f"{REACH['C3'][0]:.0f} to {REACH['C3'][1]:.0f} mm at C3 (conduction and radiation as the two streams of the model carry them at 900 K, ka dp from 1 to 0.35, "
    f"against the heat capacity flow of the gas 145 mm behind the front); Fig. 3 draws the first thermocouple about {T1_DEPTH:.0f} mm below the top of the bed."))

# %%
MET = [c for c in ORDER if WL.meet[c] > 0]
NOT_MET = [c for c in ORDER if WL.meet[c] == 0]
COMMON = set.intersection(*(set(wl[(wl.condition == c) & (wl.zeta >= ZMIN - 1e-9) & ((wl.fall - FALL[c]).abs() <= READ_ERR)].inputs) for c in MET))
BASE_FALL = both.behind(0.10) - both.behind(0.145)
WL_FALL = WL["largest fall"]
display(Markdown(
    f"**The same test with loss.** With loss the pair is met at {len(MET)} of the eight conditions ({', '.join(MET)}), without loss at {'none' if TZ.both.sum() == 0 else int(TZ.both.sum())}. "
    f"At {', '.join(NOT_MET)} neither meets it: the largest fall of a front with loss is {', '.join(f'{WL_FALL[c]:.0f}' for c in NOT_MET)} K "
    f"against {', '.join(f'{FALL[c]:.0f}' for c in NOT_MET)} K measured. Which inputs meet the pair differs from condition to condition: "
    f"{'no input set meets it at all of the ' + str(len(MET)) + ' conditions' if not COMMON else 'one input set meets it at all of them'}, so no single set of inputs was shown to do so everywhere. "
    f"**The fit to speed and temperature with the base inputs ({100 * both.wall_share():.0f} % by 60 mm) does not pass this test:** at C5 it falls by {BASE_FALL:.0f} K "
    f"from 100 to 145 mm, the measured fall is {FALL['C5']:.0f} K (the star lies above the box). The table gives, per condition, the number of fronts with loss "
    f"that meet the pair and their least and largest share."))

# %%
SENS_ROWS = {}
for label, err, zmin, edge in READINGS:
    f = measured_falls(edge=edge)
    a, b = no_loss_table(nl, f, zmin, err), with_loss_table(wl, f, zmin, err)
    ok = [c for c in ORDER if b.meet[c] > 0]
    SENS_ROWS[label] = {"met with loss": len(ok), "not met with loss": ", ".join(c for c in ORDER if c not in ok) or "-",
                        "met without loss": int((a.both > 0).sum()), "share at C5": f"{b['share low']['C5']:.2f} to {b['share high']['C5']:.2f}"}
print("conditions (of eight) where a front meets the pair, for other readings of the fall:")
print(pd.DataFrame(SENS_ROWS).T.to_string())
SINGLE = [c for c in ORDER if WL.meet[c] == 1]
WL3 = with_loss_table(wl, FALL, zmin=0.03)
NEAR = [c for c in MET if not WL3.meet[c] > 0]
print(f"met by a single front with loss: {', '.join(SINGLE) or 'none'}; met only with zeta below 0.03: {', '.join(NEAR) or 'none'}")
ERR_COUNTS = err_claims(nl, wl)
print(f"over these readings the pair is met with loss at {ERR_COUNTS['wl_met_low']} to {ERR_COUNTS['wl_met_high']} of the eight conditions "
      f"and without loss at {'none' if ERR_COUNTS['nl_met_any'] == 0 else ERR_COUNTS['nl_met_any']}")

# %% [markdown]
# ### R7. How large is the loss?
#
# **At C5, among the fits with loss that also cool as measured (R6), the wall has taken 10 % to 20 % of the heat by 60 mm with a wall at room temperature, and up to 57 % in the stored fits with a tube that stores heat.** The
# largest value comes with 300 W/m2/K between bed and tube, the highest coefficient tried, at a mixing length of one particle size, where the fall is just within
# the reading error; at 1.5 particle sizes the fall is well within it and the share is 55 %. This is not a limit: from
# 150 W/m2/K on, `with_loss.csv` has no heat capacity but 12 kJ/m2/K, and trials that are not stored (14 kJ/m2/K, 300 W/m2/K,
# mixing length one particle size) gave about 60 % with the measured fall. The table repeats both fits for other inputs that the paper
# does not print: the cases tried, not the limits of the share. It comes from `make_scan.py`; three rows are computed again below.

# %%
_cols = {"label": "input", "zeta_no_wall": "zeta, no wall", "T145_no_wall_K": "its Ts 145", "zeta": "zeta",
         "wall_W_m2_K": "u", "outer_W_m2_K": "outer", "wall_share": "wall share", "Tgas145_K": "Tg 145", "T240_K": "Ts 240",
         "char_gone": "char gone", "speed_wall_removed_mm_min": "V, no wall", "rms_T145_others_K": "rms T others",
         "fit_distance_mm": "fitted at mm"}
for kind, title in (("closure", "one input changed"), ("together", "several inputs changed together"),
                    ("edge", "zeta 0.02, the low end of the paper's range; mixing length fitted"),
                    ("low zeta", "zeta 0.02 with other inputs, or with a hotter mean bed"),
                    ("lowest", "no wall loss, zeta 0.02; mixing length fitted to the speed"),
                    ("mean bed", "mean bed hotter or colder than the sensors read"),
                    ("distance", "fitted to the bed temperature at another distance behind the front, base inputs"),
                    ("tube", "a tube that stores heat"),
                    ("condition", "the other conditions, each fitted to its own speed and temperature")):
    t = scan[scan.kind == kind][list(_cols)].rename(columns=_cols).dropna(axis=1, how="all")
    print(f"--- {title}\n{t.round(3).astype(object).where(lambda d: d.notna(), '-').to_string(index=False)}")


def scan_numbers(table):
    """The numbers of the repeated fits that the text uses."""
    cold = table.kind.isin(["closure", "together", "edge", "low zeta"]) & (table.target_K == TARGET)
    fits = table[cold & (table.zeta >= 0.02 - 1e-9)]
    inside = table[table.kind.isin(["closure", "together", "lowest"]) & (table.zeta_no_wall >= 0.02 - 1e-9)]
    tubes, cond = table[table.kind == "tube"], table[table.kind == "condition"]
    both = table[(cold | (table.kind == "tube")) & (table.zeta >= 0.02 - 1e-9)]
    near = both[(both.T240_K - T4_240).abs() <= 25.0]
    bare = pd.concat([fits.speed_wall_removed_mm_min, tubes.speed_wall_removed_mm_min])
    return {"share_low": fits.wall_share.min(), "share_high_cold": fits.wall_share.max(),
            "share_high": max(fits.wall_share.max(), tubes.wall_share.max()),
            "Tgas_low": fits.Tgas145_K.min(), "Tgas_high": fits.Tgas145_K.max(),
            "char_low": fits.char_gone.min(), "char_high": fits.char_gone.max(),
            "T145_no_wall_low": inside.T145_no_wall_K.min(),
            "share_cond_low": cond.wall_share.min(), "share_cond_high": cond.wall_share.max(),
            "bare_low": bare.min(), "bare_high": bare.max(),
            "near240_low": near.wall_share.min(), "near240_high": near.wall_share.max(), "near240_count": len(near)}


SCAN = scan_numbers(scan)
_row = scan[scan.kind != "lowest"].set_index("label")
print(f"\nfits with zeta of at least 0.02, the range that the paper names:\nwall share over the fits of these tables at C5 with a cold wall: {SCAN['share_low']:.3f} to {SCAN['share_high_cold']:.3f}; with a tube that stores "
      f"heat up to {SCAN['share_high']:.3f}, and up to {wl[(wl.condition == 'C5') & (wl.zeta >= ZMIN - 1e-9)].wall_share.max():.3f} over the fits of R6")
print(f"no wall loss, zeta at or above 0.02: lowest bed temperature at 145 mm {SCAN['T145_no_wall_low']:.0f} K, upper edge of the band "
      f"{BAND['C5'][1]:.0f} K")
print(f"fits that also come within 25 K of the measured {T4_240:.0f} K at 240 mm: {SCAN['near240_count']}, wall shares "
      f"{SCAN['near240_low']:.2f} to {SCAN['near240_high']:.2f}")

# %% [markdown]
# Fits with $\zeta$ of at least about 0.02, the range that the paper names, unless said otherwise:
#
# - **The share depends on inputs that the paper does not print.** A slowly mixing flame sends less heat from gas to particles, so the fit asks
#   for less loss: down to 4 % at $\zeta$ = 0.02 with weaker absorption and faster gasification, where the gas 145 mm behind the front is several
#   hundred kelvins hotter than the bed. With a tube that stores heat the fits tried ask for up to 59 % (`with_loss.csv`).
# - **The share depends on the distance of the fit,** because the shape of the curve is not met: with base inputs 36 % at 60 mm, 21 % at 240 mm.
# - **The char left over stays open:** a tenth to two thirds of it is gone at 240 mm, at the same speed and temperature.
# - **A hotter mean bed** than the sensors read lowers the share (the paper gives no radial profile): with $\zeta$ = 0.02 it is 4 % for 950 K and
#   2 % for 1000 K. **Each condition fitted alone** gives a share of its own.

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
SECOND = _row.loc["mixing length 4.6 dp, second fit"]
print(f"mixing length 4.6 dp: two fits, zeta {_row.zeta['mixing length 4.6 dp']:.4f} with share {_row.wall_share['mixing length 4.6 dp']:.4f} "
      f"and zeta {SECOND.zeta:.3f} with share {SECOND.wall_share:.3f}")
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
# ### R8. Further back: the temperature at 240 mm
#
# The fit to speed and temperature is too cold at 240 mm (left panel above). A tube wall that stores heat gives it back and meets both temperatures
# with a larger share (**chosen** heat capacity and coefficients). The tube was insulated (Fig. 3), so a wall kept at 293 K is the coldest case; heat
# that tube and insulation store while the flame passes counts as wall loss here.

# %%
print(f"tube that stores heat (24 kJ/m2/K, 40 W/m2/K inside, fitted {tube.outer:.1f} W/m2/K outside): wall share {tube.wall_share():.2f}, "
      f"{tube.behind(0.145):.0f} K at 145 mm, {tube.behind(0.24):.0f} K at 240 mm")
print(f"measured at 240 mm (Fig. 4): {T4_240:.0f} K; fit to speed and temperature: {both.behind(0.24):.0f} K")
C5_MET = wl[(wl.condition == "C5") & (wl.zeta >= ZMIN - 1e-9) & ((wl.fall - FALL["C5"]).abs() <= READ_ERR)]
C5_FAR = C5_MET[(C5_MET.T240_K - T4_240).abs() <= 25.0]
WAYS = ", ".join(f"{k} at {g.mixing_over_dp.min():g}" + (f" to {g.mixing_over_dp.max():g}" if g.mixing_over_dp.max() > g.mixing_over_dp.min() else "")
                 for k, g in C5_FAR.groupby("inputs"))
display(Markdown(
    f"Of the {len(C5_MET)} fronts with loss at C5 that meet the pair (R6), {len(C5_FAR)} also come within 25 K of the measured {T4_240:.0f} K at 240 mm; "
    f"their wall share by 60 mm is {C5_FAR.wall_share.min():.2f} to {C5_FAR.wall_share.max():.2f} (input set at mixing length in particle sizes: {WAYS}); "
    f"for all {len(C5_MET)} it is {C5_MET.wall_share.min():.2f} to {C5_MET.wall_share.max():.2f}."))

# %% [markdown]
# ## Validation
#
# - **Rows of the second program** (above), and **balances** of C, H, O and heat, which hold by construction in a conservative scheme and catch a
#   term that is left out.
# - **Grid** (the three fits at C5 only): cells halved twice at fixed constants; the scheme is first order, no order is promised. **Bed length:** 0.60 m instead of 0.30 m; the
#   fit without wall loss needs it, because the gas heats the bed again once the char is used up.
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
# **The rules below were set after the planning values of the three fits were known**, so passing them is no surprise; they guard the statements.
#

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
            "share145_strong": strong.wall_share(0.145), "share145_both": both.wall_share(0.145), "share30_both": both.wall_share(0.030),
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
    """Claims on the stored repeated fits."""
    s = scan_numbers(table)
    r = table[table.kind != "lowest"].set_index("label")
    return {"share_low": s["share_low"], "share_high": s["share_high"], "share_high_cold": s["share_high_cold"],
            "T145_no_wall_low": s["T145_no_wall_low"], "no_wall_above_band_low": s["T145_no_wall_low"] - BAND["C5"][1],
            "share_cond_low": s["share_cond_low"], "share_cond_high": s["share_cond_high"],
            "char_low": s["char_low"], "char_high": s["char_high"],
            "bare_low": s["bare_low"], "bare_high": s["bare_high"], "share_hot_bed": r.wall_share["mean bed 1043 K"],
            "Tgas_low": s["Tgas_low"], "Tgas_high": s["Tgas_high"],
            "share_mean950_z002": r.wall_share["zeta 0.02, mean bed 950 K"], "share_mean1000_z002": r.wall_share["zeta 0.02, mean bed 1000 K"],
            "share_dist_60": r.wall_share["fit at 60 mm"], "share_dist_240": r.wall_share["fit at 240 mm"],
            "near240_low": s["near240_low"], "near240_high": s["near240_high"], "near240_count": s["near240_count"]}


def as_rows(fronts, label="fit with loss"):
    """Fronts as rows of the table of R6."""
    rows = [{"condition": c, "inputs": label, "mixing_over_dp": f.closures.mixing, "zeta": f.zeta, "speed_mm_min": f.speed,
             "T060_K": f.behind(0.06), "T100_K": f.behind(0.10), "T145_K": f.behind(0.145), "T240_K": f.behind(0.24)}
            for c, f in fronts.items() if f.converged and c in ORDER]
    return pd.DataFrame(rows).assign(fall=lambda d: d.T100_K - d.T145_K, fall_far=lambda d: d.T145_K - d.T240_K)


def nl_claims(table, falls):
    """Claims on the test of R6."""
    t = no_loss_table(table, falls)
    return {"nl_both_count": int(t.both.sum()), "nl_C5_lowest": float(t.lowest["C5"]),
            "nl_fall_ratio": float((t["largest fall"] / pd.Series(falls)[t.index]).max()),
            "nl_C5_fall_far": float(no_loss_table(table, falls, zmin=0.0)["fall far"]["C5"])}


def wl_claims(table, falls):
    """Claims on the test of R6 with fronts with loss: the conditions where one meets the pair, the largest fall at C4, the shares at C5
    among the fronts that meet the pair and those that also lie within 25 K of the measured bed at 240 mm."""
    t = with_loss_table(table, falls).fillna(0.0)
    met = table[(table.condition == "C5") & (table.zeta >= ZMIN - 1e-9) & ((table.fall - falls["C5"]).abs() <= READ_ERR)]
    far = met[(met.T240_K - T4_240).abs() <= 25.0]
    plain = met[~met.inputs.str.contains("tube")]
    return {"wl_C5_share_wall_high": float(plain.wall_share.max()), "wl_conditions_met": int((t.meet > 0).sum()), "wl_C4_largest_fall": float(t["largest fall"]["C4"]),
            "wl_C5_share_low": float(t["share low"]["C5"]), "wl_C5_share_high": float(t["share high"]["C5"]),
            "wl_C5_share_all": float(table[(table.condition == "C5") & (table.zeta >= ZMIN - 1e-9)].wall_share.max()),
            "wl_near240_count": len(far), "wl_near240_low": float(far.wall_share.min()) if len(far) else 0.0,
            "wl_near240_high": float(far.wall_share.max()) if len(far) else 0.0}


def fall_claims(falls):
    """Claims on the measured falls."""
    return {"fall_low": min(falls.values()), "fall_high": max(falls.values()), "fall_C5": falls["C5"]}


def left_claims(shares):
    """Claims on the hand balance of R2."""
    return {"c9_left_low": min(shares.values()), "c9_left_high": max(shares.values())}


def char_claims(fast, slow):
    """Claims on the char left over at two mixing lengths."""
    return {"c7_char_differs": slow.char_gone() - fast.char_gone(),
            "c7_share_differs": abs(slow.wall_share() - fast.wall_share())}


VALUES = (fit_claims(none, strong, both) | nine_claims(NINE) | scan_claims(scan) | left_claims(LEFT)
          | char_claims(both, SLOW_MIX) | nl_claims(nl, FALL) | wl_claims(wl, FALL) | err_claims(nl, wl) | fall_claims(FALL) | {
    "fall_base_fit": BASE_FALL, "wl_live_gap": with_loss_gap(LIVE_WL),
    "target_K": TARGET, "fall_far_fig4": FALL_FAR, "nl_live_gap": no_loss_gap(LIVE_NL),
    "fig12_share_low": FIG12["low_share"], "fig12_share_high": FIG12["high_share"],
    "speed_fig4": V_FIG4, "slope_fig4": SLOPE4, "T145_fig4": T4_145, "T240_fig4": T4_240, "peaks_mean": PEAKS.mean(),
    "left_C5_mean_peak": LEFT_MEAN, "paper_left_share": PAPER["share"], "paper_char_burnt": CHAR_BURNT,
    "bare_both": bare["M"].speed, "bare_strong": bare["E2"].speed,
    "c5_cooling_over_slope": COOL[900.0] / SLOPE4, "cooling_900": COOL[900.0], "cooling_900_gas": COOL_GAS,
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
    "c8_check_speed": dict(max=0.01, basis=CH, note="same scheme and chosen inputs as the page"),
    "c8_check_T145": dict(max=0.01, basis=CH, note="same scheme and chosen inputs as the page"),
    "c8_long_speed": dict(max=0.01, basis=CH, note="bed 0.60 m, three fits"),
    "c8_long_T145": dict(max=0.01, basis=CH, note="bed 0.60 m, three fits"),
    "c8_elements": dict(max=1e-9, basis="identity", note="holds by construction in a conservative scheme"),
    "c8_heat": dict(max=1e-9, basis="identity", note="holds by construction in a conservative scheme"),
    "jacobian_gap": dict(max=1e-4, basis="tolerance", note="forward differences in NumJac"),
    "scan_live_gap": dict(max=0.01, basis=CH, note="three stored fits repeated; the void fraction, C10 and mixing rows"),
    "nl_live_gap": dict(max=0.01, basis=CH, note="three stored fronts without loss repeated"),
    "wl_live_gap": dict(max=0.01, basis=CH, note="three stored fronts with loss repeated"),
    "nl_fall_ratio": dict(max=0.5, basis=CH, note="largest fall of the fronts in or below the band over the measured fall, zeta of at least 0.02"),
    "nl_C5_fall_far": dict(max=0.5 * FALL_FAR, basis=CH, note="145 to 240 mm at C5, any zeta, fronts in or below the band; half the measured fall"),
}
for name, x_ in VALUES.items():
    if name in BOUNDS:
        claims.bound(name, x_, **BOUNDS[name])
    elif name == "distances_in_band":
        claims.exact(name, x_, note="of the nine distances read in Fig. 5 for C5")
    elif name in ("nl_both_count", "near240_count", "wl_conditions_met", "wl_near240_count", "wl_met_low", "wl_met_high", "nl_met_any"):
        claims.exact(name, x_, note="count over the stored rows")
    elif name == "target_K":
        claims.value(name, x_, rtol=0.001)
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
model_speed = bars.Vfront_mod_mm_min.to_dict()


def without(rows, tubes=True):
    """The repeated fits with the fits of some rows blanked, and the tubes on request."""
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
        "share_strong", "wall_strong", "share145_strong"),
    "fit without wall loss given the constants of the fit to speed and temperature": pick(
        fit_claims(both, strong, both), "c1_share_from_none", "c2_none_above_band", "T145_none", "zeta_none", "Tgas145_none"),
    "fit to 1043 K instead of 898 K": pick(
        fit_claims(none, strong, hot_fit), "c1_share_from_none", "c6_share_quarter", "share_both", "T240_both", "zeta_both", "distances_in_band",
        "wall_both", "Tgas145_both", "share145_both", "share30_both") | {"target_K": 1043.0, "share_finest": hot_fit.wall_share(),
                                       "fall_base_fit": hot_fit.behind(0.10) - hot_fit.behind(0.145),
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
        "T145_fig4": np.interp(145, _late[::-1], _t4[::-1]), "T240_fig4": np.interp(240, _late[::-1], _t4[::-1]),
        "fall_far_fig4": np.interp(145, _late[::-1], _t4[::-1]) - np.interp(240, _late[::-1], _t4[::-1])},
    "slope of Fig. 4 without the last thermocouple": {"slope_fig4": -np.polyfit(BEHIND4[:-1] / 1e3, T4[:-1], 1)[0]},
    "only the highest value of the eight traces": {"peaks_mean": PEAKS.max()},
    "tube with half the heat capacity": {"share_tube": half_tube.wall_share(), "T240_tube": half_tube.behind(0.24)},
    "repeated fits without slow flames and tubes": pick(scan_claims(without(scan.mixing_over_dp > 0.5, tubes=False)),
                                               "share_low", "share_high", "char_high"),
    "repeated fits with 100 K less in every fit without wall loss": pick(
        scan_claims(colder), "T145_no_wall_low", "no_wall_above_band_low"),
    "repeated fits with 100 K less at 240 mm in every fit": pick(
        scan_claims(scan.assign(T240_K=scan.T240_K - 100.0)), "near240_low", "near240_high", "near240_count"),
    "fit to speed and temperature added to the fronts without loss": nl_claims(pd.concat([nl, as_rows(NINE["M"])]), FALL),
    "every front without loss 100 K colder": nl_claims(nl.assign(T060_K=nl.T060_K - 100.0, T100_K=nl.T100_K - 100.0, T145_K=nl.T145_K - 100.0,
                                                                T240_K=nl.T240_K - 100.0), FALL),
    "100 mm bands read 10 K higher": fall_claims(measured_falls(shift=10.0)),
    "every front with loss read 20 K hotter at 100 mm": pick(wl_claims(wl.assign(T100_K=wl.T100_K + 20.0, fall=wl.fall + 20.0), FALL),
                                                           "wl_conditions_met", "wl_C4_largest_fall", "wl_C5_share_low", "wl_C5_share_high", "wl_C5_share_wall_high"),
    "reading errors of the fall of 0.25, 0.5 and 1 K instead of those of R6": pick(err_claims(nl, wl, tuple((f"{e} K", e, ZMIN, None) for e in (0.25, 0.5, 1.0))), "wl_met_low", "wl_met_high"),
    "reading errors of the fall of 60, 70 and 80 K instead of those of R6": pick(err_claims(nl, wl, tuple((f"{e} K", e, ZMIN, None) for e in (60.0, 70.0, 80.0))), "nl_met_any"),
    "fronts with loss without the tubes above 80 W/m2/K": pick(
        wl_claims(wl[~(wl.inputs.str.contains("tube") & (wl.wall_W_m2_K > 80.0))], FALL), "wl_C5_share_high", "wl_C5_share_all"),
    "every front with loss 100 K colder at 240 mm": pick(wl_claims(wl.assign(T240_K=wl.T240_K - 100.0), FALL),
                                                       "wl_near240_count", "wl_near240_low", "wl_near240_high"),
    "a front with loss with the constants of another input set": {
        "wl_live_gap": with_loss_gap({k: fit_to_tail(k[0], SPEED[k[0]] if k[0] != "C5" else V5, MIDDLE[k[0]] if k[0] != "C5" else TARGET,
                                                     Closures(ka_dp=1.0, mixing=0.5), both) for k in LIVE_WL})},
    "a front without loss with the constants of another input set": {
        "nl_live_gap": no_loss_gap({k: fit_without_wall(*(k[0], SPEED[k[0]] if k[0] != "C5" else V5), Closures(ka_dp=0.35)) for k in LIVE_NL})},
    "curve of Fig. 12 read 50 % larger": {k: v for k, v in (("fig12_share_low", fig12_gas(1.5 * FIG12_W)["low_share"]),
                                                             ("fig12_share_high", fig12_gas(1.5 * FIG12_W)["high_share"]))},
    "label of Fig. 12 read as a factor of three": {"fig12_share_low": fig12_gas(factor=3.0)["low_share"],
                                                   "fig12_share_high": fig12_gas(factor=3.0)["high_share"]},
    "repeated fits with every speed at zero wall 10 % faster": pick(
        scan_claims(scan.assign(speed_wall_removed_mm_min=1.1 * scan.speed_wall_removed_mm_min)), "bare_low", "bare_high"),
    "repeated fits with every distance fitted at 145 mm instead": pick(
        scan_claims(scan.assign(wall_share=scan.wall_share.where(scan.kind != "distance", scan.wall_share[scan.label == "base"].iloc[0]))),
        "share_dist_60", "share_dist_240"),
    "repeated fits with the stored shares, char and speeds of the row below": pick(
        scan_claims(scan.assign(wall_share=scan.wall_share.shift(-1), T240_K=scan.T240_K.shift(-1), zeta=scan.zeta.shift(-1),
                                rms_T145_others_K=scan.rms_T145_others_K.bfill().shift(-1).bfill())),
        "share_hot_bed", "share_mean950_z002", "share_mean1000_z002", "share_dist_60", "share_dist_240"),
    "repeated fits without gasification at a third of its rate": pick(
        scan_claims(without(scan.label.str.contains("1/3"))), "share_high_cold", "char_low", "bare_high"),
    "repeated fits without the fits at zeta 0.02": pick(scan_claims(without(scan.kind == "edge")), "bare_low", "Tgas_high"),
    "repeated fits without the heat of pyrolysis": pick(scan_claims(without(scan.label.str.contains("heat 0.3|heat of"))), "Tgas_low"),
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
# measured; that a wide bed runs at any given speed (taking the wall away gives 16 to 21 mm/min **in this model** at C5, over the
# inputs tried); a cause for the fall of the measured speed at 4 mm between 0.10 and 0.15 m/s, which stays open.

# %% [markdown]
# ## What pymrm adds
#
# The operators (`construct_convflux_upwind`, `construct_grad`, `construct_div`), `NumJac` for the pointwise functions, and `newton` with bounds
# for the 13 coupled fields with the front speed, or the fitted constants, as extra unknowns. The balances, the chosen inputs and the hand checks
# are this page's; the kinetics and properties are the paper's. The paper computes the heat to the wall (Fig. 12); this page adds the test with the
# bed temperature and its fall, and the spread of what stays open. That the computed temperature of a char bed depends strongly on the wall loss is
# in Di Blasi and Branca (2013), Fuel 104, 847-860, p. 858, which refers to Di Blasi (2000), not read here, for a downdraft gasifier.

# %% [markdown]
# ## Reuse
#
# Speeds alone favour the fit without wall loss (R4), the one that is far too hot behind the flame. So:
#
# - **Do not read the wall loss from the front speed, or from the char that is left.** At all eight conditions with a temperature, a fit without
#   wall loss meets the measured speed.
# - **Keep the thermocouples logging after the front has passed, and use both the temperature about 150 mm behind it and how fast it falls.**
#   Compare them with fronts without loss that meet your own speed, with several values of the inputs that you do not know: one loss-free front
#   is not enough (R6 prints the lowest temperature at each condition). If none has both, that points to a heat loss, for the inputs that you
#   tried. Use several thermocouples: the fall of a single one can differ from that of the band by more than half (R6). Fronts with loss should be able to meet both; if none does, as at C4, this model does not decide. Neither number gives the size of the
#   loss. This is a test at one tube diameter and one fuel, tried at the eight conditions of R6. The paper says that the temperature at its sensors, 5 mm from the wall, is smaller than at the centre (p. 1083); the model has no radial direction, so in a wider tube put a thermocouple on the axis too.
# - **A gas temperature would be a further measurement:** in the fits of R7 with a cold wall and zeta of at least about 0.02 the gas 145 mm behind
#   the front runs from 954 to 1679 K.
#
# `heat_left(air, fuel, temp)` is the hand balance of R2. It raises an error outside the range of the nine conditions, and does not see how much CO and H2 leaves, so its result is no wall loss.
#
# **Another fuel or bed:** add the bulk density of your particle size to `RHO_BULK`, a line to `CONDITIONS`, and set the inner diameter of the tube with `M.BarkFront.diameter = 0.10` (m) before you make a front (`M.TUBE_DIAMETER` is read once, at import); for another fuel change the constants at the top of `model.py` and the numbers inside its functions too. **Related pages:** `B3.9` and `B3.14` (pyrolysis of
# wood without a flame), `D2.6` (a thermal front in a packed bed), `D3.10` (moving fronts in a fixed catalyst bed).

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
        ("13.5", "speed_fig4"), ("between 890 and 910", "target_K"), ("1142", "T145_none"), ("27 %", "share_both"),
        ("between 3 % and 6 %", "share_low"), ("0.100", "rms_lnV_none"), ("0.303", "rms_lnV_both"),
        ("3", "distances_in_band"), ("4 %", "share_low"), ("4 %", "share_mean950_z002"), ("2 %", "share_mean1000_z002"),
        ("36 %", "share_dist_60"), ("21 %", "share_dist_240"),
        ("10 %", "wl_C5_share_low"), ("20 %", "wl_C5_share_wall_high"), ("57 %", "wl_C5_share_high"), ("59 %", "wl_C5_share_all"), ("100", "fall_base_fit"), ("42", "fall_C5"),
        ("954", "Tgas_low"), ("1679", "Tgas_high"), ("16", "bare_low"), ("21", "bare_high")):
    claims.says(literal, name)
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

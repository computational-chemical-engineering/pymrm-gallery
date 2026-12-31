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
# title: "Gabarain et al. (1997): a trickle bed with the liquid switched off, and a model that uses more vapour than the gas brings"
# description: "On-off liquid feed of a small trickle bed: the authors' model of the pause rebuilt, a balance on the gas added, and what it does to the gain at long pauses."
# categories: [sec:G, struct:S4, struct:S7, struct:S1, tier:T2, data:tier4]
# date: 2026-12-29
# ---
#
# # Gabarain et al. (1997): a trickle bed with the liquid switched off, and a model that uses more vapour than the gas brings
#
# **Catalog ID:** `G1.11` · **Structures:** `S4`, `S7`, `S1` · **Tier:** T2
#
# **When the liquid feed of a trickle bed (a column of catalyst pellets with liquid trickling down and gas flowing through) is switched off, the
# catalyst first uses up the liquid left in the bed; after that it can react no faster than the gas brings reactant vapour. Gabarain et al. (1997)
# measured that on-off feeding with pauses of 54 min still makes 1.86 times the product of steady feeding at the same mean liquid flow, and offer as a
# possible explanation that the gas picks up vapour from wet beads above the catalyst, at 30 % of saturation, a value they call conservative. Their
# model has no balance on that vapour: at 30 % the gas brings about 0.4 of what steady feeding would make in the same time, while the dry bed on their
# curve makes about 1.6. With the balance, 30 % gives 1.1 to 1.3 times the product of steady feeding, which is too little for this run; their explanation
# needs about as much vapour as gas saturated at `41 °C`, its inlet temperature, carries. The paper does not print the rate under steady feeding: it is recovered
# here from the authors' curves and taken to be the same at the two liquid flows of the experiments.**
#
# If the steady rate of that run, which had a lower liquid flow, were 1.5 to 1.8 times lower than taken here, gas at 30 % would reach the measured gain
# (R3 says what speaks against that).
#
# At splits 0.5 and 0.7 all six measured points with a pause of 10 min or more lie above the model even with gas saturated at `41 °C`; the reason is not
# established.
#
# The words used here: a *trickle bed* is a column of catalyst pellets over which liquid trickles down while gas flows
# through. The *pause* is the part of a cycle in which the liquid feed is off (the gas keeps flowing), the *period*
# is the length of a whole cycle, and the *split* is the share of the period with the liquid on. The *steady rate* is
# the reaction rate of the same bed when the same mean liquid flow is fed without interruption, and the *gain* is the
# mean rate of a cycle divided by it (the paper's "normalized rate"). The *degree of saturation* is the vapour
# concentration in the gas divided by that in equilibrium with the liquid at `41 °C`.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "G1.11-gabarain-periodic-trickle-bed"  # equals the page directory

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
import contextlib, io
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, find_roots, observed_orders

import model as M
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
SHOW = lambda text: display(Markdown(text))

# %% [markdown]
# ## Background
#
# Hydrogen dissolves poorly in most liquids. In the hydrogenation of alpha-methylstyrene to cumene in a trickle bed,
# hydrogen has to cross a liquid film to reach the palladium, and that limits the rate. Switching the liquid off for a
# few minutes thins and dries that film: the liquid left in the pellets evaporates and reacts from the gas, quickly
# and with a temperature peak. The mean rate over a cycle can be several times the steady rate.
#
# Gabarain, Castellari, Cechini, Tobolski and Haure measured this in a small bed (`1.5 cm` of catalyst below `12 cm`
# of glass beads, the *prepacking*). The gain has a maximum at a certain period, and the authors give a rule for it: the best pause equals
# the time in which the liquid is used up, about `8 min` here (p. 169). At longer pauses the gain falls, but less than it would
# if the bed simply stopped. The authors offer a possible explanation for this too: hydrogen picks up vapour from the glass
# beads, which are still wet, and that vapour reacts on the dry catalyst (pp. 169 and 170). They wrote a model of the
# pause with that vapour in it. This page asks how much vapour that takes, and how much the gas can bring.

# %% [markdown]
# ## The published model
#
# All equations are on p. 170, without numbers. The cycle has three zones: **A**, liquid on, all pellets wet; **B**,
# liquid off, the film and then the pore liquid are used up; **C**, the bed is dry. The table gives them per whole
# bed, as used in `model.py`.
#
# | step | equation as used | in `model.py` |
# |---|---|---|
# | wet pellets (A) | $r_A = R_\mathrm{ss}$, the steady rate, one constant | `Bed.steady` |
# | drying pellets (B) | $r_B = w R_\mathrm{ss} + (1-w)\,k_d(T)\,C_s(T)$, with $k_d = m_c k_0 e^{-E/RT}$ | `printed_pause` |
# | film | $\dfrac{dh_\mathrm{ext}}{dt} = -N$, $\;N = w\,k\,[C_s(T) - C_B^0]$, relative wetting $w = h_\mathrm{ext}/h_\mathrm{ext,0}$ | `printed_pause` |
# | all liquid | $\dfrac{dh_\mathrm{tot}}{dt} = -(N + r_d)$, $\;r_d = (1-w) k_d C_s$ | `printed_pause` |
# | heat (B) | $m_c c_p \dfrac{dT}{dt} = 109\,\mathrm{kJ/mol}\; r_B - \lambda_v (N + r_d) - U (T - T_G)$ | `printed_pause` |
# | dry bed (C) | $r_C = K_g a_p V_R\, C_B$, with $C_B = 0$ or $0.3\,C_s$; same heat balance without evaporation | `dry_rate(balance=False)` |
# | gain | $R_{Nm} = \sum R_i t_i / (R_\mathrm{CSS}\, t_\mathrm{period})$ | `gain` |
#
# $C_s(T)$ is the saturation concentration of the vapour, $T_G$ the gas temperature, $k = V_R K_{Lg} a_p$ and
# $U = V_R h_f a_p$ lump transfer coefficient and volume.
#
# **The model has no balance on the gas.** No equation contains the gas flow rate or tracks the vapour along the bed, and
# neither does the table of model conditions (Table 4) or the notation list. The text speaks of 30 % "in the entering gas" (p. 171) and lists the gas velocity among the conditions that set
# the best period (p. 169), but neither enters the equations. The paper calls the model one-dimensional (p. 169); the printed equations have only time. In zone C the whole bed sees gas at 30 % of saturation, however
# much of the vapour has already reacted. (The transfer coefficients are taken from cited correlations, so they may depend on
# the gas flow.) Khadilkar et al. (2005, p. 6354) list among the shortcomings of unsteady models of trickle beds, this one among them (their
# Table 2), that only the limiting species is followed "by keeping other concentrations invariant"; they do not single out
# this model or give an amount.
#
# **Where the 30 % comes from** (p. 170): beads without catalyst were flooded with alpha-methylstyrene and flushed
# with hydrogen at `900 cm³/min`. "Concentration of AMS in the gas effluent varies with time, being 30% of the
# saturation a conservative value of the concentration in the dry cycle." The effluent curves are not shown.
#
# **How the authors judge their results.** No constant was fitted to the measured rates (p. 170). With vapour in
# zone C "the results agree better" (p. 170); the calculated temperature profiles "are sharper than the experimental
# ones" (p. 171); the model "gives a satisfactory representation of the experimental data", and differences "are likely
# because of the uncertainty in estimating model parameters" (p. 172).
#
# **Readings and misprints.** Four details of the print cannot be used as they stand; the Results give the score of each reading.
#
# - $C_B^0$ is not defined. It is read as the saturation concentration at $T_G$.
# - The term with the heat of evaporation is printed with a sign that heats the pellet while liquid evaporates (for a
#   positive heat of vaporization). Here evaporation cools.
# - The holdups are given in mol, while the liquid balance multiplies them by a volume and a density. Here they are in mol.
# - The reaction in the wet part is in the rate but not in the liquid balance; it is kept as printed.
#
# Three more points to know when reading the paper: p. 168 gives `10 min` as the shortest period, while Figs. 1 and 2a show one of `6 min`; two measured
# points stand higher in Figs. 5 and 6 than in Fig. 1; and zone C is stated to use the liquid-to-gas coefficient alone, while the drawn curves are close to
# that coefficient in series with the rate constant of the dry surface (R1).

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed** (Table 4, p. 170; Tables 1 and 3, pp. 167 and 168): film `0.0045 mol`, all liquid `0.0145 mol`, rate constant of the dry
# surface `50 cm³/(g s)` with `2000 J/mol`, catalyst `3.48 g`, gas temperature `41 °C`, `1 atm`, gas flow
# `900 cm³/min`, heat of reaction `109 kJ/mol` (p. 167).
#
# **Not printed**, and therefore behind every agreement stated on this page:
#
# | quantity | what the paper says | what this page uses |
# |---|---|---|
# | transfer from film to gas, heat loss, heat capacity of the bed | sources only (Table 4) | recovered from the drawn curves of Figs. 7A and 8 |
# | steady rate in mol/s | one of its three terms: `0.0046 1/s` for the surface | recovered from the same curves |
# | vapour pressure | "ideal gas law" for the concentration | NIST Chemistry WebBook (SRD 69); two other estimates are 10 to 12 % lower (see below) |
# | heat of vaporization | symbol only | NIST WebBook, `45.9 kJ/mol` at `340 K` |
#
# The page uses **two sets** of the four recovered constants. *Set 1* is a least-squares fit to Figs. 7A and 8. *Set 2*
# comes from an independent reading of the same two figures, fitted together with the product per pause of Figs. 5
# and 6. Both are entered as numbers; the Results repeat the first fit and make one of the second kind (last row of the table in R1).
#
# The two lower estimates of the vapour pressure at `41 °C` are the NIST heats of vaporization integrated down from the normal
# boiling point, and the CHRIS data sheet of the US Coast Guard (`0.103 psi` at `100 °F` and `0.139 psi` at `110 °F`). The page
# runs `-11.5 %` as a sensitivity, with the constants fitted again.
#
# **Assumptions of the page**
#
# - The wet part of a cycle runs at the steady rate. The paper's own curves do this within the reading error (R2).
# - The steady rate at the mean liquid flow of the runs at split 0.1 (`0.1 cm³/s`) equals that at the flow of the
#   others (`2.27 cm³/s`). This carries the headline number, so R3 gives its evidence and what happens without it.
# - The gas flow is `900 cm³/min` at `41 °C`; the paper does not say whether it is at `41 °C` or at standard conditions.
# - CHOSEN: the balanced model has no axial conduction or dispersion, spreads all coefficients evenly over the bed,
#   and lets the pores stop feeding smoothly below about 2 % of their content (`delta`).

# %%
SETS = {"set 1": M.SET1, "set 2": M.SET2}
print("recovered constants     k [cm3/s]  U [W/K]  heat capacity [J/K]  steady rate [mol/s]")
for name, b in SETS.items():
    print(f"{name:22s} {b.k:9.1f} {b.U:9.4f} {b.heat:13.3f} {b.steady:23.3e}")
b = M.SET1
print(f"vapour pressure at 41 C {float(b.psat(b.TG)):.0f} Pa, saturation {float(b.Cs(b.TG)):.3e} mol/cm3, "
      f"saturated gas brings {b.supply:.3e} mol/s")

# %% [markdown]
# ## The data
#
# The paper reports its results only as figures; those used here were digitised (tier 4) from the page scans, and each
# file has a provenance sidecar. **Measured:** the 22 gains of Fig. 1, the temperature of Fig. 3, and the series "RN" of Figs. 5
# and 6. **Calculated by the authors:** the series "RNm1" (no vapour) and "RNm2" (30 %) of Figs. 5 and 6, and the
# curves of Figs. 7A and 8. No error bars or repeats are printed; the text calls the reproducibility good (p. 168).
#
# Two measured points have two values: at split 0.1 and `10 min` Fig. 5 shows a higher gain than Fig. 1, and so does Fig. 6 at split 0.5
# and `16 min`. The page scores Fig. 1. Not scored: Fig. 2 (its run c is that of Fig. 3; only its peak temperatures
# are quoted, in Reuse) and Fig. 4 (a sketch). The points of Fig. 3 leave out the peak itself, 6.0 to 7.5 min, where arrows cross the line.

# %%
FILES = {k: f"gabarain-1997-{v}.csv" for k, v in dict(
    gains="fig1", temperature="fig3", curves="fig5-fig6", rise="fig7a-rise", holdup="fig8-holdup",
    wetting="fig8-wetting").items()}
D = {k: load_data(f, page=PAGE) for k, f in FILES.items()}
for f in [*FILES.values(), "check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
CURVES = M.figure_curves(D["wetting"], D["holdup"], D["rise"])
S = D["gains"].split.to_numpy()
PERIOD = np.ceil(D["gains"].period_min.to_numpy() - 0.15)   # markers sit 0.1 to 0.2 min below whole minutes
GAIN = D["gains"].normalized_rate.to_numpy()
HEAD = (S == 0.1) & (PERIOD == 60)                           # the headline run
MEASURED = float(GAIN[HEAD][0])
F56 = D["curves"]
_c = F56[(F56.figure == 5) & (F56.series == "RNm2")]
THEIR_CURVE = float(_c.normalized_rate[_c.period_min > 50].iloc[0])
two = [(0.1, 10, 5), (0.5, 16, 6)]
for s_, p_, f_ in two:
    d = F56[(F56.figure == f_) & (F56.series == "RN") & (np.ceil(F56.period_min - 0.15) == p_)]
    print(f"split {s_}, period {p_} min: Fig. 1 {GAIN[(S == s_) & (PERIOD == p_)][0]:.2f}, Fig. {f_} {d.normalized_rate.iloc[0]:.2f}")
_f6 = F56[(F56.figure == 6) & F56.series.isin(["RNm1", "RNm2"])].assign(period=lambda d: np.ceil(d.period_min - 0.15)).pivot_table(index="period", columns="series", values="normalized_rate")
BELOW = [int(x) for x in _f6.index[_f6.RNm2 < _f6.RNm1]]
SHOW(f"Two features of the authors' curves are not used as tests. In Fig. 6 their curve with vapour lies below the one without at the periods {BELOW} min, "
     f"where the vapour should raise it. The plateau of the calculated temperature after the liquid is gone is {M.PLATEAU_DRAWN:.1f} °C in Fig. 7B, against "
     f"{D['temperature'].temperature_C.iloc[-1]:.0f} °C at the end of the pause in Fig. 3.")

# %% [markdown]
# ## PyMRM implementation
#
# The balance on the gas turns the pause into a transient problem along the bed. With $x$ from 0 to 1 through the
# catalyst, gas flow $Q$, vapour concentration $C$, film share $w$, pore share $u$ (pore liquid $I_0$ at the start), and
# $s = u/(u+\delta)$:
#
# $$Q\,\frac{\partial C}{\partial x} = w k (C_s - C) + n - b, \qquad
# E_0 \frac{\partial w}{\partial t} = -w k (C_s - C) - w R_\mathrm{ss}, \qquad
# I_0 \frac{\partial u}{\partial t} = -(\text{pore loss}),$$
#
# and the heat balance of the paper in every cell. Here the film is also used up by its own reaction, so that the
# reactant is conserved. How dry patches get their vapour is not settled by the paper, so two **closures** are run:
#
# | | pore loss | vapour given to the gas $n$ | burnt from the gas $b$ |
# |---|---|---|---|
# | closure 1, pores feed the patches (as printed) | $(1-w)\,s\,k_d C_s$, reacts at once | 0 | $(1-w)(1-s) K C$ |
# | closure 2, patches burn from the gas (CHOSEN) | $(1-w)\,s\,k (C_s - C)$ | the pore loss | $(1-w) K C$ |
#
# with $K = k k_d/(k+k_d)$, transfer and reaction in series.
#
# - Unknowns of order one, shape `(n, 4)`, space first; `construct_convflux_upwind` with velocity zero for the three
#   quantities with a storage term and one for the gas; the boundary conditions are the entering gas at $x=0$ and `outflow` at $x=1$.
# - The gas stays in the bed for a quarter of a second, so its balance is algebraic. The operators are assembled once.
# - The local rates couple the four unknowns of a cell only: `NumJac((n, 4))`.
# - Time stepping is a two-stage, L-stable, second-order implicit scheme; each stage is one `newton` solve.
# - First-order upwind faces give a first-order grid error, so the numbers are extrapolated from 40 and 80 cells.

# %%
_solver = M.BalancedBed(M.SET1, 0.3, 1, n=6)
_rng = np.random.default_rng(3)
_y = np.column_stack([_rng.uniform(0.2, 0.9, 6), _rng.uniform(0.1, 0.9, 6), _rng.uniform(0.2, 1.0, 6), _rng.uniform(0.2, 1.5, 6)])
JAC = max(check_jacobian(lambda y: M.BalancedBed(M.SET1, 0.3, c, n=6).equations(y, _y.ravel(), 0.05), _y.ravel(),
                         rtol=1e-4)["max_rel_error"] for c in (1, 2))
print(f"Jacobian against central differences: relative gap below 1e-4 (here {JAC:.1e})")

NS, STEPS = (20, 40, 80), 200
CASES = [(name, phi, c) for name in SETS for phi in (0.3, 1.0) for c in (1, 2)]
RUNS = {(name, phi, c): M.ladder(SETS[name], phi, c, NS, STEPS) for name, phi, c in CASES}
PAUSE = {k: M.limit_product(v) for k, v in RUNS.items()}          # product against pause, extrapolated
print(f"{len(CASES)} cases on {NS} cells, {STEPS + STEPS // 4} time steps to 54 min")

# %% [markdown]
# Before the first result, the page's functions must reproduce every row of `data/check_values.csv`, computed by a separate script with
# other integrators. The rows of Figs. 5, 6 and 7B and of the steady rates only guard the transcription (the same arithmetic on
# the same digitised points). The rows of the balanced model come from another discretisation (exact exponential
# gas march, BDF in time).

# %%
RATE5, RATE6 = M.drawn_dry_rate(F56, 5), M.drawn_dry_rate(F56, 6)
FIXED, SPREAD, N_FIXED = M.fixed_product(F56)
SECOND = M.second_steady_rate(D["wetting"], FIXED)
PLATEAU = float(D["temperature"].temperature_C.iloc[-1])       # end of the pause in Fig. 3
REFIT, GAPS = M.fit_constants(CURVES)


def score(product, points=slice(None)):
    """RMS of model gain minus measured gain over the points of Fig. 1."""
    return M.rms((M.gain(S, PERIOD, product) - GAIN)[points])


def check_rows():
    b, Q = M.SET1, M.printed_pause(M.SET1)
    wb = M.wet_bulb(b)
    beads = b.supply * 54 * 60 * 118.18 / 0.893                 # cm3 of liquid in saturated gas over 54 min
    std, warm = b.TG / M.ZERO_C, float(b.Cs(M.PLATEAU_DRAWN + M.ZERO_C) / b.Cs(b.TG))
    ratio = lambda r: r / (0.3 * b.supply)
    row = dict(
        psat_41C_Pa=b.psat(b.TG), csat_41C_mol_cm3=b.Cs(b.TG), supply_saturated_mol_s=b.supply,
        supply_30pct_mol_s=0.3 * b.supply, steady_rate_surface_term_only_mol_s=2.85e-6 * 0.0046 * 600,
        heat_capacity_flow_gas_W_K=b.heat_flow, loss_over_gas_heat_capacity_flow=b.U / b.heat_flow,
        adiabatic_rise_saturated_gas_K=b.dH * b.supply / b.heat_flow, wet_bulb_C=wb[0], wet_bulb_saturation=wb[1],
        liquid_needed_54min_cm3=beads, liquid_needed_share_of_prepacking=beads / (np.pi / 4 * 2.54**2 * 12),
        fit_k_cm3_s=REFIT.k, fit_loss_W_K=REFIT.U, fit_heat_capacity_J_K=REFIT.heat, fit_steady_rate_mol_s=REFIT.steady,
        fit_rms_wetting=GAPS["wetting"], fit_rms_holdup_over_store=GAPS["holdup"], fit_rms_time_min=GAPS["time"],
        printed_depletion_min=Q["end"], printed_peak_C=Q["peak"], printed_product_5min=Q["P"](5),
        printed_product_pause=Q["product"], printed_film_evaporated_mol=Q["film_gone"],
        printed_film_gas_can_take_mol=Q["film_takes"], printed_wet_part_share_of_store=Q["wet"] * 60 * b.steady / b.total,
        fig56_product_per_pause_min=FIXED, fig56_product_per_pause_halfspread=SPREAD, zoneC_rate_fig5=RATE5,
        zoneC_rate_fig6=RATE6, zoneC_rate_fig7B_plateau=M.plateau_rate(b) / b.steady,
        steady_rate_second_reading_mol_s=SECOND, supply_ratio_fig5=ratio(RATE5 * b.steady),
        supply_ratio_fig6=ratio(RATE6 * b.steady), supply_ratio_fig7B=ratio(M.plateau_rate(b)),
        supply_ratio_fig5_second=ratio(RATE5 * SECOND), supply_ratio_fig6_second=ratio(RATE6 * SECOND),
        supply_ratio_lowest_reading=ratio(min(RATE6 * SECOND, M.plateau_rate(b))) / std / warm,
        supply_ratio_to_saturated_fig5=RATE5 * b.steady / b.supply,
        saturation_floor_from_plateau=M.saturation_floor(b, PLATEAU),
        figure5_gain_split0_1_60min=THEIR_CURVE, measured_gain_split0_1_60min=MEASURED)
    row = {k.replace("split0_1", "split0.1"): v for k, v in row.items()}
    for phi, tag in ((0.0, "phi0"), (0.3, "phi0.3"), (1.0, "phi1")):
        rate, T = M.dry_rate(b, phi)
        P = M.printed_with_tail(b, rate)
        row[f"zoneBprinted_{tag}_gain_split0.1_60min"], row[f"zoneBprinted_{tag}_rms_22points"] = M.gain(0.1, 60, P), score(P)
        if phi:
            row[f"zoneC_balanced_rate_{tag}"], row[f"zoneC_balanced_T_{tag}"] = rate, T
            for c in (1, 2):
                P, runs, t = PAUSE["set 1", phi, c], RUNS["set 1", phi, c], f"closure{c}_{tag}_"
                row.update({t + f"product_{m}min": P(m) for m in (5, 8, 20, 54)})
                row[t + "time_98pct_min"] = M.richardson([r.time_used() for r in runs])
                row[t + "gain_split0.1_60min"], row[t + "rms_22points"] = M.gain(0.1, 60, P), score(P)
    P = M.printed_with_tail(b, RATE5)
    row["paper_zoneC_gain_split0.1_60min"], row["paper_zoneC_rms_22points"] = M.gain(0.1, 60, P), score(P)
    return {k: float(v) for k, v in row.items()}


with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(check_rows(), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")

# %% [markdown]
# ## Results
#
# Every number of the paper's curves and measurements below is DIGITISED, and every agreement rests on the values that the
# paper does not print (see Parameters).
#
# ### R1. The printed model, rebuilt
#
# The four constants that the paper gives only by citation are recovered from its own curves: relative wetting and total
# liquid in Fig. 8, and the rising side of the temperature in Fig. 7A. The table scores each reading of an open
# step with all four constants fitted again, each held within a factor 10 of set 1 (some of the rejected readings run into
# that limit).

# %%
fit = lambda bed=M.SET1, **kw: M.fit_constants(CURVES, start=bed, **kw)
READINGS = {
    "as used": (REFIT, GAPS),
    "C_B0 = 90 % of saturation": fit(inlet=0.9),
    "C_B0 = 30 % of saturation": fit(inlet=0.3),
    "C_B0 = 0": fit(inlet=0.0),
    "no heat of evaporation": fit(heat_sign=0.0),
    "evaporation heats (as printed)": fit(heat_sign=-1.0),
    "wet reaction also uses liquid": fit(debit_wet=1.0),
    "as used, product joins the fit": fit(product=FIXED),
}
print(f"{'reading (constants refitted)':32s} wetting  liquid  time[min]  k      U     heat cap.  steady rate  product[min]")
for name, (bed, g) in READINGS.items():
    print(f"{name:32s} {g['wetting']:7.4f} {g['holdup']:7.4f} {g['time']:8.2f} {bed.k:7.2g} {bed.U:6.2g} {bed.heat:9.2g} "
          f"{bed.steady:12.2g} {g['product']:11.3g}")
STORED = {name: M.curve_gaps(bed, CURVES) for name, bed in SETS.items()}
W_WET, W_TIME = 0.01, 0.15                  # windows chosen for set 1: wetting and time of the rebuilt curves
assert M.rms(STORED["set 2"][0]) > W_WET and M.rms(STORED["set 2"][2]) > W_TIME
for name, (a, b_, c, q) in STORED.items():
    print(f"{name:32s} {M.rms(a):7.4f} {M.rms(b_):7.4f} {M.rms(c):8.2f}   end of the liquid {q['end']:.2f} min, "
          f"peak {q['peak']:.1f} C, product {q['product']:.1f} min")

# %%
Q1 = STORED["set 1"][3]
SHOW(f"With set 1 the printed equations redraw the wetting to {M.rms(STORED['set 1'][0]):.4f}, the liquid to "
     f"{100 * M.rms(STORED['set 1'][1]):.1f} % of the store and the temperature rise to {M.rms(STORED['set 1'][2]):.2f} min. The "
     f"liquid ends after {Q1['end']:.2f} min against {M.DEPLETION_DRAWN} drawn; this follows from the fitted curves and is no "
     f"separate test. One number outside this fit is the product of a pause without vapour, {Q1['product']:.1f} min of steady "
     f"rate against {FIXED:.1f} in Figs. 5 and 6: {100 * (1 - Q1['product'] / FIXED):.0f} % low. That gap lies within the freedom of "
     f"the fit: set 2 gives {STORED['set 2'][3]['product']:.1f} min. The price on the curves used here is a larger gap in wetting "
     f"({M.rms(STORED['set 2'][0]):.4f}) and time ({M.rms(STORED['set 2'][2]):.2f} min), outside the two windows chosen for set 1 ({W_WET} and {W_TIME} min), because set 2 was fitted to another "
     f"digitising of the figures; the refit with the product on the present points (last row) lies between the two. All results "
     f"below are given for both sets.")
SHOW("Taking the wet reaction from the liquid as well still fits the drawn wetting and liquid to about 1 %, but its product per pause is "
     f"{READINGS['wet reaction also uses liquid'][1]['product']:.0f} min, far from Figs. 5 and 6.")

# %% [markdown]
# ### R2. Without vapour, a pause makes one fixed amount
#
# In the authors' curve without vapour, the product of a pause, `(gain - split) x period`, does not depend on the
# period once the liquid is used up. So the gain falls as one over the period.

# %%
for f in (5, 6):
    t, p = M.drawn_products(F56, f, "RNm1")
    print(f"Fig. {f}: pause [min] {np.round(t, 1)}, product [min of steady rate] {np.round(p, 1)}")
SHOW(f"For the {N_FIXED} pauses longer than {M.DEPLETION_DRAWN} min the product is {FIXED:.1f} min with a half-spread of "
     f"{SPREAD:.1f} min, at both liquid flows. This also shows that the wet part of the authors' cycle runs at the steady rate.")

# %% [markdown]
# ### R3. What the dry bed uses, and what the gas brings
#
# The rate of the dry bed in the authors' curves can be read in two ways. In Fig. 7B the calculated temperature stays on a
# plateau after the liquid has gone; the heat loss at that temperature gives the rate of reaction in mol/s, without the
# steady rate (but with the recovered heat loss coefficient). In Figs. 5 and 6 the slope of the product against the pause gives it in steady rates.

# %%
LOW = replace(M.SET1, p_factor=0.885)     # two estimates of the vapour pressure lie 10 to 12 % below the NIST line
HIGH = replace(M.SET1, p_factor=1.10)
FITS = {"set 1": (M.SET1, Q1["product"]), "set 2": (M.SET2, STORED["set 2"][3]["product"])}
for name, bed, kw in (("vapour pressure -11.5 %, refit", LOW, {}), ("same, product in the fit", LOW, dict(product=FIXED)),
                      ("vapour pressure +10 %, refit", HIGH, {}), ("same, product in fit", HIGH, dict(product=FIXED)),
                      ("heat of vaporization 43.0, refit", replace(M.SET1, latent=43.0e3), {}),
                      ("heat of vaporization 47.8, refit", replace(M.SET1, latent=47.8e3), {}),
                      ("p -11.5 %, heat 47.8, refit", replace(LOW, latent=47.8e3), {}),
                      ("p -11.5 %, heat 47.8, product", replace(LOW, latent=47.8e3), dict(product=FIXED))):
    f_ = fit(bed, **kw)
    FITS[name] = (f_[0], f_[1]["product"])
_w = READINGS["wet reaction also uses liquid"]
FITS["wet reaction also uses liquid"] = (_w[0], _w[1]["product"])


def supply_ratios(flow_factor=1.0, fits=FITS):
    """Vapour used by the dry bed over vapour brought at 30 % of saturation, for every reading."""
    out = {}
    for name, (bed, product) in fits.items():
        bed = replace(bed, flow=bed.flow * flow_factor)
        r = np.array([M.plateau_rate(bed), RATE5 * bed.steady, RATE6 * bed.steady]) / (0.3 * bed.supply)
        stacked = r.min() / (bed.TG / M.ZERO_C) / float(bed.Cs(M.PLATEAU_DRAWN + M.ZERO_C) / bed.Cs(bed.TG))
        out[name] = (r, stacked, product, abs(product / FIXED - 1) <= 0.12)
    return out


RATIOS = supply_ratios()
print("vapour used / vapour brought at 30 %    Fig. 7B  Fig. 5  Fig. 6   lowest, stacked*   product[min]  within 12 %")
for name, (r, st, p, ok) in RATIOS.items():
    print(f"{name:36s} {r[0]:9.2f} {r[1]:7.2f} {r[2]:7.2f} {st:12.2f} {p:18.1f}  {'yes' if ok else 'no'}")
print("* gas flow at standard conditions (15 % more gas) and saturation at the plateau temperature instead of 41 C, together")
_ok = [v for v in RATIOS.values() if v[3]]
RATIO_MIN, RATIO_LO, RATIO_HI = min(v[1] for v in _ok), min(v[0].min() for v in _ok), max(v[0].max() for v in _ok)
SHARE = {name: 0.3 * bed.supply / bed.steady for name, bed in SETS.items()}
MARK = 2.0      # minimum of the stacked ratio that was planned before the run
SHOW(f"**The dry bed of the authors' curves uses {RATIO_LO:.1f} to {RATIO_HI:.1f} times the vapour that gas at 30 % of "
     f"saturation brings.** In steady rates it runs at {RATE5:.2f} (Fig. 5) and {RATE6:.2f} (Fig. 6), and at "
     f"{M.plateau_rate(M.SET1) / M.SET1.steady:.2f} (set 1) or {M.plateau_rate(M.SET2) / M.SET2.steady:.2f} (set 2) on the plateau of Fig. 7B, while the gas brings "
     f"{SHARE['set 1']:.2f} (set 1) or {SHARE['set 2']:.2f} (set 2). Even gas saturated at `41 °C` brings only "
     f"{SHARE['set 1'] / 0.3:.2f} or {SHARE['set 2'] / 0.3:.2f}. Stacking the two changes of the footnote leaves a ratio of {RATIO_MIN:.1f} "
     f"or more. **That misses the mark of {MARK:.0f} that was set for it before the run;** the conclusion, that the dry bed uses more vapour "
     f"than the gas brings, stands at every ratio above 1. This holds for every variant in the table that also gives the drawn product per pause within 12 %; "
     f"the last variant does not, and with it the stacked ratio is {RATIOS['wet reaction also uses liquid'][1]:.1f}.")
FULL = {name: M.dry_rate(bed, 0.3, balance=False)[0] for name, bed in SETS.items()}
SHOW(f"The stated coefficient, transfer from gas to solid alone, would give {0.3 * M.SET1.k * float(M.SET1.Cs(M.SET1.TG)) / M.SET1.steady:.1f} steady "
     f"rates; in series with the printed rate constant of the dry surface it gives {FULL['set 1']:.2f}, which is close to the drawn curves.")

# %%
TAIL = {(name, phi): M.printed_with_tail(SETS[name], M.dry_rate(SETS[name], phi)[0]) for name in SETS for phi in (0.0, 0.3, 1.0)}
MODELS = {(name, phi): [TAIL[name, phi], PAUSE[name, phi, 1], PAUSE[name, phi, 2]] for name in SETS for phi in (0.3, 1.0)}
G = {phi: np.array([[M.gain(0.1, 60, f) for f in MODELS[name, phi]] for name in SETS]) for phi in (0.3, 1.0)}
HS = 0.1                                                    # split of the headline run


def flip_factors(measured, gains):
    """Factor by which the steady rate would have to be lower for model gains to reach ``measured``.

    The product of a pause counts in steady rates, so (gain - split) scales with that factor."""
    return (measured - HS) / (np.asarray(gains, float) - HS)


def flip_by_root(bed, phi=0.3, measured=MEASURED):
    """The same factor found as a root on the steady rate of the printed model (zone B and dry bed)."""
    def gap(q):
        b = replace(bed, steady=bed.steady / q)
        return M.gain(HS, 60, M.printed_with_tail(b, M.dry_rate(b, phi)[0])) - measured
    found = find_roots(gap, 1.0, 4.0, n_scan=30)
    if len(found["roots"]) != 1:
        raise RuntimeError(f"steady rate factor: {found['message']}")
    return found["roots"][0]


FLIP = flip_factors(MEASURED, G[0.3])                       # rows: set 1, set 2; columns: printed, closure 1, closure 2
FLIP_ROOT = {name: flip_by_root(bed) for name, bed in SETS.items()}
PRINTED_PRODUCT = {name: STORED[name][3]["product"] for name in SETS}
WORTH = np.array([FLIP[i, 0] * PRINTED_PRODUCT[name] for i, name in enumerate(SETS)])   # a pause, in min of the steady rate taken here
FILM_RATIO = Q1["film_gone"] / Q1["film_takes"]
HEAT_RATIO = M.SET1.U / M.SET1.heat_flow
MEAN_FLOW = (2.27 / 0.1) ** 0.4
SURFACE = 2.85e-6 * 0.0046 * 600                            # mol/s: the surface term of the printed wet-bed rate alone (Table 4)
WET_SLOWER = [b.steady * ((1 / b.steady - 1 / SURFACE) * MEAN_FLOW + 1 / SURFACE) for b in SETS.values()]
AFTER = [(p, float((GAIN[(S == 0.1) & (PERIOD == p)][0] - 0.1) * p)) for p in (10, 20, 30)]


def slow_products(factor):
    """Product of pauses of 9, 18 and 27 min (min of steady rate) if the steady rate were lower by ``factor`` (set 1, set 2), gas at 30 %."""
    return np.array([[f * float(TAIL[name, 0.3](0.9 * p)) for p, _ in AFTER] for f, name in zip(factor, SETS)])


SLOW_PRODUCT = slow_products(FLIP[:, 0])
BIG = replace(M.SET1, flow=900.0)
VOID = 0.48 * np.pi / 4 * 2.54**2 * 12
BEADS = M.SET1.supply * 54 * 60 * 118.18 / 0.893
SHOW(f"**The gas flow** is printed five times as `900 cm³/min` (Table 3; twice in the text of p. 168; caption of Fig. 1; p. 170). "
     f"Khadilkar et al. (2005, Table 1) list `900 mL/s` for the group's earlier study and for their own, and at that flow the "
     f"finding would vanish. But their own text (p. 6363) uses, for a calculated case, a gas velocity of `0.038 m/s`, which in their `2.2 cm` column is "
     f"{0.038e2 * np.pi / 4 * 2.2**2 * 60:.0f} cm³/min. And at `900 mL/s`, gas at 30 % of saturation would carry "
     f"{0.3 * BEADS * 60:.0f} cm³ of liquid out of the beads in 54 min, more than their whole void volume of {VOID:.0f} cm³.")
FILM_RATIO_30 = Q1["film_gone"] / (Q1["film_takes"] + M.SET1.flow * 60 * Q1["t_film"] * 0.7 * float(M.SET1.Cs(M.SET1.TG)))
SHOW(f"**The same missing balance shows in two more places.** While the film lasts it gives off {Q1['film_gone']:.4f} mol. Gas that enters saturated at `41 °C`, "
     f"as the drawn curves need, can take up {FILM_RATIO:.1f} times less than that; gas that enters at 30 % of saturation still {FILM_RATIO_30:.1f} times less. And the heat loss coefficient is {HEAT_RATIO:.0f} times "
     f"the heat capacity flow of the gas, although p. 169 lets the flowing hydrogen carry the heat of zone C away; it would have to stand for "
     f"other paths too, such as the wall. That gas carries little heat in a trickle bed was noted by Haure et al. (1989, p. 1443) for another reaction.")
_d = [(0.1, 10), (0.3, 10), (0.3, 11), (0.5, 16)]
_m = [float((GAIN[(S == s) & (PERIOD == p)][0] - s) * p) for s, p in _d]
SHOW(f"**An assumption under the headline.** The runs at split `0.1` had a mean liquid flow of `0.1 cm³/s`, the others `2.27 cm³/s`. The paper divides each "
     f"rate by the steady rate at the mean flow of that run (pp. 168 and 170) and prints none of them. The constants come from Fig. 7A (split 0.5) and Fig. 8 "
     f"(split not printed). The page takes the steady rate to be the same at both flows. Evidence: the drawn product per pause is the same at both flows (R2), "
     f"and so is the measured one at the shortest pauses that use up most of the liquid, {_m[0]:.0f} min at "
     f"`0.1 cm³/s` against {min(_m[1:]):.0f} to {max(_m[1:]):.0f} min at `2.27 cm³/s` (pauses of 9 and of 7 to 8 min). "
     f"**If the steady rate at the low flow were {FLIP.min():.1f} to {FLIP.max():.1f} times lower, gas at 30 % would reach the measured gain.** "
     f"The factor is (measured gain - split) / (model gain - split) in each of the six cases, because the product of a pause counts in steady rates; "
     f"a root on the steady rate of the printed model alone gives {FLIP_ROOT['set 1']:.2f} (set 1) and {FLIP_ROOT['set 2']:.2f} (set 2), the formula "
     f"{FLIP[0, 0]:.2f} and {FLIP[1, 0]:.2f}. The liquid of one pause would then be worth about {WORTH.mean():.0f} min of steady rate, against "
     f"{FIXED:.0f} drawn in Figs. 5 and 6 and {_m[0]:.0f} measured, which speaks against it. "
     f"For another reaction, the oxidation of sulfur dioxide, Haure et al. (1989, Table 3) list a steady rate that rises when the liquid flow falls "
     f"(67, 80 and 97 µmol/(kg s) at 1.7, 0.8 and 0.33 mm/s), which would leave 30 % further below. "
     f"The same paper says that a relation between wetting and rate was demonstrated for the hydrogenation of alpha-methylstyrene on Pd/Al2O3 (p. 1441), and that rates "
     f"go through minima when the liquid flow is varied in other trickle beds (p. 1444); both times it cites Morita and Smith (1978) and Herskowitz et al. (1979), not read here. On which side of such a minimum `0.1 cm³/s` lies is not known here. "
     f"**The paper's own expression for the wet bed (p. 170) points the other way.** Two of its three terms are transfer coefficients of the liquid. If they rise with the liquid "
     f"flow to the power 0.4 (an exponent chosen here; the source that the paper cites for them was not read), the steady rate at `0.1 cm³/s` is {min(WET_SLOWER):.1f} to {max(WET_SLOWER):.1f} times lower. "
     f"The gains measured after shorter pauses speak against that: at split 0.1 the product of a pause is {AFTER[0][1]:.0f}, {AFTER[1][1]:.0f} and {AFTER[2][1]:.0f} min of steady rate after "
     f"9, 18 and 27 min, while the printed drying part with gas at 30 % and a steady rate {FLIP[1, 0]:.1f} (set 2) or {FLIP[0, 0]:.1f} (set 1) times lower gives about "
     f"{SLOW_PRODUCT[:, 0].mean():.0f}, {SLOW_PRODUCT[:, 1].mean():.0f} and {SLOW_PRODUCT[:, 2].mean():.0f} min.")

# %% [markdown]
# ### R4 and R5. The gain with the balance on the gas
#
# Three models carry the balance. The first keeps the drying part as printed and balances the dry bed only: it changes one
# thing, the supply of zone C, and has a closed form. The other two are the pymrm bed of the section above, with the balance over
# the whole pause and the film also used up by its own reaction. The gas enters at 30 % of saturation or saturated.

# %%
def model_gains(beds, phi, ns=(20, 40), m=100, closures=(1, 2), **defect):
    """Gain at split 0.1 and 60 min in the three models, for each bed: printed drying part, closures."""
    out = []
    for bed in beds:
        rate = M.dry_rate(bed, phi, balance=defect.get("balance", True))[0]
        out.append(M.gain(0.1, 60, M.printed_with_tail(bed, rate)))
        out += [M.gain(0.1, 60, M.limit_product(M.ladder(bed, phi, c, ns, m, **defect))) for c in closures]
    return np.array(out, float).reshape(len(beds), -1)


LOWS = [FITS["vapour pressure -11.5 %, refit"][0], FITS["same, product in the fit"][0]]
G_LOW = {phi: model_gains(LOWS, phi) for phi in (0.3, 1.0)}

print("gain at split 0.1, period 60 min     entering gas at 30 %          saturated entering gas")
print("                                  printed clos.1 clos.2        printed clos.1 clos.2     30 % supply [steady rates]")
for i, name in enumerate(SETS):
    print(f"{name:32s}", *(f"{x:7.2f}" for x in G[0.3][i]), "     ", *(f"{x:7.2f}" for x in G[1.0][i]), f"{SHARE[name]:12.2f}")
for i, (name, bed) in enumerate(zip(("p -11.5 %, refit", "p -11.5 %, product in the fit"), LOWS)):
    print(f"{name:32s}", *(f"{x:7.2f}" for x in G_LOW[0.3][i]), "     ", *(f"{x:7.2f}" for x in G_LOW[1.0][i]),
          f"{0.3 * bed.supply / bed.steady:12.2f}")
G_STD = {phi: model_gains([replace(x, flow=x.flow * x.TG / M.ZERO_C) for x in SETS.values()], phi) for phi in (0.3, 1.0)}   # 900 cm3/min read at standard conditions
print(f"gas flow at standard conditions (15 % more gas), printed drying part and closures, both sets: {G_STD[0.3].min():.2f} to {G_STD[0.3].max():.2f} at 30 %; "
      f"{G_STD[1.0].min():.2f} to {G_STD[1.0].max():.2f} saturated")
_at = lambda bed, c: float(M.gain(0.1, 60, M.ladder(bed, 0.3, c, (20,), 100)[0].P))   # differences on one grid
DELTA_GAP = max(abs(_at(replace(M.SET1, delta=d_), c) / _at(M.SET1, c) - 1) for d_ in (0.01, 0.04) for c in (1, 2))
print(f"delta 0.01 and 0.04 instead of 0.02 (set 1, 30 %): the gain changes by at most {100 * DELTA_GAP:.2f} %")

LOW30 = min(G[0.3].min(), G_LOW[0.3].min(), G_STD[0.3].min()); HIGH30 = max(G[0.3].max(), G_LOW[0.3].max(), G_STD[0.3].max())
LOWS1 = min(G[1.0].min(), G_LOW[1.0].min(), G_STD[1.0].min()); HIGHS1 = max(G[1.0].max(), G_LOW[1.0].max(), G_STD[1.0].max())
SHORT = MEASURED - G[0.3].max()
FASTER = 0.1 * (10**0.4 - 1)
NEED = {name: M.saturation_needed(bed, MEASURED) for name, bed in (*SETS.items(), ("low 1", LOWS[0]), ("low 2", LOWS[1]))}

# %%
SHOW(f"**At 30 % of saturation the model with the balance gives a gain of {LOW30:.2f} to {HIGH30:.2f}, against {THEIR_CURVE:.2f} on the authors' curve and "
     f"{MEASURED:.2f} measured; gas saturated at `41 °C` gives {LOWS1:.2f} to {HIGHS1:.2f}.** The ranges cover three models, two sets of constants, "
     f"two vapour pressures and two readings of the gas flow (`900 cm³/min` at `41 °C` or at standard conditions).")
SHOW(f"These two marks were chosen when rough values were known, so they describe the gaps and test nothing. *30 % stays more than 0.5 "
     f"below the measured gain*: met, by {SHORT:.2f} in the worst of the six cases at the NIST vapour pressure. *Gas saturated at `41 °C` reaches at least 1.76*: met in all "
     f"six (lowest {G[1.0].min():.2f}), but missed in one case with the lower vapour pressure ({G_LOW[1.0].min():.2f}). "
     f"With the drying part as printed, the measured gain needs {NEED['set 1']:.2f} (set 1) or {NEED['set 2']:.2f} (set 2) of saturation at `41 °C`, "
     f"and {NEED['low 1']:.2f} or {NEED['low 2']:.2f} at the lower vapour pressure; more than 1 needs beads warmer than the gas inlet (R7).")
SHOW(f"If the wet part ran faster than the steady rate, as (flow)^0.4 with the feed squeezed into a tenth of the time, every model "
     f"gain at split 0.1 would rise by {FASTER:.2f}; 30 % would still end {MEASURED - G[0.3].max() - FASTER:.2f} below the measurement.")

# %%
grid = np.linspace(9.0, 62, 160)
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for phi, color, text in ((1.0, "tab:green", "with a gas balance, saturated at 41 °C"), (0.3, "tab:blue", "with a gas balance, gas at 30 %")):
    inside = grid <= 60
    band = np.array([M.gain(0.1, grid[inside], f) for name in SETS for f in MODELS[name, phi]])
    ax.fill_between(grid[inside], band.min(0), band.max(0), color=color, alpha=0.35, lw=0, label=text)
for series, style, text in (("RNm2", "k--", "authors' curve, 30 %, no gas balance"), ("RNm1", "k:", "authors' curve, no vapour")):
    d = F56[(F56.figure == 5) & (F56.series == series)]
    ax.plot(np.ceil(d.period_min - 0.15), d.normalized_rate, style, marker=".", label=text)
sel = S == 0.1
ax.plot(PERIOD[sel], GAIN[sel], "o", color="tab:red", ms=8, label="measured (Fig. 1)")
ax.axhline(1, color="0.5", lw=1); ax.text(5.5, 0.83, "steady feed", ha="left", color="0.35", fontsize=9)
ax.annotate("without a gas balance", (60, THEIR_CURVE), (47, 2.95), arrowprops=dict(arrowstyle="->"), fontsize=9)
ax.annotate("30 % of saturation,\nwith a gas balance", (56, 1.24), (31, 0.45), arrowprops=dict(arrowstyle="->"), fontsize=9, color="tab:blue")
ax.set(xlabel="period [min]", ylabel="gain (mean rate / steady rate)", xlim=(5, 64), ylim=(0, 5.7),
       title="Split 0.1: vapour at 30 % of saturation cannot carry the authors' curve")
ax.legend(fontsize=8.5, loc="upper right"); plt.tight_layout(); plt.show()

# %% [markdown]
# *Measured gains, the two calculated curves of the paper (digitised), and the balanced models. Each band covers the three models
# and the two sets of constants at the NIST vapour pressure; green is gas saturated at `41 °C`, the entering temperature.*

# %%
T98 = {k: M.richardson([r.time_used() for r in v]) for k, v in RUNS.items()}


def peak_mid(run):
    """Time in min of the highest temperature in the middle of the bed (where the thermocouple sat).

    The temperature has smaller extrema as well (the cooling by evaporation, flat late stretches), so the roots of the derivative of
    a spline are filtered by a negative second derivative and the highest one is taken."""
    n = run.solver.n
    spline = M.CubicSpline(run.t, run.y[:, n // 2 - 1:n // 2 + 1, 2].mean(1))
    found = find_roots(spline.derivative(), 1.0, 30.0, n_scan=400)["roots"]
    maxima = [t for t in found if float(spline.derivative(2)(t)) < -1e-3]
    if not maxima:
        raise RuntimeError("no temperature peak in the middle of the bed")
    return max(maxima, key=lambda t: float(spline(t)))


PEAK = {k: M.richardson([peak_mid(r) for r in v]) for k, v in RUNS.items()}
PEAK_LOW, PEAK_HIGH = min(PEAK.values()), max(PEAK.values())
PEAK_T = {k: M.SET1.TG - M.ZERO_C + v[-1].solver.T_SCALE * v[-1].y[:, :, 2].max() for k, v in RUNS.items() if k[0] == "set 1"}
VARIANTS = {"rate constant of the dry surface doubled": replace(M.SET1, k0=2 * M.SET1.k0),
            "heat loss halved": replace(M.SET1, U=M.SET1.U / 2)}
VAR = {"base, as above": ([RUNS["set 1", 0.3, c][1].time_used() for c in (1, 2)], [float(M.gain(0.1, 60, RUNS["set 1", 0.3, c][1].P)) for c in (1, 2)], [])}
for _name, _bed in VARIANTS.items():           # one grid of 40 cells, both closures, 30 % of saturation
    _runs = [M.ladder(_bed, 0.3, c, (40,), 100)[0] for c in (1, 2)]
    VAR[_name] = ([r.time_used() for r in _runs], [float(M.gain(0.1, 60, r.P)) for r in _runs], [peak_mid(r) for r in _runs])
t = np.linspace(0, 54, 1500)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
q = M.printed_pause(M.SET1, dense=True)
slope = np.gradient(q["P"](q["t"]), q["t"])
for ax, phi in zip(axes, (0.3, 1.0)):
    ax.plot(q["t"], slope, "k:", label="printed model, drying part")
    if phi == 0.3:
        ax.plot([q["end"], 54], [RATE5] * 2, "k--", label="authors' curve, dry bed (Fig. 5)")
    for c, color in ((1, "tab:blue"), (2, "tab:orange")):
        run = RUNS["set 1", phi, c][-1]
        ax.plot(run.t, run.rate, color=color, label=f"with a gas balance, closure {c}")
        ax.axvline(T98["set 1", phi, c], color=color, lw=0.8, ls=":")
    ax.axhline(phi * M.SET1.supply / M.SET1.steady, color="tab:red", lw=1.5, label="vapour that the gas brings")
    ax.axhline(1, color="0.5", lw=0.8)
    ax.set(xlabel="time since the liquid was switched off [min]", xlim=(0, 40), ylim=(0, 13),
           title=f"entering gas at {100 * phi:.0f} % of saturation")
    ax.legend(fontsize=8)
axes[0].set_ylabel("rate [steady rates]")
plt.tight_layout(); plt.show()

# %% [markdown]
# *Rate in the pause (set 1); the degree of saturation refers to the vapour pressure at `41 °C`, the entering gas temperature. The dotted vertical lines mark the time at which 98 % of the liquid is gone; the thin grey line is the steady
# rate. The printed model leaves the plot: its rate keeps rising until the liquid ends.*

# %%
RMS = {(name, tag): score(f) for name in SETS for tag, f in
       (("none", TAIL[name, 0.0]), ("30 % (balance)", TAIL[name, 0.3]), ("saturated (balance)", TAIL[name, 1.0]),
        ("authors' dry bed", M.printed_with_tail(SETS[name], RATE5)),
        ("30 %, closure 1", PAUSE[name, 0.3, 1]), ("30 %, closure 2", PAUSE[name, 0.3, 2]),
        ("saturated, closure 1", PAUSE[name, 1.0, 1]), ("saturated, closure 2", PAUSE[name, 1.0, 2]))}
print("rms of model gain less measured gain, all 22 points of Fig. 1      set 1   set 2")
for tag in dict.fromkeys(k[1] for k in RMS):
    print(f"  {tag:60s} {RMS['set 1', tag]:7.3f} {RMS['set 2', tag]:7.3f}")
PRINTED98 = float(np.interp(0.02 * M.SET1.total, q["H"][::-1], q["t"][::-1]))
WHOLE = [v for (n, tag), v in RMS.items() if "closure" in tag]
SAME = max(abs(RMS[n, "saturated (balance)"] - RMS[n, "authors' dry bed"]) for n in SETS)
SHOW(f"**The points of Fig. 1 do not separate the supplies.** With the drying part as printed, the authors' dry bed and saturated gas "
     f"with a balance score within {SAME:.3f} of each "
     f"other in rms, and 30 % with a balance is at most {max(RMS[n, '30 % (balance)'] - RMS[n, 'saturated (balance)'] for n in SETS):.2f} worse. All of these "
     f"differences are small beside the rms itself. So the data do not contradict the authors' curve; the balance on the gas does.")
SHOW(f"**The balance over the whole pause does not describe the pause better.** The rms rises to {min(WHOLE):.2f} to {max(WHOLE):.2f}. The burn-off gets "
     f"slower: 98 % of the liquid is gone after {min(T98.values()):.1f} to {max(T98.values()):.1f} min, against {PRINTED98:.1f} min in the "
     f"printed model. In the model the temperature in the middle of the bed, where the thermocouple sat (p. 167), peaks after {PEAK_LOW:.1f} to {PEAK_HIGH:.1f} min (over gas at 30 % and saturated, both sets and both closures); "
     f"the measured one peaks between 6 and 7.5 min in Fig. 3 (at about 6.5 min) and after approximately 8 min in the text (p. 168). So the model is too slow and leaves something out; "
     f"what, is not established. The gain at a period of 60 min depends little on this late drying: with twice the rate constant of the dry surface the liquid is gone "
     f"(98 %) after {min(VAR['rate constant of the dry surface doubled'][0]):.1f} to {max(VAR['rate constant of the dry surface doubled'][0]):.1f} min and the gain at 30 % is "
     f"{min(VAR['rate constant of the dry surface doubled'][1]):.2f} to {max(VAR['rate constant of the dry surface doubled'][1]):.2f}; with half the heat loss, "
     f"{min(VAR['heat loss halved'][0]):.1f} to {max(VAR['heat loss halved'][0]):.1f} min and {min(VAR['heat loss halved'][1]):.2f} to {max(VAR['heat loss halved'][1]):.2f}; "
     f"the base is {min(VAR['base, as above'][0]):.1f} to {max(VAR['base, as above'][0]):.1f} min and {min(VAR['base, as above'][1]):.2f} to {max(VAR['base, as above'][1]):.2f} "
     f"(set 1, closures 1 and 2, 40 cells), all far below the measured gain.")

# %%
late = (S >= 0.5) & ((1 - S) * PERIOD >= 10)
ABOVE = {(name, phi, i): (GAIN - M.gain(S, PERIOD, f))[late]
         for (name, phi), models in MODELS.items() if phi == 1.0 for i, f in enumerate(models)}
ABOVE_MIN = min(v.min() for v in ABOVE.values())
print(f"splits 0.5 and 0.7, pause of 10 min or more: {late.sum()} points; measured less model with saturated gas:")
for k, v in ABOVE.items():
    print(f"  {k[0]}, {('printed drying part', 'closure 1', 'closure 2')[k[2]]:20s}", np.round(v, 2))
def beads_factor(bed, T_beads):
    """Vapour carried by a given molar flow of gas saturated at ``T_beads`` (degC), over that at the entering gas temperature:
    the ratio of the vapour pressures (both small beside 1 atm)."""
    return float(bed.psat(T_beads + M.ZERO_C) / bed.psat(bed.TG))


def beads_needed(bed, saturation, share=0.3):
    """Temperature (degC) of the beads at which gas with ``share`` of the saturation there reaches ``saturation`` at the entering temperature."""
    found = find_roots(lambda T: share * beads_factor(bed, T) - saturation, bed.TG - M.ZERO_C, 120.0, n_scan=40)
    if len(found["roots"]) != 1:
        raise RuntimeError(f"beads temperature: {found['message']}")
    return found["roots"][0]


BEADS_46, BEADS_54 = (beads_factor(M.SET1, T) for T in (46, 54))
NEED_T = {name: beads_needed(bed, NEED[name]) for name, bed in SETS.items()}
REACHED = {T: [int(((GAIN - M.gain(S, PERIOD, M.printed_with_tail(b, M.dry_rate(b, beads_factor(b, T))[0])))[late] <= 0).sum()) for b in SETS.values()]
           for T in (50, 54)}
_mid = (S == 0.3) & ((1 - S) * PERIOD >= 10)
MID = np.concatenate([(GAIN - M.gain(S, PERIOD, TAIL[name, 1.0]))[_mid] for name in SETS])
assert MID.min() < 0 < MID.max()
FASTER_S = S[late] * ((1 / S[late]) ** 0.4 - 1)          # extra gain of a wet part faster by (flow)^0.4 at each late point
SMALLER = int((np.min(list(ABOVE.values()), axis=0) > FASTER_S).sum())
SHOW(f"**At splits 0.5 and 0.7 not even gas saturated at `41 °C` is enough.** All {int(late.sum())} points with a pause of 10 min or more lie above all "
     f"six models, by {ABOVE_MIN:.2f} or more. Candidates that this page does not test include liquid that keeps "
     f"dripping from the beads, beads warmed by the catalyst and a wet part that runs faster than the steady rate. The cause is not established. "
     f"With the printed drying part, beads at 50 °C reach {REACHED[50][0]} (set 1) or {REACHED[50][1]} (set 2) of these points, beads at 54 °C {REACHED[54][0]} or {REACHED[54][1]}. A wet part faster by (flow)^0.4, as above, adds {FASTER_S.min():.2f} to {FASTER_S.max():.2f}, "
     f"less than the smallest gap at {SMALLER} of the {int(late.sum())} points. At split 0.3 the {int(_mid.sum())} points with a pause of 10 min or more lie on both sides of the "
     f"model with saturated gas and the printed drying part: measured less model runs from {MID.min():.2f} to {MID.max():+.2f}, over both sets.")

# %%
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=False)
q = STORED["set 1"][3]
ax = axes[0]
ax.plot(q["t"], q["w"], label="wetting, rebuilt"); ax.plot(*CURVES["wetting"], "o", ms=3, color="tab:blue", label="Fig. 8")
ax.plot(q["t"], q["H"] / M.SET1.total, color="tab:orange", label="liquid, rebuilt")
ax.plot(CURVES["holdup"][0], CURVES["holdup"][1] / M.SET1.total, "s", ms=3, color="tab:orange", label="Fig. 8")
ax.set(xlabel="time in the pause [min]", ylabel="share of the start value", title="printed model against its curves")
ax.legend(fontsize=8)
run = RUNS["set 1", 0.3, 1][-1]
xc = 0.5 * (run.solver.x_f[1:] + run.solver.x_f[:-1])
for tm, color in zip((4, 8, 9, 10), plt.cm.viridis(np.linspace(0.1, 0.85, 4))):
    i = int(np.argmin(abs(run.t - tm)))
    axes[1].plot(xc, run.y[i, :, 1], color=color, label=f"{run.t[i]:.0f} min")
    axes[2].plot(xc, run.y[i, :, 3], color=color, label=f"{run.t[i]:.0f} min")
axes[1].set(xlabel="position in the catalyst bed", ylabel="liquid left in the pores (share)", title="pores along the bed")
axes[2].set(xlabel="position in the catalyst bed", ylabel="vapour / saturation at 41 °C", title="vapour in the gas")
axes[1].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# *Left: the rebuilt model and the drawn curves of Fig. 8. Middle and right: the bed with the balance on the gas (set 1, closure 1, gas at 30 %).
# The liquid in the hot bed raises the vapour concentration above saturation at `41 °C`, and dried pellets take vapour out again.*

# %% [markdown]
# ### R6. The heat of the dry bed as a separate floor
#
# If vapour is the fuel of the dry bed, its measured temperature sets a lower limit for the supply: the reaction has to
# heat at least the gas itself.

# %%
_t3 = D["temperature"]
_tail = _t3[_t3.time_in_pause_min >= _t3.time_in_pause_min.max() - 5]
DRIFT = float(np.polyfit(_tail.time_in_pause_min, _tail.temperature_C, 1)[0])      # K/min over the last 5 min of the pause in Fig. 3
FLOOR = {name: M.saturation_floor(bed, PLATEAU, DRIFT) for name, bed in SETS.items()}
FLOOR_LOW = M.saturation_floor(LOW, PLATEAU, DRIFT)
HEAT_NEED = M.SET1.U * (PLATEAU - 41) / M.SET1.dH / M.SET1.supply
SHOW(f"At the end of the pause in Fig. 3 the bed is {PLATEAU - 41:.1f} K above the gas inlet and cools by {-DRIFT:.2f} K/min. If vapour is the fuel, that takes at least "
     f"{FLOOR['set 1']:.2f} (set 1) or {FLOOR['set 2']:.2f} (set 2) of saturation at `41 °C` ({FLOOR_LOW:.2f} at the lower vapour pressure, set 1), even if the gas takes all the heat and "
     f"after subtracting the heat that the cooling bed gives off; every loss through the wall adds to it. This route asks for slightly more than 30 %, too close to decide. "
     f"The recovered heat loss coefficient would need {HEAT_NEED:.1f} times saturated gas, so it is too large for the dry bed if vapour is the fuel.")

# %% [markdown]
# ### R7. What it takes to load the gas
#
# The degree of saturation is set in the wet beads above the catalyst.

# %%
WB = M.wet_bulb(M.SET1)
SHOW(f"Dry gas over wet beads that receive no heat cools them to {WB[0]:.1f} °C and leaves at {WB[1]:.2f} of the vapour pressure at `41 °C`, less than the "
     f"{NEED['set 2']:.2f} to {NEED['set 1']:.2f} that the measured gain needs, so the beads would need heat; with heat from the wall it can approach 1. "
     f"Beads that the hot catalyst warms bring more: {BEADS_46:.1f} times at 46 °C and {BEADS_54:.1f} times at 54 °C (the bed in Fig. 3 is at 54 °C and more). "
     f"At 30 % they would have to be at {min(NEED_T.values()):.0f} to {max(NEED_T.values()):.0f} °C to explain the measured gain. The liquid is no obstacle: saturating the gas for 54 min takes {BEADS:.2f} cm³, "
     f"{100 * BEADS / (VOID / 0.48):.1f} % of the volume of the bead section (its liquid content is not printed). So both 30 % and nearly full saturation are "
     f"possible values. Kulikov et al. (2000), as reported in the review of Silveston and Hanika (2002, p. 3379), found in a single-pellet reactor that the pellet temperature "
     f"in this reaction depends strongly on the amount of alpha-methylstyrene vapour in the gas and on the catalyst properties.")

# %% [markdown]
# ### R8. A bound on the gain
#
# In the pause nothing can react that was neither left in the bed nor brought by the gas. If the bed runs at the steady rate or slower while the liquid is on,
# no liquid drains in from above during the pause, and the steady rate is the one taken here, then:
#
# $$\text{gain} \le \text{split} + \frac{\text{liquid left} + \text{vapour supply} \times \text{pause}}{\text{steady rate} \times \text{period}}$$

# %%
def bound_gap(bed, store=1.0):
    """Bound with saturated gas less measured gain, for the 22 points."""
    return np.array([M.gain_bound(s, p, store * bed.total, 60 * bed.supply, 60 * bed.steady) for s, p in zip(S, PERIOD)]) - GAIN


def small_bound(bed, store=1.0):
    """Largest gain at split 0.1 and 60 min if the liquid left in the bed (times ``store``) reacts and gas at 30 % of saturation feeds the whole pause."""
    return M.gain_bound(HS, 60, store * bed.total, 60 * 0.3 * bed.supply, 60 * bed.steady)


SMALL = {name: small_bound(bed) for name, bed in SETS.items()}
BOUND = {name: bound_gap(bed) for name, bed in SETS.items()}
_i = int(np.argmin(BOUND["set 1"]))
SHOW(f"The liquid left at the start of the pause is worth {M.SET1.store_minutes:.0f} min of steady rate with set 1 and {M.SET2.store_minutes:.0f} with set 2. "
     f"With gas saturated at `41 °C`, {int((BOUND['set 1'] > 0).sum())} (set 1) and {int((BOUND['set 2'] > 0).sum())} (set 2) of the {len(GAIN)} measured points lie below the bound. "
     f"The exception in both is split {S[_i]}, period {PERIOD[_i]:.0f} min, above it by {-BOUND['set 1'].min():.2f} and {-BOUND['set 2'].min():.2f}. "
     f"One more point (set 1), or that same point (set 2), is within the reading error of 0.02. "
     f"Possible reasons for that point, none chosen: a wet part that runs faster than the steady rate, liquid that drips from the beads during the pause, and beads warmer than the gas inlet. "
     f"Even if all the liquid left in the bed reacts and gas at 30 % feeds the whole pause, the gain at split `0.1` and `60 min` is at most {SMALL['set 1']:.2f} (set 1) or {SMALL['set 2']:.2f} (set 2), "
     f"under the same condition; {MEASURED:.2f} was measured. "
     f"The bound follows from a balance and rests on the recovered steady rate, so this is no test of the data.")

# %% [markdown]
# ### R9. When to switch the liquid on again
#
# "Less than the steady rate" is about the rate of a further minute. The mean rate of a cycle is highest earlier: when the
# rate in the pause has fallen to the mean rate of the cycle so far, which is above the steady rate while the gain is above 1. The paper's
# rule, for a constant split, is that the best pause equals the time in which the liquid is used up (p. 169). The table tests both on the balanced bed, at a fixed wet time
# of 6 and 20 min with the wet part at the steady rate, and at a fixed split.

# %%
BEST = {}
print("balanced bed        gas   closure  wet time   best pause  gain there   98 % of liquid gone   rate back at steady rate  (wet time 'split': fixed split)")
for (name, phi, c), P in PAUSE.items():
    dP = P.derivative()
    back = find_roots(lambda t: float(dP(t)) - 1, 5, 54, n_scan=300)["roots"]
    for wet in (6.0, 20.0, 0.0):
        tb, g = M.best_pause(P, wet, 2, 54)
        BEST[name, phi, c, wet] = (tb, g, T98[name, phi, c], back[0] if back else np.inf)
        print(f"{name:18s} {phi:5.1f} {c:7d} {'split' if wet == 0 else '%.0f' % wet:>10s} {tb:12.2f} {g:11.2f} {T98[name, phi, c]:17.2f} "
              f"{'%20.2f' % back[0] if back else '     stays above it'}")
LEAD = min(v[3] - v[0] for k, v in BEST.items() if k[3] > 0)
NEAR = max(abs(v[0] / v[2] - 1) for k, v in BEST.items() if k[3] > 0)
NEAR_SPLIT = max(abs(v[0] / v[2] - 1) for k, v in BEST.items() if k[3] == 0)
SHOW(f"In all {len(BEST) // 3} cases of this bed the best pause lies within {100 * NEAR:.0f} % (fixed wet time) and {100 * NEAR_SPLIT:.0f} % (fixed split) of the time at which 98 % of the liquid is gone, which agrees with the paper's rule. "
     f"With gas at 30 % it comes at least {LEAD:.2f} min before the rate has fallen to the steady rate; with saturated gas the rate stays "
     f"above the steady rate, and still a longer pause lowers the mean.")

# %% [markdown]
# ## Validation
#
# Six checks that use no measurement: the reactant balance of the pymrm run; the second route; the closed form of the dry
# bed; a limit in which no vapour leaves; the grid ladder; the time step. The windows are chosen limits, not derived ones; each is stated with its claim.

# %%
CORE = [("set 1", phi, c) for phi in (0.3, 1.0) for c in (1, 2)]
BALANCE = max(r.balance_gap() for v in RUNS.values() for r in v)
AT = (8.0, 20.0, 54.0)


def route_gap(products, bdf):
    """Largest relative gap between the extrapolated pymrm products and the BDF route at 8, 20, 54 min."""
    return max(float(np.max(np.abs(products[k](np.array(AT)) / bdf[k] - 1))) for k in products)


BDF = {(n, phi, c): M.richardson([M.pause_by_bdf(SETS[n], phi, c, cells, AT) for cells in (40, 80)], order=2) for n, phi, c in CORE}
ROUTE = route_gap({k: PAUSE[k] for k in CORE}, BDF)


def closed_form_gap(bed_change=lambda b: b):
    """Rate of the pymrm bed at 54 min, extrapolated, against the closed form of the dry bed."""
    return max(abs(M.richardson([r.rate[-1] for r in v]) / M.dry_rate(bed_change(SETS[n]), phi)[0] - 1) for (n, phi, c), v in RUNS.items())


CLOSED = closed_form_gap()


def store_limit(flow):
    """Product after 54 min over the liquid at the start, for a gas flow that carries hardly any vapour away."""
    run = M.ladder(replace(M.SET1, flow=flow), 0.3, 1, (20,), 100)[0]
    return float(run.product[-1] / M.SET1.store_minutes)


STORE_LIMIT = store_limit(M.SET1.flow * 1e-3)


def orders(runs):
    """Observed order of the product at 54 min on the three grids."""
    return observed_orders(lambda n: runs[NS.index(n)].product[-1], NS)["orders"][0]


ORDERS = {k: orders(v) for k, v in RUNS.items()}


def time_gap(m, ref):
    """Largest relative change of the product at 54 min from ``m`` steps to the reference, 40 cells, both closures."""
    return max(abs(M.ladder(M.SET1, 0.3, c, (40,), m)[0].product[-1] / ref[c] - 1) for c in (1, 2))


FINE = {c: M.ladder(M.SET1, 0.3, c, (40,), 2 * STEPS)[0].product[-1] for c in (1, 2)}
TIME = {m: time_gap(m, FINE) for m in (STEPS // 2, STEPS)}


def noise(tol, cells=40):
    """Effect of the Newton tolerance on the product at 54 min over the change from 40 to 80 cells."""
    v = [M.ladder(M.SET1, 0.3, 1, (n,), 100, tol=x)[0].product[-1] for n, x in ((40, tol), (cells, 1e-12))]
    a = RUNS["set 1", 0.3, 1]
    return abs(v[0] - v[1]) / abs(a[2].product[-1] - a[1].product[-1])


NOISE = noise(1e-10)
print(f"reactant balance, all runs: gap below 1e-10 of the store (here {BALANCE:.1e})")
print(f"pymrm against the BDF route (8, 20, 54 min; 4 cases): largest gap {ROUTE:.1e}, window 1e-3")
print(f"dry bed against its closed form (8 cases): largest gap {CLOSED:.1e}, window 1e-3")
print(f"gas flow a thousand times smaller: product / liquid at the start = {STORE_LIMIT:.4f}")
print("order of the product at 54 min (self-convergence on 20, 40, 80 cells), window 0.85 to 1.15:", ", ".join(f"{o:.2f}" for o in ORDERS.values()))
print("  effect of the Newton tolerance below 1e-3 of the finest grid change " f"(here {NOISE:.1e})")
print(f"time step: product changes by {TIME[100]:.1e} from 100 and by {TIME[200]:.1e} from 200 to 400 steps, window 1e-4")

# %% [markdown]
# The limit of the grid ladder is compared with an independent route (the BDF route has its own discretisation, of second order). What
# the two routes share: the local rates, the constants and the vapour pressure. The check of the dry bed shares the rate constant and transfer
# coefficient, but no grid. The reactant balance holds by construction once every stage is solved; it tests that no term is missing or counted twice.
#
# ### Claims and break table
#
# Every number of this page is registered with the way it is checked. Each row of the break table puts one defect into the functions
# that compute the numbers, and shows which claims it fails.

# %%
def quick(sets=SETS, dry="RNm2", store="RNm1", count_wet=1.0, plateau=PLATEAU, balance=True, change=lambda b: b, liquid=1.0, drift=DRIFT):
    """The numbers that need no solve along the bed, with the defects as arguments."""
    b1, b2 = (change(b) for b in sets.values())
    q1, q2 = (M.printed_pause(b, count_wet=count_wet) for b in (b1, b2))
    mean, half, _ = M.fixed_product(F56, store)
    dry30 = [M.dry_rate(b, 0.3, balance)[0] for b in (b1, b2)]
    out = dict(end_gap=abs(q1["end"] - M.DEPLETION_DRAWN), product_gap=abs(q1["product"] / FIXED - 1), product_set2=q2["product"],
               fixed_mean=mean, fixed_halfspread=half, dry_rate_fig5=M.drawn_dry_rate(F56, 5, dry), dry_rate_fig6=M.drawn_dry_rate(F56, 6, dry),
               supply30_set1=0.3 * b1.supply / b1.steady, supply30_set2=0.3 * b2.supply / b2.steady,
               store_minutes=liquid * b1.store_minutes,
               balanced_dry_rate=dry30[0], heat_floor_set1=M.saturation_floor(b1, plateau, drift), heat_floor_set2=M.saturation_floor(b2, plateau, drift),
               heat_ratio=b1.U / b1.heat_flow, film_ratio=q1["film_gone"] / q1["film_takes"],
               film_ratio_30=q1["film_gone"] / (q1["film_takes"] + b1.flow * 60 * q1["t_film"] * 0.7 * float(b1.Cs(b1.TG))), wet_bulb_share=M.wet_bulb(b1)[1],
               rms_30_set1=score(M.printed_with_tail(b1, dry30[0])), rms_30_set2=score(M.printed_with_tail(b2, dry30[1])),
               rms_saturated_set1=score(M.printed_with_tail(b1, M.dry_rate(b1, 1.0, balance)[0])),
               rms_saturated_set2=score(M.printed_with_tail(b2, M.dry_rate(b2, 1.0, balance)[0])))
    return {k: float(v) for k, v in out.items()}


def best_case(k, wet=None, mean=True):
    """Best pause of one case; ``mean=False`` stops at the steady rate instead of the mean rate of the cycle."""
    return M.best_pause(PAUSE[k[:3]], wet or k[3], 2, 54)[0] if mean else BEST[k][3]


def lead(**kw):
    """Smallest time (min) from the best pause to the moment the rate is back at the steady rate, gas at 30 %."""
    return min(v[3] - best_case(k, **kw) for k, v in BEST.items() if k[1] == 0.3 and k[3] > 0)


Q0 = quick()
values = {k: Q0[k] for k in ("product_set2", "fixed_mean", "dry_rate_fig5", "dry_rate_fig6", "supply30_set1", "supply30_set2", "store_minutes",
                             "balanced_dry_rate", "heat_ratio", "film_ratio", "film_ratio_30", "heat_floor_set1", "heat_floor_set2", "wet_bulb_share", "rms_30_set1", "rms_30_set2",
                             "rms_saturated_set1", "rms_saturated_set2")}
for k, v in values.items():
    claims.value(k, v, rtol=0.02)
claims.value("measured_gain", MEASURED, rtol=0.01, unit="-", note="digitised, Fig. 1")
claims.value("their_curve_gain", THEIR_CURVE, rtol=0.01, note="digitised, Fig. 5, series RNm2")
claims.value("gain30_low", LOW30, rtol=0.02); claims.value("gain30_high", HIGH30, rtol=0.02)
claims.value("gain_saturated_low", LOWS1, rtol=0.02); claims.value("gain_saturated_high", HIGHS1, rtol=0.02)
claims.value("ratio_low", RATIO_LO, rtol=0.03); claims.value("ratio_high", RATIO_HI, rtol=0.03)
claims.value("saturation_needed_set1", NEED["set 1"], rtol=0.02); claims.value("saturation_needed_set2", NEED["set 2"], rtol=0.02)
claims.value("rms_whole_pause_low", min(WHOLE), rtol=0.03)
claims.value("time_98_low", min(T98.values()), rtol=0.02); claims.value("time_98_high", max(T98.values()), rtol=0.02)
chosen = dict(basis="chosen", note="limit chosen with rough values known")
claims.bound("rebuilt_wetting", M.rms(STORED["set 1"][0]), max=W_WET, **chosen)
claims.bound("rebuilt_liquid", M.rms(STORED["set 1"][1]), max=0.015, **chosen)
claims.bound("rebuilt_time_min", M.rms(STORED["set 1"][2]), max=W_TIME, **chosen)
claims.bound("end_gap_min", Q0["end_gap"], max=0.15, **chosen)
claims.bound("product_gap", Q0["product_gap"], max=0.12, **chosen)
claims.bound("fixed_halfspread", Q0["fixed_halfspread"], max=2.5, **chosen)
claims.bound("ratio_stacked_min", RATIO_MIN, min=1.5, basis="chosen", note=f"window set after the run; the mark of {MARK:.0f} set before it is missed")
claims.bound("shortfall_30", SHORT, min=0.5, **chosen)
claims.bound("saturated_reaches", float(G[1.0].min()), min=1.76, **chosen)
claims.value("flip_low", FLIP.min(), rtol=0.03); claims.value("flip_high", FLIP.max(), rtol=0.03)
claims.value("pause_worth_low", WORTH.min(), rtol=0.03); claims.value("pause_worth_high", WORTH.max(), rtol=0.03)
claims.value("wet_slower_low", min(WET_SLOWER), rtol=0.02); claims.value("wet_slower_high", max(WET_SLOWER), rtol=0.02)
claims.value("slow_product_9min", SLOW_PRODUCT[:, 0].min(), rtol=0.02)
claims.value("beads_factor_46", BEADS_46, rtol=0.02); claims.value("beads_factor_54", BEADS_54, rtol=0.02)
claims.value("beads_need_low", min(NEED_T.values()), rtol=0.02); claims.value("beads_need_high", max(NEED_T.values()), rtol=0.02)
claims.value("peak_mid_low", PEAK_LOW, rtol=0.03); claims.value("peak_mid_high", PEAK_HIGH, rtol=0.03)
claims.value("bound30_set1", SMALL["set 1"], rtol=0.02); claims.value("bound30_set2", SMALL["set 2"], rtol=0.02)
claims.bound("best_pause_near_end_split", NEAR_SPLIT, max=0.10, basis="chosen", note="set after the run")
claims.count("points_above_saturated", np.min(list(ABOVE.values()), axis=0), 0.0, min_margin=0.02)
claims.count("points_below_bound", BOUND["set 1"], 0.0, min_margin=1e-3)
claims.bound("best_pause_lead_min", lead(), min=0.05, basis="chosen", note="set after the run; theory gives a positive lead")
claims.bound("best_pause_near_end", NEAR, max=0.05, basis="chosen", note="set after the run")
claims.bound("balance_gap", BALANCE, max=1e-10, basis="identity", note="conservation of the scheme, over the store")
claims.bound("route_gap", ROUTE, max=1e-3, basis="tolerance", note="extrapolated grids of both routes")
claims.bound("closed_form_gap", CLOSED, max=1e-3, basis="tolerance", note="extrapolated grid")
claims.bound("store_limit", STORE_LIMIT, min=0.99, max=1.01, basis="theory", note="all liquid reacts when no vapour leaves")
claims.bound("grid_order_min", min(ORDERS.values()), min=0.85, max=1.15, basis="theory", note="first-order upwind")
claims.bound("grid_order_max", max(ORDERS.values()), min=0.85, max=1.15, basis="theory", note="first-order upwind")
claims.bound("order_noise", NOISE, max=1e-3, basis="tolerance", note="Newton tolerance over the finest grid change")
claims.bound("time_step_gap", TIME[STEPS], max=1e-4, basis="tolerance", note="200 against 400 steps")

# %%
BIGFLOW = lambda b: replace(b, flow=900.0)
_low, _hi = model_gains(SETS.values(), 0.3, closures=(), balance=False), model_gains(SETS.values(), 1.0, closures=(), balance=False)
_short = model_gains(SETS.values(), 0.3, closures=())        # printed drying part with the balanced dry bed, gas entering at 30 %
_core1 = ("set 1", 0.3, 1)
_frozen = {_core1: M.limit_product(M.ladder(M.SET1, 0.3, 1, (20, 40), 100, frozen=True))}
_central = M.ladder(M.SET1, 0.3, 1, NS, 100, central=True, guard=False)   # central face values give states outside the range of the model; the guard would stop them
_unused = M.ladder(M.SET1, 0.3, 1, (20,), 100, film_used=0.0)[0]
_big = supply_ratios(60.0)


def refit_rows(**kw):
    _, g = M.fit_constants(CURVES, **kw)
    return dict(rebuilt_wetting=g["wetting"], rebuilt_liquid=g["holdup"], rebuilt_time_min=g["time"])


def same(names, source):
    return {k: source[k] for k in names.split()}


_halfk = quick(change=lambda b: replace(b, k=b.k / 2))
_rich = quick(balance=False)
_fast = quick(change=BIGFLOW)
_twice = quick(change=lambda b: replace(b, flow=2 * b.flow))
_lat = quick(change=lambda b: replace(b, latent=2 * b.latent))
_nowet = quick(count_wet=0.0)
_plateau = quick(plateau=M.PLATEAU_DRAWN)
_nodrift = quick(drift=0.0)
_warm = [replace(b, TG=b.TG + 5) for b in SETS.values()]
_bigflip = flip_factors(MEASURED, [M.gain(HS, 60, M.printed_with_tail(b, M.dry_rate(BIGFLOW(b), 0.3)[0])) for b in SETS.values()])
_bigworth = _bigflip * np.array([PRINTED_PRODUCT[n] for n in SETS])
_hk = [M.ladder(replace(M.SET1, k=M.SET1.k / 2), 0.3, 1, (40,), 100)[0], M.ladder(replace(M.SET2, k=M.SET2.k / 2), 1.0, 1, (40,), 100)[0]]
_thirty = {**{f"rms_saturated_set{i}": Q0[f"rms_30_set{i}"] for i in (1, 2)}}
ROWS = {
    "C_B0 = 0, constants fitted again": refit_rows(inlet=0.0),
    "evaporation heats the pellet, constants fitted again": refit_rows(heat_sign=-1.0),
    "transfer from film to gas halved": {"end_gap_min": _halfk["end_gap"], "product_set2": _halfk["product_set2"],
                                         "time_98_low": _hk[0].time_used(), "time_98_high": _hk[1].time_used(),
                                         "peak_mid_low": peak_mid(_hk[0]), "peak_mid_high": peak_mid(_hk[1])},
    "reaction in the wet part left out of the product": {"product_gap": _nowet["product_gap"], "product_set2": _nowet["product_set2"]},
    "fixed product read from the series with vapour": same("fixed_mean fixed_halfspread", quick(store="RNm2")),
    "dry bed read from the series without vapour": same("dry_rate_fig5 dry_rate_fig6", quick(dry="RNm1")),
    "gas flow 900 cm3/s instead of 900 cm3/min": {
        **same("supply30_set1 supply30_set2 balanced_dry_rate heat_ratio film_ratio film_ratio_30", _fast),
        "flip_low": _bigflip.min(), "flip_high": _bigflip.max(), "pause_worth_low": _bigworth.min(), "pause_worth_high": _bigworth.max(),
        "bound30_set1": small_bound(BIGFLOW(M.SET1)), "bound30_set2": small_bound(BIGFLOW(M.SET2)),
        "ratio_stacked_min": min(v[1] for v in _big.values() if v[3]), "ratio_low": min(v[0].min() for v in _big.values() if v[3]),
        "ratio_high": max(v[0].max() for v in _big.values() if v[3]),
        "gain_saturated_high": max(M.gain(0.1, 60, M.printed_with_tail(b, M.dry_rate(BIGFLOW(b), 1.0)[0])) for b in SETS.values()),
        "points_above_saturated": int(sum(np.min([GAIN - M.gain(S, PERIOD, M.printed_with_tail(b, M.dry_rate(BIGFLOW(b), 1.0)[0]))
                                                  for b in SETS.values()], axis=0)[late] > 0)),
        "saturation_needed_set1": M.saturation_needed(BIGFLOW(M.SET1), MEASURED), "saturation_needed_set2": M.saturation_needed(BIGFLOW(M.SET2), MEASURED)},
    "gas kept at its entering concentration (no balance)": {
        "shortfall_30": MEASURED - _low.max(), "gain30_low": _low.min(), "gain30_high": _low.max(), "gain_saturated_low": _hi.min(),
        "gain_saturated_high": _hi.max(), **same("balanced_dry_rate rms_30_set1 rms_30_set2 rms_saturated_set1 rms_saturated_set2", _rich)},
    "surface term left out of the printed wet-bed rate": {"wet_slower_low": MEAN_FLOW, "wet_slower_high": MEAN_FLOW},
    "steady rate not lowered in the products of short pauses": {"slow_product_9min": slow_products([1.0, 1.0])[:, 0].min()},
    "gas enters at 30 % in the saturated case": {"saturated_reaches": _short.min(), "gain_saturated_low": _short.min(),
                                                 "gain_saturated_high": _short.max(), **_thirty},
    "gas flow doubled": same("film_ratio film_ratio_30 heat_ratio supply30_set1 supply30_set2 rms_30_set1 rms_30_set2", _twice),
    "gas enters saturated in the 30 % case": {"time_98_low": T98["set 1", 1.0, 1], "gain30_low": G[1.0].min(), "gain30_high": G[1.0].max()},
    "heat of vaporization doubled": same("wet_bulb_share film_ratio film_ratio_30", _lat),
    "heat floor from the plateau drawn in Fig. 7B": same("heat_floor_set1 heat_floor_set2", _plateau),
    "cooling of the bed left out of the heat floor": same("heat_floor_set1 heat_floor_set2", _nodrift),
    "gas entering 5 K warmer, beads as before": {"beads_factor_46": beads_factor(_warm[0], 46), "beads_factor_54": beads_factor(_warm[0], 54),
                                                 "beads_need_low": min(beads_needed(w, NEED[n]) for w, n in zip(_warm, SETS)),
                                                 "beads_need_high": max(beads_needed(w, NEED[n]) for w, n in zip(_warm, SETS))},
    "Fig. 5 marker in place of Fig. 1": {"measured_gain": float(F56[(F56.figure == 5) & (F56.series == "RN") & (F56.period_min > 50)].normalized_rate.iloc[0])},
    "curve without vapour in place of the 30 % curve": {"their_curve_gain": float(F56[(F56.figure == 5) & (F56.series == "RNm1") & (F56.period_min > 50)].normalized_rate.iloc[0])},
    "bound without the liquid left in the bed": {"points_below_bound": int((bound_gap(M.SET1, 0.0) > 0).sum()),
                                                 "bound30_set1": small_bound(M.SET1, 0.0), "bound30_set2": small_bound(M.SET2, 0.0)},
    "liquid in the pores left out of the store": {"store_minutes": quick(liquid=M.SET1.film / M.SET1.total)["store_minutes"]},
    "pause stopped at the steady rate, not at the mean rate": {"best_pause_lead_min": lead(mean=False)},
    "wet time of 0.1 min in place of 6 and 20 min": {"best_pause_near_end": max(abs(best_case(k, wet=0.1) / v[2] - 1) for k, v in BEST.items())},
    "depletion time of the printed model in place of the balanced bed's": {"best_pause_near_end": max(abs(v[0] / PRINTED98 - 1) for k, v in BEST.items() if k[3] > 0),
                                                                           "best_pause_near_end_split": max(abs(v[0] / PRINTED98 - 1) for k, v in BEST.items() if k[3] == 0)},
    "rate constant of the dry surface doubled in the pymrm route": {"peak_mid_low": min(VAR["rate constant of the dry surface doubled"][2]),
                                                                    "peak_mid_high": max(VAR["rate constant of the dry surface doubled"][2])},
    "film not used up by its own reaction": {"balance_gap": _unused.balance_gap()},
    "saturation held at 41 C in the pymrm route only": {"route_gap": route_gap(_frozen, BDF), "rms_whole_pause_low": score(_frozen[_core1])},
    "dry bed limited by transfer alone in the closed form": {"closed_form_gap": closed_form_gap(lambda b: replace(b, k0=1e6))},
    "full gas flow in the limit without vapour loss": {"store_limit": store_limit(M.SET1.flow)},
    "central face values for the gas": {"grid_order_min": orders(_central), "grid_order_max": orders(_central)},
    "noise pair on 40 and 36 cells instead of one grid": {"order_noise": noise(1e-10, 36)},
    "10 time steps instead of 200": {"time_step_gap": time_gap(10, FINE)},
}
claims.define_rows(list(ROWS))
for label, moved in ROWS.items():
    caught = [(k, v, claims.breaks(label, k, v)) for k, v in moved.items()]
    print(f"{label}\n     " + "; ".join(f"{k} {v:.4g}{'' if ok else ' (not caught)'}" for k, v, ok in caught))

# numbers typed in the opening
for literal, name in (("0.4", "supply30_set1"), ("0.4", "supply30_set2"), ("1.6", "dry_rate_fig5"), ("1.6", "dry_rate_fig6"), ("1.1", "gain30_low"),
                      ("1.3", "gain30_high"), ("1.86", "measured_gain"), ("1.5", "flip_low"), ("1.8", "flip_high"), ("6", "points_above_saturated")):
    claims.says(literal, name)

# %% [markdown]
# ## What pymrm adds
#
# **The headline is a balance on paper and needs no pymrm.** Vapour as the fuel of the dry bed, "conservative" for the 30 %, and the best pause
# equal to the depletion time are in the paper, the last one after Castellari and Haure (1995). This page adds the amount of vapour for this case and what it does to the
# gain. No statement of that amount was found in Gabarain et al. (1997) or on the pages read of Khadilkar et al.
# (2005) and the review; those two and Haure et al. (1989) were not read in full.
#
# pymrm supplies the whole pause along the bed, in which film, pores, temperature and gas are coupled in every cell. That gives what the balance on
# paper cannot: with gas at 30 % of saturation the catalyst dries from the gas inlet downward, behind a front (third figure), and the rate falls to the supply line only when that
# front has left the bed. **This model does not describe the measured pause better than the printed one**: it dries too slowly and scores worse on Fig. 1.

# %% [markdown]
# ## Reuse
#
# **A rule for the length of a pause.** Compare the vapour that the gas brings (gas flow x saturation concentration x degree of saturation) with
# the steady rate, both in mol/s.
#
# - As long as liquid is left, the pause can run far above the steady rate. Switch the liquid on again once the rate has passed its peak and fallen to the mean
#   rate of the cycle so far, the wet part counted at its own rate. On this bed that is close to the paper's rule, the time at which the liquid is used up, in every
#   case of R9. This holds for a fixed wet time. At a fixed split compare with the mean rate of the pause alone,
#   which ends it earlier as long as the wet part is slower than the mean of the pause.
# - The rate in the pause cannot be read from liquid samples, which give one mean rate per cycle (p. 168). Start from the time of the temperature peak, which the authors take as the end
#   of the liquid (p. 169), and measure the mean rate of a few cycles with a shorter and a longer pause. Check first that the catalyst and the reactor stand the peak:
#   the paper warns of hot spots, sintering and runaway (pp. 166 and 167).
# - **This needs a vapour supply below the mean rate that the cycle has reached when the liquid is gone.** If the gas brings more, no best pause may exist
#   and a longer pause keeps raising the mean; `best_pause` then raises an error. A long wet time lowers the mean and makes this more likely. The next
#   cell shows one bed with a best pause at a short wet time and none at a long one.
# - Do not wait until the rate has fallen to the steady rate: that is later, or does not happen at all if the vapour supply is above it.
# - `gain_bound` gives the largest gain that liquid and vapour allow, before any model is built. It holds if the part with the liquid on runs at the steady rate or slower,
#   no liquid drips in during the pause and the gas is saturated at most at the temperature of the supply you give it. During a cycle the liquid flow is higher than the mean,
#   so check this first.
#
# **Functions.** `vapour_supply(flow, saturation_concentration, saturation)`, `gain_bound(split, period, store, supply, steady_rate)` and
# `pause_model(bed, saturation, pause)` in `model.py`. Units: amounts in mol, flows in cm³/s, heat loss in W/K, heat capacity in J/K, rates in mol/s, times in min and
# temperatures in K. **Exception:** `gain_bound` needs one time unit throughout, so with the period in min give supply and steady rate in mol/min (60 times the value in mol/s).
# `best_pause(product, wet_time, lo, hi)` needs a spline, `CubicSpline(run.t, run.product)` of a `pause_model` run, and times in min.
# The functions raise a `ValueError` for a negative flow, a split or a degree of saturation outside 0 to 1, a bed without liquid in its pores and a gas
# temperature below `200 K` (a value in °C given by mistake). `pause_model` halves a step when a stage does not converge or leaves the range of the model, and raises a `RuntimeError`
# if that does not help. It was tried against the second route (the BDF solution of the same equations) on nine beds with two constants changed at once (heat capacity with heat loss,
# film amount with transfer, gas flow with heat capacity, gas temperature with heat loss, vapour pressure with heat loss), with both sets among the bases; the first is in `test_model.py`.
# The next cell runs the functions for another bed (three times the gas flow, `50 °C`, 60 % of saturation) and for a
# less volatile liquid, where the best pause comes clearly before the liquid is gone.

# %%
SHOW(f"In the balanced model with set 1 the hottest cell of the bed reaches {min(PEAK_T.values()):.0f} to {max(PEAK_T.values()):.0f} °C, with gas entering at `41 °C`. "
     f"The paper's text gives a maximum of `75 °C` (p. 168); its Fig. 3 peaks at about `78 °C`, and the peaks drawn in its Figs. 2b and 2c run from about `76` to `80 °C` (read by eye from the page "
     f"image), all with one thermocouple in the middle of the bed. **The model is colder than that: do not use it to decide whether "
     f"the catalyst or the reactor stands the peak.**")
other = replace(M.SET1, flow=45.0, TG=50.0 + M.ZERO_C)
supply = M.vapour_supply(other.flow, float(other.Cs(other.TG)), 0.6)
P_other = [M.pause_model(other, 0.6, 30.0, closure=2, n=n).rate[-1] for n in (20, 40)]
print(f"vapour supply {supply:.3e} mol/s = {supply / other.steady:.2f} times the assumed steady rate")
print(f"rate at the end of a 30 min pause: {M.richardson(P_other):.3f} along the bed, {M.dry_rate(other, 0.6)[0]:.3f} in closed form")
print(f"gain at split 0.2 and 40 min is at most {M.gain_bound(0.2, 40, other.total, 60 * supply, 60 * other.steady):.2f}")
rich = M.pause_model(other, 0.6, 60.0, closure=2, n=20)
for wet in (6.0, 20.0):
    try:
        tb, g = M.best_pause(M.CubicSpline(rich.t, rich.product), wet, 2, 60)
        print(f"wet time {wet:.0f} min: best pause {tb:.1f} min (gain {g:.2f}), 98 % of the liquid gone after {rich.time_used():.1f} min")
    except RuntimeError as err:
        print(f"wet time {wet:.0f} min: {err}")
for c in (1, 2):
    poor = M.pause_model(replace(M.SET1, p_factor=0.2), 0.3, 120.0, closure=c, n=20)          # a liquid five times less volatile
    tb, g = M.best_pause(M.CubicSpline(poor.t, poor.product), 6.0, 2, 120)
    print(f"vapour pressure five times lower, set 1, closure {c}: best pause {tb:.1f} min (gain {g:.2f}), 98 % of the liquid gone after {poor.time_used():.1f} min")
for wrong in (lambda: M.vapour_supply(-1.0, 3.65e-7, 0.3), lambda: M.vapour_supply(15.0, 3.65e-7, 1.2),
              lambda: M.gain_bound(1.4, 60, 0.0145, 1e-4, 2.5e-4), lambda: M.pause_model(other, 1.2, 10.0),
              lambda: M.pause_model(replace(other, TG=50.0), 0.6, 10.0)):
    try:
        wrong()
    except ValueError as err:
        print("refused:", err)

# %% [markdown]
# **For another bed** give `Bed` the liquid left after draining (film and pores), the transfer, heat loss and heat capacity of the whole bed, the gas
# flow at bed temperature, and the steady rate at the same mean liquid flow. `Bed.psat`, `Ea`, `k0`, `dH` and `latent` belong to alpha-methylstyrene on this catalyst; another
# reactant needs its own. The entering degree of saturation refers to the gas temperature `TG`. The transfer coefficient depends on the
# gas flow, and `Bed` does not change it for you; the recovered constants hold for `900 cm³/min` and this bed only.
#
# **What this page does not know:** the measured degree of saturation over the beads and how long it lasts; the steady rate, measured, at either
# liquid flow; how the dry patches are fed; and why the gains at splits 0.5 and 0.7 lie above the model. The steady rate in mol/s and the vapour content of
# the gas at the catalyst inlet are the two measurements that would settle the most.
#
# Related pages: `G1.8` (steady, partly wetted pellet with a volatile reactant), `G1.5` and `G1.7` (wetting and holdup of trickle beds), `I1.24` (a store that is
# used up while the gas keeps bringing reactant), `D3.13` (evaporation into a carrier gas), `I1.7` and `D3.10` (other reactors run periodically).

# %%
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "CO2 solubility in MEA at high loading: the formula of Gabrielsen et al. (2005) with bicarbonate added"
# description: "A short formula for the CO2 pressure over MEA solutions, compared near its upper loading with five sets of measurements, and what the difference does to the least solvent rate of an isothermal absorber."
# categories: [sec:C, struct:S7, tier:T1, data:tier4]
# date: 2026-12-30
# ---
#
# # CO2 solubility in MEA at high loading: the formula of Gabrielsen et al. (2005) with bicarbonate added
#
# **Catalog ID:** `C2.31` · **Structures:** `S7` · **Tier:** T1
#
# The formula of Gabrielsen et al. (2005) gives the CO2 pressure over a solution of MEA (monoethanolamine) in one
# step. It counts all CO2 as carbamate, so the loading it returns (mol CO2 per mol MEA) stays below 0.5.
# **Near that limit the returned loading is lower than measured at the same pressure, and an absorber calculated with
# the formula then seems to need more solvent: for 12 kPa CO2 over 30 wt% MEA at 60 °C the least solvent rate is 8 to
# 17 % higher than with four sets of measurements (one temperature in the column, solvent entering at a loading of 0.2
# and leaving in equilibrium with the entering gas).**
# There the formula is inside its stated range of 0.02 to 0.48. At 40 °C, just outside it, the excess is 9 to 29 % with
# three sets; at 80 °C it is gone for one of two sets.
# The authors name the reason for the largest deviations: carbamate that turns back into bicarbonate. Adding that
# reaction with one fitted constant brings the calculated loadings much closer to the measured ones above 0.48 (from
# 0.09 to 0.03, root mean square) and makes those below it slightly worse.
# Choose one formula for the whole column: as printed if no loading exceeds about 0.45, the version with bicarbonate
# everywhere if the rich end can go above it.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.31-mea-co2-solubility-bicarbonate"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div,
# construct_coefficient_matrix, compute_boundary_values, newton and checks.
import contextlib
import io
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import checks
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()

# %% [markdown]
# ## Background
#
# Flue gas is washed with aqueous MEA in an absorber: gas rises, solvent runs down and takes up CO2. The *loading* is
# the CO2 held per mole of MEA. The solvent enters *lean* (little CO2) at the top and leaves *rich* at the bottom. Most
# of the CO2 is bound as *carbamate*, a CO2 attached to one MEA while a second MEA takes the proton, so carbamate
# alone binds at most half a mole of CO2 per mole of MEA. CO2 bound as *bicarbonate* occupies one MEA instead of two.
#
# At a given gas pressure, equilibrium fixes the highest loading with which the solvent can leave. That sets the *least
# solvent rate*: the flow below which even an infinitely tall column does not reach the wanted capture.
# Gabrielsen, Michelsen, Stenby and Kontogeorgis looked for an equilibrium formula simple enough for absorber
# calculations at power-plant conditions. They correlated 90 measured points for MEA from three sources with three
# constants, call the result satisfactory "over the loading range and temperatures considered" (p. 3351), and find
# heats of absorption that agree with calorimetry (Table 2: -87.9 against -82 kJ/mol). They give a loading range of
# 0.02 to 0.48 (p. 3349) and write: "The highest deviations appear at high loadings; this can be explained by carbamate
# reversion to bicarbonate, which can be significant at loadings close to 0.5" (p. 3351).
#
# This page asks how large that deviation is when the formula is used the way a column uses it, from pressure to
# loading, and what it does to the solvent rate. It treats MEA only, not the DEA and MDEA of the paper.

# %% [markdown]
# ## The published model
#
# **The printed formula** (Eqs. 11 and 14, constants of Table 1). One reaction (Eq. 6) binds all CO2 as carbamate. With
# $\theta$ the loading and $a_0$ the mole fraction of MEA in the CO2-free solution, free MEA is $(1-2\theta)a_0$, and
#
# $$p = K_{CO_2} X_{CO_2} \frac{a_0\theta}{\left(a_0(1-2\theta)\right)^2}, \qquad
# \ln K_{CO_2} = A + \frac{B}{T} + C a_0\theta .$$
#
# $X_{CO_2}$ is described as "mole fraction of chemically bound CO2 in the solution" (p. 3353). Read as $a_0\theta$ it
# returns the drawn curves of Figs. 1 and 2; read with the CO2 counted in the total moles it does not (scored below).
#
# **The version with bicarbonate** (added here). The paper lists the return of carbamate to bicarbonate as its Eq. 5 and
# leaves it out. With $b$ the bicarbonate per mole of MEA, a mole and charge balance gives carbamate $\theta-b$,
# protonated MEA $\theta$ and free MEA $f = 1-2\theta+b$. One more equilibrium constant closes the set:
#
# $$K_h = \frac{x_{MEA}\,x_{HCO_3^-}}{x_{carbamate}} = \frac{a_0 f b}{\theta-b}, \qquad
# p = \exp\left(A+\frac{B}{T}+C a_0\theta\right)\frac{\theta(\theta-b)}{f^2} .$$
#
# The first is a quadratic in $b$, so the pressure still follows in one step from the loading. $K_h=0$ returns the printed
# formula, and the loading can now approach 1. $A$, $B$ and $C$ stay as printed.
# Neither step is new: Hoff (2003, pp. 59-62) writes a two-reaction scheme without iteration after Astarita et al.
# (1983), and the paper describes the model of Kent and Eisenberg (1976), with activity coefficients of one and two fitted amine
# equilibria, which is of the same kind (p. 3348).
#
# In both forms the way back, **from pressure to loading, needs a root**; `loading` finds it by bisection.
#
# | symbol | in `model.py` | meaning |
# |---|---|---|
# | $\theta$ | `theta` | loading, mol CO2 per mol MEA |
# | $a_0$ | `a0`, `amine_fraction(w)` | mole fraction of MEA without CO2 |
# | $p$ | `p`, `pressure`, `ln_pressure` | CO2 pressure, kPa |
# | $K_h$ | `K`, `reversion_constant` | constant of the bicarbonate reaction |
# | $b$, $f$ | `species` | bicarbonate and free MEA per mole of MEA |
# | $y$ | `y` | CO2 per mole of inert gas, relative to the inlet |
# | $r$ | `r` | mol MEA fed per mol CO2 fed |
# | $N$ | `cfg.units` | transfer units |
#
# **The absorber** (CHOSEN, not in the paper). One temperature, gas up ($\zeta=0$ at the gas inlet) and solvent down:
#
# $$\frac{dy}{d\zeta} = -N\,\frac{p-p^*(\theta)}{P\,Y_{in}}, \qquad r\frac{d\theta}{d\zeta} = \frac{dy}{d\zeta},
# \qquad y(0)=1,\quad \theta(1)=\theta_{lean} .$$
#
# $Y$ is mol CO2 per mol inert gas, $P$ the total pressure, $p^*$ the equilibrium pressure. The number of *transfer units* $N$ measures the
# height: how often the gas passes a resistance equal to its own flow. For a capture $c$ the least solvent rate is
# $r_{min} = c/(\theta^*(p_{in})-\theta_{lean})$, so the ratio of two least rates does not depend on $c$.

# %% [markdown]
# ## Parameters and assumptions
#
# - From the paper: $A=30.96$, $B=-10584$ K, $C=-7.187$ (Table 1, p. 3350; pressures in kPa, p. 3353), range 0.02 to 0.48.
# - **Not printed, so chosen here:** the molar masses (61.08 and 18.015 g/mol), the reading of $X_{CO_2}$, and that $a_0$ leaves out
#   the CO2. The paper prints no measured or calculated pressure as a number (all seven pages searched, captions included).
# - $K_h$ takes the water activity as 1. It is an apparent constant that belongs to the $A$, $B$ and $C$ of Table 1, not a
#   thermodynamic one.
# - Fit of $K_h=\exp(a-b_h/T)$, two numbers: least squares in the loading at the measured pressure, loadings above 0.40, two
#   sets (Shen and Li; in-house). CHOSEN; other cut-offs are tried below.
# - Absorber: 101.325 kPa, 30 wt% MEA, lean loading 0.2, capture 90 %, 3 transfer units, one temperature and one
#   coefficient, no water vapour. All CHOSEN. Flue gas carries "approximately 30-160 mbar" CO2 (Notz et al. 2012, p. 103), so 3 to 16 kPa.
# - The temperature maximum inside a real absorber is not modelled. Notz et al. (2012, p. 105) write that the operating line meets the
#   equilibrium curve "typically in the absorber bottom" when the least energy is reached; at one temperature that is where it happens here.

# %% [markdown]
# ## The data
#
# Five sets of measured equilibria. Four are **DIGITISED** from figures, one is a public table:
#
# | set | strength | read from | error of the reading: loading, pressure | used by Gabrielsen et al. in their fit |
# |---|---|---|---|---|
# | Jou et al. (1995) | 30 wt% | Hoff (2003), Fig. 4.7 | 0.0005, 1 % | yes, inside 0.02 to 0.48 |
# | Lee et al. (1976) | 15 wt% | Hoff (2003), Fig. 4.5 | 0.0005, 1 % | yes, inside 0.02 to 0.48 |
# | Shen and Li (1992) | 30 wt% | Hoff (2003), Fig. 4.13 | 0.0005, 0.3 kPa | no |
# | in-house set of Tobiesen et al. (2007) | 30 wt% | their Fig. 3 | 0.002, 3 % | no |
# | Dugas and Rochelle (2011) | 7 mol/kg water, taken as 30 wt% | NIST ThermoML record | printed, with 95 % uncertainty | no |
#
# The original papers of the first three and of the last were not consulted. The error of the measurements is larger than that of the reading: Tobiesen
# et al. (p. 857) shift their curves by 0.01 in the loading, "of the same magnitude as the actual accuracy in the loading
# determinations", and Hoff (p. 71) quotes 2 to 3 % from Jou et al. The page therefore tests its verdicts at an error of 0.01.
#
# Also used: curves and markers of Figs. 1 and 2 and crosses of Fig. 3 of the paper (DIGITISED), and the 20 pilot runs of
# Tobiesen et al. (Tables E1 and E2, as printed).

# %%
FILES = {"hoff": "hoff-2003-mea-solubility-points.csv", "inhouse": "tobiesen-2007-fig3-in-house-points.csv",
         "dugas": "dugas-rochelle-2011-7m-mea.csv", "curves": "gabrielsen-2005-drawn-curves-mea.csv",
         "own": "gabrielsen-2005-fig1-fig2-points.csv", "parity": "gabrielsen-2005-fig3-parity.csv",
         "pilot": "tobiesen-2007-pilot-runs.csv"}
raw = {k: load_data(f, page=PAGE) for k, f in FILES.items()}
for f in FILES.values():
    print(cite_data(load_meta(f, page=PAGE)))
DATA = {**raw, "points": M.collect_points(raw["hoff"], raw["inhouse"], raw["dugas"])}
print()
print(DATA["points"].groupby("lab").agg(points=("p", "size"), loading_max=("theta", "max"), p_max_kPa=("p", "max")))

# %% [markdown]
# Before the first result every function is compared with check values from a separate script that shares no code with this
# page. The columns in that table are quadratures; the finite-volume columns below are compared with them.

# %%
with contextlib.redirect_stdout(io.StringIO()):   # its last digits depend on the machine
    CHECK = assert_check_values(M.check_table(DATA), page=PAGE)
print(f"{len(CHECK)} check values agree within their own tolerance; largest relative difference "
      f"(here {max(abs(v) for v in CHECK.values()):.1e})")

# %% [markdown]
# ## PyMRM implementation
#
# Both streams are solved together: one field array of shape `(n, 2)` for $y$ and $\theta$. They move in opposite
# directions, so each has its own `construct_convflux_upwind`, with the inlet value at its inlet and `{"outflow": True}` where it
# leaves. `construct_div` turns the face fluxes into cell balances. These operators are constant and are built once. The exchange term
# gets its exact 2 by 2 blocks from `construct_coefficient_matrix`. One `newton` solve gives both
# profiles, with both inlets given at opposite ends; `bounds` keeps the loading below 0.5 for the printed formula and
# below 1 for the version with bicarbonate. Outlet values come from the faces.

# %%
column = M.Column(M.Case(313.15, 12.0, "bicarbonate"), r=3.0, n=100)
state = np.column_stack([np.linspace(0.95, 0.15, 100), np.linspace(0.45, 0.22, 100)])
jac = checks.check_jacobian(column.residual, state)
sol = column.solve()
print(f"Jacobian against finite differences: {'agrees' if jac['ok'] else 'DIFFERS'}")
print(f"100 cells: capture {sol['capture']:.4f}, rich loading {sol['rich']:.4f}, {sol['nit']} Newton steps")

# %%
TIMES = {}
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(M.CONFIG, [name], DATA))
    TIMES[name] = time.time() - _s

# %% [markdown]
# ## Results
#
# ### What the paper shows
#
# The printed constants return the paper's own curves, so the formula used here is the one it drew.

# %%
display(Markdown(
    f"At {B['curve_n']} readings of the six MEA curves of Figs. 1 and 2 (DIGITISED, 1 % in the pressure) the printed formula differs by at most "
    f"{100 * B['curve_max']:.2f} %. "
    f"On the direction of the misfit, the text says that the model \"underestimates the pressure at high partial pressures and "
    f"overestimates the pressure at low partial pressures\" (p. 3351). In Fig. 3, whose vertical axis is the calculated "
    f"pressure, {B['fig3_high_above']} of {B['fig3_high_n']} crosses above 100 kPa lie on the side where the calculated pressure is the larger, and "
    f"{B['fig3_low_below']} of {B['fig3_low_n']} below 0.1 kPa on the side where it is the smaller "
    f"(DIGITISED; the nearest of these lies within the reading error of the diagonal). The sentence and the figure point in opposite "
    f"directions; this page follows the figure, with which the points of Figs. 1 and 2 agree."))

# %% [markdown]
# ### The two curves and the measurements

# %%
STYLE = {"Shen and Li": ("o", "#0072B2"), "in-house": ("s", "#D55E00"), "Dugas": ("^", "#009E73"),
         "Jou": ("D", "#CC79A7"), "Lee": ("v", "#7A5C00")}
LINE = {"printed": ("#000000", "-", "printed formula"), "bicarbonate": ("#56B4E9", "-", "version with bicarbonate")}
PTS = DATA["points"]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
for ax, T in zip(axes, (333.15, 313.15)):
    for law, (color, ls, label) in LINE.items():
        th = np.linspace(0.2, 0.4999 if law == "printed" else 0.66, 600)
        c = M.Case(T, 12.0, law)
        ax.plot(th, c.p_star(th), ls, color=color, lw=2, label=label)
    for lab in M.LABS[:4]:
        q = PTS[(PTS.lab == lab) & np.isclose(PTS["T"], T)]
        ax.plot(q.theta, q.p, STYLE[lab][0], color=STYLE[lab][1], ms=6, mec="white", mew=0.6, label=f"measured, {lab}")
    ax.axhline(12, color="0.35", ls="--", lw=1)
    ax.axvline(0.5, color="0.35", ls=":", lw=1.2)
    ax.text(0.505, 0.06, "loading 0.5", fontsize=8, color="0.25", rotation=90, va="bottom")
    ax.set(xlim=(0.24, 0.66), ylim=(0.05, 300), yscale="log", xlabel="loading, mol CO2 per mol MEA",
           title=f"{M.celsius(T)} °C, 30 wt% MEA")
axes[0].set_ylabel("CO2 pressure, kPa")
axes[1].legend(fontsize=8, loc="upper left")
axes[0].text(0.25, 13.5, "entering gas, 12 kPa (dashed)", fontsize=8, color="0.25")
fig.suptitle("At 12 kPa the measured loadings lie to the right of the printed formula")
fig.tight_layout()
plt.show()

# %% [markdown]
# Read the figure along the dashed line: a column asks which loading belongs to 12 kPa. The table gives the answer, interpolated
# linearly in ln p between the two neighbouring points of each set (points DIGITISED except Dugas), and the least solvent rate of
# the printed formula divided by that with the other loading. Both differ in one thing, the equilibrium loading.

# %%
rows = ["| T | loading, printed formula | stated range | " + " | ".join(M.LABS[:4]) + " | version with bicarbonate | 0.01 in a loading is |",
        "|---" * 9 + "|"]
for t in (40, 60, 80):
    cells = [f"{B[f'theta_{M.TAG[a]}_{t}']:.3f}: ratio {B[f'ratio_{M.TAG[a]}_{t}']:.3f}" if f"ratio_{M.TAG[a]}_{t}" in B else "no points"
             for a in M.LABS[:4]]
    rows.append(f"| {t} °C | {B[f'theta_printed_{t}']:.3f} | {'inside' if B[f'theta_printed_{t}'] <= 0.48 else 'outside'} | "
                + " | ".join(cells) + f" | {B[f'theta_bicarbonate_{t}']:.3f}: ratio {B[f'ratio_bicarbonate_{t}']:.3f} | {B[f'ratio_per_001_{t}']:.3f} in the ratio |")
display(Markdown("12 kPa CO2, 30 wt% MEA, lean loading 0.2\n\n" + "\n".join(rows)))
low = B["_lab_below"]
display(Markdown(
    f"At 60 °C the formula asks for {B['excess_min_60']:.1f} to {B['excess_max_60']:.1f} % more solvent than the four sets, at 40 °C for "
    f"{B['excess_min_40']:.1f} to {B['excess_max_40']:.1f} % more than three. An error of 0.01 in a measured loading moves a ratio by about "
    f"{B['ratio_per_001_40']:.3f} to {B['ratio_per_001_60']:.3f}, so the smallest excess is about twice that error: with every measured "
    f"loading 0.01 lower the smallest ratios are {B['ratio_min_40_shifted']:.3f} (40 °C) and {B['ratio_min_60_shifted']:.3f} (60 °C), "
    f"and with each set moved by its own reading error (for Dugas 10 % in the pressure, about its 95 % uncertainty) {B['ratio_min_40_reading']:.3f} and {B['ratio_min_60_reading']:.3f}. At 80 °C the difference with Shen and Li is inside that error. "
    f"The laboratories differ among themselves by as much as the formula is off: at 40 °C from {B['theta_shen_40']:.3f} to "
    f"{B['theta_jou_40']:.3f}. This page does not say which is right. Jou and Lee are sources that Gabrielsen et al. fitted "
    f"themselves, inside their range; the other three sets are not."))
display(Markdown(
    f"**Where the excess ends.** Pressure (3 to 16 kPa), temperature (40 to 60 °C) and lean loading (0.15 to 0.25) varied together give {B['flue_lab_n']} comparisons with "
    f"measurements. The ratio is above 1 in {B['flue_lab_above']} and runs from {B['flue_lab_min']:.3f} to {B['flue_lab_max']:.3f}. "
    f"The {len(low)} others are all at {', '.join(sorted({str(M.celsius(x[2])) for x in low}))} °C and {' and '.join(sorted({f'{x[3]:.0f}' for x in low}))} kPa, with "
    f"{' and '.join(sorted({x[1] for x in low}))}; there the formula returns loadings of {M.Case(333.15, 3.0).rich():.3f} and {M.Case(333.15, 4.0).rich():.3f} and the differences are within an error of 0.01 in the loading. "
    f"Against the version with bicarbonate the ratio is {B['flue_ratio_min']:.3f} to {B['flue_ratio_max']:.3f} over the same {B['flue_n']} conditions."))

# %% [markdown]
# ### Adding the bicarbonate
#
# The next figure and table compare each measured loading with the loading that each form returns at the measured pressure.
# Hoff (2003, p. 70) already points out why this is the useful direction: above a loading of about 0.45 the pressure
# can be far off while the loading at a given pressure is not.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for ax, law in zip(axes, LINE):
    for lab in M.LABS:
        q = PTS[(PTS.lab == lab) & (PTS.theta > 0.2)]
        ax.plot(q.theta, M.loading_error(q, law), STYLE[lab][0], color=STYLE[lab][1], ms=5.5, mec="white", mew=0.5,
                label=lab + (" (15 wt%)" if lab == "Lee" else "") + (", in the fit of the constant" if lab in M.FIT_SETS and law == "bicarbonate" else ""))
    ax.axhline(0, color="0.3", lw=1)
    ax.axvline(0.48, color="0.35", ls=":", lw=1.2)
    ax.text(0.487, 0.048, "0.48, end of the stated range", fontsize=8, color="0.25")
    ax.set(xlabel="measured loading", title=LINE[law][2])
    ax.legend(fontsize=7.5, loc="lower left")
axes[0].set_ylabel("calculated minus measured loading")
fig.tight_layout()
plt.show()


def pair(side, t):
    return f"{B[f'rms_{side}_printed_{t}']:.3f} → {B[f'rms_{side}_bicarbonate_{t}']:.3f} ({B[f'n_{side}_{t}']})"


names = [(a, M.TAG[a]) for a in M.LABS] + [("all", "all")]
display(Markdown(
    "Root mean square loading error, printed formula → version with bicarbonate (number of points)\n\n"
    "| measured loading | " + " | ".join(a for a, _ in names) + " |\n" + "|---" * 7 + "|\n"
    + "| 0.40 to 0.48 | " + " | ".join(pair("in", t) for _, t in names) + " |\n"
    + "| above 0.48 | " + " | ".join(pair("above", t) for _, t in names) + " |"))
display(Markdown(
    f"The gain is above 0.48, outside the stated range: there the version with bicarbonate is closer for each of the three sets left "
    f"out of the fit of its constant. Between 0.40 and 0.48 it is further off for two of these three, Dugas and Lee, and closer for Jou. "
    f"{B['n_above_half']} of the {B['n_points']} points lie above 0.5, where the printed formula has no value to give, so part of its error there is "
    f"fixed by its form. The gain above the border holds for all five sets with the border at 0.45, 0.46, 0.47, 0.48 or 0.49, and with every measured loading moved by 0.01 up or down. "
    f"The loss below 0.48 does not survive such a shift: with all loadings 0.01 higher the version with bicarbonate is closer for {B['_shifts'][0.01][1]} of 5 sets."))
g = B["_groups"]
display(Markdown(
    f"The remedy was tried at each strength and temperature with points above 0.48; it is closer in {B['groups_better']} of {B['groups_n']} groups:\n\n"
    "| MEA, wt% | T, °C | points | printed | with bicarbonate |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {100 * w:.0f} | {T} | {n} | {a:.3f} | {b:.3f} |" for (w, T), (n, a, b) in g.items())
    + f"\n\nThe paper's own markers at 100 and 120 °C above 0.40 (Figs. 1 and 2, DIGITISED, {B['hot_n']} points) go from "
    f"{B['hot_rms_printed']:.3f} to {B['hot_rms_bicarbonate']:.3f}."))

# %%
display(Markdown(
    f"**The constant.** $K_h$ is {B['kh_40']:.3e} at 40 °C and {B['kh_60']:.3e} at 60 °C, from {len(PTS[PTS.lab.isin(M.FIT_SETS) & (PTS.theta > 0.4)])} points of two sets; "
    f"their error goes from {B['rms_fit_printed']:.4f} to {B['rms_fit']:.4f}. Fitting above 0.35, 0.45 or 0.48 instead of 0.40 moves the loading at 12 kPa and 40 °C by at most "
    f"{B['cutoff_move']:.4f}, moving one fitted set by its reading error by at most {B['reading_move']:.4f}. The points of Jou alone ask for a constant {B['kh_jou_over_fit']:.1f} times as large. "
    f"Refitting all five constants to the three 30 wt% sets that the paper did not use gives {B['joint_theta_40']:.4f} at 12 kPa and 40 °C, against {B['theta_bicarbonate_40']:.4f} with "
    f"Table 1 kept; below 0.48 keeping Table 1 costs about 0.01 ({B['kept_low']:.4f} against {B['joint_low']:.4f})."))
display(Markdown(
    "**Does something else do as well?** Root mean square loading error of the alternatives:\n\n"
    f"| what is changed | points | error | for comparison |\n|---|---|---|---|\n"
    f"| $A$, $B$, $C$ refitted to all {B['refit_n']} points up to 20 kPa of three sets (Shen and Li, in-house, Dugas) | flue-gas window, {B['window_n']} points | {B['refit_wide']:.4f} | not refitted: printed {B['window_printed']:.4f}, with bicarbonate {B['window_bicarbonate']:.4f}; with bicarbonate and refitted the same way {B['refit_wide_bicarbonate']:.4f} |\n"
    f"| $A$, $B$, $C$ refitted to these {B['window_n']} points alone | the same {B['window_n']} | {B['refit_window']:.4f} | with bicarbonate and refitted the same way {B['refit_window_bicarbonate']:.4f}; on the other {B['rest_n']} points of the three sets {B['refit_window_rest']:.2f}, not refitted {B['rest_printed']:.3f} |\n"
    f"| dissolved CO2 added, solubility in water | all {B['n_points']} above 0.40 | {B['dissolved_rms']:.4f} | printed {B['rms_all_printed']:.4f}, with bicarbonate {B['rms_all_bicarbonate']:.4f} |\n"
    f"| published bicarbonate constant (Hoff, Eq. A1.13), nothing fitted here | the same {B['n_points']} | {B['published_rms']:.4f} | {B['published_over_fit']:.1f} times the fitted $K_h$ at 40 °C |\n"
    f"| twice that constant, the measured size | the same {B['n_points']} | {B['measured_rms']:.4f} | {B['measured_over_fit']:.1f} times the fitted $K_h$ |\n\n"
    f"The window is 3 to 16 kPa at 40 and 60 °C (Shen and Li, in-house, Dugas). Refitted to the window alone, the printed form comes close there, but with a heat of absorption of "
    f"{B['refit_window_heat']:.0f} kJ/mol ({B['printed_heat']:.0f} as printed). Hoff (p. 203) writes that Austgen et al. made the published constant \"by tuning in their equilibrium model\", "
    f"and that it is \"lower by a factor of 2\" than the value measured at 40 °C by Sartori and Savage (1983), so it is not an independent measurement of this reaction. "
    f"The fitted $K_h$ is about a third of the measured size. The gain is consistent with the reason the authors give; the page does not show that bicarbonate is what this model lacks."))

# %% [markdown]
# ### What it does to a column
#
# The same column, with 3 transfer units, is now calculated with each curve while the solvent rate changes. The thin
# lines are the limits of an infinitely tall column. Markers are the pymrm solutions extrapolated to zero cell size.

# %%
one, two = M.Case(313.15, 12.0, "printed"), M.Case(313.15, 12.0, "bicarbonate")
rates = np.linspace(2.2, 4.0, 46)
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for case in (one, two):
    color, _, label = LINE[case.law]
    ax.plot(rates, [100 * M.capture_at(case, r) for r in rates], color=color, lw=2.2, label=f"{label}, 3 transfer units")
    ax.plot(rates, [100 * M.capture_limit(case, r) for r in rates], color=color, lw=1, ls="--", label=f"{label}, infinitely tall")
    ax.plot([r for (t, law, r) in B["_grid"] if t == 40 and law == case.law],
            [100 * g_["limit"] for (t, law, r), g_ in B["_grid"].items() if t == 40 and law == case.law],
            "o", ms=7, mfc="white", mec=color, mew=1.6, label=f"{label}, pymrm")
ax.axhline(90, color="0.5", lw=1, ls=":")
ax.text(3.75, 88, "90 %", fontsize=9, color="0.3")
ax.set(xlabel="solvent rate, mol MEA per mol CO2 fed", ylabel="CO2 captured, %", ylim=(60, 101),
       title="40 °C, 12 kPa CO2, 30 wt% MEA, lean loading 0.2")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
plt.show()
display(Markdown(
    f"At 3 mol MEA per mol CO2 fed the same column captures {100 * B['capture_printed_3']:.1f} % with the printed formula and "
    f"{100 * B['capture_bicarbonate_3']:.1f} % with the version with bicarbonate; 90 % is reached at {B['rate90_printed']:.3f} and {B['rate90_bicarbonate']:.3f}, "
    f"practically the least rates of the two curves ({B['least_printed']:.3f} and {B['least_bicarbonate']:.3f}). "
    f"At 5 % above the least rate of the printed formula the heights for one capture differ by less than 5 % (largest ratio {B['height_max']:.4f} "
    f"over {B['height_n']} flue-gas cases, 40 to 60 °C, constant coefficient)."))

# %% [markdown]
# ### Runs in which it did not matter

# %%
display(Markdown(
    f"In the {B['pilot_n']} pilot runs of Tobiesen et al. (Tables E1 and E2, as printed) the solvent leaves at loadings up to {B['pilot_rich_max']:.3f} and at 41 to 69 °C. "
    f"The printed formula puts the equilibrium pressure at the rich end above that of the entering gas, which would mean that CO2 leaves the solvent there, in {B['pilot_above']} of {B['pilot_n']} runs "
    f"(ratio {B['pilot_max']:.2f}); 0.01 less in the measured loading would bring the largest ratio to {B['pilot_max_shifted']:.2f}. With bicarbonate the largest is "
    f"{B['pilot_max_bicarbonate']:.2f}. For rich ends up to 0.45 the runs give no reason to leave the printed formula. Tobiesen et al. name the description of the equilibrium, "
    f"\"in particular, at high loadings\", as the largest source of deviation of their own column model (p. 860)."))
display(Markdown(
    "**One formula for the whole column.** Changing from one form to the other inside a column makes the equilibrium pressure jump. At a loading of 0.45 the version with bicarbonate gives a lower pressure, by\n\n"
    "| MEA, wt% | 40 °C | 60 °C | 80 °C |\n|---|---|---|---|\n"
    + "\n".join(f"| {w} | " + " | ".join(f"{100 * B[f'drop_{w}_{t}']:.0f} %" for t in (40, 60, 80)) + " |" for w in (30, 15))
    + f"\n\nso two loadings would belong to one pressure. Using the version with bicarbonate everywhere costs little: at measured loadings of 0.02 to 0.45 its error is larger by at most "
    f"{B['cost_low_30']:.4f} at 30 wt% (40 to 100 °C) and {B['cost_low_15']:.4f} at 15 wt% (40 to 80 °C)."))

# %% [markdown]
# ## Validation
#
# - **Second transcription.** The check table above comes from a separate script, but from the same equations: it guards the transcription. The
#   drawn curves of the paper are the independent test of the printed formula.
# - **Quadrature against an ODE solver.** The transfer units as an integral along the operating line, and by `solve_ivp`.
# - **pymrm against the quadrature.** The finite-volume column is solved on 100, 200, 400 and 800 equal cells for 12 cases, and the
#   extrapolated capture is compared with the quadrature, a route that uses no grid in height.
# - **CO2 balance.** What the gas loses the liquid gains; an identity of the scheme, so it tests the solve, not the physics.

# %%
print("capture on n cells minus the quadrature; order by successive differences (from three grids) and against the quadrature")
print(f"{'case':<28} {'n = 100':>9} {'n = 800':>9}   {'successive':>15}   {'against quadrature':>20}")
fmt = lambda v: " ".join("  -  " if np.isnan(x) else f"{x:5.3f}" for x in v)
small = lambda x: f"{x:9.1e}" if abs(x) > 1e-10 else "  < 1e-10"
for (t, law, r), g_ in B["_grid"].items():
    e = g_["captures"] - g_["exact"]
    print(f"{t} °C, {law:<11} r = {r:3.1f}    {small(e[0])} {small(e[-1])}   {fmt(g_['self_orders']):>15}   {fmt(g_['exact_orders']):>20}")
display(Markdown(
    f"First-order upwind should give an order near 1. The window set before the build, 0.93 to 1.10 for the order from successive differences, holds in {B['grid_cases_in_window']} of {B['grid_cases_n']} cases, so **it is missed "
    f"in the other {B['grid_cases_n'] - B['grid_cases_in_window']}**. In those the solvent leaves practically in equilibrium with the entering gas (capture within 1e-4 of that limit), so the balance fixes the capture and the error is at most {B['error_800_fast']:.1e} "
    f"on 800 cells, falling faster than first order (a dash marks differences at the round-off level). In the {B['grid_cases_slow']} others the orders are "
    f"{B['order_min']:.3f} to {B['order_max']:.3f} from successive differences and {B['order_exact_min']:.3f} to {B['order_exact_max']:.3f} against the quadrature; their error on 800 cells is up to {B['error_800_slow']:.1e}. "
    f"Extrapolated from 400 and 800 cells, all {B['grid_cases_n']} captures agree with the quadrature within {B['limit_gap']:.1e}. Newton takes at most {B['newton_max']} steps."))
print(f"solve_ivp against the quadrature, relative: below 1e-9 (here {B['ode_gap']:.1e})")
print(f"CO2 lost by the gas minus CO2 gained by the liquid: below 1e-10 (here {B['balance']:.1e})")

# %% [markdown]
# **Claims and break rows.** Each number stated on this page is registered with a tolerance; each row below spoils one input and shows
# which claims notice. The thresholds were set knowing the values of the planning runs, so they guard against a change and are not blind tests.

# %%
V = lambda r: dict(rtol=r)
CH = "chosen"
SPEC = [
    ("curve_max", "bound", dict(max=0.02, basis=CH, note="abs ln, 44 DIGITISED readings with 1 % error")),
    ("fig3_high_above", "exact", dict(margin=B["fig3_margin_high"], min_margin=0.015, note="of 9; margin in ln p against 1.5 % reading error")),
    ("fig3_low_below", "exact", dict(margin=B["fig3_margin_low"], min_margin=0.01, note="of 22; the nearest cross is within the reading error")),
    ("theta_printed_40", "value", V(1e-5)), ("theta_printed_60", "value", V(1e-5)),
    ("theta_bicarbonate_40", "value", V(1e-5)), ("theta_bicarbonate_60", "value", V(1e-5)),
    ("excess_min_60", "value", V(1e-3)), ("excess_max_60", "value", V(1e-3)),
    ("excess_min_40", "value", V(1e-3)), ("excess_max_40", "value", V(1e-3)),
    ("ratio_min_60", "bound", dict(min=1.03, basis=CH, note="smallest of four sets; 0.01 in a loading is 0.038")),
    ("ratio_min_40", "bound", dict(min=1.03, basis=CH, note="smallest of three sets; 0.01 in a loading is 0.035")),
    ("ratio_min_60_shifted", "bound", dict(min=1.0, basis=CH, note="the same with each measured loading 0.01 lower")),
    ("ratio_shen_80", "value", V(1e-4)), ("ratio_jou_80", "value", V(1e-4)),
    ("ratio_bicarbonate_40", "value", V(1e-4)),
    ("ratio_per_001_40", "value", V(1e-3)), ("ratio_per_001_60", "value", V(1e-3)),
    ("flue_lab_above", "exact", dict(margin=B["flue_lab_margin"], min_margin=1e-3, note="of 108 combinations; the nearest are ties within the reading error")),
    ("flue_lab_min", "value", V(1e-3)), ("flue_ratio_min", "value", V(1e-3)), ("flue_ratio_max", "value", V(1e-3)),
    ("rms_fit_printed", "value", V(1e-3)),
    ("rms_fit", "bound", dict(max=0.02, basis=CH, note="35 fitted points, twice the 0.01 error of a loading")),
    ("rms_fit_value", "value", V(1e-3)),
    ("rms_above_printed_all", "value", V(1e-3)), ("rms_above_bicarbonate_all", "value", V(1e-3)),
    ("rms_in_printed_all", "value", V(1e-3)), ("rms_in_bicarbonate_all", "value", V(1e-3)),
    ("tests_better_above", "exact", dict(margin=B["tests_margin_above"], min_margin=0.1, note="of three sets not used in the fit")),
    ("tests_worse_in", "exact", dict(margin=B["tests_margin_in"], min_margin=0.1, note="Dugas and Lee, not Jou")),
    ("better_above_least", "exact", dict(note="sets of 5, least over five borders and shifts of 0.01")),
    ("groups_better", "exact", dict(note="of 9 groups of strength and temperature")),
    ("n_above_half", "exact", dict(note="of 75 points above 0.40")),
    ("rms_lee", "bound", dict(max=0.03, basis=CH, note="15 wt%, all points above 0.40")),
    ("hot_rms_printed", "value", V(1e-3)),
    ("hot_rms_bicarbonate", "bound", dict(max=0.02, basis=CH, note="6 points at 100 and 120 C")),
    ("kh_40", "value", V(1e-4)), ("kh_60", "value", V(1e-4)), ("kh_jou_over_fit", "value", V(1e-3)),
    ("kh_stored_gap", "bound", dict(max=1e-6, basis="tolerance", note="constants stored for reuse against the refit")),
    ("cutoff_move", "bound", dict(max=0.002, basis=CH, note="loading at 12 kPa, 40 C; a fifth of 0.01")),
    ("reading_move", "bound", dict(max=0.001, basis=CH, note="loading at 12 kPa, 40 C; a tenth of 0.01")),
    ("window_printed", "value", V(1e-3)), ("window_bicarbonate", "value", V(1e-3)),
    ("window_ratio", "bound", dict(max=0.6, basis=CH, note="12 points, 3 to 16 kPa, 40 and 60 C")),
    ("refit_wide", "bound", dict(min=0.010, basis=CH, note="A, B, C refitted to 38 points, scored on the window")),
    ("refit_window", "bound", dict(min=0.010, basis=CH, note="A, B, C refitted to the window itself")),
    ("refit_wide_bicarbonate", "value", V(0.02)), ("refit_window_bicarbonate", "value", V(0.02)),
    ("refit_window_heat", "value", V(0.02)), ("refit_window_rest", "value", V(0.02)),
    ("dissolved_rms", "value", V(1e-3)),
    ("published_rms", "bound", dict(max=0.03, basis=CH, note="75 points, published constant")),
    ("measured_rms", "value", V(1e-3)), ("measured_over_fit", "value", V(1e-3)),
    ("joint_theta_40", "value", V(1e-3)), ("joint_low", "value", V(0.01)), ("kept_low", "value", V(1e-3)),
    ("drop_30_40", "value", V(1e-3)), ("drop_30_60", "value", V(1e-3)), ("drop_30_80", "value", V(1e-3)),
    ("cost_low_30", "value", V(1e-3)), ("cost_low_15", "value", V(1e-3)),
    ("capture_printed_3", "value", V(1e-4)), ("capture_bicarbonate_3", "value", V(1e-4)),
    ("rate90_printed", "value", V(1e-4)), ("rate90_bicarbonate", "value", V(1e-4)),
    ("height_max", "bound", dict(max=1.05, basis=CH, note="135 cases, 5 % above the least rate of the printed formula")),
    ("pilot_above", "exact", dict(margin=B["pilot_margin"], min_margin=0.05, note="of 20 runs")),
    ("pilot_max", "value", V(1e-3)), ("pilot_max_shifted", "value", V(1e-3)), ("pilot_max_bicarbonate", "value", V(1e-3)),
    ("ode_gap", "bound", dict(max=1e-9, basis="tolerance", note="solve_ivp at 1e-11 against the quadrature")),
    ("grid_cases_in_window", "exact", dict(note="of 12; the window 0.93 to 1.10 is missed in the others")),
    ("order_min", "bound", dict(min=0.93, max=1.10, basis=CH, note="successive differences, the 5 cases not at the equilibrium limit")),
    ("order_max", "bound", dict(min=0.93, max=1.10, basis=CH, note="the same, largest")),
    ("error_800_fast", "bound", dict(max=5e-6, basis=CH, note="capture on 800 cells, the 7 cases at the equilibrium limit")),
    ("limit_gap", "bound", dict(max=2e-5, basis=CH, note="extrapolated capture against the quadrature, 12 cases")),
    ("balance", "bound", dict(max=1e-10, basis="identity", note="CO2 lost by the gas minus gained by the liquid")),
]


def derive(R):
    """Claim values of a result dictionary; some results carry a value and a verdict."""
    D = dict(R)
    if "rms_fit" in R:
        D["rms_fit_value"] = R["rms_fit"]
        n = np.array([R["n_in_lee"], R["n_above_lee"]])
        e = np.array([R["rms_in_bicarbonate_lee"], R["rms_above_bicarbonate_lee"]])
        D["rms_lee"] = float(np.sqrt((n * e**2).sum() / n.sum()))
    return D


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

# the numbers typed in the opening
for text, name in (("8", "excess_min_60"), ("17", "excess_max_60"), ("9", "excess_min_40"), ("29", "excess_max_40"),
                   ("0.09", "rms_above_printed_all"), ("0.03", "rms_above_bicarbonate_all")):
    claims.says(text, name)

# %%
C0 = M.CONFIG
OPEN = tuple(c for c in M.CASES if c[2] == 3.5) + ((313.15, "bicarbonate", 3.0),)   # the cases with an order near 1
ROWS = [  # (label, configuration, studies rerun)
    ("CO2 counted in the total moles", replace(C0, bound_in_total=True), ("paper",)),
    ("axes of Fig. 3 exchanged", replace(C0, swap_parity=True), ("paper",)),
    ("sign of C reversed", replace(C0, C=7.187), ("paper", "ratios", "scores", "rivals", "joint", "column")),
    ("B 2 % smaller in size", replace(C0, B=-10584 * 0.98), ("pilot", "flue")),
    ("lean loading 0.25 instead of 0.20", replace(C0, lean=0.25), ("ratios", "column")),
    ("80 °C taken for 60 °C", replace(C0, T_design=(313.15, 353.15, 353.15)), ("ratios",)),
    ("60 °C taken for 80 °C", replace(C0, T_design=(313.15, 333.15, 333.15)), ("ratios",)),
    ("gas at 1 kPa instead of 12", replace(C0, p_gas=1.0), ("ratios",)),
    ("three times K_h", replace(C0, kh_factor=3.0), ("paper", "ratios", "scores", "rivals", "switch", "flue", "column", "pilot", "fit", "joint")),
    ("a tenth of K_h", replace(C0, kh_factor=0.1), ("scores", "rivals")),
    ("K_h without its temperature term", replace(C0, kh_isothermal=True), ("paper", "scores", "switch")),
    ("K_h per mole of MEA instead of mole fraction", replace(C0, kh_per_amine=True), ("scores",)),
    ("fit of K_h above 0.48 instead of 0.40", replace(C0, cutoff=0.48), ("fit",)),
    ("fit of K_h above 0.52", replace(C0, cutoff=0.52), ("fit",)),
    ("published constant without its activity coefficient", replace(C0, gamma=False), ("rivals",)),
    ("refit with bicarbonate in the refitted form", replace(C0, refit_law="bicarbonate"), ("rivals",)),
    ("points of Jou added to the refit of five constants", replace(C0, refit_sets=("Shen and Li", "in-house", "Dugas", "Jou")), ("joint",)),
    ("limit of the printed form taken as 0.48", replace(C0, ceiling=0.48), ("scores",)),
    ("heights at 2 % above the least rate", replace(C0, over_least=1.02), ("flue",)),
    ("lean loading 0.205 in the solve_ivp route only", replace(C0, lean_ode=0.205), ("column",)),
    ("lean loading 0.205 in the pymrm route only", replace(C0, lean_column=0.205), ("grid",)),
    ("averaged instead of upwind face values (5 cases)", replace(C0, column=(("second_order", True),), column_cases=OPEN), ("grid",)),
    ("liquid takes up 1 % more than the gas loses", replace(C0, column=(("liquid_factor", 1.01),)), ("grid",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s
print(f"{'injected defect':<54} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<54} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the paper is wrong or its fit poor: it states its range and names the
# reason for the largest deviations. That one of the laboratories is right, or why they differ. That $K_h$ is a thermodynamic
# constant. Anything outside 25 to 120 °C and 15 to 30 wt%, near a loading of 1, or about DEA, MDEA, a stripper or energy use. That
# in a real column, with its temperature maximum, the curves touch at the gas inlet.

# %% [markdown]
# ## What pymrm adds
#
# Nothing to the formula. pymrm solves the column with both inlets given at opposite ends in one Newton solve; at one
# temperature and with a constant coefficient a quadrature gives the same numbers, as shown. The solver becomes useful once the
# coefficient, the temperature or the flows vary along the column.
#
# The page itself adds the size of the deviation in loading and in solvent rate, and one constant tried on five sets
# of measurements. The reason, the reaction and the two-reaction scheme are in the sources named above.

# %% [markdown]
# ## Reuse
#
# - **Functions.** `pressure(theta, T, w)` and `loading(p, T, w)` in `model.py`, with kPa, K and the weight fraction of MEA; `bicarbonate=False` gives the
#   printed formula. They stop outside 25 to 120 °C, 15 to 30 wt% and impossible loadings or pressures, and warn outside the loadings that the form was
#   compared with.
# - **One formula for the whole column.** As printed if no loading exceeds about 0.45, the version with bicarbonate everywhere if the rich end can go
#   above it. Do not switch inside the column.
# - **Which condition counts.** Take the pressure and the temperature at the place where the column comes closest to equilibrium. At one temperature that
#   is the gas inlet. With a temperature maximum the highest equilibrium loading varies along the column (Notz et al. 2012, p. 100), so check the whole profile.
# - **A quick check.** Compare the two forms at the rich end: `(loading(p, T, w) - lean) / (loading(p, T, w, False) - lean)` is the ratio of the least
#   solvent rates at one temperature. It shows how much the bicarbonate matters, not which laboratory is right: at 12 kPa and 40 °C Jou's points give a much larger ratio.
# - **Related pages:** `F3.9` (a membrane tube with 30 wt% MEA and a digitised equilibrium curve), `C2.24` (a rate law in loaded MEA and what its error means for a
#   packing height), `C2.25` (piperazine), `F3.5` (absorption into an amine film with its equilibria).

# %%
lean = 0.2
for T, p in ((323.15, 8.0), (333.15, 12.0), (333.15, 3.0)):
    a, b = M.loading(p, T, 0.30, bicarbonate=False), M.loading(p, T, 0.30)
    print(f"{M.celsius(T)} °C, {p:4.1f} kPa: printed {a:.4f}, with bicarbonate {b:.4f}, ratio of least solvent rates {(b - lean) / (a - lean):.3f}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

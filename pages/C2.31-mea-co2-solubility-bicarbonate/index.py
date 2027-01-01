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
# description: "A short formula for the CO2 pressure over MEA solutions, compared near its upper loading with five sets of measurements; the effect on the least solvent rate of an isothermal absorber; and a version with bicarbonate whose one equilibrium constant is fitted as a function of temperature (two numbers)."
# categories: [sec:C, struct:S7, tier:T1, data:tier4]
# date: 2026-12-30
# ---
#
# # CO2 solubility in MEA at high loading: the formula of Gabrielsen et al. (2005) with bicarbonate added
#
# **Catalog ID:** `C2.31` · **Structures:** `S7` · **Tier:** T1
#
# The formula of Gabrielsen et al. (2005) links the CO2 pressure over a solution of MEA (monoethanolamine) to its
# loading (mol CO2 per mol MEA). It counts all CO2 as carbamate, so the loading stays below 0.5. **For 12 kPa CO2 over
# 30 wt% MEA at 60 °C it returns 0.463, inside the authors' range of 0.02 to 0.48; four sets of measurements give 0.484
# to 0.509, above it. An absorber calculated with the formula seems to need 8 to 9 % more solvent than with three of the
# sets and 17 % more than with the fourth, of Jou et al. (one temperature, solvent entering at a loading of 0.2 and
# leaving in equilibrium with the entering gas).** The authors fitted Jou's points up to 0.48; those that give the 17 %
# lie above it.
#
# The authors write that their largest deviations "can be explained by carbamate reversion to bicarbonate". Adding that
# reaction, with one equilibrium constant fitted here (two numbers), lowers the error of the loading above 0.48 from 0.09
# to 0.03 (root mean square). Between 0.40 and 0.48 the loading is then too high at 23 of 23 points of four of the five
# sets, which means too little solvent.
#
# **What to use.** One form for the whole column. Calculate the loading in equilibrium with the entering gas in both
# forms: if neither is above about 0.45, take the formula as printed, otherwise the version with bicarbonate. With
# solvent entering at 0.2, at 40 and 60 °C and 3 to 16 kPa, this asks for up to 5 % too little solvent at 30 wt%, 9 % too
# little at 15 wt%, and against Jou up to 17 % too much; at 80 °C and 3 to 5 kPa for 5 to 13 % too little against three
# of the sets (a sixth, kept apart, lies on both sides). A higher entering loading makes these errors larger. Add a margin.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.2"  # replaced by the release tag at publication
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
# This page asks how large that deviation is in the direction from pressure to loading, which the least solvent rate
# needs, and what it does to that rate. The authors fitted and judged the formula in the other direction, from loading
# to pressure. It treats MEA only, not the DEA and MDEA of the paper.

# %% [markdown]
# ## The published model
#
# **The printed formula** (Eqs. 11 and 14, constants of Table 1). One reaction (Eq. 6) binds all CO2 as carbamate. With
# $\theta$ the loading and $a_0$ the mole fraction of MEA in the CO2-free solution, free MEA is $(1-2\theta)a_0$, and
#
# $$p = K_{CO_2} X_{CO_2} \frac{a_0\theta}{\left(a_0(1-2\theta)\right)^2}, \qquad
# \ln K_{CO_2} = A + \frac{B}{T} + C a_0\theta .$$
#
# $X_{CO_2}$ is the "mole fraction of chemically bound CO2 in the solution" (p. 3353). In Eq. 11 it stands where Eq. 10 has the
# carbamate mole fraction, which the paper sets equal to $a_0\theta$ (p. 3349). With this the formula returns the drawn curves of
# Figs. 1 and 2; with the CO2 counted in the total moles it does not (scored below). The paper gives its ground for leaving bicarbonate
# out: "The concentration of these ions will be very small in the region of loading, which is of interest to CO2 capture
# from power plants fired with fossil fuels using a primary or secondary alkanolamine" (p. 3349; "these ions" are bicarbonate, hydroxide and carbonate). This page looks at what happens when the pressure of a flue gas puts
# the measured loading above 0.48.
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
# Neither step is new: Hoff (2003, pp. 59-62) writes a scheme without iteration that holds this reaction and one more for carbonate, after Astarita et al.
# (1983), and the paper describes the model of Kent and Eisenberg (1976), with all activity coefficients equal to one and two fitted equilibrium constants of the
# amine, which is of the same kind (p. 3348).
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
# height: mass transfer coefficient times area times total pressure, divided by the flow of inert gas. For a capture $c$ the least solvent rate is
# $r_{min} = c/(\theta^*(p_{in})-\theta_{lean})$, so the ratio of two least rates does not depend on $c$.

# %% [markdown]
# ## Parameters and assumptions
#
# - From the paper: $A=30.96$, $B=-10584$ K, $C=-7.187$ (Table 1, p. 3350, which prints $C=-7.187\pm4.27$: the uncertainty of $C$ is that wide; pressures in kPa, p. 3353), range 0.02 to 0.48.
# - **Not printed, so chosen here:** the molar masses (61.08 and 18.015 g/mol). That $a_0$ leaves
#   out the CO2 is the paper's own definition (p. 3353), and $X_{CO_2}=a_0\theta$ follows from its equations (p. 3349). The paper prints no measured or calculated pressure as a number (all seven pages searched, captions included).
# - $K_h$ takes the water activity as 1. It is an apparent constant that belongs to the $A$, $B$ and $C$ of Table 1, not a
#   thermodynamic one.
# - Fit of $K_h=\exp(a-b_h/T)$, two numbers: least squares in the loading at the measured pressure, loadings above 0.40, two
#   sets (Shen and Li; in-house). CHOSEN; other cut-offs are tried below.
# - Absorber: 101.325 kPa, 30 wt% MEA, lean loading 0.2, capture 90 %, 3 transfer units, one temperature and one
#   coefficient, no water vapour. All CHOSEN. Flue gas carries "approximately 30-160 mbar" CO2, as quoted by Notz et al. (2012, p. 103) from other authors, so 3 to 16 kPa.
# - The temperature maximum inside a real absorber is not modelled. Notz et al. (2012, p. 105) write that the operating line meets the
#   equilibrium curve "typically in the absorber bottom" when the least energy is reached; at one temperature that is where it happens here.

# %% [markdown]
# ## The data
#
# Five sets of measured equilibria. Four are **DIGITISED** from figures, one is a public table:
#
# | set | strength | read from | error of the reading: loading, pressure | among the crosses of Fig. 3 of Gabrielsen et al. (their fit) |
# |---|---|---|---|---|
# | Jou et al. (1995) | 30 wt% | Hoff (2003), Fig. 4.7 | 0.0005, 1 % | most points up to 0.48 (counted under Results) |
# | Lee et al. (1976), J. Appl. Chem. Biotechnol. 26, 541 | 15 wt% | Hoff (2003), Fig. 4.5 | 0.0005, 1 % | only a few points (counted under Results); the paper cites another article of the same authors and year |
# | Shen and Li (1992) | 30 wt% | Hoff (2003), Fig. 4.13 | 0.0005, 0.3 kPa | no |
# | in-house set of Tobiesen et al. (2007) | 30 wt% | their Fig. 3 | 0.002, 3 % | no |
# | Dugas and Rochelle (2011) | 7 mol/kg water, taken as 30 wt% | NIST ThermoML record | printed, with the 95 % uncertainty assessed by the compiler of the record | no |
#
# The original papers of the first three and of the last were not consulted. The error of the measurements is larger than that of the reading: Tobiesen
# et al. (p. 857) shift their curves by 0.01 in the loading, "of the same magnitude as the actual accuracy in the loading
# determinations", and Hoff (p. 71) quotes 2 to 3 % from Jou et al. The page therefore tests its conclusions at an error of 0.01 and, since
# 2 to 3 % of a loading near 0.49 is 0.010 to 0.015, with every measured loading 4 % lower.
#
# A sixth set, 15 and 30 wt% as printed, is kept apart and used only at the end of the Results: Aronu et al. (2011, Table 4, p. 6397; the 15 wt%
# table from the corrigendum of 2012, p. 246). CO2 in the liquid was found by the barium chloride method and the amine by total alkalinity (p. 6394); no error of the loading is given.
#
# Also used: curves and markers of Figs. 1 and 2 and crosses of Fig. 3 of the paper (DIGITISED), and the 20 pilot runs of
# Tobiesen et al. (Tables E1 and E2, as printed).

# %%
FILES = {"hoff": "hoff-2003-mea-solubility-points.csv", "inhouse": "tobiesen-2007-fig3-in-house-points.csv",
         "dugas": "dugas-rochelle-2011-7m-mea.csv", "curves": "gabrielsen-2005-drawn-curves-mea.csv",
         "own": "gabrielsen-2005-fig1-fig2-points.csv", "parity": "gabrielsen-2005-fig3-parity.csv",
         "pilot": "tobiesen-2007-pilot-runs.csv", "sixth": "aronu-2011-2012-mea-partial-pressures.csv"}
raw = {k: load_data(f, page=PAGE) for k, f in FILES.items()}
for f in FILES.values():
    print(cite_data(load_meta(f, page=PAGE)))
DATA = {**raw, "points": M.collect_points(raw["hoff"], raw["inhouse"], raw["dugas"]), "sixth": M.sixth_points(raw["sixth"])}
print()
print(DATA["points"].groupby("lab").agg(points=("p", "size"), loading_max=("theta", "max"), p_max_kPa=("p", "max")))

# %% [markdown]
# Before the first result the equilibrium, the fit, the column integrals and the pilot runs are compared with check values from a
# separate script that uses the same equations and shares no code with this page. The columns in that table are quadratures; the
# finite-volume columns below are compared with them.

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
_d = B["_fig3_distances"]["Lee"]
_lee_gap = _d[_d >= B["fig3_cross_tol"]].min()
display(Markdown(
    f"At {B['curve_n']} readings of the six MEA curves of Figs. 1 and 2 (DIGITISED, 1 % in the pressure) the printed formula differs by at most "
    f"{100 * B['curve_max']:.2f} %. "
    f"On the direction of the misfit, the text says: \"A general trend is that the model underestimates the pressure at high partial pressures and "
    f"overestimates the pressure at low partial pressures\" (p. 3351). In Fig. 3, whose vertical axis is the calculated "
    f"pressure, {B['fig3_high_above']} of {B['fig3_high_n']} crosses above 100 kPa measured pressure lie on the side where the calculated pressure is the larger, and "
    f"{B['fig3_low_below']} of {B['fig3_low_n']} below 0.1 kPa measured pressure on the side where it is the smaller "
    f"(DIGITISED; the nearest of these lies within the reading error of the diagonal). The sentence and the figure point in opposite "
    f"directions; this page follows the figure. Of the {B['fig12_high_n']} markers of Figs. 1 and 2 above 100 kPa, {B['fig12_high_above']} lie on the side of the larger calculated pressure, "
    f"and {B['fig12_low_below']} of {B['fig12_low_n']} below 0.1 kPa on the side of the smaller (DIGITISED).\n\n"
    f"**Which points were in the fit.** The caption of Fig. 3 says that it shows \"all experimental data for the partial pressure of CO2 used in the parameter regression for aqueous MEA solutions\". "
    f"Of the {B['fig3_jou_n']} points of Jou from 0.02 to 0.48 that Hoff draws, {B['fig3_jou_matched']} lie on a cross of Fig. 3 (the pressure of the printed formula at the measured loading against the measured pressure, "
    f"within {100 * B['fig3_cross_tol']:.0f} % in each); of the {B['fig3_lee_n']} points of Lee, {B['fig3_lee_matched']} do, and each of the others is {100 * _lee_gap:.1f} % or more from the nearest cross. "
    f"The points of Lee et al. in Hoff come from J. Appl. Chem. Biotechnol. 26, 541 (1976), the article in his reference list; Gabrielsen et al. cite another article of the same authors and year, "
    f"Can. J. Chem. Eng. 54, 214 (ref. 22, p. 3353). This page cannot say how many of the points of Lee that it uses were in their fit."))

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
    ax.axvspan(0.48, 0.5, color="0.6", alpha=0.3, lw=0)
    ax.axvline(0.5, color="0.35", ls=":", lw=1.2)
    ax.text(0.505, 0.06, "loading 0.5", fontsize=8, color="0.25", rotation=90, va="bottom")
    ax.text(0.476, 0.06, "range ends at 0.48", fontsize=7, color="0.25", rotation=90, va="bottom", ha="right")
    ax.set(xlim=(0.24, 0.66), ylim=(0.05, 300), yscale="log", xlabel="loading, mol CO2 per mol MEA",
           title=f"{M.celsius(T)} °C, 30 wt% MEA")
axes[0].set_ylabel("CO2 pressure, kPa")
axes[1].legend(fontsize=8, loc="upper left")
axes[0].text(0.25, 13.5, "entering gas, 12 kPa (dashed)", fontsize=8, color="0.25")
fig.suptitle("At 12 kPa (dashed) the measured loadings lie beyond 0.48, the end of the stated range, and right of the printed formula")
fig.tight_layout()
plt.show()

# %% [markdown]
# Read the figure along the dashed line: a column asks which loading belongs to 12 kPa. The table gives the answer, interpolated
# linearly in ln p between the two neighbouring points of each set (points DIGITISED except Dugas), and the least solvent rate of
# the printed formula divided by that with the other loading. Both differ in one thing, the equilibrium loading.

# %%
def side(t):
    """Where the printed formula and the measured sets lie against the end of the stated range."""
    sets = [B[f"theta_{M.TAG[a]}_{t}"] for a in M.LABS[:4] if f"theta_{M.TAG[a]}_{t}" in B]
    above, n_up = B[f"theta_printed_{t}"] > M.CONFIG.border, sum(v > M.CONFIG.border for v in sets)
    every = {2: "both", 3: "all three", 4: "all four"}[len(sets)]
    if above == (n_up == len(sets)) and (above or n_up == 0):
        return f"formula and {every} sets " + ("above" if above else "below")
    if not above and n_up == len(sets):
        return f"formula below, {every} sets above"
    return f"formula {'above' if above else 'below'}, {n_up} of {len(sets)} sets above"


rows = ["| T | loading, printed formula | 0.48, end of the stated range | " + " | ".join(M.LABS[:4]) + " | version with bicarbonate | 0.01 in a loading is |",
        "|---" * 9 + "|"]
for t in (40, 60, 80):
    cells = [f"{B[f'theta_{M.TAG[a]}_{t}']:.3f}: ratio {B[f'ratio_{M.TAG[a]}_{t}']:.3f}" if f"ratio_{M.TAG[a]}_{t}" in B else "no points"
             for a in M.LABS[:4]]
    rows.append(f"| {t} °C | {B[f'theta_printed_{t}']:.3f} | {side(t)} | "
                + " | ".join(cells) + f" | {B[f'theta_bicarbonate_{t}']:.3f}: ratio {B[f'ratio_bicarbonate_{t}']:.3f} | {B[f'ratio_per_001_{t}']:.3f} in the ratio |")
display(Markdown("12 kPa CO2, 30 wt% MEA, lean loading 0.2\n\n" + "\n".join(rows)))
low = [x for x in B["_lab_below"] if abs(x[4] - M.CONFIG.lean) < 1e-9]   # the lean loading does not change the side of a ratio
n60 = sum(f"ratio_{M.TAG[a]}_60" in B for a in M.LABS[:4])
display(Markdown(
    f"The range of the authors, 0.02 to 0.48, is one of the loading of the solution. At 60 °C the returned loading, {B['theta_printed_60']:.3f}, lies inside it, while the "
    f"{n60} measured ones, {B['meas_min_60']:.3f} to {B['meas_max_60']:.3f}, lie just above it: the returned loading does not show that the measured one lies above the range. The remark of the authors on \"loadings close to 0.5\" (p. 3351) applies here."))
display(Markdown(
    f"At 60 °C the formula asks for {B['excess_min_60']:.1f} to {B['excess_max_60']:.1f} % more solvent than the {n60} sets, at 40 °C for "
    f"{B['excess_min_40']:.1f} to {B['excess_max_40']:.1f} % more than three. At 15 wt% the same holds for Lee's points at 12 kPa: the ratio is {B['lee_ratio_40']:.2f} at 40 °C and {B['lee_ratio_60']:.2f} at 60 °C. "
    f"An error of 0.01 in a measured loading moves a ratio by about "
    f"{B['ratio_per_001_40']:.3f} to {B['ratio_per_001_60']:.3f}, so the smallest excess is about twice that error: with every measured "
    f"loading 0.01 lower the smallest ratios are {B['ratio_min_40_shifted']:.3f} (40 °C) and {B['ratio_min_60_shifted']:.3f} (60 °C), "
    f"and with each set moved by its own reading error (for Dugas 10 % in the pressure, about its 95 % uncertainty) {B['ratio_min_40_reading']:.3f} and {B['ratio_min_60_reading']:.3f}. "
    f"Hoff (2003, pp. 70 to 71) writes that the deviation of his own model above a loading of about 0.45 \"may to a large extent be attributed\" to the uncertainty of the measured loadings, 2 to 3 % according to Jou et al. "
    f"With every measured loading 4 % lower the smallest ratios are {B['ratio_min_40_4pc']:.3f} (40 °C) and {B['ratio_min_60_4pc']:.3f} (60 °C): the sign of the excess stands, its size does not. "
    f"At 80 °C the difference with Shen and Li is inside that error. "
    f"The sets differ among themselves: at 60 °C three of the four agree within {B['spread_60']:.3f}, and the loadings of Jou are {B['jou_above_60']:.3f} higher; "
    f"at 40 °C they are {B['jou_above_40']:.3f} higher than the next set, and the other two agree within {B['spread_40']:.3f}. "
    f"Hoff (2003, p. 71) plots his model, tuned to the data of Jou et al., together with the data of Shen and Li and writes: \"The poor agreement illustrates the problem of large deviations "
    f"between different sources for experimental VLE-data.\" Gabrielsen et al. chose Jou et al. because it is \"the newest available source\" and its authors \"point out in a clear way why the new data are better as compared to the old\" (p. 3350), so the largest excess is against a set that they used for loadings "
    f"up to 0.48. This page does not say which set is right."))
_nb = B["_neighbours"]
display(Markdown(
    f"**How wide the interpolation is.** At 60 °C no set has a point at {M.CONFIG.p_gas:.0f} kPa; the neighbours are "
    + ", ".join(f"{lo:.1f} and {hi:.1f} kPa ({lab})" for lab, (lo, hi) in _nb.items())
    + f". Interpolating the distance to either curve instead of the loading gives {B['interp_dist_min']:.0f} to {B['interp_dist_max']:.0f} % as well, "
    f"and linear interpolation in p gives {B['interp_lin_min']:.1f} to {B['interp_lin_max']:.1f} %. "
    f"At the first measured point above {M.CONFIG.p_gas:.0f} kPa the excess is {B['first_above_min']:.0f} to {B['first_above_max']:.0f} %."))
display(Markdown(
    f"**Where the excess ends.** Pressures of 3 to 16 kPa at 40 and 60 °C give {B['flue_pairs_n']} comparisons of a set with the formula; the ratio is above 1 in {B['flue_pairs_above']}. "
    f"The lean loading (0.15 to 0.25) changes the size of a ratio, {B['flue_lab_min']:.3f} to {B['flue_lab_max']:.3f}, not its side. "
    f"At a lean loading of 0.2, split by the measured loading: up to 0.48 the ratio runs from {B['split_low_min']:.3f} to {B['split_low_max']:.3f} and is above 1 in {B['split_low_above']} of {B['split_low_n']}; "
    f"above 0.48 it runs from {B['split_high_min']:.3f} to {B['split_high_max']:.3f} and is above 1 in {B['split_high_above']} of {B['split_high_n']}. "
    f"The {len(low)} comparisons at or below 1 are all at {', '.join(sorted({str(M.celsius(x[2])) for x in low}))} °C and {' and '.join(sorted({f'{x[3]:.0f}' for x in low}))} kPa, with "
    f"{' and '.join(sorted({x[1] for x in low}))}; there the formula returns loadings of {M.Case(333.15, 3.0).rich():.3f} and {M.Case(333.15, 4.0).rich():.3f} and the differences are within an error of 0.01 in the loading. "
    f"At 60 °C and 3 to 4 kPa the ratio runs from {B['dilute_min']:.3f} to {B['dilute_max']:.3f}. "
    f"Against the version with bicarbonate the ratio is {B['flue_ratio_min']:.3f} to {B['flue_ratio_max']:.3f} over {B['flue_n']} conditions: "
    f"pressures of {', '.join(f'{p:.0f}' for p in M.FLUE_P)} kPa, temperatures of {', '.join(str(M.celsius(T)) for T in M.FLUE_T)} °C and lean loadings of {', '.join(f'{x:.2f}' for x in M.FLUE_LEAN)} (all combinations)."))

# %% [markdown]
# ### Adding the bicarbonate
#
# The next figure and table compare each measured loading with the loading that each form returns at the measured pressure.
# Hoff (2003, p. 70) notes that above a loading of about 0.45 the calculated equilibrium pressure can be far off, while
# calculating the loading at a given pressure "correspondingly has a low uncertainty". In an absorber program he names the driving
# force, the pressure difference, as the major goal of the equilibrium model, and he writes that the deviation in that range
# "may to a large extent be attributed" to the uncertainty of the measured loadings (pp. 70 to 71). The least solvent rate needs the loading, so
# an error of a measured loading enters it directly (tested above).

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
    f"out of the fit of $K_h$ made on this page (Dugas, Jou and Lee). Between 0.40 and 0.48 it is further off for two of these three, Dugas and Lee, and closer for Jou. "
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
    f"The window is 3 to 16 kPa at 40 and 60 °C (Shen and Li, in-house, Dugas). Refitted to the window alone, the printed form comes closer there. The {B['window_n']} points do not fix its heat of absorption: with the printed "
    f"{B['printed_heat']:.0f} kJ/mol kept, the error is {B['refit_window_kept']:.3f}. Outside the window both refits fail ({B['refit_window_rest']:.2f} and {B['refit_window_kept_rest']:.2f} on the other {B['rest_n']} points), and at 30 wt% "
    f"their pressure falls with rising loading between {B['_fall'][0]:.2f} and {B['_fall'][1]:.2f} (both refits). Hoff (p. 203) writes that Austgen et al. made the published constant \"by tuning in their equilibrium model\", "
    f"and that it is \"lower by a factor of 2\" than the value measured at 40 °C by Sartori and Savage (1983), so it is not an independent measurement of this reaction. Hoff uses the doubled value in his own model: \"this factor is introduced in the model\" (p. 203). "
    f"The published constant, not fitted here, does as well over all {B['n_points']} points ({B['published_rms']:.4f} against {B['rms_all_bicarbonate']:.4f} for the fitted constant) "
    f"but worse in the flue-gas window ({B['published_window']:.4f} against {B['window_bicarbonate']:.4f}). "
    f"The fitted $K_h$ is about a third of the measured size. The gain is consistent with the explanation the authors give; the page does not show that bicarbonate is what this model lacks."))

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
    f"At 40 °C, 12 kPa and 3 mol MEA per mol CO2 fed the same column captures {100 * B['capture_printed_3']:.1f} % with the printed formula and "
    f"{100 * B['capture_bicarbonate_3']:.1f} % with the version with bicarbonate; 90 % is reached at {B['rate90_printed']:.3f} and {B['rate90_bicarbonate']:.3f}, "
    f"practically the least rates of the two curves ({B['least_printed']:.3f} and {B['least_bicarbonate']:.3f}). "
    f"At 5 % above the least rate of the printed formula the heights for one capture differ by less than 5 % (largest ratio {B['height_max']:.4f} "
    f"over {B['height_n']} flue-gas cases, 40 to 60 °C, constant coefficient)."))

# %% [markdown]
# ### The pilot runs of Tobiesen et al.

# %%
display(Markdown(
    f"In the {B['pilot_n']} pilot runs of Tobiesen et al. (Tables E1 and E2, as printed) the solvent leaves at loadings up to {B['pilot_rich_max']:.3f} and at 41 to 69 °C. "
    f"The entering gas is taken as saturated with water at its inlet temperature, as Tobiesen et al. assume (p. 851); they did not measure its water content (p. 853); with dry gas "
    f"the count below is {B['pilot_above_dry']} of {B['pilot_n']}. "
    f"The printed formula puts the equilibrium pressure at the rich end above that of the entering gas, which would mean that CO2 leaves the solvent there, in {B['pilot_above']} of {B['pilot_n']} runs "
    f"(ratio {B['pilot_max']:.2f}). A shift of the measured loadings decides it: 0.01 less gives {B['pilot_above_less']} of {B['pilot_n']} (largest {B['pilot_max_shifted']:.2f}), "
    f"0.01 more gives {B['pilot_above_more']} of {B['pilot_n']} (largest {B['pilot_max_more']:.2f}), so the runs do not decide between the two forms. With bicarbonate the largest is "
    f"{B['pilot_max_bicarbonate']:.2f}. The driving force at the rich end (the pressure of the entering gas minus the equilibrium pressure) differs between the two forms by more than 10 % in "
    f"{B['pilot_force_diff_n']} of the {B['pilot_n']} runs (runs {', '.join(map(str, B['_force_runs']))}); in {B['pilot_force_flip_n']} of them it has the other sign, and where the signs agree the smallest "
    f"value of the printed form over that of the version with bicarbonate is {B['pilot_force_ratio_min']:.2f}. Tobiesen et al. name the description of the equilibrium, "
    f"\"in particular, at high loadings\", as the largest source of deviation of their own column model (p. 860)."))

# %% [markdown]
# ### One formula for the whole column

# %%
def _span(tag, form):
    return f"{B[f'adv{tag}_{form}_min']:.3f} to {B[f'adv{tag}_{form}_max']:.3f}"


display(Markdown(
    "Changing from one form to the other inside a column makes the equilibrium pressure jump. At a loading of 0.45 the version with bicarbonate gives a lower pressure, by\n\n"
    "| MEA, wt% | 40 °C | 60 °C | 80 °C |\n|---|---|---|---|\n"
    + "\n".join(f"| {w} | " + " | ".join(f"{100 * B[f'drop_{w}_{t}']:.0f} %" for t in (40, 60, 80)) + " |" for w in (30, 15))
    + f"\n\nso two loadings would belong to one pressure. Using the version with bicarbonate everywhere also has a price: at measured loadings of 0.02 to 0.45 its error is larger by at most "
    f"{B['cost_low_30']:.4f} at 30 wt% (40 to 100 °C) and {B['cost_low_15']:.4f} at 15 wt% (40 to 80 °C). "
    f"Between 0.40 and 0.48 its loading is too high at {B['high_count']} of the {B['high_n']} points of Shen and Li, in-house, Dugas and Lee, by {B['mean_bic_30']:.3f} on average at 30 wt% "
    f"and {B['mean_bic_15']:.3f} at 15 wt% (printed formula {B['mean_printed_30']:+.3f} and {B['mean_printed_15']:+.3f}), and too low at {B['jou_low_count']} of the {B['jou_low_n']} points of Jou. "
    f"Too high a loading means too little solvent."))
display(Markdown(
    f"**The advice, tested.** For 3, 4, 6, 8, 12 and 16 kPa at 40 and 60 °C and a lean loading of 0.2, wherever a set brackets the pressure ({B['adv30_n']} comparisons at 30 wt%, {B['adv15_n']} at 15 wt%), "
    "the least solvent rate of a form divided by that with the measured loading (below 1: the form asks for too little solvent). The rule is the advice of the opening: "
    "as printed if neither form gives a loading above 0.45 at the pressure of the entering gas, otherwise with bicarbonate.\n\n"
    "| MEA, wt% | measured | as printed | bicarbonate everywhere | the rule |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {w} | {lab} | " + " | ".join(_span(f"{w}{nj}", form) for form in ("printed", "bic", "rule")) + " |"
                for w, nj, lab in ((30, "", "four sets"), (30, "nj", "three sets, without Jou"), (15, "", "Lee")))
    + f"\n\nAs printed, the formula asks for up to {100 * (B['adv30_printed_max'] - 1):.0f} % too much solvent at 30 wt% and down to {100 * (1 - B['adv30_printed_min']):.0f} % too little. "
    f"With bicarbonate everywhere the error moves to the other side: up to {100 * (1 - B['adv30_bic_min']):.0f} % too little at 30 wt% and {100 * (1 - B['adv15_bic_min']):.0f} % at 15 wt%, "
    f"while against Jou it still asks for up to {100 * (B['adv30_bic_max'] - 1):.0f} % too much. The rule narrows the spread and moves the error towards too little solvent, the side that misses the capture: "
    f"its smallest ratio is {B['adv30_rule_min']:.3f} at 30 wt% and {B['adv15_rule_min']:.3f} at 15 wt%. A margin of that size belongs in a design. "
    f"With the border of the rule at 0.44 or 0.46 instead of 0.45 the ranges {'do not change' if B['rule_border_move'] < 5e-4 else 'change'}: "
    + "; ".join(f"at {lim} {_lo30:.3f} to {_hi30:.3f} (30 wt%), {_lo15:.3f} to {_hi15:.3f} (15 wt%)"
                for lim in (0.44, 0.46) for (_lo30, _hi30), (_lo15, _hi15) in [(B['_border'][lim, '30'], B['_border'][lim, '15'])]) + "."))

# %%
_rows80 = [f"| {lab} | {M.celsius(M.CONFIG.T_design[2])} | {p_:.2f} | {th:.3f} | {form} | {r_:.3f} |" for lab, p_, th, form, r_ in B["_adv80"]]
_rows100 = [f"| {lab} | {M.celsius(M.CONFIG.T_hot)} | {p_:.2f} | {th:.3f} | {form} | {r_:.3f} |" for lab, p_, th, form, r_ in B["_adv100"]]
display(Markdown(
    f"**The rule above 60 °C.** The rule at the measured points between {M.ADV_TABLE_P[0]} and {M.ADV_TABLE_P[1]:.0f} kPa at {M.celsius(M.CONFIG.T_design[2])} and {M.celsius(M.CONFIG.T_hot)} °C, "
    "without interpolation: the form it takes and the least solvent rate of the rule over that with the measured loading (lean loading 0.2).\n\n"
    "| set | °C | kPa | measured loading | form | ratio |\n|---|---|---|---|---|---|\n" + "\n".join(_rows80 + _rows100)))

# %% [markdown]
# ### A sixth set, not used above
#
# Aronu et al. (2011, 2012) measured 69 partial pressures at 40, 60 and 80 °C over 15 and 30 wt% MEA. No constant was fitted to them here and the rule was not set on them. They may not
# be independent of the in-house set, which is in the fit of $K_h$: the authors of both papers are at the same two institutes in Trondheim, and H. F. Svendsen is an author of both.
#
# At 30 wt% MEA they compare other sets with their own model (p. 6400): the partial pressures of Shen and Li "are in general somewhat high", those of Lee et al. and Jou et al. "are somewhat low", and
# their own data lie between. The points of Lee et al. on this page are at 15 wt%; there the pressures of Lee et al. are higher than those of Aronu et al. at most loadings. Aronu et al. add that Hessen (2010, not read
# here) "discussed whether the data of Jou et al. (1995) at absorber conditions indicated too low partial pressures", because a model based on these data gave too low pressures compared with pilot plant
# data. A low pressure at a given loading is a high loading at a given pressure, the direction in which Jou's points differ from the other sets above.

# %%
_part = {"low": "0.02 to below 0.40", "in": "0.40 to 0.48", "above": "above 0.48"}
_r6 = B["_sixth_rule"]
_hot6 = {w: [f"{x[5]:.3f} at {x[2]:.1f} kPa" for x in _r6 if x[1] == 80 and abs(x[0] - w) < 1e-9] for w in (0.15, 0.30)}
display(Markdown(
    "Calculated minus measured loading, root mean square (mean)\n\n| measured loading | points | printed formula | version with bicarbonate |\n|---|---|---|---|\n"
    + "\n".join(f"| {_part[k]} | {n} | {a:.4f} ({am:+.4f}) | {b:.4f} ({bm:+.4f}) |" for k, (n, a, am, b, bm) in B["_sixth"].items())
    + f"\n\nAbove 0.48 the version with bicarbonate is closer, as for the five sets. Between 0.40 and 0.48 it is again too high, at {B['sixth_high']} of {B['sixth_high_n']} points, but closer than the printed formula; "
    f"most of these errors are smaller than 0.01, the error of a loading assumed above. Below 0.40 both forms return too high a loading, by {B['_sixth']['low'][2]:.3f} (printed) and {B['_sixth']['low'][4]:.3f} on average, more than twice that error, and the bicarbonate does not help.\n\n"
    f"**The rule on this set** (lean loading 0.2, measured points from 3 to 16 kPa): at 40 and 60 °C it asks for {B['sixth_rule_min']:.3f} to {B['sixth_rule_max']:.3f} of the least solvent rate with the measured loading "
    f"({sum(x[1] < 80 for x in _r6)} points). At 80 °C it takes the printed formula: {' and '.join(_hot6[0.15])} at 15 wt%, too much solvent, where Lee's points from 3 to 5 kPa gave too little; "
    f"{', '.join(_hot6[0.30])} at 30 wt%, too little. At 80 °C the error can thus have either sign."))

# %% [markdown]
# ## Validation
#
# - **Second transcription.** The check values above come from a separate script, but from the same equations: it guards the transcription. The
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
    f"on 800 cells, falling faster than first order (a dash marks differences at the round-off level). In {B['ld_roundoff_cases']} of these the distance to the limit is round-off, so they test nothing. "
    f"In the other {B['ld_cases']} the orders from successive differences fall with refinement (finest pair {B['ld_finest_min']:.2f} to {B['ld_finest_max']:.2f}), and the logarithm of the distance to the limit "
    f"converges with orders {B['ld_order_min']:.2f} to {B['ld_order_max']:.2f}. In the {B['grid_cases_slow']} others the orders are "
    f"{B['order_min']:.3f} to {B['order_max']:.3f} from successive differences and {B['order_exact_min']:.3f} to {B['order_exact_max']:.3f} against the quadrature; their error on 800 cells is up to {B['error_800_slow']:.1e}. "
    f"Extrapolated from 400 and 800 cells, all {B['grid_cases_n']} captures agree with the quadrature within {B['limit_gap']:.1e}. Newton takes at most {B['newton_max']} steps."))
print(f"solve_ivp against the quadrature, relative: below 1e-9 (here {B['ode_gap']:.1e})")
print(f"CO2 lost by the gas minus CO2 gained by the liquid: below 1e-10 (here {B['balance']:.1e})")

# %% [markdown]
# **Claims and break rows.** The numbers that carry a conclusion are registered with a tolerance; each row below spoils one input and shows
# which claims notice. The limits were set after the values were known, so they guard against later changes and do not test the page.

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
    ("flue_pairs_above", "exact", dict(margin=B["flue_lab_margin"], min_margin=1e-3, note="of the 36 pairs of set, temperature and pressure; the nearest are ties within the reading error")),
    ("high_n", "exact", dict(structural=True, note="points of four sets between 0.40 and 0.48; the data")),
    ("flue_pairs_n", "exact", dict(structural=True, note="pairs of set, temperature and pressure that a measured set brackets; no row moves the data")),
    ("flue_pairs_side_changes", "exact", dict(structural=True, note="pairs whose ratio changes side with the lean loading; none, because the sign of (m - lean)/(t1 - lean) does not depend on lean while both loadings exceed it")),
    ("split_low_n", "exact", dict(structural=True, note="comparisons with a measured loading up to 0.48; the data")),
    ("split_high_n", "exact", dict(structural=True, note="comparisons with a measured loading above 0.48; the data")),
    ("split_low_above", "exact", dict(note="of 12 comparisons at a measured loading up to 0.48")),
    ("split_high_above", "exact", dict(note="of 24 comparisons at a measured loading above 0.48")),
    ("split_low_min", "value", V(1e-3)), ("split_low_max", "value", V(1e-3)),
    ("split_high_min", "value", V(1e-3)), ("split_high_max", "value", V(1e-3)),
    ("meas_min_60", "value", V(1e-3)), ("meas_max_60", "value", V(1e-3)),
    ("dilute_min_pct", "value", V(5e-3)), ("dilute_max_pct", "value", V(5e-3)),
    ("rule_short_30", "value", V(5e-3)), ("rule_short_15", "value", V(5e-3)), ("rule_over_30", "value", V(5e-3)),
    ("adv80_min", "value", V(1e-3)), ("adv80_max", "value", V(1e-3)),
    ("adv80_short_min", "value", V(5e-3)), ("adv80_short_max", "value", V(5e-3)),
    ("adv100_min", "value", V(1e-3)), ("fig2_hot_min", "value", V(5e-3)), ("fig2_hot_max", "value", V(5e-3)), ("adv100_sets", "exact", dict(note="of the sets with measured points between 2.5 and 20 kPa at 100 C")),
    ("excess_inhouse_60", "value", V(1e-3)),
    ("sixth_rms_printed", "value", V(1e-3)), ("sixth_rms_bicarbonate", "value", V(1e-3)),
    ("sixth_high", "exact", dict(margin=B["sixth_margin"], min_margin=5e-4, note="of 15 points of Aronu et al. from 0.40 to 0.48; margin in the loading against the last printed digit, not against the error of a measurement")),
    ("sixth_rule_min", "value", V(1e-3)), ("sixth_rule_max", "value", V(1e-3)),
    ("sets_high", "exact", dict(note="of 5 sets; mean error of the version with bicarbonate between 0.40 and 0.48 above zero")),
    ("high_count", "exact", dict(note="of 23 points of four sets between 0.40 and 0.48")),
    ("mean_bic_30", "value", V(1e-2)), ("mean_bic_15", "value", V(1e-2)),
    ("spread_60", "value", V(1e-2)), ("spread_40", "value", V(1e-2)),
    ("jou_above_60", "value", V(1e-2)), ("jou_above_40", "value", V(1e-2)),
    ("ratio_min_60_4pc", "bound", dict(min=1.0, basis=CH, note="with each measured loading 4 % lower")),
    ("ratio_min_40_4pc", "bound", dict(min=1.0, basis=CH, note="with each measured loading 4 % lower")),
    ("lee_ratio_40", "value", V(1e-3)), ("lee_ratio_60", "value", V(1e-3)),
    ("quick_60_3", "value", V(1e-3)), ("shen_60_3", "value", V(1e-3)), ("dugas_60_3", "value", V(1e-3)),
    ("fig3_jou_matched", "exact", dict(margin=B["fig3_jou_margin"], min_margin=0.004, note="of 18 points up to 0.48; within 5 % of a cross of Fig. 3")),
    ("fig3_lee_matched", "exact", dict(margin=B["fig3_lee_margin"], min_margin=0.004, note="of 15 points up to 0.48; within 5 % of a cross of Fig. 3")),
    ("interp_dist_min", "value", V(1e-3)), ("interp_dist_max", "value", V(1e-3)),
    ("interp_lin_min", "value", V(1e-3)), ("interp_lin_max", "value", V(1e-3)),
    ("first_above_min", "value", V(1e-3)), ("first_above_max", "value", V(1e-3)),
    ("pilot_above_less", "exact", dict(margin=B["pilot_margin_less"], min_margin=0.05, note="of 20 runs, every measured loading 0.01 lower")),
    ("pilot_above_more", "exact", dict(margin=B["pilot_margin_more"], min_margin=0.005, note="of 20 runs, every measured loading 0.01 higher")),
    ("pilot_above_dry", "exact", dict(margin=B["pilot_margin_dry"], min_margin=0.05, note="of 20 runs, entering gas taken as dry")),
    ("pilot_max_more", "value", V(1e-3)),
    ("pilot_force_diff_n", "exact", dict(margin=B["pilot_force_diff_margin"], min_margin=0.02, note="of 20 runs, driving force of the two forms differing by more than 10 %")),
    ("pilot_force_flip_n", "exact", dict(note="of 20 runs, driving force of the other sign")),
    ("pilot_force_ratio_min", "value", V(1e-3)),
    ("ld_roundoff_cases", "exact", dict(note="of 7 cases at the equilibrium limit: distance to the limit below 1e-11, round-off")),
    ("ld_cases", "exact", dict(note="of 7 cases at the equilibrium limit: distance to the limit above round-off")),
    ("ld_order_min", "bound", dict(min=0.75, max=1.05, basis=CH, note="order of the logarithm of the distance to the limit, 100 to 800 cells")),
    ("ld_order_max", "bound", dict(min=0.75, max=1.05, basis=CH, note="the same, largest")),
    ("ld_finest_min", "value", V(2e-2)), ("ld_finest_max", "value", V(2e-2)),
    ("published_window", "value", V(1e-3)),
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
    ("refit_window_kept", "value", V(0.02)), ("refit_window_rest", "value", V(0.02)), ("refit_window_kept_rest", "value", V(0.02)),
    ("fall_slope", "bound", dict(max=0.0, basis=CH, note="smallest d ln p / d loading of the two window refits at 30 wt%")),
    ("dissolved_rms", "value", V(1e-3)),
    ("published_rms", "bound", dict(max=0.03, basis=CH, note="75 points, published constant")),
    ("measured_rms", "value", V(1e-3)), ("measured_over_fit", "value", V(1e-3)),
    ("joint_theta_40", "value", V(1e-3)), ("joint_low", "value", V(0.01)), ("kept_low", "value", V(1e-3)),
    ("drop_30_40", "value", V(1e-3)), ("drop_30_60", "value", V(1e-3)), ("drop_30_80", "value", V(1e-3)),
    ("cost_low_30", "value", V(1e-3)), ("cost_low_15", "value", V(1e-3)),
    *[(f"adv{t}_{form}_{end}", "value", V(1e-3)) for t in ("30", "15") for form in ("printed", "bic", "rule") for end in ("min", "max")],
    ("adv30nj_rule_min", "value", V(1e-3)), ("adv30nj_rule_max", "value", V(1e-3)),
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
    if "adv30_rule_min" in R:
        D["rule_short_30"] = 100 * (1 - R["adv30_rule_min"])
        D["rule_short_15"] = 100 * (1 - R["adv15_rule_min"])
        D["rule_over_30"] = 100 * (R["adv30_rule_max"] - 1)
        D["adv80_short_min"], D["adv80_short_max"] = 100 * (1 - R["adv80_max"]), 100 * (1 - R["adv80_min"])
    if "ratio_inhouse_60" in R:
        D["excess_inhouse_60"] = 100 * (R["ratio_inhouse_60"] - 1)
    if "dilute_min" in R:
        D["dilute_min_pct"], D["dilute_max_pct"] = 100 * (R["dilute_min"] - 1), 100 * (R["dilute_max"] - 1)
    return D


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

# the numbers typed in the opening
for text, name in (("8", "excess_min_60"), ("17", "excess_max_60"), ("9", "excess_min_40"), ("29", "excess_max_40"),
                   ("0.09", "rms_above_printed_all"), ("0.03", "rms_above_bicarbonate_all"), ("0.463", "theta_printed_60"),
                   ("0.484", "meas_min_60"), ("0.509", "meas_max_60"),
                   ("5", "rule_short_30"), ("9", "rule_short_15"), ("17", "rule_over_30"), ("5", "adv80_short_min"), ("13", "adv80_short_max"),
                   ("9", "excess_inhouse_60")):
    claims.says(text, name)

# %%
C0 = M.CONFIG
OPEN = tuple(c for c in M.CASES if c[2] == 3.5) + ((313.15, "bicarbonate", 3.0),)   # the cases with an order near 1
ABOVE = ((313.15, "bicarbonate", 2.5), (333.15, "printed", 3.0), (333.15, "bicarbonate", 2.5), (333.15, "bicarbonate", 3.0))  # the cases at the limit with a distance above round-off
ROWS = [  # (label, configuration, studies rerun)
    ("defect of the transcription: CO2 counted in the total moles", replace(C0, bound_in_total=True), ("paper",)),
    ("axes of Fig. 3 exchanged", replace(C0, swap_parity=True), ("paper",)),
    ("sign of C reversed", replace(C0, C=7.187), ("paper", "ratios", "scores", "rivals", "joint", "column", "flue", "advice", "sixth")),
    ("B 2 % smaller in size", replace(C0, B=-10584 * 0.98), ("pilot", "flue", "advice")),
    ("lean loading 0.25 instead of 0.20", replace(C0, lean=0.25), ("ratios", "column", "advice")),
    ("80 °C taken for 60 °C", replace(C0, T_design=(313.15, 353.15, 353.15)), ("ratios", "advice")),
    ("60 °C taken for 80 °C", replace(C0, T_design=(313.15, 333.15, 333.15)), ("ratios", "advice")),
    ("80 °C taken for 100 °C", replace(C0, T_hot=353.15), ("advice",)),
    ("60 °C taken for 40 °C", replace(C0, T_design=(333.15, 333.15, 353.15)), ("ratios", "advice")),
    ("gas at 1 kPa instead of 12", replace(C0, p_gas=1.0), ("ratios",)),
    ("gas at 10 kPa instead of 12", replace(C0, p_gas=10.0), ("ratios", "advice")),
    ("end of the stated range read as 0.50", replace(C0, border=0.50), ("flue",)),
    ("entering gas taken as dry", replace(C0, wet_gas=False), ("pilot",)),
    ("K_h = 0 on the sixth set", replace(C0, kh_factor=0.0), ("sixth",)),
    ("three times K_h", replace(C0, kh_factor=3.0), ("paper", "ratios", "scores", "rivals", "switch", "flue", "column", "pilot", "fit", "joint", "advice")),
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
    ("averaged face values on the 4 cases above round-off", replace(C0, column=(("second_order", True),), column_cases=ABOVE), ("grid",)),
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
# **What the page does not claim.** That the paper is wrong or its fit poor: it states its range and gives an
# explanation for the largest deviations. That one of the laboratories is right, or why they differ. That $K_h$ is a thermodynamic
# constant. Anything outside 25 to 120 °C and 15 to 30 wt%, near a loading of 1, or about DEA, MDEA, a stripper or energy use. That
# in a real column, with its temperature maximum, the curves touch at the gas inlet.

# %% [markdown]
# ## What pymrm adds
#
# Nothing to the formula. pymrm solves the column with both inlets given at opposite ends in one Newton solve; at one
# temperature and with a constant coefficient a quadrature gives the same numbers, as shown. The solver becomes useful once the
# temperature or the flows vary along the column.
#
# Beyond the sources read here the page calculates the size of the deviation in loading and in solvent rate, and fits one
# temperature-dependent equilibrium constant (two numbers), tried on five sets of measurements and on a sixth kept apart. Whether others have done so before is not claimed. The explanation, the reaction and a scheme that holds it are in the sources named above.

# %% [markdown]
# ## Reuse

# %%
_jou = [x for x in B["_adv80"] if x[0] == "Jou"]
_jou_near = min(_jou, key=lambda x: max(M.ADV_NEAR_P[0] - x[1], x[1] - M.ADV_NEAR_P[1], 0))
_mid = [x[4] for x in B["_adv80"] if x[0] in ("Shen and Li", "Lee") and 8 <= x[1] <= 15]
_jou_near = (f"Jou's nearest point, {_jou_near[1]:.1f} kPa, gives {_jou_near[4]:.3f}, and at 8 to 15 kPa the {len(_mid)} points of Shen and Li and Lee "
             f"lie within {100 * max(abs(x - 1) for x in _mid):.1f} %; Jou's point at {max(_jou, key=lambda x: x[1])[1]:.0f} kPa gives {max(_jou, key=lambda x: x[1])[4]:.3f}.")
_six80 = " and ".join(f"{x[5]:.3f} at {x[2]:.1f} kPa and {100 * x[0]:.0f} wt% ({'too much' if x[5] > 1 else 'too little'} solvent)" for x in B["_sixth_rule"] if x[1] == 80 and x[2] <= M.ADV_NEAR_P[1])
_hot_low = min(B["_adv100"], key=lambda x: x[4])
display(Markdown(
    f"- **Functions.** `pressure(theta, T, w)` and `loading(p, T, w)` in `model.py`, with kPa, K and the weight fraction of MEA; `bicarbonate=False` gives the "
    f"printed formula. They stop outside 25 to 120 °C, 15 to 30 wt% and impossible loadings or pressures (the range they accept, not one in which the rule was tested), and warn outside 0.02 to 0.48 (printed formula) or outside 0.02 to "
    f"{M.FIT_MAX:.3f}, the largest loading in the fit of the constant (version with bicarbonate). A pressure in bar or mbar raises nothing: give kPa.\n"
    f"- **One formula for the whole column.** As printed if neither form gives a loading above about 0.45 at the rich end, otherwise the version with bicarbonate everywhere; "
    f"do not switch inside the column. Tested above against the measured sets with a lean loading of {M.CONFIG.lean:.1f}, at 40 and 60 °C and 3 to 16 kPa, the least solvent rate of this rule is {B['adv30_rule_min']:.3f} to {B['adv30_rule_max']:.3f} of that with the "
    f"measured loading at 30 wt% ({B['adv30nj_rule_min']:.3f} to {B['adv30nj_rule_max']:.3f} without Jou) and {B['adv15_rule_min']:.3f} to {B['adv15_rule_max']:.3f} at 15 wt%: "
    f"up to {D0['rule_short_30']:.1f} % too little solvent at 30 wt% and {D0['rule_short_15']:.1f} % at 15 wt%, and against Jou up to {D0['rule_over_30']:.0f} % too much. "
    f"At {M.celsius(M.CONFIG.T_design[2])} °C the rule takes the printed formula at the measured points between {M.ADV_NEAR_P[0]:.0f} and {M.ADV_NEAR_P[1]:.0f} kPa and asks for "
    f"{D0['adv80_short_min']:.0f} to {D0['adv80_short_max']:.0f} % too little (ratio {B['adv80_min']:.3f} to {B['adv80_max']:.3f}; Shen and Li, Dugas, Lee). {_jou_near} "
    f"The sixth set, kept apart, gives there {_six80}. "
    f"At {M.celsius(M.CONFIG.T_hot)} °C only {B['adv100_sets']} of the five sets ({_hot_low[0]}) has points between {M.ADV_TABLE_P[0]} and {M.ADV_TABLE_P[1]:.0f} kPa, with the ratio {B['adv100_min']:.3f} at {_hot_low[1]:.1f} kPa; "
    f"the {len(B['_fig2_hot'])} markers of Fig. 2 of the paper there (15 wt%) give {B['fig2_hot_min']:.2f} to {B['fig2_hot_max']:.2f}, the lowest at a measured loading of {min(B['_fig2_hot'], key=lambda x: x[3])[1]:.2f}, close to the lean one. "
    f"A higher lean loading makes all these errors larger. Calculate both forms at the rich end, and allow a margin for the strength, the temperature and the lean loading at hand.\n"
    f"- **A published model with carbonate.** Hoff (2003, pp. 57 to 62) also holds carbonate and solves a fourth order polynomial; the model is limited to the range where it "
    f"was fitted, MEA 15 to 30 wt%, 25 to 80 or 100 °C and CO2 pressures up to 100 kPa (p. 72), and for MEA he asks of it loadings from 0 to 0.5 (p. 68).\n"
    f"- **Which condition counts.** Take the pressure and the temperature at the place where the column comes closest to equilibrium. At one temperature that "
    f"is the gas inlet. With a temperature maximum the equilibrium loading falls from the absorber bottom to a minimum and rises again towards the top (Notz et al. 2012, p. 100), so check the whole profile.\n"
    f"- **A quick check.** Compare the two forms at the rich end: `(loading(p, T, w) - lean) / (loading(p, T, w, False) - lean)` is the least solvent rate of the printed formula "
    f"divided by that of the version with bicarbonate at one temperature. It shows how much the bicarbonate matters, not which laboratory is right: at 12 kPa and 40 °C Jou's points give a much "
    f"larger ratio. At 60 °C and 3 kPa it gives {B['quick_60_3']:.3f}, while the ratio of the printed formula to Shen and Li and to Dugas is {B['shen_60_3']:.3f} and {B['dugas_60_3']:.3f}.\n"
    f"- **Related pages:** `F3.9` (a membrane tube with 30 wt% MEA and a digitised equilibrium curve), `C2.24` (a rate law in loaded MEA and what its error means for a "
    f"packing height), `C2.25` (piperazine), `F3.5` (absorption into an amine film with its equilibria)."))

# %%
lean = 0.2
for T, p in ((323.15, 8.0), (333.15, 12.0), (333.15, 3.0)):
    a, b = M.loading(p, T, 0.30, bicarbonate=False), M.loading(p, T, 0.30)
    print(f"{M.celsius(T)} °C, {p:4.1f} kPa: printed {a:.4f}, with bicarbonate {b:.4f}, ratio of least solvent rates {(b - lean) / (a - lean):.3f}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Ardagh et al. (2019): how fast is it worth switching a catalyst?"
# description: "A catalyst whose binding energy is switched by a square wave, rebuilt from the paper: in the well-mixed model the rate levels off with frequency, and in a porous layer diffusion of the reactant leaves about half of the gain."
# categories: [sec:C, struct:S4, struct:S1, tier:T1, data:tier3]
# date: 2027-01-01
# ---
#
# # Ardagh et al. (2019): how fast is it worth switching a catalyst?
#
# **Catalog ID:** `C1.7` · **Structures:** `S4`, `S1` · **Tier:** T1
#
# **Switching the binding energy of a catalyst to and fro can beat the best steady catalyst: 108 times in the
# well-mixed model of Ardagh et al. (2019), for a square wave of 0.6 eV. In that model the rate levels off when the
# switching gets faster and does not fall again; the fall in their table, for this wave near $10^7$ Hz, comes out of
# the same equations when a run is stopped after about $2\times10^5$ cycles. In a porous catalyst the reactant must
# also diffuse in. In the layer of 0.5 mm computed here about half of the gain is left, and switching at 10 Hz already
# gives almost two thirds of what any faster switching can give. How much is left follows from the usual test for
# diffusion in a catalyst pellet, with the cycle-averaged rate in it.**
#
# *Conditions.* Model reaction A = B at 150 °C, 100 bar of A and 1 % yield of B; slope of the activation energy
# $\alpha = 0.8$. The layer is this page's addition: a slab open on one side, effective diffusivity
# $3\times10^{-8}$ m²/s (chosen), and the site density of the paper's supporting information taken per volume of
# pellet. The model is a calculation: neither the paper nor this page shows a catalyst that is switched like this.
#
# *What the paper says about its runs.* The paper states that its averages were taken after the oscillation had become
# stable (pp. 6933 and 6935), and it does not print the number of cycles behind the table. So the run length is a
# reading that gives the printed numbers, not a known cause.

# %% [markdown]
# ## Background
#
# The **binding energy** says how strongly a molecule holds on to the surface. A catalyst that binds weakly makes the
# product slowly, one that binds strongly lets it go slowly. The rate against the binding energy is therefore a curve with a
# top, the **volcano curve**, and a steady catalyst can do no better than that top. The rate is counted as **turnover
# frequency**: molecules of product per active site per second.
#
# Ardagh, Abdelrahman and Dauenhauer (2019) ask what happens when the binding energy itself is switched between a strong and
# a weak value, by strain or an electric field for instance. In the strong half of the cycle the surface fills with product, in the
# weak half it lets the product go. The **amplitude** is the distance between the two values. They simulate a well-mixed
# reactor and find average rates far above the volcano top. They call the range of frequencies with the highest rate the
# *resonance* band; in a graph it is a flat level between two edges, not a sharp peak. Their advice for a physical system is a frequency
# "above 10 Hz (and preferably 100−1000 Hz)" (p. 6934).
#
# This page asks how fast it is worth switching. Two things are computed: where the upper edge of the band comes from, and how much
# of the gain is left when the reactant must diffuse into a porous layer.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C1.7-ardagh-switched-catalyst-layer"  # equals the page directory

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
# Imports. pymrm (inside model.py): construct_grad, construct_div, NumJac and newton for the porous layer, and
# find_roots. numpy and scipy: the surface kinetics, the exact periodic state and the stopped runs.
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v`` (``T``: power of ten, n digits)."""
    def fill(m):
        name, _, fmt = m.group(1).partition(":")
        if fmt.startswith("T"):
            a, b = f"{v[name]:.{int(fmt[1:]) - 1}e}".split("e")
            return f"${a}\\times10^{{{int(b)}}}$"
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", fill, text)))


# %% [markdown]
# ## The published model
#
# Three reversible steps on the surface (Eqs. 3 to 5): A adsorbs, A\* turns into B\*, B\* desorbs. With $\theta$ the
# part of the sites that is covered and $\theta_*$ the empty part (Eq. 6), the rates per site are
#
# $$r_1 = k_{1f}\,p_A\theta_* - k_{1r}\theta_A,\qquad r_2 = k_{2f}\theta_A - k_{2r}\theta_B,\qquad
# r_3 = k_{3f}\theta_B - k_{3r}\,p_B\theta_* .$$
#
# All constants follow from one number $x$ (eV), the binding energy of B\* relative to its base value, positive for
# stronger binding. The supporting information (SI, pp. S2 to S4) prints them as
#
# $$BE_A = 1.3 + 0.5\,x,\quad BE_B = 1.0 + x\ \text{(eV)},\quad \Delta H_{sr} = \Delta H_{ovr} + BE_A - BE_B,\quad
# E_a = \alpha\,\Delta H_{sr} + E_0,$$
#
# so the binding of A\* moves half as much as that of B\*. Adsorption has no barrier and a prefactor of
# $10^6$ 1/(bar s); the surface step and both desorption steps have $10^{13}$ 1/s. The gas is perfectly mixed
# (Eqs. 7 and 8): $dp_B/dt = -D\,p_B + n_sRT\,r_3$, with $D$ the flow over the volume and $n_s$ the sites per volume, and the
# flow is chosen so that the outlet holds 1 % B.
#
# | symbol | meaning | in `model.py` |
# |---|---|---|
# | $x$, $\alpha$, $E_0$ | relative binding energy, slope and offset of the activation energy | `Kinetics` |
# | square wave | strong value for half a period, weak value for the other half | `Wave(strong, weak)` |
# | $k_{1f} \ldots k_{3r}$ | rate constants | `Kinetics.constants(x)` |
# | TOF | turnover frequency, 1/s per site (Eq. 2) | returned by every route |
# | $n_s$, $L$, $D_e$, $c$ | sites per pellet volume, depth, effective diffusivity, gas concentration | `LayerData` |
# | $y$ | mole fraction of B in the gas | `y` |
#
# **The porous layer (not in the paper).** Open at one face to gas with 1 % B, sealed at the other. A and B diffuse one for
# one through the pores and every site inside sees the local gas. Adsorption is much faster than the other steps, so empty sites
# are rare and $\theta_A = 1-\theta_B$:
#
# $$\frac{1}{\sigma}\frac{\partial y}{\partial t} = \frac{1}{\tau_s}\frac{\partial^2 y}{\partial \xi^2} + r_3,\qquad
# \frac{\partial\theta_B}{\partial t} = k_{2f}(1-\theta_B) - k_{2r}\theta_B - r_3,\qquad
# r_3 = (1-y)k_{3f}\theta_B - y\,k_{1r}(1-\theta_B).$$
#
# $\tau_s = n_sL^2/(D_e c)$ is the time in which diffusion, at full driving force, supplies one molecule per site;
# $\sigma$ is the number of sites per gas molecule in the pores.

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | value | source |
# |---|---|---|
# | temperature, feed | 150 °C, 100 bar A | paper p. 6931 |
# | $\alpha$; $E_0$; $\Delta H_{ovr}$ | 0.8; 102 kJ/mol; −20 kJ/mol | p. 6935, SI p. S2 |
# | sites; catalyst density | 20×10⁻⁶ mol/g; 3.578 g/mL | SI p. S4 |
# | wave of 0.6 eV | −0.10 to +0.50 eV | p. 6931 |
# | waves of other amplitudes | the pair with the highest level rate | CHOSEN: the paper says "extrapolated linear fits" (p. 6935) without numbers for the table; this rule returns the printed pair at 0.6 eV within 0.01 eV |
# | $D_e$ | 3×10⁻⁸ m²/s | CHOSEN: a bulk value of 2 to 3×10⁻⁷ m²/s for a light gas at 100 bar, times porosity 0.4, over tortuosity 3 |
# | porosity; depth | 0.4; 0.5 mm | CHOSEN; a sphere of 3 mm has the same volume per outer surface |
#
# **Assumptions of the layer, one line each.** No film outside the layer, so the rates are upper limits. One temperature
# throughout. A flat slab; a sphere is a row in the table of R4. A and B change places one for one at constant pressure.
# The 3.578 g/mL is taken as the density of the porous pellet; the SI prints only "g-cat/mL-cat", and sites counted for 40 %
# pores are another row of that table.
#
# **Two statements of the paper that we do not use.** The base surface enthalpy of 0 kJ/mol (p. 6935) differs from the
# value that the printed binding energies and $\Delta H_{ovr}$ give, and which the SI listing computes; both are scored in
# *The data*. The text gives both 100 and 60 1/s for the same two points of Fig. 2A (pp. 6931 and 6933).

# %%
K = M.BASE                                   # alpha 0.8, E0 102 kJ/mol, 150 C (paper p. 6935, SI pp. S2-S4)
WAVE = M.Wave(0.5, -0.1)                     # eV, printed end points of the 0.6 eV wave (p. 6931)
LAYER = M.LayerData(depth=0.5e-3, de=3e-8, porosity=0.4)    # m, m2/s, -: CHOSEN; sites from SI p. S4
THIN = replace(LAYER, depth=25e-6)           # m, a thin layer for comparison, CHOSEN
SPHERE = replace(LAYER, depth=1.5e-3)        # m, radius of the 3 mm sphere
DE_BULK = 2.25e-7                            # m2/s, bulk value behind the chosen De (De x 3 / 0.4)
N_RUN = 2e5                                  # cycles of the stopped run, the one fitted number of R3
START_PRINTED = 0.2609                       # 1/s, Table S1, rate of the unswitched catalyst
K_TEXT = replace(K, be_a0=1.0 + 20.0 / 96.485)    # surface enthalpy of 0 kJ/mol at the base state (text, p. 6935)
AMPS = [round(0.1 * j, 1) for j in range(1, 11)]
WAVES = [M.best_wave(K, a) for a in AMPS]
X_TOP, STATIC = M.static_optimum(K)
LEVEL = M.plateau(K, WAVE)
print(f"surface enthalpy at the base state: {K.surface_enthalpy(0) / 1e3:.2f} kJ/mol from the printed energies")
print(f"volcano top: {STATIC:.4f} 1/s at x = {X_TOP:.4f} eV;  sites {M.N_SITES:.2f} mol/m3, gas {LAYER.gas:.0f} mol/m3")
print(f"supply time {LAYER.tau_supply:.4f} s at {LAYER.depth * 1e3:g} mm, {THIN.tau_supply * 1e3:.3f} ms at {THIN.depth * 1e6:g} um;"
      f"  sites per gas molecule {LAYER.sigma:.4f}")
print("free choice against the printed 0.6 eV pair: " + "{0.weak:+.3f} to {0.strong:+.3f} eV".format(M.best_wave(K, 0.6, printed=False)))

# %% [markdown]
# ## The data
#
# Table S1 of the SI (p. S24): the cycle-averaged turnover frequency at 15 frequencies and 11 amplitudes. These are **simulated
# values of the authors, not measurements**. The paper's figures show more runs of the same kind (Figs. 3B, 3D, 4B, 4D, 4F, 5D
# and SI Figs. S2 to S9); they are not used in any score here. For the 0.6 eV wave Fig. 3B and Table S1 differ at low
# frequency: we read about 2.7 and 11.4 1/s at 1 and 10 Hz from the figure (to about 2 %), where the table prints 1.001 and 8.030.

# %%
table = load_data("ardagh-2019-table-s1.csv", page=PAGE)
print(cite_data(load_meta("ardagh-2019-table-s1.csv", page=PAGE)))
LOG_F = table["log10_frequency_hz"].to_numpy(float)
TAB = table.to_numpy(float)[:, 2:]           # amplitudes 0.1 to 1.0 eV
# The page's functions against values computed by another script, before the first result.
CHECK = assert_check_values(M.check_rows(LOG_F, TAB), page=PAGE)


def reading(kin, waves=None, tol=0.10):
    """Level rates and all rows to 1e5 Hz against Table S1, and five printed rates, for one reading of the kinetics."""
    waves = WAVES if waves is None else waves
    rows = LOG_F <= 5
    ours = np.array([[M.periodic_mean(kin, w, 10.0**e) for w in waves] for e in LOG_F[rows]])
    dev = ours / TAB[rows] - 1
    one = replace(kin, alpha=1.0)
    five = np.array([M.static_optimum(kin)[1], M.plateau(kin, WAVE), M.plateau(one, WAVE),
                     M.plateau(one, M.Wave(0.75, -0.25)), M.plateau(one, M.Wave(1.08, -0.42))])
    level = LOG_F[rows] >= 3
    return {"dev": dev, "level": int((abs(dev[level]) <= tol).sum()), "all": int((abs(dev) <= tol).sum()),
            "level_low": float(dev[level].min()), "level_high": float(dev[level].max()),
            "margin": float(abs(abs(dev) - tol).min()), "five": five,
            "n_five": int((abs(five / FIVE - 1) <= tol).sum()), "static": five[0], "rate": five[1],
            "gain": five[1] / five[0]}


FIVE = np.array([0.2609, 29.43, 52.0, 2074.0, 2.0e5])      # SI p. S24 (two), paper p. 6933 (three)
LISTING = "SI listing (used here)"


def five_rates(kin):
    """The five printed rates for a reading; its volcano top is nan when the curve has none within 0.5 eV of zero."""
    one = replace(kin, alpha=1.0)
    scan = np.array([M.static_tof(kin, x) for x in np.linspace(-0.5, 0.5, 2001)])
    return np.array([scan.max() if 0 < scan.argmax() < 2000 else np.nan, M.plateau(kin, WAVE), M.plateau(one, WAVE), M.plateau(one, M.Wave(0.75, -0.25)),
                     M.plateau(one, M.Wave(1.08, -0.42))])


READ = {LISTING: K, "surface enthalpy 0 at the base state (text, p. 6935)": K_TEXT,
        "A* moves twice as much as B*": replace(K, slope_a=2.0), "A* moves as much as B*": replace(K, slope_a=1.0),
        "opposite sign of BE_A - BE_B": replace(K, sign=-1.0),
        "E0 = 101.75 kJ/mol (fitted by us, not printed)": replace(K, e0=101.75e3)}
print("printed rates, 1/s:" + " " * 35 + "".join(f"{v:>10.4g}" for v in FIVE) + "   within 10 %")
for name, kin in READ.items():
    v = five_rates(kin)
    print(f"  {name:<52}" + "".join(f"{u:>10.4g}" for u in v) + f"   {int((abs(v / FIVE - 1) <= 0.1).sum())} of 5")
SYM = {x0: reading(K, [M.Wave(x0 + a / 2, x0 - a / 2) for a in AMPS])["level"] for x0 in (0.02, X_TOP, 0.04, 0.05)}
print("waves symmetric about a fixed point, level rates within 10 %: "
      + ", ".join(f"{x:.3f} eV {n} of 30" for x, n in SYM.items()))

# %% [markdown]
# The columns are the volcano top (nan: no top within 0.5 eV of zero) and the level rate at 0.6 eV (Table S1), and the level rates at $\alpha = 1$ for 0.6, 1.0
# and 1.5 eV (p. 6933); every reading uses the same end points, so one thing changes per row. The SI listing is used from here on.
# The symmetric waves are scored because p. 6935 describes both symmetric and asymmetric data for the heat maps.
#
# Of the rows of `check_values.csv`, the `table_pass10_*`, `run2e5_*` and `implied_cycles_*` rows rest on the reading of R3, and the
# rows of the layer at a finite frequency use the same equations and the same kind of time elements as the page. Those guard the
# transcription only. The rows at $\alpha = 1$ use end points rounded to 0.01 eV. The independent checks are in *Validation*.

# %% [markdown]
# ## PyMRM implementation
#
# Four routes; only the third carries pymrm operators.
#
# 1. **Exact periodic state at fixed gas** (`periodic_mean`, NumPy). In each half period the surface balance is linear in the two
#    coverages, so the state after half a period is a matrix exponential. Two of them and one 2×2 solve give the state that
#    repeats, without a time step. For infinitely fast switching the surface sees the average of the two sets of rate constants (`plateau`).
# 2. **A run that stops** (`cycles_to_yield`, `stopped_run`, SciPy). Stirred reactor with its gas balance, from the steady state
#    of the unswitched catalyst, with averaged constants (a cycle is much shorter than the run).
# 3. **The porous layer** (`SwitchedLayer`, pymrm). The unknown `c[nt, nx, 2]` holds the gas composition and the coverage at all times of one
#    period and all depths, and one `newton` solve returns the periodic state. `construct_grad` and `construct_div` act on the
#    depth axis of this array, `NumJac` supplies the Jacobian of the switched surface in every cell, and a periodic collocation
#    matrix (3-node Radau, SciPy) stands for the time derivative. Boundary conditions with the outward normal: $\partial y/\partial\xi = 0$ at the centre,
#    $y = 0.01$ at the open face. Newton is kept within `bounds=(-0.1, 1.1)` and its `success` is checked.
# 4. **Closed first integral of the layer** for infinitely fast switching (`layer_fast`): one quadrature, no grid.

# %%
probe = M.SwitchedLayer(K, WAVE, LAYER, 10.0, nx=8, n_el=4)
state = np.random.default_rng(0).uniform(0.2, 0.8, probe.shape)


def jacobian_error(model, source=1.0):
    """Largest relative mismatch of the Jacobian (``source``: factor on the Jacobian of the surface rates)."""
    def fun(c):
        g, jac = model.residual(c)
        return g, model.linear - source * (model.linear - jac)
    return check_jacobian(fun, state)["max_rel_error"]


t0 = time.time()
LAY10 = M.SwitchedLayer(K, WAVE, LAYER, 10.0)
LAY10.solve()
print(f"one periodic solve: {LAY10.c.size} unknowns, TOF {LAY10.rate:.3f} 1/s at 10 Hz (here {time.time() - t0:.2f} s)")

# %% [markdown]
# ## Results
#
# ### R1. The printed level rates come back from the printed constants

# %%
R1 = reading(K)
worst = np.unravel_index(abs(R1["dev"]).argmax(), R1["dev"].shape)
OFF4 = R1["dev"][LOG_F[LOG_F <= 5] == 4][0]
CYC10, CYC1000 = M.reactor_cycle(K, WAVE, 10.0), M.reactor_cycle(K, WAVE, 1000.0, 400)
say("Rows $10^3$ to $10^5$ Hz: **<<n:d>> of 30 cells within 10 %** (<<a:+.1f>> to <<b:+.1f>> %). At $10^4$ Hz every amplitude is low, by "
    "<<c:.1f>> to <<d:.1f>> %; we did not find the cause. All rows up to $10^5$ Hz: **<<m:d>> of 100**, against 90 that we had asked for before the "
    "SI was opened, so this check is **missed**. The rows below $10^3$ Hz give <<k:d>> of 70, and the worst cell is <<wa:.1f>> eV at $10^{<<we:.0f>>}$ Hz (<<wd:+.0f>> %).",
    n=R1["level"], a=100 * R1["level_low"], b=100 * R1["level_high"], c=-100 * OFF4.max(), d=-100 * OFF4.min(), m=R1["all"],
    k=R1["all"] - R1["level"], wa=AMPS[worst[1]], we=LOG_F[worst[0]], wd=100 * R1["dev"][worst])
say("Within a cycle at 0.6 eV: at 10 Hz the rate at the reactor outlet swings between <<a:.1f>> and <<b:.1f>> 1/s (paper, p. 6931: 3 to 19); at 1000 Hz the coverage "
    "of B\\* stays between <<c:.3f>> and <<d:.3f>> (paper, p. 6932: 0.29 to 0.32).",
    a=CYC10["rate"][0], b=CYC10["rate"][1], c=CYC1000["theta_B"][0], d=CYC1000["theta_B"][1])

# %% [markdown]
# ### R2. In the periodic state there is no upper edge

# %%
SCAN = np.arange(-4, 12.01, 0.5)             # log10 f; the table ends at 10, the paper's Fig. 3B at 11
CURVES = np.array([[M.periodic_mean(K, w, 10.0**e) for e in SCAN] for w in WAVES])


def flat(rate, logs=np.arange(4, 11.01, 0.5)):
    """Relative spread of a rate over the logarithms of frequency ``logs``."""
    v = np.array([rate(10.0**e) for e in logs])
    return float(np.ptp(v) / v.max())


def step_down(curves):
    """Largest relative fall between neighbouring frequencies."""
    return float(max(0.0, -(np.diff(curves) / curves[:, :-1]).min()))


FLAT = flat(lambda f: M.periodic_mean(K, WAVE, f))
FAST_GAP = abs(M.periodic_mean(K, WAVE, 1e11) / LEVEL - 1)
DOWN = step_down(CURVES)
F_EVEN = [10.0**find_roots(lambda e, w=w: M.periodic_mean(K, w, 10.0**e) / STATIC - 1, -4, 4)["roots"][0] for w in WAVES]
say("At 0.6 eV the exact periodic rate is <<a:.2f>> 1/s at $10^3$ Hz and <<b:.2f>> from $10^4$ to $10^{11}$ Hz, **<<g:.0f>> times the volcano top** "
    "(<<s:.4f>> 1/s). For the ten amplitudes of the table, in steps of half a decade from $10^{-4}$ to $10^{12}$ Hz, no step to a higher frequency lowers the rate by more than "
    "$10^{-5}$ of its value (here <<d:.1e>>). Slow switching is no gain: below <<f:.2f>> Hz at 0.6 eV (<<f1:.2f>> to <<f2:.2f>> Hz over the amplitudes) the average lies under the volcano top. "
    "The table prints 29.43 at $10^6$, 3.078 at $10^7$ and 0.2700 at $10^8$ Hz for this wave.",
    a=M.periodic_mean(K, WAVE, 1e3), b=LEVEL, g=LEVEL / STATIC, s=STATIC, d=DOWN, f=F_EVEN[5], f1=min(F_EVEN), f2=max(F_EVEN))

# %% [markdown]
# The paper describes the fall in the text: "Above the resonance frequency band, the average turnover frequency decreases before
# stabilizing at 10⁻¹ s⁻¹ at a waveform frequency of ∼10¹¹ Hz, the TOF_B associated with optimal conditions of the static system at the volcano
# curve optimum" (p. 6932).
#
# **Known from later work.** That the rate becomes constant at high frequency is known. Foley and Razdan (2024) call it the quasi-static
# mechanism, describe it with time-averaged rate constants, and write that "the phenomenon of optimal frequency bands is not a general, or
# defining, feature of programmable catalysis"; for other scaling relations they do find such a band. So the level rate here holds for the
# printed relation (A\* moves half as much as B\*), a square wave and 1 % yield. Canavan, Abdelrahman, Foley and Dauenhauer
# (2025) report "fixed TOF at high applied frequency".
#
# ### R3. One number of cycles gives the printed fall
#
# Start the reactor with the unswitched catalyst at the volcano top, switch, and stop after a number of cycles; the flow is such that
# the outlet then holds 1 % B. How many cycles give each printed value? An entry can tell only when it lies part-way: at least 0.0005 1/s
# above the start value and at most 95 % of the way to the level rate. That leaves 24 of the 60 cells from $10^5$ to $10^{10}$ Hz.

# %%
def runs(**options):
    """Cycles, time and drift implied by the part-way cells of Table S1."""
    cells = M.implied_runs(K, WAVES, LOG_F, TAB, START_PRINTED, **options)
    return cells, {q: np.array([c[q] for c in cells]) for q in ("cycles", "time", "drift")}


def near(v, target, part=0.20):
    """How many values lie within ``part`` of ``target``."""
    return int((abs(v / target - 1) <= part).sum())


CELLS, RUN = runs()
RUN_LOW, RUN_HIGH, RUN_FIXED = runs(x0=0.02)[1], runs(x0=0.04)[1], runs(fixed_flow=True)[1]
best_time = max(near(RUN["time"], t) for t in np.geomspace(RUN["time"].min(), RUN["time"].max(), 4001))
best_drift = max(near(RUN["drift"], t) for t in np.geomspace(RUN["drift"].min(), RUN["drift"].max(), 4001))
i_odd = int(abs(np.log(RUN["cycles"] / N_RUN)).argmax())
ODD, REST = CELLS[i_odd], np.delete(RUN["cycles"], i_odd)
say("**<<n:d>> of <<m:d>> cells give a number within 20 % of $2\\times10^5$** (median <<md:T3>>). One cell stands apart, <<oa:.1f>> eV at $10^{<<oe:.0f>>}$ Hz with <<on:T2>>; "
    "the others span <<a:T3>> to <<b:T3>>, over five decades of frequency and printed rates from <<pa:.4g>> to <<pb:.4g>> 1/s.",
    n=near(RUN["cycles"], N_RUN), m=len(CELLS), md=np.median(RUN["cycles"]), oa=AMPS[ODD["column"]], oe=ODD["log_f"], on=ODD["cycles"],
    a=REST.min(), b=REST.max(), pa=min(c["printed"] for c in CELLS), pb=max(c["printed"] for c in CELLS))
say("**Rivals on the same cells.** One fixed time of running: <<t1:T2>> to <<t2:.1f>> s, at most <<tn:d>> cells within 20 % of any one value. One fixed change of the "
    "reported rate per cycle: <<d1:T2>> to <<d2:T2>>, at most <<dn:d>> cells. One number of cycles with the flow kept at its final value: <<f1:.0f>> to <<f2:T2>> cycles, <<fn:d>> cells within 20 % of $2\\times10^5$. "
    "**The start state is a reading too.** The count is for the volcano top, <<x0:.4f>> eV. Starting at 0.02 eV gives <<a:d>> of 24 within 20 % (median <<am:T3>>), at 0.04 eV <<b:d>> of 24 (median <<bm:T3>>).",
    t1=RUN["time"].min(), t2=RUN["time"].max(), tn=best_time, d1=RUN["drift"].min(), d2=RUN["drift"].max(), dn=best_drift, f1=RUN_FIXED["cycles"].min(),
    f2=RUN_FIXED["cycles"].max(), fn=near(RUN_FIXED["cycles"], N_RUN), x0=X_TOP, a=near(RUN_LOW["cycles"], N_RUN), am=np.median(RUN_LOW["cycles"]),
    b=near(RUN_HIGH["cycles"], N_RUN), bm=np.median(RUN_HIGH["cycles"]))

# %%
HIGH = LOG_F >= 6


def stopped(cycles, x0=None, rtol=1e-7):
    """Rates of runs of ``cycles`` cycles for the 50 cells from 1e6 to 1e10 Hz, and those within 10 % of the table."""
    v = np.array([[M.stopped_run(K, w, 10.0**e, cycles, X_TOP if x0 is None else x0, rtol=rtol) for w in WAVES] for e in LOG_F[HIGH]])
    ok = abs(v / TAB[HIGH] - 1) <= 0.10
    return v, ok


STOP, STOP_OK = stopped(N_RUN)
at_start = int((abs(TAB[HIGH] / START_PRINTED - 1) <= 0.10).sum())
PER_OK = int((abs(CURVES[:, np.isin(SCAN, LOG_F[HIGH])].T / TAB[HIGH] - 1) <= 0.10).sum())
MISS = [(AMPS[j], LOG_F[HIGH][i], STOP[i, j], TAB[HIGH][i, j]) for i, j in zip(*np.nonzero(~STOP_OK))]
say("**Runs of $2\\times10^5$ cycles for all 50 cells from $10^6$ to $10^{10}$ Hz:** <<n:d>> within 10 % of the print. That count says less than it seems, because <<s:d>> of the cells lie within 10 % of the start value in any case; "
    "the periodic state gives <<p:d>>. The misses, ours against printed: " + "; ".join(f"{a:.1f} eV at $10^{{{e:.0f}}}$ Hz, {v:.3g} against {t:.4g}" for a, e, v, t in MISS) + " 1/s.",
    n=int(STOP_OK.sum()), s=at_start, p=PER_OK)
SETTLE = {e: M.cycles_to_yield(K, WAVE, 10.0**e, 0.99 * LEVEL, X_TOP)["cycles"] for e in (5, 7)}
AT = M.cycles_to_yield(K, WAVE, 1e7, STOP[1, 5], X_TOP)
say("The paper states that \"the average TOF was calculated via integration over a range of time after the system reached stable oscillation\" (p. 6933) and that TOFs were calculated \"when the system "
    "oscillation was centered on 1.0% yield of B and after the reactor had achieved oscillatory steady state, defined as a steady time-averaged turnover frequency\" (p. 6935). It does not print the number of cycles behind the "
    "table; the SI listing for the switched catalyst (p. S6) has `Nosc = 11` as an example, with half a period of 5000 s and a fixed flow. So this is a reading that gives the printed numbers, not a known cause. "
    "At $10^7$ Hz and 0.6 eV our run needs about <<a:T2>> cycles to come within 1 % of the level rate; at $10^5$ Hz it needs <<b:T2>>. After $2\\times10^5$ cycles at $10^7$ Hz the reported rate still is <<r:.1f>> 1/s, "
    "<<q:.0f>> % of the level, while it changes by only <<d:T2>> of its value per cycle.", a=SETTLE[7], b=SETTLE[5], r=STOP[1, 5], q=100 * STOP[1, 5] / LEVEL, d=AT["drift"])

# %% [markdown]
# ### R4. In a porous layer about half of the gain is left

# %%
LOGS = [-1, 0, 0.5, 1, 1.5, 2, 3, 4, 6]      # log10 f of the layer solves
THICK = {e: M.layer_rate(K, WAVE, LAYER, 10.0**e) for e in LOGS}
SLIM = {e: M.layer_rate(K, WAVE, THIN, 10.0**e) for e in (1, 2, 3, 6)}
FAST, Y_CENTRE = M.layer_fast(K, WAVE, LAYER)
LOG_RUN = np.r_[4, 5, 6, np.arange(6.25, 8.3, 0.125), 9, 10]
LINE_RUN = [M.stopped_run(K, WAVE, 10.0**e, N_RUN, X_TOP, rtol=1e-6) for e in LOG_RUN]
LOG_LINE = np.r_[np.arange(-4, 4, 0.1), 4, 12]
LINE_PER = [M.periodic_mean(K, WAVE, 10.0**e) for e in LOG_LINE]
LINE_LAYER = np.arange(-4, 4.01, 0.1)
FROZEN = [M.layer_frozen(K, WAVE, LAYER, 10.0**e) for e in LINE_LAYER]

fig, ax = plt.subplots(figsize=(8.6, 4.9))
ax.loglog(10.0**LOG_LINE, LINE_PER, color="#1f4e8c", lw=2.2)
ax.loglog(10.0**LOG_RUN, LINE_RUN, color="#c2571a", lw=1.8, ls="--")
ax.loglog(np.r_[10.0**LINE_LAYER, 1e12], np.r_[FROZEN, FAST], color="#2a7f62", lw=2.2)
ax.loglog(10.0**np.array(LOGS), list(THICK.values()), "s", ms=5, color="#2a7f62")
ax.loglog(10.0**LOG_F, TAB[:, 5], "o", ms=6, mfc="white", mec="black", zorder=5)
ax.axhline(STATIC, color="0.45", lw=1.2, ls=":")
ax.text(3e7, 38, "well mixed, periodic state", color="#1f4e8c")
ax.text(2.2e7, 1.6, "well mixed, stopped after\n$2\\times10^5$ cycles", color="#c2571a")
ax.text(1.4e2, 7.2, "porous layer of 0.5 mm", color="#2a7f62")
ax.text(2e-4, 0.3, "best steady catalyst", color="0.35")
ax.annotate("Table S1 of the paper", (1e-1, 0.1695), xytext=(3, 0.085), arrowprops=dict(arrowstyle="-", color="black"))
ax.set(xlabel="switching frequency (Hz)", ylabel="cycle-averaged turnover frequency (1/s per site)", xlim=(1e-4, 1e12),
       ylim=(0.04, 80), title="Square wave of 0.6 eV: how fast is it worth switching?")
fig.tight_layout()
plt.show()

# %% [markdown]
# *Green squares: pymrm solves of the periodic layer. Green line: the estimate at frozen gas (R5) up to $10^4$ Hz, then straight to the closed
# value for infinitely fast switching.*

# %%
def layer_row(kin=K, wave=WAVE, layer=LAYER, y=M.Y_OUT, depth=1.0):
    """Fast-switching layer: rate, gain over the best steady catalyst in the same layer, part kept of the mixed rate."""
    layer = replace(layer, depth=layer.depth * depth)
    x = M.static_optimum(kin, y)[0]
    fast = M.layer_fast(kin, wave, layer, y)[0]
    return {"rate": fast, "gain": fast / M.layer_fast(kin, wave, layer, y, k=kin.constants(x))[0],
            "kept": fast / M.plateau(kin, wave, y)}


def sphere_row(depth=1.0):
    """The same for the sphere, with the pymrm solve at 1e6 Hz and a steady wave for the best steady catalyst."""
    ball = replace(SPHERE, depth=SPHERE.depth * depth)
    fast, rest = (M.layer_rate(K, w, ball, 1e6, nu=2) for w in (WAVE, M.Wave(X_TOP, X_TOP)))
    return {"rate": fast, "gain": fast / rest, "kept": fast / LEVEL}


def table_rows(depth=1.0):
    """Rows of the sensitivity table, every depth multiplied by ``depth``."""
    low, one = replace(K, alpha=0.4), replace(K, alpha=1.0)
    return {
        "base": layer_row(depth=depth),
        "De x 3": layer_row(layer=replace(LAYER, de=9e-8), depth=depth),
        "De / 3": layer_row(layer=replace(LAYER, de=1e-8), depth=depth),
        "sites counted for 40 % pores": layer_row(layer=replace(LAYER, n_sites=0.6 * M.N_SITES), depth=depth),
        "sphere of 3 mm": sphere_row(depth),
        "depth 25 um": layer_row(layer=THIN, depth=depth),
        "alpha 0.4": layer_row(low, M.best_wave(low, 0.6), depth=depth),
        "alpha 1.0": layer_row(one, M.best_wave(one, 0.6), depth=depth),
        "amplitude 1.0 eV": layer_row(wave=WAVES[-1], depth=depth),
        "wave -0.078 to +0.522 eV": layer_row(wave=M.Wave(0.522, -0.078), depth=depth),
        "yield 0.1 %": layer_row(y=1e-3, depth=depth)}


ROWS4 = table_rows()
SHARE10 = THICK[1] / FAST
print(f"{'fast switching in the layer':<32}{'TOF, 1/s':>10}{'gain':>8}{'part kept':>11}")
for name, r in ROWS4.items():
    print(f"{name:<32}{r['rate']:10.3g}{r['gain']:8.3g}{r['kept']:11.2f}")
L90 = M.depth_kept(K, WAVE, LAYER, 0.9)
say("**Layer of 0.5 mm, 0.6 eV:** <<r:.1f>> 1/s for fast switching against <<m:.1f>> well mixed, a gain of <<g:.0f>> instead of <<gm:.0f>>, so **<<k:.0f>> % is kept**. (Gain: over the best steady catalyst in the same layer, "
    "so that one thing changes; over the well-mixed volcano top it is <<g2:.0f>>.) **At 10 Hz the layer gives <<t:.2f>> 1/s, <<s:.0f>> % of its fast limit**; the well-mixed surface is then at <<sm:.0f>> % of its own. "
    "A layer of <<l:.2f>> mm would keep 90 %, one of 25 µm <<k25:.1f>> %.", r=FAST, m=LEVEL, g=ROWS4["base"]["gain"], gm=LEVEL / STATIC, k=100 * ROWS4["base"]["kept"],
    g2=FAST / STATIC, t=THICK[1], s=100 * SHARE10, sm=100 * M.periodic_mean(K, WAVE, 10.0) / LEVEL, l=1e3 * L90, k25=100 * ROWS4["depth 25 um"]["kept"])

# %% [markdown]
# "About half" therefore belongs to these numbers, not to porous catalysts in general. With three times the diffusivity three quarters are kept, with a third
# of it a little over a quarter, and the sphere of 3 mm keeps less than the slab of the same volume per outer surface. What the rows share is one group.
#
# **The group, in words first:** the turnovers that each site could make while diffusion supplies one molecule per site,
#
# $$\Phi = \mathrm{TOF}_{mixed}\,\tau_s = \frac{\mathrm{TOF}_{mixed}\,n_s\,L^2}{D_e\,c}.$$
#
# With the well-mixed rate in it, $\Phi$ is a Thiele modulus squared (in its zero-order form). With the rate *observed* on the layer in its place
# the same expression is the Weisz-Prater number (page `B1.4`). The rate to put in is the average over the cycle.

# %%
PHIS = np.geomspace(0.05, 140, 60)
NINE = [(M.Kinetics(alpha=a), M.best_wave(M.Kinetics(alpha=a), u), a, u) for a, u in M.NINE_CASES]


def nine(phi, scale=1.0, observed=False):
    """Part kept in the nine cases at the group ``phi`` (``scale``: length used in the group over the true depth)."""
    look = M.part_kept_observed if observed else M.part_kept
    return np.array([look(k, w, phi / scale**2) for k, w, _, _ in NINE])


KEPT = np.array([nine(p) for p in PHIS])
fig, ax = plt.subplots(figsize=(7.4, 4.3))
shade = {0.4: "#7fb3a2", 0.8: "#1f4e8c", 1.0: "#c2571a"}
dash = {0.3: ":", 0.6: "-", 1.0: "--"}
for i, (_, _, a, u) in enumerate(NINE):
    ax.semilogx(PHIS, KEPT[:, i], color=shade[a], ls=dash[u], lw=1.5, label=f"$\\alpha$ {a:g}, {u:g} eV")
ax.semilogx(PHIS, np.minimum(1, np.sqrt(2 / PHIS)), color="0.5", lw=1)
ax.text(5, 0.72, "ceiling $\\sqrt{2/\\Phi}$", color="0.35")
for name, mark in (("base", "o"), ("De x 3", "^"), ("De / 3", "v"), ("sites counted for 40 % pores", "D")):
    lay = {"base": LAYER, "De x 3": replace(LAYER, de=9e-8), "De / 3": replace(LAYER, de=1e-8)}.get(name, replace(LAYER, n_sites=0.6 * M.N_SITES))
    ax.plot(LEVEL * lay.tau_supply, M.layer_rate(K, WAVE, lay, 1e6) / LEVEL, mark, ms=7, mfc="white", mec="black", label=f"pymrm: {name}")
ax.set(xlabel="$\\Phi$: turnovers per site (well mixed) while diffusion supplies one molecule per site", ylabel="part of the well-mixed rate kept",
       ylim=(0, 1.04), title="Fast switching: one group decides how much of the rate a layer keeps")
ax.legend(fontsize=7.5, loc="lower left")
fig.tight_layout()
plt.show()

AT58, AT07 = nine(5.8), nine(0.7)
PHI90 = np.array([M.brentq(lambda p, k=k, w=w: M.part_kept(k, w, p) - 0.9, 0.05, 20, xtol=1e-12) for k, w, _, _ in NINE])
PHI_OBS = FAST * LAYER.tau_supply
say("Nine cases ($\\alpha$ 0.4, 0.8, 1.0 with 0.3, 0.6, 1.0 eV; well-mixed rates from <<a:.2g>> to <<b:.4g>> 1/s), fast switching: at $\\Phi = 5.8$, the value of the 0.5 mm layer, they keep <<c:.2f>> to <<d:.2f>> of the rate. "
    "Ninety per cent is kept up to $\\Phi$ = <<e:.2f>> to <<f:.2f>>; **below about 0.7 the gas keeps up**, with at least <<g:.3f>> kept. The rule (0.45 to 0.55 at 5.8, at least 0.90 at 0.7) was set with these values known.",
    a=min(M.plateau(k, w) for k, w, _, _ in NINE), b=max(M.plateau(k, w) for k, w, _, _ in NINE), c=AT58.min(), d=AT58.max(), e=PHI90.min(), f=PHI90.max(), g=AT07.min())
print("part kept against the group with the OBSERVED rate (Weisz-Prater number), nine cases")
for p in (0.3, 0.5, 0.7, 1.0, 2.0, 2.8, 5.8, 10.0):
    v = nine(p, observed=True)
    print(f"  {p:5.1f}   {v.min():.2f} to {v.max():.2f}")
say("In the 0.5 mm layer the group with the observed rate is <<p:.1f>>.", p=PHI_OBS)

# %% [markdown]
# ### R5. What sets the pace: three ceilings

# %%
TOP = WAVES[-1]


def order(wave, layer, f1, f2):
    """Order of the layer rate in the frequency between ``f1`` and ``f2``."""
    return float(np.log(M.layer_rate(K, wave, layer, f2) / M.layer_rate(K, wave, layer, f1)) / np.log(f2 / f1))


BEND = 2 / LAYER.tau_supply
print("  f, Hz |        0.6 eV: mixed   layer   sqrt(2f/tau_s) |   1.0 eV: mixed   layer   sqrt(2f/tau_s)")
CEIL = {}
for f in (1.0, 3.0, 10.0, 30.0, 100.0, 1000.0):
    row = [f]
    for w in (WAVE, TOP):
        row += [M.periodic_mean(K, w, f), M.layer_rate(K, w, LAYER, f), np.sqrt(2 * f / LAYER.tau_supply)]
    CEIL[f] = row
    print(f"{row[0]:7g} | {row[1]:20.2f}{row[2]:8.2f}{row[3]:12.2f}     |{row[4]:15.2f}{row[5]:8.2f}{row[6]:12.2f}")
ORD_LOW, ORD_HIGH = order(TOP, LAYER, 1.0, 3.0), order(TOP, LAYER, 30.0, 100.0)
TOP_FAST, TOP_LEVEL = M.layer_fast(K, TOP, LAYER)[0], M.plateau(K, TOP)
say("The layer rate cannot exceed three things, up to the small terms in the balance of *Validation*: the frequency $f$ (a site turns over about once per cycle at most), $\\sqrt{2f/\\tau_s}$ (what diffusion brings in when every "
    "site uses $f$ molecules per second), and the well-mixed rate. The first two cross at $2/\\tau_s$ = <<b:.1f>> Hz. They are ceilings, not values. **At 1.0 eV**, where the surface is fast, the layer follows the two in turn: "
    "order <<o1:.2f>> in $f$ from 1 to 3 Hz, <<o2:.2f>> from 30 to 100 Hz, and a fast limit of <<tf:.0f>> against <<tl:.0f>> 1/s well mixed. **At 0.6 eV** the second ceiling is no estimate: it allows <<c30:.1f>> at 30 Hz and "
    "<<c100:.1f>> at 100 Hz where the layer gives <<l30:.1f>> and <<l100:.1f>>, because the surface itself is part of the limit above 10 Hz (well mixed <<m30:.1f>> and <<m100:.1f>>).",
    b=BEND, o1=ORD_LOW, o2=ORD_HIGH, tf=TOP_FAST, tl=TOP_LEVEL, c30=CEIL[30.0][3], c100=CEIL[100.0][3], l30=CEIL[30.0][2], l100=CEIL[100.0][2], m30=CEIL[30.0][1], m100=CEIL[100.0][1])


# %%
def frozen_gap(layer, sigma=1.0, freqs=(1.0, 10.0, 100.0, 1000.0)):
    """Full periodic layer over the estimate at frozen gas, both on 40 cells, minus one."""
    return np.array([M.SwitchedLayer(K, WAVE, layer, f, sigma_factor=sigma).solve() / M.layer_frozen_grid(K, WAVE, layer, f) - 1 for f in freqs])


GAP = np.r_[frozen_gap(LAYER), frozen_gap(THIN)]
GAP100 = frozen_gap(LAYER, 100.0, (10.0,))[0]
USED = LAYER.sigma * THICK[1] / 20
say("**A cheap estimate.** Take the exact periodic rate at a frozen gas composition and put it in a steady layer. From 1 to 1000 Hz and at both depths this is within 1 % of the full solve (here at most <<g:.2f>> %), because the "
    "pores hold much more gas than half a period uses (at 10 Hz and 0.5 mm <<u:.3f>> of it). With a hundred times less gas per site the full solve at 10 Hz is <<h:.0f>> % below the estimate.", g=100 * abs(GAP).max(), u=USED, h=-100 * GAP100)
flux_film = FAST * M.N_SITES * LAYER.depth
say("**Limits, by hand.** A film of stagnant gas around a 3 mm particle (Sherwood number 2, bulk diffusivity <<d:T3>> m²/s) would need a difference in mole fraction of <<a:.1f>>, which is impossible; at a Sherwood number of 50 it is <<b:.2f>>. "
    "So the layer numbers are upper limits. The fast limit releases <<q:.0f>> MW/m³; in a slab with 0.3 W/(m K) (chosen) the centre would be about <<t:.0f>> K warmer. One temperature is a simplification, not a result.",
    d=DE_BULK, a=flux_film * 3e-3 / (2 * DE_BULK * LAYER.gas), b=flux_film * 3e-3 / (50 * DE_BULK * LAYER.gas), q=FAST * M.N_SITES * 20e3 / 1e6,
    t=FAST * M.N_SITES * 20e3 * LAYER.depth**2 / 0.6)

# %%
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.7))
for c in CELLS:
    ax.semilogy(c["log_f"] + 0.05 * (c["column"] - 4.5), c["cycles"], "o", ms=5, color=plt.cm.viridis(c["column"] / 10))
ax.axhspan(0.8 * N_RUN, 1.2 * N_RUN, color="0.88", zorder=0)
ax.text(5.0, 2.6e5, "grey: within 20 % of $2\\times10^5$", fontsize=8.5)
ax.annotate(f"{AMPS[ODD['column']]:g} eV", (ODD["log_f"] + 0.25, ODD["cycles"]), xytext=(8.7, 7.4e4), fontsize=8.5)
ax.set(xlabel="$\\log_{10}$ of the frequency (Hz)", ylabel="cycles that give the printed rate", ylim=(3e4, 1e6),
       title="24 entries of Table S1,\none run length")
half = len(LAY10.t) // 2
for i, lab, col in ((half - 1, "end of the strong half", "#1f4e8c"), (half + 8, "early in the weak half", "#c2571a"), (half + 20, "later in the weak half", "#e0a070"),
                    (len(LAY10.t) - 1, "end of the weak half", "#2a7f62")):
    bx.plot(LAY10.x_c * LAYER.depth * 1e3, LAY10.c[i, :, 0], color=col, label=f"{lab}, {1e3 * LAY10.t[i]:.1f} ms")
bx.set(xlabel="distance from the sealed side (mm)", ylabel="mole fraction of B in the pores", ylim=(0, None), title="Layer of 0.5 mm over one cycle at 10 Hz")
bx.legend(fontsize=7.5)
fig.tight_layout()
plt.show()

# %% [markdown]
# *Left: colour runs from 0.1 eV (dark) to 1.0 eV (light). Right: B builds up towards the sealed side; A has to come in against it.*
#
# **Related work on diffusion.** Canavan et al. (2025) leave transport out because "these diffusion and convection limitations are system specific". Herz
# (2015, read by us as an abstract only) treated diffusion in a porous catalyst with a cycled gas feed and found that one number, diffusion with adsorption on
# the sites, sets the best frequency. We found no calculation with a switched catalyst in the texts we could read.
#
# ## Validation
#
# - **Grid against the closed form.** The pymrm layer at $10^6$ Hz on 20, 40 and 80 cells against the first integral, which shares no grid and no time step with it.
# - **Time elements.** Twice as many of them.
# - **Thin layer.** With a supply time near zero the pymrm solve must return the matrix exponentials (an identity of the limit).
# - **A balance that needs no gas composition.** Over each half period the balance of B\* gives at most
#   $1 + k_{2f,weak}/(2f) + k_{3f,strong}/(2f)$ turnovers per site per cycle.

# %%
def grid_study(tau_factor=1.0, reference=FAST, **options):
    """Pymrm layer at 1e6 Hz on 20, 40, 80 cells: values, orders (both definitions) and limit gap to the closed form."""
    lay = replace(LAYER, depth=LAYER.depth * np.sqrt(tau_factor))
    study = observed_orders(lambda n: M.SwitchedLayer(K, WAVE, lay, 1e6, nx=n, **options).solve(), (20, 40, 80))
    v = np.array(study["values"])
    err = abs(v - reference)
    return {"values": v, "self": float(study["orders"][-1]), "exact": np.log2(err[:-1] / err[1:]),
            "limit": float(abs(v[1] + (v[2] - v[1]) * 4 / 3 - reference) / reference)}


def ceiling_ratio(rates, logs, **options):
    """Turnovers per cycle over the largest number the balance allows."""
    return np.array([[r / 10.0**e / M.turnover_ceiling(K, w, 10.0**e, **options) for w, r in zip(WAVES, row)] for e, row in zip(logs, rates)])


GRID = grid_study()
TIME_GAP = abs(M.SwitchedLayer(K, TOP, LAYER, 30.0, n_el=24).solve() / M.SwitchedLayer(K, TOP, LAYER, 30.0).solve() - 1)


def thin_gap(factor=1e-9):
    """Layer with ``factor`` times the supply time against the matrix exponentials at 10 Hz."""
    lay = replace(LAYER, depth=LAYER.depth * np.sqrt(factor))
    return abs(M.SwitchedLayer(K, WAVE, lay, 10.0, nx=10).solve() / M.periodic_mean(K, WAVE, 10.0) - 1)


OWN = ceiling_ratio(CURVES.T, SCAN)
MID = (LOG_F >= 0) & (LOG_F <= 2)
PRINT = ceiling_ratio(TAB[MID], LOG_F[MID])
OVER = [(AMPS[j], 10 ** LOG_F[MID][i]) for i, j in zip(*np.nonzero(PRINT > 1))]
say("**Grid.** " + ", ".join(f"{v:.4f}" for v in GRID["values"]) + " 1/s on 20, 40, 80 cells; closed form <<f:.5f>>. Order against the closed form <<a:.3f>> and <<b:.3f>>, from the three grids alone <<s:.3f>> (window for all: 1.9 to 2.1). "
    "Extrapolated from 40 and 80 cells the layer is within $10^{-4}$ of the closed form (here <<l:.1e>>). **Time.** At 1.0 eV and 30 Hz 24 elements per half period instead of 12 change the rate by less than $10^{-5}$ (here <<t:.1e>>). "
    "**Thin layer:** within $10^{-5}$ of the matrix exponentials (here <<h:.1e>>).", f=FAST, a=GRID["exact"][0], b=GRID["exact"][1], s=GRID["self"], l=GRID["limit"], t=TIME_GAP, h=thin_gap())
say("**Balance.** Our periodic rates reach at most <<m:.3f>> of the ceiling over ten amplitudes and $10^{-4}$ to $10^{12}$ Hz. In Table S1, <<n:d>> of the 30 cells from 1 to 100 Hz lie above it, the largest at <<x:.1f>> times: "
    + ", ".join(f"{a:.1f} eV at {f:.0f} Hz" for a, f in OVER) + ". Our rates differ by more than 10 % from <<q:d>> of the <<n:d>>. We have no explanation for them.", m=OWN.max(), n=len(OVER), x=PRINT.max(),
    q=int((abs(R1["dev"][LOG_F[LOG_F <= 5] >= 0][:3][PRINT > 1]) > 0.1).sum()))

# %% [markdown]
# ### Claims and break table
#
# Every number of the opening, the README and the verdicts is registered below with its check. The break table then injects one
# defect or one competing reading at a time and shows which claims fail. **The verdict rules were set with planning values known**, except
# the 90 of 100 cells of R1, which was set before the SI was opened and is missed.

# %%
def run_half(x0=None):
    """Frequency at which a run of 2e5 cycles reports half of the level rate (0.6 eV)."""
    x0 = X_TOP if x0 is None else x0
    return M.cycles_to_yield(K, WAVE, 1.0, 0.5 * LEVEL, x0)["cycles"]


EX = dict(rate=5.0, n_sites=20.0, depth=1e-3, de=1e-7, temp=453.15, pressure=20.0)      # made-up numbers, see Reuse
Q = {
    "level_cells": R1["level"], "all_cells": R1["all"], "level_low": R1["level_low"], "level_high": R1["level_high"],
    "five_rates": R1["n_five"], "symmetric_best": max(SYM.values()),
    "static_optimum": STATIC, "level_rate": LEVEL, "gain_mixed": LEVEL / STATIC, "f_even": F_EVEN[5],
    "flat_spread": FLAT, "step_down": DOWN, "fast_limit_gap": FAST_GAP,
    "swing_low": CYC10["rate"][0], "swing_high": CYC10["rate"][1],
    "run_cells": near(RUN["cycles"], N_RUN), "run_n": len(CELLS), "run_median": float(np.median(RUN["cycles"])), "run_odd": ODD["cycles"],
    "run_low": REST.min(), "run_high": REST.max(), "run_cells_002": near(RUN_LOW["cycles"], N_RUN), "run_cells_004": near(RUN_HIGH["cycles"], N_RUN),
    "rival_time": best_time, "rival_drift": best_drift, "rival_flow": near(RUN_FIXED["cycles"], N_RUN),
    "stop_cells": int(STOP_OK.sum()), "periodic_cells": PER_OK, "stop_1e7": STOP[1, 5], "stop_odd": STOP[2, 9],
    "settle_1e7": SETTLE[7], "settle_1e5": SETTLE[5], "drift_1e7": AT["drift"], "f_half": N_RUN / run_half(),
    "layer_fast": FAST, "layer_10Hz": THICK[1], "share_10Hz": SHARE10, "gain_layer": ROWS4["base"]["gain"], "kept_layer": ROWS4["base"]["kept"],
    "kept_de3": ROWS4["De x 3"]["kept"], "kept_third": ROWS4["De / 3"]["kept"], "kept_sites": ROWS4["sites counted for 40 % pores"]["kept"],
    "kept_sphere": ROWS4["sphere of 3 mm"]["kept"], "gain_sphere": ROWS4["sphere of 3 mm"]["gain"], "kept_thin": ROWS4["depth 25 um"]["kept"],
    "depth_90_mm": 1e3 * L90, "phi_layer": LEVEL * LAYER.tau_supply, "phi_observed": PHI_OBS,
    "kept58_low": AT58.min(), "kept58_high": AT58.max(), "kept07_low": AT07.min(), "phi90_low": PHI90.min(), "phi90_high": PHI90.max(),
    "obs28_low": nine(2.8, observed=True).min(), "obs28_high": nine(2.8, observed=True).max(),
    "obs05_low": nine(0.5, observed=True).min(),
    "bend": BEND, "order_low": ORD_LOW, "order_high": ORD_HIGH, "frozen_gap": abs(GAP).max(),
    "grid_order_low": min(*GRID["exact"], GRID["self"]), "grid_order_high": max(*GRID["exact"], GRID["self"]), "grid_limit": GRID["limit"],
    "time_gap": TIME_GAP, "thin_gap": thin_gap(), "balance_ratio": OWN.max(), "over_balance": len(OVER), "over_largest": PRINT.max(),
    "jacobian": jacobian_error(probe),
    "example_low": M.supply_check(**EX)["kept_fast"][0], "example_high": M.supply_check(**EX)["kept_fast"][1],
}
V, CH = (lambda r=1e-4: ("value", dict(rtol=r))), "chosen"
EXACT = ("exact", {})
SPEC = {
    "level_cells": ("bound", dict(min=27, basis=CH, note="of 30 cells within 10 %, rows 1e3 to 1e5 Hz; rule set with the values known")),
    "all_cells": ("exact", dict(margin=R1["margin"], min_margin=1e-5, note="of 100; the rule of 90, set before the SI was opened, is missed")),
    "level_low": V(), "level_high": V(), "five_rates": EXACT, "symmetric_best": EXACT,
    "static_optimum": V(1e-6), "level_rate": V(1e-6), "gain_mixed": V(1e-6), "f_even": V(),
    "flat_spread": ("bound", dict(max=1e-3, basis=CH, note="1e4 to 1e11 Hz at 0.6 eV")),
    "step_down": ("bound", dict(max=1e-5, basis=CH, note="ten amplitudes, 1e-4 to 1e12 Hz, half decades")),
    "fast_limit_gap": ("bound", dict(max=1e-6, basis="theory", note="periodic rate at 1e11 Hz against averaged constants")),
    "swing_low": V(1e-3), "swing_high": V(1e-3),
    "run_cells": ("bound", dict(min=18, basis=CH, note="of 24 within 20 % of 2e5; rule set with the values known")),
    "run_n": EXACT, "run_median": V(1e-3), "run_odd": V(1e-3), "run_low": V(1e-3), "run_high": V(1e-3),
    "run_cells_002": EXACT, "run_cells_004": EXACT, "rival_time": EXACT, "rival_drift": EXACT, "rival_flow": EXACT,
    "stop_cells": EXACT, "periodic_cells": EXACT, "stop_1e7": V(1e-3), "stop_odd": V(1e-3), "settle_1e7": V(1e-3), "settle_1e5": V(1e-3),
    "drift_1e7": V(1e-3), "f_half": V(1e-3),
    "layer_fast": V(1e-6), "layer_10Hz": V(1e-5), "share_10Hz": V(1e-5), "gain_layer": V(1e-5), "kept_layer": V(1e-5),
    "kept_de3": V(1e-5), "kept_third": V(1e-5), "kept_sites": V(1e-5), "kept_sphere": V(1e-4), "gain_sphere": V(1e-4), "kept_thin": V(1e-5),
    "depth_90_mm": V(1e-5), "phi_layer": V(1e-6), "phi_observed": V(1e-5),
    "kept58_low": ("bound", dict(min=0.45, basis=CH, note="nine cases at 5.8; rule set with the values known")),
    "kept58_high": ("bound", dict(max=0.55, basis=CH, note="the same, largest")),
    "kept07_low": ("bound", dict(min=0.90, basis=CH, note="nine cases at 0.7; rule set with the values known")),
    "phi90_low": V(), "phi90_high": V(), "obs28_low": V(), "obs28_high": V(), "obs05_low": V(),
    "bend": V(1e-6),
    "order_low": ("bound", dict(min=0.95, max=1.01, basis=CH, note="1.0 eV, 1 to 3 Hz")),
    "order_high": ("bound", dict(min=0.45, max=0.55, basis=CH, note="1.0 eV, 30 to 100 Hz; square root")),
    "frozen_gap": ("bound", dict(max=0.01, basis=CH, note="0.6 eV, 1 to 1000 Hz, both depths, 40 cells")),
    "grid_order_low": ("bound", dict(min=1.9, basis="theory", note="second order; both definitions")),
    "grid_order_high": ("bound", dict(max=2.1, basis="theory", note="second order; both definitions")),
    "grid_limit": ("bound", dict(max=1e-4, basis=CH, note="extrapolated from 40 and 80 cells against the first integral")),
    "time_gap": ("bound", dict(max=1e-5, basis=CH, note="12 against 24 elements per half, 1.0 eV, 30 Hz")),
    "thin_gap": ("bound", dict(max=1e-5, basis="identity", note="supply time near zero against the matrix exponentials")),
    "balance_ratio": ("bound", dict(max=1.0, basis="theory", note="turnovers per cycle over the ceiling")),
    "over_balance": ("exact", dict(margin=float(abs(PRINT - 1).min()), min_margin=0.01, note="of 30 printed cells, 1 to 100 Hz")),
    "over_largest": V(1e-4),
    "jacobian": ("bound", dict(max=1e-5, basis="tolerance", note="against central differences at a random state")),
    "example_low": V(1e-4), "example_high": V(1e-4),
}
assert set(SPEC) == set(Q)
for name, (kind, opt) in SPEC.items():
    value = int(Q[name]) if kind == "exact" else float(Q[name])
    getattr(claims, kind)(name, value, **opt)
for literal, name in (("108", "gain_mixed"), ("2e5", "run_median"), ("1e7", "f_half"), ("10", "bend")):
    claims.says(literal, name)
assert 0.45 < Q["kept_layer"] < 0.55 and 0.60 < Q["share_10Hz"] < 2 / 3      # "about half", "almost two thirds"

# %%
def runs_row(**options):
    """The run-length claims under another reading."""
    cells, q = runs(**options)
    n = q["cycles"]
    odd = int(abs(np.log(n / N_RUN)).argmax())
    rest = np.delete(n, odd)
    return {"run_cells": near(n, N_RUN), "run_median": np.median(n), "run_odd": n[odd], "run_low": rest.min(), "run_high": rest.max()}


def text_kinetics():
    """Surface enthalpy of 0 at the base state, in every claim that needs the kinetics only."""
    r, (x, s) = reading(K_TEXT), M.static_optimum(K_TEXT)
    level, c = M.plateau(K_TEXT, WAVE), M.reactor_cycle(K_TEXT, WAVE, 10.0)
    settle = {e: M.cycles_to_yield(K_TEXT, WAVE, 10.0**e, 0.99 * level, x)["cycles"] for e in (5, 7)}
    return {"level_cells": r["level"], "all_cells": r["all"], "level_low": r["level_low"], "level_high": r["level_high"], "five_rates": r["n_five"],
            "static_optimum": s, "level_rate": level, "gain_mixed": level / s, "settle_1e7": settle[7], "settle_1e5": settle[5],
            "f_even": 10.0**find_roots(lambda e: M.periodic_mean(K_TEXT, WAVE, 10.0**e) / s - 1, -4, 4)["roots"][0],
            "swing_low": c["rate"][0], "swing_high": c["rate"][1], "phi_layer": level * LAYER.tau_supply}


def stopped_rates():
    """Runs of 2e5 cycles in place of the periodic state."""
    curve = STOP[:, 5][None]
    return {"periodic_cells": int(STOP_OK.sum()), "flat_spread": float(np.ptp(curve) / curve.max()), "step_down": step_down(curve),
            "fast_limit_gap": abs(curve[0, -1] / LEVEL - 1)}


def deeper():
    """Every depth 20 % larger."""
    r = table_rows(1.2)
    lay = replace(LAYER, depth=1.2 * LAYER.depth)
    ten, fast = M.layer_rate(K, WAVE, lay, 10.0), r["base"]["rate"]
    return {"layer_fast": fast, "layer_10Hz": ten, "share_10Hz": ten / fast, "gain_layer": r["base"]["gain"], "kept_layer": r["base"]["kept"],
            "kept_de3": r["De x 3"]["kept"], "kept_third": r["De / 3"]["kept"], "kept_sites": r["sites counted for 40 % pores"]["kept"],
            "kept_sphere": r["sphere of 3 mm"]["kept"], "gain_sphere": r["sphere of 3 mm"]["gain"], "kept_thin": r["depth 25 um"]["kept"],
            "phi_layer": LEVEL * lay.tau_supply, "phi_observed": fast * lay.tau_supply, "bend": 2 / lay.tau_supply,
            "example_low": M.supply_check(**{**EX, "depth": 1.2 * EX["depth"]})["kept_fast"][0],
            "example_high": M.supply_check(**{**EX, "depth": 1.2 * EX["depth"]})["kept_fast"][1]}


def wrong_length(scale):
    """The group computed with a length ``scale`` times the true depth."""
    a, b, c, d = nine(5.8, scale), nine(0.7, scale), nine(2.8, scale, True), nine(0.5, scale, True)
    return {"kept58_low": a.min(), "kept58_high": a.max(), "kept07_low": b.min(), "phi90_low": PHI90.min() * scale**2,
            "phi90_high": PHI90.max() * scale**2, "obs28_low": c.min(), "obs28_high": c.max(), "obs05_low": d.min()}


def one_order(claim, factor, f1, f2):
    """Order in the frequency with the diffusivity multiplied by ``factor``."""
    return {claim: order(TOP, replace(LAYER, de=LAYER.de * factor), f1, f2)}


def grid_row(**options):
    """Grid study with a defect in the pymrm layer only."""
    g = grid_study(**options)
    return {"grid_order_low": min(*g["exact"], g["self"]), "grid_order_high": max(*g["exact"], g["self"]), "grid_limit": g["limit"]}


def shorter():
    """Runs of 1e5 cycles in place of 2e5."""
    v, ok = stopped(1e5, rtol=1e-6)
    return {"stop_cells": int(ok.sum()), "stop_1e7": v[1, 5], "stop_odd": v[2, 9], "f_half": 1e5 / run_half(),
            "drift_1e7": M.cycles_to_yield(K, WAVE, 1e7, v[1, 5], X_TOP)["drift"]}


def no_weak_term():
    """Ceiling on the turnovers without the surface step of the weak half."""
    own, printed = ceiling_ratio(CURVES.T, SCAN, weak_term=False), ceiling_ratio(TAB[MID], LOG_F[MID], weak_term=False)
    return {"balance_ratio": own.max(), "over_balance": int((printed > 1).sum()), "over_largest": printed.max()}


def fewer_cells():
    """Only entries that have covered at most half of the way count."""
    return {"run_n": len(runs(top=0.5)[0])}


def coarse_time():
    """Three time elements per half period instead of 12."""
    a, b = (M.SwitchedLayer(K, TOP, LAYER, 30.0, n_el=n).solve() for n in (24, 3))
    return {"time_gap": abs(a / b - 1)}


def wide(limit=0.5):
    """Counts with "within 50 %" in place of 20 %."""
    t, d = (max(near(RUN[q], v, limit) for v in np.geomspace(RUN[q].min(), RUN[q].max(), 401)) for q in ("time", "drift"))
    return {"rival_time": t, "rival_drift": d, "rival_flow": near(RUN_FIXED["cycles"], N_RUN, limit),
            "run_cells_002": near(RUN_LOW["cycles"], N_RUN, limit), "run_cells_004": near(RUN_HIGH["cycles"], N_RUN, limit)}


STUDIES = {
    "surface enthalpy 0 at the base state (text, p. 6935)": text_kinetics,
    "symmetric waves replaced by the pair with the highest level": lambda: {"symmetric_best": reading(K)["level"]},
    "runs of 2e5 cycles in place of the periodic state": stopped_rates,
    "rate constants at the mean binding energy, not their mean": lambda: {
        "fast_limit_gap": abs(M.periodic_mean(K, WAVE, 1e11) / M.steady_rate(WAVE.mean_constants(K, of_energy=True)) - 1)},
    "one fixed time of 0.2 s in place of a number of cycles": lambda: {
        "run_cells": near(RUN["time"], 0.2), "run_cells_002": near(RUN_LOW["time"], 0.2)},
    "flow kept at its final value during the run": lambda: runs_row(fixed_flow=True),
    "entries beyond half of the way left out": fewer_cells,
    "within 50 % in place of within 20 %": wide,
    "runs of 1e5 cycles": shorter,
    "every depth 20 % larger": deeper,
    "depth for 80 % in place of 90 %": lambda: {"depth_90_mm": 1e3 * M.depth_kept(K, WAVE, LAYER, 0.8)},
    "group with the radius of the sphere in place of its volume per surface": lambda: wrong_length(3.0),
    "group with half the depth": lambda: wrong_length(0.5),
    "1 to 3 Hz with a tenth of the diffusivity": lambda: one_order("order_low", 0.1, 1.0, 3.0),
    "30 to 100 Hz without diffusion resistance": lambda: one_order("order_high", 1e6, 30.0, 100.0),
    "a hundred times less gas in the pores": lambda: {"frozen_gap": abs(GAP100)},
    "pymrm layer only: outer gradient over a full cell": lambda: grid_row(outer_gradient=0.5),
    "pymrm layer only: supply time doubled": lambda: grid_row(tau_factor=2.0),
    "closed form only: supply time 0.01 % too long": lambda: grid_row(
        reference=M.layer_fast(K, WAVE, replace(LAYER, n_sites=1.0001 * LAYER.n_sites))[0]),
    "three time elements per half period": coarse_time,
    "thin layer given a thousandth of the base supply time": lambda: {"thin_gap": thin_gap(1e-3)},
    "ceiling without the surface step of the weak half": no_weak_term,
    "Jacobian of the surface rates 1 % too large": lambda: {"jacobian": jacobian_error(probe, 1.01)},
}
claims.define_rows(list(STUDIES))
BREAK = {}
for row, study in STUDIES.items():
    BREAK[row] = [(name, v, claims.breaks(row, name, v)) for name, v in study().items()]
print(f"{'injected defect or competing reading':<72} caught  examples (claim: value with the defect)")
for row, hits in BREAK.items():
    got = [(n, v) for n, v, c in hits if c]
    print(f"{row:<72} {len(got):3d}/{len(hits):<3d} " + "; ".join(f"{n}: {v:.4g}" for n, v in got[:3]))
caught = {n for hits in BREAK.values() for n, _, c in hits if c}
print(f"{len(caught)} of {len(Q)} claims are failed by at least one row; open: {', '.join(sorted(set(Q) - caught)) or 'none'}")

# %% [markdown]
# **What the page does not claim.** That a catalyst can be switched like this, or that 10 Hz is a general number. Why the printed
# table falls: the stopped run is one reading that fits, and the paper says that its runs were settled. Why the level rates are a few per cent lower here.
# That the level rate holds for every scaling relation or waveform. Anything on heat, film resistance, selectivity, the energy to switch or reaction beyond equilibrium.

# %% [markdown]
# ## What pymrm adds
#
# The porous layer of R4 and R5: `construct_grad` and `construct_div` on the depth axis of a space-time array, `NumJac` for the
# switched surface, and one bounded `newton` solve that returns the periodic state directly, without marching through cycles. The time
# matrix is a few lines of SciPy. R1 to R3, and the closed limits, need no pymrm operator; `find_roots` locates the crossings.
# The paper has no transport in the pores; that the rate levels off was known (R2).

# %% [markdown]
# ## Reuse
#
# **1. Does diffusion keep up?** `supply_check` takes a cycle-averaged rate (well mixed, or observed on the layer with `observed=True`), the
# sites per volume, depth, effective diffusivity, temperature and pressure. It returns the group and the part of the rate that is kept. The example has
# **made-up numbers**: 5 1/s well mixed, 20 mol sites/m³, 1 mm deep, $10^{-7}$ m²/s, 180 °C, 20 bar, switched at 50 Hz.

# %%
ans = M.supply_check(**EX, frequency=50.0)
# The same layer solved in full, with kinetics outside the nine cases (alpha 0.6, 0.45 eV, 180 C) and the depth that gives the same group.
K_EX = M.Kinetics(alpha=0.6, temp=EX["temp"])
W_EX = M.best_wave(K_EX, 0.45)
lay_ex = M.LayerData(EX["depth"], EX["de"], 0.4, EX["n_sites"], EX["temp"], EX["pressure"])
mixed_ex = M.plateau(K_EX, W_EX)
lay_ex = replace(lay_ex, depth=EX["depth"] * np.sqrt(EX["rate"] / mixed_ex))
full_ex = M.layer_rate(K_EX, W_EX, lay_ex, 1e6) / mixed_ex
back = M.supply_check(**{**EX, "rate": EX["rate"] * full_ex}, observed=True)
say("Group <<g:.2f>>; kept with fast switching: <<a:.2f>> to <<b:.2f>>. A full pymrm solve with other kinetics at the same group keeps <<c:.2f>>. From the observed rate alone the function gives <<d:.2f>> to <<e:.2f>>. "
    "With slower switching the part kept is larger, up to the ceiling of <<h:.2f>> here.", g=ans["group"], a=ans["kept_fast"][0], b=ans["kept_fast"][1], c=full_ex, d=back["kept_fast"][0], e=back["kept_fast"][1], h=ans["kept_ceiling"])
assert ans["kept_fast"][0] - 0.005 < full_ex < ans["kept_fast"][1] + 0.005
print("slower switching, 0.5 mm layer: part kept by the full solve, between the smallest of the nine cases and the ceiling")
for j, u in ((1, 0.6), (4, 1.0)):
    for f, row in CEIL.items():
        mixed, layer = row[j], row[j + 1]
        q = M.supply_check(mixed, LAYER.n_sites, LAYER.depth, LAYER.de, LAYER.temp, LAYER.pressure, frequency=max(f, 10.0))
        assert q["kept_fast"][0] - 1e-3 <= layer / mixed <= q["kept_ceiling"] + 1e-3
        print(f"  {u:g} eV {f:6g} Hz: {layer / mixed:.3f} in {q['kept_fast'][0]:.3f} to {q['kept_ceiling']:.3f}")
for bad in ({"depth": -1e-3}, {"rate": 0.0}):
    try:
        M.supply_check(**{**EX, **bad})
    except ValueError as err:
        print("refused:", err)
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    M.supply_check(**{**EX, "depth": 2e-2, "temp": 700.0}, frequency=0.05)
print("warned: " + "; ".join(str(w.message) for w in seen))

# %% [markdown]
# The answer was tested for a slab with 1 % product at its face, 100 to 200 °C, groups from 0.05 to 140 and kinetics of this type with $\alpha$ from 0.4 to 1. For a sphere use volume
# over outer surface as the depth; the table of R4 shows that it then keeps somewhat less. Pressure must be scaled with the diffusivity: bulk diffusion
# makes $D_e c$ independent of pressure, and in narrow pores at low pressure it is not.
#
# **2. Has a simulated periodic run settled?** Compare its mean with the exact periodic state at the same gas composition, `periodic_mean(kin, wave, f, y)`, which costs two
# matrix exponentials. A small change per cycle is no proof when the cycles are short:

# %%
print("0.6 eV, run started at the volcano top: cycles to come within 1 % of the level rate")
for e in range(3, 9):
    r = M.cycles_to_yield(K, WAVE, 10.0**e, 0.99 * LEVEL, X_TOP)
    print(f"  1e{e} Hz: {r['cycles']:9.3g} cycles, {r['time']:.3f} s, change per cycle there {r['drift']:.1e}")
print(f"  at 1e7 Hz after 2e5 cycles: change per cycle {AT['drift']:.1e}, reported rate {STOP[1, 5] / M.periodic_mean(K, WAVE, 1e7):.2f} of the periodic one")

# %% [markdown]
# The time to settle is the same at every frequency here. So the number of cycles to wait grows in proportion to the frequency, and the change per cycle that is
# small enough shrinks in proportion.
#
# **Related pages.** `C1.1` and `C1.8` (surface mechanisms), `B1.4` (the observed-rate criterion in a pellet), `B1.2` (other shapes), `J6.8` (diffusion inside a layer driven by
# light), `I1.7` and `G1.11` (reactors in which the feed is switched, not the catalyst).
#
# **References.** Ardagh, Abdelrahman, Dauenhauer, ACS Catal. 9 (2019) 6929-6937, doi 10.1021/acscatal.9b01606. Foley, Razdan, iScience 27 (2024) 109543, doi 10.1016/j.isci.2024.109543. Canavan, Abdelrahman, Foley,
# Dauenhauer, ACS Catal. 15 (2025) 17024-17039, doi 10.1021/acscatal.5c03878 (accepted manuscript read). Herz, Ind. Eng. Chem. Res. 54 (2015) 4095-4102, doi 10.1021/ie503860w (abstract only).

# %%
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Morud and Skogestad (1998): an ammonia converter that oscillates before it goes out"
# description: "A three-bed quench converter with a feed-effluent preheater: the pressure at which the ignited state starts to oscillate, the pressure at which it disappears, and how the distance between them depends on the thermal dispersion of the model."
# categories: [sec:D, struct:S4, struct:S10, tier:T1, data:tier6]
# date: 2026-12-22
# ---
#
# # Morud and Skogestad (1998): an ammonia converter that oscillates before it goes out
#
# **Catalog ID:** `D3.11` · **Structures:** `S4`, `S10` · **Tier:** T1
#
# After a pressure drop in 1989 an industrial ammonia converter started to swing by about 200 °C with a period of
# about 6 minutes. Morud and Skogestad explained it with a small model: three adiabatic beds with cold quench
# between them, and a preheater that heats the feed with the effluent. This page solves their equations, computes
# the two pressure limits of the ignited state, and measures how the distance between them depends on the thermal
# dispersion in the model.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.11-morud-skogestad-converter-instability"  # equals the page directory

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
# Imports. pymrm (in model.py): ConvFluxTVD, construct_convflux_upwind, construct_grad, construct_div, newton
# and checks.find_roots. numpy and scipy: eigenvalues, the second and third routes, the refit.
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

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


@contextlib.contextmanager
def timed(name):
    """Add the time of a block to ``TIMES``."""
    t0 = time.time()
    yield
    TIMES[name] = TIMES.get(name, 0.0) + time.time() - t0


def say(text, **v):
    """Prose whose numbers are written by code: fills ``<<name:fmt>>`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# An exothermic reactor that preheats its own feed can have three steady states: ignited, extinguished and an
# unstable one between them. The classical test (van Heerden, 1953, as cited by the paper) draws the outlet
# temperature of the reactor and the line of the preheater against the inlet temperature. It predicts trouble only
# where the two curves touch, that is where the ignited state disappears.
#
# The paper shows that this test is too optimistic here. In its words, instability occurs "when there still is a
# positive steady-state margin, namely as a pair of complex conjugate poles cross the imaginary axis" (p. 888). The
# cause it gives is an inverse response (p. 893): hotter feed first speeds up the reaction at the front, so less is
# left to react at the back, and the outlet cools before the heat wave arrives. With the preheater that delayed,
# inverted signal feeds itself.
#
# Two pressures follow from this, and the page keeps them apart:
#
# - the **oscillation limit** (first limit, Hopf point): below it the ignited steady state still exists but small
#   disturbances grow into an oscillation;
# - the **extinction limit** (second limit, fold): below it the ignited steady state does not exist.
#
# The paper gives the first, "about 172 bar" (p. 891), and no number for the second.

# %% [markdown]
# ## The published model
#
# For each bed, with $z$ in bed lengths (Eqs. 1 and 2, p. 889):
#
# $$w\frac{\partial c}{\partial z} = m_c\,r(T,c), \qquad
#   m_c C_{pc}\frac{\partial T}{\partial t} + w C_{pg}\frac{\partial T}{\partial z}
#   = (-\Delta H_{rx})\,m_c\,r(T,c) + \Gamma\,m_c C_{pc}\frac{\partial^2 T}{\partial z^2}.$$
#
# There is one temperature for gas and catalyst and no gas holdup, so $c$ follows $T$ at once. The dispersion
# coefficient $\Gamma$ is "a simplified way of taking into account the finite heat-transfer rate between the gas
# phase and the solid catalyst" (p. 889); it acts on $T$ only.
#
# **Preheater (Eq. 6).** $T_i = \epsilon T_o + (1-\epsilon)T_f$, without dynamics. $T_i$ is the temperature before
# the first quench.
#
# **Rate (Eqs. 7 to 9, p. 890).** Temkin-Pyzhev, with $p$ in bar and rate constants multiplied by $f = 4.75$ "in
# order to match the industrial data in Figure 1":
#
# $$r \propto k_1 p_{N_2}\frac{p_{H_2}^{1.5}}{p_{NH_3}} - k_{-1}\frac{p_{NH_3}}{p_{H_2}^{1.5}}, \quad
#   k_1 = 1.79\times10^{4} f e^{-87090/RT}, \quad k_{-1} = 2.57\times10^{16} f e^{-198464/RT}.$$
#
# **Cells (Eqs. 3 and 4, p. 889).** The paper solves ten well-mixed cells per bed,
#
# $$0 = w(c_{j-1}-c_j) + m_{c,j}\,r(T_j,c_j), \qquad
#   m_{c,j}C_{pc}\frac{dT_j}{dt} = wC_{pg}(T_{j-1}-T_j) + (-\Delta H_{rx})\,m_{c,j}\,r(T_j,c_j).$$
#
# $\Gamma$ is absent on purpose: with a spacing $\Delta z = 2\Gamma/u$ "the numerical "diffusion" introduced by the
# discretization cancels the actual diffusion" (p. 889). Here $u = wC_{pg}/(m_cC_{pc})$ is the speed of the
# temperature wave (Eq. 5).
#
# **Linear response.** With $g(s)$ the transfer function from $T_i$ to $T_o$ of the reactor alone, the closed loop has
# the eigenvalues $\epsilon\,g(\lambda) = 1$. The oscillation limit is $\epsilon\,g(i\omega) = 1$ with $\omega > 0$,
# and the extinction limit $\epsilon\,g(0) = 1$.
#
# **Misprints and slips in the source.** The catalyst density divides the rate twice, in Eq. 7 and again in the line
# below Eq. 9 (p. 890); the page divides once, and R1 shows what twice does. The symbol list gives the unit of $\Gamma$ as L/s (p. 889), the appendix
# as (bed lengths)²/s. The images above the captions of Figs. 9 and 10 are exchanged (p. 893). The text calls Fig. 8,
# a root locus plot, "the Nyquist plot" (p. 892).
#
# | symbol | meaning | code |
# |---|---|---|
# | $T$, $c$ | temperature, mass fraction of ammonia | `y[..., 0]` (in 100 K), `y[..., 1]` |
# | $m_c/w$ | catalyst mass per gas flow, s | `Data.a` |
# | $1/u$ | transit time of the temperature wave, s | `Data.tau` |
# | $\Gamma/u$ | inverse Péclet number of a bed | `inv_pe` |
# | $\epsilon$, $T_f$ | preheater efficiency, feed temperature | `Data.eps`, `Data.tf` |
# | $g(s)$ | response of $T_o$ to $T_i$, reactor alone | `OpenReactor.gain` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (appendix, p. 895; kinetics p. 890)** and used as printed: heat capacities, heat of reaction, bed volumes,
# bulk density, the three $\Gamma$, flows, feed composition, feed temperature, preheater efficiency 0.629.
#
# **CHOSEN by the page, because the paper does not print them:**
#
# - mass fraction to partial pressures: ideal gas, with the change in the number of moles by the reaction;
# - the conditions at the ends of a bed for Eq. 2: continuous heat flux at the inlet,
#   $T - (\Gamma/u)\,\partial T/\partial z = T_{in}$, and $\partial T/\partial z = 0$ at the outlet;
# - $R$ = 8.314 J/(mol K) and 0 °C = 273.15 K;
# - the van Leer limiter, 40 cells per bed (80 for the two smallest dispersions), time steps of 2 s with the
#   two-step backward formula, and the start of the simulated cycle at the 200 bar steady state;
# - every window used in a verdict. They were set by a separate planning calculation whose results were known, before
#   this page was run, so they test the page against that calculation and not the model against the world.
#
# **Assumptions of the paper:** plug flow of gas with one bed temperature, no gas holdup, adiabatic beds, constant
# heat capacities, constant preheater efficiency.

# %%
D, DC = M.Data(), M.closing()
print("bed                                 1          2          3")
print("gas flow, kg/s             " + " ".join(f"{x:10.3f}" for x in D.bed_flow))
print("wave speed u, 1/s          " + " ".join(f"{1 / x:10.6f}" for x in D.tau) + "   printed 0.0111, 0.0092, 0.0067")
print("u dz / 2 for ten cells     " + " ".join(f"{0.05 / x:10.3e}" for x in D.tau))
print("printed Gamma              " + " ".join(f"{x:10.1e}" for x in D.gamma))
print("Peclet number u/Gamma      " + " ".join(f"{1 / x / g:10.2f}" for x, g in zip(D.tau, D.gamma)))
print(f"sum of 1/u: {D.tau.sum():.1f} s (printed 348 s, from the rounded speeds)")
print(f"NTU {D.ntu:.4f} (printed 1.23); efficiency from U, A and flows {D.eps_from_ntu:.5f} (printed 0.629)")
print(f"feed: {D.molar_mass:.4f} kg/kmol, ammonia mass fraction {D.c0:.6f}")

# %% [markdown]
# The printed $\Gamma$ equal $u\,\Delta z/2$ for ten cells to their printed digits. So the Péclet number is close to 20 in every
# bed, and the ten-cell scheme carries the printed dispersion by construction. The paper does not say how the values
# of $\Gamma$ were obtained.

# %% [markdown]
# ## The data
#
# The paper has no table of results. Four of its figures were **digitised**: the extrema of Fig. 3, and points of
# Figs. 5, 6 and 11. **All four are the authors' own simulations, not measurements.** They show which equations the
# figures were drawn from; they do not test the model against a plant. The recording of the plant (Fig. 1) is not used.
# The troughs of Fig. 3 are read several degrees too high, because the two limbs of the thick line merge there (see the
# sidecar). The check values come from a second code, not from the page.

# %%
FILES = ["morud1998-fig3-extrema.csv", "morud1998-fig5.csv", "morud1998-fig6.csv", "morud1998-fig11-minimum.csv"]
F3, F5, F6, F11 = (load_data(f, page=PAGE) for f in FILES)
TABLE = load_data("check_values.csv", page=PAGE)
REF = dict(zip(TABLE.name, TABLE.value))
for f in [*FILES, "check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
FIG3 = {k: (q.time_min.to_numpy() * 60, q.To_C.to_numpy()) for k, q in F3.groupby("kind")}
FIG6 = [(p, q.z_bed_lengths.to_numpy(), q.T_C.to_numpy()) for p, q in ((p, F6[F6.p_bar == p]) for p in (200, 170))]
FIG11 = dict(zip(F11.quantity, F11.value))
print({f: len(q) for f, q in zip(("Fig. 3", "Fig. 5", "Fig. 6", "Fig. 11"), (F3, F5, F6, F11))}, "values per figure")

# %% [markdown]
# ## PyMRM implementation
#
# The state has the shape `(cells, beds, 2)`; the last axis holds $T/100$ K and $c$, both of order one. The three beds
# lie side by side on one grid, and flow mixing at the inlets connects them.
#
# - **Convection** of $T$ and $c$: `ConvFluxTVD` with the van Leer limiter, which returns the flux and its exact
#   Jacobian. For the paper's cells: `construct_convflux_upwind`.
# - **Dispersion** of $T$: `construct_grad`; **balance**: `construct_div`.
# - **Inlets** enter as external boundary vectors (`shapes_d`), so the operators are assembled once. Their values
#   are tied to the outlet faces of the bed before, and through Eq. 6 to the last outlet.
# - **`newton`** solves the steady states. On the branch of ignited states the pressure is an unknown and $T_i$ is
#   given, so the branch can be followed through its turning point.
# - **One Jacobian serves all**: the steady state, both limits and the time step. Eliminating the rows of $c$ (which
#   have no time derivative) gives the matrix whose eigenvalues decide on stability.
# - **`checks.find_roots`** scans the range of $T_i$ and the page stops unless it finds one root for each limit.
#
# The Jacobian is dense because the preheater ties the first cell to the last, and 240 unknowns are cheap. The time
# stepper is the page's own. Boundary conditions, with the outward normal:
# `{"a": Gamma/u, "b": 1, "d": 1}` at the inlet is $T - (\Gamma/u)\,dT/dz = T_{in}$; `{"a": 1, "b": 0, "d": 0}` at
# the outlet is $dT/dz = 0$; $c$ leaves with `{"outflow": True}`.

# %%
with timed("resolved model"):
    FV = M.Converter()                       # 40 cells, van Leer, printed dispersion
    LIM = {(1.0, 40): FV.limits(), (1.0, 20): M.resolved(n=20)}
    for x, n in ((0.0, 80), (0.1, 80), (0.2, 40), (0.5, 40), (1.5, 40)):
        LIM[x, n] = M.resolved(n=n, disp=x)
BASE = LIM[1.0, 40]
Y200, TI200 = FV.upper(200.0)
jac = check_jacobian(lambda v: FV.open_system(v.reshape(FV.shape), 200.0, TI200)[:2], Y200.ravel(), eps=1e-9)
assert jac["ok"], jac
print(f"Jacobian against central differences: relative error below 1e-4 (here {jac['max_rel_error']:.0e})")

with timed("second routes"):
    COL = M.Collocation(n=36).limits()       # spectral collocation of Eqs. 1 and 2
    BVP = M.bvp_hopf(M.Collocation(n=36), COL)  # scipy.integrate.solve_bvp, critical problem
with timed("check table"):
    CV = M.check_rows(LIM[0.0, 80], COL)
    with contextlib.redirect_stdout(io.StringIO()):
        CHECK = assert_check_values(CV, page=PAGE)
worst = max(abs(CHECK[n]) / r for n, r in zip(TABLE.name, TABLE.rtol))
print(f"{len(CHECK)} of {len(TABLE)} check values reproduced, each within its rtol (here worst |deviation|/rtol {worst:.2f})")

# %% [markdown]
# **What the check table guards.** The rows named `cells`, `up` and `upclose` repeat the cell scheme of the paper, and
# the `pde` and `gam` rows are computed on the page by collocation or by marching, as in the script that made the table.
# These rows therefore guard the transcription of the equations. The independent test of the page's finite volumes is
# their distance to the collocation and marching results, given under Validation.
#
# ## Results
#
# ### The message

# %%
with timed("cells"):
    CELL = {n: M.printed_scheme(n=n) for n in (10, 20, 40, 80)}
MARCH = dict(hopf=CV["gam0_hopf_p"], fold=CV["gam0_fold_p"], omega=CV["gam0_hopf_omega"])
say("**The pressure at which Morud and Skogestad's converter goes out says little about the pressure at which it starts "
    "to oscillate: how much warning the oscillation gives depends on the thermal dispersion that the model carries, on "
    "purpose or through its grid. At the printed feed, flows and preheater efficiency and with the printed dispersion, the "
    "ignited steady state starts to oscillate at <<h:.1f>> bar (the paper: about 172) and disappears at <<f:.1f>> bar. "
    "Without dispersion the two limits are <<h0:.1f>> and <<f0:.1f>> bar, so this model would then already oscillate at the "
    "nominal 200 bar; at <<m:.2f>> times the printed dispersion they coincide. In the paper's ten-cell upwind scheme the grid "
    "supplies the dispersion, and refining it to 80 cells moves the first limit from <<c1:.1f>> to <<c8:.1f>> bar and the second by "
    "<<cf:.1f>> bar. That oscillation comes before extinction, and that an inverse response causes it, are the paper's results, "
    "and the paper says itself that the numerical diffusion stands for the real one.**",
    h=BASE["hopf"], f=BASE["fold"], h0=MARCH["hopf"], f0=MARCH["fold"], m=CV["gam_mult_gap_zero"],
    c1=CELL[10]["hopf"], c8=CELL[80]["hopf"], cf=CELL[80]["fold"] - CELL[10]["fold"])

# %% [markdown]
# ### R1. Steady states: three at the nominal pressure

# %%
TIC = np.linspace(200.0, 440.0, 25)
CLOSE10 = M.Converter(DC, 10, limiter=None, disp=0.0, theta=1.0)   # the cell scheme of R5


def fig5_rms(reactor):
    """Rms distance (K) of a characteristic to the 13 digitised points of Fig. 5."""
    res = [M.characteristic(reactor, float(p), q.Ti_C) - q.To_C for p, q in F5.groupby("p_bar")]
    return float(np.sqrt(np.mean(np.concatenate(res) ** 2)))


with timed("steady states"):
    FINE = np.linspace(200.0, 440.0, 81)
    CURVE = {p: M.characteristic(FV, p, FINE) for p in (200.0, 170.0)}
    POINTS = {p: M.operating_points(FV, p, TIC) for p in (200.0, 170.0)}
    TWICE = {p: M.operating_points(M.Converter(replace(D, f=D.f / D.rho)), p, TIC) for p in (200.0, 170.0)}
    RMS5 = {"resolved": fig5_rms(FV), "cells": fig5_rms(CLOSE10)}
line = (TIC - (1 - D.eps) * D.tf_c) / D.eps
fig, ax = plt.subplots(figsize=(6.6, 4.4))
for p, c in ((200.0, "C0"), (170.0, "C1")):
    ax.plot(FINE, CURVE[p], color=c, label=f"reactor, {p:g} bar")
    q = F5[F5.p_bar == p]
    ax.plot(q.Ti_C, q.To_C, "o", color=c, mfc="none", label=f"Fig. 5, digitised, {p:g} bar")
    ax.plot(POINTS[p], (np.array(POINTS[p]) - (1 - D.eps) * D.tf_c) / D.eps, "k.", ms=8)
ax.plot(TIC, line, "0.4", ls="--", label="preheater, Eq. 6")
ax.set(xlabel="preheater outlet $T_i$, °C", ylabel="reactor outlet $T_o$, °C", ylim=(200, 550),
       title="Resolved model; steady states where the curves cross")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
say("At 200 bar the curves cross <<n:d>> times between 200 and 440 °C, at $T_i$ = <<a:.1f>>, <<b:.1f>> and <<c:.1f>> °C; at 170 bar also <<n1:d>> times. The upper "
    "crossing is the operating point. The rms distance to the 13 digitised points of Fig. 5 is <<r:.1f>> K for the resolved model and <<s:.1f>> K for the "
    "cell scheme of R5; the sidecar gives a reading error of 1 K, more on the steep part. Dividing the rate twice by the catalyst density, as "
    "printed, leaves <<t:d>> crossing at each of the two pressures, the cold one.",
    n=len(POINTS[200.0]), n1=len(POINTS[170.0]), a=POINTS[200.0][0], b=POINTS[200.0][1], c=POINTS[200.0][2],
    r=RMS5["resolved"], s=RMS5["cells"], t=len(TWICE[200.0]))
assert len(TWICE[200.0]) == len(TWICE[170.0]) and max(TWICE[200.0]) < 260

# %% [markdown]
# ### R2. The two limits with the printed dispersion

# %%
with timed("feed limit"):
    TF = M.feed_limit(M.Converter)
say("| quantity | finite volumes, 40 cells | collocation | paper |\n|---|---|---|---|\n"
    "| oscillation limit, bar | <<h:.2f>> | <<hc:.3f>> | about 172 (p. 891) |\n"
    "| extinction limit, bar | <<f:.2f>> | <<fc:.3f>> | not printed |\n"
    "| margin, bar | <<g:.2f>> | <<gc:.3f>> | not printed |\n"
    "| period at the oscillation limit, s | <<w:.1f>> | <<wc:.1f>> | 425 at 170 bar (p. 891) |\n"
    "| outlet temperature there, °C | <<t:.1f>> | <<tc:.1f>> | not printed |\n"
    "| feed temperature limit at 200 bar, °C | <<tf:.1f>> | <<tfc:.1f>> | about 235 (p. 890) |",
    h=BASE["hopf"], hc=COL["hopf"], f=BASE["fold"], fc=COL["fold"], g=BASE["gap"], gc=COL["gap"],
    w=2 * np.pi / BASE["omega"], wc=2 * np.pi / COL["omega"], t=BASE["to_hopf"] - 273.15, tc=COL["to_hopf"] - 273.15,
    tf=TF, tfc=CV["pde_hopf_Tf_C_200bar"])
with timed("rounding"):
    COL28 = M.Collocation(n=28).limits()
    ROUND = M.rounding(COL28, n=28)
BIG = {k: [max(abs(q[i]) for q in v) for i in (0, 1)] for k, v in ROUND.items()}
print("change for half a unit of the last printed digit (larger of the two signs), bar")
print(f"{'input':<24} {'oscillation limit':>18} {'margin':>8}")
for k, v in sorted(BIG.items(), key=lambda q: -q[1][0]):
    print(f"{k:<24} {v[0]:18.3f} {v[1]:8.3f}")
SUM_H, SUM_G = (sum(v[i] for v in BIG.values()) for i in (0, 1))
say("**The agreement with \"about 172\" is not a test of the discretisation.** The <<n:d>> printed inputs, each moved by half a "
    "unit of its last digit, one at a time, move the first limit by <<s:.2f>> bar in sum, of which the heat of reaction alone "
    "gives <<d:.2f>> bar. The cells of Eq. 3 as printed give <<c:.1f>> bar, also inside that range. The margin between the limits is firmer: "
    "the same changes sum to <<g:.2f>> bar on <<m:.2f>> bar.",
    n=len(BIG), s=SUM_H, d=BIG["heat of reaction"][0], c=CELL[10]["hopf"], g=SUM_G, m=COL["gap"])
assert abs(CELL[10]["hopf"] - COL["hopf"]) < SUM_H

# %% [markdown]
# ### R3. The limits against the dispersion of temperature
#
# Here only $\Gamma$ changes, by the same factor in the three beds. The composition is convected without dispersion throughout.

# %%
XS = ((0.0, 80), (0.1, 80), (0.2, 40), (0.5, 40), (1.0, 40), (1.5, 40))
REFLIM = {0.0: "gam0", 0.1: "gam0.1", 0.2: "gam0.2", 0.5: "gam0.5", 1.0: "pde", 1.5: "gam1.5"}
REFLIM = {x: (REF[f"{t}_hopf_p"], REF[f"{t}_fold_p"]) for x, t in REFLIM.items()}
rows = "\n".join(f"| {x:g} | {n} | {LIM[x, n]['hopf']:.2f} | {LIM[x, n]['fold']:.2f} | {LIM[x, n]['gap']:.2f} | "
                 f"{REFLIM[x][0] - REFLIM[x][1]:.2f} |" for x, n in XS)
display(Markdown("| $\\Gamma$ / printed | cells per bed | oscillation limit, bar | extinction limit, bar | margin, bar | margin, "
                 "second route |\n|---|---|---|---|---|---|\n" + rows))
SHIFT_H = LIM[0.0, 80]["hopf"] - BASE["hopf"]
SHIFT_F = LIM[0.0, 80]["fold"] - BASE["fold"]
with timed("activity refit"):
    FIT = {x: M.refit_activity(COL["hopf"], LIM[x, n], n, x) for x, n in XS if x in (0.0, 0.1, 0.5, 1.5)}
fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.1))
x = [q[0] for q in XS]
for k, c, lab in (("hopf", "C3", "starts to oscillate"), ("fold", "C0", "ignited state disappears")):
    ax[0].plot(x, [LIM[q][k] for q in XS], "o-", color=c, label=lab)
    ax[1].plot([10, 20, 40, 80], [CELL[n][k] for n in (10, 20, 40, 80)], "s-", color=c, label=lab)
ax[0].plot(CV["gam_mult_gap_zero"], M.Collocation(D, 28, CV["gam_mult_gap_zero"]).fold()[0], "k*", ms=11, label="limits coincide")
ax[0].set(xlabel="$\\Gamma$ / printed $\\Gamma$", ylabel="pressure, bar", title="R3: dispersion of T modelled")
ax[1].set(xlabel="cells per bed", xscale="log", title="R4: Eqs. 3 and 4, dispersion from the grid", ylim=ax[0].get_ylim())
ax[1].minorticks_off()
ax[1].set_xticks([10, 20, 40, 80], ["10", "20", "40", "80"])
for q in ax:
    q.axhline(200, color="0.5", ls=":")
    q.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
FITROW = "\n".join(f"| {x:g} | {FIT[x][0]:.3f} | {FIT[x][1]['fold']:.2f} | {FIT[x][1]['gap']:.2f} |" for x in FIT)
say("From the printed $\\Gamma$ to none, the first limit rises by <<sh:.1f>> bar and the second by <<sf:.1f>> bar, a ratio of <<q:.1f>>. "
    "The first limit equals the nominal 200 bar at <<m2:.4f>> times the printed $\\Gamma$, and the two limits coincide at <<m0:.3f>> times (both by "
    "collocation).", sh=SHIFT_H, sf=SHIFT_F, q=SHIFT_H / SHIFT_F, m2=CV["gam_mult_hopf_200"], m0=CV["gam_mult_gap_zero"])
display(Markdown(
    "**Is this only a matter of the fitted activity?** The factor $f$ was fitted to the plant by the authors, so another $\\Gamma$ "
    "would have come with another $f$. The table refits $f$ at each $\\Gamma$ so that the first limit stays at "
    f"{COL['hopf']:.2f} bar:\n\n| $\\Gamma$ / printed | $f$ | extinction limit, bar | margin, bar |\n|---|---|---|---|\n" + FITROW +
    f"\n\nThe margin still runs from {FIT[0.0][1]['gap']:.1f} to {FIT[1.5][1]['gap']:.1f} bar, against {BASE['gap']:.1f} bar with the printed "
    "$\\Gamma$ and $f$. With the first limit held, it is the second that moves. What depends on the dispersion in both tables is "
    "the distance between them."))

# %% [markdown]
# "Without dispersion the converter oscillates at 200 bar" is a statement about these equations, not about the plant.
# $\Gamma$ stands for the heat transfer between gas and catalyst, which a real bed always has, and the paper reports "very similar
# results" with a model that includes that transfer (p. 890).

# %% [markdown]
# ### R4. The printed scheme when the grid is refined
#
# Eqs. 3 and 4 with more cells and still no $\Gamma$. The paper notes that this is "a valid model for cases where the
# diffusion is neglected and the number of grid points is large" (p. 889). In contrast to R3, refinement removes numerical
# dispersion from $T$ **and** from $c$.

# %%
display(Markdown("| cells per bed | oscillation limit, bar | extinction limit, bar | margin, bar |\n|---|---|---|---|\n" + "\n".join(
    f"| {n} | {q['hopf']:.2f} | {q['fold']:.2f} | {q['gap']:.2f} |" for n, q in CELL.items())))
say("The first limit moves by <<a:.1f>> bar from 10 to 80 cells and the second by <<b:.2f>> bar. The ladder heads for the dispersion-free "
    "limits <<h:.1f>> and <<f:.1f>> bar, not for the resolved model of R2: at 80 cells the first limit is still <<r:.1f>> bar short. "
    "The ten cells are not an error of the paper; they were chosen to carry $\\Gamma$. But a user who refines this scheme "
    "without adding $\\Gamma$ back changes the model.",
    a=CELL[80]["hopf"] - CELL[10]["hopf"], b=CELL[80]["fold"] - CELL[10]["fold"], h=MARCH["hopf"], f=MARCH["fold"],
    r=MARCH["hopf"] - CELL[80]["hopf"])

# %% [markdown]
# ### R5. Side result: which composition enters the rate of a cell
#
# Eq. 3 prints the rate at $c_j$. The paper's seven printed numbers of the linear analysis (pp. 891 and 892) allow a test.

# %%
def cells(d, theta):
    """The ten-cell scheme with the composition ``theta`` of the way to the upstream cell in the rate."""
    return M.Converter(d, 10, limiter=None, disp=0.0, theta=theta)


def score(reactor):
    """Seven numbers, largest miss in printed units, rms on Fig. 6 at 200 and 170 bar, step minimum."""
    val, y = M.linear_numbers(reactor)
    rms = [float(np.sqrt(np.mean((M.at_nodes(reactor, y[p], z) - t) ** 2))) for p, z, t in FIG6]
    return dict(val=val, units=float(np.abs(M.misses(val)).max()), rms=rms, step=M.step_minimum(reactor, y[172], 172.0))


READ = {"$c_j$, as printed": cells(D, 0.0), "mean of $c_{j-1}$ and $c_j$": cells(D, 0.5), "$c_{j-1}$": cells(D, 1.0),
        "$c_{j-1}$, closing constants": CLOSE10, "resolved, R2": FV}
with timed("readings"):
    SCORE = {k: score(r) for k, r in READ.items()}
    S470 = score(cells(replace(D, f=4.70), 1.0))
    REFIT = {th: M.refit(th, FIG6) for th in (0.0, 0.5, 1.0)}
out = "| rate at | λ, 200 bar | λ, 170 bar | g(0) | k*, 172 | k*, 170 | largest miss, units | Fig. 6, K | Fig. 11 |\n|---|---|---|---|---|---|---|---|---|\n"
out += (f"| **printed** | -0.0017 + 0.0183i | 0.0002 + 0.0148i | 0.218 | 0.629 | 0.591 | | | {FIG11['minimum']:.3f} at {FIG11['time_of_minimum']:.0f} s |\n")
for k, q in SCORE.items():
    v = q["val"]
    out += (f"| {k} | {v[0]:.5f} + {v[1]:.5f}i | {v[2]:.5f} + {v[3]:.5f}i | {v[4]:.3f} | {v[5]:.3f} | {v[6]:.3f} | {q['units']:.1f} | "
            f"{q['rms'][0]:.1f}, {q['rms'][1]:.1f} | {q['step'][1]:.3f} at {q['step'][0]:.0f} s |\n")
display(Markdown(out))
say("The columns give the leading eigenvalue in 1/s, the gain $g(0)$ and the critical gain $k^*$ at the pressures in bar, the largest of the seven misses in units of the last printed digit, the "
    "rms distance to Fig. 6 (200, 170 bar) and the minimum of the step response. With the upstream composition $c_{j-1}$ and the \"closing constants\" ($R$ = 8.31, "
    "273 K, efficiency from the printed $U$ and $A$) all seven numbers lie within <<u:.2f>> units. Those constants are one ordinary set that fits, "
    "not the only one: $f$ = 4.70 with the constants of R2 gives <<v:.2f>> units. Refitting five constants ($k_1$, $k_{-1}$, $E_1$, heat of "
    "reaction, efficiency) to the seven numbers and Fig. 6 leaves <<a:.1f>> units for $c_j$, <<b:.1f>> for the mean and <<c:.1f>> for $c_{j-1}$. Among these three "
    "readings, the printed numbers therefore follow from the upstream composition. This is an inference from the numbers, not a statement of the paper.",
    u=SCORE["$c_{j-1}$, closing constants"]["units"], v=S470["units"], a=np.abs(REFIT[0.0][1]).max(),
    b=np.abs(REFIT[0.5][1]).max(), c=np.abs(REFIT[1.0][1]).max())
assert not any(q[3] for q in REFIT.values()), "a refitted constant sits on its bound"

# %% [markdown]
# ### R6. The cycle of Fig. 3
#
# The pressure falls from 200 to 170 bar at $t$ = 0 and to 150 bar at 20 min, and returns to 200 bar at 120 min, in the ten-cell scheme with
# $c_{j-1}$ and the closing constants.

# %%
with timed("cycle"):
    T2, TO2 = M.cycle(DC, back=True)
    T1, TO1 = M.cycle(DC, dt=1.0)
    CYC, CYC1 = M.against_fig3(T2, TO2, FIG3), M.against_fig3(T1, TO1, FIG3)
    CLOSELIM = CLOSE10.limits()
    AT150 = M.operating_points(CLOSE10, 150.0, TIC)
fig, ax = plt.subplots(figsize=(8.6, 3.9))
ax.plot(T2 / 60, TO2, "C0", lw=1, label="computed")
for k, m in (("peak", "^"), ("trough", "v")):
    ax.plot(FIG3[k][0] / 60, FIG3[k][1], m, color="C3", mfc="none", ms=6, label=f"Fig. 3, digitised, {k}s")
for t in (20, 120):
    ax.axvline(t, color="0.6", ls=":")
ax.set(xlabel="time, min", ylabel="reactor outlet, °C", title="200 → 170 → 150 → 200 bar")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
plt.show()

# %%
OK3 = int(np.sum(CYC["trough"] <= 3.0))
say("In the window from 5000 to 7200 s the computed period is <<p:.1f>> s. The peaks of Fig. 3 in the same window are <<pf:.1f>> s apart and the paper says about 420 s "
    "(p. 890), so the period agrees within <<e:.2f>> %. The computed outlet runs from <<lo:.1f>> to <<hi:.1f>> °C. All <<np:d>> digitised peaks lie within <<pk:.1f>> K of the "
    "computed ones.", p=CYC["period"], pf=CYC["fig_period"], e=100 * CYC["period_rel"] + 0.005, lo=CYC["low"], hi=CYC["high"],
    np=CYC["peak"].size, pk=CYC["peak"].max() + 0.05)
say("**The troughs miss the page's window.** The rule was 3 K for the late extrema; <<k:d>> of the <<n:d>> digitised troughs meet it, and the largest distance is <<m:.1f>> K. "
    "The digitised troughs are known to be read several degrees too high (sidecar), so this miss does not tell whether the simulation differs from the "
    "figure. The page records it and does not change the rule or the readings.", k=OK3, n=CYC["trough"].size, m=CYC["trough"].max())
say("At 150 bar this scheme is below its own extinction limit of <<f:.1f>> bar, and the scan from 200 to 440 °C finds <<n:d>> steady state there, the cold one at $T_i$ = <<t:.0f>> °C. "
    "It nevertheless keeps cycling up to the return to 200 bar at 120 min: an oscillation does not need the ignited steady state it grew from. So the "
    "extinction limit bounds the steady state, not the cycle.", f=CLOSELIM["fold"], n=len(AT150), t=AT150[0])

# %% [markdown]
# ## Validation
#
# The finite volumes are checked against two routes that share the rate function and the parameters with them, and nothing of the
# discretisation: Legendre-Gauss-Lobatto collocation of Eqs. 1 and 2, and, without dispersion, a Runge-Kutta march of the steady state together with
# its linear response. `solve_bvp` solves the critical problem of the first limit as a third route.

# %%
MISS = {n: abs(LIM[1.0, n]["hopf"] - REF["pde_hopf_p"]) for n in (20, 40)}
GAPMISS = {x: abs(LIM[x, n]["gap"] - (REFLIM[x][0] - REFLIM[x][1])) for x, n in XS if x != 0.2}
IN4 = sum(v <= 0.1 for v in GAPMISS.values())
BVPGAP = abs(BVP[0] / COL["hopf"] - 1)
LADDER = max(abs(CELL[n][k] - REF[f"cells{n}_{k}_p"]) for n in CELL for k in ("hopf", "fold"))
BAL = FV.heat_balance(Y200, 200.0, TI200)
say("**Grid.** With the printed dispersion the first limit misses the collocation value by <<a:.3f>> bar on 20 cells and <<b:.3f>> bar on 40, <<r:.1f>> times less; the second misses by <<f:.3f>> bar on 40. "
    "The page claims no order of convergence, because the van Leer limiter switches between two formulas.",
    a=MISS[20], b=MISS[40], r=MISS[20] / MISS[40], f=abs(BASE["fold"] - REF["pde_fold_p"]))
say("**Margins, one miss.** The window was 0.1 bar for each of the five margins at 0, 0.1, 0.5, 1 and 1.5 times $\\Gamma$. <<k:d>> of <<n:d>> meet it. "
    "Without dispersion the 80-cell margin is <<m:.3f>> bar from the marching value, a miss of the rule. The table of R3 shows both numbers; the opening uses the marching values. "
    "The case 0.2, which the rule does not name, is <<z:.3f>> bar off on 40 cells.",
    z=abs(LIM[0.2, 40]["gap"] - (REFLIM[0.2][0] - REFLIM[0.2][1])), k=IN4, n=len(GAPMISS), m=GAPMISS[0.0])
say("**Third route.** `solve_bvp` and collocation agree on the first limit to below $10^{-7}$ relative (here <<g:.0e>>).", g=BVPGAP)
say("**Time step.** Halving the step from 2 to 1 s moves the period by <<p:.2f>> s, the maximum by <<h:.2f>> K and the minimum by <<l:.2f>> K.",
    p=abs(CYC["period"] - CYC1["period"]), h=abs(CYC["high"] - CYC1["high"]), l=abs(CYC["low"] - CYC1["low"]))
say("**Identity.** In a steady state the heat flux minus $(-\\Delta H/C_{pg})$ times the ammonia flux is constant along a bed. The scheme "
    "conserves both, so this holds by construction, to below $10^{-8}$ K (here <<x:.0e>> K). It tests the coding only.", x=BAL)

# %% [markdown]
# ### Claims and break table
#
# Each number is registered with its check. The break table injects one defect or one competing reading at a time and shows which claims fail.
# The windows are CHOSEN; planning values were known when they were set.

# %%
def limit_claims(tag, q):
    """The two limits and the margin of one case."""
    return {f"{tag}_hopf": q["hopf"], f"{tag}_fold": q["fold"], f"{tag}_gap": q["gap"]}


def score_claims(tag, q):
    """Numbers of the readings table."""
    return {f"{tag}_units": q["units"], f"{tag}_g0": q["val"][4], f"{tag}_fig6_200": q["rms"][0], f"{tag}_fig6_170": q["rms"][1],
            f"{tag}_step_min": q["step"][1], f"{tag}_step_time": q["step"][0]}


def cycle_claims(q, ref):
    """Verdicts on the cycle; ``ref`` is the run with the 1 s step."""
    return {"c9_period_rel": q["period_rel"], "c9_peak_dev": q["peak"].max(), "c9_troughs_inside": int(np.sum(q["trough"] <= 3.0)),
            "c9_trough_dev": q["trough"].max(), "cycle_period": q["period"], "cycle_min": q["low"], "cycle_max": q["high"],
            "dt_period_shift": abs(q["period"] - ref["period"]), "dt_min_shift": abs(q["low"] - ref["low"])}


def margin_claims(lim):
    """C4 and C5 from a table of limits."""
    miss = {x: abs(lim[x]["gap"] - (REFLIM[x][0] - REFLIM[x][1])) for x in lim if x != 0.2}
    out = {f"c4_miss_x{x:g}": v for x, v in miss.items()}
    out["c4_inside"] = sum(v <= 0.1 for v in miss.values())
    for x, q in lim.items():
        out.update(limit_claims(f"x{x:g}", q))
    return out


VAL = {**margin_claims({x: LIM[x, n] for x, n in XS}), **limit_claims("cells10", CELL[10]), **limit_claims("cells80", CELL[80]),
       **limit_claims("closing", CLOSELIM), **cycle_claims(CYC, CYC1)}
for tag, k in (("cj", "$c_j$, as printed"), ("mean", "mean of $c_{j-1}$ and $c_j$"), ("up", "$c_{j-1}$"),
               ("c8", "$c_{j-1}$, closing constants"), ("res", "resolved, R2")):
    VAL.update(score_claims(tag, SCORE[k]))
for th, tag in ((0.0, "cj"), (0.5, "mean"), (1.0, "up")):
    VAL[f"refit_{tag}_units"] = float(np.abs(REFIT[th][1]).max())
for x in FIT:
    VAL[f"fit_f_x{x:g}"], VAL[f"fit_gap_x{x:g}"] = FIT[x][0], FIT[x][1]["gap"]
VAL.update(
    c1_hopf_miss=MISS[40], c2_fold_miss=abs(BASE["fold"] - REF["pde_fold_p"]), c3_factor=MISS[20] / MISS[40],
    period_at_limit=2 * np.pi / BASE["omega"], to_at_limit_C=BASE["to_hopf"] - 273.15, feed_limit_C=TF,
    c5_ratio=SHIFT_H / SHIFT_F, mult_200bar=CV["gam_mult_hopf_200"], mult_no_margin=CV["gam_mult_gap_zero"],
    march_hopf=MARCH["hopf"], march_fold=MARCH["fold"],
    c6_gap=FIT[0.0][1]["gap"], c6_target_miss=max(abs(FIT[x][1]["hopf"] - COL["hopf"]) for x in FIT),
    c7_ladder_miss=LADDER, f470_units=S470["units"], c10_hopf_sum=SUM_H, c10_gap_sum=SUM_G,
    n_states_200=len(POINTS[200.0]), n_states_170=len(POINTS[170.0]), n_states_twice=len(TWICE[200.0]), n_states_150=len(AT150),
    ti_low=POINTS[200.0][0], ti_mid=POINTS[200.0][1], ti_high=POINTS[200.0][2],
    fig5_rms_resolved=RMS5["resolved"], fig5_rms_cells=RMS5["cells"], bvp_gap=BVPGAP, id_heat=BAL)

CHO = "chosen"
SPEC = {
    "c1_hopf_miss": ("bound", dict(max=0.05, basis=CHO, note="bar, 40 cells against collocation")),
    "c2_fold_miss": ("bound", dict(max=0.05, basis=CHO, note="bar, 40 cells against collocation")),
    "c3_factor": ("bound", dict(min=4.0, basis=CHO, note="miss on 20 cells over miss on 40; no order is claimed")),
    "c4_inside": ("exact", dict(margin=min(abs(v - 0.1) for v in GAPMISS.values()), min_margin=0.005,
                                note="of 5 margins within 0.1 bar of the second route; the miss is x 0")),
    "c5_ratio": ("bound", dict(min=5.0, basis=CHO, note="shift of the first over shift of the second limit, x 1 to x 0")),
    "c6_gap": ("bound", dict(min=20.0, basis=CHO, note="bar, margin at x 0 with f refitted")),
    "c6_target_miss": ("bound", dict(max=0.01, basis=CHO, note="bar, first limit after the refit of f, 4 cases")),
    "c7_ladder_miss": ("bound", dict(max=1e-4, basis="tolerance", note="bar, 8 limits; same scheme in a second code, guards the transcription")),
    "c8_units": ("bound", dict(max=1.5, basis=CHO, note="units of the last printed digit, 7 numbers")),
    "c9_period_rel": ("bound", dict(max=0.02, basis=CHO, note="against the DIGITISED peaks of Fig. 3, 5000 to 7200 s")),
    "c9_peak_dev": ("bound", dict(max=3.0, basis=CHO, note="K, DIGITISED peaks, 5000 to 7200 s")),
    "c9_troughs_inside": ("exact", dict(margin=float(np.abs(CYC["trough"] - 3.0).min()), min_margin=0.1,
                                        note="of 5 DIGITISED troughs within 3 K: the rule is missed; troughs are read high")),
    "c10_gap_sum": ("bound", dict(max=0.95, basis=CHO, note="bar, 16 half units one at a time, margin")),
    "c10_hopf_sum": ("bound", dict(max=6.7, basis=CHO, note="bar, 16 half units one at a time, first limit")),
    "bvp_gap": ("bound", dict(max=1e-7, basis="tolerance", note="solve_bvp against collocation, relative")),
    "id_heat": ("bound", dict(max=1e-8, basis="identity", note="K, flux balance over a bed")),
    "dt_period_shift": ("bound", dict(max=0.2, basis=CHO, note="s, step 2 against 1 s")),
    "dt_min_shift": ("bound", dict(max=0.2, basis=CHO, note="K, step 2 against 1 s")),
    **{k: ("exact", {}) for k in ("n_states_200", "n_states_170", "n_states_twice", "n_states_150")},
}
LOOSE = {"cycle_period": 1e-3, "cycle_min": 1e-3, "cycle_max": 1e-3, "fig5_rms_resolved": 1e-2, "fig5_rms_cells": 1e-2,
         "c9_trough_dev": 1e-2, "refit_cj_units": 1e-2, "refit_mean_units": 1e-2, "refit_up_units": 5e-2}
for name, v in VAL.items():
    kind, opt = SPEC.get(name, ("value", dict(rtol=LOOSE.get(name, 1e-2 if "miss" in name else 1e-4))))
    getattr(claims, kind)(name, int(v) if kind == "exact" else float(v), **opt)

# %%
def bed3_only():
    """Dispersion changed in bed 3 only: C4 and C5."""
    lim = {x: M.resolved(n=n, disp=(1.0, 1.0, x)) for x, n in XS if x != 1.0}
    out = margin_claims(lim)
    out["c5_ratio"] = (lim[0.0]["hopf"] - BASE["hopf"]) / (lim[0.0]["fold"] - BASE["fold"])
    out["c4_miss_x1"] = abs(lim[0.5]["gap"] - COL["gap"])
    return out


def no_dispersion():
    """The dispersive flux dropped from the resolved model."""
    r = M.Converter(disp=0.0)
    q = r.limits()
    return {"c1_hopf_miss": abs(q["hopf"] - REF["pde_hopf_p"]), "period_at_limit": 2 * np.pi / q["omega"], "to_at_limit_C": q["to_hopf"] - 273.15,
            **limit_claims("x1", q), "c4_miss_x1": abs(q["gap"] - COL["gap"]), "fig5_rms_resolved": fig5_rms(r), **score_claims("res", score(r))}


def efficiency():
    """Preheater efficiency 0.639 instead of 0.629."""
    r = M.Converter(replace(D, eps=0.639))
    q, pts = r.limits(), M.operating_points(r, 200.0, TIC)
    return {"c2_fold_miss": abs(q["fold"] - REF["pde_fold_p"]), "c1_hopf_miss": abs(q["hopf"] - REF["pde_hopf_p"]), **limit_claims("x1", q),
            "ti_low": pts[0], "ti_mid": pts[1], "ti_high": pts[2]}


def activity():
    """Activity factor 4.80 instead of 4.75."""
    d = replace(D, f=4.80)
    m = M.march_limits(d, LIM[0.0, 80])
    return {"feed_limit_C": M.feed_limit(M.Converter, d), "mult_200bar": M.dispersion_at(200.0, d), "mult_no_margin": M.dispersion_without_margin(d),
            "march_hopf": m["hopf"], "march_fold": m["fold"]}


def half_efficiency():
    """Preheater efficiency 0.50: only the cold state is left."""
    r = M.Converter(replace(D, eps=0.50))
    return {f"n_states_{p}": len(M.operating_points(r, float(p), TIC)) for p in (200, 170)}


def printed_composition():
    """The cell's own composition in the rate of the closing scheme."""
    r = cells(DC, 0.0)
    return {**score_claims("c8", score(r)), **limit_claims("closing", r.limits()), "fig5_rms_cells": fig5_rms(r)}


def shifted_readings():
    """Heat of reaction 2.75e6 J/kg in the readings with the constants of R2."""
    d = replace(D, dh=2.75e6)
    out = {}
    for tag, th in (("cj", 0.0), ("mean", 0.5), ("up", 1.0)):
        out.update(score_claims(tag, score(cells(d, th))))
    out["f470_units"] = score(cells(replace(d, f=4.70), 1.0))["units"]
    return out


def shifted_refit():
    """The rate at a quarter of the way upstream in the refits."""
    q = float(np.abs(M.refit(0.25, FIG6)[1]).max())
    return {"refit_cj_units": q, "refit_mean_units": q, "refit_up_units": q}


def cell_grid():
    """Eqs. 3 and 4 with the upstream composition on 10 and 80 cells."""
    return {**limit_claims("cells10", M.printed_scheme(n=10, theta=1.0)), **limit_claims("cells80", M.printed_scheme(n=80, theta=1.0))}


def c_upwind():
    """Composition by first-order upwind in the resolved model."""
    a, b = (abs(M.resolved(n=n, limiter_c=None)["hopf"] - REF["pde_hopf_p"]) for n in (20, 40))
    return {"c3_factor": a / b, "c1_hopf_miss": b}


def rounding_ten():
    """Half unit of the heat of reaction entered as 0.1e6 J/kg."""
    q = M.rounding(COL28, n=28, dh=0.1e6, only=("heat of reaction",))["heat of reaction"]
    new = [max(abs(v[i]) for v in q) - BIG["heat of reaction"][i] for i in (0, 1)]
    return {"c10_hopf_sum": SUM_H + new[0], "c10_gap_sum": SUM_G + new[1]}


def run_cycle(d, **kw):
    """The cycle claims for another case of the simulation."""
    q = cycle_claims(M.against_fig3(*M.cycle(d, **kw), FIG3), CYC1)
    return {k: v for k, v in q.items() if np.isfinite(v)}


ROWS = {
    "dispersive flux dropped (resolved, 40 cells)": no_dispersion,
    "preheater efficiency 0.639": efficiency,
    "preheater efficiency 0.50": half_efficiency,
    "c by first-order upwind in the resolved model": c_upwind,
    "dispersion changed in bed 3 only": bed3_only,
    "Gamma x 0.5 instead of x 0 in the first limit only": lambda: {"c5_ratio": (LIM[0.5, 40]["hopf"] - BASE["hopf"]) / SHIFT_F},
    "activity left at 4.75 in the refit": lambda: {
        "c6_target_miss": abs(LIM[0.0, 80]["hopf"] - COL["hopf"]),
        **{f"fit_f_x{x:g}": D.f for x in FIT}, **{f"fit_gap_x{x:g}": LIM[x, n]["gap"] for x, n in XS if x in FIT}},
    "dispersion kept at x 1 in the refit": lambda: {"c6_gap": BASE["gap"]},
    "activity factor 4.80": activity,
    "van Leer in place of upwind (40 cells)": lambda: {"c7_ladder_miss": abs(M.resolved(disp=0.0)["hopf"] - REF["cells40_hopf_p"])},
    "upstream composition in Eqs. 3 and 4": cell_grid,
    "cell composition in the closing scheme": printed_composition,
    "readings: heat of reaction 2.75e6": shifted_readings,
    "refits: composition a quarter upstream": shifted_refit,
    "catalyst density divided out once": lambda: {"n_states_twice": len(POINTS[200.0])},
    "steady states counted at 170 bar instead of 150": lambda: {"n_states_150": len(M.operating_points(CLOSE10, 170.0, TIC))},
    "cycle: cell composition in the rate (goes out)": lambda: run_cycle(DC, theta=0.0),
    "cycle: catalyst heat capacity 1200 J/(kg K)": lambda: run_cycle(replace(DC, cpc=1200.0)),
    "cycle: time step 8 s": lambda: run_cycle(DC, dt=8.0),
    "half unit of the heat of reaction as 0.1e6": rounding_ten,
    "solve_bvp only: preheater efficiency 0.6291": lambda: {
        "bvp_gap": abs(M.bvp_hopf(M.Collocation(n=36), COL, eps=0.6291)[0] / COL["hopf"] - 1)},
    "outlet read from the last cell": lambda: {"id_heat": FV.heat_balance(Y200, 200.0, TI200, read="cell")},
}
claims.define_rows(list(ROWS))
BREAK = []
with timed("break table"):
    for row, fun in ROWS.items():
        for name, v in fun().items():
            BREAK.append((row, name, v, claims.breaks(row, name, v)))

# %%
print(f"{'injected defect or competing reading':<56} {'failed':>6}  examples (claim: value with the defect)")
for r_ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<56} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** Whether the plant would have oscillated at 200 bar, or anything else about the plant. That a bed
# without dispersion is physical. That the paper's 172 bar is a numerical artefact: its cells were chosen to carry $\Gamma$. Which composition the
# authors' code used. What the resolved model does at 150 bar: the page simulates the cycle in the cell scheme alone. Why the
# troughs of Fig. 3 change with time. Anything about varying the load of a converter.

# %% [markdown]
# ## What pymrm adds
#
# scipy alone reproduces every number on this page, and the second routes do so for the limits. pymrm supplies one residual with its exact Jacobian,
# from `ConvFluxTVD` and the operators, and that Jacobian serves the steady state, the two limits and the time step. It also
# supplies `newton` and `checks.find_roots`. The eigenvalues, the time stepper and the refits are numpy, scipy and the page's own code. Against the paper, the
# page adds the extinction limit, the margin, and how both depend on the dispersion and on the grid.

# %% [markdown]
# ## Reuse
#
# - **For a reactor with feed-effluent heat exchange, compute both limits.** `Converter(data, n).limits()` returns them with the period. Put
#   your flows, volumes, kinetics and efficiency in `Data` and `rate`.
# - **State the thermal dispersion of a stability calculation**, modelled or numerical, and vary it. If the first limit moves, the dispersion must be known as
#   well as the kinetics.
# - **Do not refine a cell model that relies on its own numerical dispersion** without adding the dispersion back as a term.
# - **More beds or another quench policy:** the bed axis is an ordinary axis of the state; change the lengths of the tuples in `Data` and the
#   mixing in `Data.mix`.
# - **Related pages:** `D3.2` (steady design of an ammonia converter), `D2.6` (inverse, "wrong-way" response of a packed bed), `D2.4` (multiplicity and
#   oscillation in a stirred tank).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

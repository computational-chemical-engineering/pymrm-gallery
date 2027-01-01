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
# title: "Ackermann et al. (2014): an oxygen diffusivity of ceria fitted to one cylinder, tested on a 1 mm pellet"
# description: "A transient model of oxygen exchange in a ceria cylinder, with diffusion in the solid and a rate at its surface, scores three laws on four published weight curves and sets the printed diffusivity beside a 1 mm pellet that Knoblauch et al. (2015) reduced at 1410 °C."
# categories: [sec:J, struct:S6, struct:S4, tier:T2, data:tier4]
# date: 2026-12-31
# ---
#
# # Ackermann et al. (2014): an oxygen diffusivity of ceria fitted to one cylinder, tested on a 1 mm pellet
#
# **Catalog ID:** `J7.2` · **Structures:** `S6`, `S4` · **Tier:** T2
#
# **Do not take the time of a small piece of ceria from the oxygen diffusivity that Ackermann et al. (2014) fitted to a
# cylinder about a centimetre in size. Knoblauch et al. (2015) reduced a pellet 1 mm thick at 1410 °C: once its temperature
# was constant, 90 % of the rest of the change took 11.6 minutes by their fitted time constant, where the printed
# diffusivity gives 0.7 minutes, or 2.5 if the face on its support was closed.** Temperature and oxygen pressure lie inside
# the range of the fit. Why the pellet is slower is not proven: the reaction at its surface, the gas that carries the oxygen
# off or both can be the reason, and a closed face can add to it. The weight curves of the cylinders cannot tell which law
# to carry to another size: three different laws fit four of them about equally well, and none of the three gives the time
# of the pellet. So measure a piece of your own size, and raise the gas flow until the time no longer changes.
#
# Ackermann et al. write themselves that "extrapolation to other conditions is questionable" and give small sizes as an example.
# A fifth weight curve, left out of the fit, is matched less well by all the laws (R2).
#
# The oxygen missing from CeO₂ is counted by $\delta$, the number of oxygen vacancies (empty oxygen sites) per cerium atom: *reduced ceria* is
# CeO₂₋δ. The changes of the cylinders and of the pellet were followed by weighing the hot sample in the gas stream, those of the
# sample of Ji et al. (2016), used in R1, by its electrical conductivity. The time asked for here is that for 90 % of
# the change of $\delta$. A *strut* is one rib of a ceramic foam.
#
# **What the papers say about it themselves.** Ackermann et al. assume that the diffusivity is inversely proportional to
# $\delta$, which "was not confirmed to fit better than other types of concentration dependencies" (p. 5223). Reactors with 10 µm particles could be very fast, they write, "provided
# removal of the evolved O2 from the surface and heat transfer rates are not limiting" (p. 5222); for a strut they cite
# experiments in which heat and mass transfer set the rate in a solar reactor, not diffusion in the solid or chemical kinetics (p. 5223). That
# surface effects begin to dominate in small pieces is in both papers (Ackermann et al., p. 5223; Knoblauch et al., p. 5852).
# Knoblauch et al. call surface control of their pellet an "ad hoc hypothesis" that their numbers support (p. 5857).
#
# **What stays open.** The cause is not established. Ji et al. measured at 1400 °C, with small steps
# and at gas flows that no longer mattered, and call their results "in excellent agreement with the measurement of Knoblauch
# et al." (p. 21559). Knoblauch et al. report one flow only.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J7.2-ackermann-ceria-oxygen-diffusivity"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, newton, checks.find_roots; here checks.check_jacobian
# and checks.observed_orders. numpy and scipy: the closed forms and the second routes.
import re
import time
from dataclasses import replace
from functools import lru_cache

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.interpolate import CubicSpline
from scipy.stats import t as student_t
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
from pymrm.checks import check_jacobian, observed_orders
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
R = {}      # every claim value of the page, by name


def outward(x, fmt):
    """``x`` in a format that ends in ``u`` or ``d``, rounded up or down, so that a bound in prose holds."""
    way, fmt = fmt[-1], fmt[:-1]
    shown = format(x, fmt)
    if (float(shown) < x) if way == "u" else (float(shown) > x):
        digits, _, power = shown.partition("e")
        unit = 10.0 ** (int(power or 0) - len(digits.partition(".")[2]))
        shown = format(float(shown) + (unit if way == "u" else -unit), fmt)
    return shown


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v`` or from the claim values."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        x = v[name] if name in v else R[name]
        return outward(x, fmt) if fmt[-2:] in ("fu", "fd", "eu", "ed") else format(x, fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


def lap(name, start):
    """Add the time since ``start`` to the timing table."""
    TIMES[name] = TIMES.get(name, 0.0) + time.time() - start


# %% [markdown]
# ## Background
#
# Ceria can make hydrogen and carbon monoxide from water and CO₂ with concentrated sunlight: heated in a gas with little oxygen
# it gives off some of its own, and it takes oxygen back from steam or CO₂. How long that takes depends on the gas, which must
# bring or carry off the oxygen, and on two steps in the piece: diffusion through the solid, which alone gives a time in
# proportion to the square of the size, and the reaction at its surface, which alone gives a time in proportion to the size.
#
# Do the weight curves of Ackermann et al. fix a description by diffusion alone, and does it give the time of a smaller piece?

# %% [markdown]
# ## The published model
#
# **Balance (Ackermann et al., Eqs. 7 and 8, p. 5218).** In a cylinder, with the diffusivity that the paper postulates,
#
# $$\frac{\partial\delta}{\partial t} = \frac{\partial}{\partial x}\left(D\frac{\partial\delta}{\partial x}\right)
#   + \frac1r\frac{\partial}{\partial r}\left(r D\frac{\partial\delta}{\partial r}\right),\qquad
#   D = \frac{Z(T)}{\delta},\quad Z = D_0\,e^{-E_A/(R_{gas}T)}.$$
#
# **Surface (Eq. 11).** The surface is taken to be in equilibrium with the gas at every moment, $\delta_s =
# \delta_{eq}(t)$; the paper assumes "that surface reactions are rapid" and sets aside a surface reaction rate in a constant gas, because the
# gas is not constant during a run (p. 5218).
#
# **Equilibrium (Eq. 15, p. 5219).** $\log_{10}\delta_{eq} = -(a\log_{10}p + b)$ with $p$ the oxygen pressure in atm and
# $(a, b)$ printed for 1673, 1723, 1773 and 1823 K.
#
# **The discrete form (Eq. 12, p. 5218).** As printed, the diffusivity stands outside the differences,
# $\Delta C/\Delta t = \tilde D\,[\,\cdots]$, which is the discrete form of $D\,\nabla^2\delta$. It differs from Eq. 8 by the term
# $\nabla D\cdot\nabla\delta$. The mean is a sum over grid nodes weighted by their radius (p. 5219), with
# 21 nodes in each direction (p. 5221). R3 computes both forms.
#
# **What this page adds to it: a rate at the surface.** The flux of vacancies out of the solid is
# $-D\,\partial\delta/\partial n = k\,(\delta_s - \delta_{eq})$, the condition used by Knoblauch et al. (Eq. 22, p. 5857) and by Ji et al.
# (2016, Eq. 1, p. 21555). The three laws:
#
# | name on the page | diffusivity | surface | constants |
# |---|---|---|---|
# | steeper diffusivity | $D = Z c^{m-1}/\delta^m$, $c = 0.015$ | in equilibrium | $Z$, $m$ |
# | surface rate | no resistance in the solid | $k = k_1\,(p/1.31\cdot10^{-3}\,\mathrm{atm})^n$ | $k_1$, $n$ |
# | both | $D = Z/\delta$ | the same $k$ | $Z$, $k_1$, $n$ |
#
# Knoblauch et al. propose, as an empirical
# description, one that also falls with the number of vacancies, and could not estimate the exponent of the pressure (Eq. 25,
# p. 5858). Ji et al. measured 0.84 at 1400 °C, with small steps between 5·10⁻⁵ and 10⁻² atm (Eq. 11, p. 21559).
#
# **What the page solves.** With $w = \delta/c$ and $\phi' = w^{-m}$ the balance is $\partial w/\partial t = (Z/c)\,
# \nabla^2\phi$. For $m = 1$, $\phi = \ln w$.

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed and used as printed.**
#
# | quantity | value | where |
# |---|---|---|
# | $D_0$; $E_A$ | $3.0888\cdot10^{4}$ cm²/s; 344.56 kJ/mol | caption of Fig. 8a, p. 5222 |
# | $Z$ at 1723 K | $8.07\cdot10^{-5}$ cm²/min, that is $1.345\cdot10^{-6}$ cm²/s | p. 5221 |
# | large cylinder | 1.095 cm wide, 0.72 cm long | Table 1, p. 5217 |
# | small cylinder | 0.62 cm wide, 0.35 cm long | Table 1, p. 5217 |
# | strut; particle | 0.4 mm wide, 0.8 mm long; 10 µm wide and long | Fig. 11, p. 5223 |
# | pellet of Knoblauch et al. | 13.44 mm wide, 1.05 mm thick, 911.4 mg | Table 1, p. 5853 |
# | its time constant at 1410 °C | 5.02 min, at $7\cdot10^{-4}$ atm, final $\delta$ 0.0128 | Table 2, p. 5855 |
# | its gas flow | 85 ml/min of argon | p. 5854 |
#
# **Where the papers print two values.** Table 2 of Ackermann et al. prints $D_0$ with $10^{-4}$, the caption of Fig. 8a with
# $10^{4}$; the drawn line and the diffusivities in the text need $10^{4}$ (R3). The smallest
# diffusivity is $1.5\cdot10^{-5}$ cm²/s in the abstract and $1.5\cdot10^{-3}$ on p. 5221; Eq. 7 gives about the first. Fig. 4
# prints $1.10\cdot10^{-3}$ → $2.25\cdot10^{-3}$ atm and shows $\delta$ falling, an oxidation; the text on p. 5220 gives the change as
# $2.25\cdot10^{-3}$ to $1.1\cdot10^{-3}$ atm. The page follows the figure. The run of Fig. 7a is labelled 0.69 to 1.31·10⁻³ atm in the
# paper and 0.65 to 1.21·10⁻³ atm in Fig. S5; the page uses the first.
#
# **Not printed, CHOSEN by the page (or by the fit whose constants it uses).**
#
# - *Gas between the switch and the first gas sample.* Two readings carry every joint score: a straight line, and a jump to the
#   first sample.
# - *Zero of the time axis.* The measured time may be shifted: by at most 0.25 min in Fig. 7a and 1.2 min in Fig. 4 (the time
#   between two gas samples there); in Fig. S5 the model starts 0.03 to 0.33 min after the drawn zero. Either each run has its own shift or the two runs of Fig. 4 share one.
# - *Gas in the run to 0.35 atm.* The pressure follows the switch with a time constant of 5 s (the Supporting
#   Information says that the gas settles within 20 s). R2 varies it.
# - *One gas value for the whole surface*, as in the paper, though its Fig. S4 shows differences around the sample at 20, 80 and 500 s.
# - *Pressure for the surface rate.* From the $\delta_{eq}$ of the gas with Eq. 15; in Fig. 7a scaled to the printed 1.31·10⁻³
#   atm at the end.
# - *Pellet.* It starts uniform at the $\delta$ reached when its temperature became constant: the final $\delta$ minus the
#   weight loss of Fig. 8. The $Z$ of the three laws, fitted at 1450 °C, is carried to 1410 °C with the printed $E_A$, their $k$ is
#   not changed.
# - *Faces of the pellet.* It lay on platinum foil on a plate of 13 mm (p. 5854). Both flat faces are taken as open, as
#   Knoblauch et al. do ($\lambda = h/2$, p. 5857); R1 also gives the times with the lower face closed.
# - *Sizes and masses* are those of the oxidised solid; heat transfer is not in the model.
#
# **Thresholds.** The bounds in the claims below were set with the values of a first calculation known, those of the observed
# orders and of the gas at 0.35 atm after a first run. They are no blind predictions.

# %%
T_FIT, T_PELLET = 1723.0, 1410.0 + 273.15       # K
STEP = (0.01706, 0.01492, 1.31e-3)               # delta before and after, and pressure (atm) of the step of Fig. 7a
D_START_S, D_END_S = 0.0134, 0.00387             # start and end of the measured curve of Fig. S5
P_START_S, P_END_S = 2.3e-3, 0.35                # atm, Supporting Information p. 3
P_START_B = 1.10e-3                              # atm, Fig. 4
FLOW_PELLET, MASS_PELLET, P_PELLET = 85.0, 0.9114, 7e-4     # ml/min, g, atm (Knoblauch et al.)
print(f"mass and density of Table 1 give a length of {4.310 / 6.364 / (np.pi * 0.5475 ** 2):.3f} cm")
print(f"weight and dimensions of the pellet give {MASS_PELLET / (np.pi * 0.672 ** 2 * 0.105):.2f} g/cm3 (its Table 1 prints 6.7)")
print(f"Eq. 7 at delta 0.04 and 1673 K: {M.z_arrhenius(1673.0) / 0.04:.2e} cm2/s")

# %% [markdown]
# ## The data
#
# Everything measured by Ackermann et al. is a figure, so the scores rest on **digitised points** of five runs at 1723 K:
#
# | run | figure | piece | oxygen pressure | part in the fit |
# |---|---|---|---|---|
# | A | Fig. 7a (weight: vector line of Fig. S5) | large cylinder | 0.69 to 1.31·10⁻³ atm | yes |
# | B1 | Fig. 4, setup 1 | large cylinder, small crucible | 1.10 to 2.25·10⁻³ atm | yes |
# | B3 | Fig. 4, setup 3 | small cylinder, large crucible | 1.10 to 2.25·10⁻³ atm | yes |
# | S | Fig. S5 | large cylinder | 2.3·10⁻³ to 0.35 atm | yes |
# | B2 | Fig. 4, setup 2 | large cylinder, large crucible | 1.10 to 2.25·10⁻³ atm | no, scored in R2 |
#
# The gas is known in run A from the authors' flow simulation (circles of Fig. 7a) and in the runs B from gas analysis at the outlet of the balance (Fig. 4, p. 5220), taken here as the gas at the surface. All
# five are oxidations. Left out are Figs. 5, 6 and 9 (other temperatures, pressures and
# reductions): the paper does not print the gas around the sample for them.
#
# The constants of the laws are **stored, not fitted here**: `make_joint_fit.py` in the data folder makes them in about an hour.
# The page scores them again and checks their neighbours.

# %%
NAMES = ["ackermann-2014-fig7a", "ackermann-2014-figS5-121", "ackermann-2014-figS5", "ackermann-2014-fig4-setup1-gas",
         "ackermann-2014-fig4-setup1-weight", "ackermann-2014-fig4-setup2-gas", "ackermann-2014-fig4-setup2-weight",
         "ackermann-2014-fig4-setup3-gas", "ackermann-2014-fig4-setup3-weight", "ackermann-2014-fig8a", "ackermann-2014-fig11",
         "knoblauch-2015-tables-1-2", "knoblauch-2015-fig8", "j72-joint-fit-constants"]
DATA = {n: load_data(n + ".csv", page=PAGE) for n in NAMES}
for n in ("ackermann-2014-fig7a", "knoblauch-2015-tables-1-2"):
    print(cite_data(load_meta(n + ".csv", page=PAGE)))
f7 = DATA["ackermann-2014-fig7a"]
CIRCLES = f7[["t_min", "delta_boundary_circle"]].dropna().to_numpy()
SQUARES_7A = f7[["t_min", "delta_model_square"]].dropna().to_numpy()[1:]           # without the start
s5 = DATA["ackermann-2014-figS5"]
SQUARES_S5 = s5[["t_min", "delta_model_square"]].dropna().to_numpy()
SQUARES_S5 = SQUARES_S5[(SQUARES_S5[:, 0] > 0) & (SQUARES_S5[:, 0] <= 10.0)]
FITS = DATA["j72-joint-fit-constants"]
KN = DATA["knoblauch-2015-tables-1-2"].query("table == 2").set_index("T_C")
FIG8 = DATA["knoblauch-2015-fig8"]
print(f"{len(FITS)} stored fits; {len(SQUARES_7A)} and {len(SQUARES_S5)} model points of Figs. 7a and S5")


# %%
def sorted_points(name, x, y):
    """Two columns without gaps, in the order of time (the vector lines have one vertex out of order)."""
    a = DATA[name][[x, y]].dropna().to_numpy()
    return a[np.argsort(a[:, 0], kind="stable")]


def figure_gas(t_min, eq, reading, p_end=None):
    """Gas of a figure; ``reading`` is 'line' or 'jump' (the first sample holds from the start)."""
    eq = np.r_[eq[1], eq[1:]] if reading == "jump" else np.asarray(eq)
    return M.Gas(tuple(60.0 * np.asarray(t_min)), tuple(eq), T_FIT, p_end)


def make_runs(reading="line", lag=5.0):
    """The five runs with their gas, for one reading of the gas before the first sample."""
    a = sorted_points("ackermann-2014-figS5-121", "t_min", "delta_tga_line")
    s = sorted_points("ackermann-2014-figS5", "t_min", "delta_tga_line")
    runs = {"A": M.Run(M.LARGE, CIRCLES[0, 1], figure_gas(*CIRCLES.T, reading, 1.31e-3), a[:, 0], a[:, 1],
                       np.arange(0.25, 20.01, 0.25), 20.5, (0.1, 1.2, 15.0))}
    d0 = float(M.delta_eq(P_START_B))
    for name, setup, piece, sample, t_end, steps in (
            ("B1", 1, M.LARGE, np.arange(1.0, 19.6, 0.5), 21.0, (0.1, 1.15, 12.0)),
            ("B2", 2, M.LARGE, np.arange(1.5, 19.6, 0.5), 21.0, (0.1, 1.15, 12.0)),
            ("B3", 3, M.SMALL, np.arange(0.5, 13.01, 0.5), 14.5, (0.05, 1.1, 6.0))):
        gas = DATA[f"ackermann-2014-fig4-setup{setup}-gas"].to_numpy()
        w = DATA[f"ackermann-2014-fig4-setup{setup}-weight"].to_numpy()
        runs[name] = M.Run(piece, d0, figure_gas(gas[:, 0], d0 + 1e-3 * gas[:, 1], reading), w[:, 0], d0 + 1e-3 * w[:, 1],
                           sample, t_end, steps)
    runs["S"] = M.Run(M.LARGE, D_START_S, M.LaggedGas(D_START_S, D_END_S, P_START_S, P_END_S, lag), s[:, 0], s[:, 1],
                      np.r_[np.arange(0.1, 2.0, 0.1), np.arange(2.0, 6.1, 0.5)], 6.2, (0.1, 1.2, 15.0))
    return runs


def law_of(row):
    """The law of one stored fit."""
    z, k = row["Z_cm2_per_s"], row["k_1p31e-3atm_cm_per_s"]
    return M.Law(z if np.isfinite(z) else np.inf, 1.0 if np.isinf(z) or np.isnan(z) else row["m_delta_exponent"],
                 k if np.isfinite(k) else np.inf, row["n_pressure"] if np.isfinite(k) else 0.0)


def stored(law, reading="line", rule="per run", runs="A+B1+B3+S"):
    """The row of one stored fit."""
    q = FITS[(FITS.law == law) & (FITS.reading == reading) & (FITS.shift_rule == rule) & (FITS.fit_runs == runs)]
    if len(q) != 1:
        raise KeyError((law, reading, rule, runs))
    return q.iloc[0]


THREE = {"Z_m": "steeper diffusivity", "k_p_n": "surface rate", "Z_k_p_n": "both"}
RUNS = {q: make_runs(q) for q in ("line", "jump")}

# %% [markdown]
# ## PyMRM implementation
#
# `CylinderModel` in `model.py` solves the balance on half the cylinder, with one gradient (`construct_grad`) and one
# divergence (`construct_div`, `nu=1` along the radius, `nu=0` along the axis) per direction, assembled once.
#
# - **Unknown:** $u = \ln(\delta/c)$ on `(n_r, n_x, n_case)` cells, spatial axes first. The last axis holds independent laws,
#   which one Newton solve advances together.
# - **Boundary conditions (outward normal):** axis and mid-plane $\partial\phi/\partial n = 0$; at the surface the value
#   $\phi_s$ enters as an external vector (`shapes_d`), so the matrices never change.
# - **Surface rate:** on every surface face the scalar equation $-(Z/c)\,\partial\phi/\partial n = k\,(w_s - w_{eq})$ is solved for
#   $w_s$, and its derivative goes into the Jacobian.
# - **Time:** implicit Euler with growing steps (6 to 15 s at most in the four runs), computed with the steps and with half steps.
#   Twice the fine result minus the coarse one is second order; the cells are extrapolated in the same way.
# - **No resistance in the solid:** then $d\bar\delta/dt = -k\,(S/V)\,(\bar\delta - \delta_{eq})$, which `surface_only` solves
#   exactly up to quadrature.
#
# The score of a run is the root mean square difference between model and measured mean $\delta$ over the *swing*, the total change
# of the equilibrium value in that run. The joint score is the root mean square over runs.

# %%
_model = M.CylinderModel(M.LARGE, [law_of(stored(q)) for q in ("Z_only", "Z_m", "Z_k_p_n")], (6, 6), 2.0)
_w = np.random.default_rng(0).uniform(0.5, 1.2, _model.shape)
_k = np.array([law.rate(1e-3) for law in _model.laws])
JAC = check_jacobian(lambda u: _model.residual(u, 0.9 * _w.ravel(), 5.0, 0.3, _k), np.log(_w))
_printed = M.PrintedForm(M.LARGE, [M.Law()], (6, 6), 2.0)
JAC2 = check_jacobian(lambda u: _printed.residual(u, 0.9 * _w[..., :1].ravel(), 5.0, 0.3, np.array([np.inf])), np.log(_w[..., :1]))
R["jacobian_gap"] = max(JAC["max_rel_error"], JAC2["max_rel_error"])
print(f"exact Jacobian against central differences: below 1e-6 (here {R['jacobian_gap']:.1e})")
print("scales of one solve:", _model.shape[:2], "cells for", _model.shape[2], "laws")


# %%
def curves(rows, run, grids=(6, 12)):
    """Mean delta of every law of ``rows`` on one run: step times (s) and one column per law."""
    t = run.times()
    return t, M.mean_curves(run.piece, [law if isinstance(law, M.Law) else law_of(law) for law in rows],
                            run.delta0, run.gas, t, grids)


def score_table(rows, runs, grids, names=("A", "B1", "B3", "S")):
    """Scores of stored fits: ``{(row, run): (at its shift, without a shift, rms at its shift)}`` and the curves."""
    out, shown = {}, {}
    for q in names:
        t, y = curves(rows, runs[q], grids)
        shown[q] = (t, y)
        for i, row in enumerate(rows):
            law, shift = law_of(row), row[f"shift_{q}_min"]
            if np.isinf(law.z):
                a, b = runs[q].score_exact(law, shift), runs[q].score_exact(law, 0.0)
                out[i, q] = (a, b, a * runs[q].swing)
            else:
                a, rms = runs[q].score(t, y[:, i], shift)
                out[i, q] = (a, runs[q].score(t, y[:, i], 0.0)[0], rms)
    return out, shown


_s = time.time()
ROWS = {q: [r for _, r in FITS[FITS.reading == q].iterrows()] for q in ("line", "jump")}
SCORES, SHOWN = {}, {}
for q, grids in (("line", (6, 12)), ("jump", (4, 8))):
    SCORES[q], SHOWN[q] = score_table(ROWS[q], RUNS[q], grids)
lap("scores of the stored fits", _s)


def joint_of(i, reading, use=("A", "B1", "B3", "S"), kind=0):
    """Joint score of stored fit ``i`` of a reading; ``kind`` 0 at its shifts, 1 without shifts."""
    return M.joint([SCORES[reading][i, q][kind] for q in use])


# %% [markdown]
# **A second calculation.** The page's functions are first compared with a table that another script computed with NumPy and
# SciPy (finite volumes in $\delta$ marched by `solve_ivp`, eigenfunction series, closed forms, a node scheme for Eq. 12).

# %%
_s = time.time()
C = {f"Z_{T}": M.z_arrhenius(float(T)) for T in (1673, 1723, 1773, 1823)}
C["Z_1683.15"] = M.z_arrhenius(T_PELLET)
C["D_1823_0.01"], C["D_1673_0.04"] = M.z_arrhenius(1823.0) / 0.01, M.z_arrhenius(1673.0) / 0.04
C["D_1723_0.01_table2_exponent"] = M.z_arrhenius(1723.0, d0=3.0888e-4) / 0.01
C.update({f"eq15_1723_{p:.5f}": M.delta_eq(p) for p in (0.69e-3, 1.31e-3)})
C.update({"kJi_0.00131": M.k_ji(1.31e-3), "kJi_0.0007": M.k_ji(7e-4)})
PIECES = {"big": M.LARGE, "small": M.SMALL, "particle": M.PARTICLE, "strut": M.STRUT}
C.update({f"VS_{q}": p.v_over_s for q, p in PIECES.items()})
D_CONST = M.Z_PRINTED / 0.016          # constant diffusivity of the series rows, cm2/s
C["series_big_600s"], C["series_small_120s"] = M.series_mean(M.LARGE, D_CONST, 600.0), M.series_mean(M.SMALL, D_CONST, 120.0)
C["series_robin_big_600s_k1.2e-3"] = M.series_mean(M.LARGE, D_CONST, 600.0, 1.2e-3)
C["series_robin_big_600s_k1e3"] = M.series_mean(M.LARGE, D_CONST, 600.0, 1e3)
for q in ("particle", "strut"):
    u = M.brentq(lambda s: M.series_mean(PIECES[q], 1.0, s * PIECES[q].v_over_s ** 2) - 0.1, 1e-3, 1e2, xtol=1e-14)
    C[f"t90_series_{q}"] = u * PIECES[q].v_over_s ** 2 / D_CONST

# the change after two times of every run, at the constants of the fit with one shift per run
AT = {"A": (2.0, 10.0), "B1": (2.0, 9.0), "B3": (0.5, 2.5), "S": (0.12, 0.5)}
CHANGE = {}
for q, at in AT.items():
    run = RUNS["line"][q]
    t = M.time_steps(60 * max(at), 0.05, 1.1, 8.0, sorted(set(run.gas.knots) | {60 * v for v in at}))
    y = M.mean_curves(run.piece, [law_of(stored(v)) for v in THREE], run.delta0, run.gas, t, (8, 16)) - run.delta0
    for tag, col in zip(("dlaw", "srate", "both"), y.T):
        for v in at:
            CHANGE[tag, q, v] = C[f"change_{tag}_{q}_{v:g}min"] = col[np.abs(t - 60 * v).argmin()]
for i, row in enumerate(ROWS["line"]):
    rule = "perrun" if row.shift_rule == "per run" else "common"
    use = tuple(row.fit_runs.split("+"))
    tag = f"{len(use)}run_{row.law}"
    C[f"score_{rule}_{tag}_joint"] = joint_of(i, "line", use)
    for q in AT:
        C[f"score_{rule}_{tag}_{q}"] = SCORES["line"][i, q][0]
        if rule == "perrun":
            C[f"noshift_{tag}_{q}"] = SCORES["line"][i, q][1]
lap("second calculation", _s)


# %%
def squares_study(length_factor=1.0, form="Eq. 12", nodes=21, weights="nodes"):
    """Score of the printed model on the model points of Figs. 7a and S5, over the swing of each figure.

    ``form`` ('Eq. 12' or 'Eq. 8') and ``weights`` of the mean ('nodes' or 'volume') are those of ``PrintedScheme``;
    ``nodes=None`` takes Eq. 8 by finite volumes instead. In Fig. S5 the gas jumps to its final value, as the
    Supporting Information states.
    """
    piece = replace(M.LARGE, length=length_factor * M.LARGE.length)
    out = {}
    for name, points, d0, gas in (("7a", SQUARES_7A, RUNS["line"]["A"].delta0, RUNS["line"]["A"].gas),
                                  ("s5", SQUARES_S5, D_START_S, M.LaggedGas(D_START_S, D_END_S, P_START_S, P_END_S))):
        at = 60.0 * points[:, 0]
        if nodes:
            y = M.PrintedScheme(piece, M.Z_PRINTED, nodes, form, weights).curve(d0, gas, at)
        else:
            t = M.time_steps(at.max(), 0.1, 1.15, 30.0 if name == "7a" else 12.0, gas.knots)
            y = CubicSpline(t, M.mean_curves(piece, [M.Law()], d0, gas, t)[:, 0])(at)
        rms = float(np.sqrt(np.mean((y - points[:, 1]) ** 2)))
        out[name], out[name + "_rms"], out[name + "_curve"] = rms / abs(float(gas.delta(1e9)) - d0), rms, y
    return out


_s = time.time()
SQ12, SQ8 = squares_study(), squares_study(nodes=None)
SQ8_NODES, SQ12_VOLUME = squares_study(form="Eq. 8"), squares_study(weights="volume")
SQ_N = {n: squares_study(nodes=n) for n in (41, 61)}
R.update(eq12_fig7a=SQ12["7a"], eq12_figs5=SQ12["s5"], eq8_fig7a=SQ8["7a"], eq8_nodes_fig7a=SQ8_NODES["7a"],
         eq8_nodes_figs5=SQ8_NODES["s5"], eq12_volume_fig7a=SQ12_VOLUME["7a"])
C.update({"eq12_7a_score_21nodes": SQ12["7a"], "eq12_S5_score_21nodes": SQ12["s5"], "eq8_7a_score": SQ8["7a"], "eq8_S5_score": SQ8["s5"]})
C.update({f"eq12_S5_score_{n}nodes": SQ_N[n]["s5"] for n in (41, 61)})
for v in (1, 5, 10):
    C[f"eq12_7a_value_{v}min"] = SQ12["7a_curve"][np.abs(SQUARES_7A[:, 0] - v).argmin()]
for v in (1.02, 5.03, 10):
    C[f"eq12_S5_value_{v}min"] = SQ12["s5_curve"][np.abs(SQUARES_S5[:, 0] - v).argmin()]


def best_z_eq8():
    """The Z (cm2/s) with which Eq. 8 fits the squares of Fig. 7a best (for the table of the second calculation only)."""
    run = RUNS["line"]["A"]
    t = M.time_steps(60 * SQUARES_7A[-1, 0], 0.1, 1.15, 30.0, run.gas.knots)
    zs = M.Z_PRINTED * np.array([1.0, 1.06, 1.12, 1.18, 1.24, 1.3])
    y = CubicSpline(t, M.mean_curves(M.LARGE, [M.Law(z) for z in zs], run.delta0, run.gas, t))(60 * SQUARES_7A[:, 0])
    cost = CubicSpline(zs / M.Z_PRINTED, np.mean((y - SQUARES_7A[:, 1:]) ** 2, axis=0))
    found = M.find_roots(lambda v: float(cost(v, 1)), 1.0, 1.3)["roots"]
    if len(found) != 1:
        raise RuntimeError("the best Z is not inside the range")
    return found[0] * M.Z_PRINTED


C["eq8_bestZ_7a_per_min"] = 60 * best_z_eq8()
lap("Eq. 12 and Eq. 8", _s)


# %%
def carried(law, T=T_PELLET):
    """The law with its Z carried from 1450 degC to ``T`` by the printed activation energy."""
    return replace(law, z=law.z * M.z_arrhenius(T) / M.z_arrhenius(T_FIT))


def isothermal(T_C):
    """End of the weight loss of Fig. 8 (mean from 30 min on, mg) and the delta at its start and end."""
    q = FIG8[FIG8.T_C == T_C]
    end = float(q[q.t_min >= 30].mass_change_mg.mean())
    d1 = float(KN.delta[T_C])
    return end, d1 + end * 10.7563 / 911.4, d1           # A Eq. 14


def times_study(laws, k_override=None, pieces=("particle", "strut", "big"), **coarse):
    """Times (s) for 90 % of the step of Fig. 7a in particle, strut and cylinder; laws as columns."""
    if k_override is not None:
        laws = [law if np.isinf(law.k1) else replace(law, k1=k_override) for law in laws]
    return {q: M.time_for_fraction(PIECES[q], laws, *STEP, **coarse) for q in pieces}


def pellet_study(laws, thickness_factor=1.0, delta0=0.0081, T=T_PELLET, **coarse):
    """Times (min) for 90 % of the change of the pellet: the printed law, then ``laws`` carried to ``T``."""
    piece = replace(M.PELLET, length=thickness_factor * M.PELLET.length)
    return M.time_for_fraction(piece, [M.Law(M.z_arrhenius(T))] + [carried(q, T) for q in laws], delta0,
                               float(KN.delta[1410]), P_PELLET, **coarse) / 60.0


_s = time.time()
BASE = [law_of(stored(q)) for q in THREE]
SMALL_TIMES = times_study([M.Law()] + BASE)
for q in ("particle", "strut"):
    C.update({f"t90_{q}_{tag}_s": v for tag, v in zip(("printed", "dlaw", "srate", "both"), SMALL_TIMES[q])})
PELLET_TIMES = pellet_study(BASE)
C.update({f"t90_pellet_{tag}_s": 60 * v for tag, v in zip(("printed", "dlaw", "srate", "both"), PELLET_TIMES)})


def gas_study(flow=FLOW_PELLET, exponents=(0.17, 0.25)):
    """Shortest time (min) in which the gas can carry off the oxygen of the pellet: three estimates."""
    a = M.eq15_constants(T_PELLET)[0]
    args = (MASS_PELLET, flow, P_PELLET, 0.0081, float(KN.delta[1410]))
    return dict(gas_tau_min=M.gas_time_constant(MASS_PELLET, flow, P_PELLET, float(KN.delta[1410]), a) / 60,
                gas_linear_min=np.log(10) * M.gas_time_constant(MASS_PELLET, flow, P_PELLET, float(KN.delta[1410]), a) / 60,
                gas_eq15_min=M.gas_time(*args, a) / 60,
                **{f"gas_{q}_min": M.gas_time(*args, e) / 60 for q, e in zip(("low", "high"), exponents)})


R.update(gas_study())
C["pellet_gas_tau_min"], C["pellet_gas_t90_min"] = R["gas_tau_min"], R["gas_linear_min"]
CHECK = assert_check_values(C, page=PAGE)
lap("times of the pieces", _s)
_table = load_data("check_values.csv", page=PAGE)
_near = max((abs(CHECK[n]) / r, n) for n, r in zip(_table.name, _table.rtol))
print(f"{len(CHECK)} of {len(_table)} rows agree; the row nearest to its limit uses {100 * _near[0]:.0f} % of it ({_near[1]})")

# %% [markdown]
# ## Results
#
# ### R1. The printed diffusivity beside a measured 1 mm pellet
#
# Knoblauch et al. heated a dense pellet in argon and followed its loss of oxygen at constant temperature. Their run at 1410 °C
# and 7·10⁻⁴ atm lies inside the range that Ackermann et al. covered (1400 to 1550 °C, 3·10⁻⁴ to 2.5·10⁻³ atm). It is a reduction, while the fitted runs of R2 are oxidations; the paper uses one diffusivity for both (Fig. 9,
# p. 5223). It reports that oxidation was always faster (p. 5220) and that its model gives this difference (p. 5222). The times that the laws of R2 give for the pellet therefore also assume that a surface rate fitted to oxidations at 1450 °C holds for a reduction at 1410 °C. The $Z$ of the printed law follows from the printed $D_0$ and $E_A$.

# %%
_s = time.time()


def crossing(t, y, level):
    """The one time at which the straight lines through ``(t, y)`` pass ``level``."""
    found = M.find_roots(lambda v: float(np.interp(v, t, y)) - level, float(t[0]), float(t[-1]), n_scan=400)["roots"]
    if len(found) != 1:
        raise RuntimeError(f"{len(found)} crossings of {level}")
    return found[0]


END_MG, D0_READ, D1_PELLET = isothermal(1410)
R["pellet_measured_min"] = float(np.log(10) * KN.tau_min[1410])
_q = FIG8[(FIG8.T_C == 1410) & (FIG8.t_min <= 20)]
R["pellet_curve_min"] = crossing(_q.t_min.to_numpy(), _q.mass_change_mg.to_numpy(), 0.9 * END_MG)
for n, v in zip(("printed", "steep", "surface", "both"), PELLET_TIMES):
    R[f"pellet_{n}_min"] = float(v)
R["pellet_ratio"] = R["pellet_measured_min"] / R["pellet_printed_min"]
R["pellet_ratio_laws"] = R["pellet_measured_min"] / max(PELLET_TIMES[1:])

# how the printed law's time moves with what is not known exactly (a time is proportional to 1/Z)
SENS = [("as above", R["pellet_printed_min"])]
for dT in (-25.0, 25.0):
    SENS.append((f"temperature {dT:+.0f} K", R["pellet_printed_min"] * M.z_arrhenius(T_PELLET) / M.z_arrhenius(T_PELLET + dT)))
SENS.append(("Z of Fig. 7a at 1450 °C carried with the printed activation energy",
             R["pellet_printed_min"] * M.z_arrhenius(T_PELLET) / carried(M.Law()).z))
for d0 in (0.0075, 0.0090):
    SENS.append((f"start at delta {d0:.4f} instead of 0.0081", float(pellet_study([], delta0=d0)[0])))
R["pellet_printed_max_min"] = max(v for _, v in SENS)
R["pellet_printed_min_min"] = min(v for _, v in SENS)
R["pellet_ratio_least"] = R["pellet_measured_min"] / R["pellet_printed_max_min"]
print(f"weight loss at 1410 C: {END_MG:.3f} mg, so delta runs from {D0_READ:.4f} to {D1_PELLET:.4f}")
print(f"{'time for 90 % of the change of the pellet, printed law':<72}  min")
for n, v in SENS:
    print(f"  {n:<70} {v:6.3f}")

# the two other temperatures of the pellet lie below the range of the diffusivity
OTHER = []
for T_C in (1300, 1355):
    _, a, b = isothermal(T_C)
    law = M.Law(M.z_arrhenius(T_C + 273.15))
    OTHER.append((T_C, float(np.log(10) * KN.tau_min[T_C]), float(M.time_for_fraction(M.PELLET, [law], a, b, P_PELLET)[0]) / 60))
    print(f"  {T_C} C (below the fitted range): printed law carried down {OTHER[-1][2]:.2f} min, from the fitted time constant {OTHER[-1][1]:.2f} min")
R["pellet_ratio_1355"], R["pellet_ratio_1300"] = OTHER[1][1] / OTHER[1][2], OTHER[0][1] / OTHER[0][2]

# the other stored fits of the three laws
ALT = [(q, r) for q in ("line", "jump") for r in ("per run", "common")]
ALT_LAWS = {v: [law_of(stored(v, *a)) for a in ALT] for v in THREE}
RANGE, COARSE = {}, dict(grids=(4, 8), divisions=40)
for v in THREE:
    RANGE[v, "pellet"] = pellet_study(ALT_LAWS[v], **COARSE)[1:]
    for q in ("particle", "strut"):
        RANGE[v, q] = M.time_for_fraction(PIECES[q], ALT_LAWS[v], *STEP, **COARSE)
R["pellet_laws_max_min"] = max(RANGE[v, "pellet"].max() for v in THREE)


def closed_study(thickness_factor=1.0):
    """The pellet with its lower face closed and its rim open: by symmetry a pellet of twice the thickness, both faces open."""
    t = pellet_study([q for v in THREE for q in ALT_LAWS[v]], thickness_factor=2 * thickness_factor, **COARSE)
    return {"pellet_closed_min": float(t[0]), "pellet_closed_ratio": float(R["pellet_measured_min"] / t[0]),
            "pellet_closed_laws_max_min": float(t[1:].max())}


def ji_study(p=P_PELLET):
    """Times (min) of the pellet with the surface rate of Ji et al. (Eq. 11, 1400 °C) at the oxygen pressure ``p``."""
    k = float(M.k_ji(p))
    alone = [np.log(10) * replace(M.PELLET, length=f * M.PELLET.length).v_over_s / k / 60 for f in (1, 2)]
    both = M.time_for_fraction(M.PELLET, [M.Law(M.z_arrhenius(T_PELLET), 1.0, k)], 0.0081, D1_PELLET, p)[0] / 60
    return {"pellet_ji_min": float(alone[0]), "pellet_ji_closed_min": float(alone[1]), "pellet_ji_both_min": float(both)}


R.update(closed_study())
R.update(ji_study())
lap("times of the pieces", _s)
say("**Measured against printed.** With the printed diffusivity and both flat faces open the pellet makes 90 % of its change in <<pellet_printed_min:.2f>> min. "
    "The time constant of <<tau:.2f>> min that Knoblauch et al. fitted gives <<pellet_measured_min:.1f>> min, and their measured curve itself "
    "(Fig. 8, DIGITISED) passes 90 % at <<pellet_curve_min:.1f>> min. The factor is <<pellet_ratio:.0f>>, and at least "
    "<<pellet_ratio_least:.0fd>> over the variations in the table, all with both faces open (threshold 8). With the lower face closed the printed law gives "
    "<<pellet_closed_min:.1f>> min, a factor <<pellet_closed_ratio:.1f>>, below that threshold.", tau=KN.tau_min[1410])
say("**The laws fitted to the cylinders do not give it either.** The steeper diffusivity gives <<pellet_steep_min:.2f>> min, the surface rate <<pellet_surface_min:.1f>> min and "
    "both together <<pellet_both_min:.1f>> min. Over the four stored fits of each law the longest time is <<pellet_laws_max_min:.1f>> min, and <<pellet_closed_laws_max_min:.1f>> min with the lower face closed. "
    "At 1355 and 1300 °C, below the range of the diffusivity, the times from the fitted time constants are <<pellet_ratio_1355:.1f>> and "
    "<<pellet_ratio_1300:.1f>> times those of the printed law carried down.")
say("**A surface rate measured on another sample comes nearer.** Eq. 11 of Ji et al., for 1400 °C and small steps, gives <<k:.1e>> cm/s at 7·10⁻⁴ atm; Knoblauch et al. derive <<kk:.2e>> cm/s from the pellet. "
    "With the rate of Ji et al. alone the pellet needs <<pellet_ji_min:.1f>> min, with the printed diffusivity as well <<pellet_ji_both_min:.1f>> min, and with the rate alone and the lower face closed <<pellet_ji_closed_min:.1f>> min.",
    k=float(M.k_ji(P_PELLET)), kk=100 * float(KN.K_m_per_s[1410]))

JI_FIG4 = (6.92e-3, 9.58e-3)       # 1/s, our reading of Fig. 4 of Ji et al. (600 ppi): 1/tau at 92 and from 418 cm3/min per g on
JI_SAMPLE = dict(width_mm=5.48, thickness_mm=0.56)             # p. 21556
JI_STEP_ATM = (1.6e-3, 9.1e-4)                                  # Fig. 3 caption: the step whose time constants Fig. 4 gives


def ji_sample(thickness_mm=JI_SAMPLE["thickness_mm"], rate=JI_FIG4[1]):
    """90 % time of the sample of Ji et al. from the reading of Fig. 4 and from the printed diffusivity alone, s."""
    d0, d1 = (float(M.delta_eq(p, 1673.15)) for p in JI_STEP_ATM)
    printed = M.time_for_change(1e-3 * JI_SAMPLE["width_mm"], 1e-3 * thickness_mm, float(M.z_arrhenius(1673.15)), np.inf, d0, d1, 1.0, 1673.15)
    return {"ji_sample_measured_s": float(np.log(10) / rate), "ji_sample_printed_s": float(printed), "ji_sample_ratio": float(np.log(10) / rate / printed)}


R.update(ji_sample())
say("**A second small piece.** The sample of Ji et al. is <<th:.2f>> mm thick, <<w:.2f>> mm wide and free-standing (p. 21556). For its step of Fig. 3 at 1400 °C, from <<p0:s>> to <<p1:s>> atm, the time constant did not change from "
    "418 to 523 cm³/min per gram (p. 21558). Our reading of Fig. 4 there is 1/τ = <<rate:.2e>> 1/s, so 90 % of the change of its conductivity takes <<ji_sample_measured_s:.0f>> s; the printed diffusivity alone, for a disc of that width and thickness, gives "
    "<<ji_sample_printed_s:.0f>> s, a factor <<ji_sample_ratio:.0f>> less (the sample is a longer bar, which takes a little longer than the disc). Ji et al. read the exponential profile at these flows as control by the surface (p. 21558). This is one more piece much slower than "
    "the printed diffusivity says; it does not show what slows the pellet of Knoblauch et al.",
    th=JI_SAMPLE["thickness_mm"], w=JI_SAMPLE["width_mm"], p0=f"{1e3 * JI_STEP_ATM[0]:.1f}·10⁻³", p1=f"{1e4 * JI_STEP_ATM[1]:.1f}·10⁻⁴", rate=JI_FIG4[1])

# %% [markdown]
# **How much of it can be the gas?** The argon has to carry off the oxygen that leaves the pellet. Ji et al. (2016, Eqs. 5
# to 9, pp. 21555 and 21556) give the balance for a gas that leaves in equilibrium with the solid: $n\,d\delta/dt =
# 2F\,(p(\delta) - p_{in})$ with $n$ moles of ceria and a molar flow $F$. With perfect mixing and no other source or sink of
# oxygen, no contact can be faster.

# %%
R["flow_per_gram"] = FLOW_PELLET / MASS_PELLET
say("The pellet had <<flow_per_gram:.0f>> cm³/min per gram. Integrated over its change, the balance gives <<gas_eq15_min:.1f>> min for 90 %, and <<gas_low_min:.1f>> to <<gas_high_min:.1f>> min with "
    "exponents of the equilibrium curve from 0.17 to 0.25 (CHOSEN). **With perfect contact the gas alone needs about <<gas_low_min:.0f>> to <<gas_high_min:.0f>> of the "
    "<<pellet_measured_min:.1f>> minutes**. The form of Ji et al. for a small change (Eq. 8) gives <<gas_linear_min:.1f>> min and is no bound here: over this change the equilibrium pressure falls by a factor <<fall:.0f>>. "
    "The estimate takes the 85 ml/min at 0 °C and 1 atm, the 7·10⁻⁴ atm, which the paper infers "
    "from the final $\\delta$, as the pressure of the entering gas, and perfect contact; with poorer contact the share of the gas can be larger. For Ji et al. the time constant at about this flow per gram was "
    "<<slow:.1f>> times that at high flow (our reading of Fig. 4, p. 21558); it no longer changed from 418 to 523 cm³/min per gram. So the comparison "
    "does not show which step sets the time.",
    fall=(0.0081 / D1_PELLET) ** (-1 / M.eq15_constants(T_PELLET)[0]), slow=JI_FIG4[1] / JI_FIG4[0])

# %%
_s = time.time()
SIZES = np.geomspace(1e-4, 0.25, 7)                          # volume over surface, cm
BOTH_SIZES = np.array([M.time_for_fraction(M.Piece(3 * v, 6 * v), [BASE[2]], *STEP, **COARSE)[0] for v in SIZES])
PELLET_STEP = M.time_for_fraction(M.PELLET, [M.Law()] + BASE, *STEP)
_a = sorted_points("ackermann-2014-fig7a", "t_min", "delta_tga_line")
R["cylinder_curve_min"] = crossing(_a[:, 0], _a[:, 1], STEP[0] + 0.9 * (STEP[1] - STEP[0]))
_vp = M.PARTICLE.v_over_s
LINES = [("printed diffusivity", "C3", "-", SMALL_TIMES["particle"][0] * (SIZES / _vp) ** 2),
         ("steeper diffusivity", "C1", "--", SMALL_TIMES["particle"][1] * (SIZES / _vp) ** 2),
         ("surface rate", "C0", "-", SMALL_TIMES["particle"][2] * SIZES / _vp), ("both", "C2", "-.", BOTH_SIZES)]

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6))
t = M.time_steps(3600.0, 0.02, 1.12, 60.0)
gas = M.LaggedGas(0.0081, D1_PELLET, 1e-9, P_PELLET)
y = M.mean_curves(M.PELLET, [M.Law(M.z_arrhenius(T_PELLET))] + [carried(q) for q in BASE], 0.0081, gas, t, (6, 12))
for (name, c, ls, _), col in zip(LINES, y.T):
    ax[0].semilogx(t[1:] / 60, 100 * (col[1:] - 0.0081) / (D1_PELLET - 0.0081), color=c, ls=ls, lw=2, label=name)
ax[0].semilogx(t[1:] / 60, 100 * (1 - np.exp(-t[1:] / 60 / KN.tau_min[1410])), "k-", lw=2.5, label="time constant 5.02 min fitted by Knoblauch et al.")
_q = FIG8[FIG8.T_C == 1410]
ax[0].semilogx(_q.t_min, 100 * _q.mass_change_mg / END_MG, "ko", ms=3.5, mfc="w", label="measured (Fig. 8, digitised)")
ax[0].axhline(90, color="0.6", lw=0.8)
ax[0].plot([R["gas_low_min"], R["gas_high_min"]], [93, 93], color="C4", lw=6, solid_capstyle="butt", label="90 %: shortest time for the gas (our estimate)")
ax[0].set(xlim=(0.01, 60), ylim=(0, 104), xlabel="time (min)", ylabel="part of the change made (%)",
          title="1.05 mm pellet at 1410 °C: measured and computed")
ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
for name, c, ls, v in LINES:
    ax[1].loglog(10 * SIZES, v, color=c, ls=ls, lw=2, label=name)
MARKS = {"particle\n10 µm": (M.PARTICLE, SMALL_TIMES["particle"]), "strut\n0.4 mm": (M.STRUT, SMALL_TIMES["strut"]),
         "pellet\n1.05 mm": (M.PELLET, PELLET_STEP), "cylinder\n1.1 cm": (M.LARGE, SMALL_TIMES["big"])}
for name, (piece, times) in MARKS.items():
    x = 10 * piece.v_over_s
    for (_, c, _, _), v in zip(LINES, times):
        ax[1].plot(x, v, "o", color=c, ms=5)
    ax[1].axvline(x, color="0.75", lw=0.8, zorder=0)
    ax[1].text(x, 1.5e-5, name, fontsize=8, ha="center", va="bottom", bbox=dict(fc="w", ec="none", pad=1))
ax[1].plot(10 * M.PELLET.v_over_s, 60 * R["pellet_measured_min"], "k*", ms=13, label="pellet, reduction at 1410 °C (fitted time constant)")
ax[1].plot(10 * M.LARGE.v_over_s, 60 * R["cylinder_curve_min"], "k^", ms=8, label="measured, cylinder at 1450 °C")
ax[1].set(ylim=(1e-5, 5e3), xlabel="size: volume over surface (mm)", ylabel="time for 90 % of the change (s)",
          title="1450 °C: close together at the cylinder, far apart at small sizes")
ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
fig.tight_layout()
plt.show()
lap("figures", _s)

# %% [markdown]
# *Left:* both faces open. *Right:* lines are cylinders as long as they are wide, dots the four pieces in their own shapes, for
# the step of Fig. 7a at 1450 °C with a gas that changes at once; the measured points have their own gas.

# %%
for n, i in (("printed", 0), ("steep", 1), ("surface", 2), ("both", 3)):
    R[f"particle_{n}_s"], R[f"strut_{n}_s"], R[f"cylinder_{n}_s"] = (float(SMALL_TIMES[q][i]) for q in ("particle", "strut", "big"))
R["particle_steep_ms"], R["particle_printed_ms"] = 1e3 * R["particle_steep_s"], 1e3 * R["particle_printed_s"]
R["particle_ji_s"] = float(np.log(10) * _vp / M.k_ji(M.P_REF))
R["particle_ratio"] = min(R["particle_surface_s"], R["particle_both_s"]) / R["particle_steep_s"]
R["strut_ratio"] = min(R["strut_surface_s"], R["strut_both_s"]) / R["strut_steep_s"]
print("time (s) for 90 % of the step 0.01706 to 0.01492 at 1450 C, gas changed at once; range over the four stored fits")
print(f"{'':<22}{'particle, 10 um':>26}{'strut, 0.4 mm':>24}")
print(f"{'printed diffusivity':<22}{R['particle_printed_s']:>10.3g}{'':>16}{R['strut_printed_s']:>10.3g}")
for v, n in zip(THREE, ("steep", "surface", "both")):
    print(f"{THREE[v]:<22}" + "".join(f"{R[f'{q}_{n}_s']:>10.3g} ({RANGE[v, q].min():.3g} to {RANGE[v, q].max():.3g})" for q in ("particle", "strut")))
say("**Particle and strut.** Ackermann et al. expect reduction \"in the order of milliseconds\" for a 10 µm particle and seconds for a 0.4 mm strut, at 1450 °C, for a small step in a constant gas (p. 5222); "
    "the printed law gives <<particle_printed_ms:.2f>> ms and <<strut_printed_s:.1f>> s. The three laws lie close on the large cylinder (<<a:.0f>>, <<b:.0f>> and <<c:.0f>> min after a jump of the gas) and part for small pieces. For the particle "
    "the steeper diffusivity gives <<particle_steep_ms:.2f>> ms, the surface rate <<particle_surface_s:.2f>> s and both together <<particle_both_s:.2f>> s. The laws with a surface rate "
    "are at least <<particle_ratio:.0fd>> times slower there (threshold 300) and <<strut_ratio:.0fd>> times for the strut (threshold 10). The rate of Ji et al. "
    "gives <<particle_ji_s:.2f>> s for the particle.", a=R["cylinder_steep_s"] / 60, b=R["cylinder_surface_s"] / 60, c=R["cylinder_both_s"] / 60)

# %% [markdown]
# ### R2. Four weight curves, three laws
#
# Each law gets one set of constants for four runs at 1450 °C.

# %%
def show_scores(reading):
    """The scores of every stored fit of one reading."""
    print("A: Fig. 7a; B1 and B3: Fig. 4, large and small cylinder; S: Fig. S5, to 0.35 atm")
    print(f"gas before the first sample: {reading}.  score = rms / swing at the stored shift; in brackets without a shift")
    print(f"{'law':<34}{'shift':<9}{'fitted to':<12}" + "".join(f"{q:>15}" for q in ("A", "B1", "B3", "S")) + f"{'joint':>8}")
    for i, row in enumerate(ROWS[reading]):
        use = tuple(row.fit_runs.split("+"))
        name = {"Z_only": "printed form, refitted", "k_const": "surface rate, constant", "Z_k": "both, constant rate"}.get(row.law, THREE.get(row.law))
        print(f"{name:<34}{row.shift_rule:<9}{len(use)} runs      "
              + "".join(f"{SCORES[reading][i, q][0]:>7.3f} ({SCORES[reading][i, q][1]:.3f})" for q in ("A", "B1", "B3", "S"))
              + f"{joint_of(i, reading, use):>8.3f}")


for q in ("line", "jump"):
    show_scores(q)
print("rms in delta at the stored shift, reading 'line', one shift per run:")
for v in ("Z_only", *THREE):
    i = [j for j, r in enumerate(ROWS["line"]) if r.law == v and r.shift_rule == "per run" and len(r.fit_runs) > 8][0]
    print(f"  {v:<10}" + "".join(f"  {q} {SCORES['line'][i, q][2]:.1e}" for q in ("A", "B1", "B3", "S")))


def verdict(laws, runs="A+B1+B3+S", kind=0):
    """Joint scores of the stored fits of ``laws`` over both readings and both shift rules."""
    return {(r.law, q, r.shift_rule): joint_of(i, q, tuple(runs.split("+")), kind)
            for q in ("line", "jump") for i, r in enumerate(ROWS[q]) if r.law in laws and r.fit_runs == runs}


V3, VP = verdict(tuple(THREE)), verdict(("Z_only",))
V3_3, VK = verdict(("Z_only", "k_const", "Z_k"), "A+B1+B3"), verdict(("k_const",))
for n, v in (("steep", "Z_m"), ("surface", "k_p_n"), ("both", "Z_k_p_n")):
    R[f"joint_{n}_max"] = max(x for k, x in V3.items() if k[0] == v)
    R[f"joint_{n}"] = V3[v, "line", "per run"]
R["joint_least"] = min(V3.values())
R["joint_printed_min"], R["joint_printed_max"] = min(VP.values()), max(VP.values())
R["joint_constant_rate_min"] = min(VK.values())
R["joint3_printed_max"] = max(x for k, x in V3_3.items() if k[0] == "Z_only")
R["joint3_surface_max"] = max(x for k, x in V3_3.items() if k[0] == "k_const")
R["stored_gap"] = max(abs(joint_of(i, q, tuple(r.fit_runs.split("+"))) / r.joint_score - 1) for q in ("line", "jump") for i, r in enumerate(ROWS[q]))
i3 = {v: [j for j, r in enumerate(ROWS["line"]) if r.law == v and r.shift_rule == "per run" and r.fit_runs == "A+B1+B3+S"][0] for v in ("Z_only", *THREE)}
j3 = {v: [j for j, r in enumerate(ROWS["jump"]) if r.law == v and r.shift_rule == "per run" and r.fit_runs == "A+B1+B3+S"][0] for v in THREE}
for n, v in (("steep", "Z_m"), ("surface", "k_p_n"), ("both", "Z_k_p_n")):
    R[f"noshift_b3_{n}"], R[f"noshift_jump_b3_{n}"] = SCORES["line"][i3[v], "B3"][1], SCORES["jump"][j3[v], "B3"][1]
N_FIT = [stored(v, q, r).n_pressure for v in ("k_p_n", "Z_k_p_n") for q, r in ALT]         # exponents of the pressure
A_EDGE = [abs(stored(v, q, r).shift_A_min) > 0.249 for v in THREE for q, r in ALT]

# %%
say("**All three laws fit.** Over both readings of the gas and both rules for the shift, the joint score is at most about <<joint_steep_max:.3f>> for the steeper diffusivity, "
    "<<joint_surface_max:.3f>> for the surface rate and <<joint_both_max:.3f>> for both (threshold 0.045), and at least <<joint_least:.3fd>>. The printed form $Z/\\delta$ with a new $Z$ gets <<joint_printed_min:.3f>> to "
    "<<joint_printed_max:.3f>>, and a surface rate that does not depend on the pressure at least <<joint_constant_rate_min:.3fd>>. In <<edge:d>> of the <<of:d>> fits of the three laws the shift of Fig. 7a lies at its limit. The fitted exponents of the pressure, "
    "<<a:.2f>> to <<b:.2f>> for the surface rate alone and <<c:.2f>> to <<d:.2f>> for both, are lower than the 0.84 of Ji et al., and 0.35 atm lies outside their range.",
    edge=sum(A_EDGE), of=len(A_EDGE), a=min(N_FIT[:4]), b=max(N_FIT[:4]), c=min(N_FIT[4:]), d=max(N_FIT[4:]))
say("**The run at 0.35 atm makes the difference.** On the other three runs alone the printed form with its own $Z$ gets at most <<joint3_printed_max:.3fu>> and a "
    "constant surface rate with no resistance in the solid at most <<joint3_surface_max:.3fu>>: they do not decide between diffusion and surface. The authors write that their model does not describe the rate at 0.35 atm (p. 5223) "
    "and name \"higher order functions\" of $\\delta$ as an alternative (p. 5223). The page adds that a surface rate that rises with the pressure does as well on this run; Knoblauch et al. use such a rate to explain the jump of the oxidation rate of their own pellet (p. 5858).")
say("**What the first minute does.** It matters most for the small cylinder. Without a shift and with a straight line to the first gas sample the scores are <<noshift_b3_steep:.3f>> (steeper diffusivity), <<noshift_b3_surface:.3f>> (surface rate) "
    "and <<noshift_b3_both:.3f>> (both). So at face value this run sides with diffusion. With a jump they are <<noshift_jump_b3_steep:.3f>>, <<noshift_jump_b3_surface:.3f>> and <<noshift_jump_b3_both:.3f>>: the order is reversed. The first gas sample is at 1.2 min, "
    "and the drawn weight starts at -0.53·10⁻³, a fifth of its whole change. The authors read this run as a sample \"at chemical equilibrium for all times\" and write that the release of oxygen \"fully limited the rate of reduction in the smallest sample\" (p. 5220).")

# %%
_s = time.time()
LAW_COLOURS = {"Z_only": "C3", "Z_m": "C1", "k_p_n": "C0", "Z_k_p_n": "C2"}
fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
TITLES = {"A": "A: large cylinder, 0.69 to 1.31·10⁻³ atm (Fig. 7a)", "B1": "B1: large cylinder, 1.10 to 2.25·10⁻³ atm (Fig. 4)",
          "B3": "B3: small cylinder, 1.10 to 2.25·10⁻³ atm (Fig. 4)", "S": "S: large cylinder, 2.3·10⁻³ to 0.35 atm (Fig. S5)"}
for a, q in zip(axes.flat, ("A", "B1", "B3", "S")):
    run, (t, y) = RUNS["line"][q], SHOWN["line"][q]
    a.plot(run.t, 1e3 * run.delta, "k." if q != "S" else "k-", ms=4, lw=1.2, label="measured")
    if q != "S":
        a.plot(np.array(run.gas.t) / 60, 1e3 * np.array(run.gas.eq), color="0.6", ls=":", lw=1.5, label="gas (equilibrium value)")
    for v in ("Z_only", *THREE):
        shift = ROWS["line"][i3[v]][f"shift_{q}_min"]
        x = t / 60 - shift
        a.plot(x[x >= 0], 1e3 * y[x >= 0, i3[v]], color=LAW_COLOURS[v], ls="-" if v != "Z_only" else ":", lw=1.7,
               label=THREE.get(v, "printed form, refitted"))
    a.set(title=TITLES[q], xlabel="time (min)", ylabel="mean δ (10⁻³)", xlim=(0, {"A": 20, "B1": 20, "B3": 13, "S": 3}[q]))
axes.flat[0].legend(fontsize=8)
fig.suptitle("Three laws with one set of constants each fit all four weight curves; the printed form does not", y=0.995)
fig.tight_layout()
plt.show()
lap("figures", _s)

# %% [markdown]
# Gas read as a straight line to the first sample; each model curve is drawn at the time shift of its run.

# %%
_s = time.time()
# the run of Fig. 4 that is not in the fit: large cylinder on the large crucible
B2, B2_AS_B1 = {}, []
for q in ("line", "jump"):
    run = RUNS[q]["B2"]
    t, y = curves([stored(v, q) for v in ("Z_only", *THREE)], run, (6, 12))
    for v, col in zip(("Z_only", *THREE), y.T):
        shifts = np.arange(-30, 31) * 0.05                      # to 1.5 min, beyond the window of the fit on both sides
        s = np.array([run.score(t, col, h)[0] for h in shifts])
        inside = np.abs(shifts) <= 1.2001
        if v in THREE:
            B2_AS_B1.append(run.score(t, col, stored(v, q).shift_B1_min)[0])      # with the shift of the same cylinder on the small crucible
        B2[q, v] = (float(s[inside].min()), float(shifts[inside][s[inside].argmin()]), float(run.score(t, col, 0.0)[0]), float(s.min()))
print("run B2 (not fitted), constants of the four-run fits: score at its best shift within 1.2 min (shift; score without shift; best within 1.5 min);",
      f"a score of 0.05 is {0.05 * RUNS['line']['B2'].swing:.1e} in delta")
for v in ("Z_only", *THREE):
    print(f"  {THREE.get(v, 'printed form, refitted'):<24}" + "   ".join(f"{q}: {B2[q, v][0]:.3f} ({B2[q, v][1]:+.2f}; {B2[q, v][2]:.3f}; {B2[q, v][3]:.3f})" for q in ("line", "jump")))
R["b2_three_min"], R["b2_three_max"] = min(B2[q, v][0] for q in ("line", "jump") for v in THREE), max(B2[q, v][0] for q in ("line", "jump") for v in THREE)
R["b2_printed_min"] = min(B2[q, "Z_only"][0] for q in ("line", "jump"))
B2_SHIFT = [B2[q, v][1] for q in ("line", "jump") for v in THREE]
if max(B2_SHIFT) >= 0:
    raise RuntimeError("the text says that every best shift on run B2 is negative")
EDGE = sum(v < -1.19 for v in B2_SHIFT)

# the gas of the run to 0.35 atm: its time constant is not printed
LAGS = (0.5, 2.0, 5.0, 7.0)


def lag_study(lags=LAGS, rows=None):
    """Scores of the three laws on run S for several time constants of the gas (s)."""
    rows = rows or [stored(v) for v in THREE]
    return {h: [score_table(rows, {"S": make_runs("line", h)["S"]}, (6, 12), ("S",))[0][i, "S"][0] for i in range(len(rows))] for h in lags}


LAG = lag_study()
print("run S: score of the three laws against the time constant of the gas (s)")
for h, v in LAG.items():
    print(f"  {h:5.2f}" + "".join(f"{x:8.3f}" for x in v))
R["lag_score_max"] = max(max(v) for v in LAG.values())


def neighbours(reading, factor=1.0, step=0.1, names=("Z_only", *THREE)):
    """Joint score of each law with one constant changed by +-``step``, over that of the stored constants.

    Each curve takes its best shift again. ``factor`` multiplies the stored Z and k first.
    """
    base = [law_of(stored(v, reading)) for v in names]
    base = [replace(q, z=factor * q.z, k1=factor * q.k1) for q in base]
    laws, owner = list(base), list(range(len(base)))
    for i, law in enumerate(base):
        for name in ("z", "m", "k1", "n"):
            if np.isfinite(getattr(law, name)) and getattr(law, name) != 0 and not (name == "m" and law.m == 1.0):
                for s in (1 - step, 1 + step):
                    laws.append(replace(law, **{name: s * getattr(law, name)}))
                    owner.append(i)
    window = {"A": np.arange(-5, 6) * 0.05, "B1": np.arange(-24, 25) * 0.05, "B3": np.arange(-24, 25) * 0.05, "S": -0.03 - 0.05 * np.arange(7)}
    best = np.empty((len(laws), 4))
    for j, (q, h) in enumerate(window.items()):
        run = replace(RUNS[reading][q], steps=(0.1, 1.2, 20.0))
        t, y = curves(laws, run, (8,))
        best[:, j] = [min(run.score(t, col, v)[0] for v in h) for col in y.T]
    total = np.sqrt(np.mean(best ** 2, axis=1))
    return [float(min(total[k] for k in range(len(base), len(laws)) if owner[k] == i) / total[i]) for i in range(len(base))], len(laws) - len(base)


NEIGH = {q: neighbours(q) for q in ("line", "jump")}
R["neighbour_least"] = min(min(v[0]) for v in NEIGH.values())
print(f"{NEIGH['line'][1]} neighbours per reading (one constant changed by 10 %): lowest joint score over that of the stored constants")
for q, (v, _) in NEIGH.items():
    print(f"  {q}: " + ", ".join(f"{n} {x:.3f}" for n, x in zip(("printed form", *THREE.values()), v)))
lap("left-out run, gas lag, neighbours", _s)
say("**The run left out.** On the third run of Fig. 4, the large cylinder on a large crucible, the three laws score <<b2_three_min:.3f>> to <<b2_three_max:.3f>>, more than their "
    "joint scores on the fitted runs; the printed form gets at least <<b2_printed_min:.3fd>>. The measured weight lags behind the laws: every best shift is negative (<<lo:.2f>> to <<hi:.2f>> min), at the end of its window in <<edge:d>> of the six cases. "
    "With the shift of the same cylinder on the small crucible the scores are <<c:.3f>> to <<d:.3f>>. The authors note that the "
    "two crucibles gave nearly identical weight curves (p. 5220); the gas values of the figure are not. With the straight line the steeper diffusivity does best (<<s1:.3f>> against <<o1:.3f>> for the next law), with the jump it is a tie (<<s2:.3f>> and <<o2:.3f>>).",
    edge=EDGE, lo=-max(B2_SHIFT), hi=-min(B2_SHIFT), c=min(B2_AS_B1), d=max(B2_AS_B1),
    **{n + k: x for k, q in (("1", "line"), ("2", "jump")) for n, x in (("s", B2[q, "Z_m"][0]), ("o", min(B2[q, "k_p_n"][0], B2[q, "Z_k_p_n"][0])))})
say("**The gas at 0.35 atm.** With a time constant of the gas between 0.5 and 7 s the three laws stay at or below <<lag_score_max:.3fu>> on the run of Fig. S5.")
say("**The stored constants.** Recomputed joint scores agree with the stored ones within <<g:.1fu>> %. A change of one constant by 10 % raises the joint score by at least <<raise:.1fd>> % (each curve at its best shift). "
    "For both together $Z$ and $k_1$ can trade against each other: no result is stated on them.", g=100 * R["stored_gap"], **{"raise": 100 * (R["neighbour_least"] - 1)})

# %% [markdown]
# ### R3. What the paper computes, redrawn
#
# With the printed constants, and the change of the fitted $Z$ with the oxygen pressure.

# %%
_s = time.time()


def fig11_gap(z=M.z_arrhenius(T_FIT)):
    """Largest difference between Eq. 8 and the seven points read from Fig. 11 (particle and strut)."""
    gaps, gas = [], M.LaggedGas(STEP[0], STEP[1], 0.69e-3, STEP[2])
    for d, q in DATA["ackermann-2014-fig11"].groupby("d_cm"):
        piece = M.PARTICLE if d < 0.01 else M.STRUT
        end = q.t_s.max()
        t = M.time_steps(end, 1e-4 * end, 1.12, end / 80)
        y = M.mean_curves(piece, [M.Law(z)], STEP[0], gas, t, (6, 12))[:, 0]
        gaps.append(np.abs(CubicSpline(t, y)(q.t_s) - q.delta).max())
    return float(max(gaps))


R["d0_ratio"] = float(M.z_arrhenius(1823.0) / 0.01 / 4e-4)
R["fig11_gap"] = fig11_gap()
print("model points of the paper: rms difference over the swing (rms in delta)")
print(f"{'':<52}{'Fig. 7a':>18}{'Fig. S5':>20}")
for n, q in (("Eq. 12 as printed, 21 nodes, node mean", SQ12), ("Eq. 8, the same nodes and mean", SQ8_NODES),
             ("Eq. 12, 21 nodes, volume mean", SQ12_VOLUME), ("Eq. 12, 61 nodes, node mean", SQ_N[61]), ("Eq. 8, finite volumes", SQ8)):
    print(f"{n:<52}{q['7a']:>8.4f} ({q['7a_rms']:.1e}){q['s5']:>10.4f} ({q['s5_rms']:.1e})")


FIG8A = DATA["ackermann-2014-fig8a"]
LEFT_OUT = (FIG8A["T_K"] == 1673) & (FIG8A.p_high_atm == 0.68e-3)


def pressure_exponent(swap=False, q=FIG8A):
    """Exponent s in Z ~ p^s at fixed temperature (p: higher pressure of the step), its standard error and 95 % half width."""
    p = q.p_high_atm.to_numpy(float)
    if swap:
        p = np.where(p == p.max(), p.min(), np.where(p == p.min(), p.max(), p))
    temps = sorted(q["T_K"].unique())
    x = np.column_stack([(q["T_K"] == v).to_numpy(float) for v in temps] + [np.log(p)])
    b, *_ = np.linalg.lstsq(x, q.ln_Z.to_numpy(), rcond=None)
    rest, dof = q.ln_Z.to_numpy() - x @ b, len(q) - x.shape[1]
    se = float(np.sqrt(rest @ rest / dof * np.linalg.inv(x.T @ x)[-1, -1]))
    return float(b[-1]), se, float(student_t.ppf(0.975, dof) * se)


R["z_exponent"], R["z_exponent_se"], _half = pressure_exponent()
R["z_exponent_low95"], R["z_exponent_high95"] = R["z_exponent"] - _half, R["z_exponent"] + _half
if LEFT_OUT.sum() != 1:
    raise RuntimeError("one point of Fig. 8a is left out")


def less_study(swap=False):
    """The 95 % limits of the exponent without the point at 1673 K and 0.68e-3 atm."""
    s, _, half = pressure_exponent(swap, FIG8A[~LEFT_OUT])
    return {"z_exponent_less_low95": s - half, "z_exponent_less_high95": s + half}


R.update(less_study())
def leave_one_out(swap=False):
    """Limits of the exponent without each of the ten points, and how many removals bring 0 inside them."""
    rows = []
    for i in range(len(FIG8A)):
        s, _, half = pressure_exponent(swap, FIG8A.drop(FIG8A.index[i]))
        rows.append((i, s - half, s + half))
    return rows, sum(lo < 0.0 < hi for _, lo, hi in rows)


LOO, R["z_leave_out_count"] = leave_one_out()
_loo_text = ", ".join(f"{int(FIG8A.T_K.iloc[i])} K to {1e3 * FIG8A.p_high_atm.iloc[i]:.2f}·10⁻³ atm" for i, lo, hi in LOO if lo < 0.0 < hi)
print("limits of the exponent without one point (lower, upper):", "; ".join(f"{int(FIG8A.T_K.iloc[i])} K/{1e3 * FIG8A.p_high_atm.iloc[i]:.2f}: {lo:.2f}, {hi:.2f}" for i, lo, hi in LOO))
# the step from 0.69e-3 atm (to 1.31e-3) against the step from 1.00e-3 atm (to 1.91e-3), per temperature
_lo_step, _hi_step = FIG8A[FIG8A.p_low_atm == 0.69e-3].set_index("T_K").ln_Z, FIG8A[FIG8A.p_low_atm == 1.00e-3].set_index("T_K").ln_Z
_larger = [int(t) for t in _hi_step.index if _lo_step[t] > _hi_step[t]]
if sorted(_larger) != [1723, 1773]:
    raise RuntimeError("the text says that at 1773 and 1723 K the step from 0.69e-3 atm has the larger Z")
lap("the paper's results", _s)
say("**$D_0$.** With $10^4$ Eq. 7 gives $D$ = <<v:.1e>> cm²/s at $\\delta$ = 0.01 and 1823 K, <<d0_ratio:.3f>> times the printed 4·10⁻⁴. "
    "**Fig. 11.** Eq. 8 with the fitted $Z(T)$ passes the seven points read from the lines for the particle and the strut within <<fig11_gap:.1eu>> in $\\delta$; the step is 2.1·10⁻³.",
    v=M.z_arrhenius(1823.0) / 0.01)
say("**The plotted points of Fig. S5 follow Eq. 12 as printed; those of Fig. 7a do not tell the two forms apart.** Both forms are put on the same 21 nodes over the full length, as the mesh of Fig. 7b shows, with the node mean of p. 5219 and the printed $Z$ = 8.07·10⁻⁵ cm²/min. "
    "They miss the points of Fig. S5 (<<n5:d>> of them, from 1 to 10 min) by <<eq12_figs5:.4f>> (Eq. 12) and <<eq8_nodes_figs5:.3f>> (Eq. 8) of the change, and those of Fig. 7a by <<eq12_fig7a:.4f>> and <<eq8_nodes_fig7a:.4f>> (threshold for Eq. 12: 0.01). "
    "With a volume mean on the same nodes Eq. 12 misses Fig. 7a by <<eq12_volume_fig7a:.3f>>, as much as Eq. 8 by finite volumes (<<eq8_fig7a:.3f>>). "
    "For a constant diffusivity, with which the authors tested their scheme (p. 5219), the two forms are the same. R1 and R2 use Eq. 8.",
    n5=len(SQUARES_S5))
say("**Does $Z$ change with the pressure? Fig. 8a hints at it.** Its ten fitted values (DIGITISED) rise with the higher pressure of the step as "
    "$p^{<<z_exponent:.2f>>}$, standard error <<z_exponent_se:.2f>>, 95 % limits <<z_exponent_low95:.2f>> and <<z_exponent_high95:.2f>> (five constants). The hint is weak: leaving out one point brings 0 inside the limits for about half of "
    "the ten points, <<z_leave_out_count:.0f>> with the values as read (<<loo:s>>; without 1673 K to 0.68·10⁻³ atm they are <<z_exponent_less_low95:.2f>> and <<z_exponent_less_high95:.2f>>; the lowest lower limit of the other five is <<edge:.4f>>), "
    "and at <<larger:s>> K the step from 0.69·10⁻³ atm has a larger $Z$ than the step from 1.00·10⁻³ atm.",
    loo=_loo_text, edge=min(lo for _, lo, _ in LOO if lo > 0.0), larger=" and ".join(str(t) for t in sorted(_larger, reverse=True)))

# %% [markdown]
# ## Validation
#
# None of these checks compares with a measured weight curve. Most rows of the second calculation come from finite volumes too
# and guard the transcription; the independent routes are the series, the collocation and the limits below.

# %%
_s = time.time()


def series_study(axial_factor=1.0):
    """Largest relative gap between pymrm and the eigenfunction series, constant diffusivity, rest of the change."""
    gaps = []
    for piece, end, k in ((M.LARGE, 600.0, np.inf), (M.SMALL, 120.0, np.inf), (M.LARGE, 600.0, 1.2e-3)):
        t = M.time_steps(end, 0.05, 1.1, end / 100)
        law = M.Law(D_CONST * M.C_REF, 0.0, k)
        y = M.mean_curves(piece, [law], 0.015, M.LaggedGas(0.015, 0.0075, 1e-9, M.P_REF), t, (8, 16), axial_factor=axial_factor)[-1, 0]
        gaps.append(abs((y - 0.0075) / 0.0075 / M.series_mean(piece, D_CONST, end, k) - 1))
    return {"series_gap": max(gaps)}


@lru_cache(maxsize=None)
def collocation_change(name, law_name):
    """Change of the mean delta by the collocation at the two times of ``AT`` (kept for the break table)."""
    run = RUNS["line"][name]
    return M.Collocation(run.piece, law_of(stored(law_name))).curve(run.delta0, run.gas, [60 * v for v in AT[name]]) - run.delta0


@lru_cache(maxsize=None)
def printed_nodes(n):
    """Eq. 12 as printed on ``n`` nodes after 1 and 5 min of the gas of Fig. S5."""
    gas = M.LaggedGas(D_START_S, D_END_S, P_START_S, P_END_S)
    return M.PrintedScheme(M.LARGE, M.Z_PRINTED, n).curve(D_START_S, gas, [60.0, 300.0])


def collocation_study(axial_factor=1.0):
    """Largest relative gap of the change between pymrm and the collocation, two laws, two runs, two times each."""
    gaps = []
    for q in ("A", "S"):
        run = RUNS["line"][q]
        at = [60 * v for v in AT[q]]
        for v, tag in (("Z_m", "dlaw"), ("Z_k_p_n", "both")):
            law = law_of(stored(v))
            ref = collocation_change(q, v)
            if axial_factor == 1.0:
                y = [CHANGE[tag, q, w] for w in AT[q]]
            else:
                t = M.time_steps(max(at), 0.05, 1.1, 8.0, sorted(set(run.gas.knots) | set(at)))
                y = M.mean_curves(run.piece, [law], run.delta0, run.gas, t, (8, 16), axial_factor=axial_factor)[:, 0] - run.delta0
                y = [y[np.abs(t - w).argmin()] for w in at]
            gaps.append(np.abs(np.array(y) / ref - 1).max())
    return {"collocation_gap": float(max(gaps))}


def printed_study(axial_factor=1.0):
    """Eq. 12 as printed: finite volumes against the node scheme extrapolated from 41 and 81 nodes, at 1 and 5 min."""
    gas = M.LaggedGas(D_START_S, D_END_S, P_START_S, P_END_S)
    t = M.time_steps(300.0, 0.1, 1.12, 5.0, (60.0,))
    y = M.mean_curves(M.LARGE, [M.Law()], D_START_S, gas, t, axial_factor=axial_factor, form=M.PrintedForm)[:, 0]
    a, b = printed_nodes(41), printed_nodes(81)
    ours = np.array([y[np.abs(t - 60.0).argmin()], y[-1]]) - D_START_S
    return {"printed_form_gap": float(np.abs(ours / (2 * b - a - D_START_S) - 1).max())}


def limit_study(k=1e3, z=1e-2):
    """The law with both steps against its two limits: surface at equilibrium, and no resistance in the solid."""
    run = RUNS["line"]["S"]
    t = M.time_steps(30.0, 0.05, 1.12, 1.0)
    args = (run.delta0, run.gas, t, (6, 12))
    y = M.mean_curves(run.piece, [M.Law(), M.Law(k1=k)], *args)
    w = M.mean_curves(run.piece, [replace(BASE[1], z=z), BASE[1]], *args)
    change = lambda q: q[1:] - run.delta0   # noqa: E731
    return {"limit_k_gap": float(np.abs(change(y[:, 1]) - change(y[:, 0])).max() / run.swing),
            "limit_z_gap": float(np.abs(change(w[:, 0]) - change(w[:, 1])).max() / run.swing)}


def order_study(name="A", at=600.0, stretches=(2.0, 2.0, 2.0), parts=(1, 2, 4), ladders=("cells", "euler", "extrapolated")):
    """Observed orders of the change on run ``name`` after ``at`` s, three laws: in cells and in time steps."""
    run, laws = RUNS["line"][name], [M.Law(), BASE[0], BASE[2]]
    ns = (6, 12, 24)
    base = M.time_steps(at, at / 1200, 1.15, at / 30, run.gas.knots)

    def made(y):
        return (run.delta0 - y[-1]) / run.swing

    def split(m):
        return np.unique(np.concatenate([base[:-1] + q / m * np.diff(base) for q in range(m)] + [base[-1:]]))
    levels = {}
    if "cells" in ladders:
        levels["cells"] = [made(M.CylinderModel(run.piece, laws, (n, n), s).curve(run.delta0, run.gas, base)) for n, s in zip(ns, stretches)]
    if "euler" in ladders:
        small = M.CylinderModel(run.piece, laws, (8, 8), 2.0)
        euler = [made(small.march(run.delta0, run.gas, split(m))) for m in (*parts, 2 * parts[-1])]
        levels["euler"], levels["extrapolated"] = euler[:3], [2 * b - a for a, b in zip(euler[:3], euler[1:])]
    out, ladder = {}, {}
    for key, q in levels.items():
        # observed_orders is told that the ladder halves; a defect in ``parts`` breaks that promise
        level = dict(zip((1, 2, 4), q))
        orders = [float(observed_orders(lambda n, i=i: float(level[n][i]), (1, 2, 4))["orders"][-1]) for i in range(3)]
        out[f"order_{key}_min"], out[f"order_{key}_max"] = min(orders), max(orders)
        ladder[key] = np.array(q).T
    out["order_finest_difference"] = float(min(np.abs(np.diff(v, axis=1)[:, -1]).min() for v in ladder.values()))
    return out, ladder


def exact_order_study(stretches=(2.0, 2.0, 2.0)):
    """Order in cells against the exact series (constant diffusivity, large cylinder, 10 min)."""
    t = M.time_steps(600.0, 0.05, 1.1, 5.0)
    exact = M.series_mean(M.LARGE, D_CONST, 600.0)
    gas = M.LaggedGas(0.015, 0.0075, 1e-9, M.P_REF)
    err = [abs((M.CylinderModel(M.LARGE, [M.Law(D_CONST * M.C_REF, 0.0)], (n, n), s).curve(0.015, gas, t)[-1, 0] - 0.0075) / 0.0075 - exact)
           for n, s in zip((6, 12, 24), stretches)]
    orders = np.log2(np.array(err[:-1]) / err[1:])
    return {"order_exact_min": float(orders.min()), "order_exact_max": float(orders.max())}, err


R.update(series_study())
R.update(collocation_study())
R.update(printed_study())
R.update(limit_study())
_o, LADDER = order_study()
R.update(_o)
_e, ERR = exact_order_study()
R.update(_e)
lap("validation", _s)
print("part of the change made after 10 min on run A: printed law, steeper diffusivity, both (one line per law)")
for name, grid in (("cells", "6, 12, 24 cells"), ("euler", "implicit Euler, steps 1, 1/2, 1/4"), ("extrapolated", "extrapolated in time, steps 1, 1/2, 1/4")):
    print(f"  {grid}: self-convergence orders {R[f'order_{name}_min']:.3f} to {R[f'order_{name}_max']:.3f}")
    for row in LADDER[name]:
        print("     " + "  ".join(f"{v:.7f}" for v in row))
print(f"  constant diffusivity against the exact series, 6, 12, 24 cells: errors {', '.join(f'{v:.1e}' for v in ERR)}; orders {R['order_exact_min']:.3f} to {R['order_exact_max']:.3f}")
say("**Series.** With a constant diffusivity the rest of the change agrees with the Bessel and cosine series within <<series_gap:.1eu>> relative, with and without a surface rate. "
    "**Collocation.** For the steeper diffusivity and for both steps, polynomial collocation marched by another integrator agrees within <<collocation_gap:.1eu>> on the change (Figs. 7a and S5, two times each). It shares the "
    "equations and the gas with the pymrm route, not the discretisation. **Eq. 12 as printed** by finite volumes agrees with its node scheme, extrapolated from 41 and 81 nodes, within <<printed_form_gap:.1eu>>.")
say("**Limits.** With $k$ = 1000 cm/s the law with both steps meets the surface at equilibrium within <<limit_k_gap:.1eu>> of the swing; with $Z$ = 0.01 cm²/s it meets the exact solution without resistance in the solid within <<limit_z_gap:.1eu>>.")
say("**Orders** (Fig. 7a at 10 min). From three grids alone (self-convergence) the order in cells is <<order_cells_min:.3f>> to <<order_cells_max:.3f>> for the three laws; against the exact series, for constant diffusivity, it is "
    "<<order_exact_min:.3f>> to <<order_exact_max:.3f>>. In time, implicit Euler has <<order_euler_min:.3f>> to <<order_euler_max:.3f>> and the extrapolated result <<order_extrapolated_min:.3f>> to <<order_extrapolated_max:.3f>>.")

# %% [markdown]
# ### Claims and break table
#
# The break table injects one defect or one competing reading at a time and shows which claims fail.

# %%
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("eq12_fig7a", "bound", dict(max=0.01, basis=CH, note="Eq. 12 as printed on the DIGITISED model points of Fig. 7a, over the swing; set with the value known")),
    ("eq12_figs5", "bound", dict(max=0.01, basis=CH, note="the same on Fig. S5 up to 10 min")),
    ("eq8_nodes_fig7a", "value", dict(rtol=0.01)), ("eq8_nodes_figs5", "value", dict(rtol=0.01)),
    ("eq12_volume_fig7a", "value", dict(rtol=0.01)), ("eq8_fig7a", "value", dict(rtol=0.01)),
    ("d0_ratio", "bound", dict(min=0.9, max=1.1, basis=CH, note="Eq. 7 over the printed 4e-4 cm2/s at 0.01 and 1823 K")),
    ("fig11_gap", "bound", dict(max=2e-4, basis=CH, note="7 points read from Fig. 11, in delta")),
    ("z_exponent", "value", dict(rtol=0.01)), ("z_exponent_se", "value", dict(rtol=0.01)),
    ("z_exponent_low95", "bound", dict(min=0.0, basis="theory", note="Z of one temperature would not depend on the pressure; ten DIGITISED points, five constants")),
    ("z_exponent_high95", "value", dict(rtol=0.01)),
    ("z_exponent_less_low95", "value", dict(rtol=0.01)), ("z_exponent_less_high95", "value", dict(rtol=0.01)),
    ("joint_steep_max", "bound", dict(max=0.045, basis=CH, note="two readings of the gas, two shift rules; set with the value known")),
    ("joint_surface_max", "bound", dict(max=0.045, basis=CH, note="the same")),
    ("joint_both_max", "bound", dict(max=0.045, basis=CH, note="the same")),
    ("joint_least", "value", dict(rtol=0.01)),
    ("joint_printed_min", "bound", dict(min=0.06, basis=CH, note="printed form with a new Z, four runs; set with the value known")),
    ("joint_printed_max", "value", dict(rtol=0.01)),
    ("joint_constant_rate_min", "value", dict(rtol=0.01)),
    ("joint3_printed_max", "value", dict(rtol=0.01)), ("joint3_surface_max", "value", dict(rtol=0.01)),
    ("noshift_b3_steep", "value", dict(rtol=0.01)), ("noshift_b3_surface", "value", dict(rtol=0.01)), ("noshift_b3_both", "value", dict(rtol=0.01)),
    ("noshift_jump_b3_steep", "value", dict(rtol=0.01)), ("noshift_jump_b3_surface", "value", dict(rtol=0.01)), ("noshift_jump_b3_both", "value", dict(rtol=0.01)),
    ("stored_gap", "bound", dict(max=0.02, basis=CH, note="recomputed joint scores against the stored ones, 30 fits")),
    ("neighbour_least", "bound", dict(min=1.0, basis="theory", note="lowest joint score of the 10 % neighbours over that of the stored constants; a minimum has no lower neighbour")),
    ("b2_three_min", "value", dict(rtol=0.01)), ("b2_three_max", "value", dict(rtol=0.01)), ("b2_printed_min", "value", dict(rtol=0.01)),
    ("lag_score_max", "bound", dict(max=0.05, basis=CH, note="run S, time constant of the gas 0.5 to 7 s; set after the first run")),
    ("pellet_measured_min", "value", dict(rtol=1e-6)), ("pellet_curve_min", "value", dict(rtol=0.01)),
    ("pellet_printed_min", "value", dict(rtol=1e-3)), ("pellet_steep_min", "value", dict(rtol=1e-3)),
    ("pellet_surface_min", "value", dict(rtol=1e-3)), ("pellet_both_min", "value", dict(rtol=1e-3)),
    ("pellet_ratio", "bound", dict(min=8.0, basis=CH, note="measured over printed law; set with the value known")),
    ("pellet_ratio_value", "value", dict(rtol=1e-3)),
    ("pellet_ratio_least", "bound", dict(min=8.0, basis=CH, note="the same over +-25 K, two starts and the other Z, both faces open")),
    ("pellet_closed_min", "value", dict(rtol=1e-3)), ("pellet_closed_ratio", "value", dict(rtol=1e-3)), ("pellet_closed_laws_max_min", "value", dict(rtol=1e-3)),
    ("pellet_ji_min", "value", dict(rtol=1e-6)), ("pellet_ji_both_min", "value", dict(rtol=1e-3)), ("pellet_ji_closed_min", "value", dict(rtol=1e-6)),
    ("pellet_laws_max_min", "value", dict(rtol=1e-3)),
    ("pellet_ratio_1355", "value", dict(rtol=0.01)), ("pellet_ratio_1300", "value", dict(rtol=0.01)),
    ("flow_per_gram", "value", dict(rtol=1e-6)),
    ("ji_sample_measured_s", "value", dict(rtol=1e-6)), ("ji_sample_printed_s", "value", dict(rtol=1e-3)),
    ("ji_sample_ratio", "bound", dict(min=10.0, basis=CH, note="reading of Fig. 4 over the printed diffusivity; set with the value known")),
    ("z_leave_out_count", "value", dict(rtol=1e-6)),
    ("gas_linear_min", "value", dict(rtol=1e-6)), ("gas_eq15_min", "value", dict(rtol=1e-6)),
    ("gas_low_min", "value", dict(rtol=1e-6)), ("gas_high_min", "value", dict(rtol=1e-6)),
    ("cylinder_curve_min", "value", dict(rtol=0.01)),
    ("particle_printed_ms", "value", dict(rtol=1e-3)), ("particle_steep_ms", "value", dict(rtol=1e-3)),
    ("particle_surface_s", "value", dict(rtol=1e-3)), ("particle_both_s", "value", dict(rtol=1e-3)),
    ("particle_ji_s", "value", dict(rtol=1e-6)),
    ("strut_printed_s", "value", dict(rtol=1e-3)), ("strut_steep_s", "value", dict(rtol=1e-3)),
    ("strut_surface_s", "value", dict(rtol=1e-3)), ("strut_both_s", "value", dict(rtol=1e-3)),
    ("particle_ratio", "bound", dict(min=300.0, basis=CH, note="laws with a surface rate over the steeper diffusivity; set with the value known")),
    ("strut_ratio", "bound", dict(min=10.0, basis=CH, note="the same for the strut")),
    ("jacobian_gap", "bound", dict(max=1e-6, basis="tolerance", note="exact Jacobian against central differences")),
    ("series_gap", "bound", dict(max=1e-3, basis=CH, note="pymrm against the series, constant diffusivity")),
    ("collocation_gap", "bound", dict(max=2e-3, basis=CH, note="pymrm against collocation, two laws, runs A and S")),
    ("printed_form_gap", "bound", dict(max=2e-3, basis=CH, note="Eq. 12 as printed, finite volumes against nodes")),
    ("limit_k_gap", "bound", dict(max=2e-3, basis=CH, note="k = 1000 cm/s against the surface at equilibrium")),
    ("limit_z_gap", "bound", dict(max=2e-3, basis=CH, note="Z = 0.01 cm2/s against the solution without resistance in the solid")),
    ("order_cells_min", "bound", dict(min=1.7, max=2.3, basis="theory", note="self-convergence, 6, 12, 24 cells; window set after one run")),
    ("order_cells_max", "bound", dict(min=1.7, max=2.3, basis="theory", note="the same, largest")),
    ("order_exact_min", "bound", dict(min=1.7, max=2.3, basis="theory", note="against the series, constant diffusivity; window set after one run")),
    ("order_exact_max", "bound", dict(min=1.7, max=2.3, basis="theory", note="the same, largest")),
    ("order_euler_min", "bound", dict(min=0.9, max=1.1, basis="theory", note="implicit Euler in time; window set after one run")),
    ("order_euler_max", "bound", dict(min=0.9, max=1.1, basis="theory", note="the same, largest")),
    ("order_extrapolated_min", "bound", dict(min=1.7, max=2.3, basis="theory", note="extrapolated in time; window set after one run")),
    ("order_extrapolated_max", "bound", dict(min=1.7, max=2.3, basis="theory", note="the same, largest")),
    ("order_finest_difference", "bound", dict(min=1e-6, basis="tolerance", note="smallest difference of a ladder over the swing; the Newton step tolerance is 1e-9")),
    ("reuse_gas_min", "value", dict(rtol=1e-6)), ("reuse_piece_s", "value", dict(rtol=1e-3)),
]


def reuse_study(flow=500.0, k=4e-4):
    """The two examples of the Reuse section."""
    d1 = float(M.delta_eq(1e-4))
    return {"reuse_gas_min": M.gas_time(2.0, flow, 1e-4, 0.010, d1, 0.2168) / 60,
            "reuse_piece_s": M.time_for_change(0.005, 0.001, M.Z_PRINTED, k, 0.020, 0.015)}


R.update(reuse_study())
R["pellet_ratio_value"] = R["pellet_ratio"]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(R[name]), **opt)


# %%
def broken_scores(change, names):
    """Joint scores (reading 'line', one shift per run) of the stored fits ``names`` after ``change`` of the law."""
    rows = [stored(v) for v in names]
    laws, sums = [change(law_of(r)) for r in rows], np.zeros(len(rows))
    for q in ("A", "B1", "B3", "S"):
        run = RUNS["line"][q]
        t, y = curves(laws, run, (8,))
        sums += [run.score(t, col, r[f"shift_{q}_min"])[0] ** 2 for col, r in zip(y.T, rows)]
    return np.sqrt(sums / 4)


def row_eq8():
    v = squares_study(form="Eq. 8")
    return {"eq12_fig7a": v["7a"], "eq12_figs5": v["s5"]}


def row_mean():
    a, b = squares_study(weights="volume"), squares_study(form="Eq. 8", weights="volume")
    return {"eq12_fig7a": a["7a"], "eq12_figs5": a["s5"], "eq8_nodes_fig7a": b["7a"], "eq8_nodes_figs5": b["s5"]}


def row_length():
    a, b = squares_study(2.0), squares_study(2.0, "Eq. 8")
    return {"eq12_fig7a": a["7a"], "eq12_figs5": a["s5"], "eq8_nodes_fig7a": b["7a"], "eq8_nodes_figs5": b["s5"],
            "eq12_volume_fig7a": squares_study(2.0, weights="volume")["7a"], "eq8_fig7a": squares_study(2.0, nodes=None)["7a"]}


def row_flat():
    v = broken_scores(lambda q: replace(q, m=1.0), ("Z_m",))[0]
    return {"joint_steep_max": v}


def row_no_pressure():
    v = broken_scores(lambda q: replace(q, n=0.0), ("k_p_n", "Z_k_p_n"))
    return {"joint_surface_max": v[0], "joint_both_max": v[1], "joint_least": min(v)}


def row_without_s():
    a, b = verdict(("Z_only",), "A+B1+B3"), verdict(("k_const",), "A+B1+B3")
    return {"joint_printed_min": min(a.values()), "joint_printed_max": max(a.values()), "joint_constant_rate_min": min(b.values())}


def row_with_s():
    return {"joint3_printed_max": R["joint_printed_max"], "joint3_surface_max": max(VK.values())}


def row_small_is_large():
    out = {}
    for q, tag in (("line", "noshift_b3"), ("jump", "noshift_jump_b3")):
        run = replace(RUNS[q]["B3"], piece=M.LARGE)
        t, y = curves([stored(v, q) for v in THREE], run, (6, 12))
        out.update({f"{tag}_{n}": run.score(t, col, 0.0)[0] for n, col in zip(("steep", "surface", "both"), y.T)})
    return out


def row_b2_gas():
    run = replace(RUNS["line"]["B2"], gas=RUNS["line"]["B1"].gas)
    t, y = curves([stored(v) for v in ("Z_only", *THREE)], run, (6, 12))
    s = [min(run.score(t, col, h)[0] for h in np.arange(-24, 25) * 0.05) for col in y.T]
    return {"b2_printed_min": s[0], "b2_three_min": min(s[1:]), "b2_three_max": max(s[1:])}


def row_constants():
    return {"neighbour_least": min(neighbours("line", factor=1.3, names=("k_p_n",))[0])}


def row_other_reading():
    rows = [r for r in ROWS["line"] if len(r.fit_runs) > 8 and r.shift_rule == "per run"]
    return {"stored_gap": max(abs(stored(r.law, "jump").joint_score / r.joint_score - 1) for r in rows)}


def row_lag():
    return {"lag_score_max": max(lag_study((60.0,))[60.0])}


def row_thick():
    p = pellet_study(BASE, thickness_factor=10.0, **COARSE)
    out = dict(zip(("pellet_printed_min", "pellet_steep_min", "pellet_surface_min", "pellet_both_min"), p))
    ratio = R["pellet_measured_min"] / p[0]
    piece = replace(M.PELLET, length=10 * M.PELLET.length)
    for T_C, tau, _ in OTHER:
        _, a, b = isothermal(T_C)
        out[f"pellet_ratio_{T_C}"] = tau / (M.time_for_fraction(piece, [M.Law(M.z_arrhenius(T_C + 273.15))], a, b, P_PELLET, **COARSE)[0] / 60)
    return {**out, **closed_study(10.0), "pellet_ratio": ratio, "pellet_ratio_value": ratio, "pellet_laws_max_min": max(p[1:]),
            "pellet_ratio_least": ratio * R["pellet_printed_min"] / R["pellet_printed_max_min"]}


def row_other_run():
    end = isothermal(1300)[0]
    q = FIG8[(FIG8.T_C == 1300) & (FIG8.t_min <= 11)]
    return {"pellet_measured_min": float(np.log(10) * KN.tau_min[1300]),
            "pellet_curve_min": crossing(q.t_min.to_numpy(), q.mass_change_mg.to_numpy(), 0.9 * end)}


def row_flow():
    return {**gas_study(flow=10 * FLOW_PELLET), "flow_per_gram": 10 * FLOW_PELLET / MASS_PELLET}


def row_fast_surface():
    t = times_study(BASE, k_override=1.0, pieces=("particle", "strut"), **COARSE)
    p, s = t["particle"], t["strut"]
    return {"particle_surface_s": p[1], "particle_both_s": p[2], "strut_surface_s": s[1], "strut_both_s": s[2],
            "particle_ratio": min(p[1:]) / p[0], "strut_ratio": min(s[1:]) / s[0]}


def row_minutes():
    t = {q: M.time_for_fraction(PIECES[q], [M.Law(60 * M.Z_PRINTED), replace(BASE[0], z=60 * BASE[0].z)], *STEP, **COARSE) for q in ("particle", "strut")}
    return {"fig11_gap": fig11_gap(60 * M.z_arrhenius(T_FIT)), 
            "particle_printed_ms": 1e3 * t["particle"][0], "particle_steep_ms": 1e3 * t["particle"][1],
            "strut_printed_s": t["strut"][0], "strut_steep_s": t["strut"][1]}


def row_swap():
    s, se, half = pressure_exponent(swap=True)
    return {"z_exponent": s, "z_exponent_se": se, "z_exponent_low95": s - half, "z_exponent_high95": s + half, **less_study(swap=True),
            "z_leave_out_count": leave_one_out(swap=True)[1]}


def row_jacobian():
    ks = np.array([law.rate(1e-3) for law in _model.laws])

    def wrong(u):
        return _model.residual(u, 0.9 * _w.ravel(), 5.0, 0.3, ks)[0], _model.residual(u, 0.9 * _w.ravel(), 5.5, 0.3, ks)[1]
    return {"jacobian_gap": check_jacobian(wrong, np.log(_w))["max_rel_error"]}


def row_axial():
    return {**series_study(2.0), **collocation_study(2.0), **printed_study(2.0)}


def row_stretch():
    s = (3.0, 2.0, 1.0)
    a = order_study(stretches=s, ladders=("cells",))[0]
    return {**{n: a[n] for n in ("order_cells_min", "order_cells_max")}, **exact_order_study(s)[0]}


def row_steps():
    a = order_study(parts=(1, 3, 4), ladders=("euler",))[0]
    return {n: a[n] for n in a if "euler" in n or "extrapolated" in n}


def row_late():
    return {"order_finest_difference": order_study("S", 1800.0, ladders=("euler",))[0]["order_finest_difference"]}


BREAKS = [
    ("Eq. 8 in place of Eq. 12, same nodes and mean", row_eq8),
    ("volume mean in place of the node mean", row_mean),
    ("cylinder 1.44 cm long (L read as the half length)", row_length),
    ("D0 with the 10^-4 of Table 2", lambda: {"d0_ratio": float(M.z_arrhenius(1823.0, d0=3.0888e-4) / 0.01 / 4e-4)}),
    ("Z in cm2/min used as cm2/s", row_minutes),
    ("Fig. 8a: pressures of the highest and lowest step exchanged", row_swap),
    ("steeper diffusivity with m = 1, same Z", row_flat),
    ("surface rate without its pressure exponent", row_no_pressure),
    ("run at 0.35 atm left out", row_without_s),
    ("run at 0.35 atm added to the three-run fits", row_with_s),
    ("small cylinder given the size of the large one", row_small_is_large),
    ("run B2 computed with the gas of run B1", row_b2_gas),
    ("stored constant of the surface rate 30 % too high", row_constants),
    ("stored scores of the other gas reading", row_other_reading),
    ("gas at 0.35 atm with a time constant of 60 s", row_lag),
    ("pellet 1.05 cm thick instead of 1.05 mm", row_thick),
    ("pellet run at 1300 C in place of 1410 C", row_other_run),
    ("gas flow ten times larger", row_flow),
    ("80 % instead of 90 % of the measured change of the cylinder", lambda: {"cylinder_curve_min": crossing(_a[:, 0], _a[:, 1], STEP[0] + 0.8 * (STEP[1] - STEP[0]))}),
    ("sample of Ji et al. 10 times as thick (5.6 mm)", lambda: ji_sample(10 * JI_SAMPLE["thickness_mm"])),
    ("time constant of Ji et al. read at 92 cm3/min per gram", lambda: ji_sample(rate=JI_FIG4[0])),
    ("surface rate of 1 cm/s", row_fast_surface),
    ("rate of Ji et al. taken at 1e-2 atm", lambda: {"particle_ji_s": float(np.log(10) * _vp / M.k_ji(1e-2)), **ji_study(1e-2)}),
    ("Jacobian of another time step", row_jacobian),
    ("axial operator doubled in the pymrm route only", row_axial),
    ("limits taken with k = 0.01 cm/s and Z = 1e-5 cm2/s", lambda: limit_study(k=1e-2, z=1e-5)),
    ("another stretching on every grid of the ladder", row_stretch),
    ("steps divided by 1, 3, 4 instead of 1, 2, 4", row_steps),
    ("ladder read after 30 min, when the change is over", row_late),
    ("reuse examples with twice the flow and twice the rate", lambda: reuse_study(1000.0, 8e-4)),
]
claims.define_rows([n for n, _ in BREAKS])
_s = time.time()
CAUGHT = []
for row, study in BREAKS:
    for name, v in study().items():
        if name in claims.metrics:
            CAUGHT.append((row, name, float(v), claims.breaks(row, name, float(v))))
lap("break table", _s)
print(f"{'injected defect or competing reading':<62}{'failed':>7}  examples (claim: value with the defect)")
for row, _ in BREAKS:
    hit = [(n, v) for r, n, v, c in CAUGHT if r == row and c]
    print(f"{row:<62}{len(hit):>7}  " + "; ".join(f"{n}: {v:.3g}" for n, v in hit[:3]))
_done = {n for _, n, _, c in CAUGHT if c}
print(f"\n{len(BREAKS)} rows; {len(_done)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(sorted(set(claims.metrics) - _done)) or 'none'}")

# %%
# the numbers typed in the opening
for literal, name in (("0.7", "pellet_printed_min"), ("2.5", "pellet_closed_min"), ("11.6", "pellet_measured_min")):
    claims.says(literal, name)
print("run time by part (here " + ", ".join(f"{k} {v:.0f} s" for k, v in TIMES.items()) + f"; {time.time() - T_START:.0f} s in all)")

# %% [markdown]
# **What the page does not claim.** That the surface controls the exchange of oxygen; that the diffusivity is wrong in its own
# range, that the $1/\delta$ law is refuted, or that the authors erred; what the true diffusivity is; that the rate of Ji et al.
# holds at 1450 °C or for large steps; anything about steam or CO₂ as the oxidant, or about heat transfer. This page uses
# only the three papers and the Supporting Information of Ackermann et al.; others may have compared these data before.

# %% [markdown]
# ## What pymrm adds
#
# SciPy alone could do this, and two of the page's routes do. pymrm supplies the operators for the cylinder, assembled once for
# the nonlinear problem, `newton` with the exact Jacobian, and the checks `check_jacobian`, `observed_orders` and `find_roots`.
#
# Added to the papers: one score for three laws on four weight curves, the time that the printed
# $Z/\delta$ gives for the pellet of Knoblauch et al., and the comparison of Eq. 12 as printed with Eq. 8. Not new: the test by raising the gas flow (Ji et al., p. 21556); that diffusion is too
# fast to hold up this pellet (Knoblauch et al., Table 2 and p. 5857, with a range of diffusivities estimated from Fig. 1b of
# Ackermann et al.), that surface effects begin to dominate in small pieces (both papers), a surface rate that rises with the oxygen pressure (Ji et al.), and
# the oxygen balance of the gas (Ji et al.).

# %% [markdown]
# ## Reuse
#
# **1. Before you read a measured time as a rate, compute the shortest time that your gas needs and the time for diffusion.**
# `gas_time(mass_g, flow_sccm, p_in, delta0, delta1, exponent)` integrates the oxygen balance of R1;
# `exponent` is $a$ of Eq. 15, `eq15_constants(T)[0]` with T in K, and `delta1` must be the equilibrium value with the entering gas, `delta_eq(p_in, T)`,
# which the function cannot check. If the measured time is close to that time, the experiment says little about the solid. A
# time much longer than both does not rule out the gas: contact can be far poorer than this balance assumes. Ji et al. needed
# 418 cm³/min per gram where the balance asks for about 95 (Fig. 7a, p. 21560) for their sample, 0.56 mm thick; a thinner piece needs more flow per gram (Eq. 10, p. 21556), and so does a gas with less oxygen (Fig. 7a). Only a time that no longer
# changes when you raise the flow says something about the solid or its surface. A curve that is a good exponential does not show surface control either (Ji et al., p. 21556).
#
# **2. A cylinder or disc with diffusion and a surface rate.** `time_for_change(diameter_m, length_m, z, k, delta0, delta1, m,
# T)` gives the time in seconds for 90 % of a change after a jump of the gas. `m` is the exponent of the table of laws above (1 for the printed form), not a length. Sizes are in m, `z` in cm²/s and `k` in
# cm/s: the 8.07·10⁻⁵ cm²/min of the table above is 1.345·10⁻⁶ cm²/s. Take both for your temperature: `z_arrhenius(T)` gives the printed factor. Of wrong units the function notices only
# a size over 0.1 m; a 0.4 mm piece entered as 0.04 is taken as 4 cm. `T` only triggers the range warning; it does not change `z` or `k`. Use `np.inf` for a step without
# resistance. When laws that fit your curve give different times for your size, measure that size.

# %%
assert f"{M.Z_PRINTED:.3e}" == "1.345e-06"   # the cm2/s of the table and of the text above
_d1 = float(M.delta_eq(1e-4))
say("**Example 1.** 2 g of ceria at 1450 °C, reduced from $\\delta$ = 0.010 to <<d:.4f>> in 500 cm³/min (0 °C, 1 atm) of gas with 10⁻⁴ atm of oxygen: 90 % of the change takes at least <<reuse_gas_min:.0fd>> min.", d=_d1)
_three = [M.time_for_change(0.005, 0.001, z, k, 0.020, 0.015) for z, k in ((M.Z_PRINTED, np.inf), (np.inf, 4e-4))]
say("**Example 2.** A disc 5 mm wide and 1 mm thick, $\\delta$ from 0.020 to 0.015 at 1450 °C: <<a:.0f>> s with the printed diffusivity alone, <<b:.0f>> s with a surface rate of 4·10⁻⁴ cm/s alone, and <<reuse_piece_s:.0f>> s with both.", a=_three[0], b=_three[1])
for bad in (lambda: M.gas_time(2.0, -1.0, 1e-4, 0.01, _d1, 0.2168), lambda: M.time_for_change(5.0, 1.0, M.Z_PRINTED, 4e-4, 0.02, 0.015)):
    try:
        bad()
    except ValueError as err:
        print("refused:", err)

# %% [markdown]
# `time_for_change` warns outside 1400 to 1550 °C, the range that Ackermann et al. covered; the
# three laws of this page were fitted at 1450 °C alone. Knoblauch et al. report that their surface rate falls with
# temperature (Table 2, p. 5855).
#
# **Related pages.** `J7.1` has the equilibrium of ceria only. `H1.2` asks the same question for hydrogen in palladium.
# `B3.1` and `B3.10` have a front between two solids moving inwards.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

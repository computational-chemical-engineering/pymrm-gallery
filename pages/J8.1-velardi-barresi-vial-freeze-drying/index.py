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
# title: "Velardi and Barresi (2008): vial freeze-drying, and the heat that an effective shelf coefficient leaves out"
# description: "The glass wall of a vial shielded from radiation shortens primary drying by about 16 % in the model of Velardi and Barresi. Their coefficient for a model without a wall, computed from the temperature drop over the ice, leaves out the heat that rises in the glass: on this page drying then takes 7 to 9 % longer than in the wall model, while the two curves in Fig. 7 of the paper end together. The coefficient of the total heat gives the time within 1 %."
# categories: [sec:J, struct:S12, struct:S4, struct:S7, tier:T1, data:tier2]
# date: 2026-12-24
# ---
#
# # Velardi and Barresi (2008): vial freeze-drying, and the heat that an effective shelf coefficient leaves out
#
# **Catalog ID:** `J8.1` · **Structures:** `S12`, `S4`, `S7` · **Tier:** T1
#
# **In freeze-drying, the glass wall of a vial takes heat from the shelf too, through its bottom rim: Velardi and Barresi
# (2008) compute that this shortens primary drying by 16.2 % for a vial shielded from radiation, and the page's model gives
# nearly the same cut. A model without a wall therefore needs a larger shelf coefficient, one that counts all the heat. The
# paper's 20.25 W/m²/K, computed from the temperature drop over the ice, leaves out the 12 % that rises in the glass: with
# the same inputs in both models, drying on this page takes 7 to 9 % longer than with the wall, while the two curves in the
# paper's Fig. 7 end together, which different inputs in the paper's two runs could explain. The coefficient of all the heat,
# 22.8 W/m²/K, gives the time within 1 %. A weight-loss test gives nearly that coefficient: divide the heat of sublimation
# of the lost mass by the inner cross-section of the vial and by the time integral of the shelf temperature minus the
# product temperature at the bottom (the paper's Eqs. 52 and 53).**
#
# Two things in the paper are not reproduced with its printed inputs. The drying times of Table 3 come out 5 to 12 % shorter.
# And in the paper's Fig. 7, which the authors call "fairly good" (p. 19), the front temperature of the model with 20.25 lies
# within about 0.2 K of the detailed model and the curves end together at about 9.2 h (read by eye), where this page finds
# about 1 K and 7 to 9 % more time. One possible reading explains both: the detailed runs, and model II, which follows them in
# Fig. 8, had other inputs than model I.
# With a shelf at 264.9 K instead of the printed 268.15 K and 12.5 Pa of water vapour, both fitted to case 1, the wall model
# gives case 2 as printed (9.3 h, maximum front temperature within 0.1 K of the printed 243.66 K), and model I with 20.25 and
# the printed shelf temperature ends at 9.3 h too. A larger heat of sublimation in the wall model does nearly the same. So does
# a smaller shelf coefficient, but Fig. 7 draws the printed 17.68 for the detailed run. With the fitted shelf temperature or
# heat of sublimation in both models, drying with 20.25 still takes 7.5 to 8.7 % longer than with the wall. The paper does not
# say that its inputs differed, so the cause is not established.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J8.1-velardi-barresi-vial-freeze-drying"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_convflux_upwind, BlockLayout, newton,
# checks.find_roots; here checks.check_jacobian and checks.observed_orders. numpy and scipy: the steady wall solution
# and the quasi-steady march.
import functools
import itertools
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, find_roots, observed_orders
from scipy.optimize import least_squares
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# In primary freeze-drying the frozen product sublimes under vacuum. A sublimation front moves down from the top of the
# product, with a dried cake above it and ice below. The shelf under the vial supplies the heat, and the vapour
# leaves through the cake. The temperature of the front must stay below a limit set by the product, so a process model has
# to give two numbers: the drying time and the highest front temperature.
#
# Velardi and Barresi (2008) model the glass wall beside the product as well. They find that it shortens drying, and give the
# reason: the heat that the shelf gives to the glass "is exchanged with the product mainly at the bottom and in part at the
# vial sidewall" (p. 16, repeated on p. 18). They then derive two simpler models. In model I, which has no wall, "the
# value of $K_v$ in the model should be amplified" (p. 19). To compare the two models they compute the amplified value from
# the temperatures of the detailed model. For experimental data, they write, it "would be a fitting parameter" (p. 19). They
# call the agreement "fairly good" (p. 19) and conclude that for shielded vials the simplified models give "almost the same
# results as the detailed one" (p. 21). This page asks what the computed value leaves out, and what that costs.

# %% [markdown]
# ## The published model
#
# Height $z$ runs from the top of the product (0) to the bottom ($L$); the front is at $z = H(t)$. Layer I is dried, layer II is frozen, and each has
# a product temperature $T$ and a glass temperature $T_{gl}$. $R_i$ and $R_e$ are the inner and outer radius of the vial.
#
# **Vapour and front (Eqs. 27, 45 to 47).** With $N > 0$ for vapour that leaves upwards,
#
# $$N = \frac{M}{R\,T_i}\,\frac{k_1}{H}\,[p_{ice}(T_i) - p_{w,c}], \qquad k_1 = c_1\sqrt{RT_i/M} + \frac{\kappa}{\nu}\,p_w,
# \qquad \frac{dH}{dt} = \frac{N}{\rho_{II} - \rho_{I,e}} .$$
#
# **Heat in product and glass (Eqs. 14, 19, 30, 31).** For layer $j$,
#
# $$\rho_j c_j \frac{\partial T_j}{\partial t} = k_j \frac{\partial^2 T_j}{\partial z^2} - \frac{2 h_j}{R_i}(T_j - T_{gl,j})
#   + \delta_{jI}\, c_{p,g} N \frac{\partial T_I}{\partial z}, \qquad
# \rho_{gl} c_{gl} \frac{\partial T_{gl,j}}{\partial t} = \lambda_{gl} \frac{\partial^2 T_{gl,j}}{\partial z^2}
#   + \frac{2 R_i h_j}{R_e^2 - R_i^2}(T_j - T_{gl,j}),$$
#
# with $1/h_j = d/\lambda_{gl} + R_i/k_j$ (Eqs. 15, 20).
#
# **Front (Eq. 29).** $k_{II}\,\partial_z T_{II} - k_{I,e}\,\partial_z T_I = \Delta H_s N$. The glass temperature and its gradient are
# continuous there (Eqs. 34, 35).
#
# **Shelf (Eqs. 23, 36).** At $z = L$ the product and the glass ring take heat with the same coefficient per unit of
# their own area: $k_{II}\,\partial_z T_{II} = K_v (T_s - T_{II})$ and $\lambda_{gl}\,\partial_z T_{gl} = K_v (T_s - T_{gl})$. The top is
# insulated, and so is the outside of a vial that is shielded by its neighbours.
#
# **Simplified models.** All temperature profiles are steady, and only the front moves.
#
# | name here | heat path | in the paper |
# |---|---|---|
# | I | shelf, ice, front; one coefficient, no glass (Eqs. 54, 55) | simplified model I |
# | II | ice and glass; the front takes heat through the ice only | simplified model II |
# | IIb | as II, with the heat that arrives through the dried layer (Eq. 29) | not in the paper |
# | transient | all equations above | detailed model, here without radiation and sorbed water |
#
# **Effective coefficient for model I (Eq. 57).** With $T_B$ the product temperature at the bottom, all from the detailed model,
#
# $$K_{v,\mathrm{Eq.57}} = \frac{k_{II}}{L - H}\,\frac{T_B - T_i}{T_s - T_B} .$$

# %% [markdown]
# ## Parameters and assumptions
#
# Table 1 (p. 15) gives the parameters, and Table 3 (p. 16) the conditions of the runs: 15 Pa in total, $L$ = 8 mm, shelf
# from 230.75 to 268.15 K in 3 h. $K_v$ = 17.68 W/m²/K is on p. 19. Two entries of Table 1 are repaired, because the page uses them:
#
# - **Vapour pressure of ice.** The printed formula gives bar, not Pa, and its last bracket has to be
#   $(1 - T/273.156)$ instead of $(1 - 273.156/T)$. The next cell shows the evidence.
# - **Latent heats.** The powers of ten need the opposite sign, and the two labels are exchanged: the heat of sublimation is
#   the entry 2840.3, not 2687.4.
#
# The paper does not print the following inputs for the runs of Table 3. All of them are CHOSEN here:
#
# | input | value | reason |
# |---|---|---|
# | water vapour pressure in the chamber | 9.75 Pa, and 15 Pa as second case | ice at the printed start temperature of the shelf is in equilibrium with 9.75 Pa; 15 Pa is the total pressure, so the upper bound. In the experiment of Fig. 3 the chamber vapour pressure is about 19 of 26 Pa (read by eye); the same share of 15 Pa is 11 Pa |
# | vapour viscosity | 8e-6 Pa s | rounded value for water vapour at these temperatures |
# | glass density, heat capacity | 2230 kg/m³, 830 J/kg/K | typical of borosilicate glass; used in the transient model only |
# | first dried layer, end of the march | 0.01 $L$, 0.99 $L$ | transient model only: both ends are singular in its coordinates |
# | sorbed water | none | its constants are not printed |
#
# Further assumptions: $R_e = R_i + d$; $k_{I,e}$ at 15 Pa; $p_w$ in $k_1$ is the mean of the pressures at the two ends of the cake.
# Eq. 29 also has a term $\Delta c_p T_i$; it is left out, because a latent heat taken at $T_i$ already contains it.
#
# The base case (9.75 Pa) and all thresholds on this page were set after planning runs had shown the results. Results at 15 Pa stand beside
# those at 9.75 Pa throughout.

# %%
t1 = load_data("velardi2008-table1.csv", page=PAGE, dtype=str).set_index("symbol")["value"]
t3 = load_data("velardi2008-table3.csv", page=PAGE).set_index("case")
print(cite_data(load_meta("velardi2008-table3.csv", page=PAGE)))

VIAL = M.Vial()
slope, intercept = (float(x) for x in t1["k_I_e"].split(" p(z) + "))
printed = dict(Ri=t1["R_gl_int"], d=t1["d"], kII=t1["k_II"], kI=slope * 15 + intercept, lg=t1["lambda_gl"], rho_II=t1["rho_II"],
               rho_I=t1["rho_I_e"], cp_I=t1["cp_I_e"], cp_II=t1["cp_II"], cp_gas=t1["cp_g"], c1=t1["c1"], kappa=t1["kappa"],
               dHs=float(t1["dH_v"]) * 1e6)      # 10^-3 printed, 10^+3 meant; label exchanged
for name, x in printed.items():
    assert np.isclose(getattr(VIAL, name), float(x), rtol=1e-12), name
KV_PAPER = 20.25                                 # W/m2/K, p. 19
P15 = dict(p_c=15.0)

T_LAT = (230.75, 240.0, 245.36)                  # K: start of the ramp to the highest entry of Table 3


def latent_gap(bracket="repaired"):
    """Largest relative gap between the slope of p_ice and the printed 2840.3 kJ/kg."""
    return max(abs(float(M.latent_heat(T, bracket)) / VIAL.dHs - 1) for T in T_LAT)


say(f"""Clausius-Clapeyron on the vapour pressure formula returns a latent heat. With the repaired bracket it is
{M.latent_heat(T_LAT[0]) / 1e3:.1f} to {M.latent_heat(T_LAT[-1]) / 1e3:.1f} kJ/kg between {T_LAT[0]} and {T_LAT[-1]} K, within
{100 * latent_gap():.2f} % of the entry 2840.3. As printed it is {M.latent_heat(T_LAT[0], "printed") / 1e3:.0f} to
{M.latent_heat(T_LAT[-1], "printed") / 1e3:.0f} kJ/kg. At 273.156 K both forms give {M.p_ice(273.156) / 1e5:.6f}, the triple-point pressure of
water in bar.""")

# %% [markdown]
# ## The data
#
# Two printed tables: Table 1 (parameters, misprints kept as printed in the file) and Table 3 (drying time and highest front temperature in four
# cases). Table 3 holds model results of the paper, not measurements. Cases 1 and 2 are computed here. Cases 3 and 4 include
# radiation, whose constants are not printed. The paper's measured temperatures are not used, so
# nothing on this page is a test against experiment.

# %%
display(t3)
half = 0.05                                      # h, half a unit of the printed times


def printed_cut(a, b):
    """Cut in drying time from case a to case b, with the interval that the rounding of both entries allows."""
    ta, tb = t3.time_h[a], t3.time_h[b]
    return 1 - tb / ta, 1 - (tb + half) / (ta - half), 1 - (tb - half) / (ta + half)


CUT, CUT_LO, CUT_HI = printed_cut(1, 2)
RAD, RAD_LO, RAD_HI = printed_cut(3, 4)
say(f"""The wall cuts the drying time by {100 * CUT:.1f} % without radiation (cases 1 and 2); the rounding of the two entries allows
{100 * CUT_LO:.2f} to {100 * CUT_HI:.2f} %. With radiation (cases 3 and 4) the cut is {100 * RAD:.1f} % ({100 * RAD_LO:.1f} to
{100 * RAD_HI:.1f} %). The paper prints {100 * (t3.time_h[3] - t3.time_h[4]) / t3.time_h[1]:.1f} % for the step from case 3 to 4 (p. 16): the same
{t3.time_h[3] - t3.time_h[4]:.1f} h divided by the time of case 1.""")

# %% [markdown]
# ## PyMRM implementation
#
# **Transient model** (`FrontFixedVial` in `model.py`). Each layer gets its own coordinate from 0 to 1 (Eqs. 37, 38), so the grid follows the
# front. On these coordinates `construct_grad`, `construct_div` and `construct_convflux_upwind` build
# the operators of the four fields once. The temperatures at the front and at the bottom are unknowns
# of their own: with `shapes_d` the operators take them as external boundary values. `BlockLayout` puts four fields, four face temperatures
# and the front height into one state vector. The balances then read
#
# $$\frac{d}{dt}\left[H\,M_1 u + (L-H)\,M_2 u\right] + \sum_k s_k(H, T_i)\,A_k u = b(t),$$
#
# with constant matrices $A_k$ (conduction, exchange with the glass, heat swept over by the moving cell faces, heat of the vapour) and
# scalars $s_k$ such as $1/H$, $1/(L-H)$ and $N$. So the exact Jacobian is a weighted sum of the same matrices plus two
# columns. `newton` solves each time step for all temperatures and the front height together (BDF2). pymrm has no
# class for a moving front: the front-fixed terms are written on the page.
#
# Boundary conditions: insulated top, $\partial T/\partial z = 0$, is `{"a": 1, "b": 0, "d": 0}`; a given face temperature is
# `{"a": 0, "b": 1, "d": 1}` with the unknown passed through `shapes_d`. The heat balances of the front and of the bottom are rows of
# their own. The central face values of the convective terms are the mean of two upwind operators.
#
# **Steady wall model** (`WallSolution`). At a fixed front the four temperatures are exponentials and straight lines. One 6 x 6 linear system per
# front height gives them. `quasi_steady_drying` moves the front through these states: an ordinary
# differential equation in the shelf ramp (scipy), and a quadrature on the plateau.
#
# The next cell compares the functions with a table computed by a second route (numpy and scipy, no pymrm, no code of this page). The rows
# `U_front`, `Kv_`, `qs_` and `scan_` use the same equations in the same analytic form, so they guard the transcription. The `tr_` rows
# come from Chebyshev collocation in space and an adaptive integrator in time, and are an independent solution of the transient model.

# %%
@functools.lru_cache(maxsize=None)
def _dry(model, items, h0, h1):
    return M.quasi_steady_drying(M.replace(VIAL, **dict(items)), model, h0, h1)


def dry(model, h0=0.0, h1=1.0, **kw):
    """Quasi-steady drying of the paper's vial with the changes ``kw``."""
    return _dry(model, tuple(sorted(kw.items())), h0, h1)


@functools.lru_cache(maxsize=None)
def _transient(n, wall, items, options):
    r = M.FrontFixedVial(M.replace(VIAL, **dict(items)), n, wall).run(3 * n, **dict(options))
    return r


def transient(levels, wall=True, options=(), **kw):
    """Transient drying on the two grids ``levels`` (cells per layer; 3 steps in the ramp per cell), extrapolated to zero spacing."""
    a, b = (_transient(n, wall, tuple(sorted(kw.items())), options) for n in levels)
    return {q: M.richardson(a[q], b[q]) for q in ("time", "Tmax")}


FINE, COARSE = (40, 80), (20, 40)                # grid pairs for results and for break rows
SCAN = [("Kv", 5.0), ("Kv", 60.0), ("L", 2e-3), ("L", 20e-3), ("d", 0.5e-3), ("d", 2e-3), ("Ri", 5e-3), ("Ri", 15e-3),
        ("lg", 0.25 * VIAL.lg), ("lg", 4 * VIAL.lg), ("Ts1", 240.0), ("Ts1", 300.0), ("p_c", 1.0), ("p_c", 20.0)]


def area_rule(power=1.0, **kw):
    """Drying time of model I with ``Kv`` times the area ratio over that of the wall model IIb."""
    v = M.replace(VIAL, **kw)
    return dry("I", **{**kw, "Kv": v.Kv * v.area_ratio**power})["time"] / dry("IIb", **kw)["time"]


CV = {"area_ratio": VIAL.area_ratio, "Kv_area_rule": VIAL.Kv * VIAL.area_ratio}
for T in (230.75, 245.36):
    CV[f"pice_{T:g}K_Pa"], CV[f"latent_{T:g}K_J_kg"] = M.p_ice(T), M.latent_heat(T)
for H in (0.001, 4, 6):
    s = M.WallSolution(VIAL, H * 1e-3)
    CV[f"U_front_IIb_H{H:g}mm"], CV[f"Kv_eq57_H{H:g}mm"], CV[f"Kv_front_H{H:g}mm"] = s.U_front[0], s.Kv_eq57[0], s.Kv_heat[0]
KV57, KVHEAT = M.mean_coefficients(VIAL)
KVAREA = VIAL.Kv * VIAL.area_ratio
CV["Kv_eq57_mean_over_H"] = KV57
for tag, kw in (("TC", {}), ("pwc15", P15)):
    for name, model, extra in (("I", "I", {}), ("II", "II", {}), ("IIb", "IIb", {}), ("I_Kv20.25", "I", dict(Kv=KV_PAPER)),
                               ("I_area", "I", dict(Kv=KVAREA))):
        q = dry(model, **kw, **extra)
        CV[f"qs_{tag}_{name}_time_h"], CV[f"qs_{tag}_{name}_Tmax_K"] = q["time"], q["Tmax"]
CV["qs_TC_IIb_ring0_time_h"] = dry("IIb", ring=0.0)["time"]
for k, x in SCAN:
    CV[f"scan_{dict(p_c='pc').get(k, k)}_{x:g}_ratio_area"] = area_rule(**{k: x})
TR, TR_NO = transient(FINE), transient(FINE, wall=False)
for tag, q in (("wall", TR), ("nowall", TR_NO)):
    CV[f"tr_TC_{tag}_time_h"], CV[f"tr_TC_{tag}_Tmax_K"] = q["time"], q["Tmax"]
CHECK = assert_check_values(CV, page=PAGE)

f = M.FrontFixedVial(VIAL, 10)
u0 = np.random.default_rng(1).uniform(230, 260, f.layout.size)
u0[f.i_height] = 0.4
jc = check_jacobian(lambda u: f.residual(u, 1e-3, np.zeros(f.layout.size), 260.0), u0)
assert jc["ok"], jc
print(f"exact Jacobian against central differences: agrees; {f.layout.size} unknowns, {len(f.matrices)} constant matrices")

# %% [markdown]
# ## Results
#
# ### Table 3, cases 1 and 2

# %%
def cuts(transient_levels=FINE, **kw):
    """Cut in drying time by the wall: models II and IIb at both pressures, and the transient model."""
    out = {}
    for tag, p in (("975", {}), ("15", P15)):
        base = dry("I", **{**p, **kw})["time"]
        for m in ("II", "IIb"):
            out[f"{m}_{tag}"] = 1 - dry(m, **{**p, **kw})["time"] / base
    if transient_levels:
        out["tr"] = 1 - transient(transient_levels, **kw)["time"] / transient(transient_levels, wall=False, **kw)["time"]
    return out


def time_ratios(**kw):
    """Computed over printed drying time: case 1 (I) and case 2 (II, IIb) at both pressures."""
    return [dry(m, **{**p, **kw})["time"] / t3.time_h[c] for p in ({}, P15) for m, c in (("I", 1), ("II", 2), ("IIb", 2))]


C = cuts()
lines = ["| run | water vapour pressure, Pa | time without wall, h | time with wall, h | cut, % | highest front temperature without, with wall, K |",
         "|---|---|---|---|---|---|",
         f"| Table 3 (paper) | not printed | {t3.time_h[1]} | {t3.time_h[2]} | {100 * CUT:.1f} | {t3.Tmax_K[1]:.2f}, {t3.Tmax_K[2]:.2f} |"]
for tag, p in (("975", {}), ("15", P15)):
    i = dry("I", **p)
    for m in ("II", "IIb"):
        q = dry(m, **p)
        lines.append(f"| {m} | {p.get('p_c', VIAL.p_c):.2f} | {i['time']:.3f} | {q['time']:.3f} | {100 * C[f'{m}_{tag}']:.2f} | "
                     f"{i['Tmax']:.2f}, {q['Tmax']:.2f} |")
lines.append(f"| transient, 0.01 to 0.99 $L$ | {VIAL.p_c:.2f} | {TR_NO['time']:.3f} | {TR['time']:.3f} | {100 * C['tr']:.2f} | {TR_NO['Tmax']:.2f}, {TR['Tmax']:.2f} |")
say("\n".join(lines))
ratios = time_ratios()
off, halfring = (1 - dry("IIb", ring=g)["time"] / dry("I")["time"] for g in (0.0, 0.5))
say(f"""**The effect of the wall is that of the paper.** Model IIb and the transient model give a cut inside the interval that the rounding
of Table 3 allows ({100 * CUT_LO:.2f} to {100 * CUT_HI:.2f} %); model II lies just below it. The wall raises the highest front temperature by
{min(dry(m, **p)['Tmax'] - dry('I', **p)['Tmax'] for m in ('II', 'IIb') for p in ({}, P15)):.2f} to
{max(dry(m, **p)['Tmax'] - dry('I', **p)['Tmax'] for m in ('II', 'IIb') for p in ({}, P15)):.2f} K in models II and IIb (paper: {t3.Tmax_K[2] - t3.Tmax_K[1]:.2f} K).

**The drying times are not reproduced.** They are {100 * (1 - max(ratios)):.1f} to {100 * (1 - min(ratios)):.1f} % shorter than those of Table 3.

If the ring takes no heat from the shelf, the cut is {100 * off:.2f} %. In the model the shelf is the only source of heat, so this follows
from the boundary conditions and is no finding.""")

# %%
FIG6_READ = {240: 53.0, 245: 28.7, 250: 19.5, 260: 12.1, 280: 7.2, 300: 5.6}   # shelf K: drying time h at 15 Pa, read by eye from Fig. 6 (p. 17)


def fig6_ratios(L=VIAL.L, kv=VIAL.Kv):
    """Model IIb over the times read from Fig. 6 (15 Pa, shelf constant after 3 h, ramp start as in Table 3)."""
    return np.array([dry("IIb", Ts1=float(T), p_c=15.0, L=L, Kv=kv)["time"] / x for T, x in FIG6_READ.items()])


F8, F7 = fig6_ratios(), fig6_ratios(L=float(t1["L"]))
say(f"""The times are short against Fig. 6 too (with the wall, 15 Pa; the ramp is taken to start as in Table 3, which the paper does not say): model IIb gives {F8.min():.2f} to {F8.max():.2f} of the times read by eye there with $L$ = {1e3 * VIAL.L:g} mm, and {F7.min():.2f} to {F7.max():.2f} with the
{1e3 * float(t1["L"]):g} mm of Table 1 (the paper does not say which height Fig. 6 has).""")

# %% [markdown]
# **Is there one input that explains the miss?** The next cell changes one input at a time until model I needs the printed time of
# case 1, and then computes case 2 with the same change (model IIb).

# %%
REPAIR = [("shelf coefficient, W/m²/K", "Kv", 10.0, VIAL.Kv, 1), ("heat of sublimation, kJ/kg", "dHs", VIAL.dHs, 4e6, 1e-3),
          ("density of the dried layer, kg/m³", "rho_I", 0.0, VIAL.rho_I, 1), ("product height, mm", "L", VIAL.L, 11e-3, 1e3),
          ("Knudsen constant $c_1$, 1e-6", "c1", 3e-6, VIAL.c1, 1e6)]


def repairs(**kw):
    """Per input: the value that gives case 1 its printed time, and case 2 with it."""
    out = []
    for label, key, lo, hi, unit in REPAIR:
        r = find_roots(lambda x: dry("I", **{key: x})["time"] - t3.time_h[1], lo, hi, n_scan=6, xtol=1e-9 * hi)["roots"]
        assert len(r) == 1, label
        out.append((label, getattr(VIAL, key) * unit, r[0] * unit, dry("I", **{key: r[0]}), dry("IIb", **{key: r[0]}, **kw)))
    return out


REP = repairs()
say("\n".join(["| input changed | used here | value that gives case 1 its 11.1 h | case 2, h (paper 9.3) | highest front temperature, cases 1 and 2, K (paper 242.70, 243.66) |",
               "|---|---|---|---|---|"] + [f"| {a} | {b:.4g} | {c:.4g} | {q['time']:.2f} | {i['Tmax']:.2f}, {q['Tmax']:.2f} |" for a, b, c, i, q in REP]))
MISS = [abs(i["Tmax"] - t3.Tmax_K[1]) for *_, i, _ in REP]
REP_GAP = [abs(q["time"] - t3.time_h[2]) for *_, q in REP]
say(f"""{sum(g < half for g in REP_GAP)} of the {len(REP)} single changes bring case 2 to the printed 9.3 h as well. The times therefore do not
single out an input, and the cause is not established. Each of the {len(REP)} changes an input that the paper prints. At {VIAL.p_c:.2f} Pa none gives all four printed entries: the temperatures of case 1 miss by {min(MISS):.2f} to {max(MISS):.2f} K. With the vapour pressure
fitted as well, the first two come close to all four, and so does a lower shelf temperature (see Fig. 7 below). The water vapour pressure cannot repair case 1: at its upper bound, 15 Pa, model I needs {dry("I", **P15)["time"]:.2f} h.""")

# %% [markdown]
# **Does the difference between 20.25 and the wall model survive the miss?** The next cell makes each of these changes in both models, computes the mean of Eq. 57
# again for the changed vial, and compares model I with that mean to the wall models II and IIb.

# %%
def both_models(rep=REP, coefficient=0):
    """Per single change: model I with its own mean coefficient (0: Eq. 57, 1: total heat) over II and IIb, minus 1."""
    out = []
    for (_, key, _, _, unit), (_, _, c, _, _) in zip(REPAIR, rep):
        x = c / unit
        K = M.mean_coefficients(M.replace(VIAL, **{key: x}))[coefficient]
        t = dry("I", **{key: x, "Kv": K})["time"]
        out += [t / dry(m, **{key: x})["time"] - 1 for m in ("II", "IIb")]
    return np.array(out)


BOTH = both_models()
say(f"""With any of these {len(REP)} changes made in both models, and Eq. 57 computed again, model I takes {100 * BOTH.min():.1f} to {100 * BOTH.max():.1f} % longer than the
wall models. The difference found below with the printed inputs survives the miss.""")

# %% [markdown]
# ### Where 20.25 comes from
#
# Eq. 57 reads the coefficient from the temperature drop over the ice. That drop measures the mean heat flow *in the ice*. Beside it the glass
# carries heat up too, and this heat enters the ice from the side, above the bottom. A heat balance over the vial gives, at each front height,
#
# $$K_{v,\mathrm{Eq.57}}\,(T_s - T_B) = Q\,(1 - s),$$
#
# where $Q$ is all the shelf heat per product cross-section and $s$ is the share that rises in the glass. The coefficient of the total heat
# is $Q/(T_s - T_B)$. Both are per product cross-section.
#
# An estimate needs only printed numbers. If product and glass had one temperature at each height, the shelf heat would be
# $K_v (R_e/R_i)^2 (T_s - T_B)$, and the ice would carry the fraction $a_{II}$ of it, its share of the axial conductance and a weight in the paper's Table 4 (p. 20).
# It is an estimate of the heat share of the ice, which differs where product and glass are not at one temperature:
#
# $$K_{v,\mathrm{Eq.57}} \approx K_v \left(\frac{R_e}{R_i}\right)^2 a_{II}, \qquad
#   a_{II} = \left[1 + \frac{\lambda_{gl}(R_e^2 - R_i^2)}{k_{II} R_i^2}\right]^{-1} .$$

# %%
def product_gap(power=1.0, **kw):
    """Relative gap between Kv (Re/Ri)^2 a_II and the mean of Eq. 57."""
    v = M.replace(VIAL, **kw)
    return v.Kv * v.area_ratio**power * v.ice_share / M.mean_coefficients(v)[0] - 1


def eq57_in_time(levels=80, **kw):
    """Eq. 57 on the stored transient run: coefficient per time step, its time mean and maximum."""
    r = _transient(levels, True, tuple(sorted(kw.items())), ())
    v = M.replace(VIAL, **kw)
    t, h = r["t"][1:] * 3600, r["h"][1:]
    Ts = np.array([v.shelf(x) for x in t])
    K = v.kII / (v.L * (1 - h)) * (r["T_bottom"][1:] - r["T_front"][1:]) / (Ts - r["T_bottom"][1:])
    return float(np.sum((K[1:] + K[:-1]) / 2 * np.diff(t)) / (t[-1] - t[0])), float(K.max())


KV57T, KV57T_MAX = eq57_in_time()
LG4 = {f: (1 - M.replace(VIAL, lg=f * VIAL.lg).ice_share, 1 - np.divide(*M.mean_coefficients(M.replace(VIAL, lg=f * VIAL.lg)))) for f in (0.25, 1, 4)}


PRODUCT = KVAREA * VIAL.ice_share
H = np.linspace(0, 0.999, 300) * VIAL.L
S = M.WallSolution(VIAL, H)
share = 1 - S.Kv_eq57 / S.Kv_heat
SHARE = 1 - KV57 / KVHEAT
balance = float(np.max(np.abs(S.shelf_heat / S.U_front - 1)))
say(f"""The page's own wall solution gives a mean of Eq. 57 over the front height of {KV57:.2f} W/m²/K (paper: {KV_PAPER}). The paper takes Eq. 57 from its transient model
and does not print how it averaged. The time mean on the page's transient run is {KV57T:.2f} W/m²/K (largest value {KV57T_MAX:.2f}). The estimate is
{VIAL.Kv} x {VIAL.area_ratio:.3f} x {VIAL.ice_share:.3f} = {PRODUCT:.2f} W/m²/K, {100 * product_gap():.1f} % above that mean. The coefficient of the total
heat has the mean {KVHEAT:.2f} W/m²/K. The two means differ by {100 * SHARE:.1f} %: the heat that rises in the glass. At a fixed front the
share is {100 * share.min():.1f} to {100 * share[H <= 6e-3].max():.1f} % up to a front height of 6 mm, and rises to {100 * share.max():.0f} % in the last ice.
The estimate takes $1 - a_{{II}}$ for that share: {', '.join(f'{a:.3f} against {b:.3f} at {f:g} times the glass conductivity' for f, (a, b) in LG4.items())}. At 4 times it
is {100 * abs(product_gap(lg=4 * VIAL.lg)):.0f} % below the mean of Eq. 57.
That all shelf heat arrives at the front is an identity of the steady model: it holds to better than 1e-10 (here {balance:.0e}).""")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
ax[0].plot(H * 1e3, S.Kv_heat, label="total heat, $Q/(T_s - T_B)$")
ax[0].plot(H * 1e3, S.Kv_eq57, label="Eq. 57, drop over the ice")
ax[0].axhline(KVAREA, color="0.3", ls="-.", lw=1, label=f"area rule, {KVAREA:.2f}")
ax[0].axhline(KV_PAPER, color="0.3", ls="--", lw=1, label="paper's mean of Eq. 57, 20.25")
ax[0].axhline(VIAL.Kv, color="0.3", ls=":", lw=1, label="$K_v$ per own area, 17.68")
ax[0].set(xlabel="front height $H$, mm", ylabel="shelf coefficient, W/m²/K", ylim=(17, 25.5), title="Coefficient for a model without a wall")
ax[0].legend(fontsize=7.5, ncol=2, loc="upper center")
for lab, m, kw, st in (("wall model IIb", "IIb", {}, "k-"), ("no wall, 17.68", "I", {}, "C2:"), ("no wall, 20.25", "I", dict(Kv=KV_PAPER), "C1--"),
                       (f"no wall, {KVHEAT:.2f}", "I", dict(Kv=KVHEAT), "C0-.")):
    th, h, Tf = dry(m, **kw)["curve"]()
    ax[1].plot(th, Tf, st, label=lab)
ax[1].set(xlabel="time, h", ylabel="front temperature, K", title="Front temperature until the ice is gone, 9.75 Pa")
ax[1].legend(fontsize=8)
fig.tight_layout();

# %% [markdown]
# ### What the coefficient costs
#
# Model I with one constant coefficient is compared with the wall model under the same inputs. The transient model is compared with a model I run
# over the same front range (0.01 to 0.99 $L$).

# %%
def against_wall(K, tr=None, **kw):
    """Model I with coefficient K against II and IIb at both pressures and the transient model: time ratio minus 1, Tmax gap."""
    out = {}
    for tag, p in (("9.75 Pa", {}), ("15 Pa", P15)):
        q = dry("I", **{**p, **kw, "Kv": K})
        for m in ("II", "IIb"):
            w = dry(m, **{**p, **kw})
            out[f"{m}, {tag}"] = (q["time"] / w["time"] - 1, q["Tmax"] - w["Tmax"])
    q, w = dry("I", 0.01, 0.99, **{**kw, "Kv": K}), TR if tr is None else tr
    out["transient, 9.75 Pa"] = (q["time"] / w["time"] - 1, q["Tmax"] - w["Tmax"])
    return out


def fig7_gap(K=KV_PAPER):
    """Front temperature of the transient model minus that of model I with coefficient K, least and largest, 4 to 8 h."""
    th, _, Tf = dry("I", Kv=K)["curve"]()
    r, x = _transient(FINE[1], True, (), ()), np.linspace(4, 8, 401)
    d = np.interp(x, r["t"], r["T_front"]) - np.interp(x, th, Tf)
    return float(d.min()), float(d.max())


FIG7_GAP = fig7_gap()
A = {K: against_wall(K) for K in (KV_PAPER, KVHEAT, KVAREA)}
lines = ["| compared with | " + " | ".join(f"{K:.2f}: time, %; temperature, K" for K in A) + " |", "|---|" + "---|" * len(A)]
for key in A[KV_PAPER]:
    lines.append(f"| {key} | " + " | ".join(f"{100 * A[K][key][0]:+.2f}; {A[K][key][1]:+.2f}" for K in A) + " |")
say("\n".join(lines))
long_ = [x[0] for x in A[KV_PAPER].values()]
heat_t = [x[0] for x in A[KVHEAT].values()]
heat_T = [x[1] for x in A[KVHEAT].values()]
say(f"""With the paper's {KV_PAPER} W/m²/K drying takes {100 * min(long_):.1f} to {100 * max(long_):.1f} % longer than in the five wall runs. With the coefficient of the
total heat the time agrees within {100 * max(map(abs, heat_t)):.2f} %, and the highest front temperature is {min(heat_T):.2f} to {max(heat_T):.2f} K too high.

The paper calls the agreement with 20.25 "fairly good" (p. 19). In its Fig. 7 the two models end together, at about 9.2 h (read by eye on the
page image). The detailed run has the conditions of case 2 (p. 19), for which Table 3 prints 9.3 h; no drying time is printed for model I. Here, with the same inputs in both models, model I with 20.25 ends at {dry('I', Kv=KV_PAPER)['time']:.2f} h and the wall model at
{dry('II')['time']:.2f} h (II) or {dry('IIb')['time']:.2f} h (IIb). From 4 to 8 h the front temperature of model I with 20.25 is {FIG7_GAP[0]:.2f} to {FIG7_GAP[1]:.2f} K below that of the
transient model; in Fig. 7 the two lie within about 0.2 K (read by eye). The page does not know how the curves of Fig. 7 were computed; the next cell shows one set of inputs that gives both Fig. 7 and Table 3.""")

# %% [markdown]
# **One set of inputs that gives Fig. 7 and Table 3.** Model I has no wall, so it gives case 1. The next cell fits one input of the wall model together with the
# water vapour pressure to the two printed entries of case 1, then computes case 2 with them (model IIb), a prediction. Model I with 20.25 runs
# with the printed shelf temperature, shelf coefficient and heat of sublimation at the fitted pressure.

# %%
def reconcile(key="Ts1", x0=(265.0, 12.5), case1=(t3.time_h[1], t3.Tmax_K[1])):
    """Fit ``key`` and the water vapour pressure to case 1 with model I; return both, case 2 (IIb) and model I with 20.25."""
    def miss(x):
        q = dry("I", **{key: float(x[0]), "p_c": float(x[1])})
        return [(q["time"] - case1[0]) / 0.05, (q["Tmax"] - case1[1]) / 0.05]
    value, p = (float(x) for x in least_squares(miss, x0, x_scale=x0, diff_step=1e-4).x)
    w = dry("IIb", **{key: value, "p_c": p})
    return dict(value=value, p=p, time=w["time"], Tmax=w["Tmax"], wall=w, model_I=dry("I", Kv=KV_PAPER, p_c=p))


RIVALS = [("shelf plateau, K", reconcile()), ("shelf coefficient, W/m²/K", reconcile("Kv", (15.6, 12.3))),
          ("heat of sublimation, J/kg", reconcile("dHs", (3.2e6, 12.2)))]
x48 = np.linspace(4, 8, 401)


def front_gap(wall, model_I):
    """Front temperature of the wall model minus that of model I, least and largest, 4 to 8 h."""
    (tw, _, Tw), (ti, _, Ti) = wall["curve"](), model_I["curve"]()
    d = np.interp(x48, tw, Tw) - np.interp(x48, ti, Ti)
    return float(d.min()), float(d.max())


lines = ["| fitted with the vapour pressure | fitted value; water vapour pressure | case 2: time, h (paper 9.3) and highest front temperature, K (243.66) | model I, 20.25: time, h | wall model minus model I, 4 to 8 h, K |",
         "|---|---|---|---|---|"]
for name, q in RIVALS:
    lo, hi = front_gap(q["wall"], q["model_I"])
    lines.append(f"| {name} | {q['value']:.4g}; {q['p']:.2f} Pa | {q['time']:.2f}, {q['Tmax']:.2f} | {q['model_I']['time']:.2f} | {lo:+.2f} to {hi:+.2f} |")
say("\n".join(lines))
alone = [dry("I", Kv=KV_PAPER, p_c=p)["time"] / dry(m, p_c=p)["time"] - 1 for p in (VIAL.p_c, P15["p_c"]) for m in ("II", "IIb")]
SHELF = RIVALS[0][1]


def equal_inputs(Kv=KV_PAPER):
    """Extra drying time of model I with ``Kv`` over II and IIb, with the fitted shelf plateau or heat of sublimation in both."""
    return [dry("I", Kv=Kv, p_c=q["p"], **{k: q["value"]})["time"] / dry(m, p_c=q["p"], **{k: q["value"]})["time"] - 1
            for k, q in (("Ts1", RIVALS[0][1]), ("dHs", RIVALS[2][1])) for m in ("II", "IIb")]


EQUAL = equal_inputs()
say(f"""The three fits give case 2 within {max(abs(q['time'] - t3.time_h[2]) for _, q in RIVALS):.2f} h and {max(abs(q['Tmax'] - t3.Tmax_K[2]) for _, q in RIVALS):.2f} K of the printed entries. So Table 3 does not tell the sets of inputs apart.
Fig. 7 speaks against the second: it draws 17.68 for the detailed run. The cause is not established. With the fitted shelf temperature or heat of sublimation in both models,
model I with {KV_PAPER} takes {100 * min(EQUAL):.1f} to {100 * max(EQUAL):.1f} % longer than the wall model (II and IIb). The vapour pressure alone does not do it: at {VIAL.p_c:.2f} and {P15["p_c"]:g} Pa in both models, model I with {KV_PAPER} still takes {100 * min(alone):.1f} to {100 * max(alone):.1f} % longer than the wall model.""")

# %% [markdown]
# ### For a designer: the area rule and its range
#
# The ring takes heat with the same $K_v$ per unit of its own area. For the paper's vial the coefficient per product cross-section stays just below
# $K_v (R_e/R_i)^2$, because the glass at the bottom is warmer than the ice. This is the area rule: outer area for heat, inner area for vapour. It is not a result of this page. The page tests where it
# returns the drying time of wall model IIb.

# %%
def scan_ratios(power=1.0):
    """Area rule over wall model: base case, 15 Pa, and one input at a time at the ends of its range."""
    return np.array([area_rule(power), area_rule(power, **P15)] + [area_rule(power, **{k: x}) for k, x in SCAN])


CORNER_KEYS = ("d", "Kv", "L", "Ri", "lg")
CORNERS = [dict(zip(CORNER_KEYS, c)) for c in itertools.product(*[[x for k, x in SCAN if k == key] for key in CORNER_KEYS])]


def corner_ratios(power=1.0):
    """The same at every combination of the ends of five ranges."""
    return np.array([area_rule(power, **c) for c in CORNERS])


ONE, COR = scan_ratios(), corner_ratios()
RING = (0.5, 1.0, 1.5, 2.0)
ring_cuts = [1 - dry("IIb", ring=g)["time"] / dry("I")["time"] for g in RING]

fig, ax = plt.subplots(figsize=(8, 4.6))
names = {"Kv": "$K_v$ 5, 60 W/m²/K", "L": "product height 2, 20 mm", "d": "wall 0.5, 2 mm", "Ri": "inner radius 5, 15 mm", "lg": "glass conductivity x 0.25, x 4",
         "Ts1": "shelf 240, 300 K", "p_c": "vapour pressure 1, 20 Pa"}
for i, key in enumerate(names):
    y = [ONE[2 + j] for j, (k, _) in enumerate(SCAN) if k == key]
    ax.plot(y, [i, i], "-", color="0.7")
    ax.plot(y[:1], [i], "o", color="C0", mfc="w", label="low end" if i == 0 else None)
    ax.plot(y[1:], [i], "o", color="C0", label="high end" if i == 0 else None)
ax.plot(COR, np.full(COR.size, len(names)), "|", color="C3", ms=12)
ax.axvspan(0.98, 1.02, color="C2", alpha=0.15, label="within 2 %")
ax.set_yticks(range(len(names) + 1), list(names.values()) + [f"{COR.size} combinations of the lowest five"])
ax.set(xlabel="drying time: area rule over wall model IIb", title="Area rule for the shelf coefficient, computed")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
n_out = int(np.sum(np.abs(COR - 1) > 0.02))
say(f"""With one input changed at a time the area rule gives the time within {100 * np.abs(ONE - 1).max():.2f} %. At {n_out} of the {COR.size} combinations of the range ends it
is off by more than 2 %, with ratios from {COR.min():.3f} to {COR.max():.3f}. The rule assumes that ring and bottom touch the shelf equally well: if the
coefficient of the ring is {', '.join(f'{g:g}' for g in RING)} times that of the product, the wall cuts the time by {', '.join(f'{100 * c:.1f}' for c in ring_cuts)} %.""")

# %%
UPPER = float(np.max(S.Kv_heat)) / KVAREA


def over_area_rule(**kw):
    """Largest coefficient of the total heat over the front height, over Kv times the area ratio."""
    v = M.replace(VIAL, **kw)
    return float(np.max(M.WallSolution(v, H / VIAL.L * v.L).Kv_heat)) / (v.Kv * v.area_ratio)


ABOVE = [over_area_rule(**c) for c in CORNERS]
say(f"""The largest coefficient of the total heat of the paper's vial over the front height is {UPPER:.3f} times $K_v (R_e/R_i)^2$. It exceeds that value at
{sum(x > 1 for x in ABOVE)} of the {len(ABOVE)} combinations above, by at most {100 * (max(ABOVE) - 1):.1f} %.""")

# %% [markdown]
# **Use.**
#
# - Take the coefficient from the weight loss: heat of sublimation times the mass lost by the vial, divided by the inner cross-section and by the time
#   integral, over the same interval, of the shelf temperature minus the temperature at the bottom of the product. The definition is that of Eqs. 52 and 53.
#   Coefficient and wall model come from the same equations here, so the test checks a heat balance. The next cell tests this on the page's own model only;
#   no measured weight loss is tested.
# - Divide by the **outer** cross-section and multiply once by $(R_e/R_i)^2$ for a model without a wall; or divide by the inner (product) cross-section and do not
#   multiply. The two are the same number.
# - A coefficient per product cross-section, such as Eq. 57 gives, must not be multiplied.
# - The rule is for shielded vials. In Table 3 itself the wall matters less when there is radiation: the cut is then half as large (see The data).

# %%
WINDOWS = ((0.05, 0.25), (0.05, 0.5), (0.05, 0.9))     # front height / L at the start and end of the weighed interval


def weight_loss_K(a, b, temperature="T_bottom"):
    """Coefficient from the mass sublimed between front heights ``a`` and ``b`` of the stored transient run, per inner cross-section."""
    r = _transient(FINE[1], True, (), ())
    m = (r["h"] >= a) & (r["h"] <= b)
    t, h = r["t"][m] * 3600, r["h"][m]
    dT = np.array([VIAL.shelf(x) for x in t]) - r[temperature][m]
    mass = (VIAL.rho_II - VIAL.rho_I) * VIAL.L * (h[-1] - h[0])
    return VIAL.dHs * mass / float(np.sum((dT[1:] + dT[:-1]) / 2 * np.diff(t)))


def weight_loss_test(temperature="T_bottom"):
    """Coefficients over the windows, and the time of model I with each over that of wall model IIb, minus 1."""
    K = [weight_loss_K(*w, temperature=temperature) for w in WINDOWS]
    return K, [dry("I", Kv=k)["time"] / dry("IIb")["time"] - 1 for k in K]


KWL, TWL = weight_loss_test()
say("\n".join(["| front from, to (of $L$) | coefficient from the weight loss, W/m²/K | model I over wall model IIb, time, % |", "|---|---|---|"]
              + [f"| {a:g}, {b:g} | {k:.2f} | {100 * x:+.2f} |" for (a, b), k, x in zip(WINDOWS, KWL, TWL)]))

# %% [markdown]
# ## Validation
#
# **Transient model.** The grid and the time step are refined together. The orders are self-convergence orders, from three successive levels. The limit is compared
# with the independent collocation value of the check table.

# %%
LEVELS = (20, 40, 80, 160)
TIMES = load_data("check_values.csv", page=PAGE).set_index("name")["value"]


def ladder(levels, options=(), **kw):
    """Self-convergence orders of drying time and highest front temperature."""
    q = observed_orders(lambda n: np.array([_transient(n, True, tuple(sorted(kw.items())), options)[k] for k in ("time", "Tmax")]), levels)
    v = np.array(q["values"])
    d = np.abs(np.diff(v, axis=0))
    return v, np.log2(d[:-1] / d[1:])


def worst_order(orders):
    """The observed order of the drying time that lies farthest from the middle of the window 1.8 to 2.4."""
    return max(orders[:, 0], key=lambda p: abs(p - 2.1))


V, ORD = ladder(LEVELS)
d_fine = abs(V[-1, 0] - V[-2, 0])


def solver_noise(tol=1e-11, backward_tol=1e-10):
    """Change of the drying time with the Newton tolerances, on the coarsest grid, over the finest difference of the ladder."""
    a = _transient(LEVELS[0], True, (), ())["time"]
    b = _transient(LEVELS[0], True, (), (("tol", tol), ("backward_tol", backward_tol)))["time"]
    return abs(b - a) / d_fine


def heat_capacity_cost(levels=FINE, **kw):
    """Transient over quasi-steady (IIb) drying time minus 1, both from 0.01 L to 0.99 L."""
    return transient(levels, **kw)["time"] / dry("IIb", 0.01, 0.99, **{k: x for k, x in kw.items() if k != "caps"})["time"] - 1


def limit_gap(levels=FINE, **kw):
    """Extrapolated drying time minus the collocation value, h."""
    return abs(transient(levels, **kw)["time"] - TIMES["tr_TC_wall_time_h"])


def steady_gap(kw_grid=None, h=0.5, levels=(40, 80)):
    """pymrm conductance from shelf to front at a fixed front, extrapolated, against the analytic wall solution."""
    a, b = (M.FrontFixedVial(M.replace(VIAL, **(kw_grid or {})), n).steady_conductance(h) for n in levels)
    return abs(M.richardson(a, b) / M.WallSolution(VIAL, h * VIAL.L).U_front[0] - 1)


print("cells per layer, steps in the ramp: drying time (h), highest front temperature (K)")
for n, row in zip(LEVELS, V):
    print(f"  {n:4d} {3 * n:4d}: {row[0]:.6f}  {row[1]:.5f}")
print("orders, time:", ORD[:, 0].round(2), "  highest temperature:", ORD[:, 1].round(2))
COST, GAP, SGAP, NOISE = heat_capacity_cost(), limit_gap(), steady_gap(), solver_noise()
clipII = dry("II", 0.01, 0.99)["time"]
say(f"""The order of the drying time is claimed; that of the highest temperature is printed only. The extrapolated time is {TR['time']:.6f} h, within 1e-4 h of the collocation
value (here {GAP:.0e} h). With the front held fixed at half height the same matrices, extrapolated, give the conductance from shelf to front of the analytic wall solution
within 1e-5 relative (here {SGAP:.0e}).

**Quasi-steady models.** The heat capacities cost little: the transient time is {100 * COST:.2f} % longer than that of model IIb over the same front range. So the quasi-steady model carries the
reasoning of this page. The paper finds its model II and the detailed model "almost coincident" (p. 20). Here they differ by {100 * abs(clipII / TR['time'] - 1):.2f} %
({clipII:.3f} and {TR['time']:.3f} h over the same front range): model II leaves out the heat through the dried layer, which makes drying longer, and the heat capacities, which makes it shorter.""")

# %% [markdown]
# ### Claims and break rows
#
# Each claim below has at least one defect that makes it fail. The thresholds were set after planning runs, with the values known. The bounds on the cut are the
# interval that the rounding of Table 3 allows.

# %%
OTHER = "CHOSEN after planning runs, values known"
claims.bound("c1_latent_gap", latent_gap(), max=1e-3, basis="chosen", note=OTHER)
for k in ("IIb_975", "IIb_15", "tr"):
    claims.bound(f"c2_cut_{k}", C[k], min=CUT_LO, max=CUT_HI, basis="chosen", note="interval that the rounding of Table 3 allows")
for k in ("II_975", "II_15"):
    claims.value(f"c2_cut_{k}", C[k], rtol=0.02)
claims.value("c2_cut_printed_radiation", RAD, rtol=0.02)
claims.value("c3_Kv_eq57", KV57, rtol=0.01, unit="W/m2/K")
claims.value("c3_glass_share", SHARE, rtol=0.05)
claims.value("c3_Kv_eq57_time_mean", KV57T, rtol=0.005, unit="W/m2/K")
claims.value("c4_estimate_gap_lg4", abs(product_gap(lg=4 * VIAL.lg)), rtol=0.05)
claims.bound("c5_both_min", BOTH.min(), min=0.05, basis="chosen", note=OTHER)
claims.value("c5_both_max", BOTH.max(), rtol=0.05)
claims.value("c6_Kwl_min", min(KWL), rtol=0.005, unit="W/m2/K")
claims.value("c6_Kwl_max", max(KWL), rtol=0.005, unit="W/m2/K")
claims.value("c6_time_wl_min", min(TWL), rtol=0.05)
claims.value("c6_time_wl_max", max(TWL), rtol=0.05)
claims.bound("c8_area_upper", UPPER, max=1.0, basis="chosen", note="the paper's vial")
claims.bound("c11_fig6_ratio_max", max(F8.max(), F7.max()), max=0.97, basis="chosen", note=OTHER)
claims.value("c12_fig7_gap_min", FIG7_GAP[0], rtol=0.05, unit="K")
claims.value("c12_fig7_gap_max", FIG7_GAP[1], rtol=0.05, unit="K")
claims.value("c13_shelf", SHELF["value"], rtol=0.003, unit="K")
claims.value("c13_pressure", SHELF["p"], rtol=0.05, unit="Pa")
claims.value("c13_case2_time", SHELF["time"], rtol=0.02, unit="h")
claims.bound("c13_case2_Tmax", abs(SHELF["Tmax"] - t3.Tmax_K[2]), max=0.1, basis="chosen", unit="K", note=OTHER)
claims.value("c13_I_time", SHELF["model_I"]["time"], rtol=0.02, unit="h")
claims.value("c13_equal_min", min(EQUAL), rtol=0.05)
claims.value("c13_equal_max", max(EQUAL), rtol=0.05)
claims.value("c9_short_min", 1 - max(ratios), rtol=0.05)
claims.value("c9_short_max", 1 - min(ratios), rtol=0.05)
claims.bound("c3_heat_balance", balance, max=1e-10, basis="identity", structural=True, note="all shelf heat reaches the front in the steady model")
claims.value("c4_product", PRODUCT, rtol=0.01, unit="W/m2/K")
claims.bound("c5_time_2025_min", min(long_), min=0.05, basis="chosen", note=OTHER)
claims.value("c5_time_2025_max", max(long_), rtol=0.05)
claims.bound("c6_time_heat", max(map(abs, heat_t)), max=0.01, basis="chosen", note=OTHER)
claims.value("c6_Kv_heat", KVHEAT, rtol=0.01, unit="W/m2/K")
claims.bound("c7_Tmax_heat_min", min(heat_T), min=0.2, basis="chosen", unit="K", note=OTHER)
claims.bound("c7_Tmax_heat_max", max(heat_T), max=0.8, basis="chosen", unit="K", note=OTHER)
claims.bound("c8_area_one", np.abs(ONE - 1).max(), max=0.02, basis="chosen", note=OTHER)
claims.count("c8_corners_outside", np.abs(COR - 1), 0.02, min_margin=0.01)
claims.value("c8_corner_min", COR.min(), rtol=0.01)
claims.value("c8_corner_max", COR.max(), rtol=0.01)
claims.count("c9_repairs", REP_GAP, half, min_margin=0.02, above=False)
claims.bound("c10_heat_capacity", COST, min=0.005, max=0.015, basis="chosen", note=OTHER)
claims.bound("c10_order_time", worst_order(ORD), min=1.8, max=2.4, basis="theory", note="the order farthest from the middle of the window")
claims.bound("c10_order_noise", NOISE, max=1e-3, basis="tolerance", note="effect of the Newton tolerance over the finest difference")
claims.bound("c10_limit_gap", GAP, max=1e-4, basis="chosen", unit="h", note=OTHER)
claims.bound("c10_steady_gap", SGAP, max=1e-5, basis="tolerance", note="two grids, extrapolated")


def coefficient_row(K, vs=None, **kw):
    """Claims 5 to 7 for another coefficient."""
    a = against_wall(K, **kw)
    t, T = [x[0] for x in a.values()], [x[1] for x in a.values()]
    return dict(c5_time_2025_min=min(t), c5_time_2025_max=max(t)) if vs == 5 else dict(c6_time_heat=max(map(abs, t)), c7_Tmax_heat_min=min(T), c7_Tmax_heat_max=max(T))


def cut_row(**kw):
    c = cuts(COARSE, **kw)
    return {f"c2_cut_{k}": c[k] for k in c}


def eq57_row(**kw):
    a, b = M.mean_coefficients(M.replace(VIAL, **kw))
    return dict(c3_Kv_eq57=a, c3_glass_share=1 - a / b, c6_Kv_heat=b)


def scan_row(power):
    one, cor = scan_ratios(power), corner_ratios(power)
    return dict(c8_area_one=np.abs(one - 1).max(), c8_corners_outside=int(np.sum(np.abs(cor - 1) > 0.02)), c8_corner_min=cor.min(), c8_corner_max=cor.max())


def order_row(**kw):
    return dict(c10_order_time=worst_order(ladder(LEVELS[:3], **kw)[1]))


def ratio_row(**kw):
    r = time_ratios(**kw)
    return dict(c9_short_min=1 - max(r), c9_short_max=1 - min(r))


def rec_row(**kw):
    q = reconcile(**kw)
    return dict(c13_shelf=q["value"], c13_pressure=q["p"], c13_case2_time=q["time"], c13_case2_Tmax=abs(q["Tmax"] - t3.Tmax_K[2]), c13_I_time=q["model_I"]["time"])


def wl_row(temperature):
    K, t = weight_loss_test(temperature)
    return dict(c6_Kwl_min=min(K), c6_Kwl_max=max(K), c6_time_wl_min=min(t), c6_time_wl_max=max(t))


v4 = M.replace(VIAL, lg=0.25)
ROWS = [
    ("vapour pressure with the last bracket as printed", lambda: dict(c1_latent_gap=latent_gap("printed"))),
    ("cases 1 and 2 of Table 3 taken for cases 3 and 4", lambda: dict(c2_cut_printed_radiation=printed_cut(1, 2)[0])),
    ("shelf coefficient of the ring x 0.9", lambda: cut_row(ring=0.9)),
    ("no shelf heat into the ring", lambda: {**cut_row(ring=0.0), **eq57_row(ring=0.0)}),
    ("glass conductivity x 4", lambda: eq57_row(lg=4 * VIAL.lg)),
    ("glass conductivity 0.25 W/m/K", lambda: dict(c4_product=v4.Kv * v4.area_ratio * v4.ice_share)),
    ("total-heat coefficient in place of 20.25", lambda: coefficient_row(KVHEAT, vs=5)),
    ("area rule in place of the total-heat coefficient", lambda: coefficient_row(KVAREA)),
    ("20.25 in place of the total-heat coefficient", lambda: coefficient_row(KV_PAPER)),
    ("coefficient 24 W/m2/K in place of the total-heat coefficient", lambda: coefficient_row(24.0)),
    ("radius ratio not squared in the area rule", lambda: scan_row(0.5)),
    ("shelf coefficient 10 % lower", lambda: ratio_row(Kv=0.9 * VIAL.Kv)),
    ("front temperature in place of the bottom temperature, weight loss", lambda: wl_row("T_front")),
    ("glass conductivity x 4, Eq. 57 on the transient run", lambda: dict(c3_Kv_eq57_time_mean=eq57_in_time(40, lg=4 * VIAL.lg)[0])),
    ("radius ratio not squared in the estimate of 20.25", lambda: dict(c4_estimate_gap_lg4=abs(product_gap(0.5, lg=4 * VIAL.lg)))),
    ("total-heat coefficient in place of Eq. 57, single changes", lambda: dict(c5_both_min=both_models(coefficient=1).min(), c5_both_max=both_models(coefficient=1).max())),
    ("sensitivity: glass x 4, fill 20 mm, Kv 60, radius 5 mm, wall 2 mm", lambda: dict(c8_area_upper=over_area_rule(lg=4 * VIAL.lg, L=20e-3, Kv=60.0, Ri=5e-3, d=2e-3))),
    ("sensitivity: shelf coefficient 15 % lower in the Fig. 6 runs", lambda: dict(c11_fig6_ratio_max=fig6_ratios(kv=0.85 * VIAL.Kv).max())),
    ("total-heat coefficient in place of 20.25 in the Fig. 7 gap", lambda: dict(c12_fig7_gap_min=fig7_gap(KVHEAT)[0], c12_fig7_gap_max=fig7_gap(KVHEAT)[1])),
    ("maximum temperature of case 1 taken 1 K higher", lambda: rec_row(case1=(t3.time_h[1], t3.Tmax_K[1] + 1))),
    ("printed shelf temperature in the wall model at the fitted pressure", lambda: dict(c13_case2_time=dry("IIb", p_c=SHELF["p"])["time"],
                                                                                     c13_case2_Tmax=abs(dry("IIb", p_c=SHELF["p"])["Tmax"] - t3.Tmax_K[2]))),
    ("total-heat coefficient in place of 20.25 at the fitted inputs", lambda: dict(zip(("c13_equal_min", "c13_equal_max"), (min(equal_inputs(KVHEAT)), max(equal_inputs(KVHEAT)))))),
    ("total-heat coefficient in place of 20.25 in model I of Fig. 7", lambda: dict(c13_I_time=dry("I", Kv=KVHEAT, p_c=SHELF["p"])["time"])),
    ("no shelf heat into the ring, in the test of single changes", lambda: dict(c9_repairs=sum(abs(q["time"] - t3.time_h[2]) < half for *_, q in repairs(ring=0.0)))),
    ("heat capacities x 0.1", lambda: dict(c10_heat_capacity=heat_capacity_cost(COARSE, caps=0.1))),
    ("backward Euler in place of BDF2", lambda: order_row(options=(("second_order", False),))),
    ("dried-layer heat left out of the front balance", lambda: dict(c10_limit_gap=limit_gap(COARSE, dry=0.0), c10_steady_gap=steady_gap(dict(dry=0.0)))),
    ("Newton stops early", lambda: dict(c10_order_noise=solver_noise(1e-3, 1e-3))),
]
claims.define_rows([r for r, _ in ROWS])
print(f"{'break row':64s} claim                        base        broken")
for label, fn in ROWS:
    for name, x in fn().items():
        caught = claims.breaks(label, name, x)
        pair = f"{claims[name]:.4g}  {x:.4g}"
        if name in ("c10_order_noise", "c10_steady_gap", "c10_limit_gap"):      # base value at the solver tolerance
            pair = f"(here {pair})"
        print(f"{label:64s} {name:26s} {pair}  {'caught' if caught else 'passes'}")

# %% [markdown]
# ## What pymrm adds
#
# pymrm supplies the operators of the transient model on two layers that meet at a moving front, and one Newton system for all temperatures and
# the front height, with its exact Jacobian. The quasi-steady model, which carries the reasoning of the page, uses scipy and a small linear system; its drying time
# is about 1 % shorter than that of the transient model. To the paper the page adds an estimate that explains the value 20.25, the heat that
# Eq. 57 leaves out, and the effect of that on time and temperature. That the wall shortens drying, why it does, and that the coefficient must be amplified
# are the paper's.

# %% [markdown]
# ## Reuse
#
# For another shielded vial, change the geometry in `Vial` and give three things of your own: $K_v$ **per outer area**, the resistance of the cake ($c_1$, $\kappa$) and the
# water vapour pressure in the chamber. The next cell does this for an outer diameter of 24 mm, a wall of 1.2 mm and a fill of 12 mm. The other inputs are those of the paper,
# as placeholders.

# %%
mine = dict(Ri=(24e-3 / 2) - 1.2e-3, d=1.2e-3, L=12e-3)
v = M.replace(VIAL, **mine)
w, tr = dry("IIb", **mine), transient(COARSE, **mine)
rows = [("wall model IIb", w), ("no wall, area rule", dry("I", **{**mine, "Kv": v.Kv * v.area_ratio})),
        ("no wall, coefficient of the total heat", dry("I", **{**mine, "Kv": M.mean_coefficients(v)[1]})),
        ("no wall, mean of Eq. 57", dry("I", **{**mine, "Kv": M.mean_coefficients(v)[0]})), ("no wall, $K_v$ not amplified", dry("I", **mine))]
say("\n".join(["| model | drying time, h | over the wall model | highest front temperature, K |", "|---|---|---|---|"]
              + [f"| {a} | {q['time']:.2f} | {q['time'] / w['time']:.3f} | {q['Tmax']:.2f} |" for a, q in rows]))
say(f"The transient model gives {tr['time']:.2f} h from 0.01 to 0.99 of the height; model IIb over the same range {dry('IIb', 0.01, 0.99, **mine)['time']:.2f} h.")

# %% [markdown]
# Not covered: vials at the edge of the shelf, radiation, sorbed water, and glass bottoms that do not touch the shelf evenly.
#
# **Related pages.** `B3.1` (shrinking core, a moving front with one chain of resistances), `J3.18` (a growing layer with a moving boundary), `J3.31` (shrinking
# cores in an electrode), `A4.4` (Knudsen and molecular diffusion in pores, the first term of the cake resistance), `D3.13` (a carrier that evaporates into the hydrogen it releases, in a fixed bed).

# %%
# Numbers of the opening, checked against the claims.
for text, name in (("12 %", "c3_glass_share"), ("7 %", "c5_time_2025_min"), ("9 %", "c5_time_2025_max"), ("22.8", "c6_Kv_heat"),
                   ("5 %", "c9_short_min"), ("12 %", "c9_short_max"), ("1", "c12_fig7_gap_max"), ("264.9", "c13_shelf"),
                   ("12.5", "c13_pressure"), ("9.3", "c13_case2_time"), ("7.5 %", "c13_equal_min"), ("8.7 %", "c13_equal_max")):
    claims.says(text, name)
claims.says("at most 1 %", "c6_time_heat")
print(f"run time so far (here {time.time() - T_START:.0f} s)")
claims.report();   # the semicolon keeps the notebook from echoing the payload

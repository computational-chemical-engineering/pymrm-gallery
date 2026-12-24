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
# title: "Hao, Heijnen and van Loosdrecht (2002): an anammox film, and the grid behind its best oxygen level"
# description: "A biofilm that turns ammonium into nitrogen gas, rebuilt from the printed rates and constants. The calculated oxygen level of highest nitrogen removal doubles from 0.7 to 1.5 mm of film on the paper's ten grid points. With the film surface resolved it rises by at most about a fifth, at the paper's standard load (1.23 g N per m2 of film per day) and density, with the printed constants or this page's fit of three of them."
# categories: [sec:J, struct:S4, struct:S5, struct:S7, tier:T1, data:tier6]
# date: 2026-12-24
# ---
#
# # Hao, Heijnen and van Loosdrecht (2002): an anammox film, and the grid behind its best oxygen level
#
# **Catalog ID:** `J4.13` · **Structures:** `S4`, `S5`, `S7` · **Tier:** T1
#
# A biofilm can turn the ammonium in waste water into nitrogen gas without organic carbon, provided that the dissolved oxygen in the
# water is neither too low nor too high. Hao, Heijnen and van Loosdrecht (2002) calculated that the oxygen level with the highest
# nitrogen removal rises from 0.6 to 1.2 g/m3 when the film grows from 0.7 to 1.5 mm. **Rebuilt here from the printed rates and
# constants, most of that rise comes from the ten grid points of the calculation: with small grid cells at the film surface, at the
# paper's standard density and load (1.23 g N per m2 of film per day) and without a liquid layer on the film, the best level lies between 0.3 and 0.4 g/m3 for both films.** On
# ten points oxygen has to diffuse through half a grid cell before any organism in the film can use it, and this loss grows with the
# thickness. This tests a calculation and gives no set point for a plant: before you use such a level, refine the grid at the film
# surface and include the stagnant liquid layer, which raises the level and which the paper draws (Fig. 1) without a thickness.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.7"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J4.13-hao-canon-biofilm"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_convflux_upwind, BlockLayout and
# newton; here the two checks. scipy (in model.py): the collocation route.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, observed_orders
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
D = {}  # claim name: value


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` from ``v`` or from the claims ``D``."""
    v = {**D, **v}
    display(Markdown(re.sub(r"<<([^<>:]+):?([^<>]*)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


# %% [markdown]
# ## Background
#
# One biofilm can turn ammonium into dinitrogen without organic carbon. Near the surface ammonium oxidisers make nitrite
# with oxygen; deeper, where the oxygen is gone, anammox organisms combine nitrite with ammonium to dinitrogen. Nitrite
# oxidisers compete with both. Too little oxygen leaves ammonium; too much feeds the nitrite oxidisers. So there is a
# best level of dissolved oxygen (DO) in the liquid.
#
# Hao, Heijnen and van Loosdrecht (2002) computed it with the biofilm compartment of the program AQUASIM, and varied
# affinity constants, film thickness, density and load. On the thickness they write that the simulations "demonstrate that the DO
# concentration level in the bulk liquid at which the maximum nitrogen removal occurs increases long with increasing
# biofilm thickness", and add that this "seems realistic because any anaerobic layer is easily formed in the thicker biofilm" (p. 273).
# On the grid it prints one sentence: "Ten grid points in the biofilm were selected for calculation in the specified
# compartment" (p. 269). The paper reports no test of that grid. This page makes one.
#
# That a coarse grid can mislead is textbook knowledge; `J4.10` traces a flux in the printed output of another biofilm
# program to its 15 nodes. Here a design quantity depends on the grid.

# %% [markdown]
# ## The published model
#
# **Rates (Table AII, p. 276).** Nine processes: growth, aerobic and anoxic respiration of ammonium oxidisers (NH),
# nitrite oxidisers (NO) and anammox organisms (AN). With $M(K,S)=S/(K+S)$ and $I(K,S)=K/(K+S)$:
#
# $$r_1=\mu_{NH}M(K_{O2}^{NH},O_2)M(K_{NH4}^{NH},NH_4)X_{NH},\quad r_4=\mu_{NO}M(K^*,O_2)M(K_{NO2}^{NO},NO_2)X_{NO},$$
# $$r_7=\mu_{AN}I(K_{O2}^{AN},O_2)M(K_{NO2}^{AN},NO_2)M(K_{NH4}^{AN},NH_4)X_{AN},$$
#
# aerobic respiration $b\,M(K_{O2},O_2)X$ and anoxic respiration $b\,\eta\,I(K_{O2},O_2)M(K_{NO3},NO_3)X$ for each
# organism. Table AII prints $K^*=K_{O2}^{NH}$; the text of pp. 270-271 treats $K_{O2}^{NO}$ as the constant of the nitrite oxidisers.
#
# **Stoichiometry (Table AI, p. 275).** Nine rows by nine components. Two entries are read as follows. The nitrate of
# anammox growth is printed "1/1/14"; the text of p. 268 gives 1/1.14, and only that closes the nitrogen balance of the row.
# The ammonium of the growth of ammonium oxidisers is printed without the minus sign between $1/Y_{NH}$ and $i_{NBM}$; the
# row closes with $-1/Y_{NH}-i_{NBM}$.
#
# **Film and liquid.** The paper names the program and prints no transport equations. This page uses, with
# $X_i=(1-\theta)\rho f_i$ and $\sum f_i=1$:
#
# $$\frac{\partial f_i}{\partial t}=-\frac{\partial (u f_i)}{\partial z}+\frac{r_{X,i}}{(1-\theta)\rho},\qquad
# \frac{\partial u}{\partial z}=\sum_i\frac{r_{X,i}}{(1-\theta)\rho},\quad u(0)=0,$$
# $$\theta\frac{\partial S_j}{\partial t}=\frac{\partial}{\partial z}\Big(\theta D_j\frac{\partial S_j}{\partial z}\Big)+r_{S,j},\qquad
# \frac{\partial S_j}{\partial z}(0)=0,\quad S_j(L)=S_{j,b},$$
# $$V\frac{dS_{j,b}}{dt}=Q(S_{j,in}-S_{j,b})-A\,\theta D_j\frac{\partial S_j}{\partial z}(L)+V r_{S,j}.$$
#
# The film keeps its thickness: what passes $z=L$ is detached. DO is set in the liquid. The run lasts 2,000 d (p. 269).
#
# **The grid.** On those ten points, read from Fig. 3 as the centres of eight equal cells and the two walls, the concentrations stand at the cell centres
# (section "The data" shows this from the kinks of Fig. 3). The outermost centre lies half a cell, $L/16$, below the surface. On that
# grid, exactly,
#
# $$DO = O_2(\text{outermost centre}) + \frac{J_{O2}\,L}{16\,\theta D_{O2}}. \qquad (1)$$

# %% [markdown]
# ## Parameters and assumptions
#
# The constants are those of Tables AIII, AIV and II and of p. 269, read from the page images. $K_{NO2}^{AN}$ stands
# in Table II and in the text of p. 271, not in Table AIII. The text gives $\mu_{AN}$ as 0.0027 per hour, 0.065 per day (p. 268), Table AIII 0.072, which is used.
#
# **Not printed, CHOSEN here** (the 12 pages were searched for each):
#
# - $K_{NO3}$ = 0.5 g N/m3;
# - no liquid layer. Fig. 1 draws one, no thickness is given;
# - detached organisms react in the liquid until they are washed out, and nitrogen gas stays dissolved, as Fig. 2 draws it;
# - $\theta D_j$ as the diffusivity per area of film;
# - first-order upwind for the solids, a start with equal thirds of the three organisms.
#
# Each is varied below. **Two sets of constants** are carried through the page: *as printed*, and *refitted*, in which three constants differ:
# $K^*=K_{O2}^{NO}$ = 2.2 g/m3, $b_{AN}$ = 0.0077 and $b_{NO}$ = 0.015 per day (Table AIII prints 0.003 and 0.06).

# %%
PAR = load_data("hao-2002-parameters.csv", page=PAGE).set_index("name")
FIELD = dict(thickness=("L", 1e-3), density=("rho", 1), porosity=("theta", 1), bulk_volume=("V", 1), surface=("A", 1), flow=("Q", 1))
P0, SETS = M.PRINTED, M.SETS
n_same = 0
for name, r in PAR.iterrows():  # the constants in model.py are the ones of the table
    if name.startswith("D_"):
        v = P0.D[["D_O2", "D_NH4", "D_NO2", "D_NO3", "D_N2"].index(name)]
    else:
        key, f = FIELD.get(name, (name, 1))
        v = getattr(P0, key) / f
    assert np.isclose(v, r.value, rtol=1e-12), name
    n_same += 1
print(f"{n_same} of {len(PAR)} printed constants are the ones in model.py")
print(PAR.to_string())

# %% [markdown]
# ## The data
#
# The authors compare their results with one laboratory reactor and two plants (Table III, p. 274), and of the plants they write that,
# "roughly speaking, the simulations can to a great extent fit on-site observations" (pp. 274-275). One plant runs at about 1.0 g/m3 with 1 to
# 2 mm of film, a design load of 2 g N/(m2 d) and 50 to 90 % removal. The table gives no optimum, no series in thickness and no liquid layer,
# so it cannot decide between the coarse and the resolved film. All data here are **digitised curves
# of the paper's own calculations**: Figs. 2, 4a to 4f and 7 (effluent against DO), Fig. 3 (profiles), Figs. 6 and 8 (the
# best DO). Fig. 5, a map of affinity constants at which anammox is lost, is not used.
#
# `film-cases.csv` and `film-scores.csv` are different: they are computed by this page's own model
# (`make_film_cases.py`) because the resolved films take too long for a notebook. One row is computed again below.

# %%
SC = load_data("hao-2002-do-scans.csv", page=PAGE, dtype={"figure": str})
TR = load_data("hao-2002-fig3-traces.csv", page=PAGE)
KINK = load_data("hao-2002-fig3-kinks.csv", page=PAGE).set_index(["panel", "z_um"]).O2_g_m3
OPT = load_data("hao-2002-optimum.csv", page=PAGE)
FC = load_data("film-cases.csv", page=PAGE, keep_default_na=False, na_values=[""])
FS = load_data("film-scores.csv", page=PAGE).set_index("name")
for f in ("hao-2002-do-scans.csv", "hao-2002-optimum.csv"):
    print(cite_data(load_meta(f, page=PAGE)))


def pick(study, set_, L=0.7, col="DO_g_m3", **sel):
    """The value of one row of film-cases.csv; the selection must be unique."""
    d = FC[(FC.study == study) & (FC["set"] == set_) & np.isclose(FC.L_mm, L)]
    for k, v in sel.items():
        d = d[d[k] == v]
    assert len(d) == 1, (study, set_, L, sel, len(d))
    return float(d.iloc[0][col])


def kinks(panel, shift=0.0):
    """Misfit of polylines through the points of candidate grids to an anammox curve of Fig. 3, g COD/m3."""
    t = TR[(TR.panel == panel) & (TR.curve == "X_AN")]
    c = lambda m: np.concatenate(([0], 700 / m * (np.arange(m) + 0.5) + shift, [700]))  # noqa: E731
    G = {f"{m} cells and 2 walls": c(m) for m in (7, 8, 9, 10)}
    G["10 equidistant points"] = np.linspace(0, 700, 10)
    return {k: M.polyline_misfit(t.z_um.to_numpy(float), t.value.to_numpy(float), g) for k, g in G.items()}


def kink_ratio(shift=0.0):
    """Best other grid over the 8 cells, the smaller of Figs. 3a and 3b."""
    out = []
    for panel in ("3a", "3b"):
        k = kinks(panel, shift)
        m8 = k.pop("8 cells and 2 walls")
        out.append(min(k.values()) / m8)
    return min(out)


KM = {p: kinks(p) for p in ("3a", "3b")}
print(f"{'points of the grid':<24}{'Fig. 3a':>9}{'Fig. 3b':>9}   rms misfit of a polyline, g COD/m3")
for k in KM["3a"]:
    print(f"{k:<24}{KM['3a'][k]:9.1f}{KM['3b'][k]:9.1f}")
D["kink_ratio"] = kink_ratio()
D["kink_3a"], D["kink_3b"] = (KM[p]["8 cells and 2 walls"] for p in ("3a", "3b"))
say("The curves of Fig. 3a and 3b are straight between points. A polyline with its kinks at the centres of **eight equal cells** and at the "
    "two walls fits them to <<kink_3a:.0f>> and <<kink_3b:.0f>> g COD/m3; the best other grid tried is at least <<kink_ratio:.1f>> times worse. This uses no model.")

# %% [markdown]
# ## PyMRM implementation
#
# `model.Film` holds the film cells and the liquid in one state of shape `(n + 1, 10)`: four solid fractions, five
# solutes and the displacement velocity, with a `BlockLayout` for the blocks. `construct_convflux_upwind` carries the solids,
# `construct_grad` and `construct_div` the solutes. Backward Euler with steps that grow to at most 40 d; each step is one `newton` solve
# of film and liquid together, with an exact Jacobian. A step that fails (a singular matrix included) is repeated at a third of its size.
#
# **The surface flux.** With a Dirichlet value at the surface, `construct_grad` uses the surface value and the last *two* cells, a
# second-order rule. The scheme that follows the paper's figures is the two-point rule over half a cell (section R2). So the operator is
# closed at the surface and the conductance $\theta D/(h/2)$ is placed between the last cell and the liquid. A liquid layer adds
# its resistance in series there.
#
# Grids: `("equal", 8)` is the paper's; `("thin", n)` has `n` cells in geometric progression with a thinnest cell of
# $10^{-4}/n$ m at the surface; `("split", 20)` keeps seven of the eight cells and divides only the outermost one.
#
# **Independent route.** `model.SteadyFilm` solves the steady film as a boundary value problem with scipy's collocation: no
# cells and no numerical mixing. It has no nitrite oxidisers and needs growth at the wall, so it holds at and below the
# optimum in films up to 0.85 mm.

# %%
E8, T50, T100 = ("equal", 8), ("thin", 50), ("thin", 100)


def jacobian_gap(other=None):
    """Jacobian against central differences at a disturbed state; ``other``: constants used for the residual only."""
    f = M.Film(P0, M.equal_faces(P0.L))
    g = M.Film(other or P0, M.equal_faces(P0.L))
    rng = np.random.default_rng(0)
    y = f.initial() * (1 + 0.1 * rng.random((9, 10)))
    y[:, M.U] = 0.1 * rng.normal(size=9)
    up = np.concatenate(([True], y[:-1, M.U] > 0))
    fun = lambda x: (g.residual(x, 0.9 * y, 1.0, up)[0], f.residual(x, 0.9 * y, 1.0, up)[1])  # noqa: E731
    return check_jacobian(fun, y)["max_rel_error"]


_t = time.time()
D["jacobian"] = jacobian_gap()
EX = M.SteadyFilm(P0, 0.36).at(0.36)  # the steady film without cells
f8, o8 = M.solve(replace(P0, DO=0.6), E8)
print("8 cells, DO 0.6:", {k: round(float(v), 4) for k, v in o8.items() if k in ("NH4", "NO2", "NO3", "N2", "JO2", "Oc")})
print(f"steps {f8.steps}, Newton iterations and rejected steps (here {f8.its}, {f8.rejected})")

# the best DO on the paper's grid, both sets of constants
CASES = {"L0.35": dict(L=0.35e-3), "L0.7": {}, "L1.0": dict(L=1e-3), "L1.5": dict(L=1.5e-3),
         "Q25": dict(Q=25.0), "Q100": dict(Q=100.0), "Q200": dict(Q=200.0), "design": dict(L=1e-3, Q=81.0)}


def coarse(p, name, grid=E8):
    """Optimum of a case on the paper's grid."""
    return M.optimum(replace(p, **CASES[name]), grid, hi=2.4, xatol=2e-4)


O8 = {(s, k): coarse(p, k) for s, p in SETS.items() for k in CASES}
TIMES["8 cells"] = time.time() - _t

# %%
# Check values from two other programs (numpy and scipy only), before the first claim
CV = dict(load_gN_m2_d=P0.Q * P0.NH4_in / P0.A, half_cell_um=P0.L / 16 * 1e6,
          o2_per_n2=(3.43 - P0.Y_NH) * (1 / P0.Y_AN + 1 / 1.14) * P0.Y_AN / 2)
CV.update({f"cell8_DO0.6_{k}": o8[k] for k in ("NH4", "NO2", "NO3", "N2", "Oc", "JO2")})
CV.update({f"exact_DO0.36_{k}": EX[k] for k in ("NH4", "NO2", "NO3", "N2", "JO2", "O2w", "G")})
for L in (0.35, 0.7, 0.85):
    CV[f"exact_opt_L{L}_DO"] = pick("collocation", "printed", L, kind="optimum")
    CV[f"exact_opt_L{L}_N2"] = pick("collocation", "printed", L, "N2", kind="optimum")
CV["exact_DO_invasion"] = pick("collocation", "printed", kind="invasion")
for k in CASES:
    CV[f"cell8_opt_{k}_DO"], CV[f"cell8_opt_{k}_N2"] = O8["printed", k]["DO"], O8["printed", k]["N2"]
for L in (0.7, 1.0, 1.5):
    CV[f"thin100_opt_L{L}_DO"] = pick("thickness", "printed", L, n=100)
    CV[f"refit_cell8_opt_L{L}_DO"] = O8["refitted", f"L{L}"]["DO"]
for L in (0.7, 1.5):
    CV[f"refit_thin100_opt_L{L}_DO"] = pick("thickness", "refitted", L, n=100)


def removal(set_, q, L=1.5):
    """Nitrogen removal (%) of the resolved film at a given DO, from the table of cases."""
    return pick("curve", set_, L, "N2", DO_g_m3=q) / P0.NH4_in * 100


CV["thin100_L1.5_DO1.19_Nremoval_pct"] = removal("printed", 1.19)
CV["thin100_L1.5_DO0.38_Nremoval_pct"] = removal("printed", 0.38)
CV["refit_thin100_L1.5_DO1.2_Nremoval_pct"] = removal("refitted", 1.2)
CV["refit_thin100_L1.5_DO0.38_Nremoval_pct"] = removal("refitted", 0.38)
for s, t in (("printed", ""), ("refitted", "refit_")):
    CV[f"{t}thin100_design_DO1.3_Nremoval_pct"] = pick("design", s, 1.0, "N2", kind="point") / P0.NH4_in * 100
CHECK = assert_check_values(CV, page=PAGE)

# %% [markdown]
# Which rows are independent of this page's scheme: `cell8_DO0.6_*` (the same 8 cells written as ordinary differential
# equations with their own right-hand side), and the `refit_*` and `*_Nremoval_pct` rows (another solver, on nodes instead of cells). The `cell8_opt_*` and
# `thin100_opt_*` rows come from a finite-volume program with the same scheme as this page: they guard the transcription only.
# The `exact_*` rows come from a collocation program with the same formulation as `SteadyFilm`.
#
# ## Results
#
# ### R1. The paper's calculation rebuilt, and three constants
#
# Every point of the eight figures with an oxygen axis is computed on eight cells.

# %%
_t = time.time()
SCORE = {s: M.figure_scores(p, SC) for s, p in SETS.items()}
XAN = {(s, f): M.anammox_rms(p, TR, f, q) for s, p in SETS.items() for f, q in (("3a", 0.6), ("3b", 2.0))}
TIMES["figures"] = time.time() - _t
for s in SETS:
    D[f"mean_{s}"] = float(np.mean(list(SCORE[s].values())))
    D[f"fig2_{s}"], D[f"fig4f_{s}"] = SCORE[s]["2"], SCORE[s]["4f"]
    D[f"xan3a_{s}"], D[f"xan3b_{s}"] = XAN[s, "3a"], XAN[s, "3b"]
print("rms difference with the digitised curves: g N/m3 (Figs. 2, 4, 7), g COD/m3 (anammox in Fig. 3a, 3b); 8 cells")
print(f"{'constants':<30}{'mean':>6} |" + "".join(f"{k:>6}" for k in M.FIGURES) + " |    3a    3b")
for s in SETS:
    print(f"{s + ' (computed here)':<30}{D[f'mean_{s}']:6.2f} |" + "".join(f"{v:6.2f}" for v in SCORE[s].values()) + f" |{XAN[s, '3a']:6.0f}{XAN[s, '3b']:6.0f}")
for n in ("K* = K_O2_NO", "b_AN 0.0077, b_NO 0.015", "b_AN 0.008", "refitted, b_NO 0.003", "refitted, b_NO 0.0075", "refitted, b_NO 0.06",
          "printed, no bulk reaction", "refitted, no bulk reaction"):
    r = FS.loc[n]
    print(f"{n:<30}{r['mean']:6.2f} |" + "".join(f"{r['fig' + k]:6.2f}" for k in M.FIGURES) + f" |{r.X_AN_3a:6.0f}{r.X_AN_3b:6.0f}")
GRID = {K: FS[FS.index.str.startswith(K + "; b_AN")]["mean"] for K in ("K_O2_NH", "K_O2_NO")}
D["grid_best_NH"], D["grid_best_NO"] = (float(GRID[K].min()) for K in GRID)
D["bNO_low"], D["bNO_mid"] = float(FS.loc["refitted, b_NO 0.003", "mean"]), float(FS.loc["refitted, b_NO 0.0075", "mean"])
D["xan3b_best"] = float(FS.loc[["refitted, b_NO 0.003", "refitted, b_NO 0.0075"], "X_AN_3b"].min())
say("With the constants as printed the mean difference is <<mean_printed:.1f>> g N/m3; Fig. 4f (<<fig4f_printed:.0f>>) and the anammox curve of Fig. 3a "
    "(<<xan3a_printed:.0f>> g COD/m3) are missed. With three constants changed it is <<mean_refitted:.1f>> g N/m3, and <<xan3a_refitted:.0f>> g COD/m3 in Fig. 3a.")
say("**A fit of three constants, not a statement about the authors' program.** Its values come from a coarse scan of this score, not from a minimisation: "
    "$b_{NO}$ is loose (0.003 and 0.0075 per day score <<bNO_low:.1f>> and <<bNO_mid:.1f>>), and Fig. 3b is still missed (<<xan3b_refitted:.0f>> g COD/m3; "
    "<<xan3b_best:.0f>> at the best of these $b_{NO}$). The change of $K^*$ is needed within the grid tried: over <<n:d>> pairs ($b_{AN}$ 0.003 to 0.012, $b_{NO}$ 0.003 to 0.12 per day) "
    "the best mean score is <<grid_best_NH:.1f>> with $K_{O2}^{NH}$ as Table AII prints and <<grid_best_NO:.1f>> with $K_{O2}^{NO}$. The entry in Table AII is "
    "possibly a misprint: the text calls $K_{O2}^{NO}$ the oxygen constant of the nitrite oxidisers (p. 273), and the rebuilt model follows the figures better with it.", n=len(GRID["K_O2_NH"]))

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
q = np.unique(np.concatenate((np.linspace(0.1, 1.0, 13), np.linspace(1.0, 2.2, 7))))
_t = time.time()
for a, (s, p) in zip(ax, SETS.items()):
    o = M.scan(p, E8, q)
    d = SC[SC.figure == "2"]
    for k, c in (("NH4", "C0"), ("NO2", "C2"), ("NO3", "C3"), ("N2", "k")):
        a.plot(q, [v[k] for v in o], c, lw=1.4, label=f"{k}, 8 cells")
        a.plot(d.DO_g_m3, d[f"{k}_gN_m3"], "o", color=c, ms=4, mfc="none")
    a.set(xlabel="DO in the liquid, g/m3", ylabel="effluent, g N/m3", title=f"Fig. 2, constants {'as printed' if s == 'printed' else s}")
ax[0].legend(fontsize=7)
t = TR[(TR.panel == "3a") & (TR.curve == "X_AN")]
ax[2].plot(t.z_um, t.value / 1e3, ".", color="0.6", ms=4, label="Fig. 3a (digitised)")
for s, p in SETS.items():
    z, v = M.drawn_profile(M.solve(replace(p, DO=0.6), E8)[0])
    ax[2].plot(z * 1e6, v / 1e3, "o-", ms=3, lw=1.2, label=f"8 cells, {s}")
ax[2].set(xlabel="distance from the wall, µm", ylabel="anammox organisms, kg COD/m3", title="Fig. 3a, DO 0.6 g/m3")
ax[2].legend(fontsize=7)
plt.tight_layout()
plt.show()
TIMES["figures"] += time.time() - _t

# %% [markdown]
# Circles: digitised. The kinks of the grey curve in Fig. 3a are the cell centres.
#
# ### R2. Which scheme: the oxygen flux of Fig. 3
#
# Ten points alone do not fix the scheme, and the scheme decides the optimum (table below). The paper's own figures point to one of them.
# Table AI gives the oxygen that the organisms need to turn the influent into the effluent of Fig. 2; the profiles of Fig. 3c and 3d give the oxygen that enters
# the film, once a rule for the surface flux is chosen. The rule must not deliver more than is needed.

# %%
EFF = {0.6: (1.81, 4.3, 70.08), 2.0: (0.65, 68.92, 8.90)}  # NO2, NO3, N2; NO3 at DO 0.6 is the "4.3" of the text (p. 269)
for q_, (n2, n3, g) in EFF.items():  # the other five values are the rows of the digitised Fig. 2
    r = SC[(SC.figure == "2") & np.isclose(SC.DO_g_m3, q_)].iloc[0]
    assert (n2, g) == (r.NO2_gN_m3, r.N2_gN_m3) and (np.isnan(r.NO3_gN_m3) or n3 == r.NO3_gN_m3)
RULES = ("half a cell", "half a cell, no porosity", "three points", "whole cell")
NEED = {q_: M.oxygen_need(P0, *e) for q_, e in EFF.items()}
FLUX = {(rule, q_): M.surface_flux(P0, q_, KINK[pan, 656.25], KINK[pan, 568.75], rule) for rule in RULES for q_, pan in ((0.6, "3c"), (2.0, "3d"))}


def flux_test(rule):
    """Largest excess over the upper need, and largest shortfall below the lower need, over the two panels."""
    return (max(FLUX[rule, q_] / NEED[q_][1] - 1 for q_ in EFF), max(1 - FLUX[rule, q_] / NEED[q_][0] for q_ in EFF))


print("oxygen, g/(m2 d)                    DO 0.6         DO 2.0")
print(f"{'need (growth only, all decayed)':<34}" + "".join(f"{a:6.2f} to {b:.2f}" for a, b in NEED.values()))
for rule in RULES:
    print(f"{rule:<34}{FLUX[rule, 0.6]:6.2f}{FLUX[rule, 2.0]:15.2f}")
D["flux_excess"], D["flux_short"] = flux_test("half a cell")
line = np.polyfit(*TR[(TR.panel == "3c") & (TR.z_um > 656)][["z_um", "value"]].to_numpy(float).T, 1)
D["o2_at_surface"] = float(np.polyval(line, 700))
D["layer_max_um"] = 0.02 * P0.D[0] / FLUX["half a cell", 0.6] * 1e6
D["layer28_drop"] = FLUX["half a cell", 0.6] * 28e-6 / P0.D[0]
print("\nbest DO (g/m3) on other schemes with about ten points          printed         refitted")
for nm, g, n in (("8 cells, half a cell at the surface", None, 8), ("8 cells, three-point surface flux", "three-point", 8),
                 ("10 cells, half a cell at the surface", "equal", 10), ("10 points, one reacting ON the surface", "points", 10),
                 ("10 points, surface one not reacting", "nodes", 10), ("8 cosine-spaced cells", "cosine", 8)):
    v = [O8[s, f"L{L}"]["DO"] if g is None else pick("scheme", s, L, grid=g, n=n) for s in SETS for L in (0.7, 1.5)]
    print(f"{nm:<42} 0.7 and 1.5 mm: {v[0]:7.3f}{v[1]:7.3f}{v[2]:10.3f}{v[3]:7.3f}")
D["points_07"], D["points_15"] = (pick("scheme", "printed", L, grid="points", n=10) for L in (0.7, 1.5))
say("The two-point rule over half a cell stays within the need and falls at most <<x:.0f>> % short of its lower end; the three-point rule and the flux without porosity exceed it at both levels, the rule over a "
    "whole cell gives about half. What is short may be used in the liquid by detached organisms, which take <<a:.2f>> and <<b:.2f>> g/(m2 d) in the model with printed constants. Fig. 3 is the 0.7 mm run; "
    "that the other thicknesses used the same ten points is the plain reading of p. 269, the only place that names a grid, and Fig. 6 supports it.",
    x=np.ceil(100 * D["flux_short"]), **{k: P0.V / P0.A * -float(f.local(f.y)[0][M.O2, -1] + (M.stoichiometry(f.p).T @ M.process_rates(f.p, *(f.y[-1, :3] * f.p.X), *f.y[-1, 4:8]))[M.O2])
                                           for k, f in (("a", M.solve(replace(P0, DO=0.6), E8)[0]), ("b", M.solve(replace(P0, DO=2.0), E8)[0]))})
say("The scheme matters: with ten equidistant points of which the last one reacts on the surface, the best DO *falls* with thickness, from <<points_07:.2f>> to <<points_15:.2f>> g/m3.")
for g, n in (("nodes", 10), ("cosine", 8)):
    D[f"{g}_07"], D[f"{g}_15"] = (pick("scheme", "printed", L, grid=g, n=n) for L in (0.7, 1.5))
    D[f"{g}_ratio"] = D[f"{g}_15"] / D[f"{g}_07"]
say("Two more readings of ten points (printed constants) show that the rise follows the distance from the surface to the outermost point that has a balance. Ten equidistant points on which the surface point carries the value of the "
    "liquid and does not react (distance L/9) give <<nodes_07:.2f>> and <<nodes_15:.2f>> g/m3, a factor <<nodes_ratio:.2f>>. Eight cosine-spaced cells (distance <<a:.3f>> L) give <<cos_07:.2f>> and <<cos_15:.2f>>, a factor <<cos_ratio:.2f>>. "
    "The eight equal cells (L/16) give a factor <<ratio8_printed:.2f>>.", a=(1 - np.cos(np.pi / 8)) / 4, cos_07=D["cosine_07"], cos_15=D["cosine_15"], cos_ratio=D["cosine_ratio"],
    ratio8_printed=O8["printed", "L1.5"]["DO"] / O8["printed", "L0.7"]["DO"])

# %% [markdown]
# ### R3. The best oxygen level against film thickness
#
# The optimum is the DO of the largest N2 in the effluent: nine log-spaced levels must show one maximum, then a bounded search. The resolved optima are read from the table;
# those of the 0.7 and 1.5 mm films are tested here on 100 cells.

# %%
_t = time.time()
LS, LF = (0.35, 0.7, 1.0, 1.5), (0.35, 0.7, 0.85, 1.0, 1.5)
ENDS = [(s, L) for s in SETS for L in (0.7, 1.5)]


def is_top(s, L, off=0.05, shift=1.0):
    """N2 on 100 cells at the tabulated optimum minus N2 at 5 % less and 5 % more DO, the smaller difference."""
    x, p = shift * pick("thickness", s, L, n=100), replace(SETS[s], L=L * 1e-3)
    a, b, c = (o["N2"] for o in M.scan(p, T100, (x * (1 - off), x, x * (1 + off))))
    return min(b - a, b - c)


TOP = {k: is_top(*k) for k in ENDS}
row = FC[(FC.study == "curve") & (FC["set"] == "printed") & (FC.L_mm == 1.5) & (FC.DO_g_m3 == 1.2)].iloc[0].to_dict()
D["row_again"] = abs(M.case_row(row)["N2"] / row["N2"] - 1)
TIMES["resolved"] = time.time() - _t
PAPER = OPT[OPT.figure == 6].set_index("thickness_mm").DO_opt_g_m3

print("best DO, g/m3           " + "".join(f"{L:>8} mm" for L in LF) + "    1.5/0.7")
print(f"{'paper, Fig. 6':<24}" + "".join(f"{PAPER[L]:11.2f}" if L in PAPER.index else f"{'':>11}" for L in LF) + f"{PAPER[1.5] / PAPER[0.7]:11.2f}")
for s in SETS:
    print(s)
    T = {"8 cells": {L: O8[s, f"L{L}"]["DO"] for L in LS}}
    for n in (16, 32, 64):
        T[f"{n} equal cells"] = {L: pick("equal cells", s, L, n=n) for L in (0.7, 1.5)}
    T["outer cell divided"] = {L: pick("outer cell divided", s, L) for L in LS}
    T["thin cells, n = 50"] = {L: pick("thickness", s, L, n=50) for L in (0.7, 1.5)}
    T["thin cells, n = 100"] = {L: pick("thickness", s, L, n=100) for L in LF}
    T["thin cells, n = 200"] = {L: pick("thickness", s, L, n=200) for L in (0.7, 1.0, 1.5)}
    T["no cells (collocation)"] = {L: pick("collocation", s, L, kind="optimum") for L in ((0.35, 0.7, 0.85) if s == "printed" else (0.7,))}
    for k, v in T.items():
        line = "".join(f"{v[L]:11.3f}" if L in v else f"{'':>11}" for L in LF) + (f"{v[1.5] / v[0.7]:11.2f}" if 1.5 in v else "")
        print(f"  {k:<22}" + line)
for s in SETS:
    for L in LS:
        D[f"do8_{L}_{s}"] = O8[s, f"L{L}"]["DO"]
    for L in (0.7, 1.5):
        D[f"do200_{L}_{s}"] = pick("thickness", s, L, n=200)
    D[f"do100_0.35_{s}"] = pick("thickness", s, 0.35, n=100)
    D[f"do100_0.7_{s}"] = pick("thickness", s, 0.7, n=100)
    D[f"ratio8_{s}"] = O8[s, "L1.5"]["DO"] / O8[s, "L0.7"]["DO"]
    D[f"ratio200_{s}"] = D[f"do200_1.5_{s}"] / D[f"do200_0.7_{s}"]
    D[f"split_ratio_{s}"] = pick("outer cell divided", s, 1.5) / pick("outer cell divided", s, 0.7)


def rise_share(s, study="thickness", n=100):
    """Rise of the best DO from 0.7 to 1.5 mm on a grid of the table, over the rise on 8 cells."""
    return (pick(study, s, 1.5, n=n) - pick(study, s, 0.7, n=n)) / (O8[s, "L1.5"]["DO"] - O8[s, "L0.7"]["DO"])


for s in SETS:
    D[f"rise_{s}"], D[f"split_rise_{s}"] = rise_share(s), rise_share(s, "outer cell divided", 20)
D["fig6_gap_printed"], D["fig6_gap_refitted"] = (max(abs(O8[s, f"L{L}"]["DO"] / PAPER[L] - 1) for L in LS) for s in SETS)
D["tops"], D["tops_margin"] = sum(v > 0 for v in TOP.values()), min(TOP.values())

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, s in zip(ax, SETS):
    a.plot(PAPER.index, PAPER, "ks", ms=8, mfc="none", label="paper, Fig. 6 (digitised)")
    a.plot(LS, [O8[s, f"L{L}"]["DO"] for L in LS], "C3o-", label="8 equal cells")
    a.plot(LS, [pick("outer cell divided", s, L) for L in LS], "C1^--", label="only the outermost cell divided")
    a.plot(LF, [pick("thickness", s, L, n=100) for L in LF], "C0o-", label="resolved, 100 thin cells")
    c = FC[(FC.study == "collocation") & (FC["set"] == s) & (FC.kind == "optimum")]
    a.plot(c.L_mm, c.DO_g_m3, "kx", ms=8, label="no cells (collocation)")
    a.set(xlabel="film thickness, mm", title=f"constants {'as printed' if s == 'printed' else 'refitted'}", ylim=(0, 1.35))
ax[0].set_ylabel("best DO in the liquid, g/m3")
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
D["oc_min"], D["oc_max"] = (f(O8["printed", k]["Oc"] for k in CASES) for f in (min, max))
D["oc_min_refitted"], D["oc_max_refitted"] = (f(O8["refitted", k]["Oc"] for k in CASES) for f in (min, max))
drop = {(s, k): O8[s, k]["JO2"] * replace(P0, **CASES[k]).L / 16 / P0.D_film[0] for s, k in O8}
D["eq1_gap"] = max(abs(O8[k]["DO"] - O8[k]["Oc"] - drop[k]) for k in O8)
print("best DO on 8 cells = O2 in the outermost centre + drop over half a cell (printed constants), g/m3")
for k in CASES:
    print(f"  {k:<7}{O8['printed', k]['DO']:8.3f} ={O8['printed', k]['Oc']:7.3f} +{drop['printed', k]:7.3f}")


def used_within(share, f):
    """Depth (um) below the surface within which ``share`` of the oxygen flux is used."""
    J = f.p.D_film[0] * np.diff(f.y[:-1, M.O2]) / np.diff(f.x_c)
    J = np.concatenate(([0], J, [f.flux_into_film[0] @ f.y.ravel()]))
    level = (1 - share) * J[-1]
    k = np.flatnonzero(J < level)[-1]  # the outermost face with less than that flux
    return (f.p.L - np.interp(level, J[k:k + 2], f.x_f[k:k + 2])) * 1e6


TOPS = {(s, L): M.solve(replace(SETS[s], L=L * 1e-3, DO=pick("thickness", s, L, n=100)), T100)[0] for s, L in ENDS}
D["half_used_um"] = max(used_within(0.5, f) for f in TOPS.values())
say("**On the paper's grid** the rebuilt model gives the four levels of Fig. 6 within <<a:.1f>> % (printed constants) and <<b:.1f>> % (refitted). All four levels of Fig. 6 are multiples of 0.1, so each is "
    "taken as an optimum to ±0.05 g/m3 only. From 0.7 to 1.5 mm the level rises by a factor <<ratio8_printed:.2f>> and <<ratio8_refitted:.2f>>.", a=100 * D["fig6_gap_printed"], b=100 * D["fig6_gap_refitted"])
D["settle_printed"] = max(abs(pick("thickness", "printed", L, n=200) - pick("thickness", "printed", L, n=100)) for L in (0.7, 1.0, 1.5))
flat = [pick("flat top", "refitted", 1.5, "N2", DO_g_m3=q) / P0.NH4_in * 100 for q in (0.355, 0.365, 0.375, 0.385)]
D["flat_span"] = max(flat) - min(flat)
_res = [D[f"do200_{L}_{s}"] for s in SETS for L in (0.7, 1.5)]
D["resolved_min"], D["resolved_max"] = min(_res), max(_res)
D["rem_best_07"], D["rem_best_15"] = (pick("thickness", "printed", L, "N2", n=200) / P0.NH4_in * 100 for L in (0.7, 1.5))
say("**On the resolved grid** the factor is <<ratio200_printed:.2f>> and <<ratio200_refitted:.2f>> (200 cells), and the rise in g/m3 is <<a:.0f>> % and <<b:.0f>> % of that on 8 cells (100 cells). With the printed constants the levels are settled to about <<settle_printed:.3f>> g/m3 between 100 and 200 cells, although the maximum of the 1.5 mm film is flat there too: from 0.36 to 0.42 g/m3 its nitrogen removal differs by <<flat_printed:.1f>> points (100 cells). With the refitted ones the maximum of the thick films is flat and is found to about 0.01 g/m3: "
    "on 200 cells the nitrogen removal of the 1.5 mm film differs by <<flat_span:.1f>> points between four levels from 0.355 to 0.385 g/m3. Thickness is not without effect: from 0.35 to 0.7 mm the "
    "resolved level rises too, from <<do100_0.35_printed:.3f>> to <<do100_0.7_printed:.3f>> g/m3 with the printed constants, and more nitrogen is removed. And the grid does not make the whole level at 0.7 mm: resolved, it is about a third lower with the printed "
    "constants and about half as high with the refitted ones.", a=100 * D["rise_printed"], b=100 * D["rise_refitted"],
    flat_printed=np.ptp([pick("curve", "printed", 1.5, "N2", DO_g_m3=q) for q in (0.36, 0.38, 0.40, 0.42)]) / P0.NH4_in * 100)
say("**The cause.** By Eq. 1 the best DO on 8 cells is the oxygen in the outermost centre, which stays between <<oc_min:.2f>> and <<oc_max:.2f>> g/m3 over the eight cases with printed constants (<<oc_min_refitted:.2f>> to <<oc_max_refitted:.2f>> refitted), plus the drop "
    "over half a cell, which grows with the thickness. In the resolved films of 0.7 and 1.5 mm half of the oxygen is used within <<u:.0f>> µm of the surface; the half cell is <<c:.0f>> and <<d:.0f>> µm. Dividing only the outermost cell, with the other seven unchanged, "
    "leaves <<e:.0f>> % of the rise (printed constants); with the refitted ones the level then falls with thickness.", u=np.ceil(D["half_used_um"]), c=0.7e3 / 16, d=1.5e3 / 16, e=100 * D["split_rise_printed"])
assert D["split_rise_refitted"] < 0  # the sentence above says that the refitted level falls
say("The paper finds that \"a biofilm thicker than 0.7 mm doesn't further increase the modelled nitrogen removal\" (p. 273). At this load, 1.23 g N/(m2 d), the resolved films agree: <<rem_best_07:.0f>> % at 0.7 mm and <<rem_best_15:.0f>> % at 1.5 mm, "
    "each at its best level (printed constants, 200 cells).")

# %% [markdown]
# **Why the resolved level stops rising.** At the wall $u=0$, so by the first film equation an organism persists there only if it grows at the rate
# $G=du/dz$ of the film. Where $G$ reaches zero, a steady film below that depth is inert: the inerts have no sink. A deeper film is
# then the same film on an inert layer, and the effluent no longer depends on $L$. This holds for these equations ($f_{XI}>0$, nothing re-attaches), and the page tests it by long runs in the Validation.
#
# ### R4. What the level costs in nitrogen removal, and the design point

# %%
for s in SETS:
    D[f"rem_12_{s}"], D[f"rem_038_{s}"] = removal(s, 1.2), removal(s, 0.38)
    D[f"rem_share_{s}"] = removal(s, 1.2) / (100 * pick("thickness", s, 1.5, "N2", n=100) / P0.NH4_in)
    D[f"design8_DO_{s}"], D[f"design8_N_{s}"], D[f"design8_NH4_{s}"] = (O8[s, "design"][k] for k in ("DO", "N_removal", "NH4_removal"))
    D[f"design_DO_{s}"] = pick("design", s, 1.0, kind="optimum", layer_um=0.0, n=100)
    D[f"design_N_{s}"] = pick("design", s, 1.0, "N2", kind="optimum", layer_um=0.0, n=100) / P0.NH4_in * 100
    D[f"design13_N_{s}"] = pick("design", s, 1.0, "N2", kind="point") / P0.NH4_in * 100
    D[f"design_layer60_{s}"] = pick("design", s, 1.0, kind="optimum", layer_um=60.0)
D["rem_07_06"] = removal("printed", 0.6, 0.7)
D["design200_DO_refitted"] = pick("design", "refitted", 1.0, kind="optimum", layer_um=0.0, n=200)
D["design200_N_refitted"] = pick("design", "refitted", 1.0, "N2", kind="optimum", layer_um=0.0, n=200) / P0.NH4_in * 100
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
q = np.geomspace(0.2, 1.8, 12)
_t = time.time()
for a, L in zip(ax, (0.7, 1.5)):
    for s, c in (("printed", "C0"), ("refitted", "C2")):
        d = FC[(FC.study == "curve") & (FC["set"] == s) & (FC.L_mm == L)].sort_values("DO_g_m3")
        a.plot(d.DO_g_m3, d.N2 / P0.NH4_in * 100, c + "o-", ms=3, label=f"resolved, {s}")
        a.plot(q, [o["N_removal"] for o in M.scan(replace(SETS[s], L=L * 1e-3), E8, q)], c + "--", label=f"8 cells, {s}")
    a.axvline(PAPER[L], color="k", lw=0.8, ls=":", label="best DO in Fig. 6")
    a.set(xlabel="DO in the liquid, g/m3", title=f"film of {L} mm")
ax[0].set_ylabel("nitrogen removed, %")
ax[0].legend(fontsize=7)
plt.tight_layout()
plt.show()
TIMES["figures"] += time.time() - _t
say("The removal depends strongly on the level. A resolved film of 1.5 mm without a liquid layer at 1.2 g/m3, the paper's best level for it, removes <<rem_12_printed:.0f>> % of the nitrogen (refitted <<rem_12_refitted:.0f>> %), against <<rem_038_printed:.0f>> % (<<rem_038_refitted:.0f>> %) at 0.38 g/m3. "
    "The film of 0.7 mm at 0.6 g/m3 removes <<rem_07_06:.0f>> % (printed constants). This compares levels inside the model and gives no set point for a plant.")
say("**The design point** of the Abstract and Conclusions is a load of 2 g N/(m2 d), 1.3 g/m3 and at least 1 mm, with 94 % of the ammonium and 82 % of the nitrogen removed. The 8 cells return it: optimum <<design8_DO_printed:.2f>> g/m3 with "
    "<<design8_NH4_printed:.1f>> and <<design8_N_printed:.1f>> %. The resolved 1 mm film removes <<design13_N_printed:.0f>> % of the nitrogen at 1.3 g/m3 (refitted <<design13_N_refitted:.0f>> %), and <<design_N_printed:.0f>> % at its own best level of <<design_DO_printed:.2f>> g/m3 "
    "(refitted: about <<design200_N_refitted:.0f>> % at about <<design200_DO_refitted:.1f>> g/m3 on 200 cells, <<design_N_refitted:.0f>> % on 100 cells). So the largest removal is <<short_lo:.0f>> to <<short_hi:.0f>> points below the paper's 82 %, at less than half of its oxygen level. A liquid layer of 60 µm would put the best level at <<design_layer60_printed:.2f>> g/m3 (<<design_layer60_refitted:.2f>>), about the paper's value. "
    "This is not advice on the DO of a plant.", short_lo=82 - max(D["design_N_printed"], D["design200_N_refitted"]), short_hi=82 - min(D["design_N_printed"], D["design200_N_refitted"]))

# %% [markdown]
# ### R5. The load
#
# The paper also finds that a higher load needs more oxygen (Fig. 8, 0.7 mm). That trend is not made by the grid; its size is changed.

# %%
P8 = OPT[OPT.figure == 8].set_index("flow_m3_d")
QS = (25, 50, 100, 200)
best8 = lambda s, Q: O8[s, "L0.7" if Q == 50 else f"Q{Q}"]  # noqa: E731
bestR = lambda s, Q, col="DO_g_m3": pick("thickness", s, 0.7, col, n=100) if Q == 50 else pick("load", s, 0.7, col, Q_m3_d=float(Q))  # noqa: E731
print("best DO, g/m3 (nitrogen removed, %)" + "".join(f"{f'Q = {Q} m3/d':>17}" for Q in QS))
print(f"{'paper, Fig. 8':<35}" + "".join(f"{P8.DO_opt_g_m3[Q]:9.2f} ({P8.N_removal_pct[Q]:4.1f})" for Q in QS))
for s in SETS:
    print(f"{'8 cells, ' + s:<35}" + "".join(f"{best8(s, Q)['DO']:9.3f} ({best8(s, Q)['N_removal']:4.1f})" for Q in QS))
    print(f"{'resolved, ' + s:<35}" + "".join(f"{bestR(s, Q):9.3f} ({bestR(s, Q, 'N2') / P0.NH4_in * 100:4.1f})" for Q in QS))
    D[f"load_ratio_{s}"], D[f"load_ratio8_{s}"] = bestR(s, 200) / bestR(s, 25), best8(s, 200)["DO"] / best8(s, 25)["DO"]
    D[f"load_rise_{s}"] = (bestR(s, 200) - bestR(s, 25)) / (best8(s, 200)["DO"] - best8(s, 25)["DO"])
    D[f"fig8_gap_{s}"] = max(abs(best8(s, Q)["DO"] / P8.DO_opt_g_m3[Q] - 1) for Q in QS)
    D[f"fig8_N_gap_{s}"] = max(abs(best8(s, Q)["N_removal"] - P8.N_removal_pct[Q]) for Q in QS)
say("From 25 to 200 m3/d the resolved level rises by a factor <<load_ratio_printed:.1f>> (printed) and <<load_ratio_refitted:.1f>> (refitted); the rise in g/m3 is <<a:.0f>> % and <<b:.0f>> % of that on 8 cells. Fig. 8 was not used in the fit: on 8 cells the refitted set follows its four "
    "levels within <<c:.0f>> % and the nitrogen removal within <<fig8_N_gap_refitted:.1f>> points, the printed set within <<d:.0f>> % and <<fig8_N_gap_printed:.1f>> points.", a=100 * D["load_rise_printed"], b=100 * D["load_rise_refitted"],
    c=np.ceil(100 * D["fig8_gap_refitted"]), d=np.ceil(100 * D["fig8_gap_printed"]))
# thickness at two higher loads: the design load (81 m3/d) and the highest of Fig. 8 (200 m3/d)
HIGH = "thickness at a high load"
high8 = {(s, L, Q): M.optimum(replace(SETS[s], L=L * 1e-3, Q=Q), E8, hi=hi) for s, L, Q, hi in
         (("printed", 0.7, 81.0, 3.2), ("printed", 1.5, 81.0, 3.2), ("printed", 1.5, 200.0, 6.0), ("refitted", 1.5, 200.0, 6.0))}
D["design_07"], D["design_15"] = (pick(HIGH, "printed", L, Q_m3_d=81.0) for L in (0.7, 1.5))
D["high_07"], D["high_15"] = bestR("printed", 200), pick(HIGH, "printed", 1.5, Q_m3_d=200.0, n=200)
D["high_15_refitted"] = pick(HIGH, "refitted", 1.5, Q_m3_d=200.0, n=200)
D["high_ratio"], D["high_ratio_refitted"] = D["high_15"] / D["high_07"], D["high_15_refitted"] / bestR("refitted", 200)
D["high_N_07"], D["high_N_15"] = bestR("printed", 200, "N2") / P0.NH4_in * 100, pick(HIGH, "printed", 1.5, "N2", Q_m3_d=200.0, n=200) / P0.NH4_in * 100
D["high_share"] = max((D["design_15"] - D["design_07"]) / (high8["printed", 1.5, 81.0]["DO"] - high8["printed", 0.7, 81.0]["DO"]),
                      (D["high_15"] - D["high_07"]) / (high8["printed", 1.5, 200.0]["DO"] - best8("printed", 200)["DO"]))
say("**Thickness at a higher load.** Where the film of 0.7 mm is too thin for its load, the best level rises with thickness on the resolved grid as well: from <<design_07:.2f>> to <<design_15:.2f>> g/m3 between 0.7 and 1.5 mm at the design load of 2 g N/(m2 d), and from "
    "<<high_07:.2f>> to <<high_15:.2f>> g/m3 at 4.94 g N/(m2 d), the highest load of Fig. 8 (printed constants, no liquid layer; refitted at 4.94: <<a:.2f>> to about <<high_15_refitted:.1f>>, a factor <<high_ratio_refitted:.1f>>; the second level is <<high_15_refitted:.2f>> g/m3 on 200 cells and <<g:.2f>> on 100). The thick film then also removes more nitrogen, <<high_N_15:.0f>> % against <<high_N_07:.0f>> % at 4.94. "
    "The paper infers this for the removal: \"a higher ammonium surface load needs a thicker biofilm to achieve the maximum nitrogen removal\" (p. 273). On 8 cells the levels are <<b:.2f>> and <<c:.2f>> g/m3 at the design load and <<d:.2f>> and <<e:.2f>> at the highest, "
    "so with the printed constants at most <<f:.0f>> % of that rise is left on the resolved grid.", a=bestR("refitted", 200), g=pick(HIGH, "refitted", 1.5, Q_m3_d=200.0, n=100), b=high8["printed", 0.7, 81.0]["DO"], c=high8["printed", 1.5, 81.0]["DO"], d=best8("printed", 200)["DO"], e=high8["printed", 1.5, 200.0]["DO"], f=np.ceil(100 * D["high_share"]))

# %% [markdown]
# ### R6. What else could make the rise: other constants, and a liquid layer

# %%
READ = {"printed": pick("thickness", "printed", 1.5, n=100) / pick("thickness", "printed", 0.7, n=100),
        "refitted": pick("thickness", "refitted", 1.5, n=100) / pick("thickness", "refitted", 0.7, n=100)}
for c in ("bulk=False", "growth_NO=K_O2_NO", "flux_factor=1.0", "K_NO3=0.05", "K_NO3=5.0", "mu_AN=0.065", "b_AN=0.008"):
    READ[c] = pick("reading", "printed", 1.5, change=c) / pick("reading", "printed", 0.7, change=c)
ALSO = {}
for s in SETS:
    ALSO[f"20,000 d, {s}"] = pick("time", s, 1.5) / pick("time", s, 0.7)
    for k in M.STARTS:
        ALSO[f"start with {k}, {s}"] = pick("start", s, 1.5, change=f"start={k}") / pick("start", s, 0.7, change=f"start={k}")
    for v in ("rho=25000.0", "rho=100000.0"):
        ALSO[f"{v}, {s}"] = pick("density", s, 1.5, change=v) / pick("density", s, 0.7, change=v)
print("best DO at 1.5 mm over that at 0.7 mm, 100 thin cells")
for k, v in {**READ, **ALSO}.items():
    print(f"  {k:<34}{v:6.2f}")
D["read_min"], D["read_max"] = min(READ.values()), max(READ.values())
DR = FC[FC.study == "random draw"].pivot(index=["change", "layer_um"], columns="L_mm", values=["DO_g_m3", "N2"]).dropna()
ratio = DR["DO_g_m3"][1.5] / DR["DO_g_m3"][0.7]
D["draws"], D["draw_max"] = len(ratio), float(ratio.max())
n_draws = FC[FC.study == "random draw"].change.nunique()
D["draw_N2_of_max"] = float(DR["N2"][0.7][ratio.idxmax()])
D["density_half"] = ALSO["rho=25000.0, printed"]
D["also_max"] = float(max(ALSO.values()))
D["density_half_N2"] = pick("density", "printed", 0.7, "N2", change="rho=25000.0")
print(f"\n{len(ratio)} of {n_draws} random draws have an interior optimum at both thicknesses; ratio, and N2 of the 0.7 mm film (g N/m3):")
print("  " + "  ".join(f"{a:.2f} ({b:.0f})" for a, b in sorted(zip(ratio, DR["N2"][0.7]))))
LAY = {(s, d): pick("layer", s, 1.5, layer_um=d) / pick("layer", s, 0.7, layer_um=d) for s in SETS for d in (20.0, 44.0, 80.0)}
D["layer44_printed"], D["layer44_refitted"] = LAY["printed", 44.0], LAY["refitted", 44.0]
D["layer_grows"] = pick("layer grows with film", "printed", 1.5) / pick("layer grows with film", "printed", 0.7)
print("\na liquid layer of one thickness, ratio 1.5/0.7 mm: " + ", ".join(f"{d:.0f} um {s} {v:.2f}" for (s, d), v in LAY.items()))
PER = {L: pick("layer per run", "printed", L) for L in LS}
PER_UM = {L: pick("layer per run", "printed", L, "layer_um") for L in LS}
print("a layer chosen per run (printed): " + ", ".join(f"{L} mm behind {PER_UM[L]:.0f} um {PER[L]:.3f}" for L in LS))
D["per_run_gap"] = max(abs(PER[L] / PAPER[L] - 1) for L in LS)
RL = {k: FS.loc[k] for k in ("printed, resolved, layer 28 um", "refitted, resolved, layer 28 um")}
D["layer28_score_printed"], D["layer28_score_refitted"] = (float(v["mean"]) for v in RL.values())
D["not_steady"] = abs(pick("curve", "printed", 1.5, "N2", DO_g_m3=0.36) / pick("long time", "printed", 1.5, "N2") - 1)
D["heavy8"] = M.optimum(replace(P0, rho=100000.0), E8, hi=2.4, xatol=2e-4)["DO"] / O8["printed", "L0.7"]["DO"] - 1
D["heavy_resolved"] = pick("density", "printed", 0.7, change="rho=100000.0") / pick("thickness", "printed", 0.7, n=100) - 1
say("**Constants.** With the two sets and seven single changes the resolved ratio is <<read_min:.2f>> to <<read_max:.2f>>. Time (20,000 d) and start (four films of nearly one kind) are in the table. Thickness matters again where the 0.7 mm film is too thin for the load: at half the density the ratio "
    "is <<density_half:.2f>> (printed), and that film makes <<density_half_N2:.0f>> g N/m3 of N2 where the paper has 70. A high load does the same (R5). Of <<n:d>> random draws of eleven inputs, the bulk reaction and a layer up to 40 µm, <<draws:d>> have an optimum at both thicknesses (scanned from 0.05 g/m3); the largest ratio is <<draw_max:.2f>>, "
    "in a draw with <<draw_N2_of_max:.0f>> g N/m3 at 0.7 mm. At the standard load, in none of these cases (the two sets, the seven single changes, these draws, and the changes of time, start and density) does the resolved ratio reach the 2.0 of Fig. 6.", n=n_draws)
say("A film of 1.5 mm (printed constants) is not steady at the wall after 2,000 d: at 0.36 g/m3 its N2 is within <<a:.1f>> % of the value after 202,000 d. Twice the density raises the best level of the 0.7 mm film by 5 to 15 % on 8 cells (here <<b:.1f>> %) and moves it by <<c:.0f>> % resolved "
    "(printed constants); the paper finds \"almost no influence on the process performance\" (pp. 273-274).", a=100 * D["not_steady"], b=100 * D["heavy8"], c=100 * D["heavy_resolved"])
say("**One liquid layer for all films** raises both levels alike: behind 44 µm to <<a:.2f>> and <<b:.2f>> g/m3 for 0.7 and 1.5 mm (refitted <<c:.2f>> and <<d:.2f>>), so the ratio is <<layer44_printed:.2f>> (refitted <<layer44_refitted:.2f>>). **A layer chosen for each run** can reproduce Fig. 6: 10, 28, 50 and 105 µm bring the resolved film within <<p:.0f>> % of its four levels. "
    "For the 0.7 mm film Fig. 3c speaks against it; no profile is printed for the other films. Its oxygen line runs straight to <<o2_at_surface:.2f>> g/m3 at the surface, the DO of the liquid; a layer of 28 µm would lower that by <<layer28_drop:.2f>> g/m3, and the reading error of 0.02 allows about <<layer_max_um:.0f>> µm. "
    "And at 0.7 mm the resolved film behind 28 µm has, with constants not refitted behind the layer, a mean score of <<layer28_score_printed:.1f>> and <<layer28_score_refitted:.1f>> g N/m3 on the eight figures, against <<mean_printed:.1f>> and <<mean_refitted:.1f>> on 8 cells.", p=np.ceil(100 * D["per_run_gap"]),
    **{k: pick("layer", s, L, kind="optimum", layer_um=44.0) for k, s, L in (("a", "printed", 0.7), ("b", "printed", 1.5), ("c", "refitted", 0.7), ("d", "refitted", 1.5))})

# %% [markdown]
# ## Validation
#
# **Against a route without cells.** At 0.7 mm and 0.36 g/m3 the finite volumes on 50, 100 and 200 thin cells are compared with the collocation solution (an exact reference up to
# its tolerance), and the limit from 50 and 100 cells with the same solution. The orders against the reference and the
# self-convergence orders from the three grids are both printed.

# %%
_t = time.time()
KEYS = ("N2", "NH4", "NO2", "NO3", "JO2")
P36 = replace(P0, DO=0.36)


def ladder(p, thin=None, ns=(50, 100, 200)):
    """Outputs on refined thin-cell grids; ``thin`` fixes the thinnest cell instead of refining it."""
    return np.array([[M.solve(p, ("thin", n) if thin is None else ("thin", n, thin))[1][k] for k in KEYS] for n in ns])


def orders(V):
    """Orders against the collocation solution (2 by 5) and from the three levels alone (5)."""
    e = np.abs(V - [EX[k] for k in KEYS])
    with np.errstate(all="ignore"):
        return np.log2(e[:-1] / e[1:]), np.array([observed_orders(lambda n, j=j: V[(50, 100, 200).index(n), j], (50, 100, 200))["orders"][0] for j in range(5)])


def limit_gaps(V):
    """Relative gap of the limit from 50 and 100 cells to the collocation solution."""
    return {k: abs((2 * V[1, j] - V[0, j]) / EX[k] - 1) for j, k in enumerate(KEYS)}


V = ladder(P36)
ORD, SELF = orders(V)
GAPS = limit_gaps(V)
print(f"{'':6}{'n = 50':>10}{'100':>10}{'200':>10}{'no cells':>10}{'orders against it':>22}{'self-order':>12}{'limit gap':>11}")
for j, k in enumerate(KEYS):
    print(f"{k:<6}" + "".join(f"{v:10.4f}" for v in V[:, j]) + f"{EX[k]:10.4f}{ORD[0, j]:14.3f}{ORD[1, j]:8.3f}{SELF[j]:12.3f}{GAPS[k]:11.1e}")
D.update({f"gap_{k}": GAPS[k] for k in ("N2", "NH4", "JO2")})
order_gap = lambda O: float(np.abs(O - 0.95).max())  # noqa: E731  the window 0.8 to 1.1 as a distance from its middle
D["order_gap"], D["order_min"], D["order_max"] = order_gap(ORD), ORD.min(), ORD.max()
D["self_min"], D["self_max"] = SELF.min(), SELF.max()


def march_gap(tol=1e-9, dt_max=40.0, n=100):
    """Change of N2 on ``n`` cells when the Newton tolerance or the largest step is changed."""
    f = M.Film(P36, M.thin_faces(P36.L, n))
    f.march(tol=tol, dt_max=dt_max)
    return abs(f.outputs()["N2"] - M.solve(P36, ("thin", n))[1]["N2"])


D["order_floor"] = abs(V[2, 0] - EX["N2"]) / march_gap()
D["step_gap"] = march_gap(tol=1e-7, dt_max=20.0) / EX["N2"]
D["cell8_gap"] = max(abs(CHECK[k]) for k in CHECK if k.startswith("cell8_DO0.6"))
COL = {(s, L): pick("collocation", s, L, kind="optimum") for s, L in (("printed", 0.35), ("printed", 0.7), ("printed", 0.85), ("refitted", 0.7))}
D["opt_gap"] = max(abs(pick("thickness", s, L, n=100) / v - 1) for (s, L), v in COL.items())
LONG = {L: pick("long time", "printed", L, "N2") for L in (0.7, 0.85, 1.0, 1.5)}
D["long_spread"] = np.ptp([LONG[L] for L in (0.85, 1.0, 1.5)])
D["closure"] = M.nitrogen_closure(P0)


def reactor_balance(p):
    """Nitrogen in minus nitrogen out (dissolved and in washed-out organisms), over nitrogen in; 8 cells, 2,000 d."""
    y = M.solve(p, E8)[0].y[-1]
    return abs(y[M.NH4:M.U].sum() + p.X * (p.i_NBM * y[:3].sum() + p.i_NXI * y[3]) - p.NH4_in) / p.NH4_in


D["balance"] = reactor_balance(replace(P0, DO=0.6))
TIMES["validation"] = time.time() - _t
print("\nN2 after 202,000 d at DO 0.36, g N/m3: " + ", ".join(f"{L} mm {v:.3f}" for L, v in LONG.items()))
say("- **Orders.** Against the collocation solution the ten orders lie between <<order_min:.2f>> and <<order_max:.2f>>, first order as upwinding gives; the self-convergence orders lie between <<self_min:.2f>> and <<self_max:.2f>>. The limit from 50 and 100 cells is within <<a:.1e>> (N2), "
    "<<b:.1e>> (NH4) and <<c:.1e>> (O2 flux) of it.\n"
    "- **Solver and steps.** The error on 200 cells is more than 1000 times the effect of the Newton tolerance (here <<order_floor:.0e>>); halving the largest time step moves N2 by less than 1e-5 of its value (here <<step_gap:.0e>>).\n"
    "- **8 cells.** The six values at 0.6 g/m3 agree with the separate stiff integration to <<cell8_gap:.1e>>.\n"
    "- **Optima.** On 100 cells the best DO at 0.35, 0.7 and 0.85 mm (printed) and 0.7 mm (refitted) is within <<d:.1f>> % of the collocation. For 1.0 and 1.5 mm that route has no steady growth at the wall; there refinement to 200 cells is the check and, for the refitted 1.5 mm film, the 100-cell optimum of the separate solver on nodes (`refit_thin100_opt_L1.5_DO`).\n"
    "- **Depth.** After 202,000 d at 0.36 g/m3 N2 differs by <<long_spread:.3f>> g N/m3 between films of 0.85, 1.0 and 1.5 mm (printed constants; the refitted film needs steps of about 10 d all the way and was not run that long).\n"
    "- **Identities**, which hold by construction and test the coding only: each row of Table AI closes in nitrogen (below 1e-12, here <<closure:.0e>>); Eq. 1 on the 8 cells (below 1e-9 g/m3, here <<eq1_gap:.0e>>); the Jacobian against differences (below 1e-6, here <<jacobian:.0e>>). "
    "The nitrogen balance of the reactor closes to <<balance:.0e>> at 2,000 d.", a=GAPS["N2"], b=GAPS["NH4"], c=GAPS["JO2"], d=100 * D["opt_gap"])

# %% [markdown]
# ### Claims and break table
#
# The windows marked *planned* were set before this page was written, by an author who knew the values of another calculation of the same model; they guard against a change and are
# no blind test. The claims on Figs. 2, 6 and 8 judge a rebuild of a calculation, not a model of nature. Each row of the table changes one thing in the model, the grid or the
# comparison and shows which claims then fail.

# %%
say("Two planned windows hold for the printed set only: the oxygen in the outermost centre (0.07 to 0.12 g/m3; refitted up to <<oc_max_refitted:.3f>>) and the ratio behind one liquid layer (below 1.1; refitted <<layer44_refitted:.2f>>).")

# %%
V_ = lambda r=0.01: dict(rtol=r)  # noqa: E731
PL = dict(basis="chosen", note="planned window, set with the values known")
SPEC = [  # name, kind, options
    ("kink_ratio", "bound", dict(min=3.0, basis="chosen", note="DIGITISED; misfit of the best other grid over that of 8 cells")),
    ("closure", "bound", dict(max=1e-12, basis="identity", note="C1, rows of Table AI as read")),
    ("cell8_gap", "bound", dict(max=5e-4, **PL)),
    ("gap_N2", "bound", dict(max=1e-3, **PL)), ("gap_NH4", "bound", dict(max=1e-2, **PL)), ("gap_JO2", "bound", dict(max=2e-3, **PL)),
    ("order_gap", "bound", dict(max=0.15, basis="theory", note="all orders in 0.8 to 1.1, as a distance from 0.95; planned window")),
    ("order_floor", "bound", dict(min=1e3, basis="tolerance", note="error on 200 cells over the effect of the Newton tolerance")),
    ("step_gap", "bound", dict(max=1e-5, basis="tolerance", note="largest step 20 d instead of 40 d")),
    ("jacobian", "bound", dict(max=1e-6, basis="tolerance", note="exact Jacobian against central differences")),
    ("balance", "bound", dict(max=1e-4, basis="tolerance", note="reactor not quite steady at 2,000 d")),
    ("eq1_gap", "bound", dict(max=1e-9, basis="identity", note="Eq. 1 on the 8 cells")),
    ("fig6_gap_printed", "bound", dict(max=0.10, **PL)), ("fig6_gap_refitted", "bound", dict(max=0.10, **PL)),
    ("design8_DO_printed", "bound", dict(min=1.2, max=1.4, **PL)), ("design8_N_printed", "bound", dict(min=81, max=83, **PL)),
    ("design8_NH4_printed", "bound", dict(min=93, max=95, **PL)),
    ("ratio8_printed", "bound", dict(min=1.9, max=2.2, **PL)), ("ratio8_refitted", "bound", dict(min=1.9, max=2.2, **PL)),
    ("read_min", "bound", dict(min=0.9, max=1.3, **PL)), ("read_max", "bound", dict(min=0.9, max=1.3, **PL)),
    ("ratio200_printed", "value", V_()), ("ratio200_refitted", "value", V_()),
    ("rise_printed", "bound", dict(max=0.2, **PL)), ("rise_refitted", "bound", dict(max=0.2, **PL)),
    ("split_rise_printed", "value", V_(0.03)), ("split_rise_refitted", "value", V_(0.03)),
    ("oc_min", "bound", dict(min=0.07, max=0.12, **PL)), ("oc_max", "bound", dict(min=0.07, max=0.12, **PL)),
    ("oc_min_refitted", "value", V_()), ("oc_max_refitted", "value", V_()),
    ("opt_gap", "bound", dict(max=0.02, **PL)),
    ("tops", "exact", dict(margin=float(np.floor(10 * D["tops_margin"]) / 10), min_margin=1e-3, note="of 4 tabulated optima, tested at 5 % less and more DO on 100 cells")),
    ("row_again", "bound", dict(max=1e-5, basis="tolerance", note="one row of film-cases.csv computed again")),
    ("load_ratio_printed", "bound", dict(min=2.3, max=2.9, **PL)), ("load_ratio_refitted", "bound", dict(min=2.3, max=2.9, **PL)),
    ("load_rise_printed", "value", V_()), ("load_rise_refitted", "value", V_()),
    ("layer44_printed", "bound", dict(max=1.1, **PL)), ("layer44_refitted", "value", V_()),
    ("per_run_gap", "value", V_(0.05)),
    ("long_spread", "bound", dict(max=0.05, **PL)),
    ("fig2_printed", "bound", dict(max=4.0, **PL)), ("fig2_refitted", "value", V_()),
    ("flux_excess", "bound", dict(max=0.0, **PL)), ("flux_short", "bound", dict(max=0.15, **PL)),
    ("o2_at_surface", "value", V_(0.005)), ("layer_max_um", "value", V_()), ("layer28_drop", "value", V_()),
    ("rem_share_printed", "bound", dict(max=0.35, **PL)), ("rem_share_refitted", "bound", dict(max=0.35, **PL)),
    ("rem_07_06", "value", V_()),
    ("xan3a_refitted", "bound", dict(max=300, **PL)), ("fig8_gap_refitted", "bound", dict(max=0.07, **PL)),
    ("fig8_gap_printed", "value", V_()), ("fig8_N_gap_printed", "value", V_()), ("fig8_N_gap_refitted", "value", V_()),
    ("xan3a_printed", "value", V_()), ("xan3b_refitted", "value", V_()),
    ("mean_printed", "value", V_()), ("mean_refitted", "value", V_()), ("fig4f_printed", "value", V_()),
    ("grid_best_NH", "value", V_()), ("grid_best_NO", "value", V_()),
    ("points_07", "value", V_()), ("points_15", "value", V_()),
    ("nodes_ratio", "value", V_()), ("cosine_ratio", "value", V_()), ("nodes_07", "value", V_()), ("nodes_15", "value", V_()), ("cosine_07", "value", V_()), ("cosine_15", "value", V_()),
    ("settle_printed", "bound", dict(max=0.003, basis="chosen", note="optima between 100 and 200 cells, set with the values known")),
    ("flat_span", "bound", dict(max=1.0, basis="chosen", note="N removal over 0.355 to 0.385 g/m3, set with the values known")),
    ("resolved_min", "bound", dict(min=0.3, basis="chosen", note="range stated in the opening")), ("resolved_max", "bound", dict(max=0.4, basis="chosen", note="range stated in the opening")),
    ("rem_best_07", "value", V_()), ("rem_best_15", "value", V_()), ("also_max", "bound", dict(max=1.9, basis="chosen", note="below the ratio 2.0 of Fig. 6 with its reading error")),
    ("design200_DO_refitted", "value", V_()), ("design200_N_refitted", "value", V_()),
    ("half_used_um", "value", V_()),
    *((k, "value", V_()) for k in ("design_07", "design_15", "high_07", "high_15", "high_ratio", "high_15_refitted", "high_ratio_refitted", "high_N_07", "high_N_15", "high_share")),
    ("density_half", "value", V_()), ("density_half_N2", "value", V_()),
    ("draws", "exact", dict(note="random draws with an interior optimum at both thicknesses")),
    ("draw_max", "bound", dict(max=1.9, basis="chosen", note="below the ratio 2.0 of Fig. 6 with its reading error")), ("draw_N2_of_max", "value", V_()),
    ("not_steady", "value", V_(0.05)), ("heavy8", "bound", dict(min=0.05, max=0.15, basis="chosen", note="set with the value known")), ("heavy_resolved", "value", V_(0.03)),
    ("layer28_score_printed", "value", V_()), ("layer28_score_refitted", "value", V_()),
]
for s in SETS:
    SPEC += [(f"do8_{L}_{s}", "value", V_(0.005)) for L in LS]
    SPEC += [(f"do200_{L}_{s}", "value", V_()) for L in (0.7, 1.5)] + [(f"do100_{L}_{s}", "value", V_()) for L in (0.35, 0.7)]
    SPEC += [(f"{k}_{s}", "value", V_()) for k in ("rem_12", "rem_038", "design_DO", "design_N", "design13_N", "design_layer60")]
LIVE = {f"{k}_{s}" for s in SETS for k in ("load_rise", "split_rise", "oc_min", "oc_max", *(f"do8_{L}" for L in LS))}  # from a search in this run
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D[name]), **opt)  # the margin is floored: its later digits depend on the machine
    else:
        x = float(D[name])
        claims.value(name, round(x, 3) if name in LIVE else x, **opt) if kind == "value" else claims.bound(name, x, **opt)
for text, name in (("0.3", "resolved_min"), ("0.4", "resolved_max")):
    claims.says(text, name)  # the numbers of the opening

# %%
_t = time.time()
S2 = tuple(SETS)
OTHER = dict(zip(S2, S2[::-1]))
WORSE = replace(P0, flux_factor=1.0)  # porosity left out of the diffusion in the film
L_max = float(ratio.idxmax()[1])
DRAW = dict(study="random draw", set="printed", change=ratio.idxmax()[0], Q_m3_d=50.0, layer_um=L_max, T_d=2000.0, kind="optimum", grid="equal", n=8, hi=3.2)


def swapped():
    """Every claim of one set of constants takes the value of the other."""
    out = {}
    for name, _, _ in SPEC:
        for s in S2:
            twin = name[:-len(s)] + OTHER[s]
            if name.endswith(s) and twin in D:
                out[name] = D[twin]
    return out


def no_porosity():
    V1 = ladder(replace(P36, flux_factor=1.0))
    O, S = orders(V1)
    g = limit_gaps(V1)
    o = M.solve(replace(WORSE, DO=0.6), E8)[1]
    return dict(cell8_gap=max(abs(o[k] / o8[k] - 1) for k in ("NH4", "NO2", "NO3", "N2", "Oc", "JO2")), order_gap=order_gap(O), order_min=O.min(),
                order_max=O.max(), self_min=S.min(), self_max=S.max(), **{f"gap_{k}": g[k] for k in ("N2", "NH4", "JO2")})


def thick_cell():
    O, S = orders(ladder(P36, thin=2e-5))
    return dict(order_gap=order_gap(O), order_min=O.min(), order_max=O.max(), self_min=S.min(), self_max=S.max())


def resolved_for_coarse():
    """The resolved film where the page compares the paper's grid."""
    out = {}
    for s in S2:
        do = {L: pick("thickness", s, L, n=100) for L in LS}
        r = FS.loc[f"{s}, resolved"]
        out.update({f"do8_{L}_{s}": do[L] for L in LS})
        out.update({f"fig6_gap_{s}": max(abs(do[L] / PAPER[L] - 1) for L in LS), f"ratio8_{s}": do[1.5] / do[0.7], f"mean_{s}": r["mean"],
                    f"fig2_{s}": r.fig2, f"fig8_gap_{s}": max(abs(bestR(s, Q) / P8.DO_opt_g_m3[Q] - 1) for Q in QS),
                    f"xan3a_{s}": r.X_AN_3a, f"xan3b_{s}": r.X_AN_3b,
                    f"fig8_N_gap_{s}": max(abs(bestR(s, Q, "N2") / P0.NH4_in * 100 - P8.N_removal_pct[Q]) for Q in QS)})
    out.update(design8_DO_printed=D["design_DO_printed"], design8_N_printed=D["design_N_printed"], fig4f_printed=FS.loc["printed, resolved", "fig4f"],
               design8_NH4_printed=100 * (1 - pick("design", "printed", 1.0, "NH4", kind="optimum", layer_um=0.0) / P0.NH4_in))
    return out


def coarse_for_resolved():
    """The paper's grid where the page uses a resolved film."""
    out = {}
    for s, p in SETS.items():
        do = {L: O8[s, f"L{L}"]["DO"] for L in LS}
        N = lambda L, q, Q=50.0: M.solve(replace(p, L=L * 1e-3, DO=q, Q=Q), E8)[1]["N_removal"]  # noqa: E731
        lay = {(L, d, Q): M.optimum(replace(p, L=L * 1e-3, layer=d * 1e-6, Q=Q), E8, hi=3.2)["DO"] for L, d, Q in ((0.7, 44, 50.0), (1.5, 44, 50.0), (1.0, 60, 81.0))}
        out.update({f"do200_{L}_{s}": do[L] for L in (0.7, 1.5)})
        out.update({f"do100_{L}_{s}": do[L] for L in (0.35, 0.7)})
        out.update({f"ratio200_{s}": do[1.5] / do[0.7], f"rise_{s}": 1.0, f"split_rise_{s}": 1.0, f"load_ratio_{s}": D[f"load_ratio8_{s}"], f"load_rise_{s}": 1.0,
                    f"rem_12_{s}": N(1.5, 1.2), f"rem_038_{s}": N(1.5, 0.38), f"rem_share_{s}": N(1.5, 1.2) / O8[s, "L1.5"]["N_removal"],
                    f"design_DO_{s}": O8[s, "design"]["DO"], f"design_N_{s}": O8[s, "design"]["N_removal"], f"design13_N_{s}": N(1.0, 1.3, 81.0),
                    f"layer44_{s}": lay[1.5, 44, 50.0] / lay[0.7, 44, 50.0], f"design_layer60_{s}": lay[1.0, 60, 81.0]})
    N8 = lambda L, q: M.solve(replace(SETS["refitted"], L=L * 1e-3, DO=q), E8)[1]["N_removal"]  # noqa: E731
    H = {k: v["DO"] for k, v in high8.items()}
    out.update(design_07=H["printed", 0.7, 81.0], design_15=H["printed", 1.5, 81.0], high_07=best8("printed", 200)["DO"], high_15=H["printed", 1.5, 200.0], high_15_refitted=H["refitted", 1.5, 200.0],
               high_ratio=H["printed", 1.5, 200.0] / best8("printed", 200)["DO"], high_ratio_refitted=H["refitted", 1.5, 200.0] / best8("refitted", 200)["DO"],
               high_N_07=best8("printed", 200)["N_removal"], high_N_15=high8["printed", 1.5, 200.0]["N_removal"], high_share=1.0)
    out.update(settle_printed=max(abs(O8["printed", f"L{L}"]["DO"] - pick("thickness", "printed", L, n=200)) for L in (0.7, 1.0, 1.5)),
               resolved_min=min(O8[s, f"L{L}"]["DO"] for s in S2 for L in (0.7, 1.5)), resolved_max=max(O8[s, f"L{L}"]["DO"] for s in S2 for L in (0.7, 1.5)),
               rem_best_07=O8["printed", "L0.7"]["N_removal"], rem_best_15=O8["printed", "L1.5"]["N_removal"], also_max=D["ratio8_printed"],
               design200_DO_refitted=O8["refitted", "design"]["DO"], design200_N_refitted=O8["refitted", "design"]["N_removal"],
               flat_span=abs(N8(1.5, 0.385) - N8(1.5, 0.355)))
    out.update(read_min=min(D["ratio8_printed"], D["ratio8_refitted"]), read_max=max(D["ratio8_printed"], D["ratio8_refitted"]),
               rem_07_06=M.solve(replace(P0, DO=0.6), E8)[1]["N_removal"], opt_gap=max(abs(O8[s, f"L{L}"]["DO"] / v - 1) for (s, L), v in COL.items() if L != 0.85))
    a, b = (M.case_row(dict(DRAW, L_mm=L)) for L in (1.5, 0.7))
    return dict(out, draw_max=a["DO_g_m3"] / b["DO_g_m3"], draw_N2_of_max=b["N2"])


def oxygen_tolerant():
    """Anammox less sensitive to oxygen: K_O2^AN 0.1 instead of 0.01 g/m3."""
    out = {}
    for s, t in (("printed", ""), ("refitted", "_refitted")):
        v = [coarse(replace(SETS[s], K_O2_AN=0.1), k)["Oc"] for k in ("L0.35", "L0.7")]
        out.update({f"oc_min{t}": min(v), f"oc_max{t}": max(v)})
    return out


def other_bno():
    v = FS.loc["refitted, b_NO 0.06"]
    return dict(bNO_low=v["mean"], bNO_mid=v["mean"], xan3b_best=v.X_AN_3b, xan3b_refitted=v.X_AN_3b, mean_refitted=v["mean"])


def dark_panel():
    """Fig. 3d (DO 2.0) read where the page reads Fig. 3c."""
    ln = np.polyfit(*TR[(TR.panel == "3d") & (TR.z_um > 656)][["z_um", "value"]].to_numpy(float).T, 1)
    J = FLUX["half a cell", 2.0]
    return dict(o2_at_surface=float(np.polyval(ln, 700)), layer_max_um=0.02 * P0.D[0] / J * 1e6, layer28_drop=J * 28e-6 / P0.D[0])


def shifted_kinks():
    return dict(kink_ratio=kink_ratio(20.0), kink_3a=kinks("3a", 20.0)["8 cells and 2 walls"], kink_3b=kinks("3b", 20.0)["8 cells and 2 walls"])


def short_run():
    """N2 of the 1.5 mm film after 500 d instead of 2,000 d."""
    return dict(not_steady=abs(M.solve(replace(P0, L=1.5e-3, DO=0.36), T50, T=500.0)[1]["N2"] / LONG[1.5] - 1))


def split_for_coarse():
    return {f"ratio8_{s}": D[f"split_ratio_{s}"] for s in S2}


def loose_solver():
    f = M.Film(replace(P0, DO=0.6), M.equal_faces(P0.L))
    y = f.march(T=5.0)[-1]
    f8_ = abs(y[M.NH4:M.U].sum() + P0.X * (P0.i_NBM * y[:3].sum() + P0.i_NXI * y[3]) - P0.NH4_in) / P0.NH4_in
    return dict(order_floor=abs(V[2, 0] - EX["N2"]) / max(march_gap(dt_max=400.0), 1e-12), step_gap=march_gap(dt_max=1000.0) / EX["N2"], balance=f8_)


def ten_cells():
    """Ten reacting cells instead of eight."""
    v = {(s, L): pick("scheme", s, L, grid="equal", n=10) for s in S2 for L in (0.7, 1.5)}
    o = M.solve(replace(P0, DO=0.6), ("equal", 10))[1]
    return dict({f"do8_{L}_{s}": x for (s, L), x in v.items()}, **{f"fig6_gap_{s}": max(abs(v[s, L] / PAPER[L] - 1) for L in (0.7, 1.5)) for s in S2},
                eq1_gap=abs(0.6 - o["Oc"] - o["JO2"] * P0.L / 16 / P0.D_film[0]), points_07=v["printed", 0.7], points_15=v["printed", 1.5])


def draws_scanned_from(lo):
    """Draws with an interior optimum at both thicknesses when the scan starts at ``lo``."""
    bad = 0
    for change, layer in DR[DR["DO_g_m3"].min(axis=1) < lo].index:
        case = dict(study="random draw", set="printed", change=change, grid="thin", n=50, Q_m3_d=50.0, layer_um=layer, T_d=2000.0, kind="optimum", hi=3.2, lo=lo)
        try:
            for L in (0.7, 1.5):
                M.case_row(dict(case, L_mm=L))
        except ValueError:
            bad += 1
    return dict(draws=len(DR) - bad)


ROWS = [  # (injected defect or competing reading, the claims it touches)
    ("nitrate of anammox growth 1/14 instead of 1/1.14", lambda: dict(closure=M.nitrogen_closure(replace(P0, no3_growth_AN=1 / 14)))),
    ("porosity left out of the diffusion, finite volumes only", no_porosity),
    ("thinnest cell fixed at 20 um", thick_cell),
    ("time steps up to 1000 d; 5 d instead of 2,000 d", loose_solver),
    ("Jacobian of another K_O2_AN (0.1)", lambda: dict(jacobian=jacobian_gap(replace(P0, K_O2_AN=0.1)))),
    ("ten equal cells instead of eight", ten_cells),
    ("resolved film where the paper's grid is compared", resolved_for_coarse),
    ("the paper's grid where the film is resolved", coarse_for_resolved),
    ("only the outermost cell divided, as the paper's grid", split_for_coarse),
    ("K_O2_AN 0.1 instead of 0.01", oxygen_tolerant),
    ("the two sets of constants exchanged", swapped),
    ("b_NO 0.06 in the refitted set", other_bno),
    ("K_O2_NH and K_O2_NO exchanged in the grid of the fit", lambda: dict(grid_best_NH=D["grid_best_NO"], grid_best_NO=D["grid_best_NH"])),
    ("three-point rule for the flux of Fig. 3", lambda: dict(zip(("flux_excess", "flux_short"), flux_test("three points")))),
    ("whole-cell rule for the flux of Fig. 3", lambda: dict(zip(("flux_excess", "flux_short"), flux_test("whole cell")))),
    ("Fig. 3d read in place of Fig. 3c", dark_panel),
    ("points of the grid moved by 20 um", shifted_kinks),
    ("liquid layer growing with the film", lambda: dict(layer44_printed=D["layer_grows"])),
    ("the four layers left out", lambda: dict(per_run_gap=max(abs(pick("thickness", "printed", L, n=100) / PAPER[L] - 1) for L in LS),
                                              layer28_score_printed=FS.loc["printed, resolved", "mean"], layer28_score_refitted=FS.loc["refitted, resolved", "mean"])),
    ("the 0.7 mm film counted among the deep ones", lambda: dict(long_spread=np.ptp(list(LONG.values())))),
    ("depth of 90 % of the oxygen use instead of half", lambda: dict(half_used_um=max(used_within(0.9, f) for f in TOPS.values()))),
    ("density doubled instead of halved", lambda: dict(density_half=ALSO["rho=100000.0, printed"], density_half_N2=pick("density", "printed", 0.7, "N2", change="rho=100000.0"))),
    ("density halved where the page doubles it", lambda: dict(
        heavy8=M.optimum(replace(P0, rho=25000.0), E8)["DO"] / O8["printed", "L0.7"]["DO"] - 1,
        heavy_resolved=pick("density", "printed", 0.7, change="rho=25000.0") / pick("thickness", "printed", 0.7, n=100) - 1)),
    ("500 d instead of 2,000 d", short_run),
    ("sensitivity: the 0.35 mm films counted among the films of the opening", lambda: dict(resolved_min=min(pick("thickness", s, L, n=100) for s in S2 for L in (0.35, 0.7, 1.5)))),
    ("sensitivity: the draws scanned from 0.12 instead of 0.05 g/m3", lambda: draws_scanned_from(0.12)),
    ("sensitivity: surface point of the ten points reacting", lambda: dict(nodes_07=D["points_07"], nodes_15=D["points_15"], nodes_ratio=D["points_15"] / D["points_07"])),
    ("sensitivity: eight equal cells instead of cosine-spaced", lambda: dict(cosine_07=O8["printed", "L0.7"]["DO"], cosine_15=O8["printed", "L1.5"]["DO"], cosine_ratio=D["ratio8_printed"])),
    ("one tabulated optimum moved by 20 %", lambda: dict(tops=D["tops"] - 1 + int(is_top("printed", 0.7, shift=1.2) > 0))),
    ("K_NO3 = 5 in the row computed again", lambda: dict(row_again=abs(M.case_row(dict(row, change="K_NO3=5.0"))["N2"] / row["N2"] - 1))),
]
claims.define_rows([r_ for r_, _ in ROWS])
BREAK = []
for label, fun in ROWS:
    for name, x in fun().items():
        if name in claims.metrics:
            BREAK.append((label, name, x, claims.breaks(label, name, x)))
TIMES["break table"] = time.time() - _t

# %%
print(f"{'injected defect or competing reading':<58} {'failed':>6}  examples (claim: value with the defect)")
for r_, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(f"{m_}: (here {x_:.3g})" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** How the authors' program was written: the ten points, the half-cell flux and the refitted constants are readings that follow the printed
# figures. How a real film behaves, or at which DO a plant should run. That the thickness has no effect. Anything about flocs, gas stripping or heterotrophs, which the model leaves out.

# %% [markdown]
# ## What pymrm adds
#
# Diffusion, reaction, the displacement of the organisms and the balance of the liquid are one Newton system with an exact Jacobian, on any grid of cells. So the paper's
# eight cells, a divided outermost cell and 200 thin cells are the same model with another list of faces, and a run of 2,000 d takes seconds. That made the test of the grid possible;
# pymrm did not judge it. The judge is a scipy collocation route for films up to 0.85 mm; at 1.5 mm, where that route has no solution, it is refinement of the grid and the
# check rows of another finite-volume program. The physics is that of the paper; the refit of three constants is this page's.

# %% [markdown]
# ## Reuse
#
# - **Test the grid of a biofilm model by dividing only the outermost cell**, `("split", 20)` against `("equal", 8)`, and search the optimum again. If it moves, the coarse
#   level holds the drop over half a cell: Eq. 1 gives its size from the flux. A change at a fixed DO is not enough, because the maximum itself moves. This is a test, not the final grid.
# - **Resolve the surface, not the whole film:** `("thin", 50)` puts the small cells where the oxygen is used. Halve the cells once more at the optimum.
# - **Search the optimum again for each thickness, load and liquid layer.** `optimum(replace(PRINTED, L=..., Q=..., layer=...), ("thin", 50), hi=...)` (`L` and `layer` in m, `Q` in m3/d) stops with an error when the scan has no single
#   interior maximum; raise `hi` for a thick layer or a high load, and lower `lo` for a low load (at
#   0.2 g N/(m2 d) the best level of a 1.5 mm film is below the default 0.12).
# - **You must supply** the thickness d of the liquid layer; the paper draws one but gives no thickness. It lowers the oxygen at the film surface by $J_{O2}d/D_{O2}$, which equals the drop over half a coarse cell when d is one twelfth of
#   the film (porosity 0.75, eight cells). For another reactor also `Q`, `V`, `A`, `NH4_in`, the density and the constants of your organisms.
# - **The collocation route** needs a film that grows at the wall and has no nitrite oxidisers. Above the DO at which they invade, or in deep films, it does not apply.
# - **Related pages:** `J4.10` (a film with a moving surface, and the grid of its printed flux), `J4.8` (activated sludge kinetics), `J4.1` (Monod kinetics), `B1.4` (the Weisz-Prater criterion).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();

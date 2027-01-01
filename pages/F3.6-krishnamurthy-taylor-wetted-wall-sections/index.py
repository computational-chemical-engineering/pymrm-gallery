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
# title: "Rate-based sections of a ternary wetted-wall column (Krishnamurthy and Taylor 1985)"
# description: "Distillation of benzene, toluene and ethylbenzene in a wetted-wall column at total reflux: with the arithmetic mean diffusivity for all pairs, instead of one diffusivity per pair, the computed benzene fraction at the top of a 0.6 m segment is 0.0017 lower, where the segment raises it by 0.049."
# categories: [sec:F, struct:S7, struct:S9, tier:T1, data:tier6]
# date: 2026-12-21
# ---
#
# # Rate-based sections of a ternary wetted-wall column
#
# **Catalog ID:** `F3.6` · **Structures:** `S7`, `S9` · **Tier:** T1
#
# Krishnamurthy and Taylor (1985) computed how benzene, toluene and ethylbenzene separate in a
# distillation column, and found that one average diffusivity for all pairs of substances gives
# essentially the same result as a separate diffusivity for each pair; this page puts a number on
# that finding. **For these three similar molecules, whose pair diffusivities differ by at most
# 22 %, taking the arithmetic mean for all pairs lowers the computed benzene fraction at the top of
# a 0.6 m piece of the column at total reflux (no product drawn) by 0.0017, while the piece raises
# that fraction by 0.049.** The piece is the page's own construction: it starts from one point of a
# wetted-wall column printed by Taylor and Krishna (1993) and keeps the properties constant. The
# result does not carry over to every mixture: in the same paper one average diffusivity does
# clearly worse for acetone, methanol and water, and the authors warn that profiles at total reflux
# are not the best way to test this.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "F3.6-krishnamurthy-taylor-wetted-wall-sections"  # equals the page directory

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
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import find_roots
from gallery_utils import load_data, load_meta, Claims, assert_check_values
import model as M
import studies as S

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.perf_counter()
TIMES = {}


def show(text):
    """Render computed prose."""
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# In a distillation column the classical model is an equilibrium stage corrected by an
# efficiency. For three or more components the diffusion of each species is coupled to the
# others, so one efficiency for all components is an assumption. Krishnamurthy and Taylor's
# nonequilibrium stage model (Part I, AIChE J 31, 449-456) drops the efficiency: each stage has
# vapour and liquid balances, Maxwell-Stefan film rates and an interface at equilibrium, all
# solved together. Part II (AIChE J 31, 456-465) compares it with experiments in eight systems
# (nine rows in Table 2),
# among them Dribika and Sandall's (1979) distillation of benzene (1), toluene (2) and
# ethylbenzene (3) at total reflux in a 1 m wetted-wall column, simulated as ten sections
# (p. 458), where it reports "excellent agreement between measurement and prediction" (p. 460).
# Part II plots the samples of all ten runs (Fig. 2) and the profiles of three of them (Fig. 3) and
# tabulates average and maximum discrepancies (Table 2); it prints no table of the profiles, no
# vapour flow per run, no diffusivities and no UNIQUAC parameters.
#
# The book prints a film calculation at one sample point. Taylor and Krishna (1993) Example 8.8.1 give the bulk
# and interface vapour compositions at 300 mm, the vapour properties, the binary diffusivities,
# the mass velocity and the diameter, and compute the fluxes. This page recomputes that example,
# solves the same film four ways, and then builds a 0.6 m column segment from the printed point to
# ask what Krishnamurthy and Taylor's sections are, numerically, and how far the
# equal-diffusivity (single-efficiency) model lies from the Maxwell-Stefan one.

# %% [markdown]
# ## The published model
#
# Fluxes are positive from the bulk vapour towards the interface. With component 3 eliminated
# (Part II Eqs 6-9, written per unit area), the Krishna-Standart exact film solution is
#
# $$ (N) = [B]^{-1}[\Xi]\,(\bar y - y^I) + N_t\,(\bar y), \qquad [\Xi] = [\Phi]\{\exp[\Phi]-[I]\}^{-1},$$
#
# $$ M_{ii}(m) = \frac{m_i}{\kappa_{i3}} + \sum_{k\ne i}\frac{m_k}{\kappa_{ik}}, \qquad M_{ik}(m) = -m_i\left(\frac{1}{\kappa_{ik}}-\frac{1}{\kappa_{i3}}\right),\qquad [B]=M(\bar y),\ [\Phi]=M(N).$$
#
# The binary coefficients come from the Gilliland-Sherwood correlation (Part II p. 459),
#
# $$ \frac{\kappa_{ik}\, d}{c_t D_{ik}} = 0.023\,Re^{0.83}\,Sc_{ik}^{0.44}, \qquad Re = \frac{G d}{\mu},\quad Sc_{ik} = \frac{\mu}{\rho_t D_{ik}},$$
#
# with $Re$ and $Sc$ as Taylor and Krishna define them on p. 218 (Part II names but does not
# define them). The linearized theory (Part II p. 459) evaluates $[B]$ at the mean of bulk and
# interface and takes $[\Xi] = [I]$ when $N_t = 0$. The book's route (Example 8.8.1) builds the
# Fick matrix $[D]$ from TK Eq. 4.2.7 at the mean composition, applies the correlation to its
# eigenvalues (TK Eqs. 8.8.10) and assembles $[k]$ by the expansion the example cites as
# Eqs. 8.4.31; then $(N) = c_t[k](y_0 - y_\delta)$.
#
# The total flux is zero in Example 8.8.1 ("The total molar flux may safely be assumed to be
# zero", TK p. 218). Under that hypothesis, $N_t = 0$, the rate-factor matrix is singular:
# $(\Phi N)_i = N_i N_t/\kappa_{i3} = 0$ with $N \ne 0$, and $\exp[\Phi]-[I]$ has no inverse.
# Taylor and Krishna state it in their Example 8.3.1 (p. 171: "[Φ] is always singular if N_t = 0
# regardless of the number of components", citing Taylor 1981a, not consulted) and evaluate
# $[\Xi]$ by Sylvester's theorem with the value 1 at the zero eigenvalue. The page does the same,
# $[\Xi] = f([\Phi])$ with $f(\lambda) = \lambda/(e^\lambda-1)$ and $f(0) = 1$ from the 2x2
# eigenvalues, and adds the Bernoulli series as a second route.
#
# A section $j$ of height $h$ at total reflux (the vapour balance, Part I Eq. 4, with no side
# streams) gives, with the liquid leaving a section equal to the vapour entering it (Part I
# Eq. 31, p. 454, $v_{i,j+1} = l_{ij}$; the 3c + 2 equations of vapour-phase-controlled
# distillation at total reflux are listed without a number on p. 455), with the liquid passing a
# cross-section at the vapour's composition (no product is drawn),
#
# $$ V\,(y_{\rm out} - y_{\rm in}) + \pi d\, h\, N(\bar y, y^I(\bar x)) = 0,$$
#
# with three readings of the section means: **A** (Part I p. 452, wetted wall) $\bar y = \bar x
# = (y_{\rm in}+y_{\rm out})/2$; **B** (Part II p. 463, the rule of Part II's figures) $\bar y =
# (y_{\rm in}+y_{\rm out})/2$ and $\bar x$ the liquid leaving the section, which at total reflux is
# $y_{\rm in}$; **L** (Part II p. 463, "the model first studied") $\bar y = y_{\rm out}$, $\bar x =
# y_{\rm in}$. As $h \to 0$ every reading tends to $V\,dy/dz = -\pi d\, N(y, y^I(y))$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $y_0$, $y_\delta$ | bulk and interface vapour at the printed point | `M.y_bulk(p)`, `M.y_interface(p)` |
# | $\kappa_{ik}$ | binary coefficients [mol/(m2 s)] | `M.kappa_matrix(p)` |
# | $M(m)$, $[B]$, $[\Phi]$ | Part II Eqs 8-9 | `M.m_matrix(m, K)` |
# | $[\Xi]$ | $f([\Phi])$ | `M.xi_matrix(phi, route)` |
# | $N$ | fluxes: KS, linearized, TSP, solve_bvp, FV | `M.flux_ks`, `M.flux_lin`, `M.tsp_route`, `M.flux_bvp`, `M.FilmFV` |
# | $V$, $\pi d$ | vapour flow [mol/s], perimeter [m] | `Column.V`, `Column.perim` |
# | A, B, L | section readings | `rule` |

# %% [markdown]
# ## Parameters and assumptions
#
# The printed input and comparison values in `data/printed-numbers.csv` are read as strings so
# that the half unit of each printed digit can be taken. The 14 inputs of Example 8.8.1 and the
# three correlation constants form the parameter dictionary `p`.
#
# CHOSEN by the page, except where a source is named:
#
# - the segment from the printed point (300 mm) to the 90 cm station, 0.6 m, starting at the
#   printed bulk composition;
# - constant relative volatilities from the printed bubble point, $\alpha_{i3} =
#   (y_{\delta,i}/y_{0,i})/(y_{\delta,3}/y_{0,3})$, held along the segment;
# - no liquid-phase resistance (TK p. 219 takes the liquid film as well mixed; Part II p. 458 reports
#   that the experimenters found it "quite negligible"), and $x = y$ at a cross-section, which TK
#   p. 219 states for total reflux;
# - binary coefficients evaluated once from the printed properties and held along the segment;
# - $N_t = 0$ along the constructed segment, extending the assumption of Example 8.8.1;
# - constant molar vapour flow $V = G\,(\pi d^2/4)\,c_t/\rho_t$, interfacial area $\pi d h$ per
#   section;
# - the single diffusivity of the equal-diffusivity model as the arithmetic mean of the three
#   pairs (Part II p. 463 says only that "a single average value of the diffusion coefficients was
#   used for all binary pairs"); geometric and harmonic means reported;
# - the identification of Example 8.8.1 with run R1 of Part II Fig. 3 (no source states it);
# - thresholds: relative 5e-5 for "four significant figures"; 0.1 and 0.5 of Part II's Table 2
#   average discrepancy between model prediction and measurement at the top sampling point for
#   benzene-toluene-ethylbenzene (ten runs of the whole column, p. 459), used only as a scale; a
#   1 % spread for "unequal"; the Fig. 3 read error of the sidecar.

# %%
printed = load_data("printed-numbers.csv", page=PAGE, dtype=str)
p, HALF, OUT, MISC = S.parse_printed(printed)
print(load_meta("printed-numbers.csv", page=PAGE)["title"])
TOP_AVG = MISC["top_avg_bte"]          # Part II Table 2, BTE, error at top sampling point, average
D_KT = MISC["d_kt"]                    # Part II Table 1, diameter
for k in M.KEYS_IN:
    print(f"{k:4s} = {p[k]:.6g}  (half unit {HALF[k]:.1g})")
print("Gilliland-Sherwood:", p["gs_a"], p["gs_re"], p["gs_sc"])

# %% [markdown]
# ## The data
#
# Three files, each with a provenance sidecar:
#
# - `printed-numbers.csv`: Example 8.8.1's inputs and its 20 printed outputs (TK pp. 216-218),
#   Part II's Table 1 diameter (p. 457), the Gilliland-Sherwood constants (p. 459) and the Table 2
#   averages for benzene-toluene-ethylbenzene (p. 459; units not printed, mole fraction from
#   context).
# - `krishnamurthy-taylor-1985-fig3-r1.csv`: **DIGITISED** points of Part II Fig. 3 (p. 460),
#   run R1 benzene and toluene, measured and predicted, plus the R4 and R9 compositions at 30 cm.
#   The height axis carries no unit; it is read as cm of the 1 m column. Each read carries the
#   sidecar's error. These points support the choice of R1 among the three runs compared, check
#   the constructed column and give the R4 and R9 starting compositions of the equal-diffusivity
#   scan; no other result rests on them.
#   Part II (p. 458) says the samples were of the liquid phase and the figure's axis says only
#   'Mole fraction'; the page sets them beside its vapour profile because at total reflux the
#   liquid at a point has the composition of the vapour there (TK p. 219).
# - `check_values.csv`: values from an independent script (numpy and scipy, no pymrm, no page
#   code), asserted below before any result.
#
# Not available, and needed to rerun Krishnamurthy and Taylor's own comparison: Dribika and
# Sandall (1979, Chem. Eng. Sci. 34, 733) and Dribika's (1977) thesis (profiles and operating
# data), and the UNIQUAC parameters and enthalpies of the simulations. The page therefore makes no
# statement about agreement with the experiments of Table 2.

# %%
fig3_table = load_data("krishnamurthy-taylor-1985-fig3-r1.csv", page=PAGE)
print(load_meta("krishnamurthy-taylor-1985-fig3-r1.csv", page=PAGE)["title"])
READS = S.fig3_reads(fig3_table)
U_DIFF = np.sqrt(2.0) * READS[("R1", "benzene", "measured", 30)][1]   # two reads in quadrature
t0 = time.perf_counter()
CHECK = S.check_rows(p, HALF, OUT, READS)
with contextlib.redirect_stdout(io.StringIO()):     # its worst deviation is round-off, kernel-dependent
    DEV = assert_check_values(CHECK, page=PAGE)
print(f"check values: {len(DEV)} of {len(load_data('check_values.csv', page=PAGE))} agree within their rtol")
TIMES["check table"] = time.perf_counter() - t0

# %% [markdown]
# ## PyMRM implementation
#
# **The film.** `M.FilmFV` solves the Maxwell-Stefan film on $\eta \in [0, 1]$ with the two
# independent mole fractions in cells, layout `(n, 2)`: `construct_grad` with Dirichlet values at
# both ends (outward normal; $\eta = 0$: $y = y_0$, $\eta = 1$: $y = y_\delta$), $N = -[B(y_f)]^{-1}
# \, dy/d\eta$ at every face, where $y_f$ is the mean of the two adjacent cells at interior faces
# and the Dirichlet composition at each boundary face, and `construct_div` (`nu = 0`,
# planar) for $\nabla\cdot N = 0$. `NumJac((n, 2), axes_diagonals=[0], axes_blocks=[-1])`: the face
# composition reads both neighbours. The flux is read at the $\eta = 0$ face.
#
# **The column.** `Column.sections_pymrm` puts all $n$ sections into one Newton system of layout
# `(n, 2, 3)`: per section the vapour leaving it and the scaled fluxes $N/\bar\kappa$ (so that
# NumJac's fixed step is small relative to every unknown). The rows are the three component
# balances, the two Krishna-Standart rate rows written as $[B]N - [\Xi](\bar y - y^I) = 0$ with
# $[\Xi]$ by the Bernoulli series, and $N_t = 0$; $\sum y = 1$ follows. The interface comes in
# closed form from the volatilities. Each section reads the one below, so the stencil is
# `NumJac((n, 2, 3), axes_diagonals=[0], axes_blocks=[-2, -1])`, built once per solve. The same
# sections solved one at a time from the bottom by `scipy.optimize.root` are the second route,
# and `solve_ivp` (DOP853, rtol 1e-13) on the continuous column is the third.

# %%
t0 = time.perf_counter()
yb, yi = M.y_bulk(p), M.y_interface(p)
K = M.kappa_matrix(p)
N_KS, N_LIN, N_TSP, KS_IT = S.point_fluxes(p)
N_BVP = M.flux_bvp(yb, yi, K)
FV = S.fv_study(p, N_KS)
FVC = S.fv_companion(p, N_KS, FV["vals"])
print("film Newton iterations per grid", dict(zip(S.NS_FV, FV["nits"])))
LAD, NIT = {}, {}
for r in S.RULES:
    LAD[r], NIT[r] = S.section_ladder(p, r)
    print(f"reading {r}: Newton iterations per section count", dict(zip(S.NS_SEC, NIT[r])))
ODE = S.column(p).ode()
YTOP = ODE(M.ZT)
TIMES["film and column"] = time.perf_counter() - t0

# %% [markdown]
# ## Results
#
# ### R1. Example 8.8.1 recomputed
#
# Each of the 20 printed outputs is scored twice: does the recomputed value round to the printed
# one, and does the printed value lie inside the range the output takes over the $2^{14}$
# rounding corners of the 14 printed inputs (widened by the output's own half unit)? The margin
# is in half units of the printed output (positive: inside). The diameter is scored at the
# book's 0.0221 m (its Re line uses it) and at Part II's 0.0220 m.

# %%
EX = S.example_881(p, HALF, OUT)
EX20 = S.example_881(p, HALF, OUT, d=D_KT)
print(f"{'output':7s} {'printed':>12s} {'recomputed':>14s} {'round margin':>13s} "
      f"{'corner margin':>14s} {'corner margin d=0.0220':>23s}")
for k in S.OUTPUTS:
    print(f"{k:7s} {OUT[k][0]:12.5g} {EX['nom'][k]:14.6g} {EX['round_margin'][k]:13.2f} "
          f"{EX['corner_margin'][k]:14.2f} {EX20['corner_margin'][k]:23.2f}")
n_out = len(S.OUTPUTS)
claims.count("c1_n_within_corners", list(EX["corner_margin"].values()), 0.0, min_margin=0.01,
             relative=False, note="printed outputs inside their corner range, d = 0.0221 m (TK)")
claims.count("c1_n_round", list(EX["round_margin"].values()), 0.0, min_margin=0.01, relative=False,
             note="recomputed outputs that round to the printed value")
claims.count("c1_n_within_corners_d0220", list(EX20["corner_margin"].values()), 0.0,
             min_margin=0.01, relative=False, note="the same at d = 0.0220 m (Part II Table 1)")
not_round = [k for k in S.OUTPUTS if EX["round_margin"][k] < 0]
out20 = [k for k in S.OUTPUTS if EX20["corner_margin"][k] < 0]
show(f"With the book's diameter, {claims['c1_n_within_corners']} of {n_out} printed outputs lie "
     f"within the rounding corners and {claims['c1_n_round']} of {n_out} round to the printed "
     f"value (not: {', '.join(not_round)}). With Part II's 0.0220 m, "
     f"{claims['c1_n_within_corners_d0220']} of {n_out} lie within the corners (out: "
     f"{', '.join(out20)}). The book's diameter is the baseline.")

# %% [markdown]
# ### R2. The fluxes at the printed point by four routes, and the singular rate-factor matrix
#
# Part II states that the methods of its categories 2 and 3 "yield results that are identical to
# four significant figures" (p. 459). The page compares the Krishna-Standart exact solution (KS),
# the linearized theory and the book's eigenvalue route (TSP) at the printed point, takes a
# relative gap of 5e-5 as the reading of four figures (CHOSEN), and checks KS against solve_bvp on
# the raw Maxwell-Stefan film and against the pymrm finite-volume film. The explicit methods of
# Part II's category 3 (Krishna 1979; Taylor and Smith 1982, cited, not consulted) are not computed
# here: the statement is tested for the two methods of category 2 and the book's route. The
# agreement is expected: Taylor and Krishna write that in their experience the approaches of Toor, Stewart and Prober and
# of Krishna and Standart "almost always give virtually identical results" (p. 215), adding that Young and Stewart (1986) might disagree, and set the
# linearized and the exact route on this very example as Exercises 8.45 and 8.46 (p. 493).

# %%
gap_routes = S.relgap_routes(N_KS, N_LIN, N_TSP, N_KS)
gap_bvp = float(np.max(np.abs(N_BVP - N_KS)[:2] / np.abs(N_KS[:2])))
claims.bound("c2_relgap_routes", gap_routes, max=5e-5, basis="chosen",
             note="KS, linearized and TSP fluxes, largest pairwise gap over |N_KS|; 5e-5 reads 'four significant figures'")
claims.bound("c2_bvp_gap", gap_bvp, max=1e-8, basis="tolerance", note="solve_bvp tol 1e-11 on the raw film")
claims.value("c2_N1_KS", N_KS[0], rtol=1e-6, unit="mol/(m2 s)")
claims.value("c2_N2_KS", N_KS[1], rtol=1e-6, unit="mol/(m2 s)")
claims.value("c2_N3_KS", N_KS[2], rtol=1e-6, unit="mol/(m2 s)")
for lab, n in (("KS", N_KS), ("linearized", N_LIN), ("TSP", N_TSP), ("solve_bvp", N_BVP),
               ("FV Richardson(32, 64)", FV["vals"][3] + (FV["vals"][3] - FV["vals"][2]) / 3)):
    print(f"{lab:22s} N = {n[0]: .10f} {n[1]: .10f} {n[2]: .10f}")
show(f"KS gives N = ({claims['c2_N1_KS']:.5f}, {claims['c2_N2_KS']:.5f}, {claims['c2_N3_KS']:.5f}) "
     f"mol/(m2 s); the book prints ({OUT['N1'][0]:.5f}, {OUT['N2'][0]:.5f}, {OUT['N3'][0]:.5f}). "
     f"The largest relative gap between KS, linearized and TSP is {gap_routes:.2e}, "
     f"{5e-5 / gap_routes:.0f} times inside the 5e-5 reading of four figures; solve_bvp agrees "
     f"with KS within the bound 1e-8 (here {gap_bvp:.1e}).")

# %%
PHI = M.m_matrix(N_KS, K)
det_rel = abs(np.linalg.det(PHI)) / np.sum(PHI ** 2)
null_rel = np.linalg.norm(PHI @ N_KS[:2]) / (np.linalg.norm(PHI) * np.linalg.norm(N_KS[:2]))
XI_E, XI_S = M.xi_matrix(PHI, "eigen"), M.xi_matrix(PHI, "series")
xi_gap = float(np.max(np.abs(XI_E - XI_S)))
claims.bound("c4_phi_det", det_rel, max=1e-13, basis="identity", structural=True,
             note="det[Phi]/||Phi||^2 at N_t = 0: [Phi] is singular for any N with N_t = 0")
claims.bound("c4_phi_null", null_rel, max=1e-13, basis="identity", structural=True,
             note="|[Phi] N|/(|[Phi]| |N|) at N_t = 0: N spans the null space of [Phi]")
claims.bound("c4_xi_routes", xi_gap, max=1e-14, basis="identity",
             note="eigen route with f(0) = 1 against the Bernoulli series; both exact for f([Phi])")
print(f"[Phi] = {np.array2string(PHI, precision=6)}, trace (its nonzero eigenvalue) {np.trace(PHI):.6g}")
print(f"det/||Phi||^2 and |Phi N|/(|Phi||N|) below 1e-13; |Xi(eigen) - Xi(series)| below 1e-14; "
      f"KS fixed point: {KS_IT} updates")
show(f"Under the hypothesis $N_t = 0$ the rate-factor matrix is singular, as Taylor and Krishna state "
     f"(p. 171; labelled structural: determinant ratio below 1e-13 (here {det_rel:.0e}), null vector N "
     f"(here {null_rel:.0e})). The eigen route with $f(0) = 1$ and the Bernoulli series give the "
     f"same $[\\Xi]$ within 1e-14 (here {xi_gap:.0e}).")

# %% [markdown]
# **The finite-volume film.** The observed orders of $N_1$ and $N_2$ on the triples
# (8, 16, 32), (16, 32, 64) and (32, 64, 128) must lie in [1.9, 2.1], and the Richardson value of
# the 32 and 64 cell grids must agree with KS within 1e-9 relative (both rules fixed before the
# run). The 640-cell grid is the round-off companion: the 128-cell error must be at least ten times
# the 640-cell error (pure truncation gives 25, a round-off floor about 1), so the finest triple
# is not fitted to round-off.

# %%
claims.bound("c3_order_min", FV["order_min"], min=1.9, max=2.1, basis="theory",
             note="FV film, N1 and N2, triples from 8 cells")
claims.bound("c3_order_max", FV["order_max"], min=1.9, max=2.1, basis="theory",
             note="FV film, N1 and N2, triples from 8 cells")
claims.bound("c3_rich_gap", FV["rich_gap"], max=1e-9, basis="chosen",
             note="Richardson(32, 64) against KS, relative; rule of the plan")
claims.bound("c3_companion", FVC["ratio"], min=10.0, basis="chosen",
             note="128-cell error over 640-cell error against KS (25 for pure truncation, about 1 at the round-off floor)")
err8 = float(np.max(np.abs(FV["vals"][0] - N_KS)[:2] / np.abs(N_KS[:2])))
claims.value("c3_err8", err8, rtol=1e-3, note="FV film relative error on 8 cells")
for n, v, o in zip(S.NS_FV, FV["vals"], [None, None, *FV["orders"].tolist()]):
    print(f"n = {n:4d}  N1 = {v[0]:.14f}  N2 = {v[1]:.14f}  rel. error vs KS "
          f"{np.max(np.abs(v - N_KS)[:2] / np.abs(N_KS[:2])):.2e}" + (f"  orders {o}" if o else ""))
print(f"n =  640  rel. error vs KS {FVC['err640']:.2e}; 128-cell error over 640-cell error {FVC['ratio']:.1f}")
show(f"The orders lie between {FV['order_min']:.3f} and {FV['order_max']:.3f}; Richardson(32, 64) "
     f"agrees with KS within 1e-9 (here {FV['rich_gap']:.1e}). On 8 "
     f"cells the relative flux error against KS is already {err8:.1e}.")

# %% [markdown]
# ### R3. Unequal coefficients against the equal-diffusivity identity
#
# The component coefficients $k_i = N_i/(y_{0,i} - y_{\delta,i})$ fix the point efficiencies of a
# section. Part II p. 463: the equal-diffusivity model "would predict equal point efficiencies and,
# therefore, corresponds to the conventional efficiency-modified equilibrium stage model". With one
# diffusivity all $\kappa$ are equal, $[\Phi] = 0$, giving $k_i = \kappa$ for each component with a
# nonzero driving difference: an identity.

# %%
KEFF, SPREAD = S.coefficient_spread(N_KS, yb, yi)
N_EQ = M.flux_ks(yb, yi, S.k_equal(p))[0]
_, SPREAD_EQ = S.coefficient_spread(N_EQ, yb, yi)
col0 = S.column(p)
E_KS = S.efficiencies(col0.y0, col0.sections_pymrm(6, "B")[0][1], col0.alpha)
col_eq = S.column(p, K=S.k_equal(p))
E_EQ = S.efficiencies(col_eq.y0, col_eq.sections_pymrm(6, "B")[0][1], col_eq.alpha)
claims.bound("c5_keff_spread", SPREAD, min=0.01, basis="chosen", note="max/min - 1 of the KS component coefficients; 1 % CHOSEN")
claims.bound("c5_E_spread", E_KS.max() / E_KS.min() - 1, min=0.01, basis="chosen",
             note="first-section point efficiencies, reading B, ten sections per metre")
claims.bound("c5_eqD_spread", max(SPREAD_EQ, E_EQ.max() / E_EQ.min() - 1), max=1e-12, basis="identity",
             structural=True, note="equal diffusivity: equal coefficients and equal efficiencies")
claims.value("c5_N1_eqD_ratio", N_EQ[0] / N_KS[0], rtol=1e-6, note="N1 equal-D over N1 KS at the point")
print("KS coefficients k_i [mol/(m2 s)]:", np.round(KEFF, 6), " spread", f"{SPREAD:.4f}")
print("first-section efficiencies, KS:", np.round(E_KS, 5), " equal-D:", np.round(E_EQ, 5))
show(f"The KS coefficients spread by {100 * SPREAD:.2f} % and the first-section efficiencies by "
     f"{100 * (E_KS.max() / E_KS.min() - 1):.2f} %; with equal diffusivity both spreads vanish to "
     f"round-off (bound 1e-12, here {max(SPREAD_EQ, E_EQ.max() / E_EQ.min() - 1):.0e}). At the point the equal-diffusivity benzene flux is "
     f"{claims['c5_N1_eqD_ratio']:.4f} of the KS flux.")

# %% [markdown]
# ### R4. The column of rate-based sections
#
# For reading B, the pymrm and section-by-section scipy top compositions are compared at 6 and
# 96 sections. The three readings are run on 6 to 96 sections (10 to 160 per metre); the A
# Richardson top and the B ten-per-metre top are compared with the continuous column. Rules fixed before the run: observed orders in
# [1.95, 2.05] for A on the triples from 6 sections, in [0.95, 1.05] for B and L on the triples
# from 12, for $y_1$ and $y_3$; the A Richardson value of 48 and 96 sections within 1e-9 of
# solve_ivp; 10 against 20 sections per metre changing the top by at most 0.1 of Part II's
# average discrepancy between model prediction and measurement at the top sampling point for this
# system (Table 2, p. 459, ten runs of the whole column), used here only as a scale.

# %%
t0 = time.perf_counter()
MARCH = {n: col0.sections_march(n, "B") for n in (6, 96)}
gap6 = float(np.max(np.abs(MARCH[6][-1] - LAD["B"][0])))
gap96 = float(np.max(np.abs(MARCH[96][-1] - LAD["B"][-1])))
y12, _ = col0.sections_pymrm(12, "A")
bal = col0.balance_residual(y12, "A", 12)
claims.bound("c6_gap_n6", gap6, max=1e-10, basis="tolerance", note="pymrm system against scipy march, top, reading B, 6 sections")
claims.bound("c6_gap_n96", gap96, max=1e-10, basis="tolerance", note="the same at 96 sections")
claims.bound("c6_balance", bal, max=1e-12, basis="identity",
             note="V (y_top - y_0) + sum of section transfer, flux form, 12 sections reading A")
LM = {r: S.ladder_metrics(LAD[r], 0 if r == "A" else 1) for r in S.RULES}
for r in S.RULES:
    lo, hi = (1.95, 2.05) if r == "A" else (0.95, 1.05)
    claims.bound(f"c7_{r}_order_min", LM[r]["order_min"], min=lo, max=hi, basis="theory",
                 note=f"reading {r}, y1 and y3")
    claims.bound(f"c7_{r}_order_max", LM[r]["order_max"], min=lo, max=hi, basis="theory",
                 note=f"reading {r}, y1 and y3")
roundoff = max(gap96, 1e-15)
claims.bound("c7_roundoff_ratio", min(LM[r]["finest_diff"] for r in S.RULES) / roundoff, min=1e3,
             basis="theory", note="smallest finest-pair difference over the march-pymrm gap (floor 1e-15)")
RICH_A = S.richardson_a(LAD["A"])
claims.bound("c8_richA_vs_ode", float(np.max(np.abs(RICH_A - YTOP))), max=1e-9, basis="tolerance",
             note="Richardson(48, 96) of reading A against solve_ivp DOP853 rtol 1e-13")
claims.bound("c9_change_A", LM["A"]["change10to20"], max=0.1 * TOP_AVG, basis="chosen",
             note="10 against 20 sections per metre, top, 0.1 x Part II Table 2 BTE top average")
claims.bound("c9_change_B", LM["B"]["change10to20"], max=0.1 * TOP_AVG, basis="chosen",
             note="the same, reading B")
claims.value("c9_change_L", LM["L"]["change10to20"], rtol=1e-6, note="reported")
p20 = dict(p, d=D_KT)
B20 = S.section_ladder(p20, "B", ns=(6, 12))[0]
claims.value("c9_change_B_d0220", float(np.max(np.abs(B20[0] - B20[1]))), rtol=1e-6, note="reading d = 0.0220 m")
claims.value("c7_A_minus_B", LAD["A"][0][0] - LAD["B"][0][0], rtol=1e-6, note="benzene at the top, 6 sections")
ERR_B = float(np.max(np.abs(LAD["B"][0] - YTOP)))
claims.value("c9_err_B", ERR_B, rtol=1e-6, note="reading B, ten sections per metre, top against the continuous column")
claims.value("c7_B_minus_L", LAD["B"][0][0] - LAD["L"][0][0], rtol=1e-6, note="benzene at the top, 6 sections")
TIMES["sections"] = time.perf_counter() - t0
print("pymrm against march below 1e-10 at 6 and 96 sections; section balance below 1e-12")
print(f"{'n':>4s} " + " ".join(f"{'y1 top ' + r:>16s}" for r in S.RULES))
for k, n in enumerate(S.NS_SEC):
    print(f"{n:4d} " + " ".join(f"{LAD[r][k][0]:16.12f}" for r in S.RULES))
print(f"solve_ivp {YTOP[0]:.12f}; A Richardson {RICH_A[0]:.12f}")
for r in S.RULES:
    print(f"orders {r}: y1 {np.round(LM[r]['orders'][:, 0], 5)}, y3 {np.round(LM[r]['orders'][:, 1], 5)}")
show(f"For reading B, the pymrm and scipy march top compositions agree within 1e-10 at 6 and 96 "
     f"sections (here {gap6:.0e} and {gap96:.0e}). "
     f"For the top $y_1$ and $y_3$, observed orders range from {LM['A']['order_min']:.4f} to "
     f"{LM['A']['order_max']:.4f} for A, {LM['B']['order_min']:.3f} to {LM['B']['order_max']:.3f} "
     f"for B and {LM['L']['order_min']:.3f} to {LM['L']['order_max']:.3f} for L; the A Richardson "
     f"extrapolation agrees with the continuous top within 1e-9 "
     f"(here {float(np.max(np.abs(RICH_A - YTOP))):.0e}). From 10 to 20 sections per metre the top moves by "
     f"{LM['A']['change10to20']:.1e} (A), {LM['B']['change10to20']:.1e} (B) and "
     f"{LM['L']['change10to20']:.1e} (L), against 0.1 x {TOP_AVG} = {0.1 * TOP_AVG:.1e}: on this "
     f"segment the A and B changes meet this CHOSEN threshold, with margins "
     f"{0.1 * TOP_AVG - LM['A']['change10to20']:.1e} and "
     f"{0.1 * TOP_AVG - LM['B']['change10to20']:.1e}. Part II (p. 461) made the same change, from ten to "
     f"20 sections in its 1 m column, and found \"no real improvement (or worsening) in the accuracy "
     f"of the prediction\"; its measure was the agreement with the data, the measure here is the "
     f"shift of the top composition. With the 0.0220 m diameter the B change is "
     f"{claims['c9_change_B_d0220']:.2e} against {LM['B']['change10to20']:.2e}. B being first order, "
     f"its ten-per-metre top lies {ERR_B:.1e} from the continuous column, {ERR_B / TOP_AVG:.2f} of "
     f"the Table 2 average.")

# %% [markdown]
# **Which reading is highest.** Part II (p. 463), in its passage on interphase transport rates and stage hydrodynamics (which does not name the wetted-wall column), reports that a linear liquid
# average "combined with the same arithmetic average vapor composition considerably underpredicts
# the observed mole fraction of the more volatile components", and that "The model first studied,
# vapor and liquid phases at the composition of the streams leaving the stage, also predicted mole
# fractions that were well below the observed values." For benzene at the top of this
# segment, reading L is lowest and reading A (the linear liquid average) is highest, above B. The page's column
# differs from Krishnamurthy and Taylor's in its inputs: theirs had energy balances and UNIQUAC
# K values that the papers do not print, this one constant volatilities and $N_t = 0$. For the
# linear liquid average this is the opposite direction from Part II's statement; cause not established.

# %%
show(f"At ten sections per metre the benzene top under A lies {claims['c7_A_minus_B']:.1e} above B, "
     f"and L lies {claims['c7_B_minus_L']:.1e} below B.")

# %% [markdown]
# **Exact film against linearized film, and equal diffusivity, in the column.** On the continuous
# column, KS against linearized must agree at the top within the 5e-5 reading of four figures. The
# equal-diffusivity column is compared with KS along the whole segment; the rule (fixed before the
# run) is a largest gap within half of Part II's average top discrepancy, 0.5 x 0.00549. That
# average is Part II's model against the measurements, over ten runs of the whole column (Table 2,
# p. 459); the gap here is model against model on the CHOSEN segment, so the average serves as a
# scale only. Part II (p. 463) says of this system that "interaction effects are of no
# significance at all in the benzene-toluene-ethylbenzene and benzene-toluene-m-xylene systems;
# all three of the models referred to above yield essentially the same results", and Taylor and
# Krishna (p. 219) that interactions are limited here "due to the similar nature of all three
# components". Part II gives the condition just before: interaction effects "are more important in
# systems in which the binary pair diffusivities differ widely". It finds the largest effect for
# acetone, methanol and water and for methanol, isopropanol and water: in run 1 of the first, on a
# tray column, the top acetone fraction is 0.5215 with the single diffusivity, against 0.4613 with
# the interactive model and 0.46 measured (p. 464). It also warns there that profiles at total
# reflux are not "the best way to establish the significance of interaction effects", because the
# equal-diffusivity model "may occasionally severely underpredict" the number of stages a separation
# needs. On its own
# segment, the page quantifies the equal-diffusivity gap from Maxwell-Stefan along the segment and
# the linearized gap at the top. The verdict is also scanned over the starting compositions
# of runs R4 and R9 (read at 30 cm, the properties held at the printed point), over the three
# means of the single diffusivity and at Part II's diameter; its dependence on the CHOSEN segment
# start is reported.

# %%
t0 = time.perf_counter()
C10, _, _ = S.ks_vs_lin_top(p)
C10_NOXI, _, _ = S.ks_vs_lin_top(p, ks_kw={"xi_on": False})
claims.bound("c10_ks_vs_lin", C10, max=5e-5, basis="chosen", note="continuum top, relative; four figures")
claims.value("c10_noxi_vs_lin", C10_NOXI, rtol=1e-4, note="KS with Xi dropped against linearized, reported")
G11 = S.eqd_gap(p)
assert G11["monotone"], "equal-D gap does not grow monotonically to the top"
THR11 = 0.5 * TOP_AVG
claims.bound("c11_eqD", G11["maxabs"], max=THR11, basis="chosen",
             note="largest |y_eqD - y_KS| over z and components; 0.5 x Part II Table 2 BTE top average")
claims.value("c11_ratio_to_top_avg", G11["maxabs"] / TOP_AVG, rtol=1e-6)
claims.value("c11_benzene_gap", G11["y1_top"], rtol=1e-6, note="benzene at the top, equal-D minus Maxwell-Stefan")
claims.value("c11_benzene_rise", YTOP[0] - yb[0], rtol=1e-6, note="benzene, top minus start of the 0.6 m segment")
claims.value("c11_pair_spread", S.pair_spread(p), rtol=1e-6, note="largest over smallest pair diffusivity, minus 1")
SCAN = {}
for name, kw in (("geometric", {"mean": "geometric"}), ("harmonic", {"mean": "harmonic"}),
                 ("d0220", {"d": D_KT}),
                 ("R4", {"ystart": S.run_start(READS, "R4")}), ("R9", {"ystart": S.run_start(READS, "R9")})):
    SCAN[name] = S.eqd_gap(p, **kw)["maxabs"]
    claims.bound(f"c11_eqD_{name}", SCAN[name], max=THR11, basis="chosen", note=f"C11 at reading {name}")
# Dependence on the CHOSEN segment start: both models started together lower in the column, from the
# Maxwell-Stefan column marched down from the 30 cm composition. Reported, not bound.
Z0_SCAN = {"015": 0.15, "0": 0.0}
G0 = {}
for tag, z0 in Z0_SCAN.items():
    for run in ("R1", "R4", "R9"):
        ys = None if run == "R1" else S.run_start(READS, run)
        G0[(run, tag)] = S.eqd_gap(p, ystart=ys, z0=z0)["maxabs"]
        claims.value(f"c11_eqD_{run}_from{tag}", G0[(run, tag)], rtol=1e-6,
                     note=f"C11 with both models started at z = {z0} m; reported, not bound")
assert G0[("R1", "0")] < THR11 and min(G0[("R4", "0")], G0[("R9", "0")]) > THR11, G0
# The same from the column bottom with another single diffusivity, above the arithmetic mean (CHOSEN).
D_ALT = 2.15e-6
G_ALT = {}
for run in ("R1", "R4", "R9"):
    ys = None if run == "R1" else S.run_start(READS, run)
    G_ALT[run] = S.eqd_gap(p, D_ALT, ystart=ys, z0=0.0)["maxabs"]
    claims.value(f"c11_eqD_{run}_from0_D215", G_ALT[run], rtol=1e-6,
                 note="both models started at z = 0, single diffusivity 2.15e-6 m2/s; reported, not bound")
assert max(G_ALT.values()) < THR11, G_ALT
RATE = (G0[("R1", "0")] - G11["maxabs"]) / (M.Z0 - Z0_SCAN["0"])


def eqd_gap_at_dbar(db, K_ks=None):
    """C11 gap with the single diffusivity set to ``db``, minus the threshold."""
    zz = np.array([M.ZT])
    ks = S.column(p, K=K_ks).ode()(zz)
    eq = S.column(p, K=M.kappa_matrix(p, (db, db, db))).ode()(zz)
    return float(np.max(np.abs(eq - ks))) - THR11


def flip_dbar(K_ks=None):
    """The single diffusivity at which the C11 verdict flips, between D23 and the arithmetic mean."""
    r = find_roots(lambda db: eqd_gap_at_dbar(db, K_ks), p["D23"], S.dbar(p), n_scan=8)
    assert len(r["roots"]) == 1 and not r["failed"], r
    return float(r["roots"][0])


FLIP = flip_dbar()
claims.value("c11_flip_dbar", FLIP, rtol=1e-6, unit="m2/s")
TIMES["equal-D and scans"] = time.perf_counter() - t0
print(f"KS vs linearized at the top {C10:.2e}; Xi dropped {C10_NOXI:.2e}")
for (run, tag), v in G0.items():
    print(f"  {run} from z = {Z0_SCAN[tag]:.2f} m: {v:.6g}  margin {THR11 - v:+.2e}")
print(f"equal-D: largest gap {G11['maxabs']:.6g} (at the top: {G11['top']:.6g}), threshold {THR11:.4g}, "
      f"margin {THR11 - G11['maxabs']:.2e}")
for k, v in SCAN.items():
    print(f"  reading {k:9s} {v:.6g}  margin {THR11 - v:.2e}")
show(f"KS and the linearized theory agree at the top within 5e-5 (here {C10:.1e}); with "
     f"$[\\Xi]$ dropped, KS differs from the linearized theory there by {C10_NOXI:.1e}, still inside the bound. **The equal-diffusivity column stays "
     f"within {G11['maxabs']:.2e} of Maxwell-Stefan, against 0.5 x {TOP_AVG} = {THR11:.3e} (margin "
     f"{THR11 - G11['maxabs']:.1e}), {G11['maxabs'] / TOP_AVG:.2f} of Part II's average "
     f"discrepancy between prediction and measurement at the top (a scale only), on the {M.ZT - M.Z0:.1f} m "
     f"segment.** The evaluated gaps increase monotonically to the top. From the R4 and R9 starts it is "
     f"{SCAN['R4']:.2e} and {SCAN['R9']:.2e} (margins {THR11 - SCAN['R4']:.1e}, "
     f"{THR11 - SCAN['R9']:.1e}); with geometric and harmonic means {SCAN['geometric']:.2e} and "
     f"{SCAN['harmonic']:.2e}; at d = 0.0220 m {SCAN['d0220']:.2e} against {G11['maxabs']:.2e}. "
     f"The top composition gap crosses the threshold at a single-diffusivity value of {FLIP:.4e} m2/s, "
     f"between the harmonic mean {S.dbar(p, 'harmonic'):.4e} and the smallest pair diffusivity "
     f"{p['D23']:.4e}. For R1, extending the segment from its baseline start down to the bottom "
     f"increases the maximum gap by about {RATE:.1e} per metre of added length. With both models started together "
     f"at the column bottom (the Maxwell-Stefan column marched back from the {100 * M.Z0:.0f} cm composition, "
     f"CHOSEN) it is {G0[('R1', '0')]:.2e} for R1 (margin {THR11 - G0[('R1', '0')]:.1e}), "
     f"{G0[('R4', '0')]:.2e} for R4 and {G0[('R9', '0')]:.2e} for R9; started at the {100 * Z0_SCAN['015']:.0f} cm station it "
     f"is {G0[('R1', '015')]:.2e}, {G0[('R4', '015')]:.2e} and {G0[('R9', '015')]:.2e}. The verdict "
     f"therefore holds on the {M.ZT - M.Z0:.1f} m segment. For both models started at the column bottom "
     f"with the endpoint at {100 * M.ZT:.0f} cm (CHOSEN), R1 stays within the threshold and R4 and R9 "
     f"exceed it. That verdict belongs to the arithmetic mean, {S.dbar(p):.4g} m2/s: with {D_ALT:.4g} m2/s "
     f"the three gaps are {G_ALT['R1']:.4f}, {G_ALT['R4']:.4f} and {G_ALT['R9']:.4f}, all within the "
     f"threshold, and Part II does not say which average it used.")
show(f"For benzene at the top of the {M.ZT - M.Z0:.1f} m segment, the single diffusivity gives "
     f"{claims['c11_benzene_gap']:+.4f} relative to Maxwell-Stefan, on a rise of "
     f"{claims['c11_benzene_rise']:.4f} over the segment; the largest pair diffusivity is "
     f"{100 * claims['c11_pair_spread']:.1f} % above the smallest.")

# %% [markdown]
# ### R5. Part II Fig. 3, run R1 (DIGITISED)
#
# The page places Example 8.8.1 in run R1 at 30 cm because R1 is the closest benzene read among R1, R4 and R9 at
# that height (CHOSEN; no source states it). The constructed column under reading B with ten sections per metre
# is compared with the increments from 30 to 90 cm of Krishnamurthy and Taylor's predicted R1
# curve; the rule (fixed before the run) is both increments within the difference read error of
# the sidecar. The page reports the differences from the digitised measured increments and counts how many exceed
# the read error; both the measured and the predicted points are digitised from Fig. 3, and no
# agreement with the measurements is claimed.

# %%
DIST = S.run_distances(READS, p["y10"])
for run in ("R1", "R4", "R9"):
    claims.value(f"c12_dist_{run}", DIST[run], rtol=1e-6, note="|printed y10 - Fig. 3 read at 30 cm|")
TOP_B6 = LAD["B"][0]
G_PRED = S.fig3_gaps(TOP_B6, yb, READS, "predicted")
G_MEAS = S.fig3_gaps(TOP_B6, yb, READS, "measured")
KT_PM = S.fig3_increments(READS, "predicted") - S.fig3_increments(READS, "measured")
claims.bound("c12_pred_B", float(np.max(np.abs(G_PRED))), max=U_DIFF, basis="chosen",
             note="reading B, 10 per metre, against KT's predicted R1 increments 30-90 cm; read error of a difference")
claims.count("c12_n_within_pred", U_DIFF - np.abs(G_PRED), 0.0, min_margin=1e-4, relative=False,
             note="increments within the read error")
G_RD = {}
for r in ("A", "L"):
    G_RD[r] = S.fig3_gaps(LAD[r][0], yb, READS, "predicted")
    claims.bound(f"c12_pred_{r}", float(np.max(np.abs(G_RD[r]))), max=U_DIFF, basis="chosen",
                 note=f"reading {r}, the same rule")
EQ_B6 = col_eq.sections_pymrm(6, "B")[0][-1]
G_EQ = S.fig3_gaps(EQ_B6, yb, READS, "predicted")
claims.bound("c12_pred_B_eqD", float(np.max(np.abs(G_EQ))), max=U_DIFF, basis="chosen",
             note="reading B with the single diffusivity, the same rule")
DIST_TOL = abs(p["y20"] - READS[("R1", "toluene", "measured", 30)][0])
claims.value("c12_dist_R1_toluene", DIST_TOL, rtol=1e-6, note="|printed y20 - Fig. 3 read at 30 cm|, R1")
B20_TOP = S.section_ladder(p20, "B", ns=(6,))[0][0]
claims.bound("c12_pred_B_d0220", float(np.max(np.abs(S.fig3_gaps(B20_TOP, yb, READS, "predicted")))),
             max=U_DIFF, basis="chosen", note="reading B at d = 0.0220 m")
claims.value("c12_meas_benzene", G_MEAS[0], rtol=1e-6, note="model minus measured increment, reported")
claims.value("c12_meas_toluene", G_MEAS[1], rtol=1e-6, note="model minus measured increment, reported")
claims.value("c12_kt_pred_minus_meas_benzene", KT_PM[0], rtol=1e-6, note="digitised, reported")
claims.value("c12_kt_pred_minus_meas_toluene", KT_PM[1], rtol=1e-6, note="digitised, reported")
OUT_MEAS = np.abs(np.r_[G_MEAS, KT_PM]) - U_DIFF       # model (B) and KT curve, benzene and toluene
claims.count("c12_n_outside_meas", OUT_MEAS, 0.0, min_margin=1e-4, relative=False,
             note="model and KT predicted increments farther than the read error from the measured ones")
print(f"distances of the printed y10 to the 30 cm reads: " + ", ".join(f"{k} {v:.4f}" for k, v in DIST.items()))
for lab, g in (("B", G_PRED), ("A", G_RD["A"]), ("L", G_RD["L"])):
    print(f"reading {lab}: model minus predicted increment benzene {g[0]:+.4f}, toluene {g[1]:+.4f}")
print(f"reading B: model minus measured {G_MEAS[0]:+.4f}, {G_MEAS[1]:+.4f}; "
      f"KT predicted minus measured {KT_PM[0]:+.4f}, {KT_PM[1]:+.4f}; read error of a difference {U_DIFF:.4f}")
show(f"The printed benzene fraction lies {DIST['R1']:.4f} from the R1 read at 30 cm, against "
     f"{DIST['R4']:.4f} (R4) and {DIST['R9']:.4f} (R9): of these three reads, R4 is the "
     f"next closest, at {DIST['R4'] / DIST['R1']:.0f} times R1's distance. The choice rests on benzene in three of the ten runs: the printed "
     f"toluene fraction lies {DIST_TOL:.4f} from the R1 read (read error "
     f"{READS[('R1', 'toluene', 'measured', 30)][1]:.4f}), and seven runs are not in Fig. 3. Under reading B with ten sections per metre the "
     f"model's 30-90 cm increments differ from Krishnamurthy and Taylor's predicted ones by "
     f"{G_PRED[0]:+.4f} (benzene) and {G_PRED[1]:+.4f} (toluene), {claims['c12_n_within_pred']} of 2 "
     f"within the read error {U_DIFF:.4f}; readings A ({G_RD['A'][0]:+.4f}, {G_RD['A'][1]:+.4f}) "
     f"and L ({G_RD['L'][0]:+.4f}, {G_RD['L'][1]:+.4f}) also meet this read-error test. So does the equal-diffusivity column under reading B "
     f"({G_EQ[0]:+.4f}, {G_EQ[1]:+.4f}): under this reading the R1 increments of Fig. 3 cannot tell the two models apart. Against the digitised measured increments the model differs by "
     f"{G_MEAS[0]:+.4f} and {G_MEAS[1]:+.4f}, and Krishnamurthy and Taylor's own predicted curve "
     f"by {KT_PM[0]:+.4f} and {KT_PM[1]:+.4f}: {claims['c12_n_outside_meas']} of {OUT_MEAS.size} lie "
     f"outside the read error (the model by "
     f"{OUT_MEAS[0]:.4f} and {OUT_MEAS[1]:.4f}, the predicted curve by {OUT_MEAS[2]:.4f} and "
     f"{OUT_MEAS[3]:.4f}). Measured and predicted points are both digitised from Fig. 3; no agreement "
     f"with the measurements is claimed.")

# %%
zz = np.linspace(M.Z0, M.ZT, 121)
prof = ODE(zz)
prof_eq = S.column(p, K=S.k_equal(p)).ode()(zz)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for i, (ax, comp) in enumerate(zip(axes, ("benzene", "toluene"))):
    ax.plot(100 * zz, prof[i], "k-", label="Maxwell-Stefan, continuous")
    ax.plot(100 * zz, prof_eq[i], "k:", label="equal diffusivity, continuous")
    zs = M.Z0 + (M.ZT - M.Z0) * np.arange(7) / 6
    for r, mk in zip(S.RULES, ("o", "s", "^")):
        ys = col0.sections_pymrm(6, r)[0]
        ax.plot(100 * zs, ys[:, i], mk, mfc="none", label=f"6 sections, reading {r}")
    for ser, mk in (("measured", "x"), ("predicted", "+")):
        h = [30, 45, 60, 75, 90]
        ax.plot(h, [READS[("R1", comp, ser, z)][0] for z in h], mk, ms=8,
                label=f"Fig. 3 R1 {ser} (DIGITISED)")
    ax.set_xlabel("height [cm]")
    ax.set_ylabel(f"{comp} mole fraction (model: vapour; Fig. 3: as plotted)")
axes[0].legend(fontsize=7)
fig.suptitle("Constructed segment from the printed point (CHOSEN) and the digitised Fig. 3 R1 points")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Validation
#
# - The check table (156 rows from an independent numpy and scipy script) was asserted before the
#   first result.
# - Film: KS against solve_bvp (bound 1e-8) and against the finite-volume Richardson value (1e-9);
#   the eigen and series routes of $[\Xi]$ (1e-14).
# - Column: the pymrm system against the scipy march (1e-10), the A Richardson extrapolation against
#   solve_ivp (1e-9), the telescoped section balance in flux form (1e-12, an identity).
# - Orders with their round-off companions: the 640-cell film and the march-pymrm gap.
#
# The break table injects one defect per row, through an argument of the same functions, and
# records the value each targeted claim takes.

# %%
t0 = time.perf_counter()
ROWS = {
    "d0220": "Example 8.8.1 at d = 0.0220 m (Part II Table 1)",
    "nocorner": "Example 8.8.1 scored at the nominal inputs only (no rounding corners)",
    "noxi": "KS route only: [Xi] dropped",
    "bint": "KS route only: [B] at the interface composition",
    "gs": "Gilliland-Sherwood Re exponent 0.83 read as 0.80",
    "series": "[Xi] series truncated after -[Phi]/2",
    "fvface": "FV film only: face composition from the bulk-side cell",
    "fvswap": "FV film only: kappa13 and kappa23 exchanged",
    "eqks": "equal diffusivity used as the KS coefficients",
    "area": "pymrm sections only: interfacial area per metre, not per section",
    "AasB": "reading A with the liquid at the entering vapour (= B)",
    "BLasA": "readings B and L with both phases at the section mean (= A)",
    "pisec": "sections only: perimeter d instead of pi d",
    "swapks": "KS route only: kappa13 and kappa23 exchanged",
    "d23": "single diffusivity = D23 for all pairs",
    "figswap": "Fig. 3: toluene read where benzene is meant",
    "figseries": "Fig. 3: the predicted series read where the measured is meant",
}
claims.define_rows(list(ROWS.values()))
R = ROWS
BROKEN = []


def brk(row, name, value):
    """Record a break row through the claims API and keep it for the printed table."""
    BROKEN.append((row, name, value, claims.breaks(row, name, value)))


# R1
e20 = S.example_881(p, HALF, OUT, d=D_KT)
brk(R["d0220"], "c1_n_within_corners", e20["n_within"])
brk(R["d0220"], "c1_n_round", e20["n_round"])
enc = S.example_881(p, HALF, OUT, corners=False)
enc20 = S.example_881(p, HALF, OUT, d=D_KT, corners=False)
brk(R["nocorner"], "c1_n_within_corners", enc["n_within"])
brk(R["nocorner"], "c1_n_within_corners_d0220", enc20["n_within"])
# R2
for key, kw in (("noxi", {"xi_on": False}), ("bint", {"b_at": "interface"})):
    nb = S.point_fluxes(p, ks_kw=kw)[0]
    brk(R[key], "c2_relgap_routes", S.relgap_routes(nb, N_LIN, N_TSP, N_KS))
    brk(R[key], "c2_bvp_gap", float(np.max(np.abs(N_BVP - nb)[:2] / np.abs(nb[:2]))))
pgs = dict(p, gs_re=0.80)
ngs = S.point_fluxes(pgs)[0]
for i in range(3):
    brk(R["gs"], f"c2_N{i + 1}_KS", ngs[i])
brk(R["series"], "c4_xi_routes",
              float(np.max(np.abs(XI_E - M.xi_matrix(PHI, "series", series_terms=1)))))
# R2, FV film
fb = S.fv_study(p, N_KS, face="left")
brk(R["fvface"], "c3_order_min", fb["order_min"])
brk(R["fvface"], "c3_order_max", fb["order_max"])
brk(R["fvface"], "c3_rich_gap", fb["rich_gap"])
brk(R["fvface"], "c3_companion", S.fv_companion(p, N_KS, fb["vals"], face="left")["ratio"])
brk(R["fvface"], "c3_err8", float(np.max(np.abs(fb["vals"][0] - N_KS)[:2] / np.abs(N_KS[:2]))))
fs = S.fv_study(p, N_KS, swap=True)
brk(R["fvswap"], "c3_rich_gap", fs["rich_gap"])
# R3
Keq = S.k_equal(p)
nq = M.flux_ks(yb, yi, Keq)[0]
brk(R["eqks"], "c5_keff_spread", S.coefficient_spread(nq, yb, yi)[1])
eq_e = E_EQ
brk(R["eqks"], "c5_E_spread", eq_e.max() / eq_e.min() - 1)
brk(R["d23"], "c5_N1_eqD_ratio", M.flux_ks(yb, yi, S.k_equal(p, "D23"))[0][0] / N_KS[0])
# R4: sections
yb6 = col0.sections_pymrm(6, "B", area_per_metre=True)[0][-1]
yb96 = col0.sections_pymrm(96, "B", area_per_metre=True)[0][-1]
brk(R["area"], "c6_gap_n6", float(np.max(np.abs(MARCH[6][-1] - yb6))))
brk(R["area"], "c6_balance", col0.balance_residual(col0.sections_pymrm(12, "A", area_per_metre=True)[0], "A", 12))
brk(R["area"], "c6_gap_n96", float(np.max(np.abs(MARCH[96][-1] - yb96))))
brk(R["area"], "c7_roundoff_ratio",
              min(LM[r]["finest_diff"] for r in S.RULES) / max(float(np.max(np.abs(MARCH[96][-1] - yb96))), 1e-15))
TA = {r: S.section_ladder(p, r, ns=(6, 12), area_per_metre=True)[0] for r in S.RULES}
for r in S.RULES:
    brk(R["area"], f"c9_change_{r}", float(np.max(np.abs(TA[r][0] - TA[r][1]))))
brk(R["area"], "c7_B_minus_L", TA["B"][0][0] - TA["L"][0][0])
brk(R["area"], "c9_err_B", float(np.max(np.abs(TA["B"][0] - YTOP))))
ta = S.section_ladder(p20, "B", ns=(6, 12), area_per_metre=True)[0]
brk(R["area"], "c9_change_B_d0220", float(np.max(np.abs(ta[0] - ta[1]))))
lad_ab = S.section_ladder(p, "B")[0]           # reading A replaced by B
mab = S.ladder_metrics(lad_ab, 0)
brk(R["AasB"], "c7_A_order_min", mab["order_min"])
brk(R["AasB"], "c7_A_order_max", mab["order_max"])
brk(R["AasB"], "c7_A_minus_B", lad_ab[0][0] - LAD["B"][0][0])
mba = S.ladder_metrics(S.section_ladder(p, "A")[0], 1)   # readings B and L replaced by A
for r in ("B", "L"):
    brk(R["BLasA"], f"c7_{r}_order_min", mba["order_min"])
    brk(R["BLasA"], f"c7_{r}_order_max", mba["order_max"])
bpi = S.section_ladder(p, "A", ns=(48, 96), perim_factor=1 / np.pi)[0]
brk(R["pisec"], "c8_richA_vs_ode", float(np.max(np.abs(S.richardson_a(bpi) - YTOP))))
# R4: exact against linearized, equal diffusivity
Ksw = M.swap_13_23(K)
brk(R["swapks"], "c10_ks_vs_lin", S.ks_vs_lin_top(p, K_ks=Ksw)[0])
brk(R["bint"], "c10_ks_vs_lin", S.ks_vs_lin_top(p, ks_kw={"b_at": "interface"})[0])
brk(R["swapks"], "c10_noxi_vs_lin", S.ks_vs_lin_top(p, ks_kw={"xi_on": False}, K_ks=Ksw)[0])
brk(R["swapks"], "c11_flip_dbar", flip_dbar(K_ks=Ksw))
g23 = S.eqd_gap(p, "D23")["maxabs"]
brk(R["d23"], "c11_eqD", g23)
brk(R["d23"], "c11_benzene_gap", S.eqd_gap(p, "D23")["y1_top"])
brk(R["d23"], "c11_pair_spread", S.pair_spread(p, (p["D23"],) * 3))
brk(R["eqks"], "c11_benzene_rise", col_eq.ode()(M.ZT)[0] - yb[0])
brk(R["d23"], "c11_ratio_to_top_avg", g23 / TOP_AVG)
brk(R["d23"], "c11_eqD_geometric", g23)
brk(R["d23"], "c11_eqD_harmonic", g23)
brk(R["d23"], "c11_eqD_d0220", S.eqd_gap(p, "D23", d=D_KT)["maxabs"])
for run in ("R4", "R9"):
    brk(R["d23"], f"c11_eqD_{run}", S.eqd_gap(p, "D23", ystart=S.run_start(READS, run))["maxabs"])
for (run, tag), z0 in ((k, Z0_SCAN[k[1]]) for k in G0):
    ys = None if run == "R1" else S.run_start(READS, run)
    g_d23 = S.eqd_gap(p, "D23", ystart=ys, z0=z0)["maxabs"]
    brk(R["d23"], f"c11_eqD_{run}_from{tag}", g_d23)
    if tag == "0":
        brk(R["d23"], f"c11_eqD_{run}_from0_D215", g_d23)
# R5
top_pi = S.section_ladder(p, "B", ns=(6,), perim_factor=1 / np.pi)[0][0]
gpi = S.fig3_gaps(top_pi, yb, READS, "predicted")
brk(R["pisec"], "c12_pred_B", float(np.max(np.abs(gpi))))
brk(R["pisec"], "c12_n_within_pred", int(np.sum(U_DIFF - np.abs(gpi) > 0)))
gpm = S.fig3_gaps(top_pi, yb, READS, "measured")
brk(R["pisec"], "c12_meas_benzene", gpm[0])
brk(R["pisec"], "c12_meas_toluene", gpm[1])
for r in ("A", "L"):
    tr = S.section_ladder(p, r, ns=(6,), perim_factor=1 / np.pi)[0][0]
    brk(R["pisec"], f"c12_pred_{r}", float(np.max(np.abs(S.fig3_gaps(tr, yb, READS, "predicted")))))
tr = S.section_ladder(p20, "B", ns=(6,), perim_factor=1 / np.pi)[0][0]
brk(R["pisec"], "c12_pred_B_d0220", float(np.max(np.abs(S.fig3_gaps(tr, yb, READS, "predicted")))))
tr = S.section_ladder(p, "B", ns=(6,), perim_factor=1 / np.pi, K=S.k_equal(p))[0][0]
brk(R["pisec"], "c12_pred_B_eqD", float(np.max(np.abs(S.fig3_gaps(tr, yb, READS, "predicted")))))
rs = S.fig3_reads(fig3_table, swap_components=True)
ds = S.run_distances(rs, p["y10"])
for run in ("R1", "R4", "R9"):
    brk(R["figswap"], f"c12_dist_{run}", ds[run])
brk(R["figswap"], "c12_dist_R1_toluene", abs(p["y20"] - rs[("R1", "toluene", "measured", 30)][0]))
kps = S.fig3_increments(rs, "predicted") - S.fig3_increments(rs, "measured")
brk(R["figswap"], "c12_kt_pred_minus_meas_benzene", kps[0])
brk(R["figswap"], "c12_kt_pred_minus_meas_toluene", kps[1])
g_ser = S.fig3_gaps(TOP_B6, yb, READS, "predicted")     # measured increments taken from the predicted series
kp_ser = S.fig3_increments(READS, "predicted") - S.fig3_increments(READS, "predicted")
brk(R["figseries"], "c12_meas_benzene", g_ser[0])
brk(R["figseries"], "c12_meas_toluene", g_ser[1])
brk(R["figseries"], "c12_kt_pred_minus_meas_benzene", kp_ser[0])
brk(R["figseries"], "c12_n_outside_meas", int(np.sum(np.abs(np.r_[g_ser, kp_ser]) - U_DIFF > 0)))
TIMES["break table"] = time.perf_counter() - t0
print(f"{'row':70s} {'claim':32s} {'value with the defect':>22s} caught")
for row, name, value, caught in BROKEN:
    print(f"{row[:70]:70s} {name:32s} {float(value):22.4g} {caught}")
print(f"{sum(c for *_, c in BROKEN)} of {len(BROKEN)} row-claim pairs caught; C10 under the [B]-at-interface "
      f"row: margin {[float(v) for r, n, v, c in BROKEN if n == 'c10_ks_vs_lin' and r == R['bint']][0] - 5e-5:.1e} "
      "above the 5e-5 bound (the kappa13-kappa23 row is the one relied on)")

# %% [markdown]
# ## What pymrm adds
#
# Two things, stated plainly. The finite-volume Maxwell-Stefan film (`construct_grad`,
# `construct_div`, `NumJac`, `newton`) adds nothing beyond the Krishna-Standart closed form here:
# the film is nearly linear, and the closed form is exact for it. It is an independent check of
# the closed form and of the singular-$[\Phi]$ reading, with its order measured. The column of
# sections is one `NumJac`/`newton` system over all sections, layout `(n, 2, 3)`; for reading B a
# sequential scipy march agrees at the top for 6 and 96 sections, so the monolithic solve is a convenience here,
# not a necessity. What the page itself adds is the size of the
# equal-diffusivity gap on one segment (that the gap is insignificant for this mixture is Part II's
# finding), the reading of Krishnamurthy and Taylor's section
# rules as quadratures with measured orders, a numerical check of the book's singular-$[\Phi]$
# statement with a second route for $[\Xi]$, and the side-by-side scores of the conflicting
# printed readings (diameter, averaging rule).

# %% [markdown]
# ## Reuse
#
# - Another ternary vapour film with $N_t = 0$ in a wetted-wall tube: in a new cell below the last one, copy the
#   dictionary, `q = dict(p, D12=..., ...)`, with your values for its 14 inputs, and call
#   `S.point_fluxes(q)`; it returns the exact, the linearized and the book's fluxes (the last needs
#   pair diffusivities that are not all equal) and the iteration count. The coefficients come from the
#   Gilliland-Sherwood correlation with the tube diameter `d`, which Part II (p. 459) uses for its wetted-wall
#   columns and replaces by another correlation for trays; for another apparatus pass your own `K` to
#   `M.flux_ks`. Leave `printed-numbers.csv` as it is: the check table compares with its
#   values and stops the notebook. For a film of known thickness $\ell$ pass $c_t D_{ik}/\ell$ as `K`
#   to `M.flux_ks`, with `np.inf` on the diagonal. A nonzero total flux requires the $N_t \bar y$ term
#   and a closure for $N_t$.
# - One diffusivity or three for your mixture: `S.eqd_gap(q)["maxabs"]` is the largest gap for the
#   arithmetic mean on the 0.6 m segment at total reflux, with volatilities from the bulk and interface
#   compositions in `q`. It depends on the height. For another one take
#   `a = M.Column(q, zt=...).ode()` and `b = M.Column(q, K=S.k_equal(q), zt=...).ode()` and compare `a(z)`
#   with `b(z)` at all heights, not only at the top: high in a tall column both approach the pure most
#   volatile component, and the gap at the top becomes small again. For a design a small gap is not
#   enough: Part II (p. 464) prefers a comparison of product compositions or of numbers of stages.

# %%
# Two heights for the second bullet, computed with the calls it names.
def _gap_over_height(zt, mean="arithmetic"):
    a = M.Column(p, zt=zt).ode()
    b = M.Column(p, K=S.k_equal(p, mean), zt=zt).ode()
    g = np.max(np.abs(a(np.linspace(M.Z0, zt, 601)) - b(np.linspace(M.Z0, zt, 601))), axis=0)
    return g[-1], g.max()

(_top_a, _max_a), (_top_b, _max_b) = _gap_over_height(0.9), _gap_over_height(8.3)
display(Markdown(
    f"For this page's mixture, the largest difference in any mole fraction between the two columns is, at the top, "
    f"{_top_a:.4f} for `zt=0.9` and {_top_b:.4f} for `zt=8.3`, and over the whole height {_max_a:.4f} and {_max_b:.4f}."))
claims.value("reuse_gap_max_8p3", _max_b, rtol=1e-4, note="largest equal-D difference over the height, zt = 8.3 m")
claims.breaks(R["d23"], "reuse_gap_max_8p3", _gap_over_height(8.3, "D23")[1])

# %% [markdown]
# - If a call stops with "fixed point did not converge", first pass `ks_kw={"tol": 1e-12}` to `M.Column` or
#   `S.point_fluxes`, or `tol=1e-12` to `M.flux_ks`: the default of 2e-15 can lie below round-off. If a film
#   stops again, the iteration is too slow or does not converge. This can happen for large composition
#   differences when the largest and the smallest coefficient in `K` differ by a factor of about 2.5 or
#   more: use `M.flux_bvp(yb, yi, K)`. `S.eqd_gap` takes no
#   tolerance; use the two `M.Column` calls above instead.
# - Another column at total reflux: `M.Column(q, K=..., alpha=..., ystart=..., z0=..., zt=...)` takes the
#   binary coefficients, the volatilities, the start and the heights of bottom and top; flow and
#   perimeter follow from `G`, `d`, `rho` and `ct`. `sections_pymrm(n, "A")` and `ode()` both run to
#   `zt`. A column that draws a product needs an operating line in place of $x = y$;
#   with a liquid-phase resistance the interface compositions and the interface temperature, which sets
#   the K values, become unknowns of the per-section block: seven for three components. The block gains
#   the liquid rate equations (Part I Eq. 28, two rows), the equilibrium relations (Eq. 25, three) and the
#   sums (Eq. 26, two). With relative volatilities, as in `M.y_eq`, the temperature and the sum of the
#   vapour fractions drop out: six unknowns, six rows. With a volatility that depends on composition and no liquid-phase resistance, set
#   `M.y_eq` to your own function of `x` and `alpha`. `x` has the components on its last axis
#   (`x[..., 0]` is component 1); the result must sum to one.
# - Section rules: reading A is the midpoint rule; use it when the sections are a discretisation
#   of a continuous contactor, not for a tray. On the constructed column, B and L give first-order convergence at the top.
# - Related pages: `A4.8` (Stefan tube film, $N_3 = 0$), `A4.9` (Duncan and Toor, ternary
#   diffusion in a two-bulb cell), `A4.2`, `F3.5`.

# %%
TIMES["total"] = time.perf_counter() - T_START    # kept for the build log, not printed (kernel-dependent)

# %%
# The numbers of the opening, checked against their claims.
claims.says("22 %", "c11_pair_spread")
claims.says("0.0017", "c11_eqD")
claims.says("0.049", "c11_benzene_rise")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

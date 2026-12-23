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
# title: "Geisselbrecht et al. (2024): carrier evaporation, liquid residence time and hydrogen release from perhydro-dibenzyltoluene"
# description: "A fixed bed releases hydrogen from a liquid carrier that evaporates with the hydrogen. Whether the residence time of a tank follows the liquid that is left, which the paper does not state, changes the release by 13 % at 280 °C and 1 bar and moves the best pressure; it can explain why two model outputs of the paper differ there, but not uniquely."
# categories: [sec:D, struct:S2, struct:S3, tier:T1, data:tier2]
# date: 2026-12-23
# ---
#
# # Geißelbrecht et al. (2024): carrier evaporation, liquid residence time and hydrogen release from perhydro-dibenzyltoluene
#
# **Catalog ID:** `D3.13` · **Structures:** `S2`, `S3` · **Tier:** T1
#
# Perhydro-dibenzyltoluene (H18-DBT) is a liquid that stores hydrogen. Over a hot platinum catalyst it gives off nine
# H₂ per molecule, and some of the liquid evaporates into that hydrogen. Geißelbrecht et al. model the
# bed as ten stirred tanks in series.
#
# **The model of Geißelbrecht et al. (2024) for a bed that releases hydrogen from a liquid carrier gives 13 % more at 280 °C and 1 bar if the residence time grows as liquid evaporates than if the feed fixes it.** The paper prints this time with the feed flow and does not say whether each tank recomputes it. With one set of constants, Table 2 (points 1 to 4) fits the fixed time, Fig. 10 the growing one: one possible reason why they differ. In plug flow, with equal volatility and the vapour removed, evaporation caps the release at 0.52 to 0.55 of complete at 306 °C, 2 bar; mixing can pass that.
#
# - With the second choice the best pressure at 280 °C is 1.02 bar, just inside the range, instead of 1.40 bar. The next best of the four pairings of the two
#   choices has 7.97 times the misfit of the pairing named above.
# - A fixed time in both outputs, with a second vapour pressure curve behind Fig. 10 (0.50 times the first at 280 °C), has 1.82 times the misfit of the pairing when that, too, may have a second curve.
# - Point 5 of Table 2 fits neither choice: with it included, and with separate rate constants for Fig. 10, the pairing leads the next best one by a factor of only 1.03 in misfit.
#
# A design calculation for such a bed has to say which choice it uses.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.13-geisselbrecht-lohc-evaporation"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_grad, construct_div, NumJac, newton,
# compute_boundary_values, checks.observed_orders and checks.find_roots.
import contextlib
import io
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from pymrm.checks import check_jacobian
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
COLOR = {"time": "C0", "holdup": "C1"}
LABEL = {"time": "time fixed by the feed", "holdup": "constant liquid hold-up"}


def say(text):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# A liquid organic hydrogen carrier is hydrogenated where hydrogen is available and dehydrogenated where it is needed.
# The release from H18-DBT is endothermic, needs about 300 °C and is limited by equilibrium: low pressure helps. But low pressure
# also makes the carrier evaporate. The degree of dehydrogenation (DoDH) then has two values: that of the liquid that leaves the
# bed, and the overall one, hydrogen released over hydrogen fed.
#
# Geißelbrecht et al. measured the release in a cuboid bed with a free gas space above the catalyst and built a model with
# evaporation. The paper already says that evaporation "decreases the maximum amount of releasable hydrogen in this
# reactor concept" (p. 6) and that it "shifts the best reaction conditions to higher pressures at
# higher temperatures" (p. 7). This page asks how much, through which quantity, and whether the printed equations are enough
# to repeat the calculation. Dynamic operation of this carrier system was studied by Fikrt et al. (2017), which prints no rate law; it is background here.

# %% [markdown]
# ## The published model
#
# | equation | page | content |
# |---|---|---|
# | 1 | 3 | $c_{18} = (\rho/M)(1-x)$, $x$ the DoDH of the liquid |
# | 2 | 3 | $K_{eq} = x_e/(1-x_e)$, with $x_e$ from a cited correlation |
# | 3 | 3 | $r = k_0 C e^{-E_a/RT}\,[c_{18} - (c_{18,0}-c_{18})/K_{eq}]$, $C = m_{cat}w_{Pt}/V$ |
# | 5 | 5 | $V = m_{cat}\,\varepsilon/\rho_{bulk} + V_{pore}\,m_{cat}$, the void volume of the bed |
# | 6 | 6 | $\tau = \varphi V/\dot V$ |
# | 7, 8 | 6 | $\dot V_i = (M/\rho)\,\dot n_i$, $\;\dot n_{k,i} = \dot n_{k,i-1} + \nu_k\,\tau_i\,r_i\,\dot V_i$ |
# | 9 | 6 | $x_k\gamma_k P_k^{LV} = y_k P$ (Raoult's law with activity coefficients) |
#
# In every tank the liquid reacts first; then the released hydrogen takes carrier vapour along until it is saturated. "As the
# released hydrogen and the evaporated Hx–DBT leave the catalyst bed, only the liquid molar flow of the previous CSTR
# enters the next CSTR" (p. 5).
#
# **The open line.** Eq. 6 prints the flow with the subscript H18-DBT, which the paper also uses for the feed; Eqs. 7 and 8 write the liquid flow of a tank with another subscript, Hx-DBT. Read literally, Eq. 6 is the first rule below. But Eq. 8 gives $\tau$ and the liquid
# flow the index $i$ of the tank, and the text does not say whether $\tau_i$ is computed again as the liquid flow falls. The two rules are
#
# - **time fixed by the feed:** every tank has the same $\tau$, so a gram of catalyst releases less hydrogen when less liquid passes it;
# - **constant liquid hold-up:** $\tau_i = \varphi V_i/\dot V_i$ grows as the liquid flow falls, so the release per gram depends on composition alone.
#
# **The same model per mole of carrier fed** (the page's algebra). Let $n$ be the liquid molar flow, $X$ the overall DoDH, $K = P_{18}/p$,
# $a = P_0/P_{18}$ the volatility ratio with the activity coefficients inside the pressures, $m = 1 - x + a x$, and $z$ the catalyst fraction. Then
#
# $$\frac{dX}{dz} = \mathrm{Da}\,h\left(1-\frac{x}{x_e}\right),\qquad
#   \frac{dn}{dz} = -\frac{9Km}{1-Km}\,\frac{dX}{dz},\qquad
#   h = n \;\text{(fixed time)}\;\;\text{or}\;\; h = 1\;\text{(hold-up)},$$
#
# with $\mathrm{Da} = S\,k(T)\,m_{cat}w_{Pt}\,\varphi/\dot V_{feed}$. The void volume cancels. $S$ is the ratio of the liquid density in the bed to that of the feed, which
# the paper does not print. For $N$ tanks the same balances hold with differences, the rate at the outlet of the tank.
#
# **The relation (not in the paper).** With equal volatility, $a = 1$, both balances contain the same rate. Dividing them removes it:
# $n = e^{-\epsilon x}$ and
#
# $$X = \frac{1-e^{-\epsilon x}}{\epsilon},\qquad \epsilon = \frac{9P_v}{p-P_v}.$$
#
# It holds in plug flow, for every rate law and both rules, if the gas is saturated and leaves the liquid for good where it forms. Its largest value, at
# $x = x_e$, is the limit of the release. If all vapour stays in contact with the liquid instead, the two phases have one composition, so $X = x$ and
# the limit is $x_e$ (as long as liquid is left, $\epsilon x_e < 1$).
#
# | symbol | code |
# |---|---|
# | $x$, $X$, $n$ | returned by `tanks`, `plug_equal`, `Bed.solve` |
# | Da, $K$, $x_e$, $a$ | `Group` |
# | rule for $h$ | `hold="time"` or `"holdup"` |
# | $\epsilon$; $X(x)$ | `eps_of`; `released` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** the constants of the next cell, Table 1, Table 2 and the figures.
#
# **Cited, not printed:** vapour pressures, activity coefficients, the equilibrium correlation and the liquid density. **Not stated:** whether the residence time of Eq. 6 is computed again from tank to tank.
# The page therefore fits what it needs (Result 2) and reads the vapour pressure from Table 2
# where that is enough (Result 5).
#
# **Assumptions of the paper that matter here:** uniform temperature and pressure; one lumped reaction; released gas and vapour leave
# at once. The equilibrium is taken at the total pressure, although the gas holds carrier vapour, so the hydrogen partial pressure is $p - P_v$; the
# effect grows with evaporation and is computed in Result 5.
#
# **CHOSEN by the page:** hydrogen dissolved in the liquid is left out (the paper includes it, p. 6); one constant $S$ for all temperatures; the activity coefficients are part of
# $P_{18}$ and $P_0$, with one ratio $a$ for all temperatures; $\ln K_{eq}$ as a function with five constants of $1/T$ and $\ln p$; the weights of the joint fit (0.01 Nl/min on Fig. 10, 0.0015
# on the DoDH values and 0.002 on the equilibria of Table 2); a tank that evaporates all its liquid releases what its feed can carry off, and the tanks after it are empty;
# axial dispersion acts on the mole fraction between closed ends; the dimensionless test condition Da = 0.6, $K$ = 0.12,
# $x_e$ = 0.734; and every threshold of a verdict.

# %%
P = M.PAPER
print(f"k0 {P.k0:g} m3/(kg Pt s), Ea {P.Ea / 1e3:g} kJ/mol (p. 3); catalyst {P.m_cat * 1e3:g} g with {100 * P.w_pt:g} wt% Pt (Fig. 9)")
print(f"hold-up phi {P.phi}, bulk density {P.rho_bulk} g/cm3, bed porosity {P.porosity}, pore volume {P.v_pore} cm3/g (p. 6); {P.tanks} tanks (p. 5)")
print(f"void volume (Eq. 5) {P.void_volume():.1f} cm3, of which pores {P.v_pore * P.m_cat * 1e3:.0f} cm3; liquid {P.phi * P.void_volume():.0f} cm3")

# %% [markdown]
# ## The data
#
# - **Table 2** (transcribed) with the operation points from the legend of Fig. 9. The liquid and overall DoDH are **output of the paper's model**, not measurements.
# - **Fig. 9** (VECTOR READ): measured and modelled hydrogen flow at the same five points. The measured flows are the only measurements of the release used here. The paper prints no measurement uncertainty; the dashed lines in Fig. 9, "error +/- 15 %", are the deviation of the model from the measurement, which the text gives as less than 15 % (p. 6).
# - **Fig. 10** (DIGITISED from a raster): the modelled flow against temperature and pressure, 81 vertices of its mesh, reading error 0.01 to 0.02 Nl/min, and the grey levels of its legend.
# - **Figs. 4 and 5** (VECTOR READ): the Arrhenius line, and calculated batch curves at 310 °C.
# - **Table 1** (transcribed): tracer results at 280 and 310 °C.
#
# Figs. 6 and 7 (tracer runs) are not used, apart from their summary in Table 1. The flow of Table 1 at 280 °C and 2 bar, 1.5 Nl/min, belongs to the same
# condition as point 3 of Fig. 9; the paper explains that it was measured after several hours on stream (p. 5). It enters the break table.
#
# **Conflicts in the paper.** Point 5 is at 306 °C in the legend of Fig. 9 and at 310 °C in the text of p. 7; the page uses 306 °C and scores 310 °C as a variant.
# Eq. 9 prints $\gamma_k$ on the right side where the text defines $y_k$, and the bulk density has the unit g cm⁻¹. The other conflicts are results
# below.

# %%
FILES = {k: f"geisselbrecht2024-{k}.csv" for k in ("table1", "table2", "fig4", "fig5", "fig9", "fig10", "fig10-greys")}
RAW = {k: load_data(f, page=PAGE) for k, f in FILES.items()}
print(cite_data(load_meta(FILES["table2"], page=PAGE)))
D = M.Data.from_tables(*(RAW[k] for k in ("table1", "table2", "fig4", "fig5", "fig9", "fig10")))
print(RAW["table2"].assign(measured=D.measured, modelled=D.modelled).to_string(index=False))
print(f"flow at complete release, from Fig. 9 (modelled) and Table 2: {D.full_flow:.3f} Nl/min per 10 mL/min of feed")

# %% [markdown]
# ## PyMRM implementation
#
# The tanks are a march: one equation per tank, solved by a safeguarded Newton iteration that is vectorised over all conditions
# (`tanks` in `model.py`), so that a fit to Table 2 and Fig. 10 takes about a second. That is NumPy. pymrm supplies the same model at any axial mixing (`Bed`):
#
# - unknowns: the liquid flows of H18-DBT and H0-DBT, shape `(N, 2)`, space first;
# - `construct_convflux_upwind` with the inlet flow as a Dirichlet value and `{"outflow": True}` at the outlet. First-order upwind cells with this outlet
#   *are* stirred tanks in series: ten cells give the paper's ten tanks. A zero-gradient outlet does not, because it extrapolates the outlet value;
# - `construct_grad` and `construct_div` for axial dispersion;
# - `NumJac(shape, axes_diagonals=[0])`, because the rate under the first rule reads the liquid flow of the cell upstream;
# - `newton`, and `checks.observed_orders`, `checks.find_roots` and `checks.check_jacobian` for the tests.
#
# Before any result, the page's functions must reproduce a table of check values from a separate script.

# %%
_s = time.time()
CV, ROUTE = M.check_rows(D)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
TIMES["check table"] = time.time() - _s
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol")
bed = M.Bed(10)
_c = np.column_stack([np.linspace(0.9, 0.4, 10), np.linspace(0.05, 0.3, 10)]).reshape(-1, 1)


def _residual(c):
    s, J = bed.jac(lambda y: bed.source(y, M.TC, "time", 13.0), c.reshape(bed.shape))
    return bed.lin @ c.reshape(-1, 1) + bed.rhs + s.reshape(-1, 1), bed.lin + J


_j = check_jacobian(_residual, _c)
assert _j["ok"]
print(f"check_jacobian: relative mismatch below 1e-4 (here {_j['max_rel_error']:.0e})")
B = {}
for _n in M.STUDIES:
    _s = time.time()
    B |= M.run(M.C0, (_n,), D, RAW["fig10-greys"])
    TIMES[_n] = time.time() - _s
assert B["c1_gap"] < 1e-9 and B["c12_gap"] < 1e-10 and B["c14_gap"] < 1e-6, "stop rule"

# %% [markdown]
# ## Results
#
# ### R1. Two outputs of one model that differ
#
# Table 2 and Fig. 9 give the model's result at five conditions, Fig. 10 on a mesh of temperature and pressure for the same feed
# (10 mL/min) and catalyst mass (200 g). Three of the five conditions lie on the mesh.

# %%
_surf = B["surface"]
print("condition            Fig. 9, modelled   Fig. 10   difference   measured (Fig. 9)   Nl/min")
for _i in (0, 2, 4):
    _T, _p = D.T[_i] - M.T0, D.p[_i]
    print(f"{_T:.0f} C, {_p:.0f} bar          {D.modelled[_i]:.3f}            {_surf[_T, _p]:.3f}      {_surf[_T, _p] - D.modelled[_i]:+.3f}        {D.measured[_i]:.3f}")
say(f"**The grey level is enough.** The corner of the surface at 280 °C and 1 bar has the grey of the legend band from 2.2 to 2.8 Nl/min. The legend is rounded: "
    f"equal steps put the lower end at {B['n1_level']:.2f}. Table 2 and Fig. 9 give {D.modelled[0]:.3f} at that condition, {B['n1_band']:.2f} Nl/min lower than the band. "
    f"This comparison needs no measurement of the drawing. The mesh reading gives {B['n1_fig10']:.3f} Nl/min, a difference of {B['n1_diff']:.3f} (reading error 0.01 to 0.02).")
say(f"**The surface falls from 1 bar.** The text says that \"the optimal reaction pressure shifts to 1.5 bar at a temperature of 280 °C (Figure 10)\" (p. 7). "
    f"In the figure the flow at 280 °C falls from {_surf[280.0, 1.0]:.2f} at 1 bar to {_surf[280.0, 1.5]:.2f} at 1.5 bar and {_surf[280.0, 2.0]:.2f} at 2 bar. The first step, {B['n1_fall']:.3f} Nl/min, is three "
    f"or more times the reading error. On this mesh of 0.5 bar the best pressure of the drawn surface at 280 °C is therefore 1 bar, the edge of the range.")
say("So something in the calculation differs between the two outputs. The next result asks whether the open residence-time rule can be that difference.")

# %% [markdown]
# ### R2. Which rule each output can go with
#
# **Table 2 alone.** Points 1 and 3 have the same temperature and feed, points 1 to 4 span 260 to 291 °C. Under each rule every point needs one value of $S$; with the right rule it should be the same value.
# The second test fits four constants (the vapour pressure at 280 °C, its temperature slope, $S$ and $P_0/P_{18}$) to the eight conversions of points 1 to 4.

# %%
_hold = M.rate_factors(D, "holdup")
print("S needed by point:         " + "".join(f"{i + 1:8d}" for i in range(5)))
for _h, _S in (("time", B["S_time"]), ("holdup", _hold)):
    print(f"{LABEL[_h]:<26} " + "".join(f"{v:8.3f}" for v in _S) + f"   spread of points 1 to 4: {np.ptp(_S[:4]) / _S[:4].mean():.3f}")
_time = {i: M.table_fit(D, "time", i)[0] for i in (False, True)}
say(f"**Points 1 to 4 coincide with a time fixed by the feed.** The $S$ they need differs by {100 * B['c6_spread']:.1f} % of its mean from the smallest to the largest. With four free constants this rule leaves an rms of {_time[False]:.4f} "
    f"(rate at the outlet of a tank) or {_time[True]:.4f} (at the inlet) on the eight conversions; the constant hold-up leaves {B['c7_outlet']:.4f} or {B['c7_inlet']:.4f}, and {B['c7_free_Ea']:.4f} at best when the activation energy is "
    f"free as well (threshold 0.008, a margin of {100 * (B['c7_free_Ea'] / 0.008 - 1):.0f} %). The digits of the table are worth about 0.0003.")
say(f"**No fitted number.** With the line drawn in Fig. 4, the 15.5 min of Table 1, the hold-up 0.65 and ten tanks, the first rule gives liquid DoDH values of "
    + ", ".join(f"{v:.3f}" for v in B["nofit"][:4]) + f" for points 1 to 4, within {B['c8_max']:.4f} of the table. This is not proof, since the rounding of the printed bed data alone lets $S$ be anything from {M.bed_factor_range()[0]:.2f} to {M.bed_factor_range()[1]:.2f}, and the printed $k_0$ and $E_a$, "
    f"which are {100 * (1 - 1 / CV['k_280C_line_over_printed']) * -1:.0f} % faster at 280 °C than the drawn line, miss by up to {np.abs(M.no_fit(D, True) - D.liquid)[:4].max():.3f}.")
say(f"**Point 5 is a miss.** At 306 °C it needs {B['c6_S5']:.2f} times the $S$ of the others, and the calculation without a fitted number gives {B['nofit'][4]:.3f} instead of {D.liquid[4]:.3f}. If all five points are fitted, the smaller rms of outlet and inlet rate is "
    f"{B['five_time']:.4f} (fixed time) against {B['five_holdup']:.4f} (hold-up). The page has no explanation. The paper's text adds one statement on this point: equilibrium \"is almost reached in the liquid phase\" at 70 % of the reactor volume (p. 6), while Table 2 ends at {D.liquid[4]:.3f} of a possible {D.equilibrium[4]:.3f}; the page does not test whether the two come from one run.")
say(f"**A third reading of Table 2.** If the time is fixed by the feed and the concentrations are also taken per volume of feed, points 1 to 4 are fitted to {B['feed_volume_rms']:.4f}, almost as well. "
    "So the table speaks against a constant hold-up more clearly than it speaks for one other rule.")

# %% [markdown]
# **Table 2 and Fig. 10 together.** Ten constants describe everything unprinted that this model keeps: $S$, a correction to $E_a$, the vapour pressure of H18-DBT at 280 °C and its slope,
# $P_0/P_{18}$, and five for $\ln K_{eq}$. They are fitted to 94 numbers: 81 vertices of Fig. 10, 8 conversions of points 1 to 4, and the 5 printed equilibria. Each output
# may follow either rule, which gives four pairings. The misfit is half the sum of squares over the weights. In a second set, Fig. 10 may have its own $S$ and activation energy (12 constants).

# %%
_name = lambda k: f"{LABEL[k[0]]} / {LABEL[k[1]]}"   # noqa: E731
print("rule of Table 2 / rule of Fig. 10                      one set of constants                   Fig. 10 with its own S, Ea")
print(f"{'':<52}{'misfit':>8}{'rms F10':>9}{'rms T2':>9}  {'misfit':>12}{'rms F10':>9}{'rms T2':>9}")
for _k in (("time", "holdup"), ("time", "time"), ("holdup", "holdup"), ("holdup", "time")):
    _a, _b = B["shared"][_k], B["own"][_k]
    print(f"{_name(_k):<52}{_a['cost']:8.0f}{_a['fig_rms']:9.4f}{_a['tab_rms']:9.4f}  {_b['cost']:12.0f}{_b['fig_rms']:9.4f}{_b['tab_rms']:9.4f}")
_f = B["shared"]["time", "holdup"]
_starts = [f for s in (B["shared"], B["own"]) for f in s.values()]
print(f"data {_f['data']}, free constants {_f['free']} and {B['own']['time', 'holdup']['free']}; the three starts end within "
      f"1e-3 (relative) of one misfit in {sum(f['costs'][-1] / f['costs'][0] < 1.001 for f in _starts)} of {len(_starts)} fits")
_u = _f["u"]
print(f"constants of the best pairing: S {_u[0]:.3f}, Ea {P.Ea / 1e3 + _u[1]:.1f} kJ/mol, P18(280 C) {_u[2]:.4f} bar, slope {_u[3]:.1f} kJ/mol, P0/P18 {_u[4]:.2f}")

# %%
say(f"**One set of constants serves Fig. 10 and points 1 to 4 of Table 2 if the table has a fixed time and Fig. 10 a constant hold-up.** The misfit is {B['n2_cost']:.0f}; the next best pairing has {B['n2_lead_shared']:.1f} times that, "
    f"and {B['n2_lead_own']:.1f} times when Fig. 10 may have its own $S$ and activation energy. The largest residual on Fig. 10 is {B['n2_fig_max']:.3f} Nl/min, about {B['n2_fig_max'] / 0.02:.0f} to {B['n2_fig_max'] / 0.01:.0f} times the reading error, at 310 °C and 1 bar, where the bed runs almost dry.")
print("one more change to the fit                 misfit of the best pairing (time / hold-up) and the next best pairing over it")
print(f"{'':<34}{'one set of constants':>24}{'own S, Ea for Fig. 10':>26}")
for _n in M.VARIANTS:
    _x = [(B["variant_fits"][_n, o]["time", "holdup"]["cost"], B["variant_leads"][_n, o]) for o in (False, True)]
    print(f"{_n:<34}" + "".join(f"{c:14.0f}{r:9.2f} x" for c, r in _x))
say(f"**How far this carries.** The ranking holds in {B['variant_wins']} of {len(B['variant_leads'])} variants, and in {B['variant_three']} of them the lead is more than a factor of three. It is weak in the others. With $P_0/P_{{18}}$ = 1 and "
    f"own constants for Fig. 10 it is {B['variant_leads']['P0/P18 = 1', True]:.1f}. With point 5 added and own constants for Fig. 10 it is {B['variant_leads']['point 5 added, 306 C', True]:.2f}: no pairing fits point 5, and a constant hold-up in both outputs is then as good. "
    f"The third reading of Table 2 above, paired with a constant hold-up for Fig. 10 on its own constants, gives a misfit of {B['feed_volume']:.0f} against {B['n2_cost_own']:.0f}.")
assert B["pv_tt_a"] > 1     # the sentence below says H0-DBT is the more volatile carrier in that fit
say(f"Fig. 10 on its own is less decisive than the pair. With all ten constants free for it, the rms is {B['alone_holdup']:.4f} Nl/min for the hold-up rule and {B['alone_time']:.4f} for the fixed time, and the reading error is 0.01 to 0.02. "
    f"**This is not the only explanation.** If Fig. 10 may have its own vapour pressure (two constants), a fixed time in both outputs has a misfit of {B['n2_cost_pv_tt']:.0f} against {B['n2_cost_pv']:.0f} for the pairing, {B['n2_lead_pv']:.1f} times as much, with rms {B['pv_tt_fig']:.4f} Nl/min on Fig. 10 and {B['pv_tt_tab']:.4f} on Table 2. It needs {B['pv_tt_ratio']:.2f} times the vapour pressure of Table 2 at 280 °C, and its best mesh pressure for Fig. 10 at 280 °C is {B['pv_tt_mesh']:.1f} bar. This rival fit makes H0-DBT the more volatile carrier ($P_0/P_{{18}}$ = {B['pv_tt_a']:.2f}, activity coefficients included), while the paper says that H18-DBT has the higher vapour pressure (p. 6). "
    f"With one set of constants, the third reading of Table 2 has a misfit of {B['feed_volume_shared']:.0f}, {B['feed_volume_shared'] / B['n2_cost']:.1f} times that of the pairing. With one set of constants the pairing has the smallest misfit of the readings tried here ({B['n2_cost']:.0f}, against {B['feed_volume_shared']:.0f} for the third reading and {B['n2_lead_shared'] * B['n2_cost']:.0f} or more for the other pairings). Dissolved hydrogen was not tested. "
    "The page can say that the two rules can explain the difference; it cannot say what the authors' program did.")

# %% [markdown]
# **The equilibrium at 310 °C** is fitted at 3 and 4 bar, where Table 2 has no point. Fig. 5 of the paper could have supplied it, but it is not the equilibrium behind the other outputs.

# %%
print("equilibrium DoDH at 310 C        1 bar    2 bar    3 bar    4 bar")
print("joint fit                    " + "".join(f"{v:9.3f}" for v in B["Xe310"]))
print("limit of the curves of Fig. 5 (fit)".ljust(29) + "".join(f"{f['Xe']:9.3f}" for f in ROUTE.fig5.values()))
_last = D.fig5[D.fig5[:, 0] == 2]
_t_last, _x_last = _last[np.argmax(_last[:, 1]), 1:]
_vh = M.vant_hoff(D)
say(f"Table 2 gives {D.equilibrium[4]:.3f} at 306 °C and 2 bar, and its 2 bar values extrapolate to {_vh:.3f} at 310 °C. The 2 bar curve of Fig. 5 tends to {ROUTE.fig5[2]['Xe']:.3f} (first-order fit; its last point, at {_t_last:.0f} min, is {_x_last:.3f}), below the value at 306 °C, although the reaction is endothermic. "
    "The page shows this as a conflict and does not use Fig. 5 for its results.")

# %% [markdown]
# ### R3. What the choice does to the release and to the best pressure
#
# Same constants (the joint fit), only the rule changes. The best pressure comes from a scan of 41 points between 1 and 4 bar and a bounded search.

# %%
_q = _f["model"]
_pp = np.linspace(1, 4, 121)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0), sharex=True)
for _a, _T in zip(ax, (280.0, 310.0)):
    for _h in M.RULES:
        _a.plot(_pp, _q.flow(_u, np.full_like(_pp, _T + M.T0), _pp, _h), color=COLOR[_h], label=LABEL[_h])
        _o = B["optima"][_T, _h]
        _a.plot(_o["p"], _o["flow"], "v", color=COLOR[_h], ms=9)
    _v = np.array([(p, f) for (T, p), f in _surf.items() if T == _T])
    _a.plot(_v[:, 0], _v[:, 1], "ko", ms=5, label="Fig. 10 (DIGITISED)")
    _a.set(title=f"{_T:.0f} °C, 10 mL/min", xlabel="pressure, bar")
_a = ax[0]
_a.plot(D.p[[0, 2]], D.modelled[[0, 2]], "s", mfc="none", mec="k", ms=8, label="Fig. 9, modelled (as Table 2)")
_a.set_ylabel("hydrogen flow, Nl/min")
_a.legend(fontsize=8)
fig.suptitle("One set of constants, two rules (triangles: best pressure)")
fig.tight_layout()
plt.show()

# %%
print("best pressure, bar (flow, Nl/min); best on the 0.5 bar mesh, with its lead over the next mesh pressure")
for _T in (280.0, 285.0, 290.0, 300.0, 310.0):
    print(f"{_T:.0f} C  " + "   ".join(f"{LABEL[h]}: {B['optima'][_T, h]['p']:.2f} ({B['optima'][_T, h]['flow']:.3f}); {B['optima'][_T, h]['mesh_p']:.1f}, {B['optima'][_T, h]['margin']:.3f}" for h in M.RULES))
say(f"**At 280 °C and 1 bar the hold-up rule gives {B['n4_holdup']:.2f} Nl/min and the fixed time {B['n4_time']:.2f}, a ratio of {B['n4_ratio']:.3f}** (printed: {_surf[280.0, 1.0] / D.modelled[0]:.3f} between Fig. 10 and Fig. 9). "
    f"The best pressure is {B['n3_p_holdup']:.2f} bar against {B['n3_p_time']:.2f} bar. On the 0.5 bar mesh of the figure that is {B['n3_mesh_holdup']:.1f} bar, as Fig. 10 shows, and {B['n3_mesh_time']:.1f} bar, as the text says.")
say(f"At 310 °C the best pressures are {B['n3_p310_holdup']:.2f} and {B['n3_p310_time']:.2f} bar, and both rules have their best mesh point at the 3 bar of the text. That is a consistency check only: the equilibrium at 3 and 4 bar was fitted to Fig. 10, and under the fixed time "
    f"3 and 3.5 bar differ by {B['optima'][310.0, 'time']['margin']:.3f} Nl/min. The test is the one at 280 °C, where the equilibria at 1 and 2 bar are printed.")
print("280 C, constants from another fit: best pressure (bar) and flow at 1 bar (Nl/min)")
for _n, _v in B["by_fit"].items():
    print(f"  {_n:<28} " + "   ".join(f"{LABEL[h]}: {v[0]:.2f}, {v[1]:.3f}" for h, v in _v.items()))
say(f"In the five fits that contain both outputs the ratio at 1 bar runs from {B['n4_ratio_least']:.3f} to {B['n4_ratio_most']:.3f}, and the two best pressures are at least {np.floor(100 * B['n3_apart_least']) / 100:.2f} bar apart. "
    f"The rule is not the only thing that sets the best pressure: a fixed time with constants fitted to Fig. 10 alone has it at {B['alone_p_time']:.2f} bar, but those constants do not fit Table 2.")

# %% [markdown]
# ### R4. The measured flows
#
# The five measured flows of Fig. 9 took no part in the fit. Here they are compared with both rules, first with the constants of the joint fit, then with $S$ fitted again, then with $S$ and the activation energy.
# The equilibria are the printed ones.

# %%
print("relative deviation from the measured flow, points 1 to 5, constants of the joint fit")
for _h in M.RULES:
    print(f"  {LABEL[_h]:<26}" + "".join(f"{100 * v:8.1f} %" for v in B["n5_dev"][_h]))
print(f"  {'paper, Fig. 9 modelled':<26}" + "".join(f"{100 * v:8.1f} %" for v in D.modelled / D.measured - 1))
print("rms deviation                  as fitted   S free   S and Ea free")
for _h in M.RULES:
    print(f"  {LABEL[_h]:<26}" + "".join(f"{100 * B[f'n5_{_h}_{k}']:9.1f} %" for k in (0, 1, 2)))
_t1 = M.run(replace(M.C0, table1_flow=True), ("flows",), D, RAW["fig10-greys"])["n5_ratio_0"]
assert _t1 < 1
say(f"**The hold-up rule lies closer to the measurements:** rms {100 * B['n5_holdup_0']:.1f} % against {100 * B['n5_time_0']:.1f} % with the same constants (the paper's own model values: {100 * B['n5_paper']:.1f} %). The lead is a factor of {B['n5_ratio_0']:.2f}, "
    f"{B['n5_ratio_1']:.2f} with $S$ free and {B['n5_ratio_2']:.2f} with $S$ and $E_a$ free (threshold 1.5), and with the joint constants it survives the deletion of any one point ({B['n5_deletions']} of 5, smallest factor {B['n5_deletion_least']:.2f}). "
    f"**This is not decisive alone:** there are five points and no printed measurement uncertainty, and with the flow of Table 1 for point 3 (same condition, after several hours on stream) the factor is {_t1:.2f}, so the order reverses.")
_hr = M.liquid_in_bed(_q, _u, 310 + M.T0, 2.0) / M.liquid_in_bed(_q, _u, 280 + M.T0, 2.0)
say(f"**Physics points both ways.** Of the {P.phi * P.void_volume():.0f} cm³ of liquid, up to {P.v_pore * P.m_cat * 1e3:.0f} cm³ can sit in the catalyst pores, which need not drain when the flow falls; that favours a constant hold-up, and then the rate of a gram of catalyst does not depend on the liquid flow. "
    f"But the tracer time of Table 1 falls from {D.table1[0, 1]:.1f} min at 280 °C to {D.table1[1, 1]:.1f} min at 310 °C, and a constant liquid volume with a smaller liquid flow should make it longer. A time fixed by the feed does not give the fall either: it is the same at both temperatures. The paper names two causes, entrainment by the gas and evaporation, and calls evaporation the more likely one, because "
    "vapour passes the bed much faster than liquid (p. 5). Its tracer boils at a lower temperature than H18-DBT (335 against 370 °C, p. 4), so the tracer time is not a pure liquid time. "
    f"A measurement of the liquid hold-up at 280 and 310 °C would show which rule the bed follows better: with the joint constants the fixed time makes the hold-up at 310 °C and 2 bar {_hr:.2f} times that at 280 °C, the other rule leaves it equal. It would not show which rule either output used.")

# %% [markdown]
# ### R5. How evaporation limits the release
#
# The relation $X = (1-e^{-\epsilon x})/\epsilon$ needs no rate law and no residence-time rule. The page tests it by marching both liquid flows for four rate laws and both rules to $x$ = 0.405 at $K$ = 0.12.

# %%
say(f"**The relation.** All {len(M.LAWS) * 2} marches give $X$ = {B['c1_X']:.6f}, within 1e-9 of the closed form (here {B['c1_gap']:.0e}). With one stirred tank $X = x$ for any $\\epsilon$: the relation belongs to plug flow. "
    f"With unequal volatility the kinetics still drop out, but the curve changes: {M.released_any(0.405, M.TC.K, 1.25):.4f} at $P_0/P_{{18}}$ = 1.25.")
_w1, _w3 = B["pair_windows"][0], B["pair_windows"][2]
say(f"**Table 2 contains its vapour pressure.** Points 1 and 3 are both at 280 °C, at 1 and 2 bar. Read as plug flow with equal volatility, their pairs of liquid and overall DoDH return {B['pair'][0]:.4f} and {B['pair'][1]:.4f} bar, a ratio of {B['c2_ratio']:.4f}, "
    f"and the windows left by the rounding of the table overlap ({_w1[0]:.4f} to {_w1[1]:.4f} and {_w3[0]:.4f} to {_w3[1]:.4f} bar). Letting $P_0/P_{{18}}$ vary, the pair allows {B['c5_low']:.3f} to {B['c5_high']:.3f}. So equal volatility is allowed, and so is the 0.70 that Fig. 10 alone "
    f"prefers (inside by {B['c5_070_margin']:.3f}); a non-volatile H0-DBT is not (the windows are then apart by a factor of {B['c5_excluded']:.3f}).")
say(f"**Why the liquid DoDH exceeds the overall one.** The paper's reason is that \"H18–DBT has a higher vapor pressure than H0–DBT\" (p. 6). With the pairing of R2, the joint fit agrees: $P_0/P_{{18}}$ = {B['n2_a']:.2f} (with a fixed time in both outputs and a second vapour pressure it is {B['pv_tt_a']:.2f}). But most of the difference would be there with equal volatility: at 0.67 instead of 1, "
    f"with the pressure of H18-DBT held, it is {B['diff_pt5']:.3f} instead of {D.liquid[4] - D.overall[4]:.3f} at point 5 and {B['diff_pt1']:.3f} instead of {D.liquid[0] - D.overall[0]:.3f} at point 1. "
    "Each mole of carrier that evaporates early takes its unreleased hydrogen along, whatever the ratio.")

# %%
_e = [M.eps_plug(a, b) for a, b in zip(D.liquid, D.overall)]
_x = np.linspace(1e-6, 1, 200)
fig, ax = plt.subplots(figsize=(6.4, 4.6))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="vapour in contact with the liquid, $X = x$")
for _i, _c in ((3, "C2"), (2, "C0"), (0, "C1"), (4, "C3")):
    ax.plot(_x, M.released(_x, _e[_i]), color=_c, label=f"$\\epsilon$ = {_e[_i]:.2f} (point {_i + 1}, {D.T[_i] - M.T0:.0f} °C, {D.p[_i]:.0f} bar)")
    ax.plot(D.liquid[_i], D.overall[_i], "o", color=_c)
    ax.plot(D.equilibrium[_i], M.released(D.equilibrium[_i], _e[_i]), "D", mfc="none", color=_c, ms=8)
ax.set(xlabel="DoDH of the liquid, $x$", ylabel="hydrogen released over hydrogen fed, $X$", xlim=(0, 1), ylim=(0, 1),
       title="Plug flow, vapour removed (dots: Table 2; diamonds: limit at equilibrium)")
ax.title.set_fontsize(9)
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_K5 = B["K5"]
assert B["meas_release"] > B["c9_limit_ten"] and B["fig10_release"] > B["c9_limit_ten"]     # the sentence below says so
say(f"**The limit at 306 °C and 2 bar.** Point 5 has $\\epsilon$ = {B['c9_eps']:.3f}. If the vapour leaves for good, plug flow cannot release more than {B['c9_limit']:.3f} of the hydrogen, {B['c9_ratio']:.3f} of the equilibrium {D.equilibrium[4]:.3f}; Table 2 has {D.overall[4]:.3f}. "
    f"This $\\epsilon$ reads Table 2 as plug flow. The table is output of ten tanks, and read that way it gives $\\epsilon$ = {B['eps_ten']:.3f} and a limit of {B['c9_limit_ten']:.3f}. So the limit lies between {B['c9_limit_ten']:.2f} (read as ten tanks) and {B['c9_limit']:.2f} (read as plug flow). "
    f"The measured flow of point 5 is {B['meas_release']:.3f} of the complete release ({D.measured[4]:.3f} of {D.full_flow:.3f} Nl/min) and Fig. 10 has {B['fig10_release']:.3f} there, both above {B['c9_limit_ten']:.3f}. So the lower value is not an upper bound for the bed of the paper, and condition (2) below shows that mixing can pass the higher one too. "
    f"A march with Da = 50 reaches the limit within 1e-9 under both rules (here {B['c9_gap']:.0e}). With the pressure of H18-DBT held, $P_0/P_{{18}}$ from 0 to 2 moves it between {B['a_least']:.3f} and {B['a_most']:.3f}.")
say(f"**Conditions.** (1) *The vapour leaves.* If it stays in contact with the liquid, the limit is the equilibrium, {D.equilibrium[4]:.3f}, as long as $\\epsilon x_e < 1$. Here $\\epsilon x_e$ is {B['c9_eps'] * D.equilibrium[4]:.2f}, so {100 * B['c9_eps'] * D.equilibrium[4]:.0f} % of the carrier is vapour at that limit; with the $\\epsilon$ of ten tanks the last liquid is gone at $1/\\epsilon$ = {B['dry_ten']:.3f}. At the $\\epsilon$ of plug flow, the catalyst of point 5 would release {B['contact_time']:.3f} (fixed time) or {B['contact_holdup']:.3f} (hold-up) in plug flow, {100 * B['contact_gain_time']:.0f} to {100 * B['contact_gain_holdup']:.0f} % more. "
    f"Doubling the catalyst of the ten tanks gives {100 * (B['double_ten'] / D.overall[4] - 1):.0f} % more. The paper suggests condensing the vapour between beds, or filling the space with catalyst without a free gas space so that the vapour can react (pp. 7 and 8), both without a number. "
    f"(2) *Plug flow.* Ten tanks with twice the catalyst release {B['double_ten']:.3f}, above the plug-flow limit, because a mixed tank has $X = x$. (3) *Equilibrium at the total pressure*, as in the paper. With the hydrogen partial pressure $p - P_v$ instead, and the pressure exponent of the printed pair at 280 °C, the equilibrium "
    f"rises to {B['partial_Xe']:.3f} and the limit to {B['partial_limit']:.3f}. (4) Equal volatility and activity, no dissolved hydrogen, one lumped reaction, uniform temperature and pressure.")

# %% [markdown]
# ### R6. Axial mixing
#
# Table 1 gives Pe = 25.9 and 15 tanks at 280 °C, and Pe = 13.0 and 7 tanks at 310 °C; the paper then uses ten tanks everywhere. The test condition (Da = 0.6, $K$ = 0.12, $x_e$ = 0.734) shows what that choice is worth.

# %%
print("overall DoDH at the test condition      dispersion   tanks of Table 1   ten tanks")
for _Pe, _N in ((25.9, 15), (13.0, 7)):
    for _h in M.RULES:
        print(f"Pe {_Pe:4.1f}, {_N:2d} tanks, {LABEL[_h]:<24}{B[f'mix_Pe{_Pe:g}_{_h}']:8.4f}{B[f'mix_N{_N}_{_h}']:15.4f}{B[f'mix_N10_{_h}']:15.4f}")
_mix = max(abs(B[f"mix_Pe{q}_{h}"] / B[f"mix_N10_{h}"] - 1) for q in ("25.9", "13") for h in M.RULES)
_rule = B["mix_N10_holdup"] / B["mix_N10_time"] - 1
say(f"Going from ten tanks to dispersion at either Pe changes the release by at most {np.ceil(1000 * _mix) / 10:.1f} %, while the residence-time rule changes it by {100 * _rule:.0f} % at the same condition. The rule matters more here than the mixing model.")

# %% [markdown]
# ## Validation
#
# 1. **Ten cells are ten tanks**: `Bed` with ten cells against the explicit tank recursion.
# 2. **Order**: 100 to 800 cells without dispersion against the closed form of plug flow. Upwind is first order. Two definitions are printed: the order against the exact value, to which the window 0.98 to 1.02 applies, and
#    the self-convergence order from three grids.
# 3. **Dispersion**: the limit of the grids 200, 400 and 800 against collocation (`solve_bvp`), a second discretisation.
# 4. **Balance**: $(1-n)/\epsilon = X$ holds by construction and is only a check of the code.

# %%
print("first-order ladder, liquid DoDH x and overall DoDH X, relative error against the closed form")
for _h, _l in B["ladder"].items():
    print(f" {LABEL[_h]}: x " + " ".join(f"{e:.2e}" for e in _l["err"][:, 0]) + "   X " + " ".join(f"{e:.2e}" for e in _l["err"][:, 1]))
    print("    orders against the exact value: x " + " ".join(f"{o:.3f}" for o in _l["exact"][:, 0]) + "   X " + " ".join(f"{o:.3f}" for o in _l["exact"][:, 1])
          + "; self-convergence, x: " + " ".join(f"{o:.3f}" for o in _l["self"]))
print("dispersion, self-convergence orders on 100 to 800 cells (x; X)")
for (_Pe, _h), _l in B["pe"].items():
    print(f" Pe {_Pe:4.1f}, {LABEL[_h]:<24} x " + " ".join(f"{o:.3f}" for o in _l["self"][:, 0]) + "   X " + " ".join(f"{o:.3f}" for o in _l["self"][:, 1]))
_x, _X, _n = M.Bed(10).solve(M.TC)
_bal = abs((1 - _n) / M.eps_of(M.TC.K) / _X - 1)
assert _bal < 1e-10
say(f"**Results.** Ten cells reproduce ten tanks below 1e-10 (here {B['c12_gap']:.0e}). The orders of $x$ against the exact value run from {B['c13_order_min']:.3f} to {B['c13_order_max']:.3f}, inside the window. The error of $x$ on 800 cells is {B['c13_err_time']:.1e} for the fixed time, inside its window of 5e-4, and "
    f"**{B['c13_err_holdup']:.1e} for the hold-up rule, a miss**: the window was set from the first rule, and the second has twice the error. The extrapolated ladders agree with the closed form within 1e-7 for both rules (here {B['c13_limit_gap']:.0e}). "
    f"The orders of $X$ under the fixed time lie above one on these grids and fall towards one. The dispersion limits agree with collocation within 1e-6 (here {B['c14_gap']:.0e}). The balance closes below 1e-10 (here {_bal:.0e}).")
REVIEW = (113.2, 902.7, 1491.2, 1969.5)   # misfits of the separate program
PAIRS = (("time", "holdup"), ("time", "time"), ("holdup", "holdup"), ("holdup", "time"))
assert max(abs(B["shared"][k]["cost"] - v) for k, v in zip(PAIRS, REVIEW)) < 0.1
say(f"**What the check table tests.** Its {len(_tab)} rows come from a script without pymrm. The eight dispersion rows (TC_Pe) were computed there by collocation and are compared here with finite volumes, so they are independent. All other rows use the same closed forms, marches, "
    "tank recursion and kind of fit as the page, so they guard the transcription only. "
    f"The joint fit has no row; a separate program written for the review, with its own tank solver (bisection), gave the misfits {', '.join(f'{v:.1f}' for v in REVIEW)} for the four pairings with one set of constants, and the page differs from them by less than 0.1 (here {max(abs(B['shared'][k]['cost'] - v) for k, v in zip(PAIRS, REVIEW)):.2f}). "
    "The independent comparisons on this page are the closed form against the marches (R5), the finite volumes against the closed form, and the finite volumes against collocation.")

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. **The thresholds were set with the planning values known**, so a pass says that the page repeats the plan's finding within a stated margin, not that a blind prediction came true. The break table
# changes one input at a time and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("n1_diff", "bound", dict(min=0.2, basis=CH, note="Nl/min, DIGITISED Fig. 10 minus Fig. 9 at 280 C, 1 bar; ten times the reading error")),
    ("n1_band", "bound", dict(min=0.05, basis=CH, note="Nl/min, lower level of the grey band of the corner minus Fig. 9")),
    ("n1_fall", "bound", dict(min=0.02, basis=CH, note="Nl/min, DIGITISED Fig. 10, 280 C, 1 minus 1.5 bar; reading error")),
    ("c6_spread", "bound", dict(max=0.03, basis=CH, note="spread of S over points 1 to 4, fixed time")),
    ("c6_S5", "value", V(1e-6)),
    ("c7_least", "bound", dict(min=0.008, basis=CH, note="rms on 8 conversions, hold-up rule, 4 free constants, outlet and inlet rate")),
    ("c7_free_Ea", "bound", dict(min=0.008, basis=CH, note="the same with Ea free")),
    ("c7_outlet", "value", V(1e-4)), ("c7_inlet", "value", V(1e-4)),
    ("five_time", "value", V(1e-3)), ("five_holdup", "value", V(1e-3)),
    ("c8_max", "bound", dict(max=0.005, basis=CH, note="points 1 to 4, liquid DoDH without a fitted number")),
    ("c8_pt5", "value", V(1e-5)),
    ("n2_lead_shared", "bound", dict(min=3.0, basis=CH, note="misfit of the next best pairing over the claimed one, 10 constants, points 1 to 4")),
    ("n2_lead_own", "bound", dict(min=3.0, basis=CH, note="the same, Fig. 10 with its own S and Ea")),
    ("n2_cost", "value", V(1e-3)), ("n2_cost_tt", "value", V(1e-3)), ("n2_cost_hh", "value", V(1e-3)), ("n2_cost_ht", "value", V(1e-3)),
    ("n2_cost_own", "value", V(1e-3)), ("n2_cost_own_tt", "value", V(1e-3)), ("n2_cost_own_hh", "value", V(1e-3)), ("n2_cost_own_ht", "value", V(1e-3)),
    ("n2_fig_rms", "value", V(1e-3)), ("n2_tab_rms", "value", V(1e-2)), ("n2_fig_max", "value", V(1e-2)),
    ("n2_S", "value", V(1e-3)), ("n2_a", "value", V(1e-2)),
    ("n2_cost_pv", "value", V(1e-2)), ("n2_cost_pv_tt", "value", V(1e-2)), ("n2_lead_pv", "value", V(1e-2)), ("pv_tt_ratio", "value", V(1e-2)),
    ("feed_volume_shared", "value", V(1e-2)),
    ("alone_time", "value", V(1e-3)), ("alone_holdup", "value", V(1e-3)),
    ("feed_volume", "value", V(1e-2)),
    ("variant_wins", "exact", dict(margin=B["variant_wins_margin"], min_margin=0.01, note="of 14 variants in which the claimed pairing leads; margin on the lead")),
    ("variant_three", "exact", dict(margin=B["variant_three_margin"], min_margin=0.01, note="of 14 variants in which it leads by more than 3")),
    ("variant_least", "value", V(5e-3)),
    ("n3_mesh_time", "exact", dict(margin=B["n3_margin_time"], min_margin=0.02, note="bar, 280 C, 0.5 bar mesh; margin in Nl/min")),
    ("n3_mesh_holdup", "exact", dict(margin=B["n3_margin_holdup"], min_margin=0.02, note="bar, 280 C, 0.5 bar mesh; margin in Nl/min")),
    ("n3_apart", "bound", dict(min=0.3, basis=CH, note="bar, best pressures of the two rules at 280 C")),
    ("n3_apart_least", "bound", dict(min=0.3, basis=CH, note="the same, smallest of five joint fits")),
    ("n3_p_time", "value", V(1e-3)), ("n3_p_holdup", "value", V(1e-3)), ("n3_p310_time", "value", V(1e-3)), ("n3_p310_holdup", "value", V(1e-3)),
    ("alone_p_time", "value", V(1e-3)),
    ("n4_ratio", "bound", dict(min=1.10, max=1.18, basis=CH, note="release, hold-up over fixed time, 280 C, 1 bar")),
    ("n4_excess", "value", V(1e-3)), ("n4_time", "value", V(1e-3)), ("n4_holdup", "value", V(1e-3)),
    ("n4_ratio_least", "value", V(1e-3)), ("n4_ratio_most", "value", V(1e-3)),
    ("n5_ratio_0", "bound", dict(min=1.5, basis=CH, note="rms on 5 measured flows, fixed time over hold-up, joint constants")),
    ("n5_ratio_1", "bound", dict(min=1.5, basis=CH, note="the same, S free")),
    ("n5_ratio_2", "bound", dict(min=1.5, basis=CH, note="the same, S and Ea free")),
    ("n5_time_0", "value", V(1e-3)), ("n5_holdup_0", "value", V(1e-3)), ("n5_paper", "value", V(1e-6)),
    ("n5_deletions", "exact", dict(margin=B["n5_deletion_least"] - 1, min_margin=0.1, note="of 5 deletions of one point that keep the order")),
    ("c1_gap", "bound", dict(max=1e-9, basis="tolerance", note="closed form against marches, 4 rate laws x 2 rules")),
    ("c1_X", "value", V(1e-8)),
    ("c2_ratio", "bound", dict(min=0.98, max=1.02, basis=CH, note="vapour pressures of points 1 and 3, plug flow, equal volatility")),
    ("c2_overlap", "bound", dict(min=0.0, basis=CH, note="bar, overlap of their rounding windows")),
    ("c5_equal_margin", "bound", dict(min=0.0, basis=CH, note="P0/P18 = 1 lies inside the allowed range by this much")),
    ("c5_070_margin", "bound", dict(min=0.0, basis=CH, note="P0/P18 = 0.70 lies inside by this much")),
    ("c5_excluded", "bound", dict(min=1.0, basis=CH, note="rounding windows for a non-volatile H0-DBT, lowest of point 1 over highest of point 3")),
    ("c5_low", "value", V(1e-5)), ("c5_high", "value", V(1e-5)),
    ("diff_pt5", "value", V(1e-6)), ("diff_pt1", "value", V(1e-6)),
    ("c9_ratio", "bound", dict(min=0.63, max=0.66, basis=CH, note="plug-flow limit over equilibrium, point 5")),
    ("c9_limit", "value", V(1e-8)),
    ("c9_limit_ten", "value", V(1e-6)), ("dry_ten", "value", V(1e-6)),
    ("c9_gap", "bound", dict(max=1e-9, basis="tolerance", note="march with Da = 50 against the limit, both rules")),
    ("a_least", "value", V(1e-6)), ("a_most", "value", V(1e-6)),
    ("n6_gap", "bound", dict(max=1e-9, basis="identity", note="X = x when all vapour stays with the liquid, equal volatility")),
    ("n6_limit_gap", "bound", dict(max=1e-9, basis="tolerance", note="its limit against the equilibrium, march with Da = 50, hold-up rule")),
    ("meas_release", "value", V(1e-6)), ("fig10_release", "value", V(1e-6)),
    ("contact_time", "value", V(1e-6)), ("contact_holdup", "value", V(1e-6)), ("double_ten", "value", V(1e-6)),
    ("partial_Xe", "value", V(1e-6)), ("partial_limit", "value", V(1e-6)),
    ("c12_gap", "bound", dict(max=1e-10, basis="tolerance", note="ten outflow cells against ten tanks, x and X, both rules")),
    ("c13_order_min", "bound", dict(min=0.98, max=1.02, basis="theory", note="order of x against the exact value, first order, both rules")),
    ("c13_order_max", "bound", dict(min=0.98, max=1.02, basis="theory", note="the same, largest")),
    ("c13_err_time", "bound", dict(max=5e-4, basis=CH, note="relative error of x on 800 cells, fixed time")),
    ("c13_err_holdup", "value", V(1e-3)),
    ("c13_over_roundoff", "bound", dict(min=1e3, basis=CH, note="error on 800 cells over the gap of c12")),
    ("c13_limit_gap", "bound", dict(max=1e-7, basis=CH, note="extrapolated ladder against the closed form")),
    ("c14_gap", "bound", dict(max=1e-6, basis=CH, note="extrapolated finite volumes against solve_bvp, Pe 25.9 and 13")),
    ("mix_Pe25.9_time", "value", V(1e-7)), ("mix_Pe25.9_holdup", "value", V(1e-7)), ("mix_Pe13_time", "value", V(1e-7)), ("mix_Pe13_holdup", "value", V(1e-7)),
    ("mix_N10_time", "value", V(1e-8)), ("mix_N10_holdup", "value", V(1e-8)),
]
for _name_, _kind, _opt in SPEC:
    if _kind == "exact":
        claims.exact(_name_, float(B[_name_]), **_opt)
    else:
        getattr(claims, _kind)(_name_, float(B[_name_]), **_opt)
claims.says("13 %", "n4_excess")
claims.says("1.0", "n3_p_holdup")
claims.says("1.4", "n3_p_time")
claims.says("0.55", "c9_limit")
claims.says("0.52", "c9_limit_ten")
claims.says("0.80", "dry_ten")
claims.says("1.03", "variant_least")
print(f"{len(SPEC)} claims registered")

# %%
C = M.C0
ROWS = [  # (label, configuration, studies rerun)
    ("Figs. 9 and 10 compared at 280 C, 2 bar instead of 1 bar", replace(C, n1_point=2), ("figures",)),
    ("corner of Fig. 10 one grey band lower", replace(C, corner_grey=128), ("figures",)),
    ("fall from 1 to 1.5 bar read at 310 C", replace(C, fall_T=310.0), ("figures",)),
    ("Table 2: constant hold-up in the place of the fixed time", replace(C, time_rule="holdup"), ("table",)),
    ("Table 2: fixed time in the place of the constant hold-up", replace(C, holdup_rule="time"), ("table",)),
    ("printed k0 and Ea instead of the line drawn in Fig. 4", replace(C, printed_k=True), ("table",)),
    ("the two rules exchanged between Table 2 and Fig. 10", replace(C, pairing=("holdup", "time")), ("joint", "variants")),
    ("sensitivity: joint fit without the vertices at 1 bar (read by eye)", replace(C, edge=False), ("joint",)),
    ("no evaporation", replace(C, evaporation=False), ("optimum", "flows")),
    ("best pressure at 290 C instead of 280 C", replace(C, optimum_T=290.0), ("optimum",)),
    ("flow of Table 1 (1.5 Nl/min) for point 3", replace(C, table1_flow=True), ("flows",)),
    ("marches with P0/P18 = 1.25", replace(C, volatility=1.25), ("relation",)),
    ("eps = 9 Pv/p instead of 9 Pv/(p - Pv)", replace(C, dilute=True), ("relation",)),
    ("pair at 280 C read with a non-volatile H0-DBT", replace(C, pair_volatility=0.0), ("relation",)),
    ("equal volatility in the place of the excluded case", replace(C, excluded=1.0), ("relation",)),
    ("rounding windows of Table 2 twice as wide", replace(C, half=2 * M.HALF), ("relation",)),
    ("P0/P18 = 0.30 instead of 0.67 in the difference", replace(C, unequal=0.30), ("relation",)),
    ("one stirred tank at the limit instead of plug flow", replace(C, tanks_at_limit=1), ("limit",)),
    ("vapour in contact, P0/P18 = 0.7", replace(C, contact_volatility=0.7), ("limit",)),
    ("sensitivity: limit at point 1 instead of point 5", replace(C, limit_point=0), ("limit",)),
    ("11 cells for ten tanks", replace(C, cells=11), ("mixing",)),
    ("zero-gradient outlet instead of outflow", replace(C, zero_gradient=True), ("mixing",)),
    ("closed form of the other rule as reference", replace(C, other_rule=True), ("mixing",)),
    ("collocation at the other Pe as reference", replace(C, other_Pe=True), ("mixing",)),
    ("Da = 0.7 instead of 0.6 in the mixing results", replace(C, test_Da=0.7), ("mixing",)),
]
claims.define_rows([r for r, _, _ in ROWS])
_s = time.time()
BREAK, BROKEN = [], {}
for _row, _cfg, _only in ROWS:
    Q = BROKEN[_row] = M.run(_cfg, _only, D, RAW["fig10-greys"])
    for _name_, _kind, _opt in SPEC:
        if _name_ in Q and np.isfinite(Q[_name_]):
            BREAK.append((_row, _name_, Q[_name_], claims.breaks(_row, _name_, float(Q[_name_]))))
TIMES["break table"] = time.time() - _s
print(f"{'change':<60}{'failed':>7}  examples (claim: value with the change)")
for _row, _, _ in ROWS:
    _hit = [(m, x) for r, m, x, c in BREAK if r == _row and c]
    _show = [f"{m}: {x:.3g}" for m, x in _hit[:3]]
    print(f"{_row:<60}{len(_hit):7d}  " + "; ".join(_show))
_caught = {m for _, m, _, c in BREAK if c}
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(SPEC)} claims are failed by at least one row; open: {', '.join(sorted(set(n for n, _, _ in SPEC) - _caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %%
_a, _b = BROKEN["sensitivity: joint fit without the vertices at 1 bar (read by eye)"], BROKEN["flow of Table 1 (1.5 Nl/min) for point 3"]
say(f"**The least supported inputs switched off.** Without the vertices at 1 bar, which were read by eye, the lead of the pairing is {_a['n2_lead_shared']:.1f} and {_a['n2_lead_own']:.1f} instead of {B['n2_lead_shared']:.1f} and {B['n2_lead_own']:.1f}. "
    f"With the tracer-run flow of Table 1 for point 3, the lead of the hold-up rule on the measured flows falls from {B['n5_ratio_0']:.2f} to {_b['n5_ratio_0']:.2f}, one more reason to call those flows not decisive.")

# %% [markdown]
# **What the page does not claim.** What the authors' program does. That Table 2 is measured. That H18-DBT is not the more volatile carrier. That the limit of R5 holds for mixed tanks, or that it makes extra catalyst
# useless. That the measured flows prove the hold-up rule. A cause for the miss at point 5, for the line of Fig. 4 that is not the printed pair of constants, or for the curves of Fig. 5. Anything about heat supply, load changes or
# catalyst ageing.

# %% [markdown]
# ## What pymrm adds
#
# Little for the ten tanks: a loop of ten lines solves them, and the joint fit of this page is NumPy and SciPy. pymrm adds the same model at any axial mixing with one set of operators: ten upwind cells with the `outflow` outlet are the ten tanks,
# fine grids are plug flow, and `construct_grad` adds dispersion. `newton` with `NumJac` solves all three, and `checks` supplies the orders, the root searches and the Jacobian test. The relation, its limit and the comparison of the two rules are
# the page's own additions to the paper.

# %% [markdown]
# ## Reuse
#
# - **Compute $\epsilon = 9P_v/(p-P_v)$ first**, with the vapour pressure of the hydrogen-rich carrier at the bed temperature (replace 9 by the H₂ per molecule of another carrier, `NU` in `model.py`).
# - **State the residence-time rule.** `tanks(Group(Da, K, Xe, a), N, hold)` takes both; run both if the liquid hold-up was not measured.
# - **Ask where the vapour goes.** If it leaves for good, the carriers are equally volatile and the bed is in plug flow, the release cannot pass $(1-e^{-\epsilon x_e})/\epsilon$. A bed with axial mixing can pass it (first bullet below). Compute such a bed with `tanks`. The paper itself proposes filling the space with catalyst so that the vapour can react (p. 8). If gas and liquid stay together and in equilibrium, the limit for equally volatile carriers is $x_e$, or $1/\epsilon$ if that is smaller, because then the last liquid evaporates first.
# - **Related pages:** `D3.9` (film resistances of a trickle bed), `D3.11` (a converter with several beds), `D1.1` (fixed-bed models compared), `D3.8`, `H1.4`.
#
# The advice was run before it was written, also at the edges:

# %%
_y = 0.1
_low = 1 - M.released(1.0, _y) / 1.0
_err = {y: M.formula_error(y) for y in (0.5, 1.0, 2.0)}
_xl = 0.4
_err_low = {y: M.formula_error(y, Xe=_xl) for y in (0.5, 1.0, 2.0)}
_worst = max(_err_low, key=lambda y: max(map(abs, _err_low[y])))
say(f"- At the $\\epsilon$ = {B['eps_ten']:.3f} and $x_e$ = {D.equilibrium[4]:.3f} of point 5 the formula for plug flow gives {B['c9_limit_ten']:.3f}, and ten tanks with twice the catalyst release {B['double_ten']:.3f}.\n"
    f"- If $\\epsilon x$ is below {_y}, evaporation costs less than {np.ceil(1000 * _low) / 10:.1f} % of the release at equal liquid DoDH.\n"
    f"- With $P_0/P_{{18}}$ between 0.5 and 1.5 and $x_e$ = 0.85, the formula for the limit is off by " + ", ".join(f"{100 * max(map(abs, e)):.1f} % at $\\epsilon x_e$ = {y:g}" for y, e in _err.items())
    + f". At $x_e$ = {_xl:g} it is off by up to {100 * max(map(abs, _err_low[_worst])):.1f} % (at $\\epsilon x_e$ = {_worst:g}). For other cases, and beyond 2, integrate the two flows with the real ratio (`released_any`).")
_dry = M.tanks(M.Group(6.0, 0.26, 0.937), 10, "holdup")
print(f"near dryness (Da 6, K 0.26, hold-up rule): X = {float(_dry[1]):.4f} = 1/eps = {1 / M.eps_of(0.26):.4f}, liquid left {float(_dry[2]):.1f}")
for _label, _call in (("pressure below the vapour pressure", lambda: M.tanks(M.Group(0.6, 1.05, 0.7))),
                      ("P0/P18 = 2 at eps xe = 3", lambda: M.formula_error(3.0, ratios=(2.0,)))):
    try:
        _call()
        print(_label, "gave a number")
    except ValueError as _error:
        print(f"{_label}: ValueError, {_error}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "What a liquid mixing point is worth in a membrane tube: as much as a larger diffusivity (Hoff et al. 2004)"
# description: "In a laminar membrane tube three ideal mixing points raise the CO2 uptake by about the same factor as a doubled diffusivity of the amine and of the bound CO2, a factor that Hoff's thesis prints for its own tube."
# categories: [sec:F, struct:S6, tier:T1, data:tier4]
# date: 2026-12-26
# ---
#
# # What a liquid mixing point is worth in a membrane tube: as much as a larger diffusivity (Hoff et al. 2004)
#
# **Catalog ID:** `F3.9` · **Structures:** `S6` · **Tier:** T1
#
# In a membrane contactor CO2 passes from a gas through the wall of thin tubes into an amine solution that flows laminarly, so the liquid at the wall fills up with CO2 while
# the core stays fresh. Hoff et al. (2004) advise points in the tubes where the liquid is mixed, and give no number for the gain. **In a short tube three ideal mixing points
# raise the CO2 uptake by about as much as doubling the diffusivities of the amine and of the bound CO2 would, so a tube model without mixing points can already tell what they are
# worth.** For the tube of Hoff's thesis (2003) and a fresh solution his model then gives about half as much uptake again for 15 wt% MEA (monoethanolamine) under 90 kPa of CO2, but
# less than a tenth more for 30 wt% MEA under 1 kPa. His measured rates, all without mixing points, point to 33 % to 65 % for the 15 wt% MEA at inlet loadings of 0.05 to 0.32; the upper
# end is above what the model can give, a factor of about 1.56 with a saturated wall. For the 30 wt% MEA, with 1 kPa at the gas inlet and less further on,
# constants fitted to his rates give 7 % to 12 %.
#
# **What to do with it.** Run your tube model without mixing points twice: as it is, and with the diffusivities of the amine and of the bound CO2 (not that of free CO2) multiplied
# by $\sqrt{N+1}$. The ratio of the two uptakes is about the gain of N mixing points: within 0.03 for up to three points and within 0.06 for nine in the cases computed here. This needs
# laminar flow, evenly spaced points that mix the liquid completely, a reaction fast enough that less than about 1 % of the CO2 taken up is still free at the outlet, and $DL/(vR^2)$ below about 0.03
# ($D$ that diffusivity, at its largest value in the tube, $L$ and $R$ the length and inner radius of the tube, $v$ the mean velocity). In a longer tube the ratio promises too much: start the model again from the
# mean composition at each point instead (`mixing_gain`). Where the gas is depleted, put the same gas balance in both runs:
# the ratio is then about the gain of the whole apparatus, which is smaller than at a fixed pressure.
#
# **Terms.** A *mixing point* is a place in the tube where the liquid is mixed over its cross-section, so that it continues with one
# uniform composition. *Bound CO2* is CO2 that has reacted with the amine and travels as ions. The *loading* $y$ is mol CO2 per mol of
# amine, free and bound. A *sensitivity table* lists by which factor the computed uptake changes when one constant of the model is
# doubled.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.7"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "F3.9-hoff-membrane-contactor-mixing-points"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix, NumJac and newton for the
# tubes, checks.find_roots and checks.observed_orders; here checks.check_jacobian.
import contextlib
import io
import re
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
warnings.simplefilter("error", RuntimeWarning)      # an overflow or a division by zero stops the page
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}


def say(text, **v):
    """Prose whose numbers are written by code (``<<name:format>>``), so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def timed(name, f, *args, **kw):
    """Run ``f`` and book its time."""
    t = time.time()
    out = f(*args, **kw)
    TIMES[name] = TIMES.get(name, 0) + time.time() - t
    return out


# %% [markdown]
# ## Background
#
# Hoff, Juliussen, Falk-Pedersen and Svendsen absorbed CO2 in amine solutions inside a bundle of 28 microporous PTFE tubes, measured the
# uptake at different CO2 pressures, liquid velocities and temperatures, and built a two-dimensional model of one tube. They found that "diffusion of the ionic reaction products is a rate-limiting factor", and they conclude that the performance can
# be raised "by designing a membrane with liquid mixing points and thus reducing the time available for concentration gradients to build
# up" (p. 4918). How much this brings is not said. Hoff's thesis (NTNU, 2003,
# [hdl.handle.net/11250/248056](https://hdl.handle.net/11250/248056)), which describes the same module, runs and model in more detail, says
# that membranes with mixing points "are not studied" and that proprietary data show "a significant increase in mass transfer
# coefficients" (p. 12), again without a number. The commercial Kvaerner contactor has mixing points (TH p. 104). (Both text layers were searched for mixing, mixer, mixed, baffle, insert, entrance and
# re-mix, and each hit was read.)
#
# The thesis does print sensitivity tables. Hoff made them to choose conditions under which reaction rate constants, or the diffusivity
# of bound CO2, can be measured (pp. 168-171). This page shows that one line of these tables also answers the question of the mixing points.
#
# **What other pages have.** `A3.15` solves the tube without a reaction, `F3.1` and `F3.5` the reaction in a film of fixed thickness,
# `C2.24` the reaction rate of MEA, and `H1.3` shows what a length-averaged film coefficient misses along a laminar tube. This page puts the reaction in the tube
# and asks what remixing the liquid is worth.

# %% [markdown]
# ## The published model
#
# Page numbers "p. 49xx" are those of the paper, "TH p." those of the thesis. The liquid flows with a parabolic profile of mean velocity
# $v$. Free CO2 ($c$) and bound CO2 diffuse in the radial direction and are carried along (Eq. 32, p. 4913; TH Eq. 7.12, p. 131):
#
# $$2v\left[1-\left(\frac{r}{R}\right)^2\right]\frac{\partial c}{\partial z} = \frac1r\frac{\partial}{\partial r}\left(r D_{CO_2}\frac{\partial c}{\partial r}\right) - q,
# \qquad
# 2v\left[1-\left(\frac{r}{R}\right)^2\right] m\frac{\partial y}{\partial z} = \frac1r\frac{\partial}{\partial r}\left(r D\, m\frac{\partial y}{\partial r}\right) + q .$$
#
# The amine and the bound CO2 get the same diffusivity $D$ (TH Eq. 7.45, p. 142), so the total amine $m$ stays uniform and the loading $y$ is
# enough. The reaction is $q = k_2\,c_{am}\,(c - c_e(y))$ (Eq. 6, p. 4910; the hydroxide term is left out, the paper says that it can be important
# near zero loading), with $c_e = p_{eq}(y)/H$. At the wall the CO2 that passes the gas-filled pores enters the liquid (Eqs. 29, 30 and 37):
#
# $$D_{CO_2}\frac{\partial c}{\partial r} = k_m\,(p - H c),\qquad \frac{\partial y}{\partial r} = 0,\qquad
# k_m = \frac{D_{gas}\,\epsilon/\tau}{R_g T\,R\ln(R_{out}/R)} .$$
#
# The uptake is the difference between outlet and inlet flow of CO2 (Eqs. 38 and 39).
#
# | symbol | meaning | code |
# |---|---|---|
# | $D$ | diffusivity of the amine and of the bound CO2 ($\tilde D_{cb}$ in the thesis) | `Properties.d_cb` |
# | $D_{CO_2}$ | diffusivity of free CO2 | `Properties.d_co2` |
# | $H$ | Henry coefficient with salting out | `Properties.henry` |
# | $p_{eq}(y)$, $c_{am}$ | equilibrium CO2 pressure, free amine | `Properties.p_eq`, `Properties.free` |
# | $k_m$ | membrane coefficient on the inner area | `Properties.k_m` |
# | $m$ | total amine, mol/m³ | `Constants.amine` |
# | $X = DL/(vR^2)$ | residence time over radial diffusion time | `X` |
#
# **A mixing point in this model** sets the liquid to its flow mean and changes nothing else. $N$ evenly spaced points make $N+1$ tubes of length
# $L/(N+1)$, each fed with the mean outlet of the one before. The *gain* is the uptake with the points over the uptake without them, for the
# same tube, flow, feed and gas pressure.
#
# **Why a mixing point acts like a larger diffusivity.** At a small distance $s$ from the wall the velocity is $4vs/R$, so
# $4v\,(s/R)\,\partial_z y = \partial_s(D\,\partial_s y)$ with the uptake $-mD\,\partial_s y = N_w(y_{wall})$ at the wall.
#
# 1. Stretch the wall coordinate, $s = f s'$: the liquid with diffusivity $fD$ then obeys the equations of diffusivity $D$ at velocity $f^2v$. The uptake per area is the same.
# 2. The equations contain $z/v$, so a tube with $N+1$ sections takes up what the whole tube would at velocity $(N+1)v$. Hence $f=\sqrt{N+1}$.
# 3. Two errors oppose each other: the wall is curved, which gives the faster flow more than the larger diffusivity, and each section starts with more CO2 than the first, which takes some of it back.
#
# Steps 1 and 2 hold for any uptake law $N_w$ of the wall loading at one gas pressure along the tube, and for a diffusivity that varies with the loading. They need no pymrm; testing how well
# the two errors of step 3 cancel does.

# %% [markdown]
# ## Parameters and assumptions
#
# **The module** (p. 4915, Tables 2 and 3): 28 tubes, inner diameter 3 mm, wall 240 µm, active length 430 mm, porosity 0.50, tortuosity 1.3; base case
# 0.2 L/min of liquid (16.8 mm/s), 3 m³/h of gas, 5 vol% CO2, 40 °C. The runs cover 0.1 to 0.4 L/min.
#
# **Constants for 30 wt% MEA at 40 °C, all from the thesis:** $k_2 = 4.4\times10^8 e^{-5400/T}$ m³/(mol s) (TH Eq. 3.36, p. 35); $H$ of the unloaded solution
# (TH Eqs. A1.19 to A1.21, p. 204) times $10^{h_A I}$ for salting out (TH Eq. 4.73, p. 64); $D_{CO_2}$ (TH Eqs. 7.25 and 7.28, pp. 136-137);
# $D = \exp(-22.64 - 1000/T - 0.70\ln\mu)$ (TH Eq. 7.47 and Table 7-3, pp. 143-144), which the author regressed on his own runs (TH p. 143; pp. 170 and 171), so the printed factors of 15 wt% MEA and MDEA are not independent of those runs and "nothing fitted" below means nothing fitted on this page; the viscosity $\mu(y)$ as drawn in TH Fig. 7.3 (p. 135);
# $D_{gas}$ (TH Eq. 7.23, p. 136, with $P$ in kPa, which gives the printed $1.8\times10^{-5}$ m²/s of TH p. 109). Equilibrium pressure and free MEA are the
# model curves of Fig. 3 of the paper (p. 4911).
#
# **CHOSEN by the page, not printed:** density 1000 kg/m³; viscosity of water 0.653 mPa s (a handbook value typed in, no handbook was read);
# salting out with the coefficients of the ions present, MEAH⁺ and carbamate, and of CO2 ($h_A$ = 0.055 + 0.043 - 0.019 = 0.079 L/mol, ionic strength $my$), where TH Eq. 4.75 as printed also adds
# those of bicarbonate and carbonate (0.173; scored in Results 4); $R$, not $R_{out}$, before the logarithm in $k_m$, as in TH Eq. 6.12 (p. 109), where the paper's Eq. 29 prints $R_{out}$;
# isothermal liquid; one CO2 pressure for a tube, the mean of the module; ideal mixing points without volume or pressure drop; 8.4 mm/s as the reference velocity, because four times that value was measured too;
# and every threshold in the claims. The thresholds were set with planning values known from a separate calculation.
#
# **The range.** Constants are for 40 °C, loadings of 0 to 0.5 at the inlet, and CO2 pressures of 0.5 to 10 kPa for 30 wt% MEA. The page has no viscosity and no
# equilibrium curve for 15 wt% MEA and for MDEA, so their factors are read from the thesis, not rebuilt.

# %%
VISC, EQ = (load_data(f, page=PAGE) for f in ("hoff-2003-thesis-viscosity.csv", "hoff-2004-fig3-mea-40C.csv"))
PR = M.Properties(M.Constants(), VISC, EQ)
MOD = PR.module
print(f"velocity of the base case {MOD.velocity * 1e3:.2f} mm/s; inner area {MOD.area:.4f} m2; MEA {PR.c.amine:.0f} mol/m3")
print(f"k2 {PR.k2:.3f} m3/(mol s); H {PR.H0:.0f} Pa m3/mol unloaded; k_m {PR.k_m:.4g} mol/(m2 s Pa)")
print("loading   D, 1e-10 m2/s   D_CO2, 1e-9 m2/s   H, Pa m3/mol   p_eq, kPa   free MEA   X at 8.4 mm/s")
for y in (0.0, 0.2, 0.4, 0.5):
    x = float(PR.d_cb(y)) * MOD.length / (M.V_LOW * MOD.radius**2)
    print(f"{y:5.1f} {PR.d_cb(y) * 1e10:15.3f} {PR.d_co2(y) * 1e9:17.3f} {PR.henry(y):15.0f} {PR.p_eq(y) / 1e3:12.4g} {PR.free(y):10.3f} {x:12.4f}")

# %% [markdown]
# ## The data
#
# - **Uptakes of the module** (TH Figs. 7.16, 7.17, 7.19 and 7.21, the same runs as Figs. 8 to 10 of the paper): measured and simulated by the author.
#   DIGITISED from the vector graphics of the thesis, with markers that lie under others included. For 30 wt% MEA also the overall coefficient of
#   each run (TH Figs. 6.3 and 6.4). The author puts the largest error of a measured uptake with circulating gas at 12 %, and at 5 % for MEA below a loading of 0.25 (TH p. 209);
#   for the runs with a stagnant gas, those of 15 wt% MEA and MDEA, at 2.4 % (TH p. 208).
# - **The printed sensitivity tables** (TH Tables 8-2 and 8-3, pp. 169-170; Tables 7-2 and 8-4, pp. 142 and 171), typed from the page images. They are results of the author's model, not measurements.
# - **Curves**: viscosity (TH Fig. 7.3), equilibrium pressure and free MEA (Fig. 3 of the paper), and the velocity profile of a flow calculation (TH Fig. 7.14). DIGITISED model curves.
# - **Check values** from an independent script, not from the page.
#
# **The pressure of each velocity run.** The caption of TH Fig. 7.17 says 5 kPa. The overall coefficient $K_G$ of the same runs gives the driving force of each
# (TH Eqs. 5.5 and 5.6, p. 97), and with the gas balance the mean CO2 pressure. Along three of the four series it falls while the velocity rises, so part of the effect of the velocity is hidden there.
#
# **Left out:** the runs at other temperatures (Figs. 9a, 10a and 11 of the paper), which vary no velocity, and the pilot tests, for which the paper gives a mean deviation only (TH Fig. 7.23, p. 164, draws their rates against the loading; no velocity was read from it).

# %%
RATES, SENS, OTHER, PROFILE = (load_data(f"hoff-2003-thesis-{f}.csv", page=PAGE)
                               for f in ("rates", "sensitivity", "other-tables", "velocity-profile"))
for f in ("hoff-2003-thesis-rates.csv", "hoff-2003-thesis-sensitivity.csv", "hoff-2004-fig3-mea-40C.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
RUNS = M.Runs(RATES, PR)


def printed(sol, p, T=40, col="factor_2D_cb", table=SENS):
    """One printed entry of a sensitivity table."""
    q = table[(table.solution == sol) & (table.p_CO2_kPa == p) & (table.T_C == T)]
    assert len(q) == 1
    return float(q[col].iloc[0])


F15, FMDEA, F30 = printed("15 wt% MEA", 90), printed("23.5 wt% MDEA", 90), printed("30 wt% MEA", 1)
T82 = tuple(printed("30 wt% MEA", 1, col=c) for c in ("rate_mol_s", "factor_2D_cb", "factor_2k2"))
print("\n30 wt% MEA, velocity runs: driving force from K_G, kPa, at the four velocities (DIGITISED)")
for y in RUNS.loadings("7.17"):
    k = RUNS.velocity_runs & (RUNS.y0 == y)
    d = RUNS.drive[k] / 1e3
    print(f"  loading {y:5.3f}: " + " ".join(f"{q:.2f}" for q in d) + f"   first to last {100 * (d[-1] / d[0] - 1):+.1f} %")

# %% [markdown]
# ## PyMRM implementation
#
# `TubeMarch` in `model.py` holds what every tube shares; `AmineTubes` adds the two fields of the model above, `WallLawTubes` one field with an uptake law at the wall.
#
# - **A batch of tubes in one system.** The array has the shape (tube, radius, field). `construct_div` with `nu=1` (cylinder) is assembled once.
#   Tubes with other pressures, velocities, constants or numbers of mixing points march together, implicit Euler in $z$.
# - **Operators that change.** $D$, $D_{CO_2}$ and $H$ follow the loading, so gradient and flux matrices are rebuilt from the last iterate, two passes per step.
#   Between cells the diffusivity is the harmonic mean.
# - **Boundary conditions** have the outward normal, $+r$ at the wall: $D_{CO_2}\,\partial c/\partial r + k_m H c = k_m p$ for free CO2, no flux for bound CO2.
# - **Two thin layers.** The reaction layer at the wall is some tenths of a micrometre thick and the loading layer some tenths of a millimetre, so the radial cells shrink towards the wall
#   (48 cells, the last one $3\times10^{-8}$ m wide), and the 40 steps grow with the third power of the distance from the inlet. The rise of the loading is extrapolated from 20 and 40 steps.
#   Free CO2 is scaled with $p/H_0$, so both fields are of order 0.01 to 1 and the finite differences of `NumJac` are safe.
# - **High pressure.** For 30 wt% MEA under 90 kPa and fresh feed `newton` did not converge in every tube with these steps ($p_{eq}$ rises from about 0.1 to 40 kPa between loadings of 0.4 and 0.6); the page
#   stays at or below 10 kPa and uses the limit of a constant wall loading above.
#
# Every row of the check table has to be reproduced before the first result. Its tube rows come from a script with the same finite-volume form in the radius, another grid and BDF along the tube (`solve_ivp`);
# the rows that repeat arithmetic on the data guard the transcription.

# %%
CV, W82, _ = timed("check values", M.check_rows, PR, RUNS, PROFILE)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol "
      f"(here worst |deviation|/rtol {max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")

_t = M.AmineTubes(PR, [1e3, 5e3], M.V_LOW, MOD.length, M.Grid(cells=16))
_u = _t.feed([0.1, 0.3]) * np.linspace(1.0, 1.2, 16)[None, :, None]
_a, _b = _t.operator(_u)


def _res(z):
    s, j = _t.numjac(_t.source, z.reshape(_t.shape))
    return _t.inertia @ (z.ravel() - _u.ravel()) / 0.1 - _a @ z.ravel() - _b - s.ravel(), _t.inertia / 0.1 - _a - j


_c = check_jacobian(_res, _u.ravel(), eps=1e-6)
assert _c["ok"]
print(f"Jacobian of a step against central differences: relative mismatch below 1e-4 (here {_c['max_rel_error']:.0e})")

# %% [markdown]
# ## Results
#
# ### 1. Mixing points against a larger diffusivity

# %%
B = {}
b, RULE = timed("rule table", M.rule_claims, PR, M.RULE_CASES)
B.update(b)
b, LX, LGAP = timed("long tubes", M.long_claims, PR)
B.update(b)
B.update(M.wall_claims(PR))
CW = M.ConstantWall()
B["cube_root"] = M.CUBE
P, Y, V = np.array(M.RULE_CASES).T
GAP = RULE["gain"] - RULE["raised"]
B["c2_gap9_table"], B["c2_gap1_table"] = np.abs(GAP[2]).max(), np.abs(GAP[0]).max()
rows = "".join(f"| {p / 1e3:g} | {y:g} | {v * 1e3:.1f} | {r * 1e4:.3f} | " + " | ".join(
    f"{g:.3f} / {d:.3f}" for g, d in zip(RULE["gain"][:, i], RULE["raised"][:, i])) + " |\n"
    for i, (p, y, v, r) in enumerate(zip(P, Y, V, RULE["rate"])) if p in (1e3, 5e3, 1e4))
say("30 wt% MEA at 40 °C, constants as printed, nothing fitted on this page. Each entry is the gain of the mixing points / the factor of the raised diffusivity.\n\n"
    "| CO2 pressure, kPa | inlet loading | velocity, mm/s | uptake, 10⁻⁴ mol/s | 1 point / $D\\sqrt2$ | 3 points / $2D$ | 9 points / $D\\sqrt{10}$ |\n"
    "|---|---|---|---|---|---|---|\n" + rows)
say("Over all <<n:d>> cases (0.5 to 10 kPa, loadings 0, 0.2 and 0.4, two velocities) the largest gap is <<a:.3f>> for one point, <<b:.3f>> for three and <<c:.3f>> for nine. "
    "Where the gain is small, both are small: at 1 kPa three points bring 8 to 15 %, not the <<l:.0f>> % of the cube-root law $(N+1)^{1/3}$. "
    "For three points the gap is at most <<r:.1f>> % of the gain minus one, so it stays small beside the extra uptake itself.",
    n=len(P), a=B["c2_gap1_table"], b=B["c1_gap"], c=B["c2_gap9_table"], l=100 * (M.CUBE - 1), r=100 * B["c1_gap_rel"])
assert 1.08 <= RULE["gain"][1][P == 1e3].min() and RULE["gain"][1][P == 1e3].max() <= 1.15
say("**The other extreme** is a wall that is saturated from the inlet on (constant wall loading): then the uptake is limited by the liquid alone. The classical eigenfunction series (Graetz) gives both factors as a function of "
    "$X = DL/(vR^2)$. In the module with the $D$ of fresh 30 wt% MEA the gap for three points is <<s:.3f>> at 8.4, <<m:.3f>> at 16.8 and <<f:.3f>> at 33.6 mm/s, and for nine points <<n:.3f>> at 33.6 mm/s. "
    "Over all lengths the gap for three points is at most <<w:.3f>>, at $X$ = <<xw:.4f>>, on the safe side: the mixing points bring more than the raised diffusivity says. "
    "The gap changes sign at $X$ = <<x0:.4f>>, and above $X$ = <<xl:.4f>> the raised diffusivity promises over 0.02 too much.",
    s=B["gap_wall_slow"], m=B["gap_wall_module"], f=B["gap_wall_fast"], n=B["gap_wall9_fast"], w=B["gap_wall_max"], xw=B["x_worst"], x0=B["x_zero"], xl=B["x_limit"])
say("**Longer tubes with reaction.** With the module 2.6 times as long ($X$ = <<a:.3f>> to <<b:.3f>>, 8.4 mm/s, three cases at 1.1 and 5 kPa) the raised diffusivity is at most <<g:.3f>> above the gain of three points; at five times the length "
    "($X$ = <<c:.3f>> to <<d:.3f>>) at most <<h:.3f>>. The limit $X \\approx$ 0.03 of the advice comes from here and from the series, for three points; for nine points at a saturated wall the limit lies lower (at $X$ = 0.0288 the raised diffusivity is <<n9:.3f>> above the gain).",
    a=LX[0].min(), b=LX[0].max(), c=LX[1].min(), d=LX[1].max(), g=-B["long_gap_a"], h=-B["long_gap_b"], n9=CW.raised(0.0288, 10**0.5) - CW.gain(0.0288, 9))
b, FS, FG, FR3 = timed("slow reaction", M.free_claims, PR)
B.update(b)
say("**A slow reaction.** Mixing also carries free CO2 away from the wall, which a larger diffusivity of the amine and of the bound CO2 does not. With $k_2$ divided by 10⁵ (90 kPa and fresh feed; 5 kPa and loading 0.2) <<a:.1f>> and <<b:.1f>> % of the CO2 taken up is still free at the outlet; three points give <<g0:.3f>> and <<g1:.3f>>, the doubled diffusivity <<d0:.3f>> and <<d1:.3f>>. "
    "With $k_2$ divided by 10⁶ the free part is <<c:.0f>> and <<d:.0f>> %, and the rule fails: <<g2:.3f>> and <<g3:.3f>> against <<d2:.3f>> and <<d3:.3f>>.",
    a=100 * FS[0], b=100 * FS[1], c=100 * FS[2], d=100 * FS[3], **{f"g{i}": x for i, x in enumerate(FG)}, **{f"d{i}": x for i, x in enumerate(FR3)})

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
for y, c in ((0.0, "C0"), (0.2, "C1"), (0.4, "C2")):
    k = (Y == y) & (V == M.V_LOW)
    ax[0].plot(P[k] / 1e3, RULE["gain"][1, k], "-", color=c, label=f"three points, loading {y:g}")
    ax[0].plot(P[k] / 1e3, RULE["raised"][1, k], "o", color=c, mfc="none")
ax[0].plot([], [], "ko", mfc="none", label="doubled diffusivity")
ax[0].axhline(M.CUBE, color="0.4", ls="--", label="cube-root law")
ax[0].set(xscale="log", xlabel="CO2 pressure, kPa", ylabel="uptake over uptake without points", ylim=(1, 1.65), title="30 wt% MEA, 8.4 mm/s, 40 °C")
ax[0].legend(fontsize=8)
xs = np.logspace(-3.5, -1, 90)
for n, c in ((1, "C3"), (3, "C4"), (9, "C5")):
    ax[1].plot(xs, [CW.gain(x, n) for x in xs], "-", color=c, label=f"{n} point{'s' if n > 1 else ''}")
    ax[1].plot(xs, [CW.raised(x, (n + 1) ** 0.5) for x in xs], ":", color=c, lw=2)
ax[1].plot([], [], "k:", lw=2, label="raised diffusivity")
ax[1].axvspan(*(float(PR.d_cb(0.0)) * MOD.length / (v * MOD.radius**2) for v in (4 * M.V_LOW, M.V_LOW)), color="0.85",
              label=f"this tube, {M.V_LOW * 1e3:.1f} to {4 * M.V_LOW * 1e3:.1f} mm/s")
ax[1].axvline(B["x_limit"], color="k", lw=0.8)
ax[1].set(xscale="log", xlabel="$X = DL/(vR^2)$", ylabel="uptake over uptake without points", title="saturated wall", ylim=(0.55, 2.25))
ax[1].legend(fontsize=8, loc="lower left", ncol=2)
fig.tight_layout()
plt.show()

# %% [markdown]
# The right panel shows the end of the rule: past the thin vertical line, in long and thin tubes, the raised diffusivity promises too much for three points.
#
# ### 2. The factors that the thesis prints

# %%
MDEA90, MEA15, MEA30, MDEA5 = ([printed(s, p, T) for T in (25, 40, 55, 70)] for s, p in
                              (("23.5 wt% MDEA", 90), ("15 wt% MEA", 90), ("30 wt% MEA", 1), ("23.5 wt% MDEA", 5)))
B.update(print_mea15=F15, print_mdea=FMDEA, print_mea30=F30)
B.update(M.data_claims(RUNS, FMDEA, F15))
G21, G19 = (M.velocity_rule(RUNS.series(f), RUNS.AMINE[f], MOD) for f in ("7.21", "7.19"))
S21, S19 = (M.velocity_rule(RUNS.series(f, "rate_simulated_1e4_mol_s"), RUNS.AMINE[f], MOD) for f in ("7.21", "7.19"))
lst = lambda q: ", ".join(f"{x:.2f}" for x in q)   # noqa: E731
say("The line \"2*D\" of TH Tables 8-2 and 8-3 is the uptake with both diffusivities doubled over the uptake without (TH Eq. 7.44, p. 141, and p. 168). By Result 1 it is about the gain of three mixing points in the same tube. The cube-root law $(N+1)^{1/3}$ of the paper (Eq. 47, p. 4917, for physical absorption and the instantaneous regime) promises <<c:.2f>> in all four cases; for the fast reaction regime the paper expects \"practically no dependence of liquid velocity\".\n\n"
    "| solution, CO2 pressure | printed at 25, 40, 55, 70 °C | cube-root law | gain by the velocity rule, runs measured at 40 °C | same, runs simulated by the author |\n|---|---|---|---|---|\n"
    "| 15 wt% MEA, 90 kPa | <<a>> | <<c:.2f>> | <<ga>> | <<sa>> |\n| 23.5 wt% MDEA, 90 kPa | <<b>> | <<c:.2f>> | <<gb>> | <<sb>> |\n"
    "| 30 wt% MEA, 1 kPa | <<d>> | <<c:.2f>> | no velocity runs | |\n| 23.5 wt% MDEA, 5 kPa | <<e>> | <<c:.2f>> | no velocity runs | |",
    a=lst(MEA15), b=lst(MDEA90), d=lst(MEA30), e=lst(MDEA5), c=M.CUBE, ga=lst(G19), gb=lst(G21), sa=lst(S19), sb=lst(S21))
say("**What was measured.** No run had a mixing point. The runs varied the velocity, and by step 2 above each of the four sections takes up a quarter of what the module takes up at four times the velocity, from its own loading. "
    "The fourth and fifth columns apply this *velocity rule* to the runs at 8.4 to 33.6 mm/s (DIGITISED; inlet loadings <<l19>> for MEA and <<l21>> for MDEA, power laws in the velocity, linear in the loading and continued beyond the last measured one, to 0.36 for MEA and 0.34 for MDEA). "
    "For 15 wt% MEA the four measured series rise with the inlet loading, <<g19>> (in the order of the loadings), for the printed <<f:.2f>> of fresh solution; the author's simulated runs give <<s0:.2f>> to <<s1:.2f>>. "
    "A saturated wall gives <<sw:.2f>> at $X$ = 0.008, so the measured value at the highest loading lies above what this model can give; the cause is not established. "
    "For MDEA the measured runs give <<m0:.2f>> to <<m1:.2f>> (within <<m:.3f>> of the printed <<fm:.2f>>), the author's simulated runs <<t0:.2f>> to <<t1:.2f>> (within <<ms:.3f>>). "
    "This is no independent test of the printed factors: Hoff fitted the diffusivity of his model to runs under these conditions (TH p. 143, pp. 170 and 171). Nothing is fitted on this page.",
    l19=", ".join(f"{q:g}" for q in RUNS.loadings("7.19")), l21=", ".join(f"{q:g}" for q in RUNS.loadings("7.21")), g19=lst(G19), f=F15, s0=S19.min(), s1=S19.max(), sw=B["c3_gain"],
    m0=G21.min(), m1=G21.max(), m=B["c9_mdea_dev"], fm=FMDEA, t0=S21.min(), t1=S21.max(), ms=B["c9_mdea_sim_dev"])
say("Do not read the ratio of the uptakes at $4v$ and $v$ itself as the gain of three points: it leaves out that each section starts with more CO2. In a tube with a saturated wall at $X$ = 0.008 it is <<v:.2f>>, where three mixing points give <<g:.2f>> and a doubled diffusivity <<d:.2f>>. "
    "The printed <<f:.2f>> for 15 wt% MEA is that of a saturated wall; $X$ = 0.008 is CHOSEN for it, since the page has no viscosity for 15 wt% MEA, and the factor of the doubled diffusivity moves from <<lo:.2f>> to <<hi:.2f>> between $X$ = 0.004 and 0.03.",
    v=B["c3_faster"], g=B["c3_gain"], d=B["c3_raised"], f=F15, lo=CW.raised(0.004), hi=CW.raised(0.03))
_t72 = {(sol, c): printed(sol, 90, col=c, table=OTHER) for sol in ("15 wt% MEA", "23.5 wt% MDEA") for c in ("factor_2D_am_alone", "factor_2D_cb_alone")}
B.update(M.table72_claims(_t72, FMDEA))
say("**A table has to double both diffusivities.** TH Table 7-2 (p. 142) doubles them one at a time. For 15 wt% MEA at 40 °C it prints <<a:.2f>> for the amine and <<b:.2f>> for the bound CO2, against <<f:.2f>> for both together in Table 8-3. "
    "For 23.5 wt% MDEA it prints <<c:.2f>> for each, the same as Table 8-3 for both together (<<g:.2f>>). "
    "The two tables also start from different diffusivities of the amine: for 15 wt% MEA at 40 °C the uptake is 3.89 and 4.06 × 10⁻⁴ mol/s.",
    a=_t72[("15 wt% MEA", "factor_2D_am_alone")], b=_t72[("15 wt% MEA", "factor_2D_cb_alone")], f=F15, c=_t72[("23.5 wt% MDEA", "factor_2D_am_alone")], g=FMDEA)

# %% [markdown]
# ### 3. The author's model rebuilt from the printed constants

# %%
B.update({k: v for k, v in W82.items() if k in ("c4_rate_dev", "c4_D_gap", "c4_k_gap", "t82_rate", "t82_two_D", "t82_two_k", "t82_three", "removed", "removed_three", "t82_gain_mean_p")})
MEAN82 = timed("Table 8-2", M.table_claims, PR, T82, pressure="mean")
b, MODEL, NMOD = timed("runs", M.run_claims, PR, RUNS)
B.update(b)
AT5 = timed("runs", M.run_claims, PR, RUNS, 5e3)[0]
SIM = RUNS.score(RUNS.simulated)
B["paper_rms"], B["paper_within"] = SIM["rms"], SIM["within"]
NMEAS, NSIM = RUNS.exponents(RUNS.measured), RUNS.exponents(RUNS.simulated)
TER, H4 = PR.with_(rate_law="termolecular"), PR.with_(salting=0.055 + 0.043 + 0.073 + 0.021 - 0.019)     # the second: Eq. 4.75 as printed, all four ions
TERS, HS = timed("runs", M.salting_claims, TER, RUNS), timed("runs", M.salting_claims, H4, RUNS, T82)
B.update({k: HS[k] for k in ("salt_c6_gap", "salt_misses", "salt_margin")})
C6_WINDOW = 0.03                                    # CHOSEN: exponents against the author's simulation
say("**Table 8-2, 30 wt% MEA, 40 °C, fresh solution.** The table gives a CO2 pressure of 1 kPa without saying where; read as the pressure at the gas inlet, with 3 m³/h of gas and 0.2 L/min of liquid (base case; the table does not state the flows, and Fig. 8.3 on TH p. 172 has 0.200 L/min for its MDEA case at 298 K), the mean is <<pm:.2f>> kPa.\n\n"
    "| | printed | this page |\n|---|---|---|\n| uptake, 10⁻⁴ mol/s | <<a:.2f>> | <<b:.3f>> |\n| both diffusivities doubled | <<c:.2f>> | <<d:.3f>> |\n| $k_2$ doubled | <<e:.2f>> | <<f:.3f>> |\n| three mixing points | | <<g:.3f>> |\n\n"
    "Read as the mean pressure, 1 kPa gives an uptake <<mr:.0f>> % above the printed one and <<md:.3f>> for the doubled diffusivities, so the printed 1.07 lies between the two readings. The module takes out <<r:.0f>> % of the CO2 of the gas in this case, and <<r3:.0f>> % with three mixing points: the pressure falls along the gas path, "
    "and the gain in the apparatus, <<g:.3f>>, is smaller than the <<h:.3f>> at a fixed 1 kPa. At a fixed <<pm:.2f>> kPa, the mean here, it is <<fx:.3f>>, so <<sh:.0f>> % of the difference is the lower pressure itself.",
    mr=100 * MEAN82["c4_rate_dev"], md=MEAN82["t82_two_D"], pm=W82["t82_mean_p"] / 1e3, a=T82[0] * 1e4, b=B["t82_rate"] * 1e4, c=T82[1], d=B["t82_two_D"], e=T82[2], f=B["t82_two_k"], g=B["t82_three"],
    r=100 * B["removed"], r3=100 * B["removed_three"], h=RULE["gain"][1, M.RULE_CASES.index((1e3, 0.0, MOD.velocity))],
    fx=W82["t82_gain_mean_p"], sh=100 * (RULE["gain"][1, M.RULE_CASES.index((1e3, 0.0, MOD.velocity))] - W82["t82_gain_mean_p"]) / (RULE["gain"][1, M.RULE_CASES.index((1e3, 0.0, MOD.velocity))] - B["t82_three"]))
say("**The 32 runs of 30 wt% MEA (DIGITISED).** With nothing fitted on this page the root-mean-square of ln(model/measured) is <<a:.3f>>, with the model on average <<m:.0f>> % high; the author's own simulated points give <<b:.3f>>. "
    "Within 15 % of the measurement, the band the paper names for its model (p. 4918), lie <<n:d>> of 32 runs here and <<k:d>> of 32 for the author's points. So the rebuilt model is the poorer one for the level of the uptake. What the gain depends on is how the uptake changes with the velocity:\n\n"
    "| inlet loading | exponent of the velocity, measured | author's simulation | this page | measured minus this page |\n|---|---|---|---|---|\n<<rows>>",
    a=B["c5_rms"], m=100 * (np.exp(B["c5_mean"]) - 1), b=B["paper_rms"], n=B["c5_within"], k=B["paper_within"],
    rows="\n".join(f"| {y:g} | {a:.3f} | {s:.3f} | {n:.3f} | {a - n:+.3f} |" for y, a, s, n in zip(RUNS.loadings("7.17"), NMEAS, NSIM, NMOD)))
say("The exponents of this page follow the author's simulation within <<g:.3f>>. **One of the four measured series misses:** at a loading of 0.29 the measured exponent is <<c:.3f>> above the model, more than the 0.05 that counts as a miss here; the author's simulation misses it by <<cs:.3f>>. The cause is not established. "
    "The low exponents at 0.068 and 0.20 come partly from the CO2 pressure: the driving force falls by <<fa:.1f>> and <<fb:.1f>> % from the first to the last velocity of these series (by <<fc:.1f>> % at 0.29, where the measured exponent is high). At one pressure of 5 kPa for all velocity runs the model gives <<n5>> for the four series.",
    g=B["c6_gap"], c=B["c8_2"], cs=NMEAS[2] - NSIM[2], fa=100 * B["c7_fall_a"], fb=100 * B["c7_fall_b"],
    fc=100 * M.data_claims(RUNS, FMDEA, F15, drive_loading=0.29)["c7_fall_a"], n5=", ".join(f"{a - q:.3f}" for a, q in zip(NMEAS, (AT5[f"c8_{i}"] for i in range(4)))))
say("**Salting out.** The baseline of this section is the printed constants with the salting out of the carbamate pair ($h_A$ = 0.079 L/mol, CHOSEN). With Eq. 4.75 as printed, which adds bicarbonate and carbonate (0.173 L/mol), "
    "two verdicts above change: the exponents differ from the author's by up to <<g4:.3f>> instead of <<g0:.3f>>, beyond the window of <<w:.2f>>, and <<m4:d>> of the 4 series miss instead of <<m0:d>>. "
    "The other numbers move as follows: rms <<r4:.3f>> instead of <<r0:.3f>>, <<n4:d>> of 32 runs within 15 % instead of <<n0:d>>, and <<d4:.3f>> instead of <<d0:.3f>> for the doubled diffusivities of Table 8-2. "
    "With the termolecular rate law (page `C2.24`) and the baseline salting out, <<mt:d>> of the 4 series miss.",
    g4=HS["salt_c6_gap"], g0=B["c6_gap"], w=C6_WINDOW, m4=HS["salt_misses"], m0=B["c8_misses"], r4=HS["salt_rms"], r0=B["c5_rms"], n4=HS["salt_within"], n0=B["c5_within"],
    d4=HS["salt_two_D"], d0=B["t82_two_D"], mt=TERS["salt_misses"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
k = RUNS.velocity_runs
ax[0].loglog(RUNS.measured[~k] * 1e4, MODEL[~k] * 1e4, "o", label="this page, pressure runs")
ax[0].loglog(RUNS.measured[k] * 1e4, MODEL[k] * 1e4, "s", label="this page, velocity runs")
ax[0].loglog(RUNS.measured * 1e4, RUNS.simulated * 1e4, "x", color="0.4", label="author's simulation")
q = np.array([0.1, 6])
ax[0].loglog(q, q, "k-", lw=0.8)
ax[0].fill_between(q, 0.85 * q, 1.15 * q, color="0.9", label="15 %")
ax[0].set(xlabel="measured uptake, 10⁻⁴ mol/s", ylabel="computed uptake, 10⁻⁴ mol/s", title="30 wt% MEA, nothing fitted on this page (DIGITISED data)")
ax[0].legend(fontsize=8)
for y, c in zip(RUNS.loadings("7.17"), ("C0", "C1", "C2", "C3")):
    j = k & (RUNS.y0 == y)
    ax[1].loglog(RUNS.v[j] * 1e3, RUNS.measured[j] * 1e4, "o", color=c, label=f"loading {y:g}")
    ax[1].loglog(RUNS.v[j] * 1e3, MODEL[j] * 1e4, "-", color=c)
ax[1].set(xlabel="liquid velocity, mm/s", ylabel="uptake, 10⁻⁴ mol/s", title="velocity runs: measured (markers), this page (lines)", ylim=(0.5, 6))
ax[1].legend(fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 4. Where the gas leaves and where it enters

# %%
FITS = []
for base, start in ((PR, (1.4, 0.6)), (TER, (1.6, 0.6)), (H4, (1.9, 0.6)), (PR, (None, 0.7)), (PR, (0.8, None))):    # None: the factor stays 1
    f, e = timed("refits", M.refit, base, RUNS.p, RUNS.y0, RUNS.v, RUNS.measured, start=start)
    FITS.append((base.with_(f_k=f[0] ** 2, f_cb=f[1]), f, e))
B["fit_wall"], B["fit_D"] = FITS[0][1]
NAMES = ["printed constants", "same, termolecular rate law", "same, all ion coefficients (0.173)", "two factors fitted", "termolecular, two factors fitted",
         "0.173, two factors fitted", "factor on $D$ fitted", "factor on the wall conductance fitted"]
SETS = [PR, TER, H4] + [f[0] for f in FITS]
FACT = [(1, 1)] * 3 + [tuple(f[1]) for f in FITS]
MAIN = [0, 1, 3, 4]                    # the sets of the claims: printed constants and two-factor fits, both rate laws
b, GE, DE = timed("ends", M.end_claims, SETS, use=MAIN)
B.update(b)
X100 = timed("ends", M.end_claims, [SETS[i] for i in MAIN], 100)[0]     # reaction and membrane a hundred times faster
RM = [B["c5_rms"], TERS["salt_rms"], HS["salt_rms"]] + [f[2] for f in FITS]
B["low_max_value"], B["low_min_value"], B["high_min_value"], B["high_max_value"] = (B[k] for k in ("c10_low_max", "c10_low_min", "c10_high_min", "c10_high_max"))
FLOOR = lambda r: (1 - RUNS.pressure_slopes(r)[:, 0]) / 3   # noqa: E731
say("How large is the gain at the two ends of a flue-gas absorber? The paper names 5.5 vol% CO2 and 80 % removal for its pilot tests (p. 4918), hence about 1.1 kPa where the gas leaves; the page takes 1.1 and 5 kPa (CHOSEN), both at the inlet loading 0.2 (CHOSEN), so that only the pressure changes. "
    "The answer depends on constants that the measurements test, so the table also has sets that were fitted to the 32 runs: a factor on the wall conductance $\\sqrt{k\\,D_{CO_2}}/H$, a factor on $D$, or both. "
    "The termolecular rate law is that of Aboudheir et al. (2003), page `C2.24`. Gain of three points / factor of the doubled diffusivity:\n\n"
    "| constants | factors (wall, $D$) | rms of ln uptake, 32 runs | 1 kPa, loading 0, 16.8 mm/s | 1.1 kPa, loading 0.2, 8.4 mm/s | 5 kPa, loading 0.2, 8.4 mm/s |\n|---|---|---|---|---|---|\n<<rows>>",
    rows="\n".join(f"| {n} | {f[0]:.2f}, {f[1]:.2f} | {e:.3f} | " + " | ".join(f"{g:.3f} / {d:.3f}" for g, d in zip(GE[:, i], DE[:, i])) + " |"
                   for i, (n, f, e) in enumerate(zip(NAMES, FACT, RM))))
say("Three points bring <<a:.0f>> to <<b:.0f>> % at 1.1 kPa and <<c:.0f>> to <<d:.0f>> % at 5 kPa over the four main sets (printed constants and two fitted factors, both rate laws), and in each set the gain at 5 kPa is larger, by <<e:.2f>> or more. "
    "With the rate constant and the membrane coefficient a hundred times larger the model gives <<x0:.0f>> to <<x1:.0f>> % at 1.1 kPa: what keeps the gain small at low pressure is the resistance of the reaction layer and the membrane, on which mixing the liquid has little direct effect. "
    "The trend with the pressure is the author's own result: diffusion of the ionic products controls \"for all conditions except at very low partial pressures\" (TH p. 181). The numbers for the gain are added here.",
    a=100 * (B["c10_low_min"] - 1), b=100 * (B["c10_low_max"] - 1), c=100 * (B["c10_high_min"] - 1), d=100 * (B["c10_high_max"] - 1), e=np.floor(100 * B["c10_difference"]) / 100,
    x0=100 * (X100["c10_low_min"] - 1), x1=100 * (X100["c10_low_max"] - 1))

# %% [markdown]
# ### 5. What the measurements say about the low pressures

# %%
GOOD = [i for i, e in enumerate(RM) if e < 0.1]          # the sets that come closest to the 32 runs
FR = timed("ends", M.fit_range, [SETS[i] for i in GOOD])[0]
B.update(FR)
F_M, F_0, F_2, F_5 = FLOOR(RUNS.measured), FLOOR(MODEL), *(FLOOR(timed("runs", RUNS.model, SETS[i], grid=M.Grid(cells=64))) for i in (3, 4))
F_S = FLOOR(RUNS.simulated)
B["floor_measured"] = F_M[0]
say("No velocity was varied at 1 kPa. The pressure runs give an indirect answer. When the uptake at a given wall loading is proportional to the pressure ($p_{eq}$ at the wall is small) and the liquid follows the cube-root law, the exponent of the velocity is $(1-e_p)/3$, with $e_p$ the exponent of the uptake in the CO2 pressure "
    "(at higher loadings, where $p_{eq}$ counts, it is a lower estimate). Between the two lowest pressures of each series of TH Fig. 7.16 (DIGITISED):\n\n"
    "| inlet loading | pressures, kPa | measured | author's simulation | printed constants | two factors fitted | termolecular, two factors |\n|---|---|---|---|---|---|---|\n<<rows>>",
    rows="\n".join(f"| {y:g} | {RUNS.p[(~k) & (RUNS.y0 == y)][0] / 1e3:.2f}, {RUNS.p[(~k) & (RUNS.y0 == y)][1] / 1e3:.2f} | " + " | ".join(f"{q[i]:.3f}" for q in (F_M, F_S, F_0, F_2, F_5)) + " |"
                   for i, y in enumerate(RUNS.loadings("7.16"))))
_n = np.log((RUNS.p[~k][1] / RUNS.p[~k][0]))
say("In <<n:d>> of 4 series the measured value is above that of the printed constants; at the lowest loading it is <<a:.3f>> against <<b:.3f>>. Two uptakes with independent errors of 5 % would move it by <<s:.3f>>, so this one pair is <<z:.1f>> such errors away; the fourth series (loading 0.4) differs by <<m:.3f>> only. "
    "The author writes that his model \"seems to give a slight overprediction of the effect of increasing CO2 partial pressure in the MEA-system, especially at low loading\" (TH p. 159), and that the reason \"is not clear, but it may be related to the equilibrium model through the free CO2 solubility\" (p. 160). "
    "So the runs speak for a gain at low pressure above that of the printed constants. The sets that come closest to the 32 runs (rms below 0.1) give <<lo2:.2f>> to <<hi2:.2f>> at 1.1 kPa and a loading of 0.2. "
    "For the case of TH Table 8-2 itself (1 kPa at the gas inlet, falling along the module) the same sets give <<lo:.2f>> to <<hi:.2f>>, the printed constants <<pc:.3f>> and the thesis <<th:.2f>>. "
    "A factor on the wall conductance alone lowers the gain, but leaves an rms of <<e:.2f>>.",
    n=B["floor_above"], a=F_M[0], b=F_0[0], s=np.hypot(0.05, 0.05) / 3 / _n, z=(F_M[0] - F_0[0]) / (np.hypot(0.05, 0.05) / 3 / _n), m=F_M[3] - F_0[3],
    lo=1 + FR["fit_more_min"], hi=1 + FR["fit_more_max"], pc=B["t82_three"], th=F30, lo2=GE[1][GOOD].min(), hi2=GE[1][GOOD].max(), e=RM[-1])

# %% [markdown]
# ### 6. Limits

# %%
STATE = timed("velocity profile", M.outlet_profile, PR)
b = M.profile_claims(PR, PROFILE, STATE)[0]
B.update(b)
_u = timed("spacing", M.uptake, PR, 5e3, 0.2, M.V_LOW, 3, places=(0.1, 0.2, 0.3))[0]
B["uneven"] = _u / RULE["rate"][M.RULE_CASES.index((5e3, 0.2, M.V_LOW))]
say("- **Spacing.** Points at 0.1, 0.2 and 0.3 of the length give <<u:.2f>> where even spacing gives <<e:.2f>> (5 kPa, loading 0.2, 8.4 mm/s).\n"
    "- **Ideal points.** Real ones mix in part, take room and cost pressure. None of this is in the model.\n"
    "- **Gas pressure.** The gains hold at a fixed pressure; Result 3 shows the size of the effect for the short module.\n"
    "- **Gravity.** The paper (p. 4913) and the thesis (TH pp. 155 and 181) report a flow calculation with the viscosity and density gradients of the liquid and find a negligible deviation from the parabolic profile; the page uses the parabola too. "
    "A force balance of this page (5 kPa, inlet loading 0.1, both CHOSEN; the sources do not state them for their calculation) agrees with the profile drawn in TH Fig. 7.14 (p. 156, DIGITISED) when it has the viscosity gradient alone (rms <<v:.3f>> of the ratio to the parabola). "
    "With the weight of the absorbed CO2 along an upright tube added, it differs from it by <<up:.2f>> (liquid flowing up) or <<dn:.2f>> (down). The reason for the difference is not established. The rule is not tested for tubes in which the weight changes the flow.",
    u=B["uneven"], e=B["gain3_5kPa"], v=B["c12_viscosity"], up=B["c12_up"], dn=B["c12_down"])

# %% [markdown]
# ## Validation
#
# The check table above is the first validation. The others follow. The grid window applies to self-convergence orders, from three levels without a reference; the limit of the grids is then
# compared with the check script.

# %%
_ref = float(_tab.set_index("name").value["rate_5kPa_y0.2_v16.8"])
b, NG, KG = timed("ladders", M.ladder_claims, PR, reference=_ref)
B.update(b)
B.update(timed("routes", M.route_claims, PR, two_field=RULE["gain"][1, M.RULE_CASES.index((5e3, 0.2, M.V_LOW))],
               two_raised=RULE["raised"][1, M.RULE_CASES.index((1e4, 0.4, MOD.velocity))]))
say("| check (5 kPa, loading 0.2, unless stated) | result | window (CHOSEN before the run, planning values known) |\n|---|---|---|\n"
    "| order in the cells, 32, 64, 128 | <<a:.3f>> | 1.9 to 2.1 |\n| order in the steps, 30, 60, 120, without extrapolation | <<b:.3f>> | 0.9 to 1.1 |\n"
    "| limit of the grids against the check script (BDF, other grid) | <<c:.1e>> relative | below 1e-3 |\n"
    "| tighter `newton` tolerance (1e-12 for 1e-9) | below 1e-9 relative (here <<d:.0e>>) | below 1e-9 |\n"
    "| gain of three points, one field with a wall law against two fields (8.4 mm/s) | <<e:.1e>> | below 2e-3 |\n"
    "| factor of the raised diffusivity, the same two routes (10 kPa, loading 0.4, 16.8 mm/s) | <<r:.1e>> | below 5e-3 |\n"
    "| gain at a saturated wall, `WallLawTubes` against the eigenfunction series | <<f:.1e>> | below 1e-3 |\n\n"
    "Rise of the loading on the three grids: <<g>>; with the three step numbers: <<h>>. The finest differences, <<i:.0e>> and <<j:.0e>>, are far above the effect of the solver tolerance.",
    a=B["c11_grid"], b=B["c11_steps"], c=B["c11_limit_gap"], d=B["c11_solver"], e=B["route_gap"], r=B["route_gap_raised"], f=B["series_gap"], g=", ".join(f"{q:.6f}" for q in NG), h=", ".join(f"{q:.6f}" for q in KG),
    i=NG[2] - NG[1], j=KG[2] - KG[1])
_cmp = []
for i, (p, y, v) in enumerate(M.RULE_CASES):
    q = f"{p / 1e3:g}kPa_y{y:g}_v{v * 1e3:.1f}"
    if "rate_" + q in CV:
        _cmp.append((RULE["rate"][i] / CV["rate_" + q] - 1, RULE["gain"][1, i] - CV["gain3_" + q]))
say("The one-field model replaces the reaction layer by its thin-layer uptake $(p - p_{eq})/(1/k_m + H/\\sqrt{k\\,D_{CO_2}})$, so it is a second structure and not the same equations solved twice; the two share the radial operators and the property functions. "
    "The tables of Results 1 and 4 use 48 cells. In <<n:d>> cases that the check table has too, extrapolation in the cells moves the uptake by at most <<ur:.1f>> % and the gain of three points by at most <<gr:.4f>>.",
    n=len(_cmp), ur=100 * max(abs(a) for a, _ in _cmp), gr=max(abs(g) for _, g in _cmp))

# %% [markdown]
# ## What pymrm adds
#
# The rule itself is a scaling argument and needs no solver, and reading the printed factors as gains needs only the rule. The gains by the velocity rule are arithmetic on the data. pymrm carries the tests: the reacting tube with two
# fields whose diffusivities follow the loading (`construct_grad`, `construct_div`, `construct_coefficient_matrix`, `NumJac`, `newton`), marched as a batch, with a restart at each mixing point; the comparison with the printed Table 8-2 and with the 32 runs;
# and the range of the gain at low pressure. In neither source: that the printed sensitivity to the diffusivity can be read as the gain of mixing points when a reaction and a membrane also resist, how far this holds,
# and the size of the gain at 1.1 and 5 kPa, about the CO2 pressures at the two ends of such an absorber. From the sources: the advice itself (p. 4918), the cube-root law (its Eq. 47 contains the same equivalence for physical absorption) and the remark that in the
# fast reaction regime "practically no dependence of liquid velocity would be expected" (p. 4917), and the trend with the pressure (TH p. 181).

# %% [markdown]
# ## Reuse
#
# - **In practice:** for 30 wt% MEA in this tube (40 °C, 8.4 mm/s, loading 0.2) three ideal mixing points raise the uptake by about 30 to 45 % at 5 kPa, but by about 10 to 20 % at 1.1 kPa (Results 4), where the cube-root law would promise 59 %. In a tube of 1 mm, the size in the pilot module (p. 4918), the same length and velocity give $X$ near 0.1: the rule no longer holds, and the gain at 5 kPa is about 1.20 (last cell of this section). Compare that with the cost and the pressure drop of the points, which the page does not know.
# - **Reading a published sensitivity table:** take the factor for *both* diffusivities doubled, amine and bound CO2, not that of free CO2. It is about the gain of three points for that tube, flow and pressure. For another number of points the diffusivity has to be raised by $\sqrt{N+1}$.
# - **Your own tube:** `mixing_gain(radius, length, velocity, diffusivity, amine, wall_law, y0, points)` in `model.py` returns the gain with the points (`gain`), with the raised diffusivity (`raised`) and $X$. `wall_law` is the uptake in mol/(m² s) as a function of the wall loading at your CO2 pressure;
#   `Properties.wall_law(p, radius, wall)` is that of 30 wt% MEA at 40 °C. The function takes the reaction layer as thin beside the tube, so it cannot show the failure at a slow reaction (Results 1). It warns when, at a saturated wall of the same $X$ and number of points, the raised diffusivity would promise over 0.02 more than the points give (for three points from $X$ = 0.0288 on, until in a very long tube both ratios tend to 1). `gain` is the one to use, also where no warning comes. The function stops at a velocity that is not positive, less than one point, an inlet loading outside `y_range` (0 to 0.5 for the MEA curves), or a solution that would give off CO2.
#   For another amine give its own `wall_law`, `diffusivity` and `y_range`; that was not tried here with real constants.
# - **A gas that is depleted:** use the function per piece of the absorber with the local pressure and solve the gas balance around it, as `inlet_case` does for one module with a mean pressure.
# - **What the page does not know:** the gain of a real mixing point, turbulent flow, temperatures other than 40 °C except for the printed factors, uneven mixing, and the velocities and pressure drop that a design with inserts would need.
# - **Related pages:** `A3.15` (Graetz tube), `C2.24` (rate law of MEA), `F3.1` (enhancement factor of a film), `F3.5` (film with several amines), `H1.3` (concentration polarisation in a membrane tube).
#
# The cell runs the function on two cases that are not used above: the short tube of TH Table 8-4 (p. 171), and a slow reaction at 90 kPa; then at the ends of its input range and with wrong inputs.

# %%
B.update(timed("reuse", M.reuse_claims, PR))
_p84 = {c: printed("30 wt% MEA", 1, col=c, table=OTHER) for c in ("rate_mol_s", "factor_2D_both")}
B["other_rate_dev"] = B["other_rate"] / _p84["rate_mol_s"] - 1
say("**Another tube** (5 cm long, 1 mm wide, 100 tubes, 1 kPa, fresh 30 wt% MEA, 5 cm/s from the printed contact time of 1 s; wall of 240 µm CHOSEN, not printed): $X$ = <<x:.4f>>, three points <<g:.3f>>, doubled diffusivity <<d:.3f>>, printed <<f:.2f>>. "
    "The uptake is <<r:.2e>> mol/s for the printed <<rp:.2e>>.\n\n"
    "**A slow reaction at 90 kPa** ($k_2$ of MEA divided by 600, about the size of MDEA; everything else as for MEA, so this is not a model of MDEA; reaction layer taken as thin): <<s:.3f>> and <<sd:.3f>>.",
    x=B["other_X"], g=B["other_gain"], d=B["other_raised"], f=_p84["factor_2D_both"], r=B["other_rate"], rp=_p84["rate_mol_s"], s=B["slow_gain"], sd=B["slow_raised"])


def tube(**change):
    """mixing_gain for the module at 5 kPa, with changes."""
    kw = dict(radius=MOD.radius, length=MOD.length, velocity=M.V_LOW, diffusivity=PR.d_cb, amine=PR.c.amine, wall_law=PR.wall_law(5e3), y0=0.2, points=3)
    return M.mixing_gain(**{**kw, **change}, grid=M.Grid(cells=32, steps=20))


for label, change in (("inlet loading 0", dict(y0=0.0)), ("inlet loading 0.5, 10 kPa", dict(y0=0.5, wall_law=PR.wall_law(1e4))), ("30 points", dict(points=30)),
                      ("1 mm tube of 0.43 m", dict(radius=0.5e-3, wall_law=PR.wall_law(5e3, 0.5e-3)))):
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        q = tube(**change)
    print(f"{label:<28} gain {q['gain']:.3f}, raised {q['raised']:.3f}, X {q['X']:.4f}" + "".join(f"; warning: {w.message}" for w in told))
for change in (dict(velocity=-0.01), dict(points=0), dict(y0=0.6), dict(y0=0.45, wall_law=PR.wall_law(100.0))):
    try:
        tube(**change)
    except ValueError as err:
        print("refused:", err)

# %% [markdown]
# ### Claims and break table
#
# Each number above that a sentence rests on is registered with its check. The break table then injects one defect, or puts one competing reading in the place of the page's, and shows which claims fail.

# %%
V_ = lambda r, a=0.0: ("value", dict(rtol=r, atol=a))                                    # noqa: E731
CH = lambda lo=None, hi=None, note="": ("bound", dict(min=lo, max=hi, basis="chosen", note=note))   # noqa: E731
_e = np.abs(np.abs(np.r_[MODEL, RUNS.simulated] / np.tile(RUNS.measured, 2) - 1) - 0.15)
_m = np.abs(np.abs(NMEAS - NMOD) - 0.05).min()
SPEC = {
    "c1_gap": CH(hi=0.03, note="three points against the doubled diffusivity, 30 cases"), "c1_gap_largest": V_(1e-2),
    "c1_gap_rel": CH(hi=0.05, note="gap of three points over the gain minus one, 30 cases"),
    "c2_gap1": CH(hi=0.02, note="one point, 5 kPa, loading 0.2"), "c2_gap9": CH(hi=0.05, note="nine points, same case"),
    "gain3_5kPa": V_(2e-3), "long_gap_a": V_(1e-2), "long_gap_b": V_(1e-2),
    "free_share": CH(hi=0.01, note="free part of the uptake, k2 divided by 1e5, two pressures"), "free_gap": CH(hi=0.02, note="gap of three points in the same cases"),
    "freer_share": V_(1e-2), "freer_gap": V_(1e-2),
    "gap_wall_slow": V_(1e-3), "gap_wall_module": V_(1e-3), "gap_wall_fast": V_(1e-3), "gap_wall9_fast": V_(1e-3), "gap_wall_max": V_(1e-3), "x_zero": V_(1e-3), "x_limit": V_(1e-3),
    "c3_dev": CH(-0.02, 0.02, "doubled D at a saturated wall, X 0.008, minus the printed 1.54"),
    "c3_raised": V_(1e-5), "c3_gain": V_(1e-5), "c3_faster": V_(1e-5), "cube_root": V_(1e-9),
    "print_mea15": V_(1e-9), "print_mdea": V_(1e-9), "print_mea30": V_(1e-9),
    "c4_rate_dev": CH(-0.05, 0.05, "Table 8-2, uptake"), "c4_D_gap": CH(-0.03, 0.03, "Table 8-2, doubled D"), "c4_k_gap": CH(-0.03, 0.03, "Table 8-2, doubled k2"), "t82_gain_mean_p": V_(2e-3),
    "t82_three": V_(1e-3), "removed": V_(5e-3),
    "c5_rms_value": V_(1e-3),
    "c5_within": ("exact", dict(margin=_e[:32].min(), min_margin=1e-4, note="of 32 DIGITISED runs within 15 %")),
    "c6_gap": CH(hi=C6_WINDOW, note="exponents against the author's simulation, DIGITISED"),
    "c7_fall_a": CH(0.05, note="fall of the driving force, loading 0.068, DIGITISED"), "c7_fall_b": CH(0.05, note="the same, loading 0.20"),
    "c8_0": V_(1e-2, 2e-3), "c8_1": V_(1e-2, 2e-3), "c8_2": V_(1e-2, 2e-3), "c8_3": V_(1e-2, 2e-3),
    "c8_misses": ("exact", dict(margin=_m, min_margin=5e-3, note="of 4 series, exponent off by more than 0.05; a MISS")),
    "c9_mdea_dev": CH(hi=0.03, note="velocity rule on DIGITISED runs against the printed factor"), "c9_mdea_sim_dev": V_(1e-2),
    "mea_more_first": V_(2e-3), "mea_more_last": V_(2e-3), "fit_more_min": V_(1e-2), "fit_more_max": V_(1e-2),
    "c10_difference": CH(0.10, note="gain at 5 kPa minus that at 1.1 kPa, least of four sets"),
    "low_min_value": V_(2e-3), "low_max_value": V_(2e-3), "high_min_value": V_(2e-3), "high_max_value": V_(2e-3),
    "fit_wall": V_(5e-3), "fit_D": V_(5e-3),
    "floor_above": ("exact", dict(margin=float((F_M - F_0).min()), min_margin=0.01, note="of 4 series, DIGITISED, measured above the printed constants")),
    "floor_model": V_(5e-3), "floor_measured": V_(1e-5),
    "c11_grid": ("bound", dict(min=1.9, max=2.1, basis="theory", note="self-convergence, three grids")), "c11_steps": ("bound", dict(min=0.9, max=1.1, basis="theory", note="self-convergence, three step numbers")),
    "c11_limit_gap": CH(hi=1e-3, note="limit of the grids against the check script"), "c11_solver": ("bound", dict(max=1e-9, basis="tolerance", note="newton tolerance 1e-9 against 1e-12")),
    "t72_mea_am": V_(1e-9), "t72_mea_cb": V_(1e-9), "t72_mdea_dev": CH(hi=5e-3, note="Table 7-2 for MDEA, each factor against that of both together"),
    "salt_c6_gap": V_(2e-2), "salt_misses": ("exact", dict(margin=B["salt_margin"], min_margin=5e-3, note="of 4 series, exponent off by more than 0.05, Eq. 4.75 as printed; a MISS")),
    "route_gap_raised": CH(hi=5e-3, note="raised diffusivity, one field against two fields, 10 kPa, loading 0.4"),
    "c12_viscosity": CH(hi=0.02, note="rms over 15 DIGITISED points"), "c12_up": CH(0.05, note="the same with the weight, flow up"), "c12_down": CH(0.05, note="the same, flow down"),
    "uneven": V_(2e-3), "route_gap": CH(hi=2e-3, note="one field against two fields"), "series_gap": CH(hi=1e-3, note="tube against series"),
    "other_gain": V_(1e-3), "other_raised": V_(1e-3), "other_rate_dev": CH(-0.05, 0.05, "Table 8-4, uptake, wall thickness CHOSEN"), "slow_gain": V_(1e-3), "slow_raised": V_(1e-3),
}
for name, (kind, opt) in SPEC.items():
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)
for lit, name in (("33 %", "mea_more_first"), ("65 %", "mea_more_last"), ("1.56", "c3_gain"), ("7 %", "fit_more_min"), ("12 %", "fit_more_max"), ("0.03", "gap_wall_max"), ("0.06", "gap_wall9_fast"), ("0.03", "x_limit"), ("1 %", "free_share")):
    claims.says(lit, name)

# %%
G2 = M.Grid(cells=32, steps=20)
FEW = ("c1_gap", "c2_gap1", "c2_gap9", "c1_gap_rel", "gain3_5kPa")
few = lambda **kw: {k: v for k, v in M.rule_claims(PR, grid=G2, **kw)[0].items() if k in FEW}   # noqa: E731
_plain = few()
assert all(_plain[k] <= SPEC[k][1]["max"] for k in FEW[:4]) and abs(_plain["gain3_5kPa"] / B["gain3_5kPa"] - 1) < 2e-3   # the short version passes without a defect
wall = lambda **kw: M.wall_claims(PR, **kw)                                              # noqa: E731
runs = lambda pr=PR, **kw: M.run_claims(pr, RUNS, **kw)[0]                               # noqa: E731
data = lambda **kw: M.data_claims(RUNS, FMDEA, F15, **kw)                                # noqa: E731


def ends_x100():
    b = X100
    return {**b, "low_min_value": b["c10_low_min"], "low_max_value": b["c10_low_max"], "high_min_value": b["c10_high_min"], "high_max_value": b["c10_high_max"]}


def fit_simulated():
    f = M.refit(PR, RUNS.p, RUNS.y0, RUNS.v, RUNS.simulated)[0]
    return {"fit_wall": f[0], "fit_D": f[1]}


def profile_with(viscosity, up, down):
    q = M.profile_claims(PR, PROFILE, STATE, (viscosity, up, down))[0]
    return q


def reuse_with(**kw):
    q = M.reuse_claims(PR, **kw)
    return {**q, "other_rate_dev": q["other_rate"] / _p84["rate_mol_s"] - 1}


ROWS = [
    ("diffusivity of free CO2 raised instead", lambda: few(doubled="f_co2")),
    ("mixing points give the area mean", lambda: {**few(weight="area"), **M.fit_range([SETS[i] for i in GOOD], weight="area")[0]}),
    ("diffusivity times N+1 instead of its root", lambda: few(power=1.0)),
    ("longer tubes: diffusivity of free CO2 raised instead", lambda: M.long_claims(PR, doubled="f_co2")[0]),
    ("slow reaction: rate constants ten times smaller", lambda: M.free_claims(PR, 1e-6, 1e-7)[0]),
    ("plug flow at the saturated wall", lambda: wall(profile="plug")),
    ("four times the velocity instead of twice D", lambda: wall(raised="v")),
    ("one mixing point instead of three", lambda: {**wall(points=1), "cube_root": 2 ** (1 / 3), "c1_gap_largest": B["c2_gap1_table"]}),
    ("factors read in another temperature column (70 °C, and 25 °C for 30 wt% MEA)", lambda: dict(
        print_mea15=MEA15[3], print_mdea=MDEA90[3], print_mea30=printed("30 wt% MEA", 1, 25),
        **M.table72_claims({k: printed(k[0], 90, 70, col=k[1], table=OTHER) for k in _t72}, MDEA90[3]))),
    ("Table 8-2: 1 kPa read as the mean", lambda: MEAN82),
    ("Table 8-2: k2 divided by 600", lambda: M.table_claims(PR, T82, f_k=1 / 600)),
    ("no salting out", lambda: M.salting_claims(PR.with_(salting=0.0), RUNS)),
    ("D at the viscosity 1 mPa s", lambda: M.salting_claims(H4.with_(dcb_viscosity=1e-3), RUNS)),
    ("velocity runs all at 5 kPa", lambda: AT5),
    ("author's simulated exponents in place of the page's", lambda: runs(model_exponents=NSIM)),
    ("two fitted factors in place of the printed constants", lambda: runs(SETS[3])),
    ("driving force of the series at 0.41 used for the others", lambda: data(drive_loading=0.41)),
    ("velocity rule with three times the velocity", lambda: data(ratio=3)),
    ("k2 and k_m a hundred times larger", ends_x100),
    ("fit to the author's simulated uptakes", fit_simulated),
    ("measured pressure slope of the author's simulation", lambda: {"floor_measured": F_S[0]}),
    ("uniform radial grid", lambda: M.ladder_claims(PR, parts="cells", stretch=0, reference=_ref)[0]),
    ("step order read on extrapolated values", lambda: M.ladder_claims(PR, parts="steps", extrapolated_steps=True)[0]),
    ("one pass per step in one of the two solves", lambda: M.ladder_claims(PR, parts="solver", passes=1)[0]),
    ("velocity profile: weight up; a tenth of the weights", lambda: profile_with(1.0, 0.1, -0.1)),
    ("velocity profile: weight down in the viscosity case", lambda: {"c12_viscosity": profile_with(-1.0, 1.0, -1.0)["c12_viscosity"]}),
    ("even spacing in place of 0.1, 0.2, 0.3", lambda: {"uneven": B["gain3_5kPa"]}),
    ("one-field route only: no salting out; series for plug flow", lambda: M.route_claims(PR, law_props=PR.with_(salting=0.0), profile="plug", two_field=RULE["gain"][1, M.RULE_CASES.index((5e3, 0.2, M.V_LOW))],
                                                                two_raised=RULE["raised"][1, M.RULE_CASES.index((1e4, 0.4, MOD.velocity))])),
    ("other tube 3 mm wide", lambda: reuse_with(radius=1.5e-3)),
    ("k2 four times larger in the reuse cases", lambda: reuse_with(f_k=4.0)),
]
claims.define_rows([r for r, _ in ROWS])
BREAK = []
for row, f in ROWS:
    for name, x in timed("break table", f).items():
        if name in SPEC:
            BREAK.append((row, name, float(x), claims.breaks(row, name, int(x) if SPEC[name][0] == "exact" else float(x))))

# %%
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for r, _ in ROWS:
    hit = [(m, x) for q, m, x, c in BREAK if q == r and c]
    print(f"{r:<62} {len(hit):6d}  " + "; ".join(f"{m}: {x:.4g}" for m, x in hit[:4]))
_open = sorted(set(claims.metrics) - {m for _, m, _, c in BREAK if c})
print(f"\n{len(ROWS)} rows; {len(claims.metrics) - len(_open)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That mixing points were tested, or what the proprietary data of the thesis contain. That the factor for MDEA was rebuilt. That the printed 1.07 was measured. The rule for turbulent flow, for film models,
# for tubes with $X$ above 0.03, or for tubes in which the weight of the absorbed CO2 changes the flow. The factors of the thesis are taken as printed.
#
# **When you read the sources beside this page.** The range of exponents on p. 4917 is given for "Figures 6b, 7b, and 8b"; the velocity plots are Figs. 8b, 9b and 10b.
# The printed range is 0.25 to 0.41; the digitised points of 30 wt% MEA at loadings of 0.068 and 0.20 give less (Results 3). The caption of Fig. 3b names 15 wt% MEA; the page uses its curve for 30 wt%,
# because it starts at a mole fraction of 0.112 (30 wt% gives 0.112, 15 wt% 0.05). The canister is 280 mm wide in the thesis (TH p. 88) and 28 mm in the paper (p. 4915); 28 mm fits the printed area per volume. The sensitivity factor of TH p. 168 is defined
# by Eq. 7.44 (TH p. 141); p. 168 refers to Eq. 7.40.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

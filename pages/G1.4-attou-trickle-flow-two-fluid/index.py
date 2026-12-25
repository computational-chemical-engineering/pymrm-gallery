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
# title: "Attou, Boyer and Ferschneider: two-fluid trickle-flow pressure gradient and saturation"
# description: "Rebuilds the two-fluid trickle-flow model of Attou, Boyer and Ferschneider (1999), printed complete with no adjustable constant, and tests its published model curves with borrowed properties. One inferred static saturation fits the saturation curves, the 6 MPa stagnant-gas water curve above the split, but not the 0.3 MPa one, is reproduced by the printed equation with the gas-liquid drag active (N2, CHOSEN), removing the drag and re-solving lowers the high-pressure gradient through the saturation it sets, and the axial gas expansion is solved as one monolithic pymrm system."
# categories: [sec:G, struct:S3, struct:S10, tier:T1, data:tier4]
# date: 2026-12-21
# ---
#
# # Attou, Boyer and Ferschneider: two-fluid trickle-flow pressure gradient and saturation
#
# **Catalog ID:** `G1.4` · **Structures:** `S3`, `S10` · **Tier:** T1
#
# Attou, Boyer and Ferschneider (1999), here A99, print a complete two-fluid model of trickle flow through a
# packed bed without an adjustable constant, but not the fluid properties or the static liquid saturation behind
# their figures. **With fluid properties borrowed from Wammes and Westerterp (1991) and no fitted number, the
# printed equations give back two sets of curves that A99 draw: the pressure gradient of Fig. 4 (6 MPa) to 0.55 %
# rms, and the total liquid saturation of Fig. 9 (0.3 to 5.1 MPa) to 0.011 for gas fluxes of at least 0.10
# kg/m2 s.** For stagnant gas (Fig. 3, taken as nitrogen), with one static saturation inferred from Fig. 5, the
# model gives the 6 MPa water curve within its reading error but not the 0.3 MPa curve; a water viscosity inside
# the last printed digit of the borrowed table removes the agreement at 6 MPa. Without the
# drag of the gas on the liquid film, which slit models set to zero, at the liquid velocities tested the
# gradient at 6 MPa would be 16.5 to 42.9 % lower. All this compares with A99's model curves, not with
# measurements.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "G1.4-attou-trickle-flow-two-fluid"  # equals the page directory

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
# Imports. pymrm: newton with NumJac (every sweep as one system; the axial DAE as one (n, 2) system),
# construct_convflux_upwind and construct_div (the axial operator, assembled once per grid),
# compute_boundary_values (the outlet face), checks.find_roots (folds), checks.observed_orders (the cell ladder).
# numpy and scipy: brentq (second route of the closure), solve_ivp (second route of the axial profile).
import contextlib
import io
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M
import studies as S
from studies import C0

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


def up(x, d=4):
    """``x`` rounded up to ``d`` decimals, so that a printed bound holds for the unrounded value."""
    return float(np.ceil(x * 10 ** d) / 10 ** d)


# %% [markdown]
# ## Background
#
# In a trickle bed, gas and liquid flow down cocurrently through a fixed bed of catalyst; the liquid runs as films
# and rivulets over the particles and the gas through the remaining void. The pressure gradient and the liquid
# saturation (the liquid volume per void volume) are the two quantities such a model predicts: the pressure gradient
# determines the pressure drop along the bed, and the saturation describes hold-up, which is relevant to wetting and
# residence time. Correlations fitted to data cover them over a limited range. Slit models (Holub et al., as A99
# cites them) derive them from two momentum balances but take the gas-liquid interaction as zero. A99 keep that
# interaction: the gas drags on the liquid film with a slip velocity. At fixed slip and gas fraction, the quadratic
# term grows with gas density.
#
# A99 compare the model with high-pressure data of Wammes et al., Larachi et al. and Al-Dahhan and Dudukovic, as A99
# cite them; those papers were not consulted for this page, and the page claims no agreement with their data. What the page
# can test is whether A99's printed model, with stated inputs, gives A99's own model curves; which reading of an
# ambiguous step the curves follow; and how the gradient changes when a term is removed. The digitised markers serve
# only as a scale for A99's own error statement (C14). The page also integrates the axial profile with
# gas expansion, which A99 computed (by RK4, p. 793).
#
# The page shares its data systems with G1.7 (Wammes and Westerterp's correlations) and its two-fluid structure
# with G1.3 (Sáez and Carbonell, saturation-only relative permeabilities, no interfacial drag).

# %% [markdown]
# ## The published model
#
# $z$ points down, along the flow; $\alpha$ is the gas fraction of the void volume, $\beta_{tot} = 1 - \alpha$ the
# total liquid saturation and $\beta_{dyn} = 1 - \alpha - \beta_{stat}$ the dynamic one (p. 793). Superficial
# velocities $j_G$, $j_L$. A99 neglect the capillary-pressure gradient (p. 790), so both phases use the same pressure gradient. The interaction
# forces per unit void volume (pp. 791-793), with the constants 180 and 1.8 that A99 take from McDonald et al. (1979), are
#
# $$f_{LS} = A_{LS}\mu_L j_L + B_{LS}\rho_L j_L^2,\quad A_{LS} = \frac{180(1-\varepsilon)^2}{(1-\alpha)^3\varepsilon^3 d_p^2},\quad B_{LS} = \frac{1.8(1-\varepsilon)}{(1-\alpha)^3\varepsilon^3 d_p}\qquad\text{(11c, d)}$$
#
# $$f_{GL} = \alpha\,(A_{GL}\mu_G j_r + B_{GL}\rho_G j_r^2),\qquad j_r = j_G - \frac{\alpha}{1-\alpha}\, j_L\qquad\text{(12a, b)}$$
#
# $$A_{GL} = \frac{180(1-\alpha\varepsilon)^2}{\alpha^3\varepsilon^3 d_p^2}\left(\frac{1-\varepsilon}{1-\varepsilon\alpha}\right)^{2/3},\quad B_{GL} = \frac{1.8(1-\alpha\varepsilon)}{\alpha^3\varepsilon^3 d_p}\left(\frac{1-\varepsilon}{1-\alpha\varepsilon}\right)^{1/3}\qquad\text{(12c)}$$
#
# $$f_i = \alpha\,(A_{GL}\mu_G j_G + B_{GL}\rho_G j_G^2)\qquad\text{(13a, b)}$$
#
# and Eq. 14 (p. 793) combines the gas and liquid mass balances with the momentum balances
#
# $$\alpha\frac{dp}{dz} = -\frac{\Gamma_G}{RT}\alpha p u_G \frac{du_G}{dz} - (f_{GL} + f_i) + \alpha\rho_G g,\qquad
# (1-\alpha)\frac{dp}{dz} = -\Gamma_L(1-\alpha)\rho_L u_L\frac{du_L}{dz} + f_{GL} - f_{LS} + (1-\alpha)\rho_L g,$$
#
# with an ideal gas, $\rho_G = p/(RT)$ (p. 787), where $R$ in A99's equations is the gas-specific constant. Where the velocities do not change ($du/dz = 0$) the two balances
# are two algebraic equations,
#
# $$\frac{dp}{dz} = d_G(\alpha) = \rho_G g - \frac{f_{GL} + f_i}{\alpha},\qquad \frac{dp}{dz} = d_L(\alpha) = \frac{f_{GL} - f_{LS}}{1-\alpha} + \rho_L g,$$
#
# and their difference $F(\alpha) = d_G - d_L = 0$ is one equation in $\alpha$. Adding the two balances, $f_{GL}$
# cancels: $-dp/dz = f_i + f_{LS} - (\alpha\rho_G + (1-\alpha)\rho_L)g$ (an identity, checked below).
#
# | symbol | code | meaning |
# |---|---|---|
# | $\alpha$ | `alpha` | gas fraction of the void volume |
# | $f_{GL}, f_i, f_{LS}$ | `f_GL`, `f_i`, `f_LS` | gas-liquid, gas-solid (through the film), liquid-solid force (Pa/m) |
# | $j_r$ | `j_r` | slip superficial velocity (Eq. 12b) |
# | $d_G, d_L$ | `dG`, `dL` | $dp/dz$ from the gas and the liquid balance (Pa/m) |
# | $F$ | `model.residual` | $d_G - d_L$ |
# | $\Delta p/(\Delta z\,\rho_L g)$ | `model.gradient_star` | the plotted gradient, read as $-dp/dz/(\rho_L g)$ |
#
# **The stagnant-gas case.** At $j_G = 0$ the slip velocity is negative, and the printed $j_r^2$ keeps the
# quadratic term of $f_{GL}$ positive. A99's text says, of that case (p. 793): "Without gas flow, no shear stress is
# exerted on the liquid film by the gas phase and flow is only due to gravity with a resistance due to the shear
# stress at the liquid–solid interface." The page scores four readings against Fig. 3. **a** interprets the
# text by dropping the gas force and the gas weight, **b** removes $f_{GL}$ and keeps the gas hydrostatic weight,
# **c** is Eq. 14 as printed ($f_{GL}$ with $j_r^2$), and **d** uses $|j_r|\,j_r$ in Eq. 12a. Under c and d,
# $F \to +\infty$ at both ends of $(0, 1)$. For the stagnant-gas conditions studied here, the larger root is the
# trickle branch, and it ends at a fold where the two roots merge.

# %% [markdown]
# ## Parameters and assumptions
#
# A99 print the bed of each figure (Figs 3-5: glass spheres, $d_p$ = 3 mm, $\varepsilon$ = 0.39; Fig. 9:
# $d_p$ = 2 mm, $\varepsilon$ = 0.38, $G_L$ = 13.2 kg/m² s), the pressures, the gases of Figs 4, 5 and 9 and the gas
# velocities. Everything else is CHOSEN by the page:
#
# - **Fluid properties** (CHOSEN, borrowed): Wammes and Westerterp (1991), here W91c, Table 2 at 293 K, for water,
#   40 % ethylene glycol and ethanol, and the gas viscosity of N2 and He at 1 and 100 bar. A99 attribute the data of
#   their Figs 3-5 and 9 to other papers, not to W91c; W91c's properties are borrowed for A99's Wammes systems and for
#   Larachi's ethanol (Fig. 9). A99 do not give a temperature for the Fig. 9 data.
# - **Gas density**: ideal gas at 293.15 K (CHOSEN), $R$ = 8.314462618 J/(mol K), $M$ = 28.0134 g/mol (N2) and
#   4.0026 g/mol (He) (CHOSEN). W91c's density coefficients and 298.15 K are scored as other readings.
# - **Gas viscosity** linear in pressure between the Table 2 values (CHOSEN, as G1.7 does); $g$ = 9.81 m/s² (CHOSEN).
# - **Static saturation** $\beta_{stat}$: A99 say it "has been determined experimentally by the authors" (p. 793)
#   and print no value. The page infers it from Fig. 5 (R2) and passes that number on. A99's value is unreported.
# - **Fig. 3 gas**: not named by A99; N2 at both pressures (CHOSEN for the claims); He is shown at 0.3 MPa.
# - **Inertia terms** of Eq. 14 dropped (CHOSEN after R5's relaxation length, computed with the shape factors of A99's
#   p. 790: $\Gamma_L$ = 4/3 for a laminar film and $\Gamma_G$ = 1 for a fully turbulent gas; A99 do not print whether
#   their runs used them). Each figure point is read at the inlet (CHOSEN); the axial profile uses a bed of
#   $H$ = 2.5 m (CHOSEN; W91c's bed is 2.70 m and A99 state none).
# - **Windows and thresholds** of every verdict, fixed in the plan before the run (CHOSEN): listed with each claim.
#   Fig. 9 is judged on $G_G \geq$ 0.10 kg/m² s (CHOSEN).

# %%
W91 = load_data("wammes-westerterp-1991-table2.csv", page=PAGE, dtype=str)
GASES, LIQ, V91 = S.fluids(W91)
print("W91c Table 2 (293 K), as printed:")
for q, s_, u in zip(W91["quantity"], W91["printed"], W91["unit"]):
    print(f"  {q:<28} {s_:>6} {u}")
DIGI_ERR = {k: float(re.search(r"\+-2 px = \+-([0-9.]+) in",   # +-2 px, read from the data sidecars
                                 load_meta(f"attou-1999-{k}-curves.csv", page=PAGE)["acquisition"]["estimated_error"])[1])
            for k in ("fig3", "fig4", "fig5", "fig9")}
print("digitisation error (+-2 px, sidecars): " + ", ".join(f"{k} {v}" for k, v in DIGI_ERR.items()))
print(f"CHOSEN: T {M.T_REF} K, R {M.R_GAS} J/(mol K), g {M.G} m/s2, M_N2 {GASES['N2'].molar_mass} kg/mol, "
      f"M_He {GASES['He'].molar_mass} kg/mol, H {S.H_BED} m, Fig. 9 window G_G >= {S.GG_MIN} kg/m2 s")

# %% [markdown]
# ## The data
#
# Every curve and marker on this page is **DIGITISED** from A99's figures (sidecars in `data/`: 600 ppi embedded
# bitmaps, reading error about 2 px). The model curves are what the page tests. The markers are the data of the
# sources A99 cites, Wammes et al. (1991a) for Fig. 3, Wammes et al. (1991b) for Figs 4 and 5 and Larachi et al.
# (1991a, b) for Fig. 9; none of those papers was consulted. The verdicts C1 to C13 test A99's model curves. C14
# checks the digitised Fig. 4 markers against a 40 % threshold, and Fig. 4's and Fig. 5's markers (DIGITISED) appear
# once each, labelled, as a scale for A99's statement about the data of Wammes et al. (1990, 1991a-c): "the
# relative errors are less than 40 and 15%, respectively, for the pressure gradient and liquid saturation" (p. 794).
# The data behind that statement were not consulted for this page, and no agreement with the Wammes, Larachi or Al-Dahhan data sets is
# claimed. A99's Tables 3-6 summarise data whose individual points A99 do not tabulate. The page leaves those tables
# unreproduced.
#
# W91c's Table 2 is transcribed as strings in `data/wammes-westerterp-1991-table2.csv`. G1.7 transcribed the same
# table; its values are printed beside these once below. G1.7's sidecar records one finding about these rows: its
# density coefficients against the ideal gas at 293 K (1.150 for 1.15 with N2, 0.164 for 0.16 with He). This page
# does not use the coefficients for its headline (ideal gas, CHOSEN); it scores them as a reading in R1.

# %%
DATA = {k: load_data(f"attou-1999-{k}.csv", page=PAGE) for k in
        ("fig3-curves", "fig3-points", "fig4-curves", "fig4-points", "fig5-curves", "fig5-points", "fig9-curves",
         "fig9-points")}
for f_ in ["wammes-westerterp-1991-table2.csv"] + [f"attou-1999-{k}.csv" for k in DATA]:
    print(cite_data(load_meta(f_, page=PAGE)))
for k, d in DATA.items():
    col = d.columns[0]
    print(f"{k:<12} " + ", ".join(f"{n} ({c})" for n, c in d[col].value_counts(sort=False).items()))
G17 = load_data("wammes-1991-parameters.csv", page="G1.7-wammes-high-pressure-trickle-bed", dtype=str)
g17 = dict(zip(G17["quantity"], G17["value"]))
PAIRS = [("water_density", "water_density", 1.0), ("water_viscosity_x1e3", "water_viscosity", 1e3),
         ("eg40_density", "etg40_density", 1.0), ("eg40_viscosity_x1e3", "etg40_viscosity", 1e3),
         ("ethanol_density", "ethanol_density", 1.0), ("ethanol_viscosity_x1e3", "ethanol_viscosity", 1e3),
         ("n2_density_per_bar", "n2_density_per_bar", 1.0), ("he_density_per_bar", "he_density_per_bar", 1.0),
         ("n2_viscosity_1bar_x1e3", "n2_viscosity_1bar", 1e3), ("n2_viscosity_100bar_x1e3", "n2_viscosity_100bar", 1e3),
         ("he_viscosity_1bar_x1e3", "he_viscosity_1bar", 1e3), ("he_viscosity_100bar_x1e3", "he_viscosity_100bar", 1e3),
         ("eps_beta_r", "eps_beta_residual", 1.0)]
_agree = [abs(float(V91[a]) - float(g17[b]) * s_) <= 1e-12 * max(1.0, abs(float(V91[a]))) for a, b, s_ in PAIRS]
print("this page | G1.7: " + "; ".join(f"{a} {V91[a]:g} | {float(g17[b]) * s_:g}" for a, b, s_ in PAIRS))
print(f"{sum(_agree)} of {len(PAIRS)} values agree")
assert all(_agree)

# %% [markdown]
# ## PyMRM implementation
#
# **Cross-sections (R1-R5).** At one cross-section the closure is one algebraic equation in $\alpha$. The page
# solves it where the scan finds a trickle-root bracket. It scans $F$ over $\alpha$ for sign changes at each sweep
# point and brackets the largest detected root. `pymrm.newton` solves the bracketed points as one system with field
# shape $(n, 1)$, residual $F/(\rho_L g)$, a pointwise diagonal Jacobian from `NumJac`, and iterates bounded to each
# bracket (`model.solve_sweep`). `brentq` in the same bracket is the second route. The closure is
# evaluated at the digitised abscissae, without interpolation.
#
# **Folds (R4).** For the stagnant-gas fold calculations under c and d, the scan locates one minimum of $F$ in $\alpha$, and the
# fold is where that minimum is zero. The minimum is the root of $dF/d\alpha$ (complex step) and the fold the root in $Re_L$ of $F$ at the
# minimum, both by `pymrm.checks.find_roots`, which must return exactly one root. The trickle root is then checked to
# exist at 0.99 $Re_f$ and not at 1.01 $Re_f$.
#
# **Axial profile (R6).** Over a bed of height $H$ the pressure falls, the gas expands at constant mass flux and
# $\alpha$ follows the closure. Unknowns $P = p/p_{in}$ (scaled to order one, so `NumJac`'s perturbation suits both
# fields) and $\alpha$ per cell, layout $(n, 2)$:
#
# $$\frac{dP}{dz} - \frac{d_G(\alpha, p)}{p_{in}} = 0,\qquad \frac{F(\alpha, p)}{\rho_L g} = 0,\qquad P(0) = 1.$$
#
# `construct_convflux_upwind` (unit velocity, inlet face $P = 1$ through the operator's boundary, outflow outlet)
# and `construct_div` (`nu = 0`) are assembled once per grid; the closure rows are algebraic. One `newton` solves the
# whole $(n, 2)$ system with the constant operator plus a `NumJac((n, 2))` Jacobian of the pointwise part (the two
# fields of a cell coupled). The outlet pressure is read on the outlet face with `compute_boundary_values`. The
# second route integrates $dP/dz = d_G(\alpha(p), p)/p_{in}$ with `solve_ivp` (DOP853, rtol 1e-12, atol 1e-14;
# Radau as a check of that reference), $\alpha(p)$ by `brentq` on $F$ at each evaluation. Both routes use the same
# closure functions, inlet state and bed length. Grids: uniform, $n$ = 25 to 800 on 2.5 m.

# %%
_t = time.time()
STUDIES = {"fig4": lambda c: S.fig4(DATA, W91, c), "fig5": lambda c: S.fig5(DATA, W91, c),
           "fig9": lambda c: S.fig9(DATA, W91, c), "fgl": lambda c: S.fgl_share(W91, c),
           "inertia": lambda c: S.inertia(W91, c), "axial": lambda c: S.axial(W91, c),
           "ident": lambda c: S.identities(W91, c),
           "inlet": lambda c: S.inlet_reading(DATA, W91, c), "smallgas": lambda c: S.small_gas(W91, c)}
RES = {}


def run(sn, cfg, res):
    """One study; Fig. 3 takes the beta_stat that Fig. 5 infers under the same configuration."""
    if sn == "fig3":
        return S.fig3(DATA, W91, cfg, res["fig5"]["beta_stat"])
    return STUDIES[sn](cfg)


ORDER = ["fig4", "fig5", "fig9", "fig3", "fgl", "inertia", "axial", "inlet", "ident", "smallgas"]
for sn in ORDER:
    _t1 = time.time()
    RES[sn] = run(sn, C0, RES)
    TIMES[sn] = time.time() - _t1
ID = RES["ident"]
CV = S.check_rows(W91, RES)
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
print(f"{len(_dev)} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")
R4, R5, R9, R3, RF, RI, RA, RL = (RES[k] for k in ORDER[:8])
print(f"Newton iterations: Fig. 4 sweep {R4['_nit']}; axial solves (two conditions x {len(S.LADDER)} grids) "
      f"{min(RA['_nit'])} to {max(RA['_nit'])}; no restart logic, every solve checked for success")

# %%
say("**Headline (computed in R1-R6).** Fig. 4: <<c1:.2%>> rms over A99's three model curves. Fig. 5: one static "
    "saturation, <<bs:.4f>>, fits the three curves; W91c's residual hold-up gives <<br:.4f>>. Fig. 9: largest deviation <<c9:.4f>> "
    "in $\\beta_{tot}$ on the window. Fig. 3, 6 MPa split: rms <<c5c:.4f>> under reading c (Eq. 12a as printed, "
    "$f_{GL}$ active at $j_G = 0$) against <<c5a:.4f>> under reading a (the page's interpretation of the text); folds of reading c at $Re_L$ "
    "<<f1:.3f>>, <<f2:.3f>>, <<f3:.3f>> and <<f4:.3f>>. $f_{GL}$ removed lowers the 6 MPa gradient by <<g1:.0%>> to "
    "<<g2:.0%>>. Axial gas expansion over <<H:g>> m: bed-mean gradient <<a1:+.3%>> (6 MPa) and <<a2:+.2%>> (0.3 MPa) "
    "against the inlet. These test A99's model curves; the digitised Fig. 4 markers serve only as a scale (C14), no agreement with the data of Wammes et al., Larachi et al. or Al-Dahhan and "
    "Dudukovic is claimed, and A99's Tables 3-6 are not reproduced. CHOSEN by the page: W91c Table 2 properties, the ideal gas at <<T:g>> K, a gas "
    "viscosity linear in pressure, the static saturation inferred from Fig. 5, N2 for Fig. 3, the mean of the two "
    "water models for the undivided water track of Fig. 3, the inlet-point reading, the inertia terms dropped "
    "($\\Gamma_L$ = 4/3 and $\\Gamma_G$ = 1 in their estimate), $H$ = <<H:g>> m, the Fig. 9 window and every threshold.",
    T=M.T_REF, H=S.H_BED,
    c1=R4["c1_rms"], bs=R5["beta_stat"], br=R5["beta_r_w91c"], c9=R9["c9_maxdev"], c5c=R3["c5_rms_c_6"],
    c5a=R3["c5_rms_a_6"], f1=R3["c8_Re_water_03"], f2=R3["c8_Re_water_6"], f3=R3["c8_Re_eg40_03"],
    f4=R3["c8_Re_ethanol_01"], g1=RF["c10_min"], g2=RF["c10_max"], a1=RA["c13_T0"], a2=RA["c13_LP"])

# %% [markdown]
# ## Results
#
# ### R1: Fig. 4, the pressure gradient at 6 MPa (C1, C2)

# %%
_m = {n: R4[f"c1_mean_{n}"] for n in ("N2_jG0.11", "He_jG0.09", "He_jG0.36")}
_e4 = DIGI_ERR["fig4"] / R4["_y"]
_he = DIGI_ERR["fig4"] / R4["_y"][R4["_lab"] == "He_jG0.09"]
say("**Fig. 4.** Over all <<n>> digitised points of A99's three model curves (water, 6 MPa; reading error about "
    "±<<e:.4f>> in $\\Delta p/(\\Delta z\\,\\rho_L g)$, <<e1:.1%>> to <<e2:.1%>> of the values), the total gradient "
    "$-dp/dz/(\\rho_L g)$ deviates by <<rms:.2%>> rms; the mean deviation per curve is <<m1:+.2%>> (N2, $j_G$ 0.11), "
    "<<m2:+.2%>> (He, 0.09) and <<m3:+.2%>> (He, 0.36). C1 (rms at most 1.5 %, each curve mean at most 1.0 % in size, "
    "fixed in the plan) holds with margins <<mg1:.2%>> and <<mg2:.2%>>. The frictional reading, $(f_i + f_{LS})/(\\rho_L g)$, "
    "misses by <<fr:.1%>> rms (C2: at least 10 %, margin <<mg3:.1%>>), so the total-gradient reading fits the digitised curves better. "
    "Gas density read from W91c's coefficients gives <<w:.2%>> rms, the ideal gas at 298.15 K <<t:.2%>>; the figure "
    "prefers 293.15 K only mildly. For every tenth point (<<ni>> points), using the bed-mean over 2.5 m gives "
    "<<bm:.2%>> rms against <<il:.2%>> at the inlet. The absolute gap in relative RMS error (<<dd:.2%>>) is "
    "smaller than the relative reading error of the low He curve ($j_G$ 0.09: <<h1:.1%>> to <<h2:.1%>>), so the "
    "figure barely tells the two apart.",
    n=R4["fig4_n"], rms=R4["c1_rms"], m1=_m["N2_jG0.11"], m2=_m["He_jG0.09"], m3=_m["He_jG0.36"],
    mg1=0.015 - R4["c1_rms"], mg2=0.010 - R4["c1_absmean_max"], fr=R4["c2_rms"], mg3=R4["c2_rms"] - 0.10,
    w=R4["rd_w91c_rms"], t=R4["rd_T298_rms"], ni=RL["rd_inlet_n"], bm=RL["rd_bedmean_rms"], il=RL["rd_inlet_rms"],
    e=DIGI_ERR["fig4"], e1=_e4.min(), e2=_e4.max(), dd=RL["rd_bedmean_rms"] - RL["rd_inlet_rms"], h1=_he.min(),
    h2=_he.max())
assert RL["rd_bedmean_rms"] - RL["rd_inlet_rms"] < _he.min()

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, col in zip(("N2_jG0.11", "He_jG0.09", "He_jG0.36"), ("C0", "C1", "C2")):
    m_ = R4["_lab"] == name
    ax[0].plot(R4["_jL"][m_], R4["_y"][m_], ".", ms=2, color=col, alpha=0.5, label=f"A99 curve, {name} (digitised)")
    ax[0].plot(R4["_jL"][m_], R4["_tot"][m_], "-", color=col, lw=1, label="model, total gradient")
    ax[0].plot(R4["_jL"][m_], R4["_fric"][m_], ":", color=col, lw=1)
    mp = R4["_plab"] == name
    ax[0].plot(R4["_pj"][mp], R4["_py"][mp], "s", mfc="none", color=col, ms=5)
    ax[1].plot(R4["_jL"][m_], R4["_tot"][m_] / R4["_y"][m_] - 1, ".", ms=2, color=col, label=name)
ax[0].set(xlabel="$j_L$ (m/s)", ylabel=r"$\Delta p/(\Delta z\,\rho_L g)$",
          title="Fig. 4: curves (dots), model (lines), frictional (dotted), markers (DIGITISED, squares)")
ax[0].legend(fontsize=6)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set(xlabel="$j_L$ (m/s)", ylabel="model / curve - 1", title="relative deviation")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R2: Fig. 5, the static saturation the curves imply (C3, C4)

# %%
BETA_STAT = R5["beta_stat"]
say("Each point of A99's Fig. 5 curves (reading error about ±<<e:.4f>>) implies $\\beta_{stat} = \\beta_{tot}$ "
    "(model) $- \\beta_{dyn}$ (curve). The three curves give means <<a:.4f>> (N2, 0.11), <<b:.4f>> (He, 0.09) and "
    "<<c:.4f>> (He, 0.36), a largest standard deviation of <<sd:.4f>> and a spread of means of <<sp:.4f>> (C3: both at "
    "most 0.002, margins <<m1:.4f>> and <<m2:.4f>>). One value fits all three; pooled over the <<n>> points it is "
    "**$\\beta_{stat}$ = <<bs:.4f>>**, which the page passes on to Fig. 3. The page infers this value from A99's curves. "
    "A99's value is unreported. W91c's residual hold-up, $\\varepsilon\\beta_r$ = 0.06 (p. 411), gives <<br:.4f>> at "
    "$\\varepsilon$ = 0.39; the pooled value lies <<m4:.4f>> below the C4 limit <<lim:.4f>> (W91c's value minus "
    "0.03): the curves are not reproduced with W91c's residual hold-up. Against the <<nm>> Fig. 5 markers (DIGITISED, "
    "Wammes et al. 1991b data as drawn) the model with this $\\beta_{stat}$ deviates by <<ma:.1%>> on average and "
    "<<mx:.1%>> at the largest; with $\\beta_{stat}$ itself inferred and a reading error of about ±<<e1:.0%>> at $\\beta$ = 0.1, "
    "this is reported and not judged against A99's 15 %.",
    a=R5["c3_mean_N2_jG0.11"], b=R5["c3_mean_He_jG0.09"], c=R5["c3_mean_He_jG0.36"], sd=R5["c3_sd_max"],
    sp=R5["c3_spread"], m1=0.002 - R5["c3_sd_max"], m2=0.002 - R5["c3_spread"], n=R5["fig5_n"], bs=BETA_STAT,
    br=R5["beta_r_w91c"], m4=R5["c4_margin"], lim=R5["beta_r_w91c"] - 0.03, ma=R5["fig5m_mean_abs"],
    mx=R5["fig5m_max_abs"], e=DIGI_ERR["fig5"], e1=DIGI_ERR["fig5"] / 0.1, nm=len(DATA["fig5-points"]))

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for name, col in zip(("N2_jG0.11", "He_jG0.09", "He_jG0.36"), ("C0", "C1", "C2")):
    m_ = R5["_lab"] == name
    ax[0].plot(R5["_jL"][m_], R5["_y"][m_], ".", ms=2, color=col, alpha=0.5, label=f"A99 curve, {name} (digitised)")
    ax[0].plot(R5["_jL"][m_], R5["_bt"][m_] - BETA_STAT, "-", color=col, lw=1)
    ax[1].plot(R5["_jL"][m_], R5["_bt"][m_] - R5["_y"][m_], ".", ms=2, color=col, label=name)
ax[0].plot(R5["_pj"], R5["_py"], "ks", mfc="none", ms=5, label="markers (DIGITISED)")
ax[0].set(xlabel="$j_L$ (m/s)", ylabel=r"$\beta_{dyn}$", title=r"Fig. 5 with the pooled $\beta_{stat}$")
ax[0].legend(fontsize=6)
ax[1].axhline(BETA_STAT, color="k", lw=0.8, label=r"pooled $\beta_{stat}$")
ax[1].axhline(R5["beta_r_w91c"], color="r", ls="--", lw=0.8, label=r"W91c $\beta_r$")
ax[1].set(xlabel="$j_L$ (m/s)", ylabel=r"implied $\beta_{stat}$", title="model minus curve")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R3: Fig. 9, ethanol-N2 at four pressures (C9)

# %%
_p9 = ("P0.3MPa", "P1.1MPa", "P2.1MPa", "P5.1MPa")
say("With W91c's ethanol (CHOSEN, with no Fig. 9 temperature reported by A99) on A99's printed bed and liquid load, the "
    "model's $\\beta_{tot}$ deviates from A99's curves (reading error about ±<<e:.4f>>) with largest deviations of "
    + ", ".join(f"<<d{i}:.4f>> ({p[1:-3]} MPa)" for i, p in enumerate(_p9))
    + " on the window $G_G \\geq$ 0.10 kg/m² s (C9: at most 0.02 per pressure, margin <<mg:.4f>>), <<rms:.4f>> rms "
    "over all four. Below the window, A99's 2.1 MPa line stays between <<y1:.3f>> and <<y2:.3f>> over its <<nlo>> "
    "points while the model saturation rises, with a largest deviation of <<lo:.3f>>. At $j_G = 0$ this liquid load "
    "has no trickle root under reading a, $(1-\\alpha)^4$ = <<b4:.4f>> > 1. The page does not explain the flat line.",
    **{f"d{i}": R9[f"c9_maxdev_{p}"] for i, p in enumerate(_p9)}, mg=0.02 - R9["c9_maxdev"], rms=R9["c9_rms"],
    lo=R9["c9_low21_maxdev"], nlo=R9["c9_low21_n"], b4=R9["c9_jG0_beta4"], e=DIGI_ERR["fig9"],
    y1=R9["c9_low21_ymin"], y2=R9["c9_low21_ymax"])

# %%
fig, ax = plt.subplots(figsize=(6, 4))
for p, col in zip(_p9, ("C0", "C1", "C2", "C3")):
    m_ = R9["_lab"] == p
    ax.plot(R9["_GG"][m_], R9["_y"][m_], ".", ms=2, color=col, alpha=0.5, label=f"A99 curve {p[1:]} (digitised)")
    ax.plot(R9["_GG"][m_], R9["_bt"][m_], "-", color=col, lw=1)
ax.axvline(S.GG_MIN, color="k", ls=":", lw=0.8)
ax.set(xlabel="$G_G$ (kg/m² s)", ylabel=r"$\beta_{tot}$", title="Fig. 9: A99 curves and the model (lines)")
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# ### R4: Fig. 3, the stagnant-gas case (C5-C8)
#
# Fig. 3 (p. 793) draws $\beta_{dyn}$ against $Re_L = \rho_L j_L d_p/\mu_L$ at $j_G = 0$ for four liquid-pressure
# combinations. The page chooses N2 for the baseline.

# %%
_lq = ("eg40_0.3MPa", "ethanol_0.1MPa", "water_pair")
_c3 = DATA["fig3-curves"]
FIG3_STOP = {"eg": round(float(_c3.loc[_c3["curve"] == "eg40_0.3MPa", "Re_L"].max()), 1),     # to 0.1
             "ethanol": round(float(_c3.loc[_c3["curve"] == "ethanol_0.1MPa", "Re_L"].max()), 1)}
FIG3_DRAWN = {"eg": 9.9, "ethanol": 23.1}    # hand read of the drawn curve ends, Fig. 3 at 300 ppi (about +-0.3)
FIG3_RE_ERR = 0.8                            # percent, the Re_L reading error of the sidecar (+-2 px)
say("At low $Re_L$ A99 draw two water lines, a continuous one above a broken one. Both legend keys are broken, so "
    "the page takes the continuous line as 6 MPa (CHOSEN, the page's inference: readings b, c and d all put the 6 MPa "
    "curve on top there; reading c also crosses the two lines where the drawn lines cross, which b and d do not). The digitised track runs between them and does not separate them up to $Re_L$ = <<r1:.2f>>; from <<r2:.2f>> the two lines are digitised "
    "separately. The page scores the undivided track against the mean of the two model curves (CHOSEN). Under "
    "reading c it implies $\\beta_{stat}$ = <<bm:.4f>> against that mean, <<b03:.4f>> against the 0.3 MPa model "
    "alone and <<b6:.4f>> against the 6 MPa model alone; C6 below is judged on the worst of these. The low-$Re_L$ "
    "windows are <<lo>> to <<h1:g>> for the glycol and to <<h2:g>> for the others (fixed in the plan). The digitised "
    "glycol and ethanol curves stop at $Re_L$ = <<s1:.1f>> and <<s2:.1f>>; A99 draw them on to <<d1:.1f>> and <<d2:.1f>> "
    "(read on the 300 ppi page image, not digitised, and not used below). The reading error of $\\beta_{dyn}$ is about "
    "±<<e:.4f>> and that of $Re_L$ about ±<<er:.1f>> %.",
    r1=_c3.loc[_c3["curve"] == "water_pair", "Re_L"].max(), r2=_c3.loc[_c3["curve"] == "water_6MPa_split", "Re_L"].min(),
    bm=R3["c6_bstat_c_water_pair"], b03=R3["c6_bstat_c_water_pair_03"], b6=R3["c6_bstat_c_water_pair_6"],
    lo=S.RE_MIN, h1=S.RE_LOW["eg40_0.3MPa"], h2=S.RE_LOW["water_pair"], e=DIGI_ERR["fig3"], er=FIG3_RE_ERR,
    s1=FIG3_STOP["eg"], s2=FIG3_STOP["ethanol"], d1=FIG3_DRAWN["eg"], d2=FIG3_DRAWN["ethanol"])
say("**Low $Re_L$, implied $\\beta_{stat}$** (curve reading error about ±<<e:.4f>>): under reading c, "
    + ", ".join(f"<<c{i}:.4f>> ({n})" for i, n in enumerate(_lq))
    + ", each within <<dev:.4f>> of the Fig. 5 value <<bs:.4f>>, the water track under either single model "
    "included (C6: at most 0.005, margin <<mg:.4f>>). Under "
    "reading a: " + ", ".join(f"<<a{i}:.4f>>" for i in range(3)) + "; under b: "
    + ", ".join(f"<<b{i}:.4f>>" for i in range(3)) + ".",
    **{f"c{i}": R3[f"c6_bstat_c_{n}"] for i, n in enumerate(_lq)},
    **{f"a{i}": R3[f"c6_bstat_a_{n}"] for i, n in enumerate(_lq)},
    **{f"b{i}": R3[f"c6_bstat_b_{n}"] for i, n in enumerate(_lq)},
    dev=up(R3["c6_dev_max"]), bs=BETA_STAT, mg=0.005 - R3["c6_dev_max"], e=DIGI_ERR["fig3"])
say("**The high-$Re_L$ split** (curve minus model $\\beta_{dyn}$, with the Fig. 5 $\\beta_{stat}$). Water at 6 MPa, "
    "<<n6>> points: rms <<a6:.4f>> (a), <<b6:.4f>> (b), <<c6:.4f>> (c); under d, <<d6n>> of <<n6>> points have no "
    "trickle root. Water at 0.3 MPa, <<n3>> points, N2: <<a3:.4f>> (a), <<b3:.4f>> (b), <<c3:.4f>> (c), <<d3:.4f>> (d); "
    "with He under c: <<he:.4f>> (<<hen>> of <<n3>> points beyond the He fold). C5 (6 MPa: reading c at most 0.005, "
    "reading a at least 0.02) holds with margins <<m1:.4f>> and <<m2:.4f>>. With He at 6 MPa reading c scores "
    "<<he6:.4f>> and <<he6n>> of <<n6>> points lie beyond its fold. C5 holds with the chosen N2 inputs. "
    "**Fig. 3's 6 MPa water curve above the split is reproduced by reading c within its reading error (N2, CHOSEN; Eq. 12a's $j_r$ squared taken as "
    "printed, $f_{GL}$ active at $j_G = 0$); the 0.3 MPa curve above the split is not reproduced within its reading error, with N2 or with He.** At both pressures the score depends on the "
    "gas (N2 or He) and on the borrowed viscosity: with <<mu:.2f>> mPa s in place of Table 2's 1.0 (inside its last printed "
    "digit), reading c with N2 scores <<p6:.4f>> at 6 MPa and <<p03:.4f>> at 0.3 MPa, the static saturation unchanged. "
    "A99 print neither the gas of Fig. 3 nor the viscosity. The He score is over the <<hok>> of <<n3>> points that have a "
    "trickle root.",
    n6=R3["c5_n_6"], a6=R3["c5_rms_a_6"], b6=R3["c5_rms_b_6"], c6=R3["c5_rms_c_6"], d6n=R3["c5_nosol_d_6"],
    n3=R3["c5_n_03"], a3=R3["c5_rms_a_03"], b3=R3["c5_rms_b_03"], c3=R3["c5_rms_c_03"], d3=R3["c5_rms_d_03"],
    mu=S.C0.mu_probe * 1e3, p6=R3["c5_rms_c_6_mu101"], p03=R3["c5_rms_c_03_mu101"], hok=R3["c5_n_03"] - R3["c5_nosol_c_03He"],
    he=R3["c5_rms_c_03He"], hen=R3["c5_nosol_c_03He"], he6=R3["c5_rms_c_6He"], he6n=R3["c5_nosol_c_6He"], m1=0.005 - R3["c5_rms_c_6"], m2=R3["c5_rms_a_6"] - 0.02)
say("**Folds of reading c** (the trickle branch ends; `find_roots` on the minimum of $F$): water with N2 at "
    "$Re_f$ = <<w3:.4f>> (0.3 MPa, $\\beta_{tot}$ <<bw3:.4f>>) and <<w6:.4f>> (6 MPa, <<bw6:.4f>>), 40 % glycol "
    "<<eg:.4f>>, ethanol <<et:.4f>>. A99's 6 MPa water curve ends at $Re_L$ = <<l6:.2f>>, <<g6:.2f>> below its fold, "
    "and the 0.3 MPa curve at <<l3:.2f>>, <<g3:.2f>> below. At 6 MPa reading c with N2 fits the split with rms <<c6:.4f>> "
    "(reading error ±<<e:.4f>>). At 0.3 MPa the corresponding rms is <<c3:.4f>>. Under reading d the 6 MPa branch folds at <<d6:.4f>>, <<m7:.2f>> below the C7 limit (the "
    "curve end minus 3): reading d cannot draw the 6 MPa curve.",
    w3=R3["c8_Re_water_03"], bw3=R3["c8_bt_water_03"], w6=R3["c8_Re_water_6"], bw6=R3["c8_bt_water_6"],
    eg=R3["c8_Re_eg40_03"], et=R3["c8_Re_ethanol_01"], l6=R3["c5_last_Re_6"], g6=R3["c8_end_gap_6"],
    l3=R3["c5_last_Re_03"], g3=R3["c8_end_gap_03"], d6=R3["c8_Re_d_water_6"], m7=R3["c7_margin"],
    c6=R3["c5_rms_c_6"], c3=R3["c5_rms_c_03"], e=DIGI_ERR["fig3"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cur3 = DATA["fig3-curves"]
for name, col in zip(("eg40_0.3MPa", "ethanol_0.1MPa", "water_pair", "water_6MPa_split", "water_0.3MPa_split"),
                     ("C3", "C2", "C0", "C0", "C1")):
    g_ = cur3[cur3["curve"] == name]
    ax[0].semilogx(g_["Re_L"], g_["beta_dyn"], ".", ms=2, color=col, alpha=0.5)
for name, col in zip(_lq, ("C3", "C2", "C0")):
    Re_, y_, b_ = R3[f"_{name}"]
    ax[0].semilogx(Re_, b_ - BETA_STAT, "-", color=col, lw=1, label=f"reading c, {name}")
for r, ls in zip("abcd", (":", "-.", "-", "--")):
    Re_, y_, b_ = R3[f"_split_{r}_6"]
    ax[1].plot(Re_, b_ - BETA_STAT, ls, color="C0", lw=1, label=f"reading {r}, 6 MPa")
    Re_, y_, b_ = R3[f"_split_{r}_03"]
    ax[1].plot(Re_, b_ - BETA_STAT, ls, color="C1", lw=1, label=f"reading {r}, 0.3 MPa")
for tag, col in (("6", "C0"), ("03", "C1")):
    Re_, y_, b_ = R3[f"_split_c_{tag}"]
    ax[1].plot(Re_, y_, ".", ms=3, color=col)
ax[1].axvline(R3["c8_Re_water_6"], color="C0", lw=0.6)
ax[1].axvline(R3["c8_Re_water_03"], color="C1", lw=0.6)
ax[0].set(xlabel="$Re_L$", ylabel=r"$\beta_{dyn}$", title="Fig. 3: A99 curves (dots), reading c (lines)")
ax[1].set(xlabel="$Re_L$", ylabel=r"$\beta_{dyn}$", title="the split of the water curves; folds of c (vertical)")
ax[0].legend(fontsize=6)
ax[1].legend(fontsize=6, ncol=2)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R5: the gradient without the gas-liquid drag, the inertia terms, the markers (C10, C11, C14)

# %%
say("**$f_{GL}$.** Removing $f_{GL}$ from the same closure lowers the 6 MPa gradient by "
    "<<n1:.1%>> to <<x1:.1%>> on the N2 curve ($j_G$ 0.11), <<n2:.1%>> to <<x2:.1%>> (He, 0.09) and <<n3:.1%>> to "
    "<<x3:.1%>> (He, 0.36) at the sampled $j_L$ values from 0.0005 to 0.013 m/s. On each sweep the smallest sampled "
    "drop is at an endpoint. C10 (at least 10 % on each curve) holds with margin <<mg:.1%>>. At the test condition (N2, $j_G$ 0.11, "
    "$j_L$ 0.005 m/s) $f_{GL}$ = <<fgl:.0f>> Pa/m beside $f_i$ = <<fi:.0f>> and $f_{LS}$ = <<fls:.0f>> Pa/m. "
    "$f_{GL}$ cancels from the summed balances (V3): it acts on the gradient through the saturation it sets.",
    n1=RF["c10_min_N2_0.11"], x1=RF["c10_max_N2_0.11"], n2=RF["c10_min_He_0.09"], x2=RF["c10_max_He_0.09"],
    n3=RF["c10_min_He_0.36"], x3=RF["c10_max_He_0.36"], mg=RF["c10_min"] - 0.10, fgl=CV["B_T0_fGL_Pa_m"],
    fi=CV["B_T0_fi_Pa_m"], fls=CV["B_T0_fLS_Pa_m"])
assert all(RF[f"_c10_argmin_end_{g}_{j:g}"] for g, j in S.FIG4_CURVES)
say("**Inertia.** Linearising Eq. 14 about the saturation root with $\\Gamma_L$ = <<gl:.3f>> and $\\Gamma_G$ = <<gg:.0f>> (A99, p. 790: "
    "a laminar liquid film and a fully turbulent gas; A99 do not print whether their runs used them) "
    "gives saturation relaxation lengths of <<lmin:.2f>> to <<lmax:.2f>> µm at $j_L$ = 0.0005, 0.005 and 0.013 m/s on the three "
    "Fig. 4 curves. The largest is <<r:.4f>> $d_p$ (C11: at most 0.01 $d_p$, margin <<mg:.4f>>). The page drops them.",
    gl=S.C0.gamma_L, gg=S.C0.gamma_G, lmin=RI["c11_Lmin"] * 1e6, lmax=RI["c11_Lmax"] * 1e6, r=RI["c11_ratio"], mg=0.01 - RI["c11_ratio"])
_c14 = int(np.sum(np.abs(R4["_c14_rel"]) < 0.40))
say("**Markers (DIGITISED; Wammes et al. 1991b data as A99 draw them, a scale only).** Against the <<n>> Fig. 4 "
    "markers the model's total gradient deviates by less than 40 % at <<k>> of <<n>> (smallest margin <<mg:.3f>>), "
    "by <<ma:.1%>> on average in size, <<mx:.1%>> at the largest, with a bias of <<b:+.1%>> (standard error <<se:.1%>>). "
    "A99's \"less than 40 and 15%\" (p. 794) covers the data of Wammes et al. (1990, 1991a-c). The comparison here "
    "uses only the digitised Fig. 4 markers.",
    n=R4["c14_n"], k=_c14, mg=float(np.min(np.abs(0.40 - np.abs(R4["_c14_rel"])))), ma=R4["c14_mean_abs"],
    mx=R4["c14_max_abs"], b=R4["c14_bias"], se=R4["c14_se"])

# %%
fig, ax = plt.subplots(figsize=(6, 3.6))
for (g, j), col in zip(S.FIG4_CURVES, ("C0", "C1", "C2")):
    jl_, d_ = RF[f"_c10_{g}_{j:g}"]
    ax.plot(jl_, 100 * d_, color=col, label=f"{g}, $j_G$ {j:g} m/s")
ax.axhline(10, color="k", ls=":", lw=0.8)
ax.set(xlabel="$j_L$ (m/s)", ylabel="drop of the gradient with $f_{GL}$ removed (%)", title="$f_{GL}$ removed and re-solved, 6 MPa")
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# ### R6: the axial profile with gas expansion (C12, C13)

# %%
say("Over $H$ = 2.5 m (CHOSEN), at the test condition (N2, 6 MPa, $j_G$ 0.11, $j_L$ 0.005 m/s) the outlet pressure "
    "is <<p1:.6f>> $p_{in}$ and the bed-mean gradient <<b1:.4f>> against <<i1:.4f>> at the inlet, <<e1:+.3%>> "
    "(C13: at most 1 %, margin <<m1:.3%>>). At 0.3 MPa (N2, $j_G$ 0.11, $j_L$ 0.012 m/s) the gas expands "
    "more: $p_{out}$ = <<p2:.6f>> $p_{in}$, bed-mean <<b2:.4f>> against <<i2:.4f>>, <<e2:+.2%>> (C13: at least 2 %, "
    "margin <<m2:.2%>>). Values from the solve_ivp route (DOP853).",
    p1=RA["ax_Pout_T0"], b1=RA["ax_bedmean_T0"], i1=RA["ax_inlet_T0"], e1=RA["c13_T0"], m1=0.01 - RA["c13_T0"],
    p2=RA["ax_Pout_LP"], b2=RA["ax_bedmean_LP"], i2=RA["ax_inlet_LP"], e2=RA["c13_LP"], m2=RA["c13_LP"] - 0.02)

# %%
fig, ax = plt.subplots(figsize=(6, 3.6))
for tag, col, lab in (("T0", "C0", "6 MPa, $j_L$ 0.005"), ("LP", "C1", "0.3 MPa, $j_L$ 0.012")):
    z_, a_ = RA[f"_prof_{tag}"]
    ax.plot(z_, 1 - a_, color=col, label=lab)
ax.set(xlabel="z (m)", ylabel=r"$\beta_{tot}$", title="liquid saturation along the bed (pymrm, n = 200)")
ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# ## Validation
#
# - **V1, check values.** Every row of `data/check_values.csv` (an independent script, numpy and scipy, no pymrm
#   and no page code) is met within its own rtol before the first claim (above).
# - **V2, two routes per cross-section.** Newton over the Fig. 4, 5 and 9 sweeps against `brentq` in the same bracket.
# - **V3, identities.** The mixture identity ($f_{GL}$ cancels from the summed balances) at every Fig. 4 point;
#   reading a against its closed form $(1-\alpha)^4 = K_1 Re_L/Ga_L + K_2 Re_L^2/Ga_L$; Eq. 12c tends to Eq. 10 as
#   $\alpha \to 1$ (with the gas alone in the void, the gas-liquid coefficients become the single-phase ones; the
#   gap falls in proportion to $1-\alpha$).
# - **V4, the axial ladder (C12).** `checks.observed_orders` of $p_{out}$ and the bed-mean on the triples (50, 100,
#   200) and (100, 200, 400), window [0.95, 1.05] fixed before the run (first-order upwind); Richardson (200, 400)
#   against solve_ivp, relative bound 1e-8 fixed before the run, applied to each of the four quantities; DOP853
#   against Radau; the round-off companion (the conservative scheme telescopes, $\sum_i \Delta z_i S_i = P_{out} - 1$
#   on the 800-cell grid, and the 400-to-800 change is at least 1e3 times that gap).

# %%
_gaps = {f"{q} {t}": RA[f"c12_gap_{q}_{t}"] for t in ("T0", "LP") for q in ("P_out", "bedmean")}
_met = sum(v <= 1e-8 for v in _gaps.values())
say("V2: newton against brentq, largest $|\\Delta\\alpha|$ below 1e-10 on Figs 4, 5 and 9 (here <<g:.1e>>). V3: "
    "mixture identity below 1e-12 relative (here <<mi:.1e>>); reading a against its closed form below 1e-12 (here "
    "<<ra:.1e>>); Eq. 12c at $\\alpha = 1 - \\delta$ differs from Eq. 10 by <<eq:.3f>> $\\delta$ at the larger "
    "($\\delta$ = 1e-8, 1e-9). V4: orders <<omin:.4f>> to <<omax:.4f>> (window [0.95, 1.05]). Richardson against "
    "solve_ivp: " + "; ".join(f"{k} <<g{i}:.2e>>" for i, k in enumerate(_gaps))
    + ". **<<met>> of <<nq>> meet the bound 1e-8 fixed before the run; the 0.3 MPa bed-mean misses it** (by a factor "
    "<<fac:.1f>>). For the 0.3 MPa bed-mean the gap is <<h1:.2e>> on (100, 200), <<h2:.2e>> on (200, 400) and "
    "<<h3:.2e>> on (400, 800); over all four quantities it falls by a factor <<q1:.3f>> to <<q2:.3f>> per doubling, as a "
    "second-order Richardson remainder does. The 0.3 MPa bed-mean gap at (200, 400) exceeds 1e-8, so C12 is missed. The bed-mean is proportional to $1 - p_{out}/p_{in}$, so its relative gap equals that of "
    "$p_{out}$ times $p_{out}/(p_{in} - p_{out})$ (here <<x1:.2e>> against <<x2:.2e>>). DOP853 against Radau below 1e-9 (here <<rd:.1e>>). Telescoping gap below 1e-12 (here "
    "<<t1:.1e>>, <<t2:.1e>>); the smaller ratio of the 400-to-800 change to it is <<rr:.1e>>.",
    g=max(R4["fig4_sweep_gap"], R5["fig5_sweep_gap"], R9["fig9_sweep_gap"]), mi=R4["mixture_identity"],
    ra=ID["id_reading_a_closed_form"], eq=ID["id_eq10_limit_rate"], omin=RA["c12_omin"], omax=RA["c12_omax"],
    **{f"g{i}": v for i, v in enumerate(_gaps.values())}, met=_met, nq=len(_gaps),
    fac=RA["c12_gap_bedmean_LP"] / 1e-8, h1=RA["c12_gap100_bedmean_LP"], h2=RA["c12_gap_bedmean_LP"],
    h3=RA["c12_gap800_bedmean_LP"], q1=RA["c12_gapratio_min"], q2=RA["c12_gapratio_max"], x1=RA["c12_gap_bedmean_LP"],
    x2=RA["c12_gap_P_out_LP"] * RA["ax_Pout_LP"] / (1 - RA["ax_Pout_LP"]), rd=max(RA["c12_radau_T0"], RA["c12_radau_LP"]),
    t1=RA["c12_tele_T0"], t2=RA["c12_tele_LP"], rr=min(RA["c12_roundoff_ratio_T0"], RA["c12_roundoff_ratio_LP"]))

# %% [markdown]
# ### Claims
#
# Values are held to this run; verdicts are margins to thresholds fixed in the plan before the run (CHOSEN);
# identities are labelled so.


# %%
TH = {  # name of the margin -> (input, threshold, side): margin = threshold - x ("le") or x - threshold ("ge")
    "c1_rms_margin": ("c1_rms", 0.015, "le"), "c1_mean_margin": ("c1_absmean_max", 0.010, "le"),
    "c2_margin": ("c2_rms", 0.10, "ge"), "c3_sd_margin": ("c3_sd_max", 0.002, "le"),
    "c3_spread_margin": ("c3_spread", 0.002, "le"), "c5c_margin": ("c5_rms_c_6", 0.005, "le"),
    "c5a_margin": ("c5_rms_a_6", 0.02, "ge"), "c6_margin": ("c6_dev_max", 0.005, "le"),
    "c9_margin": ("c9_maxdev", 0.02, "le"), "c10_margin": ("c10_min", 0.10, "ge"),
    "c11_margin": ("c11_ratio", 0.01, "le"), "c13_T0_margin": ("c13_T0", 0.01, "le"),
    "c13_LP_margin": ("c13_LP", 0.02, "ge")}


def metrics(res):
    """The flat dict of claim inputs from a set of study results (margins and counts derived)."""
    out = {}
    for d_ in res.values():
        out.update({k_: v for k_, v in d_.items() if not k_.startswith("_")})
    for k_, (x_, t_, s_) in TH.items():
        if x_ in out:
            out[k_] = t_ - out[x_] if s_ == "le" else out[x_] - t_
    if "fig4" in res:
        rel_ = res["fig4"]["_c14_rel"]
        out["c14_count"] = int(np.sum(np.abs(rel_) < 0.40)) if np.all(np.isfinite(rel_)) else np.nan
    if "axial" in res:
        out["c12_omin_window"], out["c12_omax_window"] = out["c12_omin"], out["c12_omax"]
        g_ = [res["axial"][f"c12_gap_{q}_{t}"] for t in ("T0", "LP") for q in ("P_out", "bedmean")]
        out["c12_gaps_met"] = int(sum(v <= 1e-8 for v in g_)) if np.all(np.isfinite(g_)) else np.nan
    return out


BASE = metrics(RES)
VALUES = [k for k in BASE if k.startswith(("c1_mean_", "c3_mean_", "c3_sd_", "c6_bstat_", "c8_bt_", "ax_",
                                             "c10_min_", "c10_max_", "c9_maxdev_", "rd_"))
          and not k.endswith(("_n", "_margin"))]
VALUES += ["c1_rms", "c1_absmean_max", "c2_rms", "c14_mean_abs", "c14_bias", "c14_se", "c14_max_abs", "c3_sd_max",
           "c3_spread", "beta_stat", "beta_r_w91c", "fig5m_mean_abs", "fig5m_max_abs", "c9_maxdev", "c9_rms",
           "c9_low21_maxdev", "c9_jG0_beta4", "rd_inlet_rms", "rd_bedmean_rms", "c6_dev_max", "c5_rms_a_6", "c5_rms_b_6", "c5_rms_c_6", "c5_rms_a_03",
           "c5_rms_b_03", "c5_rms_c_03", "c5_rms_d_03", "c5_rms_c_03He", "c5_rms_c_6He", "c5_rms_c_6_mu101", "c5_rms_c_03_mu101", "c8_end_gap_6", "c8_end_gap_03",
           "c10_min", "c10_max", "c11_Lmin", "c11_Lmax", "c11_ratio", "c13_T0", "c13_LP", "c12_omin", "c12_omax"]
VALUES = list(dict.fromkeys(VALUES))
CH = "threshold fixed in the plan before the run (CHOSEN)"


def register(B):
    """All claims, from one dict of claim inputs."""
    for n_ in VALUES:
        claims.value(n_, B[n_], rtol=1e-6)
    for k_ in ("water_03", "water_6", "eg40_03", "ethanol_01", "d_water_6"):
        claims.value(f"c8_Re_{k_}", B[f"c8_Re_{k_}"], rtol=1e-8, note="fold Re_L by find_roots")
    for t_ in ("T0", "LP"):
        for q_ in ("P_out", "bedmean"):
            claims.value(f"c12_gap_{q_}_{t_}", B[f"c12_gap_{q_}_{t_}"], rtol=1e-3,
                         note="|Richardson(200, 400) - solve_ivp| / solve_ivp")
            for n_ in ("100", "800"):
                claims.value(f"c12_gap{n_}_{q_}_{t_}", B[f"c12_gap{n_}_{q_}_{t_}"], rtol=1e-2,
                             note=f"|Richardson on the pair ending at {n_} cells - solve_ivp| / solve_ivp")
        claims.bound(f"c12_radau_{t_}", B[f"c12_radau_{t_}"], max=1e-9, basis="tolerance",
                     note="DOP853 against Radau, rtol 1e-12")
        claims.bound(f"c12_tele_{t_}", B[f"c12_tele_{t_}"], max=1e-12, basis="identity",
                     note="telescoping sum of the conservative scheme, 800 cells")
        claims.bound(f"c12_roundoff_ratio_{t_}", B[f"c12_roundoff_ratio_{t_}"], min=1e3, basis="theory",
                     note="400-to-800 change of p_out over the telescoping gap (round-off companion)")
    claims.count("c12_gaps_met", [np.log10(1e-8 / RA[f"c12_gap_{q_}_{t_}"]) for t_ in ("T0", "LP")
                                  for q_ in ("P_out", "bedmean")], 0.0, min_margin=0.05,
                 note="Richardson gaps at most 1e-8 (log10 of bound over gap); " + CH)
    for n_ in ("c12_gapratio_min", "c12_gapratio_max"):
        claims.value(n_, B[n_], rtol=1e-3, note="ratio of Richardson gaps per doubling of n, four quantities")
    claims.bound("c12_omin_window", B["c12_omin"], min=0.95, basis="theory", note="first-order upwind; " + CH)
    claims.bound("c12_omax_window", B["c12_omax"], max=1.05, basis="theory", note="first-order upwind; " + CH)
    for k_, (x_, t_, s_) in TH.items():
        claims.bound(k_, B[k_], min=0.0, basis="chosen", note=f"{x_} {'at most' if s_ == 'le' else 'at least'} {t_}; {CH}")
    claims.bound("c4_margin", B["c4_margin"], min=0.0, basis="chosen",
                 note="0.06/eps - 0.03 minus the pooled beta_stat; " + CH)
    claims.bound("c7_margin", B["c7_margin"], min=0.0, basis="chosen",
                 note="end of the 6 MPa curve minus 3, minus the fold of reading d; " + CH)
    claims.count("c14_count", 0.40 - np.abs(R4["_c14_rel"]), 0.0, min_margin=0.05,
                 note="Fig. 4 markers (DIGITISED) within 40 % of the model")
    claims.exact("c5_nosol_d_6", B["c5_nosol_d_6"], note="6 MPa split points without a trickle root under reading d")
    claims.exact("c5_nosol_c_03He", B["c5_nosol_c_03He"], note="0.3 MPa split points beyond the He fold, reading c")
    claims.exact("c15_roots_min", B["c15_roots_min"], note="roots of the closure at Re_L 40 and 45, water and N2 at 0.3 and 6 MPa, "
                 "j_G 1e-4 m/s: three, so the fold does not vanish with a small gas flow")
    claims.bound("c15_flood_min", B["c15_flood_min"], min=0.95, basis="chosen",
                 note="1 - alpha that solve_sweep returns at Re_L 55 past the fold, j_G 1e-4 m/s: the nearly flooded root; " + CH)
    claims.exact("c5_nosol_c_6He", B["c5_nosol_c_6He"], note="6 MPa split points beyond the He fold, reading c")
    for n_, mx_, b_, note_ in (("fig4_sweep_gap", 1e-10, "tolerance", "newton against brentq, Fig. 4 sweep"),
                               ("fig5_sweep_gap", 1e-10, "tolerance", "newton against brentq, Fig. 5 sweep"),
                               ("fig9_sweep_gap", 1e-10, "tolerance", "newton against brentq, Fig. 9 sweep"),
                               ("mixture_identity", 1e-12, "identity", "f_GL cancels from the summed balances")):
        claims.bound(n_, B[n_], max=mx_, basis=b_, note=note_)
    claims.bound("id_reading_a_closed_form", B["id_reading_a_closed_form"], max=1e-12, basis="identity",
                 note="general residual with rho_G = 0, f_GL off against the closed form")
    claims.bound("id_eq10_limit_rate", B["id_eq10_limit_rate"], max=10.0, basis="theory",
                 note="Eq. 12c at alpha = 1 - delta against Eq. 10, gap / delta")
    for n_ in ("c9_low21_ymin", "c9_low21_ymax"):
        claims.exact(n_, B[n_], structural=True, note="digitised A99 2.1 MPa curve below the window; no model")
    for n_, x_ in (("c1_readerr_min", _e4.min()), ("c1_readerr_max", _e4.max())):
        claims.bound(n_, float(x_), min=0.0, basis="chosen", structural=True,
                     note="+-2 px reading error of the DIGITISED Fig. 4 curves over the curve value; data only")
    for n_, x_ in (("c3_stop_eg", FIG3_STOP["eg"]), ("c3_stop_ethanol", FIG3_STOP["ethanol"]),
                   ("c3_drawn_end_eg", FIG3_DRAWN["eg"]), ("c3_drawn_end_ethanol", FIG3_DRAWN["ethanol"])):
        claims.exact(n_, x_, structural=True, note="Re_L where a Fig. 3 curve ends: digitised (data) or read by hand at 300 ppi")
    for n_ in ("fig4_n", "fig5_n", "c5_n_6", "c5_n_03", "c9_low21_n", "c14_n", "rd_inlet_n"):
        claims.exact(n_, B[n_], structural=True, note="number of digitised points used")


register(BASE)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# The first row reruns the clean configuration. Each other row applies one defect and reruns the
# studies that read its changed configuration fields (Fig. 3 also reruns when Fig. 5 does, since it takes Fig. 5's $\beta_{stat}$). A row that
# applies a defect to one route only says so in its label.

# %%
ALL = {"fgl", "eps_wammes", "mug_liquid", "T", "rho_fgl_1bar"}
READS = {"fig4": ALL | {"fric_hydro_drop", "brentq_shift"}, "fig5": ALL | {"brentq_shift"},
         "fig9": {"fgl", "mug_liquid", "T", "rho_fgl_1bar", "brentq_shift", "eps_fig9"},
         "fig3": ALL | {"reading_a_fgl", "eg_mu_water", "d_square", "mu_probe"}, "fgl": ALL, "inertia": ALL | {"gamma_L", "gamma_G"},
         "axial": ALL | {"fv_frozen", "fv_src_c", "fv_src_pow", "frozen_rho", "tele_offset", "radau_H"}, "inlet": ALL,
         "ident": {"id_ergun_scale"}, "smallgas": ALL | {"probe_jG"}}
ROWS = [  # (label, configuration)
    ("control: clean rerun", C0),
    ("f_GL removed everywhere (the same closure without gas-liquid drag)", replace(C0, fgl=False)),
    ("Wammes bed porosity 0.40 for the printed 0.39", replace(C0, eps_wammes=0.40)),
    ("gas viscosity set to the liquid viscosity everywhere", replace(C0, mug_liquid=True)),
    ("frictional reading computed without its hydrostatic term", replace(C0, fric_hydro_drop=True)),
    ("f_GL switched on inside reading a", replace(C0, reading_a_fgl=True)),
    ("40 % ethylene glycol given the water viscosity", replace(C0, eg_mu_water=True)),
    ("reading d computed with j_r squared", replace(C0, d_square=True)),
    ("gas density at 1 bar inside f_GL", replace(C0, rho_fgl_1bar=True)),
    ("inertia shape factors Gamma = 1e4", replace(C0, gamma_L=1e4, gamma_G=1e4)),
    ("water viscosity of the Fig. 3 probe 1.02 mPa s for 1.01", replace(C0, mu_probe=1.02e-3)),
    ("gas flux 1e-3 m/s for 1e-4 in the small-gas-flow probe of the fold", replace(C0, probe_jG=1e-3)),
    ("pymrm axial route only: gas density frozen at the inlet", replace(C0, fv_frozen=True)),
    ("pymrm axial route only: source x (1 + 1/sqrt(n))", replace(C0, fv_src_c=1.0)),
    ("pymrm axial route only: source x (1 + 10/n^2)", replace(C0, fv_src_c=10.0, fv_src_pow=2.0)),
    ("Larachi bed porosity 0.39 for the printed 0.38 (Fig. 9)", replace(C0, eps_fig9=0.39)),
    ("temperature 20 K (degC read as K) everywhere", replace(C0, T=20.0)),
    ("gas density frozen at the inlet in both axial routes", replace(C0, frozen_rho=True)),
    ("telescoping sum only: inlet value 1 + 1e-7", replace(C0, tele_offset=1e-7)),
    ("brentq route only: j_L 1 % high", replace(C0, brentq_shift=0.01)),
    ("Radau reference only: bed 1e-6 longer", replace(C0, radau_H=1.0 + 1e-6)),
    ("identity routes only: Eq. 10's A and B x (1 + 1e-6)", replace(C0, id_ergun_scale=1e-6)),
]
_t = time.time()
claims.define_rows([r_ for r_, _ in ROWS])
BREAK, CRASH, T_ROW, ROWVAL = [], set(), {}, {}
for row, cfg in ROWS:
    _tr = time.time()
    ctl = row.startswith("control")
    changed = {f for f in cfg.__dataclass_fields__ if getattr(cfg, f) != getattr(C0, f)}
    res = {}
    for sn in ORDER:
        rerun = ctl or bool(changed & READS[sn]) or (sn == "fig3" and res.get("fig5") is not RES["fig5"])
        if not rerun:
            res[sn] = RES[sn]
            continue
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):   # a defect row may leave the valid range
                warnings.simplefilter("ignore")
                res[sn] = run(sn, cfg, res)
        except (ValueError, RuntimeError, ZeroDivisionError, FloatingPointError) as e:
            print(f"{row} [{sn}]: {type(e).__name__}: {str(e)[:90]}")
            CRASH.add(row)
            res[sn] = {k_: np.nan for k_ in RES[sn] if not k_.startswith("_")}   # recorded as nan, rule 11
            if sn == "fig4":
                res[sn]["_c14_rel"] = np.full(R4["c14_n"], np.nan)
    Mb = metrics(res)
    for name in claims.metrics:
        x_ = Mb.get(name, None)
        if x_ is None:
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    ROWVAL[row] = Mb
    T_ROW[row] = time.time() - _tr
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<70} {'claims failed':>13}")
for r_, _ in ROWS:
    print(f"{r_[:70]:<70} {sum(by_row.get(r_, [])):13d}   (here {T_ROW[r_]:.1f} s)")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_finite = {m_ for r_, m_, c_ in BREAK if c_ and np.all(np.isfinite(ROWVAL[r_].get(m_, np.nan)))}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; rows with a study that raised: {', '.join(sorted(CRASH)) or 'none'}")
print(f"claims failed only through nan: {len(_caught - _finite)} of {len(claims.metrics)}")
_verdicts = {"C1 (f_GL removed)": ("f_GL removed everywhere (the same closure without gas-liquid drag)", "c1_rms_margin"),
             "C1 (porosity 0.40)": ("Wammes bed porosity 0.40 for the printed 0.39", "c1_rms_margin"),
             "C2": ("frictional reading computed without its hydrostatic term", "c2_margin"),
             "C3": ("f_GL removed everywhere (the same closure without gas-liquid drag)", "c3_spread_margin"),
             "C4": ("f_GL removed everywhere (the same closure without gas-liquid drag)", "c4_margin"),
             "C5 c": ("f_GL removed everywhere (the same closure without gas-liquid drag)", "c5c_margin"),
             "C5 a": ("f_GL switched on inside reading a", "c5a_margin"),
             "C6": ("40 % ethylene glycol given the water viscosity", "c6_margin"),
             "C7": ("reading d computed with j_r squared", "c7_margin"),
             "C8": ("Wammes bed porosity 0.40 for the printed 0.39", "c8_Re_water_6"),
             "C9": ("f_GL removed everywhere (the same closure without gas-liquid drag)", "c9_margin"),
             "C10": ("gas density at 1 bar inside f_GL", "c10_margin"),
             "C11": ("inertia shape factors Gamma = 1e4", "c11_margin"),
             "C12 gaps": ("pymrm axial route only: gas density frozen at the inlet", "c12_gaps_met"),
             "C12 orders low": ("pymrm axial route only: source x (1 + 1/sqrt(n))", "c12_omin_window"),
             "C12 orders high": ("pymrm axial route only: source x (1 + 10/n^2)", "c12_omax_window"),
             "C13 6 MPa": ("temperature 20 K (degC read as K) everywhere", "c13_T0_margin"),
             "C13 0.3 MPa": ("gas density frozen at the inlet in both axial routes", "c13_LP_margin"),
             "C14": ("gas viscosity set to the liquid viscosity everywhere", "c14_count")}
_inp = {k_: x_ for k_, (x_, t_, s_) in TH.items()} | {"c4_margin": "beta_stat", "c7_margin": "c8_Re_d_water_6",
                                                      "c12_omin_window": "c12_omin", "c12_omax_window": "c12_omax"}
print("verdict rows (claim input under the row, baseline in brackets):")
for k, (r_, m_) in _verdicts.items():
    ok_ = any(a_ == r_ and b_ == m_ and c_ for a_, b_, c_ in BREAK)
    i_ = _inp.get(m_, m_)
    print(f"  {k:<16} {'caught' if ok_ else 'NOT caught':<10} {i_} = {ROWVAL[r_].get(i_, np.nan):.6g} ({BASE[i_]:.6g})")
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That it reproduces the data sets of Wammes et al., Larachi et al. or Al-Dahhan
# and Dudukovic, or A99's Tables 3-6: it tests A99's model curves with borrowed, CHOSEN properties. That the
# $\beta_{stat}$ it infers is the one A99 used. Which gas A99 used for Fig. 3. That A99's text or Eq. 12a is a
# misprint, or why the text and the curves differ: the page reports what each reading scores. That the same closure
# with $f_{GL}$ removed is Holub's model. Why A99's 2.1 MPa line of Fig. 9 is flat at low $G_G$. Any temperature of
# the sources. Anything at the conditions of Figs 6-8 or 10-17.

# %% [markdown]
# ## What pymrm adds
#
# At a cross-section the closure is one algebraic equation in $\alpha$. The second route here is `brentq` in the
# trickle-root bracket. pymrm adds three things on this page: `newton` with `NumJac` solves each figure's
# sweep as one vectorised system; the axial profile with gas expansion, which A99 integrated by RK4 and never show (no figure of A99 is an axial profile), is
# one monolithic $(n, 2)$ Newton system with a constant upwind operator (`construct_convflux_upwind`,
# `construct_div`, assembled once per grid), the inlet value through the operator's boundary, algebraic $\alpha$ rows
# and the outlet read on the face (`compute_boundary_values`), checked by `checks.observed_orders` and against
# solve_ivp; and `checks.find_roots` locates the folds of the stagnant-gas branch as roots, not as Newton failures.
# The rest (the readings, the inferred static saturation, the split) is the printed model evaluated at stated inputs.

# %% [markdown]
# ## Reuse
#
# - Another trickle bed: `model.Cond.make` takes the velocities, pressure, gas, liquid and bed; `model.solve_sweep`
#   solves the bracketed sweep points together. The model gives the total saturation; a static saturation is needed only to
#   compare with a dynamic one. The agreement on this page is with A99's curves, not with measurements: A99 report mean relative errors of
#   27.5 % (pressure gradient) and 12.1 % (liquid saturation) over all their data (Table 6, p. 799), an underestimated
#   pressure gradient at high pressure and gas velocity, and wall effects for $D/d_p$ below about 12 to 14 (p. 800). Their
#   data cover particles of 1.14 to 3.2 mm (Table 2). The model assumes trickle flow over wetted particles and does not
#   signal when a bed leaves it.
# - The stagnant-gas case: decide the reading of Eq. 12a first (`model.READINGS`); under the printed $j_r^2$ the
#   trickle branch ends at a fold (`model.fold`), so a sweep in $Re_L$ must stop below it.
#   `fold` works at $j_G$ = 0 only. A very small gas flow does not remove the fold: at $j_G$ = 1e-4 m/s (water and nitrogen,
#   0.3 and 6 MPa, this page's bed) the trickle branch still ends, and beyond its end `solve_sweep` returns a nearly flooded
#   root without a warning (the cell below prints it), so look for a jump of `alpha` along the sweep. At 0.001 and 0.01 m/s
#   there is one root at every $Re_L$ tried from 5 to 70. `fold` scans $Re_L$ from 1 to 300 by default: pass `Re_lo` and
#   `Re_hi` for a fold outside that range.
# - A DAE with algebraic closure rows along a bed: `model.AxialBed.fv_solve` is the pattern (layout $(n, 2)$,
#   constant operator assembled once, `NumJac` on the pointwise part, unknowns scaled to order one).
# - Related pages: G1.3 (Sáez and Carbonell, relative permeabilities, no interfacial drag), G1.7 (Wammes and
#   Westerterp, the same fluid systems, correlations), G1.1, G1.5, G1.8.

# %%
_d = RES["smallgas"]["_detail"]
print(f"j_G = {S.C0.probe_jG:g} m/s, water and N2, this page's bed, Re_L 40 and 45 (below the fold of j_G = 0):")
for _p, _t in (("6", "6 MPa"), ("03", "0.3 MPa")):
    print(f"  {_t:>8}: roots {_d['sg_roots_' + _p].tolist()}; Re_L 55, past the fold: 1 - alpha = {_d['sg_flood_' + _p]:.3f}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

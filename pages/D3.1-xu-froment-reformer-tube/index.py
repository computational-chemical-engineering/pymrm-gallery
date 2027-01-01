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
# title: "Steam methane reformer tube (Xu and Froment, 1989)"
# description: "In a rebuild of Xu and Froment's reformer tube the exit conversion responds far more to heat than to catalyst activity, under an imposed wall flux and under an imposed wall temperature."
# categories: [sec:D, struct:S2, struct:S3, struct:S8, tier:T1, data:tier4]
# date: 2026-11-28
# ---
#
# # Steam methane reformer tube: is it limited by the heat flux?
#
# **Catalog ID:** `D3.1` · **Structures:** `S2`, `S3`, `S8` · **Tier:** T1
#
# Xu and Froment (1989) simulated the tube of an industrial steam reformer, in which methane
# and steam react over catalyst rings heated through the wall, and concluded that the heat flux
# is the main limit on the conversion. **In this page's rebuild of their model the exit
# conversion does follow the heat: at the 232 kW per tube that the page reads from their
# profiles, one percent more heat raises the conversion at the end of the heated length about
# 122 times as much as one percent more catalyst activity when the wall flux is imposed, and
# about 42 times as much when the outer wall temperature is imposed and the extra heat comes
# from a hotter wall.** The ratio stays above ten for catalyst activities from 0.5 to
# 2.246 times the reference value of the kinetics and in every other sweep of the page; for a
# catalyst a hundred times less active it does not. The paper does not print the activity, the
# equilibrium constants or the furnace model, so these are choices of this page; a more active
# catalyst makes the ratio larger. Every comparison is with the authors' own simulation, not with plant data.
#
# **The paper.** Part II (the second of two papers) puts the Part I kinetics into a slab model
# of the catalyst ring and the slab into a one-dimensional heterogeneous model of the tube, and
# states (p. 101) that the conversion "is limited mainly by the heat flux supplied per unit
# weight of catalyst". The page changes the heat and the activity inside a rebuild of the
# model and compares the responses (R4); a sweep also changes the catalyst mass at the same heat. It
# also audits the printed inputs and compares the pellet and the tube with the paper's figures.
#
# **What the comparison is.** Part II prints no plant measurement. Every comparison on
# this page is with the authors' own simulation (Figs. 3, 5, 6 and 7, digitised, and the
# zero of a rate and four values of r_CH4 read on Fig. 4): a
# reproduction test of a model, not a validation against data.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D3.1-xu-froment-reformer-tube"  # equals the page directory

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
import importlib.util
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import HTML, Markdown, display
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from pymrm.checks import find_roots, observed_orders

from gallery_utils import Claims, assert_check_values, load_data, load_meta
import model as M

claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def page_module(page):
    """Import another page's model.py: from the checkout, else from GitHub at GALLERY_REF."""
    src = next((p / "pages" / page / "model.py" for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "pages" / page / "model.py").is_file()), None)
    if src is None:
        src = _shared / f"{page}-model.py"
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/computational-chemical-engineering/"
            f"pymrm-gallery/{GALLERY_REF}/pages/{page}/model.py", src)
    name = page.split("-")[0].replace(".", "_") + "_model"
    spec = importlib.util.spec_from_file_location(name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses look their module up while defining
    spec.loader.exec_module(mod)
    return mod


def say(text):
    display(Markdown(text))


def show(frame, uuid, digits=None):
    """Display a table with a pinned id, so two runs print the same HTML."""
    sty = frame.style.hide(axis="index")
    if digits:
        num = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
        sty = sty.format({c: "{:." + digits + "}" for c in num})
    display(HTML(sty.set_uuid(uuid).to_html()))


# %% [markdown]
# ## Background
#
# A steam reformer tube is a long, narrow packed bed (here 10.16 cm inside, 12 m long)
# hung in a furnace. The catalyst converts CH4 + H2O ⇌ CO + 3 H2 (I, strongly
# endothermic), CO + H2O ⇌ CO2 + H2 (II) and CH4 + 2 H2O ⇌ CO2 + 4 H2 (III), and the
# heat for I and III comes through the tube wall. At a given feed and pressure, two things
# can limit the exit conversion: the catalyst (activity and pore diffusion) or the heat that
# reaches the gas. Part II's industrial simulation found effectiveness factors near 0.02 for
# reactions I and III. It also found
# reactions I and III above 70 % of equilibrium in the second half of the tube, rising only
# slowly to 80 % because the rising temperature shifts the equilibrium, and from that
# concluded that the heat flux is the main limit. A
# statement of that kind is a statement about a sensitivity, so this page measures the
# two sensitivities in a rebuild of the authors' model.
#
# Not repeated: the model ladder (page `D1.1`) and the Thiele closed forms (page `B1.1`).

# %%
ST_ = load_data("xu-froment-1989-ii-statements.csv", page=PAGE, dtype=str)
say("\n".join(f"- **{r.id}** (p. {r.journal_page}): \"{r.quote}\"" for r in ST_.itertuples())
    + "\n\nS6 goes on: \"despite the decrease of the rate of reaction III\"."
    "\n\nThe page tests S1 (R4), S5 and S11 (R3) and S8 to S10 (R1, R2). The others are quoted for context.")

# %% [markdown]
# ## The published model
#
# Species CH4, H2O, H2, CO, CO2, N2; x is the total CH4 conversion and y the
# conversion into CO2, so every composition is the feed plus a stoichiometric change
# and C, H and O balance exactly.
#
# **Pellet (eqs. 13, 6e-g, 7, 9).** One active layer of half width l = 2 mm is treated
# as a slab, x = 0 at the surface, no flux at x = l. With effective diffusivities
# D_e,i, constant across the pellet,
#
# $$ D_{e,CH_4}\,\frac{d^2 p_{CH_4}}{dx^2} = R T \rho_s\, r_{CH_4}(p), \qquad
#    D_{e,CO_2}\,\frac{d^2 p_{CO_2}}{dx^2} = -R T \rho_s\, r_{CO_2}(p), $$
#
# with r_CH4 = r1 + r3 and r_CO2 = r2 + r3 (Part I's eq. 3 rates), p = p_bulk at
# x = 0. The other three partial pressures follow from the element balances (eqs. 6e-g).
# The observed rate is the layer average, r_obs = (1/l) ∫ r dx; the paper divides the
# slab value by 1.071 for the ring (p. 100), and eta_j = r_j,obs / r_j(bulk). Eq. 13b is printed
# with the sign of 13a (p. 100); r_CO2 is a formation rate, so the sign is corrected here.
#
# **Tube (eqs. 10a-c).** Plug flow with
#
# $$ \frac{dx}{dz} = \frac{\Omega \rho_B\, r_{CH_4,obs}}{F_{CH_4}^0}, \quad
#    \frac{dy}{dz} = \frac{\Omega \rho_B\, r_{CO_2,obs}}{F_{CH_4}^0}, \quad
#    \frac{d}{dz}\sum_i F_i h_i(T) = \pi d_{ti}\, q(z), $$
#
# Ω = π d_ti²/4, ρ_B = ρ_s (1 - ε_B). The energy balance is written for the
# enthalpy flow, which is equivalent to eq. 10c and makes the energy budget exact for
# the discrete march. The heat input q is either an imposed flux q(z) or
# q = U (T_w(z) - T) (the eq. 10c form with T_r = T_w). Part II computes T_w from a
# furnace model it does not print.
#
# **Effective diffusivity (eqs. 1-5).** For each pore class i,
# 1/D_A(r_i) = 1/D_mA + 1/D_KA(r_i), averaged with the pore-volume fractions of Table 1,
# times ε_s/τ with τ = 3.54 (fitted in Part II) and D_K = (d_i/3) (8RT/(πM))^(1/2), the usual kinetic-theory form, which Part II does not print. For D_mA
# this page uses Wilke's mixture rule over Fuller binaries at the bulk state (choice A9).
# Part II (p. 99) instead takes the binaries from "the Wilke-Chang equation (1955)" and the
# mixture value from eq. 3.2.c-7 of Froment and Bischoff (1979), a book not read for this page.

# %% [markdown]
# ## Parameters and assumptions
#
# Kinetics: Part I's Table 6 through page `C2.1` (its parameter CSV and its
# `XuFroment` class, at Part I's reference activity a = 1, with C2.1's equilibrium
# correlation; neither the activity of the Part II simulation nor its equilibrium
# constants are printed). Enthalpies: NIST Shomate rows of page `C2.5` for H2O, H2, CO,
# CO2, N2 and a NIST CH4 row (this page's data). Fuller diffusion volumes and atomic
# weights: page `A4.5`. Table 2 (feed, tube, ring) and Table 1 (pores): this page's data.
#
# Page choices, each named as a choice and swept where it matters:
#
# | id | choice | alternative swept |
# |---|---|---|
# | A1 | activity a = 1 (Part I's steam-reforming level) | 0.5, 1.225 (Part I's level for the reverse shift runs, p. 89), 2, 2.246 (fresh catalyst, Part I p. 94) |
# | A2 | C2.1's K1, K2 | the factors Figs. 5 and 7 imply, and those Figs. 3 and 5 imply (R1) |
# | A3 | ε_s = V_g ρ_s (ρ_s as pellet density) | ρ_s as skeletal density (in the tube it lowers the catalyst mass) |
# | A4 | Knudsen class diameters at bin midpoints (first bin 30 Å) | geometric means |
# | A5 | ε_B = 0.50 (not printed) | 0.40, 0.60 |
# | A6 | rate active over the whole 2 mm layer | zero beyond 0.08 mm (the paper's inner spline) |
# | A7 | heat: flux of Fig. 3's wall-difference shape, duty from Fig. 3's exit state | constant flux; duty with the axis read as x/(1 + ζ); imposed T_w with calibrated U |
# | A8 | p_t(z) from Fig. 3 (linear interpolation, 29 bar at the inlet) | none in the message; test case B uses 29 - 0.27 z bar |
# | A9 | D_mA: Wilke's rule over Fuller binaries (Part II: Wilke-Chang binaries, eq. 3.2.c-7 of Froment and Bischoff, 1979) | none |
# | A10 | no film resistance, pellet at the gas temperature (as the paper) | none |
# | A11 | ρ_B counts the whole ring as active, although its core is "completely inert" (p. 98) | inside the ε_B sweep |
# | A12 | Fig. 3's conversion axis is (x + ζ)/(1 + ζ), feed CO2 counted as converted (R1) | x/(1 + ζ), as labelled |

# %%
C21 = "C2.1-xu-froment-smr"
C25 = "C2.5-vandenbussche-froment-methanol-co2-route"
A45 = "A4.5-fuller-schettler-giddings"
c21 = page_module(C21)
a45 = page_module(A45)
PAR21 = load_data("xu-froment-1989-parameters.csv", page=C21)
KIN = c21.XuFroment.from_table(PAR21)
SH = load_data("nist-webbook-thermo.csv", page=C25)
SH = SH[~((SH.species == "N2") & (SH.T_min_K < 400))].set_index("species")   # N2: 500-2000 K row
CH4ROW = load_data("nist-webbook-ch4-shomate.csv", page=PAGE).set_index("species")
SHOM = np.array([CH4ROW.loc["CH4", list("ABCDEF")].to_numpy(float)]
                + [SH.loc[s, list("ABCDEF")].to_numpy(float) for s in ("H2O", "H2", "CO", "CO2", "N2")])
FV = load_data("fuller-1966-table1-diffusion-volumes.csv", page=A45).set_index("entry").diffusion_volume
VOL = np.array([FV["C"] + 4 * FV["H"], FV["H2O"], FV["H2"], FV["CO"], FV["CO2"], FV["N2"]])
AW = a45.AW
MW = np.array([AW["C"] + 4 * AW["H"], 2 * AW["H"] + AW["O"], 2 * AW["H"], AW["C"] + AW["O"],
               AW["C"] + 2 * AW["O"], 2 * AW["N"]])
PN = load_data("xu-froment-1989-ii-printed-numbers.csv", page=PAGE, dtype=str).set_index("quantity")
P = lambda k: float(PN.loc[k, "value"])
PORE_DV = tuple(P(k) for k in PN.index if k.startswith("pore_d_"))
PORE_D = (30.0, 40.0, 65.0, 100.0, 160.0, 350.0, 750.0, 5500.0, 55000.0)        # A4, Angstrom
PORE_D_GEO = (30.0, math.sqrt(30 * 50), math.sqrt(50 * 80), math.sqrt(80 * 120),
              math.sqrt(120 * 200), math.sqrt(200 * 500), math.sqrt(500 * 1000),
              math.sqrt(1000 * 10000), math.sqrt(10000 * 100000))
N0 = np.array([1.0, P("ratio_H2O_CH4"), P("ratio_H2_CH4"), 0.0, P("ratio_CO2_CH4"), P("ratio_N2_CH4")])
CASE = M.Case(kin=KIN, shomate=SHOM, mw=MW, vol=VOL, pore_d=PORE_D, pore_dv=PORE_DV, n0=N0,
              F0=P("equiv_CH4_feed") * M.KMOLH, T0=P("T0"), d_ti=P("d_ti"), d_te=P("d_te"),
              L_heat=P("L_heated"), L_tot=P("L_total"), rho_s=P("rho_s"), tau=P("tau"),
              l_act=P("active_layer"), ring_factor=P("slab_to_ring_av_factor"))
print(f"eps_s = {CASE.eps_s:.6f}, rho_B = {CASE.rho_B:.1f} kg/m3, F0 = {CASE.F0:.6f} mol/s")

# %% [markdown]
# ## The data
#
# - `xu-froment-1989-ii-printed-numbers.csv`: Tables 1 and 2 and numbers of the text,
#   read from the page images (journal page = PDF page + 96).
# - `xu-froment-1989-ii-fig3.csv`, `-fig4` (four values of r_CH4), `-fig5`, `-fig6`, `-fig7`: the authors' simulated
#   profiles, digitised (reading errors in each sidecar: T ±1.5 K, conversion ±0.003,
#   V ±0.005, eta ±0.0007, r_CH4 ±0.05 kmol/(kg cat h), partial pressures 0.0002 to 0.001 bar). They are model
#   output, not measurements (data tier 4 by provenance).
# - `xu-froment-1989-ii-fig3-inlet.csv`: where the gas temperature and the two conversion
#   curves of Fig. 3 meet the axis at z = 0.
# - Froment, De Wilde and Bischoff (2011, Example 11.9.1.A, pp. 604 to 613) reprint the case.
#   Their input table gives 81.4 vol. % CH4 where Part II prints 81.5; R1 uses it.
# - Loaded from other pages: C2.1's Part I parameter table (C2.1 finds that the paper does
#   not tabulate the equilibrium constants, and that Table 6 holds for a partly deactivated
#   catalyst, with the factors 1.225 and 2.246 for two other activity levels. Part II does not
#   name the level it uses. Both enter here as choices A1, A2); C2.5's NIST
#   Shomate rows (the H2 row is valid to 1000 K and is applied above it in the hot tubes, up to the temperature stated in the finding; flagged);
#   A4.5's Table I diffusion volumes and atomic weights.
# - `check_values.csv`: independent values from a second route (scipy Radau and a
#   finite-difference slab), asserted below before any result.

# %%
F3 = load_data("xu-froment-1989-ii-fig3.csv", page=PAGE)
F30 = load_data("xu-froment-1989-ii-fig3-inlet.csv", page=PAGE).iloc[0]            # the z = 0 end of Fig. 3
F5 = load_data("xu-froment-1989-ii-fig5.csv", page=PAGE)
F6 = load_data("xu-froment-1989-ii-fig6.csv", page=PAGE)
F4 = load_data("xu-froment-1989-ii-fig4.csv", page=PAGE)
F7 = load_data("xu-froment-1989-ii-fig7.csv", page=PAGE).set_index("species")
CV_TABLE = load_data("check_values.csv", page=PAGE)
print(f"Fig. 3: {len(F3)} rows, Fig. 5: {len(F5)}, Fig. 6: {len(F6)}, Fig. 7: {len(F7)} species")

# %% [markdown]
# ## PyMRM implementation
#
# `model.py` holds the model. `Case` evaluates the rates in partial-pressure form
# through C2.1's constants, the Shomate enthalpies and the effective diffusivities.
# `Pellet` solves eqs. 13 on a grid graded to the surface (depth = l expm1(6 s)/expm1(6),
# s uniform: first cell 0.4 µm at 80 cells, and doubling the cells nests the grids) with
# `construct_grad`/`construct_div` (Dirichlet surface, no-flux inner face), `NumJac`
# for the pointwise source and pymrm's `newton`; rates are Richardson-extrapolated from
# n and 2n cells. `Tube` marches z by implicit Euler: each step is an outer `newton` on
# (x, y, T) with the energy residual in enthalpy-flow form, whose residual calls the
# pellet solve warm-started from the last converged step. Tube values quoted below are
# Richardson-extrapolated over nested axial grids.

# %%
POOL = ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1),
                           mp_context=mp.get_context("fork"))
L_PT = (np.array([0.0, 12.0]), np.array([29.0, 29.0 - 0.27 * 12.0]))   # test case B
f3p = F3.dropna(subset=["p_t_bar"])
FIG3_PT = (np.r_[0.0, f3p.z_m], np.r_[P("p_t0"), f3p.p_t_bar])          # A8
f3w = F3.dropna(subset=["T_w_K", "T_i_K"])
S_COEF = np.polyfit(f3w.z_m, f3w.T_w_K - f3w.T_i_K, 2)                   # wall-difference shape
S_INT = np.polyval(np.polyint(S_COEF), CASE.L_heat)
f3tw = F3.dropna(subset=["T_w_K"])
TW_COEF = np.polyfit(f3tw.z_m, f3tw.T_w_K, 1)                            # T_w line (imposed-T_w form)


def flux_coef(Q, shape="fig3"):
    """Polynomial coefficients of q(z) (W/m2) delivering duty Q (W) over the heated length."""
    if shape == "const":
        return np.array([Q / (math.pi * CASE.d_ti * CASE.L_heat)])
    return Q * S_COEF / (math.pi * CASE.d_ti * S_INT)


_TUBES = {}


def tubes(jobs):
    """Run tube jobs ``{key: (case, heat, pt, n_z, cut, intrinsic)}`` in the pool (cached);
    returns ``{key: (z, Y, Qs)}``."""
    keys = {k: repr(v) for k, v in jobs.items()}
    futs = {k: POOL.submit(M.run_tube, c, h, pt[0], pt[1], n, 80, cut, intr)
            for k, (c, h, pt, n, cut, intr) in jobs.items() if keys[k] not in _TUBES}
    for k, f in futs.items():
        _TUBES[keys[k]] = f.result()
    return {k: _TUBES[keys[k]] for k in jobs}


def extrap(res, key, ns, z_at):
    """Richardson value of (x, y, T) at the nodes z_at from the ladder ns (2 or 3 levels)."""
    vals = []
    for n in ns:
        z, Y, _ = res[(key, n)]
        idx = [int(np.argmin(abs(z - zz))) for zz in z_at]
        assert np.allclose(z[idx], z_at, atol=1e-12)
        vals.append(Y[idx])
    if len(vals) == 2:
        return 2 * vals[1] - vals[0]
    return (8 * vals[2] - 6 * vals[1] + vals[0]) / 3.0     # first- and second-order terms


# %% [markdown]
# ### Check values
#
# Every row of `check_values.csv` is reproduced by this page's functions before any
# result is shown. The studies are functions of the defect a break row injects.

# %%
Y_CH4_2011 = 81.4      # vol. %, the CH4 entry of the same table in Froment, De Wilde and Bischoff (2011, p. 604)


def table2_study(molar_volume=22.414, rho_skeletal=False, l_act=None, eps_B=0.50, drop_first_pore=False,
                 y_ch4_pct=None):
    """R1: the printed feed, pores and ring, recomputed."""
    ng = P("natural_gas_feed") / molar_volume
    y = {k: P(f"y_{k}_natural_gas") / 100 for k in ("CH4", "N2", "C2H6", "CO2", "C3H8", "C4H10", "C5H12")}
    if y_ch4_pct is not None:
        y["CH4"] = y_ch4_pct / 100
    comp_sum = 100 * sum(y.values())
    F0 = P("equiv_CH4_feed")
    st = P("steam_feed") / molar_volume

    def preconverted(y_ch4):
        """Feed ratios after the higher hydrocarbons have become CH4, CO2 and H2 with steam: C, O and H
        balances with F0 of CH4 left."""
        f = {**y, "CH4": y_ch4}
        carbon = ng * (f["CH4"] + 2 * f["C2H6"] + 3 * f["C3H8"] + 4 * f["C4H10"] + 5 * f["C5H12"])
        hydrogen = ng * (4 * f["CH4"] + 6 * f["C2H6"] + 8 * f["C3H8"] + 10 * f["C4H10"] + 12 * f["C5H12"])
        co2 = carbon - F0                                  # mol CO2 made; each takes 2 H2O
        return ((ng * f["CO2"] + co2) / F0, (st - 2 * co2) / F0, ((hydrogen - 4 * F0) / 2 + 2 * co2) / F0)
    closed, closed_ii = preconverted(Y_CH4_2011 / 100), preconverted(y["CH4"])
    vg = sum(PORE_DV[1:] if drop_first_pore else PORE_DV) * 1e-3
    rho = P("rho_s")
    eps_p, eps_k = vg * rho, vg / (1 / rho + vg)
    eps = eps_k if rho_skeletal else eps_p
    l = P("active_layer") if l_act is None else l_act
    dpe, dpi, H = P("d_pe"), P("d_pi"), P("H_ring")
    lat = math.pi * H * (dpe + dpi)
    ends = 2 * math.pi / 4 * (dpe ** 2 - dpi ** 2)
    v_ring = math.pi / 4 * (dpe ** 2 - dpi ** 2) * H
    core = math.pi / 4 * ((dpe - 2 * l) ** 2 - (dpi + 2 * l) ** 2)
    va1, va2 = v_ring - core * H, v_ring - core * (H - 2 * l)
    return dict(
        ng_feed_kmol_h_at_22414=ng,
        ng_hydrocarbon_carbon_kmol_h=ng * (y["CH4"] + 2 * y["C2H6"] + 3 * y["C3H8"]
                                           + 4 * y["C4H10"] + 5 * y["C5H12"]),
        steam_kmol_h_at_22414=st, steam_ratio_from_Nm3=st / F0,
        n2_ratio_from_Nm3=y["N2"] * ng / F0, co2_ratio_from_Nm3=y["CO2"] * ng / F0,
        T2_closed_CO2_CH4=closed[0], T2_closed_H2O_CH4=closed[1], T2_closed_H2_CH4=closed[2],
        T2_closed_CO2_CH4_815=closed_ii[0], T2_closed_H2O_CH4_815=closed_ii[1], T2_closed_H2_CH4_815=closed_ii[2],
        ring_active_fraction=va1 / v_ring,
        T2_comp_sum_pct=comp_sum, eps_s_rho_pellet=eps, eps_s_rho_skeletal=eps_k, skeletal_density_if_pellet=rho / (1 - eps),
        ring_volume_m3=v_ring, ring_active_volume_lateral_m3=va1,
        ring_active_volume_with_ends_m3=va2, ring_av_ratio_lateral_only=lat * l / va1,
        ring_av_ratio_lateral_ends=(lat + ends) * l / va2,
        rho_B_page=rho * (1 - eps_B), catalyst_heated_kg=rho * (1 - eps_B) * CASE.omega * CASE.L_heat)


def f3_xy(q, reading="carbon"):
    """(x, y) from values q on Fig. 3's conversion axis. ``carbon``: the axis is (x + zeta)/(1 + zeta), feed CO2
    counted as converted (A12); ``label``: it is x/(1 + zeta), as labelled; ``x``: it is x itself."""
    q = np.asarray(q, dtype=float)
    return {"carbon": q * (1 + N0[4]) - N0[4], "label": q * (1 + N0[4]), "x": q}[reading]


def f3_at(col, z):
    """Fig. 3's column at z, linear between its readings."""
    f = F3.dropna(subset=[col])
    return np.interp(z, f.z_m, f[col])


def k_factors(reading="carbon", t_col="T_K", offset=None, dx=0.0, dy=0.0):
    """ln of the factors on C2.1's K1 and K2 for which Fig. 3's state has Fig. 5's V1 and V2, at the rows of
    Fig. 5 from 2 to 11.1 m. ``offset``: x = X (1 + zeta) - offset instead of a named reading."""
    out = []
    for r in F5[(F5.z_m >= 2.0) & (F5.z_m <= 11.1)].itertuples():
        q = np.array([f3_at("CH4_axis", r.z_m) + dx, f3_at("CO2_axis", r.z_m) + dy])
        x, y = f3_xy(q, reading) if offset is None else q * (1 + N0[4]) - offset
        T = f3_at(t_col, r.z_m)
        v = CASE.approach(CASE.state(x, y, float(np.interp(r.z_m, *FIG3_PT)))[0], T)
        out.append((math.log(v[0] / r.V1), math.log(v[1] / r.V2)))
    return np.array(out)


def axis_offset(**kw):
    """The offset on Fig. 3's axis for which the two factors vary least along the tube."""
    return float(minimize_scalar(lambda o: float(np.sum(k_factors(offset=o, **kw).var(axis=0))),
                                 bounds=(0.0, 0.1), method="bounded", options={"xatol": 1e-9}).x)


def axis_study(reading="carbon", t_col="T_K"):
    """The K factors of Figs. 3 and 5 in the page's reading and with the axis read as x, and the fitted offset."""
    out = {}
    for rd, tag in ((reading, ""), ("x", "_as_x")):
        lf = k_factors(rd, t_col)
        for j in (0, 1):
            out[f"F3_K{j + 1}_min{tag}"], out[f"F3_K{j + 1}_max{tag}"] = np.exp([lf[:, j].min(), lf[:, j].max()])
            out[f"F3_K{j + 1}_mean{tag}"] = math.exp(lf[:, j].mean())
    out["F3_axis_offset"] = axis_offset(t_col=t_col)
    off = [axis_offset(t_col=t_col, **kw) for kw in (dict(dx=0.003), dict(dx=-0.003), dict(dy=0.003), dict(dy=-0.003))]
    out["F3_axis_offset_lo"], out["F3_axis_offset_hi"] = min(off), max(off)
    return out


def figure_study(co2_nm3=False, t_col="T_K", sensible=False, col="x_0e-5m", f5_z=4.0, f5_end=11.1, reading="carbon"):
    """R1: algebra on the digitised Figs. 3, 5 and 7 (no model solve)."""
    ps = np.array([F7.loc[k, col] for k in ("CH4", "H2O", "H2", "CO", "CO2")])
    a_co, a_co2 = ps[3] / ps[0], ps[4] / ps[0]
    n0 = N0.copy()
    if co2_nm3:
        n0[4] = (P("y_CO2_natural_gas") / 100) * (P("natural_gas_feed") / 22.414) / P("equiv_CH4_feed")
    x = (a_co + a_co2 - n0[4]) / (1 + a_co + a_co2)
    y = x - a_co * (1 - x)
    n = n0 + M.ST @ np.array([x, y])
    out = dict(F7_x_from_surface=x, F7_y_from_surface=y,
               F7_H2O_over_CH4_predicted=n[1] / n[0], F7_H2O_over_CH4_read=ps[1] / ps[0],
               F7_H2_over_CH4_read=ps[2] / ps[0], F7_H2_over_CH4_predicted=n[2] / n[0])
    na = N0.copy()
    na[4] = (P("y_CO2_natural_gas") / 100) * (P("natural_gas_feed") / 22.414) / P("equiv_CH4_feed")
    xa = (a_co + a_co2 - na[4]) / (1 + a_co + a_co2)
    nn = na + M.ST @ np.array([xa, xa - a_co * (1 - xa)])
    out["F7_H2_over_CH4_predicted_Nm3_CO2"] = nn[2] / nn[0]
    a1, b1, a2, b2 = KIN.eq
    f5 = F5.set_index("z_m").loc[f5_z]
    Q1 = ps[3] * ps[2] ** 3 / (ps[0] * ps[1])
    Q2 = ps[4] * ps[2] / (ps[3] * ps[1])
    out["F7F5_T_from_V1_K"] = a1 / (b1 - math.log(Q1 / f5.V1))
    out["F7F5_T_from_V2_K"] = a2 / (math.log(Q2 / f5.V2) - b2)
    f3 = F3.set_index("z_m")
    T4 = f3.loc[4.0, t_col]
    K1, K2, _ = KIN.equilibrium(T4)
    out["F3_K1_factor_implied_at_4m"] = Q1 / f5.V1 / K1
    out["F3_K2_factor_implied_at_4m"] = Q2 / f5.V2 / K2
    out["F3_T4_K"] = T4
    for z3, z5, tag in ((4.0, 4.0, "4m"), (11.12, f5_end, "1112m")):    # Fig. 3's own composition
        e3 = f3.loc[z3]
        pq = CASE.state(*f3_xy([e3.CH4_axis, e3.CO2_axis], reading), float(np.interp(z3, FIG3_PT[0], FIG3_PT[1])))[0]
        v = CASE.approach(pq, e3[t_col])
        out[f"F3_K1_factor_fig3comp_{tag}"] = v[0] / F5.set_index("z_m").loc[z5].V1
        out[f"F3_K2_factor_fig3comp_{tag}"] = v[1] / F5.set_index("z_m").loc[z5].V2
    out["F3_x_4m"], out["F3_y_4m"] = f3_xy([f3.loc[4.0].CH4_axis, f3.loc[4.0].CO2_axis], reading)
    out.update(axis_study(reading, t_col))
    case = CASE
    if sensible:                       # break: enthalpy without formation (reaction heat dropped)
        h298 = case.h_i(298.15)
        case = replace(CASE, shomate=SHOM - np.c_[np.zeros((6, 5)), h298 / 1e3])
    e = f3.loc[CASE.L_heat]
    H0 = case.h_flow(0, 0, CASE.T0)
    duty = case.h_flow(e.CH4_axis, e.CO2_axis, e.T_K) - H0
    out["F3_duty_W_axis_as_x"] = duty
    out["F3_duty_W_axis_times_1pz"] = case.h_flow(e.CH4_axis * (1 + N0[4]), e.CO2_axis * (1 + N0[4]),
                                                  e.T_K) - H0
    out["F3_x_exit"], out["F3_y_exit"] = f3_xy([e.CH4_axis, e.CO2_axis], reading)
    duty_x, duty = duty, case.h_flow(out["F3_x_exit"], out["F3_y_exit"], e.T_K) - H0
    out["F3_duty_W"], out["F3_duty_kW"] = duty, duty / 1e3
    Sz = lambda z: np.polyval(np.polyint(S_COEF), z) / S_INT
    for z in (0.0, 0.25, 0.75, 6.0):
        r = f3.loc[z] if z > 0 else F30
        for rd, D, tag in ((reading, duty, ""), ("x", duty_x, "_as_x")):
            xz, yz = f3_xy([r.CH4_axis, r.CO2_axis], rd)
            out[f"F3_excess_kW_{z:g}{tag}"] = (case.h_flow(xz, yz, r.T_K) - H0 - D * Sz(z)) / 1e3
    ri, re = CASE.d_ti / 2, CASE.d_te / 2
    out["F3_lambda_st_implied"] = duty * ri * math.log(re / ri) / (math.pi * CASE.d_ti * S_INT)
    return out


TAB = table2_study()
FIG = figure_study()
print({k: round(v, 6) for k, v in FIG.items() if k.startswith("F3_")})

# %%
COND_C = dict(T=900.0, pt=28.0, x=0.25, y=0.20)


def pellet_c_study(case=None, ring=None, cut=0.08e-3, outer_radius=None, inner_radius=None, n=80):
    """R2 at condition C: kinetics, diffusivities, the pellet, the cut and the shells."""
    case = CASE if case is None else case
    ring = case.ring_factor if ring is None else ring
    T, pt = COND_C["T"], COND_C["pt"]
    pb, yf = case.state(COND_C["x"], COND_C["y"], pt)
    r = np.array(case.rates(pb, T))
    out = {f"C_{k}_bar": v for k, v in zip(("pCH4", "pH2O", "pH2", "pCO", "pCO2"), pb)}
    out.update({f"C_{k}_intrinsic": v for k, v in zip(("r1", "r2", "r3"), r)})
    out.update({f"C_{k}": v for k, v in zip(("V1", "V2", "V3"), case.approach(pb, T))})
    out["C_dH_I_J_mol"], out["C_dH_II_J_mol"] = case.dH(T)
    vh = KIN.vant_hoff_enthalpies()
    out["vant_hoff_dH_I_J_mol"], out["vant_hoff_dH_II_J_mol"] = 1e3 * vh["I"], 1e3 * vh["II"]
    out["C_cp_mix_J_molK"] = case.cp_i(T) @ yf
    De = case.d_eff(yf, T, pt)
    out.update({f"C_De_{k}_m2_s": v for k, v in zip(("CH4", "H2O", "H2", "CO", "CO2"), De)})
    out["C_De_CH4_no_knudsen_m2_s"] = replace(case, knudsen=False).d_eff(yf, T, pt)[0]
    ext, v, sols, pels = M.pellet_rates(case, pb, T, De, n=n, levels=3, return_all=True)
    out["C_pellet_order_min"] = float(np.min(np.log2(abs((v[1] - v[0]) / (v[2] - v[1])))))
    out.update(C_robs1_ring=ext[0] / ring, C_robs2_ring=ext[1] / ring, C_robs3_ring=ext[2] / ring,
               C_eta1_ring=ext[0] / r[0] / ring, C_eta3_ring=ext[2] / r[2] / ring,
               C_eta_CH4_ring=(ext[0] + ext[2]) / (r[0] + r[2]) / ring)
    deep = []                          # the plateau at x = l: face value at the no-flux face
    for U, pel in zip(sols, pels):
        bc = ({"a": 0.0, "b": 1.0, "d": pb[0]}, {"a": 1.0, "b": 0.0, "d": 0.0})
        bcv = ({"a": 0.0, "b": 1.0, "d": pb[4]}, {"a": 1.0, "b": 0.0, "d": 0.0})
        vc = M.compute_boundary_values(U[:, 0], pel.x_f, pel.x_c, bc)[2]
        vv = M.compute_boundary_values(U[:, 1], pel.x_f, pel.x_c, bcv)[2]
        deep.append(np.array(pel.dependent(float(np.ravel(vc)[0]), float(np.ravel(vv)[0]), pb, De)))
    dp = deep[2] + (deep[2] - deep[1]) / 3.0
    out.update({f"C_deep_{k}_bar": v for k, v in zip(("pCH4", "pH2O", "pH2", "pCO", "pCO2"), dp)})
    out["C_deep_V1"] = case.approach(dp, T)[0]
    ext_cut = M.pellet_rates(case, pb, T, De, n=n, levels=2, cut=cut)
    out["C_robs_CH4_cut_over_full"] = (ext_cut[0] + ext_cut[2]) / (ext[0] + ext[2])
    l = case.l_act
    Ro = P("d_pe") / 2 if outer_radius is None else outer_radius
    Ri = P("d_pi") / 2 if inner_radius is None else inner_radius
    sh = []
    for geom in ("outer", "inner"):
        pel_kw = dict(d_pe=2 * Ro, d_pi=2 * Ri)
        vals = []
        for k in range(2):
            pel = M.Pellet(case, n * 2 ** k, geom=geom, **pel_kw)
            U = pel.solve_from_scratch(pb, T, De)
            vals.append(pel.observed(U, pb, T, De))
        e_g = vals[1] + (vals[1] - vals[0]) / 3.0
        sh.append(e_g[0] + e_g[2])
    rs = ext[0] + ext[2]
    v_out, v_in = Ro * l - l ** 2 / 2, Ri * l + l ** 2 / 2
    out["C_shell_outer_over_slab_CH4"] = sh[0] / rs
    out["C_shell_inner_over_slab_CH4"] = sh[1] / rs
    out["C_lateral_ring_over_slab_CH4"] = (v_out * sh[0] + v_in * sh[1]) / ((v_out + v_in) * rs)
    U, pel = sols[-1], pels[-1]
    out["C_flux_vs_volume_gap"] = abs(pel.surface_flux_rate(U, pb, T, De) / (v[-1][0] + v[-1][2]) - 1)
    return out


def c0_study(freeze_De=False, n=160, ring=None, case=None):
    """S7: apparent activation energies at the Table 2 inlet state (E18)."""
    CASE_ = CASE if case is None else case
    T0, p0t = CASE_.T0, P("p_t0")
    p0, y0 = CASE_.state(0.0, 0.0, p0t)
    De_fix = CASE_.d_eff(y0, T0, p0t)

    def r_obs(T):
        De = De_fix if freeze_De else CASE_.d_eff(y0, T, p0t)
        e = M.pellet_rates(CASE_, p0, T, De, n=n, levels=2)
        return e[0] + e[2]

    r_int = lambda T: sum(CASE_.rates(p0, T)[k] for k in (0, 2))
    R = M.R * 1e-3

    def eapp(f, h):
        return -R * (math.log(f(T0 + h)) - math.log(f(T0 - h))) / (1 / (T0 + h) - 1 / (T0 - h))
    ei = [eapp(r_int, h) for h in (2.0, 1.0)]
    eo = [eapp(r_obs, h) for h in (2.0, 1.0)]
    Ei, Eo = ei[1] + (ei[1] - ei[0]) / 3, eo[1] + (eo[1] - eo[0]) / 3
    return dict(C0_Eapp_intrinsic_CH4_kJmol=Ei, C0_Eapp_observed_CH4_kJmol=Eo, C0_Eapp_ratio=Eo / Ei,
                C0_eta_CH4_ring=r_obs(T0) / r_int(T0) / (CASE_.ring_factor if ring is None else ring))


def thiele_study(phis=(10.0, 100.0), n=80, actual=None):
    """V2: the isothermal first-order slab on the page's graded grid against tanh(phi)/phi."""
    out = {}
    actual = {} if actual is None else actual
    for phi in phis:
        e = [M.thiele_slab_eta(phi, actual.get(n * 2 ** k, n * 2 ** k)) for k in range(4)]
        ev = np.array([a for a, _ in e])
        ex = ev[-1] + (ev[-1] - ev[-2]) / 3
        out[f"thiele_eta_phi{phi:g}_gap"] = abs(ex / (math.tanh(phi) / phi) - 1)
        out[f"thiele_order_phi{phi:g}"] = float(np.log2(abs((ev[1] - ev[2]) / (ev[2] - ev[3]))))
        out[f"thiele_flux_vs_volume_phi{phi:g}"] = abs(e[-1][1] / e[-1][0] - 1)
    out["thiele_slab_phi10_eta"] = math.tanh(10.0) / 10.0      # the closed form itself
    return out


t0 = time.time()
PC = pellet_c_study()
C0 = c0_study()
TH = thiele_study()
print("pellet studies done")

# %%
Z4 = [0.25, 4.0, CASE.L_heat, CASE.L_tot]
HB = ("q", [70.0e3])                       # test case B: constant 70 kW/m2


def b_study(ns=(100, 200, 400)):
    """Test case B (constant flux, linear p_t): the B_ and EQ_ check rows."""
    cases = {"base": (CASE, HB), "act05": (replace(CASE, act=0.5), HB),
             "act2": (replace(CASE, act=2.0), HB), "heat11": (CASE, ("q", [77.0e3]))}
    res = tubes({(k, n): (c, h, L_PT, n, None, False) for k, (c, h) in cases.items() for n in ns})
    out, X = {}, {k: extrap(res, k, ns, Z4) for k in cases}
    for j, z in enumerate(Z4):
        out[f"B_x_{z:g}"], out[f"B_y_{z:g}"], out[f"B_T_{z:g}"] = X["base"][j]
    x, y, T = X["base"][2]
    out["B_V1_11.12"] = CASE.approach(CASE.state(x, y, 29.0 - 0.27 * CASE.L_heat)[0], T)[0]
    for k in ("act05", "act2", "heat11"):
        out[f"B_x_11.12_{k}"] = X[k][2][0]
    H0 = CASE.h_flow(0, 0, CASE.T0)
    eq = {z: CASE.equilibrium_state(H0 + 70.0e3 * math.pi * CASE.d_ti * min(z, CASE.L_heat),
                                    29.0 - 0.27 * z) for z in (0.0, 4.0, CASE.L_heat, CASE.L_tot)}
    for z, (xe, ye, Te) in eq.items():
        out[f"EQ_x_{z:g}"], out[f"EQ_T_{z:g}"] = xe, Te
    xe = eq[CASE.L_heat][0]
    d05, d1, d2 = xe - X["act05"][2][0], xe - x, xe - X["act2"][2][0]
    out["B_deficit_order_05_1"] = math.log2(d1 / d05)
    out["B_deficit_order_1_2"] = math.log2(d2 / d1)
    out["B_elasticity_activity"] = math.log(X["act2"][2][0] / X["act05"][2][0]) / math.log(4.0)
    out["B_elasticity_heat"] = math.log(X["heat11"][2][0] / x) / math.log(1.1)
    out["B_elasticity_ratio"] = out["B_elasticity_activity"] / out["B_elasticity_heat"]
    inv = []
    for (k, n), (z, Y, Qs) in res.items():
        inv.append(abs(CASE.h_flow(*Y[-1]) - H0 - Qs[-1]) / Qs[-1])
    out["V1_energy_invariant"] = max(inv)
    return out, res


def v4_study(actual=None):
    """V4: axial ladder n_z = 100 ... 800 of test case B, x and T at 11.12 m."""
    actual = {} if actual is None else actual
    ns = (100, 200, 400, 800)
    res = tubes({n: (CASE, HB, L_PT, actual.get(n, n), None, False) for n in ns})

    def at(n):                         # x and y at 11.12 m, T at 4 m
        z, Y, _ = res[n]
        i11, i4 = int(np.argmin(abs(z - CASE.L_heat))), int(np.argmin(abs(z - 4.0)))
        return np.array([Y[i11, 0], Y[i11, 1], Y[i4, 2]])

    def at_T(n):                       # T at 11.12 m: its first-order term is small (below 1e-3 K)
        z, Y, _ = res[n]
        return Y[int(np.argmin(abs(z - CASE.L_heat))), 2]
    o = np.asarray(observed_orders(at, ns)["orders"])
    oT = np.asarray(observed_orders(at_T, ns)["orders"]).ravel()
    return {"V4_order_min": float(o.min()), "V4_order_max": float(o.max()),
            "V4_T1112_order_finest": float(oT[-1])}


t0 = time.time()
B, B_RES = b_study()
V4 = v4_study()
print(f"test case B: energy invariant below 1e-12 (here {B['V1_energy_invariant']:.0e}); "
      f"V4 orders {V4['V4_order_min']:.4f} to {V4['V4_order_max']:.4f}")


# %%
def v5_study(K_H2O_T=None):
    """V5: this page's partial-pressure rates against C2.1's XuFroment.rates."""
    case = replace(CASE, K_H2O_T=K_H2O_T)
    gap = 0.0
    for x, y, T in ((0.1, 0.05, 800.0), (0.25, 0.2, 900.0), (0.55, 0.3, 1000.0)):
        p = c21.partial_pressures(x, y, 28.0, 3.358, 0.122)
        mine = np.array(case.rates(p, T))
        ref = np.array(KIN.rates(x, y, T, 28.0, 3.358, 0.122))
        gap = max(gap, float(np.max(abs(mine / ref - 1))))
    return {"V5_rate_gap": gap}


V5 = v5_study()
CV = {**TAB, **FIG, **PC, **C0, **TH, **B}
CV = {k: v for k, v in CV.items() if k in set(CV_TABLE.name)}
DEV = assert_check_values(CV, page=PAGE)
print(f"V5: rates against C2.1's XuFroment.rates, worst relative gap {V5['V5_rate_gap']:.1e}")

# %% [markdown]
# ## Results
#
# ### R1: the printed material
#
# Table 2 closes once its "Equiv. CH4 feed" is read as the feed after the higher hydrocarbons
# have reacted with steam to CH4, CO2 and H2, a step that Part II does not describe. The
# natural gas itself carries more carbon than the 5.168 kmol/h of equivalent CH4, and that
# extra carbon is the added CO2: with 5.168 kmol/h of CH4 given, the C, O and H balances over
# the Nm³ flows (22.414 m³/kmol) predict the three printed ratios when the CH4 entry is the 81.4 vol. % of
# the 2011 reprint (Part II prints 81.5). Fig. 7's
# surface composition fits the printed ratios: x and y follow from its
# CO/CH4 and CO2/CH4, and the printed ratios then predict its H2O/CH4 and H2/CH4.

# %%
r1 = pd.DataFrame([
    ("hydrocarbon carbon in the natural gas (kmol/h)", TAB["ng_hydrocarbon_carbon_kmol_h"], P("equiv_CH4_feed")),
    ("H2O/CH4 of the raw Nm3 flows", TAB["steam_ratio_from_Nm3"], P("ratio_H2O_CH4")),
    ("CO2/CH4 of the raw Nm3 flows", TAB["co2_ratio_from_Nm3"], P("ratio_CO2_CH4")),
    ("H2O/CH4 after the pre-conversion", TAB["T2_closed_H2O_CH4"], P("ratio_H2O_CH4")),
    ("CO2/CH4 after the pre-conversion", TAB["T2_closed_CO2_CH4"], P("ratio_CO2_CH4")),
    ("H2/CH4 after the pre-conversion", TAB["T2_closed_H2_CH4"], P("ratio_H2_CH4")),
    ("N2/CH4 from the Nm3 flows", TAB["n2_ratio_from_Nm3"], P("ratio_N2_CH4")),
    ("Fig. 7 H2/CH4, predicted with the printed ratios", FIG["F7_H2_over_CH4_predicted"], FIG["F7_H2_over_CH4_read"]),
    ("Fig. 7 H2/CH4, predicted with the raw Nm3 CO2", FIG["F7_H2_over_CH4_predicted_Nm3_CO2"], FIG["F7_H2_over_CH4_read"]),
    ("Fig. 7 H2O/CH4, predicted", FIG["F7_H2O_over_CH4_predicted"], FIG["F7_H2O_over_CH4_read"]),
    ("eps_s, rho_s as pellet density", TAB["eps_s_rho_pellet"], np.nan),
    ("eps_s, rho_s as skeletal density", TAB["eps_s_rho_skeletal"], np.nan),
    ("skeleton density if rho_s is the pellet's (kg/m3)", TAB["skeletal_density_if_pellet"], np.nan),
    ("a_v slab/ring, lateral faces only", 1 / TAB["ring_av_ratio_lateral_only"], P("slab_to_ring_av_factor")),
    ("a_v slab/ring, lateral and end faces", 1 / TAB["ring_av_ratio_lateral_ends"], P("slab_to_ring_av_factor")),
], columns=["quantity", "recomputed", "printed or read"])
show(r1, "d31r1", "6g")

_p7 = F7["x_0e-5m"]                                      # surface partial pressures; nitrogen from the CH4 balance
F7_SUM = float(_p7[["CH4", "H2O", "H2", "CO", "CO2"]].sum() + _p7["CH4"] * N0[5] / (1 - FIG["F7_x_from_surface"]))
say(f"**The feed.** The balances after pre-conversion give CO2/CH4 = {TAB['T2_closed_CO2_CH4']:.4f}, H2O/CH4 = "
    f"{TAB['T2_closed_H2O_CH4']:.4f} and H2/CH4 = {TAB['T2_closed_H2_CH4']:.4f}, against {P('ratio_CO2_CH4')}, "
    f"{P('ratio_H2O_CH4')} and {P('ratio_H2_CH4')} printed. They use {Y_CH4_2011} vol. % CH4, the entry in the 2011 "
    f"reprint of the table, with which the composition sums to "
    f"{TAB['T2_comp_sum_pct'] - P('y_CH4_natural_gas') + Y_CH4_2011:.1f}; Part II prints {P('y_CH4_natural_gas')}, a sum of "
    f"{TAB['T2_comp_sum_pct']:.1f} and, by the same balances, {TAB['T2_closed_CO2_CH4_815']:.4f}, "
    f"{TAB['T2_closed_H2O_CH4_815']:.4f} and {TAB['T2_closed_H2_CH4_815']:.4f}.\n\n"
    f"**Fig. 7 and the ring.** Fig. 7 at 4 m gives x = {FIG['F7_x_from_surface']:.6f} and y = {FIG['F7_y_from_surface']:.6f}. "
    f"With the printed ratios the predicted H2/CH4 is {FIG['F7_H2_over_CH4_predicted']:.5f} against "
    f"{FIG['F7_H2_over_CH4_read']:.5f} read; with the CO2 of the raw Nm3 feed it would be "
    f"{FIG['F7_H2_over_CH4_predicted_Nm3_CO2']:.5f}. So the printed ratios fit Fig. 7 to "
    f"{100 * abs(FIG['F7_H2_over_CH4_predicted'] / FIG['F7_H2_over_CH4_read'] - 1):.1f} %, and the raw CO2/CH4 with the printed H2/CH4 "
    f"{100 * abs(FIG['F7_H2_over_CH4_predicted_Nm3_CO2'] / FIG['F7_H2_over_CH4_read'] - 1):.1f} %. "
    f"Fig. 7 says nothing about the total flow of {P('equiv_CH4_feed')} kmol/h. "
    f"The paper's factor {P('slab_to_ring_av_factor')} is the slab's external surface per volume over the ring's. "
    f"It is not reproduced: with the lateral faces the ratio is exactly 1 "
    f"({1 / TAB['ring_av_ratio_lateral_only']:.12f}), and with the lateral and end faces it is "
    f"{1 / TAB['ring_av_ratio_lateral_ends']:.4f}, on the other side of 1. The 2 mm layers on the lateral faces are "
    f"{TAB['ring_active_fraction']:.3f} of the ring's volume; the page's bed density counts all of it (A11).\n\n"
    f"**Fig. 3's conversion axis.** It is labelled x/(1 + ζ), with ζ = {N0[4]:g} the CO2/CH4 ratio of the feed. "
    f"The page reads it as (x + ζ)/(1 + ζ), the feed's CO2 counted as converted; the paper does not say this, and the 2011 reprint keeps the label (p. 610). "
    f"Reasons: (1) both conversion curves start together at {F30.CH4_axis:.3f} (± 0.003) at z = 0, where the "
    f"conversion is zero (printed in the reprint, p. 606), close to ζ/(1 + ζ) = {N0[4] / (1 + N0[4]):.3f}; (2) with the slope 1 + ζ and a free offset, the "
    f"factors on K1 and K2 that Figs. 3 and 5 together imply vary least from 2 to 11.1 m for an offset of "
    f"{FIG['F3_axis_offset']:.3f} ({FIG['F3_axis_offset_lo']:.3f} to {FIG['F3_axis_offset_hi']:.3f} when one of the "
    f"curves is moved by its reading error; below 2 m the CO content is a small difference of two readings, and Fig. 5's rows there are left out); (3) the energy at 0.25 and 0.75 m, below. Against it: the energy at 6 m; Fig. 7 at 4 m gives "
    f"x = {FIG['F7_x_from_surface']:.3f}, and Fig. 3 gives {FIG['F3_x_4m']:.3f} in this reading and "
    f"{f3_at('CH4_axis', 4.0):.3f} read as x (y = {FIG['F7_y_from_surface']:.3f} against {FIG['F3_y_4m']:.3f} and {f3_at('CO2_axis', 4.0):.3f}; "
    f"with the nitrogen Fig. 7's partial pressures add up to {F7_SUM:.2f} bar where Fig. 3 has {float(np.interp(4.0, *FIG3_PT)):.2f} bar, so the two "
    f"figures do not show quite the same state); the exit state of the tube, which fits both other readings better (R3); and the figure's gas temperature starts at {F30.T_K:.0f} K, below Table 2's "
    f"{CASE.T0} K, so at z = 0 neither reading closes the energy balance "
    f"({FIG['F3_excess_kW_0']:+.1f} kW in this reading, {FIG['F3_excess_kW_0_as_x']:+.1f} kW read as x).\n\n"
    f"**Fig. 3's energy.** Fig. 3's exit state is then x = {FIG['F3_x_exit']:.4f}, y = {FIG['F3_y_exit']:.4f} and holds "
    f"{FIG['F3_duty_W'] / 1e3:.3f} kW more enthalpy than the feed: the duty this page imposes. With the flux shape "
    f"of Fig. 3's wall difference T_w - T_i, the state differs from the feed plus the heat added by "
    f"{FIG['F3_excess_kW_0.25']:+.2f} kW at 0.25 m, {FIG['F3_excess_kW_0.75']:+.2f} kW at 0.75 m and "
    f"{FIG['F3_excess_kW_6']:+.2f} kW at 6 m. Read as x, the figure gives a duty of {FIG['F3_duty_W_axis_as_x'] / 1e3:.3f} "
    f"kW and differences of {FIG['F3_excess_kW_0.25_as_x']:+.2f}, {FIG['F3_excess_kW_0.75_as_x']:+.2f} and "
    f"{FIG['F3_excess_kW_6_as_x']:+.2f} kW; read as x/(1 + ζ), a duty of {FIG['F3_duty_W_axis_times_1pz'] / 1e3:.3f} kW. "
    f"A wall of constant conductivity carrying the page's duty implies "
    f"lambda_st = {FIG['F3_lambda_st_implied']:.1f} W/(m K), a derived number, not a material property.\n\n"
    f"**The temperature at 4 m.** Fig. 5's V1 and V2 with Fig. 7's surface composition give "
    f"T = {FIG['F7F5_T_from_V1_K']:.2f} K (from V1) and {FIG['F7F5_T_from_V2_K']:.2f} K (from V2) under "
    f"C2.1's constants, against {FIG['F3_T4_K']:.2f} K read on Fig. 3. At Fig. 3's temperature the figures "
    f"imply K1 x {FIG['F3_K1_factor_implied_at_4m']:.4f} and K2 x {FIG['F3_K2_factor_implied_at_4m']:.4f}.\n\n"
    f"**Figs. 3 and 5 together.** With Fig. 3's own composition the factors stay between {FIG['F3_K1_min']:.2f} and "
    f"{FIG['F3_K1_max']:.2f} for K1 and between {FIG['F3_K2_min']:.2f} and {FIG['F3_K2_max']:.2f} for K2 from 2 to "
    f"11.1 m (at 4 m {FIG['F3_K1_factor_fig3comp_4m']:.3f} and {FIG['F3_K2_factor_fig3comp_4m']:.3f}, at 11.12 m "
    f"{FIG['F3_K1_factor_fig3comp_1112m']:.3f} and {FIG['F3_K2_factor_fig3comp_1112m']:.3f}), so there one pair of nearly "
    f"constant factors describes both figures. Read as x, Fig. 3 would need {FIG['F3_K1_min_as_x']:.2f} to "
    f"{FIG['F3_K1_max_as_x']:.2f} and {FIG['F3_K2_min_as_x']:.2f} to {FIG['F3_K2_max_as_x']:.2f}. Fig. 7 does not fit the "
    f"pair (x = {FIG['F7_x_from_surface']:.4f} at 4 m against {FIG['F3_x_4m']:.4f} on Fig. 3). The authors' constants are "
    f"not printed and the page cannot decide the cause.")

# %% [markdown]
# ### R2: the pellet
#
# At condition C (900 K, 28 bar, x = 0.25, y = 0.20) the pellet reproduces the check
# rows above. At the printed 4 m state (Fig. 7's surface composition) the page computes
# eta1 and eta3 on the ring basis and compares them with Fig. 6 at 4 m, over the page
# choices that move them (T, activity, the 0.08 mm cut).

# %%
F6_4 = float(np.interp(4.0, F6.z_m, F6.eta1)), float(np.interp(4.0, F6.z_m, F6.eta3))
ERR6 = 0.0007                                      # reading error of Fig. 6's eta (sidecar)
ERR7 = {m_[0]: float(m_[1]) for m_ in __import__("re").findall(
    r"(\w+) ([0-9.]+)", load_meta("xu-froment-1989-ii-fig7.csv", page=PAGE)["acquisition"]["estimated_error"].split(" bar")[0])}


def skeletal_case(case):
    """rho_s read as the skeletal density: the pellet density, which enters the source term and rho_B, is
    rho_s (1 - eps_s), with eps_s = V_g / (1/rho_s + V_g)."""
    return replace(case, eps_s=TAB["eps_s_rho_skeletal"], rho_s=case.rho_s * (1 - TAB["eps_s_rho_skeletal"]))


def fig7_state(case):
    ps = np.array([F7.loc[k, "x_0e-5m"] for k in ("CH4", "H2O", "H2", "CO", "CO2")])
    n = case.moles(FIG["F7_x_from_surface"], FIG["F7_y_from_surface"])
    pt = ps[0] * n.sum() / n[0]                      # total pressure that matches the read CH4
    return case.state(FIG["F7_x_from_surface"], FIG["F7_y_from_surface"], pt)


def r2_study(ring=None, T=None, n=160, base=None):
    """eta1, eta3 at the Fig. 7 state; the band over the choices; profiles against Fig. 7."""
    base = CASE if base is None else base
    ring = base.ring_factor if ring is None else ring
    T = FIG["F7F5_T_from_V1_K"] if T is None else T
    out, band = {}, []
    for rd in (False, True):
        for TT in (FIG["F3_T4_K"], FIG["F7F5_T_from_V1_K"]):
            for a in (1.0, 2.246):
                for cut in (None, 0.08e-3):
                    case = replace(skeletal_case(base) if rd else base, act=a)
                    pb, yf = fig7_state(case)
                    De = case.d_eff(yf, TT, sum(pb) / (1 - yf[5]))
                    e = M.pellet_rates(case, pb, TT, De, n=n // 2, cut=cut)
                    rr = case.rates(pb, TT)
                    band.append((a, e[0] / rr[0] / ring, e[2] / rr[2] / ring, rd, TT, cut))
    for nm, a_ in (("a1", 1.0), ("fresh", 2.246)):
        b_ = [m_[1] for m_ in band if m_[0] == a_]
        out[f"R2_eta1_band_{nm}_min"], out[f"R2_eta1_band_{nm}_max"] = min(b_), max(b_)
    low = min((m_ for m_ in band if m_[0] == 2.246), key=lambda m_: m_[1])   # lower end of the a = 2.246 band
    out["R2_fresh_low_eta3"] = low[2]
    out["R2_fresh_low_gap_fig6"] = max(abs(low[1] - F6_4[0]), abs(low[2] - F6_4[1]))
    out["R2_fresh_low_T_K"] = low[4]
    pair = {(m_[0], m_[4], m_[5], m_[3]): m_[1:3] for m_ in band}
    out["R2_fresh_cut_eta1_F3_T4"] = pair[(2.246, FIG["F3_T4_K"], 0.08e-3, False)][0]
    out["R2_skeletal_eta_gap"] = max(abs(pair[(a_, T_, c_, True)][i_] - pair[(a_, T_, c_, False)][i_])
                                     for (a_, T_, c_, r_) in pair if r_ for i_ in (0, 1))
    out["R2_skeletal_factor"] = 1 - TAB["eps_s_rho_skeletal"]
    out["R2_fresh_low_cut_mm"] = 0.0 if low[5] is None else low[5] * 1e3
    pb, yf = fig7_state(base)
    pt = sum(pb) / (1 - yf[5])
    De = base.d_eff(yf, T, pt)
    ext, v, sols, pels = M.pellet_rates(base, pb, T, De, n=n, levels=2, return_all=True)
    r = base.rates(pb, T)
    out["R2_eta1_4m"], out["R2_eta3_4m"] = ext[0] / r[0] / ring, ext[2] / r[2] / ring
    out["R2_eta1_minus_fig6"] = out["R2_eta1_4m"] - F6_4[0]
    out["R2_band_a1_min_minus_fig6"] = out["R2_eta1_band_a1_min"] - F6_4[0]
    out["R2_surface_H2_below_read"] = F7.loc["H2", "x_0e-5m"] - pb[2]
    out["R2_surface_H2O_below_read"] = F7.loc["H2O", "x_0e-5m"] - pb[1]
    U, pel = sols[-1], pels[-1]
    prof = dict(zip(("CH4", "H2O", "H2", "CO", "CO2"), pel.dependent(U[:, 0], U[:, 1], pb, De)))
    cols = [c for c in F7.columns if c.startswith("x_") and c != "x_0e-5m"]
    depth = [float(c[2:-1]) for c in cols]
    inside, total, worst = 0, 0, {}
    for sp in ("CH4", "H2O", "H2", "CO", "CO2"):
        d = np.interp(depth, pel.x_c, prof[sp]) - F7.loc[sp, cols].to_numpy(float)
        ok = np.isfinite(d)
        inside += int(np.sum(abs(d[ok]) <= ERR7[sp]))
        total += int(ok.sum())
        worst[sp] = float(d[ok][np.argmax(abs(d[ok]))])
    out["R2_fig7_inside"], out["R2_fig7_total"] = inside, total
    out["R2_fig7_H2_worst_bar"] = worst["H2"]
    out["R2_fig7_CH4_worst_bar"] = worst["CH4"]
    return out, prof, pel


R2, PROF, PEL7 = r2_study()
say(f"At the 4 m state ({R2['R2_eta1_4m']:.4f} for eta1 and {R2['R2_eta3_4m']:.4f} for eta3 at "
    f"{FIG['F7F5_T_from_V1_K']:.2f} K) the page lies above Fig. 6 ({F6_4[0]:.4f} ± {ERR6}). At a = 1, "
    f"eta1 spans {R2['R2_eta1_band_a1_min']:.4f} to {R2['R2_eta1_band_a1_max']:.4f} over T "
    f"({FIG['F3_T4_K']:.2f} K from Fig. 3 and {FIG['F7F5_T_from_V1_K']:.2f} K) and the 0.08 mm cut: "
    f"{'above' if R2['R2_band_a1_min_minus_fig6'] > ERR6 else 'not above'} Fig. 6 in every member; with "
    f"a = 2.246, Part I's factor for fresh catalyst (p. 94), it spans {R2['R2_eta1_band_fresh_min']:.4f} to "
    f"{R2['R2_eta1_band_fresh_max']:.4f}. Its lower end, at {R2['R2_fresh_low_T_K']:.2f} K and with the cut at "
    f"{R2['R2_fresh_low_cut_mm']:.2f} mm, gives eta1 = {R2['R2_eta1_band_fresh_min']:.5f} and eta3 = "
    f"{R2['R2_fresh_low_eta3']:.5f}, "
    f"{'within' if R2['R2_fresh_low_gap_fig6'] <= ERR6 else 'not within'} "
    f"the reading error of Fig. 6 ({F6_4[0]:.4f} and {F6_4[1]:.4f}); with the same cut at "
    f"{FIG['F3_T4_K']:.2f} K eta1 = {R2['R2_fresh_cut_eta1_F3_T4']:.4f} is "
    f"{'within' if abs(R2['R2_fresh_cut_eta1_F3_T4'] - F6_4[0]) <= ERR6 else 'outside'} it. "
    f"Reading ρ_s as the skeletal density (A3) multiplies D_e and the rate per volume by the same factor, "
    f"{R2['R2_skeletal_factor']:.3f}, so eta does not change (difference less than 1e-12 (here {R2['R2_skeletal_eta_gap']:.1e})); in the tube "
    f"it lowers the catalyst mass by {100 * (1 - R2['R2_skeletal_factor']):.0f} %. "
    f"Against Fig. 7's profiles (2e-5 to 7.9e-5 m) the profiles disagree: {R2['R2_fig7_inside']} of "
    f"{R2['R2_fig7_total']} points lie inside the reading error; the largest H2 difference is "
    f"{R2['R2_fig7_H2_worst_bar']:+.4f} bar and CH4 {R2['R2_fig7_CH4_worst_bar']:+.4f} bar. The page's "
    f"surface state follows the stoichiometry, so its H2 and H2O start {R2['R2_surface_H2_below_read']:.4f} "
    f"and {R2['R2_surface_H2O_below_read']:.4f} bar below Fig. 7's read surface values. "
    f"At condition C the cut at 0.08 mm keeps {PC['C_robs_CH4_cut_over_full']:.6f} of the full layer's "
    f"CH4 rate; the lateral layers as cylindrical shells give {PC['C_shell_outer_over_slab_CH4']:.5f} "
    f"(outer) and {PC['C_shell_inner_over_slab_CH4']:.6f} (inner) of the slab rate per volume, "
    f"{PC['C_lateral_ring_over_slab_CH4']:.6f} volume-weighted: the slab is right for the lateral "
    f"faces and the division by 1.071 is not supported by them. At the inlet state the rate's own "
    f"temperature sensitivity is {C0['C0_Eapp_intrinsic_CH4_kJmol']:.2f} kJ/mol without and "
    f"{C0['C0_Eapp_observed_CH4_kJmol']:.2f} kJ/mol with pore diffusion, a ratio of {C0['C0_Eapp_ratio']:.4f}. This is one "
    f"state of this rate law; it does not test S7, which is about activation energies other authors measured; eta_CH4 there is {C0['C0_eta_CH4_ring']:.5f}.")

fig, ax = plt.subplots(figsize=(6, 3.6))
xs = PEL7.x_c * 1e6
for sp, c in zip(("CH4", "CO", "CO2"), ("C0", "C1", "C2")):
    ax.plot(xs, PROF[sp], color=c, label=f"{sp} (page)")
    cols = [k for k in F7.columns if k.startswith("x_")]
    ax.plot([float(k[2:-1]) * 1e6 for k in cols], F7.loc[sp, cols], "o", color=c, mfc="none",
            label=f"{sp} (Fig. 7, digitised)")
ax.set_xlim(0, 120)
ax.set_xlabel("depth in the layer (µm)")
ax.set_ylabel("partial pressure (bar)")
ax.legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R4: the message, catalyst against heat
#
# The base tube: Table 2's feed, Fig. 3's pressure, a flux with Fig. 3's wall-difference
# shape and the duty of Fig. 3's exit state (A7). The exit-conversion elasticities at the
# end of heating (11.12 m) are e_a = ln(x(2a)/x(a/2))/ln 4 and e_Q = ln(x(1.1 Q)/x(Q))/ln 1.1.
# The same under an imposed external wall temperature (a straight line through Fig. 3's
# T_w) with U calibrated to the same duty; there the heat step is T_w + 10 K and e_Q uses
# the duties the two tubes take up. The criterion was fixed before the runs: S1 is
# confirmed if e_a/e_Q ≤ 0.1 in both forms at the base and in every sweep, refuted if
# above 0.3 in either base.

# %%
Q_BASE = FIG["F3_duty_W"]
NS2 = (100, 200)
TW_Z = np.array([0.0, CASE.L_tot])


def tw_heat(U, dT=0.0):
    return ("Tw", TW_Z, np.polyval(TW_COEF, TW_Z) + dT, U)


def duty_at(res, key, ns):
    v = []
    for n in ns:
        z, Y, Qs = res[(key, n)]
        v.append(Qs[int(np.argmin(abs(z - CASE.L_heat)))])
    return 2 * v[1] - v[0] if len(v) == 2 else v[0]


def calibrate_U(dT=0.0):
    """U (W/(m2 K)) for which the imposed-T_w tube takes up Q_BASE to 11.12 m (n_z = 100)."""
    Us = np.array([300.0, 400.0, 500.0, 650.0])
    res = tubes({(f"U{U:g}", 100): (CASE, tw_heat(U, dT), FIG3_PT, 100, None, False) for U in Us})
    d = np.array([duty_at(res, f"U{U:g}", (100,)) for U in Us])
    U1 = float(CubicSpline(d, Us)(Q_BASE))
    for _ in range(3):
        U2 = 1.001 * U1
        res = tubes({(k, 100): (CASE, tw_heat(u, dT), FIG3_PT, 100, None, False)
                     for k, u in (("a", U1), ("b", U2))})
        da, db = duty_at(res, "a", (100,)), duty_at(res, "b", (100,))
        U1 = U1 + (Q_BASE - da) * (U2 - U1) / (db - da)
    return {"U_TW": U1}


U_TW = calibrate_U()["U_TW"]


def message_study(form="flux", a_base=1.0, case=None, Q=None, shape="fig3", cut=None, ns=NS2):
    """e_a, e_Q and their ratio at 11.12 m; ``ns`` two levels (Richardson) or one."""
    case = CASE if case is None else case
    Q = Q_BASE if Q is None else Q
    if form == "flux":
        h0, h1 = ("q", flux_coef(Q, shape)), ("q", flux_coef(1.1 * Q, shape))
    else:
        h0, h1 = tw_heat(U_TW), tw_heat(U_TW, 10.0)
    runs = {"half": (replace(case, act=0.5 * a_base), h0), "base": (replace(case, act=a_base), h0),
            "double": (replace(case, act=2.0 * a_base), h0), "heat": (replace(case, act=a_base), h1)}
    res = tubes({(k, n): (c, h, FIG3_PT, n, cut, False) for k, (c, h) in runs.items() for n in ns})
    X = {k: (extrap(res, k, ns, [CASE.L_heat])[0] if len(ns) == 2 else
             res[(k, ns[0])][1][int(np.argmin(abs(res[(k, ns[0])][0] - CASE.L_heat)))]) for k in runs}
    x = X["base"][0]
    e_a = math.log(X["double"][0] / X["half"][0]) / math.log(4.0)
    if form == "flux":
        e_Q = math.log(X["heat"][0] / x) / math.log(1.1)
    else:
        e_Q = math.log(X["heat"][0] / x) / math.log(duty_at(res, "heat", ns) / duty_at(res, "base", ns))
    out = {"x": x, "T": X["base"][2], "e_a": e_a, "e_Q": e_Q, "ratio": e_a / e_Q,
           "duty_kW": duty_at(res, "base", ns) / 1e3,
           "duty_double_change_pct": 100 * (duty_at(res, "double", ns) / duty_at(res, "base", ns) - 1)}
    if form == "flux":
        H0 = case.h_flow(0, 0, case.T0)
        xe = case.equilibrium_state(H0 + Q, float(np.interp(CASE.L_heat, *FIG3_PT)))[0]
        out["dx_inf"] = xe - x
        out["heat_equiv_pct"] = 100 * (math.exp(math.log(xe / x) / e_Q) - 1)
    return out, res


MSG_F, RES_F = message_study("flux")
MSG_W, RES_W = message_study("Tw")
LOW_F, _ = message_study("flux", a_base=0.01)
LOW_W, _ = message_study("Tw", a_base=0.01)
print(f"U calibrated: {U_TW:.2f} W/(m2 K); duty base flux {MSG_F['duty_kW']:.3f} kW, T_w form {MSG_W['duty_kW']:.3f} kW")
msg = pd.DataFrame({k: {"e_a": d["e_a"], "e_Q": d["e_Q"], "e_a/e_Q": d["ratio"], "x(11.12 m)": d["x"],
                        "T(11.12 m) K": d["T"], "duty kW": d["duty_kW"]}
                    for k, d in (("imposed flux, a = 1", MSG_F), ("imposed T_w, a = 1", MSG_W),
                                 ("imposed flux, a = 0.01", LOW_F), ("imposed T_w, a = 0.01", LOW_W))}).T
show(msg.rename_axis("case").reset_index(), "d31msg", "5g")

# %%
def k_case(f1, f2):
    """The base case with C2.1's K1 and K2 multiplied by constant factors."""
    a1, b1, a2, b2 = KIN.eq
    return replace(CASE, kin=replace(KIN, eq=(a1, b1 + math.log(f1), a2, b2 + math.log(f2))))


KFIG_CASE = k_case(FIG["F3_K1_mean"], FIG["F3_K2_mean"])      # Figs. 3 and 5, geometric means over 2 to 11.1 m
SWEEPS = {
    "a = 0.5": dict(case=replace(CASE, act=0.5)),
    "a = 1.225": dict(case=replace(CASE, act=1.225)),
    "a = 2": dict(case=replace(CASE, act=2.0)),
    "a = 2.246": dict(case=replace(CASE, act=2.246)),
    "rho_s as skeletal density": dict(case=skeletal_case(CASE)),
    "geometric pore diameters": dict(case=replace(CASE, pore_d=PORE_D_GEO)),
    "eps_B = 0.40": dict(case=replace(CASE, eps_B=0.40)),
    "eps_B = 0.60": dict(case=replace(CASE, eps_B=0.60)),
    "K factors of Figs. 5 and 7": dict(case=k_case(FIG["F3_K1_factor_implied_at_4m"], FIG["F3_K2_factor_implied_at_4m"])),
    "K factors of Figs. 3 and 5": dict(case=KFIG_CASE),
    "rate zero beyond 0.08 mm": dict(cut=0.08e-3),
    "constant flux": dict(shape="const"),
    "duty with the axis as x/(1 + zeta)": dict(Q=FIG["F3_duty_W_axis_times_1pz"]),
}


def sweep_study(act_scale=1.0, form="flux"):
    """The message on one axial level (n_z = 100) over the robustness sweeps, in one form."""
    rows = {}
    for name, kw in SWEEPS.items():
        kw = dict(kw)
        if form == "Tw" and ("shape" in kw or "Q" in kw):      # the heat input does not enter that form
            continue
        c = kw.pop("case", CASE)
        a = c.act * act_scale
        d, _ = message_study(form, a_base=a, case=c, ns=(100,), **kw)
        rows[name] = d
    return rows


SW = sweep_study()
SW_RATIOS = np.array([d["ratio"] for d in SW.values()])
SW_TW = sweep_study(form="Tw")
SW_TW_RATIOS = np.array([d["ratio"] for d in SW_TW.values()])
BASE100, _ = message_study("flux", ns=(100,))
show(pd.DataFrame({k: {"e_a": d["e_a"], "e_Q": d["e_Q"], "e_a/e_Q": d["ratio"], "x(11.12 m)": d["x"]}
                   for k, d in SW.items()}).T.rename_axis("sweep (n_z = 100)").reset_index(), "d31sw", "4g")

fig, ax = plt.subplots(figsize=(6, 3.6))
for k, lab in (("half", "a = 0.5"), ("base", "a = 1"), ("double", "a = 2")):
    z, Y, _ = RES_F[(k, 200)]
    ax.plot(z, Y[:, 0], label=lab)
H0 = CASE.h_flow(0, 0, CASE.T0)
zq = np.linspace(0.05, CASE.L_tot, 40)
Qz = [Q_BASE * np.polyval(np.polyint(S_COEF), min(z_, CASE.L_heat)) / S_INT for z_ in zq]
xeq = [CASE.equilibrium_state(H0 + q_, float(np.interp(z_, *FIG3_PT)))[0] for z_, q_ in zip(zq, Qz)]
ax.plot(zq, xeq, "k--", label="a = infinity (equilibrium tube)")
f3x = F3.dropna(subset=["CH4_axis"])
ax.plot(f3x.z_m, f3_xy(f3x.CH4_axis), "o", mfc="none", color="0.4", label="Fig. 3 (authors' simulation), axis (x + ζ)/(1 + ζ)")
ax.plot(f3x.z_m, f3x.CH4_axis, "x", color="0.7", ms=4, label="the same points read as x")
ax.set_xlabel("z (m)")
ax.set_ylabel("CH4 conversion x")
ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R3: the base tube against Figs. 3, 5 and 6
#
# Fig. 3's conversion axis is read as (x + ζ)/(1 + ζ) (R1). Differences are counted against the
# reading error in two zones, z ≤ 4 m and z > 4 m.

# %%
def r3_study(case=None, z_split=4.0, reading="carbon"):
    case = CASE if case is None else case
    Q = {"carbon": Q_BASE, "x": FIG["F3_duty_W_axis_as_x"], "label": FIG["F3_duty_W_axis_times_1pz"]}[reading]
    res = tubes({("b", n): (case, ("q", flux_coef(Q)), FIG3_PT, n, None, False) for n in NS2})
    z = res[("b", 100)][0]
    Y = extrap(res, "b", NS2, z)
    # one spline per zone: dT/dz jumps where the heating ends
    hot, cold = z <= CASE.L_heat + 1e-9, z >= CASE.L_heat - 1e-9
    sp_hot, sp_cold = CubicSpline(z[hot], Y[hot]), CubicSpline(z[cold], Y[cold])

    def sp(zz):
        zz = np.asarray(zz, float)
        return np.where((zz <= CASE.L_heat + 1e-9)[..., None], sp_hot(zz), sp_cold(zz))
    out = {}
    ex = 0.003 * (1.0 if reading == "x" else 1 + N0[4])                      # axis reading error, as conversion
    for col, j, err in (("CH4_axis", 0, ex), ("CO2_axis", 1, ex), ("T_K", 2, 1.5)):
        f = F3.dropna(subset=[col])
        read = f[col].to_numpy()
        d = sp(f.z_m.to_numpy())[:, j] - (read if col == "T_K" else f3_xy(read, reading))
        lo = f.z_m.to_numpy() <= z_split
        out[f"R3_{col}_outside_le4"] = int(np.sum(abs(d[lo]) > err))
        out[f"R3_{col}_n_le4"] = int(lo.sum())
        out[f"R3_{col}_outside_gt4"] = int(np.sum(abs(d[~lo]) > err))
        out[f"R3_{col}_n_gt4"] = int((~lo).sum())
    e = F3.set_index("z_m").loc[CASE.L_heat]
    x11, y11, T11 = sp(CASE.L_heat)
    out["R3_x_minus_fig3_1112"] = x11 - float(f3_xy(e.CH4_axis, reading))
    out["R3_T_minus_fig3_1112"] = T11 - e.T_K
    pt11 = float(np.interp(CASE.L_heat, *FIG3_PT))
    V = case.approach(case.state(x11, y11, pt11)[0], T11)
    f5 = F5.set_index("z_m").loc[11.1]
    out["R3_V1_1112"], out["R3_V2_1112"] = V[0], V[1]
    out["R3_V1_minus_fig5"] = V[0] - f5.V1

    def r2_surface(zz):
        xx, yy, TT = sp(zz)
        return case.rates(case.state(xx, yy, float(np.interp(zz, *FIG3_PT)))[0], TT)[1]
    roots = find_roots(r2_surface, 0.5, CASE.L_heat)["roots"]
    if len(roots) != 1:
        raise RuntimeError(f"expected one zero of the surface r2, found {roots}")
    out["R3_r2_zero_m"] = float(roots[0])
    r_page = []                                  # intrinsic r_CH4 = r1 + r3 of the tube at Fig. 4's four lengths
    for zz in F4.z_m:
        xx, yy, TT = sp(zz)
        rr = case.rates(case.state(xx, yy, float(np.interp(zz, *FIG3_PT)))[0], TT)
        r_page.append(rr[0] + rr[2])
    ratio4 = F4.r_CH4_kmol_kgcat_h.to_numpy() / np.array(r_page)
    out["R3_fig4_ratio_min"], out["R3_fig4_ratio_max"] = float(ratio4.min()), float(ratio4.max())
    return out, sp


R3, SP3 = r3_study()
R3X, SP3X = r3_study(reading="x")
R3L, SP3L = r3_study(reading="label")
R3K, SP3K = r3_study(case=KFIG_CASE)
say(f"At 11.12 m the base tube gives x = {SP3(CASE.L_heat)[0]:.4f} against Fig. 3's "
    f"{FIG['F3_x_exit']:.4f} (difference {R3['R3_x_minus_fig3_1112']:+.4f}, "
    f"reading error ±0.003) and T {R3['R3_T_minus_fig3_1112']:+.1f} K from Fig. 3 (±1.5 K); "
    f"V1 = {R3['R3_V1_1112']:.4f} against Fig. 5's {F5.set_index('z_m').loc[11.1].V1:.4f}. "
    f"The duty is Fig. 3's enthalpy gain to 11.12 m (A7), so only the split between conversion and "
    f"temperature is tested there. With C2.1's K1 and K2 multiplied by {FIG['F3_K1_mean']:.3f} and "
    f"{FIG['F3_K2_mean']:.3f}, the mean factors that Figs. 3 and 5 imply (R1), the differences become "
    f"{R3K['R3_x_minus_fig3_1112']:+.4f} and {R3K['R3_T_minus_fig3_1112']:+.1f} K; the factors come from the "
    f"same figures, so this shows that Figs. 3 and 5 fit the model together, not that these are the authors' constants. Had the axis been read as x, the duty "
    f"would be {FIG['F3_duty_W_axis_as_x'] / 1e3:.1f} kW and the tube would give x = {SP3X(CASE.L_heat)[0]:.4f} "
    f"({R3X['R3_x_minus_fig3_1112']:+.4f}) and T {R3X['R3_T_minus_fig3_1112']:+.1f} K. Read as x/(1 + ζ), as labelled, the duty "
    f"would be {FIG['F3_duty_W_axis_times_1pz'] / 1e3:.1f} kW and the tube would give x = {SP3L(CASE.L_heat)[0]:.4f} "
    f"({R3L['R3_x_minus_fig3_1112']:+.4f}) and T {R3L['R3_T_minus_fig3_1112']:+.1f} K. Both other readings fit the exit better than the page's: "
    f"evidence against it. The ratio of the elasticities hardly depends on the reading (R4 repeats it at the duty of the label). "
    f"For z > 4 m, {R3['R3_CH4_axis_outside_gt4']} of {R3['R3_CH4_axis_n_gt4']} x readings and "
    f"{R3['R3_T_K_outside_gt4']} of {R3['R3_T_K_n_gt4']} T readings lie outside the reading error; for "
    f"z ≤ 4 m, {R3['R3_CH4_axis_outside_le4']} of {R3['R3_CH4_axis_n_le4']} and "
    f"{R3['R3_T_K_outside_le4']} of {R3['R3_T_K_n_le4']}. The intrinsic r2 at the bulk (surface) "
    f"state changes sign at z = {R3['R3_r2_zero_m']:.2f} m (find_roots), against Fig. 6's dashed line "
    f"at 3.50 m, Fig. 4's zero at 3.77 m and the text's 3.4 and \"about 4\" m. Fig. 4's intrinsic r_CH4 "
    f"(read at {', '.join(f'{z_:g}' for z_ in F4.z_m)} m, ± 0.05 kmol/(kg cat h)) is {R3['R3_fig4_ratio_min']:.2f} to "
    f"{R3['R3_fig4_ratio_max']:.2f} times the intrinsic r_CH4 of this page's a = 1 tube at those lengths. "
    f"This is not the ratio of the activities: the rate also depends on the gas state, and the tube's state "
    f"differs from that of Fig. 3.")

# %% [markdown]
# ## Validation
#
# - V1: the energy budget H_flow(z) - H_flow(0) - Σ q π d_ti Δz of every tube of test case
#   B, to round-off (the enthalpy-flow residual makes it exact for the march). Atoms are
#   exact by the (x, y) parametrisation (structural).
# - V2: the isothermal first-order slab on the page's graded grid against tanh(φ)/φ, its
#   observed order, and the surface-flux rate against the volume average.
# - V3: strong pore diffusion makes the observed rate scale as a^(1/2), so the deficit
#   x_eq - x(a) at 11.12 m should scale as a^(-1/2).
# - V4: the axial ladder n_z = 100 to 800 at first order.
# - V5: the rate function against C2.1's `XuFroment.rates`.
# - V6: every check value (above), from a second route.

# %%
def v3_study(intrinsic=False, acts=(0.5, 1.0, 2.0, 4.0, 8.0)):
    res = tubes({(f"a{a:g}", n): (replace(CASE, act=a), HB, L_PT, n, None, intrinsic)
                 for a in acts for n in NS2})
    H0 = CASE.h_flow(0, 0, CASE.T0)
    xe = CASE.equilibrium_state(H0 + 70.0e3 * math.pi * CASE.d_ti * CASE.L_heat,
                                29.0 - 0.27 * CASE.L_heat)[0]
    d = np.array([xe - extrap(res, f"a{a:g}", NS2, [CASE.L_heat])[0][0] for a in acts])
    o = np.log2(d[1:] / d[:-1])
    return {"V3_order_min": float(o.min()), "V3_order_max": float(o.max())}


V3 = v3_study()
print(f"V3 deficit orders over a = 0.5 ... 8: {V3['V3_order_min']:.4f} to {V3['V3_order_max']:.4f}; "
      f"V2 slab orders {TH['thiele_order_phi10']:.4f} and {TH['thiele_order_phi100']:.4f}; "
      f"tanh gaps below 1e-8 and 1e-7 (here {TH['thiele_eta_phi10_gap']:.0e}, {TH['thiele_eta_phi100_gap']:.0e})")


def v1_study(exact_integral=False):
    """V1: energy budget of every tube of case B and of the base message tubes."""
    H0 = CASE.h_flow(0, 0, CASE.T0)
    worst = 0.0
    for key, (z, Y, Qs) in list(B_RES.items()) + list(RES_F.items()):
        Q = Qs[-1]
        if exact_integral and key in RES_F:      # the exact integral of q, not the march's own sum
            Q = Q_BASE
        worst = max(worst, abs(CASE.h_flow(*Y[-1]) - H0 - Q) / Q)
    return {"V1_energy_invariant": worst}


V1 = v1_study()
print(f"V1: worst relative energy budget over {len(B_RES) + len(RES_F)} tubes below 1e-12 "
      f"(here {V1['V1_energy_invariant']:.0e})")


def r4_claims(form, a_base=1.0):
    d = message_study(form, a_base=a_base)[0]
    keys = ["e_a", "e_Q", "ratio", "dx_inf", "heat_equiv_pct", "duty_double_change_pct"]
    out = {f"R4_{form}_{k}": d[k] for k in keys if k in d}
    out[f"R4_{form}_heat_over_activity"] = d["e_Q"] / d["e_a"]
    if form == "flux":                 # grid error of the one-level (n_z = 100) sweeps, relative
        d1 = message_study(form, a_base=a_base, ns=(100,))[0]
        out["R4_flux_ratio_n100_gap"] = abs(d1["ratio"] / d["ratio"] - 1)
    return out


def low_claims(a_low=0.01):
    (lf, rf), (lw, rw) = message_study("flux", a_base=a_low), message_study("Tw", a_base=a_low)
    return {"R4_flux_low_ratio": lf["ratio"], "R4_Tw_low_ratio": lw["ratio"], "R4_flux_low_T": lf["T"],
            "R4_low_T_max": max(float(Y[:, 2].max()) for (_, n), (_, Y, _) in {**{("f" + k[0], k[1]): v for k, v in rf.items()},
                                                                               **{("w" + k[0], k[1]): v for k, v in rw.items()}}.items()
                                if n == NS2[-1]),
            "R4_Tw_low_duty_change_pct": 100 * (lw["duty_kW"] / MSG_W["duty_kW"] - 1)}


ACT_STEPS = ("a = 0.5", None, "a = 1.225", "a = 2", "a = 2.246")      # None: the base activity


def sweep_claims(act_scale=1.0):
    out, rise = {}, []
    for form, key in (("flux", "R4_sweep"), ("Tw", "R4_Tw_sweep")):
        sw = sweep_study(act_scale, form)
        r = np.array([d["ratio"] for d in sw.values()])
        out[f"{key}_n_below"], out[f"{key}_max_ratio"] = int(np.sum(r < 0.1)), float(r.max())
        base = message_study(form, a_base=act_scale, ns=(100,))[0]["ratio"]
        heat_over_act = np.array([1 / (base if k is None else sw[k]["ratio"]) for k in ACT_STEPS])
        rise += list(heat_over_act[1:] / heat_over_act[:-1] - 1)
    out["R4_act_rise_min"] = float(min(rise))                   # smallest relative rise of e_Q/e_a with a step up in a
    return out


R4 = {**r4_claims("flux"), **r4_claims("Tw"), **low_claims(), **sweep_claims()}

# %% [markdown]
# ### Claims and the break table
#
# The numbers that carry the message and the main comparisons are registered here. The sweep
# table and the runs with other readings of Fig. 3's axis are printed by the code and not
# registered. Each break row injects one defect through a
# study's argument, reruns the studies that defect enters and records every claim those
# studies return; a claim must be failed by at least one row.

# %%
ALL = {**TAB, **FIG, **PC, **C0, **TH, **B, **V1, **V3, **V4, **V5, **R2, **R3, **R4, "U_TW": U_TW}
TIGHT = 1e-9       # algebra on printed numbers and digitised cells
PELLET = 1e-6      # Richardson values of pellet solves (newton tol 1e-12 on bar)
TUBE = 1e-5        # Richardson values of the march
DIFF = 1e-3        # elasticities and differences of nearby tubes
for n_ in ("T2_comp_sum_pct", "ng_hydrocarbon_carbon_kmol_h", "steam_ratio_from_Nm3", "co2_ratio_from_Nm3", "n2_ratio_from_Nm3",
           "eps_s_rho_pellet", "eps_s_rho_skeletal", "skeletal_density_if_pellet",
           "ring_av_ratio_lateral_ends", "catalyst_heated_kg", "F7_x_from_surface", "F7_y_from_surface",
           "F7_H2_over_CH4_predicted", "F7_H2_over_CH4_read", "F7_H2_over_CH4_predicted_Nm3_CO2",
           "F7_H2O_over_CH4_predicted", "F7_H2O_over_CH4_read", "F7F5_T_from_V1_K", "F7F5_T_from_V2_K",
           "F3_K1_factor_implied_at_4m", "F3_K2_factor_implied_at_4m", "F3_T4_K",
           "F3_K1_factor_fig3comp_4m", "F3_K2_factor_fig3comp_4m", "F3_K1_factor_fig3comp_1112m",
           "F3_K2_factor_fig3comp_1112m", "F3_duty_W_axis_as_x",
           "F3_duty_W_axis_times_1pz", "F3_duty_W", "F3_duty_kW", "F3_x_exit", "F3_y_exit", "F3_x_4m", "F3_excess_kW_0.25", "F3_excess_kW_0.75", "F3_excess_kW_6",
           "F3_lambda_st_implied", "F3_K1_min", "F3_K1_max", "F3_K2_min", "F3_K2_max",
           "T2_closed_CO2_CH4", "T2_closed_H2O_CH4", "T2_closed_H2_CH4", "T2_closed_CO2_CH4_815",
           "T2_closed_H2O_CH4_815", "T2_closed_H2_CH4_815", "ring_active_fraction"):
    claims.value(n_, ALL[n_], rtol=TIGHT)
for n_ in ("F3_axis_offset", "F3_axis_offset_lo", "F3_axis_offset_hi"):
    claims.value(n_, ALL[n_], rtol=1e-4)
claims.bound("ring_av_lateral_identity_gap", abs(TAB["ring_av_ratio_lateral_only"] - 1), max=1e-12,
             basis="identity", structural=True, note="the l^2 terms cancel: a_v(ring, lateral) = a_v(slab)")
for n_ in ("C_robs_CH4_cut_over_full", "C_shell_outer_over_slab_CH4", "C_shell_inner_over_slab_CH4",
           "C_lateral_ring_over_slab_CH4", "C0_Eapp_observed_CH4_kJmol", "C0_Eapp_intrinsic_CH4_kJmol",
           "C0_Eapp_ratio", "C0_eta_CH4_ring", "R2_eta1_4m", "R2_eta3_4m", "R2_eta1_band_a1_min",
           "R2_eta1_band_a1_max", "R2_eta1_band_fresh_min", "R2_eta1_band_fresh_max",
           "R2_band_a1_min_minus_fig6", "R2_surface_H2_below_read", "R2_surface_H2O_below_read"):
    claims.value(n_, ALL[n_], rtol=PELLET)
for n_ in ("R2_fig7_H2_worst_bar", "R2_fig7_CH4_worst_bar"):
    claims.value(n_, ALL[n_], rtol=1e-4)
claims.bound("R2_fresh_low_gap_fig6", R2["R2_fresh_low_gap_fig6"], max=ERR6, basis="tolerance",
             note="largest of |eta1 - Fig. 6| and |eta3 - Fig. 6| at the lower end of the a = 2.246 band")
claims.exact("R2_fig7_inside", R2["R2_fig7_inside"])
claims.exact("R2_fig7_total", R2["R2_fig7_total"], structural=True, note="digitised points, a data count")
claims.value("R3_fig4_ratio_min", R3["R3_fig4_ratio_min"], rtol=1e-4,
             note="Fig. 4's r_CH4 over the page's a = 1 tube, smallest of four lengths")
for n_ in ("R3_x_minus_fig3_1112", "R3_T_minus_fig3_1112", "R3_V1_1112", "R3_V1_minus_fig5", "R3_r2_zero_m"):
    claims.value(n_, ALL[n_], rtol=1e-4)
for c_ in ("CH4_axis", "T_K"):
    for zone in ("le4", "gt4"):
        claims.exact(f"R3_{c_}_outside_{zone}", R3[f"R3_{c_}_outside_{zone}"])
        claims.exact(f"R3_{c_}_n_{zone}", R3[f"R3_{c_}_n_{zone}"], structural=True, note="digitised points")
for n_ in ("R4_flux_e_a", "R4_flux_e_Q", "R4_flux_ratio", "R4_flux_dx_inf", "R4_flux_heat_equiv_pct",
           "R4_Tw_e_a", "R4_Tw_e_Q", "R4_Tw_ratio", "R4_Tw_duty_double_change_pct", "R4_flux_low_ratio",
           "R4_Tw_low_ratio", "R4_Tw_low_duty_change_pct", "R4_sweep_max_ratio", "R4_Tw_sweep_max_ratio", "R4_flux_ratio_n100_gap",
           "R4_flux_heat_over_activity", "R4_Tw_heat_over_activity"):
    claims.value(n_, ALL[n_], rtol=DIFF)
claims.value("R4_flux_low_T", ALL["R4_flux_low_T"], rtol=TUBE)
claims.value("R4_low_T_max", ALL["R4_low_T_max"], rtol=TUBE, unit="K")
claims.value("U_TW", U_TW, rtol=1e-6, unit="W/(m2 K)")
claims.value("R4_act_rise_min", R4["R4_act_rise_min"], rtol=DIFF)   # smallest relative rise of e_Q/e_a per step in a
claims.count("R4_sweep_n_below", SW_RATIOS, 0.1, min_margin=0.1, above=False)
claims.count("R4_Tw_sweep_n_below", SW_TW_RATIOS, 0.1, min_margin=0.1, above=False)
claims.bound("V1_energy_invariant", V1["V1_energy_invariant"], max=1e-12, basis="identity")
claims.bound("thiele_eta_phi10_gap", TH["thiele_eta_phi10_gap"], max=1e-8, basis="theory")
claims.bound("thiele_eta_phi100_gap", TH["thiele_eta_phi100_gap"], max=1e-7, basis="theory")
claims.bound("thiele_order_phi10", TH["thiele_order_phi10"], min=1.9, max=2.1, basis="theory")
claims.bound("thiele_order_phi100", TH["thiele_order_phi100"], min=1.9, max=2.1, basis="theory")
claims.bound("V3_order_min", V3["V3_order_min"], min=-0.55, max=-0.45, basis="theory")
claims.bound("V3_order_max", V3["V3_order_max"], min=-0.55, max=-0.45, basis="theory")
claims.bound("V4_order_min", V4["V4_order_min"], min=0.9, max=1.1, basis="theory")
claims.bound("V4_order_max", V4["V4_order_max"], min=0.9, max=1.1, basis="theory")
claims.bound("V4_T1112_order_finest", V4["V4_T1112_order_finest"], min=0.9, max=1.3, basis="chosen",
             note="T at 11.12 m has a first-order error below 1e-3 K; its order approaches 1 from above")
claims.bound("V5_rate_gap", V5["V5_rate_gap"], max=1e-13, basis="identity")

for lit, n_ in (("232", "F3_duty_kW"), ("122", "R4_flux_heat_over_activity"), ("42", "R4_Tw_heat_over_activity")):
    claims.says(lit, n_)                       # the numbers of the opening

ROWS = [
    ("normal volume at 20 °C (24.055 m3/kmol)", [(table2_study, dict(molar_volume=24.055))]),
    ("CH4 entry of Table 2 read as 81.4", [(table2_study, dict(y_ch4_pct=81.4))]),
    ("steam/CH4 of 3.0 in the pellet state", [(r2_study, dict(base=replace(CASE, n0=np.array([1.0, 3.0, 0.122, 0.0, 0.056, 0.164]))))]),
    ("H2 in the feed 0.3 per CH4 in the pellet state", [(r2_study, dict(base=replace(CASE, n0=np.array([1.0, 3.358, 0.3, 0.0, 0.056, 0.164]))))]),
    ("rho_s read as skeletal density", [(table2_study, dict(rho_skeletal=True))]),
    ("first pore class of Table 1 dropped", [(table2_study, dict(drop_first_pore=True))]),
    ("active layer 3 mm", [(table2_study, dict(l_act=0.003))]),
    ("eps_B = 0.40", [(table2_study, dict(eps_B=0.40)), (r3_study, dict(case=replace(CASE, eps_B=0.40)))]),
    ("CO2/CH4 from the Nm3 feed", [(figure_study, dict(co2_nm3=True))]),
    ("Fig. 7 surface read at the 2e-5 m column", [(figure_study, dict(col="x_2e-5m"))]),
    ("T(4 m) read on the inner-skin curve", [(figure_study, dict(t_col="T_i_K"))]),
    ("Fig. 3's conversion axis read as x", [(figure_study, dict(reading="x")), (r3_study, dict(reading="x"))]),
    ("Fig. 5 read at 5 m for 4 m", [(figure_study, dict(f5_z=5.0))]),
    ("Fig. 5 read at 10 m for 11.1 m", [(figure_study, dict(f5_end=10.0))]),
    ("enthalpy without formation (reaction heat dropped)", [(figure_study, dict(sensible=True))]),
    ("ring factor omitted", [(pellet_c_study, dict(ring=1.0)), (c0_study, dict(ring=1.0)),
                             (r2_study, dict(ring=1.0))]),
    ("Knudsen diffusion off", [(pellet_c_study, dict(case=replace(CASE, knudsen=False))),
                               (r2_study, dict(base=replace(CASE, knudsen=False)))]),
    ("cut at 0.8 mm", [(pellet_c_study, dict(cut=0.8e-3))]),
    ("outer layer radius taken as d_pe", [(pellet_c_study, dict(outer_radius=P("d_pe")))]),
    ("inner layer radius taken as d_pi", [(pellet_c_study, dict(inner_radius=P("d_pi")))]),
    ("D_e frozen at 793.15 K", [(c0_study, dict(freeze_De=True))]),
    ("pellet at Fig. 3's T(4 m)", [(r2_study, dict(T=FIG["F3_T4_K"]))]),
    ("activity 1.225 in the base tube", [(r3_study, dict(case=replace(CASE, act=1.225)))]),
    ("T_w line 10 K higher in the calibration", [(calibrate_U, dict(dT=10.0))]),
    ("message at a = 0.01", [(r4_claims, dict(form="flux", a_base=0.01)),
                             (r4_claims, dict(form="Tw", a_base=0.01))]),
    ("low-activity case at a = 0.1", [(low_claims, dict(a_low=0.1))]),
    ("activity times 0.01 in every sweep", [(sweep_claims, dict(act_scale=0.01))]),
    ("eta forced to 1 (intrinsic rates, no pellet)", [(v3_study, dict(intrinsic=True))]),
    ("axial ladder with one level unscaled (300 for 400)", [(v4_study, dict(actual={400: 300}))]),
    ("slab ladder with one level unscaled (480 for 640)", [(thiele_study, dict(actual={640: 480}))]),
    ("K_H2O at T_ref 648 K", [(v5_study, dict(K_H2O_T=648.0)),
                              (c0_study, dict(case=replace(CASE, K_H2O_T=648.0)))]),
    ("zones split at 2 m instead of 4 m", [(r3_study, dict(z_split=2.0))]),
    ("heat by the exact integral, not the march's sum", [(v1_study, dict(exact_integral=True))]),
]
claims.define_rows([label for label, _ in ROWS])
BREAK, CRASH = [], []
for label, runs in ROWS:
    got = {}
    for fn, kw in runs:
        try:
            with np.errstate(all="ignore"):
                r = fn(**kw)
        except (RuntimeError, ValueError, FloatingPointError, AssertionError) as e:
            CRASH.append(f"{label}: {fn.__name__}: {type(e).__name__}: {str(e)[:120]}")
            continue
        got.update(r[0] if isinstance(r, tuple) else r)
    for name, x in got.items():
        if name in claims.metrics and not claims.metrics[name].get("structural"):
            if isinstance(x, (float, np.floating)) and not np.isfinite(x):
                continue
            BREAK.append((label, name, claims.breaks(label, name, x)))
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
show(pd.DataFrame([(r_, sum(cs), len(cs)) for r_, cs in by_row.items()],
                  columns=["injected defect", "claims failed", "claims recorded"]), "d31bt")
caught = {m_ for r_, m_, c_ in BREAK if c_}
open_ = sorted(k_ for k_ in claims.metrics if k_ not in caught and not claims.metrics[k_].get("structural"))
print(f"rows that crashed: {'; '.join(CRASH) or 'none'}")
print(f"{len(ROWS)} rows; {len(caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(open_) or 'none'}")

# %% [markdown]
# ### The finding

# %%
n_sw, n_tw = len(SW_RATIOS), len(SW_TW_RATIOS)
EB_LO, EB_HI = SWEEPS['eps_B = 0.40']['case'].eps_B, SWEEPS['eps_B = 0.60']['case'].eps_B
R4_max = max(R4["R4_flux_ratio"], R4["R4_Tw_ratio"], R4["R4_sweep_max_ratio"], R4["R4_Tw_sweep_max_ratio"])
verdict = ("confirmed" if R4_max <= 0.1
           else "refuted" if max(R4["R4_flux_ratio"], R4["R4_Tw_ratio"]) > 0.3 else "partly confirmed")
say(f"**Inside this page's rebuild of the paper's model (page choices A1 to A12: the activity, the "
    f"equilibrium constants and U are not the authors'), the part of S1 that names the heat as the main limit is "
    f"{verdict} by the criterion fixed before the runs.** The test changes the heat at a fixed feed and catalyst "
    f"mass, so it does not separate heat per kg of catalyst from heat per mol of feed. A sweep changes the "
    f"catalyst mass alone: with {100 * ((1 - EB_LO) / (1 - EB_HI) - 1):.0f} % more catalyst at the same feed and heat "
    f"(eps_B from {EB_HI:.2f} to {EB_LO:.2f}) x {'rises' if SW['eps_B = 0.40']['x'] > SW['eps_B = 0.60']['x'] else 'falls'} "
    f"from {SW['eps_B = 0.60']['x']:.4f} to {SW['eps_B = 0.40']['x']:.4f} (n_z = 100). So here, at a fixed feed, "
    f"x follows the heat and not the heat per kg of catalyst. "
    f"At the base (Fig. 3's duty "
    f"{Q_BASE / 1e3:.3f} kW, a = 1) under imposed flux, e_a = {R4['R4_flux_e_a']:.5f} and "
    f"e_Q = {R4['R4_flux_e_Q']:.4f}: ratio {R4['R4_flux_ratio']:.4f}. Under an imposed wall "
    f"temperature (U = {U_TW:.1f} W/(m² K)), e_a = {R4['R4_Tw_e_a']:.5f}, e_Q = {R4['R4_Tw_e_Q']:.4f}, "
    f"ratio {R4['R4_Tw_ratio']:.4f}; doubling the activity there raises the duty by "
    f"{R4['R4_Tw_duty_double_change_pct']:.2f} %. The tube values are Richardson-extrapolated from "
    f"n_z = 100 and 200; the one-level (n_z = 100) ratio differs from the extrapolated one by "
    f"{100 * R4['R4_flux_ratio_n100_gap']:.2f} % (relative), the grid error of the sweeps. Under imposed flux an "
    f"infinitely active catalyst adds {R4['R4_flux_dx_inf']:.4f} to x(11.12 m), worth {R4['R4_flux_heat_equiv_pct']:.2f} % "
    f"more heat. Over the robustness sweeps (n_z = 100) {R4['R4_sweep_n_below']} of {n_sw} ratios are below "
    f"0.1 under imposed flux (largest {R4['R4_sweep_max_ratio']:.4f}) and {R4['R4_Tw_sweep_n_below']} of "
    f"{n_tw} under imposed wall temperature (largest {R4['R4_Tw_sweep_max_ratio']:.4f}, the rate cut at "
    f"0.08 mm).\n\n"
    f"Why the wall-temperature form is the discriminating one: under a fixed flux every catalyst receives the "
    f"same heat, so the activity changes only its split between conversion and temperature. Under a fixed T_w it "
    f"also changes the heat taken up. At a = 0.01 both forms exceed the 0.1 criterion: {R4['R4_flux_low_ratio']:.3f} under "
    f"imposed flux (gas at {R4['R4_flux_low_T']:.0f} K at 11.12 m, and up to {R4['R4_low_T_max']:.0f} K in the runs behind "
    f"these two ratios; the H2 Shomate row is valid to 1000 K) and {R4['R4_Tw_low_ratio']:.3f} under fixed T_w, where the duty changes by "
    f"{R4['R4_Tw_low_duty_change_pct']:.1f} %. The confirmation therefore holds for the swept activities "
    f"(0.5 to 2.246), not for a catalyst a hundred times less active. In both forms the ratio of the "
    f"response to heat over the response to activity "
    f"{'rises' if R4['R4_act_rise_min'] > 0 else 'does not rise'} at every step up in the activity (0.5, 1, 1.225, 2, "
    f"2.246; smallest relative rise {100 * R4['R4_act_rise_min']:.1f} %, n_z = 100). "
    f"The pellet at the 4 m state gives eta1 = {R2['R2_eta1_4m']:.4f} at a = 1 with the rate active over "
    f"the whole layer, against Fig. 6's {F6_4[0]:.4f} ± {ERR6}. With a = 2.246 and the paper's cut at "
    f"{R2['R2_fresh_low_cut_mm']:.2f} mm at {R2['R2_fresh_low_T_K']:.2f} K it gives {R2['R2_eta1_band_fresh_min']:.4f}; the bands of R2 are "
    f"{R2['R2_eta1_band_a1_min']:.4f} to {R2['R2_eta1_band_a1_max']:.4f} at a = 1 and "
    f"{R2['R2_eta1_band_fresh_min']:.4f} to {R2['R2_eta1_band_fresh_max']:.4f} at a = 2.246. The comparison throughout is with the authors' "
    f"simulation, not with plant data, and it holds for this furnace and the swept heat range only.")

# %% [markdown]
# ## What pymrm adds
#
# Plain reuse, not an extension. The plug-flow tube is an initial-value problem with a
# stiff inlet layer, so it is marched in z; each implicit-Euler step is a nested solve: an
# outer `newton` on (x, y, T) whose residual calls an inner `newton` on the slab
# (`construct_grad`/`construct_div` on a grid graded to the surface, `NumJac` for the
# pointwise source), warm-started from the last converged step. `compute_boundary_values` gives
# the surface flux and the inner-face plateau, `find_roots` the sign change of r2 and
# `observed_orders` the ladders. An independent scipy route (Radau with a finite-difference
# slab) gives the check values: kinetics, diffusivities, the pellet at two states, the
# constant-flux tube of test case B with its elasticities, and the equilibrium tube. The
# ratios of the opening are not among them.
#
# ## Reuse
#
# `model.py` takes other constants for the Xu-Froment rate law through an object with C2.1's
# `constants` and `equilibrium` methods; another rate law needs a new `Case.rates`. `Pellet`
# solves a slab or a cylindrical shell of one active layer, `Tube` an imposed flux or wall
# temperature. `run_tube` (for a process pool) marches on this tube's nodes, heated to 11.12 m
# with the end at 12 m: for another length call `Tube.march` with nodes from
# `z_grid(n, nodes=...)`, four of them, with the end of heating as the third. `Tube` divides the
# rates by `ring_factor`, 1.071 for this ring: set it for another catalyst.
# Part I fitted the rate law to steam-reforming runs at 773 to 848 K and 3 to 15 bar, with
# H2/CH4 = 1.25, together with reverse shift and methanation runs at 573 to 673 K and 3 to
# 10 bar (its Table 1); Part II and this page use it up to about 1020 K at 26 to 29 bar. The feed must
# contain some hydrogen, because the rates divide by its partial pressure, and `Tube.march`
# raises a ValueError for a feed without it. Before reusing the
# numbers: the activity level and the equilibrium constants of Part II are not printed (A1, A2);
# the elasticities hold for this tube, this furnace shape and the swept heat range.

# %%
POOL.shutdown()
claims.report();

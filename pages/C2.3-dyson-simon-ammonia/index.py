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
# title: "Ammonia synthesis: what Dyson and Simon's pellet model decides"
# description: "Dyson and Simon (1968) print a Temkin-type rate law, a pellet diffusion model and a polynomial for its effectiveness factor. A pymrm solve of the printed pellet model shows where the polynomial agrees or fails on the tested map."
# categories: [sec:C, struct:S3, tier:T0, data:tier2, phase:gas-solid]
# date: 2026-12-07
# ---
#
# # Ammonia synthesis: what Dyson and Simon's printed pellet model decides
#
# **Catalog ID:** `C2.3` · **Structures:** `S3` (steady 1-D spherical pellet BVP) · **Tier:** T0
#
# **Dyson and Simon's (1968) polynomial for the effectiveness factor in ammonia synthesis agrees with their own pellet model at 20 to 40 % of equilibrium conversion, but is often too high near equilibrium at 730 K or below and too low at low conversion at 750 K or more.**
# The effectiveness factor is the mean reaction rate in the pellet divided by the rate at the conditions of the gas around it.
# This page solved four variants of the paper's pellet model (two readings of the gas compressibility, for which the paper gives no value, and two of its diffusivity formula) at 528 points (150, 225 and 300 atm, 650 to 800 K) and compared the polynomial (Eq 39) with the band they span.
# The polynomial fails (0.10 or more outside the band, or below 0 or above 1) at 69 points, 65 of them at 60 % of the equilibrium conversion or more and 730 K or below, where it lies above the band by 0.02 or more at 84 of 135 points and below it by that much at 0.
# At 750 K or more and 10 % of the equilibrium conversion or less its shortfall from the lowest of the four solutions exceeds 25 % at 19 of 36 points.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.3-dyson-simon-ammonia"  # equals the page directory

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
# Imports. pymrm contributes the pellet solve (B1.1's finite-volume Pellet: construct_grad, construct_div, NumJac,
# newton), find_roots for the equilibrium, T*, T0 and the eta roots, and observed_orders and residual_check; the
# rate law, Eq 39 and the near-equilibrium limit are closed forms (model.py, closed_form.py).
import importlib.util
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import NewtonBreakdown
from pymrm.checks import observed_orders, residual_check
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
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


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# **What the opening rests on.** The polynomial lies within 0.02 of the band at 342 of the 528 points of the map. The pellet is the paper's equivalent sphere of radius 2.85 mm.
# The failure rule is an absolute difference, so it hides large relative errors where the effectiveness factor is small: at 750 K or more and 10 % of the equilibrium conversion or less,
# the shortfall of the polynomial from the lowest of the four solutions exceeds 25 % at 19 of 36 points, and only 4 of them count as failures. Nothing here is compared with measured rates of pellets.
#
# This page models ammonia synthesis over iron catalyst at 150, 225 and 300 atm (the pressures of Table I; the abstract gives the rate expression for 150 to 300 atm) and 650 to 800 K (the range of this page's map, a page choice), using the paper's equivalent sphere for 6- to 10-mm particles. The rate law is fitted to the data of Nielsen, Kjaer and Hansen (1964).
# The effectiveness factor accounts for the effect of pore diffusion on the pellet reaction rate, and an industrial
# converter model needs it. Dyson and Simon printed a Temkin-type rate law fitted to laboratory data on
# fine catalyst (their Eqs 1 to 19), the equations of a diffusion-reaction model of a spherical pellet with mass
# transfer by Fick diffusion and bulk flow (Eqs 20 to 38), and a polynomial in temperature and conversion that
# summarises the effectiveness factor of that model at three pressures (Eq 39, Table I).
#
# **Source decision.** The paper read in full, from the page images, is D. C. Dyson and J. M. Simon,
# *Ind. Eng. Chem. Fundam.* **7**(4), 605-610 (1968), doi 10.1021/i160028a013. **The origin of the rate law,
# Temkin and Pyzhev (named in the abstract, which prints no year and no reference-list entry; the body cites "the simple Temkin (1950) expression"), was not
# consulted**, and the page says nothing about it or about a mechanism. The paper summarizes its calculated
# effectiveness factors in Eq 39 and Table I; the page compares that summary with individual values from its pellet solve.
#
# **The question** is therefore decided by the printed model itself: solve it independently and compare with Eq 39
# on a fixed map of the conversion-temperature plane, under four readings: $\delta$ of Eq 34, which the paper leaves without a value, taken as 1 or from Eqs 6 to 8, and Eq 37 as printed or with the inerts
# left out of its numerator. **The message the page tests is the one in the opening.** R1 rebuilds the rate law and the
# equilibrium, R2 the pellet, R3 compares Eq 39 with the solve, and R4 tests the two qualitative statements the
# paper prints about pressure and void fraction.

# %% [markdown]
# ## The published model
#
# Species 1 N$_2$, 2 H$_2$, 3 NH$_3$, 4 inerts; $T$ in K, $P$ in atm. Equation numbers are the paper's.
#
# | id | model | paper |
# |---|---|---|
# | E1 | $V_3 = 2k\,[K_a^2 a_1 (a_2^3/a_3^2)^\alpha - (a_3^2/a_2^3)^{1-\alpha}]$, $\alpha$ = 0.5 or 0.75, 0.5 preferred | Eq 1, p. 605 (a modified form of the Temkin (1950) expression) |
# | E2 | $\log_{10}K_a = -2.691122\log_{10}T - 5.519265\times10^{-5}T + 1.848863\times10^{-7}T^2 + 2001.6/T + 2.6899$ | Eq 2 (Gillespie and Beattie, 1930) |
# | E3 | $a_i = X_i\gamma_i P$ (Lewis-Randall, standard state 1 atm) with $\gamma_{1,2,3}$ from the correlations of Eqs 6 to 8 | Eqs 4 to 8, p. 606 (Eq 6: Cooper 1967 and Shaw and Wones 1964; Eqs 7 and 8: Cooper 1967 and Newton 1935) |
# | E7 | $k = 8.849\times10^{14}\exp(-40\,765/RT)$ kmol/(m$^3$ bed h), $R$ = 1.987 cal/(mol K); Eq 19 expands $V_3$ at $\alpha=0.5$ with prefactor 1.7698e15 | Eqs 18, 19, p. 607 |
# | E8 | $X_1, X_2, X_3$ at conversion $\eta$ of N$_2$ from the reference mixture (H$_2$/N$_2$ = 3, 12.7 % inerts) | Eqs 10 to 13 and reference mixture after Eq 39 |
# | E9 | pellet, $u = \ln(1 + X_3)$ on $\rho = r/R'$: $u'' + (2/\rho)u' = -\Lambda f(u)$, $\Lambda = 2R'^2/(C D_{3e})$, $u'(0) = 0$, $u(1) = \ln(1 + X_{3g})$ | Eqs 20 to 32, pp. 608-609 |
# | E10 | $X_j$ from $X_3$ by Eq 29 (bulk flow kept), $\nu = (-1, -3, 2)$ | Eq 29, p. 609 |
# | E11 | $\xi = 3(-u'(1))/(\Lambda f_s)$ | Eq 33 |
# | E12 | $C = P/(\delta R T)$, $R'$ = 2.85 mm, $D_{ie} = \theta D_i/2$, $\theta$ = 0.52, Eq 37 for $D_i^0$ with the binary diffusivities of Nielsen (1956), $D_i = D_i^0 (T/273)^{1.75}/P$, $\epsilon$ = 0.46 | Eqs 34 to 38, p. 609 |
# | E13 | $\xi = b_0 + b_1T + b_2\eta + b_3T^2 + b_4\eta^2 + b_5T^3 + b_6\eta^3$ at 150, 225 and 300 atm | Eq 39, p. 609, and Table I, p. 610 |
#
# The page's own closed forms: E15, the near-equilibrium limit of the effectiveness factor (the first-order sphere
# $3(\phi\coth\phi - 1)/\phi^2$ with the Temkin rate linearised at the equilibrium root); E17, a reading of $\delta$;
# E18, the exact change of variables onto B1.1's pellet. At low conversion (E16), the surface rate diverges as
# $1/X_{3g}$ and the map starts at $\eta/\eta_\mathrm{eq}$ = 0.05.
#
# **E18.** With $y = 1 - (u - u_s)/u_\mathrm{ref}$ and $u_\mathrm{ref} = u_\mathrm{eq} - u_s$ ($u_\mathrm{eq}$ the root of
# $f$ along Eq 29), $\nabla^2 y = \phi^2 R(y)$, $y(1) = 1$ with $R(y) = f(u_s + u_\mathrm{ref}(1-y))/f(u_s)$,
# $\phi^2 = \Lambda f_s/u_\mathrm{ref}$ and $\xi = 3y'(1)/\phi^2$: B1.1's `Pellet`. $y = 0$ is local equilibrium
# ($R(0) = 0$, $R$ increasing), so $y \in [0, 1]$ and $\xi < 1$. The substitution $X_3 = e^u - 1$ cancels the
# $(dX/dr)^2$ term of Eq 30, so the problem is conservative and pymrm's finite volumes apply directly.

# %% [markdown]
# ## Parameters and assumptions
#
# The constants of `model.CONSTANTS` that have a matching entry in `dyson-simon-1968-printed.csv` are compared against
# the printed strings within half a unit of the last printed digit; Table I coefficients are loaded from their own CSV.
# The printed-constants CSV records each entry's journal and PDF page. Units are pinned throughout: $T$ in K; $P$ in atm (the standard state of $a_i$ is 1 atm, so $a_i$ is a
# number); $V_3$ in **kmol NH$_3$/(m$^3$ bed h)** as printed (Figs 2 and 3 label lbmol/(ft$^3$ bed h), with
# 1 kmol/(m$^3$ h) = 0.0624279605761 lbmol/(ft$^3$ h)); $k$ of Eq 18 is on the same basis and uses the printed
# $R$ = 1.987, in cal/(mol K); $R'$ in mm (2.85, printed); $D_i^0$ in cm$^2$/s at 273 K (Eq 38 prints 273, not 273.15) and
# $D_{ie}$ in m$^2$/s; the pellet rate $f$ in mol/(m$^3$ pellet s). Eq 34 leaves the value and units of $R$ implicit. **The page uses
# $C = P/(\delta R T)$ with $P$ in Pa and $R$ = 8.314462618 J/(mol K)**.
#
# **Ambiguities and misprints, each stated as a reading, none repaired silently.**
#
# - **A1** one symbol $f$ on two bases. Eq 31 defines it per unit volume of pellet, Eq 33 divides $f(X_{ig}, T, P)$ by
#   $1 - \epsilon$ and so uses the bed-based rate $V_3/2$. The page's reading: pellet rate $V_3/(2(1-\epsilon))$, as p. 608
#   says ("dividing by $1 - \epsilon$").
# - **A2** $\delta$ (the compressibility factor of Eq 34) has no value or formula. Readings: **A2a** $\delta = 1$;
#   **A2b** $\delta$ from the paper's own Eqs 6 to 8 (E17).
# - **A3** Eq 37's numerator is $1 - X_{ig}$ (inerts included) while its sum runs over the three reacting species only,
#   and no inert diffusivity is printed. Readings: **A3a** as printed; **A3b** numerator without the inerts.
# - **A4** the paper gives no numerical temperature and conversion limits for Eq 39; the page's map domain (R3) is a page choice. The paper ties Eq 39 to 6- to 10-mm particles
#   (pp. 605, 610), to a reference mixture with a 3 to 1 H$_2$/N$_2$ ratio and 12.7 % inerts (p. 609) and to "the process conditions found in modern synthesis units" (p. 605). In its discussion of the rate,
#   Figure 2 (150 atm, inert-free) shows one plausible industrial trajectory, "so that one may observe the approximate region of the $\eta$, T plane which is of industrial importance" (p. 607).
#   The map is wider than that trajectory. On the trajectory itself, as digitised by page D3.2 and for the reference mixture, Eq 39 is within 0.02 of the band at 22 of 24 points and fails at 0 (The data, and the trajectory table in the results).
#   For other H$_2$/N$_2$ ratios the paper says that similar calculations gave other effectiveness factors, with a negligible over-all effect on the design of converters for industrial use (p. 610).
# - **A5** no rule is printed for pressures between the three rows of Table I; the page uses only 150, 225 and 300 atm.
# - **A6** the void-fraction sentence on p. 609 contradicts the paper's own Eq 33 (R4).
# - **A7** Eq 6's superscript decimals print like commas ("0,125", "15,980", "5,941") and are read as decimal points.
# - **M1** Eq 32's bracket prints $R^2/(C D_{ie})$ where the radius $R'$ (Eq 33) is meant; the dimension check decides.
#
# The paper's own statements that this page **does not check**: the centre mole-fraction sum "0.97 to 1.03"
# (needs an inert diffusivity, which is not printed), the Prater temperature difference (no thermal conductivity is printed; the heat of reaction follows from Eq 2, as page D3.2 derives it),
# the negligible overall effect of other H$_2$/N$_2$ ratios on industrial converter design, the $\alpha$ = 0.75 fit (its frequency factor is not printed as a number; Figure 1 (p. 606) prints the slope of the
# line, 44 125, and the line can be read there, which this page did not do) and Figure 4 (Nielsen's data are only plotted). The page does not compare with experiment.

# %%
# Test condition TC and the readings. TC: 225 atm, 700 K, conversion 0.15 of the reference mixture.
T_TC, P_TC, ETA_TC = 700.0, 225.0, 0.15
READINGS = {"A2a/A3a": ("one", "printed"), "A2b/A3a": ("lr", "printed"),
            "A2a/A3b": ("one", "no_inerts"), "A2b/A3b": ("lr", "no_inerts")}
RNAMES = list(READINGS)
PRESSURES = (150, 225, 300)
TEMPS = np.arange(650.0, 801.0, 10.0)
FRACS = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])      # eta / eta_eq (map domain)
REGIONS = {"low": FRACS <= 0.1, "mid": (FRACS >= 0.2) & (FRACS <= 0.4), "high": FRACS >= 0.5}
AGREE_TOL, FAIL_TOL = 0.02, 0.10                                                    # fixed in the plan, which already held a planning run of this map
print(f"map: {len(PRESSURES)} pressures x {len(TEMPS)} temperatures x {len(FRACS)} conversions = "
      f"{len(PRESSURES) * len(TEMPS) * len(FRACS)} points, {len(READINGS)} readings")

# %% [markdown]
# ## The data
#
# Two datasets, both extracted from the page images of the paper by the planning step (no figure is digitised and
# no page image is reproduced; sidecars hold the provenance): `dyson-simon-1968-printed.csv` (every constant the page
# types, as printed, with its journal page) and `dyson-simon-1968-table1.csv` (Table I). Both are read as strings for
# every half-unit comparison.
#
# A third file is not this page's: `dyson-simon-1968-fig2-trajectory.csv` belongs to page D3.2 and is loaded from it with
# `load_data(..., page="D3.2-dyson-simon-ammonia-converter")`. What D3.2 says about its rows: they are the eight stroke ends of the four bold
# segments of Figure 2's "plausible cold shot trajectory", read by eye on gridded 300 dpi crops, with the reading error printed below and ill-defined stroke ends;
# they are for orientation only, because the paper prints none of the trajectory's conditions (feed, inerts, inlet ammonia, quench temperature, bed sizes)
# and the contours it is drawn on are for a stoichiometric inert-free mixture; no claim of D3.2 rests on them. None of that is changed here. This page uses the rows
# only to place six points on each bold segment (linear between the stroke ends, a choice of this page) and evaluates them at 150 atm for the reference
# mixture, to which the paper ties Eq 39 (p. 609); the paper's contours are for the inert-free mixture, so this is a reading of the figure, not a reproduction of its conditions.
#
# `check_values.csv` holds 90 independent check values computed from the paper's equations by a separate script
# (numpy and scipy; no pymrm, no page code): the closed forms with a second transcription, the pellet by shooting and
# by `solve_bvp`, and the roots of Eq 39 by `numpy.roots`. The page's functions reproduce every row before the first
# claim is made.

# %%
TABLE = load_data("dyson-simon-1968-table1.csv", page=PAGE)
TABLE_STR = load_data("dyson-simon-1968-table1.csv", page=PAGE, dtype=str)
PRINTED = load_data("dyson-simon-1968-printed.csv", page=PAGE, dtype=str, keep_default_na=False)
TRAJ_PAGE = "D3.2-dyson-simon-ammonia-converter"                 # the page that digitised Figure 2's trajectory
TRAJ = load_data("dyson-simon-1968-fig2-trajectory.csv", page=TRAJ_PAGE)
for f_ in ("dyson-simon-1968-printed.csv", "dyson-simon-1968-table1.csv", "check_values.csv"):
    print(cite_data(load_meta(f_, page=PAGE)))
print(f"{len(PRINTED)} printed items, Table I rows at {list(TABLE.pressure_atm)} atm")

# the check values: every row, by the page's own functions, before any claim
CHECK_ROWS = cf.check_rows(TABLE, TABLE_STR)
CHECK_DEV = assert_check_values(CHECK_ROWS, page=PAGE)

# %% [markdown]
# ## PyMRM implementation
#
# `model.pellet_problem` assembles the printed pellet (Eqs 22 to 38) and its mapping E18; `model.effectiveness_pellet`
# solves it with B1.1's `Pellet("sphere", n_r)` and the instance it is given (this page's `model.py` does not
# import B1.1: the instance is passed in, loaded below with the `page_module` helper). `Pellet` assembles the constant
# operators once (`construct_grad` with the outward-normal Neumann centre and Dirichlet surface,
# `construct_div` with `nu = 2` for the sphere, `NumJac` on shape `(n_r, 1)`) and `solve_nonlinear` runs `newton`;
# `effectiveness_pellet` raises unless `newton` reports success. The normal solve logs and re-raises
# `NewtonBreakdown`. The rate in $y$ is pointwise, so its Jacobian is diagonal and the Laplacian enters analytically.
# The surface flux (hence $\xi$) is read from the face with `Pellet.eta_from`, not from the last cell. `find_roots`
# gives the equilibrium conversion, $u_\mathrm{eq}$, $T^*$, $T_0$ and the $\eta$ roots (exactly one root or an error);
# `observed_orders` and `residual_check` do the validation. Rate law, Eq 39 and E15 are numpy closed forms.

# %%
B11 = page_module("B1.1-thiele-weisz-hicks")
PELLETS = {}
FAILS = []


def pellet(n):
    """One B1.1 Pellet per grid, assembled once."""
    if n not in PELLETS:
        PELLETS[n] = B11.Pellet("sphere", n_r=n)
    return PELLETS[n]


def xi_fv(setup, n, y_init=None, **kw):
    """Finite-volume effectiveness factor of a mapped pellet on n cells, newton success checked."""
    try:
        xi, y, _ = M.effectiveness_pellet(setup.T_K, setup.P_atm, None, pellet=pellet(n), setup=setup, y_init=y_init, **kw)
    except (NewtonBreakdown, RuntimeError, ValueError) as e_:
        FAILS.append((setup.T_K, setup.P_atm, n, type(e_).__name__, str(e_)[:80]))
        raise
    if not 0.0 < xi < 1.0:
        FAILS.append((setup.T_K, setup.P_atm, n, "xi outside (0, 1)", xi))
        raise RuntimeError(f"xi = {xi}")
    return xi, y


def setup_for(T, P, eta, reading, const=None, **kw):
    """The mapped pellet for one reading of delta (A2) and of Eq 37 (A3)."""
    delta_kind, eq37 = reading
    delta = 1.0
    if delta_kind == "lr":
        delta = M.compressibility_lr(T, P, M.mole_fractions(eta), const)
    return M.pellet_problem(T, P, eta, delta=delta, eq37=eq37, const=const, **kw)


def xi_tc(reading=READINGS["A2a/A3a"], const=None, ns=(800, 1600), T=T_TC, P=P_TC, eta=ETA_TC, **kw):
    """Richardson-extrapolated xi at one condition (second order) from two grids."""
    s = setup_for(T, P, eta, reading, const, **kw)
    a, b = xi_fv(s, ns[0])[0], xi_fv(s, ns[1])[0]
    return b + (b - a) / 3.0


XI_TC_SHOOT = CHECK_ROWS["R2_xi_TC"]
XI_TC_FV = xi_tc()
print(f"xi at TC: finite volume (Richardson of 800 and 1600 cells) {XI_TC_FV:.9f}, shooting {XI_TC_SHOOT:.9f}")

# %% [markdown]
# ## Results
#
# ### R1. Rate law and equilibrium
#
# At TC the rate law of Eq 1 gives the rate below; the factored form $V_3 = 2k\,(a_3^2/a_2^3)^{1-\alpha}(K_a^2/Q - 1)$,
# $Q = a_3^2/(a_1 a_2^3)$, is exact: $V_3$ vanishes at $Q = K_a^2$, a first-order zero in $K_a^2/Q - 1$ at
# equilibrium with positive activities. At zero ammonia $V_3 \sim a_3^{-2\alpha}$, so the reciprocal rate tends to
# zero in the conversion integral. $\alpha$ is **chosen, not fitted**: the paper compares $\alpha$ = 0.5 and 0.75
# (p. 605) and prefers 0.5 (p. 607). This page checks rate-law identities at both values without fitting $\alpha$.

# %%
def r1_values(const=None, factored_exponent_alpha=None, limit_exponent_alpha=None):
    out = {}
    x1, x2, x3 = M.mole_fractions(ETA_TC)
    V = float(M.rate_nh3(T_TC, P_TC, x1, x2, x3, const=const))
    out["r1_V3_TC_kmol_m3bed_h"] = V
    out["r1_V3_eq19_gap"] = abs(cf.v3_eq19(T_TC, P_TC, x1, x2, x3, const) / V - 1.0)
    out["r1_eta_eq_TC"] = M.equilibrium_conversion(T_TC, P_TC, const=const)
    ideal = dict(M.CONSTANTS if const is None else const, ideal_gas=True)
    out["r1_eta_eq_fugacity_shift"] = (out["r1_eta_eq_TC"] - M.equilibrium_conversion(T_TC, P_TC, const=ideal))
    out["r1_eta_eq_route_gap"] = abs(out["r1_eta_eq_TC"] - cf.eta_eq_log_form(T_TC, P_TC))
    gaps, lim = [], []
    g1, g2, g3 = (float(g) for g in M.fugacity_coefficients(T_TC, P_TC, const))
    a1, a2, a3 = x1 * g1 * P_TC, x2 * g2 * P_TC, x3 * g3 * P_TC
    K = float(M.ka_gillespie_beattie(T_TC, const))
    for alpha in (0.5, 0.75):
        e_ = alpha if factored_exponent_alpha is None else factored_exponent_alpha
        Vf = 2 * float(M.k_reverse(T_TC, const)) * (a3**2 / a2**3) ** (1 - e_) * (K**2 / (a3**2 / (a1 * a2**3)) - 1)
        gaps.append(abs(Vf / float(M.rate_nh3(T_TC, P_TC, x1, x2, x3, alpha=alpha, const=const)) - 1.0))
        el = alpha if limit_exponent_alpha is None else limit_exponent_alpha
        v_small = float(M.rate_nh3(T_TC, P_TC, x1, x2, 1e-9, alpha=alpha, const=const)) * 1e-9 ** (2 * el)
        limit = 2 * float(M.k_reverse(T_TC, const)) * K**2 * a1 * a2 ** (3 * alpha) / (g3 * P_TC) ** (2 * alpha)
        lim.append(abs(v_small / limit - 1.0))
    out["r1_factored_form_gap"] = max(gaps)
    out["r1_zero_nh3_limit_gap"] = max(lim)
    return out


R1 = r1_values()
eta_eq_P = {P: M.equilibrium_conversion(T_TC, float(P)) for P in PRESSURES}
say("At TC (225 atm, 700 K, $\\eta$ = <<eta:.2f>>) $V_3$ = <<v:.3f>> kmol/(m$^3$ bed h) = <<vl:.4f>> lbmol/(ft$^3$ h); "
    "Eq 19 transcribed apart gives the same to <<g19:.1e>> (relative). The equilibrium conversion of the reference mixture is "
    "<<e1:.4f>>, <<e2:.4f>> and <<e3:.4f>> at 150, 225 and 300 atm; with $\\gamma_i$ = 1 at 225 atm it would be <<eid:.4f>>, "
    "so the fugacity correction moves it by <<sh:.4f>>. The root of $V_3$ and the root of the logarithmic form agree to "
    "<<rg:.1e>>; the factored form to <<fg:.1e>> and the zero-ammonia limit to <<zg:.1e>> (at $\\alpha$ = 0.5 and 0.75, an identity "
    "check of the rate law, not a claim about $\\alpha$).",
    eta=ETA_TC, v=R1["r1_V3_TC_kmol_m3bed_h"], vl=R1["r1_V3_TC_kmol_m3bed_h"] / M.KMOL_M3_PER_LBMOL_FT3,
    g19=R1["r1_V3_eq19_gap"], e1=eta_eq_P[150], e2=eta_eq_P[225], e3=eta_eq_P[300],
    eid=R1["r1_eta_eq_TC"] - R1["r1_eta_eq_fugacity_shift"], sh=R1["r1_eta_eq_fugacity_shift"],
    rg=R1["r1_eta_eq_route_gap"], fg=R1["r1_factored_form_gap"], zg=R1["r1_zero_nh3_limit_gap"])

# %%
# Rate contours in the units of Figures 2 and 3 (stoichiometric inert-free feed, 150 and 300 atm): orientation only.
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
Tg, Eg = np.meshgrid(np.linspace(640.0, 850.0, 120), np.linspace(0.01, 0.95, 120))
for ax, P in zip(axs, (150.0, 300.0)):
    X1, X2, X3 = M.mole_fractions(Eg, M.STOICH_FEED)
    V = M.rate_nh3(Tg, P, X1, X2, X3) / M.KMOL_M3_PER_LBMOL_FT3
    cs = ax.contour(Tg, Eg, V, levels=[0.0, 0.01, 0.1, 0.5, 1, 3, 10], colors="C0", linewidths=1)
    ax.clabel(cs, fmt="%g", fontsize=7)
    ax.set(xlabel="T / K", title=f"{P:.0f} atm, stoichiometric, inert-free", ylim=(0, 0.95))
axs[0].set_ylabel("conversion of N$_2$")
fig.suptitle("Computed $V_3$ in lbmol/(ft$^3$ bed h) (contours; the 0 contour is the equilibrium line)", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R2. The pellet rebuilt
#
# The effectiveness factor at TC by three routes: the finite-volume solve (Richardson of two grids), shooting from the
# centre (DOP853), and `solve_bvp`; then the profile, the grid ladder, the closed form near equilibrium, the
# reading band and the effect of bulk flow. **Eqs 33 and 32 are used in E9's conservative form; M1 is read as R'.**

# %%
PP_TC = M.pellet_problem(T_TC, P_TC, ETA_TC)
XI_TC_BVP = cf.xi_bvp(PP_TC)
XI_TC_SHOOT2 = cf.xi_shooting(PP_TC, rtol=1e-11, rho0=1e-3)
x3_local_eq = float(np.expm1(PP_TC.u_eq))
say("$\\xi$ at TC: finite volume <<a:.9f>>, shooting <<b:.9f>>, `solve_bvp` <<c:.9f>> (second shooting at another tolerance and series start "
    "<<d:.9f>>). The bulk mole fraction of NH$_3$ is <<x3g:.5f>>, local equilibrium at the surface conditions would sit at <<x3e:.4f>>; "
    "$\\Lambda$ = <<lam:.4e>> m$^3$ s/mol, $C$ = <<c_:.2f>> mol/m$^3$, $f_s$ = <<fs:.3f>> mol/(m$^3$ pellet s), $\\phi^2$ = <<p2:.4f>>.",
    a=XI_TC_FV, b=XI_TC_SHOOT, c=XI_TC_BVP, d=XI_TC_SHOOT2, x3g=PP_TC.xg[2], x3e=x3_local_eq, lam=PP_TC.Lam, c_=PP_TC.C_mol_m3,
    fs=PP_TC.f_s, p2=PP_TC.phi2)

# %%
# Grid ladder at TC: 25 x 2^k cells, observed orders from successive differences, Richardson, sensitivity to Newton settings.
LADDER_NS = [25 * 2**k for k in range(7)]


def ladder(const=None, face_read=False, comp_kw=None, comp_n=None, ref_kw=None):
    s = M.pellet_problem(T_TC, P_TC, ETA_TC, const=const)

    def solve(n):
        xi, y = xi_fv(s, n)
        return xi / float(s.rate_y(y[-1])) if face_read else xi          # face_read: surface rate at the last cell centre
    res = observed_orders(solve, LADDER_NS)
    out = {"orders": np.asarray(res["orders"]), "values": np.asarray(res["values"])}
    o3 = out["orders"][-3:]
    out["r2_order_min"], out["r2_order_max"] = float(o3.min()), float(o3.max())
    ref = XI_TC_SHOOT if ref_kw is None else cf.xi_shooting(M.pellet_problem(T_TC, P_TC, ETA_TC, **ref_kw))
    out["r2_ladder_gap_over_err"] = abs(res["extrapolated"] - ref) / res["error_estimate"]
    out["r2_ladder_extrapolated"] = float(res["extrapolated"])
    finest = abs(res["values"][-1] - res["values"][-2])
    kw = dict(tol=1e-12, stagnation=True) if comp_kw is None else comp_kw
    xi_c, _ = xi_fv(s, LADDER_NS[-1] if comp_n is None else comp_n, **kw)
    out["r2_roundoff_over_finest"] = abs(xi_c - res["values"][-1]) / finest
    out["finest_difference"] = float(finest)
    out["error_estimate"] = float(res["error_estimate"])
    return out, s


LAD, S_LAD = ladder()
_pel = pellet(LADDER_NS[-1])
_phi = float(np.sqrt(S_LAD.phi2))
_y, _, _res = _pel.solve_nonlinear(_phi, S_LAD.rate_y)
RC = residual_check(lambda y: _pel.residual(y, _phi, S_LAD.rate_y), _res.x)
print("cells      " + "  ".join(f"{n:10d}" for n in LADDER_NS))
print("xi         " + "  ".join(f"{v:.8f}" for v in LAD["values"]))
print("orders     " + "  " * 6 + "  ".join(f"{o:10.4f}" for o in LAD["orders"]))
say("The three finest observed orders are <<o1:.4f>>, <<o2:.4f>> and <<o3:.4f>> (window [1.95, 2.05] fixed before the run). The Richardson "
    "value is <<g:.1e>> from shooting, <<ge:.1e>> error estimates (<<ee:.1e>>); the finest difference is <<fd:.2e>>. At 1600 cells, "
    "changing the Newton settings (`tol` 1e-12 with `stagnation=True` against the default 1e-11) changes $\\xi$ by <<rc:.1e>> of the finest grid difference. `residual_check` at "
    "1600 cells: backward error <<be:.1e>> (ok = <<ok>>).",
    o1=LAD["orders"][-3], o2=LAD["orders"][-2], o3=LAD["orders"][-1], g=abs(LAD["r2_ladder_extrapolated"] - XI_TC_SHOOT),
    ge=LAD["r2_ladder_gap_over_err"], ee=LAD["error_estimate"], fd=LAD["finest_difference"], rc=LAD["r2_roundoff_over_finest"],
    be=RC["backward_error"], ok=RC["ok"])

# %%
# xi at TC for the readings, the void fraction and bulk flow; the profile.
XI_READ = {k: xi_tc(v) for k, v in READINGS.items()}
BAND_TC = (min(XI_READ.values()), max(XI_READ.values()))
XI39_TC = float(M.effectiveness_eq39(T_TC, ETA_TC, P_TC, TABLE))


def tc_values(const=None, table=TABLE, bulk_both=False):
    out = {}
    out["r2_xi_TC"] = xi_tc(const=const)
    out["r2_xi_TC_eps040"] = xi_tc(const=const, eps=0.40)
    out["r2_xi_TC_eps052"] = xi_tc(const=const, eps=0.52)
    vals = [xi_tc(v, const) for v in READINGS.values()]
    out["r2_band_low"], out["r2_band_high"] = min(vals), max(vals)
    x39 = float(M.effectiveness_eq39(T_TC, ETA_TC, P_TC, table))
    out["r2_xi39_inside_band"] = bool(min(vals) <= x39 <= max(vals))
    out["r2_xi39_inside_band__margin"] = float(min(x39 - min(vals), max(vals) - x39) if out["r2_xi39_inside_band"]
                                               else max(min(vals) - x39, x39 - max(vals)))
    nb = xi_tc(const=const, bulk_flow=False)
    out["r2_bulk_flow_effect"] = (xi_tc(const=const, bulk_flow=not bulk_both) - nb)
    for P in (150, 300):
        out[f"r4_xi_TC_P{P}"] = xi_tc(const=const, P=float(P))
    return out


TC_BASE = tc_values()
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
n_ = 400
s_ = M.pellet_problem(T_TC, P_TC, ETA_TC)
_, y_ = xi_fv(s_, n_)
rho = pellet(n_).r_c
x3_prof = np.expm1(s_.u_of_y(y_))
axs[0].plot(rho, x3_prof, label="finite volume (400 cells)")
axs[0].axhline(s_.xg[2], color="C3", ls=":", label="bulk $X_3$")
axs[0].axhline(x3_local_eq, color="C2", ls="--", label="local equilibrium")
axs[0].set(xlabel="$r/R'$", ylabel="NH$_3$ mole fraction", title="Profile at TC")
axs[0].legend(fontsize=8)
axs[1].loglog(LADDER_NS[:-1], np.abs(np.diff(LAD["values"])), "o-", label="successive differences")
axs[1].loglog(LADDER_NS[:-1], np.abs(np.diff(LAD["values"]))[0] * (LADDER_NS[0] / np.array(LADDER_NS[:-1])) ** 2, "k--",
              label="slope $-2$")
axs[1].set(xlabel="cells", ylabel="$|\\xi_{2n} - \\xi_n|$", title="Grid ladder at TC")
axs[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
say("**The four readings of $\\delta$ and Eq 37** (TC): A2a/A3a <<a:.6f>>, A2b/A3a <<b:.6f>>, A2a/A3b <<c:.6f>>, A2b/A3b <<d:.6f>>, a band "
    "[<<lo:.6f>>, <<hi:.6f>>] of width <<w:.4f>>, with Eq 39 (<<x39:.6f>>) inside. At $\\epsilon$ = 0.40, 0.46, 0.52 the solve gives "
    "<<e1:.6f>>, <<e2:.6f>> and <<e3:.6f>> (A1; see R4). **Bulk flow**, the methodological point of the paper's Eq 29: without it "
    "$\\xi$ is <<nb:.6f>>, <<eff:.4f>> lower ( <<pc:.2f>> %).",
    a=XI_READ["A2a/A3a"], b=XI_READ["A2b/A3a"], c=XI_READ["A2a/A3b"], d=XI_READ["A2b/A3b"], lo=BAND_TC[0], hi=BAND_TC[1],
    w=BAND_TC[1] - BAND_TC[0], x39=XI39_TC, e1=TC_BASE["r2_xi_TC_eps040"], e2=TC_BASE["r2_xi_TC"], e3=TC_BASE["r2_xi_TC_eps052"],
    nb=xi_tc(bulk_flow=False), eff=TC_BASE["r2_bulk_flow_effect"], pc=100 * TC_BASE["r2_bulk_flow_effect"] / TC_BASE["r2_xi_TC"])

# %% [markdown]
# **Independence of the mapping.** $\xi$ must not depend on the choice of $u_\mathrm{ref}$ in E18 (any other positive
# reference gives the same problem in other variables); a solve with $u_\mathrm{ref} = u_s$ is compared with the default.

# %%
def uref_gap(phi2_from_default=False):
    s = M.pellet_problem(T_TC, P_TC, ETA_TC)
    s2 = replace(s, u_eq=2.0 * s.u_s)
    s2.composition = s.composition
    pel = pellet(400)
    phi2 = s.phi2 if phi2_from_default else s2.phi2        # the defect: phi^2 from the other reference
    y, xi2, res = pel.solve_nonlinear(float(np.sqrt(phi2)), s2.rate_y)
    if not res.success:
        raise RuntimeError("newton failed in the u_ref test")
    return abs(xi2 / xi_fv(s, 400)[0] - 1.0)


UREF_GAP = uref_gap()
print(f"xi with u_ref = u_s against the default mapping: relative gap {UREF_GAP:.1e}")

# %% [markdown]
# ### R3. Eq 39 against the solve
#
# **The map** (fixed in the plan, which already held a planning run of this map, with page-selected temperature and conversion limits): $T$ = 650 to 800 K in steps of
# 10 K (Figure 1's kinetic data span about 645 to 772 K, Figure 2's plotted trajectory stays below 1000 °F, about 810 K, as read from the figure), $\eta/\eta_\mathrm{eq}$ in
# {0.05, 0.1, 0.2, ..., 0.9, 0.95} of the equilibrium conversion of the reference mixture, $P$ in {150, 225, 300} atm: 528 points
# times four readings, each solved at 400 and 800 cells and Richardson-extrapolated (second order, ratio 2). **The band** is
# $B = [\min, \max]$ of the extrapolated $\xi$ over the four readings; dist is the distance of Eq 39 from $B$ (0 inside).
# **Rule, fixed in the plan, which already held a planning run of this map: AGREE if dist $\le$ 0.02; FAIL if dist $\ge$ 0.10, or Eq 39 > 1, or Eq 39 < 0; otherwise MARGINAL**
# (a point that satisfies both is counted FAIL, and the page prints how many). A point whose margin to the threshold that decides it
# is below ten grid-error estimates is "undecided" and counted in neither class.

# %%
def run_map(ns=(400, 800), const=None, cache=None):
    """The 528-point map under the four readings; returns xi at every grid and the equilibrium conversions."""
    out = {"xi": np.zeros((len(READINGS), len(ns), len(PRESSURES), len(TEMPS), len(FRACS))),
           "eta": np.zeros((len(PRESSURES), len(TEMPS), len(FRACS))), "ee": np.zeros((len(PRESSURES), len(TEMPS))), "ns": ns}
    for ip, P in enumerate(PRESSURES):
        for it, T in enumerate(TEMPS):
            out["ee"][ip, it] = M.equilibrium_conversion(T, float(P), const=const)
            out["eta"][ip, it] = FRACS * out["ee"][ip, it]
    for ir, rd in enumerate(READINGS.values()):
        for ip, P in enumerate(PRESSURES):
            for it, T in enumerate(TEMPS):
                y_prev = {n: None for n in ns}
                for ie, eta in enumerate(out["eta"][ip, it]):
                    s = setup_for(T, float(P), eta, rd, const)
                    for ig, n in enumerate(ns):
                        xi, y_prev[n] = xi_fv(s, n, y_init=y_prev[n])
                        out["xi"][ir, ig, ip, it, ie] = xi
    return out


def classify(MAPR, table=TABLE, readings=None, range_rule=True, agree_tol=None, fail_tol=None):
    """Band, distance and class (0 AGREE, 1 MARGINAL, 2 FAIL) of Eq 39 at every map point, with margins."""
    at_ = AGREE_TOL if agree_tol is None else agree_tol
    ft_ = FAIL_TOL if fail_tol is None else fail_tol
    xi = MAPR["xi"] if readings is None else MAPR["xi"][list(readings)]
    a, b = xi[:, 0], xi[:, 1]
    xr = b + (b - a) / 3.0                                   # Richardson, second order
    est = (np.abs(b - a) / 3.0).max(axis=0)                  # grid error estimate of the band at each point
    lo, hi = xr.min(axis=0), xr.max(axis=0)
    x39 = np.zeros_like(lo)
    for ip, P in enumerate(PRESSURES):
        for it, T in enumerate(TEMPS):
            x39[ip, it] = M.effectiveness_eq39(T, MAPR["eta"][ip, it], P, table)
    dist = np.maximum(np.maximum(lo - x39, x39 - hi), 0.0)
    rng = ((x39 > 1.0) | (x39 < 0.0)) & range_rule
    fail = (dist >= ft_) | rng
    agree = (dist <= at_) & ~fail
    cls = np.where(fail, 2, np.where(agree, 0, 1))
    m_fail = np.maximum(np.maximum(dist - ft_, x39 - 1.0), -x39)
    m_agree = np.minimum(np.minimum(at_ - dist, 1.0 - x39), x39)
    m_marg = np.minimum(np.minimum(dist - at_, ft_ - dist), np.minimum(1.0 - x39, x39))
    margin = np.where(cls == 2, m_fail, np.where(cls == 0, m_agree, m_marg))
    both = ((dist >= ft_) | rng) & (dist <= at_)
    undecided = margin < 10.0 * est
    return dict(xr=xr, est=est, lo=lo, hi=hi, x39=x39, dist=dist, cls=cls, margin=margin, undecided=undecided,
                both=both, agree_tol=at_, fail_tol=ft_, xi=xi, eta=MAPR["eta"], ee=MAPR["ee"])


def margin_over_est(CL):
    """Smallest margin to the deciding threshold divided by the point's own grid estimate, over all map points (the undecided
    rule needs 10; counting every point makes the bound a check, not a restatement of the rule): overall and per class."""
    ok = np.ones_like(CL["undecided"])
    ratio = CL["margin"] / CL["est"]
    out = {"all": float(ratio[ok].min())}
    for code, name in ((0, "AGREE"), (1, "MARGINAL"), (2, "FAIL")):
        sel = ok & (CL["cls"] == code)
        out[name] = float(ratio[sel].min()) if sel.any() else float("inf")
    return out


# Definitions of the regions the prose names; each is a structural claim (a choice of the page, no row can move it).
MAPDEF = {"r3_map_T_lo": float(TEMPS[0]), "r3_map_T_hi": float(TEMPS[-1]), "r3_map_points": len(PRESSURES) * TEMPS.size * FRACS.size,
          "r3_mid_pct_lo": 20, "r3_mid_pct_hi": 40, "r3_near_T_max": 730.0, "r3_near_pct_min": 60, "r3_hot_T_min": 750.0,
          "r3_hot_pct_max": 10, "r3_below_band_pct": 25}
HOT = np.outer(TEMPS >= MAPDEF["r3_hot_T_min"], FRACS <= MAPDEF["r3_hot_pct_max"] / 100.0)        # hot and at low conversion
NEAR = np.outer(TEMPS <= MAPDEF["r3_near_T_max"], FRACS >= MAPDEF["r3_near_pct_min"] / 100.0)     # near equilibrium, 730 K or below
PRINTED_READINGS = [i_ for i_, rd_ in enumerate(READINGS.values()) if rd_[1] == "printed"]   # Eq 37 as printed (A3a), both readings of delta


def corner_counts(CL, ip):
    """FAIL points of one pressure: near equilibrium (T <= 730 K, eta/eta_eq >= 0.6), hot at low conversion (T >= 750 K, <= 0.1), other."""
    fail = (CL["cls"][ip] == 2) & ~CL["undecided"][ip]
    return int((fail & NEAR).sum()), int((fail & HOT).sum()), int((fail & ~NEAR & ~HOT).sum())


def count_claims(CL):
    """Counts per pressure and region, each with its smallest margin; undecided points in neither class."""
    out = {}
    for ip, P in enumerate(PRESSURES):
        for rn, mask in REGIONS.items():
            c = CL["cls"][ip][:, mask]
            u = CL["undecided"][ip][:, mask]
            mg = CL["margin"][ip][:, mask]
            for cname, code in (("agree", 0), ("fail", 2)):
                sel = (c == code) & ~u
                out[f"r3_{cname}_P{P}_{rn}"] = int(sel.sum())
                out[f"r3_{cname}_P{P}_{rn}__margin"] = float(mg[sel].min()) if sel.any() else float("inf")
            out[f"r3_total_P{P}_{rn}"] = int(c.size)
            out[f"r3_undecided_P{P}_{rn}"] = int(u.sum())
    cc = np.array([corner_counts(CL, ip) for ip in range(len(PRESSURES))]).sum(axis=0)
    out["r3_fail_cold_near_eq_total"], out["r3_fail_hot_low_total"], out["r3_fail_elsewhere_total"] = (int(v) for v in cc)
    for ip, P in enumerate(PRESSURES):
        for cname, code in (("agree", 0), ("fail", 2)):
            sel = (CL["cls"][ip] == code) & ~CL["undecided"][ip]
            out[f"r3_{cname}_P{P}"] = int(sel.sum())
            out[f"r3_{cname}_P{P}__margin"] = float(CL["margin"][ip][sel].min()) if sel.any() else float("inf")
    live = ~CL["undecided"]
    fail = (CL["cls"] == 2) & live
    out["r3_agree_total"] = int(((CL["cls"] == 0) & live).sum())
    out["r3_fail_total"] = int(fail.sum())
    out["r3_fail_near_eq_total"] = int((fail & NEAR[None]).sum())
    out["r3_fail_by_distance_total"] = int((fail & (CL["dist"] >= CL["fail_tol"])).sum())
    hot = np.broadcast_to(HOT[None], CL["cls"].shape)
    frac = MAPDEF["r3_below_band_pct"] / 100.0
    low = CL["x39"] < (1.0 - frac) * CL["lo"]                  # the shortfall of Eq 39 from the lower edge of the band exceeds 25 % of the band
    out["r3_hot_low_points"] = int(hot.sum())
    out["r3_hot_low_below25"] = int((low & hot).sum())
    out["r3_hot_low_below25__margin"] = float(np.abs(CL["x39"] - (1.0 - frac) * CL["lo"])[hot].min())
    out["r3_hot_low_below25_fail"] = int((low & hot & fail).sum())
    out["r3_default_gap_max"] = float((CL["xr"][0] - CL["xr"].min(axis=0)).max())    # default reading A2a/A3a above the lowest reading
    near = np.broadcast_to(NEAR[None], CL["cls"].shape)
    out["r3_near_points"] = int(near.sum())
    above = CL["x39"] >= CL["hi"] + CL["agree_tol"]           # Eq 39 above the band by the AGREE tolerance or more
    below = CL["x39"] <= CL["lo"] - CL["agree_tol"]
    out["r3_near_above"] = int((above & near).sum())
    out["r3_near_above__margin"] = float(np.abs(CL["x39"] - CL["hi"] - CL["agree_tol"])[near].min())
    out["r3_near_below"] = int((below & near).sum())
    out["r3_near_below__margin"] = float(np.abs(CL["x39"] - CL["lo"] + CL["agree_tol"])[near].min())
    return out


def printed_counts(CL):
    """AGREE and FAIL counts per pressure of a classification made with Eq 37 as printed only."""
    out = {}
    for ip, P in enumerate(PRESSURES):
        for cname, code in (("agree", 0), ("fail", 2)):
            sel = (CL["cls"][ip] == code) & ~CL["undecided"][ip]
            out[f"r3_{cname}_P{P}_printed"] = int(sel.sum())
            out[f"r3_{cname}_P{P}_printed__margin"] = float(CL["margin"][ip][sel].min()) if sel.any() else float("inf")
    return out


def traj_points(npb=6):
    """Temperature (K) and conversion at npb points on each bold segment (bed) of the digitised Figure 2 trajectory."""
    T_ = (TRAJ["T_F"].to_numpy() - 32.0) / 1.8 + 273.15
    e_ = TRAJ["eta"].to_numpy()
    return [(T_[b_] + s_ * (T_[b_ + 1] - T_[b_]), e_[b_] + s_ * (e_[b_ + 1] - e_[b_]))
            for b_ in range(0, len(T_), 2) for s_ in np.linspace(0.0, 1.0, npb)]


def traj_counts(table=TABLE, ns=(400, 800), readings=None, range_rule=True, agree_tol=None, fail_tol=None, const=None):
    """AGREE and FAIL counts of the map's rule on the trajectory points at 150 atm (reference mixture), with the largest distance."""
    at_ = AGREE_TOL if agree_tol is None else agree_tol
    ft_ = FAIL_TOL if fail_tol is None else fail_tol
    pts = traj_points()
    rds = list(READINGS.values())
    rds = rds if readings is None else [rds[i_] for i_ in readings]
    xi = np.zeros((len(rds), len(ns), len(pts)))
    for ir, rd in enumerate(rds):
        for ip, (T, eta) in enumerate(pts):
            s = setup_for(T, 150.0, eta, rd, const)
            for ig, n in enumerate(ns):
                xi[ir, ig, ip] = xi_fv(s, n)[0]
    xr = xi[:, 1] + (xi[:, 1] - xi[:, 0]) / 3.0
    est = (np.abs(xi[:, 1] - xi[:, 0]) / 3.0).max(axis=0)
    lo, hi = xr.min(axis=0), xr.max(axis=0)
    x39 = np.array([M.effectiveness_eq39(T, eta, 150, table) for T, eta in pts])
    dist = np.maximum(np.maximum(lo - x39, x39 - hi), 0.0)
    fail = (dist >= ft_) | (((x39 > 1.0) | (x39 < 0.0)) & range_rule)
    agree = (dist <= at_) & ~fail
    m_marg = np.minimum(np.minimum(dist - at_, ft_ - dist), np.minimum(1.0 - x39, x39))
    margin = np.where(fail, np.maximum(np.maximum(dist - ft_, x39 - 1.0), -x39),
                      np.where(agree, np.minimum(np.minimum(at_ - dist, 1.0 - x39), x39), m_marg))
    dec = margin >= 10.0 * est
    sel_a, sel_f = agree & dec, fail & dec
    return {"r3_traj_points": len(pts), "r3_traj_agree": int(sel_a.sum()), "r3_traj_fail": int(sel_f.sum()),
            "r3_traj_agree__margin": float(margin[sel_a].min()) if sel_a.any() else float("inf"),
            "r3_traj_fail__margin": float(margin[sel_f].min()) if sel_f.any() else float("inf"),
            "r3_traj_max_dist": float(dist.max()), "r3_traj_undecided": int((~dec).sum())}


t0 = time.time()
MAP = run_map()
CL = classify(MAP)
CNT = count_claims(CL)
CNT.update(printed_counts(classify(MAP, readings=PRINTED_READINGS)))
CNT.update(traj_counts())
TRAJ_UNDEC = CNT.pop("r3_traj_undecided")          # a count of the page, printed, not a claim
T_MAP = time.time() - t0
assert not FAILS, FAILS
GRID_EST = float(CL["est"].max())
UNDEC = int(CL["undecided"].sum())
MOE = margin_over_est(CL)
print(f"map: {MAP['xi'].shape[2] * MAP['xi'].shape[3] * MAP['xi'].shape[4]} points x {len(READINGS)} readings x 2 grids solved; "
      f"failed solves: {len(FAILS)}")

# %%
hdr = f"{'':>9s} {'region':>7s} {'AGREE':>6s} {'MARGINAL':>9s} {'FAIL':>5s} {'undec.':>7s} {'total':>6s} {'min margin AGREE/FAIL':>24s}"
print(hdr)
for ip, P in enumerate(PRESSURES):
    for rn in REGIONS:
        a, f_, u, tot = (CNT[f"r3_{k}_P{P}_{rn}"] for k in ("agree", "fail", "undecided", "total"))
        mm = lambda k: CNT.get(f"r3_{k}_P{P}_{rn}__margin", np.inf)
        print(f"{P:>6d} atm {rn:>7s} {a:6d} {tot - a - f_ - u:9d} {f_:5d} {u:7d} {tot:6d}   "
              f"{mm('agree'):.2e} / {mm('fail'):.2e}")
    print(f"{P:>6d} atm {'all':>7s} {CNT[f'r3_agree_P{P}']:6d} "
          f"{176 - CNT[f'r3_agree_P{P}'] - CNT[f'r3_fail_P{P}'] - sum(CNT[f'r3_undecided_P{P}_{r}'] for r in REGIONS):9d} "
          f"{CNT[f'r3_fail_P{P}']:5d} {sum(CNT[f'r3_undecided_P{P}_{r}'] for r in REGIONS):7d} {176:6d}")
say("Largest grid-error estimate of the band over the map: <<ge:.2e>> (the Richardson difference of 400 and 800 cells divided by 3, "
    "largest over points and readings); smallest margin of any decided point to its threshold: <<mm:.2e>>; smallest margin of any map point divided by that point's own grid estimate: <<mr:.1f>> "
    "(AGREE <<ma:.1f>>, MARGINAL <<mg:.1f>>, FAIL <<mf:.1f>>; the undecided rule needs at least 10); undecided points: <<un:d>> of "
    "<<tot:d>>; points that satisfy both the AGREE and a FAIL condition (counted FAIL): <<bo:d>>.",
    ge=GRID_EST, mm=float(CL["margin"][~CL["undecided"]].min()), mr=MOE["all"], ma=MOE["AGREE"], mg=MOE["MARGINAL"], mf=MOE["FAIL"],
    un=UNDEC, tot=CL["cls"].size, bo=int(CL["both"].sum()))

# %%
# Heat map of Delta = Eq 39 minus the band (0 inside) at every point, and xi against eta at three temperatures.
fig, axs = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
D = CL["x39"] - np.clip(CL["x39"], CL["lo"], CL["hi"])
for ip, (ax, P) in enumerate(zip(axs, PRESSURES)):
    im = ax.imshow(D[ip].T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                   extent=[TEMPS[0] - 5, TEMPS[-1] + 5, -0.5, len(FRACS) - 0.5])
    ii, jj = np.nonzero(CL["cls"][ip] == 2)
    ax.plot(TEMPS[ii], jj, "kx", ms=4, label="FAIL")
    iu, ju = np.nonzero(CL["undecided"][ip])
    ax.plot(TEMPS[iu], ju, "g*", ms=7, label="undecided")
    ax.set(xlabel="T / K", title=f"{P} atm")
    ax.set_yticks(range(len(FRACS)), [f"{f:g}" for f in FRACS])
    ax.grid(False)
axs[0].set_ylabel("$\\eta/\\eta_{eq}$")
axs[0].legend(fontsize=8, loc="upper left")
fig.colorbar(im, ax=axs, label="Eq 39 minus the band")
plt.show()

# %%
fig, axs = plt.subplots(3, 3, figsize=(12, 8.5), sharex="col")
etas = {}
for ip, P in enumerate(PRESSURES):
    for jt, T in enumerate((650.0, 725.0, 800.0)):
        ax = axs[ip, jt]
        ee = M.equilibrium_conversion(T, float(P))
        eg = np.linspace(0.02, 0.97, 25) * ee
        cur = np.array([[xi_fv(setup_for(T, float(P), e, rd), 200)[0] for e in eg] for rd in READINGS.values()])
        ax.fill_between(eg / ee, cur.min(0), cur.max(0), color="C0", alpha=0.35, label="solve, four readings")
        ax.plot(eg / ee, M.effectiveness_eq39(T, eg, P, TABLE), "C3", label="Eq 39")
        ax.axhline(1.0, color="k", lw=0.6)
        ax.axhline(0.0, color="k", lw=0.6)
        ax.set(ylim=(-0.5, 2.0))
        if ip == 2:
            ax.set_xlabel("$\\eta/\\eta_{eq}$")
        if jt == 0:
            ax.set_ylabel(f"{P} atm: $\\xi$")
        if ip == 0:
            ax.set_title(f"{T:.0f} K")
axs[0, 0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Anchors.** The bound and the polynomial crossings are independent of $\delta$ and Eq 37. The pellet's near-equilibrium limit is below 1 (E15).
# $T^*$ is where Eq 39 equals 1 on the equilibrium line, $T_0$ is where its $\eta \to 0$ intercept crosses zero, and at 650 K the polynomial
# reaches 1 at a conversion below equilibrium. Each root is a `find_roots` result (exactly one root or an error),
# checked by an independent second route (`numpy.roots`, a brentq on a 151-point scan with the logarithmic equilibrium).

# %%
def anchors(const=None, table=TABLE, table2=None):
    out = {}
    sec = {}
    for P in PRESSURES:
        ts = cf.tstar_eq39(P, table) if const is None else _tstar(P, table, const)
        out[f"r3_Tstar_P{P}"] = ts
        out[f"r3_T0_P{P}"] = cf.t0_eq39(P, table)
        out[f"r3_eta_eq1_T650_P{P}"] = _eta_level(650.0, P, 1.0, table, const)
        out[f"r3_eta_zero_T800_P{P}"] = _eta_level(800.0, P, 0.0, table, const)
        sec[P] = cf.second_route_roots(P, TABLE if table2 is None else table2)
    gaps = []
    for P in PRESSURES:
        gaps += [abs(out[f"r3_Tstar_P{P}"] - sec[P]["Tstar"]), abs(out[f"r3_T0_P{P}"] - sec[P]["T0"]),
                 abs(out[f"r3_eta_eq1_T650_P{P}"] - sec[P]["eta_eq1_T650"]), abs(out[f"r3_eta_zero_T800_P{P}"] - sec[P]["eta_zero_T800"])]
    out["r3_anchor_route_gap"] = max(gaps)
    return out


def _tstar(P, table, const):
    from pymrm.checks import find_roots
    f = lambda T: float(M.effectiveness_eq39(T, M.equilibrium_conversion(T, P, const=const), P, table)) - 1.0
    r = find_roots(f, 650.0, 800.0, n_scan=151, xtol=1e-10)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"T*: {len(r['roots'])} roots")
    return r["roots"][0]


def _eta_level(T, P, level, table, const):
    from pymrm.checks import find_roots
    ee = M.equilibrium_conversion(T, P, const=const)
    r = find_roots(lambda e: float(M.effectiveness_eq39(T, e, P, table)) - level, 1e-6, ee, n_scan=128, xtol=1e-14)
    if len(r["roots"]) != 1:
        raise RuntimeError(f"eta level: {len(r['roots'])} roots")
    return r["roots"][0]


AN = anchors()
def eq_line_values(const=None, table=TABLE):
    """Eq 39 on the equilibrium line and the closed-form limit E15 at 650 K, per pressure (and the equilibrium conversion)."""
    out, ee_ = {}, {}
    for P in PRESSURES:
        ee = M.equilibrium_conversion(650.0, float(P), const=const)
        out[f"r3_xi39_eq_line_T650_P{P}"] = float(M.effectiveness_eq39(650.0, ee, P, table))
        out[f"r3_eq_limit_T650_P{P}"] = cf.xi_eq_limit(650.0, float(P), const=const)[0]
        ee_[P] = ee
    return out, ee_


EQL, EE650 = eq_line_values()
EQ_LINE = {P: (EQL[f"r3_xi39_eq_line_T650_P{P}"], EQL[f"r3_eq_limit_T650_P{P}"], EE650[P]) for P in PRESSURES}
rows = [(P, AN[f"r3_Tstar_P{P}"], AN[f"r3_T0_P{P}"], EQ_LINE[P][0], EQ_LINE[P][1], AN[f"r3_eta_eq1_T650_P{P}"],
         EQ_LINE[P][2] / AN[f"r3_eta_eq1_T650_P{P}"], AN[f"r3_eta_zero_T800_P{P}"]) for P in PRESSURES]
print(pd.DataFrame(rows, columns=["P/atm", "T*/K", "T0/K", "Eq39 on eq. line 650K", "E15 limit 650K", "eta: Eq39=1 at 650K",
                                  "eta_eq/that", "eta: Eq39=0 at 800K"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
say("Largest gap between `find_roots` and the second route over the twelve anchors: <<g:.1e>>.", g=AN["r3_anchor_route_gap"])

# %%
# Equilibrium line: Eq 39 against the closed-form limit E15, and the approach of the solve to the limit.
fig, ax = plt.subplots(figsize=(6.5, 4))
for P, c in zip(PRESSURES, ("C0", "C1", "C2")):
    xe = [cf.xi_eq_limit(T, float(P))[0] for T in TEMPS]
    x39 = [float(M.effectiveness_eq39(T, M.equilibrium_conversion(T, float(P)), P, TABLE)) for T in TEMPS]
    ax.plot(TEMPS, xe, c, label=f"E15 limit, {P} atm")
    ax.plot(TEMPS, x39, c + "--", label=f"Eq 39 on the equilibrium line, {P} atm")
    ax.axvline(AN[f"r3_Tstar_P{P}"], color=c, lw=0.6, ls=":")
ax.axhline(1.0, color="k", lw=0.6)
ax.set(xlabel="T / K", ylabel="$\\xi$ on the equilibrium line", ylim=(0.5, 3.0))
ax.legend(fontsize=7)
plt.show()


def approach(const=None, bulk_flow=True, limit_bulk_flow=True):
    out = {}
    lim = cf.xi_eq_limit(T_TC, P_TC, const=const, bulk_flow=limit_bulk_flow)[0]
    ee = M.equilibrium_conversion(T_TC, P_TC, const=const)
    gaps = []
    for k in (2, 3):
        s = M.pellet_problem(T_TC, P_TC, ee * (1 - 10.0**-k), const=const, bulk_flow=bulk_flow)
        a, b = xi_fv(s, 800)[0], xi_fv(s, 1600)[0]
        gaps.append(b + (b - a) / 3.0 - lim)
        out[f"r3_approach_gap_1m1e-{k}"] = gaps[-1]
    out["r3_approach_ratio"] = gaps[0] / gaps[1]
    out["r3_eq_limit_T700_P225"] = lim
    return out


APP = approach()
say("**The near-equilibrium limit E15** at 700 K and 225 atm is <<lim:.6f>>. The two gaps are consistent with linear approach in $1 - \\eta/\\eta_\\mathrm{eq}$ at TC: "
    "<<g2:.3e>> at $10^{-2}$ and <<g3:.3e>> at $10^{-3}$, a ratio of <<r:.2f>>.",
    lim=APP["r3_eq_limit_T700_P225"], g2=APP["r3_approach_gap_1m1e-2"], g3=APP["r3_approach_gap_1m1e-3"], r=APP["r3_approach_ratio"])

# %%
# The edge row, the structure of Eq 39 (no T-eta term), the printed precision, and the solve's mixed difference.
def edge(const=None, table=TABLE):
    eta = 0.1 * M.equilibrium_conversion(800.0, 300.0, const=const)
    s = M.pellet_problem(800.0, 300.0, eta, const=const)
    a, b = xi_fv(s, 800)[0], xi_fv(s, 1600)[0]
    return {"r3_edge_xi_solve": b + (b - a) / 3.0, "r3_edge_xi39": float(M.effectiveness_eq39(800.0, eta, 300, table))}


EDGE = edge()
MIX_T, MIX_E = np.linspace(650.0, 800.0, 7), np.linspace(0.02, 0.2, 7)       # a common (T, eta) grid at 225 atm


def mixed_solve(const=None):
    """Largest mixed second difference of the solve on the common grid, relative to its largest value (reading A2a/A3a, 200 cells)."""
    f = np.array([[xi_fv(setup_for(T, 225.0, e, READINGS["A2a/A3a"], const), 200)[0] for e in MIX_E] for T in MIX_T])
    return {"r3_solve_mixed_difference_scale": float(np.abs(f[1:, 1:] - f[:-1, 1:] - f[1:, :-1] + f[:-1, :-1]).max() / np.abs(f).max())}


MIXED = mixed_solve()
HU = cf.halfunit_bound_eq39(T_TC, ETA_TC, P_TC, TABLE_STR)
_f39 = np.array([[float(M.effectiveness_eq39(t, e, 225, TABLE)) for e in MIX_E] for t in MIX_T])
MIXED["r3_eq39_mixed_difference_scale"] = float(np.abs(_f39[1:, 1:] - _f39[:-1, 1:] - _f39[1:, :-1] + _f39[:-1, :-1]).max()
                                                / np.abs(_f39).max())
say("**Edge row** (800 K, $\\eta = 0.1\\,\\eta_\\mathrm{eq}$, 300 atm): solve <<s:.4f>>, Eq 39 <<e:.4f>>. **Structure of Eq 39:** it has no $T$-$\\eta$ cross term. On a common grid "
    "(seven temperatures from 650 to 800 K, seven conversions from 0.02 to 0.2, 225 atm) the largest mixed second difference relative to the largest value is <<me:.1e>> "
    "for Eq 39 (round-off) and <<ms:.3f>> for the solve (reading A2a/A3a); this is an observation, and no cause is claimed. **Printed precision:** allowing each Table I coefficient to vary by "
    "half a unit of its last printed digit changes Eq 39 at TC by at most <<hu:.2e>>, a factor of <<rat:.0f>> below the <<tol:.2f>> threshold.",
    s=EDGE["r3_edge_xi_solve"], e=EDGE["r3_edge_xi39"], ms=MIXED["r3_solve_mixed_difference_scale"], me=MIXED["r3_eq39_mixed_difference_scale"],
    hu=HU, rat=AGREE_TOL / HU, tol=AGREE_TOL)


def halfunit_ratio(digits=None):
    ts = TABLE_STR.copy()
    if digits is not None:                         # defect: Table I printed to this many significant digits
        for k in range(7):
            ts[f"b{k}"] = [format(float(v), f".{digits - 1}e") for v in ts[f"b{k}"]]
    return AGREE_TOL / cf.halfunit_bound_eq39(T_TC, ETA_TC, P_TC, ts)


# %% [markdown]
# ### R4. The two qualitative statements on p. 609
#
# 1. "a higher pressure will cause a lower effectiveness factor" (the paper says this is contrary to the results of Bokhoven and van Raayen (1954) and in agreement with Kubota and Shindo (1956), pp. 609-610): counted at fixed conversions (the same $\eta$ at every
#    pressure; the paper's Eq 39 and the solve) over $T$ = 650 to 800 K and $\eta$ in {0.02, 0.05, 0.08, 0.11, 0.14} (all below the equilibrium
#    conversion at every pressure and temperature, which is at least 0.19).
# 2. "a larger value of the void fraction (of the laboratory converter) would result in calculation of larger values of the effectiveness factors" (p. 609): the paper's own Eq 33 divides the rate by
#    $1 - \epsilon$, so a larger $\epsilon$ raises the pellet rate and the Thiele modulus. Under A2a/A3a the computed $\xi$ is **lower** at $\epsilon$ = 0.52
#    than at 0.40, contrary to the printed trend. The page reports this (A6) and names no cause: the sign of $\xi(0.52) - \xi(0.40)$ at every map point and at TC.

# %%
ETA_TREND = np.array([0.02, 0.05, 0.08, 0.11, 0.14])


def p_trend(const=None, table=TABLE):
    n_solve = n_eq39 = 0
    gaps = []
    for T in TEMPS:
        for eta in ETA_TREND:
            xs = [xi_fv(setup_for(T, float(P), eta, READINGS["A2a/A3a"], const), 200)[0] for P in PRESSURES]
            xe = [float(M.effectiveness_eq39(T, eta, P, table)) for P in PRESSURES]
            n_solve += int(xs[0] > xs[1] > xs[2])
            n_eq39 += int(xe[0] > xe[1] > xe[2])
            gaps += [xs[0] - xs[1], xs[1] - xs[2]]
    return {"r4_p_trend_solve": n_solve, "r4_p_trend_solve__margin": float(np.min(np.abs(gaps))), "r4_p_trend_eq39": n_eq39,
            "r4_p_trend_n": len(TEMPS) * len(ETA_TREND)}


def eps_trend(const=None):
    n_neg, gaps = 0, []
    for ip, P in enumerate(PRESSURES):
        for it, T in enumerate(TEMPS):
            y40 = y52 = None
            for ie, eta in enumerate(CL["eta"][ip, it]):
                s40 = setup_for(T, float(P), eta, READINGS["A2a/A3a"], const, eps=0.40)
                s52 = setup_for(T, float(P), eta, READINGS["A2a/A3a"], const, eps=0.52)
                x40, y40 = xi_fv(s40, 400, y_init=y40)
                x52, y52 = xi_fv(s52, 400, y_init=y52)
                n_neg += int(x52 < x40)
                gaps.append(x52 - x40)
    return {"r4_eps_sign_negative": n_neg, "r4_eps_sign_negative__margin": float(np.min(np.abs(gaps))), "r4_eps_sign_n": len(gaps)}


PT = p_trend()
ET = eps_trend()
say("**Pressure:** for A2a/A3a the solve gives $\\xi$ falling with pressure at <<ns:d>> of <<n:d>> fixed-$(T,\\eta)$ points (smallest drop in $\\xi$ between adjacent pressures "
    "<<ms:.2e>>). Eq 39 gives the same trend at <<ne:d>> of <<n:d>> points. At TC, <<p1:.6f>> > <<p2:.6f>> > <<p3:.6f>> for 150, 225 and 300 atm: **the statement holds.** "
    "**Void fraction:** with the Eq 33 rate scaling and A2a/A3a, $\\xi$ is lower at $\\epsilon$ = 0.52 than at 0.40 at <<nn:d>> of <<ntot:d>> map points. "
    "At TC it is <<e1:.6f>> (0.40), <<e2:.6f>> (0.46) and <<e3:.6f>> (0.52), contrary to the paper's trend. Not checked here: the centre sum, the Prater "
    "difference, the H$_2$/N$_2$ statement and the $\\alpha$ = 0.75 law.",
    ns=PT["r4_p_trend_solve"], n=PT["r4_p_trend_n"], ms=PT["r4_p_trend_solve__margin"], ne=PT["r4_p_trend_eq39"],
    p1=TC_BASE["r4_xi_TC_P150"], p2=TC_BASE["r2_xi_TC"], p3=TC_BASE["r4_xi_TC_P300"], nn=ET["r4_eps_sign_negative"],
    ntot=ET["r4_eps_sign_n"], e1=TC_BASE["r2_xi_TC_eps040"], e2=TC_BASE["r2_xi_TC"], e3=TC_BASE["r2_xi_TC_eps052"])

# %% [markdown]
# ## Validation
#
# - **V1 Second routes.** Shooting against `solve_bvp` at TC and three edge rows; finite volumes against shooting at TC. Shooting and `solve_bvp`
#   are other discretisations of the same E9 equations, so they are a second route for the finite-volume solve at TC (gap printed below), and the shooting
#   check rows reproduce the plan's independent script. Also the equilibrium on the logarithmic form against the root of $V_3$, Eq 19 against Eq 1, the complex-step derivative against a central
#   difference, and Eq 39's roots by `numpy.roots`.
# - **V2 Grid ladder** at TC: orders and Richardson above, sensitivity to Newton settings and `residual_check`.
# - **V3 Analytical limits.** The two gaps to E15 at TC are consistent with linear approach; B1.1's first-order closed form recovered by the same `Pellet` with $R(y) = y$.
# - **V4 Map grid error:** the largest estimate printed beside the smallest margin (R3).
# - **V5 Check values and typed constants:** every check row reproduced; the typed constants against the printed strings.

# %%
def v_routes(bvp_setup=None):
    s = M.pellet_problem(T_TC, P_TC, ETA_TC)
    other = s if bvp_setup is None else bvp_setup
    gaps = []
    for (T, fr, P) in ((T_TC, None, P_TC), (650.0, 0.9, 225), (800.0, 0.1, 300), (750.0, 0.5, 150)):
        ss = s if fr is None else M.pellet_problem(T, float(P), fr * M.equilibrium_conversion(T, float(P)))
        so = ss if bvp_setup is None else M.pellet_problem(T, float(P), (ETA_TC if fr is None else fr * M.equilibrium_conversion(T, float(P))),
                                                            bulk_flow=False)
        gaps.append(abs(cf.xi_bvp(so) / cf.xi_shooting(ss) - 1.0))
    return {"v1_shoot_vs_bvp_gap": max(gaps)}


def deriv_gap(h_rel=1e-5):
    e = M.equilibrium_conversion(T_TC, P_TC)
    pp = M.pellet_problem(T_TC, P_TC, e, find_eq=False)
    d_cs = float(cf._dF(pp, pp.u_s))
    h = h_rel * pp.u_s
    d_cd = float((pp.rate_u(pp.u_s + h) - pp.rate_u(pp.u_s - h)) / (2 * h))
    return abs(d_cs - d_cd) / abs(d_cs)


def first_order_gap(nu=None):
    phi = 3.0
    pel = B11.Pellet("sphere", n_r=200, nu=nu)
    _, eta, res = pel.solve_nonlinear(phi, lambda y: y)
    return abs(eta / cf.thiele_sphere(phi) - 1.0)


V = {}
V.update(v_routes())
V["v1_complex_step_gap"] = deriv_gap()
V["v3_first_order_gap"] = first_order_gap()
say("Shooting against `solve_bvp` at TC and the three edge rows: largest relative gap <<a:.1e>>; finite volumes (Richardson of 800 and 1600 cells) against shooting at TC: <<tcg:.1e>>. Complex step against a central difference of "
    "the rate at equilibrium: <<b:.1e>>. B1.1's `Pellet` with $R(y) = y$ at $\\phi$ = 3 against $3(\\phi\\coth\\phi - 1)/\\phi^2$: <<c:.1e>> (200 cells). "
    "$u_\\mathrm{ref}$ independence (E18): <<d:.1e>>.",
    a=V["v1_shoot_vs_bvp_gap"], b=V["v1_complex_step_gap"], c=V["v3_first_order_gap"], d=UREF_GAP,
    tcg=abs(XI_TC_FV / XI_TC_SHOOT - 1.0))

# %%
# Typed constants against the printed strings (half-units of the last printed digit).
def typed_count(const=None):
    c = M.CONSTANTS if const is None else const
    n_ok = n = 0
    for r in PRINTED.itertuples():
        if r.item in c:
            n += 1
            n_ok += int(cf.printed_equal(c[r.item], r.printed, r.item))
    return n_ok, n


N_OK, N_TYPED = typed_count()
print(f"typed constants equal to the printed strings within half a unit of the last printed digit: {N_OK} of {N_TYPED}")

# %% [markdown]
# ### Claims and the break table
#
# Each claim registered below has at least one break-table row that makes its check fail, or is labelled structural with the reason.
# Break-table rows reuse the stored pellet map for changes to Table I or to the classification, rerun the map for the coarse-grid defect,
# and recompute the other targeted quantities with the defect injected through an argument (a constant of `model.CONSTANTS`, a reading,
# a grid, a table).

# %%
M0 = {}
for d_ in (R1, TC_BASE, ET, PT, AN, APP, EDGE, V, EQL):
    M0.update(d_)
M0.update({k: v for k, v in LAD.items() if k.startswith("r2_")})
M0.update(CNT)
M0["r2_xi_uref_gap"] = UREF_GAP
M0["r3_largest_grid_estimate"] = GRID_EST
M0["r3_undecided_points"] = UNDEC
M0["r3_min_margin_over_estimate"] = MOE["all"]
M0["r3_agree_tolerance"] = CL["agree_tol"]
M0["r3_fail_tolerance"] = CL["fail_tol"]
M0["r3_halfunit_threshold_ratio"] = halfunit_ratio()
M0["v5_typed_constants_equal_printed"] = N_OK
M0.update(MAPDEF)
M0["r3_pellet_radius_mm"] = M.CONSTANTS["pellet_radius"]

M0.update(MIXED)
STRUCT = {"r3_eq39_mixed_difference_scale": "Eq 39 is additive in T and eta (no cross term), so its mixed difference is round-off by construction; "
          "no argument of the page can move it",
          "r4_p_trend_n": "the number of points of the fixed grid (16 temperatures times 5 conversions)",
          "r4_eps_sign_n": "the number of map points (528)",
          "r3_near_points": "the number of map points at 730 K or below and eta/eta_eq of 0.6 or more (9 temperatures, 5 conversions, 3 pressures)",
          "r3_traj_points": "the number of trajectory points (4 beds, 6 points per bed)",
          "r3_hot_low_points": "the number of map points at 750 K or more and eta/eta_eq up to 0.1 (6 temperatures, 2 conversions, 3 pressures)",
          "r3_pellet_radius_mm": "the printed radius of the equivalent sphere (p. 609), a constant of the page"}
STRUCT.update({k_: "a definition of the map or of a region chosen by the page; no argument can move it" for k_ in MAPDEF})
BOUNDS = {
    "r1_V3_eq19_gap": (None, 1e-12, "tolerance", "Eq 19 against Eq 1 differ only by the rounding of the printed prefactor 1.7698e15 = 2 x 8.849e14"),
    "r1_eta_eq_route_gap": (None, 1e-11, "tolerance", None),
    "r1_factored_form_gap": (None, 1e-12, "identity", None),
    "r1_zero_nh3_limit_gap": (None, 1e-6, "tolerance", None),
    "r2_order_min": (1.95, 2.05, "theory", "second-order finite volumes; window fixed before the run"),
    "r2_order_max": (1.95, 2.05, "theory", "second-order finite volumes; window fixed before the run"),
    "r2_ladder_gap_over_err": (None, 10.0, "chosen", "the Richardson value lies within ten error estimates of shooting"),
    "r2_roundoff_over_finest": (None, 1e-2, "chosen", "round-off at least 100 times below the finest difference"),
    "r2_xi_uref_gap": (None, 1e-9, "identity", None),
    "r3_largest_grid_estimate": (None, 1e-4, "chosen", "stays below 1e-4; the undecided rule uses each point's own estimate"),
    "r3_min_margin_over_estimate": (10.0, None, "chosen", "the undecided rule: every map point lies at least ten of its own grid-error estimates from its threshold"),
    "r3_anchor_route_gap": (None, 1e-8, "tolerance", None),
    "r3_halfunit_threshold_ratio": (1.0e3, None, "chosen", "printed precision at least 1000 times below the smallest threshold"),
    "v1_shoot_vs_bvp_gap": (None, 1e-7, "tolerance", None),
    "v1_complex_step_gap": (None, 1e-7, "tolerance", None),
    "v3_first_order_gap": (None, 1e-4, "tolerance", "second-order scheme on 200 cells"),
}
COUNT_MARGIN = 1e-9
SKIP = {"r3_total", "r3_undecided_P"}


def register(M0):
    n = 0
    for name, v in M0.items():
        if name.endswith("__margin") or name.startswith("r3_total") or name.startswith("r3_undecided_P"):
            continue
        if name == "r3_eq39_mixed_difference_scale":
            claims.bound(name, v, max=1e-12, basis="identity", structural=True, note=STRUCT[name])
        elif name in STRUCT:
            claims.exact(name, v, structural=True, note=STRUCT[name])
        elif name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
        elif name + "__margin" in M0:
            claims.exact(name, v, margin=M0[name + "__margin"], min_margin=COUNT_MARGIN)
        elif isinstance(v, (bool, int, np.integer)):
            claims.exact(name, v)
        else:
            claims.value(name, v, rtol=1e-6)
        n += 1
    return n


print(f"{register(M0)} claims registered")

# %%
def rotated(table):
    """Table I with each pressure row carrying the coefficients of the next row (300 atm takes those of 150 atm)."""
    t = table.copy()
    cols = [f"b{k}" for k in range(7)]
    t[cols] = table[cols].to_numpy()[[1, 2, 0]]
    return t


TAB_ROT = rotated(TABLE)
CD = dict(M.CONSTANTS)


def with_c(**kw):
    return dict(CD, **kw)


def part_r1(**kw):
    return r1_values(**kw)


def part_tc(**kw):
    return tc_values(**kw)


def part_edge(**kw):
    return edge(**kw)


def part_approach(**kw):
    return approach(**kw)


def part_anchors(**kw):
    return anchors(**kw)


def part_eqline(**kw):
    return eq_line_values(**kw)[0]


def part_map(table=TABLE, ns=(400, 800), readings=None, range_rule=True, agree_tol=None, fail_tol=None):
    MAPR_ = MAP if ns == (400, 800) else run_map(ns)
    cl = classify(MAPR_, table, readings, range_rule, agree_tol, fail_tol)
    out = count_claims(cl)
    pr = [i_ for i_ in PRINTED_READINGS if readings is None or i_ in readings] or list(readings)
    out.update(printed_counts(classify(MAPR_, table, pr, range_rule, agree_tol, fail_tol)))
    out["r3_largest_grid_estimate"] = float(cl["est"].max())
    out["r3_undecided_points"] = int(cl["undecided"].sum())
    out["r3_min_margin_over_estimate"] = margin_over_est(cl)["all"]
    out["r3_agree_tolerance"] = cl["agree_tol"]
    out["r3_fail_tolerance"] = cl["fail_tol"]
    return out


def part_traj(**kw):
    return traj_counts(**kw)


def part_ladder(**kw):
    return ladder(**kw)[0]


DEFECTS = [
    ("Ka not squared in Eq 1", [(part_r1, dict(const=with_c(ka_power=1))), (part_anchors, dict(const=with_c(ka_power=1))),
                                 (part_tc, dict(const=with_c(ka_power=1))), (part_edge, dict(const=with_c(ka_power=1)))]),
    ("R = 8.314 in Eq 18", [(part_r1, dict(const=with_c(eq18_R=8.314))), (part_tc, dict(const=with_c(eq18_R=8.314))),
                            (part_edge, dict(const=with_c(eq18_R=8.314))), (part_approach, dict(const=with_c(eq18_R=8.314))),
                            (part_eqline, dict(const=with_c(eq18_R=8.314))), (mixed_solve, dict(const=with_c(eq18_R=8.314)))]),
    ("pellet rate times (1 - eps) instead of divided by it (A1)", [(part_tc, dict(const=with_c(rate_times_one_minus_eps=True))), (part_traj, dict(const=with_c(rate_times_one_minus_eps=True))),
                                                                   (part_edge, dict(const=with_c(rate_times_one_minus_eps=True))),
                                                                   (part_approach, dict(const=with_c(rate_times_one_minus_eps=True))),
                                                                   (mixed_solve, dict(const=with_c(rate_times_one_minus_eps=True)))]),
    ("M1 taken literally: R = 1.987 (read as metres) for R'", [(part_tc, dict(const=with_c(pellet_radius=1987.0))),
                                                               (part_edge, dict(const=with_c(pellet_radius=1987.0))),
                                                               (part_eqline, dict(const=with_c(pellet_radius=1987.0)))]),
    ("no bulk flow (diffusion-only closure) in the solve", [(part_tc, dict(bulk_both=True)), (part_approach, dict(bulk_flow=False))]),
    ("Table I row of the neighbouring pressure", [(part_map, dict(table=TAB_ROT)), (part_traj, dict(table=TAB_ROT)), (part_anchors, dict(table=TAB_ROT)),
                                                  (part_tc, dict(table=TAB_ROT)), (part_edge, dict(table=TAB_ROT)),
                                                  (part_eqline, dict(table=TAB_ROT)), (p_trend, dict(table=TAB_ROT))]),
    ("surface rate read at the last cell centre, not the face", [(part_ladder, dict(face_read=True))]),
    ("gamma_i = 1 in the equilibrium (ideal gas)", [(part_r1, dict(const=with_c(ideal_gas=True))),
                                                   (part_anchors, dict(const=with_c(ideal_gas=True)))]),
    ("Eq 38 read as D proportional to P", [(part_tc, dict(const=with_c(eq38_P_exponent=1.0))), (part_traj, dict(const=with_c(eq38_P_exponent=1.0))),
                                           (p_trend, dict(const=with_c(eq38_P_exponent=1.0)))]),
    ("AGREE tolerance 0.03 instead of 0.02", [(part_map, dict(agree_tol=0.03)), (part_traj, dict(agree_tol=0.03))]),
    ("FAIL tolerance 0.12 instead of 0.10", [(part_map, dict(fail_tol=0.12))]),
    ("map solved on 50 and 100 cells", [(part_map, dict(ns=(50, 100))), (part_traj, dict(ns=(50, 100)))]),
    ("band of one reading (A2a/A3a) instead of four", [(part_map, dict(readings=(0,))), (part_traj, dict(readings=(0,)))]),
    ("FAIL range rule (Eq 39 outside [0, 1]) dropped", [(part_map, dict(range_rule=False))]),
    ("Newton-settings comparison on 1500 cells instead of 1600", [(part_ladder, dict(comp_n=1500))]),
    ("shooting reference of the pellet without bulk flow", [(part_ladder, dict(ref_kw=dict(bulk_flow=False)))]),
    ("eps-trend with the pellet rate times (1 - eps)", [(eps_trend, dict(const=with_c(rate_times_one_minus_eps=True)))]),
    ("Eq 19 prefactor 1.7698e14", [(part_r1, dict(const=with_c(eq19_prefactor=1.7698e14)))]),
    ("factored form with the exponent alpha swapped", [(part_r1, dict(factored_exponent_alpha=0.25))]),
    ("zero-ammonia limit with the exponent 2(1 - alpha)", [(part_r1, dict(limit_exponent_alpha=0.25))]),
    ("Eq 6 constant 15,980 read as 15980", [(lambda **kw: {"v5_typed_constants_equal_printed": typed_count(with_c(eq6_b3=15980.0))[0]}, {})]),
    ("phi^2 taken from the default reference in the u_ref test", [(lambda **kw: {"r2_xi_uref_gap": uref_gap(True)}, {})]),
    ("solve_bvp route on a pellet without bulk flow", [(lambda **kw: v_routes(bvp_setup=True), {})]),
    ("central difference step 0.1 u_s", [(lambda **kw: {"v1_complex_step_gap": deriv_gap(1e-1)}, {})]),
    ("first-order check solved as a cylinder (nu = 1)", [(lambda **kw: {"v3_first_order_gap": first_order_gap(nu=1)}, {})]),
    ("Table I printed to 3 digits", [(lambda **kw: {"r3_halfunit_threshold_ratio": halfunit_ratio(3)}, {})]),
]
claims.define_rows([r_ for r_, _ in DEFECTS])
BREAK, CRASH = [], {}
T_BREAK = time.time()
for row, parts in DEFECTS:
    Mb = {}
    for fn, kw in parts:
        try:
            with np.errstate(all="ignore"):
                Mb.update(fn(**kw))
        except (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, IndexError, KeyError, ZeroDivisionError) as e_:
            CRASH.setdefault(row, []).append(f"{getattr(fn, '__name__', 'part')}: {type(e_).__name__}: {str(e_)[:70]}")
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue                                    # only finite values are recorded (rule 11)
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))
FAILS.clear()

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<66} {'recorded':>8} {'failed':>7}")
for r_, _ in DEFECTS:
    print(f"{r_[:66]:<66} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  part raised in row '{r_[:40]}': {m_}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")
print(f"\nbreak table run time (here {time.time() - T_BREAK:.0f} s); total run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What the numbers say

# %%
CORN = {P: corner_counts(CL, ip) for ip, P in enumerate(PRESSURES)}
print(f"{'P/atm':>6s} {'FAIL near eq.':>20s} {'FAIL hot, low conv.':>20s} {'FAIL elsewhere':>15s}")
for P in PRESSURES:
    print(f"{P:6d} {CORN[P][0]:20d} {CORN[P][1]:20d} {CORN[P][2]:15d}")

# %%
AG = {P: CNT[f"r3_agree_P{P}"] for P in PRESSURES}
FL = {P: CNT[f"r3_fail_P{P}"] for P in PRESSURES}
UN = {P: sum(CNT[f"r3_undecided_P{P}_{r}"] for r in REGIONS) for P in PRESSURES}
say("Over the 176 points of each pressure the band of the four readings brackets Eq 39 within 0.02 (AGREE) at <<a1:d>>, <<a2:d>> and <<a3:d>> points at 150, 225 and "
    "300 atm, and Eq 39 FAILs (at least 0.10 from the band, or outside [0, 1]) at <<f1:d>>, <<f2:d>> and <<f3:d>>; the others (<<m1:d>>, <<m2:d>>, <<m3:d>>) are MARGINAL. "
    "In the middle band ($\\eta/\\eta_\\mathrm{eq}$ 0.2 to 0.4, 48 points per pressure) Eq 39 AGREEs at <<b1:d>>, <<b2:d>> and <<b3:d>> and FAILs at <<g1:d>>, <<g2:d>> and <<g3:d>>. "
    "The <<ft:d>> FAIL points lie near equilibrium (T up to 730 K, $\\eta/\\eta_\\mathrm{eq}$ from 0.6: <<fc:d>>), hot at low conversion (T from 750 K, up to 0.1: <<fh:d>>) "
    "or elsewhere (<<fe:d>>). Of the <<npt:d>> points of the near-equilibrium region Eq 39 lies above the band by 0.02 or more at <<nab:d>> and below it by 0.02 or more at <<nbe:d>>. Over the whole map Eq 39 AGREEs at <<at:d>> of <<np:d>> points and FAILs at <<ftt:d>>, <<fn:d>> of them at 60 % or more of the equilibrium conversion and 730 K or below; "
    "<<fd:d>> of the FAIL points are 0.10 or more from the band. With Eq 37 as printed only (A3a, both readings of $\\delta$) the AGREE counts are <<p1:d>>, <<p2:d>> and <<p3:d>> and the FAIL counts <<q1:d>>, <<q2:d>> and <<q3:d>>. "
    "At $\\eta/\\eta_\\mathrm{eq}$ up to 0.1 (32 points per pressure) Eq 39 AGREEs at <<l1a:d>>, <<l2a:d>> and <<l3a:d>>. The rule is absolute: at 750 K or more and up to 0.1, where the effectiveness factor is small, "
    "the shortfall of Eq 39 from the lowest of the four solutions exceeds 25 % at <<hb:d>> of <<hp:d>> points, <<hf:d>> of them FAIL. In the mapped temperature range, Eq 39 exceeds 1 on the equilibrium line below $T^*$ = <<t1:.1f>>, "
    "<<t2:.1f>> and <<t3:.1f>> K. At 650 K Eq 39 is <<x1:.2f>>, <<x2:.2f>> and <<x3:.2f>>, compared with the default-reading near-equilibrium limits <<l1:.3f>>, <<l2:.3f>> and <<l3:.3f>> (E15). "
    "In the same temperature range its $\\eta \\to 0$ intercept turns negative above $T_0$ = <<z1:.1f>>, <<z2:.1f>> and <<z3:.1f>> K. The largest grid-error estimate of the band is <<ge:.1e>>, the smallest decided margin "
    "is <<mm:.1e>>, and <<un:d>> points are undecided. The smallest ratio of a deciding margin to its point's grid-error estimate is <<mr:.1f>>. The printed precision of Table I moves Eq 39 at TC by at most <<hu:.1e>>.",
    a1=AG[150], a2=AG[225], a3=AG[300], f1=FL[150], f2=FL[225], f3=FL[300], m1=176 - AG[150] - FL[150] - UN[150], m2=176 - AG[225] - FL[225] - UN[225],
    m3=176 - AG[300] - FL[300] - UN[300], b1=CNT["r3_agree_P150_mid"], b2=CNT["r3_agree_P225_mid"], b3=CNT["r3_agree_P300_mid"],
    g1=CNT["r3_fail_P150_mid"], g2=CNT["r3_fail_P225_mid"], g3=CNT["r3_fail_P300_mid"], ft=sum(FL.values()),
    at=CNT["r3_agree_total"], np=CL["cls"].size, ftt=CNT["r3_fail_total"], fn=CNT["r3_fail_near_eq_total"], fd=CNT["r3_fail_by_distance_total"],
    p1=CNT["r3_agree_P150_printed"], p2=CNT["r3_agree_P225_printed"], p3=CNT["r3_agree_P300_printed"],
    q1=CNT["r3_fail_P150_printed"], q2=CNT["r3_fail_P225_printed"], q3=CNT["r3_fail_P300_printed"],
    l1a=CNT["r3_agree_P150_low"], l2a=CNT["r3_agree_P225_low"], l3a=CNT["r3_agree_P300_low"],
    hb=CNT["r3_hot_low_below25"], hp=CNT["r3_hot_low_points"], hf=CNT["r3_hot_low_below25_fail"],
    npt=CNT["r3_near_points"], nab=CNT["r3_near_above"], nbe=CNT["r3_near_below"], fc=CNT["r3_fail_cold_near_eq_total"], fh=CNT["r3_fail_hot_low_total"], fe=CNT["r3_fail_elsewhere_total"],
    t1=AN["r3_Tstar_P150"], t2=AN["r3_Tstar_P225"], t3=AN["r3_Tstar_P300"], x1=EQ_LINE[150][0], x2=EQ_LINE[225][0], x3=EQ_LINE[300][0],
    l1=EQ_LINE[150][1], l2=EQ_LINE[225][1], l3=EQ_LINE[300][1], z1=AN["r3_T0_P150"], z2=AN["r3_T0_P225"], z3=AN["r3_T0_P300"],
    ge=GRID_EST, mm=float(CL["margin"][~CL["undecided"]].min()), un=UNDEC, hu=HU, mr=MOE["all"])

# %%
_tm = load_meta("dyson-simon-1968-fig2-trajectory.csv", page=TRAJ_PAGE)
print(cite_data(_tm))
say("**The Figure 2 trajectory** as digitised by page D3.2 (reading error of its sidecar: <<err>>), <<np:d>> points at 150 atm, reference mixture: Eq 39 lies within 0.02 of the band of the four readings at "
    "<<na:d>> points and fails at <<nf:d>>; the largest distance from the band is <<md:.3f>>, <<nu:d>> points are undecided, and the vertices are read by eye, so the counts hold for the points as read.",
    err=_tm["acquisition"]["estimated_error"], np=CNT["r3_traj_points"], na=CNT["r3_traj_agree"], nf=CNT["r3_traj_fail"],
    md=CNT["r3_traj_max_dist"], nu=TRAJ_UNDEC)

# %% [markdown]
# **What the page does not claim.** Agreement with experiment (the paper's Figure 4 compares with Nielsen's data, which are only plotted, and
# is not reproduced); that $\alpha$ = 0.5 is identified; anything about Temkin and Pyzhev, which was not consulted, or about a mechanism;
# that it reproduces the authors' own computation (the paper gives no value of $\delta$, one of the two readings of Eq 37 is this page's own, and the paper prints no numerical temperature and conversion limits for Eq 39);
# a cause for the void-fraction contradiction or for the failures of the polynomial (the missing $T$-$\eta$ term is an observation); that the Prater
# temperature difference, the centre sum or the H$_2$/N$_2$ statement is confirmed; any converter result (page D3.2's).

# %% [markdown]
# ## What pymrm adds
#
# pymrm contributes **the direct pellet solve for comparison with Eq 39**: B1.1's finite-volume `Pellet` (`construct_grad`, `construct_div` with
# `nu = 2`, `NumJac`, a checked `newton`) on the exact mapping E18, which solves every map point under each of the four readings on two grids; `find_roots` for the equilibrium conversion,
# $u_\mathrm{eq}$, $T^*$, $T_0$ and the $\eta$ roots (one root found per search, or an error); and `observed_orders` and `residual_check` for the validation.
# The rate law, the equilibrium, Eq 39 and the near-equilibrium limit E15 are closed forms in numpy and add nothing a calculator lacks. What the page adds to the
# paper is the comparison itself: Eq 39 against the solve on a fixed map under four readings of $\delta$ and of Eq 37, with a rule fixed in the plan, which already held a planning run of this map.

# %% [markdown]
# ## Reuse
#
# Import this page's `model.py` with the `page_module` helper of this notebook (it falls back to GitHub), as page D3.2 (the converter) does, and load Table I with
# `load_data("dyson-simon-1968-table1.csv", page="C2.3-dyson-simon-ammonia")`, never retyping it:
#
# ```python
# C23 = page_module("C2.3-dyson-simon-ammonia"); B11 = page_module("B1.1-thiele-weisz-hicks")
# C23.rate_nh3(T_K, P_atm, x_n2, x_h2, x_nh3)            # kmol NH3/(m3 bed h), fine catalyst; the paper gives it for 150 to 300 atm; +inf at x_nh3 = 0
# C23.equilibrium_conversion(T_K, P_atm, C23.REFERENCE_FEED)
# C23.effectiveness_eq39(T_K, eta, P_atm, table)         # only 150, 225 and 300 atm; eta of the reference mixture
# C23.effectiveness_pellet(T_K, P_atm, eta, feed, pellet=B11.Pellet("sphere", n_r=400))   # returns (xi, y, setup); eta > 0
# ```
#
# The interface is `REFERENCE_FEED`, `STOICH_FEED`, `ka_gillespie_beattie`, `fugacity_coefficients`, `k_reverse`, `rate_nh3`, `mole_fractions`,
# `equilibrium_conversion`, `effectiveness_eq39`, `compressibility_lr`, `pellet_problem` and `effectiveness_pellet`; units are in the names and docstrings.
# Integrate a converter in the conversion (the rate diverges at zero ammonia but $1/V_3 \to 0$; `effectiveness_pellet` raises at exactly zero ammonia) or with ammonia in the feed (`x_nh3_in`).
# Eq 39 takes the conversion counted from the ammonia-free reference mixture: for that mixture with ammonia added, pass $X_3/(2F_1(1 + X_3))$ with $F_1$ = `C23.REFERENCE_FEED[0]` (Eq 17), not the conversion of the feed with ammonia.
# The claims of this page (`load_claims("C2.3-dyson-simon-ammonia")`) are counts per region and do not say where Eq 39 can be trusted: compare `effectiveness_eq39` with `effectiveness_pellet` at your own conditions.
# The defaults ($\delta$ = 1, Eq 37 as printed) are one of the four readings; the example below prints how far below them the lowest reading lies.
# The AGREE and FAIL rule is absolute, while a converter uses $V_3\,\xi$, so a MARGINAL point can matter (the example is printed below). Related pages: `B1.1` (Thiele and Weisz-Hicks, whose `Pellet` is the solver here),
# `C2.1` (named LHHW kinetics), `C1.1` (LHHW estimation), `A4.1` (Eq 37 is the Wilke rule), `D3.2`.

# %%
IPX, ITX = PRESSURES.index(300), int(np.flatnonzero(TEMPS == 780.0)[0])
assert CL["cls"][IPX, ITX, 0] == 1 and FRACS[0] == 0.05 and not CL["undecided"][IPX, ITX, 0]
say("Example: at 300 atm, 780 K and $\\eta/\\eta_\\mathrm{eq}$ = 0.05, a MARGINAL point, Eq 39 gives <<x:.3f>> and the band of the pellet solves is <<lo:.3f>> to <<hi:.3f>>, "
    "so Eq 39 is <<r:.1f>> times too low at the lower edge of the band. Over the map the lowest of the four readings is lower than the default reading by up to <<gap:.3f>>.",
    x=CL["x39"][IPX, ITX, 0], lo=CL["lo"][IPX, ITX, 0], hi=CL["hi"][IPX, ITX, 0], r=CL["lo"][IPX, ITX, 0] / CL["x39"][IPX, ITX, 0], gap=CNT["r3_default_gap_max"])

# %% [markdown]
# ## References
#
# Dyson, D. C. and Simon, J. M. (1968). *A Kinetic Expression with Diffusion Correction for Ammonia Synthesis on Industrial Catalyst.* Industrial & Engineering
# Chemistry Fundamentals **7**(4), 605-610, doi 10.1021/i160028a013. Read in full for this page (Eqs 1 to 40, Table I).
#
# Temkin, M. I. and Pyzhev, V., named in the abstract of the paper above (not in its reference list); origin of the rate form, not consulted. The year 1940 is the catalogue's citation, not the paper's.

# %%
# Prose literals of this notebook, README.md, meta.yaml and models.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r3_agree_P150": ["110"], "r3_agree_P225": ["105"], "r3_agree_P300": ["127"],
    "r3_fail_P150": ["23"], "r3_fail_P225": ["31"], "r3_fail_P300": ["15"],
    "r3_fail_P150_mid": ["0"], "r3_fail_P225_mid": ["0"], "r3_fail_P300_mid": ["0"],
    "r3_agree_tolerance": ["0.02"], "r3_fail_tolerance": ["0.10"],
    "r3_agree_P150_mid": ["48"], "r3_agree_P225_mid": ["46"], "r3_agree_P300_mid": ["45"],
    "r3_agree_P150_high": ["44"], "r3_agree_P225_high": ["44"], "r3_agree_P300_high": ["67"],
    "r3_fail_cold_near_eq_total": ["65"], "r3_fail_hot_low_total": ["4"], "r3_fail_elsewhere_total": ["0"],
    "r3_near_points": ["135"], "r3_traj_points": ["24"], "r3_traj_agree": ["22"], "r3_traj_fail": ["0"], "r3_near_above": ["84"], "r3_near_below": ["0"],
    "r3_min_margin_over_estimate": ["25.9"], "r3_largest_grid_estimate": ["3.2e-5"],
    "r2_xi_TC": ["0.695120"], "r2_band_low": ["0.658981"], "r2_band_high": ["0.695120"],
    "r3_agree_total": ["342"], "r3_fail_total": ["69"], "r3_fail_near_eq_total": ["65"], "r3_fail_by_distance_total": ["57"],
    "r3_hot_low_below25": ["19"], "r3_hot_low_points": ["36"], "r3_hot_low_below25_fail": ["4"],
    "r3_map_points": ["528"], "r3_map_T_lo": ["650"], "r3_map_T_hi": ["800"], "r3_mid_pct_lo": ["20"], "r3_mid_pct_hi": ["40"],
    "r3_near_T_max": ["730"], "r3_near_pct_min": ["60"], "r3_hot_T_min": ["750"], "r3_hot_pct_max": ["10"], "r3_below_band_pct": ["25"],
    "r3_pellet_radius_mm": ["2.85"],
    "r3_Tstar_P150": ["717.1"], "r3_Tstar_P225": ["731.0"], "r3_Tstar_P300": ["704.3"],
    "r4_p_trend_solve": ["80"], "r4_p_trend_n": ["80"], "r4_eps_sign_negative": ["528"], "r4_eps_sign_n": ["528"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

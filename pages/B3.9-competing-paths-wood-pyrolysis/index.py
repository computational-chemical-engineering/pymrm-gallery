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
# title: "Competing char, tar and gas paths in wood pyrolysis (Shafizadeh-Chin and Bradbury schemes, Di Blasi's review)"
# description: "Di Blasi's review judges the one-component kinetic sets of its Table 1 by their predicted char yields against temperature: only two appear suitable, in principle, for fast pyrolysis. A heat-up that stays at or below the fast-pyrolysis temperature and is held there until all the wood has reacted, marched with pymrm, cannot take the char below the isothermal value at that temperature when the char path has the lowest activation energy; the page finds the heating rate each of the two sets needs, what the printed precision allows, and what the Table 2 activation step changes."
# categories: [sec:B, struct:S1, tier:T1, data:tier2, phase:gas-solid]
# date: 2026-12-09
# ---
#
# # Competing char, tar and gas paths in wood pyrolysis: what a heat-up does to Di Blasi's fast-pyrolysis verdict
#
# **Catalog ID:** `B3.9` · **Structures:** `S1` (batch initial-value problem in time, one uniform temperature) · **Tier:** T1
#
# **Slow heating adds char: the two sets of rate constants that Di Blasi's review of wood pyrolysis (2008) finds suitable, in principle, for fast pyrolysis predict char below the threshold of 15 % only above heating rates of about 1.7 K/s (Ref. 99 of the review; 0.7 to 4 K/s by the rounding of its constants) and 6.2 K/s (Ref. 97; 2 to 17 K/s).** This holds for one uniform temperature rising linearly from 300 to 770 K, then constant until all the wood has reacted. Real particles differ: a particle model in the review with the constants of Ref. 99 gives "11-13%" to "15-17%" char for "1-2 mm" sizes (p. 76). The three other three-path sets give char above the threshold of 15 % at every rate tested. No set is compared with measurements.
#
# In the one-component scheme Di Blasi's review attributes to Shafizadeh and Chin (Fig. 1, p. 51), dry wood decomposes along three parallel first-order paths to char, tar
# (liquids) and gas. Table 1 (p. 52) prints the kinetic constants of five such three-path sets; Di Blasi compares char yields "under kinetic conditions" (Fig. 3: four of these sets and the global-only [64] and [98]; [95] is discussed in the text only) and concludes (pp. 54 and 64) that only the sets of
# Refs. [97] and [99] appear suitable, in principle, for fast pyrolysis, "where typical char yields are below 15%". Fast pyrolysis means a high heating rate and a "primary conversion temperature of about 770 K" (pp. 48-49), and, as the review notes on p. 53,
# high temperatures cannot be reached "without going through the low-temperature region". This page asks **what a heat-up does to that verdict, and what the printed precision of Table 1 can support**. It also
# runs the active-intermediate chain of Table 2 (the scheme of Bradbury et al. [91], to which Fig. 11 adds a tar-cracking step the page leaves out) under the same heat-up. No experimental data are used; the review's constants are the inputs and its printed statements are what the page tests.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B3.9-competing-paths-wood-pyrolysis"  # equals the page directory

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
# Imports. pymrm contributes newton (each Crank-Nicolson step of the block-diagonal batch model), find_roots (T15, the [92] char
# maximum, beta*, the k1 = k2 + k3 crossings) and observed_orders (the step ladders). The second routes in closed_form.py use numpy and scipy.
import json
import math
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from numpy.polynomial import chebyshev as C_
from scipy.optimize import minimize_scalar
from pymrm import NewtonBreakdown
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt_ = m.group(1).partition(":")
        return format(v[name], fmt_)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))

# %% [markdown]
# ## Background
#
# Pyrolysis turns wood into char, condensable tar (bio-oil) and permanent gas. In a one-component scheme the products form along parallel first-order paths from the
# solid, each with its own Arrhenius constant, so the split between them depends on temperature only through the ratios of the rate constants: a path with a lower activation energy gains share at low
# temperature. Char formation has the lowest activation energy in four of the five three-path sets of Table 1 (not [92]), which is why low temperatures favour char and, over 550 to 725 K, higher temperatures favour tar. Di Blasi's review (2008) collects
# these sets in Table 1 and judges them (Fig. 3 plots four of the five) by their predicted char yields against temperature under kinetic conditions, set against measured yields (Fig. 3, "kinetic control and one-component mechanisms"; the page compares the predictions with isothermal selectivities over about 550 to 725 K, which the drawn lines of [97] and [99] exceed at low temperature (the line of [99] is not read, and the cause of its excess is not established), and reads no symbol); the verdict is that "only the kinetic constants of
# Refs. [97,99] predict a strong influence of temperature" and that the other sets are "not applicable for fast pyrolysis, where typical char yields are below 15%" (p. 54; p. 64 repeats the verdict, not the threshold).
#
# A real sample is heated: it converts partly on the way up, at temperatures where char is favoured. The page computes what that does to the char yield of each set when a linear heat-up ends at the
# fast-pyrolysis temperature, finds the heating rate above which the two sets that the review finds suitable give char below the threshold, and tests how much of the verdict survives the printed precision of Table 1. The second
# scheme of the review, Table 2's three-component chain with an active intermediate, is run under the same heat-up as a secondary result.

# %% [markdown]
# ## The published model
#
# **One-component scheme** (Fig. 1, p. 51; mechanism cells of Table 1, p. 52). Solid mass fraction $Y$, product yields $Y_i$ ($i$ = C char, L liquids or tar, G gas), all as fractions of the initial dry solid:
#
# $$\frac{dY}{dt} = -k(T)\,Y, \qquad k = k_C + k_L + k_G, \qquad \frac{dY_i}{dt} = k_i(T)\,Y, \qquad k_i = A_i \exp\!\left(-\frac{E_i}{RT}\right), \qquad Y(0) = 1 .$$
#
# **Isothermal selectivity** (closed form, M2): at constant $T$ the yields are $s_i(T) = k_i/k$. With $\bar E = \sum_j s_j E_j$, $ds_i/dT = s_i (E_i - \bar E)/(RT^2)$, and $\bar E$ rises with $T$, so $s_C$ falls
# monotonically when $E_C$ is the smallest activation energy ([14], [95], [97], [99]); for [92] ($E_G < E_C < E_L$) $s_C$ has one maximum, where $E_C = \bar E$, and tends to $A_C/\sum A$ as $T \to \infty$.
#
# **Heat-up and hold** (the page's, M3): $T(t) = \min(T_0 + \beta t, T_F)$. With $I(T) = \int_{T_0}^{T} k\,dT'$, which is exact through the exponential integral, $\int_0^T e^{-a/T'}dT' = a e^{-x}[1/x - e^{x}E_1(x)]$, $a = E/R$, $x = a/T$,
#
# $$Y_i(\infty) = \int_{T_0}^{T_F} \frac{k_i}{\beta}\, e^{-I(T)/\beta}\, dT + s_i(T_F)\, e^{-I(T_F)/\beta}.$$
#
# **Conversion-weighted average** (exact, M4): $dY_C = s_C(T(t))\,dX$ with conversion $X = 1 - Y$, so the char yield is the average of $s_C$ over the temperatures at which conversion happens. With $E_C$ smallest and $T \le T_F$,
# $Y_C \ge s_C(T_F)$ for any heat-up that stays at or below $T_F$ and is held there until all the wood has reacted; on a linear ramp the conversion moves to higher $T$ as $\beta$ grows, so $Y_C(\beta)$ falls strictly toward $s_C(T_F)$ and crosses a threshold at most once ($\beta^{\ast}$).
# For [92], $Y_C \ge (1 - X_{450})\min(s_C(450\,\mathrm{K}), s_C(T_F))$, with $X_{450}$ the conversion reached at 450 K (unimodal $s_C$). This weighted-average bound is a standard property of parallel first-order reactions; the page does not claim it is new.
#
# **Table 2 chain** (p. 58; p. 57 builds it on Bradbury et al. [91], and Fig. 11, p. 62, shows their scheme with an added tar-cracking step K4 that the page leaves out; Table 2 itself is Miller and Bellan's [118], with Bradbury's cellulose constants, p. 57). For each component $C$: $C \xrightarrow{k_1} A$, $A \xrightarrow{k_2}$ tar, $A \xrightarrow{k_3} \nu_C$ char $+ (1-\nu_C)$ gas:
#
# $$\frac{dC}{dt} = -k_1 C, \quad \frac{dA}{dt} = k_1 C - (k_2 + k_3) A, \quad \frac{d\,\mathrm{char}}{dt} = \nu_C k_3 A, \quad \frac{d\,\mathrm{tar}}{dt} = k_2 A, \quad \frac{d\,\mathrm{gas}}{dt} = (1-\nu_C) k_3 A .$$
#
# Isothermally every $C$ passes through $A$, so char $= \nu_C k_3/(k_2 + k_3)$ whatever $k_1$. Under a rising temperature a finite $k_1$ delays the birth of $A$ to higher temperature, so with $E_3 < E_2$ (all three components) the char is lower than in the limit $k_1 \to \infty$ (M5).
#
# | symbol | code | meaning |
# |---|---|---|
# | $A_i$, $E_i$ | `P["sets"][s]["paths"][i]` | Table 1 constants of set `s`, path `i` (s^-1, kJ/mol) |
# | $k$ global | `P["sets"][s]["glob"]` | Table 1 printed global constant |
# | $s_i(T)$ | `cf.selectivity` | isothermal yield $k_i/k$ |
# | $Y_C(\beta)$ | `M.BatchMarch`, `cf.YC` | char yield after heat-up and hold (pymrm march; quadrature) |
# | $T_{15}$, $\beta^{\ast}$ | `cf.T15`, `part_betastar` | where $s_C$ and $Y_C$ equal the threshold |
# | $k_1, k_2, k_3, \nu_C$ | `P["chain"][c]` | Table 2 constants of component `c` |
#
# **Ambiguities and misprints the page relies on** (each checked on the page images):
# - **[14]'s fourth constant $k_W$** (printed in the mechanism $k = k_C + k_T + k_G + k_W$) is read here as a moisture-evaporation rate: p. 68 cites [14] for the activation energy of moisture evaporation. The page uses three dry-wood paths and shows the four-path reading as an alternative in R1.
# - **[97]**: the printed global $k$ and the sum of the printed path constants disagree at the low end of the TGA range (R1). The [97] lines of Figs. 3 and 4 are drawn as $k_i$ over the printed global $k$ (R2); the page's model uses $\sum k$ (the mechanism printed in the same row), which conserves mass, and reports the global-$k$ reading as an alternative.
# - **[92]** prints both individual paths and a lumped pair; the page uses the individual paths (three products, Fig. 1). **[99]** prints two global fits, (a) and (b); the page uses the three paths and compares their sum with fit (b) in R1.
# - Table 1's caption says "(same data as in Fig. 1)"; the data are plotted in Fig. 2 (p. 51: "Table 1 and Fig. 2 present a summary"). Fig. 1's caption says "(activation energies are expressed as cal/mol)" but the figure prints no activation energy. Table 1 prints "Ward and Brashlaw [64]"; the reference list has Braslaw. None of these changes a number on this page.
# - The review prints no gas constant: $R$ is a page choice (below).

# %% [markdown]
# ## Parameters and assumptions
#
# Every constant of Tables 1 and 2 is read from the CSVs (below); each is "Author (Ref.) as printed in Di Blasi (2008) Table 1 or 2", and no origin paper was consulted. The page's own choices are labelled CHOSEN.

# %%
T1 = load_data("diblasi-2008-table1.csv", page=PAGE, dtype=str)
T2 = load_data("diblasi-2008-table2.csv", page=PAGE, dtype=str)
P0 = cf.constants(T1, T2)
fmt = cf.fmt
rows_ = [
    ("$R$", f"{P0['R']}", "J mol$^{-1}$ K$^{-1}$", "CHOSEN: the CODATA 2018 value; the review prints no $R$. The break table shows how a rounded value moves the temperature roots"),
    ("$T_0$", f"{P0['T0']:g}", "K", "CHOSEN start of the heat-up (room temperature)"),
    ("$T_F$", f"{P0['TF']:g}", "K", "CHOSEN: the review's \"about 770 K\" (pp. 48-49) made sharp; $T_{15}$ in R3 shows how the verdict moves with $T_F$"),
    ("threshold", f"{P0['threshold']:g}", "-", "CHOSEN: char yield of the p. 54 verdict, \"typical char yields are below 15%\", made sharp"),
    ("$\\beta$ grid", f"{len(P0['beta_grid'])} values, {min(P0['beta_grid']):g} to {max(P0['beta_grid']):g}", "K s$^{-1}$", "CHOSEN: four per decade; named values " + ", ".join(fmt(b) for b in P0["beta_named"])),
    ("hold", f"{P0['hold_efolds']:g} e-folds", "-", "CHOSEN: the hold at $T_F$ lasts this many times the slowest decay time, so the unconverted rest is below $e^{-30}$ of the solid left at the end of the ramp"),
    ("$T$ windows", f"[{P0['T_state'][0]:g}, {P0['T_state'][1]:g}]; [{P0['T_scan'][0]:g}, {P0['T_scan'][1]:g}]; [{P0['T_order'][0]:g}, {P0['T_order'][1]:g}]; [{P0['T_cross'][0]:g}, {P0['T_cross'][1]:g}]", "K",
     "CHOSEN: the p. 54 statements (the ends of Fig. 3's lines); $T_{15}$ and the [92] infimum; the Table 2 ordering; the $k_1 = k_2 + k_3$ scan"),
]
display(Markdown("| quantity | value | unit | role |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows_)))
say("**Assumptions (CHOSEN):** kinetic control, one uniform sample temperature, no heat or mass transfer and no secondary tar cracking (Di Blasi's transport caveats apply to any real particle); a linear heat-up from $T_0$ followed by a hold at $T_F$; "
    "[14] with its three dry-wood paths (no $k_W$); [92] by its individual paths; [99] by its three paths; [97] normalised by $\\sum k$; printed precision as half a unit of the last printed digit of each constant (corners, R3).")

# %% [markdown]
# ## The data
#
# Two table extractions and one small figure reading, each with its `.meta.yaml` sidecar: `diblasi-2008-table1.csv` (Table 1, p. 52; all 29 printed constants as strings) and `diblasi-2008-table2.csv` (Table 2, p. 58). Every mantissa
# and exponent was read from the page images, since the PDF's text layer drops the superscripts. `diblasi-2008-fig3-fig4-set97.csv` holds six values: the [97] lines of Figs. 3 and 4 at 550 and 725 K, read by eye on the page images (error about half a point; the findings of the review on these figures are in R2). No experimental point enters the page. The last file,
# `check_values.csv`, holds independent values of the page's quantities computed from the same equations by a script of the build plan (numpy, scipy and mpmath, no pymrm, no page code);
# `closed_form.py` and the model are asserted against it before the first claim.

# %%
for nm_ in ("diblasi-2008-table1.csv", "diblasi-2008-table2.csv", "diblasi-2008-fig3-fig4-set97.csv", "check_values.csv"):
    print(cite_data(load_meta(nm_, page=PAGE)))
tab = []
for s in cf.SETS:
    d = P0["sets"][s]
    g = d["glob"]
    tab.append(f"| [{s}] | " + " | ".join(f"{d['paths'][p][0]:.4g}, {d['paths'][p][1]:g}" for p in "CLG") + f" | {'-' if g is None else f'{g[0]:.4g}, {g[1]:g}'} |")
display(Markdown("Table 1, the five three-path sets ($A$ s$^{-1}$, $E$ kJ mol$^{-1}$; [14]'s tar path is printed $k_T$; [99]'s global constant is fit (b)):\n\n| set | $k_C$ | $k_L$ | $k_G$ | printed global $k$ |\n|---|---|---|---|---|\n" + "\n".join(tab)))
display(Markdown("Table 2 ($A$ s$^{-1}$, $E$ kJ mol$^{-1}$):\n\n| component | $k_1$ | $k_2$ | $k_3$ | $\\nu_C$ |\n|---|---|---|---|---|\n" + "\n".join(
    f"| {c} | " + " | ".join(f"{P0['chain'][c][k][0]:.3g}, {P0['chain'][c][k][1]:g}" for k in ("k1", "k2", "k3")) + f" | {P0['chain'][c]['nu']:g} |" for c in cf.COMPONENTS)))

# %% [markdown]
# ## PyMRM implementation
#
# `model.py` holds `BatchMarch`, a Crank-Nicolson march of many samples at once: each Table 1 set (four unknowns) and each Table 2 component (five unknowns) at each heating rate is one block of a block-diagonal linear
# system $y' = K(T(t))\,y$. The sparsity pattern of $K$ is assembled once in CSC form and only its data change with temperature. Each step is solved with `pymrm.newton` and the analytic Jacobian $I - \tfrac{h}{2}K$; the step is
# linear, so newton converges in its first iteration and confirms in its second. `success` is checked at every step, and the default `backward_tol` is kept because the mass fractions run from one down to underflow (pitfall P7).
# **The grid (CHOSEN):** $N$ uniform ramp steps (uniform in $T$, so every block of a march shares the ramp temperatures and the ramp end is a step boundary), $N$ steps over the first hold stage of 30/$k_{max}(T_F)$, and $N$ steps up to 30/$k_{min}(T_F)$ for a
# Table 2 component whose $k_1$ and $k_2 + k_3$ differ. Production values are the Richardson combination of $N$ = 1024 and 2048 at order 2, which V2 confirms. $\beta^{\ast}$ is the root of a Chebyshev interpolant (degree 8, in $\ln\beta$) of the
# marched $Y_C$ on the grid interval that brackets the threshold, found with `find_roots` and checked by a march at the root. `closed_form.py` is the second route (no import of `model.py`): selectivities, the E1 ramp integral, quadrature of the heat-up yields, Radau for the
# finite-$k_1$ chain, the corner method. **The contract:** every check value is reproduced before the first claim is registered.

# %%
_CACHE = {}


def _key(P, *extra):
    return json.dumps([P, extra], sort_keys=True, default=str)


def march_cached(P, blocks_spec, N, theta=0.5, gas_nu_defect=False):
    """(``gas_nu_defect``, break table only: the chain's gas path gets nu_C k3 and the one-component gas path a yield of 0.99.)"""
    """March a list of block specs (('set', s, beta) or ('chain', c, beta, k1_inf)) with N steps; cached per input."""
    key = _key(P, blocks_spec, N, theta, gas_nu_defect)
    if key not in _CACHE:
        TFr = P["TF"] + P.get("overshoot_K", 0.0)
        blocks = []
        for sp_ in blocks_spec:
            if sp_[0] == "set":
                blocks.append(M.one_component_block(cf.paths(P, sp_[1]), sp_[2], P["T0"], TFr, P["hold_efolds"], gas_yield=0.99 if gas_nu_defect else 1.0))
            else:
                blocks.append(M.chain_block(P["chain"][sp_[1]], sp_[2], P["T0"], TFr, P["hold_efolds"], k1_inf=sp_[3], gas_nu_defect=gas_nu_defect))
        bm = M.BatchMarch(blocks, P["R"])
        r = bm.march(N, theta=theta)
        vals = [bm.value(r["y"], i, "C" if sp_[0] == "set" else "char") for i, sp_ in enumerate(blocks_spec)]
        rest = [bm.value(r["y"], i, "Y" if sp_[0] == "set" else "C") for i, sp_ in enumerate(blocks_spec)]
        _CACHE[key] = dict(v=np.array(vals), companion=r["companion"], rest=np.array(rest), nit=r["newton_iterations"])
    return _CACHE[key]


def richardson(P, spec, levels=(1024, 2048), **kw):
    """Richardson combination at order 2 of the two finest levels."""
    a, b = (march_cached(P, spec, N, **kw)["v"] for N in levels)
    return b + (b - a) / 3.0


CH = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
FIG97 = load_data("diblasi-2008-fig3-fig4-set97.csv", page=PAGE)       # [97] lines of Figs. 3 and 4 at 550 and 725 K, read from the page images
DRAWN97 = {(int(r_.T_K), r_.product[0].upper()): float(r_.yield_wt_percent) for r_ in FIG97.itertuples()}
t0 = time.time()
V_SPEC = [("set", "99", 10.0), ("chain", "cel", 1.0, False)]
v64 = march_cached(P0, V_SPEC, 64)["v"]
BSC = {s: [cf.beta_star(Q, s, n_scan=8) for Q in cf.corners(P0, s, factor=1.0)] for s in ("97", "99")}
CHECK_ROWS = cf.check_rows(P0, {"V_cn_N64_YC_99_b10": v64[0], "V_cn_N64_char_cel_b1": v64[1]}, beta_star_corners=BSC)
CHECK_DEV = assert_check_values(CHECK_ROWS, page=PAGE)
T_CHECK = time.time() - t0
print(f"{len(CHECK_ROWS)} check rows reproduced by the second routes and the N = 64 march, largest relative deviation {max(abs(v) for v in CHECK_DEV.values()):.1e} (here {T_CHECK:.0f} s)")

# %%
SIGN_STATEMENTS = [("14", "L", +1), ("14", "G", +1), ("99", "L", +1), ("99", "G", +1), ("92", "G", -1), ("97", "L", -1)]


def part_r1(P):
    out = {}
    for s in cf.SETS:
        for T in P["sets"][s]["range"]:
            out[f"r1_ratio_{s}_{T:.0f}K"] = float(cf.ratio_sum_global(P, s, T))
    T97 = P["sets"]["97"]["range"][0]                    # low end of [97]'s printed TGA range
    band = [float(cf.ratio_sum_global(Q, "97", T97)) for Q in cf.corners(P, "97", with_glob=True, factor=1.0)]
    out["r1_97_553K_band_lo"], out["r1_97_553K_band_hi"] = min(band), max(band)
    for T in P["T_state"]:
        out[f"r1_sC_14_kW_{T:.0f}K"] = float(cf.selectivity(P, "14", T, with_kW=True)["C"])
    out["r1_sC_14_kW_max"] = max(out[f"r1_sC_14_kW_{T:.0f}K"] for T in P["T_state"])
    return out


def sign_margins(P, norm97):
    """Signed apparent activation energies (kJ/mol) of s_i between 550 and 725 K for the six p. 54 sign statements: positive when the statement holds on [550, 725] K.

    The value is the apparent activation energy of s_i between 550 and 725 K (its sign is the statement's sign): R ln(s_i(725)/s_i(550)) / (1/550 - 1/725).
    """
    Ta, Tb = P["T_state"]
    m = []
    for s, p, sg in SIGN_STATEMENTS:
        norm = norm97 if s == "97" else "sum"
        r = np.log(cf.selectivity(P, s, Tb, norm=norm)[p] / cf.selectivity(P, s, Ta, norm=norm)[p])
        m.append(sg * P["R"] * r / (1.0 / Ta - 1.0 / Tb) / 1e3)
    return np.array(m)


def part_r2(P):
    out = {}
    Ta, Tb = P["T_state"]
    for s in cf.SETS:
        for T in P["T_state"]:
            for p, v in cf.selectivity(P, s, T).items():
                out[f"r2_s{p}_{s}_{T:.0f}K"] = float(v)
    for T in P["T_state"]:
        g = cf.selectivity(P, "97", T, norm="global")
        for p, v in g.items():
            out[f"r2_s{p}_97g_{T:.0f}K"] = float(v)
        out[f"r2_sum_97g_{T:.0f}K"] = float(sum(g.values()))
    ms, mg = sign_margins(P, "sum"), sign_margins(P, "global")
    out["r2_signs_sum"], out["r2_signs_global"] = int((ms > 0).sum()), int((mg > 0).sum())
    out["_m_signs_sum"], out["_m_signs_global"] = float(np.min(np.abs(ms))), float(np.min(np.abs(mg)))
    out["_signs_sum"], out["_signs_global"] = ms, mg
    out["r2_dsL_97g_points"] = 100 * (out[f"r2_sL_97g_{Tb:.0f}K"] - out[f"r2_sL_97g_{Ta:.0f}K"])
    out["r2_dsL_97_points"] = 100 * (out[f"r2_sL_97_{Tb:.0f}K"] - out[f"r2_sL_97_{Ta:.0f}K"])
    for s in cf.SETS:
        out[f"r2_drop_{s}_points"] = 100 * (out[f"r2_sC_{s}_{Ta:.0f}K"] - out[f"r2_sC_{s}_{Tb:.0f}K"])
    fig3 = sorted(("14", "92", "97", "99"), key=lambda s: -out[f"r2_drop_{s}_points"])
    d = [out[f"r2_drop_{s}_points"] for s in fig3]
    out["r2_drop_top2_is_97_99"] = int(set(fig3[:2]) == {"97", "99"})
    out["_m_drop"] = d[1] - d[2]
    out["_drop_order"] = fig3
    return out


def part_r2pk(P):
    """The [92] char maximum: the root of E_C = Ebar(T) on the scan window."""
    Tp = cf.T_peak(P)
    return {"r2_Tpk_92_K": Tp, "r2_sC_92_Tpk": float(cf.selectivity(P, "92", Tp)["C"])}


def split_signed(P, factor=None):
    """Signed distances of s_C(TF) from the threshold, positive on the side of verdict (b), at the printed values and all corners."""
    side = {"97": -1.0, "99": -1.0, "14": 1.0, "95": 1.0, "92": 1.0}
    pv = np.array([side[s] * (cf.selectivity(P, s, P["TF"])["C"] - P["threshold"]) for s in cf.SETS])
    cv = np.array([side[s] * (cf.selectivity(Q, s, P["TF"])["C"] - P["threshold"]) for s in cf.SETS for Q in cf.corners(P, s, factor=factor)])
    return pv, cv


def part_r3c(P):
    out = {}
    TF = P["TF"]
    for s in cf.SETS:
        out[f"r3_floor_{s}"] = float(cf.selectivity(P, s, TF)["C"])
        v = [float(cf.selectivity(Q, s, TF)["C"]) for Q in cf.corners(P, s, factor=1.0)]
        out[f"r3_floor_{s}_band_lo"], out[f"r3_floor_{s}_band_hi"] = min(v), max(v)
    for s in ("14", "95", "97", "99"):
        out[f"r3_T15_{s}_K"] = cf.T15(P, s)
    pv, cv = split_signed(P)
    out["r3_split_sets"], out["r3_split_corners"] = int((pv > 0).sum()), int((cv > 0).sum())
    out["_n_corners"] = cv.size
    out["_m_split_sets"], out["_m_split_corners"] = float(np.min(np.abs(pv))), float(np.min(np.abs(cv)))
    out["r3_92_inf"] = cf.sC_limit(P, "92")
    out["r3_92_inf_corner_lo"] = min(cf.sC_limit(Q, "92") for Q in cf.corners(P, "92", factor=1.0))
    out["r3_92_sC_450K"] = float(cf.selectivity(P, "92", 450.0)["C"])
    I450 = sum(float(cf.ramp_integral(AE, 450.0, P["T0"], P["R"])) for AE in cf.paths(P, "92").values())
    out["r3_92_X450_b0.01"] = -np.expm1(-I450 / min(P["beta_grid"]))
    out["r3_92_bound"] = (1.0 - out["r3_92_X450_b0.01"]) * min(out["r3_92_sC_450K"], out["r3_floor_92"])
    return out


def part_r3bc(P, corners_done=None):
    out = {}
    for s in ("97", "99"):
        v = corners_done[s] if corners_done else [cf.beta_star(Q, s, n_scan=8) for Q in cf.corners(P, s, factor=1.0)]
        out[f"r3_bstar_{s}_corner_lo"], out[f"r3_bstar_{s}_corner_hi"] = min(v), max(v)
    return out


GRID_SPEC = [("set", s, b) for s in cf.SETS for b in P0["beta_grid"]]


def part_grid(P):
    """Heat-up char of the five sets on the beta grid (CN, Richardson on N = 1024, 2048): verdicts (a), (c) bracket, (d)."""
    spec = [("set", s, b) for s in cf.SETS for b in P["beta_grid"]]
    nb = len(P["beta_grid"])
    Y = richardson(P, spec).reshape(len(cf.SETS), nb)
    out = {"_Y": Y}
    gaps, ok, marg = [], 0, []
    for i, s in enumerate(cf.SETS):
        for b in P["beta_named"]:
            j = int(np.flatnonzero(np.isclose(P["beta_grid"], b))[0])
            out[f"r3_YC_{s}_b{fmt(b)}"] = Y[i, j]
            gaps.append(abs(Y[i, j] - CH[f"R3_YC_{s}_b{fmt(b)}"]))
        if s != "92":
            floor = float(cf.selectivity(P, s, P["TF"])["C"])
            above = Y[i] - floor
            dec = np.concatenate([[np.inf], Y[i, :-1] - Y[i, 1:]])
            ok += int(np.sum((above > 0) & (dec > 0)))
            marg += [above.min(), dec.min()]
            out[f"_floor_margin_{s}"] = float(above.min())
    out["v1_gap_YC_named"] = max(gaps)
    out["r3_a_count"] = ok
    out["_m_a"] = float(min(marg))
    out["r3_92_grid_min"] = float(Y[0].min())
    for s in ("97", "99"):
        i = cf.SETS.index(s)
        out[f"r3_bracket_{s}"] = float(min(Y[i, 0] - P["threshold"], P["threshold"] - Y[i, -1]))
    return out


R4_BETAS = (0.01, 1.0, 100.0)
CHAIN_SPEC = [("chain", c, b, k1) for c in cf.COMPONENTS for b in R4_BETAS for k1 in (False, True)]


def part_chain(P):
    """Table 2 heat-up char, finite k1 and k1 -> inf (CN, Richardson on N = 1024, 2048): R4 sign and ordering."""
    v = richardson(P, CHAIN_SPEC)
    out, gaps, diffs = {}, [], []
    for (_, c, b, k1), x in zip(CHAIN_SPEC, v):
        name = f"r4_char_{'k1inf_' if k1 else ''}{c}_b{fmt(b)}"
        out[name] = x
        gaps.append(abs(x - CH[f"R4_char_{'k1inf_' if k1 else ''}{c}_b{fmt(b)}"]))
    for c in cf.COMPONENTS:
        for b in R4_BETAS:
            out[f"r4_k1effect_{c}_b{fmt(b)}_points"] = d = 100 * (out[f"r4_char_{c}_b{fmt(b)}"] - out[f"r4_char_k1inf_{c}_b{fmt(b)}"])
            diffs.append(d)
    out["v1_gap_R4"] = max(gaps)
    out["r4_k1effect_negative"] = int(np.sum(np.array(diffs) < 0))
    out["_m_k1effect"] = float(np.min(np.abs(diffs)))
    om = [min(out[f"r4_char_lig_b{fmt(b)}"] - out[f"r4_char_hem_b{fmt(b)}"], out[f"r4_char_hem_b{fmt(b)}"] - out[f"r4_char_cel_b{fmt(b)}"]) for b in R4_BETAS]
    out["r4_order_heatup"] = int(np.sum(np.array(om) > 0))
    out["_m_order_heatup"] = float(np.min(np.abs(om)))
    return out


def scan_min(f, lo, hi, n=401):
    """Minimum of f on [lo, hi]: a scan of the whole window refined by a bounded minimisation around the best node."""
    x = np.linspace(lo, hi, n)
    y = np.array([f(t) for t in x])
    j = int(np.argmin(y))                    # scan node only: refined below or kept when it is a window end
    if j in (0, n - 1):
        return float(x[j]), float(y[j])
    r = minimize_scalar(f, bounds=(x[j - 1], x[j + 1]), method="bounded", options=dict(xatol=1e-10))
    return float(r.x), float(r.fun)


def part_r4c(P):
    out = {}
    for c in cf.COMPONENTS:
        out[f"r4_iso_{c}_TF"] = float(cf.chain_iso(P, c, P["TF"]))
    for c in ("cel", "hem"):
        out[f"r4_Tx_{c}_K"] = cf.T_cross(P, c)
    out["r4_lig_roots"] = cf.roots_count(lambda T: cf.ln_k1_over_k23(P, "lig", T), *P["T_cross"])
    out["r4_lig_min_ln"] = scan_min(lambda T: float(cf.ln_k1_over_k23(P, "lig", T)), *P["T_cross"])[1]
    out["_lig_ln_ends"] = [float(cf.ln_k1_over_k23(P, "lig", T)) for T in P["T_cross"]]
    lo, hi = P["T_order"]
    out["r4_iso_min_lig_hem"] = scan_min(lambda T: float(cf.chain_iso(P, "lig", T) - cf.chain_iso(P, "hem", T)), lo, hi)[1]
    out["r4_iso_min_hem_cel"] = scan_min(lambda T: float(cf.chain_iso(P, "hem", T) - cf.chain_iso(P, "cel", T)), lo, hi)[1]
    out["_iso_450"] = {c: float(cf.chain_iso(P, c, lo)) for c in cf.COMPONENTS}
    return out


def part_fig(P, norm="global"):
    """Distance in points between the [97] lines drawn in Figs. 3 and 4 and the isothermal yields of [97] at 550 K (and 725 K), normalised by ``norm``."""
    out = {}
    for T in (550, 725):
        sel = cf.selectivity(P, "97", T, norm=norm)
        gap = max(abs(100 * sel[p] - DRAWN97[(T, p)]) for p in "CLG")
        out["fig97_gap_550K_points" if T == 550 else "_fig97_gap_725K_points"] = float(gap)
        out[f"_fig97_char_{T}K"] = 100 * sel["C"]
    return out


def part_react(P):
    """Smallest fraction of cellulose or hemicellulose that is still unconverted at its k1 = k2 + k3 temperature, over the page's heating-rate grid."""
    f = []
    for c in ("cel", "hem"):
        Tx = cf.T_cross(P, c)
        I = float(cf.ramp_integral(P["chain"][c]["k1"], Tx, P["T0"], P["R"]))
        f += [math.exp(-I / b) for b in P["beta_grid"]]
    return {"r4_react_above_Tx_min": min(f)}


BSTAR_LEVELS = (512, 1024, 2048)
CHEB_DEG = 8


def part_betastar(P, theta=0.5):
    """beta* of [97] and [99] on the CN march at three levels: the bracketing grid interval from N = 512, a Chebyshev interpolant
    of Y_C in ln(beta) on it, find_roots (exactly one root), a march at the root as the check of the interpolant."""
    out = {}
    grid = np.array(P["beta_grid"])
    coarse = march_cached(P, [("set", s, b) for s in ("97", "99") for b in grid], BSTAR_LEVELS[0], theta=theta)["v"].reshape(2, -1)
    vals, resid = {s: {} for s in ("97", "99")}, 0.0
    for N in BSTAR_LEVELS:
        spec, lims = [], {}
        for i, s in enumerate(("97", "99")):
            ch_ = np.flatnonzero(np.diff(np.sign(coarse[i] - P["threshold"])))
            if len(ch_) != 1:
                raise ValueError(f"beta* [{s}]: {len(ch_)} sign changes of Y_C - threshold on the grid")
            lo, hi = np.log(grid[ch_[0]]), np.log(grid[ch_[0] + 1])
            nodes = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos(np.pi * (np.arange(CHEB_DEG + 1) + 0.5) / (CHEB_DEG + 1))
            lims[s] = (lo, hi, nodes)
            spec += [("set", s, float(np.exp(x))) for x in nodes]
        Yn = march_cached(P, spec, N, theta=theta)["v"].reshape(2, -1)
        roots = []
        for i, s in enumerate(("97", "99")):
            lo, hi, nodes = lims[s]
            cheb = C_.Chebyshev.fit(nodes, Yn[i], CHEB_DEG, domain=[lo, hi])
            r = find_roots(lambda x: cheb(x) - P["threshold"], lo, hi, n_scan=16)
            if len(r["roots"]) != 1:
                raise ValueError(f"beta* [{s}] at N = {N}: {len(r['roots'])} roots of the interpolant")
            vals[s][N] = float(np.exp(r["roots"][0]))
            roots.append(("set", s, vals[s][N]))
        chk = march_cached(P, roots, N, theta=theta)["v"]
        resid = max(resid, float(np.max(np.abs(chk - P["threshold"]))))
    if resid > 1e-11:
        raise ValueError(f"beta* interpolant misses the threshold by {resid:.1e} at its root")
    out["_bstar_resid"] = resid
    for s in ("97", "99"):
        st = observed_orders(lambda n: vals[s][n], BSTAR_LEVELS)
        q1, q2 = vals[s][BSTAR_LEVELS[1]], vals[s][BSTAR_LEVELS[2]]
        out[f"r3_bstar_{s}"] = q2 + (q2 - q1) / 3.0
        out[f"v2_bstar_order_{s}"] = st["orders"][0]
        out[f"_bstar_levels_{s}"] = [vals[s][n] for n in BSTAR_LEVELS]
    out["v1_gap_bstar_rel"] = max(abs(out[f"r3_bstar_{s}"] / CH[f"R3_betastar_{s}_K_per_s"] - 1.0) for s in ("97", "99"))
    return out


THR_SHIFT = (-0.01, 0.01)


def part_bthr(P, theta=0.5):
    """beta* of [97] and [99] at the CHOSEN threshold moved down and up by one percentage point (the same machinery as ``part_betastar``)."""
    out = {}
    for sh, tag in zip(THR_SHIFT, ("lo", "hi")):
        b = part_betastar(cf.perturb(P, threshold=P["threshold"] + sh), theta=theta)
        for s in ("97", "99"):
            out[f"r3_bstar_{s}_thr_{tag}"] = b[f"r3_bstar_{s}"]
    return out


V2_CASES = [("99_b10", ("set", "99", 10.0), "T_YC_99_b10", "V_cn_N64_YC_99_b10"), ("99_b1", ("set", "99", 1.0), "R3_YC_99_b1", None),
            ("97_b100", ("set", "97", 100.0), "R3_YC_97_b100", None), ("cel_b1", ("chain", "cel", 1.0, False), "R4_char_cel_b1", "V_cn_N64_char_cel_b1"),
            ("cel_b100", ("chain", "cel", 100.0, False), "R4_char_cel_b100", None)]
V2_LEVELS = tuple(64 * 2 ** j for j in range(6))


def part_v2(P, theta=0.5, local_richardson=False, gas_nu_defect=False):
    spec = [c[1] for c in V2_CASES]
    runs = {N: march_cached(P, spec, N, theta=theta, gas_nu_defect=gas_nu_defect) for N in V2_LEVELS}
    out = {"_ladders": {}}
    for i, (name, _, ref, lvl0) in enumerate(V2_CASES):
        q = {N: runs[N]["v"][i] for N in V2_LEVELS}
        levels = V2_LEVELS
        if local_richardson:                  # defect: Richardson applied at every level of the ladder
            q = {N: q[N] + (q[N] - q[N // 2]) / 3.0 for N in V2_LEVELS[1:]}
            levels = V2_LEVELS[1:]
        st = observed_orders(lambda n: q[n], levels)
        rich = q[levels[-1]] + (q[levels[-1]] - q[levels[-2]]) / 3.0
        est = abs(q[levels[-1]] - rich)
        out[f"v2_order_min_{name}"], out[f"v2_order_max_{name}"] = min(st["orders"]), max(st["orders"])
        out[f"v2_gap_{name}"] = abs(rich - CH[ref])
        out[f"v2_gap_over_est_{name}"] = out[f"v2_gap_{name}"] / est
        if lvl0 and not local_richardson:
            out[f"v2_level0_gap_{name}"] = abs(q[V2_LEVELS[0]] / CH[lvl0] - 1.0)
        comp = max(float(runs[N]["companion"][i]) for N in V2_LEVELS)
        finest = abs(q[levels[-1]] - q[levels[-2]])
        out[f"v2_companion_{name}"] = comp
        out[f"v2_companion_over_finest_{name}"] = comp / finest
        out["_ladders"][name] = dict(N=list(levels), q=[q[n] for n in levels], orders=st["orders"])
    return out


def part_v1(P, gas_nu_defect=False):
    """Structural identities: CN at constant T keeps every path ratio at any N (isothermal runs, beta = inf); units."""
    gap = 0.0
    TFr = P["TF"]
    blocks = [M.one_component_block(cf.paths(P, s), np.inf, P["T0"], TFr) for s in cf.SETS] + [M.chain_block(P["chain"][c], np.inf, P["T0"], TFr, gas_nu_defect=gas_nu_defect) for c in cf.COMPONENTS]
    bm = M.BatchMarch(blocks, P["R"])
    for N in (16, 64):
        r = bm.march(N)
        for i, s in enumerate(cf.SETS):
            gap = max(gap, abs(bm.value(r["y"], i, "C") / (1.0 - bm.value(r["y"], i, "Y")) - cf.selectivity(P, s, TFr)["C"]))
        for j, c in enumerate(cf.COMPONENTS):
            i = len(cf.SETS) + j
            prod = sum(bm.value(r["y"], i, k) for k in ("char", "tar", "gas"))
            gap = max(gap, abs(bm.value(r["y"], i, "char") / prod - cf.chain_iso(P, c, TFr)))
    units = 0.0
    for T in (550.0, 770.0, 1000.0):
        for s in cf.SETS:
            for AE in cf.paths(P, s).values():
                units = max(units, abs(cf.rate_cal(AE, T, P["R"]) / cf.rate(AE, T, P["R"]) - 1.0))
        for c in cf.COMPONENTS:
            for k in ("k1", "k2", "k3"):
                units = max(units, abs(cf.rate_cal(P["chain"][c][k], T, P["R"]) / cf.rate(P["chain"][c][k], T, P["R"]) - 1.0))
    return {"v1_iso_ratio_gap": gap, "v3_units_gap": units}

# %% [markdown]
# ## Results
#
# ### R1. Table 1 as one model family
#
# The five three-path sets, and the consistency of each printed global constant with the sum of its printed path constants at the ends of the set's printed temperature range (M8); the half-unit band for [97] at 553 K
# moves all eight printed strings of the row by half a unit of their last digit, at every sign corner. [14]'s $k_W$ as a fourth path is the alternative reading.

# %%
t0 = time.time()
R1 = part_r1(P0)
print(f"{'set':<6} {'T (K)':>6} {'sum k / printed k':>18}")
for s in cf.SETS:
    for T in P0["sets"][s]["range"]:
        print(f"[{s}]{'':<2} {T:6.0f} {R1[f'r1_ratio_{s}_{T:.0f}K']:18.5f}")
r97 = P0["sets"]["97"]["range"]
say("[97] at <<t0:g>> K: the sum of its paths is <<r:.4f>> times its printed global $k$; over the <<nc:d>> half-unit corners the ratio spans <<lo:.4f>> to <<hi:.4f>>, so the printed precision does not reach 1. "
    "At <<t1:g>> K, the top of the TGA range, the ratio is <<r6:.4f>> and at <<t2:g>> K it is <<r7:.5f>>; the band was evaluated at <<t0:g>> K only, so the page says nothing about the rest of the range. With $k_W$ as a fourth path, [14]'s isothermal char would be <<a:.2f>> % at 550 K and <<b:.2f>> % at 725 K, "
    "against the review's \"the char yields remain high (20-30%)\" for the sets other than [97] and [99] (p. 54); the page therefore treats $k_W$ as the moisture evaporation p. 68 attributes to [14].",
    t0=r97[0], t1=r97[1], t2=r97[2], r6=R1[f"r1_ratio_97_{r97[1]:.0f}K"], r=R1[f"r1_ratio_97_{r97[0]:.0f}K"], nc=2 ** 8, lo=R1["r1_97_553K_band_lo"], hi=R1["r1_97_553K_band_hi"], r7=R1[f"r1_ratio_97_{r97[2]:.0f}K"], a=100 * R1["r1_sC_14_kW_550K"], b=100 * R1["r1_sC_14_kW_725K"])
fig, ax = plt.subplots(figsize=(6.2, 4.2))
cols = dict(zip(cf.SETS, ["C0", "C1", "C2", "C3", "C4"]))
for s in cf.SETS:
    rg = P0["sets"][s]["range"]
    lo_, hi_ = (rg[0], rg[-1]) if rg else P0["T_state"]
    T_ = np.linspace(lo_, hi_, 50)
    ksum = sum(cf.rate(AE, T_, P0["R"]) for AE in cf.paths(P0, s).values())
    ax.plot(1e3 / T_, np.log(ksum), color=cols[s], label=f"[{s}] $k_C + k_L + k_G$")
    if P0["sets"][s]["glob"] is not None:
        ax.plot(1e3 / T_, np.log(cf.rate(P0["sets"][s]["glob"], T_, P0["R"])), "--", color=cols[s], lw=1)
ax.set_xlabel("1000/T (1/K)"); ax.set_ylabel("ln k (k in 1/s)")
ax.set_title("Table 1 re-plotted over each printed range ([14]: the window of the p. 54 statements, no range printed)\nsolid: sum of printed paths, dashed: printed global k", fontsize=8)
ax.legend(fontsize=7); fig.tight_layout()

# %% [markdown]
# ### R2. Isothermal selectivity and the p. 54 statements
#
# Di Blasi's p. 54 statements over Fig. 3-4's range: [14] and [99] "indicate that both liquid and gas yields increase with temperature"; "the gas [92] or the liquid [97] yields decrease as the temperature is increased
# (though, in the latter case, this is hardly evident)"; very high char for [95] at low temperature. The page counts the six sign statements between 550 and 725 K with the apparent activation energy of $s_i$ between 550 and 725 K (its sign is the statement's sign).

# %%
R2 = part_r2(P0)
FG = part_fig(P0)
R2.update(part_r2pk(P0))
print(f"{'set':<6} {'s_C 550':>8} {'s_L 550':>8} {'s_G 550':>8} {'s_C 725':>8} {'s_L 725':>8} {'s_G 725':>8}   (percent)")
for s in cf.SETS:
    print(f"[{s}]{'':<2} " + " ".join(f"{100 * R2[f'r2_s{p}_{s}_{T:.0f}K']:8.2f}" for T in P0["T_state"] for p in "CLG"))
print("[97] by printed k: " + " ".join(f"{100 * R2[f'r2_s{p}_97g_{T:.0f}K']:8.2f}" for T in P0["T_state"] for p in "CLG"))
say("The six sign statements hold for <<a:d>> of <<n:d>> with $\\sum k$ and for <<b:d>> of <<n:d>> when [97] is normalised by its printed global $k$ (smallest apparent activation energies of $s_i$ in magnitude <<ma:.2f>> and <<mb:.2f>> kJ/mol). "
    "With $\\sum k$, [97]'s liquid rises by <<ds:.2f>> points between <<ta:g>> and <<tb:g>> K; normalised by the printed $k$ it falls by <<dg:.2f>> points, a decrease of the sign p. 54 calls \"hardly evident\". Those normalised yields "
    "sum to <<s5:.4f>> at <<ta:g>> K and <<s7:.4f>> at <<tb:g>> K, so they cannot be a mass balance, but they are what Figs. 3 and 4 draw: read from the page images to about half a point, the [97] lines at <<ta:g>> K stand at <<dc:.1f>> % char, <<dl:.1f>> % liquid and <<dg2:.1f>> % gas, "
    "within <<fg:.2f>> points of the yields over the printed global $k$ (the sum of the paths gives <<sc:.1f>> % char there). The model of this page keeps the sum of the paths, which conserves mass; at <<tb:g>> K the two readings give char <<c2:.1f>> points apart. "
    "[92]'s char has its maximum at <<tp:.2f>> K (<<sp:.2f>> %), the root of $E_C = \\bar E(T)$. [95] gives <<s95:.1f>> % char at <<ta:g>> K, \"very high yields of char\", far below its printed range of <<r0:g>>-<<r1:g>> K.",
    n=len(SIGN_STATEMENTS), ta=P0["T_state"][0], tb=P0["T_state"][1], r0=P0["sets"]["95"]["range"][0], r1=P0["sets"]["95"]["range"][1], a=R2["r2_signs_sum"], b=R2["r2_signs_global"], ma=R2["_m_signs_sum"], mb=R2["_m_signs_global"], ds=R2["r2_dsL_97_points"], dg=-R2["r2_dsL_97g_points"],
    dc=DRAWN97[(550, "C")], dl=DRAWN97[(550, "L")], dg2=DRAWN97[(550, "G")], fg=FG["fig97_gap_550K_points"], sc=100 * R2["r2_sC_97_550K"], c2=100 * abs(R2["r2_sC_97_725K"] - R2["r2_sC_97g_725K"]),
    s5=R2["r2_sum_97g_550K"], s7=R2["r2_sum_97g_725K"], tp=R2["r2_Tpk_92_K"], sp=100 * R2["r2_sC_92_Tpk"], s95=100 * R2["r2_sC_95_550K"])
say("The review's reservations on [97] (p. 54): of [92] and [97] it says that they \"do not give predictions in qualitative agreement with experimental observation\" for liquid and gas, and it notes for [97] the \"evaluation of product yields at high temperature [97], when secondary reaction activity is not negligible\", "
    "and the \"absence of temperature measurement/control [92,97]\". Its objection to the liquid of [97] depends on the normalisation: with the sum of the paths the liquid yield rises by <<ds:.2f>> points between <<ta:g>> and <<tb:g>> K.",
    ds=R2["r2_dsL_97_points"], ta=P0["T_state"][0], tb=P0["T_state"][1])
say("Char drop from <<ta:g>> to <<tb:g>> K among the four Fig. 3 sets with path constants: " + ", ".join(f"[{s}] <<d{s}:.2f>>" for s in R2["_drop_order"]) + " points; the two largest are [97] and [99] by a margin of <<m:.2f>> points, "
    "the ranking consistent with \"only the kinetic constants of Refs. [97,99] predict a strong influence of temperature\". [95] (absent from Fig. 3 and fitted at <<r0:g>>-<<r1:g>> K) drops <<d95:.2f>> points, outside this ranking.",
    ta=P0["T_state"][0], tb=P0["T_state"][1], r0=P0["sets"]["95"]["range"][0], r1=P0["sets"]["95"]["range"][1], m=R2["_m_drop"], d95=R2["r2_drop_95_points"], **{f"d{s}": R2[f"r2_drop_{s}_points"] for s in ("14", "92", "97", "99")})
fig, ax = plt.subplots(figsize=(6.2, 4.0))
T_ = np.linspace(450.0, 1100.0, 400)
for s in cf.SETS:
    ax.plot(T_, 100 * cf.selectivity(P0, s, T_)["C"], color=cols[s], label=f"[{s}]")
ax.axhline(100 * P0["threshold"], color="k", ls=":", lw=1, label="threshold")
ax.axvline(P0["TF"], color="grey", ls="--", lw=1, label="$T_F$ (CHOSEN)")
ax.axvspan(*P0["T_state"], color="grey", alpha=0.1)
ax.set_xlabel("T (K)"); ax.set_ylabel("isothermal char yield $s_C$ (%)"); ax.legend(fontsize=7, ncol=2); fig.tight_layout()

# %% [markdown]
# ### R3. Heat-up to the final temperature: the message
#
# Each set heated at $\beta$ from $T_0$ to $T_F$ and held there until conversion is complete. The floor $s_C(T_F)$ is the exact lower bound of M4; $\beta^{\ast}$ is where $Y_C$ crosses the threshold; $T_{15}$ is where the isothermal char equals the threshold;
# the corner ranges move every printed constant of a set by half a unit of its last digit (M7). The corners are the worst case of rounding: the box of values that round to the printed strings. They do not measure the fit uncertainty of the constants, which the review does not print; for $\beta^{\ast}$ they are a corner range, not guaranteed extremes.

# %%
R3 = part_r3c(P0)
R3b = part_r3bc(P0, corners_done=BSC)       # the 64 corner beta* of each set, computed once before the check rows
T_R3C = time.time() - t0
t0 = time.time()
G = part_grid(P0)
T_GRID = time.time() - t0
t0 = time.time()
BS = part_betastar(P0)
BT = part_bthr(P0)
T_BSTAR = time.time() - t0
print(f"{'set':<6} {'s_C(TF)':>14} {'corner band':>17} {'T15 (K)':>9} " + " ".join(f"{'Y_C b=' + fmt(b):>11}" for b in P0["beta_named"]))
for i, s in enumerate(cf.SETS):
    t15 = f"{R3[f'r3_T15_{s}_K']:9.2f}" if s != "92" else f"{'-':>9}"
    print(f"[{s}]{'':<2} {R3[f'r3_floor_{s}']:14.5f} {R3[f'r3_floor_{s}_band_lo']:8.4f}-{R3[f'r3_floor_{s}_band_hi']:<8.4f} {t15} " + " ".join(f"{G[f'r3_YC_{s}_b{fmt(b)}']:11.6f}" for b in P0["beta_named"]))
print("s_C(TF) is a floor for [14], [95], [97], [99] (E_C lowest); for [92] it is not")
say("**[99] and [97] give char below the threshold only above $\\beta^{\\ast}$ = <<b99:.3f>> and <<b97:.3f>> K/s** (half-unit corner ranges <<l99:.2f>>-<<h99:.2f>> and <<l97:.2f>>-<<h97:.2f>> K/s). "
    "[14] and [95] stay above it at every heating rate: their floors are <<f14:.2f>> and <<f95:.2f>> % at $T_F$. [92] stays above it at every heating rate of the grid (verdict (d)); its $s_C(T_F)$ = <<f92:.2f>> % is not a floor, since $E_G < E_C$. [92]'s isothermal char never falls to the threshold above <<tl:g>> K "
    "(infimum $A_C/\\sum A$ = <<inf:.4f>>, approached as $T \\to \\infty$). The isothermal char reaches the threshold at $T_{15}$ = <<t14:.1f>>, <<t95:.1f>>, <<t97:.1f>> and <<t99:.1f>> K for [14], [95], [97], [99]: "
    "the split at $T_F$ would change only if $T_F$ moved past one of these. Moving the CHOSEN threshold down or up by one percentage point moves $\\beta^{\\ast}$ to <<u97l:.3f>> and <<u97h:.3f>> K/s ([97]) and <<u99l:.3f>> and <<u99h:.3f>> K/s ([99]), a spread comparable to the rounding corners.",
    b99=BS["r3_bstar_99"], b97=BS["r3_bstar_97"], l99=R3b["r3_bstar_99_corner_lo"], h99=R3b["r3_bstar_99_corner_hi"], l97=R3b["r3_bstar_97_corner_lo"], h97=R3b["r3_bstar_97_corner_hi"],
    f14=100 * R3["r3_floor_14"], f95=100 * R3["r3_floor_95"], f92=100 * R3["r3_floor_92"], inf=R3["r3_92_inf"], tl=P0["T_scan"][0],
    u97l=BT["r3_bstar_97_thr_lo"], u97h=BT["r3_bstar_97_thr_hi"], u99l=BT["r3_bstar_99_thr_lo"], u99h=BT["r3_bstar_99_thr_hi"], t14=R3["r3_T15_14_K"], t95=R3["r3_T15_95_K"], t97=R3["r3_T15_97_K"], t99=R3["r3_T15_99_K"])
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for i, s in enumerate(cf.SETS):
    ax.semilogx(P0["beta_grid"], 100 * G["_Y"][i], "o-", ms=3, color=cols[s], label=f"[{s}]")
    if s != "92":
        ax.axhline(100 * R3[f"r3_floor_{s}"], color=cols[s], ls="--", lw=0.8)
for s in ("97", "99"):
    ax.axvline(BS[f"r3_bstar_{s}"], color=cols[s], ls=":", lw=1)
    ax.axvspan(R3b[f"r3_bstar_{s}_corner_lo"], R3b[f"r3_bstar_{s}_corner_hi"], color=cols[s], alpha=0.08)
ax.axhline(100 * P0["threshold"], color="k", ls=":", lw=1)
ax.set_xlabel("heating rate β (K/s)"); ax.set_ylabel("char yield $Y_C$ after heat-up to $T_F$ and hold (%)")
ax.set_title("dashed: floors $s_C(T_F)$; dotted: threshold and β*; shaded: β* corner range", fontsize=8)
ax.legend(fontsize=7, ncol=3); fig.tight_layout()

# %% [markdown]
# ### R4. Table 2, the active-intermediate chain (secondary)
#
# The isothermal char of the chain does not depend on $k_1$; under a heat-up it does. p. 58: "the largest values are obtained for lignin, the minimum for cellulose and hemicellulose yields are bounded by the former two"; p. 66: the formation of the active intermediate
# "is however not rate-limiting".

# %%
t0 = time.time()
R4 = part_r4c(P0)
CHN = part_chain(P0)
T_R4 = time.time() - t0
say("Isothermal char at $T_F$: cellulose <<c:.5f>>, hemicellulose <<h:.5f>>, lignin <<l:.5f>>, whatever $k_1$. The ordering lignin > hemicellulose > cellulose holds at every temperature on [<<a:g>>, <<b:g>>] K (smallest gaps <<m1:.4f>> lignin minus hemicellulose and <<m2:.4f>> hemicellulose minus cellulose) "
    "and under the heat-up at <<no:d>> of <<nbt:d>> heating rates; every char falls with temperature since $E_3 < E_2$ for all three. The finite activation step lowers the heat-up char at <<nn:d>> of <<npair:d>> (component, $\\beta$) pairs:",
    nbt=len(R4_BETAS), npair=len(cf.COMPONENTS) * len(R4_BETAS),
    c=R4["r4_iso_cel_TF"], h=R4["r4_iso_hem_TF"], l=R4["r4_iso_lig_TF"], a=P0["T_order"][0], b=P0["T_order"][1], m1=R4["r4_iso_min_lig_hem"], m2=R4["r4_iso_min_hem_cel"],
    no=CHN["r4_order_heatup"], nn=CHN["r4_k1effect_negative"])
print(f"{'component':<10} " + " ".join(f"{'b=' + fmt(b) + ': finite, k1->inf, diff (points)':>40}" for b in R4_BETAS))
for c in cf.COMPONENTS:
    print(f"{c:<10} " + " ".join(f"{CHN[f'r4_char_{c}_b{fmt(b)}']:12.6f} {CHN[f'r4_char_k1inf_{c}_b{fmt(b)}']:12.6f} {CHN[f'r4_k1effect_{c}_b{fmt(b)}_points']:12.3f}  " for b in R4_BETAS))
say("$k_1 = k_2 + k_3$ at <<tc:.2f>> K for cellulose and <<th:.2f>> K for hemicellulose; for lignin $\\ln(k_1/(k_2 + k_3))$ runs from <<l0:.3f>> to <<l1:.3f>> on [<<a:g>>, <<b:g>>] K, with <<nr:d>> roots. "
    "So k1 exceeds k2 + k3, the page's reading of \"not rate-limiting\" (p. 66, said of the cellulose mechanism), above those temperatures only for cellulose and hemicellulose, and on the whole window for lignin.",
    tc=R4["r4_Tx_cel_K"], th=R4["r4_Tx_hem_K"], l0=R4["_lig_ln_ends"][0], l1=R4["_lig_ln_ends"][1], a=P0["T_cross"][0], b=P0["T_cross"][1], nr=R4["r4_lig_roots"])
RA = part_react(P0)
say("At the crossings k1 is small (<<kc:.1e>> and <<kh:.1e>> 1/s for cellulose and hemicellulose, time scales of <<tcs:.0f>> h and <<ths:.0f>> days), but the component has hardly reacted below them: at every heating rate of the page's grid at least <<fr:.1f>> % "
    "of the cellulose or hemicellulose is still unconverted at its crossing temperature, so the conversion takes place where k1 exceeds k2 + k3.",
    kc=float(cf.rate(P0["chain"]["cel"]["k1"], R4["r4_Tx_cel_K"], P0["R"])), kh=float(cf.rate(P0["chain"]["hem"]["k1"], R4["r4_Tx_hem_K"], P0["R"])),
    tcs=1 / float(cf.rate(P0["chain"]["cel"]["k1"], R4["r4_Tx_cel_K"], P0["R"])) / 3600, ths=1 / float(cf.rate(P0["chain"]["hem"]["k1"], R4["r4_Tx_hem_K"], P0["R"])) / 86400, fr=100 * RA["r4_react_above_Tx_min"])
fig, ax = plt.subplots(figsize=(6.2, 4.0))
bb = R4_BETAS
for j, c in enumerate(cf.COMPONENTS):
    ax.semilogx(bb, [100 * CHN[f"r4_char_{c}_b{fmt(b)}"] for b in bb], "o-", color=f"C{j}", label=f"{c}, finite $k_1$")
    ax.semilogx(bb, [100 * CHN[f"r4_char_k1inf_{c}_b{fmt(b)}"] for b in bb], "s--", color=f"C{j}", mfc="none", label=f"{c}, $k_1 \\to \\infty$")
    ax.axhline(100 * R4[f"r4_iso_{c}_TF"], color=f"C{j}", ls=":", lw=1)
ax.set_xlabel("heating rate β (K/s)"); ax.set_ylabel("char yield (% of the component)")
ax.set_title("dotted: isothermal char at $T_F$", fontsize=8); ax.legend(fontsize=7); fig.tight_layout()

# %% [markdown]
# ## Validation
#
# **V1 (second routes and identities).** The CN Richardson values against the check rows of the named $Y_C$, the Table 2 heat-up chars and $\beta^{\ast}$ (quadrature with the E1 ramp integral, Radau for the finite-$k_1$ chain), window 1e-8 absolute; at constant temperature CN keeps every path ratio at any $N$,
# so $Y_C/(1 - Y) = s_C$ and char/(char + tar + gas) $= \nu_C k_3/(k_2 + k_3)$ hold to round-off (an identity of the scheme; the gas-stoichiometry row moves it). **V2 (time step).** Ladders $N = 64 \cdot 2^j$, $j = 0, \dots, 5$, for [99] at 10 K/s (the test condition), [99] at 1 K/s, [97] at 100 K/s and cellulose at 1 and 100 K/s;
# orders from `observed_orders` with the window [1.9, 2.1] fixed before the run; Richardson within 1e-9 of the check value and within three Richardson estimates; level 0 reproduces the check rows of the numpy Crank-Nicolson march within 1e-11 (where such a row exists, as the level-0 column of the printed table shows);
# the round-off companion $\max|\sum y - 1|$ over every step at most 1e-12 and at least 100 times below the finest difference. $\beta^{\ast}$ at $N$ = 512, 1024, 2048: order in [1.9, 2.1], Richardson within 1e-8 (relative) of the check value.
# **V3 (units).** Every rate constant in kJ/mol with $R$ and in cal/mol with $R$/4.184 (structural).

# %%
t0 = time.time()
V1 = part_v1(P0)
V2 = part_v2(P0)
T_V = time.time() - t0
say("**V1.** Largest gap of the CN values to the check rows: <<a:.1e>> for the 20 named $Y_C$, <<b:.1e>> for the 18 Table 2 heat-up chars, and <<c:.1e>> (relative) for $\\beta^{\\ast}$. "
    "The isothermal path ratios hold to <<d:.1e>> at $N$ = 16 and 64 (identity). **V3.** The two unit systems give the same rate constants to <<e:.1e>> (identity).",
    a=G["v1_gap_YC_named"], b=CHN["v1_gap_R4"], c=BS["v1_gap_bstar_rel"], d=V1["v1_iso_ratio_gap"], e=V1["v3_units_gap"])
print(f"{'ladder':<10} {'orders (min..max)':>20} {'gap to check':>13} {'gap/estimate':>13} {'level-0 gap':>12} {'companion':>10} {'companion/finest':>17}")
for name, *_ in V2_CASES:
    o = V2["_ladders"][name]["orders"]
    print(f"{name:<10} {min(o):9.4f}..{max(o):<9.4f} {V2['v2_gap_' + name]:13.1e} {V2['v2_gap_over_est_' + name]:13.2f} "
          f"{V2.get('v2_level0_gap_' + name, float('nan')):12.1e} {V2['v2_companion_' + name]:10.1e} {V2['v2_companion_over_finest_' + name]:17.1e}")
say("$\\beta^{\\ast}$ ladder at $N$ = <<n>>: [97] <<a>> K/s (order <<oa:.3f>>), [99] <<b>> K/s (order <<ob:.3f>>); the interpolant meets the threshold at its root to <<r:.1e>> on every level.",
    n=", ".join(str(n) for n in BSTAR_LEVELS), a=", ".join(f"{x:.9f}" for x in BS["_bstar_levels_97"]), b=", ".join(f"{x:.9f}" for x in BS["_bstar_levels_99"]),
    oa=BS["v2_bstar_order_97"], ob=BS["v2_bstar_order_99"], r=BS["_bstar_resid"])
fig, ax = plt.subplots(figsize=(5.5, 4))
for name, *_ in V2_CASES:
    L = V2["_ladders"][name]
    ax.loglog(L["N"][1:], np.abs(np.diff(L["q"])), "o-", label=name)
nn_ = np.array([128.0, 2048.0])
ax.loglog(nn_, 1e-6 * (nn_ / 128.0) ** -2, "k:", label="slope -2")
ax.set_xlabel("steps per stage N"); ax.set_ylabel("|difference of successive levels|"); ax.legend(fontsize=7); fig.tight_layout()

# %% [markdown]
# ### Verdicts, fixed before the run (a miss is recorded, never re-windowed)
#
# (a) $Y_C(\beta) \ge s_C(T_F)$ for [14], [95], [97], [99] at all 25 heating rates of the grid, and $Y_C$ strictly decreasing along it; (b) $s_C(T_F)$ below the threshold for [97] and [99] and above it for [14], [95], [92], at the printed values and at all 64 corners of each set;
# (c) exactly one root of $Y_C$ = threshold on [1e-2, 1e4] K/s for [97] and [99], within 1e-8 (relative) of the check values, with $Y_C(10^{-2})$ above and $Y_C(10^{4})$ below the threshold; (d) [92]: the grid minimum of $Y_C$ above the threshold, the exact bound
# $(1 - X_{450})\,s_C(450\,\mathrm{K})$ at the slowest rate, and the infimum of $s_C$ above 450 K above the threshold at the printed values and at the corners; (e) $T_{15}$ within 1e-10 of the check values.

# %%
mg_a = G["_m_a"]
VERD = {}
VERD["a"] = G["r3_a_count"] == 100
VERD["b"] = R3["r3_split_sets"] == 5 and R3["r3_split_corners"] == R3["_n_corners"]
VERD["c"] = BS["v1_gap_bstar_rel"] <= 1e-8 and G["r3_bracket_97"] > 0 and G["r3_bracket_99"] > 0
VERD["d"] = G["r3_92_grid_min"] >= P0["threshold"] and R3["r3_92_inf"] > P0["threshold"] and R3["r3_92_inf_corner_lo"] > P0["threshold"]
t15gap = max(abs(R3[f"r3_T15_{s}_K"] / CH[f"R3_T15_{s}_K"] - 1.0) for s in ("14", "95", "97", "99"))
VERD["e"] = t15gap <= 1e-10
mm = lambda ok: "met" if ok else "missed"
say("(a) <<na:d>> of 100 grid points lie above their floor and below the value at the next slower rate; the smallest margin is <<ma:.2e>> (floor margins at <<bhi:g>> K/s: <<fm>>): **<<ra>>**. "
    "(b) <<nb:d>> of 5 sets and <<nc:d>> of <<ncc:d>> corners on their side of the threshold; smallest distances <<mb:.4f>> (printed values) and <<mc:.4f>> (corners): **<<rb>>**. "
    "(c) one root each, <<gc:.1e>> from the check values; the bracket holds by <<b97:.4f>> ([97]) and <<b99:.4f>> ([99]): **<<rc>>**. "
    "(d) [92] grid minimum <<gm:.5f>>; the exact bound at <<blo:g>> K/s is <<bd:.4f>> ($X_{450}$ = <<x:.3e>>); infimum <<inf:.6f>>, <<mi:.1e>> above the threshold, corner low <<cl:.6f>> (<<mcl:.1e>> above): **<<rd>>**. "
    "(e) $T_{15}$ within <<te:.1e>> of the check values: **<<re>>**.",
    blo=min(P0["beta_grid"]), bhi=max(P0["beta_grid"]), na=G["r3_a_count"], ma=mg_a, fm=", ".join(f"[{s}] {G[f'_floor_margin_{s}']:.2e}" for s in ("14", "95", "97", "99")), ra=mm(VERD["a"]),
    nb=R3["r3_split_sets"], nc=R3["r3_split_corners"], ncc=R3["_n_corners"], mb=R3["_m_split_sets"], mc=R3["_m_split_corners"], rb=mm(VERD["b"]),
    gc=BS["v1_gap_bstar_rel"], b97=G["r3_bracket_97"], b99=G["r3_bracket_99"], rc=mm(VERD["c"]),
    gm=G["r3_92_grid_min"], bd=R3["r3_92_bound"], x=R3["r3_92_X450_b0.01"], inf=R3["r3_92_inf"], mi=R3["r3_92_inf"] - P0["threshold"], cl=R3["r3_92_inf_corner_lo"],
    mcl=R3["r3_92_inf_corner_lo"] - P0["threshold"], rd=mm(VERD["d"]), te=t15gap, re=mm(VERD["e"]))

# %% [markdown]
# **Two readings that move beta* of [97].** Its verdict depends on the final temperature as well as on the heating rate, and on which constant consumes the solid. Both are computed below by the same quadrature as the page's beta*; no claim rests on them.

# %%
TF_SCAN = (710.0, 725.0, 750.0, 800.0)
BSTF = {s_: {} for s_ in ("97", "99")}
for s_ in BSTF:
    for tf_ in TF_SCAN:
        BSTF[s_][tf_] = cf.beta_star(cf.perturb(P0, TF=tf_), s_)
T15_97 = cf.T15(P0, "97")
try:
    cf.beta_star(cf.perturb(P0, TF=T15_97 - 0.5), "97")
    none_below = False
except ValueError:
    none_below = True
BS_GLOB = cf.beta_star_glob(P0, "97")
say("**Final temperature.** $\\beta^{\\ast}$ of [97] is <<a:.2f>> K/s at $T_F$ = <<t1:g>> K, <<b:.2f>> at <<t2:g>> K, <<c:.2f>> at <<t3:g>> K and <<d:.2f>> at <<t4:g>> K (<<f:.3f>> at the page's <<tf:g>> K); for $T_F$ below $T_{15}$ = <<t15:.2f>> K (the isothermal char there equals the threshold) the root search on 0.01 to 10000 K/s finds none, as it must when the isothermal char at $T_F$ is already above the threshold. "
    "For [99] it stays between <<l:.2f>> and <<h:.2f>> K/s over the same $T_F$. "
    "**Printed constants.** With the solid consumed at [97]'s printed global $k$ and char formed at its printed $k_C$, $\\beta^{\\ast}$ of [97] is <<g:.2f>> K/s instead of <<b97:.2f>> K/s, inside the rounding corners <<lo:.2f>> to <<hi:.2f>> K/s: the page keeps the sum of the paths and reports this reading as an alternative.",
    a=BSTF["97"][710.0], t1=710.0, b=BSTF["97"][725.0], t2=725.0, c=BSTF["97"][750.0], t3=750.0, d=BSTF["97"][800.0], t4=800.0, tf=P0["TF"], f=BS["r3_bstar_97"], t15=T15_97,
    l=min(BSTF["99"].values()), h=max(BSTF["99"].values()), g=BS_GLOB, b97=BS["r3_bstar_97"], lo=R3b["r3_bstar_97_corner_lo"], hi=R3b["r3_bstar_97_corner_hi"])
assert none_below and R3b["r3_bstar_97_corner_lo"] < BS_GLOB < R3b["r3_bstar_97_corner_hi"], "M3 and M4 as stated"

# %% [markdown]
# ## Claims and the break table
#
# Every number registered below has a break-table row that makes its own check fail, or is labelled structural with the reason. A row injects its defect through an argument (a constant of the tables, $R$, $T_F$, the hold, the
# corner width, the method's theta, the Richardson rule, a stoichiometric coefficient) into the same functions that compute the claims; only finite results are recorded.

# %%
PARTS = dict(fig=part_fig, react=part_react, r1=part_r1, r2=part_r2, r2pk=part_r2pk, r3c=part_r3c, r3bc=part_r3bc, grid=part_grid, chain=part_chain, r4c=part_r4c, bstar=part_betastar, bthr=part_bthr, v2=part_v2, v1=part_v1)
M0 = {}
for d_ in (R1, R2, R3, R3b, G, CHN, R4, BS, BT, V2, V1, FG, RA):
    M0.update({k: v for k, v in d_.items() if not k.startswith("_")})
STRUCT = {
    "v3_units_gap": "the same rate written in two unit systems: an identity no argument of the page moves",
}
MARGIN = {"r2_signs_sum": (R2["_m_signs_sum"], 0.1), "r2_signs_global": (R2["_m_signs_global"], 0.1), "r2_drop_top2_is_97_99": (R2["_m_drop"], 1.0),
          "r3_split_sets": (R3["_m_split_sets"], 5e-3), "r3_split_corners": (R3["_m_split_corners"], 5e-3), "r3_a_count": (G["_m_a"], 1e-6),
          "r4_k1effect_negative": (CHN["_m_k1effect"], 1e-3), "r4_order_heatup": (CHN["_m_order_heatup"], 1e-3), "r4_lig_roots": (min(R4["_lig_ln_ends"]), 0.1)}
BOUNDS = {
    "fig97_gap_550K_points": (None, 0.5, "tolerance", "the [97] lines of Figs. 3 and 4 at 550 K against the isothermal yields over the printed global k: half a point, the reading error of the sidecar"),
    "r1_97_553K_band_lo": (1.0, None, "theory", "the band of the [97] ratio at 553 K excludes 1 when its lower end exceeds 1"),
    "r1_sC_14_kW_max": (None, 0.02, "chosen", "the four-path [14] char stays below 2 % at both ends of the window, against the review's 20-30 % for the sets other than [97], [99]"),
    "r2_dsL_97g_points": (None, 0.0, "theory", "p. 54: [97]'s liquid decreases with temperature (normalised by the printed global k)"),
    "r3_92_inf": (0.15, None, "chosen", "verdict (d): the [92] infimum above the threshold"),
    "r3_92_inf_corner_lo": (0.15, None, "chosen", "verdict (d): the [92] infimum above the threshold at every corner"),
    "r3_bracket_97": (0.0, None, "chosen", "verdict (c): Y_C(1e-2) above and Y_C(1e4) below the threshold"),
    "r3_bracket_99": (0.0, None, "chosen", "verdict (c): Y_C(1e-2) above and Y_C(1e4) below the threshold"),
    "v1_gap_YC_named": (None, 1e-8, "tolerance", "CN Richardson against the quadrature check rows (absolute)"),
    "v1_gap_R4": (None, 1e-8, "tolerance", "CN Richardson against the quadrature and Radau check rows (absolute)"),
    "v1_gap_bstar_rel": (None, 1e-8, "tolerance", "verdict (c): CN beta* against the check values (relative)"),
    "r4_lig_min_ln": (0.0, None, "theory", "k1 > k2 + k3 for lignin on the whole window (no crossing)"),
    "r4_iso_min_lig_hem": (0.0, None, "theory", "p. 58: lignin char above hemicellulose char at every T of the window"),
    "r4_iso_min_hem_cel": (0.0, None, "theory", "p. 58: hemicellulose char above cellulose char at every T of the window"),
    "v1_iso_ratio_gap": (None, 1e-13, "identity", "CN keeps every path ratio at constant temperature"), "v3_units_gap": (None, 1e-13, "identity", None),
}
for s in ("97", "99"):
    BOUNDS[f"v2_bstar_order_{s}"] = (1.9, 2.1, "theory", "second order of CN; window fixed before the run")
for name, *_ in V2_CASES:
    BOUNDS[f"v2_order_min_{name}"] = (1.9, 2.1, "theory", "second order; window fixed before the run")
    BOUNDS[f"v2_order_max_{name}"] = (1.9, 2.1, "theory", "second order; window fixed before the run")
    BOUNDS[f"v2_gap_{name}"] = (None, 1e-9, "tolerance", "Richardson value against the check value (absolute)")
    BOUNDS[f"v2_gap_over_est_{name}"] = (None, 3.0, "chosen", "the Richardson value lies within three Richardson estimates of the check value")
    BOUNDS[f"v2_level0_gap_{name}"] = (None, 1e-11, "tolerance", "level 0 against the check row of the numpy Crank-Nicolson march (relative)")
    BOUNDS[f"v2_companion_{name}"] = (None, 1e-12, "tolerance", "round-off of the mass balance sum y = 1")
    BOUNDS[f"v2_companion_over_finest_{name}"] = (None, 1e-2, "chosen", "round-off at least 100 times below the finest difference of the ladder")
CHOSEN_C = dict(chosen_T0_K=P0["T0"], chosen_TF_K=P0["TF"], chosen_threshold=P0["threshold"], chosen_T_scan_lo_K=P0["T_scan"][0],
                chosen_T_state_lo_K=P0["T_state"][0], chosen_T_state_hi_K=P0["T_state"][1])
M0.update(CHOSEN_C)
STRUCT.update({k: "a page choice (CHOSEN, see Parameters and assumptions): an input, not a result" for k in CHOSEN_C})
CN_VALUE = lambda k: k.startswith(("r3_YC_", "r4_char_", "r3_bstar_9", "r4_k1effect_")) and "corner" not in k
nreg = 0
for name, v in M0.items():
    if name in STRUCT and name in BOUNDS:
        lo, hi, basis, _ = BOUNDS[name]
        claims.bound(name, v, min=lo, max=hi, basis=basis, structural=True, note=STRUCT[name])
    elif name in STRUCT:
        claims.exact(name, v, structural=True, note=STRUCT[name])
    elif name in BOUNDS:
        lo, hi, basis, note = BOUNDS[name]
        claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
    elif name in MARGIN:
        claims.exact(name, v, margin=MARGIN[name][0], min_margin=MARGIN[name][1])
    elif isinstance(v, (bool, int, np.integer)):
        claims.exact(name, v)
    else:
        claims.value(name, v, rtol=1e-8 if CN_VALUE(name) else 1e-10)
    nreg += 1
print(f"{nreg} claims registered")

# %%
def row(text, P_kw=None, **part_kw):
    """A break row: constants changed through ``cf.perturb`` (``P_kw``) and the parts it runs with their keyword arguments."""
    kw = ", ".join(f"{k}={v!r}" for k, v in {**(P_kw or {}), **{f"{p}.{k}": v for p, d in part_kw.items() for k, v in d.items()}}.items())
    return f"{text} [{kw}]", (P_kw or {}), part_kw


DEFECTS = [
    row("gas constant rounded", dict(R_gas=8.314), r1={}, r2={}, r2pk={}, r3c={}, r3bc={}, grid={}, chain={}, r4c={}, bstar={}, bthr={}, v2={}),
    row("[97] global E lowered", dict(E_global_97=148.0), r1={}, r2={}, fig={}),
    row("[97] lines compared with the yields normalised by the sum of the paths", None, fig=dict(norm="sum")),
    row("cellulose k1 prefactor lowered fivefold", dict(A1_cel=5.6e18), react={}),
    row("[14] kW prefactor lowered", dict(kW_A_14=5.13e2), r1={}),
    row("[92] gas E raised", dict(E_G_92=120.0), r2={}),
    row("[97] char E raised", dict(E_C_97=140.0), r2={}),
    row("ramp overshoots TF and holds there", dict(overshoot_K=60.0), grid={}),
    row("corners at twice the half unit", dict(halfunit_factor=2.0), r3c={}),
    row("final temperature lowered", dict(TF=650.0), grid={}, r3c={}),
    row("hold of 5 e-folds", dict(hold_efolds=5.0), grid={}, chain={}, v2={}),
    row("[92] char prefactor lowered", dict(A_C_92=7.2e5), r3c={}, r2pk={}),
    row("cellulose nu_C raised", dict(nu_C_cel=0.36), r4c={}, chain={}),
    row("nu_C of cellulose and lignin swapped", dict(nu_swap_cel_lig=True), r4c={}, chain={}),
    row("cellulose E3 above E2", dict(E3_cel=250.0), chain={}),
    row("lignin k1 prefactor lowered twentyfold", dict(A1_lig=4.8e7), r4c={}),
    row("theta of the method", None, v2=dict(theta=0.55), bstar=dict(theta=0.55)),
    row("Richardson applied at every level of the ladder", None, v2=dict(local_richardson=True)),
    row("gas path stoichiometry: nu_C k3 in the chain, yield 0.99 in the one-component scheme", None, v2=dict(gas_nu_defect=True), v1=dict(gas_nu_defect=True)),
]
claims.define_rows([r_ for r_, _, _ in DEFECTS])
BREAK, CRASH = [], {}
T_BREAK = time.time()
for lab, pk, parts in DEFECTS:
    Pb = cf.perturb(P0, **pk)
    Mb = {}
    for pn, kw in parts.items():
        try:
            with np.errstate(all="ignore"):
                Mb.update(PARTS[pn](Pb, **kw))
        except (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, KeyError, ZeroDivisionError) as e_:
            CRASH.setdefault(lab, []).append(f"{pn}: {type(e_).__name__}: {str(e_)[:80]}")
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or not np.isfinite(float(x_)):
            continue                                    # only finite values are recorded (rule 11)
        BREAK.append((lab, name, claims.breaks(lab, name, x_)))
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<92} {'recorded':>8} {'failed':>7}")
for r_, _, _ in DEFECTS:
    print(f"{r_[:92]:<92} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  part raised in row '{r_[:50]}': {m_}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")
print("\nupper ends of the order windows: the Richardson-at-every-level row moves the V2 ladder orders above 2.1; the beta* ladder has three levels, so that row leaves one order-free pair and the upper end of the beta* order window has no row (its lower end is failed by the theta row)")
T_BREAK = time.time() - T_BREAK
print(f"break table run time (here {T_BREAK:.0f} s)")

# %% [markdown]
# ## What the numbers say

# %%
assert R3b["r3_bstar_99_corner_hi"] < 5.0 < R3b["r3_bstar_97_corner_hi"] and R3b["r3_bstar_97_corner_lo"] < 5.0 and BS["r3_bstar_99"] < 5.0, "the p. 76 comparison sentence below"
say("**For a set whose char path has the lowest activation energy, any heat-up that stays at or below $T_F$ and is held there until all the wood has reacted can only add char to the isothermal value $s_C(T_F)$. Integrated over a linear heat-up from <<t0:g>> K to <<tf:g>> K and a hold, "
    "Di Blasi's split holds only above a heating rate: [99] and [97] give char below the threshold only above $\\beta^{\\ast}$ = <<b99:.3f>> and <<b97:.3f>> K/s (corner ranges <<l99:.2f>>-<<h99:.2f>> and <<l97:.1f>>-<<h97:.1f>> K/s), "
    "while [14] and [95] stay above it at every heating rate (floors <<f14:.2f>> and <<f95:.2f>> % at $T_F$) and [92] at every heating rate of the grid (at least <<b92:.1f>> %); [92]'s isothermal char stays above it at any temperature above <<tl:g>> K (infimum <<inf:.2f>> %).** "
    "In Table 2's chain the activation step leaves the isothermal char unchanged and lowers the heat-up char at <<nn:d>> of <<npair:d>> points; p. 58's ordering holds on the window and at the <<nbt:d>> heating rates. "
    "This is a result of kinetic control: a real particle adds heat-transfer limits the page does not model, and 770 K and 15 % are approximate in the source. "
    "For comparison, the review puts the heating rates of wood particles under fast-pyrolysis conditions at \"roughly comprised between 450 and 5 K/s\" (p. 76, from the particle models of its Refs. [174,180]; rates inside a particle during conversion, not a constant ramp): [99]'s $\\beta^{\\ast}$ and its corner range lie below these rates, while [97]'s corner range includes the slowest of them. This does not mean that [99] stays below the threshold in such particles: the model of Ref. [180], which uses the constants of [99] (p. 66), gives \"13-16%\" and \"15-17%\" char for \"1-2 mm\" sizes when the external heat transfer is poorer (p. 76), and p. 76 puts the reaction temperatures \"between 770 and 640 K\", partly below the <<t99:.2f>> K at which the isothermal char of [99] reaches the threshold. For fluidized-bed conditions the review reports from Ref. [177], which uses the constants of [97] (p. 66), that intra-particle transport does not influence the product yields (p. 76).",
    t0=P0["T0"], tf=P0["TF"], b99=BS["r3_bstar_99"], b97=BS["r3_bstar_97"], l99=R3b["r3_bstar_99_corner_lo"], h99=R3b["r3_bstar_99_corner_hi"], l97=R3b["r3_bstar_97_corner_lo"], h97=R3b["r3_bstar_97_corner_hi"],
    t99=R3["r3_T15_99_K"], f14=100 * R3["r3_floor_14"], f95=100 * R3["r3_floor_95"], b92=100 * R3["r3_92_bound"], inf=100 * R3["r3_92_inf"], tl=P0["T_scan"][0], nn=CHN["r4_k1effect_negative"],
    npair=len(cf.COMPONENTS) * len(R4_BETAS), nbt=len(R4_BETAS))
print(f"run times: check rows (here {T_CHECK:.0f} s), R1 to R3 closed forms and corners (here {T_R3C:.0f} s), heat-up grid (here {T_GRID:.0f} s), beta* (here {T_BSTAR:.0f} s), Table 2 (here {T_R4:.0f} s), "
      f"validation (here {T_V:.0f} s), break table (here {T_BREAK:.0f} s)")

# %% [markdown]
# **What the page does not claim.** That any set is right or wrong against experiment (no measurement is used and the symbols of Fig. 3 are not read); anything about the
# selectivity of [64], [93], [94], [96], [98] (no path constants are printed); that 770 K or 15 % are sharp (the source says "about" and "typical"); that a real particle sees the page's heat-up; that values outside a set's printed range are validated (770 K lies
# above the ranges of [92] and [99], and [95] at 550 K far below its range); that Table 2's cellulose row was read from Bradbury et al. (it is their constants as used by Miller and Bellan and printed by Di Blasi); any attribution to Broido; that the weighted-average bound is new;
# that pymrm adds a capability here.

# %% [markdown]
# ## What pymrm adds
#
# Nothing that scipy lacks. `pymrm.newton` solves each Crank-Nicolson step of the block-diagonal batch model (one block of four or five unknowns per set or component and heating rate, analytic Jacobian, `success` checked); `pymrm.checks.find_roots` gives $\beta^{\ast}$, $T_{15}$, the [92]
# char maximum, the $k_1 = k_2 + k_3$ crossings and the no-root scans; `pymrm.checks.observed_orders` reads the step ladders. The model is linear: a quadrature with the exponential integral solves it exactly, and the check values use that and scipy's integrators. The fixed-step
# march is chosen so that the time-step study has a known order. What the page adds to the review is the heating rate beta* of each of the two sets for a linear heat-up, the lower bound of the char yield (a standard property of parallel first-order paths) worked out for the sets with the lowest activation energy on the char path, and what the printed precision allows. That slower heating raises the char predicted with [99] is in the review already, from a particle model with heat transfer (Ref. [180], which uses the constants of [99], p. 66; p. 76, sizes of 1-2 mm): "char yields of 11-13%" with the Agarwal heat-transfer model, "13-16%" with the Ranz-Marshall correlation and "15-17%" in the slowest case.

# %% [markdown]
# ## Reuse
#
# `model.py` holds `BatchMarch` (any set of linear first-order blocks under a ramp-and-hold, with the time grid of this page) and the block builders `one_component_block` and `chain_block`; `closed_form.py` holds the selectivities, the exact ramp integral through E1, the heat-up
# quadrature, the corner method and `perturb`, with every constant in one dictionary built from the CSVs. To adapt, call the modules rather than editing this notebook, whose cells check the stored values of its own inputs: `M.BatchMarch([M.one_component_block(paths, beta, T0, TF)], R).march(N)["y"]` marches any three paths `{'C': [A, E], 'L': [A, E], 'G': [A, E]}` (solid, char, liquid, gas), with A in 1/s, E in kJ/mol, temperatures in K, beta in K/s and R in J/(mol K) (set A = 0 for a path that is absent), and `cf.heatup_paths(paths, beta, cf.PAGE, TF=TF, T0=T0)` returns the same yields by quadrature, with the fraction left unconverted at the end of the ramp. Both routes hold at TF until the solid has reacted. For a shorter hold pass `hold_efolds` to `M.one_component_block`: the hold time multiplied by the sum of the rate constants at TF. **What carries over to other competing first-order paths**, such as the two rates of `B3.7`: the conversion-weighted-average result (once all the solid has reacted, a yield lies between the extreme instantaneous selectivities over the temperatures where conversion happens; for linear heat-ups between the same two temperatures it is then monotone in the heating rate when the selectivity is monotone in $T$; after a shorter hold the limits apply to the yield divided by the fraction of the solid that has reacted),
# the exact ramp integral, the ramp-and-hold grid with the 30 e-fold hold and the half-unit corner method; no Di Blasi constant travels. **Related pages:** `B3.7` (Kobayashi's two competing devolatilisation rates, with data), `B3.8` (network pyrolysis, planned), `C1.5` (Arrhenius forms and printed precision), `B3.14` (pyrolysis of a dry wood sphere, with the heat conduction this page leaves out), `B3.1` (an isothermal particle that reacts with a gas, with diffusion of the gas).
#
# ## References
#
# Di Blasi, C. (2008). *Modeling chemical and physical processes of wood and biomass pyrolysis.* Progress in Energy and Combustion Science **34**, 47-90, doi 10.1016/j.pecs.2006.12.001. Read from the page images for Fig. 1, Tables 1 and 2, Fig. 11 and the text of pp. 48-49, 51-54, 57-58, 61-62, 64, 66, 68 and 76; also p. 63 (Fig. 13), the reference list, and a search of pp. 47-90 for Broido. The [97] lines of Figs. 3 and 4 are read at 550 and 725 K.
#
# Not consulted (cited through the review only): Shafizadeh and Chin [88]; Bradbury, Sakai and Shafizadeh [91]; Thurner and Mann [92]; Chan et al. [14]; Font et al. [95]; Wagenaar et al. [97]; Di Blasi and Branca [99]; Miller and Bellan [118]; and the sets with a global constant only, [64], [93], [94], [96], [98].

# %%
# Prose literals of README.md, meta.yaml and models.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r3_bstar_99": ["1.661", "1.7"], "r3_bstar_97": ["6.159", "6.2"], "r3_bstar_99_corner_lo": ["0.66", "0.7"], "r3_bstar_99_corner_hi": ["4.00", "4"],
    "r3_bstar_97_corner_lo": ["2.23", "2"], "r3_bstar_97_corner_hi": ["16.77", "17"], "r3_floor_14": ["22.42 %"], "r3_floor_95": ["37.63 %"],
    "r3_bstar_97_thr_lo": ["10.08"], "r3_bstar_97_thr_hi": ["3.894"], "r3_bstar_99_thr_lo": ["2.334"], "r3_bstar_99_thr_hi": ["1.205"],
    "r3_92_bound": ["22.8 %"], "r3_92_inf": ["15.18 %"], "r3_T15_97_K": ["707.35"], "r3_T15_99_K": ["663.38"],
    "r2_dsL_97_points": ["+16.90"], "r2_dsL_97g_points": ["-4.24"], "r2_sum_97g_550K": ["1.3622"], "r1_ratio_97_553K": ["1.347"],
    "r4_k1effect_negative": ["9"], "r4_Tx_cel_K": ["527.36"], "r4_Tx_hem_K": ["436.63"],
    "chosen_threshold": ["15 %"], "r4_react_above_Tx_min": ["97 %"], "fig97_gap_550K_points": ["0.17"], "chosen_T0_K": ["300"], "chosen_TF_K": ["770"], "chosen_T_scan_lo_K": ["450"], "chosen_T_state_lo_K": ["550"], "chosen_T_state_hi_K": ["725"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

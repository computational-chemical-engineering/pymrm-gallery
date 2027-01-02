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
# title: "Kato–Wen bubble assemblage: the assumed first compartment matters little unless it also fixes the initial bubble size"
# description: "How much the assumed first compartment of Kato and Wen's bubble assemblage model moves the predicted conversion at the nine conditions of Fig. 3 depends on whether it also fixes the initial bubble size (compared with initial sizes held at 0, 1, 2 and 3 cm). With the porous-plate growth law (eq 6) above that compartment (reading E) the conversion varies little over Fig. 3's axis; with the initial bubble size tied to the compartment (reading A) it varies appreciably, also in the continuum limit (but by less than 0.05 at two of the nine conditions if the bubbles are capped at the column diameter). The text does not say which was used, and the calculated figures point both ways: the small change that Fig. 3 draws over its axis, the profiles of Fig. 4, and those of Fig. 5 with Fig. 3's u_mf, are nearer to reading E, the conversions of Fig. 3 at 1.0 cm mostly nearer to reading A. Each untruncated compartment has the interchange coefficient 11 delta_n. At the nine Fig. 3 conditions the conversion change at the chosen emulsion-velocity endpoints (solved in pymrm as a countercurrent two-phase problem) is smaller than reading A's continuum first-compartment spread; and at the printed velocities the Table 4 diameters are inconsistent with a single powder's eq 7 within the tested diameter rounding. No measured data are judged."
# categories: [sec:E, struct:S7, tier:T1, data:tier6]
# date: 2026-12-17
# ---
#
# # Kato and Wen bubble assemblage model
#
# **Catalog ID:** `E2.2` · **Structures:** `S7` · **Tier:** T1
#
# **The conversion that the bubble assemblage model of Kato and Wen (1969) predicts depends little on its assumed first
# compartment if the bubbles above that compartment follow the paper's growth law for porous plates: a height of 1 to 3 cm
# then moves the conversion by less than 0.06. If the compartment also fixes the initial bubble size, it moves by 0.07 to
# 0.14 (0.01 to 0.13 with bubbles capped at the column diameter).** The text does not say which was computed, and the
# paper's calculated figures point both ways. Nearer to the first are the small change that Fig. 3 draws over 1 to 3 cm (at 7 of the nine conditions if the second has capped bubbles) and the bubble-phase profiles of Figs 4 and 5 (Fig. 5 if u_mf is 2.1 cm/s); nearer to the second are the conversions of Fig. 3 at 1.0 cm at most of the nine conditions. The
# conversion changes hold for the nine conditions of Fig. 3, small beds with the porous-plate assumption. The page
# judges no measured conversion.
#
# Kato and Wen (1969) divide a bubbling fluidized bed into compartments one bubble diameter high, the bubble
# growing linearly with height from an initial size $D_0$ (eqs 7, 15), each compartment with a well-mixed bubble
# phase (bubble plus cloud, carrying all the gas) and a stagnant emulsion exchanging gas at $F_0 = 11/D_B$
# (eq 14, based on Kobayashi, Arai and Sunagawa [19]), with a first-order reaction (eqs 22-23, Table 5). For small beds
# (5 to 20 cm wide, less than 100 cm high) on porous plates they assume the first compartment, $\Delta h_1$ = 1.0 cm,
# and state that it "does not affect greatly on overall conversion even for fast
# reactions" (p. 1360). They call uncertainty in the emulsion gas velocity $u_e$ one of the model's weaknesses and say the
# conversion is "rather insensitive to the value of $u_e$" (p. 1364). The paper presents calculated and
# measured conversions in figures. This page works out what the printed equations and tables decide: it
# audits Table 4, derives the identities of the printed model, varies the first compartment under the printed
# procedure, compares the staging with its continuum limit, and solves the emulsion-velocity extension in pymrm.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E2.2-kato-wen-bubble-assemblage"  # equals the page directory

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
# Imports. pymrm: construct_convflux_upwind, construct_div and compute_boundary_values (the continuum model with
# an emulsion velocity, one sparse solve), checks.find_roots (the cloud-cap height), checks.observed_orders (the
# cell ladder). numpy and scipy: the cascade (a closed product), quad (the continuum limit), linprog (Table 4),
# solve_bvp (second route of the emulsion-velocity problem).
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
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


# %% [markdown]
# ## Background
#
# A bubbling fluidized bed carries most of its gas through bubbles that grow as they rise, while the catalyst sits
# in the dense emulsion around them. Two-phase models such as those of pages E1.1 and E2.1
# give the bubble one effective size. Kato and Wen let the bubble grow: they
# stack compartments, each one local bubble diameter high, so the compartments get longer with height, and they
# put a well-mixed bubble phase and a well-mixed emulsion in each. The model "needs no adjustable parameters"
# (abstract). The number it assumes for porous-plate distributors is the height of the first compartment,
# because the bubble size at a porous plate is not known (p. 1360).
#
# The questions of this page: what do the printed equations and tables decide about the model, and which reading of
# them do the paper's own calculated figures favour? Much of the answer rests on one property of the printed equations: the interchange coefficient
# falls as $1/D_B$ while the compartment height grows as $D_B$, so for each untruncated compartment the height
# cancels the $1/D_B$ in $F_0$ and $K_n = 11\delta_n$ (cm/s). Each full compartment in the dense bed, where
# $\delta = \delta_0$, therefore contributes the same $11\delta_0$ to the summed interchange coefficient.

# %% [markdown]
# ## The published model
#
# Units are CGS, as the paper states (p. 1351): lengths in cm, velocities in cm/s, densities in g/cm$^3$, $k$
# and $F_0$ in 1/s. The 1.4 of eq 7 carries cm$^2$/g, the 11 of eq 14 is a velocity in cm/s. Per unit bed area
# $S$ and with $a = u_{mf}/\varepsilon_{mf}$:
#
# - Bubble size (reading A for porous plates): $D_B(h) = m h + D_0$ uses the form of eq 7 with
#   $m = 1.4\rho_p d_p\,(u/u_{mf})$ (eq 6, the correlation of Kobayashi, Arai and Shiba [18]) and $D_0 = \Delta h_1(1 - m/2)$ from the compartment relation on p. 1359. Perforated plate: $D_0 = (6G/\pi)^{0.4}/g^{0.2}$,
#   $G = (u - u_{mf})/n_0$ (eq 7, Table 4 only).
# - Bed expansion (eqs 8-10): $\bar D_B = m L_{mf}/2 + D_0$,
#   $L = L_{mf}[1 + (u - u_{mf})/(0.711\sqrt{g\bar D_B})]$, bubble fraction $\delta_0 = (L - L_{mf})/L$.
# - Voidage (eqs 11-12), written as the bubble fraction $\delta$ with $1 - \delta = (1-\varepsilon)/(1-\varepsilon_{mf})$:
#   $\delta = \delta_0$ for $h \le L_{mf}$, $\delta = \delta_0 + L_{mf}(h - L_{mf})/(2L(L - L_{mf}))$ above,
#   up to $L_{top} = L_{mf} + 2(L - L_{mf})$ where $\delta = 1$.
# - Compartments (p. 1359 and eq 15): $\Delta h_n = 2D_0(2+m)^{n-1}/(2-m)^n$, the bubble diameter at the
#   compartment midpoint.
# - Cloud and emulsion (eqs 3, 16-19), per unit volume: $u_b = 0.711\sqrt{gD}$, cloud
#   $\phi_c = 3a\delta/(u_b - a)$, emulsion $\phi_e = 1 - \delta - \phi_c$; the cloud calculation requires $u_b > a$ for a finite result from eq 3 (p. 1355).
# - Interchange (eq 14, based on Kobayashi, Arai and Sunagawa [19]; for single bubbles the paper also cites $3/D_B$ to
#   $6/D_B$ from Toei et al. [40], p. 1359; eq 21): $F'_{on}V_{bn} = F_{on}\times$(bubble gas volume) with $F_0 = 11/D_B$, so
#   $K_n = 11\,\delta_n\,\Delta h_n/D_n$ (cm/s).
# - Balances (eqs 22-23) at $u_e = 0$, first order: $C_{e,n} = K_nC_{b,n}/(K_n + kV_{e,n})$ and
#   $C_{b,n} = C_{b,n-1}/(1 + R_n)$, $R_n = [kV_{c,n} + K_nkV_{e,n}/(K_n + kV_{e,n})]/u$, from the distributor to
#   $L_{top}$ (Table 5). The conversion is $x = 1 - \prod_n(1 + R_n)^{-1}$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $m$, $D_0$ | bubble growth slope and initial size | `p["m"]`, `p["D0"]` |
# | $\delta$, $\phi_c$, $\phi_e$ | bubble, cloud and emulsion fractions | `delta`, `fractions` |
# | $K_n$, $K' = 11\delta/D_B$ | interchange per compartment and per volume | `cascade`, `coefficients` |
# | $R_n$, $r(h)$ | dimensionless compartment reaction factor, continuum loss rate | `cascade`, `rate` |
# | $u_e$ | emulsion gas velocity (page extension) | `ContinuumBed`, `x_ue_bvp` |

# %% [markdown]
# ## Parameters and assumptions
#
# The nine conditions are Fig. 3's (p. 1362): upper panel $D_R$ 5.2 cm, $L_{mf}$ 24 cm, $k$ 8.7 1/s,
# $u_{mf}$ 0.73 cm/s with $u/u_{mf}$ = 6.15, 12.8, 19.4, 25.6, 47.0 (Lewis et al. [26], whose $d_p$ and $\rho_p$
# the Fig. 8 table prints, p. 1365); lower panel $D_R$ 8.3 cm, $L_{mf}$ 34 cm, $k$ 0.7 1/s, $u_{mf}$ 2.1 cm/s with
# $u/u_{mf}$ = 4.4, 5.9, 7.3, 8.6 (Kobayashi et al. [20], matched by $D_R$ in the Fig. 8 table). The printed
# condition values are read from the data file. The corner sweep varies $d_p, \rho_p, u_{mf}, L_{mf}, k$ and
# $u/u_{mf}$ by half a unit of their last printed digit.
#
# **CHOSEN** (page choices, never Kato and Wen's): $g$ = 980.0 cm/s$^2$ (rerun at 981); $\varepsilon_{mf}$ = 0.5
# (reruns 0.4 and 0.6; it cancels in eqs 11-12 and enters only through $a$); reading A of the procedure ($\delta_n$
# at the compartment midpoint, the last compartment truncated at $L_{top}$); the cloud capped at $1 - \delta$; the
# 201-point $\Delta h_1$ grid over Fig. 3's axis and "spread = max - min on it" (41 points for the rounding corners,
# 21 for the continuum); the test condition (Lewis et al., $u/u_{mf}$ = 12.8); the staging family $s$; the
# $u_e$ range $\pm u_{mf}$ with the bubble phase at $u - u_e$ and E2.1's recirculation loop for $u_e < 0$; the
# $\xi$-grid of the pymrm model; every threshold of the claims.
#
# Not printed (and therefore chosen or left as readings): $\varepsilon_{mf}$, $g$, how the last compartment ends,
# where in a compartment eq 12 is evaluated, any cap of the bubble size in the procedure (assumption 7 states one,
# p. 1355), Cooke et al.'s particle size, any model conversion as a number, which
# $u_e$ values lie behind "rather insensitive" (eq 13, p. 1358, gives one relation).

# %%
WK = load_data("kato-wen-1969-printed-tables.csv", page=PAGE, dtype=str)
PR = S.printed(WK)
_k = PR["const"]
print(f"printed constants: eq 7 coefficient {_k['c_db']} cm2/g, eq 8 coefficient {_k['c_ub']}, eq 14 coefficient "
      f"{_k['c11']} cm/s, Delta h_1 used {_k['dh1']} cm, Fig. 3 axis {_k['dh1_min']} to {_k['dh1_max']} cm")
_rows = []
for nm, rr, rh in PR["fig3"]:
    v, h = PR["cond"][nm]["val"], PR["cond"][nm]["half"]
    _rows.append(dict(condition=S.tag(nm, rr), d_p_cm=v["dp"], rho_p=v["rho"], u_mf=v["umf"], L_mf=v["Lmf"],
                      k=v["k"], D_R=v["DR"], u_over_umf=rr, u_cm_s=rr * v["umf"]))
print(pd.DataFrame(_rows).to_string(index=False))
print(f"CHOSEN: g = {C0.g} cm/s2, eps_mf = {C0.eps}, test condition {S.TEST}")

# %% [markdown]
# ## The data
#
# Five files, each with a provenance sidecar. `kato-wen-1969-printed-tables.csv` holds Table 4 (p. 1357), the
# Fig. 3 panel labels (p. 1362), the two Fig. 8 table rows (p. 1365) and the printed constants, as strings: the scan
# drops baseline decimal points ("16 2"), and the column `read_as` restores each one. Table 4's $D_B$ obs are Cooke
# et al.'s (1968) measurements as Kato and Wen print them (cited, not consulted); $D_B$ cal are Kato and Wen's eq 7
# values, whose particle diameter is not printed. Three files are digitised. `kato-wen-1969-fig3-levels.csv` holds the
# level of each of Fig. 3's nine drawn lines at $\Delta h_1$ = 1.0 and 3.0 cm (300 dpi, calibration in the sidecar). It is
# reported beside the page's values. The page registers the differences from the digitised levels as reported values,
# without an agreement threshold. `kato-wen-1969-fig4-fig5-bubble-curves.csv` holds the seven calculated bubble-phase
# curves of Figs 4 and 5 (8 to 14 points each, reading error 0.005 to 0.008 in $C/C_0$). `kato-wen-1969-fig7-kobayashi-curve.csv` holds three points of
# Fig. 7's calculated conversion curve for the bed of Fig. 5 (reading error 0.01) and the abscissae of that bed's four measured circles. `check_values.csv` holds
# independent check values (next section). No other page's data are loaded.

# %%
print(cite_data(load_meta("kato-wen-1969-printed-tables.csv", page=PAGE)))
print(cite_data(load_meta("kato-wen-1969-fig3-levels.csv", page=PAGE)))
print(WK[WK.table == "T4"][["block", "row", "quantity", "printed", "read_as"]].to_string(index=False))
F3 = load_data("kato-wen-1969-fig3-levels.csv", page=PAGE)
F3["tag"] = [S.tag("lewis" if p_ == "upper" else "koba", r_) for p_, r_ in zip(F3.panel, F3.u_over_umf)]
print(F3.to_string(index=False))
print(cite_data(load_meta("kato-wen-1969-fig4-fig5-bubble-curves.csv", page=PAGE)))
PR["fig45"] = load_data("kato-wen-1969-fig4-fig5-bubble-curves.csv", page=PAGE)
print(PR["fig45"].groupby(["figure", "u_over_umf"], sort=False).agg(
    points=("error", "size"), h_first=("h_over_Lmf", "min"), h_last=("h_over_Lmf", "max"),
    largest_error=("error", "max")).to_string())
print(cite_data(load_meta("kato-wen-1969-fig7-kobayashi-curve.csv", page=PAGE)))
PR["fig7"] = load_data("kato-wen-1969-fig7-kobayashi-curve.csv", page=PAGE)
print(PR["fig7"].to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# The cascade is a closed product and its continuum limit, $u\,dC_b/dh = -r(h)C_b$ with
# $r = k\phi_c + K'k\phi_e/(K' + k\phi_e)$ and $K' = 11\delta/D_B$, is $x = 1 - \exp(-\int r\,dh/u)$. The numpy and
# `scipy.integrate.quad` calculation integrates between $L_{mf}$, the cloud-cap height and the bed endpoints. If the
# cloud cap applies at the distributor, its height is set to zero. Otherwise the calculation requires exactly one
# root returned by `pymrm.checks.find_roots` on the bed interval.
#
# The one pymrm solve is the page's extension with an emulsion gas velocity $u_e$ (CHOSEN closure): the bubble
# phase moves at $u - u_e$, the emulsion at $u_e$, with the same fractions and $K'$,
#
# $$(u - u_e)\frac{dC_b}{dh} = -K'(C_b - C_e) - k\phi_cC_b,\qquad u_e\frac{dC_e}{dh} = K'(C_b - C_e) - k\phi_eC_e .$$
#
# The state is `C` of shape `(n, 2)` (height first, then bubble phase and emulsion). Each phase is convected by
# `construct_convflux_upwind` with `construct_div` (`nu=0`, constant cross-section); the exchange and reaction are a
# per-cell 2 x 2 block. At $u_e = 0$ the emulsion rows are algebraic. At $u_e > 0$ both phases enter at the
# distributor with the feed. At $u_e < 0$ the emulsion enters at the top with the gas leaving there and leaves at
# the distributor into the bubble inlet: E2.1's recirculation loop, with the two inlet values as unknowns through
# `shapes_d`, two mixing rows, `{"outflow": True}` at each outlet (the face carries the cell value) and the outlet
# values read with `compute_boundary_values`. That is a two-point problem. For this first-order reaction one
# march from the top down, followed by a scaling, would also solve it; the finite-volume form is used because it keeps
# its form for other kinetics. The coefficients vary with height, so the second route is scipy's `solve_bvp`
# (tolerance 1e-9). The
# grid (CHOSEN) has faces uniform in $\xi = \ln(D_B/D_0)$ on $[0, L_{mf}]$, $[L_{mf}, h_{cap}]$ and
# $[h_{cap}, L_{top}]$, so cells grow with the bubble as the compartments do; the ladder is $n$ = 100 to 3200
# cells, nested. The system is linear and solved once with `splu`.
#
# Before any result the page's functions reproduce every row of the independent check table: values computed by
# a separate script (numpy and scipy, no pymrm, no page code) from the equations above, including the test
# condition, all nine conditions, the readings, the staging family, the Table 4 windows and `solve_bvp` values.

# %%
_t = time.time()
CV = S.check_rows(PR)
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
TIMES["check values"] = time.time() - _t
print(f"{len(_dev)} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")

# %%
_t = time.time()
R1, R2, R3, R4 = S.r1_table4(PR), S.r2_identities(PR), S.r3_first_compartment(PR), S.r4_staging(PR)
R6 = S.r6_profiles(PR)
TIMES["R1-R4"] = time.time() - _t
_t = time.time()
R5 = S.r5_emulsion(PR, figure=True)
TIMES["R5 pymrm and solve_bvp"] = time.time() - _t
BASE = {}
for d_ in (R1, R2, R3, R4, R5, R6):
    BASE.update({k_: v for k_, v in d_.items() if not k_.startswith("_")})
if BASE["a_spread_min"] < 0.0619:
    raise RuntimeError("stop rule: the reading-A minimum spread is below the planned value less 10 %")
FIG = [(nm, rr, S.tag(nm, rr)) for nm, rr, _ in PR["fig3"]]
LAB = {t: f"{'Lewis' if nm == 'lewis' else 'Kobayashi'} {rr:.1f}" if rr != 6.15 else "Lewis 6.15" for nm, rr, t in FIG}
TAGS_ = [t for *_, t in FIG]
BASE_DH1 = PR["const"]["dh1"]
print(f"pymrm ladder n = {', '.join(map(str, S.LADDER))} cells; one sparse LU solve per level")

# %% [markdown]
# ## Results

# %%
_c2 = sorted((BASE[f"rC_spread_{t}"], LAB[t]) for *_, t in FIG)[:2]
_lv = dict(zip(F3.tag, F3.x_level))
_dA = {t: BASE[f"a_x_dh1_{t}"] - _lv[t] for t in TAGS_}
_dE = {t: BASE[f"rE_x_dh1_{t}"] - _lv[t] for t in TAGS_}
_dC = {t: R3["_xsC"][t][0] - _lv[t] for t in TAGS_}
_far = max(_dA, key=lambda t: abs(_dA[t]))
_eight = [t for t in TAGS_ if t != _far]
say("With eq 6's porous-plate law $D_B = m h$ above the first compartment (reading E) the conversion varies by "
    "<<e0:.4f>> to <<e1:.3f>> (largest minus smallest on a 201-point grid) over Fig. 3's 1.0 to 3.0 cm, below 0.05 at "
    "<<en:d>> of the nine Fig. 3 conditions. With eq 7's initial bubble tied to the first compartment "
    "($D_0 = \\Delta h_1 (1 - m/2)$, p. 1359; reading A) it varies by <<a0:.4f>> to <<a1:.4f>>. The text says that the "
    "first compartment \"does not affect greatly on overall conversion even for fast reactions\" (p. 1360) and Fig. 3 "
    "draws nearly flat lines. The bubble-phase profiles that the paper calculates (Figs 4 and 5) lie nearer to reading "
    "E than to reading A at <<pn:d>> of 7 gas velocities, with $u_{mf}$ taken from Fig. 3; neither reading reproduces all "
    "of them within the reading error, and the page claims neither as Kato and Wen's computation. Two sets of the "
    "paper's calculated conversions point the other way: Fig. 3's levels at 1.0 cm lie nearer to reading A than to reading E by "
    "more than the reading error at <<f3n:d>> of the nine conditions, and Fig. 7's calculated curve for the 20 cm bed at "
    "<<f7n:d>> of its three points. The small change over 1 to 3 cm that Fig. 3 draws is nearer to reading E than to reading A at "
    "<<f3c:d>> of the nine conditions.\n\n"
    "Each untruncated compartment has the interchange coefficient $K_n = 11\\delta_n$ (cm/s), because $F_0 = 11/D_B$ "
    "(eq 14, based on Kobayashi, Arai and Sunagawa [19]) falls as the compartment grows and cancels its height; each full "
    "compartment in the dense bed, where $\\delta = \\delta_0$, therefore contributes the same $11\\delta_0$.\n\n"
    "At the paper's 1.0 cm, "
    "reading A minus the level drawn in Fig. 3 is <<al:+.3f>> to <<ah:+.3f>> at eight lines and reading E minus the drawn "
    "level <<el:+.3f>> to <<eh:+.3f>> at the same eight; at <<fl>> they are <<fa:+.3f>> and <<fe:+.3f>>, and "
    "reading C <<fc:+.3f>> (digitised levels, reported only; no verdict rests on them). Fig. 7's calculated curve for "
    "the Lewis bed lies above these levels at the velocities it spans, so the differences depend on the figure used.\n\n"
    "The continuum limit keeps reading A's effect (<<q0:.3f>> to "
    "<<q1:.3f>>). At $\\Delta h_1$ = 1.0 cm, finite staging lowers $x$ by <<s0:.3f>> to <<s1:.3f>> relative to "
    "that limit. At <<cn>>, reading C, which caps bubbles at the column diameter under assumption 7, gives the "
    "smallest spreads among the readings tried, <<c0:.3f>> and <<c1:.3f>>, respectively. At the chosen endpoints "
    "$u_e = \\pm u_{mf}$, the largest absolute change from $u_e = 0$ is <<ue:.3f>>. At each of the nine conditions, "
    "the larger endpoint change is smaller than reading A's continuum $\\Delta h_1$ spread (at most <<ur:.2f>> of "
    "it), with downward emulsion flow solved as a countercurrent two-phase problem in pymrm. At the printed "
    "velocities, the Table 4 diameters are inconsistent with a single powder's eq 7 within the tested diameter "
    "rounding: at the printed velocities and velocity ratios and allowing half a last digit in each calculated "
    "diameter, the 24 cm/s pair needs an at least <<g:.1f>> % larger $1.4\\rho_pd_p$ than the other six rows "
    "allow. The lower ends of the intercept windows are <<i0:.2f>> to <<i1:.2f>> cm above eq 7's $D_0$ at the "
    "printed $n_0$ = 0.1. No measured point is judged.",
    a0=min(BASE[f"a_spread_{t}"] for *_, t in FIG), a1=max(BASE[f"a_spread_{t}"] for *_, t in FIG),
    e0=BASE["rE_spread_min"], e1=BASE["rE_spread_max"], en=BASE["rE_n_below_005"],
    pn=BASE["prof_n_nearer_E"], f7n=BASE["fig7_n_nearer_A"],
    f3c=S.f3_change_nearer(C0, F3.x_level, F3.x_level_3p0, [[BASE[f"a_x_dh{k}_{t}"] for t in F3.tag] for k in (1, 3)],
                           [[BASE[f"rE_x_dh{k}_{t}"] for t in F3.tag] for k in (1, 3)])[0],
    f3n=S.f3_nearer(C0, F3.x_level, [BASE[f"a_x_dh1_{t}"] for t in F3.tag], [BASE[f"rE_x_dh1_{t}"] for t in F3.tag])[0],
    al=min(_dA[t] for t in _eight), ah=max(_dA[t] for t in _eight),
    el=min(_dE[t] for t in _eight), eh=max(_dE[t] for t in _eight),
    fl=LAB[_far], fa=_dA[_far], fe=_dE[_far], fc=_dC[_far],
    q0=min(BASE[f"q_spread21_{t}"] for *_, t in FIG), q1=max(BASE[f"q_spread21_{t}"] for *_, t in FIG),
    s0=BASE["a_staging_effect_min"], s1=BASE["a_staging_effect_max"],
    c0=_c2[0][0], c1=_c2[1][0], cn=f"{_c2[0][1]} and {_c2[1][1]}",
    ue=max(max(abs(BASE[f"u_dx_plus_{t}"]), abs(BASE[f"u_dx_minus_{t}"])) for *_, t in FIG),
    ur=BASE["u_over_qspread_max"], g=100 * BASE["t4_gap_rel"],
    i0=min(BASE[f"t4_I_margin_{u}"] for u in (36, 24, 18)), i1=max(BASE[f"t4_I_margin_{u}"] for u in (36, 24, 18)))

# %% [markdown]
# ### R1: Table 4 against eq 7
#
# "The validity of Eq (7) is tested using the experimental data of Cooke et al.[3] and is shown in Table 4" (p. 1357).
# Table 4 prints, for one powder ($u_{mf}$ 5 cm/s, $\rho_p$ 1.4 g/cm$^3$, perforated plate, $n_0$ = 0.1 1/cm$^2$),
# eq 7's $D_B$ cal at three velocities and two to four heights. Eq 7 makes each velocity group a line
# $D_B = A\,(u/u_{mf})\,h + D_0(u)$ with one $A = 1.4\rho_pd_p$ for the powder. **Hypothesis (stated): the printed
# $u/u_{mf}$ entered the calculation.** Every $D_B$ cal is allowed half a unit of its last digit (0.05 cm), and the
# window of $A$ each group allows is found exactly: in closed form for the two-row groups, by linear programming
# (scipy `linprog`, HiGHS) for the four-row group and for all eight rows together. The intercepts are tested
# against eq 7's perforated-plate $D_0$, and, free of $n_0$ and $g$, against its $(u - u_{mf})^{0.4}$ law.

# %%
_tw = pd.DataFrame([
    dict(group="36 cm/s (u/u_mf 7.2)", A_lo=R1["t4_A_lo_36"], A_hi=R1["t4_A_hi_36"], I_lo=R1["t4_I_lo_36"],
         I_hi=R1["t4_I_hi_36"], D0_eq7=R1["t4_D0_eq7_n0p1_36"], margin=R1["t4_I_margin_36"]),
    dict(group="24 cm/s (u/u_mf 4.8)", A_lo=R1["t4_A_lo_24"], A_hi=R1["t4_A_hi_24"], I_lo=R1["t4_I_lo_24"],
         I_hi=R1["t4_I_hi_24"], D0_eq7=R1["t4_D0_eq7_n0p1_24"], margin=R1["t4_I_margin_24"]),
    dict(group="18 cm/s (u/u_mf 3.6)", A_lo=R1["t4_A_lo_18_lp"], A_hi=R1["t4_A_hi_18_lp"], I_lo=R1["t4_I_lo_18"],
         I_hi=R1["t4_I_hi_18"], D0_eq7=R1["t4_D0_eq7_n0p1_18"], margin=R1["t4_I_margin_18"])])
print(_tw.to_string(index=False, float_format=lambda v: f"{v:.7g}"))
print("Relative difference (cal - obs)/obs per Table 4 row: "
      + ", ".join(f"{100 * R1[f't4_dev_row{i}']:+.1f} %" for i in range(1, 9)))
fig, ax = plt.subplots(figsize=(6.4, 2.6))
for j, (lab, lo, hi) in enumerate([("36 cm/s", R1["t4_A_lo_36"], R1["t4_A_hi_36"]),
                                   ("24 cm/s", R1["t4_A_lo_24"], R1["t4_A_hi_24"]),
                                   ("18 cm/s", R1["t4_A_lo_18_lp"], R1["t4_A_hi_18_lp"])]):
    ax.plot([lo, hi], [j, j], lw=6, color=f"C{j}", solid_capstyle="butt")
ax.set_yticks(range(3), ["36 cm/s", "24 cm/s", "18 cm/s"])
ax.set_xlabel(r"$A = 1.4\rho_p d_p$ allowed by the group's printed $D_B$ cal (cm$^2$/g $\cdot$ g/cm$^2$)")
ax.set_title("Table 4: one powder needs one A", fontsize=10)
plt.tight_layout()
plt.show()

# %%
say("The 24 cm/s window lies <<gap:.6f>> (<<gr:.1f>> %) above the upper end of the 36 and 18 cm/s windows, and "
    "the LP finds all eight rows infeasible for one $A$. With $u/u_{mf}$ also at its rounding corners (half unit "
    "0.05), the 24 cm/s window still lies <<gc:.5f>> above the 36 cm/s one; it then overlaps the 18 cm/s window "
    "(gap <<g18:.6f>>); with $u$ itself uncertain by 0.5 cm/s ($u/u_{mf}$ by 0.1) the three slope windows all "
    "overlap (largest lower end minus smallest upper end <<gu:.6f>>), while the intercept gap below does not use "
    "the slopes. Without the 24 cm/s pair, the six other rows allow $A$ = <<alo:.7f>> to <<ahi:.7f>>, "
    "that is $d_p$ = <<dlo:.5f>> to <<dhi:.5f>> cm at $\\rho_p$ = 1.4 (a window under eq 7, not a value: Cooke et "
    "al.'s particle size is not printed). The lower ends of the intercept windows lie <<m24:.3f>> to <<m36:.3f>> cm above eq 7's $D_0$ at "
    "$n_0$ = 0.1 1/cm$^2$; the 36 and 18 cm/s intercepts need $n_0$ = <<n0l:.4f>> to <<n0h:.4f>> 1/cm$^2$ (a "
    "window, not a value). Free of $n_0$ and $g$: the largest $I_{24}/I_{18}$ the windows allow is <<r24:.5f>>, "
    "below eq 7's $(19/13)^{0.4}$ = <<e24:.5f>>, and the smallest $I_{36}/I_{24}$ is <<r36:.5f>>, above "
    "$(31/19)^{0.4}$ = <<e36:.5f>>. The relative differences (cal - obs)/obs computed from Table 4 run from "
    "<<dv0:.1f>> to <<dv1:.1f>> % (reported only).",
    gap=R1["t4_gap_24_above_others"], gr=100 * R1["t4_gap_rel"], gc=R1["t4_gap_24_36_ratio_corners"],
    g18=R1["t4_gap_24_18_ratio_corners"], gu=R1["t4_gap_all_u_half_cm_s"], alo=R1["t4_A_lo_drop24"], ahi=R1["t4_A_hi_drop24"],
    dlo=R1["t4_dp_lo_drop24_cm"], dhi=R1["t4_dp_hi_drop24_cm"], m24=R1["t4_I_margin_min"],
    m36=max(R1[f"t4_I_margin_{u}"] for u in (36, 24, 18)), n0l=R1["t4_n0_window_lo"], n0h=R1["t4_n0_window_hi"],
    r24=R1["t4_I24_over_I18_hi"], e24=R1["t4_I24_over_I18_eq7"], r36=R1["t4_I36_over_I24_lo"],
    e36=R1["t4_I36_over_I24_eq7"], dv0=100 * min(R1[f"t4_dev_row{i}"] for i in range(1, 9)),
    dv1=100 * max(R1[f"t4_dev_row{i}"] for i in range(1, 9)))

# %% [markdown]
# ### R2: identities of the printed model
#
# These hold for any parameters of the class, so they are identities of the printed equations, not tests of the
# model. With $D_n$ the bubble size at the midpoint of compartment $n$, $\Delta h_n = D_n$ gives
# $\Delta h_n(1 - m/2) = mh_{n-1} + D_0$, so the heights grow geometrically by $q = (2+m)/(2-m)$, which is eq 15,
# with $h_n = D_0(q^n - 1)/m$ and $D_B(h_n) = D_0q^n$. The interchange of compartment $n$ is
# $K_n = (11/D_n)\,\delta_n\Delta h_n = 11\delta_n$, constant wherever $\delta_n$ is constant. Below
# $L_{mf}$, where $\delta = \delta_0$, the continuous compartment count is $\ln(1 + mL_{mf}/D_0)/\ln q$. Its
# integer part counts the complete compartments ending at or below $L_{mf}$, each contributing $11\delta_0/u$
# transfer units. Eqs 11-12 conserve the solids,
# $\int_0^{L_{top}}(1-\delta)\,dh = L_{mf}$, so infinite interchange gives the piston-flow conversion
# $1 - \exp(-kL_{mf}/u)$ whatever the hydrodynamics (Fig. 7's piston curve; the limit removes the interchange
# resistance and keeps the solids distribution).

# %%
_tr = pd.DataFrame(R2["_rows"])
_tr["h_end"] = _tr.h0 + _tr.dh
print(_tr[["h0", "dh", "D", "delta", "K_over_u", "R"]].to_string(float_format=lambda v: f"{v:.5f}"))
say("At the test condition (Lewis et al., $u/u_{mf}$ = 12.8, $\\Delta h_1$ = 1.0 cm) $m$ = <<m:.5f>>, "
    "$D_0$ = <<d0:.5f>> cm, $L$ = <<L:.4f>> cm, $\\delta_0$ = <<de:.5f>> and $L_{top}$ = <<lt:.4f>> cm. The "
    "recursion reproduces eq 15 and the closed form of $h_n$ to <<g15:.0e>> or better (relative). Every untruncated "
    "compartment at the nine conditions has $K_n/(11\\delta_n) = 1$ to <<k3:.0e>> or better; the first "
    "exchanges $K_1$ = <<k1:.4f>> cm/s. <<nd:d>> compartments end below $L_{mf}$ against "
    "$\\ln(1 + mL_{mf}/D_0)/\\ln q$ = <<ndc:.4f>>, <<nt:d>> in all; $NTU_{ex} = \\sum K_n/u$ = <<ntu:.4f>> in the "
    "cascade against <<ntuc:.4f>> in the continuum, and $m/\\ln q$ = <<mq:.5f>> is the dense-bed ratio of the two. "
    "The solids integral equals $L_{mf}$ to <<sol:.0e>> or better (relative), and $\\ln(1-x)$ in the "
    "infinite-interchange limit equals $-kL_{mf}/u$ to <<pis:.0e>> or better (relative).",
    m=R2["tc_m"], d0=R2["tc_D0"], L=R2["tc_L"], de=R2["tc_delta0"], lt=R2["tc_Ltop"], g15=1e-12,
    k3=1e-12, k1=R2["tc_K1_cm_s"], nd=R2["tc_n_dense"], ndc=R2["tc_n_dense_continuous"], nt=R2["tc_n_total"],
    ntu=R2["tc_ntu_ex"], ntuc=R2["tc_ntu_ex_continuum"], mq=R2["tc_m_over_lnq"], sol=1e-12, pis=1e-10)
print(f"(here: eq 15 gap {R2['v_eq15_gap']:.1e}, K/(11 delta) {R2['k3_K_over_11delta_dev']:.1e}, "
      f"solids {R2['v_solids_rel']:.1e}, piston {R2['v_piston_rel']:.1e})")

# %% [markdown]
# ### R3: the first compartment
#
# "Since most of the experimental data were obtained using porous plates, the bubble size at the surface is very
# difficult to estimate. Therefore, the height of initial compartment, $\Delta h_1$, is assumed." Of Fig. 3 they
# write: "the initial height of the compartment, $\Delta h_1$, does not affect greatly on overall conversion even
# for fast reactions. In actual calculation therefore, $\Delta h_1$ = 1.0 cm is used" (p. 1360). Fig. 3 (p. 1362)
# draws nine nearly flat lines over $\Delta h_1$ = 1.0 to 3.0 cm. The page runs its reading A of the printed
# procedure (eq 15, Table 5) over that axis at the nine conditions and reports what it gives beside what Fig. 3
# draws. At $n = 1$, eq 15 gives $\Delta h_1 = D_0/(1 - m/2)$ (p. 1359), which reading A uses to set
# $D_0$. Eq 6 gives $D_B = mh$ for porous plates (p. 1355), and the text directs readers to eq 15 for the $n$-th
# compartment. The text does not say which one Kato and Wen computed; the profiles of Figs 4 and 5 (below) lie nearer to
# E, the levels of Fig. 3 at 1.0 cm mostly nearer to A, the small change that Fig. 3 draws over 1 to 3 cm nearer to E. Both are run. In reading E the first
# compartment has height and bubble size $\Delta h_1$, every later one $D_n = m h_{n-1}/(1 - m/2)$ (eq 15 with
# $D_0$ = 0), and $D_0$ = 0 in eq 10's mean bubble size. For reading A, B (Table 5 literal), C (bubbles capped at $D_R$, assumption 7;
# Table 5 reads $D_R$ without saying where it enters), D ($\varepsilon_{mf}$ 0.4, 0.6),
# F (Appendix: compartments one cloud diameter high) and $g$ = 981 are rerun, and so are the 64 rounding corners
# of the printed inputs ($d_p$, $\rho_p$, $u_{mf}$, $L_{mf}$, $k$, $u/u_{mf}$).

# %%
_t3 = pd.DataFrame([dict(condition=LAB[t], x_1=BASE[f"a_x_dh1_{t}"], x_3=BASE[f"a_x_dh3_{t}"],
                         spread_A=BASE[f"a_spread_{t}"], NTU_1=BASE[f"a_ntu_dh1_{t}"], NTU_3=BASE[f"a_ntu_dh3_{t}"],
                         n_1=BASE[f"a_n_dh1_{t}"], cont=BASE[f"q_spread21_{t}"], B=BASE[f"rB_spread_{t}"],
                         C=BASE[f"rC_spread_{t}"], D04=BASE[f"rD04_spread_{t}"], D06=BASE[f"rD06_spread_{t}"],
                         F=BASE[f"rF_spread_{t}"], g981=BASE[f"g981_spread_{t}"],
                         corners=BASE[f"a_spread41_corner_min_{t}"],
                         xE_1=BASE[f"rE_x_dh1_{t}"], xE_3=BASE[f"rE_x_dh3_{t}"], spread_E=BASE[f"rE_spread_{t}"],
                         nE_1=BASE[f"rE_n_dh1_{t}"], nE_3=BASE[f"rE_n_dh3_{t}"]) for *_, t in FIG])
print(_t3.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("minimum per column: " + ", ".join(f"{c} {_t3[c].min():.4f}" for c in
                                       ("spread_A", "cont", "B", "C", "D04", "D06", "F", "g981", "corners", "spread_E")))

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
dgrid = S.grid(PR, S.GRID_N)
for nm, rr, t in FIG:
    ax = axs[0 if nm == "lewis" else 1]
    l, = ax.plot(dgrid, R3["_xsA"][t], lw=1.5, label=LAB[t])
    qs = [M.x_continuum(S.state(PR, C0, nm, rr, dh1=d))[0] for d in S.grid(PR, S.GRID_CONT_N)]
    ax.plot(S.grid(PR, S.GRID_CONT_N), qs, "--", color=l.get_color(), lw=1)
    ax.plot(dgrid, R3["_xsE"][t], ":", color=l.get_color(), lw=1.5)
for ax, ttl in zip(axs, ("Lewis et al. conditions (Fig. 3 upper)", "Kobayashi et al. conditions (Fig. 3 lower)")):
    ax.set_xlabel(r"$\Delta h_1$ (cm)")
    ax.set_title(ttl, fontsize=10)
    ax.legend(fontsize=7, ncol=2)
axs[0].set_ylabel("conversion x")
fig.suptitle("Reading A (solid), continuum limit (dashed) and reading E (dotted); Fig. 3 draws these nearly flat", fontsize=10)
plt.tight_layout()
plt.show()

# %%
say("Over $\\Delta h_1$ = 1.0 to 3.0 cm the page's reading A of the printed procedure moves $x$ by <<a0:.4f>> to "
    "<<a1:.4f>> (largest minus smallest on a 201-point grid); the "
    "smallest spread lies <<am:.4f>> above the CHOSEN 0.05 (<<amn>>). The minimum over the 64 rounding "
    "corners is <<cm:.4f>>; readings B, D (0.4, 0.6), F and $g$ = 981 give minima of <<b:.4f>>, <<d4:.4f>>, "
    "<<d6:.4f>>, <<f:.4f>> and <<g:.4f>>. Reading C, a cap at $D_R$ (assumption 7; the procedure does not say where $D_R$ enters), brings "
    "the spread below 0.05 at <<nc:d>> of 9 conditions: <<cl>>, where the bubble reaches the column diameter at "
    "$h/L_{mf}$ = <<hw0:.2f>> and <<hw1:.2f>>; elsewhere it stays above 0.05 by at least <<crm:.4f>>. The interchange "
    "transfer units $NTU_{ex}$ fall from <<n1:.3f>> to <<n3:.3f>> at the test condition as $\\Delta h_1$ goes from "
    "1.0 to 3.0 cm. The model gives more than ten compartments at $\\Delta h_1$ = 1.0 cm at <<n10:d>> of 9 "
    "conditions; the text says \"usually greater than ten\" (p. 1362). Reading E, with eq 6's law above the first "
    "compartment, moves $x$ by <<e0:.4f>> to <<e1:.4f>> and stays below 0.05 at <<en:d>> of 9 conditions (the "
    "exception, <<ef>>, gives <<ev:.4f>>); its compartment counts at 1.0 and 3.0 cm are in the table "
    "(<<n1e>> and <<n3e>> at the test condition).",
    a0=BASE["a_spread_min"], a1=max(BASE[f"a_spread_{t}"] for *_, t in FIG), am=BASE["a_spread_min"] - 0.05,
    amn=LAB[min(TAGS_, key=lambda t: BASE[f"a_spread_{t}"])],
    cm=BASE["a_spread41_corner_min"], b=BASE["rB_spread_min"], d4=BASE["rD04_spread_min"],
    d6=BASE["rD06_spread_min"], f=BASE["rF_spread_min"], g=BASE["a_spread_min_g981"], nc=BASE["rC_n_below"],
    cl=" and ".join(f"{LAB[t]} ({BASE[f'rC_spread_{t}']:.4f})" for *_, t in FIG if BASE[f"rC_spread_{t}"] < 0.05),
    hw0=[BASE[f"rC_hwall_over_Lmf_{t}"] for *_, t in FIG if BASE[f"rC_spread_{t}"] < 0.05][0],
    hw1=[BASE[f"rC_hwall_over_Lmf_{t}"] for *_, t in FIG if BASE[f"rC_spread_{t}"] < 0.05][1],
    crm=min(BASE[f"rC_spread_{t}"] - 0.05 for *_, t in FIG if BASE[f"rC_spread_{t}"] >= 0.05),
    n1=BASE["a_ntu_dh1_lewis_12p8"], n3=BASE["a_ntu_dh3_lewis_12p8"], n10=BASE["a_n_dh1_count_above_10"],
    e0=BASE["rE_spread_min"], e1=BASE["rE_spread_max"], en=BASE["rE_n_below_005"],
    ef=LAB[max(TAGS_, key=lambda t: BASE[f"rE_spread_{t}"])], ev=BASE["rE_spread_max"],
    n1e=BASE["rE_n_dh1_lewis_12p8"], n3e=BASE["rE_n_dh3_lewis_12p8"])

# %%
say("With eq 7's initial size held at $D_0$ = 0, 1, 2 or 3 cm in the growth law above the first compartment "
    "($D_B = m h + D_0$, reading E's cascade), the "
    "largest change of $x$ over $\\Delta h_1$ = 1.0 to 3.0 cm at the nine conditions is <<f0:.3f>>, <<f1:.3f>>, "
    "<<f2:.3f>> and <<f3:.3f>>, at most <<fm:.3f>> against the CHOSEN 0.06. With $D_0$ tied to the first compartment "
    "($D_0 = \\Delta h_1 (1 - m/2)$, reading A) the change is <<a0:.3f>> to <<a1:.3f>>. "
    "At Lewis 47.0 the two readings are close (<<l0:.3f>> and <<l1:.3f>>); at the other eight conditions the change of "
    "reading A is at least <<lr:.1f>> times that of reading E.",
    l0=BASE["rE_spread_lewis_47p0"], l1=BASE["a_spread_lewis_47p0"],
    lr=min(BASE[f"a_spread_{t}"] / BASE[f"rE_spread_{t}"] for t in TAGS_ if t != "lewis_47p0"),
    f0=BASE["fixed_d0_0_change_max"], f1=BASE["fixed_d0_1_change_max"], f2=BASE["fixed_d0_2_change_max"],
    f3=BASE["fixed_d0_3_change_max"], fm=BASE["fixed_d0_change_max"],
    a0=BASE["a_spread_min"], a1=max(BASE[f"a_spread_{t}"] for *_, t in FIG))

# %% [markdown]
# **Fig. 3's levels at the paper's own $\Delta h_1$, reported only.** The digitised level of each drawn line at
# $\Delta h_1$ = 1.0 cm (about 0.003 reading error, sidecar) beside $x(1.0)$ under readings A, C and E. The page
# registers the differences from the digitised levels as reported values, without an agreement threshold.
# The levels at $\Delta h_1$ = 3.0 cm (column `x_level_3p0`, read at the right end of the same lines, reading error in the
# sidecar) enter only the count of conditions at which the change over 1.0 to 3.0 cm is nearer to reading E.

# %%
_f3 = pd.DataFrame([dict(condition=LAB[t], fig3_level=lv, x_A=BASE[f"a_x_dh1_{t}"],
                         A_minus_level=BASE[f"a_x_dh1_{t}"] - lv, x_C=BASE[f"rC_x_dh1_{t}"],
                         C_minus_level=R3["_xsC"][t][0] - lv, x_E=BASE[f"rE_x_dh1_{t}"],
                         E_minus_level=BASE[f"rE_x_dh1_{t}"] - lv) for t, lv in zip(F3.tag, F3.x_level)])
print(_f3.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

# %%
_d2 = {t: (lambda m: m * BASE_DH1 / (1.0 - m / 2.0))(S.state(PR, C0, nm, rr)["m"]) for nm, rr, t in FIG}
_sm = [v for v in _d2.values() if v < BASE_DH1]
say("**Reading E lets the bubble shrink once.** Above a first compartment with a <<d1:.1f>> cm bubble, the second bubble "
    "$m\\Delta h_1/(1 - m/2)$ is smaller at <<n:d>> of the nine conditions (<<lo:.2f>> to <<hi:.2f>> cm), against assumption "
    "7's continuous growth (p. 1355). Eq 6 in the first compartment too would remove this step; that reading is not run, and it may lie nearer to the drawn curves than reading E, which the page therefore does not call the nearest reading.",
    d1=BASE_DH1, n=len(_sm), lo=min(_sm), hi=max(_sm))

# %% [markdown]
# **The calculated profiles of Figs 4 and 5.** The paper draws the bubble-phase concentration that its model gives against
# height for Lewis et al.'s bed (Fig. 4, p. 1362) and Kobayashi et al.'s 20 cm bed [21] (Fig. 5, p. 1363). Here they
# are compared with readings A and E at $\Delta h_1$ = 1.0 cm, each compartment's concentration placed at its
# upper end. The captions print $D_R$, $L_{mf}$ and $k$, not $u_{mf}$: the page takes 0.73 and 2.1 cm/s from Fig. 3, whose
# lower panel is another bed with the same $d_p$ and $\rho_p$ (Fig. 8 table, p. 1365). Fig. 7 (p. 1364) draws the calculated conversion of
# the bed of Fig. 5, and the abscissae of its measured circles (the ordinates are not read) imply a $u_{mf}$ for it, below. Figs 6 and 9
# draw further calculated profiles that the page does not use.

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, ff, ttl in zip(axs, ("Fig 4", "Fig 5"), ("Lewis et al., Fig. 4", "Kobayashi et al. [21], Fig. 5")):
    for q_, (rr, g_) in enumerate(PR["fig45"][PR["fig45"].figure == ff].groupby("u_over_umf")):
        ax.plot(g_.h_over_Lmf, g_.Cb_over_C0, "o", ms=4, color=f"C{q_}", label=f"$u/u_{{mf}}$ = {rr:g}")
        for rd, ls in (("A", "-"), ("E", ":")):
            ax.plot(*R6["_curves"][(ff, rr, rd)], ls, lw=1.3, color=f"C{q_}")
    ax.set_xlabel(r"$h/L_{mf}$")
    ax.set_title(ttl, fontsize=10)
    ax.legend(fontsize=8)
axs[0].set_ylabel(r"bubble phase $C_b/C_0$")
fig.suptitle("Calculated profiles of the paper (points, digitised), reading A (solid) and reading E (dotted)", fontsize=10)
plt.tight_layout()
plt.show()
PROF = [k_[len("prof_rms_A_"):] for k_ in R6 if k_.startswith("prof_rms_A_")]
print(pd.DataFrame([dict(curve=t.replace("p", "."), rms_A=R6[f"prof_rms_A_{t}"], rms_E=R6[f"prof_rms_E_{t}"])
                    for t in PROF]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
_u18, _u15 = (S.r6_profiles(PR, replace(C0, fig5_umf=u_)) for u_ in (1.8, 1.5))
_mid = S.r6_profiles(PR, middle=True)
_a4, _e4 = ([R6[f"prof_rms_{rd}_{t}"] for t in PROF if t.startswith("fig4")] for rd in "AE")
_a5, _e5 = ([R6[f"prof_rms_{rd}_{t}"] for t in PROF if t.startswith("fig5")] for rd in "AE")
say("The rms distance to the drawn curves is <<a4l:.3f>> to <<a4h:.3f>> for reading A and <<e4l:.3f>> to <<e4h:.3f>> for "
    "reading E in Fig. 4, and <<a5l:.3f>> to <<a5h:.3f>> against <<e5l:.3f>> to <<e5h:.3f>> in Fig. 5: E is nearer at "
    "<<n:d>> of 7 velocities. Fig. 5's part of this rests on the assumed $u_{mf}$: with 1.8 cm/s E is nearer at <<n18:d>> "
    "of its 4 curves, with 1.5 cm/s at <<n15:d>>. With each concentration placed at the middle of its compartment "
    "E is nearer at <<nm:d>> of 7. In Fig. 4 E's distances exceed the reading error of at most 0.008, so the page does "
    "not identify the paper's program.",
    a4l=min(_a4), a4h=max(_a4), e4l=min(_e4), e4h=max(_e4), a5l=min(_a5), a5h=max(_a5), e5l=min(_e5), e5h=max(_e5),
    n=R6["prof_n_nearer_E"], n18=_u18["_n_fig5"], n15=_u15["_n_fig5"], nm=_mid["prof_n_nearer_E"])

# %% [markdown]
# ### R4: the staging against its continuum limit
#
# Is the $\Delta h_1$ effect an artefact of the coarse staging? The page's staging family uses nominal heights $D_n/s$, with
# Kato and Wen's nominal one-bubble-diameter height at $s$ = 1. As $s \to \infty$ the cascade becomes
# $u\,dC_b/dh = -r(h)C_b$. Expanding $\ln(1 + R_n) = R_n - R_n^2/2$ with the midpoint rule exact to second order gives
# $\ln C_s - \ln C_\infty = J/s + O(s^{-2})$ with $J = \int r^2D_B\,dh/(2u^2)$: the staging lowers the conversion
# at first order in $1/s$. Without compartments $\Delta h_1$ has no meaning of its own: the continuum limit holds
# $D_0 = \Delta h_1(1 - m/2)$ fixed, so its spread is the effect of $D_0$. The text reads the staging as "close to plug flow" (p. 1362).

# %%
_err = np.array(R4["_err"])
_s = np.array(S.S_LIST, float)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].plot(1 / _s, _s * _err, "o-", label=r"$s(\ln C_s - \ln C_\infty)$")
axs[0].axhline(R4["s_J_leading"], color="k", lw=0.8, ls="--", label=r"$J=\int r^2D_B\,dh/(2u^2)$")
axs[0].set_xscale("log")
axs[0].set_xlabel("1/s")
axs[0].legend(fontsize=8)
axs[0].set_title("staging family at the test condition", fontsize=10)
pt = S.state(PR, C0, *S.TEST)
rows_ = R2["_rows"]
hb = np.concatenate([[0.0], np.cumsum([r_["dh"] for r_ in rows_])])
cb = np.concatenate([[1.0], np.cumprod([1.0 / (1.0 + r_["R"]) for r_ in rows_])])
axs[1].step(hb, cb, where="post", label="cascade (reading A)")
hh = np.linspace(0.0, pt["Ltop"], 1201)
rr_ = M.rate(pt, 0.5 * (hh[1:] + hh[:-1]))
axs[1].plot(hh, np.exp(-np.concatenate([[0.0], np.cumsum(rr_ * np.diff(hh))]) / pt["u"]), label="continuum")
axs[1].set_xlabel("h (cm)")
axs[1].set_ylabel(r"$C_b/C_0$")
axs[1].legend(fontsize=8)
axs[1].set_title("bubble-phase profile, test condition", fontsize=10)
plt.tight_layout()
plt.show()
say("At $\\Delta h_1$ = 1.0 cm the staging lowers $x$ below its continuum limit by <<s0:.4f>> to <<s1:.4f>> "
    "over the nine conditions, at most <<sr:.3f>> of the $\\Delta h_1$ spread (<<srn>>). The continuum spread "
    "(21-point grid) is <<q0:.4f>> at its smallest, so the dependence on $\\Delta h_1$ survives refinement in reading A. At the test condition "
    "the observed orders of $\\ln C_s - \\ln C_\\infty$ at $s$ = 32, 64, 128 are <<o1:.4f>>, <<o2:.4f>>, <<o3:.4f>>, "
    "and the Richardson value of $s(\\ln C_s - \\ln C_\\infty)$ from $s$ = 128 and 256 is <<jr:.5f>> against "
    "$J$ = <<j:.5f>> (relative gap <<jg:.1e>>).",
    s0=BASE["a_staging_effect_min"], s1=BASE["a_staging_effect_max"], sr=BASE["a_staging_over_spread_max"],
    srn=LAB[max(TAGS_, key=lambda t: BASE[f"a_staging_effect_{t}"] / BASE[f"a_spread_{t}"])],
    q0=BASE["q_spread21_min"], o1=BASE["s_order_s32"], o2=BASE["s_order_s64"], o3=BASE["s_order_s128"],
    jr=BASE["s_J_richardson"], j=BASE["s_J_leading"], jg=BASE["s_J_rel_gap"])

# %% [markdown]
# ### R5: the emulsion velocity, solved in pymrm
#
# "One of the weaknesses of this model as in any other model is the uncertainty of knowledge of gas velocity in
# the emulsion phase, $u_e$"; the conversion is "rather insensitive to the value of $u_e$" (p. 1364). The paper
# prints no calculation behind that. Its eq 13 (p. 1358, after Kunii and Levenspiel) gives $u_e$ from the wake fraction;
# the page does not use it. The page's closure (CHOSEN, stated): a constant superficial $u_e$ in
# $\pm u_{mf}$, the bubble phase carrying $u - u_e$, the same fractions and $K'$. For $u_e < 0$ the emulsion gas
# flows down and recirculates into the bubble inlet (E2.1's loop). The reported $u_e$ conversion comparisons use Richardson
# extrapolation from 1600 and 3200 cells. The figure uses 800 and 1600 cells for the conversion curves and 1600 cells
# for the profiles.

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for nm, rr, t in FIG:
    axs[0].plot(S.UE_FIG, R5[f"_fig_{t}"], "o-", ms=3, lw=1, label=LAB[t])
axs[0].set_xlabel(r"$u_e/u_{mf}$")
axs[0].set_ylabel("conversion x")
axs[0].legend(fontsize=7, ncol=2)
axs[0].set_title(r"$\Delta h_1$ = 1.0 cm (pymrm, Richardson of 800 and 1600 cells)", fontsize=9)
for ue, sol in R5["_profiles"].items():
    l, = axs[1].plot(sol.bed.x_c, sol.C[:, 0], lw=1.4, label=f"bubble, $u_e$ = {ue:+.0f} $u_{{mf}}$")
    axs[1].plot(sol.bed.x_c, sol.C[:, 1], "--", lw=1, color=l.get_color(), label=f"emulsion, {ue:+.0f}")
axs[1].set_xlabel("h (cm)")
axs[1].set_ylabel(r"$C/C_0$")
axs[1].legend(fontsize=7)
axs[1].set_title("test condition, 1600 cells", fontsize=9)
plt.tight_layout()
plt.show()
_tu = pd.DataFrame([dict(condition=LAB[t], dx_plus=BASE[f"u_dx_plus_{t}"], dx_minus=BASE[f"u_dx_minus_{t}"],
                         cont_spread=R3["_sQ"][t], ratio=BASE[f"u_over_qspread_{t}"]) for *_, t in FIG])
print(_tu.to_string(index=False, float_format=lambda v: f"{v:+.5f}"))
say("At the endpoints $u_e = \\pm u_{mf}$, the largest absolute change from $u_e = 0$ is <<ue:.4f>> (<<uen>>), and the larger of "
    "$|\\Delta x(\\pm u_{mf})|$ is at most <<ur:.3f>> of the continuum $\\Delta h_1$ spread at the same condition "
    "(<<urn>>). The range is a page choice. At the test condition, the local sensitivity "
    "$dx/d(u_e/u_{mf})$ at $u_e$ = 0 is approximately <<sl:.4f>>, estimated by a central difference over "
    "$\\pm 0.05u_{mf}$.",
    ue=max(max(abs(BASE[f"u_dx_plus_{t}"]), abs(BASE[f"u_dx_minus_{t}"])) for *_, t in FIG),
    ur=BASE["u_over_qspread_max"], sl=BASE["u_slope_dx_dUe_rich"],
    uen=LAB[max(TAGS_, key=lambda t: max(abs(BASE[f"u_dx_plus_{t}"]), abs(BASE[f"u_dx_minus_{t}"])))],
    urn=LAB[max(TAGS_, key=lambda t: BASE[f"u_over_qspread_{t}"])])

# %%
_u13 = {LAB[t]: S.eq13_ue(PR, nm, rr, 0.25) for nm, rr, t in FIG}
_out = [k_ for k_, v in _u13.items() if abs(v) > 1.0]
say("For comparison, eq 13 with a wake fraction of 0.25 (the paper gives 0.2 to 0.3), $\\varepsilon_{mf}$ = 0.5 and "
    "$u_b$ at reading A's mean bubble size gives $u_e/u_{mf}$ = <<lo:.1f>> to <<hi:.2f>> over the nine conditions, "
    "outside the page's $\\pm 1$ at <<o>>; the comparison above does not cover those values. The paper says that eq 13 "
    "yields 0 for $u/u_{mf}$ = 5 to 6 (p. 1358); here it gives <<v59:.2f>> at 5.9.",
    lo=min(_u13.values()), hi=max(_u13.values()), o=", ".join(_out), v59=_u13["Kobayashi 5.9"])

# %% [markdown]
# ### R6: reported, no claim of agreement
#
# The Appendix (p. 1368) repeats the calculation with compartments one cloud diameter high and states "The maximum
# difference is 1.5 per cent for all the experimental data tested." The Appendix leaves open whether the 1.5 per cent is a
# relative difference or a difference in conversion percentage points.

# %%
say("At the nine Fig. 3 conditions (reading F against A, $\\Delta h_1$ = 1.0 cm, $\\varepsilon_{mf}$ 0.4 to 0.6) "
    "the maximum absolute difference in $x$ is <<ab:.4f>>, and the maximum relative difference is <<rl:.2f>> %. "
    "The Appendix reports a maximum of 1.5 per cent for all the experimental data tested, without saying whether it is "
    "relative or in percentage points.",
    ab=BASE["rF_abs_diff_max"], rl=100 * BASE["rF_rel_diff_max"])

# %% [markdown]
# **Misprints and ambiguities recorded from the page images** (none changes an input): eq 24's weights
# $(L - L_{mf})/L_{mf} + L_{mf}/L$ do not sum to one (Fig. 9 only, not used); the Notation says $\bar C$ is
# "defined in Eq (23)", gives $\rho_p$ in "cm$^2$/sec" and the phase fractions in "1/sec"; Table 4 prints the
# 36 cm/s $u/u_{mf}$ as "72" (read 7.2 = 36/5); Fig. 3 labels
# the Lewis et al. bed $L_{mf}$ 24 cm where Figs 4 and 7 print 24.2 cm (possibly rounding; the page uses Fig. 3's own labels).

# %% [markdown]
# ## Validation
#
# V1: the pymrm ladder $n$ = 100 to 3200 at the test condition and Kobayashi 4.4, $u_e \in \{0, +u_{mf}, -u_{mf}\}$:
# the last three observed orders of $x$ (`pymrm.checks.observed_orders`) per quantity, window [0.9, 1.1] fixed
# before the run (first-order upwind). V2: the Richardson values (last pair) against the quadrature at $u_e = 0$
# within max(3 x the change of the extrapolant between the last two pairs, 1e-9), and against `solve_bvp` at
# $u_e = \pm u_{mf}$ within 1e-6; `solve_bvp` shares the coefficient function `coefficients()` with the pymrm route,
# so that gap tests the discretisation and the loop closure, not the coefficients. V3 checks the relative discrete balance $|u(1 - C_{out}) - k\sum(\phi_cC_b + \phi_eC_e)\Delta h|$ over
# $u(1 - C_{out})$ from the same cell values at each level of the V1 validation ladder, with a bound of 1e-12. V4: the check table above. V5: the
# Table 4 LP windows against the closed-form two-row windows.

# %%
for k_, v_ in R5.items():
    if k_.startswith("v1_orders_"):
        print(f"{k_[10:]:<20} orders {', '.join(f'{o:.4f}' for o in v_)}")
say("V1: the smallest and largest of the <<nq:d>> x 3 orders are <<o0:.4f>> and <<o1:.4f>>. V2: the largest "
    "quadrature gap is <<q:.3f>> of its allowance; the largest `solve_bvp` gap is <<b:.1e>> (bound 1e-6). V3: every "
    "validation-ladder balance is below 1e-12 (here at most <<c:.0e>>). V5: LP and closed-form windows agree to 1e-12 or better "
    "(here <<v5:.0e>>). V4: all check rows met.",
    nq=R5["v1_n_quantities"], o0=R5["v1_order_min"], o1=R5["v1_order_max"], q=R5["v2_quad_ratio_max"],
    b=R5["v2_bvp_gap_max"], c=max(R5["v3_companion_max"], 1e-16), v5=max(R1["v5_lp_closed_gap"], 1e-17))

# %%
_f7 = PR["fig7"]
_ca, _ce = (R6[f"prof_rms_cap{rd}_fig4_35p3"] for rd in "AE")
_g4 = PR["fig45"][(PR["fig45"].figure == "Fig 4") & (PR["fig45"].u_over_umf == 35.3)].iloc[0]
_pE = S.state(PR, C0, "lewis", 35.3, c=dict(PR["cond"]["lewis"]["val"], Lmf=float(_g4.L_mf_cm), k=float(_g4.k_per_s)),
              first_only=True)
_dbE = M.bubble_size(_pE, _pE["Ltop"])
say("Fig. 7's measured circles for the bed of Fig. 5 (abscissae only) imply $u_{mf}$ = <<ui>> cm/s at $u/u_{mf}$ = <<ur>>; "
    "<<n:d>> of the four agree with the assumed <<umf:.1f>> cm/s within <<tol:.0%>> (CHOSEN). Fig. 7's calculated curve for this "
    "bed, read at $u/u_{mf}$ = <<r7>> (reading error <<er:.2f>>), is <<yc>>, against reading A <<ya>> and reading E <<ye>>: "
    "reading A is nearer at <<n7:d>> of the three points. At $u/u_{mf}$ = 35.3 in Fig. 4 the bubble of reading E "
    "reaches <<db:.0f>> cm, in a <<dr:.1f>> cm column, and the cap at the column diameter (assumption 7) matters as much as the choice of "
    "reading: the rms distance to the drawn curve is <<ca:.3f>> for A and <<ce:.3f>> for E with the cap, against "
    "<<a0:.3f>> and <<e0:.3f>> without it.",
    ui=", ".join(f"{v:.2f}" for v in R6["fig7_umf_implied"]), ur=", ".join(f"{v:g}" for v in _f7.u_over_umf),
    n=R6["fig7_n_umf_agree"], tol=S.UMF_TOL, er=_f7.error.max(), umf=PR["cond"]["koba"]["val"]["umf"], n7=R6["fig7_n_nearer_A"],
    r7=", ".join(f"{v:g}" for v in _f7.u_over_umf.dropna()[_f7.x_level.notna()]),
    yc=", ".join(f"{v:.3f}" for v in _f7.x_level.dropna()),
    ya=", ".join(f"{v:.3f}" for v in R6["fig7_x_A"]), ye=", ".join(f"{v:.3f}" for v in R6["fig7_x_E"]),
    ca=_ca, ce=_ce, db=float(_dbE), dr=PR["cond"]["lewis"]["val"]["DR"], a0=R6["prof_rms_A_fig4_35p3"], e0=R6["prof_rms_E_fig4_35p3"])

# %% [markdown]
# ### Claims
#
# The result values and verdict bounds registered for CI are listed below. Closed-form, LP and quadrature values carry a tight relative
# tolerance (1e-9); pymrm Richardson values 1e-6. Verdicts are bounds with their thresholds (CHOSEN, fixed before
# the run); identities of the printed equations are labelled so.

# %%
TAGS = [t for *_, t in FIG]
VAL = (["t4_A_lo_36", "t4_A_hi_36", "t4_A_lo_24", "t4_A_hi_24", "t4_A_lo_18_lp", "t4_A_hi_18_lp", "t4_gap_rel",
        "t4_gap_24_36_ratio_corners", "t4_gap_24_18_ratio_corners", "t4_A_lo_drop24", "t4_A_hi_drop24",
        "t4_dp_lo_drop24_cm", "t4_dp_hi_drop24_cm", "t4_n0_window_lo", "t4_n0_window_hi", "t4_I24_over_I18_hi",
        "t4_I24_over_I18_eq7", "t4_I36_over_I24_lo", "t4_I36_over_I24_eq7"]
       + [f"t4_{q}_{u}" for u in (36, 24, 18) for q in ("I_lo", "I_hi", "D0_eq7_n0p1", "I_margin")]
       + [f"t4_dev_row{i}" for i in range(1, 9)]
       + ["tc_m", "tc_D0", "tc_L", "tc_delta0", "tc_Ltop", "tc_K1_cm_s", "tc_n_dense_continuous", "tc_ntu_ex",
          "tc_ntu_ex_continuum", "tc_m_over_lnq", "tc_x_cascade", "tc_x_continuum"]
       + [f"{q}_{t}" for t in TAGS for q in ("a_x_dh1", "a_x_dh3", "a_spread", "a_ntu_dh1", "a_ntu_dh3",
                                            "q_spread21", "a_staging_effect", "a_spread41_corner_min", "rB_spread",
                                            "rC_spread", "rD04_spread", "rD06_spread", "rF_spread", "g981_spread",
                                            "rC_hwall_over_Lmf", "rC_x_dh1", "rE_spread", "rE_x_dh1")]
       + ["a_staging_effect_min", "a_staging_effect_max", "rE_spread_min", "rE_spread_max", "rF_abs_diff_max", "rF_rel_diff_max", "s_J_leading",
          "s_J_richardson", "s_J_rel_gap", "s_order_s32", "s_order_s64", "s_order_s128"])
for n_ in VAL:
    claims.value(n_, BASE[n_], rtol=1e-9)
for t in PROF:
    for rd in ("A", "E"):
        claims.value(f"prof_rms_{rd}_{t}", BASE[f"prof_rms_{rd}_{t}"], rtol=1e-6,
                     note=f"rms distance of reading {rd} at 1.0 cm from the digitised bubble-phase curve")
for rd in ("A", "E"):
    claims.value(f"prof_rms_cap{rd}_fig4_35p3", BASE[f"prof_rms_cap{rd}_fig4_35p3"], rtol=1e-6,
                 note=f"rms distance of reading {rd} at 1.0 cm with the bubble capped at the column diameter from the "
                      "digitised Fig. 4 curve at u/u_mf 35.3")
claims.exact("prof_n_nearer_E", BASE["prof_n_nearer_E"], margin=BASE["prof_margin"], min_margin=0.01,
             note="curves of Figs 4 and 5 nearer to reading E than to A, of 7 (u_mf of Fig. 5 taken as 2.1 cm/s); "
                  "margin = smallest difference of the two rms distances")
VAL5 = ([f"{q}_{t}" for t in TAGS for q in ("u_dx_plus", "u_dx_minus", "u_over_qspread")]
        + ["u_slope_dx_dUe_rich"])
for n_ in VAL5:
    claims.value(n_, BASE[n_], rtol=1e-6)
# Fig. 3 levels: reported differences (digitised levels, no verdict); registered so that they cannot drift
for t, lv in zip(F3.tag, F3.x_level):
    BASE[f"fig3_A_minus_level_{t}"] = BASE[f"a_x_dh1_{t}"] - lv
    BASE[f"fig3_C_minus_level_{t}"] = R3["_xsC"][t][0] - lv
    BASE[f"fig3_E_minus_level_{t}"] = BASE[f"rE_x_dh1_{t}"] - lv
    claims.value(f"fig3_E_minus_level_{t}", BASE[f"fig3_E_minus_level_{t}"], rtol=1e-6,
                 note="reported only: reading E at 1.0 cm minus Fig. 3's digitised level")
    claims.value(f"fig3_A_minus_level_{t}", BASE[f"fig3_A_minus_level_{t}"], rtol=1e-6,
                 note="reported only: reading A at 1.0 cm minus Fig. 3's digitised level")
    claims.value(f"fig3_C_minus_level_{t}", BASE[f"fig3_C_minus_level_{t}"], rtol=1e-6,
                 note="reported only: reading C at 1.0 cm minus Fig. 3's digitised level")
_n3, _m3 = S.f3_nearer(C0, F3.x_level, [BASE[f"a_x_dh1_{t}"] for t in F3.tag], [BASE[f"rE_x_dh1_{t}"] for t in F3.tag])
claims.exact("fig3_n_nearer_A", _n3, margin=_m3, min_margin=0.004,
             note="Fig. 3 conditions at which reading A at 1.0 cm is nearer to the drawn level than reading E by more than the "
                  "reading error 0.003, of 9; margin = smallest distance of any gain from 0.003")
_n3c, _m3c = S.f3_change_nearer(
    C0, F3.x_level, F3.x_level_3p0, [[BASE[f"a_x_dh{k}_{t}"] for t in F3.tag] for k in (1, 3)],
    [[BASE[f"rE_x_dh{k}_{t}"] for t in F3.tag] for k in (1, 3)])
claims.exact("fig3_n_change_nearer_E", _n3c, margin=_m3c, min_margin=0.004,
             note="Fig. 3 conditions at which reading E's change of x over Delta h_1 = 1.0 to 3.0 cm is nearer to the drawn change "
                  "than reading A's, at both ends of the reading error 0.008 of the drawn change, of 9; margin = smallest "
                  "such gain")
_n3k, _m3k = S.f3_change_nearer(
    C0, F3.x_level, F3.x_level_3p0, [[R3["_xsC"][t][k] for t in F3.tag] for k in (0, -1)],
    [[BASE[f"rE_x_dh{k}_{t}"] for t in F3.tag] for k in (1, 3)])
claims.exact("fig3_n_change_nearer_E_capped", _n3k, margin=_m3k, min_margin=0.004,
             note="the same count with reading C (reading A capped at the column diameter) in place of reading A, of 9")
claims.exact("fig7_n_nearer_A", BASE["fig7_n_nearer_A"], margin=BASE["fig7_margin"], min_margin=0.01,
             note="points of Fig. 7's calculated curve for the 20 cm bed (u_mf 2.1 cm/s) nearer to reading A than to E, of 3; "
                  "margin = smallest difference of the two distances")
claims.exact("fig7_n_umf_agree", BASE["fig7_n_umf_agree"], margin=BASE["fig7_umf_margin"], min_margin=0.005,
             note="measured circles of Fig. 7 for the 20 cm bed whose abscissa implies u_mf within 5 % (CHOSEN) of Fig. 5's "
                  "assumed value, of 4; margin = smallest distance of any deviation from 0.05")
CH = "threshold fixed before the run (CHOSEN)"
BOUNDS = [  # name, min, max, basis, note, structural
    ("t4_gap_24_above_others", 0.0, None, "chosen", "24 cm/s A-window above the 36 and 18 windows; hypothesis: the printed u/u_mf entered eq 7; " + CH, False),
    ("t4_gap_all_ratio_corners", 0.0, None, "chosen", "same, u/u_mf also at its rounding corners; " + CH, False),
    ("t4_gap_all_u_half_cm_s", None, 0.0, "chosen", "slope windows with u uncertain by 0.5 cm/s overlap (largest lower end minus smallest upper end below zero); " + CH, False),
    ("t4_I_margin_min", 0.0, None, "chosen", "smallest intercept lower corner minus eq 7's D_0 at n_0 = 0.1; " + CH, False),
    ("t4_ratio_margin_24_18", 0.0, None, "chosen", "(19/13)^0.4 minus the largest I24/I18 (n_0- and g-free); " + CH, False),
    ("t4_ratio_margin_36_24", 0.0, None, "chosen", "smallest I36/I24 minus (31/19)^0.4 (n_0- and g-free); " + CH, False),
    ("v5_lp_closed_gap", None, 1e-12, "tolerance", "LP (HiGHS) against the closed-form two-row windows", False),
    ("v_eq15_gap", None, 1e-12, "identity", "recursion against eq 15 and h_n = D0 (q^n - 1)/m (identity of the printed equations at s = 1)", False),
    ("k3_K_over_11delta_dev", None, 1e-12, "identity", "K_n/(11 delta_n) - 1 over untruncated compartments, nine conditions (identity of eqs 14, 21)", False),
    ("v_solids_rel", None, 1e-12, "identity", "int (1 - delta) dh = L_mf (identity of eqs 11-12)", False),
    ("v_piston_rel", None, 1e-10, "identity", "ln(1 - x) at K' = inf against -k L_mf/u (identity; quad epsrel 1e-13)", False),
    ("v_ntu_dense_gap", None, 1e-10, "tolerance", "dense-bed NTU closed form against quad of the same integrand (an antiderivative)", True),
    ("a_spread_min", S.SPREAD_MIN, None, "chosen", "reading A, printed inputs, 201-point grid; " + CH, False),
    ("a_spread41_corner_min", S.SPREAD_MIN, None, "chosen", "64 rounding corners, 41-point grid; " + CH, False),
    ("rB_spread_min", S.SPREAD_MIN, None, "chosen", "reading B; " + CH, False),
    ("rD04_spread_min", S.SPREAD_MIN, None, "chosen", "reading D, eps_mf 0.4; " + CH, False),
    ("rD06_spread_min", S.SPREAD_MIN, None, "chosen", "reading D, eps_mf 0.6; " + CH, False),
    ("rF_spread_min", S.SPREAD_MIN, None, "chosen", "reading F (Appendix); " + CH, False),
    ("a_spread_min_g981", S.SPREAD_MIN, None, "chosen", "g = 981; " + CH, False),
    ("q_spread21_min", S.SPREAD_MIN, None, "chosen", "continuum limit, 21-point grid; " + CH, False),
    ("fixed_d0_change_max", None, 0.06, "chosen", "reading E's cascade with D_0 held at 0, 1, 2 and 3 cm over Delta h_1 = 1.0 to 3.0 cm, nine conditions; CHOSEN: 0.06 is the bound of reading E, which is the case D_0 = 0", False),
    ("a_staging_over_spread_max", None, 1.0, "chosen", "(x_cont - x_casc)(1.0 cm)/spread_A; " + CH, False),
    ("s_order_min", 0.95, None, "theory", "staging family, orders at s = 32, 64, 128 (first order in 1/s)", False),
    ("s_order_max", None, 1.05, "theory", "staging family, orders at s = 32, 64, 128", False),
    ("s_J_abs_rel_gap", None, 2e-3, "chosen", "Richardson of s (ln C_s - ln C_inf) against J; " + CH, False),
    ("v1_order_min", 0.9, None, "theory", "first-order upwind, last three orders of 6 quantities, per quantity", False),
    ("v1_order_max", None, 1.1, "theory", "first-order upwind, last three orders of 6 quantities", False),
    ("v2_quad_ratio_max", None, 1.0, "chosen", "|Richardson - quad| / max(3 x change of the extrapolant, 1e-9); " + CH, False),
    ("v2_bvp_gap_max", None, 1e-6, "tolerance", "Richardson against solve_bvp (tol 1e-9) at u_e = +-u_mf", False),
    ("v3_companion_max", None, 1e-12, "identity", "discrete balance of the pymrm solve, every level and case", False),
    ("u_over_qspread_max", None, 1.0, "chosen", "max |dx(+-u_mf)| over the continuum Delta h_1 spread; u_e range CHOSEN; " + CH, False),
]
for n_, lo_, hi_, b_, note_, s_ in BOUNDS:
    claims.bound(n_, BASE[n_], min=lo_, max=hi_, basis=b_, note=note_, structural=s_)
claims.exact("t4_all8_feasible_flag", BASE["t4_all8_feasible_flag"], note="1 = the eight Table 4 rows are infeasible for one A (LP)")
for n_ in ("tc_n_total", "tc_n_dense"):
    claims.exact(n_, BASE[n_], note="compartments at the test condition")
for t in TAGS:
    claims.exact(f"a_n_dh1_{t}", BASE[f"a_n_dh1_{t}"], note="compartments at Delta h_1 = 1.0 cm")
claims.count("a_n_dh1_count_above_10", [BASE[f"a_n_dh1_{t}"] for t in TAGS], 10.5, min_margin=0.4, relative=False,
             note="conditions with more than ten compartments at Delta h_1 = 1.0 cm, of 9")
claims.exact("rC_n_below", BASE["rC_n_below"], margin=BASE["rC_margin"], min_margin=0.005,
             note="reading C conditions with a spread below 0.05, of 9; margin = smallest |spread - 0.05|")
claims.exact("rE_n_below_005", BASE["rE_n_below_005"], margin=BASE["rE_margin"], min_margin=0.005,
             note="reading E conditions with a spread below 0.05, of 9; margin = smallest |spread - 0.05|")
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# The first row reruns the clean configuration. Each subsequent row injects one defect through a configuration field, everywhere that field enters, and reruns the studies
# that read it. A row that applies a defect to one route only says so in its label.

# %%
ROWS = [  # (label, configuration)
    ("control: clean rerun", C0),
    ("Table 4: D_B cal at 24 cm/s read 11.6 and 19.1", replace(C0, t4_cal=((3, 11.6), (4, 19.1)))),
    ("Table 4: D_B cal at 36 cm/s, 20 cm read 16.3", replace(C0, t4_cal=((1, 16.3),))),
    ("Table 4: D_B cal at 18 cm/s, 20 cm read 9.2", replace(C0, t4_cal=((5, 9.2),))),
    ("Table 4: every D_B obs 1 cm larger", replace(C0, t4_obs_shift=1.0)),
    ("eq 7: n_0 = 0.035 1/cm2", replace(C0, n0=0.035)),
    ("eq 7: exponent 0.25 in place of 0.4", replace(C0, d0_expo=0.25)),
    ("eq 7: exponent 0.6 in place of 0.4", replace(C0, d0_expo=0.6)),
    ("Table 4 LP: half unit x 1.02 in the LP route only", replace(C0, lp_half_scale=1.02)),
    ("Table 4: u uncertain by 0.25 cm/s in place of 0.5", replace(C0, t4_u_half=0.25)),
    ("eq 14: F_0 = 110/D_B (interchange x 10)", replace(C0, c11_scale=10.0)),
    ("eq 7: coefficient 1.4 read 2.8", replace(C0, c_db_scale=2.0)),
    ("eq 12 without the 2", replace(C0, eq12_div=1.0)),
    ("F_on on the bubble phase (bubble plus cloud), not on the bubble", replace(C0, exchange_on="bubble_phase")),
    ("compartments twice the bubble diameter (s = 0.5)", replace(C0, stage_s=0.5)),
    ("plug-flow compartments, exp(-R_n)", replace(C0, plug=True)),
    ("Appendix: cloud ratio to the first power", replace(C0, cloud_exp=1.0)),
    ("u_e range +-3 u_mf", replace(C0, ue_range=3.0)),
    ("Figs 4 and 5: first compartment 2 cm", replace(C0, prof_dh1=2.0)),
    ("Fig. 5: u_mf 1.5 cm/s in place of 2.1", replace(C0, fig5_umf=1.5)),
    ("Fig. 4: column diameter of the cap read twice as large", replace(C0, dr_scale=2.0)),
    ("Fig. 3: every digitised level read 0.06 too high", replace(C0, f3_shift=0.06)),
    ("Fig. 3: every digitised level at 3.0 cm read 0.10 too low", replace(C0, f3_shift3=-0.10)),
    ("Fixed D_0 study: D_0 tied to the first compartment", replace(C0, d0_tied=True)),
    ("Fig. 7: every digitised point read 0.15 too high", replace(C0, f7_shift=0.15)),
    ("K' x 1.01 in the pymrm route only", replace(C0, exchange_scale=1.01)),
    ("K' x 1.01 in the pymrm emulsion rows only", replace(C0, exchange_asym=1.01)),
    ("linear-upwind (second-order) bubble fluxes in the pymrm route", replace(C0, tvd=True)),
    ("pymrm ladder: [0, L_mf] kept at its 100-cell faces", replace(C0, freeze_first=True)),
]
STUDIES = {"r1_table4": S.r1_table4, "r2_identities": S.r2_identities, "r3_first_compartment": S.r3_first_compartment,
           "r4_staging": S.r4_staging, "r5_emulsion": S.r5_emulsion,
           "r6_profiles": S.r6_profiles}
BASE_BY = dict(zip(STUDIES, (R1, R2, R3, R4, R5, R6)))
_t = time.time()
claims.define_rows([r_ for r_, _ in ROWS])
BREAK, CRASH = [], set()
for row, cfg in ROWS:
    Mb = {}
    for sn, f in STUDIES.items():
        try:
            res = f(PR, cfg) if (S.changed(cfg, sn) or row.startswith("control")) else BASE_BY[sn]
        except (ValueError, RuntimeError, ZeroDivisionError) as e:
            print(f"{row} [{sn}]: {type(e).__name__}: {str(e)[:90]}")
            CRASH.add(row)
            continue
        Mb.update(res)
    for t, lv in zip(F3.tag, F3.x_level):
        if f"a_x_dh1_{t}" in Mb:
            Mb[f"fig3_A_minus_level_{t}"] = Mb[f"a_x_dh1_{t}"] - lv
            Mb[f"fig3_C_minus_level_{t}"] = Mb["_xsC"][t][0] - lv
            Mb[f"fig3_E_minus_level_{t}"] = Mb[f"rE_x_dh1_{t}"] - lv
    if all(f"a_x_dh1_{t}" in Mb and f"rE_x_dh1_{t}" in Mb for t in F3.tag):
        Mb["fig3_n_nearer_A"], _ = S.f3_nearer(cfg, F3.x_level, [Mb[f"a_x_dh1_{t}"] for t in F3.tag],
                                               [Mb[f"rE_x_dh1_{t}"] for t in F3.tag])
    if all(f"{q}_dh{k}_{t}" in Mb for q in ("a_x", "rE_x") for k in (1, 3) for t in F3.tag):
        Mb["fig3_n_change_nearer_E"], _ = S.f3_change_nearer(
            cfg, F3.x_level, F3.x_level_3p0, [[Mb[f"a_x_dh{k}_{t}"] for t in F3.tag] for k in (1, 3)],
            [[Mb[f"rE_x_dh{k}_{t}"] for t in F3.tag] for k in (1, 3)])
        Mb["fig3_n_change_nearer_E_capped"], _ = S.f3_change_nearer(
            cfg, F3.x_level, F3.x_level_3p0, [[Mb["_xsC"][t][k] for t in F3.tag] for k in (0, -1)],
            [[Mb[f"rE_x_dh{k}_{t}"] for t in F3.tag] for k in (1, 3)])
    for name in claims.metrics:
        if name == "a_n_dh1_count_above_10" and "_n_margins" in Mb:
            x_ = Mb["a_n_dh1_count_above_10"]
        else:
            x_ = Mb.get(name, None)
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<66} {'claims failed':>13}")
for r_, _ in ROWS:
    print(f"{r_[:66]:<66} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; rows with a study that raised: {', '.join(sorted(CRASH)) or 'none'}")
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That Fig. 3's drawn lines or Table 4's calculated diameters are misprints, or
# what Kato and Wen's program did: reading A uses eq 15 to tie $D_0$ to the assumed first height, reading E sets that
# height separately and uses eq 6 above it, and the text leaves the porous-plate offset unspecified (the profiles of Figs 4 and 5 lie
# nearer to reading E, Fig. 5 on an assumed $u_{mf}$; the levels of Fig. 3 at 1.0 cm mostly nearer to reading A, the change it draws over 1 to 3 cm nearer to reading E). That any reading reproduces the flat lines of Fig. 3 and their levels: the page reports sampled spreads
# and compares readings A, C and E with the drawn levels at $\Delta h_1$ = 1.0 cm. That the model is wrong about real beds, or that
# any measured conversion was judged: the measured points of Figs 7 to 9 are not used, and the cited data sets were not consulted. That
# $\Delta h_1$ is the true distributor bubble size of any bed. That the CHOSEN $\varepsilon_{mf}$, $g$, cloud cap or
# $u_e$ closure are Kato and Wen's, or that reading C or E is what they computed. That Cooke et al.'s particles had any
# particular size, or that $n_0$ had any value other than the printed one (the windows above are windows). That
# $u_e$ is small in real beds: only that at the nine conditions the change from $u_e = 0$ at $\pm u_{mf}$ is smaller than reading A's continuum $\Delta h_1$ spread. Anything about Fig. 7
# beyond its caption, the position of its Lewis curve, the three points of its curve for the bed of Fig. 5 and the abscissae of that bed's four measured circles, or about Fig. 8 beyond its table.

# %% [markdown]
# ## What pymrm adds
#
# For the paper's own model ($u_e = 0$), nothing a recursion and a quadrature do not give: the exit concentration
# fraction is a closed product in the cascade and $\exp(-\int r\,dh/u)$ in its continuum limit, computed here with
# numpy and scipy. pymrm solves the
# page's extension with an emulsion gas velocity: two phases on one `(n, 2)` layout with height-dependent exchange
# and reaction, first-order upwind convection from `construct_convflux_upwind` and `construct_div`, and for
# $u_e < 0$ a countercurrent problem in which the emulsion gas leaving at the distributor feeds the bubble inlet,
# closed by two inlet unknowns through `shapes_d`, two mixing rows and outlet values from
# `compute_boundary_values` (E2.1's loop). For a first-order reaction one downward march and a scaling give the
# same answer; for other kinetics that march would need iteration. Here the problem is
# solved in one sparse linear solve, checked by `solve_bvp`, by an exact discrete balance and by the observed
# orders of a nested cell ladder (`checks.observed_orders`). `checks.find_roots` locates the cloud-cap height.

# %% [markdown]
# ## Reuse
#
# - Another bed: change `d_p`, `rho_p`, `u_mf`, `L_mf`, `k` and `u/u_mf`. Three limits: $u_b > u_{mf}/\varepsilon_{mf}$
#   (asserted); $m = 1.4\rho_pd_p\,u/u_{mf}$ below 2, because eq 15 has no positive solution otherwise (`bed_state` and the functions that take its result raise a
#   `ValueError` naming $m$ before any march); and
#   the bubble at the top must stay below the column diameter and the maximum stable size (assumption 7; eq 5, p. 1355: $D_T = (u_T/0.71)^2/g$ with the terminal velocity $u_T$ of the particles).
#   Neither reading bounds it: pass the smaller of the two as `cap` to `bed_state`. The paper assumes $\Delta h_1$ for small
#   beds on porous plates. There, run both readings over a range of $\Delta h_1$ and report the range of the conversion:
#   `cascade(bed_state(c, r, dh1, cap=cap))` is reading A, the default, and
#   `cascade(bed_state(c, r, dh1, cap=cap, first_only=True), reading="E")` is reading E. `x_continuum`, `ContinuumBed` and
#   `x_ue_bvp` solve reading A only. For a perforated plate use reading A: take $D_0$ from eq 7 (`eq7_D0`) and pass
#   `dh1` = $D_0/(1 - m/2)$.
# - Another reaction order: the cascade becomes a nonlinear recursion per compartment; the continuum model becomes
#   a nonlinear two-phase problem for `pymrm.newton` with the same operators.
# - A different interchange law: if $F_0$ does not scale as $1/D_B$, the per-compartment identity of R2 no longer
#   holds; recompute $K_n$.
# - Related pages: E1.1 (the two-phase postulate behind eq 9), E1.2 (Davidson's bubble and cloud, eq 3),
#   E1.4 (interchange of single and of interacting bubbles), E2.1 (Kunii and Levenspiel's bubbling-bed model and the recirculation
#   loop), E2.3 (regime boundaries).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

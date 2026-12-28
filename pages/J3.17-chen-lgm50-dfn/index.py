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
# title: "DFN with a measured parameter set, LG M50 (Chen et al.): what the tuned parameters do"
# description: "Solves the Doyle-Fuller-Newman model of Chen et al. (2020) for the LG M50 cell from its printed numbers: with the measured Bruggeman exponents put back the electrolyte is nearly depleted within five minutes at 1C, but only after more than twenty minutes with the diffusivity and transport number that its source (Nyman et al.) gives for a concentration gradient, and with the tuned values the discharged capacity depends more on the negative-electrode diffusivity than on the positive one at C/2, 1C and 1.5C, while the voltage during most of the discharge depends more on the positive one."
# categories: [sec:J, struct:S8, struct:S10, struct:S3, tier:T1, data:tier2]
# date: 2026-12-16
# ---
#
# # DFN with a measured parameter set, LG M50 (Chen et al., 2020)
#
# **Catalog ID:** `J3.17` · **Structures:** `S8`, `S10`, `S3` · **Tier:** T1
#
# Chen et al. (2020) measured most of the parameters of a commercial lithium-ion cell (LG M50, 5 Ah) and then changed
# eight of them, so that their battery model would follow measured discharges better; this page solves that model
# (Doyle-Fuller-Newman, DFN: lithium moves through the electrolyte between the two electrodes and by diffusion inside
# the electrode particles) from the printed numbers, to see what the changes do. **With the measured exponents for
# transport through the pores put back and the other changes kept, the smallest salt concentration in the electrolyte
# of the model as printed falls to 1 % of its initial value after 267 s of a discharge at 1C (5 A, about one hour),
# which supports one of the paper's reasons for replacing them, that the electrolyte "depletes after a few minutes".
# With the diffusion coefficient and the transport number that the paper's source for the electrolyte, Nyman et al.
# (2008), gives for a concentration gradient it takes more than 20 minutes, still less than half of the 59 minutes
# that the discharge with the paper's tuned values lasts.** The paper assumes an ideal electrolyte and uses the
# coefficient that Nyman et al. define for the thermodynamic driving force; the one for a concentration gradient is
# 2.1 times as large at 1 mol/dm³. The paper calls lithium diffusion in the negative electrode the more sensitive one
# where it matches the final voltage; in the model the discharged capacity, and so the voltage after a complete rest,
# responds 15.6, 4.5 and 1.4 times more strongly to it than to diffusion in the positive electrode at C/2, 1C and 1.5C
# (each with the negative diffusivity that the paper gives for that rate), but the voltage during most of the
# discharge responds more to the positive one.
#
# <!-- Page for the refreshed layout (docs/page-infrastructure.md): index.py is the source, index.ipynb its pair. -->

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.28.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.17-chen-lgm50-dfn"  # equals the page directory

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
# Imports. pymrm contributes construct_grad and construct_div (x and particle radius), NumJac (the
# block-tridiagonal Jacobian), newton (every implicit step), find_roots (event steps, the sphere's
# first mode) and observed_orders (the ladders). closed_form.py holds the printed arithmetic,
# studies.py the marches that the claims and the break table share.
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import load_data, load_meta, cite_data, Claims, assert_check_values
import closed_form as cf
import model as M
import studies as S

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
TIMES, _t0 = {}, [time.perf_counter()]


def lap(name):
    """Wall time since the last lap, kept for the runtime line of the last cell."""
    now = time.perf_counter()
    TIMES[name], _t0[0] = now - _t0[0], now


def md(text):
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# A DFN model "requires over 30 parameters" (Chen et al., p. 1), and Chen et al. determine many of the LG M50 inputs from experiments on the
# disassembled cell (NMC 811 positive, graphite-SiOx negative); they collect 37 parameters in their Table VII
# (the model needs 35 of them: p. 1 and p. 17). Chen et al. credit the model to Newman and his collaborators
# (p. 1), citing Newman and Tiedemann (1975), Doyle, Fuller and Newman (1993), Fuller, Doyle and Newman (1994) and Doyle et al. (1996)
# (their refs. 16, 8, 9 and 10). "In order to improve the fit between simulations and experiments" (p. 17) they tuned
# eight (Table IX): both solid diffusivities, both maximum concentrations, the positive stoichiometry at 100 % SOC and
# the three Bruggeman exponents (all set to 1.5; on p. 19 the paper says that these three "were set to their theoretical value
# rather than tuned"). The paper (p. 17) gives the reasons in words: 1.5 is the theoretical value for packed spheres,
# the geometry that the model assumes, and the Table VII exponents give "unphysical simulation results in which the electrolyte depletes after a few minutes of a 1C discharge"; the
# maximum concentrations were adjusted "to match the discharge time"; and the negative diffusivity "(which is more
# sensitive)" was adjusted "for each C-rate to match the final voltage". Doyle et al. (1996) is the classic comparison
# of such a model with measured discharges; per its abstract they also fitted the carbon diffusivity to rate data and
# found solution-phase diffusion limitation at high rates.
#
# The questions here: in the model built from print, do the paper's statements on depletion and on the negative diffusivity
# hold (and does the depletion depend on how the printed electrolyte diffusivity is read), and what do the tuned maximum concentrations,
# stoichiometry and diffusivities change?

# %% [markdown]
# ## The published model
#
# Table I (p. 5) in the readings A1 to A3 below; x runs from the negative collector (x = 0) through the separator to
# the positive collector (x = L = 172.8 µm), and every electrode point carries a sphere of radius $R_k$.
#
# | balance | equation | boundary conditions |
# |---|---|---|
# | particles | $\partial_t c_{s} = r^{-2}\partial_r(r^2 D_{s,k}\partial_r c_s)$ | $\partial_r c_s = 0$ at $r=0$; $-D_{s,k}\partial_r c_s = J_k/(a_k F)$ at $r=R_k$ |
# | solid charge | $\partial_x(\sigma_{s,k}\partial_x\phi_s) = J_k$ | $-\sigma_s\partial_x\phi_s = i_{app}$ at $x=0, L$; $0$ at both separator faces |
# | salt | $\varepsilon_k\partial_t c_e = \partial_x(\varepsilon_k^{b}D_e\partial_x c_e) + (1-t^+)J_k/F$ | zero flux at $x=0, L$ |
# | electrolyte charge | $\partial_x\big(\varepsilon_k^{b}\sigma_e(\partial_x\phi_e - 2(1-t^+)\tfrac{RT}{F}\partial_x\ln c_e)\big) = -J_k$ | $\partial_x\phi_e = 0$ at $x=0, L$ |
# | kinetics | $J_k = 2a_kj_0\sinh\big(\tfrac{F\eta_k}{2RT}\big)$, $j_0 = m_k\sqrt{c_ec_s(c^{max}_s-c_s)}\vert_{R_k}$, $\eta_k=\phi_s-\phi_e-U_k$ | $J = 0$ in the separator |
# | voltage | $V = \phi_s(L) - \phi_s(0)$, gauge $\phi_{s}(0)=0$ (p. 5) | |
#
# with $a_k = 3\varepsilon_{act,k}/R_k$ (eq. 26), the OCPs $U_\pm(x)$ of eqs. 8-9 (p. 12, $x = c_s/c^{max}_s$), $D_e(c_e)$ and
# $\sigma_e(c_e)$ of eqs. 23-24 (p. 17, $c_e$ in mol dm⁻³) and a constant $t^+$ (eq. 25 at 1 mol dm⁻³). Eqs. 23 and 25 are the
# polynomials of Table 3 of Nyman, Behm and Lindbergh (2008, Electrochim. Acta 53, 6356, doi 10.1016/j.electacta.2008.04.023; ref. 48 of
# Chen et al.), with the same coefficients, for $\tilde D$ and for $t^+_{\rm EC-EMC}$ (eq. 24, the conductivity, was not compared). In that
# paper $\tilde D$ is the salt diffusion coefficient "with respect to the thermodynamic driving force" (Table 1, flux in eq. 6) and
# $t^+_{\rm EC-EMC}$ the transport number with respect to the solvent mixture; the polynomials are given for 0.2 to 2.0 mol dm⁻³ (Table 3).
# Nyman et al. also give the apparent salt diffusion coefficient $D$ (Table 1: $\tilde D$ times the thermodynamic factor, $c_{tot}/c_{solvent}$
# and the solvent flux factor $1-c V_m$), the coefficient of $\partial c/\partial x$ in their salt balance (eq. 12), and the transport number
# with respect to the room, as points in their Figs. 12 and 11. This page reads only these definitions and those points of Nyman et al.
#
# **Readings of Table I** (the table prints otherwise):
# - **A1** the sinh argument is printed $\tfrac12\tfrac{RT}{F}\eta$; dimensionally it is $\tfrac12\tfrac{F}{RT}\eta$ (eq. 15 has $F\eta/RT$).
# - **A2** Table I prints $a_kj_0\sinh(\dots)$ without the factor 2 that eq. 15 at α = 0.5 gives; the $j_0$ of Table VI rest on eq. 16,
#   the linearisation of eq. 15. **CHOSEN: the factor 2.** The page also runs the Table I prefactor (`bv_factor=1`) with the corrected argument and reports the
#   difference. The paper names its code, PyBaMM v0.2.0 (p. 5), and that release has the factor 2
#   (`pybamm/models/submodels/interface/kinetics/butler_volmer.py`, with the $j_0$ of eq. 19).
# - **A3** the terminal voltage is printed with the electrolyte potentials $\phi_{e,p}(L)-\phi_{e,n}(0)$; read $\phi_s$ (the terminals
#   are the solid phases; the paper's own gauge is $\phi_{s,n}(0) = 0$).
#
# | symbol | code | | symbol | code |
# |---|---|---|---|---|
# | $c_e/c_{e0}$, $\phi_e$, $\phi_s$ | fields 0, 1, 2 | | $c_s/c^{max}_s$ at the surface, in the shells | fields 3, 4 to 3 + n_r |
# | $\varepsilon^b$ | `DFN.epsb` | | $m_k$ | `m_n`, `m_p` |

# %% [markdown]
# ## Parameters and assumptions
#
# The **measured set** uses the Table VII values (p. 18) as printed. The **tuned set** replaces the eight values of
# Table IX (p. 19): $D_{s,p} = 4\cdot10^{-15}$, $D_{s,n} = 3.3\cdot10^{-14}$ m² s⁻¹ (1C; the caption gives
# $1.3\cdot10^{-14}$ at C/2 and $6.3\cdot10^{-14}$ at 1.5C; the paper says that this effective coefficient "needs to be adjusted for a given
# current profile", p. 17), $c^{max}_{s,p} = 63104$, $c^{max}_{s,n} = 33133$ mol m⁻³,
# $x_{p}$ at 100 % SOC 0.27 and $b = 1.5$ in all three regions. Other numbers: $A$ = 0.1027 m² and 1C = 5 A (p. 17);
# $T$ = 298.15 K (p. 5); the validation discharges run to 2.5 V with two-hour rests (p. 4).
#
# **CHOSEN by the page:** $F$ and $R$ (CODATA 2018); the factor 2 in Butler-Volmer (A2); $V$ on $\phi_s$ (A3); the tuned set as the
# test condition. At 1C the page uses the current density from 5 A divided by the plate area $A$ (48.69 A m⁻² as printed) and adopts the
# experimental 2.5 V cut-off and 2 h rest. It reads **depleted** as the smallest cell value of $c_e$ reaching 10 mol m⁻³ (1 % of
# $c_{e0}$), **"a few minutes"** as at most 10 min and **"noticeable"** as 3.6 mV (10 % of the smallest RMSE of Table VIII). It chooses
# the sensitivity step ±0.1 in ln p, the grids, the time steps and the ramp, and the 120 s rest step. The model is isothermal and takes
# the electrolyte as ideal, which gives a thermodynamic factor of 1, with constant $t^+$ = 0.2594, as the paper does (text after eq. 25). The
# page puts eq. 23 into Fick's law, as the paper's Table I does; where Nyman et al. read that polynomial differently the page says so (R3).

# %% [markdown]
# ## The data
#
# Four printed tables and the printed coefficients and numbers of the text, as strings (read with `dtype=str`, so every
# half unit follows from the digits): Table VII (the measured set), Table IX with its caption (the tuned values), Table VI
# (charge-transfer resistance and exchange current density, 25 to 60 °C), Table VIII (the paper's RMSE and peak errors,
# reported only), and `chen-2020-text-numbers.csv` (eqs. 8, 9, 23-25 coefficients, eqs. 5-7 inputs, Table II tortuosities,
# protocol numbers). Nothing of Chen et al. is digitised: no result needs Fig. 17. `check_values.csv` holds independent values from a
# second route (numpy and scipy, not the page's code), asserted before the first result. No dataset is borrowed from
# another page. Two datasets are digitised from Nyman et al. (2008), each with its reading error in the sidecar: the filled circles of their
# Fig. 12 (apparent salt diffusion coefficient, seven concentrations from 0.2 to 2.0 mol dm⁻³) and the triangles of their Fig. 11 (transport
# number with respect to the room). The page uses them for one comparison (R3).

# %%
rd = lambda name: load_data(name, page=PAGE, dtype=str)
t6, t7, t8, t9, tx = (rd(f"chen-2020-{n}.csv") for n in ("table6", "table7", "table8", "table9", "text-numbers"))
for n in ("table7", "table9", "table6", "table8", "text-numbers"):
    print(cite_data(load_meta(f"chen-2020-{n}.csv", page=PAGE)))
s = cf.printed(t7, t9, tx, t6)
PT = cf.parameters(s, "tuned")              # the test condition: Table VII with Table IX
PM = cf.parameters(s, "measured")           # Table VII as printed
DSN = {"C2": float(s["Dsn_C2"]), "1C": PT["Dsn"], "1p5C": float(s["Dsn_1p5C"])}
CRATE = {"C2": 0.5, "1C": 1.0, "1p5C": 1.5}
RMSE = {r.crate: float(r.rmse_mV) for r in t8.itertuples()}
display(t7)
ny12, ny11 = (load_data(n, page=PAGE) for n in ("nyman-2008-fig12-apparent.csv", "nyman-2008-fig11-troom.csv"))
for n in ("nyman-2008-fig12-apparent.csv", "nyman-2008-fig11-troom.csv"):
    print(cite_data(load_meta(n, page=PAGE)))
C_NY, D_APP = ny12["c_mol_dm3"].to_numpy(), ny12["D_apparent_m2_s"].to_numpy()
TP_ROOM = float(ny11.loc[ny11["c_mol_dm3"] == 1.0, "t_plus_room"].iloc[0])      # Fig. 11, with respect to the room, at 1 mol/dm3

# %% [markdown]
# ## PyMRM implementation
#
# **Grid.** 10f cells in each region (negative, separator, positive) and 5f shells per particle on the normalised radius
# ρ = r/R; f = 2 is the paper's grid (20/20/20 and 10, p. 5). Each x-cell holds 4 + n_r unknowns: $c_e/c_{e0}$, $\phi_e$ and $\phi_s$ in
# volts, the surface stoichiometry and the shell stoichiometries, so `NumJac`'s fixed 1e-6 perturbation is a small change of every
# unknown (pitfall P7). Separator cells carry the solid unknowns as identity rows.
#
# **Operators.** `construct_grad` and `construct_div` in x (`nu=0`, Cartesian) with zero-gradient data on both collector faces
# (outward normal; the solid current $i_{app}$ on the collector faces is set on the face array, $-\sigma\partial_x\phi_s = i_{app}$
# at both ends), and in ρ (`nu=2`, sphere) along the last axis of shape `(n_x, n_r)`: zero flux at the centre, the flux
# $j_s/(c^{max}R)$ at the surface. Face coefficients $\varepsilon^bD_e(c_e)$ and $\varepsilon^b\sigma_e(c_e)$ are dx-weighted harmonic means
# of the cell values (pitfall P2: the porosity and $\varepsilon^b$ jump on the two interface faces). The surface stoichiometry is an
# unknown with the row $x_{surf} = x_N + (1-\rho_N)\,\partial_\rho x$, $\partial_\rho x = -R j_s/(D_s c^{max})$, the last shell plus half a shell of the
# exact gradient (pitfall P8); the collector potentials use the same two-term form. The electrolyte current uses
# $\psi = \phi_e - 2(1-t^+)\tfrac{RT}{F}\ln c_e$. The gauge row $\phi_s(0) = 0$ replaces the solid-charge row of the first cell (the charge
# rows sum to an identity).
#
# **Time.** Variable-step BDF2 with a backward-Euler first step and the ramp dt·2⁻⁸, dt·2⁻⁸, dt·2⁻⁷, …, dt/2 (it sums to dt), so every
# multiple of dt is a step end; the rest restarts with the same ramp. Each step uses `pymrm.newton` with `solver='splu'`; if the first solve fails, a retry
# refactorises at every iteration. The factorised `NumJac((n_x, 4 + n_r), axes_diagonals=[0])` Jacobian is reused across iterations and
# steps and refreshed when the step form (h, ω, I) changes or an iterate difference exceeds 0.3 times the preceding difference;
# `success` is checked. A stale LU of
# another step form makes the iteration crawl with small steps that can pass a step test, which is why the key and the
# contraction rule exist; the Validation compares the cached route with a fresh factorisation at every iteration.
# **Event times** (2.5 V, depletion) are found by redoing the last step with the size h* that puts the quantity exactly on the
# level (`find_roots` on h*, each evaluation one implicit step), never by interpolating between steps.

# %%
# every row of check_values.csv from the page's own functions before any claim
t_run = time.perf_counter()
L1 = S.ladder_1c(PT, fs=(1, 2, 4), dt=2.5, rest_f=2)                        # the 1C grid ladder
lap("1C ladder f = 1, 2, 4 at dt 2.5 s")
EV = {k: S.event_ladder(dict(PT, Dsn=DSN[k]), CRATE[k], keep_f=2) for k in ("C2", "1p5C")}
lap("C/2 and 1.5C ladders")
DEP = {"VIIb": S.event_ladder(cf.parameters(s, "tuned", b_n=PM["b_n"], b_s=PM["b_s"], b_p=PM["b_p"]), 1.0, dt=2.5, ce_floor=10.0, keep_f=2),
       "meas": S.event_ladder(PM, 1.0, dt=2.5, ce_floor=10.0, keep_f=2),
       "bn": S.event_ladder(cf.parameters(s, "tuned", b_n=PM["b_n"]), 1.0, dt=2.5, ce_floor=10.0, keep_f=2)}
VIIb_set = cf.parameters(s, "tuned", b_n=PM["b_n"], b_s=PM["b_s"], b_p=PM["b_p"])
LEVEL = {fl: S.event_ladder(VIIb_set, 1.0, fs=(2, 4), dt=2.5, ce_floor=fl) for fl in (100.0, 1.0)}      # the depletion level moved from 10 mol/m3
ALONE = {k: S.event_ladder(cf.parameters(s, "tuned", **{f"b_{k}": PM[f"b_{k}"]}), 1.0, ce_floor=10.0, keep_f=2) for k in ("p", "s")}
lap("depletion and single-exponent ladders")
NY = {"app": S.apparent_depletion(VIIb_set, C_NY, D_APP, keep_f=2),                          # apparent diffusivity, t+ of Chen et al.
      "app_t": S.apparent_depletion(VIIb_set, C_NY, D_APP, tplus=TP_ROOM, keep_f=2),       # and t+ with respect to the room (the pair)
      "app_lin": S.apparent_depletion(VIIb_set, C_NY, D_APP, tail="linear"),                # the same two, the diffusivity continued linearly
      "app_t_lin": S.apparent_depletion(VIIb_set, C_NY, D_APP, tplus=TP_ROOM, tail="linear", keep_f=2)}      # outside 0.2 to 2.0 mol/dm3
NY_LEVEL = {fl: S.apparent_depletion(VIIb_set, C_NY, D_APP, tplus=TP_ROOM, ce_floor=fl)["rich"] for fl in (100.0, 1.0)}     # the pair at the levels of LEVEL
ce_hi = {k: float(NY[k]["run"]["model"].fields(NY[k]["run"]["y"])[0].max()) for k in ("app_t", "app_t_lin")}      # largest c_e (mol/m3) at depletion
NY_RATIO = S.apparent_ratio(PT, C_NY, D_APP)                                                # apparent over eq. 23 at 1 mol/dm3
NY_RANK = S.ranking_1c(PT, C_NY, D_APP, DSN["1C"])                                          # S_Dsn / S_Dsp at 1C with the apparent diffusivity
lap("apparent electrolyte diffusivity")
PAIR = {(k, p): S.step_pair(dict(PT, Dsn=DSN[k]), CRATE[k], p) for k in ("C2", "1C", "1p5C") for p in ("Dsn", "Dsp", "b")}
SENS = {kp: S.capacity_response(runs) for kp, runs in PAIR.items()}
VRMS = {(k, p): S.voltage_response(PAIR[(k, p)], CRATE[k]) for k in CRATE for p in ("Dsn", "Dsp")}      # V per unit ln D
lap("sensitivities (18 discharges)")
LOW = S.lowrate(PT)
lap("low-rate discharges")

rows = cf.check_rows_closed(s)
Rv = dict(zip(L1["names"], L1["rich"]))
I_A = PT["I1C"] * PT["area"]                         # A at 1C
for t, n in zip(S.NODES, ("600", "1800", "3000")):
    rows[f"B_1C_V_{n}s_V"] = Rv[f"V{n}"]
rows["B_1C_tcut_s"] = Rv["t_cut"]
Qcut = {"1C": Rv["t_cut"] * I_A / 3600.0}
rows["B_1C_Qcut_Ah"] = Qcut["1C"]
rows["B_1C_ocv_at_Qcut_V"] = cf.ocv_path(PT, Qcut["1C"])
rows["B_1C_dOCV_dQ_at_Qcut_V_per_Ah"] = cf.ocv_slope(PT, Qcut["1C"])
rows["B_1C_cemin_1800s_mol_m3"], rows["B_1C_cemin_cut_mol_m3"] = Rv["ce1800"], Rv["ce_cut"]
f2 = L1["by_f"][2]
rows["B_1C_paper_grid_max_dV_nodes_V"] = float(np.max(np.abs(f2["V"] - L1["rich"][:3])))
rows["B_1C_paper_grid_dtcut_rel"] = abs(f2["t_cut"] / Rv["t_cut"] - 1)
for k in ("C2", "1p5C"):
    rows[f"B_{k}_tcut_s"] = EV[k]["rich"]
    Qcut[k] = EV[k]["rich"] * CRATE[k] * I_A / 3600.0
    rows[f"B_{k}_Qcut_Ah"] = Qcut[k]
for k, n in (("VIIb", "tunedTableVIIb"), ("meas", "measured"), ("bn", "bn_only")):
    rows[f"B_dep_{n}_tdep10_s"] = DEP[k]["rich"]
for k in ("p", "s"):
    rows[f"B_b{k}_only_cemin_cut_mol_m3"] = ALONE[k]["rich_ce"]
for (k, p), v in SENS.items():
    rows[f"B_S_{p}_{k}"] = v
for c, n in ((0.05, 20), (0.025, 40), (0.0125, 80)):
    rows[f"B_lowrate_meangap_C{n}_V"] = LOW["gaps"][c]
dev_rows = assert_check_values(rows, page=PAGE)
lap("check rows")
print(f"1C: t_cut = {Rv['t_cut']:.4f} s (Richardson f = 2, 4), Q_cut = {Qcut['1C']:.5f} Ah")

# %% [markdown]
# ## Results
#
# ### R1. The printed set and its arithmetic

# %%
QM, QT = cf.capacities(PM), cf.capacities(PT)
corner = {(w, side, e): cf.capacity_corner(s, w, side, e) for w in ("measured", "tuned") for side in (-1, 1) for e in ("n", "p")}
meas_hi = min(corner[("measured", 1, "n")], corner[("measured", 1, "p")])
tun_lo, tun_hi = corner[("tuned", -1, "n")], corner[("tuned", 1, "n")]
ocv0 = M.ocp_p(PM["xp0"], PM["Up_coef"]) - M.ocp_n(PM["xn0"], PM["Un_coef"])
ocv100 = M.ocp_p(PM["xp100"], PM["Up_coef"]) - M.ocp_n(PM["xn100"], PM["Un_coef"])
dOCV_xp = 1e3 * (cf.ocv_path(PM, 0.0) - cf.ocv_path(dict(PM, xp100=PT["xp100"]), 0.0))      # mV, the tuned stoichiometry alone
band0, band100 = rows["A_ocv0_band_V"], rows["A_ocv100_band_V"]
T6 = cf.table6(s)
md(f"""**Capacity and balance (C1).** Between its printed stoichiometry limits the measured set holds {QM['Qn']:.4f} Ah in the negative and
{QM['Qp']:.4f} Ah in the positive window (N/P {QM['NP']:.4f}); the cell window is {QM['cell']:.3f} Ah, {100 * (1 - QM['cell'] / 5):.1f} % short of the rated
5 Ah (at the upper half-unit corner of every printed input {meas_hi:.4f} Ah). The tuned set holds {QT['Qn']:.4f} Ah (negative, the limiting
electrode; positive {QT['Qp']:.4f} Ah), {100 * (QT['cell'] / 5 - 1):.2f} % above 5 Ah; its half-unit corners span {tun_lo:.4f} to {tun_hi:.4f} Ah. With the tuned set the
positive reaches only $x_p$ = {QT['xp_at_xn0']:.4f} when the negative reaches its 0 % limit 0.0279, below its printed 0 % limit 0.9084.

**OCV ends (C2).** At the printed limits eqs. 8-9 give {ocv100:.4f} V at 100 % SOC and {ocv0:.4f} V at 0 % SOC. The rounding band of the
printed coefficients is ±{1e3 * band100:.2f} mV at 100 % ({1e3 * rows['A_ocv100_centre_only_band_V']:.2f} mV from the two printed centres 0.3117 and 0.3120
alone: the two 17.7 V tanh terms of eq. 8 nearly cancel) and ±{1e3 * band0:.2f} mV at 0 %. The paper tuned $x_p$ at 100 % SOC to match the initial voltage (p. 17);
in the model its step from {PM['xp100']:.4f} to {PT['xp100']:.2f} lowers that voltage by {dOCV_xp:.1f} mV.

**Printed arithmetic (C5, C6).** Eq. 18 reproduces the Table VI $j_0$ from $R_{{ct}}$ within the rounding of the printed entries at every one of the ten
entries (largest deviation {100 * T6['worst']:.2f} %, smallest slack {T6['slack']:.1e}). Eq. 20 on the printed 25 °C $j_0$ gives
$m_p$ = {rows['A_k_p_eq20']:.4e} (printed 3.42e-6, ratio {rows['A_k_p_printed_over_eq20']:.4f}) and $m_n$ = {rows['A_k_n_eq20']:.4e}: the printed 6.48e-7 is
{rows['A_k_n_printed_over_eq20']:.4f} times that, outside rounding (the page runs the printed value). Because $m$ is not tuned while $c^{{max}}$ is, the tuned
model's $j_0$ at x = 0.5 and 1 M is {rows['A_j0_p_model_over_TableVI']:.3f} (positive) and {rows['A_j0_n_model_over_TableVI']:.3f} (negative) times Table VI.""")

xg = np.linspace(0.005, 0.995, 600)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, (lab, fn, co, lims) in zip(ax, (("$U_+$ (eq. 8)", M.ocp_p, PM["Up_coef"], (PM["xp100"], PM["xp0"])),
                                       ("$U_-$ (eq. 9)", M.ocp_n, PM["Un_coef"], (PM["xn0"], PM["xn100"])))):
    u = fn(xg, co)
    a.plot(xg, u, color="C0", label=lab)
    for xl in lims:
        a.axvline(xl, color="0.5", ls="--", lw=0.8)
    a.set_xlabel("stoichiometry x"); a.set_ylabel("V"); a.legend()
bp = np.array([cf.ocp_band(s, "p", x, 0.0) for x in xg])
ax[0].fill_between(xg, M.ocp_p(xg, PM["Up_coef"]) - bp, M.ocp_p(xg, PM["Up_coef"]) + bp, color="C0", alpha=0.25, label="rounding band")
ax[0].legend(); ax[0].set_title("printed limits dashed; band: half units of the coefficients", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### R2. Discharge at the printed rates, and the rest
#
# The figure's curves use the printed OCP fits (eqs. 8-9). The paper's simulations interpolated the measured OCV data (p. 12), which the
# article does not print but says are available in the PyBaMM package (data availability, p. 21); this page does not use them. The paper
# compares its curves with measurements in Fig. 17; this page does not.

# %%
RUN = {"1C": L1["by_f"][2]["run"], "C2": EV["C2"]["run"], "1p5C": EV["1p5C"]["run"]}
VREST = {k: S.rest(RUN[k]) for k in RUN}
GAP = {k: VREST[k] - cf.ocv_path(PT if k == "1C" else dict(PT, Dsn=DSN[k]), RUN[k]["Q"]) for k in RUN}
gap1h = S.rest(RUN["1C"], duration=3600.0) - cf.ocv_path(PT, RUN["1C"]["Q"])
tau_gap = 3600.0 / np.log(abs(gap1h / GAP["1C"]))      # decay time of the gap to the OCV path between the 1 h and 2 h rests
lap("2 h rests")
slope = rows["B_1C_dOCV_dQ_at_Qcut_V_per_Ah"]
mv_per_pct = -slope * Qcut["1C"] * 0.01 * 1e3
fig, ax = plt.subplots(figsize=(7, 4))
qq = np.linspace(0, 5.09, 300)
ax.plot(qq, cf.ocv_path(PT, qq), "k:", label="OCV path (eqs. 8-9, tuned set)")
for k, lab in (("C2", "C/2"), ("1C", "1C"), ("1p5C", "1.5C")):
    r = RUN[k]
    ax.plot(r["I"] * PT["area"] * r["t"] / 3600, r["V"], label=f"{lab}, D_s,n = {DSN[k]:.2g}")
    ax.plot(r["Q"], VREST[k], "o", color=ax.lines[-1].get_color())
ax.set_xlabel("charge passed Q (Ah)"); ax.set_ylabel("V (V)"); ax.set_ylim(2.4, 4.25); ax.legend(fontsize=8)
ax.set_title("f = 2; dots: voltage after the 2 h rest", fontsize=9)
plt.show()
md(f"""Discharged to 2.5 V the tuned model passes {Qcut['C2']:.4f} Ah at C/2, {Qcut['1C']:.4f} Ah at 1C and {Qcut['1p5C']:.4f} Ah at 1.5C (Richardson values, f = 2 and 4).
A complete rest gives the OCV at the discharged charge by construction; after the two-hour rest the largest gap of the three rates is
{max(abs(v) for v in GAP.values()):.1e} V. At the 1C cut-off charge the OCV slope corresponds to a drop of {mv_per_pct:.1f} mV per 1 % of that charge.""")

# %% [markdown]
# **Why the rest voltage is the OCV at the discharged charge (C3).** With zero current the lithium in each electrode is fixed at its
# value after the discharge (each electrode's charge balance), and a complete rest leaves every particle uniform and all particles of an
# electrode at the same content. This is an identity of the model; the gap after a finite rest measures the rest. At 1C, the voltage gaps
# after 1 h and 2 h imply an effective decay time longer than the slowest zero-flux time constant of an isolated particle,
# $R^2/(\mu_1^2D_s)$ with $\tan\mu_1 = \mu_1$: the cell below estimates that decay time from the two gaps. In the model $D_{s,n}$
# therefore moves the voltage after relaxation only through the discharged charge. Reading the paper's "final voltage" as that voltage is
# the page's reading; the paper notes that the diffusion coefficients "affect both the discharge period and the final concentration"
# (p. 17).

# %%
md(f"""$\\mu_1$ = {rows['A_mu1_sphere']:.5f}. The slowest zero-flux particle mode has a time constant of {rows['A_tau_relax_p_s']:.1f} s in the positive electrode ($D_{{s,p}}$ = 4e-15) and {rows['A_tau_relax_n_1C_s']:.1f} s in the negative electrode at 1C, against a {S.T_REST:.0f} s rest.
The gaps to the OCV path after the 1 h and 2 h rests imply an effective decay time of {tau_gap:.0f} s, {tau_gap / rows['A_tau_relax_p_s']:.1f} times the time constant of the slowest positive-particle zero-flux mode.""")
DR = {}
for k in ("C2", "1p5C"):
    r = S.discharge(dict(PT, Dsn=DSN[k]), 2, 1.0, 10.0)
    DR[k] = {"Q": r["Q"], "Vocv": cf.ocv_path(PT, r["Q"]), "t": r["t"], "V": r["V"]}
def rms_dV(a, b, t_lo=60.0, t_hi=3300.0):
    """Rms voltage difference (mV) of two discharges at the common step ends 60, 70, ..., 3300 s."""
    at = lambda r, t: r["V"][int(np.argmin(np.abs(r["t"] - t)))]
    return 1e3 * float(np.sqrt(np.mean([(at(a, t) - at(b, t)) ** 2 for t in np.arange(t_lo, t_hi + 1.0, 10.0)])))
RMS = {k: rms_dV(DR[k], RUN["1C"]) for k in DR}
lap("1C with the C/2 and 1.5C diffusivities")
D1C = {k: S.event_ladder(PT, CRATE[k], fs=(2, 4), keep_f=2) for k in ("C2", "1p5C")}      # the 1C diffusivity at the other two rates
def relaxed_shift(P):
    """Fully relaxed voltage (V) with the paper's D_s,n of the rate minus that with the 1C value, OCV path of ``P``."""
    return {k: cf.ocv_path(P, Qcut[k]) - cf.ocv_path(P, D1C[k]["rich"] * CRATE[k] * I_A / 3600.0) for k in D1C}
DREL = relaxed_shift(PT)
lap("the 1C diffusivity at C/2 and 1.5C")
md(f"""At 1C with the C/2 diffusivity ({DSN['C2']:.2g}) the cell passes {DR['C2']['Q']:.3f} Ah and would rest at {DR['C2']['Vocv']:.3f} V; with the 1C value
{RUN['1C']['Q']:.3f} Ah and {cf.ocv_path(PT, RUN['1C']['Q']):.3f} V; with the 1.5C value ({DSN['1p5C']:.2g}) {DR['1p5C']['Q']:.3f} Ah and {DR['1p5C']['Vocv']:.3f} V (f = 2).
Against the 1C value the C/2 value changes the discharge voltage by {RMS['C2']:.1f} mV rms (60 to 3300 s) and the 1.5C value by {RMS['1p5C']:.1f} mV, but the fully relaxed voltage
by {1e3 * abs(DR['C2']['Vocv'] - cf.ocv_path(PT, RUN['1C']['Q'])):.0f} and {1e3 * abs(DR['1p5C']['Vocv'] - cf.ocv_path(PT, RUN['1C']['Q'])):.0f} mV. This is the direction of the paper's observation that "varying the diffusion coefficients leads to minor variations in
the error during discharge, but to a significant increase of the error during relaxation" (p. 19).

The other way round, the 1C value of $D_{{s,n}}$ used at C/2 makes the fully relaxed voltage {DREL['C2']:.3f} V lower than the paper's C/2 value does, and at 1.5C {-DREL['1p5C']:.3f} V higher
than the paper's 1.5C value does (Richardson, f = 2 and 4).""")

# %% [markdown]
# ### R3. The depletion statement
#
# The smallest cell value of $c_e$ during a 1C discharge, for the Table VII exponents with the rest of the set tuned, for the measured
# set, and for one Table VII exponent at a time with the others at 1.5.

# %%
cases = [("Table VII b, rest tuned", DEP["VIIb"]["run"]), ("measured set", DEP["meas"]["run"]), (f"b_n = {PM['b_n']:.2f} alone", DEP["bn"]["run"]),
         (f"b_p = {PM['b_p']:.2f} alone", ALONE["p"]["run"]), (f"b_s = {PM['b_s']:.2f} alone", ALONE["s"]["run"]), ("b = 1.5 (tuned)", RUN["1C"])]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for lab, r in cases:
    ax[0].semilogy(r["t"] / 60, r["ce_min"], label=lab)
ax[0].axhline(10, color="k", lw=0.8, ls="--"); ax[0].axvline(10, color="0.5", lw=0.8, ls=":")
ax[0].set_xlabel("t (min)"); ax[0].set_ylabel("min c_e (mol/m3)"); ax[0].legend(fontsize=7); ax[0].set_xlim(0, 62)
rd_ = DEP["VIIb"]["run"]
mdl = rd_["model"]
ax[1].plot(1e6 * mdl.xc, mdl.fields(rd_["y"])[0], label=f"Table VII b, t = {rd_['t_end']:.0f} s")
ax[1].plot(1e6 * RUN["1C"]["model"].xc, RUN["1C"]["model"].fields(RUN["1C"]["y"])[0], label="b = 1.5, at 2.5 V")
ax[1].set_xlabel("x (µm)"); ax[1].set_ylabel("c_e (mol/m3)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
b15_min = L1["by_f"][2]["ce_trace_min"]
eb = {k: rows[f"A_eps_b_{k}_meas"] for k in "nsp"}
md(f"""With the Table VII exponents (rest tuned) the minimum electrolyte concentration reaches 10 mol m⁻³ after {DEP['VIIb']['rich']:.1f} s
({DEP['VIIb']['rich'] / 60:.1f} min); with the whole measured set after {DEP['meas']['rich']:.1f} s. With the Table VII exponents and the rest tuned, depletion levels of 100 and 1 mol m⁻³ instead
of 10 give {LEVEL[100.0]['rich']:.1f} and {LEVEL[1.0]['rich']:.1f} s, respectively (f = 2 and 4 Richardson). With $b_n$ = {PM['b_n']:.2f} alone it depletes after
{DEP['bn']['rich']:.1f} s; with $b_p$ alone or $b_s$ alone it does not deplete before 2.5 V (smallest $c_e$ at the cut-off {ALONE['p']['rich_ce']:.1f} and
{ALONE['s']['rich_ce']:.1f} mol m⁻³). With b = 1.5 the smallest $c_e$ over the 1C discharge (all step ends, f = 2) is {b15_min:.1f} mol m⁻³. The measured
$\\varepsilon^b$ is {eb['n']:.4f} in the negative against {eb['s']:.4f} (separator) and {eb['p']:.4f} (positive), giving the negative electrode the smallest
electrolyte transport multiplier as the concentration near the positive collector falls to the chosen depletion threshold. Nyman et al. print their polynomials as "valid between 0.2 and 2.0 mol/dm³" (Table 3), and the depletion runs leave that range on both sides. These times hold for eq. 23 used as Fick's
diffusivity; the subsection "The electrolyte diffusivity behind the depletion time" gives them with the apparent diffusivity and the transport number that Nyman et al. give for a concentration gradient.""")

# %% [markdown]
# ### R4. What the diffusivities do
#
# Sensitivities $S = \partial\ln Q_{cut}/\partial\ln p$ by central differences of ±0.1 in ln p, with every other parameter fixed and the coupled
# model re-solved (one at a time, on the paper grid; not a global analysis). For the fully relaxed voltage,
# $dV_{ocv}/d\ln p = (dV_{ocv}/dQ)\,Q\,S$, giving the same sensitivity ranking by magnitude at each rate.

# %%
SR = {k: SENS[(k, "Dsn")] / SENS[(k, "Dsp")] for k in CRATE}
VR = {k: VRMS[(k, "Dsp")] / VRMS[(k, "Dsn")] for k in CRATE}
SB = {k: abs(SENS[(k, "b")]) / SENS[(k, "Dsn")] for k in CRATE}
fig, ax = plt.subplots(figsize=(6.5, 3.4))
w = 0.25
for j, p in enumerate(("Dsn", "Dsp", "b")):
    ax.bar(np.arange(3) + (j - 1) * w, [abs(SENS[(k, p)]) for k in CRATE], w, label={"Dsn": "D_s,n", "Dsp": "D_s,p", "b": "|b| (all three)"}[p])
ax.set_xticks(range(3), ["C/2", "1C", "1.5C"]); ax.set_ylabel("|dln Q / dln p|"); ax.legend(); plt.show()
md(f"""$S_{{D_{{s,n}}}}/S_{{D_{{s,p}}}}$ = {SR['C2']:.1f} at C/2, {SR['1C']:.2f} at 1C and {SR['1p5C']:.2f} at 1.5C: for the capacity the negative diffusivity weighs more at all three tested rates.
For the voltage during the discharge it is the other way round. At equal times the voltage responds {VR['C2']:.1f}, {VR['1C']:.1f} and {VR['1p5C']:.1f} times more strongly to the positive diffusivity than to the negative one
at C/2, 1C and 1.5C ({1e3 * VRMS[('1C', 'Dsp')]:.0f} against {1e3 * VRMS[('1C', 'Dsn')]:.0f} mV per unit of ln D at 1C; root mean square from 60 to 3300 s at 1C, and over the same share of the charge at the other rates). Only in the last part of the discharge, which decides the capacity, does the negative one weigh more; that part is longest at C/2.
$|S_b|/S_{{D_{{s,n}}}}$ = {SB['C2']:.2f}, {SB['1C']:.2f}, {SB['1p5C']:.2f} for the common Bruggeman exponent: at 1.5C the magnitude of its capacity sensitivity is {SB['1p5C']:.2f} times that of the negative diffusivity.""")

# %% [markdown]
# ### The electrolyte diffusivity behind the depletion time (R3, R4)
#
# Eq. 23 is the polynomial that Nyman et al. print for $\tilde D$, the salt diffusion coefficient with respect to the thermodynamic driving
# force; their Fig. 12 draws a line fitted to its values (open squares at each concentration) beside the apparent salt diffusion coefficient $D$
# (filled circles), which is the coefficient of the concentration gradient in their salt balance. The paper assumes an ideal electrolyte (p. 17:
# "we do not include the activity coefficient as we assumed an ideal electrolyte") and the model of Chen et al. and this page put eq. 23 into
# Fick's law. The next cell runs the depletion of R3 with the apparent coefficient instead, through the seven circles (monotone cubic between
# them). Outside 0.2 to 2.0 mol dm⁻³, the range of the readings and of the polynomials, it is held at its end values or continued linearly
# from its last two points on each side, bounded below by a tenth of the smallest reading (CHOSEN) so that it never becomes negative; the line
# through the last two readings reaches zero inside the range of concentrations that the runs reach (below). Each treatment is run once with $t^+$ of Chen et al. and once also with the
# transport number with respect to the room that Fig. 11 gives at 1 mol dm⁻³, the one that goes with the apparent coefficient; the pair is the
# main variant. Everything else is unchanged.
# With $D$ and the transport number $t^+$ with respect to the room, the salt balance of Nyman et al. (eq. 12, with Table 1: $(1-cV_m)(1-t^+_{\rm EC-EMC})
# = 1-t^+$) has the form of the DFN salt balance of the table above; with $\tilde D$ and $t^+_{\rm EC-EMC}$ it has that form only when the thermodynamic
# factor, $c_{tot}/c_{solvent}$ and $1-cV_m$ are all taken as 1. The potential equation of the model keeps a thermodynamic factor of 1 and uses the same
# $t^+$; Nyman et al. (eq. 13) have their thermodynamic factor and the transport number with respect to the solvent there, so a voltage computed with
# the apparent coefficient lacks part of the diffusion potential.

# %%
cc = np.linspace(0.2, 2.0, 91)
sl = (D_APP[-1] - D_APP[-2]) / (C_NY[-1] - C_NY[-2])                      # slope of the line through the last two readings
c_zero, c_floor = C_NY[-1] - D_APP[-1] / sl, C_NY[-1] + (0.1 * D_APP.min() - D_APP[-1]) / sl
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(cc, 1e10 * M.d_e(1000 * cc, PT), label="eq. 23 (Nyman et al.: $\\tilde D$, thermodynamic driving force)")
ax[0].plot(cc, 1e10 * cf.tabulated_de(C_NY, D_APP)(1000 * cc, PT), label="apparent, through the readings")
ax[0].axvline(2.0, color="0.5", lw=0.8, ls=":"); ax[0].axvline(0.2, color="0.5", lw=0.8, ls=":")
ax[0].errorbar(C_NY, 1e10 * D_APP, yerr=1e10 * ny12["reading_error_m2_s"].to_numpy(), fmt="o", color="C1", capsize=2, label="Fig. 12, filled circles")
ax[0].set_xlabel("c (mol/dm3)"); ax[0].set_ylabel("D (1e-10 m2/s)"); ax[0].legend(fontsize=7)
for lab, r in (("eq. 23 as printed", DEP["VIIb"]["run"]), ("apparent diffusivity, t+ of Chen et al.", NY["app"]["run"]),
               ("apparent diffusivity, t+ with respect to the room", NY["app_t"]["run"]), ("the pair, continued linearly", NY["app_t_lin"]["run"])):
    ax[1].semilogy(r["t"] / 60, r["ce_min"], label=lab)
ax[1].axhline(10, color="k", lw=0.8, ls="--"); ax[1].set_xlabel("t (min)"); ax[1].set_ylabel("min c_e (mol/m3)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
md(f"""At 1 mol dm⁻³ the apparent coefficient read from Fig. 12 is {1e10 * D_APP[3]:.2f}e-10 m² s⁻¹ (reading error {1e10 * ny12['reading_error_m2_s'].iloc[3]:.2f}e-10) against {1e10 * M.d_e(1000.0, PT):.2f}e-10 for eq. 23,
a ratio of {NY_RATIO:.2f}. With the Table VII exponents and the rest tuned, depletion (10 mol m⁻³) takes {DEP['VIIb']['rich']:.0f} s with eq. 23 as printed and, with the apparent coefficient
and $t^+$ = {TP_ROOM:.3f} (Fig. 11, with respect to the room, at 1 mol dm⁻³; the pair), {NY['app_t']['rich']:.0f} s ({NY['app_t']['rich'] / 60:.1f} min) with the end values beyond 0.2 and 2.0 mol dm⁻³ and
{NY['app_t_lin']['rich']:.0f} s ({NY['app_t_lin']['rich'] / 60:.1f} min) with the coefficient continued linearly there. With the apparent coefficient alone and the $t^+$ = {PT['tplus']:.4f} of Chen et al. the times are
{NY['app']['rich']:.0f} s ({NY['app']['rich'] / 60:.1f} min) and {NY['app_lin']['rich']:.0f} s ({NY['app_lin']['rich'] / 60:.1f} min); the pair is the one whose coefficient and transport number belong together. The pair's depletion levels of 100 and 1 mol m⁻³
instead of 10 give {NY_LEVEL[100.0] / 60:.1f} and {NY_LEVEL[1.0] / 60:.1f} min (end values; eq. 23 gives {LEVEL[100.0]['rich'] / 60:.1f} and {LEVEL[1.0]['rich'] / 60:.1f} min; f = 2 and 4 Richardson, dt 10 s for the variants).
The $t^+$ of Chen et al. is the polynomial of Nyman et al. (their Table 3, the same coefficients as eq. 25) for the transport number with respect to the solvent mixture, at 1 mol dm⁻³. At 1C the ratio
$S_{{D_{{s,n}}}}/S_{{D_{{s,p}}}}$ with the apparent coefficient is {NY_RANK:.2f}, against {SR['1C']:.2f} with eq. 23: the negative diffusivity still weighs more.

The readings cover 0.2 to 2.0 mol dm⁻³ only, and the runs leave that range on both sides: at depletion the concentration is below 0.2 mol dm⁻³ near the positive collector and as high as
{ce_hi['app_t'] / 1000:.1f} mol dm⁻³ (end values; {ce_hi['app_t_lin'] / 1000:.1f} with the linear continuation) in the negative electrode. Eq. 23 is used there as a polynomial. The line through the last two readings reaches zero at {c_zero:.1f} mol dm⁻³; the lower bound of the linear
continuation (a tenth of the smallest reading) is active above {c_floor:.1f} mol dm⁻³ and is a choice, not a measurement. The Fig. 12 and Fig. 11 readings carry the errors in their sidecars (the
smaller ones 1 to 2 %); the break table reads the apparent coefficient 10 % low as a sensitivity.""")

# %% [markdown]
# ### The Table I form of Butler-Volmer (A2)

# %%
L1b = S.ladder_1c(PT, fs=(2,), dt=10.0)                       # the undefected base on the step of the variants
with np.errstate(over="ignore"):      # a rejected Newton trial can overflow
    var = S.discharge(dict(PT, bv_factor=1.0), 2, 1.0, 10.0, nodes=S.GRID_NODES)
dV_bv = float(np.max(L1b["by_f"][2]["Vgrid"] - np.array([var["model"].voltage(var["nodes"][t], var["I"]) for t in S.GRID_NODES])))
dQ_bv = var["Q"] / L1b["by_f"][2]["Q"] - 1
def bv_ratios(bvf):
    """At 1.5C: S_Dsn / S_Dsp and |S_b| / S_Dsn with the Butler-Volmer prefactor ``bvf`` (2 is eq. 15, 1 is Table I as printed)."""
    P = dict(PT, Dsn=DSN["1p5C"], bv_factor=bvf)
    a, b, c = (S.sensitivity(P, 1.5, k) for k in ("Dsn", "Dsp", "b"))
    return a / b, abs(c) / a
with np.errstate(over="ignore"):      # as above
    BV15 = bv_ratios(1.0)
lap("Table I Butler-Volmer variant")
md(f"""With the Table I prefactor (no factor 2) the 1C voltage is up to {1e3 * dV_bv:.1f} mV lower over the nodes 300 to 3300 s and the capacity changes by
{100 * dQ_bv:.2f} %; the printed 1C RMSE is {RMSE['1C']:.0f} mV. The page keeps the factor 2, as in the PyBaMM release that the paper names.
With the Table I form at 1.5C the diffusivity ratio is {BV15[0]:.2f} (against {SR['1p5C']:.2f}) and the Bruggeman ratio {BV15[1]:.2f} (against {SB['1p5C']:.2f}): the readings keep their sign.""")

# %% [markdown]
# ## Validation
#
# **V1 grid ladder** (f = 1, 2, 4 at 1C, dt 2.5 s): observed orders of V(600), V(3000) and t_cut, window [1.9, 2.1] fixed before the run.
# **V2 time ladder** (dt = 40, 20, 10, 5 s at f = 2 to 3000 s): orders of V(600) and V(3000), same window. **V3** the Richardson values
# against the check rows: the full independent table, and a bound on the largest deviation among its 1C rows in units of their respective rtol. **V4** C3 (the rest)
# and C4 (the low-rate limit). **V5** round-off companions: salt and lithium per electrode against the charge passed, with a largest normalised discrepancy of at most 1e-12 and at least 100 times smaller
# than the relative cut-off-time difference between the two finest grids. **LU** the cached-factorisation route against a fresh
# factorisation at every iteration (f = 1, 1C to 600 s). The paper-grid statement (pp. 5-6): "we did not observe noticeable variations"
# with finer meshes; tested as the largest |V(f = 2) - V(Richardson)| at 300, 600, ..., 3300 s against 3.6 mV. Outside that window (the first
# steps and the knee before the cut-off) the difference is larger; it is reported as two separate values.

# %%
TL = S.time_ladder(PT)
lap("time ladder")
fresh = S.discharge(PT, 1, 1.0, 2.5, nodes=(600.0,), t_end=600.0, fresh=True)
cached = S.discharge(PT, 1, 1.0, 2.5, nodes=(600.0,), t_end=600.0)
lu_gap = abs(fresh["model"].voltage(fresh["y"], fresh["I"]) - cached["model"].voltage(cached["y"], cached["I"]))
lap("fresh-LU route")
v1 = {nm: float(L1["orders"][nm][0]) for nm in ("V600", "V3000", "t_cut")}
v2 = TL["orders"]
comp = max(abs(v) for f in L1["fs"] for v in L1["by_f"][f]["comp"].values())
tdiff = abs(L1["by_f"][4]["t_cut"] / L1["by_f"][2]["t_cut"] - 1)
pg = {f: float(np.max(np.abs(L1["by_f"][f]["Vgrid"] - L1["rich_grid"]))) for f in (1, 2)}
pg_dt = abs(L1["by_f"][2]["t_cut"] / Rv["t_cut"] - 1)
RG = {f: S.discharge(PT, f, 1.0, 10.0) for f in (1, 2, 4)}            # step ends every 10 s, for the start and the knee
pg_start, pg_end = (1e3 * x for x in S.step_end_edges(RG))
v3 = max(abs(dev_rows[n]) / r for n, r in load_data("check_values.csv", page=PAGE).set_index("name")["rtol"].items() if n.startswith("B_1C"))
md(f"""V1 orders: V(600) {v1['V600']:.3f}, V(3000) {v1['V3000']:.3f}, t_cut {v1['t_cut']:.3f}. V2: {int(np.sum(v2 > 1.9))} of {v2.size} orders inside the window
(the smallest, {v2.min():.3f}, from dt = 40, 20, 10 s, is a miss and is recorded as one); orders V(600) {', '.join(f'{o:.3f}' for o in v2[0])}; V(3000) {', '.join(f'{o:.3f}' for o in v2[1])}.
Largest deviation of the 1C rows from the check table: {v3:.2f} of their rtol. Companions: largest {comp:.1e} (bound 1e-12) against a finest relative t_cut difference of
{tdiff:.1e}. Cached against fresh factorisation: {lu_gap:.1e} V at 600 s. Paper grid: {1e3 * pg[2]:.2f} mV (f = 1: {1e3 * pg[1]:.2f} mV) against 3.6 mV, t_cut {pg_dt:.1e} relative.
At the step ends outside 300 to 3300 s the paper grid is {pg_start:.1f} mV off at the first steps (up to 290 s) and {pg_end:.1f} mV before the cut-off (after 3300 s).
Low rate: mean gaps {', '.join(f'{1e3 * LOW['gaps'][c]:.3f}' for c in LOW['gaps'])} mV at C/20, C/40, C/80, order {float(np.ravel(LOW['orders'])[0]):.3f}, limit at I = 0 {1e3 * LOW['limit']:.4f} mV.""")

# %% [markdown]
# ### Claims and the break table
#
# The claims below have break rows that move them. Some other displayed numbers come from the independent check table. A row injects a defect through a call argument
# or a printed value (never by editing a result). A row on the dynamic model is run on one grid and added to the claim as the difference
# of two solves that differ only by the defect (`studies.shifted`), or on a shortened ladder compared with the undefected one.

# %%
ROWS = ["c_max,n = 33133 and c_max,p = 63104 in the measured set", "x_n at 100 % SOC = 0.8014", "x_p at 0 % SOC = 0.9184", "c_max,p = 51765 in the tuned set",
        "x_n at 0 % SOC = 0.0379", "x_n at 100 % SOC = 0.6014 (OCV ends only)", "S_n = 54.09 cm2 in Table VI", "j0_n(25 C) = 3.03e-2 in eq. 20",
        "j0_p(25 C) = 2.70e-1 in eq. 20", "length 1.580 and width 6.50e-2 (one more printed digit)", "b_n = 2.0 with b_p, b_s at Table VII",
        f"b_n = {PM['b_n']:.2f} alone in the b = 1.5 run", "b_n = 2.2 alone", "b_p = 3.5 alone", "b_s = 4.0 alone", "D_s,n x 10 at every rate",
        "D_e x 3 at 1.5C", "rest of 300 s", "c_max,n = 29583 in the OCV path only", "D_s,p = 1.48e-15 in the relaxation time",
        "f = 1 as the paper grid", "C/40 run at C/30", "OCV path + 1 mV (closed-form route only)", "surface value from the last shell",
        "backward Euler", "t+ = 0.2694 (page model only)", "c_e = c_e0 at x = L", "particle surface flux 1 % high (particles only)",
        "bv_factor = 1.9 in the variant", "fresh-LU route only: t+ = 0.2694", "D_s,n = 3.3e-14 at C/2 and 1.5C",
        "D_s,p x 2 in the 1C run and its rests", "x_p at 100 % SOC = 0.28 in the tuned set",
        "eq. 23 values at the readings in place of the apparent diffusivity", "apparent diffusivity read 10 % low",
        "t+ of Chen et al. kept in the pair (apparent diffusivity, transport number with respect to the room)", "D_s,n x 10 in the 1C ranking with the apparent diffusivity"]
claims.define_rows(ROWS)
TOL_RICH = 1e-5

# ---- R1
claims.value("k1_meas_window", QM["cell"], rtol=1e-9, unit="Ah")
claims.value("k1_meas_short_pct", 100 * (1 - QM["cell"] / 5), rtol=1e-9)
claims.bound("k1_meas_upper_corner", meas_hi, max=4.75, basis="chosen", unit="Ah", note="the measured set falls short of 5 Ah even at the upper half-unit corner; 4.75 = 5 % below the rating, fixed before the run")
claims.value("k1_tuned_window", QT["cell"], rtol=1e-9, unit="Ah")
claims.bound("k1_tuned_nominal_3pct", QT["cell"], min=4.85, max=5.15, basis="chosen", unit="Ah", note="tuned window within 3 % of the rated 5 Ah, fixed before the run")
claims.value("k1_tuned_lo_corner", tun_lo, rtol=1e-9, unit="Ah")
claims.value("k1_tuned_hi_corner", tun_hi, rtol=1e-9, unit="Ah")
claims.value("k1_tuned_hi_corner_area", cf.capacity_corner(s, "tuned", 1, "n", area_printed=True), rtol=1e-9, unit="Ah")
claims.exact("k1_tuned_corners_within_3pct", bool(4.85 <= tun_lo and tun_hi <= 5.15), margin=abs(tun_hi - 5.15), min_margin=0.005,
             note="the planned verdict 'within 3 % at both corners' at the printed half units: a miss at the upper corner, recorded as a miss")
claims.bound("k2_NP_meas", abs(1 - QM["NP"]), max=0.02, basis="chosen", note="measured windows balanced to 2 %, fixed before the run")
claims.bound("k2_xp_at_xn0_tuned", QT["xp_at_xn0"], max=float(s["x0_p"]) - 0.03, basis="chosen", note="tuned positive stops at least 0.03 short of its printed 0 % limit")
claims.bound("k3_ocv0_corner_mV", 1e3 * (abs(ocv0 - 2.5) + band0), max=10.0, basis="chosen", note="|V - 2.5| at every rounding corner of the 0 % end within 10 mV")
claims.bound("k3_ocv100_over_band", abs(ocv100 - 4.2) / band100, max=1.0, basis="theory", note="the 100 % end inside its rounding band")
claims.value("k3_band100_mV", 1e3 * band100, rtol=1e-6)
claims.value("k3_band0_mV", 1e3 * band0, rtol=1e-6)
claims.value("k3_ocv_shift_xp_mV", dOCV_xp, rtol=1e-6, unit="mV")
def table6_slack_values(sd):
    """Half-unit bound minus relative deviation of eq. 18 for each Table VI entry."""
    t6d = sd["table6"]
    temps = [c for c in t6d.columns if c.startswith("T")]
    out = []
    for name in ("NMC", "Graphite-SiOx"):
        r = t6d[t6d["electrode"] == name].set_index("quantity")
        TC = np.array([float(c[1:]) for c in temps])
        Rs, js, Sa = [r.loc["Rct", c] for c in temps], [r.loc["j0", c] for c in temps], r.loc["Rct", "area_cm2"]
        j = M.R_GAS * (TC + 273.15) / (M.F_CONST * float(Sa) * np.array([float(x) for x in Rs])) * 1e3
        rel = np.abs(j / np.array([float(x) for x in js]) - 1)
        bound = np.array([cf.half_unit(x) / float(x) for x in Rs]) + np.array([cf.half_unit(x) / float(x) for x in js]) + cf.half_unit(Sa) / float(Sa)
        out.extend(bound - rel)
    return np.array(out)
claims.count("k4_tableVI_in_rounding", table6_slack_values(s), 0.0, min_margin=1e-5, relative=False, note="Table VI entries reproduced by eq. 18 within the half units of R_ct, j0 and S")
claims.value("k4_tableVI_worst_pct", 100 * T6["worst"], rtol=1e-6)
claims.bound("k4_kp_ratio_dev", abs(rows["A_k_p_printed_over_eq20"] - 1), max=0.005, basis="chosen", note="printed m_p within 0.5 % of eq. 20")
claims.bound("k4_kn_ratio", rows["A_k_n_printed_over_eq20"], min=1.005, basis="chosen", note="printed m_n more than 0.5 % above eq. 20 (outside rounding)")
claims.value("k4_kn_ratio_value", rows["A_k_n_printed_over_eq20"], rtol=1e-9)
claims.value("c6_j0p_over", rows["A_j0_p_model_over_TableVI"], rtol=1e-9)
claims.value("c6_j0n_over", rows["A_j0_n_model_over_TableVI"], rtol=1e-9)
claims.value("a2_bv_dV_mV", 1e3 * dV_bv, rtol=1e-3)
claims.value("a2_bv_ratio_1p5C", BV15[0], rtol=0.03)
claims.value("a2_bv_bratio_1p5C", BV15[1], rtol=0.03)

# ---- R2
for k in CRATE:
    claims.value(f"r2_Q_{k}", Qcut[k], rtol=TOL_RICH, unit="Ah")
claims.bound("k9_rest_gap_max", max(abs(v) for v in GAP.values()), max=1e-6, basis="theory", unit="V", note="C3: rest voltage minus OCV path at the discharged charge, three rates, f = 2; Newton and the 2 h rest relaxation set the residue")
claims.value("k9_mV_per_pct", mv_per_pct, rtol=1e-4)
claims.value("k9_tau_p", rows["A_tau_relax_p_s"], rtol=1e-9, unit="s")
claims.value("k9_gap_decay_s", tau_gap, rtol=0.02, unit="s")
for k in ("C2", "1p5C"):
    claims.value(f"r2_1C_Q_with_{k}", DR[k]["Q"], rtol=1e-6, unit="Ah")
    claims.value(f"r2_1C_Vocv_with_{k}", DR[k]["Vocv"], rtol=1e-6, unit="V")
    claims.value(f"r2_1C_dVrms_with_{k}_mV", RMS[k], rtol=1e-3, unit="mV")
claims.value("r2_relaxed_low_C2", DREL["C2"], rtol=1e-3, unit="V")            # at C/2: paper's D_s,n minus the 1C value
claims.value("r2_relaxed_high_1p5C", -DREL["1p5C"], rtol=1e-3, unit="V")      # at 1.5C: the 1C value minus paper's D_s,n

# ---- R3
claims.value("k5_tdep_VIIb", DEP["VIIb"]["rich"], rtol=1e-3, unit="s")
claims.value("k5_tdep_level100", LEVEL[100.0]["rich"], rtol=3e-3, unit="s")
claims.value("k5_tdep_level1", LEVEL[1.0]["rich"], rtol=3e-3, unit="s")
claims.bound("k5_tdep_VIIb_10min", DEP["VIIb"]["rich"], max=600.0, basis="chosen", unit="s", note="'a few minutes' read as at most 10 min")
claims.value("k5_tdep_meas", DEP["meas"]["rich"], rtol=2e-3, unit="s")
claims.bound("k5_tdep_meas_10min", DEP["meas"]["rich"], max=600.0, basis="chosen", unit="s", note="'a few minutes' read as at most 10 min")
claims.value("k6_tdep_bn", DEP["bn"]["rich"], rtol=3e-3, unit="s")
claims.value("k6_cemin_bp", ALONE["p"]["rich_ce"], rtol=1e-4)
claims.value("k6_cemin_bs", ALONE["s"]["rich_ce"], rtol=1e-4)
def k6_count(dep_bn, al_p, al_s, tcut):
    """Single-exponent runs that deplete; margin: the smallest log distance to the level or to the cut-off time."""
    flags = [dep_bn["event"][2] == "ce_floor", al_p["event"][2] == "ce_floor", al_s["event"][2] == "ce_floor"]
    marg = [np.log(tcut / dep_bn["t"][2]) if flags[0] else np.log(dep_bn["ce_end"][2] / 10.0)]
    marg += [abs(np.log(a["ce_end"][2] / 10.0)) if not fl else np.log(tcut / a["t"][2]) for a, fl in ((al_p, flags[1]), (al_s, flags[2]))]
    return int(sum(flags)), float(min(abs(m) for m in marg)), flags
n6, m6, fl6 = k6_count(DEP["bn"], ALONE["p"], ALONE["s"], L1["by_f"][2]["t_cut"])
claims.exact("k6_depleting_count", n6, margin=m6, min_margin=0.1, note="of the three single-exponent runs (b_n, b_p, b_s alone), those that deplete before 2.5 V (f = 2)")
claims.exact("k6_bn_is_the_one", bool(fl6[0]), note="the depleting single-exponent run is b_n's")
claims.bound("k5_b15_cemin", b15_min, min=100.0, basis="chosen", note="b = 1.5: smallest c_e over the 1C discharge (all step ends, f = 2) stays above 100 mol/m3")

claims.value("n1_tdep_app", NY["app"]["rich"], rtol=5e-3, unit="s")
claims.value("n2_tdep_app_troom", NY["app_t"]["rich"], rtol=5e-3, unit="s")
claims.value("n8_tdep_app_lin_min", NY["app_lin"]["rich"] / 60.0, rtol=5e-3, unit="min", note="the apparent coefficient alone, continued linearly outside 0.2 to 2.0 mol/dm3")
claims.value("n9_tdep_pair_lin_min", NY["app_t_lin"]["rich"] / 60.0, rtol=5e-3, unit="min", note="the pair, the coefficient continued linearly outside 0.2 to 2.0 mol/dm3")
claims.bound("n3_tdep_min_min", min(NY["app_t"]["rich"], NY["app_t_lin"]["rich"]) / 60.0, min=20.0, basis="chosen", unit="min", note="'more than 20 minutes' for the pair, the smaller of the two treatments outside 0.2 to 2.0 mol/dm3 (end values, linear)")
claims.value("n7_app_over_dtilde_1M", NY_RATIO, rtol=0.03, note="apparent coefficient read from Fig. 12 over eq. 23, at 1 mol/dm3")

# ---- R4
for k in CRATE:
    claims.value(f"k7_ratio_{k}", SR[k], rtol=0.03)
    # rounded: the Newton stop leaves a few 1e-5 of kernel-dependent noise in the small response to D_s,n
    claims.value(f"k7_vratio_{k}", round(VR[k], 2), rtol=0.03, note="response of the voltage at equal times to ln D_s,p over that to ln D_s,n (rms)")
    claims.value(f"k8_bratio_{k}", SB[k], rtol=0.03)
claims.count("k7_neg_more_sensitive", [np.log(SR[k]) for k in CRATE], 0.0, min_margin=0.1, note="rates at which S_Dsn > S_Dsp")
claims.count("k8_b_over_Dsn", [np.log(SB[k]) for k in CRATE], 0.0, min_margin=0.1, note="rates at which |S_b| > S_Dsn")
claims.value("n5_ratio_1C_app", NY_RANK, rtol=0.03, note="S_Dsn / S_Dsp at 1C with the apparent electrolyte diffusivity")
claims.count("n6_neg_more_sensitive_app", [np.log(NY_RANK)], 0.0, min_margin=0.1, note="S_Dsn > S_Dsp at 1C with the apparent electrolyte diffusivity")
claims.exact("k8_only_1p5C", bool(SB["1p5C"] > 1 and SB["1C"] < 1 and SB["C2"] < 1))

# ---- validation
for nm in ("V600", "V3000", "t_cut"):
    claims.bound(f"v1_order_{nm}", v1[nm], min=1.9, max=2.1, basis="theory", note="second-order scheme; window fixed before the run")
v2_in = claims.count("v2_orders_above_1p9", v2.ravel(), 1.9, min_margin=0.005, relative=False, note="orders of V(600) and V(3000) above the lower end of the window fixed before the run; a miss is recorded, not re-windowed")
claims.value("v2_order_min", v2.min(), rtol=1e-3)
claims.bound("v2_order_max", v2.max(), min=1.9, max=2.1, basis="theory", note="BDF2; the largest of the four orders of V(600) and V(3000); the smallest is v2_order_min")
claims.bound("v3_dev_in_rtol", v3, max=1.0, basis="tolerance", note="largest |deviation| of the 1C check rows in units of their rtol")
claims.bound("v5_companion", comp, max=1e-12, basis="tolerance", note="salt and lithium per electrode against the charge passed, f = 1, 2, 4")
claims.bound("v5_margin", tdiff / comp, min=100.0, basis="chosen", note="finest relative t_cut difference over the companion")
claims.bound("v_lu_gap", lu_gap, max=1e-8, basis="tolerance", unit="V", note="cached against fresh factorisation, V at 600 s, f = 1; newton tol 1e-11")
claims.bound("k10_paper_grid_mV", 1e3 * pg[2], max=3.6, basis="chosen", note="'noticeable' read as 10 % of the smallest RMSE of Table VIII (36 mV)")
claims.value("k10_start_mV", pg_start, rtol=0.05, unit="mV")
claims.value("k10_end_mV", pg_end, rtol=0.05, unit="mV")
claims.bound("k10_paper_grid_dtcut", pg_dt, max=1e-3, basis="chosen", note="relative t_cut change within 1e-3")
claims.bound("k11_order", float(np.ravel(LOW["orders"])[0]), min=0.95, max=1.05, basis="theory", note="the gap to the OCV path is O(I)")
claims.bound("k11_limit_mV", abs(1e3 * LOW["limit"]), max=0.05, basis="theory", note="first-order Richardson of the gap to I = 0 (window 0.05 mV)")
claims.value("r2_tcut_1C_min", Rv["t_cut"] / 60.0, rtol=TOL_RICH, unit="min", note="duration of the 1C discharge with the tuned set")
# numbers written in the opening and in Reuse
for lit, nm in (("267", "k5_tdep_VIIb"), ("15.6", "k7_ratio_C2"), ("4.5", "k7_ratio_1C"), ("1.4", "k7_ratio_1p5C"),
                ("0.16", "r2_relaxed_low_C2"), ("0.08", "r2_relaxed_high_1p5C"),
                ("2.1", "n7_app_over_dtilde_1M"), ("59", "r2_tcut_1C_min"), ("more than 20", "n3_tdep_min_min")):
    claims.says(lit, nm)
lap("claims")

# %% [markdown]
# **Break table.** Each row below records the effect of the defect named in its label on the associated claims.

# %%
rec = claims.breaks
R = dict(enumerate(ROWS))
ss = lambda **kw: {**s, **kw}
def t6_with(electrode, quantity, col, value):
    t = s["table6"].copy()
    t.loc[(t["electrode"] == electrode) & (t["quantity"] == quantity), col] = value
    return ss(table6=t)
# 0-9: closed forms
s0 = ss(cmax_n=s["tuned_cmax_n"], cmax_p=s["tuned_cmax_p"])
rec(R[0], "k1_meas_upper_corner", min(cf.capacity_corner(s0, "measured", 1, "n"), cf.capacity_corner(s0, "measured", 1, "p")))
rec(R[0], "k1_meas_window", cf.capacities(cf.parameters(s0, "measured"))["cell"])
rec(R[0], "k1_meas_short_pct", 100 * (1 - cf.capacities(cf.parameters(s0, "measured"))["cell"] / 5))
s1 = ss(x100_n="0.8014")
for nm, v in (("k1_tuned_window", cf.capacities(cf.parameters(s1))["cell"]), ("k1_tuned_nominal_3pct", cf.capacities(cf.parameters(s1))["cell"]),
              ("k1_tuned_lo_corner", cf.capacity_corner(s1, "tuned", -1, "n")), ("k1_tuned_hi_corner", cf.capacity_corner(s1, "tuned", 1, "n")),
              ("k1_tuned_hi_corner_area", cf.capacity_corner(s1, "tuned", 1, "n", area_printed=True))):
    rec(R[1], nm, v)
rec(R[2], "k2_NP_meas", abs(1 - cf.capacities(cf.parameters(ss(x0_p="0.9184"), "measured"))["NP"]))
rec(R[3], "k2_xp_at_xn0_tuned", cf.capacities(cf.parameters(ss(tuned_cmax_p=s["cmax_p"])))["xp_at_xn0"])
P4 = cf.parameters(ss(x0_n="0.0379"), "measured")
rec(R[4], "k3_ocv0_corner_mV", 1e3 * (abs(M.ocp_p(P4["xp0"], P4["Up_coef"]) - M.ocp_n(P4["xn0"], P4["Un_coef"]) - 2.5) + band0))
rec(R[4], "k3_band0_mV", 1e3 * (cf.ocp_band(s, "p", P4["xp0"], 5e-5) + cf.ocp_band(s, "n", P4["xn0"], 5e-5)))
P5 = cf.parameters(ss(x100_n="0.6014"), "measured")
rec(R[5], "k3_ocv100_over_band", abs(M.ocp_p(P5["xp100"], P5["Up_coef"]) - M.ocp_n(P5["xn100"], P5["Un_coef"]) - 4.2) / band100)
rec(R[5], "k3_band100_mV", 1e3 * (cf.ocp_band(s, "p", P5["xp100"], 5e-5) + cf.ocp_band(s, "n", P5["xn100"], 5e-5)))
t6_6 = s["table6"].copy()
t6_6.loc[t6_6["electrode"] == "Graphite-SiOx", "area_cm2"] = "54.09"
s6 = ss(table6=t6_6)
rec(R[6], "k4_tableVI_in_rounding", int(np.sum(table6_slack_values(s6) > 0)))
rec(R[6], "k4_tableVI_worst_pct", 100 * cf.table6(s6)["worst"])
r7 = cf.check_rows_closed(t6_with("Graphite-SiOx", "j0", "T25", "3.03e-2"))
rec(R[7], "k4_kn_ratio", r7["A_k_n_printed_over_eq20"]); rec(R[7], "k4_kn_ratio_value", r7["A_k_n_printed_over_eq20"])
rec(R[7], "c6_j0n_over", r7["A_j0_n_model_over_TableVI"])
r8 = cf.check_rows_closed(t6_with("NMC", "j0", "T25", "2.70e-1"))
rec(R[8], "k4_kp_ratio_dev", abs(r8["A_k_p_printed_over_eq20"] - 1)); rec(R[8], "c6_j0p_over", r8["A_j0_p_model_over_TableVI"])
s9 = ss(length="1.580", width="6.50e-2")
lo9, hi9 = cf.capacity_corner(s9, "tuned", -1, "n"), cf.capacity_corner(s9, "tuned", 1, "n")
rec(R[9], "k1_tuned_corners_within_3pct", bool(4.85 <= lo9 and hi9 <= 5.15))
# 10-16: depletion, single exponents, sensitivities
d10 = S.event_ladder(cf.parameters(s, "tuned", b_n=2.0, b_s=PM["b_s"], b_p=PM["b_p"]), 1.0, fs=(1, 2), ce_floor=10.0)
d10m = S.event_ladder(cf.parameters(s, "measured", b_n=2.0), 1.0, fs=(1, 2), ce_floor=10.0)
base12 = {k: S.rich(DEP[k]["t"][1], DEP[k]["t"][2]) for k in DEP}
rec(R[10], "k5_tdep_VIIb", S.shifted(DEP["VIIb"]["rich"], d10["rich"], base12["VIIb"]))
rec(R[10], "k5_tdep_VIIb_10min", S.shifted(DEP["VIIb"]["rich"], d10["rich"], base12["VIIb"]))
rec(R[10], "k5_tdep_meas", S.shifted(DEP["meas"]["rich"], d10m["rich"], base12["meas"]))
rec(R[10], "k5_tdep_meas_10min", S.shifted(DEP["meas"]["rich"], d10m["rich"], base12["meas"]))
for nm, fl in (("k5_tdep_level100", 100.0), ("k5_tdep_level1", 1.0)):      # claim plus the effect of b_n = 2.0 on the step of the rows (dt 10 s)
    lv = [S.event_ladder(cf.parameters(s, "tuned", b_n=bn, b_s=PM["b_s"], b_p=PM["b_p"]), 1.0, fs=(2, 4), dt=10.0, ce_floor=fl)["rich"] for bn in (PM["b_n"], 2.0)]
    rec(R[10], nm, S.shifted(LEVEL[fl]["rich"], lv[1], lv[0]))
d11 = S.discharge(cf.parameters(s, "tuned", b_n=PM["b_n"]), 2, 1.0, 10.0, ce_floor=10.0)
rec(R[11], "k5_b15_cemin", float(d11["ce_min"].min()))
a12 = S.event_ladder(cf.parameters(s, "tuned", b_n=2.2), 1.0, fs=(2,), ce_floor=10.0)
rec(R[12], "k6_depleting_count", k6_count(a12, ALONE["p"], ALONE["s"], L1["by_f"][2]["t_cut"])[0])
rec(R[12], "k6_bn_is_the_one", bool(a12["event"][2] == "ce_floor"))
rec(R[12], "k6_tdep_bn", S.shifted(DEP["bn"]["rich"], a12["t"][2], DEP["bn"]["t"][2]))
a13 = S.event_ladder(cf.parameters(s, "tuned", b_p=3.5), 1.0, fs=(2,), ce_floor=10.0)
rec(R[13], "k6_depleting_count", k6_count(DEP["bn"], a13, ALONE["s"], L1["by_f"][2]["t_cut"])[0])
rec(R[13], "k6_cemin_bp", S.shifted(ALONE["p"]["rich_ce"], a13["ce_end"][2], ALONE["p"]["ce_end"][2]))
a14 = S.event_ladder(cf.parameters(s, "tuned", b_s=4.0), 1.0, fs=(2,), ce_floor=10.0)
rec(R[14], "k6_cemin_bs", S.shifted(ALONE["s"]["rich_ce"], a14["ce_end"][2], ALONE["s"]["ce_end"][2]))
PAIR15 = {(k, p): S.step_pair(dict(PT, Dsn=10 * DSN[k]), CRATE[k], p) for k in CRATE for p in ("Dsn", "Dsp")}
S15 = {kp: S.capacity_response(runs) for kp, runs in PAIR15.items()}
SR15 = {k: S15[(k, "Dsn")] / S15[(k, "Dsp")] for k in CRATE}
for k in CRATE:
    rec(R[15], f"k7_ratio_{k}", SR15[k])
    rec(R[15], f"k7_vratio_{k}", S.voltage_response(PAIR15[(k, "Dsp")], CRATE[k]) / S.voltage_response(PAIR15[(k, "Dsn")], CRATE[k]))
for k in ("C2", "1C"):      # numerator and denominator from the one defected parameter set (D_s,n x 10)
    rec(R[15], f"k8_bratio_{k}", abs(S.sensitivity(dict(PT, Dsn=10 * DSN[k]), CRATE[k], "b")) / S15[(k, "Dsn")])
rec(R[15], "k7_neg_more_sensitive", int(sum(v > 1 for v in SR15.values())))
P16 = dict(PT, Dsn=DSN["1p5C"], De_factor=3.0)
SB16 = abs(S.sensitivity(P16, 1.5, "b")) / S.sensitivity(P16, 1.5, "Dsn")
rec(R[16], "k8_bratio_1p5C", SB16); rec(R[16], "k8_only_1p5C", bool(SB16 > 1))
rec(R[16], "k8_b_over_Dsn", int(SB16 > 1) + int(SB["1C"] > 1) + int(SB["C2"] > 1))
lap("break rows 0-16")
# 17-22: rest, closed forms, paper grid, low rate
rr = S.rest(RUN["1C"], duration=300.0)
rec(R[17], "k9_rest_gap_max", max(abs(rr - cf.ocv_path(PT, RUN["1C"]["Q"])), *(abs(GAP[k]) for k in ("C2", "1p5C"))))
P18 = dict(PT, cmax_n=PM["cmax_n"])
rec(R[18], "k9_mV_per_pct", -cf.ocv_slope(P18, Qcut["1C"]) * Qcut["1C"] * 0.01 * 1e3)
for k in ("C2", "1p5C"):
    rec(R[18], f"r2_1C_Vocv_with_{k}", cf.ocv_path(P18, DR[k]["Q"]))
rel18 = relaxed_shift(P18)
rec(R[18], "r2_relaxed_low_C2", rel18["C2"]); rec(R[18], "r2_relaxed_high_1p5C", -rel18["1p5C"])
rec(R[19], "k9_tau_p", PT["Rp"] ** 2 / (rows["A_mu1_sphere"] ** 2 * PM["Dsp"]))
rec(R[20], "k10_start_mV", 1e3 * S.step_end_edges(RG, coarse=1)[0]); rec(R[20], "k10_end_mV", 1e3 * S.step_end_edges(RG, coarse=1)[1])
rec(R[20], "k10_paper_grid_mV", 1e3 * pg[1]); rec(R[20], "k10_paper_grid_dtcut", abs(L1["by_f"][1]["t_cut"] / Rv["t_cut"] - 1))
for k in ("C2", "1p5C"):
    rec(R[20], f"r2_1C_Q_with_{k}", S.discharge(dict(PT, Dsn=DSN[k]), 1, 1.0, 10.0)["Q"])
low21 = S.lowrate(PT, run_as={0.025: 1 / 30})
rec(R[21], "k11_order", float(np.ravel(low21["orders"])[0]))
low22 = S.lowrate(PT, ocv_offset=1e-3)
rec(R[22], "k11_limit_mV", abs(1e3 * low22["limit"]))
lap("break rows 17-22")
# 23-30: numerics and route gaps
B10 = S.ladder_1c(PT, fs=(1, 2, 4), dt=10.0, rest_f=2)                 # the undefected short ladder on the step of the rows
sf23 = S.ladder_1c(PT, fs=(1, 2, 4), dt=10.0, model_kw={"surface": "last_cell"})
o23 = {nm: float(sf23["orders"][nm][0]) for nm in ("V600", "V3000", "t_cut")}
for nm in ("V600", "V3000", "t_cut"):
    rec(R[23], f"v1_order_{nm}", o23[nm])
tl24 = S.time_ladder(PT, dts=(40.0, 20.0, 10.0), scheme="BE")
rec(R[24], "v2_order_min", np.min(tl24["orders"])); rec(R[24], "v2_order_max", np.max(tl24["orders"]))
rec(R[24], "v2_orders_above_1p9", int(np.sum(np.ravel(tl24["orders"]) > 1.9)))
tp25 = S.ladder_1c(dict(PT, tplus=0.2694), fs=(1, 2, 4), dt=10.0, rest_f=2)
chk = load_data("check_values.csv", page=PAGE).set_index("name")
dev25 = max(abs(S.shifted(L1["rich"][i], tp25["rich"][i], B10["rich"][i]) / chk.loc[n, "value"] - 1) / chk.loc[n, "rtol"]
            for i, n in enumerate(["B_1C_V_600s_V", "B_1C_V_1800s_V", "B_1C_V_3000s_V", "B_1C_tcut_s", "B_1C_cemin_1800s_mol_m3", "B_1C_cemin_cut_mol_m3"]))
rec(R[25], "v3_dev_in_rtol", dev25)
rec(R[25], "r2_tcut_1C_min", S.shifted(Rv["t_cut"], tp25["by_f"][2]["t_cut"], B10["by_f"][2]["t_cut"]) / 60.0)
rec(R[25], "r2_Q_1C", S.shifted(Qcut["1C"], tp25["by_f"][2]["Q"], B10["by_f"][2]["Q"]))
rec(R[25], "k9_rest_gap_max", max(abs(S.rest(tp25["by_f"][2]["run"]) - cf.ocv_path(PT, tp25["by_f"][2]["Q"])), *(abs(v) for v in GAP.values())))
c26 = S.discharge(PT, 1, 1.0, 10.0, model_kw={"ce_right": "dirichlet"})
rec(R[26], "v5_companion", max(abs(v) for v in S.companions(c26).values()))
rec(R[26], "v5_margin", tdiff / max(abs(v) for v in S.companions(c26).values()))
c27 = S.discharge(PT, 1, 1.0, 10.0, model_kw={"js_factor": 1.01})
rec(R[27], "v5_companion", max(abs(v) for v in S.companions(c27).values()))
v28 = S.discharge(dict(PT, bv_factor=1.9), 2, 1.0, 10.0, nodes=S.GRID_NODES)
rec(R[28], "a2_bv_dV_mV", 1e3 * float(np.max(L1b["by_f"][2]["Vgrid"] - np.array([v28["model"].voltage(v28["nodes"][t], v28["I"]) for t in S.GRID_NODES]))))
BV28 = bv_ratios(1.9)
rec(R[28], "a2_bv_ratio_1p5C", BV28[0]); rec(R[28], "a2_bv_bratio_1p5C", BV28[1])
f29 = S.discharge(dict(PT, tplus=0.2694), 1, 1.0, 2.5, nodes=(600.0,), t_end=600.0, fresh=True)
rec(R[29], "v_lu_gap", abs(f29["model"].voltage(f29["y"], f29["I"]) - cached["model"].voltage(cached["y"], cached["I"])))
for k in ("C2", "1p5C"):
    d30 = D1C[k]["run"]
    rec(R[30], f"r2_Q_{k}", S.shifted(Qcut[k], d30["Q"], RUN[k]["Q"]))
lap("break rows 23-30")
r31 = S.discharge(dict(PT, Dsp=2 * PT["Dsp"]), 2, 1.0, 2.5)          # the 1C run of RUN, with the positive diffusivity doubled
g31 = {d: S.rest(r31, duration=d) - cf.ocv_path(PT, r31["Q"]) for d in (3600.0, S.T_REST)}
rec(R[31], "k9_gap_decay_s", 3600.0 / np.log(abs(g31[3600.0] / g31[S.T_REST])))
for k in ("C2", "1p5C"):
    rec(R[31], f"r2_1C_dVrms_with_{k}_mV", rms_dV(DR[k], r31))
rec(R[32], "k3_ocv_shift_xp_mV", 1e3 * (cf.ocv_path(PM, 0.0) - cf.ocv_path(dict(PM, xp100=0.28), 0.0)))
lap("break rows 31-32")
# 33-36: apparent electrolyte diffusivity
dt33 = M.d_e(1000.0 * C_NY, PT)                                  # eq. 23 at the readings' concentrations
b33 = [S.apparent_depletion(VIIb_set, C_NY, dt33, tplus=tp)["rich"] for tp in (None, TP_ROOM)]
rec(R[33], "n1_tdep_app", b33[0]); rec(R[33], "n2_tdep_app_troom", b33[1])
rec(R[33], "n3_tdep_min_min", b33[1] / 60.0)
rec(R[33], "n7_app_over_dtilde_1M", S.apparent_ratio(PT, C_NY, dt33))
b34 = {(tp, tl): S.apparent_depletion(VIIb_set, C_NY, D_APP, scale=0.9, tplus=tp, tail=tl)["rich"] for tp in (None, TP_ROOM) for tl in ("end", "linear")}
rec(R[34], "n1_tdep_app", b34[(None, "end")]); rec(R[34], "n2_tdep_app_troom", b34[(TP_ROOM, "end")])
rec(R[34], "n8_tdep_app_lin_min", b34[(None, "linear")] / 60.0); rec(R[34], "n9_tdep_pair_lin_min", b34[(TP_ROOM, "linear")] / 60.0)
rec(R[34], "n3_tdep_min_min", min(b34[(TP_ROOM, "end")], b34[(TP_ROOM, "linear")]) / 60.0)
rec(R[34], "n7_app_over_dtilde_1M", S.apparent_ratio(PT, C_NY, D_APP, scale=0.9))
rec(R[35], "n2_tdep_app_troom", NY["app"]["rich"]); rec(R[35], "n9_tdep_pair_lin_min", NY["app_lin"]["rich"] / 60.0)
b36 = S.ranking_1c(PT, C_NY, D_APP, 10 * DSN["1C"])
rec(R[36], "n5_ratio_1C_app", b36); rec(R[36], "n6_neg_more_sensitive_app", int(b36 > 1))
lap("break rows 33-36")

# %% [markdown]
# ## What pymrm adds
#
# pymrm builds the operators: `construct_grad` and `construct_div` in x (`nu=0`) with dx-weighted harmonic face coefficients that depend on
# $c_e$, and in the particle radius (`nu=2`) on shape `(n_x, n_r)` along the last axis; `NumJac((n_x, 4 + n_r), axes_diagonals=[0])` gives the
# block-tridiagonal Jacobian; `newton` with `solver='splu'` solves every implicit step with a reused factorisation; `find_roots` places the
# event steps; `observed_orders` reads the ladders. **Nothing here is beyond scipy**: the check values solve the same system with `splu`
# and a column-grouped finite-difference Jacobian. Against the sibling page `J3.4` the page adds a full cell (two porous electrodes), the
# particle dimension with solid diffusion, the solid potential with $\sigma_p$ = 0.18 S m⁻¹, concentration-dependent $D_e$ and $\sigma_e$, and a
# measured and tuned parameter set whose printed statements it tests.

# %% [markdown]
# ## Reuse
#
# **Change this cell.** Pass keywords to `closed_form.parameters(s, which, **change)`: geometry, porosities, radii, exponents, diffusivities,
# maximum concentrations, rate constants. The current density of 1C is the key `I1C` (A m⁻²) and does not follow a changed `area`.
# With the exponents of Table VII, so also with `which="measured"`, a run at C/2, 1C or 1.5C to the cut-off voltage stops with a `newton` error after
# the salt is depleted. Pass `ce_floor=10.0` (mol m⁻³) to `studies.discharge` to end the run at depletion.
#
# **Another cell.** A cell with other electrode materials or another electrolyte needs these replaced together, as keywords of the same call:
# - the table values, all in SI units, with volume fractions between 0 and 1 (Table VII prints per cent) and `m_n` and `m_p` in the unit of
#   Table VII (geometry `Ln`, `Ls`, `Lp`, `Rn`, `Rp`, `area`; volume fractions `eps_*`, `act_*`; `b_*`, `Dsn`, `Dsp`, `sig_n`, `sig_p`, `cmax_n`,
#   `cmax_p`, `m_n`, `m_p`, `tplus`, `ce0`) and `T`, the temperature of these values;
# - the two open-circuit potentials `ocp_n` and `ocp_p`, functions of the stoichiometry and a coefficient list (`Un_coef`, `Up_coef`; a function
#   may ignore it), which must accept arrays and also a single number, with any stoichiometry between 0 and 1
#   (`closed_form.ocv_slope` also calls them with a complex number);
# - the electrolyte functions `d_e(c, P)` and `sigma_e(c, P)`, with `c` in mol m⁻³. The model puts `d_e` into Fick's law, so it must be the
#   coefficient of the concentration gradient in the salt balance (the apparent diffusion coefficient of Nyman et al.), not a diffusivity
#   defined for another driving force: eq. 23 is Nyman's $\tilde D$ for the thermodynamic driving force, and `closed_form.tabulated_de` builds
#   a `d_e` from measured points. `tplus` must belong to the same definition (for the apparent coefficient:
#   with respect to the room). The potential equation keeps a thermodynamic factor of 1 and uses the same `tplus`; Nyman et al. (eq. 13) have their
#   thermodynamic factor and the transport number with respect to the solvent there, so a voltage computed with the apparent coefficient lacks part of
#   the diffusion potential;
# - the 1C current density `I1C`;
# - the stoichiometries at 100 % SOC, `xn100` and `xp100` (the start of the discharge), and at 0 % SOC, `xn0` and `xp0` (the capacity window).
#
# With new table values alone the model keeps the potentials and the electrolyte of the LG M50, and it can run without a warning (an unknown keyword or a
# volume fraction outside 0 to 1 raises an error). The cut-off
# voltage of the studies is `studies.V_CUT`; the checks and claims of this page hold only for the LG M50 numbers.
#
# **Another current.** The tuned $D_{s,n}$ belongs to one current: `parameters(s, "tuned")` holds the 1C value, so pass `Dsn` for C/2 and 1.5C.
# The paper gives it for these three rates and says that it "needs to be adjusted for a given current profile" (p. 17). After a discharge
# to 2.5 V and a complete rest, the model voltage with the 1C value is 0.16 V lower at C/2 and 0.08 V higher at 1.5C than with the
# $D_{s,n}$ that the paper gives for that rate.
#
# **Another temperature.** The keyword `T` changes only $RT/F$. The activation energies of Table VII are not used, so it does not give the cell at
# another temperature.
#
# In `model.DFN`, `surface="last_cell"`, `scheme="BE"`, `ce_right="dirichlet"` and `js_factor` other than 1 are deliberate errors for the break
# table. The conclusions are for this isothermal DFN with the printed OCP fits. The page makes no comparison with measurements and no finding
# about the physicality or uniqueness of the tuned set (the paper says other parameters could be tuned instead). The sensitivities use
# one-at-a-time steps of ±0.1 in ln p on one grid. Related pages: `J3.4` (the DFN this page extends), `J3.5` (reductions of it), `J3.1`
# (Butler-Volmer and the factor 2), `D1.4` (reactor-particle nesting), `J1.7` (solid diffusion in particles).

# %%
md("Runtime split (seconds, this machine): " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + f"; total {sum(TIMES.values()):.0f}.")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# ---

# %% [markdown]
# ---
# title: "Morbidelli and Varma (1982, 1988): generalised parametric sensitivity and runaway"
# description: "Whether the runaway boundary of a cooled tube, defined by the Semenov number at peak hot-spot sensitivity, depends on which input is perturbed, how the recomputed critical values compare with the printed tables, and on which side of the Adler-Enig boundary those values lie."
# categories: [sec:D, struct:S2, tier:T1, data:tier6, phase:gas-solid]
# date: 2026-11-30
# ---
#
# # Morbidelli and Varma (1982, 1988): generalised parametric sensitivity and runaway
#
# **Catalog ID:** `D2.3` · **Structures:** `S2` (initial-value problem along the tube, with
# sensitivity equations) · **Tier:** T1
#
# **In a cooled tube with a large heat of reaction and activation energy, the runaway boundary
# hardly depends on which input is disturbed.** Morbidelli and Varma (1988), building on Lacey
# (1983) and Boddington et al. (1983), put it at the ratio of heat release to cooling (Semenov
# number $\psi$) where the normalised relative sensitivity of the hot spot peaks. Recomputed for a
# first-order reaction fed at coolant temperature $T_a$, the boundaries for $\psi$, $B$, feed
# temperature, $\varepsilon$ and reaction order agree within 1 % above a dimensionless adiabatic
# rise $B$ of 10.7, 15.2 and 24.2 at $\varepsilon = RT_a/E$ = 0, 0.05 and 0.1. At $B$ = 7,
# $\varepsilon$ = 0.1 they differ almost threefold. The model is pseudo-homogeneous; neither
# paper reports reactor measurements.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D2.3-morbidelli-varma-generalised-sensitivity"  # equals the page directory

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
# Imports. pymrm contributes the tube (upwind convection, construct_div, NumJac, newton,
# continuation) and the checks (find_roots, observed_orders); the sensitivity-based table values come
# from scipy's solve_ivp with sensitivity equations.
import contextlib
import io
import math
import re
from dataclasses import dataclass, field, replace
from decimal import Decimal

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import continuation
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from model import (PHI, RATE, Rate, GeneralTube, ae_alpha_c, ae_closed, ae_direct, ae_psi_c,
                   airy_constant, band, crit_row, eq10_theta_m, eq11_psi_c, hot_spot, objectives,
                   quartic_theta_bar, t4_row, t_sens, theta_pm, tform_adjoint, tform_forward,
                   tube_hot_spot)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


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
# Semenov's thermal explosion theory without reactant consumption has a sharp critical
# Semenov number: $\psi_c = \theta_M/h(\theta_M)$ for $0 < \varepsilon < 1/4$, with $h$ the
# Arrhenius factor below and $\theta_M$ the smaller root of $\theta = (1 + \varepsilon\theta)^2$
# (eq. 10), and $\psi_c = e^{-1}$ in the limit $\varepsilon \to 0$ (1988 paper, p. 94). R4 prints
# the limit and the value at $\varepsilon$ = 0.1. With consumption (finite heat of reaction $B$) the
# transition between a mild and a runaway hot spot is gradual, and "critical" needs a
# definition. Barkelew (page `D2.1`), Van Welsenaere and Froment (page `D2.2`) and Adler and
# Enig used geometric features of temperature curves. Lacey (1983) and Boddington et al.
# (1983), as cited in the 1988 paper (p. 92), took the Semenov number at which the hot spot is
# most sensitive to $\psi$. Morbidelli and Varma (1988) normalise that sensitivity and extend
# it to every input: "Criticality is
# defined as the situation where the normalized objective sensitivity, of the temperature
# maximum to any of the physicochemical parameters of the model, is a maximum" (p. 91),
# and they claim that "in all cases of practical interest, the region of sensitivity
# obtained with respect to any of the independent model input parameters is the same"
# (p. 91). The paper limits this claim itself: for low $B$ and $\varepsilon^{-1}$ "the
# sensitivity region now becomes dependent on the particular parameter $\phi$" (p. 99), and
# small $B$ is "of minor practical interest" (p. 99). In its Table 3 ($\varepsilon$ = 0.1,
# $B$ = 10) the normalised criterion (1) runs from 1.08 to 1.57 and the unnormalised
# criterion (2) from 1.03 to 15.0. This page computes how large $B$ must be for the five
# inputs to agree within 1 % and within 0.1 %. The 1982 paper (Morbidelli and Varma, AIChE J.
# 28, 705) gives the Adler-Enig boundary for every positive reaction order, one critical point per
# numerical integration (pp. 705, 708); this page codes that construction for $n$ = 1.
#
# The model is pseudo-homogeneous; the 1988 paper itself notes that "the homogeneous model
# becomes unreliable in the sensitive region" (p. 92). Nothing here describes a real
# reactor or catalyst bed.

# %% [markdown]
# ## The published model
#
# In the 1988 groups ($\theta = (\bar T - \bar T_a)/(\bar T_a\varepsilon)$, $z$ the
# conversion, $h(\theta) = \exp[\theta/(1 + \varepsilon\theta)]$), the tube and the batch
# are the same initial-value problem (eqs. 1 to 3). Dividing the energy by the mass
# balance gives the profile in conversion (eq. 12, written here in $\theta$):
#
# $$\frac{d\theta}{dz} = F = B - \frac{B}{\psi}\,\frac{\theta}{(1-z)^n h(\theta)},\qquad
# \theta(0) = \theta^i.$$
#
# An interior hot spot is where $F$ crosses zero downwards; there $T^* = 1 + \varepsilon\theta^*$. The objective
# sensitivities are $s^*_\phi = dT^*/d\phi$ (eq. 34a) and
# $S^*_\phi = d\ln T^*/d\ln\phi = (\phi/T^*)\,s^*_\phi$ (eq. 34b), with
# $\psi^o = \varepsilon\psi$, $B^o = \varepsilon B$, $T^i = 1 + \varepsilon\theta^i$.
# In this calculation criterion (1) maximises $|S^*_\phi|$ over $\psi$, and criterion (2)
# maximises $|s^*_\phi|$. Column (3) uses Adler and Enig's criterion of positive curvature of
# temperature with respect to conversion before the hot spot. The Table 4 calculation
# maximises $|S^*_\phi|$ over $B$ at fixed $\psi$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $B$ | heat of reaction parameter (adiabatic rise in $\theta$) | `B` |
# | $\psi = B/\beta$ | Semenov number | `psi` |
# | $\varepsilon = R\bar T_a/E$ | inverse activation energy | `eps` |
# | $n$, $\theta^i$ | order, inlet excess temperature | `n`, `thi` |
# | $s^*_\phi$, $S^*_\phi$ | absolute and normalised sensitivity | `s`, `S` in `t_sens` |
# | $\alpha$, $\beta$, $\gamma$ (1982) | $B$, $B/\psi$, $1/\varepsilon$ (1988 p. 94) | `ae_*` |
#
# Readings (the break table varies the cooling term, normalisation, fixed groups and
# sensitivity magnitudes): equation 4 prints the cooling term as $-(1/\psi^o)(T-1)$, which is
# $-(1/\psi)(T-1)$ in the form consistent with the paper's other equations; the
# normalisation is by $T^*$, not by $\theta^*$; when $\varepsilon$ varies, $B^o$, $\psi^o$
# and $T^i$ stay fixed (Table 1); the $\varepsilon$ and $n$ sensitivities are negative and
# their magnitude is maximised; the Table 4 caption "$T^i$ = 0" is read as $T^i$ = 1. For the
# $\varepsilon = 0$ comparisons, this page uses the limiting sensitivities, dividing by
# $\varepsilon$ before taking the limit for the normalised $\psi^o$, $B^o$, $\varepsilon$ and
# $n$ sensitivities and the unnormalised $n$ sensitivity. For positive $\varepsilon$, this
# constant rescaling preserves the peak locations.

# %% [markdown]
# ## Parameters and assumptions
#
# All quantities are dimensionless; neither paper reports experimental data or physical reactor parameters. The tables use
# $n$ = 1 and $T^i$ = 1 ($\theta^i$ = 0). The test condition T is $B$ = 20,
# $\varepsilon$ = 0.1, $\psi$ = 0.75; F4 is the case of the 1988 Figs. 3, 4 and 7 ($B$ = 20,
# $\varepsilon$ = 0.05); P82 is the 1982 case ($\gamma$ = 20, $\beta$ = 20, $n$ = 1).

# %%
T_B, T_EPS, T_PSI = 20.0, 0.1, 0.75          # test condition T
F4_B, F4_EPS = 20.0, 0.05                    # 1988 Figs. 3, 4, 7
E0_B = 10.0                                  # eps -> 0 point (Table 2)
P82_EPS, P82_BETA = 0.05, 20.0               # 1982: gamma = 20, beta = 20, n = 1
ROWS = {2: (0.0, [3, 4, 5, 7, 10, 20, 30]), 3: (0.1, [4, 7, 10, 20, 30, 40, 50])}
T4_ROWS = {"a": 0.1, "b": 0.0}
T4_B = [7, 10, 20, 30]
WINDOW = (0.05, 1e4)                         # psi window of every maximisation
COLS = [f"{p}({c})" for c in (1, 2) for p in PHI]
SPREAD_RANGE = {0.0: (7.0, 20.0), 0.05: (8.0, 40.0), 0.1: (10.0, 60.0)}

# %% [markdown]
# ## The data
#
# Two tables of printed numbers, read from the page images (1988 paper at 300 ppi, 1982
# paper at 200 ppi), kept as strings and compared in half-units of their last printed
# digit. The text layer of the 1988 scan garbles symbols and equations and was not used.
# No curve is digitised.

# %%
TB = load_data("morbidelli-varma-1988-tables.csv", page=PAGE, dtype=str, keep_default_na=False)
PR = load_data("morbidelli-varma-printed.csv", page=PAGE, dtype=str, keep_default_na=False)
for f in ("morbidelli-varma-1988-tables.csv", "morbidelli-varma-printed.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print(f"{len(TB)} table cells ({(TB.value == 'none').sum()} printed as a double dagger), "
      f"{len(PR)} printed constants")


def half_units(x, printed):
    """Distance of ``x`` from a printed string in half-units of its last digit."""
    unit = float(Decimal(1).scaleb(Decimal(printed).as_tuple().exponent))
    return (x - float(printed)) / (0.5 * unit)


def pr(cfg, item):
    """A printed constant (string) from the printed table of ``cfg``."""
    return cfg.pr.loc[cfg.pr["item"] == item, "printed"].iloc[0]


# %% [markdown]
# ## PyMRM implementation
#
# Two routes. The table cells come from a march in conversion (`model.hot_spot`,
# `solve_ivp` DOP853 at rtol 1e-12) with the five sensitivity equations and an event at the
# hot spot; since $F = 0$ there, $d\theta^*/dp = s_p(z^*)$. Each critical value is the
# single root found for a Richardson central difference of the objective in the selected
# bracket (`model.crit_row`), after a log-grid scan of $\psi \in [0.05, 10^4]$ refined to the
# peak's curvature width; a higher endpoint makes the search reject the interior candidate. The pymrm
# tube (`model.GeneralTube`) is page `D2.1`'s reduced tube generalised to Arrhenius $h$,
# order $n$ and an inlet temperature: unit-velocity first-order upwind convection,
# `construct_div`, the source by `NumJac`, `pymrm.newton`. Its hot spot is the vertex of a
# parabola through the three cells at the peak, and the converged Jacobian gives all five
# hot-spot sensitivities by one transposed solve (the discrete adjoint, the 1988 eqs. 30 to
# 33 in discrete form), checked against the discrete forward route (one `splu`, five right
# sides).
#
# ### Check values
#
# Before any claim, the page's functions are checked against values computed by a second
# route (numpy and scipy, written apart from this page) at T, F4, the $\varepsilon \to 0$
# point and the 1982 case.

# %%
@dataclass
class Cfg:
    """Everything a break row can change."""
    rate: Rate = RATE
    tb: object = None
    pr: object = None
    ae_e2: float = 2.0
    ae_tb_inf: bool = False
    wrt_time: bool = False
    t4_over: str = "B"
    largest_cell: bool = False
    ladder0: int = 2000
    ladder_ratio: float = 2.0
    dagger_hi: float = 1e4
    tube_thi: float = 0.0
    t4_hi: float = 1e4
    band_level: float = 1e-3
    spread_target: float = 1.0
    fd_ratio: float = 2.0
    comp_dpsi: float = 0.0
    n_dagger: float = 1.0
    dagger_thi: float = 0.0
    bud_rtol: float = 1e-10          # psi_c budget: ODE tolerance of the perturbed solve
    bud_xtol_B: float = 1e-4         # root tolerance of the B thresholds


C0 = Cfg(tb=TB, pr=PR)
BASE = {}                                    # results of the base run reused by break rows


def cell(cfg, tab, B, phi, crit):
    """The printed string of one table cell."""
    t = cfg.tb
    m = (t.table == str(tab)) & (t.B == str(B)) & (t.phi == phi) & (t.criterion == str(crit))
    return t.loc[m, "value"].iloc[0]


def part_T(cfg, M):
    """Pointwise sensitivities at T, the three routes and the finite-difference study (V1)."""
    s, S, hs = t_sens(T_B, T_PSI, T_EPS, rate=cfg.rate)
    M["T_zstar"], M["T_thetastar"], M["T_Tstar"] = hs["z"], hs["theta"], 1 + T_EPS * hs["theta"]
    for i, p in enumerate(PHI):
        M[f"T_s_{p}"], M[f"T_S_{p}"] = s[i], S[i]
    _, sf = tform_forward(T_B, T_PSI, T_EPS, rate=cfg.rate)
    _, sa = tform_adjoint(T_B, T_PSI, T_EPS, rate=cfg.rate)
    s_ref = t_sens(T_B, T_PSI, T_EPS, rate=replace(cfg.rate, eq4_cool=1.0))[0]
    M["v1_forward_gap"] = float(np.max(np.abs(sf / s_ref - 1)))
    M["v1_adjoint_gap"] = float(np.max(np.abs(sa / s_ref - 1)))
    # central differences of theta* in B and psi against the march's sensitivities
    for k, (p, j) in enumerate((("B", 0), ("psi", 1))):
        x0 = T_B if p == "B" else T_PSI

        def th(x):
            a = (x, T_PSI) if p == "B" else (T_B, x)
            return hot_spot(a[0], a[1], T_EPS, rate=cfg.rate)["theta"]

        def fd(m, x0=x0):
            h = 0.01 * x0 / cfg.fd_ratio ** math.log2(m)       # m = 1, 2, 4, 8: h halves
            return (th(x0 + h) - th(x0 - h)) / (2 * h)

        oo = observed_orders(fd, [1, 2, 4, 8], ratio=2.0)
        M[f"v1_fd_order_{p}_min"], M[f"v1_fd_order_{p}_max"] = min(oo["orders"]), max(oo["orders"])
        hs_ = 10.0 ** -np.arange(1, 9) * x0
        gaps = [abs((th(x0 + h) - th(x0 - h)) / (2 * h) / hs["s"][j] - 1) for h in hs_]
        M[f"v1_fd_floor_{p}"] = min(gaps)
        M[f"_fd_{p}"] = (hs_, gaps)
    M["_eps_mach_companion"] = np.finfo(float).eps * abs(hs["theta"])


def part_Trow(cfg, M):
    """Table 3 row B = 20 (the test condition): all ten critical values."""
    r = crit_row(T_B, T_EPS, window=WINDOW, rate=cfg.rate, find_roots=find_roots)
    for i, p in enumerate(PHI):
        M[f"T_psic_S_{p}"], M[f"T_psic_a_{p}"] = r["crit"][i], r["crit"][5 + i]
    c1 = r["crit"][:5]
    M["r4_spread_T"] = (np.max(c1) - np.min(c1)) / np.mean(c1)
    M["r4_spread10_T"] = (np.max(r["crit"]) - np.min(r["crit"])) / np.mean(r["crit"])
    M["_rowT"] = r
    pc = r["crit"][0]
    Tp = [1 + T_EPS * hot_spot(T_B, pc * f, T_EPS, rate=cfg.rate)["theta"] for f in (0.995, 1.005)]
    M["r5_dTstar_1pct_ode"] = Tp[1] - Tp[0]


def part_F4(cfg, M):
    """R1: Figs. 3, 4 and 7 (B = 20, eps = 0.05), and the mixed-partial identity."""
    r = crit_row(F4_B, F4_EPS, window=WINDOW, rate=cfg.rate, find_roots=find_roots)
    for i, p in enumerate(PHI):
        M[f"r1_F4_psic_S_{p}"], M[f"r1_F4_psic_a_{p}"] = r["crit"][i], r["crit"][5 + i]
    M["F4_psic_S_psi0"], M["F4_psic_a_psi0"] = r["crit"][0], r["crit"][5]
    M["F4_psic_S_B0"], M["F4_psic_a_B0"] = r["crit"][1], r["crit"][6]
    c1 = r["crit"][:5]
    M["r4_spread_F4"] = (np.max(c1) - np.min(c1)) / np.mean(c1)
    M["_rowF4"] = r
    fig7 = crit_row(float(pr(cfg, "fig7_psi")), F4_EPS, by="B", window=(5.0, 200.0), cols=range(5),
                    rate=cfg.rate, find_roots=find_roots)
    for i, p in enumerate(PHI):
        M[f"r1_fig7_Bc_{p}"] = fig7["crit"][i]
    M["F4_Bc_psi0_at_0p616"] = fig7["crit"][0]
    M["_fig7"] = fig7
    # Mixed-partial identity: the maximum over B of S*_psi0 at the unrounded psi_c of the B0 column sits at B = 20
    e16 = crit_row(r["crit"][1], F4_EPS, by="B", window=(5.0, 200.0), cols=[0], rate=cfg.rate,
                   find_roots=find_roots)
    M["r1_e16_Bc_gap"] = abs(e16["crit"][0] / F4_B - 1)
    t4, _ = t4_row(F4_B, F4_EPS, cols=[0], rate=cfg.rate, find_roots=find_roots, n_scan=24,
                   over=cfg.t4_over)
    M["r4_e16_gap"] = abs(t4[0] / r["crit"][1] - 1)


def part_F4_printed(cfg, M, r, fig7):
    """Half-unit counts of the boxed Fig. 3, 4, 7 values."""
    hS = [half_units(x, pr(cfg, "fig4_psic")) for x in r["crit"][:5]]
    ha = [half_units(x, pr(cfg, "fig3_psic")) for x in r["crit"][5:]]
    hB = [half_units(x, pr(cfg, "fig7_Bc")) for x in fig7["crit"][:5]]
    for nm, h in (("S_0616", hS), ("a_0617", ha), ("fig7_200", hB)):
        M[f"r1_n_round_{nm}"] = int(sum(abs(x) <= 1 for x in h))
        M[f"r1_n_round_{nm}__margin"] = min(abs(abs(x) - 1) for x in h)
    M["r1_hu_S_B0"] = hS[1]
    # the normalised maxima that miss the boxed 0.616 apart from the B0 curve (index 1)
    far = [abs(x) for i, x in enumerate(hS) if i != 1 and abs(x) > 1]
    M["r1_hu_S_max_nonB0"] = max(far, default=float("nan"))
    M["r1_hu_S_min_nonB0"] = min(far, default=float("nan"))
    M["r1_hu_fig7_max"] = max(abs(x) for x in hB)


def part_rows(cfg, M):
    """R2: all rows of Tables 2 and 3 (criteria (1) and (2), ten columns each)."""
    rows = {}
    for tab, (eps, Bs) in ROWS.items():
        for B in Bs:
            if (tab, B) == (3, 20) and "_rowT" in M:
                rows[(tab, B)] = M["_rowT"]
                continue
            rows[(tab, B)] = crit_row(B, eps, window=WINDOW, rate=cfg.rate, find_roots=find_roots,
                                      n_scan=24)
    M["_rows"] = rows
    e0 = rows[(2, int(E0_B))]["crit"]
    M["E0_psic_S_psi0"], M["E0_psic_a_psi0"], M["E0_psic_S_B0"] = e0[0], e0[5], e0[1]


def compare_tables(cfg, M, rows, cells=None):
    """Half-unit comparison of every numeric sensitivity cell of Tables 2 and 3."""
    out = []
    for (tab, B), r in rows.items():
        eps = ROWS[tab][0]
        for k, col in enumerate(COLS):
            phi, crit = PHI[k % 5], 1 + k // 5
            p = cell(cfg, tab, B, phi, crit)
            if p == "none":
                continue
            out.append((tab, B, phi, crit, eps, r["crit"][k], p, half_units(r["crit"][k], p), k))
    within = [o for o in out if abs(o[7]) <= 1]
    for tab in (2, 3):
        sel = [o for o in out if o[0] == tab]
        M[f"r2_t{tab}_n_numeric"] = len(sel)
        M[f"r2_t{tab}_n_within"] = sum(abs(o[7]) <= 1 for o in sel)
        M[f"r2_t{tab}_n_within__margin"] = min(abs(abs(o[7]) - 1) for o in sel)
        big = [o for o in sel if o[1] >= 20]
        M[f"r2_t{tab}_n_within_Bge20"] = sum(abs(o[7]) <= 1 for o in big)
        M[f"r2_t{tab}_n_within_Bge20__margin"] = min(abs(abs(o[7]) - 1) for o in big)
        M[f"r2_t{tab}_n_Bge20"] = len(big)
    miss = [o for o in out if abs(o[7]) > 1]
    M["r2_n_miss_Ble10"] = sum(o[1] <= 10 for o in miss)
    M["r2_n_miss_Ble10__margin"] = min(abs(abs(o[7]) - 1) for o in out)
    M["_miss"] = miss if cells is None else [o for o in out if (o[0], o[1], o[2], o[3]) in cells]
    for o in M["_miss"]:
        tab, B, phi, crit, eps, x, p, h, k = o
        key = f"r2_miss_t{tab}_B{B}_{phi}{crit}"
        M[key + "_hu"] = h
        vmax = rows[(tab, B)]["vmax"][k]
        vp = objectives(float(p), "psi", B, eps, rate=cfg.rate)[k]
        M[key + "_deficit"] = 1 - vp / vmax
    M["r2_n_miss"] = len(miss)
    M["r2_miss_deficit_max"] = max((M[f"r2_miss_t{o[0]}_B{o[1]}_{o[2]}{o[3]}_deficit"] for o in M["_miss"]),
                                   default=float("nan"))
    dfs = sorted((M[f"r2_miss_t{o[0]}_B{o[1]}_{o[2]}{o[3]}_deficit"] for o in M["_miss"]), reverse=True)
    M["r2_miss_deficit_max15"] = dfs[1] if len(dfs) > 1 else float("nan")   # the largest of all but one
    M["r2_miss_Bge20_hu"] = max((abs(o[7]) for o in M["_miss"] if o[1] >= 20), default=float("nan"))
    return out


def lab(o):
    """Label of a miss tuple: table, B, column."""
    return f"Table {o[0]}, $B$ = {o[1]}, {o[2]}({o[3]})"


def part_bands(cfg, M, rows, miss):
    """Width of the band where the objective is within ``band_level`` of its maximum."""
    for o in miss:
        tab, B, phi, crit, eps, x, p, h, k = o
        f = lambda q: objectives(q, "psi", B, eps, rate=cfg.rate)[k]
        lo, hi = band(f, x, rows[(tab, B)]["vmax"][k], WINDOW, level=cfg.band_level,
                      find_roots=find_roots)
        M[f"r2_miss_t{tab}_B{B}_{phi}{crit}_band"] = (hi - lo) / x


def part_dagger(cfg, M):
    """The four double-dagger sensitivity cells: interior maxima on the whole window."""
    dag = []
    base_rows = M["_rows"] if "_rows" in M else BASE["_rows"]
    for tab, (eps, Bs) in ROWS.items():
        for B in Bs[:2]:
            r = (base_rows[(tab, B)] if (cfg.n_dagger, cfg.dagger_hi, cfg.dagger_thi) == (1.0, 1e4, 0.0) else
                 crit_row(B, eps, window=(WINDOW[0], cfg.dagger_hi), n=cfg.n_dagger, thi=cfg.dagger_thi, rate=cfg.rate,
                          find_roots=find_roots, n_scan=24))
            for k, col in enumerate(COLS):
                if cell(C0, tab, B, PHI[k % 5], 1 + k // 5) == "none":
                    dag.append((tab, B, PHI[k % 5], 1 + k // 5, r["crit"][k]))
    M["r2_dagger_n_interior"] = sum(np.isfinite(d[4]) for d in dag)
    # the cell the window start hides: a local maximum below the value at the window start
    r3 = crit_row(3, 0.0, window=(0.1, cfg.dagger_hi), cols=[5], n=cfg.n_dagger, thi=cfg.dagger_thi,
                  rate=cfg.rate,
                  find_roots=find_roots, n_scan=24)
    M["r2_dagger_t2_B3_psi02_local"] = r3["crit"][5]
    for tab, B, phi, crit, x in dag:
        if np.isfinite(x):
            M[f"r2_dagger_t{tab}_B{B}_{phi}{crit}"] = x
    M["_dagger"] = dag


def part_ae(cfg, M):
    """R3 and V2, V3: the Adler-Enig criterion, the 1982 case and the large-B limits."""
    kw = dict(e2=cfg.ae_e2, theta_bar_inf=cfg.ae_tb_inf)
    for thi, nm in ((0.0, "thi0"), (1.0, "thip1"), (-1.0, "thim1")):
        M[f"P82_alphac_{nm}"] = ae_alpha_c(P82_BETA, P82_EPS, thi, **kw)
    tb, zb, Q = ae_closed(P82_BETA, P82_EPS, **kw)
    M["P82_thetabar"], M["P82_zbar"] = tb, zb
    M["P82_thetax"] = M["P82_alphac_thi0"] * (1 - P82_BETA * tb * math.exp(-tb / (1 + P82_EPS * tb)) / zb)
    M["P82_theta_minus"], M["P82_theta_plus"] = theta_pm(1 / P82_EPS)
    for thi, nm in ((0.0, "thi0"), (1.0, "thip1"), (-1.0, "thim1")):
        M[f"P82_thetastar_a13_{nm}"] = hot_spot(13.0, 13.0 / P82_BETA, P82_EPS, 1.0, thi, rate=cfg.rate)["theta"]
    M["r3_p711_factor"] = M["P82_thetastar_a13_thip1"] / M["P82_thetastar_a13_thi0"]
    M["r3_p711_increase"] = M["P82_thetastar_a13_thip1"] - M["P82_thetastar_a13_thi0"]
    M["r3_p711_decrease"] = M["P82_thetastar_a13_thi0"] - M["P82_thetastar_a13_thim1"]
    M["T_psic_AE"] = ae_psi_c(T_B, T_EPS, find_roots=find_roots, **kw)
    M["T_zbar_AE"] = ae_closed(T_B / M["T_psic_AE"], T_EPS, **kw)[1]
    pd_, _ = ae_direct(T_B, T_EPS, find_roots=find_roots, bracket=(0.4, 2.0), wrt_time=cfg.wrt_time)
    M["v2_ae_two_routes_gap"] = abs(pd_ / M["T_psic_AE"] - 1)
    M["v2_eq35b_gap"] = abs(ae_alpha_c(1e-9, T_EPS, **kw) - 4 / (1 - 4 * T_EPS))
    M["eq35b_eps0p1"] = 4 / (1 - 4 * T_EPS)
    M["v2_quartic_n1_gap"] = abs(quartic_theta_bar(1.0, 20.0) / (2 * 20.0 / 18.0) - 1)
    M["quartic_thetabar_n2_g20"] = quartic_theta_bar(2.0, 20.0)
    pc2, thx = ae_direct(F4_B, F4_EPS, n=2.0, find_roots=find_roots, bracket=(0.4, 2.0),
                         wrt_time=cfg.wrt_time)
    M["AE_n2_eps0p05_B20"] = pc2
    M["v2_quartic_n2_gap"] = abs(thx / M["quartic_thetabar_n2_g20"] - 1)
    M["v2_quartic_inf_gap"] = abs(quartic_theta_bar(2.0, 1e7) / (1 + math.sqrt(2)) - 1)
    # the column (3) cells
    ae = {}
    for tab, (eps, Bs) in ROWS.items():
        for B in Bs:
            ae[(tab, B)] = ae_psi_c(B, eps, find_roots=find_roots, **kw)
    M["_ae"] = ae
    for eps, B, nm in ((0.1, 40, "AE_eps0p1_B40"), (0.1, 50, "AE_eps0p1_B50"), (0.0, 20, "AE_eps0_B20")):
        M[nm] = ae[(3 if eps else 2, B)]
    M["AE_eps0_B1000"] = ae_psi_c(1000.0, 0.0, find_roots=find_roots, **kw)
    M["airy_2946"] = airy_constant()
    M["eq10_thetaM_eps0p1"] = eq10_theta_m(0.1)
    tm = M["eq10_thetaM_eps0p1"]
    M["semenov_psic_n0_eps0p1"] = tm / math.exp(tm / (1 + 0.1 * tm))
    # large B (V3): residual of the AE psi_c against eq. 11 and its rate in B
    for eps, en in ((0.0, "eps0"), (0.1, "eps0p1")):
        res = []
        for B in (100.0, 1000.0, 10000.0):
            r_ = ae_psi_c(B, eps, find_roots=find_roots, **kw) / eq11_psi_c(B, eps, const=float(pr(cfg, "eq7_const"))) - 1
            M[f"r4_aelim_res_{en}_B{int(B)}"] = r_
            res.append(r_)
        M[f"r4_aelim_slope_{en}"] = math.log10(abs(res[2] / res[1]))
        M[f"r4_semenov_limit_{en}"] = eq11_psi_c(1e300, eps)


def part_ae_printed(cfg, M):
    """Half-units of the 1982 constants and of the column (3) cells."""
    for nm, it in (("thi0", "f4_alphac"), ("thip1", "f5_alphac"), ("thim1", "f6_alphac")):
        M[f"r3_hu_alphac_{nm}"] = half_units(M[f"P82_alphac_{nm}"], pr(cfg, it))
    M["r3_hu_f1b_alphac"] = half_units(M["P82_alphac_thi0"], pr(cfg, "f1b_alphac"))
    M["P82_thetax_halfunits_455"] = abs(half_units(M["P82_thetax"], pr(cfg, "f1b_thetax")))
    M["r3_hu_thetaplus"] = half_units(M["P82_theta_plus"], pr(cfg, "f1b_thetaplus"))
    M["r4_hu_airy"] = half_units(M["airy_2946"], pr(cfg, "eq7_const"))
    M["eq7_B1000"] = eq11_psi_c(1000.0, 0.0, const=float(pr(cfg, "eq7_const")))
    num, dag = [], []
    for (tab, B), x in M["_ae"].items():
        p = cell(cfg, tab, B, "AE", 3)
        if p == "none":
            bound = 4.0 if tab == 2 else 4 / (1 - 4 * 0.1)     # (35a), (35b) at theta^i = 0
            dag.append(not np.isfinite(x) and B <= bound)
        else:
            num.append((tab, B, half_units(x, p)))
    M["r3_ae_n_numeric"] = len(num)
    M["r3_ae_n_within"] = sum(abs(h) <= 1 for _, _, h in num)
    M["r3_ae_n_within__margin"] = min(abs(abs(h) - 1) for _, _, h in num)
    M["r3_ae_n_dagger_match"] = int(sum(dag))
    for tab, B, h in num:
        if abs(h) > 1 or (tab, B) in BASE.get("_ae_off", ()):
            M[f"r3_ae_hu_t{tab}_B{B}"] = h


def part_gaps(cfg, M, rows, ae, rowF4, aeF4):
    """R3: the generalised psi_c (min and max over ten columns) above the AE value."""
    for tab, B in ((2, 10), (2, 20), (2, 30), (3, 20), (3, 30), (3, 40), (3, 50)):
        c = rows[(tab, B)]["crit"]
        en = "eps0" if tab == 2 else "eps0p1"
        M[f"r3_gap_{en}_B{B}_min"] = np.min(c) / ae[(tab, B)] - 1
        M[f"r3_gap_{en}_B{B}_max"] = np.max(c) / ae[(tab, B)] - 1
    for tab, B in ((2, 5), (2, 7), (3, 7), (3, 10)):      # criterion (1) only: below the Adler-Enig value at small B
        c = rows[(tab, B)]["crit"][:5]
        en = "eps0" if tab == 2 else "eps0p1"
        M[f"r3_gap1_{en}_B{B}_min"] = np.min(c) / ae[(tab, B)] - 1
        M[f"r3_gap1_{en}_B{B}_max"] = np.max(c) / ae[(tab, B)] - 1
    M["r3_gap_eps0p05_B20_min"] = np.min(rowF4["crit"]) / aeF4 - 1
    M["r3_gap_eps0p05_B20_max"] = np.max(rowF4["crit"]) / aeF4 - 1


def part_t4(cfg, M):
    """Table 4: maximum of S* over B at fixed psi, every row."""
    t4 = {}
    for lab, eps in T4_ROWS.items():
        for B in T4_B:
            # The peaks of the eps = 0 rows B = 20 and 30 are narrow: a coarse scan or a large
            # difference step misses them, so these two rows use a dense scan and a small step.
            dense = eps == 0.0 and B in (20, 30)
            t4[(lab, B)] = t4_row(B, eps, rate=cfg.rate, find_roots=find_roots,
                                  n_scan=400 if dense else 48, rel_h=3e-5 if dense else 1e-3,
                                  over=cfg.t4_over)
    M["_t4"] = t4


def part_t4_printed(cfg, M, t4, strict=True):
    num, dag, found, miss = [], [], [], []
    for (lab, B), (v, nmax) in t4.items():
        for i, p in enumerate(PHI):
            s_ = cell(cfg, 4, B, p, lab)
            if s_ == "none":
                dag.append(not np.isfinite(v[i]))
                if np.isfinite(v[i]):
                    found.append((lab, B, p, v[i], nmax[i]))
            elif np.isfinite(v[i]):
                num.append(half_units(v[i], s_))
                if abs(num[-1]) > 1:
                    miss.append((lab, B, p, num[-1]))
            elif strict:
                raise RuntimeError(f"Table 4 B = {B}, {p}, row {lab}: the search finds no maximum for a numeric cell")
            else:                                 # a break row: a failed search counts as a miss
                num.append(np.inf)
                miss.append((lab, B, p, np.inf))
    M["r4_t4_n_numeric"] = len(num)
    M["r4_t4_n_within"] = sum(abs(h) <= 1 for h in num)
    M["r4_t4_n_miss_row_a10"] = sum(m[0] == "a" and m[1] == 10 for m in miss)
    M["_t4_miss"] = miss
    M["r4_t4_n_within__margin"] = min(abs(abs(h) - 1) for h in num if np.isfinite(h))
    M["r4_t4_n_dagger"] = len(dag)
    M["r4_t4_n_dagger_match"] = int(sum(dag))
    M["_t4_found"] = found                  # the maxima the search finds in the "No solution" cells
    sel = [f[3] for f in found if f[2] == "B0"]
    if sel:
        M["r4_t4_dag_psi_B0_min"], M["r4_t4_dag_psi_B0_max"] = min(sel), max(sel)
    sel = [f[3] for f in found if f[2] == "eps"]
    if sel:
        M["r4_t4_dag_psi_eps"] = sel[0]
    v7 = t4[("a", 7)][0][0]
    M["r4_t4_B7_psi0"] = v7
    M["r4_t4_B7_hu_t4"] = half_units(v7, cell(cfg, 4, 7, "psi0", "a"))
    M["r4_t4_B7_hu_t3"] = half_units(v7, cell(cfg, 3, 7, "B0", 1))


SPREAD_MEMO = {}


def spread(B, eps, rate=RATE, n=1.0, thi=0.0):
    """Relative spread (max - min)/mean of criterion (1) over the five phi."""
    key = (round(B, 12), eps, rate, n, thi)
    if key not in SPREAD_MEMO:
        r = crit_row(B, eps, window=WINDOW, cols=range(5), n=n, thi=thi, rate=rate,
                     find_roots=find_roots, n_scan=24, rtol=1e-11)
        c = r["crit"][:5]
        SPREAD_MEMO[key] = (np.max(c) - np.min(c)) / np.mean(c)
    return SPREAD_MEMO[key]


def part_budget(cfg, M):
    """Error budget of the critical values: psi_c at T with the ODE tolerance, the difference step
    and the root tolerance all changed, and the B threshold of R4 with a tighter root tolerance."""
    ref = M["T_psic_S_psi0"] if "T_psic_S_psi0" in M else BASE["T_psic_S_psi0"]
    alt = crit_row(T_B, T_EPS, window=WINDOW, cols=[0], rate=cfg.rate, find_roots=find_roots,
                   rtol=cfg.bud_rtol, rel_h=0.05, xtol_rel=1e-10)
    M["r5_psic_budget"] = abs(alt["crit"][0] / ref - 1)
    lo, hi = SPREAD_RANGE[0.1]
    Bs = [find_roots(lambda B: math.log(spread(B, 0.1, cfg.rate) / 1e-2), lo, hi, n_scan=6, log=True,
                     xtol=x_)["roots"] for x_ in (cfg.bud_xtol_B, 1e-9)]
    if any(len(b) != 1 for b in Bs):
        raise RuntimeError("B threshold budget: no single root")
    M["r4_B_root_budget"] = abs(Bs[0][0] / Bs[1][0] - 1)


def part_spread(cfg, M):
    """R4: the B at which the spread over the five phi is 1 % and 0.1 %, per eps."""
    for eps, en in ((0.0, "eps0"), (0.05, "eps0p05"), (0.1, "eps0p1")):
        lo, hi = SPREAD_RANGE[eps]
        for tgt, tn in ((1e-2, "1pct"), (1e-3, "01pct")):
            t_ = tgt * cfg.spread_target
            r = find_roots(lambda B: math.log(spread(B, eps, cfg.rate) / t_), lo, hi, n_scan=6,
                           log=True, xtol=1e-4)
            if len(r["roots"]) != 1:
                raise RuntimeError(f"spread {tn} at eps = {eps}: {r['message']}")
            M[f"r4_B_spread_{tn}_{en}"] = r["roots"][0]


def part_new(cfg, M):
    """Inside the paper's B > 7 range: the spread at B = 8, and the spread ratio at B = 7, eps = 0.1."""
    for eps, en in ((0.0, "eps0"), (0.05, "eps0p05")):
        M[f"r4_spread_B8_{en}"] = spread(8.0, eps, cfg.rate)
    c = crit_row(7.0, 0.1, window=WINDOW, cols=range(5), rate=cfg.rate, find_roots=find_roots,
                 n_scan=24, rtol=1e-11)["crit"][:5]
    M["r4_spread_ratio_B7_eps0p1"] = np.max(c) / np.min(c)


def part_ext(cfg, M):
    """Beyond the printed numbers (labelled so): spread at eps = 0.05, B = 20 for other n, theta^i."""
    for kw, nm in ((dict(n=0.5), "n0p5"), (dict(n=2.0), "n2"), (dict(thi=1.0), "thip1"),
                   (dict(thi=-1.0), "thim1")):
        M[f"r4_ext_spread_{nm}"] = spread(F4_B, F4_EPS, cfg.rate, **kw)


def part_tube(cfg, M):
    """R5 and V4: the pymrm tube at T, its grid ladder, psi_c on the tube, continuation."""
    q0 = tube_hot_spot(T_B, T_PSI, T_EPS, n_z=2000)
    ze = q0["zeta_end"]
    M["r5_zeta_end"] = ze
    M["v4_fwd_adj_gap"] = float(np.max(np.abs(q0["fwd"] / q0["adj"] - 1)))
    lad = [cfg.ladder0 * 2 ** k for k in range(5)]

    def cells(nz):                        # the cells actually used for ladder label nz
        return int(round(cfg.ladder0 * cfg.ladder_ratio ** math.log2(nz / cfg.ladder0)))

    vals = {}

    def at(nz):
        if nz not in vals:
            q = tube_hot_spot(T_B, T_PSI, T_EPS, thi=cfg.tube_thi, n_z=cells(nz), zeta_end=ze,
                              largest_cell=cfg.largest_cell)
            vals[nz] = np.array([q["theta"], q["s"][0]])
        return vals[nz]

    s, S, hs = t_sens(T_B, T_PSI, T_EPS)
    for j, (nm, ref) in enumerate((("theta", hs["theta"]), ("s_psi0", s[0]))):
        oj = observed_orders(lambda nz: at(nz)[j], lad, ratio=2.0)
        M[f"v4_order_{nm}_min"], M[f"v4_order_{nm}_max"] = min(oj["orders"][-3:]), max(oj["orders"][-3:])
        M[f"r5_{nm}_extrap_gap_over_err"] = abs(oj["extrapolated"] - ref) / oj["error_estimate"]
        M[f"r5_{nm}_finest"] = oj["values"][-1]
        M[f"r5_{nm}_extrap"] = oj["extrapolated"]
        M[f"_{nm}_ladder"] = oj
    # round-off companion at the finest level: another ordering and a tighter newton
    nz = lad[-1]
    tb_ = GeneralTube(T_B, T_PSI * (1 + cfg.comp_dpsi), T_EPS, 1.0, 0.0, ze, cells(nz)).solve(tol=1e-12)
    th2, _, adj2 = tb_.sensitivities(cfg.largest_cell, permc_spec="MMD_AT_PLUS_A")
    fin = np.abs(at(lad[-1]) - at(lad[-2]))
    M["v4_companion_over_finest"] = float(np.max(np.abs(np.array([th2, adj2[1]]) - at(nz)) / fin))
    # psi_c of the psi0 column (criterion 1) on the tube, on the same ladder
    def psic(nzz):
        u0 = {}

        def S0(p):
            q = tube_hot_spot(T_B, p, T_EPS, thi=cfg.tube_thi, n_z=cells(nzz), zeta_end=ze, u0=u0.get("u"),
                              largest_cell=cfg.largest_cell)
            u0["u"] = q["tube"].u
            return abs(q["S"][0])

        def dS(p, h=3e-4 * 0.73):
            d1 = (S0(p + h) - S0(p - h)) / (2 * h)
            d2 = (S0(p + h / 2) - S0(p - h / 2)) / h
            return (4 * d2 - d1) / 3

        r = find_roots(dS, 0.70, 0.76, n_scan=3, xtol=1e-12)
        if len(r["roots"]) != 1:
            raise RuntimeError(f"tube psi_c at n_z = {nzz}: {r['message']}")
        return r["roots"][0]

    try:
        op = observed_orders(psic, lad[:4], ratio=2.0)
        M["v4_order_psic_min"], M["v4_order_psic_max"] = min(op["orders"]), max(op["orders"])
        M["r5_psic_extrap"] = op["extrapolated"]
        M["_psic_err_est"] = op["error_estimate"]
        M["r5_psic_extrap_gap_over_err"] = abs(op["extrapolated"] - BASE.get("T_psic_S_psi0", M.get("T_psic_S_psi0", np.nan))) / op["error_estimate"]
        M["_psic_ladder"] = op
    except RuntimeError as e:             # the other tube claims still record (a crash is no catch)
        print(f"tube psi_c: {e}")
    # continuation of the hot spot through the sensitive region (psi up through psi_c)
    pc = BASE.get("T_psic_S_psi0", 0.730983)
    tube = GeneralTube(T_B, 0.6, T_EPS, 1.0, 0.0, ze, 4000).solve()
    params = list(np.linspace(0.6, pc * 0.995, 16)) + [pc * 1.005] + list(np.linspace(pc * 1.02, 0.9, 6))

    def fun(x, p):
        tube.psi = p
        return tube.residual(np.asarray(x).reshape(tube.shape))

    cr = continuation(fun, tube.u, params, newton_kwargs=dict(tol=1e-10, maxfev=60))
    if not cr.success:
        raise RuntimeError(f"continuation: {cr.message}")
    Ts = []
    for x in cr.xs:
        tube.u = np.asarray(x).reshape(tube.shape)
        Ts.append(1 + T_EPS * tube.hot_spot(cfg.largest_cell)[0])
    M["r5_dTstar_1pct_tube"] = Ts[16] - Ts[15]
    M["_cont"] = (np.array(cr.params), np.array(Ts))


import time as _time
TIMES = {}
ALL = ("T", "Trow", "F4", "rows", "bands", "dagger", "ae", "t4", "spread", "new", "ext", "tube", "budget")


def study(cfg, parts=ALL):
    """Run the requested parts; printed comparisons use the base solves where not rerun."""
    M = {}
    if "T" in parts:
        _t = _time.time()
        part_T(cfg, M)
        TIMES['T'] = TIMES.get('T', 0.0) + _time.time() - _t
    if "Trow" in parts:
        _t = _time.time()
        part_Trow(cfg, M)
        TIMES['Trow'] = TIMES.get('Trow', 0.0) + _time.time() - _t
    if "F4" in parts:
        _t = _time.time()
        part_F4(cfg, M)
        TIMES['F4'] = TIMES.get('F4', 0.0) + _time.time() - _t
    if "rows" in parts:
        _t = _time.time()
        part_rows(cfg, M)
        TIMES['rows'] = TIMES.get('rows', 0.0) + _time.time() - _t
    if "ae" in parts:
        _t = _time.time()
        part_ae(cfg, M)
        TIMES['ae'] = TIMES.get('ae', 0.0) + _time.time() - _t
    if "t4" in parts:
        _t = _time.time()
        part_t4(cfg, M)
        TIMES['t4'] = TIMES.get('t4', 0.0) + _time.time() - _t
    if "spread" in parts:
        _t = _time.time()
        part_spread(cfg, M)
        TIMES['spread'] = TIMES.get('spread', 0.0) + _time.time() - _t
    if "new" in parts:
        part_new(cfg, M)
    if "ext" in parts:
        _t = _time.time()
        part_ext(cfg, M)
        TIMES['ext'] = TIMES.get('ext', 0.0) + _time.time() - _t
    if "tube" in parts:
        _t = _time.time()
        part_tube(cfg, M)
        TIMES['tube'] = TIMES.get('tube', 0.0) + _time.time() - _t
    if "budget" in parts:
        _t = _time.time()
        part_budget(cfg, M)
        TIMES['budget'] = TIMES.get('budget', 0.0) + _time.time() - _t
    B_ = {**BASE, **M}
    if "printed" in parts or "F4" in parts:
        part_F4_printed(cfg, M, B_["_rowF4"], B_["_fig7"])
    if "printed" in parts or "rows" in parts:
        compare_tables(cfg, M, B_["_rows"], cells=BASE.get("_miss_cells"))
    if "bands" in parts:
        part_bands(cfg, M, B_["_rows"], B_["_miss"] if "_miss" in B_ else M["_miss"])
    if "dagger" in parts:
        part_dagger(cfg, M)
    if "printed" in parts or "ae" in parts:
        for k in ("_ae", "P82_alphac_thi0", "P82_alphac_thip1", "P82_alphac_thim1", "P82_thetax",
                  "P82_theta_plus", "airy_2946"):
            M.setdefault(k, B_[k])
        part_ae_printed(cfg, M)
        part_gaps(cfg, M, B_["_rows"], M["_ae"], B_["_rowF4"],
                  ae_psi_c(F4_B, F4_EPS, find_roots=find_roots, e2=cfg.ae_e2, theta_bar_inf=cfg.ae_tb_inf))
    if "printed" in parts or "t4" in parts:
        part_t4_printed(cfg, M, B_["_t4"])
    return M


import time as _time
_t0 = _time.time()
with np.errstate(all="ignore"):          # the window ends overflow in rejected steps; the result is a finite maximum or none
    M = study(C0)
BASE.update(M)
BASE["_miss_cells"] = {(o[0], o[1], o[2], o[3]) for o in M["_miss"]}
BASE["_ae_off"] = {(int(k.split("_t")[1][0]), int(k.split("_B")[1])) for k in M if k.startswith("r3_ae_hu_t")}
CV = {k: M[k] for k in load_data("check_values.csv", page=PAGE)["name"]}
with contextlib.redirect_stdout(io.StringIO()):
    DEV = assert_check_values(CV, page=PAGE)
say("Check values: <<n:d>> of <<t:d>> rows agree, each inside its own tolerance "
    "(rtol 1e-11 to 4.4e-8); worst relative deviation <<w:.1e>>.",
    n=len(DEV), t=len(CV), w=max(abs(v) for v in DEV.values()))

# %% [markdown]
# ## Results
#
# ### R1: the case of Figs. 3, 4 and 7 ($B$ = 20, $\varepsilon$ = 0.05)

# %%
rF4 = M["_rowF4"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
pp = np.linspace(0.55, 0.70, 301)
vv = np.array([objectives(p, "psi", F4_B, F4_EPS) for p in pp])
for i, p in enumerate(PHI):
    ax[0].plot(pp, vv[:, i], label=p)
    ax[1].semilogy(pp, vv[:, 5 + i], label=p)
    ax[0].axvline(rF4["crit"][i], color=f"C{i}", lw=0.6, ls=":")
    ax[1].axvline(rF4["crit"][5 + i], color=f"C{i}", lw=0.6, ls=":")
ax[0].set(xlabel="Semenov number psi", ylabel="|S*_phi|", title="criterion (1), cf. Fig. 4")
ax[1].set(xlabel="Semenov number psi", ylabel="|s*_phi|", title="criterion (2), cf. Fig. 3")
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
say("The five maxima of $|S^*_\\phi|$ lie at $\\psi$ = <<a:.6f>> ($\\psi^o$), <<b:.6f>> ($B^o$), "
    "<<c:.6f>> ($T^i$), <<d:.6f>> ($\\varepsilon$) and <<e:.6f>> ($n$); <<nS:d>> of 5 round to the boxed "
    "0.616 (Fig. 4), the $B^o$ curve sits <<hb:.2f>> half-units from it and the $T^i$, $\\varepsilon$ and $n$ curves "
    "<<mn:.2f>> to <<mx:.2f>>. The paper reads \"the same value "
    "for ψc (up to three significant figures)\" (p. 97). The five maxima of $|s^*_\\phi|$ lie at "
    "<<f:.6f>> to <<g:.6f>>; <<na:d>> of 5 round to the boxed 0.617 (Fig. 3).",
    a=M["r1_F4_psic_S_psi0"], b=M["r1_F4_psic_S_B0"], c=M["r1_F4_psic_S_Ti"], d=M["r1_F4_psic_S_eps"],
    e=M["r1_F4_psic_S_n"], nS=M["r1_n_round_S_0616"], hb=M["r1_hu_S_B0"],
    mn=M["r1_hu_S_min_nonB0"], mx=M["r1_hu_S_max_nonB0"],
    f=min(M[f"r1_F4_psic_a_{p}"] for p in PHI), g=max(M[f"r1_F4_psic_a_{p}"] for p in PHI),
    na=M["r1_n_round_a_0617"])
say("Fig. 7 plots the normalised sensitivity curves against $B$ at the rounded $\\psi$ = 0.616, with the "
    "$\\varepsilon$ and $n$ curves shown as magnitudes and a boxed $B_c$ = 20.0. The five "
    "maxima over $B$ lie at $B$ = <<lo:.4f>> to <<hi:.4f>>; <<n7:d>> of 5 round to 20.0 (largest distance "
    "<<h7:.2f>> half-units). At the unrounded $\\psi_c$ of the $B^o$ column the maximum of $S^*_{\\psi^o}$ "
    "over $B$ is at $B$ = 20 to <<g16:.0e>> (relative): the mixed-partial identity below. The boxed 20.0 is consistent "
    "with the unrounded $\\psi_c$ of the model's $B^o$ column; at the legend's 0.616, none of the five "
    "computed maxima rounds to 20.0.",
    lo=min(M[f"r1_fig7_Bc_{p}"] for p in PHI), hi=max(M[f"r1_fig7_Bc_{p}"] for p in PHI),
    n7=M["r1_n_round_fig7_200"], h7=M["r1_hu_fig7_max"], g16=max(M["r1_e16_Bc_gap"], 1e-12))

# %% [markdown]
# ### R2: Tables 2 and 3, cell by cell
#
# Every numeric sensitivity cell is compared in half-units of its last printed digit. For a
# cell more than one half-unit away, the page reports $1-f(\psi_{\mathrm{printed}})/f_{\max}$
# and the width of the band where the objective is within 1e-3 of its peak, relative to
# $\psi_c$, with $f=|S^*_\phi|$ for criterion (1) and $f=|s^*_\phi|$ for criterion (2).

# %%
say("Table 2 ($\\varepsilon$ = 0): <<w2:d>> of <<n2:d>> numeric sensitivity cells within one half-unit; "
    "<<w2b:d>> of <<n2b:d>> at $B \\ge$ 20. Table 3 ($\\varepsilon$ = 0.1): <<w3:d>> of <<n3:d>>; "
    "<<w3b:d>> of <<n3b:d>> at $B \\ge$ 20, among them all ten cells of the row $B$ = 20 (test condition T). "
    "Of the <<nm:d>> cells beyond one half-unit, <<nb:d>> are at $B \\le$ 10; in all but one the objective at "
    "the printed $\\psi_c$ is within <<d15:.1e>> of its maximum; the exception, <<cm>>, is within <<dm:.1e>>. "
    "The one cell at $B \\ge$ 20, <<c20>>, is <<h50:.3f>> half-units from the printed digit.",
    w2=M["r2_t2_n_within"], n2=M["r2_t2_n_numeric"], w2b=M["r2_t2_n_within_Bge20"], n2b=M["r2_t2_n_Bge20"],
    w3=M["r2_t3_n_within"], n3=M["r2_t3_n_numeric"], w3b=M["r2_t3_n_within_Bge20"], n3b=M["r2_t3_n_Bge20"],
    nm=len(M["_miss"]), nb=M["r2_n_miss_Ble10"], dm=M["r2_miss_deficit_max"],
    d15=M["r2_miss_deficit_max15"], h50=M["r2_miss_Bge20_hu"],
    cm=lab(max(M["_miss"], key=lambda o: M[f"r2_miss_t{o[0]}_B{o[1]}_{o[2]}{o[3]}_deficit"])),
    c20=lab(max((o for o in M["_miss"] if o[1] >= 20), key=lambda o: abs(o[7]))))
print(f"{'cell':<26}{'printed':>9}{'half-units':>12}{'deficit':>11}{'1e-3 band':>11}")
for o in M["_miss"]:
    key = f"r2_miss_t{o[0]}_B{o[1]}_{o[2]}{o[3]}"
    print(f"Table {o[0]} B = {o[1]:<3} {o[2]:>4}({o[3]})   {o[6]:>9}{M[key + '_hu']:12.2f}"
          f"{M[key + '_deficit']:11.2e}{M[key + '_band']:11.3g}")
dg = M["_dagger"]
_bd = [d for d in dg if d[2] == "B0" and d[3] == 1 and np.isfinite(d[4])]
_lim = 0.1 * 4 / (1 + 0.1 * 4)                    # adiabatic value eps B/(1 + eps B) at B = 4
_s_bd = t_sens(4.0, _bd[0][4], 0.1)[1][1] if _bd else float("nan")
say("The four sensitivity cells printed \"‡ No runaway for any ψ\": the paper says that at small $B$ and "
    "$\\varepsilon^{-1}$ the maximum of the sensitivity over $\\psi$ \"may even disappear\", which it reads "
    "as non-sensitive behaviour for all $\\psi$ (p. 98). On $\\psi \\in [0.05, 10^4]$ the largest value of the "
    "objective is an interior maximum in <<k:d>> of 4 (<<lst>>). The count depends on the window: Table 2 "
    "$B$ = 3 $\\psi^o$(2) has a local maximum at $\\psi$ = <<l:.2f>>, lower than the value at $\\psi$ = 0.05, so "
    "it does not count here; a window starting at 0.1 finds it, and then <<k3:d>> of 4 have an interior "
    "maximum. The maximum of Table 3 $B$ = 4 $B^o$(1) is <<rel:.2%>> above the adiabatic value "
    "$\\varepsilon B/(1 + \\varepsilon B)$ = <<lim:.6f>> of large $\\psi$.",
    k=M["r2_dagger_n_interior"], l=M["r2_dagger_t2_B3_psi02_local"],
    k3=M["r2_dagger_n_interior"] + int(np.isfinite(M["r2_dagger_t2_B3_psi02_local"])),
    rel=_s_bd / _lim - 1, lim=_lim,
    lst="; ".join(f"Table {t} B = {B} {p}({c}) at psi = {x:.4g}" if np.isfinite(x) else
                  f"Table {t} B = {B} {p}({c}) none" for t, B, p, c, x in dg))

# %% [markdown]
# ### R3: Adler-Enig, the 1982 criterion

# %%
say("**The 1982 case** ($\\gamma$ = 20, $\\beta$ = 20, $n$ = 1): $\\alpha_c$ = <<a0:.6f>>, <<a1:.6f>> and "
    "<<am:.6f>> for $\\theta^i$ = 0, 1, -1, at <<h0:.2f>>, <<h1:.2f>> and <<hm:.2f>> half-units of the printed "
    "14.31, 12.49 and 14.82 (Figs. 4 to 6). For the tangent isocline of Fig. 1b the slope is $\\theta_x$ = <<tx:.5f>>, "
    "<<htx:.2f>> half-units from the printed 4.55. The computed $\\theta_+$ is <<tp:.4f>> (<<htp:.2f>> half-units from 358.9). "
    "At $\\alpha$ = 13 the hot spot is $\\theta^*$ = <<t0:.4f>> ($\\theta^i$ = 0), <<t1:.4f>> (1) and <<tm:.4f>> "
    "(-1): raising $\\theta^i$ by one multiplies it by <<fa:.3f>> and adds <<inc:.3f>>; the paper says \"by a "
    "factor greater than four\" (1982, p. 711), true of the increase, not of the factor. Lowering it by one "
    "takes off <<dec:.3f>> (\"only about 0.25\").",
    a0=M["P82_alphac_thi0"], a1=M["P82_alphac_thip1"], am=M["P82_alphac_thim1"],
    h0=M["r3_hu_alphac_thi0"], h1=M["r3_hu_alphac_thip1"], hm=M["r3_hu_alphac_thim1"],
    tx=M["P82_thetax"], htx=M["P82_thetax_halfunits_455"], tp=M["P82_theta_plus"], htp=M["r3_hu_thetaplus"],
    t0=M["P82_thetastar_a13_thi0"], t1=M["P82_thetastar_a13_thip1"], tm=M["P82_thetastar_a13_thim1"],
    fa=M["r3_p711_factor"], inc=M["r3_p711_increase"], dec=M["r3_p711_decrease"])
off = sorted(k for k in M if k.startswith("r3_ae_hu_t"))
say("**Column (3) of Tables 2 and 3**: <<w:d>> of <<n:d>> numeric cells within one half-unit; off: "
    "<<lst>>. The <<nd:d>> dagger cells are inside the no-runaway regions (35a), (35b), where the "
    "construction has no root.", w=M["r3_ae_n_within"], n=M["r3_ae_n_numeric"], nd=M["r3_ae_n_dagger_match"],
    lst="; ".join(f"Table {k[10]} B = {k.split('_B')[1]} at {M[k]:.2f} half-units" for k in off))
fig, ax = plt.subplots(figsize=(6.5, 4))
for tab, (eps, Bs) in ROWS.items():
    Bv = [B for B in Bs if np.isfinite(M["_ae"][(tab, B)])]
    lo_ = [np.nanmin(M["_rows"][(tab, B)]["crit"]) for B in Bs]
    hi_ = [np.nanmax(M["_rows"][(tab, B)]["crit"]) for B in Bs]
    ax.fill_between(Bs, lo_, hi_, alpha=0.3, label=f"ten columns, eps = {eps:g}")
    ax.plot(Bv, [M["_ae"][(tab, B)] for B in Bv], "o-", label=f"Adler-Enig, eps = {eps:g}")
ax.set(xscale="log", yscale="log", xlabel="B", ylabel="psi_c")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
say("The generalised $\\psi_c$ lies above the Adler-Enig value by <<a:.2%>> to <<b:.2%>> at $\\varepsilon$ = 0.1, "
    "$B$ = 20; <<c:.2%>> to <<d:.2%>> at $B$ = 30; <<e:.2%>> to <<f:.2%>> at $B$ = 40; <<g:.3%>> to <<h:.3%>> at "
    "$B$ = 50. At $\\varepsilon$ = 0: <<i:.2%>> to <<j:.2%>> at $B$ = 10, <<k:.4%>> to <<l:.4%>> at $B$ = 20, "
    "<<m:.4%>> to <<n:.4%>> at $B$ = 30. At F4 ($\\varepsilon$ = 0.05, $B$ = 20): <<o:.2%>> to <<p:.2%>>.",
    a=M["r3_gap_eps0p1_B20_min"], b=M["r3_gap_eps0p1_B20_max"], c=M["r3_gap_eps0p1_B30_min"],
    d=M["r3_gap_eps0p1_B30_max"], e=M["r3_gap_eps0p1_B40_min"], f=M["r3_gap_eps0p1_B40_max"],
    g=M["r3_gap_eps0p1_B50_min"], h=M["r3_gap_eps0p1_B50_max"], i=M["r3_gap_eps0_B10_min"],
    j=M["r3_gap_eps0_B10_max"], k=M["r3_gap_eps0_B20_min"], l=M["r3_gap_eps0_B20_max"],
    m=M["r3_gap_eps0_B30_min"], n=M["r3_gap_eps0_B30_max"], o=M["r3_gap_eps0p05_B20_min"],
    p=M["r3_gap_eps0p05_B20_max"])
_sm, _below, _tot = [], 0, 0
for _tab, _B in ((2, 5), (2, 7), (3, 7), (3, 10)):
    _eps = ROWS[_tab][0]
    _c = M["_rows"][(_tab, _B)]["crit"][:5]
    _ae = M["_ae"][(_tab, _B)]
    _nb = int(np.sum(_c < _ae))
    _below, _tot = _below + _nb, _tot + 5
    _sm.append(f"$\\varepsilon$ = {_eps:g}, $B$ = {_B}: Adler-Enig {_ae:.3g}, criterion (1) {_c.min():.3g} to "
               f"{_c.max():.3g}, below it for {_nb} of 5 inputs")
say("At smaller $B$ the order changes. " + "; ".join(_sm) + ". The Adler-Enig value lies above <<nb:d>> of the "
    "<<nt:d>> critical values of criterion (1) in these four rows, so at small $B$ it lies above the smallest "
    "critical value of criterion (1): a tube designed just below it can already be past the critical value for one or more "
    "inputs. The five values differ there, so no single boundary exists.", nb=_below, nt=_tot)

# %% [markdown]
# ### R4: how parameter-free is the boundary?

# %%
fig, ax = plt.subplots(figsize=(6.5, 4))
for eps in (0.0, 0.05, 0.1):
    pts = sorted((k[0], v) for k, v in SPREAD_MEMO.items() if k[1] == eps and k[2] == RATE
                 and k[3] == 1.0 and k[4] == 0.0)
    ax.loglog([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"eps = {eps:g}")
for t_ in (1e-2, 1e-3):
    ax.axhline(t_, color="gray", lw=0.8, ls="--")
ax.set(xlabel="B", ylabel="(max - min)/mean of criterion (1) over five phi")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
_sp2 = []                                 # criterion (2) spread at the criterion (1) 1 % thresholds
for _eps, _en in ((0.0, "eps0"), (0.05, "eps0p05"), (0.1, "eps0p1")):
    _c2 = crit_row(M[f"r4_B_spread_1pct_{_en}"], _eps, window=WINDOW, cols=range(5, 10),
                   find_roots=find_roots, n_scan=24, rtol=1e-11)["crit"][5:10]
    _sp2.append((np.max(_c2) - np.min(_c2)) / np.mean(_c2))
say("For $n$ = 1 and $\\theta^i$ = 0, the spread (largest minus smallest critical value, over the mean) of criterion (1) over the five $\\phi$ crosses 1 % at "
    "$B$ = <<a1:.3f>> ($\\varepsilon$ = 0), <<b1:.3f>> (0.05) and <<c1:.3f>> (0.1), and 0.1 % at $B$ = "
    "<<a2:.3f>>, <<b2:.3f>> and <<c2:.3f>>, with one root found per tolerance in each search bracket ($B$ = <<r0a:g>> to <<r0b:g>> at $\\varepsilon$ = 0, <<r1a:g>> to <<r1b:g>> at 0.05, <<r2a:g>> to <<r2b:g>> at 0.1). At T it is <<sT:.2%>> (<<sT10:.2%>> over "
    "all ten columns), at F4 <<sF:.3%>>. For $B$ = 20, $\\varepsilon$ = 0.05 the paper says that the curves \"indicate the same value for $\\psi_c$ (up to three significant figures)\" (p. 97); for its general claim it gives no tolerance. It says that for \"even moderate values of B and ε^-1\" the values are \"virtually indistinguishable\" (p. 99), that a region common to all inputs exists only where the maximum is very sharp (p. 100), that the maximum is very sharp for B > 7 and ε < 0.1 (p. 98), and that for B < 7 and ε > 0.1 intrinsic criteria \"are not reliable\" (pp. 100-101). Inside the range $B$ > 7 and $\\varepsilon$ < 0.1 the inputs can still differ: at $B$ = 8 the spread is <<s80:.2%>> at $\\varepsilon$ = 0 and <<s85:.2%>> at $\\varepsilon$ = 0.05. "
    "The 1 % holds for the normalised criterion (1) only: at those three $B$ the unnormalised criterion (2) "
    "spreads by <<u0:.2%>>, <<u1:.2%>> and <<u2:.2%>> (same definition). "
    "The printed criterion (1) values in Table 3 show "
    "a spread at the test condition ($B$ = 20, $\\varepsilon$ = 0.1). The computed spread is <<sT:.4%>>. At T, "
    "the $\\psi^o$ critical value moves by <<eb:.1e>> relative when the ODE tolerance, difference step and "
    "root tolerance change together, and the tube route agrees within <<gp:.2f>> error estimates. The 1 % $B$ "
    "crossing at $\\varepsilon$ = 0.1 moves by <<bb:.1e>> relative under the root-tolerance change. At the "
    "printed values in the R2 misses the objective deficit is at most <<dm:.1e>>.",
    a1=M["r4_B_spread_1pct_eps0"], b1=M["r4_B_spread_1pct_eps0p05"], c1=M["r4_B_spread_1pct_eps0p1"],
    a2=M["r4_B_spread_01pct_eps0"], b2=M["r4_B_spread_01pct_eps0p05"], c2=M["r4_B_spread_01pct_eps0p1"],
    sT=M["r4_spread_T"], sT10=M["r4_spread10_T"], sF=M["r4_spread_F4"],
    eb=M["r5_psic_budget"], gp=M["r5_psic_extrap_gap_over_err"], bb=M["r4_B_root_budget"],
    dm=M["r2_miss_deficit_max"], s80=M["r4_spread_B8_eps0"], r0a=SPREAD_RANGE[0.0][0], r0b=SPREAD_RANGE[0.0][1], r1a=SPREAD_RANGE[0.05][0], r1b=SPREAD_RANGE[0.05][1], r2a=SPREAD_RANGE[0.1][0], r2b=SPREAD_RANGE[0.1][1], s85=M["r4_spread_B8_eps0p05"], u0=_sp2[0], u1=_sp2[1], u2=_sp2[2])
_B02 = (60.0, 80.0)                      # the paper's Fig. 5 is at eps = 0.2; crit_row returns nan there at B = 30 and 40, so 60 and 80 are used
_s02 = [spread(_b, 0.2) for _b in _B02]
display(Markdown(f"At $\\varepsilon$ = 0.2 (the value of the paper's Fig. 5, which ends at $B$ = 40) the spread of "
                 f"criterion (1) is still {_s02[0]:.1%} at $B$ = {_B02[0]:g} and {_s02[1]:.1%} at $B$ = {_B02[1]:g}. "
                 f"At $B$ = 30 and 40 no spread is given: the largest $|S^*_{{B^o}}|$ in the $\\psi$ window lies at "
                 f"its upper end."))
_lst4 = []
for _lab, _B, _p, _x, _nm in M["_t4_found"]:
    _i = PHI.index(_p)
    _s4, _S4, _h4 = t_sens(float(_B), _x, T4_ROWS[_lab])
    _lst4.append(f"{_p}({_lab}) at $B$ = {_B}: $\\psi$ = {_x:.3g}, $S^*$ = {_S4[_i]:.3g}, $\\theta^*$ = {_h4['theta']:.2f}, "
                 f"{_nm} local maximum")
_lst4 = "; ".join(_lst4)
_oth = [M["_t4"][(_l, _B)][0][j] for _l, _B, _p, _x, _nm in M["_t4_found"] for j in range(5)
        if PHI[j] != _p and cell(C0, 4, _B, PHI[j], _l) != "none" and np.isfinite(M["_t4"][(_l, _B)][0][j])]
_miss4 = "; ".join(f"{_p} at $B$ = {_B}, $\\varepsilon$ = {T4_ROWS[_l]:g} ({_h:+.2f} half-units)"
                    for _l, _B, _p, _h in M["_t4_miss"])
say("**Table 4** (maximum over $B$ at fixed $\\psi$, read at $T^i$ = 1): <<w:d>> of <<n:d>> numeric cells within "
    "one half-unit. The misses are <<miss4>>. For the <<nt:d>> cells printed \"No solution\" the search finds one $\\psi$ in each at which $S^*$ has a weak local maximum over $B$, far from the critical $\\psi$ of the other inputs in its row (<<lo4:.2g>> to <<hi4:.2g>>): <<lst4>>. The maxima are weak (small $S^*$ or a small hot spot $\\theta^*$), so these are not runaway points. Table 4's $\\psi^o$ column and the "
    "$B^o$ criterion (1) columns of Tables 2 and 3 share the mixed-partial stationarity condition; the selected model peaks agree to <<g:.0e>> at F4. At $B$ = 7 the model gives "
    "<<v:.5f>>, <<h4:.2f>> half-units from Table 4's 3.85 and <<h3:.2f>> from Table 3's 3.84.",
    w=M["r4_t4_n_within"], n=M["r4_t4_n_numeric"], nd=M["r4_t4_n_dagger_match"], nt=M["r4_t4_n_dagger"], lst4=_lst4, miss4=_miss4, lo4=min(_oth), hi4=max(_oth), g=max(M["r4_e16_gap"], 1e-12),
    v=M["r4_t4_B7_psi0"], h4=M["r4_t4_B7_hu_t4"], h3=M["r4_t4_B7_hu_t3"])
say("**Large B** (Adler-Enig route, $n$ = 1): against eq. 11 with the printed 2.946 gives relative "
    "residuals of <<r1:.3%>>, <<r2:.3%>>, <<r3:.3%>> at $B$ = 100, 1000, 10000 ($\\varepsilon$ = 0) and <<q1:.3%>>, "
    "<<q2:.3%>>, <<q3:.3%>> ($\\varepsilon$ = 0.1). From $B$ = 1000 to 10000 their magnitudes decrease by factors "
    "of $10^{<<s1:.3f>>}$ and $10^{<<s2:.3f>>}$, faster over that decade than the $B^{-2/3}$ term in eq. 11. The limits are $e^{-1}$ = <<l1:.6f>> and $\\theta_M/h(\\theta_M)$ at $\\varepsilon$ = 0.1 = <<l2:.6f>>. The "
    "constant 2.946 is <<ha:.2f>> half-units from $2^{1/3}|a_1|$ = <<ai:.6f>> ($a_1$ the first zero of Ai; an "
    "identification of this page, not stated in the paper).",
    r1=M["r4_aelim_res_eps0_B100"], r2=M["r4_aelim_res_eps0_B1000"], r3=M["r4_aelim_res_eps0_B10000"],
    q1=M["r4_aelim_res_eps0p1_B100"], q2=M["r4_aelim_res_eps0p1_B1000"], q3=M["r4_aelim_res_eps0p1_B10000"],
    s1=-M["r4_aelim_slope_eps0"], s2=-M["r4_aelim_slope_eps0p1"], l1=M["r4_semenov_limit_eps0"],
    l2=M["r4_semenov_limit_eps0p1"], ha=M["r4_hu_airy"], ai=M["airy_2946"])
say("**Beyond the printed numbers**, this page computes the spread over the five $\\phi$ at "
    "$\\varepsilon$ = 0.05, $B$ = 20 as <<a:.3%>> for $n$ = 0.5, <<b:.3%>> for $n$ = 2, <<c:.3%>> for "
    "$\\theta^i$ = 1 and <<d:.3%>> for $\\theta^i$ = -1, against <<e:.3%>> at $n$ = 1, $\\theta^i$ = 0. The "
    "paper states that its conclusions hold \"for a wide range of values of the reaction order, n, as well "
    "as the initial temperature\" (p. 100).",
    a=M["r4_ext_spread_n0p5"], b=M["r4_ext_spread_n2"], c=M["r4_ext_spread_thip1"],
    d=M["r4_ext_spread_thim1"], e=M["r4_spread_F4"])

# %% [markdown]
# ### R5: the pymrm tube

# %%
pc_, Tc_ = M["_cont"]
plt.figure(figsize=(5.5, 3.6))
plt.plot(pc_, Tc_, "o-", ms=3)
plt.axvline(M["T_psic_S_psi0"], color="k", lw=0.8, ls=":")
plt.xlabel("psi")
plt.ylabel("T* (pymrm tube, 4000 cells)")
plt.title("continuation along psi at T (B = 20, eps = 0.1)")
plt.tight_layout()
plt.show()
lt, ls_, lp = M["_theta_ladder"], M["_s_psi0_ladder"], M["_psic_ladder"]
say("At T the tube gives $\\theta^*$ = <<t:.6f>> on 32000 cells, extrapolated <<te:.8f>> against the march's "
    "<<tr:.8f>> (<<gt:.2f>> error estimates); $s^*_{\\psi^o}$ extrapolated <<se:.6f>> against <<sr:.6f>> "
    "(<<gs:.2f>> error estimates). $\\psi_c$ of the $\\psi^o$ column on the tube, extrapolated on 2000 to "
    "16000 cells: <<pe:.6f>> against <<pref:.6f>> (<<gp:.2f>> error estimates). Along the continuation, a 1 % "
    "step of $\\psi$ across $\\psi_c$ moves $T^*$ by <<dT:.4f>> on the tube and <<dTo:.4f>> by the march "
    "(<<dK:.0f>> K at an ambient of 600 K, for scale only).",
    t=lt["values"][-1], te=lt["extrapolated"], tr=M["T_thetastar"], gt=M["r5_theta_extrap_gap_over_err"],
    se=ls_["extrapolated"], sr=M["T_s_psi0"], gs=M["r5_s_psi0_extrap_gap_over_err"], pe=M["r5_psic_extrap"],
    gp=M["r5_psic_extrap_gap_over_err"], pref=M["T_psic_S_psi0"], dT=M["r5_dTstar_1pct_tube"],
    dTo=M["r5_dTstar_1pct_ode"], dK=600 * M["r5_dTstar_1pct_ode"])

# %% [markdown]
# ## Validation
#
# V1, V2 and V4 use no printed number. Some check values in V5 contain one; the next
# cell counts and names them.

# %%
_printed_in = {"eq7_B1000": pr(C0, "eq7_const"), "F4_Bc_psi0_at_0p616": pr(C0, "fig7_psi"),
               "P82_thetax_halfunits_455": pr(C0, "f1b_thetax")}
display(Markdown(f"{len(_printed_in)} of the {len(CV)} check values in V5 contain a printed number: "
                 + ", ".join(f"`{k}` ({v})" for k, v in _printed_in.items()) + "."))

# %%
hB, gB = M["_fd_B"]
say("**V1 three routes.** At T the theta-form march with the chain rule, the paper's forward equations "
    "(eq. 16, Table 1) and its adjoint (eqs. 30 to 33, one march for all five) agree to <<f:.0e>> and "
    "<<a:.0e>> (relative, largest over the five $s^*$). Central differences of $\\theta^*$ give observed orders "
    "of <<o1:.3f>> to <<o2:.3f>> in $B$ and <<o3:.3f>> to <<o4:.3f>> in $\\psi$ (theory 2, relative steps 0.01 "
    "to 0.00125). Over relative steps 1e-1 to 1e-8, the smallest observed relative gaps are <<fb:.0e>> in $B$ "
    "and <<fp:.0e>> in $\\psi$. The nominal integrator scale $10^{-12}|\\theta^*|/h$ exceeds the round-off "
    "scale $\\epsilon_{mach}|\\theta^*|/h$ (<<em:.0e>> at $h$ = 1).",
    f=max(M["v1_forward_gap"], 1e-16), a=max(M["v1_adjoint_gap"], 1e-16), o1=M["v1_fd_order_B_min"],
    o2=M["v1_fd_order_B_max"], o3=M["v1_fd_order_psi_min"], o4=M["v1_fd_order_psi_max"],
    fb=M["v1_fd_floor_B"], fp=M["v1_fd_floor_psi"], em=M["_eps_mach_companion"])
say("**V2 Adler-Enig.** The 1982 back-integration and the direct criterion (largest $\\theta''$ before the hot "
    "spot equal to zero) agree to <<g:.0e>> at T. At $\\beta = 10^{-9}$ and $\\varepsilon$ = 0.1 the "
    "construction is within <<b:.0e>> of the bound in (35b). The quartic (eqs. 17, 18) agrees with eq. 12 to "
    "<<q1:.0e>> at $n$ = 1, $\\gamma$ = 20, and with the direct inflexion temperature at criticality to <<q2:.0e>> "
    "at $n$ = 2, $\\gamma$ = 20 (a flat maximum of $\\theta''$). For $n$ = 2, $\\gamma = 10^7$, its root agrees "
    "with the limiting $1 + \\sqrt{2}$ to <<qi:.0e>>.",
    g=max(M["v2_ae_two_routes_gap"], 1e-16), b=M["v2_eq35b_gap"], q1=max(M["v2_quartic_n1_gap"], 1e-16),
    qi=M["v2_quartic_inf_gap"], q2=M["v2_quartic_n2_gap"])
say("**V4 grid ladder** (2000 to 32000 cells, fixed domain of three hot-spot lengths): observed orders of "
    "$\\theta^*$ <<a:.3f>> to <<b:.3f>>, of $s^*_{\\psi^o}$ <<c:.3f>> to <<d:.3f>> (three finest), of the tube's "
    "$\\psi_c$ <<e:.3f>> to <<f:.3f>> (theory 1). Discrete forward and adjoint sensitivities agree to <<fa:.0e>>. "
    "A second ordering with a tighter Newton tolerance moves $\\theta^*$ and $s^*_{\\psi^o}$ on the finest grid by "
    "at most <<cp:.1e>> of the finest difference.", a=M["v4_order_theta_min"], b=M["v4_order_theta_max"], c=M["v4_order_s_psi0_min"],
    d=M["v4_order_s_psi0_max"], e=M["v4_order_psic_min"], f=M["v4_order_psic_max"],
    fa=max(M["v4_fwd_adj_gap"], 1e-16), cp=max(M["v4_companion_over_finest"], 1e-16))
say("**V5 check values.** <<n:d>> values from a second route agree, each inside its own tolerance.", n=len(DEV))

# %% [markdown]
# ### The claims

# %%
RTOL = 1e-6
STRUCTURAL = {
    "P82_theta_minus": "eq. 6, a closed form", "P82_theta_plus": "eq. 6, a closed form",
    "eq35b_eps0p1": "(35b), a closed form", "airy_2946": "2^(1/3)|a1|, a special-function constant",
    "eq10_thetaM_eps0p1": "eq. 10, a closed form", "semenov_psic_n0_eps0p1": "theta_M/h(theta_M), a closed form",
    "quartic_thetabar_n2_g20": "root of the printed quartic (eqs. 17, 18)",
    "r4_semenov_limit_eps0": "e^-1", "r4_semenov_limit_eps0p1": "theta_M/h(theta_M) at eps = 0.1",
    "r2_t2_n_numeric": "printed numeric cells", "r2_t3_n_numeric": "printed numeric cells",
    "r2_t2_n_Bge20": "count of printed numeric cells at B >= 20", "r2_t3_n_Bge20": "count of printed numeric cells at B >= 20",
    "r3_ae_n_numeric": "printed numeric cells", "r4_t4_n_numeric": "printed numeric cells",
    "r1_e16_Bc_gap": "equal mixed partials of ln T* in ln B and ln psi",
    "v2_quartic_n1_gap": "the n = 1 quartic factors to eq. 12",
    "v2_quartic_inf_gap": "the gamma -> inf quartic is theta^2 - 2 theta - (n - 1)",
    "v4_fwd_adj_gap": "forward and adjoint use the same factors: (J^-1 P)^T g = P^T (J^-T g)",
    "eq7_B1000": None,
}
STRUCTURAL.pop("eq7_B1000")
BOUNDS = {
    "v1_forward_gap": (None, 1e-8, "tolerance", "eq. 16 route against the theta-form march (rtol 1e-12)"),
    "v1_adjoint_gap": (None, 1e-8, "tolerance", "adjoint eqs. 30 to 33 against the theta-form march"),
    "v1_fd_floor_B": (None, 1e-6, "tolerance", "integrator floor 1e-12 |theta*|/h at the best step"),
    "v1_fd_floor_psi": (None, 1e-6, "tolerance", "integrator floor 1e-12 |theta*|/h at the best step"),
    "r1_e16_Bc_gap": (None, 1e-7, "identity", STRUCTURAL["r1_e16_Bc_gap"]),
    "r4_e16_gap": (None, 1e-6, "identity", "Table 4 psi0 column = Tables 2, 3 B0 column (1), the mixed-partial identity"),
    "v2_ae_two_routes_gap": (None, 1e-7, "tolerance", "1982 construction against the direct criterion, agreement fixed before the run"),
    "v2_eq35b_gap": (None, 1e-6, "theory", "beta -> 0 limit, deviation O(beta) at beta = 1e-9"),
    "v2_quartic_n1_gap": (None, 1e-12, "identity", STRUCTURAL["v2_quartic_n1_gap"]),
    "v2_quartic_inf_gap": (None, 1e-5, "theory", STRUCTURAL["v2_quartic_inf_gap"] + "; O(1/gamma)"),
    "v2_quartic_n2_gap": (None, 1e-4, "tolerance", "flat maximum of theta'' located to its noise"),
    "v4_fwd_adj_gap": (None, 1e-10, "identity", STRUCTURAL["v4_fwd_adj_gap"]),
    "v4_companion_over_finest": (None, 1e-2, "chosen", "chosen before the run: 100-fold margin under the finest difference"),
    "r5_psic_budget": (None, 1e-9, "tolerance", "ODE rtol 1e-10, difference step 0.05 of psi_c, root xtol 1e-10 psi_c, all at once"),
    "r4_B_root_budget": (None, 1e-6, "tolerance", "B threshold at the page's root tolerance against 1e-9"),
    "r5_theta_extrap_gap_over_err": (None, 10.0, "chosen", "stop rule fixed before the run: within ten error estimates"),
    "r5_s_psi0_extrap_gap_over_err": (None, 10.0, "chosen", "stop rule fixed before the run: within ten error estimates"),
    "r5_psic_extrap_gap_over_err": (None, 10.0, "chosen", "stop rule fixed before the run: within ten error estimates"),
}
for k in ("v1_fd_order_B", "v1_fd_order_psi"):
    for e in ("min", "max"):
        BOUNDS[f"{k}_{e}"] = (1.8, 2.2, "theory", "central difference: 2")
for k in ("theta", "s_psi0", "psic"):
    for e in ("min", "max"):
        BOUNDS[f"v4_order_{k}_{e}"] = (0.8, 1.2, "theory", "first-order upwind: 1")
COUNT_MARGIN = 1e-3
LOOSE = ("_deficit", "_band", "r4_B_spread", "r4_spread", "r4_ext_spread", "r5_psic_extrap", "v4_", "r4_t4_dag")
SKIP = {"T_zbar_AE", "r5_zeta_end", "E0_psic_S_psi0", "E0_psic_a_psi0", "E0_psic_S_B0"}


def register(M):
    """Register every reported number with its kind."""
    for name, v in M.items():
        if name.startswith("_") or name.endswith("__margin") or name in SKIP:
            continue
        if name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, structural=name in STRUCTURAL, note=note)
        elif name + "__margin" in M:
            claims.exact(name, v, margin=M[name + "__margin"], min_margin=COUNT_MARGIN)
        elif isinstance(v, (int, np.integer)):
            claims.exact(name, v, structural=name in STRUCTURAL, note=STRUCTURAL.get(name))
        else:
            rt = 1e-4 if any(s_ in name for s_ in LOOSE) else RTOL
            claims.value(name, v, rtol=rt, note=("structural: " + STRUCTURAL[name]) if name in STRUCTURAL else None)
            if name in STRUCTURAL:
                claims.metrics[name]["structural"] = True


register(M)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# Every non-structural number registered above has a row that moves it. Each row injects
# one defect through `Cfg` (a reading of the paper, a printed entry, a solver or grid
# setting) and reruns the parts of the study the defect reaches; the claims it fails are
# counted. Only finite values are recorded. One break row maximises the signed
# sensitivities at T. The search returns no interior critical value for the four
# $\varepsilon$ and $n$ objectives, and those cells record the failure itself (refresh
# checklist rule 11).

# %%
def shift_printed(cfg):
    """Every printed number one unit up in its last digit (a misread table)."""
    def up(s_):
        try:
            d = Decimal(s_)
        except Exception:
            return s_
        return str(d + Decimal(1).scaleb(d.as_tuple().exponent))
    tb, prd = cfg.tb.copy(), cfg.pr.copy()
    tb["value"] = [v if v == "none" else up(v) for v in tb["value"]]
    prd["printed"] = [up(v) for v in prd["printed"]]
    return replace(cfg, tb=tb, pr=prd)


def dagger_as_number(cfg):
    """Read the dagger of Table 3 column (3) at B = 4 and the four of Table 4 as numbers."""
    tb = cfg.tb.copy()
    for t, B, p, c, v in ((3, 4, "AE", "3", "10.5"), (4, 7, "B0", "a", "3.85"), (4, 7, "B0", "b", "1.22"),
                          (4, 10, "B0", "a", "1.57"), (4, 7, "eps", "a", "3.85")):
        m = (tb.table == str(t)) & (tb.B == str(B)) & (tb.phi == p) & (tb.criterion == c)
        tb.loc[m, "value"] = v
    return replace(cfg, tb=tb)


def part_comp(cfg, M):
    """The round-off companion alone, against the base ladder."""
    lt = np.array([BASE["_theta_ladder"]["values"], BASE["_s_psi0_ladder"]["values"]])
    nz = C0.ladder0 * 16
    tb_ = GeneralTube(T_B, T_PSI * (1 + cfg.comp_dpsi), T_EPS, 1.0, 0.0, BASE["r5_zeta_end"], nz).solve(tol=1e-12)
    th2, _, adj2 = tb_.sensitivities(False, permc_spec="MMD_AT_PLUS_A")
    M["v4_companion_over_finest"] = float(np.max(np.abs(np.array([th2, adj2[1]]) - lt[:, -1])
                                                / np.abs(lt[:, -1] - lt[:, -2])))


BY_FAILURE = {"T_psic_S_eps", "T_psic_a_eps", "T_psic_S_n", "T_psic_a_n"}
SIGNED_ROW = "signed maximum for eps and n (reading of the maximum as signed)"
DEFECTS = [
    ("eq. 4 as printed, cooling (1/psi0)(T - 1)", replace(C0, rate=Rate(eq4_cool=1 / T_EPS)), ("T",)),
    ("S* normalised by theta*, not T*", replace(C0, rate=Rate(norm_theta=True)), ("T", "new", "t4dag")),
    ("eps derivative at fixed B, psi", replace(C0, rate=Rate(eps_fixed_bpsi=True)), ("T",)),
    ("march sensitivity sources F_B, F_psi misprinted", replace(C0, rate=Rate(fb_drop_one=True)), ("T",)),
    (SIGNED_ROW, replace(C0, rate=Rate(signed=True)), ("Trow",)),
    ("h = exp(theta) at eps > 0", replace(C0, rate=Rate(exp_only=True)), ("T", "Trow", "F4", "ae", "ext", "t4b7", "new")),
    ("theta_bar = 2 (gamma -> inf) in eq. 10 at finite gamma", replace(C0, ae_tb_inf=True), ("ae",)),
    ("e^-1 for e^-2 in eq. 15", replace(C0, ae_e2=1.0), ("ae",)),
    ("inflexion in the temperature-time plane", replace(C0, wrt_time=True), ("ae",)),
    ("Table 4 maximised over psi instead of B", replace(C0, t4_over="psi"), ("e16",)),
    ("tube hot spot as the largest cell value", replace(C0, largest_cell=True), ("tube",)),
    ("grid ladder 1.5 apart, labelled 2", replace(C0, ladder_ratio=1.5), ("tube",)),
    ("companion solve at psi 1e-6 high", replace(C0, comp_dpsi=1e-6), ("comp",)),
    ("every printed number one unit up in its last digit", shift_printed(C0), ("printed",)),
    ("flat-peak band at 1e-2, not 1e-3", replace(C0, band_level=1e-2), ("bands",)),
    ("spread thresholds read as 2 % and 0.2 %", replace(C0, spread_target=2.0), ("spread",)),
    ("double-dagger rows at order n = 1.05", replace(C0, n_dagger=1.05), ("dagger",)),
    ("double-dagger rows scanned to psi = 100 only", replace(C0, dagger_hi=100.0), ("dagger",)),
    ("double-dagger rows at inlet theta^i = 0.01, not 0", replace(C0, dagger_thi=0.01), ("dagger",)),
    ("double daggers read as numbers", dagger_as_number(C0), ("printed",)),
    ("tube inlet theta^i = 0.01, not 0", replace(C0, tube_thi=0.01), ("tube",)),
    ("Table 4 dagger rows scanned to psi = 0.1 only", replace(C0, t4_hi=0.1), ("t4dag",)),
    ("finite-difference steps 1.5 apart, labelled 2", replace(C0, fd_ratio=1.5), ("T",)),
    ("psi_c re-solved with ODE rtol 1e-6", replace(C0, bud_rtol=1e-6), ("budget",)),
    ("B thresholds with root tolerance 1e-2", replace(C0, bud_xtol_B=1e-2), ("budget",)),
]
CONTROLS = [("control: clean rerun of the cheap parts", C0, ("T", "comp"))]
claims.define_rows([r_ for r_, _, _ in CONTROLS + DEFECTS])


def study_b(cfg, parts):
    """The study for a break row, with the two parts only rows need."""
    Mb = study(cfg, tuple(p for p in parts if p in ALL or p == "printed"))
    if "comp" in parts:
        part_comp(cfg, Mb)
    if "e16" in parts:
        t4, _ = t4_row(F4_B, F4_EPS, cols=[0], rate=cfg.rate, find_roots=find_roots, n_scan=24, over=cfg.t4_over)
        Mb["r4_e16_gap"] = abs(t4[0] / BASE["_rowF4"]["crit"][1] - 1)
    if "t4dag" in parts:                  # the Table 4 rows that hold a double dagger
        t4 = dict(BASE["_t4"])
        for lab, B in (("a", 7), ("b", 7), ("a", 10)):
            t4[(lab, B)] = t4_row(B, T4_ROWS[lab], window=(WINDOW[0], cfg.t4_hi), rate=cfg.rate,
                                  find_roots=find_roots, n_scan=48)
        part_t4_printed(cfg, Mb, t4, strict=False)
    if "t4b7" in parts:
        Mb["r4_t4_B7_psi0"] = t4_row(7, 0.1, cols=[0], rate=cfg.rate, find_roots=find_roots, n_scan=48)[0][0]
    return Mb


BREAK, CRASH = [], set()
_tb = _time.time()
for row, c_, parts in CONTROLS + DEFECTS:
    try:
        with np.errstate(all="ignore"):
            Mb = study_b(c_, parts)
    except (ValueError, RuntimeError, np.linalg.LinAlgError, IndexError, KeyError) as e:
        print(f"{row}: {type(e).__name__}: {e}")
        Mb = {}
    for name in claims.metrics:
        if claims.metrics[name].get("structural"):
            continue
        x_ = Mb.get(name, None)
        if x_ is None:
            continue
        if row == SIGNED_ROW and name in BY_FAILURE:
            if not np.isfinite(x_):
                BREAK.append((row, name, claims.breaks(row, name, float("nan"), detects_by_failure=True)))
            continue
        if isinstance(x_, (float, np.floating)) and not np.isfinite(x_):
            continue                      # only finite values (rule 11)
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(name in Mb for name in claims.metrics):
        CRASH.add(row)

# %%
# The break table: one line per row, with the claims it fails.
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<56} {'claims failed':>13}")
for r_, cs in by_row.items():
    print(f"{r_[:56]:<56} {sum(cs):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_ and r_ not in CRASH}
print(f"rows that only crash: {', '.join(sorted(CRASH)) or 'none'}")
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught
               and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at "
      f"least one row; open: {', '.join(_open) or 'none'}")

print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCTURAL[k_]}")

# %% [markdown]
# ## What pymrm adds
#
# Not the tables: the sensitivity-based table values come from a SciPy march with sensitivity
# equations, which refines the narrow peaks at $\varepsilon$ = 0 and large $B$. The
# Adler-Enig column uses the 1982 back-integration. pymrm contributes the second route and the
# checks. `GeneralTube` is page `D2.1`'s reduced tube generalised to the Arrhenius factor,
# order $n$ and an inlet temperature (unit-velocity `construct_convflux_upwind`,
# `construct_div`, the source by `NumJac`, `pymrm.newton`), and it carries the adjoint method
# of the 1988 paper (which credits Cacuci, 1981) in discrete form: the converged Jacobian gives all five hot-spot sensitivities from
# one transposed solve, equal to the discrete forward route to round-off, and converging at
# first order to the march. `pymrm.continuation` follows the hot spot along $\psi$ through
# the sensitive region. `pymrm.checks.find_roots` locates bracketed roots for the
# sensitivity peaks, the Adler-Enig calculation at fixed $B$ and the spread crossings, and
# `pymrm.checks.observed_orders` gives the observed orders and extrapolations.

# %% [markdown]
# ## Reuse
#
# - `model.t_sens(B, psi, eps, n, thi)` returns $s^*$ and $S^*$ for the five inputs at one
#   state. At $\varepsilon$ = 0 the values of $S^*$ for $\psi^o$, $B^o$, $\varepsilon$ and $n$,
#   and of $s^*$ for $n$, are divided by $\varepsilon$. `model.crit_row(B, eps, find_roots=find_roots)` gives the
#   critical values of one table row; `nan` from `crit_row` means that the search
#   accepted no interior maximum. Either the objective is largest at an end of the window
#   ($\psi$ = 0.05 to $10^4$; a lower local maximum can exist), or the search failed at a very
#   narrow peak. The second case occurs at $\varepsilon$ = 0 for $B$ = 50, 60 and 100; the peak
#   lies there within $10^{-5}$ (relative) of the Adler-Enig value from `ae_psi_c`. `model.ae_psi_c(B, eps, find_roots=find_roots)` gives the Adler-Enig value ($n$ = 1),
#   with `from pymrm.checks import find_roots`; `nan` from `ae_psi_c` means that there is no
#   single critical value for $\psi$ between 0.2 and 50. It does not mean that the tube cannot
#   run away. Repeat the call with a larger `psi_hi`: $B$ = 6.7, $\varepsilon$ = 0.1 gives 100.9
#   with `psi_hi=5e4`. `model.ae_alpha_c(beta, eps)` is the single back-integration.
# - State which input the criterion was computed for, or give the measured spread over the
#   five inputs as in R4.
# - At small $B$ (here 5 and 7 at $\varepsilon$ = 0, 7 and 10 at $\varepsilon$ = 0.1) the Adler-Enig
#   $\psi$ lies above the smallest critical value of criterion (1) (R3): a tube designed just
#   below it can already be past the critical value for one or more inputs. The five values
#   differ there, so no single boundary exists. For low $B$ and $\varepsilon^{-1}$ the 1988 paper
#   advises to compute the normalised sensitivity to the input of interest directly (pp. 99, 101); `model.t_sens` does this.
# - `model.GeneralTube` implements its pointwise rate in `source`. `sensitivities` returns
#   $\theta^*$ and, by the forward and the adjoint route (one column of $\partial G/\partial p$
#   per parameter), $d\theta^*/dp$ for $p$ = ($B$, $\psi$, $\varepsilon$, $n$, $\theta^i$), each
#   with the other four fixed. `model.to_t` converts these to $s^*$ and $S^*$ for
#   ($\psi^o$, $B^o$, $T^i$, $\varepsilon$, $n$).
#   Above $\psi_c$ Newton can fail from the inlet state. Solve first below $\psi_c$ and raise
#   $\psi$ in small steps with `pymrm.continuation`, as in R5.
# - Related pages: `D2.1` (Barkelew's diagram), `D2.2` (Van Welsenaere and Froment's
#   criteria), `D2.4` (multiplicity), `C2.10`.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

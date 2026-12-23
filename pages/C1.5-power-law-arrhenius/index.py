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
# title: "Power-law + Arrhenius: what a baseline empirical fit determines"
# description: "Levenspiel's (1999) power-law and Arrhenius rate laws, fitted to the book's own printed tables, with Rawlings and Ekerdt's (2025) Example 9.1 as the source of the centring step and as a check. In separate fits of the order and of the activation energy, there is a reference concentration or temperature at which the log rate constant is uncorrelated with the slope, and its standard error there is smaller than that of the conventional log prefactor."
# categories: [sec:C, struct:S1, tier:T0, data:tier4]
# date: 2026-12-06
# ---
#
# # Power-law + Arrhenius: what a baseline empirical fit determines
#
# **Catalog ID:** `C1.5` · **Structures:** `S1` · **Tier:** T0
#
# **A fitted rate law is best reported with the rate constant at the reference concentration or temperature where its
# correlation with the slope (order or activation energy) vanishes; in four fits its logarithm then has a standard error
# 5.6 to 177 times smaller than that of the usual log prefactor.** For an unweighted Arrhenius line that point is the
# harmonic mean temperature; for the order in Levenspiel's (1999) Example 3.1 it is 5.9 mol/L, not the mean
# concentration. The factor depends on the design (177 comes from the growing times of watermelons, Problem 2.13, used
# only for their temperatures, which span a narrow range; two other lines on the page give 2.1 and 2.5) and, for the
# order, on the concentration unit. The step is not new: Rawlings and Ekerdt (2025) give it for the Arrhenius law, and
# for a least-squares line it is algebra. For Example 3.1 the fitted order is 1.46 with standard error 0.08, if the
# rate is a power law.
#
# The fitted law is $-r_A = k_0 e^{-E/RT} C_A^{\,n}$. Levenspiel (1999) fits the concentration dependence to a batch table graphically and
# states that the frequency factor $k_0$ "does not affect the temperature sensitivity".

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C1.5-power-law-arrhenius"  # equals the page directory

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
# Imports. pymrm contributes the finite-volume plug-flow model (construct_convflux_upwind, construct_div,
# newton, compute_boundary_values) and the order study (observed_orders, residual_check); every headline
# number comes from the closed forms and fits in closed_form.py (numpy and scipy) on the printed tables.
import math
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
from model import PlugFlow

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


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
# **Sources.** The catalogue gives no citation for C1.5. The page is read from two textbooks, from page images:
# O. Levenspiel, *Chemical Reaction Engineering*, 3rd ed., Wiley 1999 (Chapter 2, pp. 14-35: Table 2.1,
# Figure 2.2, findings 1 to 4, Example 2.3, Problems 2.11 and 2.13; Chapter 3, pp. 46-49 and 60-66: Examples 3.1
# and 3.2; pp. 72-74: Example 3.4), and, as the source of the centring step and as a check, J. B. Rawlings and J. G. Ekerdt, *Chemical
# Reactor Analysis and Design Fundamentals*, 2nd ed., Nob Hill 2025 (Eq. 5.37 and $k_0 = A T^B$, p. 204;
# Example 9.1 and Section 9.2.6, pp. 514-533; Example 9.4, pp. 537-538). Neither book is a paper that reports a measurement of a
# reaction: the page tests what the printed numbers can and cannot determine.
#
# **The book gives no source for the Example 3.1 batch points.** Example 3.1 prints seven batch points under "Reported data", and the book labels
# the same points "Reported experimental data, seven points" (p. 65), with no source given. The page calls
# them the book's example data and never says they were measured on a reaction. Problems 2.11 and 2.13 are
# the book's own problem tables (an ant running speed against temperature, a growing time against mean
# temperature): they enter as printed tables, never as kinetics, and the page says nothing about biology.
# Rawlings and Ekerdt's Example 9.1 is synthetic by their own account (the data are generated from the model).
#
# **What the books say, and the question.** Levenspiel fits the batch data graphically (order 1.4 in
# Example 3.1 and 1.43 from tangents in Example 3.2), rejects first and second order because their plots are not straight
# lines (p. 61), and gives the fitted values without uncertainty estimates. His finding 4 (p. 29) says
# that "the value of the frequency factor $k_0$ does not affect the temperature sensitivity". Rawlings and
# Ekerdt (pp. 518-519) call plus/minus limits on $\ln k_0$ and $E$ misleading, because they hide the strong
# correlation of the two, and show that referring the rate constant to a mean temperature reduces it. They also fit the
# order of batch concentration data by nonlinear least squares in Example 9.4 (pp. 537-538), with the charge as a third
# parameter and plus/minus limits on each; with the charge fitted, Example 3.1 gives an order of 1.47 with standard error
# 0.085. What do the
# printed numbers determine in a power-law + Arrhenius fit, and what do they leave open? The page's finding is one
# message: **in separate fits of the order (one concentration-time table) and of the activation energy (rate constants at
# several temperatures), there is a reference concentration or temperature at which the log rate constant is uncorrelated with the slope, and its standard error there is smaller than that of the conventional log prefactor.** No table here varies both concentration and temperature, so
# $k_0$, $E$ and $n$ are never fitted together. The inequality itself is least-squares algebra; the tables give its
# size, and the verdict rule fixed before the run is a correlation of at least 0.95 in magnitude and a ratio of at
# least three in each of the four designs (the numbers are in "What the numbers say"). In the unweighted Arrhenius
# fits with a common positive error variance, the intercept-slope correlation depends only on the abscissae and is
# invariant to rescaling that variance. The mechanistic rate forms of `C1.1` to `C1.3` (Langmuir-Hinshelwood,
# Eley-Rideal, Mars-van Krevelen) are not repeated here, and no comparison with them is made.

# %% [markdown]
# ## The published model
#
# | id | equation (Levenspiel pages; Rawlings and Ekerdt where named) | role on this page |
# |---|---|---|
# | E1 | $-r_A = k\,C_A^{\,n} = k_0 e^{-E/RT} C_A^{\,n}$ (Eq. 2, p. 14; Eqs. 34-35, p. 27) | the fitted law |
# | E3 | $\ln(k_2/k_1) = (E/R)(1/T_1 - 1/T_2)$; doubling rise $\Delta T_2 = \ln 2\,R\bar T^2/E$, exact for the geometric mean $\bar T$ | Table 2.1 |
# | E4 | $C_A^{1-n} - C_{A0}^{1-n} = (n-1)\,k\,t$ for $n\ne1$ (Eq. 29, p. 46), and $C_A = C_{A0}e^{-kt}$ at $n=1$ (from Eq. 28) | closed form for the batch concentration fits |
# | E5 | $t_F = (F^{1-n} - 1)\,C_{A0}^{1-n}/(k(n-1))$ (Eq. 33b, p. 49) | fractional-life route |
# | E6 | $k = k_0' T^m e^{-E/RT}$, $0 \le m \le 1$ (Eq. 36, p. 27); $k_0 = A T^B$, $-2 \le B \le 1$ (Rawlings and Ekerdt, text following Eq. 5.37, p. 204) | temperature in the prefactor |
# | E7 | $k_c = k_p (RT)^n$: $E_c = E_p + nRT_\mathrm{eff}$ (Example 3.4, pp. 73-74) | the same fact, with $m = n$ |
# | E8 | nonlinear least squares of E4 on $C_A(t)$; $\mathrm{cov} = s^2 (J^T J)^{-1}$, $s^2 = \mathrm{RSS}/(N-2)$ | the order and its uncertainty |
# | E10 | $\ln k = \ln k_0 - (E/R)(1/T)$ by linear least squares; centred at $1/T_c = \overline{1/T}$ | Arrhenius fits |
# | E11 | box half-side $\sqrt{\chi^2(2, 0.95)\,\sigma^2 [(X^TX)^{-1}]_{jj}}$, derived from the ellipse in Rawlings and Ekerdt Eqs. 9.10 and 9.12 | comparison with their printed "$\pm$" limits |
# | E14 | $\mathrm{d}(vC)/\mathrm{d}\tau + kC^n = 0$, upwind finite volumes | the pymrm model (backward Euler in $\tau$) |
#
# Units: $C$ in mol/L, $t$ in s, $k$ for order $n$ in L$^{n-1}$ mol$^{1-n}$ s$^{-1}$ (so $k$ at $n = 1$ is in s$^{-1}$
# and at $n = 2$ in L mol$^{-1}$ s$^{-1}$; in SI, $k_\mathrm{SI} = k \cdot 1000^{1-n}$), $E$ in J/mol
# (Rawlings and Ekerdt's $E$ is $E/R$ in K), $R = 8.314462618$ J/(mol K) unless a row says 8.314, the value
# Levenspiel's own arithmetic uses (Examples 2.3 and 3.4), and $T/\mathrm{K} = \theta/^\circ\mathrm{C} + 273.15$
# (Levenspiel uses +273 in Example 2.3; the effect is stated per row).

# %% [markdown]
# ## Parameters and assumptions
#
# - Test condition P (the finite-volume model's condition): Example 3.1's printed law, $n = 1.4$,
#   $k = 0.005$ L$^{0.4}$ mol$^{-0.4}$ s$^{-1}$, $C_{A0} = 10$ mol/L, $0 \le t \le 300$ s. The constant-volume batch
#   balance has the form of the plug-flow balance with $\tau = t$.
# - $C_{A0} = 10$ mol/L is taken as the charge (exact) in the fit: six readings, two parameters, four degrees
#   of freedom. The case where $C_{A0}$ is a rounded reading too (seven points, three parameters, still four
#   degrees of freedom) is reported beside it wherever a verdict depends on it.
# - The printed concentrations are integers. The page models rounding to the nearest integer as a uniform error of
#   half-width 0.5 mol/L and standard deviation $0.5/\sqrt{3}$ mol/L (its value is printed in R2). That, and nothing
#   else, is the "printed precision" below.
# - Every in-sample statistic is in-sample, the book's graphical answers included: agreement with them is
#   "consistent", never "confirmed". The only out-of-sample numbers are leave-one-out.
# - The joint F comparison and the temperature-effect t tests report their degrees of freedom. A book answer is "consistent" with a fit when the
#   joint statistic $Q < F(2, 4, 0.95)$. A temperature effect in Problems 2.11 and 2.13 is called decided when
#   the two-sided $p < 0.0027$ and the scatter is at least three times the printed-precision floor. A Table 2.1
#   or Rawlings and Ekerdt number is "reproduced" within one half-unit of its last printed digit.

# %% [markdown]
# ## The data
#
# Eight source CSVs, each with a `data/*.meta.yaml` sidecar, are loaded as strings. They contain Table 2.1 (computed by
# the book), the Example 3.1 batch points and fractional-life readings (read from its smoothed curve), the Example 3.2
# differential table, the Problems 2.11 and 2.13 tables, and one compilation of printed scalars per book. The numbers
# are facts transcribed from page images (no figure or page image is reproduced).
# No other page's data are used. What the page's own computation finds in them is listed in the cell after the baseline
# study.

# %%
def _rows(name):
    """A printed table as a list of dicts of strings."""
    return load_data(name, page=PAGE, dtype=str, keep_default_na=False).to_dict("records")


TAB = _rows("levenspiel-1999-table2-1.csv")
BATCH = _rows("levenspiel-1999-ex3-1-batch.csv")
FRAC = _rows("levenspiel-1999-ex3-1-fractional-life.csv")
DIFF = _rows("levenspiel-1999-ex3-2-differential.csv")
ANTS = _rows("levenspiel-1999-problem-2-11-ants.csv")
MELON = _rows("levenspiel-1999-problem-2-13-watermelon.csv")
PRINTED = {r["item"]: r["printed"] for r in _rows("levenspiel-1999-printed.csv")}
PRINTED_RE = {r["item"]: r["printed"] for r in _rows("rawlings-ekerdt-2025-printed.csv")}
CV = load_data("check_values.csv", page=PAGE).set_index("name")
DATASETS = ("levenspiel-1999-table2-1.csv", "levenspiel-1999-ex3-1-batch.csv",
            "levenspiel-1999-ex3-1-fractional-life.csv", "levenspiel-1999-ex3-2-differential.csv",
            "levenspiel-1999-problem-2-11-ants.csv", "levenspiel-1999-problem-2-13-watermelon.csv",
            "levenspiel-1999-printed.csv", "rawlings-ekerdt-2025-printed.csv")
for f_ in DATASETS:
    print(cite_data(load_meta(f_, page=PAGE)))
print(f"{len(TAB)} Table 2.1 cells; {len(BATCH)} batch points (t = 0 is the charge); "
      f"{len(ANTS)} ant rows; {len(MELON)} growing seasons; {len(CV)} check values")

# %% [markdown]
# ## PyMRM implementation
#
# `model.PlugFlow` is the finite-volume plug-flow model of the fitted law: unknowns $C$ at the cell centres of
# a uniform grid in $\tau$, shape `(n_tau, 1)` with the axis first. `construct_convflux_upwind` with the inlet
# Dirichlet and the outlet `{"outflow": True}` (outward normal; the physical equation is in the comment next to
# the `bc`), `construct_div` (`nu = 0`), `NumJac` with a `[-1, 0, 1]` stencil on the axis, one `newton` solve per
# grid with `success` checked and `residual_check` as the scale-free backward error. Operators are assembled
# once in `__init__`. The inlet and outlet face values are read with `compute_boundary_values` under the same
# `bc`, never from the cells.
#
# Upwind takes the face value from the upstream cell, so each cell solves $C_i + \Delta\tau\,k\,C_i^n = C_{i-1}$:
# **the model is backward Euler in the residence time**, order one, and a cell holds the value at its downstream
# face. The printed times (multiples of 20 s) are faces of every grid of the ladder $15 \times 2^k$ cells.
#
# **pymrm contributes the finite-volume model and its order study only.** It reproduces the closed form at
# order one and adds no result that the closed form lacks. Every headline number below is numpy and scipy on the
# printed tables (`closed_form.py`).

# %%
def _part_r1(cfg, M):
    cf.r1(TAB, PRINTED, cfg, M)


def _part_r2(cfg, M):
    cf.r2(BATCH, FRAC, DIFF, cfg, M)


def _part_r3(cfg, M):
    cf.r3(ANTS, MELON, PRINTED_RE, cfg, M)


def _part_r4(cfg, M):
    cf.r4(TAB, PRINTED, cfg, M)


def _part_p(cfg, M):
    """Condition P: closed form, the FV ladder, orders, round-off companion, and the fit through the discrete model."""
    cc = cf.rp_closed(cfg, M)
    k, order, tend = 0.005, 1.4, 300.0
    lad, last = [], None
    for nc in cf.LEVELS:
        m = PlugFlow(k, order, cfg.c0, tend, nc)
        lad.append(m.faces(m.solve(maxfev=cfg.maxfev, check=cfg.maxfev >= 40), cfg.fv_shift))
        last = m
    M["fv_backward_error"] = float(last.last_residual["backward_error"])
    rec = [cf.be_run(nc, math.log(k), order, cfg.c0) for nc in cf.LEVELS]
    M["fv_vs_recursion_gap"] = float(max(np.max(np.abs(f / r - 1.0)) for f, r in zip(lad, rec)))
    read = lambda f, nc, t: f[cf.face_index(t, nc, cfg, coarsest=cf.LEVELS[0])] if cfg.idx == "coarse" else (
        f[-1] if t == 300.0 else f[int(round(t / tend * nc))])
    cend = [read(f, nc, 300.0) for f, nc in zip(lad, cf.LEVELS)]
    c60 = [read(f, nc, 60.0) for f, nc in zip(lad, cf.LEVELS)]
    for nc, f in zip(cf.LEVELS, lad):
        if nc in (15, 60, 240):
            M[f"P_be_C_t300_n{nc}"] = read(f, nc, 300.0)
            M[f"P_be_C_t60_n{nc}"] = read(f, nc, 60.0)
    cf.rp_orders(cend, cfg, cc, M)
    for tag, vals, ref in (("t300", cend, cc[-1]), ("t60", c60, cc[2])):
        st = observed_orders(lambda n, v=vals: v[cf.LEVELS.index(n)], cf.LEVELS)
        o = np.array(st["orders"][-3:])
        M[f"fv_order_{tag}_min"], M[f"fv_order_{tag}_max"] = float(o.min()), float(o.max())
        M[f"fv_order_{tag}_finest"] = float(o[-1])
        M[f"fv_gap_over_err_{tag}"] = float(abs(st["extrapolated"] - ref) / st["error_estimate"])
        M[f"fv_{tag}_pairs_outside_window"] = int(np.sum((o < 0.95) | (o > 1.05)))
        M[f"fv_{tag}_pairs_total"] = int(len(o))
        M[f"fv_{tag}_pairs_outside_window__margin"] = float(np.min(np.minimum(np.abs(o - 0.95), np.abs(o - 1.05))) / 0.1)
        M[f"_orders_{tag}"] = np.array(st["orders"])
        M[f"_err_{tag}"] = np.abs(np.array(vals) - ref)
    # round-off companion at the finest level: another newton tolerance, column ordering and starting guess
    mc = PlugFlow(k, order, cfg.c0, tend, cf.LEVELS[-1], tol=1e-10, permc_spec="MMD_ATA")
    fc = mc.faces(mc.solve(maxfev=cfg.maxfev, check=cfg.maxfev >= 40, c_start=0.5 * cfg.c0), cfg.comp_shift)
    M["fv_companion_over_finest"] = float(np.max(np.abs(fc - lad[-1])) / abs(cend[-1] - cend[-2]))   # largest over all faces
    # V3: the fit of Example 3.1 through the discrete model (exact step sensitivities), and the FV model at its optimum
    t = np.array([float(r["t_s"]) for r in BATCH])[1:]
    c = np.array([float(r["C_A_mol_per_L"]) for r in BATCH])[1:]
    M["_t"], M["_c"] = t, c
    if "R2_nls_n" not in M:
        raise RuntimeError("V3 needs the closed-form fit of R2")
    cf.rp_befit(t, c, cfg, M)
    p60 = M["_befit_p60"]
    m60 = PlugFlow(math.exp(p60[0]), p60[1], cfg.c0, tend, 60)
    f60 = m60.faces(m60.solve(maxfev=cfg.maxfev, check=cfg.maxfev >= 40), cfg.fv_shift)
    ii = [cf.face_index(ti, 60, cfg) for ti in t]
    M["v3_fv_vs_recursion_gap"] = float(np.max(np.abs(f60[ii] / cf.be_run(60, p60[0], p60[1], cfg.c0)[ii] - 1.0)))


def _part_verdict(cfg, M):
    """The message per design, the order exclusions under both C_A0 cases, the temperature effects."""
    des = {"ex31": (M["R2_nls_rho_lnk_n_molL"], M["R2_nls_se_ratio_lnk_over_lnkref"], M["corr_centred_ex31"]),
           "re91": (M["R3_re91_rho_lnk0_E"], M["R3_re91_se_ratio_lnk0_over_lnkc"], M["corr_centred_re91"]),
           "ants": (M["R3_ants_rho_lnk0_E"], M["R3_ants_se_ratio"], M["corr_centred_ants"]),
           "melon": (M["R3_melon_rho_lnk0_E"], M["R3_melon_se_ratio"], M["corr_centred_melon"])}
    M["se_ratio_identity_gap"] = max(abs(ratio * math.sqrt(1.0 - rho ** 2) - 1.0) for rho, ratio, _ in des.values())
    for d, (rho, ratio, corr) in des.items():
        ok = abs(rho) >= 0.95 and ratio >= 3.0 and corr < 1e-10
        M[f"msg_{d}"] = "decided" if ok else "not decided"
        M[f"msg_{d}__margin"] = float(min(abs(rho) - 0.95, ratio / 3.0 - 1.0, 1.0))
    for d, dof in (("ants", 3), ("melon", 4)):
        p, ratio = M[f"R3_{d}_p_two_sided"], M[f"R3_{d}_s_over_round"]
        M[f"temp_{d}"] = "decided" if (p < 0.0027 and ratio >= 3.0) else "not decided"
        M[f"temp_{d}__margin"] = float(min(1.0 - p / 0.0027, ratio / 3.0 - 1.0)) if p < 0.0027 else float(p / 0.0027 - 1.0)
    for tag in ("n1", "n2"):
        dchi = M[f"R2_{tag}_profile_dchi2_rounding"]
        box = M[f"R2_{tag}_minimax_C0exact_mol_L"]
        M[f"excl_{tag}_C0exact"] = "excluded" if (box > 0.5 and dchi >= 9.0) else "not excluded"
        M[f"excl_{tag}_C0exact__margin"] = float(min(abs(box - 0.5) / 0.5, abs(dchi - 9.0) / 9.0))
        # C_A0 a reading: its own box (active-set value) and its own profile; "box > 0.5" is read at the 1e-9 the
        # active-set solve resolves, so a box that equals the half-width is not an excess
        boxf, dchif = M[f"R2_{tag}_minimax_C0free_activeset_mol_L"], M[f"R2_{tag}_profile_dchi2_reading"]
        M[f"excl_{tag}_C0reading"] = "excluded" if (boxf > 0.5 + 1e-9 and dchif >= 9.0) else "not excluded"
        if abs(boxf - 0.5) > 1e-9:       # a zero margin (n = 2) is the finding, printed as the box excess
            M[f"excl_{tag}_C0reading__margin"] = float(min(abs(boxf - 0.5) / 0.5, abs(dchif - 9.0) / 9.0))


PARTS = ("r1", "r2", "r3", "r4", "p", "verdict")


def study(cfg, M, parts=PARTS):
    """Fill ``M`` with the quantities of the page at the configuration ``cfg``; returns the parts that raised."""
    crashed = []
    for name in parts:
        try:
            with np.errstate(all="ignore"):
                globals()["_part_" + name](cfg, M)
        except (ValueError, RuntimeError, np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError,
                KeyError, OverflowError) as e_:
            crashed.append(f"{name}: {type(e_).__name__}: {str(e_)[:80]}")
    return crashed


BASE = {}
_crash = study(cf.Cfg(), BASE)
assert not _crash, _crash
B = BASE
print(f"baseline study: {len(BASE)} quantities in {time.time() - T_START:.1f} s")

# %%
say("What the page's own computation finds in the printed tables:\n\n"
    "- Table 2.1 prints no rule. Entry 2000 $^\\circ$C / 160 kJ/mol prints 185, the doubling rule gives <<a1:.2f>>.\n"
    "- Example 3.2's third-column expressions at $t = 120$ and 180 s evaluate to $<<a2:.5f>>$ and $<<a3:.5f>>$. The printed\n"
    "  slopes are $-0.0238$ and $-0.0108$, and the fourth column uses their magnitudes.\n"
    "- Example 3.4 prints $E = 7394$ J/mol, computed from $k_1$ and $k_2$ rounded to two digits; the unrounded ratio gives\n"
    "  <<a4:.2f>> J/mol.\n"
    "- Figure E3.1d labels its abscissa $\\ln C_{A0}$ while the points sit at $\\log_{10} C_{A0}$.\n"
    "- Rawlings and Ekerdt's text says the uncertainty \"would change from 82 to 72\"; the design computed below gives\n"
    "  <<a5:.2f>> and <<a6:.2f>>, and the end points of their Figure 9.19 (p. 532) lie near 71.",
    a1=B["R1_t21_dT_2000C_160kJ"], a2=-B["R2_ex32_slope_t120_from_expression"], a3=-B["R2_ex32_slope_t180_from_expression"],
    a4=B["R4_ex34_E_unrounded_R8314"], a5=B["R3_fig919_box_E_next375K"], a6=B["R3_fig919_box_E_next300K"])

# %% [markdown]
# ### Check values
#
# Before any claim, the page compares its baseline results with precomputed values in `data/check_values.csv`.
# The reference script, written apart from this page, uses numpy and scipy and includes cross-checks using brentq roots
# against closed forms, a nested one-dimensional least-squares route, lstsq against centred sums, matrix inverses
# against box formulas, central differences and DOP853 against the integrated law. Every row must agree within its own
# tolerance. `closed_form.py` is a port of that script, so these rows catch transcription errors; the second routes
# that the page itself runs are V1 to V3.

# %%
CVC = {k: BASE[k] for k in CV.index}
DEV = assert_check_values(CVC, page=PAGE)
say("Check values: <<n:d>> of <<t:d>> rows agree within their own tolerance (worst relative deviation, here <<d:.1e>>).",
    n=len(DEV), t=len(CV), d=max(abs(v) for v in DEV.values()))

# %% [markdown]
# ## Results
#
# ### R1. Temperature sensitivity without the prefactor (Levenspiel Table 2.1, Figure 2.2, Example 2.3)
#
# Table 2.1 prints the temperature rise that doubles the rate and gives no rule. The page tests
# $\Delta T_2 = \ln 2\,R\bar T^2/E$, exact when $\bar T$ is the geometric mean of the two temperatures, against the
# printed cells in half-units of the last printed digit.

# %%
say("**Table 2.1.** The geometric-mean rule reproduces <<a:d>> of <<n:d>> cells within one half-unit of the last printed "
    "digit (R = 8.314462618, +273.15); with Levenspiel's R = 8.314 and +273, <<b:d>> of <<n:d>>; the arithmetic-mean "
    "rule only <<c:d>> of <<n:d>>, and it misses 2000 $^\\circ$C / 40 kJ/mol by <<ar:.2f>> K against the printed 744 (the "
    "geometric rule gives <<g:.2f>> K). Two cells are outside one half-unit under the first convention: "
    "2000 $^\\circ$C / 160 kJ/mol prints 185 and the rule gives <<d2:.2f>> K, <<h2:.2f>> half-units away under that "
    "convention (no cause is named); 1000 $^\\circ$C / 40 kJ/mol prints 233 and the rule gives <<d1:.2f>> K, "
    "<<h1:.2f>> half-units (<<h1b:.2f>> with 8.314 and +273: convention-dependent). Rows scale as $\\bar T^2$: the rise is "
    "<<ratio:.2f>> times larger at 2000 $^\\circ$C than at 0 $^\\circ$C (where the 40 kJ/mol rise is <<z0:.3f>> K) at any $E$ (finding 3). **Finding 4 is the "
    "model side of the main message:** the doubling root with $k_0 = 1$ and with $k_0 = 10^{12}$ agrees to "
    "below 1e-10 (here <<k0gap:.1e>>), so the prefactor drops out of the temperature sensitivity entirely. Figure 2.2's straight line "
    "through the doublings from 1000 to 2000 K doubles the rate over <<f22:.2f>> K starting from 376 K (printed 87); "
    "Example 2.3 gives $E$ = <<e23:.0f>> J/mol with R = 8.314 and 336, 347 K, against the printed 422 000, "
    "<<e23h:.2f>> half-units.",
    a=B["R1_t21_n_within_1hu_codata_27315"], b=B["R1_t21_n_within_1hu_book_8314_273"],
    c=B["R1_t21_n_within_1hu_arith_mean"], n=B["R1_t21_n_cells"], ar=B["R1_t21_arith_2000C_40kJ"],
    g=B["R1_t21_dT_2000C_40kJ"], z0=B["R1_t21_dT_0C_40kJ"], d2=B["R1_t21_dT_2000C_160kJ"], h2=B["R1_t21_halfunits_2000C_160kJ"],
    d1=B["R1_t21_dT_1000C_40kJ"], h1=B["R1_t21_halfunits_1000C_40kJ"], h1b=B["R1_t21_halfunits_1000C_40kJ_book"],
    ratio=B["R1_t21_ratio_2000C_over_0C"], k0gap=B["R1_k0_free_gap"], f22=B["R1_fig22_dT_from_376K"],
    e23=B["R1_ex23_E_J_mol_R8314"], e23h=B["R1_ex23_halfunits_vs_422000"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
hcells = []
for c_ in TAB:
    th_, ek_, pr_ = float(c_["avg_temperature_C"]), float(c_["E_kJ_per_mol"]), c_["dT_double_printed"]
    hcells.append((th_, ek_, abs(cf.dT_double(th_, 1e3 * ek_) - float(pr_)) / cf.half_unit(pr_)))
for ek_, mk_ in ((40.0, "o"), (160.0, "s"), (280.0, "^"), (400.0, "v")):
    ax[0].plot([h[0] for h in hcells if h[1] == ek_], [h[2] for h in hcells if h[1] == ek_], mk_, label=f"E = {ek_:.0f} kJ/mol")
ax[0].axhline(1.0, color="k", lw=0.8)
ax[0].set(xlabel="average temperature, $^\\circ$C", ylabel="|rule - printed| / half-unit",
          title="Table 2.1 against the geometric-mean rule")
ax[0].legend(fontsize=8)
invT_ = np.linspace(1 / 1300.0, 1 / 273.15, 50)
for ek_, k0_, ls_ in ((40e3, 1e6, "-"), (40e3, 1e9, "--"), (160e3, 1e12, "-"), (160e3, 1e15, "--")):
    ax[1].plot(invT_ * 1e3, np.log(k0_) - ek_ * invT_ / cf.R_GAS, ls_, label=f"E = {ek_ / 1e3:.0f} kJ/mol, k0 = {k0_:.0e}")
ax[1].set(xlabel="1000 / T, 1/K", ylabel="ln k", title="k0 shifts a line, never its slope")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R2. The order from Example 3.1 (Levenspiel pp. 60-66)
#
# Nonlinear least squares of E4 on the six readings $t > 0$ with $C_{A0} = 10$ mol/L exact (four degrees of
# freedom), $\ln k$ and $n$ free.

# %%
p_, cov_, s2_ = B["_p"], B["_cov"], B["_s2"]
say("**Fit.** $n$ = <<n:.4f>> (standard error <<se:.4f>>, 95 % interval [<<lo:.3f>>, <<hi:.3f>>] on <<dof:d>> degrees of "
    "freedom), $k$ = <<k:.6f>> L$^{0.456}$ mol$^{-0.456}$ s$^{-1}$ at $n$ = <<n:.4f>>, residual standard deviation "
    "<<s:.3f>> mol/L. The rounding-error model gives a standard deviation of <<sr:.3f>> mol/L, and the observed scatter is "
    "<<s_over:.2f>> times that scale (an observation; the page names no cause). The book's graphical answers, "
    "recomputed from its printed columns: fractional life gives $n$ = <<fl:.3f>> (printed 1.4; $k$ = <<flk:.6f>> from "
    "Eq. (i), <<flh:.2f>> half-units from the printed 0.005); the differential method on the printed columns gives "
    "<<dn:.3f>> (printed 1.43, <<dnh:.1f>> half-units of its last digit), and <<dne:.3f>> when the two expressions of "
    "rows $t$ = 120 and 180 s are evaluated; the book's best-line criterion is not stated, so the page adjudicates "
    "neither. Both book laws lie inside the joint 95 % region of the fit: $Q$ = <<q14:.2f>> for ($n$ = 1.4, "
    "$k$ = 0.005) and <<q143:.2f>> for ($n$ = 1.43), against $F(2, <<dof:d>>, 0.95)$ = <<F:.2f>>. Fitting $\\ln C$ "
    "instead of $C$ gives $n$ = <<nl:.4f>> $\\pm$ <<nlse:.4f>>; letting $C_{A0}$ be a rounded reading too gives "
    "<<nf:.4f>> $\\pm$ <<nfse:.4f>> (dof 4, $C_{A0}$ = <<c0f:.3f>> mol/L).",
    n=B["R2_nls_n"], se=B["R2_nls_se_n"], lo=B["R2_nls_ci95_n_lo"], hi=B["R2_nls_ci95_n_hi"], dof=B["R2_nls_dof"],
    k=B["R2_nls_k_book_units"], s=B["R2_nls_s_mol_L"], sr=B["R2_sigma_round_mol_L"],
    s_over=B["R2_nls_s_mol_L"] / B["R2_sigma_round_mol_L"], fl=B["R2_fraclife_n_from_printed_logs"],
    flk=B["R2_fraclife_k_from_eq_i"], flh=B["R2_fraclife_k_halfunits_vs_0005"], dn=B["R2_diff_lsq_n_printed_cols"],
    dnh=B["R2_diff_n_halfunits_vs_143"], dne=B["R2_diff_lsq_n_expressions"], q14=B["R2_book_n14_k0005_Q"],
    q143=B["R2_book_n143_k0005_Q"], F=B["R2_F95_2_4"], nl=B["R2_nlslog_n"], nlse=B["R2_nlslog_se_n"],
    nf=B["R2_c0free_n"], nfse=B["R2_c0free_se_n"], c0f=B["R2_c0free_C0"])

# %% [markdown]
# **First and second order, against the printed digits.** Levenspiel rejects first order because the plot "does not give a straight line, so first-order kinetics cannot
# reasonably represent the data", and second order on the same ground (p. 61). Three
# tests, each with its own meaning. A Wald distance of $n$ from the integer, in standard errors of the fit's residual
# scatter and in standard errors if only the printed rounding scattered the data; a profile
# $\Delta\chi^2 = (\mathrm{RSS}(n\ \mathrm{fixed}, k\ \mathrm{refit}) - \mathrm{RSS}(\hat n))/\sigma_r^2$ with
# $\sigma_r$ the rounding standard deviation; and the **box test**, which minimizes the largest absolute residual of the
# integer-order law over $k$ (and, when the charge is a rounded reading, over $C_{A0}$ too); a compatible fit must have
# a maximum absolute residual of at most the rounding half-width 0.5 mol/L to produce the printed integers. An order is "excluded by the printed digits" only when the box test fails *and* the profile
# $\Delta\chi^2 \ge 9$ (fixed before the run), and the verdict is printed under both readings of $C_{A0}$, exact
# and a rounded reading.

# %%
say("| order | Wald, residual SE | Wald, rounding SE | profile $\\sigma$ | box, $C_{A0}$ exact (mol/L) | box, $C_{A0}$ a reading (mol/L) | verdict, exact | verdict, reading |\n"
    "|---|---|---|---|---|---|---|---|\n"
    "| 1 | <<w1:.2f>> | <<r1:.2f>> | <<p1:.2f>> | <<b1:.4f>> | <<f1:.4f>> | <<v1>> | <<u1>> |\n"
    "| 2 | <<w2:.2f>> | <<r2:.2f>> | <<p2:.2f>> | <<b2:.4f>> | <<f2:.7f>> | <<v2>> | <<u2>> |\n\n"
    "The book's order 1.4 is excluded neither way (box <<bn:.3f>> mol/L); the box interval of $n$ with "
    "$C_{A0}$ exact is [<<lo:.3f>>, <<hi:.3f>>]. With $C_{A0}$ exact, orders 1 and 2 are excluded: the box test fails "
    "for both and $\\Delta\\chi^2$ is <<d1:.1f>> and <<d2:.1f>> against the threshold 9. Order 2 fails the "
    "exact-$C_{A0}$ box by <<m2:.3f>> mol/L (order 1 by <<m1:.3f>>). With $C_{A0}$ a reading the fit is refit with its own "
    "profile ($n$ fixed, $k$ and $C_{A0}$ refit): $\\Delta\\chi^2$ is <<e1:.3f>> for order 1 and <<e2:.3f>> for order 2, "
    "and the box value for order 1 is <<f1:.3f>> mol/L, below the half-width: order 1 is not excluded. "
    "With $C_{A0}$ a reading the box value for order 2 equals the half-width (<<f2:.7f>> mol/L at $C_{A0}$ = <<c2:.4f>> mol/L): "
    "by the rule fixed before the run, order 2 is not excluded, with zero margin. That law gives <<q1:.1f>>, <<q2:.1f>> and "
    "<<q3:.1f>> mol/L at the <<qn>> readings on the box edge, where the table prints <<s1:g>>, <<s2:g>> and <<s3:g>>: with any "
    "single tie rule order 2 is excluded too. Two routes give the box value: the active-set "
    "(equioscillation) solution, <<f2:.7f>> mol/L, and the bounded search, <<fb:.9f>> mol/L, which differs by the search's "
    "tolerance (relative gap <<gp:.1e>>, bound 1e-6). The box excess over the half-width is below 1e-9 mol/L in magnitude "
    "(here <<ex:.1e>> mol/L). **The printed integers alone cannot rule out order 1 if the charge is a rounded reading too: a first-order law with "
    "$C_{A0}$ = <<c1r:.2f>> mol/L rounds to all seven of them. A least-squares comparison still rejects it: with the charge "
    "fitted, $F(1, 4)$ = <<fn1:.0f>> against the free order ($p$ = <<pn1:.3f>>, independent normal errors assumed).**",
    w1=B["R2_n1_wald_se_units"], r1=B["R2_n1_wald_se_units_rounding"], p1=B["R2_n1_profile_sigma_rounding"],
    b1=B["R2_n1_minimax_C0exact_mol_L"], f1=B["R2_n1_minimax_C0free_activeset_mol_L"], v1=B["excl_n1_C0exact"],
    u1=B["excl_n1_C0reading"], w2=B["R2_n2_wald_se_units"], r2=B["R2_n2_wald_se_units_rounding"],
    p2=B["R2_n2_profile_sigma_rounding"], b2=B["R2_n2_minimax_C0exact_mol_L"], f2=B["R2_n2_minimax_C0free_activeset_mol_L"], fb=B["R2_n2_minimax_C0free_mol_L"],
    gp=B["v1_box_c0free_n2_gap"], ex=B["R2_n2_C0free_box_excess_mol_L"], e1=B["R2_n1_profile_dchi2_reading"], e2=B["R2_n2_profile_dchi2_reading"],
    v2=B["excl_n2_C0exact"], u2=B["excl_n2_C0reading"], c1r=B["R2_n1_minimax_C0free_activeset_C0"], fn1=B["R2_c0free_F_n1"], pn1=B["R2_c0free_p_n1"], bn=B["R2_n14_minimax_C0exact_mol_L"],
    lo=B["R2_box_n_lo_C0exact"], hi=B["R2_box_n_hi_C0exact"], d1=B["R2_n1_profile_dchi2_rounding"],
    d2=B["R2_n2_profile_dchi2_rounding"], m2=B["R2_n2_minimax_C0exact_mol_L"] - 0.5, m1=B["R2_n1_minimax_C0exact_mol_L"] - 0.5,
    c2=B["R2_n2_minimax_C0free_activeset_C0"], qn=B["R2_n2_free_edge_readings"],
    q1=B["_n2_free_edge_law"][0], q2=B["_n2_free_edge_law"][1], q3=B["_n2_free_edge_law"][2],
    s1=B["_n2_free_edge_printed"][0], s2=B["_n2_free_edge_printed"][1], s3=B["_n2_free_edge_printed"][2])

# %% [markdown]
# **The prefactor at 1 mol/L is the poorly determined parameter.** At the conventional reference $C_A$ = 1 mol/L, the
# rate $k C_A^{\,n}$ has the same numerical value as $k$ in the stated units, and 1 mol/L lies outside the data's
# centre. The estimate of $k$ is strongly anti-correlated with $n$, and the effective first-order rate constant at
# the concentration where the correlation vanishes, $C_\mathrm{ref}$, is far better determined.

# %%
say("In mol/L the correlation of $\\ln k$ with $n$ is <<rho:.4f>>; in SI ($C$ in mol/m$^3$, $k$ = <<ksi:.4e>> "
    "(m$^3$/mol)$^{n-1}$/s) it is <<rsi:.5f>>: the unit of concentration changes the correlation, never the order. "
    "The concentration that decorrelates is $C_\\mathrm{ref}$ = <<cref:.2f>> mol/L, inside the data's range; there "
    "the effective first-order rate constant $k_\\mathrm{ref} = k\\,C_\\mathrm{ref}^{\\,n-1}$ has standard error <<seref:.4f>> in $\\ln k_\\mathrm{ref}$, "
    "and the standard error of $\\ln k$ at 1 mol/L is <<ratio:.2f>> times larger (<<rsi_ratio:.1f>> times in SI units). "
    "At the ends of the 95 % interval of $n$ ($k$ refit at each end), the correlations of $\\ln k$ at 1 mol/L with $n$ "
    "are <<rlo:.4f>> and <<rhi:.4f>>. A central-difference Jacobian at the "
    "optimum of the nested one-dimensional roots gives <<rfd:.4f>> (relative gap <<rgap:.1e>>). "
    "The centred correlation is below 1e-10 (here <<cc:.1e>>), zero to round-off.",
    rlo=B["R2_rho_n_ci_min"], rhi=B["R2_rho_n_ci_max"], rfd=B["R2_rho_fd"], rgap=B["v1_rho_fd_gap"],
    rho=B["R2_nls_rho_lnk_n_molL"], ksi=B["R2_nls_k_SI"], rsi=B["R2_nls_rho_lnk_n_SI"],
    cref=B["R2_nls_Cref_decorrelating_mol_L"], seref=B["R2_nls_se_lnkref"],
    ratio=B["R2_nls_se_ratio_lnk_over_lnkref"], rsi_ratio=B["R2_nls_se_ratio_SI"], cc=B["corr_centred_ex31"])

# %%
def ellipse(centre, cov, level, npts=240):
    """Points of ``(x - centre)^T cov^-1 (x - centre) = level``."""
    ang = np.linspace(0.0, 2.0 * np.pi, npts)
    return np.asarray(centre)[:, None] + np.linalg.cholesky(cov) @ (np.sqrt(level) * np.vstack([np.cos(ang), np.sin(ang)]))


t_, c_ = B["_t"], B["_c"]
tt_ = np.linspace(0.0, 300.0, 301)
lk1_, _ = cf.fit_k_only(t_, c_, 1.0)
lk2_, _ = cf.fit_k_only(t_, c_, 2.0)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.5, 1, 1]})
ax[0].errorbar(np.r_[0.0, t_], np.r_[10.0, c_], yerr=0.5, fmt="ko", capsize=3, label="printed integers $\\pm$ 0.5")
ax[0].plot(tt_, cf.c_closed(tt_, p_[0], p_[1]), "C0", label=f"fit, n = {p_[1]:.3f}")
ax[0].plot(tt_, cf.c_closed(tt_, lk1_, 1.0), "C1--", label="best n = 1")
ax[0].plot(tt_, cf.c_closed(tt_, lk2_, 2.0), "C2--", label="best n = 2")
ax[0].plot(tt_, cf.c_closed(tt_, np.log(0.005), 1.4), "C3:", label="book law, n = 1.4, k = 0.005")
ax[0].set(xlabel="t, s", ylabel="C$_A$, mol/L", title="Example 3.1 against the fitted laws")
ax[0].legend(fontsize=7)
jj_ = B["_jj"]
lvl_ = 2.0 * B["R2_F95_2_4"]
e1_ = ellipse(p_, cov_, lvl_)
lcr_ = np.log(B["R2_nls_Cref_decorrelating_mol_L"])
tr_ = np.array([[1.0, lcr_], [0.0, 1.0]])
e2_ = ellipse([p_[0] + (p_[1] - 1.0) * lcr_, p_[1]], tr_ @ cov_ @ tr_.T, lvl_)
ax[1].plot(e1_[0], e1_[1], "C0")
ax[1].plot(p_[0], p_[1], "C0o")
ax[1].set(xlabel="ln k at 1 mol/L", ylabel="n", title="joint 95 % region, k at 1 mol/L")
ax[2].plot(e2_[0], e2_[1], "C0")
ax[2].plot(e2_[0].mean(), p_[1], "C0o")
ax[2].set(xlabel="ln k at C$_\\mathrm{ref}$", ylabel="n", title="same region, k at C$_\\mathrm{ref}$")
for a_ in ax[1:]:
    a_.set_ylim(1.0, 1.9)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Fit versus test.** Every statistic above is in-sample. The out-of-sample numbers are leave-one-out: refit on
# five readings, predict the sixth.

# %%
say("Leave-one-out root-mean-square prediction error: <<f:.3f>> mol/L with the order free, <<a:.3f>> mol/L at "
    "$n$ = 1 and <<b:.3f>> mol/L at $n$ = 2, against the rounding floor <<sr:.3f>> mol/L. (Six predictions: "
    "this is an ordering, not a significance test.)",
    f=B["R2_loo_rms_free_mol_L"], a=B["R2_loo_rms_n1_mol_L"], b=B["R2_loo_rms_n2_mol_L"], sr=B["R2_sigma_round_mol_L"])

# %% [markdown]
# ### R3. The Arrhenius pair (Rawlings and Ekerdt Example 9.1; Levenspiel Problems 2.11 and 2.13)
#
# Rawlings and Ekerdt's design is not printed as a table. Figure 9.7 shows ten points for Example 9.1, and Section
# 9.2.6 describes ten evenly spaced temperatures for Figure 9.13. The page reconstructs the Example 9.1 design as ten
# temperatures evenly spaced in $T$ over 300 to 500 K, using the variance 0.001 in $\ln k$ that the example prints. The
# text points to the rectangle in Figure 9.10. The page compares the half-sides of the box around the joint 95 %
# ellipse, using $\chi^2(2, 0.95)$ = 5.99 as printed, with the marginal half-widths $1.96\,\sigma$.

# %%
say("**The joint ellipse's box half-sides reproduce their printed limits.** The box half-sides on this design "
    "are <<bl:.4f>> for $\\ln k_0$ (printed 0.15, <<hbl:.2f>> half-units), <<be:.2f>> K for $E$ (printed 60, "
    "<<hbe:.2f>> half-units) and <<bm:.4f>> for $\\ln k_m$ at $T_m$ = 400 K (printed 0.025, <<hbm:.2f>> half-units); "
    "marginal $1.96\\,\\sigma$ intervals miss by <<zl:.1f>>, <<ze:.1f>> and <<zm:.1f>> half-units. The box half-sides "
    "reproduce the printed limits within their precision. The correlation between $\\ln k_0$ and $E$ "
    "is <<rho:.4f>> at $1/T$ = 0, and the standard error of $\\ln k_0$ is <<ratio:.2f>> times that of the "
    "centred log rate constant. In this example Rawlings and Ekerdt take $T_m$ = 400 K, the mean temperature, where the correlation is "
    "<<r400:.3f>>. They also name the mean of the inverse temperature (p. 519) and use it in Section 9.2.6 (p. 531); at that "
    "centre, $T_c$ = <<tc:.2f>> K for these ten temperatures, the correlation is zero. "
    "Section 9.2.6: adding a third measurement at 375 K gives an $E$ box of <<b375:.2f>> K and at 300 or 500 K "
    "<<b300:.2f>> K (the text says \"from 82 to 72\"; 72 is <<h72:.2f>> half-units from <<b300:.2f>>, and the end points of their Figure 9.19, p. 532, lie near 71).",
    bl=B["R3_re91_box_lnk0"], hbl=B["R3_re91_halfunits_box_lnk0"], be=B["R3_re91_box_E_K"],
    hbe=B["R3_re91_halfunits_box_E"], bm=B["R3_re91_box_lnkm_Tm400"], hbm=B["R3_re91_halfunits_box_lnkm"],
    zl=B["R3_re91_halfunits_z95_lnk0"], ze=B["R3_re91_halfunits_z95_E"], zm=B["R3_re91_halfunits_z95_lnkm"],
    rho=B["R3_re91_rho_lnk0_E"], ratio=B["R3_re91_se_ratio_lnk0_over_lnkc"], r400=B["R3_re91_rho_lnkm400_E"],
    tc=B["R3_re91_Tc_mean_invT_K"], b375=B["R3_fig919_box_E_next375K"], b300=B["R3_fig919_box_E_next300K"],
    h72=B["R3_fig919_halfunits_72_vs_box"])

# %% [markdown]
# **Problems 2.11 and 2.13 as printed tables.** An Arrhenius line through the five (ant) and six (growing-season)
# printed pairs, $k$ the speed or the reciprocal growing time, never a reaction rate. The point is the design:
# a narrow range of $1/T$ makes the intercept at $1/T$ = 0 extremely uncertain.

# %%
qa_, qm_ = B["_ants_fit"], B["_melon_fit"]
say("| table | $E$ (kJ/mol) | s.e. | $t$ | dof | two-sided $p$ | $\\rho(\\ln k_0, E)$ | s.e. ratio, $\\ln k_0$ over centre | scatter / rounding floor | temperature effect |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
    "| 2.11 (ants) | <<ea:.2f>> | <<sa:.2f>> | <<ta:.2f>> | 3 | <<pa:.4f>> | <<ra:.5f>> | <<qa:.1f>> | <<xa:.2f>> | <<da>> |\n"
    "| 2.13 (growing time) | <<em:.2f>> | <<sm:.2f>> | <<tm:.2f>> | 4 | <<pm:.4f>> | <<rm:.6f>> | <<qm:.1f>> | <<xm:.2f>> | <<dm>> |\n\n"
    "With $E$ in kJ/mol and $T_c$ = <<tca:.1f>> K (2.11) and <<tcm:.1f>> K (2.13). The 95 % intervals of $E$ are "
    "[<<la:.1f>>, <<ha:.1f>>] and [<<lm:.1f>>, <<hm:.1f>>] kJ/mol. A temperature effect is called decided when "
    "$p$ < 0.0027 and the scatter is at least three times its printed-precision floor; both are. The page says "
    "nothing about what the activation energy of either table means.",
    ea=B["R3_ants_E_J_mol"] / 1e3, sa=B["R3_ants_se_E_J_mol"] / 1e3, ta=B["R3_ants_t_slope"], pa=B["R3_ants_p_two_sided"],
    ra=B["R3_ants_rho_lnk0_E"], qa=B["R3_ants_se_ratio"], xa=B["R3_ants_s_over_round"], da=B["temp_ants"],
    em=B["R3_melon_E_J_mol"] / 1e3, sm=B["R3_melon_se_E_J_mol"] / 1e3, tm=B["R3_melon_t_slope"],
    pm=B["R3_melon_p_two_sided"], rm=B["R3_melon_rho_lnk0_E"], qm=B["R3_melon_se_ratio"],
    xm=B["R3_melon_s_over_round"], dm=B["temp_melon"], tca=B["R3_ants_Tc_K"], tcm=B["R3_melon_Tc_K"],
    la=B["R3_ants_ci95_E_lo_J_mol"] / 1e3, ha=B["R3_ants_ci95_E_hi_J_mol"] / 1e3,
    lm=B["R3_melon_ci95_E_lo_J_mol"] / 1e3, hm=B["R3_melon_ci95_E_hi_J_mol"] / 1e3)

# %%
tk_, s2_re = cf.re91_design()
x_re = 1 / tk_
xx_ = np.vstack([np.ones(10), -x_re]).T
cov_re = s2_re * np.linalg.inv(xx_.T @ xx_)
xc_ = x_re.mean()
xxc_ = np.vstack([np.ones(10), -(x_re - xc_)]).T
cov_rc = s2_re * np.linalg.inv(xxc_.T @ xxc_)
chi_ = B["R3_chi2_2_95"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
e_ = ellipse([1.0, 100.0], cov_re, chi_)
ax[0].plot(e_[0], e_[1], "C0", label="joint 95 % ellipse")
bx_, by_ = B["R3_re91_box_lnk0"], B["R3_re91_box_E_K"]
ax[0].plot([1 - bx_, 1 + bx_, 1 + bx_, 1 - bx_, 1 - bx_], [100 - by_, 100 - by_, 100 + by_, 100 + by_, 100 - by_],
           "k", lw=0.8, label="printed $\\pm$ box")
ax[0].set(xlabel="ln k$_0$", ylabel="E / R, K", title="R&E design: $1/T$ = 0 reference")
ax[0].legend(fontsize=7)
e_ = ellipse([1.0 - 100.0 * xc_, 100.0], cov_rc, chi_)
ax[1].plot(e_[0], e_[1], "C0")
ax[1].set(xlabel="ln k at $T_c$ = %.1f K" % B["R3_re91_Tc_mean_invT_K"], ylabel="E / R, K",
          title="same design, centred at $T_c$")
for a_, q_, nm_ in ((ax[2], qa_, "2.11 (ants)"), (ax[2], qm_, "2.13 (growing time)")):
    a_.plot(q_["x"] * 1e3, q_["y"] - q_["lnkc"], "o", label=nm_)
    xs_ = np.linspace(q_["x"].min(), q_["x"].max(), 20)
    a_.plot(xs_ * 1e3, q_["slope"] * (xs_ - q_["x"].mean()), "-")
ax[2].set(xlabel="1000 / T, 1/K", ylabel="ln k - ln k$_c$", title="printed pairs, centred")
ax[2].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R4. Temperature in the prefactor moves into the slope (Levenspiel Eq. 36 and Example 3.4; Rawlings and Ekerdt Eq. 5.37)
#
# For $k = A T^m e^{-E/RT}$ the local slope of $\ln k$ against $-1/(RT)$ is $E + mRT$ exactly. On the
# ten-temperature design tested here, allowing a $T^m$ prefactor makes $E$ much less precise. Levenspiel (p. 27) leaves
# the factor out: because "the exponential term is so much more temperature-sensitive than the pre-exponential term, the
# variation of the latter with temperature is effectively masked". Rawlings and Ekerdt (p. 204) give the condition for
# this: with $k_0 = A T^B$, the Arrhenius expression with a constant $k_0$ "is accurate provided $E_a \gg B k_B T$". The
# fit below agrees that the factor is hard to see in the data; the slope of a line fitted without it is then close to
# $E + mRT$, not $E$.

# %%
say("**Apparent activation energy.** $E_\\mathrm{app} = E + mRT$: <<eapp:.2f>> J/mol at $E$ = 100 kJ/mol, $m$ = 1, "
    "400 K. Applying $m$ = 1 to Table 2.1's own cells moves <<mv:d>> of <<n:d>> of them beyond a half-unit of their "
    "last printed digit ($RT/E$ from <<rte_lo:.4f>> to <<rte_hi:.2f>>). **Example 3.4** is the case $m = n$ = 2 ($p_A = C_A R T$): the secant over 400 to 500 K is "
    "$E + 2RT_\\mathrm{eff}$ with $T_\\mathrm{eff}$ = <<teff:.2f>> K, <<e34:.2f>> J/mol with R = 8.314 from the "
    "unrounded $k_1$, $k_2$; the printed 7394 comes from $k$ rounded to two digits (<<e34r:.2f>> J/mol, "
    "<<e34h:.2f>> half-units from the printed value). **$B$ is weakly constrained on the reconstructed Rawlings and Ekerdt design.** "
    "Fitting $\\ln k = \\ln A + B\\ln T - (E/R)/T$ to the ten temperatures gives a standard error of $B$ of "
    "<<seb:.3f>> (95 % half-width <<hwb:.2f>> against the stated range $-2 \\le B \\le 1$), a correlation of $B$ "
    "with $E$ of <<rbe:.4f>>, and a standard error of $E/R$ of <<see:.0f>> K against <<see2:.1f>> K with $B$ fixed.",
    eapp=B["R4_Eapp_m1_100kJ_400K"], mv=B["R4_t21_m1_cells_moved_beyond_1hu"], n=B["R1_t21_n_cells"],
    rte_lo=B["R4_RT_over_E_0C_400kJ"], rte_hi=B["R4_RT_over_E_2000C_40kJ"],
    teff=B["R4_Teff_400_500_K"], e34=B["R4_ex34_E_unrounded_R8314"], e34r=B["R4_ex34_E_from_printed_k_R8314"],
    e34h=B["R4_ex34_halfunits_7394_vs_printed_k"], seb=B["R4_re91_se_B"], hwb=B["R4_re91_z95_halfwidth_B"],
    rbe=B["R4_re91_rho_B_E"], see=B["R4_re91_se_E_3par_K"], see2=B["R3_re91_box_E_K"] / np.sqrt(B["R3_chi2_2_95"]))

# %% [markdown]
# ## Validation
#
# ### V1. Second routes
#
# Each row of the check values compares the page's result with a precomputed reference value. The page also records the gap of
# each second route that is not a re-run of the same equations: the doubling root by `brentq` with two $k_0$,
# the nested one-dimensional roots (envelope theorem) against the Levenberg-Marquardt optimum, `DOP853`
# against the closed form at the fitted law, `lstsq` against the centred sums, the inverse matrix against the box
# formula, a central difference against $E + mRT$, and the residual route of $\mathrm{SE}(B)$ against the matrix
# inverse. All are registered as bounds with a tolerance basis below.

# %%
V1_BOUNDS = {
    "v1_doubling_gap": (None, 1e-9, "tolerance", "brentq xtol 1e-14 on the doubling condition"),
    "v1_profile_gap_n": (None, 1e-9, "tolerance", "least squares at 1e-15 against nested brentq roots"),
    "v1_rho_fd_gap": (None, 1e-9, "tolerance", "central difference step 1e-6, truncation plus round-off"),
    "v1_box_c0free_n1_gap": (None, 1e-6, "tolerance", "bounded search xatol 1e-13 in ln k against the active-set solve"),
    "v1_box_c0free_n2_gap": (None, 1e-6, "tolerance", "bounded search xatol 1e-13 in ln k against the active-set solve"),
    "v1_dop853_gap": (None, 1e-9, "tolerance", "DOP853 at rtol 1e-13"),
    "v1_lstsq_gap_arrhenius": (None, 1e-9, "tolerance", "QR/SVD against the centred sums"),
    "v1_box_matrix_gap": (None, 1e-9, "identity", None),
    "v1_fd_gap_Eapp": (None, 1e-8, "tolerance", "central difference step 1e-9 in 1/T, truncation plus round-off"),
    "v1_seB_gap": (None, 1e-8, "tolerance", "residual route against the matrix inverse, condition number of the design"),
}
V1 = tuple(V1_BOUNDS)
print("second-route gaps (relative):")
for k_ in V1:
    print(f"  {k_:<26s} below {V1_BOUNDS[k_][1]:g} (here {B[k_]:.1e})")

# %% [markdown]
# ### V2. The finite-volume plug-flow model (E14)
#
# At the book's printed law the model's grid ladder $n_\tau = 15 \times 2^k$ ($\Delta\tau$ from 20 s to 0.625 s)
# reproduces the backward-Euler recursion of the same discrete equations to newton tolerance: an implementation check,
# not a second route. Against the closed form it converges at order one (observed orders on the three finest pairs
# of the outlet value $C(300\,\mathrm{s})$ and of $C(60\,\mathrm{s})$, from `pymrm.checks.observed_orders`).

# %%
say("The FV faces agree with the recursion to below 1e-10 (here <<g:.1e>>, relative); the observed orders of $C(300\\ \\mathrm{s})$ on "
    "the three finest pairs lie in [<<o3a:.4f>>, <<o3b:.4f>>]; the orders of $C(60\\ \\mathrm{s})$ are <<o6l>> (all pairs), and <<nm:d>> of <<nt:d>> finest pairs at 60 s lie outside the window "
    "[0.95, 1.05] fixed before the run for both sampling times, a recorded miss (the window is not moved); the orders still rise towards 1; "
    "the finest of the three 60 s orders is <<o6f:.3f>> and the Richardson value of $C(60\\ \\mathrm{s})$ is <<g6:.1e>> of its "
    "error estimate away; the 60-cell grid gives $C(300\\ \\mathrm{s})$ = <<c300:.5f>> and $C(60\\ \\mathrm{s})$ = <<c60:.5f>> mol/L; "
    "the Richardson value at 480 cells is <<ri:.1e>> (relative) from the closed form, <<gr:.1e>> of the error estimate "
    "away. The round-off companion (newton tolerance 1e-10, another column ordering and another starting guess at 480 cells) differs "
    "from the 1e-12 solve by below 1e-2 (here <<co:.1e>>) of the finest grid-to-grid difference, and the scale-free backward error of "
    "the finest solve is below 1e-8 (here <<be:.1e>>). The finest grid is <<e480:.1e>> from the closed form, the 240-cell grid "
    "<<e240:.1e>>.",
    g=B["fv_vs_recursion_gap"], o3a=B["fv_order_t300_min"], o3b=B["fv_order_t300_max"], o6l=", ".join(f"{o:.3f}" for o in B["_orders_t60"]), ri=B["P_be_richardson_err_rel_n480"], gr=B["fv_gap_over_err_t300"], o6f=B["fv_order_t60_finest"], g6=B["fv_gap_over_err_t60"], c300=B["P_be_C_t300_n60"], c60=B["P_be_C_t60_n60"], nm=B["fv_t60_pairs_outside_window"], nt=B["fv_t60_pairs_total"],
    co=B["fv_companion_over_finest"], be=B["fv_backward_error"], e480=B["P_be_err_rel_t300_n480"],
    e240=B["P_be_err_rel_t300_n240"])

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
dtau_ = 300.0 / np.array(cf.LEVELS)
ax[0].loglog(dtau_, B["_err_t300"], "o-", label="C(300 s)")
ax[0].loglog(dtau_, B["_err_t60"], "s-", label="C(60 s)")
ax[0].loglog(dtau_, B["_err_t300"][-1] * dtau_ / dtau_[-1], "k:", label="order 1")
ax[0].set(xlabel="$\\Delta\\tau$, s", ylabel="|C - closed form|, mol/L", title="FV ladder against the closed form")
ax[0].legend(fontsize=8)
nfit_ = np.array([B["P_befit_n_n60"], B["P_befit_n_n120"], B["P_befit_n_n240"]])
ax[1].plot([5.0, 2.5, 1.25], nfit_, "o-", label="fit through the discrete model")
ax[1].axhline(B["R2_nls_n"], color="k", ls=":", label="closed-form fit")
ax[1].set(xlabel="$\\Delta\\tau$, s", ylabel="fitted n", title="Example 3.1 fit through the FV model")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### V3. The fit through the discrete model
#
# The Example 3.1 fit with the model replaced by its discrete form (backward Euler with exact step
# sensitivities) at 60, 120 and 240 cells.

# %%
say("The fitted order is <<a:.5f>>, <<b:.5f>>, <<c:.5f>> at 60, 120 and 240 cells (order <<o:.3f>>); Richardson "
    "gives <<r:.5f>> against the closed-form fit <<n:.5f>>, <<g:.1e>> apart with an error estimate of <<e:.1e>>. A "
    "60-cell model moves $n$ by <<s60:.2f>> standard errors, a 240-cell model by <<s240:.2f>>. The finite-volume "
    "model at the 60-cell optimum agrees with the recursion to below 1e-10 (here <<fv:.1e>>, relative). The step sensitivities agree "
    "with central differences to below 1e-6 (here <<sens:.1e>>, relative).",
    a=B["P_befit_n_n60"], b=B["P_befit_n_n120"], c=B["P_befit_n_n240"], o=B["P_befit_order_n"],
    r=B["v3_richardson_n"], n=B["R2_nls_n"], g=B["v3_gap_to_closed_form"], e=B["v3_richardson_est"],
    s60=B["v3_n_shift_60_in_se"], s240=B["v3_n_shift_240_in_se"], fv=B["v3_fv_vs_recursion_gap"],
    sens=B["v3_sens_fd_gap"])

# %% [markdown]
# ### V4. Check values
#
# Every one of the check values above is reproduced by the page's functions to its own tolerance
# (the cell "Check values"); a row that failed would stop the page. The claims below register the numbers the page
# states.

# %% [markdown]
# ### The claims

# %%
CLAIMED = (
    # R1
    ["R1_t21_dT_0C_40kJ", "R1_t21_dT_2000C_160kJ", "R1_t21_ratio_2000C_over_0C", "R1_t21_n_within_1hu_codata_27315",
     "R1_t21_n_within_1hu_book_8314_273", "R1_t21_n_within_1hu_arith_mean", "R1_t21_n_cells",
     "R1_t21_halfunits_2000C_160kJ", "R1_t21_halfunits_1000C_40kJ", "R1_t21_arith_2000C_40kJ",
     "R1_fig22_dT_from_376K", "R1_ex23_E_J_mol_R8314", "R1_ex23_halfunits_vs_422000", "R1_k0_free_gap"]
    # R2
    + ["R2_nls_n", "R2_nls_k_book_units", "R2_nls_s_mol_L", "R2_nls_se_n", "R2_nls_ci95_n_lo", "R2_nls_ci95_n_hi",
       "R2_nls_dof", "R2_sigma_round_mol_L", "R2_nls_rho_lnk_n_molL", "R2_nls_rho_lnk_n_SI",
       "R2_nls_Cref_decorrelating_mol_L", "R2_nls_se_ratio_lnk_over_lnkref", "R2_nls_se_ratio_SI",
       "R2_n14_minimax_C0exact_mol_L", "R2_box_n_lo_C0exact", "R2_box_n_hi_C0exact", "R2_book_n14_k0005_Q",
       "R2_book_n143_k0005_Q", "R2_F95_2_4", "R2_c0free_n", "R2_c0free_se_n", "R2_nlslog_n", "R2_nlslog_se_n",
       "R2_loo_rms_free_mol_L", "R2_loo_rms_n1_mol_L", "R2_loo_rms_n2_mol_L", "R2_fraclife_n_from_printed_logs",
       "R2_fraclife_k_from_eq_i", "R2_fraclife_k_halfunits_vs_0005", "R2_diff_lsq_n_printed_cols",
       "R2_diff_lsq_n_expressions", "R2_diff_n_halfunits_vs_143",
       "R2_nlslog_se_ratio_lnk_over_lnkref", "R2_ex32_loglog_se_ratio", "R2_fraclife_loglog_se_ratio",
       "R2_c0free_F_n1", "R2_c0free_p_n1", "R2_nls_rss", "R2_eq59_rss_mol_L2", "R2_eq59_order_10", "R2_eq59_order_1"]
    + [f"R2_{t}_{q}" for t in ("n1", "n2") for q in ("wald_se_units", "wald_se_units_rounding",
                                                    "profile_sigma_rounding", "profile_dchi2_rounding",
                                                    "minimax_C0exact_mol_L", "minimax_C0free_mol_L")]
    + ["R2_n1_minimax_C0free_activeset_mol_L", "R2_n2_minimax_C0free_activeset_mol_L",
       "R2_n2_minimax_C0free_activeset_C0", "R2_n1_profile_dchi2_reading", "R2_n2_profile_dchi2_reading",
       "R2_n2_C0free_box_excess_mol_L", "R2_n2_free_edge_readings", "R2_rho_fd", "R2_rho_n_ci_min", "R2_rho_n_ci_max"]
    + ["R2_n2_minimax_C0free_C0", "excl_n1_C0exact", "excl_n1_C0reading", "excl_n2_C0exact", "excl_n2_C0reading"]
    # R3
    + ["R3_re91_box_E_K", "R3_re91_box_lnk0", "R3_re91_box_lnkm_Tm400", "R3_re91_halfunits_box_E",
       "R3_re91_halfunits_box_lnk0", "R3_re91_halfunits_box_lnkm", "R3_re91_halfunits_z95_E",
       "R3_re91_halfunits_z95_lnk0", "R3_re91_halfunits_z95_lnkm", "R3_re91_rho_lnk0_E", "R3_re91_rho_lnkm400_E",
       "R3_re91_Tc_mean_invT_K", "R3_re91_se_ratio_lnk0_over_lnkc", "R3_fig919_box_E_next375K",
       "R3_fig919_box_E_next300K", "R3_fig919_halfunits_72_vs_box"]
    + [f"R3_{t}_{q}" for t in ("ants", "melon") for q in ("E_J_mol", "se_E_J_mol", "t_slope", "p_two_sided",
                                                        "rho_lnk0_E", "se_ratio", "s_over_round", "Tc_K",
                                                        "ci95_E_lo_J_mol", "ci95_E_hi_J_mol")]
    + ["temp_ants", "temp_melon", "msg_ex31", "msg_re91", "msg_ants", "msg_melon", "corr_centred_max", "se_ratio_identity_gap"]
    # R4
    + ["R4_Eapp_m1_100kJ_400K", "R4_ex34_E_unrounded_R8314", "R4_ex34_E_from_printed_k_R8314",
       "R4_ex34_halfunits_7394_vs_printed_k", "R4_t21_m1_cells_moved_beyond_1hu", "R4_re91_se_B",
       "R4_re91_z95_halfwidth_B", "R4_re91_rho_B_E", "R4_re91_se_E_3par_K", "R4_Teff_400_500_K"]
    # V1 to V3
    + list(V1)
    + ["fv_vs_recursion_gap", "fv_order_t300_min", "fv_order_t300_max", "fv_order_t60_finest", "fv_t60_pairs_outside_window", "fv_t60_pairs_total",
       "fv_gap_over_err_t300", "fv_gap_over_err_t60", "fv_companion_over_finest", "fv_backward_error",
       "P_be_err_rel_t300_n240", "P_be_err_rel_t300_n480", "P_be_richardson_err_rel_n480",
       "P_be_C_t300_n60", "P_be_C_t60_n60", "P_befit_n_n60", "P_befit_n_n120", "P_befit_n_n240", "P_befit_order_n",
       "v3_gap_to_closed_form", "v3_n_shift_60_in_se", "v3_fv_vs_recursion_gap", "v3_sens_fd_gap"]
)
STRUCT = {
    "fv_t60_pairs_total": "the three finest pairs of the ladder are the pairs the window is applied to",
    "R1_t21_n_cells": "the number of cells of Table 2.1 is fixed by the source",
    "R1_k0_free_gap": "the doubling rise from k(T2)/k(T1) = 2 does not contain k0: ln k(T2) - ln k(T1) is "
                      "free of ln k0 for any k0, so the two roots are one equation",
    "R4_Teff_400_500_K": "T1 T2 ln(T2/T1)/(T2 - T1) at the printed 400 and 500 K of Example 3.4: no other "
                         "quantity of the study enters it",
}
BOUNDS = {
    "R1_k0_free_gap": (None, 1e-10, "identity", None),
    **V1_BOUNDS,
    "corr_centred_max": (None, 1e-10, "identity", None),
    "se_ratio_identity_gap": (None, 1e-9, "identity", None),
    "R2_n2_C0free_box_excess_mol_L": (-1e-9, 1e-9, "tolerance", "active-set solve at round-off: the box equals the half-width"),
    "fv_vs_recursion_gap": (None, 1e-10, "tolerance", "newton step tolerance 1e-12 on order-one concentrations"),
    "fv_order_t300_min": (0.95, 1.05, "theory", "backward Euler: first order"),
    "fv_order_t300_max": (0.95, 1.05, "theory", "backward Euler: first order"),
    "fv_order_t60_finest": (0.95, 1.05, "theory", "backward Euler: first order; at 60 s the three finest orders still rise"),
    "fv_gap_over_err_t300": (None, 10.0, "chosen", "Richardson value within ten error estimates of the closed form"),
    "fv_gap_over_err_t60": (None, 10.0, "chosen", "Richardson value within ten error estimates of the closed form"),
    "fv_companion_over_finest": (None, 1e-2, "chosen", "round-off 100 times below the finest grid-to-grid difference"),
    "fv_backward_error": (None, 1e-8, "tolerance", "residual_check on the finest solve"),
    "P_befit_order_n": (0.9, 1.1, "theory", "backward Euler: first order in the fitted order"),
    "v3_fv_vs_recursion_gap": (None, 1e-10, "tolerance", "newton step tolerance 1e-12"),
    "v3_sens_fd_gap": (None, 1e-6, "tolerance", "central difference with step 1e-6, relative to the largest sensitivity"),
}
RTOLS = {"R2_nls_rho_lnk_n_SI": 1e-8, "R2_n1_minimax_C0free_mol_L": 1e-5, "R2_n2_minimax_C0free_mol_L": 1e-5, "R2_n2_minimax_C0free_C0": 1e-5,
         "R2_c0free_se_n": 1e-5, "R2_nlslog_se_n": 1e-5, "R2_nls_se_n": 1e-6, "R2_nlslog_se_ratio_lnk_over_lnkref": 1e-5, "P_be_richardson_err_rel_n480": 1e-4,
         "P_be_err_rel_t300_n240": 1e-5, "P_be_err_rel_t300_n480": 1e-5, "R4_re91_se_B": 1e-6,
         "R3_re91_se_ratio_lnk0_over_lnkc": 1e-6,
         "R2_c0free_F_n1": 1e-5, "R2_c0free_p_n1": 1e-5, "R2_eq59_rss_mol_L2": 1e-5, "R2_eq59_order_10": 1e-5,
         "R2_eq59_order_1": 1e-5, "R2_nls_rss": 1e-6}
COUNT_MARGIN = 0.005
RTOL = 1e-6


def register(M):
    for name in CLAIMED:
        v = M[name]
        if name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, structural=name in STRUCT, note=STRUCT.get(name, note))
        elif name in STRUCT and isinstance(v, (int, str)):
            claims.exact(name, v, structural=True, note=STRUCT[name])
        elif name in STRUCT:
            claims.bound(name, v, min=v * (1 - 1e-9), max=v * (1 + 1e-9), basis="identity", structural=True,
                         note=STRUCT[name])
        elif name + "__margin" in M:
            claims.exact(name, v, margin=M[name + "__margin"], min_margin=COUNT_MARGIN)
        elif isinstance(v, (int, str)):
            claims.exact(name, v)
        else:
            claims.value(name, v, rtol=RTOLS.get(name, RTOL))


register(BASE)
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# Every non-structural number registered above has a row that moves it. Each row injects one defect through the
# `Cfg` record (a reading of a printed convention, a unit, a design or a solver argument) and reruns the whole
# study; the claims it fails are counted. Only finite values are recorded; a part that raises is reported
# separately. Rows that change the scaling rather than add a constant: the coarsest-grid index and the
# one-face upstream read change the observed orders, the arithmetic-mean rule and the whole-unit half-unit change
# the counts. The last row feeds every second route of V1 a different convention (R = 8.314, $C_{A0}$ 1 % low,
# 0.15 K in $T$, variance 0.0011, order 0.1 % high, $m$ = 1.01).

# %%
C0 = cf.Cfg()
DEFECTS = [
    ("Celsius offset 273 instead of 273.15 in Table 2.1 and Example 2.3", replace(C0, t_off_tab=273.0)),
    ("T in Celsius in the Arrhenius fits of Problems 2.11 and 2.13", replace(C0, t_off_arr=0.0)),
    ("arithmetic-mean rule for the Table 2.1 cells", replace(C0, rule="arith")),
    ("half-unit counted as a whole unit of the last digit", replace(C0, hu_scale=2.0)),
    ("doubling read as tripling", replace(C0, factor=3.0)),
    ("Example 2.3: t1 = 30 min read as 30 s", replace(C0, ex23_t1_s=30.0)),
    ("R in cal/(mol K), 1.987", replace(C0, r_gas=1.987, r_book=1.987)),
    ("Figure 2.2: start read as the right-hand label 463 K", replace(C0, fig22_start=463.0)),
    ("t = 0 reading dropped from the C_A0-free fit (6 points, 3 parameters)", replace(C0, c0free_drop_t0=True)),
    ("fit ladder 60, 120, 180 cells treated as a halving ladder", replace(C0, befit_levels=(60, 120, 180))),
    ("C_A0 read as 9.95 mol/L", replace(C0, c0=9.95)),
    ("concentrations of the log-log lines read in mmol/L", replace(C0, c_scale=1000.0)),
    ("t = 0 counted as a reading with C_A0 fixed (dof 5)", replace(C0, t0_counted=True)),
    ("s^2 = RSS/n instead of RSS/(n - 2)", replace(C0, dof_n=True)),
    ("centred at the mean abscissa (T, or C) instead of the decorrelating one", replace(C0, centre="mean")),
    ("marginal 1.96 sigma for the box instead of the joint ellipse", replace(C0, box_marginal=True)),
    ("abscissa of the differential line in natural logs against log10 rates", replace(C0, diff_x_ln=True)),
    ("fractional-life slope read as n - 1", replace(C0, slope_sign=1.0)),
    ("printed precision read as the half-width 0.5 mol/L", replace(C0, sig_round=0.5)),
    ("bounded search of the C_A0-reading box stopped at 1e-3 in ln k", replace(C0, box_xatol=1e-3)),
    ("C_A0 treated as exact in the reading case", replace(C0, free_fixed=True)),
    ("R&E design read as 9 temperatures", replace(C0, re_n=9)),
    ("Example 3.4 pressure order read as 1", replace(C0, ex34_order=1.0)),
    ("printed times read by the coarsest grid's cell index", replace(C0, idx="coarse")),
    ("FV outlet and faces read one face upstream", replace(C0, fv_shift=1)),
    ("round-off companion read one face upstream", replace(C0, comp_shift=1)),
    ("newton limited to 2 iterations, success not checked", replace(C0, maxfev=2)),
    ("second routes fed a different convention", replace(C0, v1_variant=True)),
]
claims.define_rows([r_ for r_, _ in DEFECTS])
BREAK, CRASH = [], {}
for row, c_ in DEFECTS:
    Mb = {}
    crashed = study(c_, Mb)
    if crashed:
        CRASH[row] = crashed
    for name in claims.metrics:
        if claims.metrics[name].get("structural"):
            continue
        x_ = Mb.get(name, None)
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue                      # only finite values (rule 11)
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<72} {'claims failed':>13}")
for r_, _ in DEFECTS:
    print(f"{r_[:72]:<72} {sum(by_row.get(r_, [])):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
for r_, lst_ in CRASH.items():
    print(f"part(s) that raised under '{r_[:50]}': {'; '.join(lst_)}")
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} of {len(DEFECTS)} rows recorded; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")
print(f"\nrun time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What the numbers say
#
# The message, per design, with the verdict rule fixed before the run. A design meets the prefactor-precision
# criterion when the correlation of the conventional log prefactor with the slope is at least 0.95 in magnitude, its
# standard error is at least three times that of the centred log rate constant, and the magnitude of the centred
# correlation is below 1e-10.

# %%
say("| design | reference | $\\rho$(prefactor, slope) | s.e. ratio (log prefactor over centred log rate constant) | centred correlation | verdict |\n"
    "|---|---|---|---|---|---|\n"
    "| Example 3.1, mol/L | $C$ = 1 mol/L | <<r1:.4f>> | <<q1:.2f>> | below 1e-10 (here <<c1:.0e>>) | <<m1>> |\n"
    "| Example 3.1, SI | $C$ = 1 mol/m$^3$ | <<r1s:.5f>> | <<q1s:.1f>> | | |\n"
    "| R&E Example 9.1 | $1/T$ = 0 | <<r2:.4f>> | <<q2:.2f>> | below 1e-10 (here <<c2:.0e>>) | <<m2>> |\n"
    "| Problem 2.11 | $1/T$ = 0 | <<r3:.5f>> | <<q3:.1f>> | below 1e-10 (here <<c3:.0e>>) | <<m3>> |\n"
    "| Problem 2.13 | $1/T$ = 0 | <<r4:.6f>> | <<q4:.1f>> | below 1e-10 (here <<c4:.0e>>) | <<m4>> |\n\n"
    "**In separate fits of the order and of the activation energy, there is a reference concentration or temperature at "
    "which the log rate constant is uncorrelated with the slope, and its standard error there is smaller than that of "
    "the conventional log prefactor.** For the three "
    "unweighted Arrhenius fits, a common positive error variance scales both standard errors equally, leaving their "
    "ratio and the parameter correlation fixed by the design. In every design the ratio equals $1/\\sqrt{1-\\rho^2}$ (largest "
    "gap <<idg:.0e>>), so the two columns carry one number per design. Across the four designs the largest centred correlation "
    "is below 1e-10 (here <<cmax:.0e>>). The nonlinear Example 3.1 fit's correlation depends on the fitted $k$ and $n$. "
    "In the unit of Example 3.1 ($C$ in mol/L) the correlation is <<r1:.4f>>; in SI it is "
    "<<r1s:.5f>>. The ratio is a property of the design and, for the order, of the unit: the log-log lines through Levenspiel's Example 3.2 "
    "and fractional-life tables give <<l32:.1f>> and <<lfl:.1f>> ($C$ in mol/L), and Example 3.1 gives <<llc:.1f>> instead of "
    "<<q1:.1f>> when $\\ln C$ is fitted. No table here varies both concentration and temperature, so $k_0$, $E$ and $n$ "
    "are never fitted together. If the rate is a power law, its order is determined to <<se:.3f>> (dof 4). The "
    "concentrations do not show that it is one: $kC^2/(1+KC)$ (Levenspiel's Eq. 59, p. 60, with $m = 2$, $n = 1$), also "
    "with two constants, leaves a sum of squares of <<r59:.4f>> (mol/L)$^2$ against <<rpw:.4f>> for the power law, and its "
    "local order runs from <<o10:.2f>> at 10 mol/L to <<o1:.2f>> at 1 mol/L. The book's printed 1.4 and 1.43 lie inside the "
    "joint region. Order 2 with $C_{A0}$ a reading lies exactly on the box edge.",
    r1=B["R2_nls_rho_lnk_n_molL"], q1=B["R2_nls_se_ratio_lnk_over_lnkref"], c1=B["corr_centred_ex31"], m1=B["msg_ex31"],
    r1s=B["R2_nls_rho_lnk_n_SI"], q1s=B["R2_nls_se_ratio_SI"], r2=B["R3_re91_rho_lnk0_E"],
    q2=B["R3_re91_se_ratio_lnk0_over_lnkc"], c2=B["corr_centred_re91"], m2=B["msg_re91"],
    r3=B["R3_ants_rho_lnk0_E"], q3=B["R3_ants_se_ratio"], c3=B["corr_centred_ants"], m3=B["msg_ants"],
    r4=B["R3_melon_rho_lnk0_E"], q4=B["R3_melon_se_ratio"], c4=B["corr_centred_melon"], m4=B["msg_melon"],
    se=B["R2_nls_se_n"], cmax=B["corr_centred_max"], idg=B["se_ratio_identity_gap"],
    l32=B["R2_ex32_loglog_se_ratio"], lfl=B["R2_fraclife_loglog_se_ratio"], llc=B["R2_nlslog_se_ratio_lnk_over_lnkref"],
    r59=B["R2_eq59_rss_mol_L2"], rpw=B["R2_nls_rss"], o10=B["R2_eq59_order_10"], o1=B["R2_eq59_order_1"])

# %% [markdown]
# What the page does not claim: that the Example 3.1 numbers are measurements or that any fit agrees with
# experiment (the book gives no source), or that "the reaction" has the fitted order; that first or second order is
# excluded without the $C_{A0}$ condition, or that Levenspiel's 1.4 and 1.43 are right or wrong (inside the joint
# region is "consistent", and the fit is in-sample); that the ant or growing-season tables are kinetics, or anything
# about biology; that Arrhenius' law fits any data in the page's own voice (the quotation is the book's); that
# Rawlings and Ekerdt's limits are wrong (the box half-sides reproduce them); causes of the printed
# 185, of the Example 3.2 expressions, of the 7394 or of the 72 (each is a recomputation, no cause is named); that
# $m$ or $B$ is determined by any printed material (the $T^m$ prefactor and $B$ are weakly constrained on the reconstructed design); that pymrm
# adds a result beyond the closed form.

# %% [markdown]
# ## What pymrm adds
#
# Nothing the closed form lacks. pymrm contributes the plug-flow finite-volume model of the fitted law
# (`construct_convflux_upwind`, `construct_div`, `NumJac`, a checked `newton`, `compute_boundary_values` for the outlet,
# `observed_orders` and `residual_check`), which is backward Euler in the residence time. It reproduces the closed
# form at order one, and it shows by the fit through the discrete model that a 60-cell model moves the fitted order by
# a fraction of its standard error. Every headline number is numpy and scipy on the printed tables. The centring step is not new.
# Rawlings and Ekerdt give it for the Arrhenius law (Example 9.1, pp. 518-519: the strong correlation of $\ln k_0$ and
# $E$, the rate constant at a mean temperature in Eq. 9.13, and the limits in both forms), and Froment, De Wilde and
# Bischoff (2011, p. 436) describe it for a propane-cracking fit by Van Damme, Narayanan and Froment (not consulted
# here). The page recomputes Rawlings and Ekerdt's example and applies the same step to Levenspiel's Problems 2.11 and
# 2.13 and, for the order, to Example 3.1.

# %% [markdown]
# ## Reuse
#
# - For another constant-volume batch table use the pieces of `closed_form.py`, not `r2`, which is written for
#   Example 3.1 (charge 10 mol/L, times to 300 s, integers, an order between 1 and 2). `fit_power(t, c, c0)`, with the
#   readings after $t = 0$, fits $\ln k$ and $n$; `nls_stats` gives their covariance `cov`, and
#   `exp(-cov[0, 1]/cov[1, 1])` is the concentration $C_\mathrm{ref}$ at which $\ln k_\mathrm{ref}$ and $n$ are uncorrelated, with
#   $k_\mathrm{ref} = k\,C_\mathrm{ref}^{\,n-1}$.
#   `minimax_c0fixed(t, c, n, c0)` gives, for orders of 1 and above, the smallest possible largest residual at a fixed
#   order, for $k$ between 1e-6 and 1 (tried at orders 0.3 to 3, charges 2 and 10 mol/L; for orders below 1 it stops with a
#   `ValueError`, also before the reactant runs out); compare it with half a unit of the last printed digit of your
#   table. For orders below 1 leave readings after exhaustion out of `fit_power`: it returns nan on them.
#   `closed_form.arrhenius(T, k)` fits $\ln k$ against $1/T$ ($T$ in K, at least three temperatures); its `rho` is the correlation of $\ln k_0$ with the slope
#   $-E/R$, so the correlation with $E$ has the opposite sign. (Tried on a table of two decimals with charge 3 mol/L,
#   order 1.7 and times to 600 s: the order and its standard error agree with the construction, and the box value is
#   below half a unit of the last digit for the true order and above it for order 1.)
# - To report a power-law or Arrhenius fit, give the reference concentration or temperature at which the correlation
#   vanishes in your own fit, the log rate constant there, the slope, the standard error of each and the degrees of
#   freedom. The conventional log prefactor and its standard error follow from these.
# - `model.PlugFlow(k, order, c_in, tau_end, n_tau)` is a first-order upwind plug-flow model with an $n$-th order
#   sink; swap the sink for another rate law by changing `residual`. For orders below 1 use it only while reactant
#   remains: past exhaustion an order-0 sink returns negative concentrations and an order-0.5 sink does not converge.
# - Related pages: `C1.1` (Langmuir-Hinshelwood), `C1.2` (Eley-Rideal), `C1.3` (Mars-van Krevelen, compared there with
#   Boreskov's power law); `C2.8` compares printed Arrhenius lines with the tabulated rate-constant estimates.
#
# ## References
#
# Levenspiel, O. (1999). *Chemical Reaction Engineering*, 3rd ed. Wiley, New York, ISBN 0-471-25424-X. Read for this
# page: Chapter 2, pp. 14-35 (Eqs. 2, 4-6, 34-36, Table 2.1, Figure 2.2, Example 2.3, Problems 2.11 and 2.13);
# Chapter 3, pp. 46-49 (Eqs. 28, 29, 33b), pp. 60-66 (Examples 3.1 and 3.2), pp. 72-74 (Example 3.4).
#
# Froment, G. F., De Wilde, J. and Bischoff, K. B. (2011). *Chemical Reactor Analysis and Design*, 3rd ed. Wiley, p. 436
# (the propane-cracking example; the paper it cites, Van Damme, Narayanan and Froment, *AIChE J.* 21, 1065, 1975, printed there as 1965 on p. 436, was not consulted).
#
# Rawlings, J. B. and Ekerdt, J. G. (2025). *Chemical Reactor Analysis and Design Fundamentals*, 2nd ed., 5th
# printing. Nob Hill Publishing, Santa Barbara, ISBN 978-0-9759377-2-9. Read for this page, as the source of the centring step and as a check: Eq. 5.37
# and $k_0 = A T^B$ (p. 204); Example 9.1, Eqs. 9.9-9.13 (pp. 514-520); Section 9.2.6 (pp. 530-533); Example 9.4 (pp. 537-538).

# %%
# Prose literals of this notebook, README.md, meta.yaml and models.yaml, each
# checked against its claim; then the claims report.
SAYS = {
    "R2_nls_n": ["1.456", "1.46"], "R2_nls_se_n": ["0.081", "0.08"], "R2_nls_dof": ["4"],
    "R2_nls_rho_lnk_n_molL": ["-0.9837"], "R2_nls_rho_lnk_n_SI": ["-0.99930"],
    "R2_nls_se_ratio_lnk_over_lnkref": ["5.57", "5.6"], "R2_nls_Cref_decorrelating_mol_L": ["5.9"],
    "R2_c0free_n": ["1.47"], "R2_c0free_se_n": ["0.085"], "R2_nls_se_ratio_SI": ["26.8"],
    "R3_re91_rho_lnk0_E": ["0.9867"], "R3_re91_se_ratio_lnk0_over_lnkc": ["6.16"],
    "R3_ants_rho_lnk0_E": ["0.99983"], "R3_ants_se_ratio": ["54"],
    "R3_melon_rho_lnk0_E": ["0.999984"], "R3_melon_se_ratio": ["177"],
    "R2_nlslog_se_ratio_lnk_over_lnkref": ["3.8"], "R2_ex32_loglog_se_ratio": ["2.1"], "R2_fraclife_loglog_se_ratio": ["2.5"],
    "R2_c0free_F_n1": ["35"], "R2_c0free_p_n1": ["0.004"], "R2_eq59_rss_mol_L2": ["0.093"], "R2_nls_rss": ["0.094"],
    "R2_eq59_order_10": ["1.27"], "R2_eq59_order_1": ["1.79"],
    "R2_n1_minimax_C0exact_mol_L": ["0.571"], "R2_n1_minimax_C0free_mol_L": ["0.474"],
    "R1_t21_n_within_1hu_codata_27315": ["14"], "R1_t21_n_within_1hu_book_8314_273": ["15"],
    "R1_t21_n_cells": ["16"], "R1_t21_halfunits_2000C_160kJ": ["2.24"], "R3_re91_halfunits_box_E": ["0.41"],
    "fv_order_t300_min": ["0.996"], "v3_n_shift_60_in_se": ["0.20"], "R2_loo_rms_free_mol_L": ["0.178"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"prose literals: {sum(len(v) for v in SAYS.values())} checked against their claims with claims.says")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

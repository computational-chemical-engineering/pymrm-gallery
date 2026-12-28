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
# title: "Zehner and Schlünder's bed conductivity against its own unit cell"
# description: "The Zehner-Schlünder formula is its unit cell with sideways conduction forbidden, a lower bound for that cell. The same cell solved with pymrm conducts more, and with the same uniform gas conductivity it lies above every one of 39 printed measurements, which the formula with a contact term follows with a mean absolute error of 6.3 %."
# categories: [sec:A, struct:S6, tier:T1, data:tier2]
# date: 2026-12-22
# ---
#
# # Zehner and Schlünder's bed conductivity against its own unit cell
#
# **Catalog ID:** `A3.13` · **Structures:** `S6` · **Tier:** T1
#
# The Zehner-Schlünder formula gives the conductivity of a packed bed without flow from the conductivities of
# the solid and the gas and the porosity, and Kandula (2010) prints the unit cell that goes with it. This page
# derives the formula from that cell, solves the same cell with pymrm and compares both with 39 printed rows of
# measurements. **The formula is its unit cell with sideways conduction forbidden, a lower bound for that cell:
# resolved, the cell conducts 44.5 % more (porosity 0.40, conductivity ratio 100), and with point contact and the
# uniform gas conductivity recovered from the printed predictions it lies 21 to 79 % above all 39 measurements,
# which the formula with the contact term of Mou et al. follows to 6.3 % (mean absolute error). So that agreement
# does not show that the heat takes the paths the formula assumes; the page does not establish what brings the
# measured beds down to the formula.** It tests one candidate, the rarefied gas in the narrow gap beside the
# contact, on the six rows of LaNi4.7Al0.3: with accommodation coefficients from Eq. 4 of Mou et al., in which
# this page takes the formula weight of the alloy as the molar mass, it takes the cell
# below the measurements and makes it rise too fast with pressure; radiation is not included.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.28.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A3.13-zehner-schluender-unit-cell"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, checks.find_roots; here checks.observed_orders
# and checks.find_roots.
import re
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Without flow, heat crosses a packed bed through the particles and the gas between them. The gas path is
# short near the contact points, so heat converges there when the solid conducts much better than the gas. The formula of Zehner and Schlünder (1970) is a common closed form for this, also as the
# stagnant part of the conductivity of a bed with flow. `A3.12` treats the older model of Yagi
# and Kunii, several mechanisms partly in series, with a contact-film thickness read from figures. Here a geometry gives a closed form, and the
# page tests that geometry.
#
# Zehner and Schlünder (1970), and Bauer and Schlünder (1978), who added contact and radiation, were not
# read for this page. They are cited through two documents that were:
#
# - **K**: M. Kandula, NASA report KSC-2010-007 (2010), prints the unit cell, the formula and the porosity
#   condition (pp. 6 and 7). It takes the equation of the cell from Cheng and Hsu (1999), also not read.
# - **M**: X. Mou, W. Zhou, Z. Bao and W. Huang, Powder Technology 453, 120604 (2025), prints the formula
#   with a contact term, a correction of the gas conductivity, and tables of measured and predicted
#   conductivities.
#
# K itself notes how simple the model is: "It is remarkable that the one-dimensional representation of this
# model is able to describe the effective conductivity of porous media over such an extended range of
# parameters" (p. 9). K also reports that the formula underpredicts data above a conductivity ratio of
# $10^3$, and that Hsu et al. put this down to the assumption of point contacts (p. 7); it names 2000 as the
# limit on pp. 1 and 3 and "as high as 1200" as satisfactory on p. 9. K compares the formula as well with
# particles in silicone and in epoxy resin (its Figs. 3, 4a, 4b and 4d), where there is no gas, and calls the
# agreement good, excellent or satisfactory (p. 8); its Fig. 4c is quartz sand in air. This page has not
# digitised those points. It puts numbers on the one-dimensional assumption.

# %% [markdown]
# ## The published model
#
# **The cell (K Eq. 8, p. 6).** An inner cylinder of unit radius holds the solid and part of the gas; an
# outer cylinder of radius $R$ holds gas around it. The solid ends at
#
# $$r^2 + \frac{z^2}{[B-(B-1)z]^2} = 1,$$
#
# with $z = 0$ at the mid-plane of the particle and $z = 1$ at the contact plane. $B = 1$ is a sphere.
#
# **The formula (K Eq. 9a, p. 7)**, with $\kappa = k_s/k_g$, $f = \sqrt{1-\varepsilon}$ and $N = 1 - B/\kappa$:
#
# $$\frac{k_e}{k_g} = 1 - f + \frac{2f}{N}\left[\frac{(1-1/\kappa)B}{N^2}\ln\frac{\kappa}{B}
#   - \frac{B+1}{2} - \frac{B-1}{N}\right].$$
#
# **The shape factor.** K Eq. 9b (p. 7) ties $B$ to the porosity; K Eq. 10 and M Eq. 8 fit it:
#
# $$\varepsilon = 1 - \left[\frac{B(3-4B+B^2+2\ln B)}{(B-1)^3}\right]^2, \qquad
#   B \approx 1.25\left(\frac{1-\varepsilon}{\varepsilon}\right)^{10/9} \text{ (spheres)}.$$
#
# **Contact (M Eq. 7, p. 6).** The bracket term is multiplied by $1-\delta$ and $\kappa\,\delta f$ is added.
# M calls $\delta$ "the empirical contact fraction between particles", which "generally equals"
# $1.7\times10^{-3}$ (p. 6).
#
# **Gas correction (M Eqs. 3 to 6, p. 5).** The gas conductivity becomes
# $k_g^* = k_g/[1 + 2(2-\alpha_c)\lambda/(\alpha_c l)]$, with the mean free path $\lambda$ (Eq. 5), the
# accommodation coefficient $\alpha_c = 2M_g/[M_s(1+M_g/M_s)^2]$ (Eq. 4), and one length for all the gas,
# $l = d_{vm}$, the volume mean particle diameter. The formula then uses $\kappa^* = k_s/k_g^*$.
#
# | symbol | code | meaning |
# |---|---|---|
# | $\kappa$, $\varepsilon$, $B$ | `kappa`, `eps`, `b` | conductivity ratio, porosity, shape factor |
# | $k_e/k_g$ (K Eq. 9a, M Eq. 7) | `M.zs_conductivity` | the formula |
# | $k_e/k_g$ of the cell | `M.UnitCell(...).solve(kappa)` | the resolved cell |
# | $\delta$ | `M.DELTA` | contact fraction |
# | $j = 2(2-\alpha_c)\lambda/(\alpha_c d_p)$ | `jump` | gas jump length over the particle diameter |
#
# **What the page derives (not in either source).**
#
# *Strips.* Let heat flow along $z$ only. The strip at radius $r$ is solid up to the interface height
# $z_s = Bs/[1+(B-1)s]$, $s = \sqrt{1-r^2}$, and gas above it, in series. The strips of the inner cylinder
# conduct $\int_0^1 2s\,ds/[1-(1-1/\kappa)z_s]$, and that integral is the bracket of Eq. 9a. The volume of the
# solid gives Eq. 9b when the inner cylinder takes the area fraction $1/R^2 = f$.
#
# *Two bounds.* For isotropic conductivities, an adiabatic side wall and isothermal planes $z = 0$ and
# $z = 1$, a flux field without sideways flow is admissible, so the formula is a lower bound on the
# conductivity of the cell (Thomson's principle). Isothermal horizontal planes give an upper bound
# (Dirichlet's principle). The sign of the difference is therefore a theorem; its size is what the page
# computes.
#
# *Growth.* Near the contact the gas film is $r^2/(2B)$ thick. In the strips it is cut off where it matches
# the resistance $1/\kappa$ of the solid, at $r^2 \sim 2B/\kappa$, which gives $2Bf\ln\kappa$. With sideways
# conduction the solid stays isothermal down to $r \sim 2B/\kappa$, which gives $4Bf\ln\kappa$: twice the
# growth, in the limit of large $\kappa$.

# %% [markdown]
# ## Parameters and assumptions
#
# **CHOSEN by the page:**
#
# - The reference porosity 0.40. Every single number below is for this porosity, with the exact root $B$ of
#   Eq. 9b, unless another one is named. The rows of measurements have their own.
# - Adiabatic side wall and isothermal mid-planes: the conditions under which the formula follows.
# - Two half cells as the domain, and the grids: 256 radial cells in the inner cylinder for single points,
#   128 for the rows, the curves and the roots.
# - A disc of area fraction $\delta$ as one literal reading of the contact fraction. M draws the
#   contact region as a straight column in its graphical abstract (p. 1).
# - The **local gap** as the length in M Eq. 3. M corrects the gas conductivity with the particle size as
#   the length, one value for all the gas. The page's reading puts the local gap width there, so the gas
#   conducts least where the gap is narrowest. The conductivity is then a function of $r$.
# - Every threshold in the claims table. The windows of claims C1 to C17 were fixed before the page was
#   written, after a first solution of the cell by other code; those on the finite-element bracket and the
#   round-off margin were set afterwards; the numbers on the plain harmonic mean are stored values without a
#   threshold.
#
# **Assumed:** point contact unless a disc is named, no radiation, no flow, $\kappa \ge 1$.
#
# **Not tabulated by either source:** the gas conductivities (M takes them from REFPROP and plots them in
# Fig. 11, p. 13, for helium, nitrogen and argon; none for air), the molar mass
# $M_s$ used in Eq. 4 (M, p. 14, refers to its supplementary Table S9, not consulted), and any property of
# air. The page brings in no outside gas conductivity or air property: it recovers $k_g^*$ from the printed
# predictions. Molar masses, where a result needs them, are the page's own.

# %%
EPS = 0.40                                   # reference porosity, CHOSEN
F = np.sqrt(1 - EPS)                         # area fraction of the inner cylinder
B = M.shape_exact(EPS)                       # K Eq. 9b
N_POINT, N_ROWS = 256, 128                   # radial cells in the inner cylinder, CHOSEN
LADDER = (32, 64, 128, 256)
KAPPAS = (10, 100, 1000)                     # conductivity ratios of the headline
M_LANI = 138.905 + 4.7 * 58.693 + 0.3 * 26.982      # g/mol, formula weight of LaNi4.7Al0.3
print(f"B exact {B:.6f}, B fitted {M.shape_fit(EPS):.6f}, outer radius {(1 - EPS)**-0.25:.6f}")

# %% [markdown]
# ## The data
#
# Tables 1, 2 and 3 of M (pp. 2, 15 and 16), typed from the page images. Table 2 holds 17 rows measured by
# Hahne and Kallweit (M's Ref. 46) in nitrogen, argon and helium at 0.11 to 2.62 MPa. Table 3 holds 22 rows
# from four other papers (M's Refs. 15, 23, 25 and 55) in air and argon at atmospheric pressure. Each row
# has the measured conductivity, the predictions of three to five models and their printed relative errors.
# The measurements that Mou et al. made themselves, on the powders of Table 1, are in its figures
# (Figs. 4 to 10 and 12), with three values for LaNi5 at 0.3 MPa in the text (p. 8). This page has not digitised
# the figures and does not use these measurements.
#
# Two printed cells disagree with their own row. In Table 3, SS 304 at 400 °C, the prediction 0.278 has a
# printed error of 5 %, which fits 0.378. In the LaNi5 row at porosity 0.669 the Yagi-Kunii error is printed as
# 48 %, and the row gives 21 %. Apart from the count of printed errors (R7), neither column enters the results
# below; the files keep the printed digits.

# %%
t1, t2, t3 = (load_data(f"mou2025-table{i}.csv", page=PAGE) for i in (1, 2, 3))
rows = pd.concat([t2, t3], ignore_index=True)
IS_T2 = np.arange(len(rows)) < len(t2)
MODELS = ("YK", "modified_KS", "MS", "ZBS", "modified_SZBS")
print(cite_data(load_meta("mou2025-table2.csv", page=PAGE)))
print(f"{len(t2)} + {len(t3)} = {len(rows)} rows")
display(rows.groupby(["material", "gas"], sort=False).agg(
    rows=("k_exp", "size"), k_s=("k_s", "max"), d_p_min=("d_p_um", "min"), d_p_max=("d_p_um", "max"),
    eps_min=("eps", "min"), eps_max=("eps", "max"), k_min=("k_exp", "min"), k_max=("k_exp", "max")))

# %% [markdown]
# ## PyMRM implementation
#
# The cell is a steady conduction problem on an $(r, z)$ grid,
# $\frac1r\partial_r(r k\,\partial_r T) + \partial_z(k\,\partial_z T) = 0$, with `construct_grad` and
# `construct_div` (`nu=1` along $r$, `nu=0` along $z$). It is linear, so one sparse solve is enough. Three
# choices matter:
#
# - **Two half cells.** The domain runs from one particle mid-plane to the next, $0 \le z \le 2$, so the
#   contact plane is an interior face. The gas film beside the contact is thinner than any wall cell would
#   be, and a wall gradient there would span solid and gas.
# - **Faces on the interface.** The $r$ faces cluster at the axis and the $z$ faces are the interface heights
#   at those radii, so the interface passes through cells corner to corner.
# - **Segment resistance.** The conductivity of a face is the series resistance of the segment between the
#   two cell centres, cut where the interface crosses it. This extends the harmonic mean to an interface
#   that does not lie on the face; what the plain harmonic mean does is measured under Validation.
#
# The second route is a finite-element solution fitted to the interface, in plain NumPy and SciPy, solved
# twice: for the temperature (an upper bound on the conductivity) and for the stream function (a lower
# bound).

# %%
CELL_DEFAULTS = dict(b=None, jump=0.0, lateral=True, dtype=float, contact_radius=0.0, beta=5.0,
                     face_mean="segment", aligned=True, r_out=None)


@lru_cache(maxsize=None)
def _cell(kappa, eps, n, options):
    return M.cell_conductivity(kappa, eps, n=n, **dict(options))


def cell(kappa, eps=EPS, n=N_POINT, **kw):
    """``k_e/k_g`` of the resolved cell, solved once per set of arguments in this run."""
    return _cell(kappa, eps, n, tuple(sorted((CELL_DEFAULTS | kw).items())))


@lru_cache(maxsize=None)
def _bracket(kappa, m, flow_factor):
    return M.fem_bounds(kappa, EPS, B, m=m, kappa_flow=flow_factor * kappa)


def bracket(kappa, m=8, flow_factor=1.0):
    """Finite-element lower and upper bound at the reference porosity."""
    return _bracket(kappa, m, flow_factor)


@lru_cache(maxsize=None)
def _crossing(kappa, eps, jump_scale, n):
    return M.crossing_jump(kappa, eps, n=n, jump_scale=jump_scale)


def crossing(kappa, eps=EPS, jump_scale=1.0, n=N_ROWS):
    return _crossing(kappa, eps, jump_scale, n)


def zs(kappa, **kw):
    return M.zs_conductivity(kappa, EPS, B, **kw)


DISC = dict(contact_radius=np.sqrt(M.DELTA), beta=6.0)      # a disc of area fraction delta
measured, predicted = rows["k_exp"].to_numpy(), rows["pred_modified_SZBS"].to_numpy()
k_gas = np.array([M.gas_conductivity(*x) for x in zip(rows["k_s"], rows["eps"], predicted)])
kappa_rows = rows["k_s"].to_numpy() / k_gas
k_cell = M.rows_cell(rows, k_gas, n=N_ROWS)
k_cell_fit = M.rows_cell(rows, k_gas, n=N_ROWS, shape=M.shape_fit)      # fitted B in the cell

# the factor on k_g* at which the cell meets each measurement: ranked on a coarse grid, both ends refined
_f = [M.gas_factor_needed(*x, n=32) for x in zip(rows["k_s"], rows["eps"], k_gas, measured)]
FACTOR_ROWS = (int(np.argmin(_f)), int(np.argmax(_f)))


def factors_needed(lateral=True):
    return [M.gas_factor_needed(rows["k_s"][i], rows["eps"][i], k_gas[i], measured[i], n=N_ROWS,
                                lateral=lateral) for i in FACTOR_ROWS]


factor_min, factor_max = factors_needed()
print(f"solved the {len(rows)} rows at n = {N_ROWS}; (here {time.time() - T_START:.0f} s so far)")

# %% [markdown]
# **Check values.** A separate script (NumPy and SciPy, no pymrm and no code of this page) computed the
# table `data/check_values.csv`. The page's functions must reproduce every row within its tolerance before
# the first claim is made. The rows on the resolved cell, the disc, the local gap and the crossings test the
# finite volumes against a finite-element code. The formula rows test Eq. 9a as typed. The rows on table sums, upper bounds, molar
# masses, mean free paths and recovered gas conductivities apply the same arithmetic twice: they guard the
# transcription only.

# %%
def check_quantities():
    """The page's value for every row of the check table."""
    q = {"B_exact_eps0.40": B, "B_fit_eps0.40": M.shape_fit(EPS),
         "closed_fitB_k100": M.zs_conductivity(100, EPS, M.shape_fit(EPS)), "closed_at_kappa_eq_B": zs(B)}
    for k in (3, 10, 100, 500, 1000, 10000):
        q |= {f"closed_k{k}": zs(k), f"upper_k{k}": M.upper_bound(k, B, EPS), f"cell_k{k}": cell(k),
              f"ratio_k{k}": cell(k) / zs(k)}
    per_log = np.log(10) * B * F
    q["slope_closed_1e3_1e4"] = (zs(10000) - zs(1000)) / per_log
    q["slope_cell_1e3_1e4"] = (cell(10000) - cell(1000)) / per_log
    for k in (100, 500, 1000):
        term = zs(k, delta=M.DELTA) - zs(k)
        q |= {f"cell_disc_k{k}": cell(k, **DISC), f"closed_contact_part_k{k}": term,
              f"disc_gain_ratio_k{k}": (cell(k, **DISC) - cell(k)) / term, f"jump_star_k{k}": crossing(k)}
    q |= {f"cell_jump_k{k}_j{j:g}": cell(k, jump=j) for k in (100, 1000) for j in (1e-4, 1e-3, 1e-2)}
    q["jump_star_k100_eps0.53"] = crossing(100, 0.53)
    return q | row_quantities() | gas_quantities()


def row_quantities():
    """Rows of the check table that belong to the printed tables."""
    fit = np.array([M.shape_fit(e) / M.shape_exact(e) - 1 for e in rows["eps"]])
    formula = k_gas * [M.zs_conductivity(k, e) for k, e in zip(kappa_rows, rows["eps"])]
    excess, over, zbs = k_cell / measured - 1, k_cell / formula, rows["pred_ZBS"].to_numpy()
    q = {"B_fit_error_min_rows": fit.min(), "B_fit_error_max_rows": fit.max(),
         "kappa_min_rows": kappa_rows.min(), "kappa_max_rows": kappa_rows.max(),
         "rows_formula_below_measured": np.sum(predicted < measured),
         "cell_excess_min": excess.min(), "cell_excess_max": excess.max(), "cell_excess_mean": excess.mean(),
         "cell_excess_min_fitB": (k_cell_fit / measured - 1).min(),
         "cell_over_closed_min_rows": over.min(), "cell_over_closed_max_rows": over.max(),
         "kg_factor_needed_min": factor_min, "kg_factor_needed_max": factor_max}
    q |= {f"kgstar_row{i}": k_gas[i - 1] for i in (1, 4, 8, 12, 18, 27, 32, 39)}
    for tag, sel in (("T2", IS_T2), ("T3", ~IS_T2), ("all", IS_T2 | True)):
        dev = predicted[sel] / measured[sel] - 1
        q |= {f"formula_mape_{tag}": np.abs(dev).mean(), f"formula_mean_{tag}": dev.mean(),
              f"zbs_mape_{tag}": np.abs(zbs[sel] / measured[sel] - 1).mean()}
    for corner, half in (("", 0.0), ("corner_", M.HALF_UNIT)):
        for (material, gas), x in M.pressure_rise(t2, "pred_modified_SZBS", half).items():
            q[f"rise_fraction_{corner}{material[:4].strip()}_{gas}"] = x
    audit = M.error_audit(rows, MODELS)
    q |= {"re_cells": len(audit), "re_cells_outside": sum(a["excess"] > 0 for a in audit)}
    for tag, mass in (("formula", M_LANI), ("mean_atom", M_LANI / 6), ("none", None)):
        q[f"pairs_consistent_{tag}"] = sum(x >= 0 for x in M.pair_overlaps(t2, mass).values())
    lani = t2.index[t2["material"] == "LaNi4.7Al0.3"]
    hwt = [t2.index[(t2["material"] == "HWT 5800") & (t2["gas"] == t2["gas"][i])
                    & (t2["p_MPa"] == t2["p_MPa"][i])][0] for i in lani]
    plain = np.array([k_gas[h] * M.zs_conductivity(t2["k_s"][i] / k_gas[h], t2["eps"][i],
                      M.shape_fit(t2["eps"][i]), M.DELTA) for h, i in zip(hwt, lani)])
    return q | {"lani_mape_modified": np.abs(predicted[lani] / measured[lani] - 1).mean(),
                "lani_mape_unmodified": np.abs(plain / measured[lani] - 1).mean()}


def gas_quantities():
    """Rows of the check table on the gas correction (M Eqs. 3 to 5 at the printed range ends)."""
    q = {"alpha_He_on_iron": M.accommodation(M.GAS_MASS["He"], 55.845)}
    for gas, (low, high) in M.ALPHA_RANGE.items():
        mfp = M.mean_free_path(gas, 0.3)
        q |= {f"Ms_max_{gas}": M.molar_mass_from_alpha(M.GAS_MASS[gas], low),
              f"Ms_min_{gas}": M.molar_mass_from_alpha(M.GAS_MASS[gas], high), f"mfp_{gas}_0.3MPa_m": mfp,
              f"jump_min_{gas}_0.3MPa": M.jump_length(high, mfp, t1["d_vm_um"].max() * 1e-6),
              f"jump_max_{gas}_0.3MPa": M.jump_length(low, mfp, t1["d_vm_um"].min() * 1e-6)}
    return q


CHECK = check_quantities()
deviation = assert_check_values(CHECK, page=PAGE)

# %% [markdown]
# **Studies behind the claims.** Each function below returns the numbers of one or more claims, and takes its
# possible defects as arguments, so that the break table at the end runs the same code.

# %%
CURVE = (3, 5, 10, 20, 50, 100, 200, 500, 1000)
FORMULA_KAPPAS = (3, 10, 100, 500, 1000, 10000)


def study_formula(b_shape=None, squared=True):
    gaps = [abs(zs(k) / M.strip_integral(k, B, EPS, b_shape) - 1) for k in FORMULA_KAPPAS]
    return {"c1_strip_gap": max(gaps),
            "c2_porosity_gap": abs(1 - M.volume_fraction_quad(B) ** (2 if squared else 1) - EPS)}


def study_no_lateral(lateral=False):
    return {f"c3_gap_k{k}": abs(cell(k, lateral=lateral) / zs(k) - 1) for k in (100, 1000)}


def ladder(kappa, **kw):
    """Values, self-convergence orders and the Richardson limit for order 2."""
    out = observed_orders(lambda n: cell(kappa, n=n, **kw), LADDER)
    v = np.asarray(out["values"], dtype=float)
    return v, np.asarray(out["orders"], dtype=float), v[-1] + (v[-1] - v[-2]) / 3


def study_ladder(**kw):
    q = {}
    for k in KAPPAS:
        _, orders, limit = ladder(k, **kw)
        q |= {f"c4_order_k{k}": orders[-1], f"c5_limit_gap_k{k}": abs(limit / bracket(k)[1] - 1)}
    return q


def study_roundoff(dtype=float):
    """Heat balance over the z faces, antisymmetry, and the finest grid difference over the former."""
    s = M.UnitCell(EPS, B, n=N_ROWS).solve(1000, dtype=dtype)
    step = abs(cell(1000, n=N_POINT) / cell(1000, n=N_ROWS) - 1)
    return {"c4_roundoff_margin": step / s["flux_spread"], "c4_flux_spread": s["flux_spread"],
            "c4_antisymmetry": s["antisymmetry"]}


def study_bracket(flow_factor=1.0):
    pairs = {k: bracket(k, flow_factor=flow_factor) for k in (3, *KAPPAS)}
    return {"c6_bracket_width": max((up / lo - 1 for lo, up in pairs.values()), key=abs),
            "c6_fem_lower_excess": min(lo / zs(k) - 1 for k, (lo, _) in pairs.items())}


def study_curve(jump=0.0, weight="sqrt"):
    k_e = np.array([cell(k, n=N_ROWS, jump=jump) for k in CURVE])
    return {"c6_min_excess": (k_e / [zs(k) for k in CURVE] - 1).min(),
            "c6_over_upper": (k_e / [M.upper_bound(k, B, EPS, weight) for k in CURVE]).max()}


def study_headline(lateral=True):
    q = {f"c7_ratio_k{k}": cell(k, lateral=lateral) / zs(k) for k in KAPPAS}
    q["c7_excess_k100"] = q["c7_ratio_k100"] - 1
    return q | {f"c7_cell_k{k}": cell(k, lateral=lateral) for k in KAPPAS}


def study_growth(lateral=True, weight="sqrt"):
    per_log = np.log(10) * B * F
    return {"c8_slope_cell": (cell(10000, lateral=lateral) - cell(1000, lateral=lateral)) / per_log,
            "c8_slope_formula": (zs(10000, weight=weight) - zs(1000, weight=weight)) / per_log}


def study_formula_rows(column="modified_SZBS"):
    dev = np.abs(rows[f"pred_{column}"].to_numpy() / measured - 1)
    return {"c9_mape_all": dev.mean(), "c9_mape_T2": dev[IS_T2].mean(), "c9_mape_T3": dev[~IS_T2].mean(),
            "c21_err_max": dev.max()}


def study_default(column=None):
    """Mean error of the default call of the formula (exact B, no contact) with ``k_g*``."""
    k_e = (k_gas * [M.zs_conductivity(k, e) for k, e in zip(kappa_rows, rows["eps"])] if column is None
           else rows[f"pred_{column}"].to_numpy())
    return {"c9_mape_default": np.abs(k_e / measured - 1).mean()}


def study_identity(delta=M.DELTA):
    back = [k * M.zs_conductivity(ks / k, e, M.shape_fit(e), delta)
            for k, ks, e in zip(k_gas, rows["k_s"], rows["eps"])]
    return {"c9_identity_gap": np.abs(np.array(back) / predicted - 1).max()}


FORMULA_ROWS = k_gas * [M.zs_conductivity(k, e) for k, e in zip(kappa_rows, rows["eps"])]


def study_cell_rows(lateral=True, k_scale=1.0, n=N_ROWS):
    same = lateral and k_scale == 1.0 and n == N_ROWS
    k_e = k_cell if same else M.rows_cell(rows, k_scale * k_gas, n, lateral=lateral)
    excess, over = k_e / measured - 1, k_e / FORMULA_ROWS
    return {"c10_excess_min": excess.min(), "c10_excess_max": excess.max(), "c10_excess_mean": excess.mean(),
            "c10_rows_above": int((excess > 0).sum()),
            "c10_ratio_min": over.min(), "c10_ratio_max": over.max()}


def study_fit_cell(k_scale=1.0, n=N_ROWS):
    k_e = (k_cell_fit if k_scale == 1.0 and n == N_ROWS
           else M.rows_cell(rows, k_scale * k_gas, n, shape=M.shape_fit))
    excess = k_e / measured - 1
    return {"c21_fitB_min": excess.min(), "c21_fitB_rows": int((excess > 0).sum())}


KG_SETS = {"N2": "nitrogen", "Ar": "argon", "He": "helium"}
ROOM = (rows["T_C"] <= 25).to_numpy()


def study_kg(delta=M.DELTA):
    """Range of the recovered gas conductivity per gas, on the rows at 20 to 25 C."""
    k = np.array([M.gas_conductivity(*x, delta) for x in zip(rows["k_s"], rows["eps"], predicted)])
    q = {}
    for gas in KG_SETS:
        x = k[ROOM & (rows["gas"] == gas).to_numpy()]
        q |= {f"c21_kg_{gas}_low": x.min(), f"c21_kg_{gas}_high": x.max()}
    air, nacl = (rows["gas"] == "Air").to_numpy(), (rows["material"] == "NaCl").to_numpy()
    for name, sel in (("airNaCl", air & nacl), ("airOther", air & ~nacl & ROOM)):
        q |= {f"c24_kg_{name}_low": k[sel].min(), f"c24_kg_{name}_high": k[sel].max()}
    for mat, key in (("Ti6Al4V", "Ti6Al4V"), ("IN 718", "IN718"), ("SS 304", "SS304")):
        sel = ((rows["gas"] == "Ar") & (rows["material"] == mat) & (rows["T_C"] == 25)).to_numpy()
        assert sel.sum() == 1
        q[f"c24_kg_Ar25_{key}"] = k[sel][0]
    return q


LANI = np.flatnonzero(rows["material"] == "LaNi4.7Al0.3")


def study_gap(mass=M_LANI, n=N_ROWS):
    """The LaNi4.7Al0.3 rows with M Eqs. 3 to 5, ``mass`` as M_s and the local gap: deficit of the cell."""
    below = []
    for i in LANI:
        r = rows.iloc[i]
        j = M.jump_length(M.accommodation(M.GAS_MASS[r["gas"]], mass), M.mean_free_path(r["gas"], r["p_MPa"]),
                          r["d_p_um"] * 1e-6)
        k0 = k_gas[i] * (1 + j)
        below.append(1 - k0 * cell(r["k_s"] / k0, r["eps"], n=n, jump=j) / measured[i])
    return {"c20_gap_low": min(below), "c20_gap_high": max(below)}


LANI_P = {g: (rows["p_MPa"][LANI][(rows["gas"] == g)[LANI]].min(), rows["p_MPa"][LANI][(rows["gas"] == g)[LANI]].max())
          for g in ("N2", "Ar")}


def study_gap_rise(mass=M_LANI, n=N_ROWS, last=-1):
    """Rise with pressure of the cell with the local gap and of the measurement, LaNi4.7Al0.3 in N2 and Ar.

    From the lowest pressure to the highest one (``last=-1``) or the next lower one (``last=-2``)."""
    cells = []
    for i in LANI:
        r = rows.iloc[i]
        j = M.jump_length(M.accommodation(M.GAS_MASS[r["gas"]], mass), M.mean_free_path(r["gas"], r["p_MPa"]),
                          r["d_p_um"] * 1e-6)
        k0 = k_gas[i] * (1 + j)
        cells.append(k0 * cell(r["k_s"] / k0, r["eps"], n=n, jump=j))
    q = {}
    for gas in ("N2", "Ar"):
        order = sorted((j for j, i in enumerate(LANI) if rows["gas"].iloc[i] == gas),
                       key=lambda j: rows["p_MPa"].iloc[LANI[j]])
        lo, hi = order[0], order[last]
        q[f"c23_rise_cell_{gas}"] = cells[hi] - cells[lo]
        q[f"c23_rise_meas_{gas}"] = measured[LANI[hi]] - measured[LANI[lo]]
    return q


def study_sphere(b=1.0, eps_min=1 / 3, lateral=True):
    """Cell with shape factor ``b`` in the outer cylinder that gives a sphere the porosity of the bed.

    Excess over the formula at the reference porosity, and over the measurement on the rows with porosity
    above ``eps_min`` (the sphere fits the cylinder only above 1/3). ``c19_sphere_own_strips_k100`` is the
    excess over the strips through the same sphere cell; ``lateral=False`` forbids sideways conduction in it."""
    def outer(eps):
        return np.sqrt(2 / 3 / (1 - eps))

    q = {f"c19_sphere_eq_k{k}": cell(k, b=b, r_out=outer(EPS)) / zs(k) - 1 for k in (100, 1000)}
    strips = M.strip_integral(100, b, 1 - outer(EPS) ** -4)       # inner cylinder: 1/R_o^2 of the area
    q["c19_sphere_own_strips_k100"] = cell(100, b=b, r_out=outer(EPS), lateral=lateral) / strips - 1
    excess = np.array([k * cell(k_s / k, eps, n=N_ROWS, b=b, r_out=outer(eps)) / k_m - 1
                       for k, k_s, eps, k_m in zip(k_gas, rows["k_s"], rows["eps"], measured) if eps > eps_min])
    return q | {"c19_sphere_eq_rows_min": excess.min(), "c19_sphere_eq_rows_max": excess.max(),
                "c19_sphere_eq_rows_mean": excess.mean(), "c19_sphere_eq_rows_above": int((excess > 0).sum()),
                "c19_sphere_eq_rows_n": len(excess)}


def study_factors(lateral=True):
    low, high = (factor_min, factor_max) if lateral else factors_needed(lateral=False)
    return {"c10_factor_min": low, "c10_factor_max": high}


def study_disc(radius=DISC["contact_radius"]):
    return {f"c11_gain_k{k}": (cell(k, contact_radius=radius, beta=DISC["beta"]) - cell(k))
            / (zs(k, delta=M.DELTA) - zs(k)) for k in (100, 500, 1000)}


def study_crossing(jump_scale=1.0, n=N_ROWS):
    return {f"c12_jump_k{k}": crossing(k, jump_scale=jump_scale, n=n) for k in (100, 500, 1000)}


def study_powders(alpha=None):
    """Smallest jump length at 0.3 MPa and 20 C from the printed ends (largest alpha, largest d_vm)."""
    d = t1["d_vm_um"].max() * 1e-6
    j = min(M.jump_length(alpha or high, M.mean_free_path(gas, 0.3), d)
            for gas, (_, high) in M.ALPHA_RANGE.items())
    return {"c13_jump_min": j, "c13_margin": j / crossing(100, 0.53)}


def study_rise(column="modified_SZBS"):
    rise = M.pressure_rise(t2, f"pred_{column}")
    x = list(rise.values())
    # the helium series with the largest fraction: the shortfall in its measured rise that gives one third
    key = max((k for k in rise if k[1] == "He"), key=rise.get)
    g = t2[(t2["material"] == key[0]) & (t2["gas"] == key[1])]
    low, high = g.loc[g["p_MPa"].idxmin()], g.loc[g["p_MPa"].idxmax()]
    shift = (high["k_exp"] - low["k_exp"]) - 3 * (high[f"pred_{column}"] - low[f"pred_{column}"])
    return {"c22_he_shift": shift, "c22_he_share": shift / high["k_exp"],
            "c14_worst_corner": max(M.pressure_rise(t2, f"pred_{column}", M.HALF_UNIT).values()),
            "c14_rise_min": min(x), "c14_rise_max": max(x)}


def study_pairs(mass=M_LANI):
    return {"c15_pairs": sum(x >= 0 for x in M.pair_overlaps(t2, mass).values())}


def study_mass_range(unknown=(56.0, 610.0)):
    """Molar masses of LaNi4.7Al0.3 at the two ends of the range in which every pair has one ``k_g``."""
    res = find_roots(lambda m: min(M.pair_overlaps(t2, m, unknown).values()), 100, 2000, n_scan=16,
                     log=True, xtol=1e-8)
    low, high = res["roots"] if len(res["roots"]) == 2 and not len(res["failed"]) else (np.nan, np.nan)
    return {"c15_ms_low": low, "c15_ms_high": high}


def study_audit(repair=False, models=MODELS):
    r = rows.copy()
    if repair:
        r.loc[r["pred_modified_KS"] == 0.278, "pred_modified_KS"] = 0.378
    audit = M.error_audit(r, models)
    return {"c16_outside": sum(a["excess"] > 0 for a in audit), "c16_cells": len(audit)}


def study_fit(m=10 / 9):
    dev = [M.shape_fit(e, m=m) / M.shape_exact(e) - 1 for e in rows["eps"]]
    return {"c17_fit_low": min(dev), "c17_fit_high": max(dev)}


def study_face(face_mean="harmonic"):
    q = {}
    for k in (100, 1000):
        v, orders, _ = ladder(k, face_mean=face_mean)
        q |= {f"c18_order_k{k}": orders[-1], f"c18_error_k{k}": v[-1] / bracket(k)[1] - 1}
    q["c18_error_ignoring"] = cell(1000, n=N_ROWS, face_mean=face_mean, aligned=False) / bracket(1000)[1] - 1
    return q


STUDIES = (study_formula, study_no_lateral, study_ladder, study_roundoff, study_bracket, study_curve,
           study_headline, study_growth, study_formula_rows, study_identity, study_cell_rows, study_factors,
           study_disc, study_crossing, study_powders, study_rise, study_pairs, study_audit, study_fit,
           study_face, study_default, study_fit_cell, study_kg, study_gap, study_gap_rise, study_sphere, study_mass_range)
D = {}
for study in STUDIES:
    D |= study()
print(f"{len(D)} numbers; (here {time.time() - T_START:.0f} s so far)")

# %% [markdown]
# ## Results

# %%
say("""**In short, at porosity 0.40 unless said otherwise.**

1. The formula is the conductance of its cell with sideways conduction forbidden, a lower bound for that cell.
2. The resolved cell conducts <<a:.1%>> more at a conductivity ratio of 10, <<b:.1%>> more at 100 and
   <<c:.1%>> more at 1000.
3. With the same uniform gas conductivity the resolved cell lies <<lo:.1%>> to <<hi:.1%>> above the
   measurement on <<n>> of <<tot>> printed rows (each at its own porosity). The formula with M's contact term
   follows the same rows with a mean absolute error of <<m:.1%>>.
4. **So this agreement is no evidence that the heat takes the paths the formula assumes, and the page does
   not establish what makes up the rest of the difference.** A sphere of the same porosity in the cell
   exceeds the formula by 9.8 % only (ratio 100), because it conducts less than the flattened body also when
   sideways conduction is forbidden. Sideways conduction matters as much for it: the sphere cell exceeds its own
   strips by 48 % (R2).
   With a local
   gap in the gas correction, a jump length of <<j1:.2%>> of the particle diameter would bring the cell down
   to the formula at a ratio of 1000, and <<j2:.2%>> at 100. For the six rows of LaNi4.7Al0.3 every input is
   printed or recovered except the molar masses, which the page supplies. With M's Eqs. 3 to 5, the formula weight as $M_s$ and the local gap as the length,
   the cell lies <<g0:.1%>> to <<g1:.1%>> below the measurement. Taken alone, this candidate has the right
   sign and is too large there. It also rises too strongly with pressure: for LaNi4.7Al0.3 the cell with the local gap
   rises by <<rn:.3f>> W/m/K in nitrogen (<<pn0:.2f>> to <<pn1:.2f>> MPa) and by <<ra:.3f>> in argon
   (<<pa0:.2f>> to <<pa1:.2f>> MPa), where the measurements rise by <<mn:.3f>> and <<ma:.3f>>. With point contact
   and these accommodation coefficients it is therefore not the explanation. The page does not claim a cause.""",
    rn=D["c23_rise_cell_N2"], ra=D["c23_rise_cell_Ar"], mn=D["c23_rise_meas_N2"], ma=D["c23_rise_meas_Ar"],
    pn0=LANI_P["N2"][0], pn1=LANI_P["N2"][1], pa0=LANI_P["Ar"][0], pa1=LANI_P["Ar"][1],
    a=D["c7_ratio_k10"] - 1, b=D["c7_ratio_k100"] - 1, c=D["c7_ratio_k1000"] - 1, lo=D["c10_excess_min"],
    hi=D["c10_excess_max"], n=D["c10_rows_above"], tot=len(rows), m=D["c9_mape_all"],
    j1=D["c12_jump_k1000"], j2=D["c12_jump_k100"], g0=D["c20_gap_low"], g1=D["c20_gap_high"])

# %% [markdown]
# ### R1. The formula from the cell

# %%
print(" kappa   formula (Eq. 9a)   strips (quadrature)   relative gap")
for k in FORMULA_KAPPAS:
    q = M.strip_integral(k, B, EPS)
    print(f"{k:6d}   {zs(k):14.8f}   {q:17.8f}     below 1e-10 (here {abs(zs(k) / q - 1):.0e})")
say("""The strip integral returns Eq. 9a, and the volume of the solid of Eq. 8 returns the porosity of Eq. 9b
(gap below 1e-10, here <<g:.0e>>). Kandula prints both equations without this step. At $\\kappa = B$ the formula is a removable
0/0 with the value <<v:.5f>>; the printed rows, with $\\kappa^*$ from <<k0:.0f>> to <<k1:.0f>>, stay far from it.

The fit of $B$ is <<f0:.1%>> to <<f1:.1%>> off the exact root over the porosities of the <<n>> rows. The formula
is therefore used with the fit where M used it (to recover $k_g^*$), and the cell with the exact root.""",
    g=D["c2_porosity_gap"], v=zs(B), k0=kappa_rows.min(), k1=kappa_rows.max(), f0=D["c17_fit_low"],
    f1=D["c17_fit_high"], n=len(rows))

# %% [markdown]
# ### R2. The resolved cell

# %%
def draw_cell(ax, kappa=100, n=N_ROWS):
    """Temperature of the resolved cell, its interface and isotherms."""
    c = M.UnitCell(EPS, B, n=n)
    s = c.solve(kappa)
    mesh = ax.pcolormesh(c.r_f, c.z_f, s["T"].T, cmap="viridis", shading="flat", rasterized=True)
    ax.contour(c.r_c, c.z_c, s["T"].T, levels=np.linspace(0.05, 0.95, 19), colors="w", linewidths=0.6)
    r = np.linspace(0, 1, 400)
    for sign in (-1, 1):
        ax.plot(r, 1 + sign * M.gas_film(r, B), "k", lw=1.6)
    ax.axvline(1, color="k", lw=0.8, ls=":")
    ax.set(xlabel="r", ylabel="z", title=f"temperature, ratio {kappa}, porosity {EPS:.2f}", aspect="equal")
    ax.grid(False)
    return mesh


k_line = np.geomspace(1, 1000, 60)
k_dots = np.array([1, 2, *CURVE], dtype=float)
cell_dots = np.array([cell(k, n=N_ROWS) for k in k_dots])
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [0.9, 1.2, 1.1]})
fig.colorbar(draw_cell(axes[0]), ax=axes[0], shrink=0.85)
axes[1].plot(k_line, [M.upper_bound(k, B, EPS) for k in k_line], "C7--", label="upper bound (isothermal planes)")
axes[1].plot(k_dots, cell_dots, "C0o-", label="resolved cell (pymrm)")
axes[1].plot(k_line, [zs(k) for k in k_line], "C3", label="formula = lower bound (strips)")
axes[1].set(xscale="log", yscale="log", xlabel="solid to gas conductivity ratio", ylabel="$k_e/k_g$",
            title=f"porosity {EPS:.2f}")
axes[1].legend(fontsize=8)
axes[2].plot(k_dots, cell_dots / [zs(k) for k in k_dots], "C0o-")
axes[2].set(xscale="log", xlabel="solid to gas conductivity ratio", ylabel="resolved cell / formula",
            title=f"porosity {EPS:.2f}")
fig.tight_layout()
plt.show()

print(f"porosity {EPS:.2f}, n = {N_POINT}\n kappa   formula   resolved cell   upper bound   cell/formula")
for k in (3, 10, 100, 500, 1000):
    print(f"{k:6d}  {zs(k):8.4f}   {cell(k):10.4f}   {M.upper_bound(k, B, EPS):12.3f}   {cell(k) / zs(k):10.4f}")
say("""In the left panel the isotherms (white) in the solid bend towards the contact: heat converges on the narrow gap, which
strips along $z$ do not allow. Over the ratios 3 to 1000 the resolved cell exceeds the formula by at least
<<e:.1%>> (at the lowest ratio), and its largest value relative to the upper bound is <<u:.3f>>. The sign follows from the bounds, for
isotropic conduction with an adiabatic side wall and isothermal mid-planes; the size is the result.""",
    e=D["c6_min_excess"], u=D["c6_over_upper"])
say("""The comparison with the formula depends on the body in the cell. Near the contact the gas film is
$r^2/(2B)$, at porosity 0.40 <<x:.2f>> times that of a sphere. A sphere ($B = 1$) has the porosity of the bed
in an outer cylinder of radius $R_o$, with $R_o^2 = (2/3)/(1-\\varepsilon)$ in units of the particle radius.
It fits only for $\\varepsilon > 1/3$. At porosity 0.40 this sphere lies <<a:.1%>> above the formula at a ratio
of 100 and <<b:.1%>> at 1000, where the cell with the flattened body lies <<a0:.1%>> and <<b0:.1%>> above.

Of the <<tot>> printed rows, <<n>> have a porosity above 1/3. There, with the same recovered gas
conductivity, the sphere lies from <<lo:.1%>> below to <<hi:.1%>> above the measurement, on average
<<m:.1%>> above, and above it on <<na>> rows. So the sphere takes away most of the excess over the formula
and part of the excess over the measurements, not all of it. It does so because its strips conduct less, not
because sideways conduction matters less: at a ratio of 100 the sphere cell lies <<s:.1%>> above its own strips.""", x=1 / B, a=D["c19_sphere_eq_k100"],
    b=D["c19_sphere_eq_k1000"], a0=D["c7_ratio_k100"] - 1, b0=D["c7_ratio_k1000"] - 1, tot=len(rows),
    n=D["c19_sphere_eq_rows_n"], lo=-D["c19_sphere_eq_rows_min"], hi=D["c19_sphere_eq_rows_max"],
    s=D["c19_sphere_own_strips_k100"], m=D["c19_sphere_eq_rows_mean"], na=D["c19_sphere_eq_rows_above"])

# %% [markdown]
# ### R3. Growth with the conductivity ratio

# %%
per_log = np.log(10) * B * F
slope_low = (bracket(10000)[0] - bracket(1000)[1]) / per_log
slope_high = (bracket(10000)[1] - bracket(1000)[0]) / per_log
assert slope_high < D["c8_slope_cell"] < slope_high + 0.05
say("""Between ratios of $10^3$ and $10^4$ the slope $d(k_e/k_g)/d\\ln\\kappa$, in units of $Bf$, is <<f:.3f>> for the
formula and <<c:.2f>> for the resolved cell. The finite-element bounds at the two ratios allow <<s0:.2f>> to
<<s1:.2f>>; the grid error at $10^4$ puts the pymrm value just above that. The limits derived above are 2 and 4:
in the limit of a large ratio the cell grows twice as fast with $\\ln\\kappa$.""",
    f=D["c8_slope_formula"], c=D["c8_slope_cell"], s0=slope_low, s1=slope_high)

# %% [markdown]
# ### R4. The 39 printed rows
#
# M gives no table of the gas conductivity; its Fig. 11 (p. 13) plots it for helium, nitrogen and argon at
# 20 and 60 °C and 0.3 to 4.0 MPa. This page has not digitised that figure. It inverts M Eq. 7, with the fitted $B$ and
# $\delta = 1.7\times10^{-3}$, for the $k_g^*$ that returns each printed prediction. **For the formula this is
# an identity**: it gives back the printed prediction by construction, so its agreement with the data is that
# of M's printed column. The comparison of the resolved cell with the data is not an identity: it takes the
# same $k_g^*$, $k_s$ and porosity, has a point contact, and nothing is adjusted.

# %%
fig, ax = plt.subplots(figsize=(6.2, 5.4))
line = np.array([0.1, 2.3])
ax.plot(line, line, "k", lw=1)
for sel, mark, label in ((IS_T2, "o", "Table 2"), (~IS_T2, "s", "Table 3")):
    ax.plot(measured[sel], predicted[sel], "C3" + mark, ms=5, label=f"formula, {label}")
    ax.plot(measured[sel], k_cell[sel], "C0" + mark, ms=5, mfc="none", label=f"resolved cell, {label}")
ax.set(xscale="log", yscale="log", xlabel="measured conductivity, W/m/K", ylabel="computed conductivity, W/m/K",
       title=f"{len(rows)} rows of Mou et al. (2025)")
ax.legend(fontsize=8)
plt.show()

say("""| | mean absolute error, all | Table 2 | Table 3 |
|---|---|---|---|
| formula (M's modified S-ZBS column) | <<a:.2%>> | <<b:.2%>> | <<c:.2%>> |

The resolved cell lies above the measurement on <<n>> of <<tot>> rows, by <<lo:.1%>> to <<hi:.1%>>, <<mean:.1%>> on
average. On these rows the cell is <<r0:.2f>> to <<r1:.2f>> times the formula without contact, at their own
porosities. For the cell to meet the measurement, $k_g^*$ would have to be multiplied by <<f0:.2f>> (the
least favourable row) to <<f1:.2f>> (the most favourable). A lower $k_g^*$ would take the formula down as well.

M's highlight says that the mean prediction error "is below 2 %" (p. 1). It gives no basis there. The authors' own measurements are in figures that this page has not digitised, so it
does not test the statement on them. The two printed tables give the errors above.""",
    a=D["c9_mape_all"], b=D["c9_mape_T2"], c=D["c9_mape_T3"], n=D["c10_rows_above"], tot=len(rows),
    lo=D["c10_excess_min"], hi=D["c10_excess_max"], mean=D["c10_excess_mean"], r0=D["c10_ratio_min"],
    r1=D["c10_ratio_max"], f0=D["c10_factor_min"], f1=D["c10_factor_max"])
i_err = int(np.argmax(np.abs(predicted / measured - 1)))
assert i_err == int(np.argmin(k_cell / measured))
kg = {f"{g}{end}": D[f"c21_kg_{g}_{name}"] for g in KG_SETS for end, name in ((0, "low"), (1, "high"))}
say("""The largest error of the formula is <<e:.1%>>, on the <<mat>> row (<<d:.0f>> µm) where the cell has its
smallest excess. With the fitted $B$ in the cell the smallest excess is <<g:.1%>>, still on <<n2>> of <<tot>> rows.
The recovered $k_g^*$ are <<N20:.4f>> to <<N21:.4f>> W/m/K for nitrogen at 20 °C, <<Ar0:.4f>> to <<Ar1:.4f>> for
argon at 20 to 25 °C and <<He0:.3f>> to <<He1:.3f>> for helium, to be compared with the curves of M Fig. 11
(20 °C, 0.3 to 4.0 MPa). For air they are <<A0:.4f>> to <<A1:.4f>> in the NaCl rows and <<B0:.4f>> to <<B1:.4f>> in
the 316 L and LaNi5 rows, and for argon at 25 °C <<t:.4f>> with Ti6Al4V against <<i:.4f>> and <<s:.4f>> with IN 718
and SS 304. The page does not know what makes them differ. A larger $k_g^*$ in those rows would put the cell
further above the measurement. The 39 rows span conductivity ratios of <<r0:.0f>> to <<r1:.0f>> and porosities of
<<e0:.3f>> to <<e1:.3f>>; the page does not test the sign of the difference outside these ranges.""",
    e=D["c21_err_max"], mat=rows["material"][i_err], d=rows["d_p_um"][i_err], g=D["c21_fitB_min"],
    n2=D["c21_fitB_rows"], tot=len(rows), A0=D["c24_kg_airNaCl_low"], A1=D["c24_kg_airNaCl_high"],
    B0=D["c24_kg_airOther_low"], B1=D["c24_kg_airOther_high"], t=D["c24_kg_Ar25_Ti6Al4V"],
    i=D["c24_kg_Ar25_IN718"], s=D["c24_kg_Ar25_SS304"], r0=kappa_rows.min(), r1=kappa_rows.max(),
    e0=rows["eps"].min(), e1=rows["eps"].max(), **kg)

# %% [markdown]
# ### R5. The contact fraction taken as an area
#
# M Eq. 7 gives the share $\delta$ of the inner cylinder to a straight solid column. Taken literally, that is a
# contact disc of radius $\sqrt\delta$. In the resolved cell heat converges on the disc from the whole
# solid, so the disc adds far more than the column does.

# %%
print(f"porosity {EPS:.2f}, delta = {M.DELTA}, disc radius {DISC['contact_radius']:.4f}")
print(" kappa   cell, point contact   cell, disc   gain   contact term of Eq. 7   gain/term")
for k in (100, 500, 1000):
    print(f"{k:6d}   {cell(k):17.3f}   {cell(k, **DISC):10.3f}  {cell(k, **DISC) - cell(k):6.3f}"
          f"   {zs(k, delta=M.DELTA) - zs(k):19.4f}   {D[f'c11_gain_k{k}']:9.1f}")
say("""A disc of area fraction $\\delta$ adds <<a:.1f>> times the contact term of the formula at a ratio of 100 and
<<b:.1f>> times at 1000. So $1.7\\times10^{-3}$, the area share of a straight column in the formula, cannot be
carried over unchanged as the contact area of a resolved cell. M calls it empirical (p. 6).""", a=D["c11_gain_k100"], b=D["c11_gain_k1000"])

# %% [markdown]
# ### R6. The rarefied gas in the narrow gap
#
# M's correction uses the particle size as the gap for all the gas. The page's reading (CHOSEN) puts the
# local gap width $g\,d_p$ there, where $g$ is the film thickness of the cell: the gas conducts
# $g/(g + j)$ of its bulk value inside the inner cylinder and $1/(1+j)$ outside it. A small $j$ matters where
# $g$ is small, and that is where heat converges in the resolved cell.

# %%
j_line = np.geomspace(1e-4, 1e-1, 13)
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for i, k in enumerate((100, 1000)):
    ax.plot(j_line, [cell(k, n=64, jump=j) for j in j_line], f"C{i}o-", ms=4, label=f"cell with local gap, ratio {k}")
    ax.axhline(zs(k), color=f"C{i}", ls="--", label=f"formula, uncorrected gas, ratio {k}")
    ax.plot(crossing(k), zs(k), f"C{i}*", ms=13)
ax.set(xscale="log", xlabel="jump length / particle diameter", ylabel="$k_e/k_g$",
       title=f"porosity {EPS:.2f} (curves at n = 64, crossings at n = {N_ROWS})")
ax.legend(fontsize=8)
plt.show()

say("""The cell with a local gap falls to the formula at a jump length of <<a:.2e>>, <<b:.2e>> and <<c:.2e>> particle
diameters for ratios of 100, 500 and 1000. For scale, M prints ranges of $\\alpha_c$ (p. 14) and particle sizes (Table 1) for its
own powders. The ends that make the jump length smallest (largest $\\alpha_c$, largest particle; the pairing and
20 °C are CHOSEN) give <<j:.4f>> at 0.3 MPa. That is <<m:.2f>> times the crossing at a ratio of 100
and the porosity <<e:.2f>> printed for LaNi5. The crossing falls as the
ratio rises, so for these powders in argon and nitrogen (ratios above <<k:.0f>>) the margin is larger. So in this reading the correction is large enough
to cancel the excess. Its pressure dependence is too strong, however: for LaNi4.7Al0.3 the cell with the local gap
rises by <<rn:.3f>> W/m/K in nitrogen (<<pn0:.2f>> to <<pn1:.2f>> MPa) and by <<ra:.3f>> in argon (<<pa0:.2f>> to
<<pa1:.2f>> MPa), where the measurements rise by <<mn:.3f>> and <<ma:.3f>>. With point contact and accommodation
coefficients from M's Eq. 4 with the formula weight it is therefore not the explanation. M's Figs. 4 to 10 would extend the test to its own powders; they
are not digitised here.""",
    rn=D["c23_rise_cell_N2"], ra=D["c23_rise_cell_Ar"], mn=D["c23_rise_meas_N2"], ma=D["c23_rise_meas_Ar"],
    pn0=LANI_P["N2"][0], pn1=LANI_P["N2"][1], pa0=LANI_P["Ar"][0], pa1=LANI_P["Ar"][1],
    a=D["c12_jump_k100"], b=D["c12_jump_k500"], c=D["c12_jump_k1000"], j=D["c13_jump_min"], m=D["c13_margin"],
    e=t1["eps"].max(), k=t1["k_s"].min() / max(D["c21_kg_N2_high"], D["c21_kg_Ar_high"]))

# %% [markdown]
# ### R7. What the tables say about the gas correction
#
# **Pressure.** The measurements of Table 2 (Ref. 46) rise with pressure. The formula with M's correction
# rises too. The page compares the two rises, from the lowest to the highest printed pressure.

# %%
rise = pd.DataFrame({"predicted/measured": M.pressure_rise(t2, "pred_modified_SZBS"),
                     "largest corner": M.pressure_rise(t2, "pred_modified_SZBS", M.HALF_UNIT)}).round(3)
display(rise)
say("""On the data of Ref. 46 in Table 2 the formula has <<a:.3f>> to <<b:.3f>> of the measured rise
(five series; <<c:.3f>> at the most favourable rounding of the printed digits). The statement is about these
series. It does not hold for the authors' own powders in helium: in M's graphical abstract (p. 1) the line of the
corrected formula follows the measured points from 0.3 to 4.0 MPa. In nitrogen and argon the line there rises less
than the points, by eye to about 0.6 to 0.8 of the measured rise.""", a=D["c14_rise_min"], b=D["c14_rise_max"], c=D["c14_worst_corner"])
say("""M prints no uncertainty for these measurements. In helium a measured rise smaller by <<a:.3f>> W/m/K
(<<b:.1%>> of the reading) would bring the fraction to one third.""", a=D["c22_he_shift"], b=D["c22_he_share"])

# %% [markdown]
# **Which molar mass?** Table 2 has six pairs in which both beds
# share gas, pressure and temperature, so one $k_g$ must serve both. HWT 5800 has no printed molar
# mass; its window spans 56 to 610 g/mol.

# %%
READINGS = {"formula weight": M_LANI, "mean atomic mass": M_LANI / 6, "no correction": None}
overlaps = {name: M.pair_overlaps(t2, mass) for name, mass in READINGS.items()}
print(pd.DataFrame(overlaps).map(lambda x: "one k_g" if x >= 0 else "no").to_string())
M_LA5 = 138.905 + 5 * 58.693                                   # g/mol, formula weight of LaNi5
FIG11_ALPHA = {"He": 0.018, "N2": 0.114, "Ar": 0.155}          # M Fig. 11 (p. 13), the lowest of four curves per gas
alpha_formula = {g: M.accommodation(M.GAS_MASS[g], M_LA5) for g in FIG11_ALPHA}
alpha_atomic = {g: M.accommodation(M.GAS_MASS[g], M_LA5 / 6) for g in FIG11_ALPHA}
assert all(abs(alpha_formula[g] - a) < 6e-4 for g, a in FIG11_ALPHA.items())
say("""The text does not say what $M_s$ is for an alloy (M, p. 14, refers to its supplement). Fig. 11 (p. 13) has four curves per gas,
labelled by $\\alpha_c$ and not by powder. The lowest one, which belongs to the smallest particles and so to LaNi5 (Table 1), has
$\\alpha_c$ = <<a:.3f>>, <<b:.3f>> and <<c:.3f>> in helium, nitrogen and argon, and Eq. 4 gives <<d:.3f>>, <<e:.3f>> and
<<f:.3f>> with the formula weight of LaNi5 (<<m:.1f>> g/mol), against <<g:.3f>>, <<h:.3f>> and <<i:.3f>> with the mean
atomic mass. So the formula weight of LaNi5 reproduces the printed values and the mean atomic mass does not. Table 2 allows a second test, with LaNi4.7Al0.3.""",
    a=FIG11_ALPHA["He"], b=FIG11_ALPHA["N2"], c=FIG11_ALPHA["Ar"], d=alpha_formula["He"], e=alpha_formula["N2"],
    f=alpha_formula["Ar"], m=M_LA5, g=alpha_atomic["He"], h=alpha_atomic["N2"], i=alpha_atomic["Ar"])
say("""Of the three readings tried, the formula weight of LaNi4.7Al0.3 (<<m:.1f>> g/mol) lets one gas conductivity serve both beds in
<<a>> of <<n>> pairs, the mean atomic mass in <<b>> and no correction in <<c>>. The tightest of the <<a>> overlaps is
<<w:.1%>> of $k_g$, so the count is close to its edge there.""", m=M_LANI, n=len(overlaps["formula weight"]),
    a=D["c15_pairs"], b=sum(x >= 0 for x in overlaps["mean atomic mass"].values()),
    c=sum(x >= 0 for x in overlaps["no correction"].values()), w=min(overlaps["formula weight"].values()))
say("""Any $M_s$ of <<lo:.0f>> to <<hi:.0f>> g/mol for LaNi4.7Al0.3 gives <<a>> of <<n>> pairs.""",
    lo=D["c15_ms_low"], hi=D["c15_ms_high"], a=D["c15_pairs"], n=len(overlaps["formula weight"]))

audit = M.error_audit(rows, MODELS)
say("""**Printed errors.** Of the <<n>> printed relative errors, <<b>> lie outside what the rounding of their row allows:
the two cells named in the data section.""", n=D["c16_cells"], b=D["c16_outside"])
for a in audit:
    if a["excess"] > 0:
        r = rows.loc[a["row"]]
        print(f"{r['material']} at {r['T_C']:.0f} C, eps {r['eps']:.3f}, {a['model']}: printed {a['printed']:.0f} %, "
              f"recomputed {a['recomputed']:.1f} %")

# %% [markdown]
# ## Validation
#
# **Against the formula.** With conduction along $r$ switched off, the pymrm solution must return Eq. 9a.
#
# **Against finite elements.** The second route shares the geometry of K Eq. 8 and the boundary conditions with
# pymrm, and no operator, grid or face rule. Its temperature solution bounds the conductivity from above
# and its stream function from below, up to the quadrature and the curved element edges. It is a check only.
#
# **Grid.** Orders are self-convergence orders, from successive differences of three grids; the orders
# against the finite-element value are printed beside them. The window in the claims applies to the last
# self-convergence order. The limit is the Richardson value for order 2.

# %%
say("""Without conduction along $r$ the solver returns the formula within 1e-4 (here <<a:.1e>> at a ratio of 100 and
<<b:.1e>> at 1000, n = <<n>>).""", a=D["c3_gap_k100"], b=D["c3_gap_k1000"], n=N_POINT)


def print_ladder(kappa, **kw):
    v, orders, limit = ladder(kappa, **kw)
    lower, upper = bracket(kappa)
    err = np.abs(v / upper - 1)
    print(f"{kappa:6d} " + " ".join(f"{x:9.5f}" for x in v) + f" | self {orders[0]:.2f} {orders[1]:.2f}"
          f" | vs FEM " + " ".join(f"{x:.2f}" for x in np.log2(err[:-1] / err[1:]))
          + f" | limit {limit:.5f}, FEM {lower:.5f} to {upper:.5f}")


print("segment resistance, n = " + ", ".join(map(str, LADDER)))
for k in KAPPAS:
    print_ladder(k)
say("""The Richardson limits agree with the finite-element temperature solution within 2e-5 (here <<g:.1e>>), and the two
finite-element bounds are less than 1e-3 apart (relative, here <<w:.1e>>). The finite-element lower bound alone lies <<e:.1%>> or more
above the formula at ratios of 3, 10, 100 and 1000, so the excess does not rest on pymrm. At a ratio of
$10^4$, used in R3 only, the grid is not yet in its asymptotic range: n = <<n>> is <<h:.1e>> above the
finite-element upper bound, and the two bounds are <<w4:.1e>> apart there.

Two identities hold by construction in exact arithmetic: the heat flow is the same through every $z$ plane, and
$T(z) + T(2-z) = 1$. They show the round-off of the solve, below 1e-8 (here <<s:.0e>> and <<t:.0e>>); the last grid
difference is more than 1000 times larger.""",
    g=max(D[f"c5_limit_gap_k{k}"] for k in KAPPAS), w=D["c6_bracket_width"], e=D["c6_fem_lower_excess"],
    n=N_POINT, h=cell(10000) / bracket(10000)[1] - 1, w4=bracket(10000)[1] / bracket(10000)[0] - 1, s=D["c4_flux_spread"], t=D["c4_antisymmetry"])

# %% [markdown]
# **An interface that cuts cells.** The harmonic mean of two cell-centre conductivities is the right face value
# when the jump lies midway between the two
# centres (on the face of a uniform grid). Here the interface passes through the cells, and the harmonic mean puts it
# in the wrong place by up to half a cell. The series resistance of the segment between the centres has
# the interface where it is.

# %%
print("harmonic mean of cell-centre values, n = " + ", ".join(map(str, LADDER)))
for k in (100, 1000):
    print_ladder(k, face_mean="harmonic")
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ns = np.array(LADDER)
for (label, kw), style in zip((("segment resistance, faces on the interface", {}),
                               ("harmonic mean, faces on the interface", {"face_mean": "harmonic"}),
                               ("harmonic mean, grid ignores the interface",
                                {"face_mean": "harmonic", "aligned": False})), ("C0o-", "C1s-", "C3^-")):
    ax.plot(ns, [abs(cell(1000, n=n, **kw) / bracket(1000)[1] - 1) for n in LADDER], style, label=label)
ax.plot(ns, 0.12 * (32 / ns), "k:", lw=1, label="first order")
ax.plot(ns, 2.5e-3 * (32 / ns) ** 2, "k--", lw=1, label="second order")
ax.set(xscale="log", yscale="log", xlabel="radial cells in the inner cylinder",
       ylabel="relative error against finite elements", title=f"ratio 1000, porosity {EPS:.2f}",
       ylim=(2e-5, 200))
ax.legend(fontsize=8)
plt.show()
say("""With faces on the interface, the harmonic mean converges at order <<o1:.2f>> (ratio 100) and <<o2:.2f>> (1000) and is still
<<e1:.1%>> and <<e2:.1%>> high at n = <<n>>, against second order for the segment resistance. On a graded grid that
ignores the interface it is <<e3:.0%>> high at a ratio of 1000 and n = <<m>>. The refinement study and the
second route both show it.""",
    o1=D["c18_order_k100"], o2=D["c18_order_k1000"], e1=D["c18_error_k100"], e2=D["c18_error_k1000"],
    e3=D["c18_error_ignoring"], n=N_POINT, m=N_ROWS)

# %% [markdown]
# ### Claims
#
# Each number above is registered with its check. The names `c1` to `c24` are labels, not the order of the page; `c18` is
# the face-conductivity comparison. The note of a chosen threshold says when it was
# fixed.

# %%
RULE = "threshold CHOSEN before the page was run, with the plan's values known"
AFTER = "threshold CHOSEN after the first run"
bounds = {
    "c1_strip_gap": dict(max=1e-10, basis="tolerance"), "c2_porosity_gap": dict(max=1e-10, basis="tolerance"),
    "c3_gap_k100": dict(max=1e-4, basis="chosen", note=RULE), "c3_gap_k1000": dict(max=1e-4, basis="chosen", note=RULE),
    "c4_roundoff_margin": dict(min=1e3, basis="chosen", note=AFTER),
    "c4_flux_spread": dict(max=1e-8, basis="identity"), "c4_antisymmetry": dict(max=1e-8, basis="identity"),
    "c6_bracket_width": dict(min=0.0, max=1e-3, basis="chosen", note=AFTER),
    "c6_fem_lower_excess": dict(min=0.04, basis="chosen", note="the c6 threshold applied to the lower bound"),
    "c6_min_excess": dict(min=0.04, basis="chosen", note=RULE), "c6_over_upper": dict(max=1.0, basis="theory"),
    "c8_slope_cell": dict(min=3.8, max=4.05, basis="theory"),
    "c8_slope_formula": dict(min=1.9, max=2.05, basis="theory"),
    "c9_mape_all": dict(max=0.07, basis="chosen", note=RULE), "c9_identity_gap": dict(max=1e-8, basis="identity"),
    "c10_excess_min": dict(min=0.10, basis="chosen", note=RULE),
    "c13_margin": dict(min=1.0, basis="chosen", note="beyond the crossing, " + RULE),
    "c14_worst_corner": dict(max=1 / 3, basis="chosen", note=RULE),
    "c17_fit_low": dict(min=-0.05, basis="chosen", note=RULE), "c17_fit_high": dict(max=-0.02, basis="chosen", note=RULE)}
for k, low in zip(KAPPAS, (1.10, 1.40, 1.60)):
    bounds[f"c4_order_k{k}"] = dict(min=1.90, max=2.15, basis="theory")
    bounds[f"c5_limit_gap_k{k}"] = dict(max=2e-5, basis="chosen", note=RULE)
    bounds[f"c7_ratio_k{k}"] = dict(min=low, basis="chosen", note=RULE)
for k, low, window in zip((100, 500, 1000), (3, 10, 10), ((6.5e-3, 7.2e-3), (1.78e-3, 1.96e-3), (0.97e-3, 1.07e-3))):
    bounds[f"c11_gain_k{k}"] = dict(min=low, basis="chosen", note=RULE)
    bounds[f"c12_jump_k{k}"] = dict(min=window[0], max=window[1], basis="chosen", note=RULE)
values = {f"c7_cell_k{k}": 1e-3 for k in KAPPAS} | {n: 0.01 for n in (
    "c9_mape_T2", "c9_mape_T3", "c10_excess_max", "c10_excess_mean", "c10_ratio_min", "c10_ratio_max",
    "c10_factor_min", "c10_factor_max", "c13_jump_min", "c14_rise_min", "c14_rise_max", "c7_excess_k100",
    "c9_mape_default", "c15_ms_low", "c15_ms_high", "c19_sphere_eq_k100", "c19_sphere_eq_k1000", "c19_sphere_own_strips_k100",
    "c19_sphere_eq_rows_min", "c19_sphere_eq_rows_max", "c19_sphere_eq_rows_mean", "c20_gap_low",
    "c20_gap_high", "c21_err_max", "c21_fitB_min", "c22_he_shift", "c22_he_share",
    "c23_rise_cell_N2", "c23_rise_cell_Ar", "c23_rise_meas_N2", "c23_rise_meas_Ar",
    "c24_kg_airNaCl_low", "c24_kg_airNaCl_high", "c24_kg_airOther_low", "c24_kg_airOther_high",
    "c24_kg_Ar25_Ti6Al4V", "c24_kg_Ar25_IN718", "c24_kg_Ar25_SS304",
    *(f"c21_kg_{g}_{e}" for g in KG_SETS for e in ("low", "high")))} | {
    n: 0.03 for n in ("c18_order_k100", "c18_order_k1000", "c18_error_k100", "c18_error_k1000", "c18_error_ignoring")}
exacts = {"c10_rows_above": dict(margin=np.abs(k_cell / measured - 1).min(), min_margin=0.05),
          "c15_pairs": dict(margin=min(abs(x) for x in overlaps["formula weight"].values()), min_margin=1e-6),
          "c16_outside": dict(margin=min(abs(a["excess"]) for a in audit), min_margin=1e-6), "c16_cells": {},
          "c21_fitB_rows": dict(margin=np.abs(k_cell_fit / measured - 1).min(), min_margin=0.05),
          "c19_sphere_eq_rows_above": {}, "c19_sphere_eq_rows_n": {}}
for name, x in D.items():
    if name in bounds:
        claims.bound(name, x, **bounds[name])
    elif name in values:
        claims.value(name, x, rtol=values[name])
    else:
        claims.exact(name, int(x), **exacts[name])
print(f"{len(claims.metrics)} claims; margins of the counts: " + ", ".join(f"{k} {v['margin']:.1e}" for k, v in exacts.items() if v))
print("thresholds chosen after the first run: " + ", ".join(n for n, v in bounds.items() if v.get("note") == AFTER))
# numbers typed in the description, the opening, the Results and Reuse
for literal, name in (("44.5 %", "c7_excess_k100"), ("21 %", "c10_excess_min"), ("79 %", "c10_excess_max"),
                      ("39", "c10_rows_above"), ("6.3 %", "c9_mape_all"), ("7.5 %", "c9_mape_default"), ("9.8 %", "c19_sphere_eq_k100"),
                      ("48 %", "c19_sphere_own_strips_k100")):
    claims.says(literal, name)

# %% [markdown]
# ### Break table
#
# Each row injects one defect, or in the rows marked sensitivity another input, through the arguments of the
# study that a claim comes from. A claim that no row moves
# past its check would be worth nothing.

# %%
BREAKS = [
    ("a sphere (B = 1) in the strip integral", lambda: study_formula(b_shape=1.0)),
    ("the square of Eq. 9b dropped", lambda: study_formula(squared=False)),
    ("sideways conduction left on in the comparison with the formula", lambda: study_no_lateral(lateral=True)),
    ("harmonic mean of cell-centre values", lambda: study_ladder(face_mean="harmonic")),
    ("linear system solved in single precision", lambda: study_roundoff(dtype=np.float32)),
    ("solid conductivity 20 % low in the stream-function route only", lambda: study_bracket(flow_factor=0.8)),
    ("a gas film resistance (j = 0.01) in the cell", lambda: study_curve(jump=0.01)),
    ("inner cylinder weighted with 1 - eps in the upper bound", lambda: study_curve(weight="linear")),
    ("no sideways conduction in the cell", lambda: study_headline(lateral=False) | study_growth(lateral=False)
     | study_cell_rows(lateral=False, n=64) | study_factors(lateral=False)),
    ("inner cylinder weighted with 1 - eps in the formula", lambda: study_growth(weight="linear")),
    ("the ZBS column scored instead of Eq. 7", lambda: study_formula_rows("ZBS") | study_rise("ZBS")
     | study_default("ZBS")),
    ("the Yagi-Kunii column scored instead of Eq. 7", lambda: study_formula_rows("YK")),
    ("contact term dropped when the prediction is recomputed", lambda: study_identity(delta=0.0) | study_kg(delta=0.0)),
    ("k_g* 40 % lower in the cell", lambda: study_cell_rows(k_scale=0.6, n=64) | study_fit_cell(k_scale=0.6, n=64)),
    ("disc radius delta instead of sqrt(delta)", lambda: study_disc(radius=M.DELTA)),
    ("jump length per particle radius", lambda: study_crossing(jump_scale=2.0, n=64)),
    ("full accommodation (alpha = 1)", lambda: study_powders(alpha=1.0)),
    ("sensitivity: mean atomic mass as M_s", lambda: study_pairs(M_LANI / 6) | study_gap(M_LANI / 6, n=64)
     | study_gap_rise(M_LANI / 6, n=64)),
    ("pressure rise taken to the second highest pressure", lambda: study_gap_rise(last=-2, n=64)),
    ("no gas correction in the pair test", lambda: study_pairs(None)),
    ("0.278 read as 0.378", lambda: study_audit(repair=True)),
    ("the MS column left out of the audit", lambda: study_audit(models=[m for m in MODELS if m != "MS"])),
    ("exponent 1 instead of 10/9 in the fit of B", lambda: study_fit(m=1.0)),
    ("segment resistance where the harmonic mean is measured", lambda: study_face(face_mean="segment")),
    ("a jump length of 1e-4 in the pymrm route only", lambda: study_ladder(jump=1e-4)),
    ("sensitivity: exact B in place of B = 1", lambda: study_sphere(b=B)),
    ("no sideways conduction in the sphere cell", lambda: study_sphere(lateral=False)),
    ("sensitivity: sphere rows above porosity 0.40 only", lambda: study_sphere(eps_min=0.40)),
    ("sensitivity: HWT 5800 molar mass window 56 to 150 g/mol", lambda: study_mass_range(unknown=(56.0, 150.0))),
    ("sensitivity: HWT 5800 molar mass window 200 to 610 g/mol", lambda: study_mass_range(unknown=(200.0, 610.0))),
]
claims.define_rows([label for label, _ in BREAKS])
caught = set()
for label, run in BREAKS:
    print(label)
    for name, x in run().items():
        hit = claims.breaks(label, name, x)
        caught |= {name} if hit else set()
        if hit:
            print(f"    {name:22s} (here {D[name]:.4g} -> {x:.4g})")
print(f"\n{len(BREAKS)} rows; {len(caught)} of {len(claims.metrics)} claims fail under at least one; "
      f"open: {', '.join(sorted(set(claims.metrics) - caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What pymrm adds
#
# The formula needs no pymrm. For the resolved cell, pymrm supplies `construct_grad` and `construct_div` on a
# non-uniform $(r, z)$ grid with the cylindrical geometry, `checks.observed_orders` for the ladders and
# `checks.find_roots` for the shape factor, the recovered gas conductivities and the crossings. The
# face conductivity across a curved interface is the page's own code, in `model.py`. The problem is linear, so
# no Newton solver is used.
#
# What the page adds to its sources is the comparison itself: the derivation of the formula as a bound, the
# solution of the same cell without the one-dimensional assumption, and that solution against the printed
# rows. The page has not searched the literature for other solutions of this cell and does not claim to be the first.

# %% [markdown]
# ## Reuse
#
# - **As a correlation**, use `zs_conductivity` from `model.py`. Its default shape factor is the root of K's
#   Eq. 9b. `shape_fit(eps)` is K's Eq. 10 with the constant for spheres and lies close to it. For broken particles and for cylinders K prints 1.40 and 2.5 in place of 1.25 in Eq. 10
#   (p. 7): pass `shape_fit(eps, c=1.40)` or `shape_fit(eps, c=2.5)` as `b`. This page has not tested these two
#   against data. The errors in R4 belong to M's form,
#   `zs_conductivity(kappa, eps, shape_fit(eps), DELTA)` with the corrected gas conductivity; the default
#   call (exact $B$, no contact) has a mean absolute error of 7.5 % on the same rows. K states that the
#   formula underpredicts above a ratio of $10^3$ (p. 7) and names 2000 on p. 3.
# - **Do not put the contact fraction into a resolved model as an area** (R5).
# - **This cell with uniform gas overestimates every measured row used here** (R4, which gives the ranges of
#   ratio and porosity of those rows; the page does not test the sign beyond them). A small jump length in
#   the narrow gap (R6) moves the result strongly, and a sphere of the same porosity in the cell (R2;
#   possible only above a porosity of 1/3, and it needs its own `r_out`, see `UnitCell`) removes part of the excess over the measurements.
# - **For another geometry** with an interface that cuts cells, take the two rules of `UnitCell`: put faces on the
#   interface where the film is thin, and use the series resistance of the segment between cell centres.
# - Limits: no radiation, no flow, ratios of at least 1, porosity 0.40 for the single numbers.
#
# Related pages: `A3.12` (Yagi and Kunii, several mechanisms partly in series), `A3.15` (the radial operator in a tube),
# `D1.1` (a fixed bed that needs such a conductivity).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

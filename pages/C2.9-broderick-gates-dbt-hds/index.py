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
# title: "Broderick and Gates (1981): DBT hydrodesulfurisation, does the selectivity follow from the paper's own rates?"
# description: "The paper prints the rates its fits use and the fit statistic. Rebuilt from the tables, with their misprints corrected, the regression holds. With the recommended eqs 3 and 7 the selectivity follows the measured temperature effect at the standard feed (0.02 kmol/m3 H2S), but at the highest H2S it is 2.6 to 3.2 times too high."
# categories: [sec:C, struct:S2, tier:T1, data:tier2]
# date: 2026-11-29
# ---
#
# # Broderick and Gates (1981): DBT hydrodesulfurisation, does the selectivity follow from the paper's own rates?
#
# **Catalog ID:** `C2.9` · **Structures:** `S2` · **Tier:** T1
#
# **The rate equations that Broderick and Gates (1981) recommend for dibenzothiophene
# (eqs 3 and 7) overstate the selectivity, hydrogenation over hydrogenolysis, at high H2S: at the
# highest H2S concentration tested (about 0.07 kmol/m3) they give 2.6 (598 K) to 3.2 (548 K)
# times the measured value.** With the paper's eq 5 for hydrogenolysis the factor is 1.29 to
# 1.45. At the standard feed (0.02 kmol/m3 H2S, 0.032 DBT, 0.19 to 0.20 H2) eqs 3 and 7 follow
# the measured temperature effect on the selectivity to within 9 % over each step of 25 K; over
# all feeds near 0.02 kmol/m3 H2S the largest deviation is 15 %. The selectivity still rises between the two highest H2S
# concentrations; the data neither show nor exclude the constant maximum that the paper reads
# from its Figure 9. The page rebuilds the fits from the printed rates.
#
# Broderick and Gates measured the rates of dibenzothiophene (DBT) hydrogenolysis and
# hydrogenation over a sulfided CoO-MoO3/gamma-Al2O3 catalyst at 548, 573 and 598 K and
# 18 MPa, printed the six hydrogenolysis and four hydrogenation rate equations that fitted
# best, and concluded that the selectivity S = r_HYD/r_HDS depends strongly on temperature and H2S and
# "approaches a constant maximum value" at high H2S. The paper prints the rates used
# in these fits with their bounds (Tables 2-4; the full set of data is in Broderick's thesis,
# 1980, not consulted), the fitted constants with the minimum sum of squares (Tables 5-6)
# and the recommended Arrhenius forms (Summary). This page rebuilds the chain
# from the printed data to the printed constants to the selectivity conclusion, without
# digitising anything.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.9-broderick-gates-dbt-hds"  # equals the page directory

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
import contextlib
import io
import itertools
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import HTML, Markdown, display
from scipy import stats
from pymrm.checks import check_jacobian, find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, load_data, load_meta
from model import (HDS_EQS, HYD_EQS, NAMES, R_GAS, PlugFlowCheck, PlugFlowCheckEq5,
                   h2s_series_fit, intervals, jac_analytic, line_fit, rate, refit, secant_closed_form_eq7, ssr, summary_eapp,
                   summary_rates)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.perf_counter()


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


def show(frame, uuid, fmt=None):
    """Display a table with a pinned id, so two runs print the same HTML."""
    sty = frame.style.hide(axis="index")
    if fmt:
        sty = sty.format(fmt)
    display(HTML(sty.set_uuid(uuid).to_html()))


# %% [markdown]
# ## Background
#
# Hydrodesulfurisation removes sulfur from oil fractions; dibenzothiophene is the
# refractory model compound. It reacts by two routes (Fig. 3 of the paper, p. 665):
# hydrogenolysis of the C-S bonds to biphenyl and H2S (HDS), and hydrogenation of an
# aromatic ring to tetrahydro- and hexahydrodibenzothiophene and on to
# cyclohexylbenzene (HYD). The ratio of the two decides how much hydrogen a unit uses
# per sulfur atom removed. Broderick and Gates ran a liquid-full microreactor (n-hexadecane,
# "no gas phase was present", p. 664) at differential conversion ("normally <=14%",
# p. 665); a tabulated rate is the slope of conversion against 1/WHSV (Tables 2-4, footnote
# a) and is read here as a rate at the feed composition.
#
# The paper's conclusions under test (journal pages; PDF page = journal page - 662):
#
# - "the selectivity (rate of hydrogenolysis/rate of hydrogenation) is strongly affected by
#   temperature and H2S concentration" (p. 664; the page uses the inverse, see M5 below);
# - at high H2S the selectivity "approaches a constant maximum value" (p. 670);
# - "The kinetics results" are recommended for "preliminary process design estimates"
#   (p. 664).
#
# The question of the page: does that conclusion follow from the paper's own rate
# tables and from eqs 3 and 7 with the printed constants?

# %% [markdown]
# ## The published model
#
# Rates in kmol/(kg cat s), concentrations C in kmol/m3 (the paper's kg mol/m3, "calculated
# for the reactor conditions"). Table 5 (p. 668) fits six hydrogenolysis forms
# $r_{HDS} = k\,C_D C_H/\mathrm{den}$, Table 6 (p. 669) four hydrogenation forms:
#
# | eq | denominator | code |
# |---|---|---|
# | 1 | $(1 + K_D C_D + K_S C_S)^2$ | `rate(1, p, ...)` |
# | 2 | $(1 + K_D C_D + K_S C_S + K_H C_H)^2$ | `rate(2, ...)` |
# | 3 | $(1 + K_D C_D + K_S C_S)^2 (1 + K_H C_H)$ (recommended) | `rate(3, ...)` |
# | 4 | $(1 + K_D C_D + K_S C_S)^2 [1 + (K_H C_H)^{1/2}]^2$ | `rate(4, ...)` |
# | 5 | $[1 + K_D C_D + (K_S C_S)^{1/2}]^2 (1 + K_H C_H)$ | `rate(5, ...)` |
# | 6 | $(1 + K_D C_D + K_H C_H)^2 [1 + (K_S C_S)^{1/2}]^2$ | `rate(6, ...)` |
# | 7 | $1 + K_D C_D$ (recommended) | `rate(7, ...)` |
# | 8 | $(1 + K_D C_D)(1 + K_H C_H)$ | `rate(8, ...)` |
# | 9 | $1 + K_D C_D + K_H C_H$ | `rate(9, ...)` |
# | 10 | $[1 + (K_D C_D)^{1/2}]^2 (1 + K_H C_H)$ | `rate(10, ...)` |
#
# with D = DBT, H = H2, S = H2S. Each form is fitted at each temperature by unweighted
# nonlinear least squares, $\phi_{min} = \sum (r_{obs} - r_{calc})^2$ (p. 668). The
# Summary (p. 672) gives eq 3 as $r = k' K_D K_H C_D C_H/[(1 + K_D C_D + K_S C_S)^2 (1 + K_H C_H)]$
# with $k' = 7.87\times10^5 \exp(-1.26\times10^8/RT)$, $K_D = 0.18 \exp(1.9\times10^7/RT)$,
# $K_H = 4.0\times10^3 \exp(-3.5\times10^7/RT)$, $K_S = 0.70 \exp(2.2\times10^7/RT)$, and eq 7
# as $r = (k'K_H) K_D C_D C_H/(1 + K_D C_D)$ with $k'K_H = 4.22\times10^4 \exp(-1.16\times10^8/RT)$,
# $K_D = 2.0 \exp(6.0\times10^6/RT)$ (energies in J/kmol). The constants are read from the
# CSV, never from this table. The selectivity is $S = r_{HYD}/r_{HDS}$ as in Figs 9 and 10.
#
# The page adds (not in the paper): the apparent activation energy
# $E_{app,i} = -R\,d\ln r_i/d(1/T)$ in closed form, the log sensitivity
# $d\ln S/d\ln C_S = 2x_S/(1 + x_D + x_S)$ for eqs 3 with 7 ($x_j = K_j C_j$), which tends to
# 2 as $C_S \to \infty$ for eqs 1-4 and to 1 for eqs 5-6 (H2S enters no hydrogenation
# form, so no printed pair of forms has a bounded S at high H2S), and a plug-flow check of
# the differential method in conversion X:
# $dC_H/dX = -(2 r_3 + n_H r_7) w$, $dC_S/dX = (r_3 + f_S r_7) w$, $ds/dX = w$,
# $w = C_{D0}/(r_3 + r_7)$, $C_D = C_{D0}(1 - X)$, with $(n_H, f_S)$ = (2, 0) (case a, HYD
# stops at THDBT) and (5, 1) (case b, HYD runs to CHB + H2S).
#
# For the H2S series the page also fits two curves of its own, each with three constants:
# $S_0 + (S_{max} - S_0) C_S/(C_S + K)$, which has a constant maximum, and
# $S_0 + a \ln(1 + C_S/K)$, which has none (least squares on ln S with the printed rate bounds).

# %% [markdown]
# ## Parameters and assumptions
#
# - $R$ = 8314.462618 J/(kmol K); the paper gives only the unit.
# - Test condition T0 for the check values: 573 K, $C_D$ 0.032, $C_H$ 0.19, $C_S$ 0.021 kmol/m3
#   (Figures 4-6 caption averages).
# - Page choices, named as choices: Table 4 rows 9 and 10 read 0.0153 and 0.0617 (M1, decided
#   by phi_min below); eq 10 read with "1 +" (M2); S = HYD/HDS (Figs 9, 10; the
#   "Conclusions and Significance" on p. 664 write the inverse, M5); Figure 10 evaluated at C_DBT = 0.032 (A3, the caption prints only
#   C_H2 = 0.70).
# - A1: the printed rate bounds are 95 % normal half-widths ("95% confidence limits on the
#   slopes of the differential conversion plots", footnote a; the degrees of freedom are not
#   printed). Second yardstick: the paper's own "±5-10%" per rate (p. 666).
# - A2: the tabulated concentrations are feed values (footnote b says "calculated for the
#   reactor conditions", not which point of the bed).

# %%
EPS = np.finfo(float).eps
T_LIST = (548.0, 573.0, 598.0)
T0 = dict(T=573.0, CD=0.032, CH=0.19, CS=0.021)      # Figures 4-6 caption averages
M1_FIX = {(4, 9): "0.0153", (4, 10): "0.0617"}      # Table 4 C_DBT, printed 0.153, 0.617
N_BAND = 48                                          # rounding-band draws of SSR/phi (V4)
N_SEEDS = 12                                         # rounding-band draws of the refits (V4)
N5 = 32                                              # steps of the eq 5 march (32 and 64)
X_END = 0.14                                         # "normally <=14%", p. 665
CORNER = (0.12, 0.29, 0.068)                         # C_DBT, C_H2, C_H2S: inside each range, unmeasured
# rows of the same feed near 0.02 kmol/m3 H2S: (row of Tables 2 and 3, row of Table 4). Table 4 has
# one row less: its C_H2 0.139 goes with 0.144 of Table 3; 0.136 and 0.131 (row 3) have no partner
FEEDS = ((1, 1), (2, 2), (4, 3), (5, 4), (6, 5), (7, 6), (8, 7), (9, 8), (10, 9), (11, 10),
         (12, 11), (13, 12))
LEVELS = ("low", "0p012", "0p02", "0p04", "top")     # the five H2S levels of each table
FIG10 = dict(T=523.0, CH=0.70, CS=0.100, CD=0.032)    # Figure 10 corner; C_DBT is A3

# %% [markdown]
# ## The data
#
# Three datasets, all printed values read from the page images (provenance tier 2, nothing
# digitised): `broderick-gates-1981-rates.csv` (Tables 2-4, 54 rows, misprints kept as
# printed), `broderick-gates-1981-fits.csv` (Tables 5-6, 30 fits with phi_min) and
# `broderick-gates-1981-printed-numbers.csv` (text, captions, Summary, Table 1). Each has a
# `.meta.yaml` sidecar. Values are read as strings, so that a printed digit keeps its
# half-unit. No other page's data are used. Figure 9 points are Table 3 ratios and are
# recomputed, not digitised; Figure 10 contributes its printed labels only.
#
# Not covered: the biphenyl effect (4 rows with r_DBT only), deactivation (Fig. 1), the
# literature comparisons, and Table 1 beyond the note M4.

# %%
RATES = load_data("broderick-gates-1981-rates.csv", page=PAGE, dtype=str, keep_default_na=False)
FITS = load_data("broderick-gates-1981-fits.csv", page=PAGE, dtype=str, keep_default_na=False)
PN = load_data("broderick-gates-1981-printed-numbers.csv", page=PAGE, dtype=str,
               keep_default_na=False).set_index("name")
for f in ("rates", "fits", "printed-numbers"):
    m = load_meta(f"broderick-gates-1981-{f}.csv", page=PAGE)
    print(f"{m['dataset_id']}: {m['title']}; {m['acquisition']['figure']}")


def half_unit(s):
    """Half a unit of the last printed digit of the string ``s``."""
    m, _, e = s.strip().lower().partition("e")
    dec = len(m.split(".")[1]) if "." in m else 0
    return 0.5 * 10.0 ** (-dec) * 10.0 ** int(e or 0)


def printed(name, pn=PN):
    return float(pn.loc[name, "value"])


SUMMARY_KEYS = {"kp3_A": "sum_kprime3_A", "kp3_E": "sum_kprime3_E", "KD3_A": "sum_KDBT3_A",
                "KD3_q": "sum_KDBT3_q", "KH_A": "sum_KH2_A", "KH_q": "sum_KH2_q",
                "KS_A": "sum_KH2S_A", "KS_q": "sum_KH2S_q", "k7_A": "sum_kprimeKH2_7_A",
                "k7_E": "sum_kprimeKH2_7_E", "KD7_A": "sum_KDBT7_A", "KD7_q": "sum_KDBT7_q"}


def table(m1=True, misread=None, ci_scale=1.0):
    """Tables 2-4 as floats (SI), with M1 applied in code when ``m1``; strings kept for
    the half-units. ``misread`` = (table, row, column, string) replaces one printed entry
    (a break row); ``ci_scale`` multiplies every printed rate bound."""
    t = RATES.copy()
    if m1:
        for (tab, row), v in M1_FIX.items():
            t.loc[(t.table == str(tab)) & (t.row == str(row)), "C_DBT"] = v
    if misread is not None:
        tab, row, col, v = misread
        t.loc[(t.table == str(tab)) & (t.row == str(row)), col] = v
    out = {"T": t.T_K.astype(float).to_numpy(), "row": t.row.astype(int).to_numpy(),
           "table": t.table.astype(int).to_numpy()}
    for c in ("C_DBT", "C_H2", "C_H2S"):
        out[c] = t[c].astype(float).to_numpy()
        out[c + "_h"] = t[c].map(half_unit).to_numpy()
    for c in ("r_HDS", "r_HYD", "r_DBT"):
        ok = t[c + "_e9"] != ""
        out[c] = np.where(ok, pd.to_numeric(t[c + "_e9"], errors="coerce") * 1e-9, np.nan)
        out[c + "_h"] = np.where(ok, t[c + "_e9"].map(lambda s: half_unit(s) if s else 0.0), 0.0) * 1e-9
        ci = t[c + "_ci_e9"]
        out[c + "_ci"] = np.where(ci != "", pd.to_numeric(ci, errors="coerce") * 1e-9, np.nan) * ci_scale
    out["both"] = np.isfinite(out["r_HDS"]) & np.isfinite(out["r_HYD"])
    return out


_PP = {}


def printed_params(eq, T, phi6_scale=None):
    """Printed constants of eq ``eq`` at ``T`` (SI), phi_min, the printed bounds and the
    printed strings (cached; the caller gets copies)."""
    key = (eq, T, phi6_scale)
    if key not in _PP:
        _PP[key] = _printed_params(eq, T, phi6_scale)
    return tuple(dict(v) if isinstance(v, dict) else v for v in _PP[key])


def _printed_params(eq, T, phi6_scale, fits=FITS):
    r = fits[(fits["eq"] == str(eq)) & (fits["T_K"] == str(int(T)))].iloc[0]
    p, ci, s = {}, {}, {}
    for n, col in (("k", "k_e6"), ("KD", "K_DBT"), ("KH", "K_H2"), ("KS", "K_H2S")):
        if n in NAMES[eq]:
            sc = 1e-6 if n == "k" else 1.0
            p[n] = float(r[col]) * sc
            s[n] = r[col]
            cic = r["k_ci_e6" if n == "k" else col + "_ci"]
            ci[n] = float(cic) * sc if cic else np.nan
    scale = int(r.phi_scale) if (phi6_scale is None or int(eq) < 7) else phi6_scale
    return p, float(r.phi_min_scaled) * 10.0 ** (-scale), ci, s


SUM = {k: printed(v) for k, v in SUMMARY_KEYS.items()}
TAB = table()
print(f"Tables 2-4: {len(TAB['T'])} rows, {int(TAB['both'].sum())} with both product rates; "
      f"Tables 5-6: {len(FITS)} fits")
# %% [markdown]
# Misprints, decided on this page (evidence in the cells named):
#
# - M1. Table 4 rows 9 and 10 print C_DBT 0.153 and 0.617; read 0.0153 and 0.0617 (R1: phi_min).
# - M2. Table 6 prints eq 10 with "1 x"; read "1 +" (R1: phi_min).
# - M3. The Summary prints the unit of k'K_H2 (eq 7) as kg mol/(kg of catalyst s); by eq 7
#   it is k/K_DBT, m3/(kg cat s). The values agree with Table 6.
# - M4. Table 1's formula for $-\Delta G$ does not give the printed equilibrium constants
#   (Validation, last cell). Not used by any result.
# - M5. The "Conclusions and Significance" (p. 664) write the selectivity as HDS/HYD; Figs 9 and 10 and p. 671 as HYD/HDS.
#   The page uses HYD/HDS.

# %% [markdown]
# ## PyMRM implementation
#
# The regression and the ratio of two rate laws need no solver: `model.rate` evaluates the
# ten forms, `model.refit` fits them with `scipy.optimize.least_squares` (unknowns scaled
# by the printed constants), `model.intervals` gives the linearised intervals. pymrm enters
# where a solver does: `PlugFlowCheck` marches the piston-flow equations in conversion X
# (structure S2, an initial-value problem in one coordinate) with the implicit trapezoidal
# rule, solving each step for all table rows at once with `pymrm.newton`. Unknowns are
# scaled to order one (C_H2 and C_H2S by their feed values, the product concentrations by
# C_DBT,0, the space time by C_DBT,0 X/(r3 + r7) at the inlet; pitfall P7), the Jacobian of
# a step is the identity minus h/2 times the complex-step derivative of the right-hand side,
# assembled as one CSC block-diagonal matrix. `pymrm.checks.find_roots` locates the
# conversions and concentrations stated as thresholds, `observed_orders` measures the
# orders of the finite-difference and march ladders, and `check_jacobian` checks the
# analytic Jacobian of the refit.

# %%
def data_T(tab, T):
    """Rows of temperature ``T`` with both product rates."""
    m = (tab["T"] == T) & tab["both"]
    return {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in tab.items()}


def perturbed(d, rng, amp=1.0):
    """One draw of the data within the half-units of every printed digit."""
    out = dict(d)
    for c in ("C_DBT", "C_H2", "C_H2S", "r_HDS", "r_HYD"):
        out[c] = d[c] + amp * d[c + "_h"] * rng.uniform(-1.0, 1.0, size=d[c].shape)
    return out


def args(d):
    return d["C_DBT"], d["C_H2"], d["C_H2S"]


def r_obs(d, eq):
    return d["r_HDS"] if eq in HDS_EQS else d["r_HYD"]


def sel(r3, r7, cfg):
    """Selectivity: HYD/HDS (Figs 9, 10) or the HDS/HYD of p. 664."""
    return r7 / r3 if cfg["sel"] == "HYD/HDS" else r3 / r7


CFG0 = dict(m1=True, plus10=True, half5=True, phi6_scale=None, weights=None, s2_dof=True, sel="HYD/HDS",
            power3=2.0, h2s_bed=True, E_kp_shift=0.0, R=R_GAS, fd="central",
            scheme="trapezoid", gap_basis="DBT", band_amp=1.0, level=0.95, F_dof_shift=0,
            sumfit_bp=True, jac_sign_KH=1.0, mdG_T_coef=None, fig10_CD=FIG10["CD"],
            misread=None, ci_scale=1.0, sum_edit=None, pct_div=1.96)


def band_stats(D, c, base):
    """SSR/phi of the printed constants over ``N_BAND`` draws of the data within the
    half-units of every printed digit (seeds ``base`` to ``base + N_BAND - 1``)."""
    kw = dict(plus10=c["plus10"], power3=c["power3"], half5=c["half5"])
    fits = [(eq, T) for eq in HDS_EQS + HYD_EQS for T in T_LIST]
    band = np.empty((N_BAND, len(fits)))
    for s in range(N_BAND):
        rng = np.random.default_rng(base + s)
        Dp = {T: perturbed(D[T], rng, c["band_amp"]) for T in T_LIST}
        for j, (eq, T) in enumerate(fits):
            p, phi, _, _ = printed_params(eq, T, phi6_scale=c["phi6_scale"])
            band[s, j] = ssr(eq, p, *args(Dp[T]), r_obs(Dp[T], eq), **kw) / phi
    mu, sd = band.mean(axis=0), band.std(axis=0, ddof=1)
    z = np.abs(mu - 1.0) / sd
    return {"_z": z, "R1_band_z_max": float(z.max()),
            "R1_band_n_in95": int(np.sum(z < stats.norm.ppf(0.975))),
            "R1_band_n_in99": int(np.sum(z < stats.norm.ppf(0.995))),
            "R1_band_sd_rel_median": float(np.median(sd / mu)), "_sd_rel": sd / mu,
            "_fits": fits}


def refit_band_spread(d, c, FIT, base):
    """Largest relative spread of the eq 3 and eq 7 refit constants at 573 K over
    ``N_SEEDS`` draws of the data within their half-units."""
    kw = dict(plus10=c["plus10"], power3=c["power3"], half5=c["half5"])
    spread = []
    for eq in (3, 7):
        vals = []
        for s in range(N_SEEDS):
            dp = perturbed(d, np.random.default_rng(base + s), c["band_amp"])
            vals.append([refit(eq, *args(dp), r_obs(dp, eq), FIT[eq, 573.0]["p"], **kw)["p"][n]
                         for n in NAMES[eq]])
        vals = np.array(vals)
        spread.append(np.max(vals.std(axis=0, ddof=1) / np.abs(vals.mean(axis=0))))
    return float(max(spread))


def part_r1(M, c, tab):
    """R1: the regression rebuilt (Tables 2-6)."""
    kw = dict(plus10=c["plus10"], power3=c["power3"], half5=c["half5"])
    D = {T: data_T(tab, T) for T in T_LIST}
    ratio = {}
    for eq in HDS_EQS + HYD_EQS:
        for T in T_LIST:
            p, phi, _, _ = printed_params(eq, T, phi6_scale=c["phi6_scale"])
            ratio[eq, T] = ssr(eq, p, *args(D[T]), r_obs(D[T], eq), **kw) / phi
    for T in T_LIST:
        for eq in (3, 7):
            M[f"R1_ssr_over_phi_eq{eq}_{T:.0f}"] = ratio[eq, T]
    M["R1_max_abs_ratio_minus_1_all30"] = max(abs(v - 1) for v in ratio.values())
    M["R1_ssr_over_phi_min"], M["R1_ssr_over_phi_max"] = min(ratio.values()), max(ratio.values())
    M["R1_n_fits"] = len(ratio)
    M["_ratio"] = ratio
    # as printed (M1) and literal eq 10 (M2): statements about the misprints
    raw = data_T(table(m1=False), 598.0)
    for eq in (3, 7):
        p, phi, _, _ = printed_params(eq, 598.0, phi6_scale=c["phi6_scale"])
        M[f"R1_break_asprinted_eq{eq}_598"] = ssr(eq, p, *args(raw), r_obs(raw, eq), **kw) / phi
    p, phi, _, _ = printed_params(10, 548.0, phi6_scale=c["phi6_scale"])
    M["R1_break_eq10_literal_548"] = ssr(10, p, *args(D[548.0]), D[548.0]["r_HYD"],
                                         plus10=False) / phi
    p, phi, _, _ = printed_params(7, 573.0, phi6_scale=16)
    M["R1_break_phi_scale_swap_eq7_573"] = ssr(7, p, *args(D[573.0]), D[573.0]["r_HYD"]) / phi
    # rounding band (V4): every printed digit of the data within its half-unit
    M.update(band_stats(D, c, 1000))
    M["R1_band_z_max_over_999"] = M["R1_band_z_max"] / stats.norm.ppf(0.9995)
    FIT = part_r1_refits(M, c, D)
    part_r1_ftests(M, c, D)
    return D, FIT


def part_r1_refits(M, c, D):
    """R1 refits: every form with printed bounds, and eqs 1, 3, 5, 7 per T."""
    kw = dict(plus10=c["plus10"], power3=c["power3"], half5=c["half5"])
    w = (lambda d, eq: 1.0 / (d["r_HDS_ci"] if eq in HDS_EQS else d["r_HYD_ci"])) \
        if c["weights"] == "ci" else (lambda d, eq: None)
    FIT, pm, pc, pF = {}, [], [], []
    hu, n_hu = [], 0
    for eq in (1, 2, 3, 5, 6, 7, 8, 9, 10):
        for T in T_LIST:
            p0, phi, ci, s = printed_params(eq, T, phi6_scale=c["phi6_scale"])
            f = refit(eq, *args(D[T]), r_obs(D[T], eq), p0, w=w(D[T], eq), **kw)
            iv = intervals(f["J"], f["ssr"], f["N"], s2_dof=c["s2_dof"], level=c["level"])
            f.update(iv=iv, phi=phi, p0=p0, ci=ci)
            FIT[eq, T] = f
            for j, n in enumerate(NAMES[eq]):
                if np.isfinite(ci[n]) and np.isfinite(iv["marginal"][j]):
                    pm.append(ci[n] / iv["marginal"][j])
                    pc.append(ci[n] / iv["conditional"][j])
                    npar = len(NAMES[eq])      # sqrt(p F(p, N - p)) in place of t
                    pF.append(pc[-1] * iv["t"] / np.sqrt(npar * stats.f.ppf(c["level"], npar, iv["dof"])))
                if eq in (1, 3, 5, 7):
                    hu.append(abs(f["p"][n] - p0[n]) / (half_unit(s[n]) * (1e-6 if n == "k" else 1)))
    M["_FIT"] = FIT
    M["R1_n_bounded_constants"] = len(pm)
    M["R1_n_bounded_fits"] = int(np.sum(FITS["k_ci_e6"] != ""))
    M["R1_printed_over_marg_min"], M["R1_printed_over_marg_max"] = min(pm), max(pm)
    M["R1_printed_over_cond_min"], M["R1_printed_over_cond_max"] = min(pc), max(pc)
    M["R1_printed_over_condF_min"], M["R1_printed_over_condF_max"] = min(pF), max(pF)
    M["_hu"] = np.array(hu)
    M["R1_refit_halfunits_max"] = float(max(hu))
    M["R1_refit_n_round_to_print"] = int(np.sum(np.array(hu) <= 1.0))
    M["R1_n_refit_constants"] = len(hu)
    r1_details(M, FIT)
    M["R1_refit_ssr_over_phi_max"] = max(FIT[e, T]["ssr"] / FIT[e, T]["phi"]
                                         for e in (1, 3, 5, 7) for T in T_LIST)
    sdr = dict(zip(M["_fits"], M["_sd_rel"]))
    M["R1_refit_excess_in_band_sd_max"] = max((FIT[e, T]["ssr"] / FIT[e, T]["phi"] - 1) / sdr[e, T]
                                              for e in (1, 3, 5, 7) for T in T_LIST)
    # weighted refit by the printed rate bounds: chi-square per degree of freedom only
    d = D[573.0]
    fw = refit(3, *args(d), d["r_HDS"], printed_params(3, 573.0)[0], w=1.96 / d["r_HDS_ci"], **kw)
    M["R1_weighted_chi2_per_dof_eq3_573"] = fw["chi2"] / (fw["N"] - 4)
    # second start (V3)
    gap = 0.0
    for start in (1.5, 0.67):
        g = refit(3, *args(d), d["r_HDS"], printed_params(3, 573.0)[0], start=start,
                  w=w(d, 3), **kw)
        gap = max(gap, max(abs(g["p"][n] / FIT[3, 573.0]["p"][n] - 1) for n in NAMES[3]))
    M["V3_second_start_relgap"] = gap
    M["R1_refit_band_spread_rel_max"] = refit_band_spread(d, c, FIT, 2000)
    return FIT


def r1_details(M, FIT):
    """The eq 3 and eq 7 refits at 573 K, as the check values name them."""
    f7, f3 = FIT[7, 573.0], FIT[3, 573.0]
    M["R1_refit_eq7_573_k"], M["R1_refit_eq7_573_KDBT"] = f7["p"]["k"], f7["p"]["KD"]
    M["R1_refit_eq7_573_ssr_over_phi"] = f7["ssr"] / f7["phi"]
    M["R1_eq7_573_t95"] = f7["iv"]["t"]
    M["R1_eq7_573_marg95_k"], M["R1_eq7_573_marg95_KDBT"] = f7["iv"]["marginal"]
    M["R1_eq7_573_corr_k_KDBT"] = f7["iv"]["corr"][0, 1]
    M["R1_eq7_573_printed_over_marg_k"] = f7["ci"]["k"] / f7["iv"]["marginal"][0]
    M["R1_eq7_573_printed_over_cond_k"] = f7["ci"]["k"] / f7["iv"]["conditional"][0]
    tag = {"k": "k", "KD": "KDBT", "KH": "KH2", "KS": "KH2S"}
    for j, n in enumerate(NAMES[3]):
        M[f"R1_refit_eq3_573_{tag[n]}"] = f3["p"][n]
        M[f"R1_eq3_573_marg95_{tag[n]}"] = f3["iv"]["marginal"][j]
        M[f"R1_eq3_573_printed_over_marg_{tag[n]}"] = f3["ci"][n] / f3["iv"]["marginal"][j]
        M[f"R1_eq3_573_printed_over_cond_{tag[n]}"] = f3["ci"][n] / f3["iv"]["conditional"][j]
    M["R1_refit_eq3_573_ssr_over_phi"] = f3["ssr"] / f3["phi"]
    M["R1_eq3_573_corr_k_KH2"] = f3["iv"]["corr"][0, 2]
    for T in T_LIST:
        M[f"R1_eq3_dof_{T:.0f}"] = FIT[3, T]["iv"]["dof"]
        M[f"R1_eq7_dof_{T:.0f}"] = FIT[7, T]["iv"]["dof"]


def part_r1_ftests(M, c, D):
    """R1: extra-sum-of-squares F tests from the printed phi_min (E10)."""
    for T in T_LIST:
        N = int(D[T]["both"].sum())
        phi1, phi3 = printed_params(1, T)[1], printed_params(3, T)[1]
        dof = N - 4 + c["F_dof_shift"]
        F = (phi1 - phi3) / (phi3 / dof)
        M[f"R1_F_eq1_vs_eq3_{T:.0f}"], M[f"R1_p_eq1_vs_eq3_{T:.0f}"] = F, stats.f.sf(F, 1, dof)
        phi7, phi8 = (printed_params(e, T, phi6_scale=c["phi6_scale"])[1] for e in (7, 8))
        F = (phi7 - phi8) / (phi8 / (N - 3 + c["F_dof_shift"]))
        M[f"R1_p_eq7_vs_eq8_{T:.0f}"] = stats.f.sf(F, 1, N - 3 + c["F_dof_shift"])


def part_r2(M, c, tab, s):
    """R2: three-point temperature functions of Tables 5-6 against the Summary."""
    R = c["R"]
    u = 1.0 / np.array(T_LIST)
    P3 = [printed_params(3, T)[0] for T in T_LIST]
    P7 = [printed_params(7, T)[0] for T in T_LIST]
    t90 = stats.t.ppf(0.95, 1)
    def fit(y, sign, key):
        b, a, sb, _, _ = line_fit(u, y)
        M[f"R2_{key}_Jkmol"] = sign * R * b
        M[f"R2_{key}_A"] = np.exp(a)
        M[f"R2_{key}_t90se_Jkmol"] = t90 * R * sb
    fit([np.log(p["k"] / (p["KD"] * p["KH"])) for p in P3], -1, "Ekprime3")
    fit([np.log(p["KD"]) for p in P3], 1, "qDBT3")
    fit([np.log(p["KH"]) for p in P3], 1, "qH23")
    fit([np.log(p["KS"]) for p in P3], 1, "qH2S3")
    fit([np.log(p["k"] / p["KD"]) for p in P7], -1, "Ekprime7")
    fit([np.log(p["KD"]) for p in P7], 1, "qDBT7")
    # rounding box of the nine Table 5 inputs of E(k'), eq 3
    S3 = [printed_params(3, T)[3] for T in T_LIST]
    E = []
    for sg in itertools.product((-1, 1), repeat=9):
        y = []
        for i, st in enumerate(S3):
            k = float(st["k"]) + sg[3 * i] * half_unit(st["k"])
            KD = float(st["KD"]) + sg[3 * i + 1] * half_unit(st["KD"])
            KH = float(st["KH"]) + sg[3 * i + 2] * half_unit(st["KH"])
            y.append(np.log(k * 1e-6 / (KD * KH)))
        E.append(-R * line_fit(u, y)[0])
    M["R2_Ekprime3_round_min"], M["R2_Ekprime3_round_max"] = min(E), max(E)
    M["R2_Ekprime3_gap_over_round_halfwidth"] = abs(M["R2_Ekprime3_Jkmol"] - s["kp3_E"]) / (
        (max(E) - min(E)) / 2)
    # Summary against the tables at the standard rows
    for T, p3, p7 in zip(T_LIST, P3, P7):
        d = std_row(tab, T)
        r3s, r7s = summary_rates(T, *d, s)
        M[f"R2_Ssummary_over_S37table_std_{T:.0f}"] = (r7s / r3s) / (
            rate(7, p7, *d) / rate(3, p3, *d, power3=c["power3"]))


def std_row(tab, T):
    """The standard-condition row of each table (rows 5, 5, 4: C_H2 0.19 to 0.20)."""
    row = {548.0: 5, 573.0: 5, 598.0: 4}[T]
    m = (tab["T"] == T) & (tab["row"] == row)
    return tab["C_DBT"][m][0], tab["C_H2"][m][0], tab["C_H2S"][m][0]


def summary_of(c):
    """The Summary constants, with a break row's edits."""
    s = dict(SUM, kp3_E=SUM["kp3_E"] + c["E_kp_shift"])
    s.update(c["sum_edit"] or {})
    return s


def part_t0(M, c, s):
    """Values at the test condition T0 (Summary and 573 K tables)."""
    T, CD, CH, CS = T0["T"], T0["CD"], T0["CH"], T0["CS"]
    r3, r7 = summary_rates(T, CD, CH, CS, s)
    M["T0_summary_r3"], M["T0_summary_r7"], M["T0_summary_S"] = r3, r7, sel(r3, r7, c)
    E3, E7, terms = summary_eapp(T, CD, CH, CS, s)
    M["T0_summary_Eapp3_Jkmol"], M["T0_summary_Eapp7_Jkmol"] = E3, E7
    M["T0_summary_dEapp_Jkmol"] = E3 - E7
    for k, v in terms.items():
        M[f"T0_summary_dEterm_{k}_Jkmol"] = v
    M["T0_summary_dEterms_sum_gap"] = abs(sum(terms.values()) - (E3 - E7)) / abs(E3 - E7)
    p3, p5, p7 = (printed_params(e, T)[0] for e in (3, 5, 7))
    r3t = rate(3, p3, CD, CH, CS, power3=c["power3"])
    r5t, r7t = rate(5, p5, CD, CH, CS, half5=c["half5"]), rate(7, p7, CD, CH, CS)
    M["T0_table_r3"], M["T0_table_r7"], M["T0_table_r5"] = r3t, r7t, r5t
    M["T0_table_S37"], M["T0_table_S57"] = sel(r3t, r7t, c), sel(r5t, r7t, c)
    xD, xS, xH = p3["KD"] * CD, p3["KS"] * CS, p3["KH"] * CH
    M["T0_table_dlnS_dlnCH2S"] = c["power3"] * xS / (1 + xD + xS)
    M["T0_table_dlnS_dlnCH2"] = xH / (1 + xH)


def series_rows(T, d):
    """The five rows of the H2S series, by H2S (standard row included)."""
    std = {548.0: 5, 573.0: 5, 598.0: 4}[T]
    k = [i for i in range(len(d["row"])) if d["row"][i] == std or d["row"][i] >= std + 9]
    return np.array(sorted(k, key=lambda i: d["C_H2S"][i]))


# codehealth: allow params -- one temperature of part_r3
def part_r3_series(M, c, T, d, Sm, S37, sig):
    """R3: the H2S series, with curves that have a constant maximum and that have none."""
    k, t = series_rows(T, d), f"{T:.0f}"
    C, S = d["C_H2S"][k], Sm[k]
    M.setdefault("_series", {})[T] = dict(C=C, Sm=S, S37=S37[k])
    slope = np.diff(S) / np.diff(C)
    M[f"R3_dSdC_first_{t}"], M[f"R3_dSdC_last_{t}"] = slope[0], slope[-1]
    M[f"_slopes_{t}"] = slope
    M[f"R3_S37_over_Smeas_0p012_{t}"] = S37[k][1] / S[1]
    for key, mx in (("max", True), ("nomax", False)):
        f = h2s_series_fit(C, S, sig[k], mx)
        M[f"R3_chi2_{key}_{t}"], M[f"_fit_{key}_{t}"] = f["chi2"], f["p"]
        # the same fit with the paper's +-10 % per rate (p. 666) as the 95 % bound of each rate
        s10 = np.hypot(0.10, 0.10) / c["pct_div"]
        M[f"R3_chi2_{key}_10pct_{t}"] = h2s_series_fit(C, S, np.full(len(C), s10), mx)["chi2"]


# codehealth: allow params -- one temperature of part_r3
def part_r3_relative(M, c, T, d, Sm, r7m):
    """R3: eq 3 refitted with equal relative errors, eq 7 as printed."""
    kw, t = dict(power3=c["power3"]), f"{T:.0f}"
    f = refit(3, *args(d), d["r_HDS"], printed_params(3, T)[0], w=1.0 / d["r_HDS"], **kw)
    S = sel(rate(3, f["p"], *args(d), **kw), r7m, c)
    o = np.argsort(d["C_H2S"])
    M[f"_rel_{t}"] = f["p"]
    M[f"R3_rel_S37_over_Smeas_top_{t}"] = S[o[-1]] / Sm[o[-1]]
    M[f"R3_rel_S37_over_Smeas_low_{t}"] = S[o[0]] / Sm[o[0]]
    M[f"R3_rel_S37_top_over_low_{t}"] = S[o[-1]] / S[o[0]]


# codehealth: allow params -- the 573 K constants of part_r3
def part_r3_levels(M, c, p3, p5, p7):
    """R3 and R4: an unmeasured corner of the box, and the temperature effect per H2S level."""
    # a corner of the concentration box with no measured row near it
    kw = dict(power3=c["power3"], half5=c["half5"])
    r3c, r5c = (rate(e, p, *CORNER, **kw) for e, p in ((3, p3), (5, p5)))
    r7c = rate(7, p7, *CORNER)
    M["R3_corner_r5_over_r3_573"] = r5c / r3c
    # the standard feed without H2S, outside the tables
    for T in T_LIST:
        M[f"R3_r5_over_r3_noH2S_{T:.0f}"] = np.divide(
            *(rate(e, printed_params(e, T)[0], T0["CD"], T0["CH"], 0.0, **kw) for e in (5, 3)))
    M["R3_corner_S37_573"], M["R3_corner_S57_573"] = sel(r3c, r7c, c), sel(r5c, r7c, c)
    # temperature effect at each H2S level of the tables
    for j, lev in enumerate(LEVELS):
        a, b = M["_series"][548.0], M["_series"][598.0]
        M[f"R3_Smeas_548_over_598_{lev}"] = a["Sm"][j] / b["Sm"][j]
        M[f"R3_S37_548_over_598_{lev}"] = a["S37"][j] / b["S37"][j]


def part_r3(M, c, D):
    """R3: S against H2S, measured and from eqs 3/7 and 5/7 with the printed constants."""
    allz37, allz57, all10_37, all10_57 = [], [], [], []
    ser3, ser5 = [], []
    M["_r3"] = {}
    for T in T_LIST:
        d = D[T]
        p3, p5, p7 = (printed_params(e, T)[0] for e in (3, 5, 7))
        r3m = rate(3, p3, *args(d), power3=c["power3"])
        r5m, r7m = rate(5, p5, *args(d), half5=c["half5"]), rate(7, p7, *args(d))
        Sm = sel(d["r_HDS"], d["r_HYD"], c)
        S37, S57 = sel(r3m, r7m, c), sel(r5m, r7m, c)
        sig = np.hypot(d["r_HDS_ci"] / d["r_HDS"], d["r_HYD_ci"] / d["r_HYD"]) / 1.96
        allz37.append(np.abs(np.log(S37 / Sm)) / (1.96 * sig))
        allz57.append(np.abs(np.log(S57 / Sm)) / (1.96 * sig))
        all10_37.append(np.abs(np.log(S37 / Sm)))
        all10_57.append(np.abs(np.log(S57 / Sm)))
        o = np.argsort(d["C_H2S"])
        top, sec, low = o[-1], o[-2], o[0]
        t = f"{T:.0f}"
        M[f"R3_Smeas_top_{t}"] = Sm[top]
        M[f"R3_S37_over_Smeas_top_{t}"] = S37[top] / Sm[top]
        M[f"R3_S57_over_Smeas_top_{t}"] = S57[top] / Sm[top]
        M[f"R3_Smeas_top_over_low_{t}"] = Sm[top] / Sm[low]
        M[f"R3_S37_top_over_low_{t}"] = S37[top] / S37[low]
        L = np.log(d["C_H2S"][top] / d["C_H2S"][sec])
        M[f"R3_local_logslope_meas_{t}"] = np.log(Sm[top] / Sm[sec]) / L
        M[f"R3_local_logslope_sigma_{t}"] = np.hypot(sig[top], sig[sec]) / L
        M[f"R3_local_logslope_S37_{t}"] = np.log(S37[top] / S37[sec]) / L
        # the paper's +-10 % per rate (p. 666) is a 95 % bound: sigma = 0.10/1.96 per rate
        s10 = np.hypot(0.10, 0.10) / c["pct_div"]
        M[f"R3_local_logslope_sigma10_{t}"] = np.hypot(s10, s10) / L
        M[f"R3_logslope_meas_sigmas10_from_0_{t}"] = M[f"R3_local_logslope_meas_{t}"] / M[f"R3_local_logslope_sigma10_{t}"]
        M[f"R3_logslope_meas_sigmas_from_0_{t}"] = M[f"R3_local_logslope_meas_{t}"] / M[f"R3_local_logslope_sigma_{t}"]
        res = (d["r_HDS"] - r3m) ** 2
        M[f"R3_share_of_ssr_top2_eq3_{t}"] = (res[top] + res[sec]) / res.sum()
        # measured rate behind S: calculated over measured hydrogenolysis rate
        M[f"R3_r3_over_rHDS_top_{t}"] = r3m[top] / d["r_HDS"][top]
        M[f"R3_r5_over_rHDS_top_{t}"] = r5m[top] / d["r_HDS"][top]
        ks = series_rows(T, d)
        ser3.append(r3m[ks] / d["r_HDS"][ks])
        ser5.append(r5m[ks] / d["r_HDS"][ks])
        part_r3_series(M, c, T, d, Sm, S37, sig)
        part_r3_relative(M, c, T, d, Sm, r7m)
        M["_r3"][T] = dict(d=d, Sm=Sm, S37=S37, S57=S57, sig=sig, top=top, low=low, p3=p3, p5=p5, p7=p7)
    for key, ser in (("r3", ser3), ("r5", ser5)):
        M[f"R3_{key}_over_rHDS_series_min"] = np.concatenate(ser).min()
        M[f"R3_{key}_over_rHDS_series_max"] = np.concatenate(ser).max()
    M["_z37"], M["_z57"] = np.concatenate(allz37), np.concatenate(allz57)
    M["_l37"], M["_l57"] = np.concatenate(all10_37), np.concatenate(all10_57)
    M["R3_n_rows"] = len(M["_z37"])
    M["R3_count_outside_band_S37_of50"] = int(np.sum(M["_z37"] > 1))
    M["R3_count_outside_band_S57_of50"] = int(np.sum(M["_z57"] > 1))
    L10 = np.hypot(0.10, 0.10)       # each rate within +-10 % (p. 666), combined in quadrature
    M["_L10"] = L10
    M["R3_count_outside_10pct_S37"] = int(np.sum(M["_l37"] > L10))
    M["R3_count_outside_10pct_S57"] = int(np.sum(M["_l57"] > L10))
    # p. 670 extrapolation to C_H2S = 0.2 at 573 K, other concentrations at T0
    p3, p5, p7 = (printed_params(e, 573.0)[0] for e in (3, 5, 7))
    def S_at(cs, e, p):
        return sel(rate(e, p, T0["CD"], T0["CH"], cs, power3=c["power3"], half5=c["half5"]),
                   rate(7, p7, T0["CD"], T0["CH"], cs), c)
    M["R3_S37_0p2_over_0p0682_573"] = S_at(0.2, 3, p3) / S_at(0.0682, 3, p3)
    M["R3_S57_0p2_over_0p0682_573"] = S_at(0.2, 5, p5) / S_at(0.0682, 5, p5)
    part_r3_levels(M, c, p3, p5, p7)


def part_r4_feeds(M, c, tab):
    """R4: eqs 3/7 against the measured ratio over each 25 K step, all feeds near 0.02 H2S."""
    ratio, r5m = {}, []                   # S of eqs 3/7 over the measured S; eq 5 over the measured rate
    for T in T_LIST:
        p3, p5, p7 = (printed_params(e, T)[0] for e in (3, 5, 7))
        for i in np.flatnonzero((tab["T"] == T) & np.isfinite(tab["r_HDS"])):
            d = [tab[k][i] for k in ("C_DBT", "C_H2", "C_H2S")]
            ratio[T, int(tab["row"][i])] = (
                sel(rate(3, p3, *d, power3=c["power3"]), rate(7, p7, *d), c)
                / sel(tab["r_HDS"][i], tab["r_HYD"][i], c))
            r5m.append(rate(5, p5, *d, half5=c["half5"]) / tab["r_HDS"][i])
    M["R3_r5_over_rHDS_all_min"], M["R3_r5_over_rHDS_all_max"] = min(r5m), max(r5m)
    low = [np.flatnonzero((tab["T"] == T) & (tab["row"] == r))[0] for T, r in zip(T_LIST, (9, 9, 8))]
    M["_ci_low_DBT"] = [tab["r_HDS_ci"][i] / tab["r_HDS"][i] for i in low]
    M["_steps"] = [(a, b, ratio[548.0, a] / ratio[573.0, a] - 1, ratio[573.0, a] / ratio[598.0, b] - 1)
                   for a, b in FEEDS]
    M["R4_S37_step_gap_max_feeds"] = max(abs(v) for row in M["_steps"] for v in row[2:])


def part_r4(M, c, tab, s):
    """R4: S against T at the standard rows."""
    R = c["R"]
    Sm, Sx = [], {1: [], 3: [], 5: [], "sum": []}
    for T in T_LIST:
        d = std_row(tab, T)
        m = (tab["T"] == T) & (tab["row"] == {548.0: 5, 573.0: 5, 598.0: 4}[T])
        Sm.append(sel(tab["r_HDS"][m][0], tab["r_HYD"][m][0], c))
        p7 = printed_params(7, T)[0]
        for e in (1, 3, 5):
            Sx[e].append(sel(rate(e, printed_params(e, T)[0], *d, power3=c["power3"], half5=c["half5"]),
                             rate(7, p7, *d), c))
        Sx["sum"].append(sel(*summary_rates(T, *d, s), c))
    for T, v in zip(T_LIST, Sm):
        M[f"R4_Smeas_std_{T:.0f}"] = v
    M["R4_Smeas_548_over_598"] = Sm[0] / Sm[2]
    b, _, sb, _, _ = line_fit(1.0 / np.array(T_LIST), np.log(Sm))
    M["R4_dEapp_meas_Jkmol"], M["R4_dEapp_meas_se_Jkmol"] = R * b, R * sb
    # eqs 3/7 against the measured ratio over each step of 25 K: below (548/573), above (573/598)
    M["R4_S37_step_548_573_below_meas"] = 1 - (Sx[3][0] / Sx[3][1]) / (Sm[0] / Sm[1])
    M["R4_S37_step_573_598_above_meas"] = (Sx[3][1] / Sx[3][2]) / (Sm[1] / Sm[2]) - 1
    part_r4_feeds(M, c, tab)
    M["R4_S17_548_over_598"] = Sx[1][0] / Sx[1][2]
    M["R4_S37_548_over_598"] = Sx[3][0] / Sx[3][2]
    M["R4_S57_548_over_598"] = Sx[5][0] / Sx[5][2]
    M["R4_Ssummary_548_over_598"] = Sx["sum"][0] / Sx["sum"][2]
    M["R4_Ediff_only_548_over_598"] = np.exp((s["kp3_E"] - s["k7_E"]) / R_GAS
                                             * (1 / 548.0 - 1 / 598.0))
    M["_Sstd"] = (Sm, Sx)
    sg = []
    for T in (548.0, 598.0):
        m = (tab["T"] == T) & (tab["row"] == {548.0: 5, 598.0: 4}[T])
        sg.append(np.hypot(tab["r_HDS_ci"][m][0] / tab["r_HDS"][m][0],
                           tab["r_HYD_ci"][m][0] / tab["r_HYD"][m][0]) / 1.96)
    sr = np.hypot(*sg)
    M["R4_S37_ratio_gap_sigmas"] = np.log(M["R4_Smeas_548_over_598"] / M["R4_S37_548_over_598"]) / sr
    M["R4_Ssummary_ratio_gap_sigmas"] = np.log(M["R4_Smeas_548_over_598"] / M["R4_Ssummary_548_over_598"]) / sr


# codehealth: allow params -- the row index of part_r5
def part_r5_eq5(M, c, rows, lows, tops, col):
    """R5: the bias of S at the lowest and highest H2S rows with eq 5 in place of eq 3."""
    jj = np.array(2 * (lows + tops))
    TT = [rows[j][0] for j in jj]
    p5, p7 = ({n: np.array([printed_params(e, T)[0][n] for T in TT]) for n in NAMES[e]} for e in (5, 7))
    pf = PlugFlowCheckEq5(p5, p7, *(col(k)[jj] for k in ("C_DBT", "C_H2", "C_H2S")),
                          nH=np.repeat([2.0, 5.0], 6), fS=np.repeat([0.0, 1.0], 6),
                          h2s_bed=c["h2s_bed"], half5=c["half5"])
    lo, hi = pf.march(X_END, N5, c["scheme"])["S"], pf.march(X_END, 2 * N5, c["scheme"])["S"]
    b5 = (hi + (hi - lo) / (3.0 if c["scheme"] == "trapezoid" else 1.0) - 1).reshape(2, 2, 3)
    M["R5_low_S_bias_min_eq5"], M["R5_low_S_bias_max_eq5"] = b5[:, 0].min(), b5[:, 0].max()
    M["R5_top_S_bias_max_eq5"] = b5[:, 1].max()
    M["_b5"] = b5


def part_r5(M, c, D):
    """R5: the differential method checked by plug flow to X = 0.14 at every row."""
    rows = [(T, i) for T in T_LIST for i in range(len(D[T]["C_DBT"]))]
    def col(key):
        return np.array([D[T][key][i] for T, i in rows])
    P3 = {n: np.array([printed_params(3, T)[0][n] for T, _ in rows]) for n in NAMES[3]}
    P7 = {n: np.array([printed_params(7, T)[0][n] for T, _ in rows]) for n in NAMES[7]}
    out = {}
    for case, (nH, fS) in (("a", (2.0, 0.0)), ("b", (5.0, 1.0))):
        pf = PlugFlowCheck(P3, P7, col("C_DBT"), col("C_H2"), col("C_H2S"), nH=nH, fS=fS,
                           h2s_bed=c["h2s_bed"], power3=c["power3"])
        lo, hi = pf.march(X_END, 64, c["scheme"]), pf.march(X_END, 128, c["scheme"])
        q = 3.0 if c["scheme"] == "trapezoid" else 1.0
        out[case] = {k: hi[k] + (hi[k] - lo[k]) / q for k in ("HDS", "HYD", "S")}
    M["_r5"] = (rows, out)
    idx = {(T, i): j for j, (T, i) in enumerate(rows)}
    for name, T, which in (("low", 573.0, "low"), ("top", 573.0, "top")):
        j = idx[T, M["_r3"][T][which]]
        for case in ("a", "b"):
            for k in ("HDS", "HYD", "S"):
                M[f"R5_573_{name}_{case}_{k}_secant_over_inlet"] = out[case][k][j]
    lows = [idx[T, M["_r3"][T]["low"]] for T in T_LIST]
    tops = [idx[T, M["_r3"][T]["top"]] for T in T_LIST]
    M["R5_low_S_bias_min"] = min(out["a"]["S"][j] for j in lows) - 1
    M["R5_low_S_bias_max"] = max(out["b"]["S"][j] for j in lows) - 1
    part_r5_eq5(M, c, rows, lows, tops, col)
    # removal test for R3: the measured S read as a secant, mapped back to the inlet
    corr = []
    for T, j in zip(T_LIST, tops):
        r = M["_r3"][T]
        for case in ("a", "b"):
            bias = out[case]["S"][j] if c["sel"] == "HYD/HDS" else 1 / out[case]["S"][j]
            corr.append(r["S37"][r["top"]] / (r["Sm"][r["top"]] / bias))
    M["R5_top_S37_over_Sinlet_min"] = min(corr)
    # the conversion at which the S bias of each low-H2S row equals its 95 % band
    for T in T_LIST:
        r = M["_r3"][T]
        i = r["low"]
        pf = PlugFlowCheck(r["p3"], r["p7"], r["d"]["C_DBT"][i], r["d"]["C_H2"][i],
                           r["d"]["C_H2S"][i], nH=2.0, fS=0.0, h2s_bed=c["h2s_bed"],
                           power3=c["power3"])
        band = 1.96 * r["sig"][i]
        def f(X):
            a, b = pf.march(X, 12, c["scheme"])["S"][0], pf.march(X, 24, c["scheme"])["S"][0]
            q = 3.0 if c["scheme"] == "trapezoid" else 1.0
            return np.log(b + (b - a) / q) - band
        fr = find_roots(f, 0.002, X_END, n_scan=8)
        if len(fr["roots"]) != 1:
            M.setdefault("_refused", []).append(f"{T:.0f} K: {len(fr['roots'])} roots of the bias-band equation")
            M[f"R5_X_bias_eq_band_{T:.0f}"] = np.nan
        else:
            M[f"R5_X_bias_eq_band_{T:.0f}"] = fr["roots"][0]


def part_r6(M, c, tab, s):
    """R6: the design statements (Figure 10, H2 series, carbon gap, sum fit, Table 1)."""
    T, CH, CS, CD = FIG10["T"], FIG10["CH"], FIG10["CS"], c["fig10_CD"]
    def S_sum(cd, ss=s):
        return sel(*summary_rates(T, cd, CH, CS, ss), c)
    M["R6_fig10_corner_S_cd0p032"] = S_sum(CD)
    # closed-form limit C_DBT -> 0: r3/C_D and r7/C_D are finite
    RT = R_GAS * T
    kp = s["kp3_A"] * np.exp(-s["kp3_E"] / RT)
    KH = s["KH_A"] * np.exp(s["KH_q"] / RT)
    KS = s["KS_A"] * np.exp(s["KS_q"] / RT)
    KD = s["KD3_A"] * np.exp(s["KD3_q"] / RT)
    k7 = s["k7_A"] * np.exp(-s["k7_E"] / RT) * s["KD7_A"] * np.exp(s["KD7_q"] / RT)
    lim = (k7 * CH) / (kp * KD * KH * CH / ((1 + KS * CS) ** 2 * (1 + KH * CH)))
    M["R6_fig10_corner_S_limit_cd0"] = lim if c["sel"] == "HYD/HDS" else 1 / lim
    target = printed("fig10_S_max") if c["sel"] == "HYD/HDS" else 1 / printed("fig10_S_max")
    fr = find_roots(lambda cd: S_sum(cd) - target, 1e-5, 0.032, log=True)
    if len(fr["roots"]) != 1:
        M.setdefault("_refused", []).append(f"Figure 10: {len(fr['roots'])} roots for C_DBT")
        M["R6_fig10_cd_for_63p4"] = np.nan
    else:
        M["R6_fig10_cd_for_63p4"] = fr["roots"][0]
    # rounding of the twelve printed Summary digits at the corner (4096 corners)
    keys = list(SUMMARY_KEYS)
    hs = np.array([half_unit(PN.loc[SUMMARY_KEYS[k], "value"]) for k in keys])
    sg = np.array(list(itertools.product((-1.0, 1.0), repeat=len(keys))))
    ss = {k: s[k] + sg[:, i] * hs[i] for i, k in enumerate(keys)}
    Sc = S_sum(CD, ss)
    M["R6_fig10_corner_round_min"], M["R6_fig10_corner_round_max"] = Sc.min(), Sc.max()
    # H2 series at 573 K (rows 1-8)
    m = (tab["T"] == 573.0) & (tab["row"] <= 8)
    Sh = sel(tab["r_HDS"][m], tab["r_HYD"][m], c)
    M["R6_Smeas_H2_top_over_low_573"] = Sh[np.argmax(tab["C_H2"][m])] / Sh[np.argmin(tab["C_H2"][m])]
    # carbon gap over the rows with both rates
    b = tab["both"]
    den = tab["r_DBT"][b] if c["gap_basis"] == "DBT" else (tab["r_HDS"][b] + tab["r_HYD"][b])
    gap = (tab["r_DBT"][b] - tab["r_HDS"][b] - tab["r_HYD"][b]) / den
    M["_gap"] = gap
    M["R6_carbon_gap_mean"] = gap.mean()
    M["R6_carbon_gap_min"], M["R6_carbon_gap_max"] = gap.min(), gap.max()
    M["R6_carbon_gap_count_10_20pct"] = int(np.sum((gap >= 0.10) & (gap <= 0.20)))
    # sum fit r_DBT = a r3 + b r7, Tables 5-6 constants fixed (p. 670, "by 7 and 33%")
    for T in T_LIST:
        mm = (tab["T"] == T) & (np.isfinite(tab["r_DBT"]))
        if not c["sumfit_bp"]:
            mm &= tab["both"]
        A = np.column_stack([rate(3, printed_params(3, T)[0], tab["C_DBT"][mm], tab["C_H2"][mm],
                                  tab["C_H2S"][mm], power3=c["power3"]),
                             rate(7, printed_params(7, T)[0], tab["C_DBT"][mm], tab["C_H2"][mm], 0.0)])
        a, bb = np.linalg.lstsq(A, tab["r_DBT"][mm], rcond=None)[0]
        M[f"R6_sumfit_a_HDS_{T:.0f}"], M[f"R6_sumfit_b_HYD_{T:.0f}"] = a, bb
        M[f"R6_sumfit_b_over_a_{T:.0f}"] = bb / a
    part_m4(M, c)


def part_m4(M, c):
    """M4: Table 1's formula against its printed equilibrium constants."""
    mdG = PN.loc["table1_mdG", "value"]
    c0, c1 = (float(v) for v in re.findall(r"[-+]?\d+\.?\d*e[-+]?\d+", mdG))
    if c["mdG_T_coef"] is not None:
        c1 = c["mdG_T_coef"]
    M["M4_KX_from_printed_formula_548"] = np.exp((c0 + 548.0 * c1) / (R_GAS * 548.0))
    KX = [printed(f"table1_KX_{T:.0f}") for T in T_LIST]
    b1, a1, _, _, _ = line_fit(1.0 / np.array(T_LIST), np.log(KX))
    M["M4_dH_from_KX_Jkmol"], M["M4_dS_from_KX_JkmolK"] = -c["R"] * b1, c["R"] * a1


def fd_ladder(f, x, h0, scheme, scale):
    """Central (or forward) differences of ``f`` at ``x`` on h = h0 / 2^k, k = 0..10, with
    observed orders over the triples where the differences exceed the round-off companion
    eps |f| / h by 100."""
    ns = [2 ** k for k in range(11)]
    def D(n):
        h = h0 / n
        if scheme == "central":
            return (f(x + h) - f(x - h)) / (2 * h)
        return (f(x + h) - f(x)) / h
    oo = observed_orders(D, ns)
    v = np.asarray(oo["values"])
    comp = EPS * scale / (h0 / np.array(ns, float))
    dif = np.abs(np.diff(v))
    ok = [i for i in range(len(oo["orders"])) if min(dif[i], dif[i + 1]) > 100 * comp[i + 2]]
    return np.asarray(oo["orders"])[ok], v, len(ok)


def part_v(M, c, s):
    """V1 (finite-difference ladders), V2 (march ladder and Radau), V3 (Jacobian)."""
    T, CD, CH, CS = T0["T"], T0["CD"], T0["CH"], T0["CS"]
    u0 = 1.0 / T
    lnr3 = lambda u: np.log(summary_rates(1.0 / u, CD, CH, CS, s)[0])
    lnr7 = lambda u: np.log(summary_rates(1.0 / u, CD, CH, CS, s)[1])
    p3, p7 = printed_params(3, T)[0], printed_params(7, T)[0]
    lnS_cs = lambda x: np.log(rate(7, p7, CD, CH, 0.0) / rate(3, p3, CD, CH, np.exp(x), power3=c["power3"]))
    lnS_ch = lambda x: np.log(rate(7, p7, CD, np.exp(x), 0.0) / rate(3, p3, CD, np.exp(x), CS, power3=c["power3"]))
    orders, gaps, used = [], [], 0
    for f, x, h0, ref in ((lnr3, u0, 0.1 * u0, -M["T0_summary_Eapp3_Jkmol"] / R_GAS),
                          (lnr7, u0, 0.1 * u0, -M["T0_summary_Eapp7_Jkmol"] / R_GAS),
                          (lnS_cs, np.log(CS), 0.1, M["T0_table_dlnS_dlnCH2S"]),
                          (lnS_ch, np.log(CH), 0.1, M["T0_table_dlnS_dlnCH2"])):
        o, v, n = fd_ladder(f, x, h0, c["fd"], abs(f(x)))
        orders += list(o)
        used += n
        gaps.append(abs(v[-1] / ref - 1))
    M["V1_order_min"], M["V1_order_max"] = min(orders), max(orders)
    M["V1_triples_used"] = used
    M["V1_analytic_vs_fd_relgap_max"] = max(gaps)
    part_v2(M, c, p3, p7)
    part_v3(M, c, p3)


def part_v2(M, c, p3, p7):
    """V2: the pymrm march against the closed form E13 and against Radau."""
    CD, CH, CS = T0["CD"], T0["CH"], T0["CS"]
    # V2: eq 7 alone at constant C_H2 against the closed form E13
    pf = PlugFlowCheck(p3, p7, CD, CH, CS, nH=0.0, hds=False)
    ns = [25 * 2 ** k for k in range(6)]
    oo = observed_orders(lambda n: pf.march(X_END, n, c["scheme"])["HYD"][0], ns)
    exact = secant_closed_form_eq7(X_END, p7["KD"], CD)
    M["V2_closed_form_eq7_secant_over_inlet"] = exact
    v = np.asarray(oo["values"])
    dif = np.abs(np.diff(v))
    ok = [i for i in range(len(oo["orders"])) if min(dif[i], dif[i + 1]) > 100 * ns[i + 2] * EPS]
    M["V2_order_min"] = float(np.min(np.asarray(oo["orders"])[ok]))
    M["V2_order_max"] = float(np.max(np.asarray(oo["orders"])[ok]))
    M["V2_finest_relerr"] = abs(v[-1] / exact - 1)
    M["V2_roundoff_companion_finest"] = ns[-1] * EPS
    # V2: Richardson march against Radau on the full system (573 K low and top rows)
    r = M["_r3"][573.0]
    i = np.array([r["low"], r["top"]])
    gap = 0.0
    for nH, fS in ((2.0, 0.0), (5.0, 1.0)):
        pf = PlugFlowCheck(r["p3"], r["p7"], r["d"]["C_DBT"][i], r["d"]["C_H2"][i],
                           r["d"]["C_H2S"][i], nH=nH, fS=fS, h2s_bed=c["h2s_bed"], power3=c["power3"])
        lo, hi = pf.march(X_END, 64, c["scheme"]), pf.march(X_END, 128, c["scheme"])
        q = 3.0 if c["scheme"] == "trapezoid" else 1.0
        iv1, iv2 = pf.ivp(X_END, 1e-10), pf.ivp(X_END, 1e-12)
        for k in ("HDS", "HYD", "S"):
            rich = hi[k] + (hi[k] - lo[k]) / q
            gap = max(gap, np.max(np.abs(rich / iv2[k] - 1)))
            M.setdefault("_ivp_tol_gap", 0.0)
            M["_ivp_tol_gap"] = max(M["_ivp_tol_gap"], np.max(np.abs(iv1[k] / iv2[k] - 1)))
    M["V2_march_vs_radau_relgap"] = gap
    if M["_ivp_tol_gap"] > 1e-9:
        raise RuntimeError("Radau at rtol 1e-10 and 1e-12 disagree")


def part_v3(M, c, p3):
    """V3: the analytic refit Jacobian."""
    # V3: analytic Jacobian of the eq 3 residual against central differences, away from
    # the optimum (printed constants times 1.5)
    d = M["_r3"][573.0]["d"]
    sc = np.array([p3[n] for n in NAMES[3]])
    def fun(x):
        p = dict(zip(NAMES[3], x * sc))
        J = jac_analytic(3, p, *args(d)) * sc
        J[:, 2] *= c["jac_sign_KH"]
        return rate(3, p, *args(d)) - d["r_HDS"], J
    M["V3_jacobian_max_rel_error"] = check_jacobian(fun, np.full(4, 1.5))["max_rel_error"]


def study(**options):
    """Every number the page states, as a function of the options in ``CFG0``."""
    c = dict(CFG0, **options)
    M = {}
    tab = table(m1=c["m1"], misread=c["misread"], ci_scale=c["ci_scale"])
    D, FIT = part_r1(M, c, tab)
    M["_D"], M["_tab"] = D, tab
    s = summary_of(c)
    part_r2(M, c, tab, s)
    part_t0(M, c, s)
    part_r3(M, c, D)
    part_r4(M, c, tab, s)
    try:
        part_r5(M, c, D)
    except ValueError as err:             # a feed with too little H2 for the conversion: no march
        if "hydrogen" not in str(err):
            raise
        M.setdefault("_refused", []).append(f"R5 march: {err}")
    part_r6(M, c, tab, s)
    part_v(M, c, s)
    return M


CV_TABLE = load_data("check_values.csv", page=PAGE)


def check_values(M):
    """The page's value for every row of data/check_values.csv."""
    return {n: float(M[n]) for n in CV_TABLE.name}


t_ = time.perf_counter()
M = study()
T_STUDY = time.perf_counter() - t_
assert not M.get("_refused"), M.get("_refused")
CV = check_values(M)
with contextlib.redirect_stdout(io.StringIO()):
    DEV = assert_check_values(CV, page=PAGE)
M["check_values_worst_reldev"] = max(abs(v) for v in DEV.values())
say("Check values (a second route, `data/check_values.csv`): <<n:d>> of <<t:d>> rows agree "
    "within their tolerance; worst relative deviation <<w:.1e>>. One evaluation of every "
    "number on the page takes <<ts:.1f>> s.",
    n=len(DEV), t=len(CV_TABLE), w=M["check_values_worst_reldev"], ts=T_STUDY)

# %% [markdown]
# ## Results
#
# ### R1. The regression rebuilt (Tables 2-6)
#
# The printed constants of every form at every temperature, put back into the printed
# data, give the sum of squares phi_min the paper prints beside them. The rounding band
# draws every printed digit of the data uniformly within its half-unit (48 seeded draws)
# and recomputes SSR/phi; the printed phi_min passes when 1 lies inside the 99.9 % band.

# %%
r_ = M["_ratio"]
say("With Table 4 rows 9 and 10 read as 0.0153 and 0.0617 (M1) and eq 10 read with \"1 +\" "
    "(M2), SSR/phi_min lies between <<lo:.4f>> and <<hi:.4f>> over all <<n:d>> fits (largest "
    "|SSR/phi_min - 1| = <<mx:.4f>>). As printed, Table 4 gives <<a3:.1f>> (eq 3) and "
    "<<a7:.0f>> (eq 7) at 598 K, and eq 10 with \"1 x\" gives <<e10:.3g>> at 548 K: phi_min "
    "itself decides both misprints. Reading the Table 6 heading as 1e16 instead of 1e17 would "
    "give <<sw:.4f>> (eq 7, 573 K). Over the rounding band, 1 lies inside the 99.9 % band "
    "of every fit: the largest distance is <<zm:.2f>> band standard deviations, "
    "<<zq:.2f>> of the 99.9 % half-width (median band standard deviation <<sdm:.2%>> of "
    "SSR/phi). How many fits fall inside the narrower 95 % band depends on the seeds (V4), so "
    "the page states no such count. The chain from the printed data to the printed constants is intact.",
    lo=M["R1_ssr_over_phi_min"], hi=M["R1_ssr_over_phi_max"], n=M["R1_n_fits"], mx=M["R1_max_abs_ratio_minus_1_all30"],
    a3=M["R1_break_asprinted_eq3_598"], a7=M["R1_break_asprinted_eq7_598"],
    e10=M["R1_break_eq10_literal_548"], sw=M["R1_break_phi_scale_swap_eq7_573"],
    zq=M["R1_band_z_max_over_999"], zm=M["R1_band_z_max"],
    sdm=M["R1_band_sd_rel_median"])
FIT = M["_FIT"]
rows_ = []
for eq in (1, 3, 5, 7):
    for T in T_LIST:
        f = FIT[eq, T]
        rows_.append([eq, int(T), f["iv"]["dof"], f["ssr"] / f["phi"]]
                     + [f"{f['p'][n]:.4g} ± {f['iv']['marginal'][j]:.2g} (printed {f['p0'][n]:.4g} ± {f['ci'][n]:.2g})"
                        for j, n in enumerate(NAMES[eq])] + [""] * (4 - len(NAMES[eq])))
show(pd.DataFrame(rows_, columns=["eq", "T (K)", "dof", "SSR/phi_min", "k", "K_DBT", "K_H2 or K_H2S",
                                  "K_H2S"]), "c29refit", {"SSR/phi_min": "{:.4f}"})
f3, f7 = FIT[3, 573.0], FIT[7, 573.0]
say("Refits (unweighted, as the paper; marginal 95 % t-intervals from the linearised "
    "covariance s^2 (J'J)^-1 with s^2 = SSR/(N - p), degrees of freedom in the table). Eq 3 at "
    "573 K: SSR/phi_min = <<s3:.4f>>, correlation of k and K_H2 <<ck:.3f>>; eq 7: "
    "<<s7:.4f>>, correlation of k and K_DBT <<c7:.3f>>. The refit sums of squares are at most "
    "<<smx:.4f>> phi_min (<<ex:.2f>> band standard deviations above it). Of the <<nh:d>> refit "
    "constants of eqs 1, 3, 5 and 7, <<n1:d>> round to the printed entry (within half a unit of "
    "its last digit); the largest is <<hmx:.1f>> half-units away, while "
    "the sum of squares stays near phi_min, because the constants are strongly correlated. Over the rounding band the eq 3 and eq 7 refit constants "
    "at 573 K move by at most <<bs:.2%>> (relative standard deviation).",
    s3=f3["ssr"] / f3["phi"], ck=M["R1_eq3_573_corr_k_KH2"], s7=f7["ssr"] / f7["phi"],
    c7=M["R1_eq7_573_corr_k_KDBT"], smx=M["R1_refit_ssr_over_phi_max"],
    ex=M["R1_refit_excess_in_band_sd_max"], nh=M["R1_n_refit_constants"], n1=M["R1_refit_n_round_to_print"],
    hmx=M["R1_refit_halfunits_max"], bs=M["R1_refit_band_spread_rel_max"])
say("The printed bounds (\"95% confidence limits on the fitted parameters\", Tables 5-6) are "
    "not these intervals. Eq 3 at 573 K: printed over marginal <<m1:.3f>> (k), <<m2:.3f>> "
    "(K_DBT), <<m3:.3f>> (K_H2), <<m4:.3f>> (K_H2S). Over all <<nb:d>> printed bounds of the <<nf:d>> "
    "fits that print them, printed over marginal runs from <<pmn:.3f>> to <<pmx:.3f>> and printed "
    "over conditional (other constants held at the optimum) from <<pcn:.3f>> to <<pcx:.3f>>. "
    "With sqrt(p F(0.95; p, N - p)), p the number of constants, in place of t, printed over "
    "conditional runs from <<fmn:.3f>> to <<fmx:.3f>>: closer, but not exact. "
    "None of these reproduces the print, so the page could not identify the statistic behind "
    "the printed bounds from the paper; the page prints its own intervals and names them.",
    m1=M["R1_eq3_573_printed_over_marg_k"], m2=M["R1_eq3_573_printed_over_marg_KDBT"],
    m3=M["R1_eq3_573_printed_over_marg_KH2"], m4=M["R1_eq3_573_printed_over_marg_KH2S"],
    nb=M["R1_n_bounded_constants"], nf=M["R1_n_bounded_fits"], pmn=M["R1_printed_over_marg_min"],
    fmn=M["R1_printed_over_condF_min"], fmx=M["R1_printed_over_condF_max"],
    pmx=M["R1_printed_over_marg_max"], pcn=M["R1_printed_over_cond_min"],
    pcx=M["R1_printed_over_cond_max"])
say("Model choice from the printed phi_min (extra-sum-of-squares F test, eq 1 is eq 3 with "
    "K_H2 = 0): p = <<p1:.3f>>, <<p2:.3f>>, <<p3:.3f>> at 548, 573, 598 K; eq 7 against eq 8: "
    "p = <<q1:.2f>>, <<q2:.2f>>, <<q3:.2f>>. A refit of eq 3 at 573 K weighted by the printed rate bounds has a chi-square per "
    "degree of freedom of <<chi:.1f>>: the printed rate bounds do not describe the scatter of "
    "the rates about eq 3, so the page draws nothing else from a weighted fit.",
    p1=M["R1_p_eq1_vs_eq3_548"], p2=M["R1_p_eq1_vs_eq3_573"], p3=M["R1_p_eq1_vs_eq3_598"],
    q1=M["R1_p_eq7_vs_eq8_548"], q2=M["R1_p_eq7_vs_eq8_573"], q3=M["R1_p_eq7_vs_eq8_598"],
    chi=M["R1_weighted_chi2_per_dof_eq3_573"])

# %% [markdown]
# ### R2. Temperature functions (Figs 7, 8; Summary)

# %%
say("Three-point regressions of Tables 5-6 against 1/T: E of k' (eq 3) = <<e3:.4e>> J/kmol "
    "against the printed <<p3>>; over the rounding box of its nine Table 5 inputs E runs from "
    "<<lo:.4e>> to <<hi:.4e>>, so the printed value is consistent with rounding (gap "
    "<<g:.2f>> of the box half-width). E of k/K_DBT (eq 7) = <<e7:.4e>> against the Summary's "
    "<<p7>>. The text's bounds are close to t(0.95, 1) times the standard error of the slope, 90 % "
    "t-intervals with 1 degree of freedom: <<s3:.3e>> against the printed <<ps3>> for E of k', "
    "<<s7:.3e>> against <<ps7>> for eq 7. The Summary forms against Tables 5-6 at the "
    "standard rows: S(Summary)/S(tables) = <<a:.4f>>, <<b:.4f>>, <<cc:.4f>> at 548, 573, 598 K.",
    e3=M["R2_Ekprime3_Jkmol"], p3=PN.loc["sum_kprime3_E", "value"], lo=M["R2_Ekprime3_round_min"],
    hi=M["R2_Ekprime3_round_max"], g=M["R2_Ekprime3_gap_over_round_halfwidth"],
    e7=M["R2_Ekprime7_Jkmol"], p7=PN.loc["sum_kprimeKH2_7_E", "value"],
    s3=M["R2_Ekprime3_t90se_Jkmol"], ps3=PN.loc["E_kprime_eq3_pm", "value"],
    s7=M["R2_Ekprime7_t90se_Jkmol"], ps7=PN.loc["E_kprime_eq7_pm", "value"],
    a=M["R2_Ssummary_over_S37table_std_548"], b=M["R2_Ssummary_over_S37table_std_573"],
    cc=M["R2_Ssummary_over_S37table_std_598"])

# %% [markdown]
# ### R3. S against H2S (the core; Fig. 9)
#
# Measured S at every row with its band (A1: $\sigma_{\ln S}$ from the two printed rate
# bounds), against eq 3/7 (recommended) and eq 5/7 (eq 5 has nearly the lowest phi_min of
# the hydrogenolysis forms; eq 6 is lower at two temperatures) with the printed constants of each temperature, at each row's own concentrations.

# %%
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, T in zip(axs, T_LIST):
    r = M["_r3"][T]
    d = r["d"]
    m = (np.abs(d["C_DBT"] - 0.032) < 0.003) & (np.abs(d["C_H2"] - 0.195) < 0.02)
    err = np.vstack([r["Sm"][m] * (1 - np.exp(-1.96 * r["sig"][m])),
                     r["Sm"][m] * (np.exp(1.96 * r["sig"][m]) - 1)])
    ax.errorbar(d["C_H2S"][m], r["Sm"][m], yerr=err, fmt="ko", ms=4, capsize=2,
                label="Tables 2-4 (95 % band, A1)")
    cs = np.geomspace(1e-3, 0.2, 200)
    CDm, CHm = d["C_DBT"][m].mean(), d["C_H2"][m].mean()
    for e, p, st in ((3, r["p3"], "-"), (5, r["p5"], "--")):
        ax.plot(cs, rate(7, r["p7"], CDm, CHm, cs) / rate(e, p, CDm, CHm, cs), st,
                label=f"eq {e}/7, printed constants")
    ax.axvspan(d["C_H2S"].max(), 0.2, color="0.9", label="beyond the data")
    ax.set(xscale="log", yscale="log", xlabel="C_H2S (kmol/m3)", title=f"{T:.0f} K")
axs[0].set_ylabel("S = r_HYD / r_HDS")
axs[0].legend(fontsize=7)
fig.tight_layout()
plt.show()
PHI35 = [printed_params(3, T)[1] / printed_params(e, T)[1] for e in (5, 6) for T in T_LIST]
say("At the highest H2S of each table, eq 3/7 gives <<a:.2f>>, <<b:.2f>> and <<cc:.2f>> times "
    "the measured S (548, 573, 598 K); eq 5/7 gives <<d5:.2f>>, <<e5:.2f>>, <<f5:.2f>>. From the "
    "lowest to the highest H2S the measured S rises by <<m1:.2f>>, <<m2:.2f>>, <<m3:.2f>>, eq 3/7 "
    "by <<s1:.1f>>, <<s2:.1f>>, <<s3:.1f>>. Over the <<n:d>> rows with both rates, eq 3/7 lies "
    "outside the 95 % band of the measured S at <<c37:d>> of <<n:d>> rows and eq 5/7 at <<c57:d>>; "
    "against the paper's own reproducibility of 10 % per rate, combined in quadrature, at "
    "<<t37:d>> and <<t57:d>> of <<n:d>>. The two highest-H2S rows carry <<h1:.0%>>, <<h2:.0%>> and "
    "<<h3:.0%>> of the eq 3 sum of squares. The data show the H2S effect; at high H2S the "
    "recommended equations overstate S, while at 0.012 kmol/m3 H2S they give <<l1:.2f>>, "
    "<<l2:.2f>> and <<l3:.2f>> times the measured S. The rate behind the misfit is that of "
    "hydrogenolysis: at the highest H2S eq 3 gives <<u1:.2f>>, <<u2:.2f>> and <<u3:.2f>> of the "
    "measured rate, eq 5 <<v1:.2f>>, <<v2:.2f>> and <<v3:.2f>>. The paper's own Figure 6 (573 K) "
    "shows eq 3 below the measured hydrogenolysis rates there. The paper notes the improved fit "
    "of eq 5, with the half power on the H2S term, and keeps eq 3 \"for simplicity\" as the best "
    "equation resting on a Langmuir-Hinshelwood model (p. 669); with the same number of "
    "constants the printed phi_min of eqs 5 and 6 is <<w1:.1f>> to <<w2:.1f>> times smaller than "
    "that of eq 3.",
    **{f"l{i}": M[f"R3_S37_over_Smeas_0p012_{T:.0f}"] for i, T in enumerate(T_LIST, 1)},
    **{f"u{i}": M[f"R3_r3_over_rHDS_top_{T:.0f}"] for i, T in enumerate(T_LIST, 1)},
    **{f"v{i}": M[f"R3_r5_over_rHDS_top_{T:.0f}"] for i, T in enumerate(T_LIST, 1)},
    w1=min(PHI35), w2=max(PHI35),
    a=M["R3_S37_over_Smeas_top_548"], b=M["R3_S37_over_Smeas_top_573"],
    cc=M["R3_S37_over_Smeas_top_598"], d5=M["R3_S57_over_Smeas_top_548"],
    e5=M["R3_S57_over_Smeas_top_573"], f5=M["R3_S57_over_Smeas_top_598"],
    m1=M["R3_Smeas_top_over_low_548"], m2=M["R3_Smeas_top_over_low_573"],
    m3=M["R3_Smeas_top_over_low_598"], s1=M["R3_S37_top_over_low_548"],
    s2=M["R3_S37_top_over_low_573"], s3=M["R3_S37_top_over_low_598"], n=M["R3_n_rows"],
    c37=M["R3_count_outside_band_S37_of50"], c57=M["R3_count_outside_band_S57_of50"],
    t37=M["R3_count_outside_10pct_S37"], t57=M["R3_count_outside_10pct_S57"],
    h1=M["R3_share_of_ssr_top2_eq3_548"], h2=M["R3_share_of_ssr_top2_eq3_573"],
    h3=M["R3_share_of_ssr_top2_eq3_598"])
say("The size and place of the misfit belong to the constants of Table 5, from an unweighted fit "
    "in which the large rates count most. Eq 3 refitted with equal relative errors (eq 7 as "
    "printed) gives <<a:.2f>>, <<b:.2f>> and <<cc:.2f>> times the measured S at the highest H2S "
    "(548, 573, 598 K), but <<d:.1f>>, <<e:.1f>> and <<f:.1f>> times at the lowest; S then rises over the "
    "series by <<g:.2f>>, <<h:.2f>> and <<i:.2f>>, less than measured. With neither weighting does eq 3 "
    "follow the H2S series. The paper found at least 0.02 kmol/m3 H2S necessary to stabilise the "
    "catalyst (p. 665); the two lowest-H2S rows of each table lie below that.",
    a=M["R3_rel_S37_over_Smeas_top_548"], b=M["R3_rel_S37_over_Smeas_top_573"],
    cc=M["R3_rel_S37_over_Smeas_top_598"], d=M["R3_rel_S37_over_Smeas_low_548"],
    e=M["R3_rel_S37_over_Smeas_low_573"], f=M["R3_rel_S37_over_Smeas_low_598"],
    g=M["R3_rel_S37_top_over_low_548"], h=M["R3_rel_S37_top_over_low_573"],
    i=M["R3_rel_S37_top_over_low_598"])
say("\"Approaches a constant maximum value\" (p. 670): the paper draws this from Figure 9 (573 K) and "
    "expects the product ratio to be insensitive to H2S above 0.2 kmol/m3, consistent with the "
    "observations of Espino et al. in that range. In the data the slope dS/dC_H2S falls along the "
    "series, from <<d1:.0f>> to <<d2:.0f>> m3/kmol at 573 K and from <<d3:.0f>> to <<d4:.0f>> at 598 K "
    "(at 548 K from <<d5:.0f>> to <<d6:.0f>>, not steadily), but S still rises between the two "
    "highest-H2S rows. The local log slope d ln S/d ln C_H2S there is <<a:.3f>> ± <<sa:.3f>>, "
    "<<b:.3f>> ± <<sb:.3f>> and <<cc:.3f>> ± <<sc:.3f>> (548, 573, 598 K; one standard deviation from the "
    "printed rate bounds, A1), positive by <<za:.1f>>, <<zb:.1f>> and <<zc:.1f>> standard deviations; "
    "with the paper's ±10 % per rate (p. 666, read as 95 %) the standard deviations are <<s1:.3f>>, "
    "<<s2:.3f>> and <<s3:.3f>>, and the slope is positive by <<y1:.1f>>, <<y2:.1f>> and <<y3:.1f>> of "
    "them, so that at 598 K a flat S lies inside the 95 % band. On the printed bounds no maximum "
    "is reached by 0.07 kmol/m3. Whether there is one the five points cannot tell: at 573 and "
    "598 K a curve with a maximum, S0 + (Smax - S0) C/(C + K), and one without, S0 + a ln(1 + C/K), "
    "both fit within the printed rate bounds (chi-square <<x2:.1f>> and <<n2:.1f>> at 573 K, "
    "<<x3:.2f>> and <<n3:.1f>> at 598 K, 2 degrees of freedom); at 548 K neither does (<<x1:.1f>> and "
    "<<n1:.1f>>). Over the same two rows eq 3/7 gives a local log slope of "
    "<<e1:.2f>>, <<e2:.2f>> and <<e3:.2f>>, and its slope only grows towards 2 at higher H2S "
    "(1 for eqs 5 and 6), because H2S enters no hydrogenation form. No printed pair of forms has "
    "a constant maximum. The paper extrapolates Figure 9 (\"insensitive to H2S concentrations "
    ">0.2 kg mol/m3\", p. 670); the extrapolation goes beyond the data, and "
    "eqs 3 and 7 give no such plateau: at 573 K eq 3/7 gives S(0.2)/S(<<top>>) = <<x37:.2f>>, "
    "eq 5/7 <<x57:.2f>>.",
    d1=M["R3_dSdC_first_573"], d2=M["R3_dSdC_last_573"], d3=M["R3_dSdC_first_598"],
    d4=M["R3_dSdC_last_598"], d5=M["R3_dSdC_first_548"], d6=M["R3_dSdC_last_548"],
    x1=M["R3_chi2_max_548"], x2=M["R3_chi2_max_573"], x3=M["R3_chi2_max_598"],
    n1=M["R3_chi2_nomax_548"], n2=M["R3_chi2_nomax_573"], n3=M["R3_chi2_nomax_598"],
    a=M["R3_local_logslope_meas_548"], sa=M["R3_local_logslope_sigma_548"],
    b=M["R3_local_logslope_meas_573"], sb=M["R3_local_logslope_sigma_573"],
    cc=M["R3_local_logslope_meas_598"], sc=M["R3_local_logslope_sigma_598"],
    s1=M["R3_local_logslope_sigma10_548"], s2=M["R3_local_logslope_sigma10_573"],
    s3=M["R3_local_logslope_sigma10_598"], y1=M["R3_logslope_meas_sigmas10_from_0_548"],
    y2=M["R3_logslope_meas_sigmas10_from_0_573"], y3=M["R3_logslope_meas_sigmas10_from_0_598"],
    za=M["R3_logslope_meas_sigmas_from_0_548"], zb=M["R3_logslope_meas_sigmas_from_0_573"],
    zc=M["R3_logslope_meas_sigmas_from_0_598"], e1=M["R3_local_logslope_S37_548"],
    e2=M["R3_local_logslope_S37_573"], e3=M["R3_local_logslope_S37_598"],
    top=RATES.loc[(RATES.table == "3") & (RATES.row == "17"), "C_H2S"].iloc[0],
    x37=M["R3_S37_0p2_over_0p0682_573"], x57=M["R3_S57_0p2_over_0p0682_573"])

# %% [markdown]
# ### R4. S against temperature (standard rows; Summary; the other H2S levels)

# %%
say("At the standard rows (Table 2 row 5, Table 3 row 5, Table 4 row 4) the measured S is "
    "<<a:.3f>>, <<b:.3f>> and <<cc:.3f>>: S(548)/S(598) = <<r:.3f>>, and the slope of ln S "
    "against 1/T gives E_app,HDS - E_app,HYD = <<de:.4e>> J/kmol (standard error <<se:.2e>>, 1 "
    "degree of freedom). The models give S(548)/S(598) = <<m1:.3f>> (eq 1/7), <<m3:.3f>> (eq 3/7), "
    "<<m5:.3f>> (eq 5/7) and <<ms:.3f>> (Summary): the measured ratio lies <<g3:.2f>> standard "
    "deviations (A1, both rows) above eq 3/7 and <<gs:.2f>> above the Summary. The "
    "intrinsic gap of the Summary (1.26e8 - 1.16e8 = <<t1:.1e>> J/kmol; the text quotes "
    "1.1 x 10^7, pp. 670-671) alone gives <<ed:.3f>>; in this parametrisation the rest sits in the "
    "temperature dependence of the adsorption terms. At T0 the Summary forms give E_app,3 = <<e3:.4e>> and E_app,7 = "
    "<<e7:.4e>> J/kmol. Their difference splits into the terms <<t1:.3e>> (intrinsic), "
    "<<t2:.3e>> (DBT in eq 3), <<t3:.3e>> (H2S), <<t4:.3e>> (H2), <<t5:.3e>> (DBT in eq 7): an "
    "identity of this parametrisation, not a cause. Removing one term without refitting is not "
    "a cause test, and the page attributes the temperature effect to no term.",
    a=M["R4_Smeas_std_548"], b=M["R4_Smeas_std_573"], cc=M["R4_Smeas_std_598"],
    r=M["R4_Smeas_548_over_598"], de=M["R4_dEapp_meas_Jkmol"], se=M["R4_dEapp_meas_se_Jkmol"],
    m1=M["R4_S17_548_over_598"], m3=M["R4_S37_548_over_598"], m5=M["R4_S57_548_over_598"],
    ms=M["R4_Ssummary_548_over_598"], g3=M["R4_S37_ratio_gap_sigmas"],
    gs=M["R4_Ssummary_ratio_gap_sigmas"], ed=M["R4_Ediff_only_548_over_598"],
    e3=M["T0_summary_Eapp3_Jkmol"], e7=M["T0_summary_Eapp7_Jkmol"],
    t1=M["T0_summary_dEterm_Ediff_Jkmol"], t2=M["T0_summary_dEterm_DBT3_Jkmol"],
    t3=M["T0_summary_dEterm_H2S3_Jkmol"], t4=M["T0_summary_dEterm_H23_Jkmol"],
    t5=M["T0_summary_dEterm_DBT7_Jkmol"])

show(pd.DataFrame([(f"{M['_series'][548.0]['C'][j]:.4f} / {M['_series'][598.0]['C'][j]:.4f}",
                    M[f"R3_Smeas_548_over_598_{lev}"], M[f"R3_S37_548_over_598_{lev}"])
                   for j, lev in enumerate(LEVELS)],
                  columns=["C_H2S at 548 / 598 K (kmol/m3)", "S(548)/S(598) measured", "eqs 3/7"]),
     "c29levels", {"S(548)/S(598) measured": "{:.2f}", "eqs 3/7": "{:.2f}"})
say("The agreement at the standard rows does not hold at every H2S level (table above, each rate at "
    "the concentrations of its own row): at the two highest levels eqs 3/7 overstate the "
    "temperature effect, <<a:.2f>> against <<b:.2f>> measured near 0.04 kmol/m3 and <<cc:.2f>> against "
    "<<d:.2f>> near 0.07 kmol/m3.",
    a=M["R3_S37_548_over_598_0p04"], b=M["R3_Smeas_548_over_598_0p04"],
    cc=M["R3_S37_548_over_598_top"], d=M["R3_Smeas_548_over_598_top"])
say("Twelve feeds near 0.02 kmol/m3 H2S have both rates at all three temperatures. Over each step "
    "of 25 K, take S at the lower temperature divided by S at the higher one. This ratio from eqs 3/7 "
    "deviates most from the measured ratio at the lowest C_DBT (0.008 kmol/m3): by <<u:+.1%>> for "
    "548/573 K and by <<v:+.1%>> for 573/598 K. The printed bounds of the "
    "hydrogenolysis rate are widest there, <<w1:.0%>> to <<w2:.0%>> of the rate.",
    u=M["_steps"][7][2], v=M["_steps"][7][3], w1=min(M["_ci_low_DBT"]), w2=max(M["_ci_low_DBT"]))

# %% [markdown]
# ### R5. The differential method (pymrm, S2)
#
# Each tabulated rate is the slope of conversion against 1/WHSV, with conversions "normally
# <=14%". If the bed is a piston-flow reactor with eqs 3 and 7, conversion over space time is
# the secant Q/s over the bed, not the inlet rate. The page takes one conversion of 14 %. For
# a line through the origin, as drawn in Figure 2, the slope through points at lower
# conversions is less biased; for a line with a free intercept it can be more biased.
# The march below gives secant over inlet at X = 0.14 at every row, for the two bounds on
# the hydrogenation stoichiometry (case a: 2 H2, no H2S per HYD event; case b: 5 H2 and one
# H2S). Richardson extrapolation of 64 and 128 trapezoidal steps.

# %%
rows5, out5 = M["_r5"]
cs5 = np.array([M["_D"][T]["C_H2S"][i] for T, i in rows5])
sg5 = np.concatenate([M["_r3"][T]["sig"] for T in T_LIST])
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.semilogx(cs5, 100 * (out5["a"]["S"] - 1), "o", ms=4, label="case a (2 H2, no H2S per HYD)")
ax.semilogx(cs5, 100 * (out5["b"]["S"] - 1), "s", ms=4, mfc="none", label="case b (5 H2, 1 H2S per HYD)")
ax.semilogx(cs5, 100 * (np.exp(1.96 * sg5) - 1), "k_", ms=8, label="95 % band of the measured S")
ax.set(xlabel="C_H2S at the inlet (kmol/m3)", ylabel="S secant / S inlet - 1 (%)",
       title="Bias of S from a 14 % conversion, all 50 rows")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
say("At 573 K, lowest H2S (Table 3 row 14), S secant over inlet is <<la:.4f>> (case a) and "
    "<<lb:.4f>> (case b); at the highest H2S (row 17) <<ta:.4f>> and <<tb:.4f>>. Over the three "
    "lowest-H2S rows the bias of S at 14 % conversion runs from <<bmin:.1%>> to <<bmax:.1%>>: the "
    "H2S made in the bed inhibits hydrogenolysis where the feed has little. The bias equals the "
    "95 % band of the measured S at conversions of <<x1:.4f>>, <<x2:.4f>> and <<x3:.4f>> (548, "
    "573, 598 K; roots by `find_roots`, case a); the paper does not print the conversion of each "
    "row. Removal test for R3: reading the measured S at the highest H2S as a secant and mapping "
    "it back to the inlet, eq 3/7 still gives <<rt:.2f>> times the inlet S or more (smallest "
    "over all three tables and both cases). The bias is largest at the low-H2S rows and small at the "
    "highest-H2S rows, where the misfit of R3 sits: the misfit is not an artefact of the "
    "differential method. These numbers take eq 3 for the bed; with eq 5 in its place the bias at "
    "the lowest H2S runs from <<e1:.1%>> to <<e2:.1%>>, and at the highest H2S it is at most <<e3:.1%>>.",
    e1=M["R5_low_S_bias_min_eq5"], e2=M["R5_low_S_bias_max_eq5"], e3=M["R5_top_S_bias_max_eq5"],
    la=M["R5_573_low_a_S_secant_over_inlet"], lb=M["R5_573_low_b_S_secant_over_inlet"],
    ta=M["R5_573_top_a_S_secant_over_inlet"], tb=M["R5_573_top_b_S_secant_over_inlet"],
    bmin=M["R5_low_S_bias_min"], bmax=M["R5_low_S_bias_max"], x1=M["R5_X_bias_eq_band_548"],
    x2=M["R5_X_bias_eq_band_573"], x3=M["R5_X_bias_eq_band_598"],
    rt=M["R5_top_S37_over_Sinlet_min"])

# %% [markdown]
# ### R6. Design statements (Figure 10, pp. 670-672)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
cs = np.linspace(0.003, 0.100, 200)
for T in (523.0, 573.0, 623.0, 673.0, 723.0):
    r3s, r7s = summary_rates(T, FIG10["CD"], FIG10["CH"], cs, SUM)
    axs[0].plot(cs, r7s / r3s, label=f"{T:.0f} K")
axs[0].axvspan(TAB["C_H2S"].max(), 0.100, color="0.9", label="C_H2S beyond the data")
axs[0].set(xlabel="C_H2S (kmol/m3)", ylabel="S (Summary forms)",
           title="Figure 10 recomputed: C_H2 0.70 (data <= 0.299), C_DBT 0.032 (A3)")
axs[0].legend(fontsize=7)
for T in T_LIST:
    r = M["_r3"][T]
    d = r["d"]
    m = (np.abs(d["C_DBT"] - 0.032) < 0.003) & (np.abs(d["C_H2"] - 0.195) < 0.02)
    l, = axs[1].semilogy(d["C_H2S"][m], r["Sm"][m], "o", ms=4, label=f"measured, {T:.0f} K")
    csd = np.linspace(0.001, 0.0701, 100)
    r3s, r7s = summary_rates(T, d["C_DBT"][m].mean(), d["C_H2"][m].mean(), csd, SUM)
    axs[1].semilogy(csd, r7s / r3s, "-", color=l.get_color())
axs[1].set(xlabel="C_H2S (kmol/m3)", ylabel="S", title="Summary forms inside the data domain")
axs[1].legend(fontsize=7)
fig.tight_layout()
plt.show()
say("Figure 10 is drawn at an H2 concentration the data never reach and extends beyond them in "
    "temperature and H2S; its corner lies outside the data in every stated coordinate: 523 to 723 K "
    "(data 548 to 598 K), C_H2 0.70 (data up to 0.299) and C_H2S up to 0.100 (data up to "
    "0.0701); its C_DBT is not stated. At its corner (523 K, C_H2S 0.100) the Summary gives S = <<c:.2f>> at C_DBT 0.032 "
    "(<<lim:.2f>> as C_DBT tends to 0); the printed label 63.4, read as S at that corner, needs C_DBT = <<cd:.5f>> "
    "(`find_roots`), below the lowest C_DBT of the data. The printed digits of the Summary alone "
    "allow <<lo:.1f>> to <<hi:.1f>> at the corner, so the label decides nothing about C_DBT. "
    "\"The changes in selectivity that result from variations in H2 partial pressure are "
    "relatively small in comparison with the changes shown in Figure 10\" (p. 671): over the H2 series at 573 K "
    "the measured S changes by a factor <<h2:.3f>>, over the H2S series by <<hs:.2f>>.",
    c=M["R6_fig10_corner_S_cd0p032"], lim=M["R6_fig10_corner_S_limit_cd0"],
    cd=M["R6_fig10_cd_for_63p4"], lo=M["R6_fig10_corner_round_min"],
    hi=M["R6_fig10_corner_round_max"], h2=M["R6_Smeas_H2_top_over_low_573"],
    hs=M["R3_Smeas_top_over_low_573"])
say("Carbon balance (\"consistently about 10-20% less\", p. 667): the gap 1 - (r_HDS + "
    "r_HYD)/r_DBT has mean <<g:.3f>> over the <<n:d>> rows, and <<k:d>> of <<n:d>> rows lie in "
    "10-20 % (range <<gl:.3f>> to <<gh:.3f>>). The sum fit r_DBT = a r_HDS + b r_HYD with the "
    "Tables 5-6 constants fixed (p. 670, \"by 7 and 33%\") gives a = <<a1:.4f>>, b = <<b1:.4f>> "
    "at 548 K, which reproduces the printed figures; at 573 K <<a2:.4f>>, <<b2:.4f>>, at 598 K "
    "<<a3:.4f>>, <<b3:.4f>>. If the gap is booked as the fit books it, S moves by the factor b/a, "
    "<<ba1:.2f>> to <<ba3:.2f>>. The paper did not determine the cause of the gap and infers that "
    "cracking to volatile products is the most likely one (p. 667).",
    g=M["R6_carbon_gap_mean"], n=len(M["_gap"]), k=M["R6_carbon_gap_count_10_20pct"],
    gl=M["R6_carbon_gap_min"], gh=M["R6_carbon_gap_max"], a1=M["R6_sumfit_a_HDS_548"],
    b1=M["R6_sumfit_b_HYD_548"], a2=M["R6_sumfit_a_HDS_573"], b2=M["R6_sumfit_b_HYD_573"],
    a3=M["R6_sumfit_a_HDS_598"], b3=M["R6_sumfit_b_HYD_598"],
    ba1=M["R6_sumfit_b_over_a_548"], ba3=M["R6_sumfit_b_over_a_598"])

# %% [markdown]
# ## Validation
#
# - V1: the analytic apparent activation energies (E7) and log sensitivities (E8) against
#   central differences on a ladder of steps (h/2 per level, 11 levels): observed orders,
#   theory 2, counted only where the differences exceed the round-off companion
#   eps |f|/h by a factor 100.
# - V2: the pymrm march against the closed form E13 (eq 7 alone at constant C_H2) on N = 25
#   to 800 steps, and the Richardson-extrapolated march against `solve_ivp` Radau on the full
#   system (the two share the right-hand side, not the integrator).
# - V3: the analytic refit Jacobian (E11) by `check_jacobian` at the printed constants times
#   1.5, and the eq 3 refit at 573 K from a second start (printed constants times 1.5 and
#   0.67).
# - V4: the rounding band of R1 (48 draws for SSR/phi, 12 for the refits), with its seed
#   dependence over 12 further seed sets.
# - V5: the check values of a second route (`data/check_values.csv`), above.

# %%
SEEDSETS = [band_stats(M["_D"], CFG0, 1000 + 100 * k) for k in range(1, 13)]
_fi = {f: j for j, f in enumerate(M["_fits"])}
EXCESS = [max((M["_FIT"][e, T]["ssr"] / M["_FIT"][e, T]["phi"] - 1) / b["_sd_rel"][_fi[e, T]]
              for e in (1, 3, 5, 7) for T in T_LIST) for b in SEEDSETS]
RSPREAD = [refit_band_spread(M["_D"][573.0], CFG0, M["_FIT"], 2000 + 100 * k) for k in range(1, 13)]
zstd = np.std([b["_z"] for b in SEEDSETS], axis=0, ddof=1)
SPREAD = {k: np.std([b[k] for b in SEEDSETS], ddof=1)
          for k in ("R1_band_z_max", "R1_band_sd_rel_median", "R1_band_n_in95", "R1_band_n_in99")}
SPREAD["R1_refit_band_spread_rel_max"] = np.std(RSPREAD, ddof=1)
SPREAD["R1_refit_excess_in_band_sd_max"] = np.std(EXCESS, ddof=1)
say("V4, seed dependence over 12 further seed sets: largest band distance <<z:.2f>> "
    "(standard deviation over the sets <<zs:.2f>>; each claim's tolerance is three times its "
    "own), refit excess <<x:.2f>> band standard deviations (<<xs:.2f>>), refit spread <<r:.2%>> "
    "(<<rs:.2%>>).",
    x=M["R1_refit_excess_in_band_sd_max"], xs=SPREAD["R1_refit_excess_in_band_sd_max"],
    z=M["R1_band_z_max"], zs=SPREAD["R1_band_z_max"],
    r=M["R1_refit_band_spread_rel_max"], rs=SPREAD["R1_refit_band_spread_rel_max"])
say("V1: observed orders <<o1:.3f>> to <<o2:.3f>> over <<n:d>> triples (theory 2); the finest "
    "central difference matches the closed forms to <<g:.1e>> relative. V2: march orders "
    "<<v1:.5f>> to <<v2:.5f>> (theory 2) on N = 25 to 800; at N = 800 the march is <<e:.1e>> "
    "from E13 (round-off companion N eps = <<rc:.1e>>); the extrapolated march agrees with "
    "Radau to <<rg:.1e>>. V3: largest relative mismatch of the analytic Jacobian "
    "<<j:.1e>>; the refits from the second starts return the eq 3 constants to <<ss:.1e>> "
    "relative.",
    o1=M["V1_order_min"], o2=M["V1_order_max"], n=M["V1_triples_used"],
    g=M["V1_analytic_vs_fd_relgap_max"], v1=M["V2_order_min"], v2=M["V2_order_max"],
    e=M["V2_finest_relerr"], rc=M["V2_roundoff_companion_finest"],
    rg=M["V2_march_vs_radau_relgap"], j=M["V3_jacobian_max_rel_error"],
    ss=M["V3_second_start_relgap"])
say("M4: Table 1's printed formula gives K_X(548 K) = <<k:.3e>> against the printed "
    "<<kp>>; the printed K_X themselves give Delta H = <<h:.4e>> J/kmol and Delta S = "
    "<<s:.4e>> J/(kmol K). The formula is misprinted; no result uses Table 1.",
    k=M["M4_KX_from_printed_formula_548"], kp=PN.loc["table1_KX_548", "value"],
    h=M["M4_dH_from_KX_Jkmol"], s=M["M4_dS_from_KX_JkmolK"])


def cv_worst(Mx):
    """Largest |page/check - 1| over rtol across the check-value rows."""
    return max(abs(float(Mx[r.name]) / r.value - 1) / r.rtol for r in CV_TABLE.itertuples() if r.name in Mx)


M["check_values_worst_dev_over_rtol"] = cv_worst(M)

# %%
cl = claims
V4 = 1e-4                                   # deterministic arithmetic on printed values
# R1
for T in T_LIST:
    for eq in (3, 7):
        cl.value(f"R1_ssr_over_phi_eq{eq}_{T:.0f}", M[f"R1_ssr_over_phi_eq{eq}_{T:.0f}"], rtol=V4)
cl.value("R1_max_abs_ratio_minus_1_all30", M["R1_max_abs_ratio_minus_1_all30"], rtol=V4)
cl.value("R1_ssr_over_phi_min", M["R1_ssr_over_phi_min"], rtol=V4)
cl.value("R1_ssr_over_phi_max", M["R1_ssr_over_phi_max"], rtol=V4)
cl.exact("R1_n_fits", M["R1_n_fits"], structural=True, note="fits in Tables 5-6")
cl.exact("R1_n_refit_constants", M["R1_n_refit_constants"], structural=True,
         note="constants of eqs 1, 3, 5, 7 at three temperatures")
for q in ("R1_break_asprinted_eq3_598", "R1_break_asprinted_eq7_598", "R1_break_eq10_literal_548",
          "R1_break_phi_scale_swap_eq7_573"):
    cl.value(q, M[q], rtol=V4)
cl.value("R1_band_z_max", M["R1_band_z_max"], rtol=3 * SPREAD["R1_band_z_max"] / M["R1_band_z_max"],
         note="seeded: three times its standard deviation over 12 seed sets")
cl.value("R1_band_sd_rel_median", M["R1_band_sd_rel_median"],
         rtol=3 * SPREAD["R1_band_sd_rel_median"] / M["R1_band_sd_rel_median"],
         note="seeded: three times its standard deviation over 12 seed sets")
cl.bound("R1_band_z_max_over_999", M["R1_band_z_max_over_999"], max=1.0, basis="chosen",
         note="1 inside the 99.9 % normal band of every fit (the plan's stop rule)")
cl.value("R1_refit_excess_in_band_sd_max", M["R1_refit_excess_in_band_sd_max"],
         rtol=3 * SPREAD["R1_refit_excess_in_band_sd_max"] / M["R1_refit_excess_in_band_sd_max"],
         note="seeded: three times its standard deviation over 12 seed sets")
cl.exact("R1_n_bounded_fits", M["R1_n_bounded_fits"], structural=True,
         note="fits of Tables 5-6 that print bounds, a property of the CSV")
cl.exact("R1_n_bounded_constants", M["R1_n_bounded_constants"], structural=True,
         note="number of printed bounds in Tables 5-6, a property of the CSV")
for T in ("548", "573", "598"):
    cl.exact(f"R1_eq3_dof_{T}", M[f"R1_eq3_dof_{T}"], structural=True, note="rows with both rates minus 4")
    cl.exact(f"R1_eq7_dof_{T}", M[f"R1_eq7_dof_{T}"], structural=True, note="rows with both rates minus 2")
for q in ("R1_refit_eq3_573_k", "R1_refit_eq3_573_KDBT", "R1_refit_eq3_573_KH2", "R1_refit_eq3_573_KH2S",
          "R1_refit_eq7_573_k", "R1_refit_eq7_573_KDBT", "R1_refit_eq3_573_ssr_over_phi",
          "R1_refit_eq7_573_ssr_over_phi", "R1_refit_ssr_over_phi_max", "R1_eq3_573_corr_k_KH2",
          "R1_eq7_573_corr_k_KDBT", "R1_eq3_573_marg95_k", "R1_eq3_573_printed_over_marg_k",
          "R1_eq3_573_printed_over_marg_KDBT", "R1_eq3_573_printed_over_marg_KH2",
          "R1_eq3_573_printed_over_marg_KH2S", "R1_printed_over_marg_min",
          "R1_printed_over_marg_max", "R1_printed_over_cond_min", "R1_printed_over_cond_max",
          "R1_printed_over_condF_min", "R1_printed_over_condF_max",
          "R1_refit_halfunits_max"):
    cl.value(q, M[q], rtol=1e-3)
cl.count("R1_refit_n_round_to_print", M["_hu"], 1.0, above=False, min_margin=1e-3,
         note="refit constants within half a unit of the printed last digit")
cl.value("R1_refit_band_spread_rel_max", M["R1_refit_band_spread_rel_max"],
         rtol=3 * SPREAD["R1_refit_band_spread_rel_max"] / M["R1_refit_band_spread_rel_max"],
         note="seeded: three times its standard deviation over 12 seed sets")
for T in T_LIST:
    cl.value(f"R1_p_eq1_vs_eq3_{T:.0f}", M[f"R1_p_eq1_vs_eq3_{T:.0f}"], rtol=1e-3)
    cl.value(f"R1_p_eq7_vs_eq8_{T:.0f}", M[f"R1_p_eq7_vs_eq8_{T:.0f}"], rtol=1e-3)
cl.value("R1_weighted_chi2_per_dof_eq3_573", M["R1_weighted_chi2_per_dof_eq3_573"], rtol=1e-3)
# R2
for q in ("R2_Ekprime3_Jkmol", "R2_Ekprime3_round_min", "R2_Ekprime3_round_max",
          "R2_Ekprime3_gap_over_round_halfwidth", "R2_Ekprime7_Jkmol", "R2_Ekprime3_t90se_Jkmol",
          "R2_Ekprime7_t90se_Jkmol", "R2_Ssummary_over_S37table_std_548",
          "R2_Ssummary_over_S37table_std_573", "R2_Ssummary_over_S37table_std_598"):
    cl.value(q, M[q], rtol=V4)
# R3
for T in ("548", "573", "598"):
    for q in ("S37_over_Smeas_top", "S57_over_Smeas_top", "Smeas_top_over_low", "S37_top_over_low",
              "local_logslope_meas", "local_logslope_sigma", "local_logslope_sigma10", "logslope_meas_sigmas10_from_0",
              "local_logslope_S37",
              "logslope_meas_sigmas_from_0", "share_of_ssr_top2_eq3", "r3_over_rHDS_top",
              "r5_over_rHDS_top", "S37_over_Smeas_0p012", "dSdC_first", "dSdC_last"):
        cl.value(f"R3_{q}_{T}", M[f"R3_{q}_{T}"], rtol=V4)
    for q in ("rel_S37_over_Smeas_top", "rel_S37_over_Smeas_low", "rel_S37_top_over_low"):
        cl.value(f"R3_{q}_{T}", M[f"R3_{q}_{T}"], rtol=1e-3)
    for q in ("max", "nomax"):
        cl.value(f"R3_chi2_{q}_{T}", M[f"R3_chi2_{q}_{T}"], rtol=1e-3,
                 note="printed rate bounds as 95 %, 5 rows, 3 constants, 2 degrees of freedom")
        cl.value(f"R3_chi2_{q}_10pct_{T}", M[f"R3_chi2_{q}_10pct_{T}"], rtol=1e-3,
                 note="the paper's +-10 % per rate as 95 %, 5 rows, 3 constants, 2 degrees of freedom")
for lev in LEVELS:
    for q in ("Smeas", "S37"):
        cl.value(f"R3_{q}_548_over_598_{lev}", M[f"R3_{q}_548_over_598_{lev}"], rtol=V4)
cl.value("R3_corner_r5_over_r3_573", M["R3_corner_r5_over_r3_573"], rtol=V4)
for ext in ("min", "max"):
    cl.value(f"R3_r5_over_rHDS_all_{ext}", M[f"R3_r5_over_rHDS_all_{ext}"], rtol=V4)
for q in ("r3", "r5"):
    for ext in ("min", "max"):
        cl.value(f"R3_{q}_over_rHDS_series_{ext}", M[f"R3_{q}_over_rHDS_series_{ext}"], rtol=V4)
for T in ("548", "573", "598"):
    cl.value(f"R3_r5_over_r3_noH2S_{T}", M[f"R3_r5_over_r3_noH2S_{T}"], rtol=V4)
for q in ("R4_S37_step_548_573_below_meas", "R4_S37_step_573_598_above_meas",
          "R4_S37_step_gap_max_feeds"):
    cl.value(q, M[q], rtol=V4)
cl.count("R3_count_outside_band_S37_of50", M["_z37"], 1.0, min_margin=0.01)
cl.count("R3_count_outside_band_S57_of50", M["_z57"], 1.0, min_margin=0.01)
cl.count("R3_count_outside_10pct_S37", M["_l37"], M["_L10"], min_margin=0.01)
cl.count("R3_count_outside_10pct_S57", M["_l57"], M["_L10"], min_margin=0.01)
cl.exact("R3_n_rows", M["R3_n_rows"], structural=True, note="rows of Tables 2-4 with both rates")
cl.value("R3_S37_0p2_over_0p0682_573", M["R3_S37_0p2_over_0p0682_573"], rtol=V4)
cl.value("R3_S57_0p2_over_0p0682_573", M["R3_S57_0p2_over_0p0682_573"], rtol=V4)
# R4 and T0
for q in ("R4_Smeas_std_548", "R4_Smeas_std_573", "R4_Smeas_std_598", "R4_Smeas_548_over_598",
          "R4_dEapp_meas_Jkmol", "R4_dEapp_meas_se_Jkmol", "R4_S17_548_over_598",
          "R4_S37_548_over_598", "R4_S57_548_over_598", "R4_Ssummary_548_over_598",
          "R4_Ediff_only_548_over_598", "R4_S37_ratio_gap_sigmas", "R4_Ssummary_ratio_gap_sigmas",
          "T0_summary_Eapp3_Jkmol", "T0_summary_Eapp7_Jkmol",
          "T0_summary_dEterm_Ediff_Jkmol", "T0_summary_dEterm_DBT3_Jkmol",
          "T0_summary_dEterm_H2S3_Jkmol", "T0_summary_dEterm_H23_Jkmol",
          "T0_summary_dEterm_DBT7_Jkmol"):
    cl.value(q, M[q], rtol=V4)
cl.bound("T0_summary_dEterms_sum_gap", M["T0_summary_dEterms_sum_gap"], max=1e-13, basis="identity",
         structural=True, note="the five terms sum to E_app,3 - E_app,7 by construction")
# R5
for q in ("R5_573_low_a_S_secant_over_inlet", "R5_573_low_b_S_secant_over_inlet",
          "R5_573_top_a_S_secant_over_inlet", "R5_573_top_b_S_secant_over_inlet",
          "R5_low_S_bias_min", "R5_low_S_bias_max", "R5_top_S37_over_Sinlet_min",
          "R5_low_S_bias_min_eq5", "R5_low_S_bias_max_eq5", "R5_top_S_bias_max_eq5"):
    cl.value(q, M[q], rtol=1e-5)
for T in ("548", "573", "598"):
    cl.value(f"R5_X_bias_eq_band_{T}", M[f"R5_X_bias_eq_band_{T}"], rtol=1e-4)
# R6 and M4
for q in ("R6_fig10_corner_S_cd0p032", "R6_fig10_corner_S_limit_cd0", "R6_fig10_cd_for_63p4",
          "R6_fig10_corner_round_min", "R6_fig10_corner_round_max", "R6_Smeas_H2_top_over_low_573",
          "R6_carbon_gap_mean", "R6_carbon_gap_min", "R6_carbon_gap_max", "R6_sumfit_b_over_a_548",
          "R6_sumfit_b_over_a_598", "R6_sumfit_a_HDS_548", "R6_sumfit_b_HYD_548", "R6_sumfit_a_HDS_573",
          "R6_sumfit_b_HYD_573", "R6_sumfit_a_HDS_598", "R6_sumfit_b_HYD_598",
          "M4_KX_from_printed_formula_548", "M4_dH_from_KX_Jkmol", "M4_dS_from_KX_JkmolK"):
    cl.value(q, M[q], rtol=V4)
cl.count("R6_carbon_gap_count_10_20pct", np.minimum(M["_gap"] - 0.10, 0.20 - M["_gap"]), 0.0,
         min_margin=1e-4, note="rows with the gap in [0.10, 0.20]; margin absolute")
# Validation
cl.bound("V1_order_min", M["V1_order_min"], min=1.9, max=2.1, basis="theory")
cl.bound("V1_order_max", M["V1_order_max"], min=1.9, max=2.1, basis="theory")
cl.exact("V1_triples_used", M["V1_triples_used"])
cl.bound("V1_analytic_vs_fd_relgap_max", M["V1_analytic_vs_fd_relgap_max"], max=1e-7, basis="theory",
         note="central-difference truncation at the finest step of the ladder")
cl.bound("V2_order_min", M["V2_order_min"], min=1.9, max=2.1, basis="theory")
cl.bound("V2_order_max", M["V2_order_max"], min=1.9, max=2.1, basis="theory")
cl.bound("V2_finest_relerr", M["V2_finest_relerr"], max=1e-7, basis="theory",
         note="second-order truncation at N = 800")
cl.bound("V2_roundoff_companion_finest", M["V2_roundoff_companion_finest"], max=1e-12,
         basis="identity", structural=True, note="N eps at N = 800")
cl.bound("V2_march_vs_radau_relgap", M["V2_march_vs_radau_relgap"], max=1e-9, basis="tolerance",
         note="Richardson march (64, 128 steps) against Radau at rtol 1e-12")
cl.bound("V3_jacobian_max_rel_error", M["V3_jacobian_max_rel_error"], max=1e-6, basis="tolerance",
         note="check_jacobian central differences")
cl.bound("V3_second_start_relgap", M["V3_second_start_relgap"], max=1e-6, basis="tolerance",
         note="least_squares xtol, ftol, gtol 1e-15 on unknowns scaled to order one")
cl.bound("check_values_worst_dev_over_rtol", M["check_values_worst_dev_over_rtol"], max=1.0,
         basis="tolerance", note="every check-value row within its own rtol")

# %% [markdown]
# ### Break table
#
# Each row injects one defect through an argument of `study` (everywhere the parameter
# enters) and reruns every number; a claim is caught when the defect moves it outside its
# own tolerance.

# %%
ROWS = [
    ("control: clean rerun", {}),
    ("Table 4 rows 9 and 10 as printed (C_DBT 0.153, 0.617)", dict(m1=False)),
    ("eq 10 read literally, \"1 x\"", dict(plus10=False)),
    ("Table 6 phi_min heading read as 1e16", dict(phi6_scale=16)),
    ("refits weighted by 1/ci^2 of the printed rate bounds", dict(weights="ci")),
    ("s^2 = SSR/N instead of SSR/(N - p)", dict(s2_dof=False)),
    ("S as on p. 664, r_HDS/r_HYD", dict(sel="HDS/HYD")),
    ("eq 3 adsorption group to the power 1", dict(power3=1.0)),
    ("eq 5 with the first power on K_H2S C_H2S", dict(half5=False)),
    ("no H2S released in the bed", dict(h2s_bed=False)),
    ("Summary E of k' at its upper half-unit", dict(E_kp_shift=half_unit(PN.loc["sum_kprime3_E", "value"]))),
    ("slopes to energies with R in J/(mol K)", dict(R=R_GAS / 1000)),
    ("one-sided differences in V1", dict(fd="forward")),
    ("implicit Euler march", dict(scheme="euler")),
    ("carbon gap relative to r_HDS + r_HYD", dict(gap_basis="products")),
    ("rounding band of a full printed unit", dict(band_amp=2.0)),
    ("90 % refit intervals", dict(level=0.90)),
    ("F tests with one degree of freedom fewer", dict(F_dof_shift=-1)),
    ("sum fit without the biphenyl-feed rows", dict(sumfit_bp=False)),
    ("sign of d r/d K_H2 flipped in the analytic Jacobian", dict(jac_sign_KH=-1.0)),
    ("Table 1 T coefficient read as 4.4e3", dict(mdG_T_coef=4.4e3)),
    ("Figure 10 at C_DBT 0.0032", dict(fig10_CD=0.0032)),
    ("Table 3 row 17 r_HYD 40.8 read as 48.0", dict(misread=(3, 17, "r_HYD_e9", "48.0"))),
    ("printed rate bounds read as one standard deviation", dict(ci_scale=1.96)),
    ("the paper's +-10 % per rate read as one standard deviation", dict(pct_div=1.0)),
    ("Summary q of K_H2 read without its minus sign", dict(sum_edit=dict(KH_q=-SUM["KH_q"]))),
    ("Summary q of K_DBT (eq 7) 6.0e6 read as 6.0e7", dict(sum_edit=dict(KD7_q=10 * SUM["KD7_q"]))),
    ("Summary A of K_H2S 7.0e-1 read as 7.0", dict(sum_edit=dict(KS_A=10 * SUM["KS_A"]))),
]
claims.define_rows([label for label, _ in ROWS])
BREAK, CRASH, REFUSED = [], [], []
for label, opt in ROWS:
    try:
        with np.errstate(all="ignore"), contextlib.redirect_stdout(io.StringIO()):
            Mb = study(**opt)
            Mb["check_values_worst_dev_over_rtol"] = cv_worst(Mb)
    except (ValueError, RuntimeError, np.linalg.LinAlgError, ZeroDivisionError) as e:
        CRASH.append(f"{label}: {type(e).__name__}: {e}")
        continue
    REFUSED += [f"{label}: {m_}" for m_ in Mb.get("_refused", [])]
    for name in claims.metrics:
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x = Mb[name]
        if isinstance(x, (float, np.floating)) and not np.isfinite(x):
            continue                       # only finite values are recorded
        BREAK.append((label, name, claims.breaks(label, name, x)))
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
assert not any(by_row.get("control: clean rerun", [])), "the control row failed a claim"
show(pd.DataFrame([(r_, sum(cs), len(cs)) for r_, cs in by_row.items()],
                  columns=["injected defect", "claims failed", "claims recorded"]), "c29bt")
caught = {m_ for r_, m_, c_ in BREAK if c_}
open_ = sorted(k for k in claims.metrics if k not in caught and not claims.metrics[k].get("structural"))
print(f"rows that crashed: {'; '.join(CRASH) or 'none'}")
print(f"refusals (no unique root, recorded as no value): {'; '.join(REFUSED) or 'none'}")
print(f"{len(ROWS)} rows; {len(caught)} of {len(claims.metrics)} claims are failed by at least "
      f"one row; open: {', '.join(open_) or 'none'}")

# %% [markdown]
# ### The finding

# %%
say("The regression chain is intact: the printed constants give the printed phi_min within "
    "<<mx:.2%>> in all <<n:d>> fits, once the two misprinted Table 4 concentrations and the \"1 x\" "
    "of eq 10 are corrected, which phi_min itself decides. At the standard feed (C_DBT 0.032, C_H2 0.19 to "
    "0.20, C_H2S 0.02 kmol/m3) eqs 3/7 follow "
    "the temperature effect: S(548)/S(598) is "
    "<<tm:.2f>> measured against <<tq:.2f>> from eqs 3/7 (<<g3:.2f>> standard deviations from the "
    "measured ratio; over the two steps of 25 K eqs 3/7 are <<d1:.0%>> below and <<d2:.0%>> above the "
    "measured ratio) and <<tsm:.2f>> from the Summary (<<gs:.2f>> standard deviations); at the two highest H2S "
    "levels they overstate it (<<q4:.2f>> against <<m4:.2f>> near 0.04, <<q7:.2f>> against <<m7:.2f>> near "
    "0.07 kmol/m3). The recommended eqs 3 and 7 overstate S at high H2S: at the highest H2S of "
    "each table they give <<a:.2f>>, <<b:.2f>> and <<cc:.2f>> times the measured S. The size and place of "
    "the misfit belong to the constants of Table 5, from an unweighted fit in which the large rates "
    "count most. Refitted with equal relative errors, eq 3 comes within <<rx:.0%>> of S at the highest H2S and is a "
    "factor of <<l1:.1f>> to <<l2:.1f>> too high at the lowest: it does not follow the H2S series with "
    "either weighting. With the printed constants eqs 3/7 lie outside the 95 % band "
    "of the measured S at <<c37:d>> of <<n50:d>> rows (<<t37:d>> of <<n50:d>> against the paper's "
    "own reproducibility per rate). S still rises between the two highest-H2S rows (local log "
    "slope <<sl:.2f>> at 573 K, standard deviation <<ss:.2f>> from the printed rate bounds, "
    "<<s10:.2f>> from the paper's reproducibility per rate). The data neither show nor exclude a "
    "constant maximum, because curves with and without one both fit the H2S series at 573 and "
    "598 K (at 548 K neither fits within the printed bounds; within the paper's +-10 % per rate both "
    "do, chi-square <<x1:.2f>> and <<x2:.2f>>); no printed pair of forms can have one. The differential method biases the low-H2S rows "
    "(up to <<bm:.0%>> at 14 % conversion with eqs 3/7, <<b5:.0%>> with eqs 5/7), not the top rows, so "
    "it does not explain the misfit (a smallest factor of <<rt:.2f>> after mapping back to the inlet). "
    "The data fit eqs 5 and 6 better than eq 3 with the same number of constants, as the paper "
    "notes for eq 5; which of the two forms, and which adsorption mechanism, is right is not "
    "decided here.",
    q4=M["R3_S37_548_over_598_0p04"], m4=M["R3_Smeas_548_over_598_0p04"],
    q7=M["R3_S37_548_over_598_top"], m7=M["R3_Smeas_548_over_598_top"],
    rx=max(abs(M[f"R3_rel_S37_over_Smeas_top_{T:.0f}"] - 1) for T in T_LIST),
    l1=min(M[f"R3_rel_S37_over_Smeas_low_{T:.0f}"] for T in T_LIST),
    l2=max(M[f"R3_rel_S37_over_Smeas_low_{T:.0f}"] for T in T_LIST), b5=M["R5_low_S_bias_max_eq5"],
    mx=M["R1_max_abs_ratio_minus_1_all30"], n=M["R1_n_fits"], tm=M["R4_Smeas_548_over_598"],
    tq=M["R4_S37_548_over_598"], tsm=M["R4_Ssummary_548_over_598"],
    d1=M["R4_S37_step_548_573_below_meas"], d2=M["R4_S37_step_573_598_above_meas"],
    x1=M["R3_chi2_max_10pct_548"], x2=M["R3_chi2_nomax_10pct_548"],
    gs=M["R4_Ssummary_ratio_gap_sigmas"],
    a=M["R3_S37_over_Smeas_top_548"], b=M["R3_S37_over_Smeas_top_573"],
    cc=M["R3_S37_over_Smeas_top_598"], c37=M["R3_count_outside_band_S37_of50"],
    n50=M["R3_n_rows"], sl=M["R3_local_logslope_meas_573"], ss=M["R3_local_logslope_sigma_573"],
    t37=M["R3_count_outside_10pct_S37"], s10=M["R3_local_logslope_sigma10_573"],
    bm=M["R5_low_S_bias_max"], rt=M["R5_top_S37_over_Sinlet_min"], g3=M["R4_S37_ratio_gap_sigmas"])

# %% [markdown]
# ## What pymrm adds
#
# Little, and the page says so: the science here is a regression and the ratio of two rate
# laws, done with scipy (`least_squares`, `stats`) on the printed tables. pymrm contributes
# the plug-flow check of the differential method (R5): the march in conversion with
# `pymrm.newton` solving each implicit trapezoidal step for the two marches of 50 rows each at once, on
# unknowns scaled to order one (and once more with eq 5); `pymrm.checks.find_roots` for the conversions at which the
# bias reaches the measurement band and for the C_DBT behind the Figure 10 label;
# `pymrm.checks.observed_orders` for the orders of the finite-difference and march ladders
# (V1, V2); and `pymrm.checks.check_jacobian` for the analytic refit Jacobian (V3). The
# finding itself needs no solver.

# %% [markdown]
# ## Reuse

# %%
say("- **Rates.** The paper offers its equations for preliminary estimates (p. 664). They were "
    "fitted to DBT in n-hexadecane on catalyst crushed to 149-178 um, and the paper warns that "
    "other feed components, such as quinoline, may alter rates and selectivity (p. 672). Use "
    "eq 5 with eq 7 at 548, 573 or 598 K along the three series of Tables 2-4: one concentration varies "
    "(C_DBT 0.008 to 0.13, C_H2 0.074 to 0.30 or C_H2S 0.0013 to 0.070 kmol/m3) and the other two stay "
    "near the standard feed. Over all rows eq 5 gives <<a5a:.2f>> to <<b5a:.2f>> of the measured "
    "hydrogenolysis rate; over the H2S series eq 5 gives <<a5:.2f>> to <<b5:.2f>> of the measured "
    "hydrogenolysis rate, eq 3 <<a3:.2f>> to <<b3:.2f>> (at the highest H2S <<t5a:.2f>> to "
    "<<t5b:.2f>> and <<t3a:.2f>> to <<t3b:.2f>>). The paper prints constants of eq 5 at 548, 573 "
    "and 598 K, but a temperature function only for eqs 3 and 7. The sum of the two measured "
    "rates is on average <<g:.0%>> below the measured DBT disappearance rate (R6). Compare with "
    "Tables 2-4, but read C_DBT in rows 9 and 10 of Table 4 as 0.0153 and 0.0617: the paper and the "
    "CSV file have 0.153 and 0.617. A feed without H2S lies outside the tables: eq 5 then gives "
    "<<z3:.1f>> to <<z1:.1f>> times the hydrogenolysis rate of eq 3 (C_DBT <<cd0>>, C_H2 <<ch0>> kmol/m3), "
    "and the paper found \"scattered and irreproducible rates\" without H2S (p. 665). "
    "It found at least 0.02 kmol/m3 H2S necessary to stabilise the catalyst (p. 665). The two lowest-H2S "
    "rows of each table (0.0013 to 0.0015 and 0.0115 to 0.0118 kmol/m3) lie well below that. They were "
    "measured with periodic activity checks at the standard conditions (p. 665). The rate equations do not "
    "describe a loss of activity: below 0.02 kmol/m3 H2S the rate can fall with time on stream (Figure 1 shows this for a feed without H2S). The tables vary one concentration at a time: where two of them differ from the "
    "standard values the paper prints no rate (the full set of data is in Broderick's thesis, "
    "p. 665), and the equations can differ much (at 573 K, C_DBT <<c1>>, C_H2 <<c2>> and C_H2S "
    "<<c3>> kmol/m3, eq 5 gives <<k:.2f>> times the hydrogenolysis rate of eq 3). Do not use "
    "Figure 10 or the Summary outside the data domain (R6): the corner of Figure 10 lies outside "
    "the data in every stated coordinate.",
    a5a=M["R3_r5_over_rHDS_all_min"], b5a=M["R3_r5_over_rHDS_all_max"],
    a5=M["R3_r5_over_rHDS_series_min"], b5=M["R3_r5_over_rHDS_series_max"],
    a3=M["R3_r3_over_rHDS_series_min"], b3=M["R3_r3_over_rHDS_series_max"],
    t5a=min(M[f"R3_r5_over_rHDS_top_{T:.0f}"] for T in T_LIST),
    t5b=max(M[f"R3_r5_over_rHDS_top_{T:.0f}"] for T in T_LIST),
    t3a=min(M[f"R3_r3_over_rHDS_top_{T:.0f}"] for T in T_LIST),
    t3b=max(M[f"R3_r3_over_rHDS_top_{T:.0f}"] for T in T_LIST),
    g=M["R6_carbon_gap_mean"], c1=CORNER[0], c2=CORNER[1], c3=CORNER[2],
    k=M["R3_corner_r5_over_r3_573"], cd0=T0["CD"], ch0=T0["CH"],
    z1=M["R3_r5_over_r3_noH2S_548"], z3=M["R3_r5_over_r3_noH2S_598"])

# %% [markdown]
# - **Selectivity definition.** Figs 9 and 10 use r_HYD/r_HDS; the "Conclusions and
#   Significance" on p. 664 use the inverse.
# - **Intervals.** The printed bounds of Tables 5-6 match neither the marginal nor the conditional
#   linearised 95 % intervals; recompute your own from the data, with
#   C_DBT of Table 4 rows 9 and 10 corrected as above and eq 10 with "1 +"
#   (the refit table in R1 has the intervals of eqs 1, 3, 5 and 7).
# - **Structure.** `PlugFlowCheck` in `model.py` marches eqs 3 and 7 with the DBT
#   stoichiometry, for a feed that contains H2S and more H2 than the conversion X uses: C_H2 above
#   2 X C_DBT in case a and above 5 X C_DBT in case b. With less H2 it raises a `ValueError`
#   that names the hydrogen. Always double the number of steps `N` until the result no longer
#   changes: a feed just above that limit in case a, or a high conversion, needs many steps.
#   For another rate law rewrite
#   `_rates`, as `PlugFlowCheckEq5` does for eq 5. For another network rewrite also `_rhs`, and the
#   hydrogen check at the start of `march`: it counts the larger of 2 and `nH` H2 per
#   DBT converted, so it refuses feeds that are enough for a network that uses less (and in case b
#   some feeds that are enough for eqs 3 and 7). `march` also raises a `ValueError` when the
#   hydrogen is used up at the end of a step. Constants of
#   another equation passed as `p3` are marched in eq 3 without a warning.
# - Related pages: `C2.1` (printed rate constants against the measured conversions, nothing
#   fitted), `C2.11` (does a selectivity follow from the printed model), `C2.7` (audit of printed standard errors and apparent
#   activation energy), `C2.10`, and `D3.9` (trickle-bed hydrotreater of Korsten and
#   Hoffmann, with other kinetics).

# %%
say("Runtime of this notebook up to here: <<t:.0f>> s.", t=time.perf_counter() - T_START)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

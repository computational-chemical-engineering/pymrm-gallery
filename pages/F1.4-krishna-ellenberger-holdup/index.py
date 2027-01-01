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
# title: "Large-bubble holdup in a churn-turbulent bubble column: the level is right, gas independence is not supported"
# description: "A correlation with no fluid property in it at all, tested against a figure of its own paper and against the correlation it replaced. The level is right. The gas independence is not supported: at equal, low excess velocity the air and argon markers lie on average about a quarter above the helium markers, by two eye readings of the marker shapes."
# categories: [sec:F, struct:S1, tier:T1, data:tier4, phase:gas-liquid]
# date: 2026-07-28
# ---
#
# # Large-bubble holdup in a churn-turbulent bubble column: the level is right, gas independence is not supported
#
# **Catalog ID:** `F1.4` · **Structures:** `S1` (algebraic closure) · **Tier:** T1
#
# **In a 0.1 m column with tetradecane, Krishna and Ellenberger's Eq. 19, which
# contains no fluid property and was fitted to the authors' own runs, gets the level of
# the large-bubble holdup right: its mean absolute deviation from the 63 digitised markers
# of their Figure 11 is 13.8 %, where the Wilkinson correlation it replaced, fitted to
# total holdup, is 64 % too high. The same figure does not
# support the independence of gas density. At low excess velocities (superficial minus
# dense-phase gas velocity), where the marker shapes can be read,
# the air and argon markers lie on average 21 % to 27 % above the helium markers (two
# eye readings, with and without the doubtful markers); Wilkinson requires 11 % to
# 13 % there and Eq. 19 none. Four of the five helium markers were measured below the
# superficial velocity of 0.1 m/s from which Eq. 19 was fitted, so this is evidence
# against gas independence near the start of its range, not a measured density
# exponent and not a test at higher velocity.**
#
# Above a transition velocity a bubble column holds two populations: small bubbles
# carried with the liquid, and fast large bubbles that short-circuit the column. In the
# column of this page, with air, the large ones appear from about 0.05 m/s and the regime
# is developed from about 0.1 m/s (Figure 3). At high velocity they carry most of the gas
# and rise several times faster than the small ones, and the paper states that they largely
# dictate the gas-phase conversion (p. 2627).
#
# Krishna and Ellenberger measured the holdup of the large bubbles over a large data set. They report that
# above 0.1 m/s it is independent of the liquid, of the gas density and of how the
# gas is distributed, but is affected significantly by the column diameter. This page runs their correlation, Eq. 19, against the
# markers of their Figure 11, next to the Wilkinson correlation it replaced.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.4"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "F1.4-krishna-ellenberger-holdup"  # equals the page directory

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
# Imports. Packages beyond pymrm and the Colab defaults (numpy, scipy, pandas,
# matplotlib, pyyaml) are installed here with subprocess, not %pip. The page is
# algebra: it calls no pymrm operator and solves nothing.
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from types import FunctionType

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, cite_data, load_claims, load_data, load_meta

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``. Formats are Python formats, or
    ``pctN`` / ``+pctN`` for a fraction shown as a percentage with N decimals, or
    ``texN`` for scientific notation as LaTeX (N decimals)."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        x = v[name]
        mt = re.fullmatch(r"tex(\d+)", fmt)
        if mt:   # a number in scientific notation, as LaTeX
            m_, _, e_ = f"{x:.{mt.group(1)}e}".partition("e")
            return f"{m_}\\times10^{{{int(e_)}}}"
        mp = re.fullmatch(r"(\+?)pct(\d+)", fmt)
        if mp:
            return f"{x * 100:{mp.group(1)}.{mp.group(2)}f} %"
        return format(x, fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))

# %% [markdown]
# ## Background
#
# A bubble column in the churn-turbulent regime is not one dispersion but two.
# Krishna and Ellenberger borrow the two-phase theory of gas–solid fluidised beds:
# a **dilute phase** of large, fast bubbles, and a **dense phase** of liquid with
# small bubbles entrained in it. Dynamic gas disengagement separates them
# experimentally: shut the gas off and the large bubbles escape in a fast first
# stage, the small ones in a much slower second.
#
# The design question is what fraction of the column the large bubbles occupy,
# $\varepsilon_b$, because that gas passes through several times faster than the
# gas in the small bubbles. Get it wrong and the predicted conversion is wrong.
#
# The correlation in use at the time was Wilkinson's, which builds $\varepsilon_b$
# from a bubble rise velocity that depends on gas density, liquid density,
# viscosity and surface tension. What this paper reports, from a data set spanning
# several column diameters, liquids and gases, is that the large-bubble holdup is
# **virtually independent of all of them** (of liquid properties, of how the gas is
# distributed, and of gas density) and depends only on the excess gas velocity and
# the column diameter.
#
# That is a strong claim. This page tests what one figure of the paper can test of
# it, and says which part that is not.

# %% [markdown]
# ## The published model
#
# **Their correlation** (Eq. 19), fitted to the runs with dispersion height above
# 1 m and superficial velocity above 0.1 m/s:
#
# $$
# \varepsilon_b = 0.268\,D_T^{-0.18}\,(U - U_{df})^{-0.22}\,(U-U_{df})^{4/5}
# = 0.268\,D_T^{-0.18}\,(U-U_{df})^{0.58}.
# $$
#
# Note what is absent: **no gas density, no liquid density, no viscosity, no
# surface tension.** Only the excess velocity over the dense phase and the column
# diameter.
#
# **The transition** is taken from Reilly et al. (1994), their Eq. 8, with
# $B = 3.85$, a constant that appears only in the running text:
#
# $$
# \varepsilon_{\mathrm{trans}} = 0.59\,B^{1.5}\sqrt{\frac{\rho_G^{0.96}}{\rho_L}\sigma^{0.12}},
# \quad
# V_{\mathrm{small}} = \frac{1}{2.84}\rho_G^{-0.04}\sigma^{0.12},
# \quad
# U_{\mathrm{trans}} = V_{\mathrm{small}}\,\varepsilon_{\mathrm{trans}}(1-\varepsilon_{\mathrm{trans}}).
# $$
#
# **What it replaces** is Wilkinson et al. (1992), Eqs. 1–4, which routes
# everything through a large-bubble rise velocity:
#
# $$
# \varepsilon_b = \frac{U - U_{\mathrm{trans}}}{V_b},\qquad
# \frac{V_b\mu_L}{\sigma} = \frac{V_{\mathrm{small}}\mu_L}{\sigma}
# + 2.4\left(\frac{(U-U_{\mathrm{trans}})\mu_L}{\sigma}\right)^{0.757}
# \!\!\mathrm{Mo}^{-0.077}\left(\frac{\rho_L}{\rho_G}\right)^{0.077},
# $$
#
# with $\mathrm{Mo} = \sigma^3\rho_L/(g\mu_L^4)$, its own $V_{\mathrm{small}}$ from
# Eq. 3,
# $V_{\mathrm{small}}\mu_L/\sigma = 2.25\,\mathrm{Mo}^{-0.273}(\rho_L/\rho_G)^{0.03}$,
# and its own transition from Eq. 2. Every fluid property the other correlation
# omits appears here. The Wilkinson equations are read from the reprint in Krishna
# and Ellenberger's paper, which is the text this page works from (`F1.3` is the
# page about them).
#
# **Total holdup** (Eq. 20) then follows as
# $\varepsilon = \varepsilon_b + \varepsilon_{df}(1-\varepsilon_b)$; this page does
# not use it.
#
# | symbol | code |
# | --- | --- |
# | $D_T$ | `d_t` (from `column_diameter`) |
# | $U - U_{df}$ | `u_excess`, the abscissa of Figure 11 |
# | $\rho_L$, $\mu_L$, $\sigma$ | `rho_L`, `mu_L`, `sigma` (Table 2, SI) |
# | $\rho_G$ | `rho_G` |
# | published constants | the dictionary `K` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Assumptions:** churn-turbulent operation, $U > 0.1$ m/s; dispersion height
# above 1 m, which is the range Eq. 19 was fitted over; the two-phase picture,
# with all gas above the transition velocity travelling as large bubbles.
#
# Figure 11 is a single column and a single liquid (one diameter, tetradecane,
# sintered glass plate) varied only in the gas. That is the cleanest possible
# test of the gas-density claim, and it is the figure the paper rests that claim on.
#
# **Two traps.** First, the abscissa of Figure 11 is $(U - U_{df})$ using
# **measured** $U_{df}$ for the data points, while the model curves on the same
# axes take $U_{df} = U_{\mathrm{trans}}$ from Reilly. The caption says so
# explicitly. Comparing a prediction against the plotted points therefore means
# evaluating it at the plotted abscissa, not recomputing the transition and
# shifting it. That choice favours Wilkinson: run end to end from a physical
# velocity its holdup is higher still, and `F1.3` carries that comparison; this
# page does not close it.
#
# Second, **$U$ itself is not on the figure**, but Table 1 gives its range: the SF₆
# runs stop at a superficial velocity below the 0.1 m/s from which Eq. 19 was fitted,
# so every SF₆ marker is outside its window (counted below). Of the others, a marker
# is certainly inside when its excess velocity alone exceeds 0.1 m/s; the page splits
# the markers there.

# %%
# Every published constant sits in one dictionary that every function takes as an
# argument, so a break-table row can mistype one constant and rerun the page.
K = dict(
    a19=0.268, d19=-0.18, e19=0.58,                       # Eq. 19
    window=0.1,           # m/s, the lower velocity limit of Eq. 19's fit (U, not U - U_df)
    a3=2.25, m3=-0.273, r3=0.03,                          # Wilkinson Eq. 3
    a4=2.4, e4=0.757, m4=-0.077, r4=0.077,                # Wilkinson Eq. 4
    mo_sig=3, mo_rho=1, mo_g=-1, mo_mu=-4, g=9.81,        # Morton number
    aR=0.59, pB=1.5, rR=0.96, sR=0.12,                    # Reilly Eq. 8
    vR=2.84, vrR=-0.04, vsR=0.12,                         # Reilly V_small
    d_big=7.0,            # m, the commercial column diameter of `F2.3`
    dig_x=0.005, dig_y=0.004,   # relative digitisation error in U - U_df and eps_b
)                               # (the estimated_error of the data sidecar)
PARAM = dict(
    a19="Eq. 19 prefactor", d19="Eq. 19 diameter exponent", e19="Eq. 19 velocity exponent",
    window="fitted-window velocity",
    a3="Eq. 3 coefficient", m3="Eq. 3 Mo exponent", r3="Eq. 3 density exponent",
    a4="Eq. 4 coefficient", e4="Eq. 4 velocity exponent", m4="Eq. 4 Mo exponent",
    r4="Eq. 4 density exponent",
    mo_sig="Morton sigma power", mo_rho="Morton rho_L power", mo_g="Morton g power",
    mo_mu="Morton mu_L power", g="g",
    aR="Eq. 8 coefficient", pB="Eq. 8 B exponent", rR="Eq. 8 rho_G exponent",
    sR="Eq. 8 sigma exponent", vR="Reilly V_small divisor", vrR="Reilly V_small rho_G exponent",
    vsR="Reilly V_small sigma exponent", d_big="commercial column diameter (m)", dig_x="digitisation error in U - U_df",
    dig_y="digitisation error in eps_b")
GAS_NAMES = ("helium", "air", "argon", "SF6")

# %% [markdown]
# ## The data
#
# The marker positions digitised from Figure 11, plus the physical properties and
# the deviations the authors report.
#
# **The gas labels are deliberately incomplete, and that is worth explaining.**
# The four series on that figure differ only by marker *shape* (triangle helium,
# square air, circle argon, diamond SF₆), drawn as open outlines about 44 px
# across at 600 dpi, overlapping each other and the model line. An automatic
# classifier got the positions right and the shapes wrong, and a review of the
# overlay against the original figure said so: SF₆ is confined to low excess
# velocity and well separated, everything above that is unreliable.
#
# In that file the labels are therefore dropped everywhere except the SF₆ group.
# **Eq. 19 has no gas-density term**, so testing its level needs no labels at all
# and can use every point.
#
# **The gas-density test does need labels, and part of the figure gives them.**
# Between 0.05 and 0.09 m/s the markers overlap little enough for the shapes to be read by
# eye. Two readers labelled them there without seeing each other's result; both
# readings are in a second file. Reading A assigns the digitised positions and adds
# the helium triangle that file misses; it does not separate air from argon. Reading
# B places every marker anew, and marks as `likely` those whose outline is partly
# hidden. These are eye readings of a scanned figure, not the authors' data.

# %%
obs = load_data("krishna-ellenberger-1996-fig11.csv", page=PAGE)
par = load_data("krishna-ellenberger-1996-parameters.csv", page=PAGE)
lab = load_data("krishna-ellenberger-1996-fig11-gas-labels.csv", page=PAGE)
tab1 = load_data("krishna-ellenberger-1996-table1-ranges.csv", page=PAGE)
obs_meta = load_meta("krishna-ellenberger-1996-fig11.csv", page=PAGE)
P = {**dict(zip(par.quantity, par.value)), **dict(zip(tab1.quantity, tab1.value))}

# Two rules of later papers, for Reuse, from the pages that hold them: the large-bubble
# prefactor of `F2.3` above its diameter cap, and the pressure rule of `F2.4`.
_f23 = load_claims("F2.3-slurry-bubble-column-ft")
_f24 = load_data("krishna-sie-2000-printed-numbers.csv",
                 page="F2.4-krishna-sie-slurry-ft-dense-phase-mixing").set_index("name").value
P["f23_prefactor_large"] = _f23["c_dt_product_0p10m"] / _f23["eps_b_ratio_0p10m_to_7m"]
P["f24_rho_G_ref"], P["f24_rho_G"] = float(_f24["rho_G_ref"]), float(_f24["rho_G"])


@dataclass(frozen=True)
class Ctx:
    """The data and properties one run of the page uses."""
    x: np.ndarray      # U - U_df, m/s, the abscissa of Figure 11
    y: np.ndarray      # eps_b
    sf6: np.ndarray    # bool, True where the marker carries the SF6 label
    par: dict          # the parameters and Table 1 files, by quantity, in file units
    lab: pd.DataFrame  # the two eye readings of the gas, 0.05 to 0.09 m/s


C = Ctx(x=obs.U_minus_Udf.to_numpy(float), y=obs.eps_b.to_numpy(float),
        sf6=(obs.gas == "SF6").to_numpy(), par=P, lab=lab)
rho_G_all = obs.loc[obs.gas == "SF6", "rho_G_kg_m3"]

print(f"{len(C.x)} digitised points, {C.sf6.sum()} carrying a gas label")
print(f"  (U - U_df) spans {C.x.min():.4f} to {C.x.max():.4f} m/s")
print(f"  eps_b      spans {C.y.min():.4f} to {C.y.max():.4f}")
print(f"\ntetradecane: rho_L {P['liquid_density']:.0f} kg/m3, mu_L {P['liquid_viscosity']:.1f} mPa s, "
      f"sigma {P['surface_tension']:.0f} mN/m;  D_T = {P['column_diameter']} m")
print("gas densities, kg/m3: " + ", ".join(f"{g} {P['rho_G_' + g]}" for g in GAS_NAMES))
print(f"the rho_G column of the labelled rows agrees with the parameters file: "
      f"{bool((rho_G_all == P['rho_G_SF6']).all())}")
print("largest superficial velocity of the tetradecane runs on the sintered glass plate (Table 1), m/s: "
      + ", ".join(f"{g} {P['U_max_' + g]}" for g in GAS_NAMES))
print("\nmarkers labelled by eye, by reading and gas:")
print(lab.groupby(["reading", "gas"]).size().to_string())
print(f"\n{cite_data(obs_meta)}")
print(f"\nreview verdict: {obs_meta['review']['verdict']}")

# %% [markdown]
# **What the data files already say about these rows**, and whether it reaches
# this page: the maintainer review above (positions fine, shapes wrong) is why only
# SF₆ is labelled, and the page uses it that way. The sidecar's estimated
# digitisation error, a fraction of a percent in each coordinate and quoted with
# the validation below, is the only error budget the data carry; the page uses it to say how much of the scatter
# digitisation can explain.
#
# **The digitised file is not complete.** In the dense band between about 0.1 and
# 0.24 m/s many markers overlap and were not resolved, so the isolated markers at its
# edges weigh too much in every average below. Two isolated markers are missing as
# well: the second helium triangle from the left, drawn inside a square (both eye
# readings have it), and a diamond at the corner of the axes, near 0.01 m/s and a
# holdup of 0.01.
#
# The parameters file transcribes Table 2, the Figure 11 legend and Table 3; the
# surface tension of tetradecane is an estimate, as Table 2 states.

# %% [markdown]
# ## PyMRM implementation
#
# **This page is a closure, not a discretised model, and it would be dishonest to
# dress it otherwise.** Eqs. 8, 19 and 20 are algebra; no `construct_grad`, no
# `construct_div`, no Newton solve. There is nothing here for pymrm's operators to
# do, and inventing a PDE to justify importing them would obscure what the paper
# actually contributes. No threshold, crossing or extremum is read here, so
# nothing needs a root find either.
#
# What the correlation is *for* is to be consumed by a reactor model. A
# churn-turbulent bubble column with the two-phase structure (large bubbles in
# near-plug-flow, dense phase with axial dispersion, mass transfer between them)
# is a genuine `S7` multi-phase coupling, and $\varepsilon_b$ is one of its closures.
# `F2.3` is such a model, for a slurry, with its own form of the closure.
#
# So what follows is three functions and a study that computes every number the
# page states from them.

# %%
def si_parameters(par):
    """Liquid properties in SI from the parameters file, which holds the viscosity in
    mPa s and the surface tension in mN/m.

    Returns a dict with ``rho_L`` (kg/m3), ``mu_L`` (Pa s), ``sigma`` (N/m), the column
    diameter ``d_t`` (m) and the Reilly constant ``B`` (-): the ``liq`` argument of the
    correlations below."""
    return dict(rho_L=par["liquid_density"], mu_L=par["liquid_viscosity"] * 1e-3,
                sigma=par["surface_tension"] * 1e-3, d_t=par["column_diameter"],
                B=par["reilly_constant_B"])


def reilly_transition(rho_G, k, liq):
    """Eq. 8 of the paper, after Reilly et al. (1994). ``rho_G`` in kg/m3, ``k`` the constants, ``liq`` with
    ``rho_L``, ``sigma`` and ``B`` in SI. Returns (eps_trans, V_small, U_trans)."""
    eps = k["aR"] * liq["B"] ** k["pB"] * np.sqrt(
        rho_G ** k["rR"] / liq["rho_L"] * liq["sigma"] ** k["sR"])
    v_small = (1.0 / k["vR"]) * rho_G ** k["vrR"] * liq["sigma"] ** k["vsR"]
    return eps, v_small, v_small * eps * (1.0 - eps)


def eq19(u_excess, k, liq):
    """Krishna & Ellenberger Eq. 19: eps_b at the excess velocity ``u_excess`` (m/s).
    ``liq`` supplies only the column diameter ``d_t`` (m): no fluid property enters."""
    return k["a19"] * liq["d_t"] ** k["d19"] * np.asarray(u_excess, float) ** k["e19"]


def morton(k, liq):
    """Morton number sigma^3 rho_L / (g mu_L^4), exponents from ``k``, ``liq`` in SI."""
    return (liq["sigma"] ** k["mo_sig"] * liq["rho_L"] ** k["mo_rho"] * k["g"] ** k["mo_g"]
            * liq["mu_L"] ** k["mo_mu"])


def wilkinson(u_excess, rho_G, k, liq):
    """Eqs. 1, 3 and 4 of the paper, after Wilkinson et al. (1992): eps_b at the excess velocity
    ``u_excess`` over Wilkinson's own transition velocity (m/s) and gas density ``rho_G`` (kg/m3). ``liq`` holds ``rho_L``, ``mu_L`` and
    ``sigma`` in SI. Calls ``morton``."""
    rho_L, mu_L, sigma = liq["rho_L"], liq["mu_L"], liq["sigma"]
    mo = morton(k, liq)
    v_small = k["a3"] * mo ** k["m3"] * (rho_L / rho_G) ** k["r3"] * sigma / mu_L
    u = np.asarray(u_excess, float)
    v_b = v_small + k["a4"] * (u * mu_L / sigma) ** k["e4"] * mo ** k["m4"] \
        * (rho_L / rho_G) ** k["r4"] * sigma / mu_L
    return u / v_b


LIQ = si_parameters(P)   # the page's liquid and column, SI

# %%
# One test of the functions as a reader would take them: each runs with nothing around
# it but numpy (and `morton` for `wilkinson`), on SI values typed here, and gives what
# the equations give when they are written out in full.
def lifted(f, **needs):
    """``f`` with no page global but numpy and ``needs``: a hidden global raises."""
    return FunctionType(f.__code__, {"np": np, **needs}, f.__name__)


_liq = dict(rho_L=763.0, mu_L=2.2e-3, sigma=27e-3, d_t=0.10, B=3.85)
_mo = 27e-3 ** 3 * 763.0 / (9.81 * 2.2e-3 ** 4)
_vs = 2.25 * _mo ** -0.273 * (763.0 / 1.3) ** 0.03 * 27e-3 / 2.2e-3
_vb = _vs + 2.4 * (0.2 * 2.2e-3 / 27e-3) ** 0.757 * _mo ** -0.077 \
    * (763.0 / 1.3) ** 0.077 * 27e-3 / 2.2e-3
_et = 0.59 * 3.85 ** 1.5 * np.sqrt(1.3 ** 0.96 / 763.0 * 27e-3 ** 0.12)
_ut = 1.3 ** -0.04 * 27e-3 ** 0.12 / 2.84 * _et * (1 - _et)
_got = (lifted(eq19)(0.2, K, _liq), lifted(wilkinson, morton=lifted(morton))(0.2, 1.3, K, _liq),
        lifted(reilly_transition)(1.3, K, _liq)[2])
np.testing.assert_allclose(_got, (0.268 * 0.10 ** -0.18 * 0.2 ** 0.58, 0.2 / _vb, _ut), rtol=1e-12)
print(f"air, tetradecane, 0.1 m column, excess velocity 0.2 m/s: eps_b {_got[0]:.3f} (Eq. 19), "
      f"{_got[1]:.3f} (Wilkinson); U_trans {_got[2]:.4f} m/s (Reilly)")

# %% [markdown]
# Deviation is **(model − measured)/measured** throughout, for Eq. 19 and for
# Wilkinson alike, so the two are directly comparable and a positive number always
# means the correlation predicts more holdup than was measured. The one exception
# is the SF₆ comparison, which is stated as measured over extrapolated, because the
# question there is how much *more* the dense gas holds up; it is labelled where it
# appears.

# %%
@lru_cache(maxsize=None)
def subsets(n, m):
    """Every choice of ``m`` markers out of ``n``, one per row."""
    return np.array(list(combinations(range(n), m)))


HI_X = 0.24   # m/s, excess velocity above which only helium has markers (Table 1, Figure 6(b))


def helium_gap(u, eps, helium, k, liq):
    """Air and argon against helium at equal excess velocity. The logs of
    measured over Eq. 19 are averaged per group: Eq. 19 only takes out the velocity.

    Returns the group means, their difference, its standard error, and the share of all
    ways to call that many markers helium that give a difference at least as large."""
    q = np.log(eps / eq19(u, k, liq))
    n, m = len(q), int(helium.sum())
    h, o = q[helium], q[~helium]
    gap = o.mean() - h.mean()
    sums = q[subsets(n, m)].sum(axis=1)
    gaps = (q.sum() - sums) / (n - m) - sums / m
    return dict(helium=h.mean(), other=o.mean(), gap=gap,
                se=np.sqrt(h.var(ddof=1) / m + o.var(ddof=1) / (n - m)),
                share=np.mean(gaps >= gap - 1e-12))


def study(k, c):
    """Every number the page states, for constants ``k`` and context ``c``.
    Entries ``name__margin`` are the margins of exact results decided by a threshold."""
    M = {}
    par_, x, y, sf6 = c.par, c.x, c.y, c.sf6
    liq = si_parameters(par_)
    gas = {g: par_["rho_G_" + g] for g in GAS_NAMES}
    light = ~sf6
    dev = eq19(x, k, liq) / y - 1
    in_win = x >= k["window"]

    M["n_points"], M["n_sf6"], M["n_light"] = int(len(x)), int(sf6.sum()), int(light.sum())
    M["n_in_window"] = int(in_win.sum())
    M["n_in_window__margin"] = float(np.abs(x - k["window"]).min() / k["window"])
    M["n_below_window"] = int((~in_win).sum())
    M["n_below_window__margin"] = M["n_in_window__margin"]
    # Table 1: is the largest superficial velocity of the SF6 runs below the window?
    M["n_sf6_outside_window"] = int(sf6.sum()) if par_["U_max_SF6"] < k["window"] else 0
    M["n_sf6_outside_window__margin"] = float(abs(par_["U_max_SF6"] / k["window"] - 1))
    M["eq19_mean_abs_dev"] = float(np.abs(dev).mean())
    M["eq19_median_abs_dev"] = float(np.median(np.abs(dev)))
    M["eq19_worst_dev"] = float(np.abs(dev).max())
    M["eq19_bias"] = float(dev.mean())
    M["eq19_mean_abs_dev_in_window"] = float(np.abs(dev[in_win]).mean())
    M["eq19_bias_in_window"] = float(dev[in_win].mean())
    M["eq19_mean_abs_dev_below_window"] = float(np.abs(dev[~in_win]).mean())
    M["eq19_bias_below_window"] = float(dev[~in_win].mean())
    # what the sidecar's digitisation error can do to the headline: both errors at once,
    # in the direction that raises the predicted-to-measured ratio
    dev_dig = eq19(x * (1 + k["dig_x"]), k, liq) / (y * (1 - k["dig_y"])) - 1
    M["digitisation_shift_mean_abs_dev"] = float(abs(np.abs(dev_dig).mean() - np.abs(dev).mean()))

    # Wilkinson at the plotted abscissa. The gas of each marker is not known, so the
    # whole set is evaluated at air (the mid density) and at each other gas for the span.
    wdev = {g: wilkinson(x, r, k, liq) / y - 1 for g, r in gas.items()}
    M["wilkinson_mean_abs_dev"] = float(np.abs(wdev["air"]).mean())
    M["wilkinson_bias"] = float(wdev["air"].mean())
    for g in GAS_NAMES:
        M["wilkinson_bias_all_" + g] = float(wdev[g].mean())
    wb = [float(wdev[g].mean()) for g in GAS_NAMES]
    M["wilkinson_bias_lowest_over_gases"] = min(wb)
    M["wilkinson_bias_spread_over_gases"] = max(wb) - min(wb)
    M["wilkinson_over_eq19_mean_abs_dev"] = M["wilkinson_mean_abs_dev"] / M["eq19_mean_abs_dev"]
    M["table3_eps_b_wilkinson_over_replacement"] = float(
        par_["delta_eps_b_wilkinson"] / par_["delta_eps_b_this_work"])

    # the gas-density test at equal excess velocity, for each eye reading of the labels
    L, u_lab = c.lab, c.lab.U_minus_Udf.to_numpy(float)
    he, clear = (L.gas == "helium").to_numpy(), (L.certainty == "clear").to_numpy()
    in_a, in_b = (L.reading == "A").to_numpy(), (L.reading == "B").to_numpy()
    for tag, use in (("a", in_a), ("b", in_b), ("b_clear", in_b & clear)):
        t = helium_gap(u_lab[use], L.eps_b.to_numpy(float)[use], he[use], k, liq)
        M["air_argon_over_helium_reading_" + tag] = float(np.exp(t["gap"]) - 1)
        if tag == "b_clear":
            continue
        M["n_helium_reading_" + tag] = int((he & use).sum())
        M["n_air_argon_reading_" + tag] = int((~he & use).sum())
        M["helium_over_eq19_reading_" + tag] = float(np.exp(t["helium"]) - 1)
        M["air_argon_over_eq19_reading_" + tag] = float(np.exp(t["other"]) - 1)
        M["helium_gap_log_se_reading_" + tag] = float(t["se"])
        M["helium_gap_label_share_reading_" + tag] = float(t["share"])
        # the relative error in U - U_df that would produce the whole gap
        M["helium_gap_as_velocity_error_reading_" + tag] = float(np.exp(t["gap"] / k["e19"]) - 1)
    # reading A without the square drawn around its first triangle misses one air or argon
    # marker: take it from reading B, at the position of an A helium triangle
    La, Lb = L[in_a], L[in_b]
    near = np.isclose(Lb.U_minus_Udf.to_numpy(float)[:, None],
                      La[La.gas == "helium"].U_minus_Udf.to_numpy(float)[None, :], atol=5e-5, rtol=0).any(axis=1)
    sq = Lb[near & (Lb.gas != "helium").to_numpy()]
    ta = helium_gap(np.r_[La.U_minus_Udf.to_numpy(float), sq.U_minus_Udf.to_numpy(float)],
                    np.r_[La.eps_b.to_numpy(float), sq.eps_b.to_numpy(float)],
                    np.r_[(La.gas == "helium").to_numpy(), np.zeros(len(sq), bool)], k, liq)
    M["air_argon_over_helium_reading_a_with_square"] = float(np.exp(ta["gap"]) - 1)
    # the helium markers against the lower limit of Eq. 19's range, with the measured U_df
    u_he = Lb.U_minus_Udf.to_numpy(float)[(Lb.gas == "helium").to_numpy()] + par_["U_df_helium"]
    M["n_helium_below_window"] = int((u_he < k["window"]).sum())
    M["n_helium_below_window__margin"] = float(np.abs(u_he - k["window"]).min() / k["window"])
    # the markers above the dense band, where only helium has runs
    hi = x > HI_X
    M["n_markers_above_0p24"] = int(hi.sum())
    M["n_markers_above_0p24__margin"] = float(np.abs(x - HI_X).min() / HI_X)
    M["helium_over_eq19_above_0p24"] = float(np.exp(np.mean(np.log(y[hi] / eq19(x[hi], k, liq)))) - 1)
    for g in ("air", "argon"):
        M["wilkinson_" + g + "_over_helium_labelled"] = float(np.mean(
            wilkinson(u_lab, gas[g], k, liq) / wilkinson(u_lab, gas["helium"], k, liq) - 1))

    # the SF6 test: a free power law on the unlabelled markers (helium,
    # air and argon, mix unknown), extrapolated onto the SF6 markers
    xl, yl, xs, ys = x[light], y[light], x[sf6], y[sf6]
    A = np.column_stack([np.log(xl), np.ones(len(xl))])
    (slope, icept), res, _, _ = np.linalg.lstsq(A, np.log(yl), rcond=None)
    pred = np.exp(icept) * xs ** slope
    M["light_fit_exponent"] = float(slope)
    M["light_fit_prefactor"] = float(np.exp(icept))
    r_sf6 = pred / ys - 1                      # (model - measured)/measured, as everywhere else
    M["sf6_extrapolation_bias"] = float(abs(r_sf6.mean()))
    M["sf6_extrapolation_mean_abs_dev"] = float(np.abs(r_sf6).mean())
    # measured over extrapolated, in logs: a mean and the standard error of that mean
    s2 = float(res[0] / (len(xl) - 2))        # residual variance of the fit, log units
    As = np.column_stack([np.log(xs), np.ones(len(xs))])
    cov = s2 * np.linalg.inv(A.T @ A)
    m_bar = As.mean(axis=0)
    se = float(np.sqrt(m_bar @ cov @ m_bar + s2 / len(xs)))
    ln_excess = float(np.mean(np.log(ys / pred)))
    M["sf6_excess_over_extrapolation"] = float(np.mean(ys / pred - 1))
    M["sf6_excess_geometric"] = float(np.exp(ln_excess) - 1)
    M["sf6_over_eq19"] = float(np.exp(np.mean(np.log(ys / eq19(xs, k, liq)))) - 1)
    M["sf6_log_excess"] = ln_excess
    M["sf6_log_excess_se"] = se
    M["sf6_excess_z_vs_zero"] = ln_excess / se
    # what Wilkinson implies for the same quantity, at the SF6 markers, for each
    # light gas the unlabelled markers could be
    for g in ("helium", "air", "argon"):
        ratio = wilkinson(xs, gas["SF6"], k, liq) / wilkinson(xs, gas[g], k, liq)
        M["sf6_wilkinson_excess_over_" + g] = float(np.mean(ratio - 1))
        if g != "air":
            M["sf6_excess_z_vs_wilkinson_" + g] = float((ln_excess - np.mean(np.log(ratio))) / se)
    M["wilkinson_predicted_gap_at_0p2"] = float(
        wilkinson(0.2, gas["SF6"], k, liq) / wilkinson(0.2, gas["helium"], k, liq) - 1)

    # Eq. 19 against two rules of later papers (Reuse)
    M["eq19_vs_f23_prefactor_large_column"] = float(
        k["a19"] * k["d_big"] ** k["d19"] / par_["f23_prefactor_large"] - 1)
    M["f24_holdup_factor_at_pressure"] = float(np.sqrt(par_["f24_rho_G"] / par_["f24_rho_G_ref"]))

    # where Wilkinson's density sensitivity comes from
    M["morton_number"] = float(morton(k, liq))
    dens_ratio = gas["SF6"] / gas["helium"]
    M["gas_density_ratio_SF6_helium"] = float(dens_ratio)
    M["exponent_variation_eq3"] = float(dens_ratio ** k["r3"])
    M["exponent_variation_eq4"] = float(dens_ratio ** k["r4"])

    # Reilly's transition at the four gases of the figure
    for g in GAS_NAMES:
        e_, v_, u_ = reilly_transition(gas[g], k, liq)
        M["reilly_eps_trans_" + g] = float(e_)
        M["reilly_U_trans_" + g] = float(u_)
    return M


M = study(K, C)
GAS = {g: P["rho_G_" + g] for g in GAS_NAMES}
x, y, is_sf6 = C.x, C.y, C.sf6

print("Reilly Eq. 8, tetradecane:")
print(f"   {'gas':8s}{'rho_G':>7}{'eps_trans':>11}{'V_small':>10}{'U_trans':>10}")
for g in GAS_NAMES:
    e, vs, ut = reilly_transition(GAS[g], K, LIQ)
    print(f"   {g:8s}{GAS[g]:7.2f}{e:11.4f}{vs:10.4f}{ut:10.4f}")
print("   Eq. 8 is not used for any comparison below, because Figure 11's abscissa already")
print("   contains the measured U_df; it is tabulated for Reuse, and `F1.3` tests it against Figure 6.")

# %% [markdown]
# ## Results
#
# Eq. 19 against the digitised markers, on the paper's own log axes. The Wilkinson
# curves for the two extreme gas densities are drawn alongside, exactly as Figure 11
# does. The residual panel marks the velocity above which a marker is certainly
# inside Eq. 19's fitted window.

# %%
xx = np.logspace(np.log10(0.012), np.log10(0.45), 200)
dev = eq19(x, K, LIQ) / y - 1
wdev_air = wilkinson(x, GAS["air"], K, LIQ) / y - 1

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
ax = axes[0]
ax.loglog(x[~is_sf6], y[~is_sf6], "o", ms=5, mfc="none", mew=1.2,
          color="tab:blue", label=f"digitised, gas unassigned ({(~is_sf6).sum()})")
ax.loglog(x[is_sf6], y[is_sf6], "D", ms=6, mfc="none", mew=1.4,
          color="tab:purple", label=f"digitised, SF$_6$ ({is_sf6.sum()})")
ax.loglog(xx, eq19(xx, K, LIQ), "k-", lw=2.0, label="eq. (19)")
for gas, ls in (("helium", "--"), ("SF6", ":")):
    ax.loglog(xx, wilkinson(xx, GAS[gas], K, LIQ), ls, lw=1.5, color="tab:red",
              label=f"Wilkinson, {gas}")
ax.set(xlabel=r"$U - U_{df}$  [m/s]", ylabel=r"$\varepsilon_b$  [-]",
       title="Figure 11, rebuilt from the extracted points")
ax.legend(fontsize=8, loc="upper left")

ax = axes[1]
ax.semilogx(x[~is_sf6], dev[~is_sf6], "o", ms=5, mfc="none", mew=1.2, color="tab:blue")
ax.semilogx(x[is_sf6], dev[is_sf6], "D", ms=6, mfc="none", mew=1.4, color="tab:purple")
ax.axhline(0, color="k", lw=1.2)
ax.axvline(K["window"], color="grey", lw=1.0, ls="-.")
ax.text(K["window"], -0.55, " certainly inside\n the fitted window", fontsize=7.5, color="grey")
for gas, ls in (("helium", "--"), ("SF6", ":")):
    ax.semilogx(xx, wilkinson(xx, GAS[gas], K, LIQ) / eq19(xx, K, LIQ) - 1, ls, lw=1.5,
                color="tab:red", label=f"Wilkinson over eq. (19), {gas}")
ax.set(xlabel=r"$U - U_{df}$  [m/s]", ylabel="(model $-$ measured) / measured",
       ylim=(-0.6, 1.4), title="the same thing as a residual")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

say(r"""Eq. (19) against all <<n:d>> points, gas labels not used: mean absolute deviation
<<mad:pct1>>, median <<med:pct1>>, worst <<worst:pct1>>, bias <<bias:+pct1>>. The bias is small
next to the scatter, so the correlation sits through the points rather than above or below
them.

**Split at the fitted window.** The <<n_in:d>> markers whose excess velocity alone exceeds
<<win:g>> m/s are certainly inside the window Eq. 19 was fitted over: there the mean absolute
deviation is <<mad_in:pct1>> and the bias <<bias_in:+pct1>>. The other <<n_below:d>> markers
include every SF₆ marker. All <<n_out:d>> SF₆ markers lie outside the window: Table 1 stops
those runs at <<usf6:g>> m/s superficial. The deviation of the <<n_below:d>> is larger:
<<mad_below:pct1>> with a bias of <<bias_below:+pct1>>. The correlation overpredicts at small excess velocity, which is where
a free power law of exponent <<slope:.3f>> (fitted below to the unlabelled markers) departs from
the correlation's <<e19:g>>.""",
    n=M["n_points"], mad=M["eq19_mean_abs_dev"], med=M["eq19_median_abs_dev"],
    worst=M["eq19_worst_dev"], bias=M["eq19_bias"], n_in=M["n_in_window"], win=K["window"],
    mad_in=M["eq19_mean_abs_dev_in_window"], bias_in=M["eq19_bias_in_window"],
    n_out=M["n_sf6_outside_window"], usf6=P["U_max_SF6"],
    n_below=M["n_below_window"], mad_below=M["eq19_mean_abs_dev_below_window"],
    bias_below=M["eq19_bias_below_window"], slope=M["light_fit_exponent"], e19=K["e19"])

# %% [markdown]
# ## Validation
#
# Four things to check: that the correlation sits through the points of its own
# paper, that the scatter is consistent with what the authors report and is
# not digitisation, how far Wilkinson is from the points, and what the figure
# says about gas independence.

# %%
d_ours, d_wilk = P["delta_eps_b_this_work"], P["delta_eps_b_wilkinson"]
say(r"""**1. Eq. (19) against the paper's own statistic.** On this figure the mean absolute
deviation is <<mad:.3f>>. The paper's Table 3 gives $\delta = <<d_ours:.3f>>$ for its Eqs. 8 and
19 over its full set. Same order, and this is one column and one liquid, so exact agreement
is neither expected nor a test. The paper's check on data outside its fit is the second row of Table 3 (p. 2634): 241 points of
Wezorke (1986), in columns of 0.09 to 0.441 m with water, ethylene glycol and propylene glycol, with $\delta = 0.24$ for Eqs. 8 and 19 and 1.48 for Wilkinson. The scatter is not digitisation: moving every abscissa by
<<dx:pct1>> and every holdup by <<dy:pct1>> at once, in the direction that raises the predicted
to measured ratio, moves the mean absolute deviation by only <<shift:.2f>> percentage points.

**2. Wilkinson against the same points**, all taken at air density (the mid density,
because the gas labels are not reliable): mean absolute deviation <<w_mad:.3f>>, bias
<<w_bias:+.3f>>. Assuming instead that every point is helium or every point SF₆ gives a
bias of <<w_he:+pct0>> or <<w_sf6:+pct0>>, so the density assumption moves the level but not the
sign: the lowest bias over the four gases is <<w_lo:+pct0>>, and the four differ from each other by
at most <<w_sp:.0f>> percentage points. Table 3 gives $\delta = <<d_wilk:.2f>>$ for Wilkinson. Both say the same thing: Wilkinson
overpredicts, and by a lot. The ratio of mean absolute deviations, Wilkinson to Eq. 19, is
<<ratio:.1f>> here and <<t3:.1f>> in Table 3. This page does not
explain the difference. One candidate is the column diameter: the paper writes of its Figure 7 that Wilkinson
"takes no account of the significant column diameter influence" (p. 2632), and Table 3 includes columns up
to <<dmax:g>> m. `F1.3` turns that into an implied bias; this page, with one column, does not test it.""",
    mad=M["eq19_mean_abs_dev"], d_ours=d_ours, dx=K["dig_x"], dy=K["dig_y"],
    shift=M["digitisation_shift_mean_abs_dev"] * 100, w_mad=M["wilkinson_mean_abs_dev"],
    w_bias=M["wilkinson_bias"], w_he=M["wilkinson_bias_all_helium"],
    w_sf6=M["wilkinson_bias_all_SF6"], d_wilk=d_wilk,
    w_lo=M["wilkinson_bias_lowest_over_gases"], w_sp=M["wilkinson_bias_spread_over_gases"] * 100,
    dmax=P["D_T_max"], ratio=M["wilkinson_over_eq19_mean_abs_dev"], t3=M["table3_eps_b_wilkinson_over_replacement"])

# %% [markdown]
# ### 3. The gas-independence claim, tested at equal excess velocity
#
# The paper says of gas density that "it has hardly any influence on the holdup of the
# large bubbles; see Figure 11" (p. 2632). The direct test of that sentence compares
# gases at the same excess velocity. Between 0.05 and 0.09 m/s the figure allows it:
# the helium triangles there are the lower edge of the cloud, and most circles and
# squares lie above them, though two squares sit at the helium level. Each marker is divided by Eq. 19, which takes out the
# velocity and nothing else, and the logs are averaged per group.

# %%
u_lab = lab.U_minus_Udf
_lb = lab[lab.reading == "B"]
_u_sup = _lb.U_minus_Udf + _lb.gas.map({g: P["U_df_" + g] for g in ("helium", "air", "argon")})
u_lo, u_hi = _u_sup.min(), _u_sup.max()
# above HI_X only helium has runs: the other gases end below it once their own U_df is taken off
assert all(P["U_max_" + g] - P["U_df_" + g] < HI_X for g in ("air", "argon"))
say(r"""| eye reading | helium markers | air and argon markers | helium against Eq. 19 | air and argon against Eq. 19 | air and argon above helium |
| --- | --- | --- | --- | --- | --- |
| A | <<nha:d>> | <<noa:d>> | <<ha:+pct0>> | <<oa:+pct0>> | <<ga:pct1>> |
| B | <<nhb:d>> | <<nob:d>> | <<hb:+pct0>> | <<ob:+pct0>> | <<gb:pct1>> |

**Air and argon lie on average <<gc:pct0>> to <<ga:pct0>> above helium at equal excess velocity**, with a
standard error of <<sa:.3f>> (A) and <<sb:.3f>> (B) in logs. The lower value is reading B without the
markers it calls only likely (with them: <<gb:pct0>>); the upper is reading A. Of all ways to call <<nha:d>> of the markers helium, a share of
<<pa:.4f>> (A) and <<pb:.4f>> (B) gives a gap as large as this. Wilkinson requires <<wair:pct0>> for
air and <<war:pct0>> for argon at these velocities, Eq. 19 requires none. So the figure shows a
gas-density effect with the sign of Wilkinson's and larger than his, against Eq. 19 and
against the paper's reading of the figure. Reading A leaves out the square drawn around the first
helium triangle; with it the two readings give nearly the same gap (<<gsq:pct1>> against <<gb:pct1>>).

**What this does not show.** The labels are eye readings of marker shapes in a scan. With the measured
$U_{df}$ of Figure 6(b) (<<udhe:g>> m/s for helium, <<udair:g>> for air, <<udar:g>> for argon, read in `F1.3`)
the markers lie at $U$ between about <<ulo:.2f>> and <<uhi:.2f>> m/s, and <<nbelow:d>> of the <<nhb:d>> helium
markers are below <<win:g>> m/s: Eq. 19 was not fitted to them. In the dense band above it the shapes
cannot be read well enough here to repeat the test, and above <<hix:g>> m/s, where only helium has markers,
the <<nhi:d>> helium markers lie <<hehi:+pct1>> from Eq. 19. An error in the measured
$U_{df}$ of one gas would shift its markers sideways, but it would have to change $U - U_{df}$ by
<<eb:pct0>> to <<ea:pct0>> to produce the whole gap. Scatter within a group says nothing about an
error common to all runs of one gas.""",
    nha=M["n_helium_reading_a"], noa=M["n_air_argon_reading_a"], nhb=M["n_helium_reading_b"],
    nob=M["n_air_argon_reading_b"], ha=M["helium_over_eq19_reading_a"],
    hb=M["helium_over_eq19_reading_b"], oa=M["air_argon_over_eq19_reading_a"],
    ob=M["air_argon_over_eq19_reading_b"], ga=M["air_argon_over_helium_reading_a"],
    gb=M["air_argon_over_helium_reading_b"], gc=M["air_argon_over_helium_reading_b_clear"],
    sa=M["helium_gap_log_se_reading_a"], sb=M["helium_gap_log_se_reading_b"],
    pa=M["helium_gap_label_share_reading_a"], pb=M["helium_gap_label_share_reading_b"],
    wair=M["wilkinson_air_over_helium_labelled"], war=M["wilkinson_argon_over_helium_labelled"],
    gsq=M["air_argon_over_helium_reading_a_with_square"], ulo=u_lo, uhi=u_hi, win=K["window"],
    udhe=P["U_df_helium"], udair=P["U_df_air"], udar=P["U_df_argon"], nbelow=M["n_helium_below_window"],
    hix=HI_X, nhi=M["n_markers_above_0p24"], hehi=M["helium_over_eq19_above_0p24"], ea=M["helium_gap_as_velocity_error_reading_a"],
    eb=M["helium_gap_as_velocity_error_reading_b"])

fig, ax = plt.subplots(figsize=(6.6, 4.2))
for g, mk, col in (("helium", "^", "tab:red"), ("air", "s", "tab:blue"), ("argon", "o", "tab:green")):
    m = (lab.reading == "B") & (lab.gas == g)
    ax.loglog(u_lab[m], lab.eps_b[m], mk, ms=8, mfc="none", mew=1.4, color=col, label=f"{g} (reading B)")
uu = np.linspace(0.048, 0.092, 50)
ax.loglog(uu, eq19(uu, K, LIQ), "k-", lw=2.0, label="eq. (19)")
ax.set_xticks([0.05, 0.06, 0.07, 0.08, 0.09], ["0.05", "0.06", "0.07", "0.08", "0.09"])
ax.set_xticks([], minor=True)
ax.set_yticks([0.05, 0.06, 0.08, 0.10], ["0.05", "0.06", "0.08", "0.10"])
ax.set_yticks([], minor=True)
ax.set(xlabel=r"$U - U_{df}$  [m/s]", ylabel=r"$\varepsilon_b$  [-]",
       title="helium against air and argon at equal excess velocity")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### 4. The SF₆ markers, by extrapolation
#
# SF₆ is the density extreme, but its markers cannot be compared at equal velocity.
# On this figure SF₆ and the other gases occupy *disjoint* velocity windows: every SF₆
# marker lies at lower excess velocity than every other digitised marker. A
# difference in bias between them is therefore confounded with velocity. If Eq. 19's
# exponent is slightly off at the low end, the SF₆ group will look displaced for a
# reason that has nothing to do with gas density.
#
# What remains is an extrapolation test, and it is the weaker one. Fit a free power
# law to the unlabelled markers, which are helium, air and argon in an unknown mix, and use it
# to predict the SF₆ markers, which are denser than any of them and were not seen by
# the fit. If gas density matters as Wilkinson says it does, SF₆ should sit **above**
# that extrapolation (Wilkinson's rise velocity falls as the gas gets denser), by an
# amount that depends on which light gas the unlabelled markers are. The standard
# error of the comparison has two parts: the uncertainty of the extrapolated line
# (from the fit's covariance, residual scatter taken from the light markers) and the
# scatter of the mean of the SF₆ markers about it, assumed independent and
# log-normal. This statement is measured over extrapolated, not model over measured.
# This standard error is sampling only: it leaves out the error of continuing a
# power law below the fitted range, which the figure cannot measure, and the
# reference mix changes with velocity: every marker above 0.24 m/s reads as helium.

# %%
light = ~is_sf6
slope, icept = M["light_fit_exponent"], M["light_fit_prefactor"]
say(r"""A free power law fitted on <<n_l:d>> unlabelled markers, <<xlo:.4f>> to <<xhi:.4f>> m/s:
$\varepsilon_b = <<a:.4f>>\,(U-U_{df})^{<<p:.3f>>}$, against Eq. (19) here,
$<<a19:.4f>>\,(U-U_{df})^{<<e19:g>>}$.

Extrapolated onto the <<n_s:d>> SF₆ markers (<<slo:.4f>> to <<shi:.4f>> m/s, $\rho_G$ <<rsf6:g>> against
<<rhe:g>> to <<rar:g>> kg/m³) the model-over-measured deviation has bias <<ext_b:pct1>> in
absolute value (the extrapolation lies below the markers) and mean absolute deviation
<<ext_m:pct1>>, the same scatter as the correlation's own <<mad:pct1>>. The SF₆ markers sit
<<exc:pct1>> above the extrapolation (measured over extrapolated, mean of the point ratios);
in logs the mean excess is <<lex:.3f>>, which is <<geo:pct1>> as a ratio (the geometric mean, not
the mean of the point ratios), with a standard error of <<se:.3f>> in logs, so it is
<<z0:.1f>> standard errors from zero.""",
    n_l=M["n_light"], xlo=x[light].min(), xhi=x[light].max(), a=icept, p=slope,
    a19=K["a19"] * P["column_diameter"] ** K["d19"], e19=K["e19"], n_s=M["n_sf6"],
    slo=x[is_sf6].min(), shi=x[is_sf6].max(), rsf6=GAS["SF6"], rhe=GAS["helium"],
    rar=GAS["argon"], ext_b=M["sf6_extrapolation_bias"], ext_m=M["sf6_extrapolation_mean_abs_dev"],
    mad=M["eq19_mean_abs_dev"], exc=M["sf6_excess_over_extrapolation"],
    lex=M["sf6_log_excess"], geo=M["sf6_excess_geometric"], se=M["sf6_log_excess_se"], z0=M["sf6_excess_z_vs_zero"])

# %% [markdown]
# **What Wilkinson requires of the same comparison.** Its holdup at the SF₆ markers,
# relative to the same excess velocity at each candidate light gas, is the number
# the measured excess has to be compared with. The helium-to-SF₆ spread is the
# largest, and it is the right comparison only if every unlabelled marker is
# helium, which they are not.

# %%
say(r"""At the SF₆ markers Wilkinson puts the holdup <<w_ar:pct1>> above argon's, <<w_air:pct1>> above
air's and <<w_he:pct1>> above helium's, so for a mix that does not change with velocity, and a
light-gas curve that stays a power law below <<xlo:.3f>> m/s, it requires an excess of
between <<w_ar:pct1>> and <<w_he:pct1>>. The measured excess (<<exc:pct1>>) lies inside that range:
measured minus Wilkinson, in standard errors, is <<z_he:+.1f>> against helium's value and
<<z_ar:+.1f>> against argon's. Eq. (19) requires zero, and the measured excess is <<z0:.1f>>
standard errors from it. **The SF₆ markers cannot distinguish the two:** they
are consistent with Wilkinson's gas-density dependence, and not inconsistent with
none at all. A mix that changes with velocity, or a curve that bends below the fitted range,
moves what Wilkinson requires by more than the standard error. (At a fixed excess velocity of 0.2 m/s the helium-to-SF₆ spread
Wilkinson predicts is <<gap:pct0>>; no marker of the labelled group sits near that velocity.)""",
    w_ar=M["sf6_wilkinson_excess_over_argon"], w_air=M["sf6_wilkinson_excess_over_air"],
    w_he=M["sf6_wilkinson_excess_over_helium"], exc=M["sf6_excess_over_extrapolation"],
    z_he=M["sf6_excess_z_vs_wilkinson_helium"], z_ar=M["sf6_excess_z_vs_wilkinson_argon"],
    z0=M["sf6_excess_z_vs_zero"], gap=M["wilkinson_predicted_gap_at_0p2"],
    xlo=x[~is_sf6].min())

# %%
assert P["U_max_SF6"] < K["window"]
say(r"""The SF₆ runs stop at <<usf6:g>> m/s superficial velocity (Table 1), below the <<win:g>> m/s from
which Eq. 19 was fitted. So Eq. 19 was not fitted to these markers, a gas-density test on them is
a test at small velocity, and the paper has no run at all denser than argon (<<rar:g>> kg/m³)
inside its own window. The paper rests its statement that gas density has "hardly any influence on
the holdup of the large bubbles" on this figure (p. 2632); its Figure 6 shows the dense phase,
where gas density does matter.""", win=K["window"], usf6=P["U_max_SF6"], rar=GAS["argon"])

# %% [markdown]
# ## What pymrm adds
#
# Nothing, to the correlation itself, and the honest thing is to say so. This is an
# algebraic closure; the page calls no pymrm operator, and no pymrm function at all
# beyond its environment setup. The gallery's value here is not a better solver but
# a quantitative test of what the paper states qualitatively, on data extracted from
# the figure the paper cites for it.
#
# Krishna and Ellenberger write that Wilkinson "predicts an exaggerated influence of
# gas density". This figure does not support that. At equal excess velocity air and
# argon lie on average further above helium than Wilkinson requires, where Eq. 19 requires no
# difference; the SF₆ markers, compared by extrapolation only, are consistent with
# both. What is wrong with Wilkinson here is the level: it overpredicts the
# large-bubble holdup whichever gas the markers are assumed to be, by more than its
# own density dependence spans.

# %%
# Where does Wilkinson's gas-density sensitivity come from? Trace it through.
say(r"""Morton number for tetradecane: $<<mo:tex3>>$.

Wilkinson routes gas density through two exponents, in Eq. 3 and in the excess term of Eq. 4.
The density ratio helium to SF₆ is <<ratio:.1f>>. Raised to the Eq. 3 exponent, $\rho_L/\rho_G$
varies by a factor <<e3:.2f>> from helium to SF₆; raised to the Eq. 4 exponent, by <<e4:.2f>>.
Both are small exponents acting on a large density ratio, and both enter the rise velocity in
the denominator of $\varepsilon_b = (U - U_{\mathrm{trans}})/V_b$, so they survive into the
answer: at an excess velocity of 0.2 m/s Wilkinson's holdup differs by <<gap:pct0>> between
the two gases, against a level error of <<bias:+pct0>> at air.""",
    mo=M["morton_number"], ratio=M["gas_density_ratio_SF6_helium"],
    e3=M["exponent_variation_eq3"], e4=M["exponent_variation_eq4"],
    gap=M["wilkinson_predicted_gap_at_0p2"], bias=M["wilkinson_bias"])

fig, ax = plt.subplots(figsize=(7.0, 4.2))
rho = np.logspace(np.log10(0.1), np.log10(10), 100)
for u, col in zip((0.05, 0.1, 0.2, 0.35), plt.cm.viridis(np.linspace(.15, .85, 4))):
    ax.semilogx(rho, wilkinson(u, rho, K, LIQ) / eq19(u, K, LIQ), color=col, lw=1.8,
                label=f"$U-U_{{df}}$ = {u} m/s")
ax.axhline(1.0, color="k", lw=1.2)
for g, v in GAS.items():
    ax.axvline(v, color="grey", lw=0.8, ls=":")
    ax.text(v, 2.05, g, rotation=90, fontsize=7.5, ha="right", color="grey")
ax.set(xlabel=r"gas density $\rho_G$  [kg/m$^3$]",
       ylabel=r"Wilkinson $\varepsilon_b$ / eq. (19)", ylim=(0.9, 2.2),
       title="the gas-density dependence that eq. (19) leaves out")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# **The honest limits of this page.** The comparison rests on one figure of the
# paper's eleven, so it tests the shape of Eq. 19 in one column and one liquid, and
# it does not test the column-diameter or liquid-property claims at all (those are
# Figures 7 and 9; digitising them is the obvious next step). The test against
# helium rests on eye readings of marker shapes over a narrow range of low excess
# velocity, and the SF₆ test is an extrapolation with a standard error comparable to
# the effect Wilkinson predicts. The digitised set misses many markers of the dense
# band. The scatter
# of the correlation is the experiment's: the digitisation error the data sidecar
# gives accounts for a small fraction of it. And Wilkinson is evaluated at the
# plotted abscissa rather than from its own transition velocity, which is what the
# figure caption prescribes but is not the same as running Wilkinson end to end from
# operating conditions; `F1.3` runs it that way.

# %% [markdown]
# ## Reuse
#
# **To reuse the correlations** copy `eq19`, `reilly_transition`, `wilkinson` with
# `morton`, and the dictionary `K`. They need numpy and nothing else of this page (the
# test below their definition runs them that way). Every argument is in SI: velocities in m/s, gas
# density in kg/m³, and `liq` with `rho_L` in kg/m³, `mu_L` in Pa s, `sigma` in N/m,
# `d_t` in m and Reilly's `B`. The parameters file holds mPa s and mN/m;
# `si_parameters` converts it.

# %%
say(r"""**Where Eq. 19 applies.** The paper recommends Eq. 19 over Wilkinson for the large-bubble holdup, with Reilly's Eq. 8 for the
transition, and on this figure the level supports that. For the total holdup the two do equally well: Table 3 gives an average
relative deviation of <<dt:.2f>> for Eqs. 8, 19 and 20 and <<dw:.2f>> for Wilkinson. The runs are solid-free, near atmospheric pressure. The
range is $U >$ <<win:g>> m/s, dispersion height above 1 m and columns of 0.1 to <<dmax:g>> m, with water, tetradecane and two paraffin
oils (1 to 2.9 mPa s for these four), and dilute polyacrylamide solutions (zero-shear viscosity 50 to 350 mPa s), as liquids (Table 2): that no liquid property is needed was found for these. The authors state it
for gas densities up to <<rsf6:g>> kg/m³, but their SF₆ runs stop at <<usf6:g>> m/s (Table 1), so above
<<win:g>> m/s the data end at argon, <<rar:g>> kg/m³; they write that "The validity of this conclusion
needs to be tested for higher gas densities" (p. 2633). For helium at low excess velocity
expect less: the markers lie <<hb:pct0>> below Eq. 19 here. Below the regime transition there are no
large bubbles to speak of and the correlation has nothing to describe.

**For a concentrated slurry do not use Eq. 19 as it stands.** Krishna et al. (1997, p. 315) write "The fit
constant is to be taken as a2 = 0.268 for low slurry concentrations (εs < 0.10), and for high slurry
concentrations (εs > 0.16) we take a2 = 0.3." The large-bubble closure of `F2.3` (Maretto and
Krishna's slurry bubble column for Fischer-Tropsch) has that larger coefficient and a cap on the
column diameter; at <<d:g>> m Eq. 19 would give <<low:pct0>> less.

**At elevated pressure do not use it as it stands.** Krishna and Sie (2000) multiply the
large-bubble rise velocity by $\sqrt{<<rref:g>>/\rho_G}$, which raises the holdup by a factor
<<fac:.1f>> at <<rp:g>> kg/m³ (`F2.4`). Figure 11 does not show such a factor: its SF₆ markers, at <<rsf6:g>> kg/m³ but near
atmospheric pressure and below <<win:g>> m/s, deviate on average by <<s6:+pct0>> from Eq. 19 as it stands. The closure of `F2.3`, for a
reactor at pressure, has no such factor either. This page cannot decide between the two: at pressure, calculate with and
without the factor.""",
    dt=P["delta_eps_total_this_work"], dw=P["delta_eps_total_wilkinson"], s6=M["sf6_over_eq19"],
    win=K["window"], dmax=P["D_T_max"], rsf6=GAS["SF6"], usf6=P["U_max_SF6"], rar=GAS["argon"], hb=-M["helium_over_eq19_reading_b"],
    d=K["d_big"], low=-M["eq19_vs_f23_prefactor_large_column"], rref=P["f24_rho_G_ref"],
    fac=M["f24_holdup_factor_at_pressure"], rp=P["f24_rho_G"])

# %% [markdown]
# **Careful with $U_{df}$.** Eq. 19 is written in the *measured* dense-phase
# velocity. When predicting rather than correlating you do not have that, and the
# paper's recommendation is to substitute Reilly's $U_{\mathrm{trans}}$, which is
# what its own model curves do. Reilly's Eq. 8 has limits of its own (p. 2630). With
# $B = 3.85$ the paper calls it a very good estimate of the dense-phase voidage for air with
# water and with tetradecane. The velocity is less close: for air in tetradecane Eq. 8 gives
# 0.028 m/s, and the measured $U_{df}$ in Figure 6 is 0.023 m/s. For liquid mixtures such as
# paraffin oil the voidage from Eq. 8 is too low. It was developed on data up to
# $\varepsilon_{\mathrm{trans}} = 0.32$, which it reaches in tetradecane at the density of SF₆.
#
# Give `wilkinson` the excess over Wilkinson's own transition velocity (Eq. 2,
# `wilkinson_transition` in `F1.3`), not over that of `reilly_transition`: for air in
# tetradecane the latter gives a holdup that is 18 % lower at 0.1 m/s and 4 % lower at 0.3 m/s.
#
# **Related pages.** `F2.3` (a reactor model with the slurry form of this closure), `F2.4` (its pressure rule), `F1.3` (Wilkinson's
# correlation end to end, and the abscissa question), `F3.1` (gas–liquid reaction
# regimes), `F1.1` and `F1.2` (other holdup correlations for bubble columns).
#
# **Cite the source, not this page:** Krishna, R. and Ellenberger, J., *Gas holdup
# in bubble column reactors operating in the churn-turbulent flow regime*, AIChE
# Journal **42**(9) 2627–2634 (1996),
# [doi:10.1002/aic.690420923](https://doi.org/10.1002/aic.690420923).

# %%
# Every number of the page is a claim: a value, held to 1e-6 because the arithmetic is
# closed form (the least-squares fit is a 2x2 solve) and identical under the three BLAS
# kernels, or an exact count decided against a threshold with its margin recorded.
RTOL = 1e-6


def register(M, **special):
    """Register every metric of ``M``: a value claim unless ``special`` gives its
    registration; ``name__margin`` entries are the margins of exact claims."""
    for name, v in M.items():
        if name.endswith("__margin"):
            continue
        if name in special:
            special[name](name, v, M.get(name + "__margin"))
        else:
            claims.value(name, v, rtol=RTOL)


register(M,
         n_points=lambda n, v, m: claims.exact(n, v),
         n_sf6=lambda n, v, m: claims.exact(n, v),
         n_light=lambda n, v, m: claims.exact(n, v),
         n_in_window=lambda n, v, m: claims.exact(n, v, margin=m, min_margin=0.01),
         n_below_window=lambda n, v, m: claims.exact(n, v, margin=m, min_margin=0.01),
         n_sf6_outside_window=lambda n, v, m: claims.exact(n, v, margin=m, min_margin=0.01),
         n_helium_below_window=lambda n, v, m: claims.exact(n, v, margin=m, min_margin=0.01),
         n_markers_above_0p24=lambda n, v, m: claims.exact(n, v, margin=m, min_margin=0.01),
         **{f"n_{g}_reading_{t}": lambda n, v, m: claims.exact(n, v)
            for g in ("helium", "air_argon") for t in "ab"})

# The numbers of the bold opening, checked against the claims.
for literal, name in (("63", "n_points"), ("13.8 %", "eq19_mean_abs_dev"), ("64 %", "wilkinson_bias"),
                      ("27 %", "air_argon_over_helium_reading_a"),
                      ("21 %", "air_argon_over_helium_reading_b_clear"),
                      ("11 %", "wilkinson_air_over_helium_labelled"),
                      ("13 %", "wilkinson_argon_over_helium_labelled"), ("-5 %", "sf6_over_eq19")):
    claims.says(literal, name)

# %% [markdown]
# ### The break table
#
# Every number registered above has a row that moves it. Each row mistypes one
# published constant, or one input of the data (a scaled column, a dropped marker, a
# changed label, a changed property), and reruns the whole study; the claims it
# fails are counted. The controls fail nothing.

# %%
BREAK = []


def brk(row, metric, broken):
    """One injected defect: ``broken`` is what claim ``metric`` becomes with it."""
    caught = claims.breaks(row, metric, broken)
    BREAK.append((row, metric, claims[metric], broken, caught))
    return caught


def transposed(name, value):
    return f"{PARAM[name]} {K[name]:g} -> {value:g}", {**K, name: value}, C


def with_par(label, name, value):
    return f"{label} {P[name]:g} -> {value:g}", K, replace(C, par={**P, name: value})


def sf6_marker(i):
    return int(np.flatnonzero(C.sf6)[i])


def light_marker(i):
    return int(np.flatnonzero(~C.sf6)[i])


def without(i):
    keep = np.arange(len(C.x)) != i
    return C.x[keep], C.y[keep], C.sf6[keep]


def relabel_gas(reading, gas_from, gas_to):
    """The first ``gas_from`` marker of a reading called ``gas_to`` instead."""
    L = C.lab.copy()
    i = L.index[(L.reading == reading) & (L.gas == gas_from)][0]
    L.loc[i, "gas"] = gas_to
    return f"reading {reading}: a marker read as {gas_to}, not {gas_from}", K, replace(C, lab=L)


def drop_row(label, i):
    xs_, ys_, fs_ = without(i)
    return f"{label} ({len(C.x)} -> {len(C.x) - 1} points)", K, replace(C, x=xs_, y=ys_, sf6=fs_)


def relabel(i, flag):
    s_ = C.sf6.copy()
    s_[i] = flag
    return f"marker {i} labelled {'SF6' if flag else 'unassigned'} instead of {'unassigned' if flag else 'SF6'}", \
        K, replace(C, sf6=s_)


DEFECTS = [
    transposed("a19", 0.286), transposed("d19", -0.081), transposed("e19", 0.85),
    transposed("window", 0.12),
    transposed("a3", 2.52), transposed("m3", -0.237), transposed("r3", 0.3),
    transposed("a4", 2.0), transposed("e4", 0.577), transposed("m4", 0.077),
    transposed("r4", 0.07),
    transposed("mo_sig", 2), transposed("mo_rho", 2), transposed("mo_g", 1), transposed("mo_mu", -3),
    transposed("g", 9.18),
    transposed("aR", 0.95), transposed("pB", 1.0), transposed("rR", 0.69), transposed("sR", 0.21),
    transposed("vR", 2.48), transposed("vrR", 0.04), transposed("vsR", 0.21),
    transposed("dig_x", 0.05), transposed("dig_y", 0.04),
    with_par("Reilly constant B", "reilly_constant_B", 3.58),
    with_par("column diameter", "column_diameter", 0.19),
    with_par("tetradecane viscosity (mPa s)", "liquid_viscosity", 2.9),
    with_par("surface tension (mN/m)", "surface_tension", 72.0),
    with_par("liquid density", "liquid_density", 673.0),
    with_par("air density", "rho_G_air", 1.2), with_par("helium density", "rho_G_helium", 0.81),
    with_par("argon density", "rho_G_argon", 1.38), with_par("SF6 density", "rho_G_SF6", 7.6),
    with_par("Table 3 Wilkinson eps_b deviation", "delta_eps_b_wilkinson", 1.52),
    with_par("Table 3 replacement eps_b deviation", "delta_eps_b_this_work", 0.61),
    ("abscissa U - U_df scaled by 1.1", K, replace(C, x=C.x * 1.1)),
    ("large-bubble holdup scaled by 1.1", K, replace(C, y=C.y * 1.1)),
    drop_row("an SF6 marker dropped", sf6_marker(0)),
    drop_row("an unlabelled marker dropped", light_marker(0)),
    drop_row("the largest-velocity marker dropped", int(np.argmax(C.x))),
    drop_row("the smallest-velocity marker dropped", int(np.argmin(C.x))),
    relabel_gas("A", "helium", "air or argon"), relabel_gas("B", "helium", "air"),
    relabel_gas("A", "air or argon", "helium"), relabel_gas("B", "argon", "helium"),
    with_par("helium measured U_df, Figure 6(b)", "U_df_helium", 0.03),
    with_par("Table 1 largest SF6 velocity", "U_max_SF6", 0.75),
    transposed("d_big", 0.7), with_par("F2.3 large-column prefactor", "f23_prefactor_large", 0.268),
    with_par("F2.4 gas density", "f24_rho_G", 1.7),
    with_par("F2.4 reference density", "f24_rho_G_ref", 1.92),
    relabel(light_marker(0), True), relabel(sf6_marker(0), False),
]
CONTROLS = [
    ("control: clean rerun", K, C),
    ("control: markers in reverse order", K, replace(C, x=C.x[::-1].copy(), y=C.y[::-1].copy(),
                                                     sf6=C.sf6[::-1].copy())),
]
claims.define_rows([row for row, _, _ in CONTROLS + DEFECTS])
for row, k_, c_ in CONTROLS + DEFECTS:
    for name, value in study(k_, c_).items():
        if not name.endswith("__margin") and name in claims.metrics:
            brk(row, name, value)

# %%
# The break table, after every claim is registered: one line per row, with the claims it fails.
by_row = {}
for r_, m_, clean_, broken_, caught_ in BREAK:
    by_row.setdefault(r_, []).append((m_, caught_))
controls = [r_ for r_ in by_row if r_.startswith("control")]
_bad = [(r_, m_) for r_, m_, c0, b, c_ in BREAK if c_ and r_ in controls]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<66} {'claims failed':>13} of {'reported':>8}")
for r_, ms in by_row.items():
    print(f"{r_[:66]:<66} {sum(c_ for _, c_ in ms):13d} of {len(ms):8d}")
_caught = {m_ for _, m_, _, _, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows ({len(controls)} controls, which fail no claim); "
      f"{len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

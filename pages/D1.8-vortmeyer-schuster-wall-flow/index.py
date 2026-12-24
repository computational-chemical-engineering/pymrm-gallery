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
# title: "Flow near the wall of a packed tube: closed velocity formula, Brinkman equation and measured voidage (Vortmeyer and Schuster 1983)"
# description: "How much of the flow in a narrow packed tube passes within half a particle diameter of the wall: the closed formula of Vortmeyer and Schuster gives 1.5 to 1.9 times the share measured in a bed of spheres 9.3 particle diameters wide, uniform flow gives 0.76 to 0.99 times the measured share (measured and model shares integrated in the same way), and their equation with the measured voidage and fitted viscosities follows the measured profile."
# categories: [sec:D, struct:S3, struct:S10, tier:T1, data:tier4]
# date: 2026-12-24
# ---
#
# # Flow near the wall of a packed tube: closed velocity formula, Brinkman equation and measured voidage (Vortmeyer and Schuster 1983)
#
# **Catalog ID:** `D1.8` · **Structures:** `S3`, `S10` · **Tier:** T1
#
# **Near the wall of a packed tube the packing is loose, and the gas or liquid runs faster there. For spheres in a tube
# 9.3 sphere diameters wide, at Reynolds numbers of 4 to 532, the closed velocity formula of Vortmeyer and Schuster (1983) sends 1.5 to 1.9 times as
# much flow through the outer half sphere diameter as Giese et al. (1998) measured inside the bed (20 to 25 % of the
# total, integrated here from their figure, model shares by the same rule). Uniform flow gives 0.76 to 0.99 times the measured share, because the slow
# ring behind the fast stream at the wall takes back about half or more of the stream's extra flow. Giese et al. found that the equation behind the formula
# describes their profiles, stream and ring, when it is solved with the measured voidage and a viscosity raised to fit
# them. So do not take the wall flow of such a bed from the closed formula: solve the equation, with a voidage measured
# in your own bed and the viscosity that Giese et al. fitted for spheres.**
#
# The share judges the closed formula; it does not judge the equation, the profile does (see Results). The viscosities
# were fitted to these same profiles, so agreement of the fitted equation with them is not a prediction.
# The comparison covers one bed of spheres, one tube ratio and four Reynolds numbers.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D1.8-vortmeyer-schuster-wall-flow"  # equals the page directory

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
import re
import time
from dataclasses import dataclass, replace
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, find_roots, observed_orders

import model as M
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code: fills ``<<name:format>>`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Spheres cannot pack against a flat wall as they pack against each other. The voidage is 1 at the wall, falls to a
# minimum about half a particle diameter away and then oscillates. A fluid takes the easy way, so part of the
# flow runs along the wall. Vortmeyer and Schuster name tubes of 4 to 10 particle diameters as those of chemical reactors (p. 1694);
# there the outer half particle diameter is a fifth to nearly half of the cross-section.
#
# Vortmeyer and Schuster (1983) computed such profiles from the Brinkman equation extended with the Ergun drag
# law, for a smooth averaged voidage curve, and condensed them into a closed formula that needs only the Reynolds
# number and the tube ratio. They also express the wall flow as a percentage, the "bypass-flow": the calculated flow near the
# wall in excess of the mean velocity (p. 1694; Figs. 10 and 11, p. 1695), largest near $D/d_p=10$. Giese, Rottschäfer and Vortmeyer (1998) later measured the profiles inside a bed with laser
# Doppler velocimetry in a liquid with the refractive index of the glass, measured the voidage as well, and
# fitted an effective viscosity.
#
# The question here: **how much of the flow runs within half a particle diameter of the wall**, by the formula, by the
# equation and by the measurement?

# %% [markdown]
# ## The published model
#
# **The equation** (Vortmeyer and Schuster, Eq. 2, p. 1692; Giese et al., Eq. 4, p. 486), for the superficial velocity
# $w(r)$ in a tube of radius $R$:
#
# $$\frac{\partial p}{\partial x} = -f_1 w - f_2 w^2 + \frac{\eta_{eff}}{r}\frac{\partial}{\partial r}
#   \left(r\frac{\partial w}{\partial r}\right), \qquad
#   f_1 = 150\frac{(1-\varepsilon)^2}{\varepsilon^3}\frac{\eta}{d_p^2}, \qquad
#   f_2 = 1.75\frac{1-\varepsilon}{\varepsilon^3}\frac{\rho}{d_p},$$
#
# with $w(R)=0$, $\partial w/\partial r=0$ on the axis and a given mean velocity $\bar w$. Vortmeyer and Schuster use the viscosity
# of the fluid, $\eta_{eff}=\eta$; Giese et al. fit $\eta_{eff}$. With $u=w/\bar w$, $z=(R-r)/d_p$, $m=\eta_{eff}/\eta$,
# $Re_p=\bar w\rho d_p/\eta$ and $\varrho=r/d_p$ the page solves
#
# $$-\frac{m}{\varrho}\frac{d}{d\varrho}\left(\varrho\frac{du}{d\varrho}\right) + 150\frac{(1-\varepsilon)^2}{\varepsilon^3}u
#   + 1.75\,Re_p\frac{1-\varepsilon}{\varepsilon^3}u|u| = G, \qquad \bar u = 1 .$$
#
# The pressure gradient group $G=-(dp/dx)\,d_p^2/(\eta\bar w)$ is not given: it is one more unknown, fixed by the mean
# velocity (structure `S10`).
#
# **The closed formula** (p. 1696, Eqs. 16 to 20, for tubes wider than $5\,d_p$):
#
# $$u = \beta\left[1-e^{az}(1-nz)\right], \qquad a=\frac{4n}{4-n}, \qquad
#   n = -1803 + 201.62\,s - 3737\,s^{1/2} + 5399\,s^{1/3}, \quad s=\ln Re_p+4$$
#
# for $1\le Re_p\le 1000$. Vortmeyer and Schuster judge the formula against their own solution of the equation (Fig. 16, p. 1697), not against a
# measurement. The factor $\beta$ sets the mean to 1; the page takes it from the exact integral over the tube. The form is credited to
# Tien (p. 1696).
#
# **Voidage curves** (V stands for Vortmeyer and Schuster).
#
# | name on this page | curve | source |
# |---|---|---|
# | V's averaged voidage | $\varepsilon=\varepsilon_0[1+C\exp(1-2z)]$, $\varepsilon_0=0.4$ | Vortmeyer and Schuster, Eq. 6, p. 1693; $C$ is not printed |
# | measured voidage | monotone cubic (pchip) through points of Fig. 2a, constant beyond the last | Giese et al., p. 486, DIGITISED |
# | de Klerk | $2.14z^2-2.53z+1$ up to $z=0.637$; beyond it $\varepsilon_b+0.29e^{-0.6z}\cos[2.3\pi(z-0.16)]+0.15e^{-0.9z}$ | de Klerk (2003), Eq. 3, p. 2028 |
#
# **Misprints that matter for a reader who uses the paper** (Vortmeyer and Schuster): Eqs. 3 and 4 (p. 1692) both define
# $f_2$, and Eq. 4 has the units of $f_2$ with the factor 175, where the viscous Ergun factor belongs; the page uses the factors printed by
# Giese et al. (Eq. 2, p. 485). Eq. 18b (p. 1696) prints a multiplication sign before 5399; with a plus sign it nearly meets Eq. 18a at $Re_p=1$ and Eq. 18c at
# $Re_p=1000$ (values below). Eq. 23 for $\beta$ (p. 1696) holds only with $-a$ and $-n$ in place of $a$ and $n$. In Giese et al. the caption of Fig. 7
# (p. 489) exchanges the panels (a) and (c).

# %% [markdown]
# ## Parameters and assumptions
#
# - **Bed:** glass spheres of 8.6 mm in a tube of 80 mm, $D/d_p=9.3$ (Giese et al., pp. 484 and 485).
# - **Effective viscosities** printed in the panels of Fig. 3 (p. 487): $m$ = 2.0, 2.5, 3.1 and 13.0 at $Re_p$ = 4, 77, 103 and 532. "The unknown
#   effective viscosity" is "obtained by fitting theory and experiment" (p. 486). How a fit was judged is not stated in the paper.
# - **CHOSEN:** $C=0.33$, near the values that the drawn curves of Vortmeyer and Schuster give (below); $\varepsilon_b$ of de
#   Klerk such that its two branches meet; the range $z<0.6$ in which the maximum near the wall is sought.
# - **Assumptions of the model:** developed flow, axial symmetry, a drag law that holds locally up to the wall. Giese et al. warn that the
#   Ergun equation "should be applied only to bed porosities of" 0.5 (p. 487); about the first $0.2\,d_p$ from the wall lies outside that range.
# - The equation contains the fluid only through $Re_p$, so air and liquid at equal $Re_p$ have the same $u(z)$. Vortmeyer and
#   Schuster give their formula for 293 K (heading of section 5, p. 1696).

# %%
D_BED = 9.3                                            # D/d_p, Giese et al. p. 485
FITTED = ((4, 2.0), (77, 2.5), (103, 3.1), (532, 13.0))  # (Re_p, eta_eff/eta), Giese et al. Fig. 3, p. 487
FITTED4 = ((6, 2.1), (64, 2.4), (185, 2.6), (430, 5.0))   # the same for the deformed spheres, Fig. 4
RES = tuple(r for r, _ in FITTED)
EPS_B = M.deklerk_continuous_eps_b()                   # CHOSEN: the branches of de Klerk's Eq. 3 meet
_s1 = 4.0                                              # ln Re_p + 4 at Re_p = 1
print(f"n at Re_p 1: Eq. 18a {112.5 - 26.31 + 10.97 - 0.1804:.2f}, Eq. 18b with a plus sign {M.formula_n(1):.2f}, "
      f"as printed {-1803 + 201.62 * _s1 - 3737 * _s1**0.5 * 5399 * _s1**(1 / 3):.2g}")
print(f"n at Re_p 1000: Eq. 18b with a plus sign {M.formula_n(1000):.2f}, Eq. 18c 27")
print(f"eps_b for which de Klerk's branches meet: {EPS_B:.6f}")

# %% [markdown]
# ## The data
#
# All points are DIGITISED from figures; none of the papers prints a table of velocities. The velocity markers of Figs. 3 and 4 and the porosity
# markers of Fig. 2a are measurements; the other sets are curves calculated or drawn by the authors. The Fig. 2a set used in the model
# (`giese1998-fig2a-porosity.csv`) mixes both: its points between the wall and $0.38\,d_p$ and at 0.75 and $0.85\,d_p$ are markers, those at the
# wall, at the extremes of the curve ($0.54\,d_p$ and $0.99\,d_p$) and beyond $1\,d_p$ are read from the drawn line.

# %%
NAMES = ("giese1998-fig2a-porosity.csv", "giese1998-fig3-near-wall.csv", "giese1998-fig7c-peaks.csv",
         "vs1983-velocity-peaks.csv", "vs1983-porosity-curves.csv", "giese1998-fig4-near-wall.csv",
         "giese1998-fig2b-porosity.csv", "giese1998-fig2a-markers.csv")
DATA = {name: load_data(name, page=PAGE) for name in NAMES}
for name in NAMES:
    meta = load_meta(name, page=PAGE)
    print(f"{name}: {len(DATA[name])} rows, {meta['title']}\n    error {meta['acquisition']['estimated_error']}")
print("\n" + cite_data(load_meta(NAMES[1], page=PAGE)))
FIG2A = DATA[NAMES[0]][["wall_distance_over_dp", "porosity"]].to_numpy().T
MARKERS = {}
for _r in RES:
    _d = DATA[NAMES[1]].query("Re_p == @_r")
    MARKERS[_r] = tuple(_d[c].to_numpy() for c in ("wall_distance_over_dp", "v_over_vbar", "section"))
MARKERS4 = {r_: tuple(g_[c].to_numpy() for c in ("wall_distance_over_dp", "v_over_vbar")) + (None,)
            for r_, g_ in DATA["giese1998-fig4-near-wall.csv"].groupby("Re_p")}
FIG2B = DATA["giese1998-fig2b-porosity.csv"][["wall_distance_over_dp", "porosity"]].to_numpy().T
_m = DATA["giese1998-fig2a-markers.csv"][["wall_distance_over_dp", "porosity"]].to_numpy().T
FIG2A_MARKERS = np.array([np.append(0.0, _m[0]), np.append(1.0, _m[1])])   # the markers, voidage 1 at the wall

# %% [markdown]
# **Share of the flow from the markers.** One CHOSEN rule for all four runs: take both cross-sections together,
# average points closer than $0.012\,d_p$, set negative distances to 0, add the no-slip point (0, 0) in place of a marker at zero distance, join
# the points by straight lines, and integrate $u\,(R-r)$ from the wall to $0.5\,d_p$ (constant beyond the last point). A model is
# sampled at the same points and integrated in the same way, so a ratio compares like with like. The shares printed for the models in the table of the Results are exact
# integrals, so they do not divide to the ratios. Giese et al. report that the flow rates
# obtained by integrating their profiles were a few per cent, 2 to 5, below the metered ones (p. 485).

# %% [markdown]
# ## PyMRM implementation
#
# `WallFlow` in `model.py` holds the cell-centred velocity on faces $z_i=a\sinh(bi/n)/\sinh(b)$ that crowd at the wall
# (first cell $4\times10^{-4}d_p$ at 800 cells), with one face on the kink of de Klerk's curve. `construct_grad` and
# `construct_div` with `nu=1` (tube) are assembled once. The velocities and $G$ go into one `newton` call with the exact Jacobian, a
# sparse matrix bordered by one row (mean velocity) and one column ($G$). Values on this page are extrapolated from 400 and 800
# cells; the needed viscosities are found on 400 cells.

# %%
@dataclass(frozen=True)
class Case:
    """Inputs of the studies; a break row changes one of them."""

    d_ratio: float = D_BED
    fitted: tuple = FITTED
    phys: M.Physics = M.Physics()
    fig4: tuple = FITTED4
    bed4: tuple = ("table2b",)                # Fig. 2b, deformed spheres
    axis_offset: float = 0.08                 # distance of the drawn curve of Fig. 4c from the axis, d_p
    markers_bed: tuple = ("markers2a", 0.0)       # the markers of Fig. 2a alone
    uniform_u: float = 1.0                    # velocity of uniform flow over its mean
    eps_b_other: float = 0.40                 # another eps_b for de Klerk's curve
    eq8: tuple = (2.0, 3.5e-3)                # Giese et al., Eq. 8, spheres
    wall1_c: float = 1.5 / np.e               # C that gives V's averaged voidage 1 at the wall
    v_curve: tuple = ("averaged", 0.33)       # V's averaged voidage
    bed: tuple = ("table", 0.0, 0.0, None)    # Fig. 2a: shift, offset, wall voidage
    klerk: tuple = ("deklerk", EPS_B)
    n_factor: float = 1.0                     # on the coefficient n of the closed formula
    wall_point: bool = True                   # no-slip point in the marker rule
    marker_offset: float = 0.04               # reading error of the wall distance, d_p
    bed_error: float = 0.03                   # reading error of Fig. 2a, voidage and d_p
    rival_k: float = 12.0                     # decay of the steeper exponential
    low_wall: float = 0.8                     # reduced wall voidage
    drawn_dp: float = 8.0                     # mm, particle diameter of V's Fig. 8
    fit_decay: float = 2.0                    # decay in the fit of C
    grid_power: float = 1.0                   # cells used = 200 (n/200)**grid_power in the order study


def voidage(spec):
    """Voidage curve from a hashable description."""
    kind, *p = spec
    if kind == "table":
        return M.table(*FIG2A, *p)
    if kind == "table2b":
        return M.table(*FIG2B)
    if kind == "markers2a":
        return M.table(*FIG2A_MARKERS, *p)
    if kind == "uniform":
        return M.Voidage(lambda z: p[0] + 0 * z)
    return {"averaged": M.averaged, "deklerk": M.deklerk, "exponential": M.exponential}[kind](*p)


@lru_cache(maxsize=None)
def flow(spec, d_ratio, n, phys=M.Physics()):
    return M.WallFlow(d_ratio, voidage(spec), n, phys)


@lru_cache(maxsize=None)
def solve(spec, re, m, n=800, d_ratio=D_BED, phys=M.Physics()):
    return flow(spec, d_ratio, n, phys).solve(re, m)


def exact(spec, re, m, c, d_ratio=None):
    """Share within d_p/2, near-wall maximum, G and position of the maximum, extrapolated."""
    def at(n):
        p = solve(spec, re, m, n, d_ratio or c.d_ratio, c.phys)
        z, u = p.peak()
        return p.share(), u, p.G, z
    return M.richardson(at)


def from_markers(re, c, u=None, move=0.0, section=None, data=None):
    """Share by the marker rule, of the markers or of a model ``u(z)`` sampled there."""
    z, v, s = data or MARKERS[re]
    if section is not None:
        z, v = z[s == section], v[s == section]
    z = np.maximum(z + move, 0.0)
    return M.marker_share(z, v if u is None else u(z), c.d_ratio / 2, wall_point=c.wall_point)


def ratio(spec, re, m, c, move=0.0, data=None):
    """Share of the equation over the measured share, both by the marker rule."""
    top = M.richardson(lambda n: from_markers(
        re, c, solve(spec, re, m, n, c.d_ratio, c.phys).u, move, data=data))
    return float(top) / from_markers(re, c, move=move, data=data)


# %% [markdown]
# **Check values first.** Every function is held to a table of 61 values computed with other code before any
# result is shown. The rows of the closed formula and of the drag law guard the transcription only, and the profile rows come from finite volumes too, on another grid
# and without pymrm. The independent routes are the closed forms of the limits (Validation).

# %%
def check_table(c):
    """Every row of ``check_values.csv`` by the page's functions."""
    v = {}
    for re_, m in c.fitted:
        f = M.ClosedFormula(re_, c.d_ratio, c.n_factor)
        v[f"formula_n_Re{re_}"], v[f"formula_share_Re{re_}"] = f.n, f.share()
        for tag, spec, visc in (("V", c.v_curve, 1.0), ("F2a", c.bed, 1.0),
                                ("F2a_fit", c.bed, m), ("K_fit", c.klerk, m)):
            q = exact(spec, re_, visc, c)
            v[f"{tag}_share_Re{re_}"], v[f"{tag}_max_Re{re_}"], v[f"{tag}_G_Re{re_}"] = q[:3]
    v["dK_eps_b_continuous"] = EPS_B
    v["dK_mean_eps_D9.3"] = M.richardson(lambda n: flow(c.klerk, c.d_ratio, n, c.phys).mean_voidage())
    v["empty_tube_G"] = limit_G(1.0, 1.0, c)
    v["uniform_eps0.4_Re0_m2.5_G"] = limit_G(0.4, 2.5, c)
    core = flow(("uniform", 0.4), c.d_ratio, 400, c.phys)
    v["ergun_core_eps0.4_Re100_G"] = core.k1[0] + 100 * core.k2[0]
    return v


def limit_G(eps, m, c):
    """G at Re = 0 in a bed of constant voidage, extrapolated."""
    return float(M.richardson(lambda n: solve(("uniform", eps), 0.0, m, n, c.d_ratio, c.phys).G))


BASE = Case()
CHECK = check_table(BASE)
DEV = assert_check_values(CHECK, page=PAGE)
RTOL = load_data("check_values.csv", page=PAGE).set_index("name")["rtol"]
VALUE = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
NIT = max(solve(s, r, m, n).nit for r, m in FITTED for n in (400, 800)
          for s in (BASE.bed, BASE.klerk))
print(f"largest number of newton steps in the fitted cases: {NIT}")

# %% [markdown]
# ## Results
#
# ### Share of the flow within half a particle diameter of the wall

# %%
def bed_mean_exponential(c):
    """Exponential voidage with decay ``rival_k``, wall voidage 0.8 and the bed mean of Fig. 2a."""
    f = flow(c.bed, c.d_ratio, 800)
    w = float(f.volume @ np.exp(-c.rival_k * f.z))
    return ("exponential", (f.mean_voidage() - 0.8 * w) / (1 - w), 0.8, c.rival_k)


def flat(c):
    """Uniform flow as a velocity function."""
    return lambda z: c.uniform_u * np.ones_like(z)


def shares(c):
    """The table of the page: exact shares and ratios to the markers, and their extremes."""
    t = {"markers": [], "formula": [], "formula_ratio": [], "formula_peak": []}
    cases = (("V", c.v_curve, False), ("bed", c.bed, False), ("bed_fit", c.bed, True),
             ("K", c.klerk, False), ("K_fit", c.klerk, True))
    for re_, m in c.fitted:
        f = M.ClosedFormula(re_, c.d_ratio, c.n_factor)
        t["markers"].append(from_markers(re_, c))
        t["formula"].append(f.share())
        t["formula_ratio"].append(from_markers(re_, c, f.u) / from_markers(re_, c))
        t["formula_peak"].append(float(f.u(0.25)))       # its maximum lies at 1/n - 1/a = 1/4
        for tag, spec, fit in cases:
            visc = m if fit else 1.0
            q = exact(spec, re_, visc, c)
            t.setdefault(tag, []).append(q[0])
            t.setdefault(tag + "_peak", []).append(q[1])
            t.setdefault(tag + "_z", []).append(q[3])
            t.setdefault(tag + "_ratio", []).append(ratio(spec, re_, visc, c))
    d = {}
    for key, name in (("markers", "share_markers"), ("formula", "share_formula"),
                      ("formula_ratio", "n1_formula_ratio"), ("V_ratio", "v_ratio"),
                      ("bed_ratio", "bed_fluid_ratio"), ("bed_fit_ratio", "n2_bed_fitted_ratio"),
                      ("K_ratio", "deklerk_fluid_ratio"), ("K_fit_ratio", "deklerk_fitted_ratio")):
        d[name + "_min"], d[name + "_max"] = min(t[key]), max(t[key])
    area = 1 - ((c.d_ratio / 2 - 0.5) / (c.d_ratio / 2))**2    # exact share of uniform flow
    over = [q * s / e for key in ("formula", "V", "bed", "bed_fit", "K", "K_fit")
            for q, s, e in zip(t[key + "_ratio"], t["markers"], t[key])]      # marker rule over exact integral
    over += [from_markers(r, c, flat(c)) / (c.uniform_u * area) for r, _ in c.fitted]
    d["rule_deficit_min"], d["rule_deficit_max"] = 1 - max(over), 1 - min(over)
    d["hold_77_532"] = max(t["bed_fit_z"][1:]) / min(t["bed_fit_z"][1:])
    return d, t


SH, TAB = shares(BASE)


def reading(c):
    """Every row of the table with the reading errors: markers moved, and for the measured voidage its errors."""
    d = {}
    k, e = c.marker_offset, c.bed_error
    shifted = [("table", s_, o_, None) for s_, o_ in ((0.0, -e), (0.0, e), (-e, 0.0), (e, 0.0))]
    for tag, spec, fit in (("uniform", None, False), ("V", c.v_curve, False), ("bed", c.bed, False),
                           ("bed_fit", c.bed, True), ("K", c.klerk, False), ("K_fit", c.klerk, True)):
        out = []
        for re_, m in c.fitted:
            visc = m if fit else 1.0
            for move in (-k, k):
                if spec is None:
                    out.append(from_markers(re_, c, flat(c), move) / from_markers(re_, c, move=move))
                else:
                    out.append(ratio(spec, re_, visc, c, move))
            if tag.startswith("bed"):
                out += [ratio(sp, re_, visc, c) for sp in shifted]
        d[f"reading_{tag}_min"], d[f"reading_{tag}_max"] = min(out), max(out)
    return d


def profiles(c):
    """Rms difference of u from the markers, each run moved by at most ``marker_offset``; uniform flow."""
    err = {"equation": [], "uniform": [], "formula": []}
    area = 1 - ((c.d_ratio / 2 - 0.5) / (c.d_ratio / 2))**2
    t = {"uniform_ratio": [], "uniform": [], "unmoved": []}
    rival, half = bed_mean_exponential(c), []
    err["rival"] = []
    for re_, m in c.fitted:
        z, v, _ = MARKERS[re_]
        model = {"equation": solve(c.bed, re_, m, 800, c.d_ratio, c.phys).u, "uniform": flat(c),
                 "formula": M.ClosedFormula(re_, c.d_ratio, c.n_factor).u,
                 "rival": solve(rival, re_, m, 800, c.d_ratio, c.phys).u}
        half.append(float(model["rival"](np.array([0.5]))[0]))
        for name, u in model.items():
            err[name].append(min(float(np.sqrt(np.mean((u(np.maximum(z + k, 0)) - v)**2)))
                                 for k in np.linspace(-c.marker_offset, c.marker_offset, 81)))
        rms = {name: [float(np.sqrt(np.mean((u(np.maximum(z + k, 0)) - v)**2))) for k in (0.0, -0.01, 0.01)]
               for name, u in model.items()}
        t["unmoved"].append(rms["equation"])
        t["uniform"].append(rms["uniform"][0])
        t["uniform_ratio"].append(from_markers(re_, c, flat(c)) / from_markers(re_, c))
    d = {"share_uniform": c.uniform_u * area}
    for name, e in err.items():
        d[f"rms_{name}_min"], d[f"rms_{name}_max"] = min(e), max(e)
    d["uniform_ratio_min"], d["uniform_ratio_max"] = min(t["uniform_ratio"]), max(t["uniform_ratio"])
    d["rival_u_half_min"], d["rival_u_half_max"] = min(half), max(half)
    d["rms_equation_unmoved_max"] = max(x[0] for x in t["unmoved"])
    d["rms_equation_532_moved"] = min(t["unmoved"][-1][1:])          # moved by 0.01 d_p
    return d, t


def figure4(c):
    """The deformed spheres of Fig. 4 by the same marker rule."""
    d, uni = {}, []
    for re_, m in c.fig4:
        data = MARKERS4[re_]
        uni.append(from_markers(re_, c, flat(c), data=data) / from_markers(re_, c, data=data))
        u = M.ClosedFormula(re_, c.d_ratio, c.n_factor).u
        for suffix, move in (("", 0.0), ("_shifted", -c.axis_offset)):
            if suffix and re_ != 185:
                continue
            meas = from_markers(re_, c, move=move, data=data)
            d[f"fig4_share_Re{re_}{suffix}"] = meas
            d[f"fig4_formula_Re{re_}{suffix}"] = from_markers(re_, c, u, move, data=data) / meas
            d[f"fig4_eq_Re{re_}{suffix}"] = ratio(c.bed4, re_, m, c, move, data)
    d["fig4_uniform_min"], d["fig4_uniform_max"] = min(uni), max(uni)
    return d


def gain(c):
    """Another eps_b, the markers of Fig. 2a alone, mean voidages and the closed formula against de Klerk's route."""
    d = {}
    other = [ratio(("deklerk", c.eps_b_other), r, m, c) for r, m in c.fitted]
    kfit = [ratio(c.klerk, r, m, c) for r, m in c.fitted]
    d["deklerk_other_ratio_min"], d["deklerk_other_ratio_max"] = min(other), max(other)
    d["deklerk_other_drop_min"] = min(x - y for x, y in zip(kfit, other))
    d["deklerk_other_drop_max"] = max(x - y for x, y in zip(kfit, other))
    mk = [ratio(c.markers_bed, r, m, c) for r, m in c.fitted]
    d["bed_markers_ratio_min"], d["bed_markers_ratio_max"] = min(mk), max(mk)
    moved = [ratio((c.markers_bed[0], k) + c.markers_bed[2:], r, m, c) for k in (-0.02, 0.02) for r, m in c.fitted]
    d["bed_markers_moved_min"], d["bed_markers_moved_max"] = min(moved), max(moved)
    d["mean_voidage_V"] = float(flow(c.v_curve, c.d_ratio, 800, c.phys).mean_voidage())
    d["mean_voidage_bed"] = float(flow(c.bed, c.d_ratio, 800, c.phys).mean_voidage())
    d["deklerk_eps_b"], d["deklerk_eps_b_other"] = c.klerk[1], c.eps_b_other

    def over_route(curve, re_, dd):
        """Exact share of the closed formula over that of the equation with de Klerk's curve and Eq. 8."""
        m = c.eq8[0] * np.exp(c.eq8[1] * re_)
        return M.ClosedFormula(re_, dd, c.n_factor).share() / float(exact(curve, re_, m, c, dd)[0])

    for tag, curve in (("", c.klerk), ("_other", ("deklerk", c.eps_b_other))):
        tubes = (5.0, 7.5, 9.3, 12.0, 15.0, 20.0)
        out = [over_route(curve, re_, dd) for dd in tubes for re_ in (100, 200, 300, 400, 532)]
        low = [over_route(curve, 4, dd) for dd in tubes]
        d[f"gain{tag}_ratio_min"], d[f"gain{tag}_ratio_max"] = min(out), max(out)
        d[f"gain{tag}_Re4_min"], d[f"gain{tag}_Re4_max"] = min(low), max(low)
    return d


RD = reading(BASE)
PR, PT = profiles(BASE)
F4 = figure4(BASE)
GA = gain(BASE)
head = ("| share within $d_p/2$, models by exact integral (in brackets: ratio to the markers, both by the marker rule) | "
        + " | ".join(f"$Re_p$ {r}" for r in RES) + " | marker-rule ratio with the reading errors |")
lines = [head, "|---|" + "---|" * (len(RES) + 1),
         "| **measured, markers of Fig. 3, by the marker rule** | " + " | ".join(f"**{s:.3f}**" for s in TAB["markers"]) + " | |",
         f"| uniform flow | " + " | ".join(f"{PR['share_uniform']:.3f} ({q:.2f})" for q in PT["uniform_ratio"])
         + f" | {RD['reading_uniform_min']:.2f} to {RD['reading_uniform_max']:.2f} |"]
for label, key in (("closed formula", "formula"), ("equation, V's averaged voidage, viscosity of the fluid", "V"),
                   ("equation, measured voidage, viscosity of the fluid", "bed"),
                   ("equation, measured voidage, fitted viscosity", "bed_fit"),
                   ("equation, de Klerk's voidage, viscosity of the fluid", "K"),
                   ("equation, de Klerk's voidage, fitted viscosity", "K_fit")):
    if key == "formula":
        _o = [from_markers(r, BASE, M.ClosedFormula(r, D_BED).u, k) / from_markers(r, BASE, move=k)
              for r in RES for k in (-BASE.marker_offset, BASE.marker_offset)]
        span = [min(_o), max(_o)]
    else:
        span = [RD[f"reading_{key}_min"], RD[f"reading_{key}_max"]]
    lines.append(f"| {label} | " + " | ".join(f"{s:.3f} ({q:.2f})" for s, q in zip(TAB[key], TAB[key + "_ratio"]))
                 + " | " + f"{span[0]:.2f} to {span[1]:.2f}" + " |")
display(Markdown("\n".join(lines)))
say("""For the curves of the table the marker rule gives <<a:.0%>> to <<b:.0%>> less than the exact integral.""",
    a=SH["rule_deficit_min"], b=SH["rule_deficit_max"])
# %%
fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.0))
zz = np.linspace(0, 2.0, 801)
STYLE = ((BASE.v_curve, "V's averaged voidage", "#1f77b4", "--"), (BASE.bed, "measured voidage", "#d62728", "-"),
         (BASE.klerk, "de Klerk", "#7f7f7f", ":"))
for spec, label, col, ls in STYLE:
    ax[0].plot(zz, voidage(spec)(zz), ls, color=col, label=label)
_near = FIG2A[0] <= 2
ax[0].plot(FIG2A[0][_near], FIG2A[1][_near], "s", mfc="none", color="#d62728", ms=4, label="points of Fig. 2a")
ax[0].set(xlabel="wall distance $z = (R-r)/d_p$", ylabel="voidage", title="Voidage curves", ylim=(0, 1.02))
ax[0].legend(fontsize=7.5)
for a_, (re_, m) in zip(ax[1:], (FITTED[0], FITTED[-1])):
    a_.plot(zz, M.ClosedFormula(re_, D_BED).u(zz), "k-.", label="closed formula")
    a_.plot(zz, solve(BASE.v_curve, re_, 1.0).u(zz), "--", color="#1f77b4", label="V's averaged voidage, $m=1$")
    a_.plot(zz, solve(BASE.bed, re_, 1.0).u(zz), color="#ff9896", lw=1, label="measured voidage, $m=1$")
    a_.plot(zz, solve(BASE.bed, re_, m).u(zz), color="#d62728", label=f"measured voidage, $m={m:g}$")
    for sec, mk in (("o", "o"), ("s", "s")):
        z_, v_, s_ = MARKERS[re_]
        a_.plot(z_[s_ == sec], v_[s_ == sec], mk, color="k", mfc="none", ms=5,
                label=f"measured, section {1 if sec == 'o' else 2}")
    a_.axvspan(0, 0.5, color="0.92", zorder=0)
    a_.set(xlabel="wall distance $z$", ylabel="$u = w/\\bar w$", title=f"$Re_p = {re_}$", xlim=(0, 2), ylim=(0, 4.5))
ax[1].legend(fontsize=7.5)
fig.suptitle("Velocity near the wall, $D/d_p = 9.3$; grey: the outer half particle diameter (markers digitised up to $0.5\\,d_p$)", fontsize=10)
fig.tight_layout()
plt.show()

# %%
_top = [max(MARKERS[r][1]) for r in RES]
say("""**Closed formula.** At the marker points it gives <<a:.2f>> to <<b:.2f>> times the measured share. The height of its maximum is
not the main difference: <<p0:.2f>> to <<p1:.2f>> against highest markers of <<q0:.2f>> to <<q1:.2f>>. Its peak is wide: a smooth
averaged voidage has no dense ring at $0.5\\,d_p$, and the velocity stays high there, while the markers fall below <<w:.1f>>.

**Uniform flow** ($u=1$ everywhere) gives <<ua:.2f>> to <<ub:.2f>> times the measured share by the same rule: the slow ring behind the fast stream
at the wall takes back about half or more of the stream's extra flow. The share therefore judges the closed formula but not the equation.
The profile does: the rms difference of $u$ from the <<k0:d>> to <<k1:d>> markers next to the wall (to about $0.5\\,d_p$), each run moved by at most
$0.04\\,d_p$ (the best move for each model), is <<ea:.2f>> to <<eb:.2f>> for the equation with the measured voidage and fitted viscosities,
<<ec:.2f>> to <<ed:.2f>> for uniform flow and <<ee:.2f>> to <<ef:.2f>> for the closed formula. Without the move the equation gives <<eu:.2f>> at
$Re_p$ 532, worse than uniform flow there (<<uu:.2f>>), because a marker sits at zero distance; a move of $0.01\\,d_p$ reverses this (<<em:.2f>>).

**Equation, one change at a time.** All ratios here are to the measured share, both by the marker rule. V's averaged voidage with the viscosity of the fluid gives <<c:.2f>> to <<d:.2f>> times the
measured share, close to the closed formula. Only the voidage changed to the measured one: <<e:.2f>> to
<<f:.2f>> (this also lowers the mean voidage of the bed from <<mv:.2f>> to <<mb:.2f>>). Only the viscosity changed to the fitted one: <<g:.2f>> to <<h:.2f>>. With de Klerk's correlation, which needs only the voidage far from the
wall (here <<dk:.3f>>, where its branches meet), and the fitted viscosities: <<i:.2f>> to <<j:.2f>>; with <<eo:.2f>> there: <<oa:.2f>> to <<ob:.2f>>.

**The voidage curve alone is not enough at high Reynolds number.** With de Klerk's correlation (<<dk:.3f>> far from the wall) and the viscosity of the fluid the ratio at $Re_p$ 532 is <<kk:.2f>> by the same rule, no better than the <<ff:.2f>>
of the closed formula. With the measured voidage it is <<bb:.2f>>.

Vortmeyer and Schuster show the direction themselves: with an oscillating voidage, which they call "more realistic", their flow has a minimum
at $d_p/2$ and a higher core velocity (Figs. 17 and 18, p. 1697). Neither their paper nor that of Giese et al. compares the averaged voidage or the
closed formula with a profile measured inside a bed. The nearest are Figs. 2, 12 and 20 of Vortmeyer and Schuster (pp. 1692, 1695 and 1698), which set
a calculated curve against a profile measured above a bed (Fig. 2: Price's, behind a honeycomb, which they call the best approximation of the flow
inside the bed, p. 1691); in Figs. 2 and 12 the calculated curve is the higher one next to the wall.""",
    a=SH["n1_formula_ratio_min"], b=SH["n1_formula_ratio_max"], p0=min(TAB["formula_peak"]), p1=max(TAB["formula_peak"]),
    q0=min(_top), q1=max(_top), w=np.ceil(10 * max(MARKERS[r][1][MARKERS[r][0] > 0.45].max() for r in RES)) / 10,
    c=SH["v_ratio_min"], d=SH["v_ratio_max"], e=SH["bed_fluid_ratio_min"], f=SH["bed_fluid_ratio_max"],
    g=SH["n2_bed_fitted_ratio_min"], h=SH["n2_bed_fitted_ratio_max"], i=SH["deklerk_fitted_ratio_min"], j=SH["deklerk_fitted_ratio_max"],
    kk=TAB["K_ratio"][-1], ff=TAB["formula_ratio"][-1], bb=TAB["bed_ratio"][-1], ua=PR["uniform_ratio_min"], ub=PR["uniform_ratio_max"],
    k0=min(len(MARKERS[r][0]) for r in RES), k1=max(len(MARKERS[r][0]) for r in RES), eu=PR["rms_equation_unmoved_max"],
    uu=PT["uniform"][-1], em=PR["rms_equation_532_moved"], ea=PR["rms_equation_min"], eb=PR["rms_equation_max"],
    ec=PR["rms_uniform_min"], ed=PR["rms_uniform_max"], ee=PR["rms_formula_min"], ef=PR["rms_formula_max"],
    mv=GA["mean_voidage_V"], mb=GA["mean_voidage_bed"], eo=GA["deklerk_eps_b_other"],
    oa=GA["deklerk_other_ratio_min"], ob=GA["deklerk_other_ratio_max"], dk=GA["deklerk_eps_b"])

# %% [markdown]
# ### Can a viscosity repair the averaged voidage?
#
# The viscosity that makes the equation give exactly the measured share, both by the marker rule, for both voidage curves:

# %%
def needed(c, n=400):
    """Viscosity that reproduces the measured share, over the fitted one; and the peak it leaves."""
    out = {"V": [], "bed": [], "peak": []}
    for re_, m in c.fitted:
        target = from_markers(re_, c)
        for tag, spec in (("V", c.v_curve), ("bed", c.bed)):
            f = flow(spec, c.d_ratio, n, c.phys)
            r = find_roots(lambda s: from_markers(re_, c, f.solve(re_, np.exp(s)).u) - target,
                           np.log(0.1), np.log(3000.0), n_scan=12, xtol=1e-6)
            if len(r["roots"]) != 1 or r["failed"]:
                raise RuntimeError(f"needed viscosity at Re {re_}: {r['message']}")
            out[tag].append(float(np.exp(r["roots"][0])) / m)
            if tag == "V":
                p = f.solve(re_, np.exp(r["roots"][0]))
                out["peak"].append(float(p.u(np.linspace(0, 1.5, 3001)).max()))
    return {"n3_needed_V_min": min(out["V"]), "needed_V_max": max(out["V"]),
            "n3_needed_bed_max": max(out["bed"]), "needed_V_peak_min": min(out["peak"]),
            "needed_V_peak_max": max(out["peak"])}, out


NE, NEED = needed(BASE)
print(f"{'needed over fitted viscosity':<32}" + "".join(f"Re_p {r:<8}" for r in RES))
for _k, _l in (("V", "V's averaged voidage"), ("bed", "measured voidage")):
    print(f"{_l:<32}" + "".join(f"{x:<13.2f}" for x in NEED[_k]))
say("""With V's averaged voidage the viscosity would have to be <<a:.0f>> to <<b:.0f>> times the fitted one. That flattens the
profile: its highest velocity within $1.5\\,d_p$ of the wall is then <<p:.2f>> to <<q:.2f>> times the mean, against markers of <<r:.2f>>
to <<s:.2f>>. With the measured voidage at most <<c:.1f>> times the fitted viscosity is enough.""",
    a=NE["n3_needed_V_min"], b=NE["needed_V_max"], p=NE["needed_V_peak_min"], q=NE["needed_V_peak_max"], r=min(_top), s=max(_top),
    c=np.ceil(10 * NE["n3_needed_bed_max"]) / 10)


# %% [markdown]
# ### How far the comparison can be trusted

# %%
def trust(c):
    """Sensitivity of the ratios to the readings, a rival voidage and another drag law."""
    d, t = {}, {}
    sec = [[from_markers(r, c, section=s) for s in "os"] for r in RES]
    t["sections"] = sec
    d["section_spread"] = max(abs(a - b) / (a + b) for a, b in sec)
    o = [from_markers(r, c, M.ClosedFormula(r, c.d_ratio, c.n_factor).u, k) / from_markers(r, c, move=k)
         for r in RES for k in (-c.marker_offset, c.marker_offset)]
    d["formula_offset_min"], d["formula_offset_max"] = min(o), max(o)
    e = c.bed_error
    v = [ratio(("table", s, o_, None), r, m, c) for r, m in c.fitted
         for s, o_ in ((0.0, -e), (0.0, e), (-e, 0.0), (e, 0.0))]
    d["bed_error_min"], d["bed_error_max"] = min(v), max(v)
    t["rival"] = [ratio(bed_mean_exponential(c), r, m, c) for r, m in c.fitted]
    d["rival_worst"] = max(abs(x - 1) for x in t["rival"])
    re_, m = c.fitted[-1]
    low = ("table", 0.0, 0.0, c.low_wall)
    t["low"] = float(exact(low, re_, 1.0, c)[0]), float(exact(c.bed, re_, m, c)[0])
    d["low_wall_share_ratio"] = t["low"][0] / t["low"][1]
    mol = replace(c, phys=replace(c.phys, law="molerus"))
    t["molerus"] = [ratio(c.bed, r, m, mol) for r, m in c.fitted]
    d["molerus_ratio_max"] = max(t["molerus"])
    return d, t


TR, TT = trust(BASE)
_low, _one = ([ratio(("averaged", c_), r, 1.0, BASE) for r in RES] for c_ in (0.309, 1.5 / np.e))
_jump = M.marker_share(*MARKERS[532][:2], D_BED / 2, keep_wall_marker=True)
say("""- **The markers.** The two cross-sections, integrated apart, differ from their mean by up to <<a:.0%>>. The wall distances carry an
  error of 0.03 to $0.04\\,d_p$; moving all markers by $0.04\\,d_p$ either way puts the ratio of the closed formula between <<b:.2f>> and <<c:.2f>>, of uniform flow between <<ba:.2f>> and <<bc:.2f>>. At $Re_p$ 532 one marker sits at zero distance; kept as
  a jump instead of replaced by the no-slip point it raises the measured share from <<j0:.3f>> to <<j1:.3f>>.
- **All reading errors.** The last column of the table above applies the reading errors, one at a time, to every row; with them the closed formula
  gives <<b:.2f>> to <<c:.2f>> and the equation with the measured voidage and fitted viscosities <<f:.2f>> to <<g:.2f>> times the measured share.
- **Which points of Fig. 2a.** With the markers of Fig. 2a alone (voidage 1 at the wall, no point from the drawn line) the equation with
  the fitted viscosities gives <<mm:.2f>> to <<mn:.2f>> times the measured share, and <<ma:.2f>> to <<mb:.2f>> when these markers are moved by their
  reading error of $0.02\\,d_p$. The first minimum is <<e_line:.2f>> on the drawn line and <<e_mark:.2f>> at the lowest marker.
- **The constant C.** V's averaged voidage with $C=0.309$, the lowest value from their drawn curves (below), gives ratios to the measured share of <<k0:.2f>> to <<k1:.2f>> with the viscosity
  of the fluid. Their text has the voidage reach 1 at the wall (p. 1693), which needs $C=0.552$; the ratios are then <<k2:.2f>> to <<k3:.2f>>.
- **The fitted viscosities** come from the same profiles. The agreement shows what the equation can describe, not what it predicts.
- **One bed of spheres, one tube ratio, up to $0.5\\,d_p$.** Giese et al. also measured deformed spheres in the same tube (Fig. 4, p. 487). By the same
  marker rule the closed formula gives <<v6:.2f>>, <<v64:.2f>>, <<v185:.2f>> and <<v430:.2f>> times the measured share there at $Re_p$ 6, 64, 185 and 430: too much in
  three runs of four. With their voidage (Fig. 2b, drawn line) and fitted viscosities the equation gives <<w6:.2f>>, <<w64:.2f>>, <<w185:.2f>> and <<w430:.2f>>. The drawn
  curve of the run at 185 (Fig. 4c) starts about <<off:.2f>> $d_p$ away from the axis; with that taken off, the two ratios there are <<vs:.2f>> and <<ws:.2f>>.
  The measured shares there are <<sa:.2f>> to <<sb:.2f>>; uniform flow gives <<ya:.2f>> to <<yb:.2f>> times them by the same rule,
  against <<ua:.2f>> to <<ub:.2f>> in the bed of spheres.
- **The share does not single out the oscillating voidage.** An exponential six times as steep as V's averaged voidage (decay 12 instead of 2, wall
  voidage 0.8, the mean voidage of the bed kept) gives ratios to the measured share of <<r0:.2f>>, <<r1:.2f>>, <<r2:.2f>> and <<r3:.2f>> with the fitted viscosities. By the share, what fails is V's averaged voidage, not every smooth curve;
  but this smooth curve has no deep slow ring at $0.5\\,d_p$ (its velocity there is <<h0:.2f>> to <<h1:.2f>> times the mean, while the markers beyond $0.45\\,d_p$
  lie below <<w:.1f>>), and its profile is not close: the rms difference, taken as above, is <<q0:.2f>> to <<q1:.2f>>, against <<ea:.2f>> to <<eb:.2f>> with the measured voidage.
- **The share does not fix the viscosity.** At $Re_p$ 532 a wall voidage of 0.8 with the viscosity of the fluid gives a share of <<l0:.3f>> (exact integral); a wall voidage of 1 with 13 times
  that viscosity gives <<l1:.3f>>. Giese et al. found the same trade: the voidage "in the immediate vicinity of the wall has a strong influence on" the
  effective viscosity, with best fits at 4, 8 and 13 for wall voidages of 0.8, 0.9 and 1 (p. 488).
- **Drag law.** With the law of Molerus (Giese et al., Eq. 3), which they call valid up to a voidage of 0.7 (p. 488), and the same viscosities the ratios to the measured share, by the same rule, are
  <<m0:.2f>>, <<m1:.2f>>, <<m2:.2f>> and <<m3:.2f>>.""",
    a=TR["section_spread"], b=TR["formula_offset_min"], c=TR["formula_offset_max"], ba=RD["reading_uniform_min"], bc=RD["reading_uniform_max"],
    f=RD["reading_bed_fit_min"], g=RD["reading_bed_fit_max"], mm=GA["bed_markers_ratio_min"], mn=GA["bed_markers_ratio_max"], ma=GA["bed_markers_moved_min"], mb=GA["bed_markers_moved_max"],
    h0=PR["rival_u_half_min"], h1=PR["rival_u_half_max"], q0=PR["rms_rival_min"], q1=PR["rms_rival_max"],
    ea=PR["rms_equation_min"], eb=PR["rms_equation_max"], w=np.ceil(10 * max(MARKERS[r][1][MARKERS[r][0] > 0.45].max() for r in RES)) / 10,
    e_line=FIG2A[1][FIG2A[0] < 0.75].min(), e_mark=FIG2A_MARKERS[1][FIG2A_MARKERS[0] < 0.75].min(), off=BASE.axis_offset,
    **{f"v{r}": F4[f"fig4_formula_Re{r}"] for r, _ in FITTED4}, **{f"w{r}": F4[f"fig4_eq_Re{r}"] for r, _ in FITTED4},
    sa=F4["fig4_share_Re430"], sb=F4["fig4_share_Re185"], ya=F4["fig4_uniform_min"], yb=F4["fig4_uniform_max"],
    ua=PR["uniform_ratio_min"], ub=PR["uniform_ratio_max"], vs=F4["fig4_formula_Re185_shifted"], ws=F4["fig4_eq_Re185_shifted"], j0=TAB["markers"][-1], j1=_jump,
    k0=min(_low), k1=max(_low), k2=min(_one), k3=max(_one),
    l0=TT["low"][0], l1=TT["low"][1],
    **{f"r{i}": x for i, x in enumerate(TT["rival"])}, **{f"m{i}": x for i, x in enumerate(TT["molerus"])})


# %% [markdown]
# ### Where the maximum lies
#
# Vortmeyer and Schuster found the maximum "at about $d_p/4$" in their numerical profiles (p. 1694) and fitted the two
# constants of the closed formula to such profiles (p. 1696). The formula has it at exactly $1/n-1/a=1/4$ for every $n$, so at every Reynolds number.

# %%
def maximum(c):
    """C from the drawn voidage curves, and the maximum drawn in Fig. 8 against the solution."""
    d, t = {}, {"C": [], "drawn": [], "solved": []}
    por = DATA["vs1983-porosity-curves.csv"]
    for _, g in por.groupby("figure"):
        x = np.exp(1 - c.fit_decay * g["wall_distance_over_dp"].to_numpy())
        slope, eps0 = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), g["porosity"].to_numpy(), rcond=None)[0]
        t["C"].append(slope / eps0)
    d["fitted_C_min"], d["fitted_C_max"] = min(t["C"]), max(t["C"])
    for row in DATA["vs1983-velocity-peaks.csv"].itertuples():
        t["drawn"].append(row.peak_distance_over_dp * row.dp_mm / (c.drawn_dp if row.figure == 8 else row.dp_mm))
        t["solved"].append(float(exact(c.v_curve, row.Re_p, 1.0, c, float(row.D_over_dp))[3]))
    for row in DATA["vs1983-velocity-peaks.csv"].itertuples():
        z1 = exact(("averaged", c.wall1_c), row.Re_p, 1.0, c, float(row.D_over_dp))[3]
        d[f"wall1_z_fig{row.figure}_Re{row.Re_p}"] = float(z1)
    d["n4_drawn_gap"] = max(abs(x - 0.25) for x in t["drawn"][:3])        # the three curves of Fig. 8
    d["n4_solved_max"], d["solved_z_min"] = max(t["solved"]), min(t["solved"])
    return d, t


MX, MT = maximum(BASE)
for _row, _z in zip(DATA["vs1983-velocity-peaks.csv"].itertuples(), MT["solved"]):
    print(f"Fig. {_row.figure}, D/d_p {_row.D_over_dp}, Re_p {_row.Re_p:>3}: drawn at {_row.peak_distance_over_dp:.3f} d_p, "
          f"solved here at {_z:.3f} d_p")
say("""The converged solution of the same equation, with V's averaged voidage, puts it nearer to the wall as the Reynolds number rises. The
constant is $C=0.33$; the drawn voidage curves of Figs. 5, 6 and 17 give <<a:.3f>> to <<b:.3f>> beyond $0.25\\,d_p$; nearer to the wall the averaged curve
of Fig. 17 rises to 1, while Eq. 6 with this $C$ ends at <<e0:.2f>>. With $C=<<cw:.3f>>$, so a voidage of 1 at the wall, the four maxima lie at <<y0:.3f>>,
<<y1:.3f>>, <<y2:.3f>> and <<y3:.3f>> $d_p$: at $Re_p$ 1 the choice of $C$ makes most of the difference, at 100 little of it. The three maxima drawn in Fig. 8 lie within
0.01 of $d_p/4$ (the reading error is 0.02); the one of Fig. 16 is drawn at <<f:.3f>>. The cause of the rest is not established: the interval width of their variational solution is not stated in the paper.
They computed Fig. 8 up to $Re_p$ 100 and write that beyond it "there are no more considerable changes in the dimensionless flow profiles" (p. 1694); in the tube
of 9.3 $d_p$ the maximum solved here still moves, from <<v0:.3f>> $d_p$ at $Re_p$ 103 to <<v1:.3f>> $d_p$ at 532.

With the measured voidage and the fitted viscosities the maximum lies at <<z0:.3f>>, <<z1:.3f>>, <<z2:.3f>> and <<z3:.3f>> $d_p$: from 77 to 532 the fitted
viscosity rises with $Re_p$ (<<mr:.1f>> times for <<rr:.1f>> times the Reynolds number), which keeps it in place; between 4 and 77 it does not rise in this way. Giese et al. report no such rise for cylinders and rings (p. 489).
Their markers, about 0.12 $d_p$ apart in one cross-section, are too coarse to test the position.""",
    a=MX["fitted_C_min"], b=MX["fitted_C_max"], f=MT["drawn"][-1], e0=0.4 * (1 + BASE.v_curve[1] * np.e), cw=BASE.wall1_c,
    **{f"y{i}": MX[f"wall1_z_fig{r.figure}_Re{r.Re_p}"] for i, r in enumerate(DATA["vs1983-velocity-peaks.csv"].itertuples())},
    mr=FITTED[-1][1] / FITTED[1][1], rr=FITTED[-1][0] / FITTED[1][0], v0=TAB["V_z"][2], v1=TAB["V_z"][3], **{f"z{i}": x for i, x in enumerate(TAB["bed_fit_z"])})


# %% [markdown]
# ## Validation
#
# 1. **Limits with a closed form.** An empty tube ($\varepsilon=1$) has $G=8m/a^2$ with $a=D/(2d_p)$; a bed of constant voidage at $Re_p=0$ has a
#    solution in Bessel functions. Neither uses the grid.
# 2. **Grid.** Orders from successive differences on 200 to 1600 cells (self-convergence) for $G$ and the share in two cases, and orders against the
#    exact $G$ in the two limits.
# 3. **Giese et al., Fig. 7c.** Three curves they calculated at $Re_p$ 532 with viscosity ratios of 3, 13 and 30.
# 4. **Force balance.** Pressure force = wall shear + drag. It holds by construction in finite volumes, so it is an identity and only
#    guards the post-processing.

# %%
GRID_CASES = (("de Klerk, Re_p 532, m 13, D/d_p 9.3", ("deklerk", EPS_B), 532, 13.0, D_BED),
              ("V's averaged voidage, Re_p 100, m 1, D/d_p 5", ("averaged", 0.33), 100, 1.0, 5.0))
LADDER = (200, 400, 800, 1600)


def validate(c):
    d, t = {}, {"self": [], "exact": [], "limits": []}
    for label, spec, re_, m, dd in GRID_CASES:
        def q(n):
            n = round(LADDER[0] * (n / LADDER[0])**c.grid_power)
            p = solve(spec, re_, m, n, dd, c.phys)
            return np.array([p.G, p.share()])
        for j, name in enumerate(("G", "share")):
            r = observed_orders(lambda n: float(q(n)[j]), LADDER)
            t["self"].append((label, name, [float(x) for x in r["orders"]]))
    orders = [x for _, _, o in t["self"] for x in o]
    d["n5_order_min"], d["n5_order_max"] = min(orders), max(orders)
    a = c.d_ratio
    for name, eps, m, ref in (("empty tube", 1.0, 1.0, M.empty_tube_G(a)),
                              ("constant voidage 0.4, Re_p 0, m 2.5", 0.4, 2.5, M.uniform_bed_G(a, 0.4, 2.5))):
        err = [abs(solve(("uniform", eps), 0.0, m, n, a, c.phys).G / ref - 1) for n in LADDER]
        t["exact"].append((name, [float(np.log2(x / y)) for x, y in zip(err[:-1], err[1:])]))
        t["limits"].append(abs(limit_G(eps, m, c) / ref - 1))
    d["n5_empty_tube_gap"], d["n5_bessel_gap"] = t["limits"]
    return d, t


def figure7(c):
    f7 = DATA["giese1998-fig7c-peaks.csv"]
    mine = [float(exact(c.bed, 532, float(m), c)[1]) for m in f7["eta_eff_over_eta"]]
    r = [x / y for x, y in zip(mine, f7["peak_v_over_vbar"])]
    return {"fig7c_ratio_min": min(r), "fig7c_ratio_max": max(r)}, mine


def identities(c, inertial=None):
    p = solve(c.bed, 532, 13.0, 800, c.d_ratio, c.phys)
    f = flow(c.bed, c.d_ratio, 400, c.phys)
    x = np.append(1 + 0.3 * np.cos(np.arange(f.n)), 0.7)
    jac = check_jacobian(lambda y: f.system(y, 532, 13.0, 1e4), x)["max_rel_error"]
    return {"force_balance": abs(p.force_gap(inertial)), "jacobian_gap": float(jac)}


VA, VT = validate(BASE)
F7, F7_MINE = figure7(BASE)
ID = identities(BASE)
print("orders from successive differences, " + " to ".join(str(n) for n in (LADDER[0], LADDER[-1])) + " cells")
for label, name, o in VT["self"]:
    print(f"  {label:<46} {name:<6}" + "  ".join(f"{x:.3f}" for x in o))
print("orders of G against the closed form")
for label, o in VT["exact"]:
    print(f"  {label:<46} G     " + "  ".join(f"{x:.3f}" for x in o))
print("extrapolated G against the closed form: below 1e-6 in both limits "
      f"(here {VT['limits'][0]:.1e} and {VT['limits'][1]:.1e})")
print(f"force balance: gap below 1e-8 of the pressure force (here {ID['force_balance']:.1e}); "
      f"Jacobian against differences: below 1e-6 (here {ID['jacobian_gap']:.1e})")
_f7 = DATA["giese1998-fig7c-peaks.csv"]
for m_, drawn, mine_ in zip(_f7["eta_eff_over_eta"], _f7["peak_v_over_vbar"], F7_MINE):
    print(f"Fig. 7c, m {m_:>2}: maximum drawn {drawn:.2f}, computed {mine_:.2f}, ratio {mine_ / drawn:.3f}")
say("""The maxima computed from the digitised voidage are <<a:.3f>> to <<b:.3f>> times the drawn ones; the reading error of the drawn
heights, 0.05, is 1 to 3 %. The voidage table, with its own reading error, is the other input read from a figure. The cause of the remaining difference was not tested.""",
    a=F7["fig7c_ratio_min"], b=F7["fig7c_ratio_max"])

# %% [markdown]
# ### Claims and break rows
#
# Every number the page states is registered with the rule that checks it. **The thresholds were set with planning values known**, so they guard the
# page against change; they were not predictions. Each break row injects one defect or a competing input and shows which claims fail.

# %%
def check_worst(c):
    v = check_table(c)
    return {"check_values_worst": max(abs(v[k] / VALUE[k] - 1) / RTOL[k] for k in VALUE.index)}


STUDIES = {"reading": reading, "profiles": lambda c: profiles(c)[0], "fig4": figure4, "gain": gain,
           "shares": lambda c: shares(c)[0], "needed": lambda c: needed(c)[0], "trust": lambda c: trust(c)[0],
           "maximum": lambda c: maximum(c)[0], "validate": lambda c: validate(c)[0],
           "figure7": lambda c: figure7(c)[0], "identities": identities, "check": check_worst}
VALUES = {**SH, **NE, **TR, **MX, **VA, **F7, **ID, **RD, **PR, **F4, **GA, **check_worst(BASE)}
for _name in ("hold_77_532", "deklerk_fluid_ratio_min", "molerus_ratio_max", "bed_error_min", "bed_error_max",
              "fig4_share_Re6", "fig4_share_Re64", "fig4_share_Re185_shifted"):
    del VALUES[_name]                                   # nothing on the page states them
CHOSEN = {"basis": "chosen", "note": "threshold set with the planning values known"}
BOUNDS = {
    "n1_formula_ratio_min": dict(min=1.3, **CHOSEN),
    "n2_bed_fitted_ratio_min": dict(min=0.8, **CHOSEN), "n2_bed_fitted_ratio_max": dict(max=1.25, **CHOSEN),
    "n3_needed_V_min": dict(min=8.0, **CHOSEN), "n3_needed_bed_max": dict(max=5.0, **CHOSEN),
    "n4_drawn_gap": dict(max=0.01, **CHOSEN), "n4_solved_max": dict(max=0.20, **CHOSEN),
    "n5_order_min": dict(min=1.9, basis="theory"), "n5_order_max": dict(max=2.1, basis="theory"),
    "n5_empty_tube_gap": dict(max=1e-6, basis="theory"), "n5_bessel_gap": dict(max=1e-6, basis="theory"),
    "force_balance": dict(max=1e-8, basis="identity"), "jacobian_gap": dict(max=1e-6, basis="tolerance"),
    "check_values_worst": dict(max=1.0, **CHOSEN),
}
RTOLS = {"fig7c_ratio_min": 0.02, "fig7c_ratio_max": 0.02, "low_wall_share_ratio": 0.02}
for name, x in VALUES.items():
    if name in BOUNDS:
        claims.bound(name, x, **BOUNDS[name])
    else:
        claims.value(name, x, rtol=RTOLS.get(name, 0.02))
for literal, name in (("20 %", "share_markers_min"),
                      ("25 %", "share_markers_max"), ("1.5", "n1_formula_ratio_min"), ("1.9", "n1_formula_ratio_max"),
                      ("20 %", "share_uniform")):
    claims.says(literal, name)

# %%
_fluid = tuple((r, 1.0) for r in RES)
SENS = " (sensitivity)"
ROWS = [
    ("closed formula: coefficient n 20 % low", replace(BASE, n_factor=0.8), ("shares", "trust", "profiles", "fig4", "gain")),
    ("closed formula: coefficient n halved", replace(BASE, n_factor=0.5), ("shares", "profiles", "fig4", "gain")),
    ("marker rule without the no-slip point", replace(BASE, wall_point=False), ("shares", "trust", "fig4")),
    ("de Klerk's eps_b 0.40 instead of the value where the branches meet", replace(BASE, klerk=("deklerk", 0.40)),
     ("shares", "gain")),
    ("measured voidage replaced by V's averaged one", replace(BASE, bed=("averaged", 0.33)),
     ("shares", "figure7", "reading", "gain", "profiles")),
    ("voidage curves exchanged", replace(BASE, bed=BASE.v_curve, v_curve=BASE.bed), ("needed", "gain")),
    ("ten times the fitted viscosities", replace(BASE, fitted=tuple((r, 10 * m) for r, m in FITTED)),
     ("shares", "reading", "profiles", "gain")),
    ("ten times the fitted viscosities of Fig. 4", replace(BASE, fig4=tuple((r, 10 * m) for r, m in FITTED4)), ("fig4",)),
    ("Fig. 2b replaced by V's averaged voidage", replace(BASE, bed4=("averaged", 0.33)), ("fig4",)),
    ("axis offset of Fig. 4c 0.16 instead of 0.08" + SENS, replace(BASE, axis_offset=0.16), ("fig4",)),
    ("uniform flow 30 % too slow", replace(BASE, uniform_u=0.7), ("profiles", "reading", "fig4")),
    ("profile comparison in a tube 4 d_p wide instead of 9.3", replace(BASE, d_ratio=4.0), ("profiles",)),
    ("markers-only table replaced by the markers and line", replace(BASE, markers_bed=BASE.bed), ("gain",)),
    ("eps_b of de Klerk 0.45 instead of 0.40" + SENS, replace(BASE, eps_b_other=0.45), ("gain",)),
    ("Eq. 8 with b of the deformed spheres, 2.0e-3" + SENS, replace(BASE, eq8=(2.0, 2.0e-3)), ("gain",)),
    ("wall voidage 0.9 instead of 1 for C" + SENS, replace(BASE, wall1_c=1.25 / np.e), ("maximum",)),
    ("viscosity of the fluid instead of the fitted ones", replace(BASE, fitted=_fluid), ("shares", "trust", "reading")),
    ("fitted viscosity 5 instead of 13 at Re_p 532", replace(BASE, fitted=FITTED[:3] + ((532, 5.0),)), ("shares",)),
    ("V's averaged voidage reaches 1 at the wall" + SENS, replace(BASE, v_curve=("averaged", 1.5 / np.e)),
     ("shares", "needed", "maximum", "reading", "gain")),
    ("needed viscosities in a tube 4 d_p wide instead of 9.3", replace(BASE, d_ratio=4.0), ("needed",)),
    ("marker offset 0.08 instead of 0.04" + SENS, replace(BASE, marker_offset=0.08), ("trust", "reading", "profiles")),
    ("reading error of the voidage 0.06 instead of 0.03" + SENS, replace(BASE, bed_error=0.06), ("trust", "reading")),
    ("exponential with V's decay instead of the steep one" + SENS, replace(BASE, rival_k=2.0), ("trust", "profiles")),
    ("wall voidage 0.6 instead of 0.8" + SENS, replace(BASE, low_wall=0.6), ("trust",)),
    ("distances of Fig. 8 divided by 9 mm instead of 8 mm", replace(BASE, drawn_dp=9.0), ("maximum",)),
    ("C fitted with decay 3 instead of 2" + SENS, replace(BASE, fit_decay=3.0), ("maximum",)),
    ("inertial constant 2.5 instead of 1.75", replace(BASE, phys=M.Physics(inertial=2.5)),
     ("shares", "maximum", "figure7", "profiles")),
    ("inertial constant 1.76 instead of 1.75", replace(BASE, phys=M.Physics(inertial=1.76)), ("check",)),
    ("slab instead of a tube (nu 0)", replace(BASE, phys=M.Physics(nu=0)), ("validate",)),
    ("voidage read at the cell face", replace(BASE, phys=M.Physics(face_voidage=True)), ("validate",)),
    ("ladder refined by 2.3 per level but taken as 2", replace(BASE, grid_power=1.2), ("validate",)),
    ("Jacobian of the quadratic drag without its factor 2", replace(BASE, phys=M.Physics(jac_factor=1.0)), ("identities",)),
]
FORCE_ROW = "force balance: drag with 1.76, solution with 1.75"
claims.define_rows([r for r, _, _ in ROWS] + [FORCE_ROW])
BREAK = []
for row, c, parts in ROWS:
    for part in parts:
        if part == "identities":        # the drag derivative enters the check only, no solve
            f_ = flow(c.bed, c.d_ratio, 400, c.phys)
            x_ = np.append(1 + 0.3 * np.cos(np.arange(f_.n)), 0.7)
            got = {"jacobian_gap": float(check_jacobian(lambda y: f_.system(y, 532, 13.0, 1e4), x_)["max_rel_error"])}
        else:
            got = STUDIES[part](c)
        for name, x in got.items():
            if name not in claims.metrics:
                continue
            BREAK.append((row, name, x, claims.breaks(row, name, x)))
_x = identities(BASE, inertial=1.76)["force_balance"]
BREAK.append((FORCE_ROW, "force_balance", _x, claims.breaks(FORCE_ROW, "force_balance", _x)))

print(f"{'defect or competing input':<58} fails  examples (claim: value with the defect)")
for r_ in [r for r, _, _ in ROWS] + [FORCE_ROW]:
    hit = [(n_, x_) for q_, n_, x_, bad in BREAK if q_ == r_ and bad]
    print(f"{r_:<58} {len(hit):5d}  " + "; ".join(f"{n_}: {x_:.4g}" for n_, x_ in hit[:3]))
_caught = {n_ for _, n_, _, bad in BREAK if bad}
print(f"\n{len(ROWS) + 1} rows; {len(_caught)} of {len(claims.metrics)} claims fail in at least one; "
      f"open: {', '.join(sorted(set(claims.metrics) - _caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What pymrm adds
#
# Little to the physics: the equation, the formula, the voidage curves and the viscosities are those of the three papers. pymrm supplies the
# gradient and divergence operators for a tube on a graded grid, `newton` for the velocities and the pressure gradient in one system, and the
# checks (`find_roots`, `observed_orders`, `check_jacobian`). The page adds the comparison of the closed formula with the profiles measured inside the bed, as the share of the flow near the wall
# and as an rms difference.

# %% [markdown]
# ## Reuse
#
# - **Another tube with equal spheres:** `WallFlow(d_ratio, deklerk(eps_b)).solve(re, m)` returns the profile: `.u(z)`, `.share(z0)`, `.peak()` and `.G`.
#   `eps_b` is the voidage of your bed far from the wall; de Klerk warns that the result depends on it (p. 2028). The value of this page,
#   `deklerk_continuous_eps_b()`, only makes the two branches of the curve meet; the example below shows what another value does in the bed of this page.
#   A measured voidage is better: `table(z, eps)` with points from the wall (z = 0) on.
# - **Viscosity:** for spheres Giese et al. print $m = 2.0\exp(3.5\times10^{-3}Re_p)$ (Eq. 8, p. 488), a fit to four points between $Re_p$ 4 and 532;
#   do not extrapolate it. It was fitted in their bed of 8.6 mm glass spheres in an 80 mm tube, with the Ergun law and a wall voidage of 1. They print 1.6 for cylinders and 1.0 for Raschig rings at every
#   Reynolds number (Figs. 5 and 6), and with the law of Molerus 17 instead of 13 at 532. Solve with $m=1$ as well: the example below shows how much
#   depends on it.
# - **Limit of the drag law:** Giese et al. warn that the Ergun equation holds for voidages up to about 0.5 (p. 487). The zone next to the wall lies outside.
#   Compare with `Physics(law="molerus")`.
# - **Not for:** the temperature profile, pressure drop or tubes narrower than $5\,d_p$; none was compared with data here.
# - **Related pages:** `A1.1` (Ergun equation and wall corrections for the whole pressure drop), `A3.14` (wall heat transfer coefficient with
#   plug flow), `D1.1` (fixed-bed reactor models with plug flow; it covers `D1.5`).

# %%
say("""In the bed of this page the route with `deklerk_continuous_eps_b()` (<<e0:.3f>>) gives <<a:.1f>> to <<b:.1f>> times the measured share;
$\\varepsilon_b$ = <<e1:.2f>> instead lowers the ratios by <<c:.1f>> to <<d:.1f>>, to <<oa:.2f>> to <<ob:.2f>>, about those with the measured voidage (all to the markers, both by the marker rule).
The measured voidage of this bed averages <<eb:.2f>> over whole waves (1.42 to 4.10 $d_p$): use the $\\varepsilon_b$ of your own bed. For $D/d_p$ 5 to 20 the closed formula gives <<g:.2f>> to <<h:.2f>> times the share of this route at $Re_p$ 100 to 532 and
<<p:.1f>> to <<q:.1f>> times at $Re_p$ 4 with $\\varepsilon_b$ = <<e0:.3f>>; with <<e1:.2f>> it gives <<r:.2f>> to <<t:.2f>> and <<u:.1f>> to <<v:.1f>> times (both exact integrals, Eq. 8 viscosity).""",
    eb=float(np.mean(voidage(BASE.bed)(np.linspace(1.42, 4.10, 2001)))), e0=EPS_B, a=SH["deklerk_fitted_ratio_min"], b=SH["deklerk_fitted_ratio_max"], e1=BASE.eps_b_other,
    c=GA["deklerk_other_drop_min"], d=GA["deklerk_other_drop_max"], g=GA["gain_ratio_min"], h=GA["gain_ratio_max"], p=GA["gain_Re4_min"], q=GA["gain_Re4_max"],
    oa=GA["deklerk_other_ratio_min"], ob=GA["deklerk_other_ratio_max"], r=GA["gain_other_ratio_min"], t=GA["gain_other_ratio_max"],
    u=GA["gain_other_Re4_min"], v=GA["gain_other_Re4_max"])

# %%
# Example: a tube of 6 particle diameters, de Klerk's voidage, no data to compare with
for re_ in (50, 300):
    tube = M.WallFlow(6.0, M.deklerk(EPS_B))
    m_ = 2.0 * np.exp(3.5e-3 * re_)
    print(f"D/d_p 6, Re_p {re_:>3}: share within d_p/2 {tube.solve(re_).share():.3f} (m 1), "
          f"{tube.solve(re_, m_).share():.3f} (m {m_:.1f}), closed formula {M.ClosedFormula(re_, 6.0).share():.3f} (exact integrals)")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Martin and Nilles (1993): how well a radial profile fixes the wall coefficient of a packed tube"
# description: "In a developed profile with a known constant wall flux and a known wall temperature the radial conductivity follows from the slope and the wall coefficient from the intercept of one straight line. With equal noise at every sensor that sets when each is the less certain one, and the sums of squares and standard deviations printed in the paper's figures are recomputed from the digitised points."
# categories: [sec:A, struct:S6, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Martin and Nilles (1993): how well a radial profile fixes the wall coefficient of a packed tube
#
# **Catalog ID:** `A3.14` · **Structures:** `S6` · **Tier:** T1
#
# Martin and Nilles (1993) fit a radial conductivity $\Lambda_r$ and a wall coefficient $\alpha_w$ to radial temperature profiles of gas flowing through packed tubes, and state that in general $\Lambda_r$ can be determined with greater certainty than $\alpha_w$ (p. 1472).
#
# **At a constant wall flux, with the flux and the wall temperature known, a developed profile is one straight line: its slope gives $\Lambda_r$, its intercept $\alpha_w$, and with equal noise at every sensor and the sensor radii of Nilles' profiles $\alpha_w$ is the less certain of the two when $BI_D = \alpha_wD/\Lambda_r$ ($D$ the tube diameter) exceeds about 6.9.** An error of the wall temperature adds to that of $\alpha_w$ alone: read once, with the noise of one sensor, it lowers this limit to about 3.1. Of the four fits for which the paper prints standard deviations (Abb. means figure), with the inlet and wall temperatures taken as exact, $\alpha_w$ is clearly the less certain one at $BI_D$ = 26 (Abb. 9a), the two are comparable at 8.1 and 5.6 (Abb. 9b and 10a), and the order is not secure at 0.44 (Abb. 10b, GZ ± 135 %). This concerns the noise of one fitted profile, not the scatter between experiments.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.27.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A3.14-martin-nilles-wall-coefficient"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_convflux_upwind,
# compute_boundary_values, checks.observed_orders, checks.find_roots. The fits are numpy and scipy.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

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
# Gas flowing through a tube filled with particles takes up heat from the wall. The usual two-dimensional
# description, which the paper calls the "Standardmodell" (p. 1468), has plug flow, one constant radial conductivity $\Lambda_r$ and a wall coefficient
# $\alpha_w$ that stands for the steep temperature drop next to the wall. Both are obtained by fitting measured
# radial profiles. The paper compares three experimental studies of 1991 and gives correlations for both parameters.
#
# Two questions follow for a user of such data. How much of the total resistance sits at the wall? And how well does
# a profile fix each of the two parameters? The paper answers the first in Abb. 8 and prints the material for the
# second in the boxes of Abb. 9 and 10.
#
# On the certainty of the two the paper writes: "Generell läßt sich die radiale Wärmeleitfähigkeit mit größerer
# Sicherheit bestimmen als der Wandwärmeübergangskoeffizient." (p. 1472; the page's translation: in general the radial
# conductivity can be determined with greater certainty than the wall coefficient.) It calls $\alpha_w$ poorly determined at
# Pe = 1.73 with $D/d$ = 23.3, and considerably more certain at Pe = 407 with $D/d$ = 9.3, and gives the reason in words: "Der Sprung an der
# Wand ist relativ klein im Vergleich zum gesamten Temperaturunterschied." (the jump at the wall is small compared with the whole
# temperature difference, p. 1472). This page puts numbers on it: it recomputes the printed statistics from the digitised points, shows that in a
# developed profile at constant wall flux $\Lambda_r$ follows from the slope and $\alpha_w$ from the intercept of one straight line,
# and derives from it, for equal noise at every sensor, when each of the two is the less certain one.

# %% [markdown]
# ## The published model
#
# **Balance and boundary conditions (Eqs. 1, 1a to 1c, p. 1468):**
#
# $$\varrho_f c_{pf} u_0\frac{\partial T}{\partial z} = \Lambda_r\frac1r\frac{\partial}{\partial r}\left(r\frac{\partial T}{\partial r}\right)
#   + \Lambda_z\frac{\partial^2 T}{\partial z^2},\qquad T(z{=}0) = T_{ein}(r),\qquad
#   \Lambda_r\frac{\partial T}{\partial r}\Big|_R = \alpha_w(T_w - T).$$
#
# The standard model leaves out the term with $\Lambda_z$. (Eq. 1c is printed with a minus sign on the left; for a
# heated wall the temperature rises towards the wall, so the page uses the plus sign.)
#
# **Overall coefficient (Eqs. 2 to 4):** $1/\alpha = 1/\alpha_w + 1/\alpha_i$, with $\alpha_i = 5.78\,\Lambda_r/D$ at
# constant wall temperature and $8.00\,\Lambda_r/D$ at constant wall flux, both for a long residence time.
#
# **Groups (Eqs. 6, 7):** $GZ = \varrho_f c_{pf}u_0D^2/(4\Lambda_r L) = Pe\,(D/d)/[(L/D)(4\Lambda_r/\lambda_f)]$ and
# $BI = \alpha_wD/(2\Lambda_r)$, $BI_D = 2\,BI = Nu_w (D/d)/(\Lambda_r/\lambda_f)$. $Pe = u_0d/\kappa_f$ has the particle
# diameter $d$ and the molecular diffusivity of the gas.
#
# **Correlations (Eqs. 8, 10, 11):** $\Lambda_r/\lambda_f = \lambda_{bed}/\lambda_f + Pe/(K_\infty f(D/d))$,
# $Nu_w = Nu_{w0} + 0.19\,Pe^{0.75}Pr^{-0.42}$, $Nu_{w0} = (1.3 + 5\,d/D)\,\lambda_{bed}/\lambda_f$. The paper prints neither $K_\infty$
# nor $f$.
#
# **What the page derives (elementary; the paper gives only the reason in words, see Background).** With $x = r/R$, $\zeta = z\Lambda_r/(\varrho_fc_{pf}u_0R^2)$, so that $\zeta = 1/GZ$ at
# the height $L$ of the profile, and $\theta = (T - T_{ein})\Lambda_r/(\dot q_wR)$, the standard model at constant wall
# flux has the Bessel series
#
# $$\theta = 2\zeta + \frac{x^2}{2} - \frac14 - 2\sum_n\frac{J_0(b_nx)\,e^{-b_n^2\zeta}}{b_n^2J_0(b_n)},\quad J_1(b_n) = 0,
#   \qquad \frac{T - T_{ein}}{T_w - T_{ein}} = \frac{\theta(x)}{\theta(1) + 2/BI_D}.$$
#
# Once the exponentials have died out (a **developed** profile), with $h = (1 - x^2)/2$:
#
# $$T_w - T = \frac{\dot q_wR}{\Lambda_r}\,h + \frac{\dot q_w}{\alpha_w}.$$
#
# This is a straight line in $h$. Its slope gives $\Lambda_r$, its intercept at the wall ($h = 0$) gives $\alpha_w$. For a least-squares
# line through sensors with equal noise the standard textbook variances give
#
# $$\frac{\sigma(\alpha_w)/\alpha_w}{\sigma(\Lambda_r)/\Lambda_r} = \mathrm{rms}(h)\,\frac{BI_D}{2},$$
#
# whatever the noise level. This holds when the wall flux and the wall temperature are known. The ordinate is $T_w - T$, so an error of $T_w$ shifts the
# intercept one to one and leaves the slope alone. A wall temperature with standard error $\sigma_w$, against $\sigma_T$ of one sensor, replaces
# $\mathrm{rms}(h)$ by $\sqrt{\mathrm{rms}(h)^2 + S\,(\sigma_w/\sigma_T)^2}$, with $S = \sum(h-\bar h)^2$ over the sensors. If instead the inlet and wall temperatures are known and the wall flux follows from the heat balance, as in the fits below (reading A), the slope and the intercept both enter $\Lambda_r$, and the ratio must be taken from the covariance matrix, also for a developed profile.
#
# For a profile that is not developed, the same ratio follows from the covariance matrix of the fit. In
# the paper's groups $\Lambda_r\propto 1/GZ$ and $\alpha_w\propto BI/GZ$, so
#
# $$\sigma^2(\alpha_w) = \sigma^2(GZ) + \sigma^2(BI) - 2\varrho\,\sigma(GZ)\,\sigma(BI)$$
#
# (relative deviations, $\varrho$ the correlation of the two fitted groups). **Two uncertainties are in play:** $\sigma(BI)$, which the
# paper prints, and $\sigma(\alpha_w)$, which the page computes. Below, each number says which one it is.
#
# | symbol | meaning | code |
# |---|---|---|
# | $\theta(x)$ | dimensionless temperature | `RadialMarch`, `theta_series` |
# | $(T-T_{ein})/(T_w-T_{ein})$ | profile compared with the figures | `ratio_y` |
# | $GZ$, $BI_D$ | the two fitted groups | `GZ`, `BD` |
# | FQS | sum of squared deviations, K² | `fqs` |
# | $\varrho$ | correlation of $GZ$ and $BI$ | `rho` |
# | $\alpha/\alpha_w$ | wall share of the resistance | `wall_share` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed and used:** the boxes of Abb. 9 and 10 (table below); $D$ = 46.6 mm; the inputs of the curves of Abb. 8 ($\lambda_{bed}/\lambda_f = 10$,
# $L/D = 3$); the temperature differences in Abb. 6 and 7.
#
# **Not printed:** the inlet temperature, heat flux and bed length of the profiles; the number of points; how the
# standard deviations and sums of squares were computed and what was held fixed; $K_\infty$, $f(D/d)$ and $Pr$.
#
# **CHOSEN by the page:**
#
# - one inlet temperature per panel, inferred by linear least squares with $T_w$ as drawn (the dash-dot line);
# - $\varrho_fc_{pf}u_0$, $D$ and $L$ taken as exact in $\sigma(\alpha_w)$;
# - inlet and wall temperature taken as known in the standard deviations unless said otherwise (the ratios with the wall flux
#   known and the three-parameter fit), although the page infers the inlet temperature;
# - $Pr = 0.7$ for air, and $f(D/d) = 2 - (1 - 2d/D)^2$ with one constant fitted to Abb. 8;
# - for the axial term, $\Lambda_z = \Lambda_r$, an inlet without conductive loss, and $\lambda_{bed}/\lambda_f = 17/1.8$;
# - every threshold used in a verdict, fixed in a separate plan before this page was run.
#
# **Assumptions of the model:** plug flow, constant $\Lambda_r$ and $\alpha_w$, an inlet temperature uniform over the radius, axial symmetry, steady state, constant wall flux
# (the paper: the condition at the wall of Nilles' electrically heated tube is described "mit guter Näherung", to a good approximation, by a constant
# heat flux, p. 1469).

# %%
print("panel     Pe    D/d     GZ  sigma(GZ)   BI_D  sigma(BI)   FQS, K2: fit; GZ + sigma; BI - sigma; both     Tw drawn, C")
for k in M.PANELS:
    b = M.BOX[k]
    print(f"{k:>5} {b['Pe']:6g} {b['Dd']:6g} {b['GZ']:6g} {100 * b['sG']:8.1f} % {b['BD']:6g} {100 * b['sB']:8.1f} %   "
          + "; ".join(f"{q:g}" for q in b["FQS"]) + f"     {b['Tw']:g}")

# %% [markdown]
# ## The data
#
# The paper has no table of results. Its Abb. 9 and 10 show measured points (thermocouples in two planes, 0° and 90°) and print
# the fit results as numbers. The points were **DIGITISED** (tier 4), as were the three calculated curves of Abb. 8 and two points of the
# drawn line in Abb. 10a.
#
# The curves of Abb. 8 are the authors' calculation; the figure also shows many measured shares, which the page did not digitise. The profiles were measured by
# Nilles; his thesis is cited by the paper and was not consulted. Each file has a provenance sidecar. The check values come from a separate script.

# %%
FILES = ["martin-nilles-1993-abb9-10-points.csv", "martin-nilles-1993-abb8-curves.csv",
         "martin-nilles-1993-abb10a-drawn.csv"]
points = load_data(FILES[0], page=PAGE, dtype={"panel": str})
curves = load_data(FILES[1], page=PAGE)
drawn = load_data(FILES[2], page=PAGE)
for f in FILES + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
DATA = dict(panels=M.panels(points), drawn=tuple(drawn.T_C),
            curves={int(k): (q.Pe.to_numpy(float), q.wall_share.to_numpy(float)) for k, q in curves.groupby("D_over_d")})
print({k: len(v[0]) for k, v in DATA["panels"].items()}, "points per panel;",
      {k: len(v[0]) for k, v in DATA["curves"].items()}, "points per curve of Abb. 8 (by D/d)")

# %% [markdown]
# ## PyMRM implementation
#
# `RadialMarch` discretises the radial operator on uniform cells with `construct_grad` and `construct_div` (`nu=1`, cylindrical).
# pymrm's boundary conditions use the outward normal, so the heat entering at the wall is `{"a": 1, "b": 0, "d": 1}`, which is
# $\partial\theta/\partial x = 1$ at $x = 1$. The operators are assembled once per profile. pymrm has no integrator for the march in $\zeta$; the page
# writes an L-stable two-stage SDIRK2 (the wall flux switches on at $\zeta = 0$, so damping matters) with one LU factorisation per profile. The bed
# temperature at the wall is read with `compute_boundary_values` from the flux condition, not from the last cell.
#
# `AxialBed` solves Eq. 1 with the axial term in one sparse solve on (axial, radial) cells. Central convection is half the difference
# of `construct_convflux_upwind` for velocities +1 and -1.
#
# The fits, the covariances and the series are NumPy and SciPy. Crossings use `checks.find_roots`.
#
# Before any result, the page's functions must reproduce a table of values computed by a separate script. That table uses the same
# series and closed forms, so it guards the transcription only; the independent route is the pymrm solution against the series (Validation).

# %%
_t = time.time()
CV = M.check_rows(DATA)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
TIMES["check table"] = time.time() - _t
DATA["Kinf"] = CV["Kinf_abb8_joint"]
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(M.C0, (name,), DATA))
    TIMES[name] = time.time() - _s

# %% [markdown]
# ## Results
#
# ### The message

# %%
assert B["ratio_9a"] > 2 and 0.75 < B["ratio_9b"] < 1.33 and B["ratio_10a"] < 1
assert B["c5_qw_10"] > B["c5_qw_high"] and B["c5_cross_10"] > B["c5_high"] and B["c5_qw_20"] > B["c5_qw_high"]
say("**At a constant wall flux, with the flux and the wall temperature known, a developed profile is a straight line in $h = (1 - (r/R)^2)/2$: its slope gives $\\Lambda_r$ and "
    "its intercept at the wall $\\alpha_w$. So the relative uncertainty of $\\alpha_w$ over that of $\\Lambda_r$ is $\\mathrm{rms}(h)\\,BI_D/2$, "
    "whatever the noise. With Nilles' sensor radii $\\alpha_w$ is the less certain one when $BI_D$ exceeds about <<s:.1f>>, "
    "that is when the wall carries less than about <<w:.0f>> % of the resistance; below that it is $\\Lambda_r$.**\n\n"
    "This rule is for a developed profile, a known constant wall flux, a wall temperature known without error, sensors spread evenly over the cross-section and equal noise at every sensor. "
    "**A wall temperature read once, with the noise of one sensor, lowers the crossing to <<t:.2f>>:** the error of $T_w$ shifts every ordinate alike, so it adds to the intercept alone, and $\\mathrm{rms}(h)$ is replaced by "
    "$\\sqrt{\\mathrm{rms}(h)^2 + S}$ with $S$ = <<S:.3f>> for these sensors. The covariance matrix of the straight-line fit under that common error gives <<tc:.2f>>, and every ratio of the rule is then <<f:.1f>> times larger. "
    "The page's fits hold the inlet and wall temperatures instead. The crossing then runs from <<lo:.1f>> to <<hi:.1f>> for GZ from 0.1 to 5; with the wall flux known it runs from <<qlo:.1f>> to <<qhi:.1f>>. At GZ 10 and 20 it is higher in both cases.\n\n"
    "**In the paper's fits** $\\sigma(\\alpha_w)/\\sigma(\\Lambda_r)$, from the covariance matrix with the inlet and wall temperatures taken as exact, is <<a:.1f>> at Pe 1.73, "
    "<<b:.1f>> at Pe 407 and <<c:.1f>> at Pe 376 with $D/d$ = 2.33. The measured temperatures cancel from these ratios, which follow from the printed GZ and $BI_D$ and the sensor radii, so they do not test the rule against data. The first is a clear case; the other two lie near the crossing. The value below 1 for 10a is not secure: it passes 1 at $BI_D$ = <<flip:.1f>>, "
    "<<rel:.0f>> % above the printed <<bd10:g>>, which carries ± <<sb10:.0f>> %, and the paper notes that such a profile is not radially symmetric. (It adds that the mean over the four measured radii is still nearly symmetric, p. 1472.) "
    "\n\nThe paper's general statement is on $\\alpha_w$, and the paper measures the uncertainty of $\\alpha_w$ by the sum $\\sigma_{BI} + \\sigma_{GZ}$ (p. 1472). That sum always exceeds $\\sigma_{GZ}$, so by this measure the statement holds in every panel (in 10b <<u4:g>> against <<q4:g>> %, from the printed box). "
    "The sum leaves out that GZ and BI are correlated; with the computed correlation, and the wall temperature exact, the ratio is below 1 in 10a (<<c:.2f>>) and in 10b (<<p10b:.2f>> from the printed standard deviations, <<r10b:.3f>> from the page's own, which do not reproduce them). The order in 10b is not secure: the page does not reproduce the printed standard deviations, and with them the ratio is below 1 only if the correlation, which the paper does not print, exceeds <<rmin:.2f>>. The printed sums of squares do not give that correlation: steps of 135 and 82 % are too large for a linear reading, which gives <<rp:.2f>> on them and <<rl:.2f>> on the page's own sums, where the computed correlation is <<rc:.3f>>. "
    "The paper follows the statement with the remark that $\\Lambda_r$ agrees with a known correlation in almost all cases (p. 1472), which this page does not examine.",
    s=B["c5_star"], w=100 * B["c5_star_share"], t=B["c5_star_tw"], S=B["c5_S"], tc=B["c5_star_tw_cov"], f=B["c5_star"] / B["c5_star_tw"],
    lo=B["c5_low"], hi=B["c5_high"], qlo=B["c5_qw_low"], qhi=B["c5_qw_high"],
    a=B["ratio_9a"], b=B["ratio_9b"], c=B["ratio_10a"], flip=B["c4_flip_10a"], bd10=M.BOX["10a"]["BD"],
    rel=100 * (B["c4_flip_10a"] / M.BOX["10a"]["BD"] - 1), sb10=100 * M.BOX["10a"]["sB"], r10b=B["ratio_10b"], p10b=B["printed_10b"], rp=B["rho_print_10b"], rl=B["rho_linear_10b"], rc=B["rho_10b"], rmin=M.BOX["10b"]["sB"] / M.BOX["10b"]["sG"] / 2,
    u4=100 * (M.BOX["10b"]["sB"] + M.BOX["10b"]["sG"]), q4=100 * M.BOX["10b"]["sG"])
assert abs(B["c5_star_tw_cov"] / B["c5_star_tw"] - 1) < 1e-6   # two routes: closed form and covariance matrix
say("**What stays unexplained** (no cause is suggested for any of these):\n\n"
    "- Abb. 6 (Pe 1, $D/d$ 51): the printed temperature differences give a wall share of <<p6:.3f>>, the paper's correlations <<c6:.3f>>.\n"
    "- Abb. 9b: the correlation of GZ and BI read from the four printed sums of squares is <<r9:.2f>>, the computed one <<q9:.2f>>.\n"
    "- Abb. 10a: the drawn line has $BI_D$ = <<d:.1f>> (four times the rise over the wall jump; <<dl:.1f>> to <<dh:.1f>> for a reading error of 0.5 K at the wall), the box prints 5.6, though with ± 32 %.\n"
    "- Abb. 10b ($D/d$ 1.16): the sum of squares is reproduced, the standard deviations are not (<<g:.0f>> and <<bb:.0f>> % for GZ and BI against 135 and 82 %).",
    p6=0.44 / 2.2, c6=B["abb6"], r9=B["rho_print_9b"], q9=B["rho_9b"], d=B["drawn_BD"], dl=B["drawn_lo"], dh=B["drawn_hi"],
    g=100 * B["sG_10b"], bb=100 * B["sB_10b"])

# %% [markdown]
# ### R1. The standard model and its two limits

# %%
say("At constant wall flux the additive rule of Eq. 2 with the core constant 8 is exact for a developed profile (an identity; deviation below $10^{-12}$, "
    "here <<q:.0e>>). At constant wall temperature the constant 5.78 (<<n:.4f>>) belongs to $BI\\to\\infty$, and with a finite wall "
    "coefficient the rule gives an overall coefficient that is too low by up to <<g:.2f>> %, at $BI_D$ = <<at:.1f>> (searched over $BI_D$ from 1 to 148).",
    q=B["c10_q"], n=M.NU_T, g=100 * B["c10_T"], at=B["c10_T_at"])

# %% [markdown]
# ### R2. How much of the resistance sits at the wall

# %%
_low = {nm: c / (c + M.bi_d0(30)) for nm, c in (("8", M.NU_Q), ("5.78", M.NU_T))}
_c30 = float(DATA["curves"][30][1][0])
say("For Pe → 0, Eqs. 7, 8 and 11 give $BI_D = 1.3\\,D/d + 5$: the stagnant conductivity cancels, and so do $K_\\infty f$ and $Pr$. The wall share of a developed profile is then\n\n"
    "$$\\frac{\\alpha}{\\alpha_w} = \\frac{8}{8 + BI_D} = \\frac{8}{13 + 1.3\\,D/d}.$$\n\n"
    "| $D/d$ | constant flux | constant wall temperature |\n|---|---|---|\n"
    "| 3 | <<a:.1f>> % | <<at:.1f>> % |\n| 10 | <<b:.1f>> % | <<bt:.1f>> % |\n| 30 | <<c:.1f>> % | |\n\n"
    "The paper states a share of the order of 30 to 50 % for $D/d$ = 3 to 10 at small Péclet numbers, and restricts neglecting the wall there to $D/d > 50$ (p. 1470). "
    "At constant flux the closed form rounds into the first range at both ends, and it falls to 10 % at $D/d$ = <<d:.1f>>.",
    a=100 * B["c6_Dd3"], b=100 * B["c6_Dd10"], c=100 * B["c6_Dd30"], at=100 * B["c6_T_Dd3"], bt=100 * B["c6_T_Dd10"], d=B["c6_Dd_10pct"])
fig, ax = plt.subplots(figsize=(6.6, 4.2))
_P = np.geomspace(1, 1e4, 120)
for Dd, c in ((3, "C3"), (10, "C0"), (30, "C2")):
    K = B["c7_K"] * M.f_dd(Dd)
    ax.semilogx(_P, [M.wall_share(p, Dd, K) for p in _P], color=c, label=f"D/d = {Dd}")
    ax.semilogx(*DATA["curves"][Dd], "o", color=c, mfc="none")
    ax.axhline(8 / (8 + M.bi_d0(Dd)), color=c, ls=":", lw=1)
ax.plot([1.0], [0.44 / 2.2], "ks", label="Abb. 6, D/d = 51 (printed)")
ax.plot([1.0], [B["abb6"]], "kx", label="Abb. 6, correlations")
ax.plot([3878.0], [57.5 / 66.1], "k^", label="Abb. 7, D/d = 2.55 (printed)")
ax.set(xlabel="Pe", ylabel=r"wall share $\alpha/\alpha_w$", ylim=(0, 1),
       title="Lines: Eqs. 6 to 11; circles: Abb. 8, digitised; dotted: Pe → 0")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**Abb. 8.** The curves need $K_\\infty f(D/d)$, which the paper does not print. With the CHOSEN form of $f$ and one fitted constant (<<K:.2f>>, this page's number and not the paper's) "
    "the local share at constant flux follows the <<n:.0f>> digitised points with an rms of <<r:.4f>> (threshold 0.010, reading error 0.008). With its own constant "
    "per curve the rms is <<r3:.4f>>, <<r10:.4f>> and <<r30:.4f>> for $D/d$ = 3, 10 and 30. The low-Pe end of the lowest curve reads <<e:.3f>>; the Pe → 0 formula gives <<l8:.3f>> with 8 "
    "and <<l5:.3f>> with 5.78.\n\n"
    "**Abb. 7** ($D/d$ 2.55, Pe 3878): 57.5 K of 66.1 K, a share of <<p7:.3f>>; the correlations, with the inputs of Abb. 8, give <<c7:.3f>>. "
    "**Abb. 6** ($D/d$ 51, Pe 1): 0.44 K of 2.2 K, a share of <<p6:.3f>>; the correlations give <<c6:.3f>>, a factor <<f6:.2f>> lower. This is a miss. "
    "At the $BI_D$ of <<b51:.0f>> that the correlations give there, the line rule puts $\\sigma(\\alpha_w)$ at about <<ls:.0f>> times $\\sigma(\\Lambda_r)$. "
    "Abb. 8 also shows many shares measured by Nilles, which the page did not digitise; by eye, those for $D/d$ near 10 at Pe below about 20, where no curve is drawn, lie above what the correlations give, so Abb. 6 is not a lone miss.",
    K=B["c7_K"], n=B["c7_n"], r=B["c7_joint"], r3=B["c7_rms_Dd3"], r10=B["c7_rms_Dd10"], r30=B["c7_rms_Dd30"], e=_c30, l8=_low["8"], l5=_low["5.78"],
    p7=57.5 / 66.1, c7=B["abb7"], p6=0.44 / 2.2, c6=B["abb6"], f6=B["abb6_ratio"], b51=M.bi_d0(51), ls=M.bi_d0(51) / B["c5_star"])

# %% [markdown]
# ### R3. The printed fits recomputed (Abb. 9 and 10, DIGITISED points)

# %%
fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.2))
_r = np.linspace(-1, 1, 201)
for k, ax in zip(M.PANELS, axs.flat):
    b, q = M.BOX[k], points[points.panel == k]
    for pl, m in ((0, "o"), (90, "s")):
        s = q[q.plane_deg == pl]
        ax.plot(s.r_mm, s.T_C, m, color="C0" if pl == 0 else "C1", mfc="none", label=f"{pl}°")
    ax.plot(_r * M.R_MM, B[f"Tein_{k}"] + (b["Tw"] - B[f"Tein_{k}"]) * M.ratio_y(np.abs(_r), b["GZ"], b["BD"]), "k-", label="model, printed GZ and BI")
    ax.axhline(b["Tw"], color="0.4", ls="-.", label="wall")
    ax.set(xlabel="r, mm", ylabel="T, °C", title=f"Abb. {k}: Pe {b['Pe']:g}, D/d {b['Dd']:g}")
axs[0, 0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_rows = "".join(fill("| <<k>> | <<Ti:.1f>> | <<f:.3g>> | <<F:g>> | <<g:.1f>> / <<G:g>> | <<b:.1f>> / <<BB:g>> | <<T2:.1f>> | <<W2:.1f>> | <<f2:.3g>> | <<g2:.1f>> | <<b2:.1f>> |\n",
                     k=k, Ti=B[f"Tein_{k}"], f=B[f"fqs_{k}"], F=M.BOX[k]["FQS"][0], g=100 * B[f"sG_{k}"], G=100 * M.BOX[k]["sG"],
                     b=100 * B[f"sB_{k}"], BB=100 * M.BOX[k]["sB"], T2=B[f"Tein_free_{k}"], W2=B[f"Tw_free_{k}"],
                     f2=B[f"fqs_free_{k}"], g2=100 * B[f"sG_free_{k}"], b2=100 * B[f"sB_free_{k}"]) for k in M.PANELS)
_in = [abs(B[f"fqs_rel_{k}"] - 1) for k in M.SCORED]
_sg = {f"{n} of {k}": B[f"{q}_{k}"] for k in M.SCORED for q, n in (("sG_rel", "σ(GZ)"), ("sB_rel", "σ(BI)"))}
_w = max(_sg, key=lambda t: abs(_sg[t] - 1))
say("The profile at the **printed** GZ and $BI_D$ is compared with the points; nothing is refitted except the inlet temperature, which the paper does not print.\n\n"
    "| panel | $T_{ein}$, °C (inferred) | FQS, K² | FQS printed | σ(GZ) % / printed | σ(BI) % / printed | $T_{ein}$, both free | $T_w$, both free | FQS | σ(GZ) % | σ(BI) % |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|\n" + _rows +
    "\nOn panels 9a, 9b and 10a the sums of squares are within <<a:.1f>> % of the print (threshold 10 %), and the six standard deviations within <<s:.0f>> % (threshold 25 %; the largest deviation is <<w>>). "
    "The right-hand columns repeat this with the wall temperature free as well. That is a weaker test: the model is then $a + b\\,\\theta(x)$ with $a$ and $b$ free, and its sum of squares does not depend on BI at all. Each inferred inlet temperature depends on that choice: <<t1:.1f>> or <<t2:.1f>> °C in 10a.",
    a=100 * max(_in), s=100 * abs(_sg[_w] - 1), w=_w, t1=B["Tein_10a"], t2=B["Tein_free_10a"])
say("**What this tests.** In a developed profile the inferred inlet temperature absorbs GZ: multiplying the printed GZ by 4 changes the sum of squares of 9a by a factor <<g9:.4f>>, that of 10a by <<g10:.2f>> and that of 9b by <<g9b:.0f>>. "
    "So of the three scored panels, 9b is the one that tests the printed GZ. The ratio in R4 does not depend on the value of the inlet temperature, but it takes it as known. "
    "Fitted as a third parameter, with the wall flux unknown, it leaves $\\Lambda_r$ undetermined in 9a and gives ratios of <<f9b:.2f>> in 9b and <<f10:.2f>> in 10a.",
    g9=B["gz_test_9a"], g9b=B["gz_test_9b"], g10=B["gz_test_10a"], f9b=B["ratio_free3_9b"], f10=B["ratio_free3_10a"])
assert B["free3_residual_9a"] < 1e-6        # the GZ column is a multiple of the inlet column
say("The sums test BI weakly: with the inlet temperature inferred, the sum of 9a stays within <<w:.0f>> % of the print for $BI_D$ from <<a:.0f>> to <<b:.0f>>, that of 10a from <<c:.1f>> to <<d:.1f>>, that of 9b from <<e:.1f>> to <<f:.1f>>. "
    "A free parabola $a + b\\,r^2$, without any model, gives <<p1:.3f>>, <<p2:.3f>> and <<p3:.3f>> times the printed sums. So on 9a and 10a the agreement shows mainly that the points were read well.",
    w=100 * M.C0.sum_window, a=B["bd_lo_9a"], b=B["bd_hi_9a"], c=B["bd_lo_10a"], d=B["bd_hi_10a"], e=B["bd_lo_9b"], f=B["bd_hi_9b"],
    p1=B["parabola_9a"], p2=B["parabola_9b"], p3=B["parabola_10a"])

# %%
def sig3(v):
    """Three significant digits without an exponent."""
    return f"{v:.0f}" if v >= 100 else f"{v:.3g}"


_sh = "".join("| " + k + " | " + " | ".join(sig3(B[f'shift{i}_{k}']) for i in (1, 2, 3)) + " | "
              + " | ".join(f"{M.BOX[k]['FQS'][i]:g}" for i in (1, 2, 3)) + " |\n" for k in M.PANELS)
_BB = M.run(replace(M.C0, shift_reading="B"), ("fits",), DATA)
say("**The other three printed sums** belong to GZ raised by its σ, BI lowered by its σ, and both. How the paper lowered BI and what it held fixed is not printed. "
    "Reading A (CHOSEN as the nearest: inlet and wall temperature fixed, $BI/(1+\\sigma)$):\n\n"
    "| panel | GZ + σ | BI − σ | both | printed: GZ + σ | BI − σ | both |\n|---|---|---|---|---|---|---|\n" + _sh +
    "\nReading B (heat flux and wall temperature fixed) gives <<b1:.0f>>, <<b2:.0f>> and <<b3:.0f>> K² for 9b, much further from the print. At the fit itself A and B are the same. Reading A is the nearest over the three scored panels: the rms of ln(computed/printed) over nine sums is <<ra:.2f>>, against <<rc:.2f>> with $BI(1-\\sigma)$ and <<rb:.2f>> for reading B. "
    "On 9a alone B is nearer (<<nb:.2f>> against <<na:.2f>>), and for BI − σ on 9b $BI(1-\\sigma)$ is (<<c9:.1f>> against <<a9:.1f>>, printed <<pr:g>>). "
    "Even reading A leaves the shifted sums of 9b <<lo:.0f>> to <<hi:.0f>> % below the print.",
    b1=_BB["shift1_9b"], b2=_BB["shift2_9b"], b3=_BB["shift3_9b"], ra=B["rms_readA"], rb=B["rms_readB"], rc=B["rms_readC"],
    na=B["rms9a_readA"], nb=B["rms9a_readB"], c9=B["shift2C_9b"], a9=B["shift2_9b"], pr=M.BOX["9b"]["FQS"][2],
    lo=100 * min(1 - B[f"shift{i}_9b"] / M.BOX["9b"]["FQS"][i] for i in (1, 2, 3)),
    hi=100 * max(1 - B[f"shift{i}_9b"] / M.BOX["9b"]["FQS"][i] for i in (1, 2, 3)))

# %% [markdown]
# ### R4. Slope and intercept: which parameter is the less certain one

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for k, c in zip(M.SCORED, ("C0", "C1", "C3")):
    b, (x, T) = M.BOX[k], DATA["panels"][k]
    scale = (b["Tw"] - B[f"Tein_{k}"]) / (M.theta(1.0, b["GZ"])[0] + 2 / b["BD"])        # qw R/Lr, K
    hh = np.linspace(0, 0.5, 50)
    ax[0].plot(M.h_of(x), (b["Tw"] - T) / scale, "o", color=c, mfc="none", label=f"Abb. {k}")
    ax[0].plot(hh, hh + 2 / b["BD"], color=c)
ax[0].set(xlabel="$h = (1 - (r/R)^2)/2$", ylabel=r"$(T_w - T)\,\Lambda_r/(\dot q_w R)$",
          title="Line of a developed profile: slope 1, intercept $2/BI_D$\n(9b is not developed)", xlim=(0, None), ylim=(0, None))
ax[0].legend(title="points; line: developed")
_BD = np.geomspace(1, 60, 60)
_x9 = DATA["panels"]["9b"][0]
for G, ls in ((1, "-"), (5, "--"), (10, "-."), (20, ":")):
    ax[1].loglog(_BD, [M.ratio_cov(_x9, G, q) for q in _BD], "C2", ls=ls, label=f"GZ = {G}")
ax[1].loglog(_BD, M.rms_h(_x9) * _BD / 2, "k", lw=0.8, label=r"rms(h) $BI_D/2$")
for k, m in zip(M.SCORED, "os^"):
    ax[1].plot(M.BOX[k]["BD"], B[f"ratio_{k}"], m, color="C3", label=f"Abb. {k}")
ax[1].axhline(1, color="0.5", lw=0.8)
ax[1].set(xlabel="$BI_D$", ylabel=r"$\sigma(\alpha_w)/\sigma(\Lambda_r)$, relative", title="Above 1: the wall coefficient is less certain")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("| $\\sigma(\\alpha_w)/\\sigma(\\Lambda_r)$ | 9a | 9b | 10a |\n|---|---|---|---|\n"
    "| covariance of the fit at the printed GZ and $BI_D$, sensor radii | <<a1:.2f>> | <<a2:.2f>> | <<a3:.2f>> |\n"
    "| straight line, $\\mathrm{rms}(h)BI_D/2$ | <<b1:.2f>> | <<b2:.2f>> | <<b3:.2f>> |\n"
    "| printed σ(GZ) and σ(BI) with the computed correlation | <<c1:.2f>> | <<c2:.2f>> | <<c3:.2f>> |\n\n"
    "GZ and BI are strongly correlated (<<r1:.2f>>, <<r2:.2f>>, <<r3:.2f>>), "
    "and that is why $\\sigma(\\alpha_w)$ is <<s1:.0f>>, <<s2:.0f>> and <<s3:.0f>> %, not the sums $\\sigma_{BI} + \\sigma_{GZ}$ = 38.6, 9.5 and 51 % that the text of p. 1472 quotes for the same panels. The paper prints no correlation.\n\n"
    "Read from the printed sums of squares, taken as a linear estimate, the correlation is <<p1:.2f>>, <<p2:.2f>> and <<p3:.2f>>; on 9b this does not agree with the computed value.",
    **{f"a{i}": B[f"ratio_{k}"] for i, k in enumerate(M.SCORED, 1)}, **{f"b{i}": B[f"line_{k}"] for i, k in enumerate(M.SCORED, 1)},
    **{f"c{i}": B[f"printed_{k}"] for i, k in enumerate(M.SCORED, 1)}, **{f"r{i}": B[f"rho_{k}"] for i, k in enumerate(M.SCORED, 1)},
    **{f"s{i}": 100 * B[f"sa_{k}"] for i, k in enumerate(M.SCORED, 1)}, **{f"p{i}": B[f"rho_print_{k}"] for i, k in enumerate(M.SCORED, 1)})
say("**Where the two cross.** The straight line gives $BI_D$ = $2/\\mathrm{rms}(h)$ = <<s:.2f>> for the radii of 9b, a wall share of <<w:.1f>> %. The covariance of the fit gives <<c1:.2f>> at GZ 1 and <<c5:.2f>> at GZ 5 "
    "(<<d1:+.1f>> and <<d5:+.1f>> %, threshold 6 %). In between it is lower: scanned over GZ from 0.1 to 5, the crossing runs from <<lo:.2f>> (at GZ <<gl:.1f>>, <<dl:+.1f>> %, outside the 6 % threshold, which was set for GZ 1 and 5) to <<hi:.2f>>. "
    "The low values are not a sign of an undeveloped core: at GZ 1 the exponentials are below $10^{-6}$ (here <<x:.0e>>). They come from the wall flux, which this fit takes from the heat balance. "
    "At GZ 10 and 20 it is <<c10:.1f>> and <<c20:.1f>>: the core is then no longer developed and the rule does not apply. "
    "\n\nWith the inputs of Abb. 8 ($L/D$ = 3) the crossing lies at Pe = <<p3:.0f>> for $D/d$ = 3 and Pe = <<p10:.0f>> for $D/d$ = 10, the latter at GZ <<g10:.1f>>, beyond the range of the rule; "
    "at smaller Pe $\\alpha_w$ is the less certain one there. With the wall flux known the two Pe are <<q3:.0f>> and <<q10:.0f>>. These values rest on the fitted constant of R2.",
    s=B["c5_star"], w=100 * B["c5_star_share"], c1=B["c5_cross_a"], c5=B["c5_cross_b"], d1=100 * B["c5_dev_a"], d5=100 * B["c5_dev_b"],
    lo=B["c5_low"], gl=B["c5_low_at"], dl=100 * (B["c5_low"] / B["c5_star"] - 1), hi=B["c5_high"], c10=B["c5_cross_10"], c20=B["c5_cross_20"], p3=B["c4_Pe_Dd3"], p10=B["c4_Pe_Dd10"],
    x=float(np.exp(-M.B_N[0]**2)), g10=B["c4_GZ_Dd10"], q3=B["c4_Pe_qw_Dd3"], q10=B["c4_Pe_qw_Dd10"])
assert np.exp(-M.B_N[0]**2) < 1e-6
_mc = "".join(f"| {b:g} | {r:.3f} | {q:.3f} |\n" for b, r, q in B["mc"])
say("**The same without any covariance algebra.** Take a developed profile at the <<n:d>> radii of 9a, add random noise, draw the best straight line through $T_w - T$ against $h$, and repeat 20000 times (seeded). "
    "The scatter of the intercept over that of the slope, both relative:\n\n| $BI_D$ | Monte Carlo | $\\mathrm{rms}(h)BI_D/2$ |\n|---|---|---|\n" + _mc +
    "\nThe largest deviation is <<g:.1f>> % (threshold 3 %; the sampling error of one standard deviation from 20000 draws is about 0.5 %).", n=len(DATA["panels"]["9a"][0]), g=100 * B["mc_gap"])

# %% [markdown]
# ### R5. A wall coefficient from an overall coefficient

# %%
_print = M.nu_developed_T(M.bi_d0(32.9)) / (1 - 0.0895)
assert _print > M.NU_T
say("The paper writes that it is practically impossible to obtain reliable values of $\\alpha_w$ from overall coefficients $\\alpha$ with a $\\Lambda_r$ taken from a correlation (p. 1472, on Hennecke's route; the page's paraphrase of the German). "
    "The computation bears this out at Pe → 0 for large $D/d$. In $1/\\alpha = 1/\\alpha_w + 1/\\alpha_i$ a small error in the given $\\Lambda_r$ reaches $\\alpha_w$ multiplied by $(1-s)/s$ with the opposite sign, $s$ the wall share. As a scale, take errors of +9.2 and −9.0 %, the size of the largest deviations "
    "between measured and calculated $\\Lambda_r$ that the paper quotes (p. 1475, Daszkowski's data). If the paper counts them relative to the calculated value, the given $\\Lambda_r$ is at most <<rl:.1f>> % too low; there is still no solution, with a margin of <<mr:.1f>> % instead of <<m:.1f>> %, and the limit in $D/d$ is <<ddr:.1f>> instead of <<dd:.1f>>. Error in $\\alpha_w$ at Pe → 0, developed, with an exact $\\alpha$:\n\n"
    "| $D/d$ | $\\Lambda_r$ error | constant flux | constant wall temperature |\n|---|---|---|---|\n"
    "| 10 | +9.2 % | <<a:+.0f>> % | <<b:+.0f>> % |\n| 10 | −9.0 % | <<c:+.0f>> % | <<d:+.0f>> % |\n"
    "| 32.9 | +9.2 % | <<e:+.0f>> % | <<f:+.0f>> % |\n| 32.9 | −9.0 % | <<g:+.0f>> % | no solution |\n\n"
    "$D/d$ = 32.9 is the tube of Hennecke's data in Abb. 14. The last entry has no solution because the given $\\alpha$ and $\\Lambda_r$ would imply $\\alpha D/\\Lambda_r$ = <<n:.3f>>, above the limit <<l:.3f>> that no wall coefficient can exceed "
    "(margin <<m:.1f>> %; <<n2:.3f>> if −9.0 % is taken at its rounding limit −8.95 %). A $\\Lambda_r$ that is <<fl:.1f>> % too low already leaves no wall coefficient at this $D/d$, and with −9.0 % this happens for every $D/d$ above <<dd:.1f>>. "
    "The page does not say that these errors apply to Hennecke's beds.\n\n"
    "With the inputs of Abb. 8 the last entry has a solution again above Pe = <<pb:.0f>> (above Pe = <<pbr:.0f>> for −<<rl:.1f>> %).",
    a=100 * B["c8_q_10p"], b=100 * B["c8_T_10p"], c=100 * B["c8_q_10m"], d=100 * B["c8_T_10m"], e=100 * B["c8_q_33p"], f=100 * B["c8_T_33p"], g=100 * B["c8_q_33m"],
    n=B["c8_needed"], l=M.NU_T, m=100 * (B["c8_needed"] / M.NU_T - 1), n2=_print, fl=100 * B["c8_flip"], dd=B["c8_Dd_flip"],
    rl=-100 * B["c8_rel_lo"], mr=100 * (B["c8_needed_rel"] / M.NU_T - 1), ddr=B["c8_Dd_flip_rel"], pb=B["c8_Pe_back"], pbr=B["c8_Pe_back_rel"])

# %% [markdown]
# ### R6. The axial term that the standard model leaves out

# %%
_b = B["beds"]
say("The paper calls axial conduction negligible in many cases of practical interest (p. 1468). At the lowest Pe of the fits, Abb. 9a, the page solves Eq. 1 with $\\Lambda_z = \\Lambda_r$ (CHOSEN). "
    "With the printed inlet condition 1a the developed profile does not move at all (shift below $10^{-4}$, here <<f:.0e>>). With an inlet that loses no heat by conduction, $\\zeta$ becomes $\\zeta + \\varepsilon$ with "
    "$\\varepsilon = 1/(GZ\\,Pe_L)$ = <<e:.4f>>, $Pe_L = \\varrho_fc_{pf}u_0L/\\Lambda_z$: the mean temperature shifts by $2\\varepsilon$, and the 2-D solution agrees with that closed form to below $10^{-4}$ (here <<g:.0e>>; the scheme carries the linear mean exactly, so this checks the inlet condition, not the accuracy). "
    "Fitting the standard model to that profile, with the inlet and wall temperatures known, returns a GZ that is <<c:.1f>> % too low, and the same $BI_D$ (change below $10^{-3}$, here <<b:.0e>>). "
    "\n\nThe bed length is not printed. It follows from GZ and $\\lambda_{bed}/\\lambda_f$ (from $Nu_{w0} = 17 \\pm 30$ %, p. 1473): $L/D$ = <<l1:.1f>> to <<l2:.1f>>, for which the change is <<c1:.1f>> to <<c2:.1f>> %. That is about the size of the printed σ(GZ), 6.6 %; "
    "it touches $\\Lambda_r$, and not $BI_D$.",
    f=abs(B["c9_fixed_shift"]), e=B["c9_eps"], g=abs(B["c9_gap"]), c=-100 * B["c9_GZ_change"], b=abs(B["c9_BD_change"]), l1=_b["hi"]["LD"], l2=_b["lo"]["LD"],
    c1=100 * B["c9_closed_hi"], c2=100 * B["c9_closed_lo"])

# %% [markdown]
# ## Validation
#
# The pymrm solution and the Bessel series are independent: a finite-volume march against an analytical sum. They share the equation
# and the boundary conditions, nothing of the numerics.

# %%
say("**pymrm against the series** (GZ 4.93, six radii from the axis to the wall). Largest error on 20, 40 and 80 cells: <<e1:.2e>>, <<e2:.2e>>, <<e3:.2e>> (threshold on 80 cells 5e-5). "
    "The order *against the series* is <<a:.3f>> to <<b:.3f>> (window 1.9 to 2.1). The order from the three grids alone (*self-convergence*) is <<s:.3f>>, and the value extrapolated from them agrees with "
    "the series to better than $10^{-6}$ (here <<x:.0e>>), so the limit is the right one. Round-off is far below the finest error (here <<r:.0e>>, from solving with a third of the wall flux and multiplying by 3).",
    e1=B["c1_err"][0], e2=B["c1_err"][1], e3=B["c1_err"][2], a=B["c1_order_min"], b=B["c1_order_max"], s=B["c1_self_order"], x=B["c1_limit_gap"], r=B["c1_noise"])
say("**In the fits.** Over the sums of squares, standard deviations, correlations and ratios of panels 9a, 9b and 10a, the pymrm profiles on 80 cells and the series differ by at most <<g:.1e>> relative (threshold 1e-3). "
    "The <<n:d>> rows of the check table use the series and closed forms, like the page's own series functions, so they guard the transcription and are not a second method.", g=B["route_gap"], n=len(_tab))
_BT = M.run(replace(M.C0, wall="temperature"), ("fits",), DATA)
say("**What the figures can show.** The constant wall temperature series does not fit Abb. 9 and 10a with the drawn wall line: its sums of squares are <<a:.2f>>, <<b:.2f>> and <<c:.2f>> times the print. "
    "With the wall temperature free as well it also reaches <<d:.0f>> K² on 10a (printed 370), but with an inferred inlet temperature of <<e:.0f>> °C.",
    a=_BT["fqs_rel_9a"], b=_BT["fqs_rel_9b"], c=_BT["fqs_rel_10a"], d=_BT["fqs_free_10a"], e=_BT["Tein_free_10a"])

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time and
# shows which claims fail.

# %%
def V(r):
    """Options of a value claim with relative tolerance ``r``."""
    return dict(rtol=r)


CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_order_min", "bound", dict(min=1.9, max=2.1, basis="theory", note="against the series; 20, 40, 80 cells")),
    ("c1_order_max", "bound", dict(min=1.9, max=2.1, basis="theory", note="against the series; 20, 40, 80 cells")),
    ("c1_self_order", "bound", dict(min=1.9, max=2.1, basis="theory", note="self-convergence of three grids")),
    ("c1_gap", "bound", dict(max=5e-5, basis=CH, note="largest error on 80 cells")),
    ("c1_limit_gap", "bound", dict(max=1e-6, basis=CH, note="extrapolated limit against the series")),
    ("c1_error_over_noise", "bound", dict(min=1e3, basis="theory", note="finest error over round-off")),
    ("route_gap", "bound", dict(max=1e-3, basis=CH, note="fit quantities, pymrm against series, three panels")),
    *[(f"fqs_rel_{k}", "bound", dict(min=0.9, max=1.1, basis=CH, note="sum of squares over the printed one, DIGITISED")) for k in M.SCORED],
    *[(f"{q}_{k}", "bound", dict(min=0.75, max=1.25, basis=CH, note="standard deviation over the printed one, DIGITISED"))
      for k in M.SCORED for q in ("sG_rel", "sB_rel")],
    *[(f"{q}_{k}", "value", V(1e-3)) for k in M.PANELS
      for q in ("fqs", "sG", "sB", "rho", "sa", "Tein", "sG_free", "sB_free", "Tein_free", "Tw_free", "printed", "rho_print")],
    *[(f"fqs_free_{k}", "value", V(1e-5)) for k in M.PANELS],
    *[(f"shift{i}_{k}", "value", V(1e-3)) for k in M.PANELS for i in (1, 2, 3)],
    ("ratio_9a", "bound", dict(min=2.0, basis=CH, note="sigma(aw)/sigma(Lr), covariance")),
    ("ratio_9b", "bound", dict(min=0.75, max=1.33, basis=CH, note="sigma(aw)/sigma(Lr), covariance")),
    ("ratio_10a", "bound", dict(max=1.0, basis=CH, note="sigma(aw)/sigma(Lr), covariance")),
    ("line_9a", "bound", dict(min=2.0, basis=CH, note="rms(h) BI_D/2")),
    ("line_9b", "bound", dict(min=0.75, max=1.33, basis=CH, note="rms(h) BI_D/2")),
    ("line_10a", "bound", dict(max=1.0, basis=CH, note="rms(h) BI_D/2")),
    *[(f"{q}_{k}_value", "value", V(1e-3)) for k in M.SCORED for q in ("ratio", "line")],
    ("gz_test_9a", "bound", dict(max=1.001, basis="theory", note="FQS with 4 GZ over FQS; developed")),
    ("gz_test_9b", "value", V(1e-3)), ("gz_test_10a", "value", V(1e-3)),
    ("drawn_rel", "value", V(1e-3)),
    *[(f"ratio_qw_{k}", "value", V(1e-3)) for k in M.SCORED],
    ("c4_flip_10a", "value", V(1e-3)), ("c5_qw_low", "value", V(1e-3)), ("c5_qw_high", "value", V(1e-3)),
    ("c4_Pe_qw_Dd3", "value", V(1e-3)), ("c4_Pe_qw_Dd10", "value", V(1e-3)),
    *[(f"bd_{e}_{k}", "value", V(1e-3)) for e in ("lo", "hi") for k in M.SCORED],
    *[(f"parabola_{k}", "value", V(1e-4)) for k in M.SCORED],
    ("ratio_free3_9b", "value", V(1e-3)), ("ratio_free3_10a", "value", V(1e-3)),
    *[(f"{n}_read{q}", "value", V(1e-3)) for n in ("rms", "rms9a") for q in "ABC"], ("shift2C_9b", "value", V(1e-3)),
    *[(n, "value", V(1e-4)) for n in ("c8_rel_lo", "c8_rel_hi", "c8_needed_rel", "c8_Dd_flip_rel", "c8_Pe_back", "c8_Pe_back_rel")],
    ("c5_star", "value", V(1e-6)), ("c5_star_tw", "value", V(1e-6)), ("c5_star_tw_cov", "value", V(1e-6)), ("c5_S", "value", V(1e-6)),
    ("ratio_10b", "value", V(1e-3)), ("rho_linear_10b", "value", V(1e-3)),
    ("c5_line_Lr", "value", V(1e-4)), ("c5_line_aw", "value", V(1e-4)),
    ("c5_star_share", "value", V(1e-6)),
    ("c5_dev_a", "bound", dict(min=-0.06, max=0.06, basis=CH, note="crossing at GZ 1 against 2/rms(h)")),
    ("c5_dev_b", "bound", dict(min=-0.06, max=0.06, basis=CH, note="crossing at GZ 5 against 2/rms(h)")),
    ("c5_cross_a", "value", V(1e-3)), ("c5_cross_b", "value", V(1e-3)),
    ("c5_low", "value", V(1e-3)), ("c5_high", "value", V(1e-3)),
    ("c5_cross_10", "value", V(1e-3)), ("c5_cross_20", "value", V(1e-3)),
    ("c4_Pe_Dd3", "value", V(1e-3)), ("c4_Pe_Dd10", "value", V(1e-3)),
    ("mc_gap", "bound", dict(max=0.03, basis=CH, note="20000 draws, seeded; sampling error below 1 %")),
    ("c6_Dd3", "bound", dict(min=0.295, max=0.505, basis=CH, note="rounds into the printed 30 to 50 %")),
    ("c6_Dd10", "bound", dict(min=0.295, max=0.505, basis=CH, note="rounds into the printed 30 to 50 %")),
    ("c6_Dd3_value", "value", V(1e-9)), ("c6_Dd10_value", "value", V(1e-9)), ("c6_Dd30", "value", V(1e-9)),
    ("c6_T_Dd3", "value", V(1e-6)), ("c6_T_Dd10", "value", V(1e-6)), ("c6_Dd_10pct", "value", V(1e-9)),
    ("c7_joint", "bound", dict(max=0.010, basis=CH, note="DIGITISED Abb. 8, 23 points, one fitted constant")),
    ("c7_joint_value", "value", V(1e-4)), ("c7_K", "value", V(1e-4)),
    *[(f"c7_rms_Dd{Dd}", "value", V(1e-4)) for Dd in (3, 10, 30)],
    ("abb6", "value", V(1e-4)), ("abb7", "value", V(1e-4)), ("abb6_ratio", "value", V(1e-4)), ("abb7_ratio", "value", V(1e-4)),
    ("c8_needed", "bound", dict(min=M.NU_T, basis="theory", note="above the largest developed alpha D/Lr: no solution")),
    ("c8_needed_value", "value", V(1e-6)), ("c8_flip", "value", V(1e-6)), ("c8_Dd_flip", "value", V(1e-6)),
    *[(f"c8_{w}_{t}", "value", V(1e-6)) for w, ts in (("q", ("10p", "10m", "33p", "33m")), ("T", ("10p", "10m", "33p"))) for t in ts],
    ("c9_gap", "bound", dict(min=-1e-4, max=1e-4, basis="theory", note="2-D mean shift minus 2 eps")),
    ("c9_fixed_shift", "bound", dict(min=-1e-4, max=1e-4, basis="theory", note="2-D mean shift with Eq. 1a")),
    ("c9_BD_change", "bound", dict(min=-1e-3, max=1e-3, basis="theory", note="refit of the 2-D profile")),
    ("c9_GZ_change", "value", V(1e-4)), ("c9_eps", "value", V(1e-4)),
    ("c9_closed_lo", "value", V(1e-4)), ("c9_closed_hi", "value", V(1e-4)),
    ("c10_q", "bound", dict(max=1e-12, basis="identity", note="additive rule at constant flux, developed; holds by construction")),
    ("c10_T", "value", V(1e-6)), ("c10_T_at", "value", V(1e-3)),
]


def derive(R):
    """Claim values from a result dictionary (``x_value`` shares its source with the verdict ``x``)."""
    return {**R, **{n: R[n[:-6]] for n, _, _ in SPEC if n.endswith("_value") and n[:-6] in R}}


D0 = derive(B)
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(D0[name]), **opt)

# %%
C = M.C0
ROWS = [  # (label, configuration, studies rerun)
    ("backward Euler instead of SDIRK2", replace(C, scheme="euler"), ("model", "routes")),
    ("last cell value used as T(R)", replace(C, wall_read="cell"), ("model", "routes")),
    ("wall flux 1 % low in the pymrm route", replace(C, wall_flux=0.99), ("model", "axial")),
    ("march in single precision", replace(C, dtype="float32"), ("model",)),
    ("reading: constant wall temperature series", replace(C, wall="temperature"), ("fits",)),
    ("reading: the printed BI_D is BI", replace(C, bi_factor=2.0), ("fits",)),
    ("residual variance not divided by N - 2", replace(C, divide_dof=False), ("fits",)),
    ("correlation of GZ and BI set to 0", replace(C, correlated=False), ("fits", "weak")),
    ("slope and intercept exchanged", replace(C, exchange=True), ("fits",)),
    ("reading B: qw and Tw fixed in the shifted sums", replace(C, shift_reading="B"), ("fits",)),
    ("reading C: BI (1 - sigma) in the shifted sums", replace(C, shift_reading="C"), ("fits",)),
    ("printed sums for BI - sigma and both exchanged", replace(C, fqs_columns=(1, 3, 2)), ("fits", "readings")),
    ("GZ multiplied by 40 instead of 4", replace(C, gz_test=40.0), ("fits",)),
    ("sensor radii spread evenly in r", replace(C, radii="even_r"), ("crossing", "scope", "noise")),
    ("free parabola a + b r instead of a + b r^2", replace(C, power=1.0), ("weak",)),
    ("sensitivity: sums within 5 % instead of 10 % of the print", replace(C, sum_window=0.05), ("weak",)),
    ("printed standard deviations read 10 % high", replace(C, sigma_scale=1.1), ("readings",)),
    ("wall temperature read with twice the noise of one sensor", replace(C, sw=2.0), ("crossing",)),
    ("crossing taken at GZ 10 and 20", replace(C, gz_cross=(10.0, 20.0)), ("crossing",)),
    (f"profile read as a line at GZ {M.BOX['9b']['GZ']:g} instead of {C.gz_line:g}", replace(C, gz_line=M.BOX["9b"]["GZ"]), ("scope",)),
    ("core constants 8 and 5.78 exchanged", replace(C, nu_q=M.NU_T, nu_T=M.NU_Q), ("limits", "share")),
    ("5 d/D left out of Eq. 11", replace(C, b1=0.0), ("share", "abb8", "overall", "hennecke")),
    ("the 1.3 of Eq. 11 read as 2.0", replace(C, b0=2.0), ("share", "overall", "hennecke")),
    ("f(D/d) = 1 in Eq. 8", replace(C, dd_dependent=False), ("abb8", "pe_cross")),
    ("reading: Abb. 8 as log mean at constant wall temperature", replace(C, share_kind="temperature"), ("abb8",)),
    ("given Lr 7 % off instead of 9.2 and 9.0 %", replace(C, e_minus=-0.07, e_plus=0.07), ("overall", "hennecke")),
    ("inlet of Eq. 1a in the 2-D solve", replace(C, inlet="fixed"), ("axial",)),
    ("upwind convection in the 2-D solve", replace(C, central=False), ("axial",)),
    ("Lz = 2 Lr", replace(C, lz_ratio=2.0), ("axial",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, float(Db[name]))))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<58} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<58} {len(hit):6d}  " + "; ".join(
        f"{m_}: (here {x_:.0f})" if m_ == "c1_error_over_noise" else f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **Limits of the page.** The inferred inlet temperatures are the page's, not the paper's. The rule for the crossing holds for a developed profile, a known constant wall flux, a wall temperature known without error and
# equal noise at every sensor and sensors spread evenly over the cross-section; sensors spread evenly in $r$ move it (break table). The correlations 10 and 11 are
# compared with the wall shares of Abb. 6 and 7 and with the curves of Abb. 8; the measured shares of Abb. 8 are not digitised, and the paper's finding that $\alpha_w$ does not depend on the bed length (Abb. 13) is not examined. The straight-line form is
# elementary regression, and no novelty is claimed for it.

# %% [markdown]
# ## What pymrm adds
#
# For constant coefficients the Bessel series does the whole job, and the fits and statistics are NumPy and SciPy. pymrm supplies the radial and axial
# operators (`construct_grad`, `construct_div` with `nu=1`, `construct_convflux_upwind`), the wall value from the flux condition, and the checks
# `observed_orders` and `find_roots`. On this page the numerical model checks the closed-form shift of the axial term in R6. It would also be needed for a radial velocity
# profile or a conductivity that varies with $r$, for which this series does not hold.

# %% [markdown]
# ## Reuse

# %%
assert all(abs(B[f"c8_T_{t}"]) > abs(B[f"c8_q_{t}"]) for t in ("10p", "10m", "33p"))
say(r"""- **Before trusting a fitted wall coefficient from a bed with constant wall flux, plot $T_w - T$ against $(1 - (r/R)^2)/2$.** A developed profile is then a straight line with intercept $\dot q_w/\alpha_w$. At larger GZ the points still lie close to a line (R² <<r2:.3f>> at GZ <<g:g>>), but it gives $\Lambda_r$ too high and $\alpha_w$ too low: at GZ <<g9:g>> (Abb. 9b) by <<l9:.0f>> % and <<a9:.0f>> %, at GZ <<g:g>> by <<l:.0f>> % and <<a:.0f>> % (exact profile, $BI_D$ <<bd:g>>, the radii of Abb. 9b; Abb. 9a, 9b and 10a stand at GZ <<ga:g>>, <<g9:g>> and <<gc:g>>). Your $GZ = \varrho_fc_{pf}u_0D^2/(4\Lambda_rL)$ needs a $\Lambda_r$ from elsewhere: that of the slope is too high and makes GZ look smaller. For a developed profile with the flux and $T_w$ known and equal noise at the sensors,
  the ratio of the two relative uncertainties is `rms_h(x) * BI_D / 2`, $x = r/R$ of your sensors and $BI_D = \alpha_wD/\Lambda_r$; an uncertain $T_w$ makes it larger (see The published model).
  At constant wall temperature the profile is a Bessel function: it looks nearly straight, but the intercept does not give $\alpha_w$.
- **Quote the correlation of the two fitted groups,** or the standard deviation of $\alpha_w$ itself. The standard deviations of GZ and BI alone do not give it.
- **Do not back $\alpha_w$ out of an overall coefficient** when the wall share is small: `alpha_w_error(Dd, e)` gives the error at Pe → 0, developed, for a relative error `e` of $\Lambda_r$, with the $BI_D$ of Eq. 11 and a constant wall flux; for a constant wall temperature pass `wall="temperature"`, where the error is larger (in each of the three cases computed above). At constant flux a conductivity too low by more than the wall share allows leaves no wall coefficient, and the function raises a `ValueError` (at constant wall temperature it also stops with an error).
- **Another profile:** for the ratio alone, with the inlet and wall temperatures known, `ratio_cov(x, GZ, BD)` with $x = r/R$ of your sensors is enough. For the whole table, add your Pe, D/d, GZ, BI_D, standard deviations, four sums of squares and $T_w$ to `BOX` under a name (keys `Pe`, `Dd`, `GZ`, `BD`, `sG`, `sB`, `FQS`, `Tw`) and call `panel_fit(name, x, T)`. The studies use only the paper's panels; leave `R_MM` as it is, it scales their radii. **Another correlation:** set the 1.3 and the 5 of Eq. 11 and the Prandtl number with `Config(b0=..., b1=..., Pr=...)` and pass it as `cfg`, for example `M.run(cfg, ("share", "overall", "hennecke"), DATA)`. Do not use `abb8` and `pe_cross` with it: they fit $K_\infty$ again to curves that the paper computed with the printed correlation; `bi_d0`, `bi_d` and the studies read the 1.3 and the 5 from there only. Changing the defaults of `Config` instead stops the notebook at its check table, which holds the values of the printed correlations. The other constants are numbers in the code: the 0.19, 0.75 and 0.42 of Eq. 10 in `bi_d`, $L/D$ = 3 as the default of `LD` in `graetz`, $\lambda_{bed}/\lambda_f$ = 10 as the default of `lb` in `lam_ratio`, `bi_d` and `graetz`, and $f(D/d)$ in `f_dd`. For a velocity profile, multiply the time term of `RadialMarch` by $u(r)/u_0$.
- **Related pages:** `A3.15` (constant wall temperature with a parabolic velocity; its plug-flow case has the first root <<j:.4f>>, squared the <<nu:.3f>> of Eq. 3), `A3.12` (the stagnant conductivity of a bed, the $\lambda_{bed}$ of Eq. 8), `D2.5` (axial conduction in a bed).""",
    g9=M.BOX["9b"]["GZ"], l9=100 * B["line_Lr_9b"], a9=-100 * B["line_aw_9b"], g=M.C0.gz_line, l=100 * B["c5_line_Lr"], r2=B["line_r2"], a=-100 * B["c5_line_aw"],
    bd=M.BOX["9b"]["BD"], ga=M.BOX["9a"]["GZ"], gc=M.BOX["10a"]["GZ"], j=M.NU_T ** 0.5, nu=M.NU_T)

# %%
# Numbers written in the opening, tied to their claims.
claims.says("6.9", "c5_star")
claims.says("3.1", "c5_star_tw")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

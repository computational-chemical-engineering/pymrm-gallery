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
# title: "Billet and Schultes (1999): packed-column load limits as one film balance"
# description: "A film balance solved with pymrm, with a gas resistance that does not depend on the holdup, returns the loading and flooding equations; the flooding velocity and holdup follow from the film's turning point, the flooding condition of the authors' 1995 paper, while the zero-gradient condition of the 1999 paper gives the velocity only with the gas pressure gradient on the film."
# categories: [sec:A, struct:S3, struct:S10, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Billet and Schultes (1999): packed-column load limits as one film balance
#
# **Catalog ID:** `A3.9` · **Structures:** `S3`, `S10` · **Tier:** T1
#
# In a packed column the rising gas begins to hold back the trickling liquid at the loading point, and above the
# flooding point the liquid can no longer run down against it; Billet and Schultes (1999) give closed equations for both
# limits, and for the holdup, the pressure drop and the mass transfer between them. **One film gives the equations of
# both limits: in a laminar liquid film under the shear of the gas, with a resistance that does not depend on the
# holdup, loading is the point where the surface of the film stands still, and flooding is the highest gas velocity for
# which the film has a solution at the given liquid load, the condition that the authors themselves state in their paper of 1995.** Run from the
# printed constants, the equations return the flood points of the authors' calculated curves within 2.2 % and the
# markers of the pressure-drop figure with a mean deviation of 10 % at the three liquid loads inside the range of the
# authors' pressure-drop data and 17 % at the five higher ones. Between loading and flooding, take the holdup of Eq. 12
# also in the mass transfer equation (Eq. 16), as the authors' worked example of 1995 does. With the
# constants that the paper does not print taken from each curve below the loading point, the largest number of transfer
# units per metre up to 0.97 of the flood end is then 0.90 to 1.04 times the largest on the curves that the authors
# calculated. Eq. 16 as printed, with the holdup of Eq. 11, is already 7 to 23 % above these curves at 0.8 of flooding,
# and close to flooding it gives 1.70 to 1.89 times their largest value, and so a column that is too short there. The film, its
# conditions and the equations are the authors'; this page solves the film with pymrm, tests the condition that the
# paper of 1999 names, and scores the equations on the paper's figures and on the worked example of 1995.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.29.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A3.9-billet-schultes-packed-column-load-limits"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, newton through continuation, and
# checks.find_roots and checks.check_jacobian. numpy and scipy: the printed algebra and the fits.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import checks
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# In a packed column the liquid runs down over the packing while the gas rises. At low gas load the gas hardly
# matters to the liquid. From the **loading point** on, the shear of the gas holds the liquid back and the
# holdup grows. At the **flooding point** the column can no longer be operated. A designer needs both limits,
# and the pressure drop and the transfer efficiency between them.
#
# The paper describes the packing by a model that "approximates the void volume of dumped packings or of an
# arranged packing by vertical, parallel flow channels" (p. 504), with a liquid film on the walls. The
# differences between packings go into constants: Table 2 lists 69 packings.
#
# The 1999 paper names the condition behind each load limit. "At the loading point, the velocity at the interface is
# zero" (p. 503). Flooding is reached when the shear is "sufficient to entrain the entire liquid to the top of
# the column"; this "means mathematically that the velocity gradient of the liquid film becomes zero at the
# interface to the dumped packing", and equations (36) to (40) "can be derived from this condition" (p. 503).
# It says this of Eqs. 36 to 40; for the flooding holdup of Eq. 13 (p. 499) it names no condition.
#
# The authors' 1993 and 1995 papers print the film and the conditions. Billet and Schultes (1993, Chem. Eng. Technol. 16, 370, pp. 370 to 371)
# balance gravity, friction in the film and the shear of the gas on a laminar film, neglecting inertia, and take zero velocity at the film surface as the loading point.
# Billet and Schultes (1995, Chem. Eng. Technol. 18, 371, p. 373) write of the flood point that the curves of holdup against gas velocity
# "become vertical at the flood point, and the condition du_V/dh_L = 0 can thus be formulated", add du_L/dh_L = 0, and state that "these conditions allow Eqs (10) and (11)
# to be derived for the gas and liquid velocities at the flood point ... and Eq. (12) for the liquid holdup h_L,Fl if the L/V ratio is constant" (the paper refers to its references 3 to 5 for this; they were not read). Their Eqs. 10 and 12 are
# Eqs. 36 and 13 of the 1999 paper. The first of these conditions is the turning point of the film used below. The papers print the film, the conditions and the results, not the steps from the flooding conditions to Eqs. 13 and 36,
# and name no gas pressure gradient on the film. This page carries out the steps on a solved film and tests the condition that the 1999 paper names.

# %% [markdown]
# ## The published model
#
# Equation numbers are those of the paper. $u_V$ and $u_L$ are superficial velocities, $L$ and $V$ mass flows,
# $F_V = u_V\sqrt{\rho_V}$. The name *flow parameter*, $FP = (L/V)\sqrt{\rho_V/\rho_L}$, follows p. 503.
#
# **Load limits (p. 499, 503).** Loading (subscript S):
#
# $$h_{L,S} = \left(\frac{12\,\nu_L u_L a^2}{g}\right)^{1/3} (11), \qquad
#   u_{V,S} = \sqrt{\frac{g}{\psi_S}}\,(\varepsilon - h_{L,S})\sqrt{\frac{h_{L,S}}{a}}\sqrt{\frac{\rho_L}{\rho_V}} \quad (31)$$
#
# (31 is written here with $h_{L,S}$ inserted, and 13 below with $\nu_L u_L$ for the paper's $\nu_L (L/V)(\rho_V/\rho_L)u_{V,Fl}$). Flooding (subscript Fl), with $\varepsilon/3 \le h_{L,Fl} \le \varepsilon$:
#
# $$h_{L,Fl}^3(3h_{L,Fl} - \varepsilon) = \frac{6}{g}a^2\varepsilon\,\nu_L u_L \quad (13), \qquad
#   u_{V,Fl} = \sqrt2\sqrt{\frac{g}{\psi_{Fl}}}\,\frac{(\varepsilon - h_{L,Fl})^{3/2}}{\varepsilon^{1/2}}
#   \sqrt{\frac{h_{L,Fl}}{a}}\sqrt{\frac{\rho_L}{\rho_V}}.$$
#
# The last equation has no number in the paper; the text calls it (36). The resistance coefficients are
# $\psi_S = (g/C_S^2)[FP\,(\eta_L/\eta_V)^{0.4}]^{-2n_S}$ (32) and
# $\psi_{Fl} = (g/C_{Fl}^2)[FP\,(\eta_L/\eta_V)^{0.2}]^{-2n_{Fl}}$ (37). The low-$FP$ branch has $n_S = -0.326$,
# $n_{Fl} = -0.194$ and the constants of Table 2 (34, 39). The high-$FP$ branch has $n_S = -0.723$,
# $C_S = 0.695\,C_{S,Tab}(\eta_L/\eta_V)^{0.1588}$ (35) and $n_{Fl} = -0.708$,
# $C_{Fl} = 0.6244\,C_{Fl,Tab}(\eta_L/\eta_V)^{0.1028}$ (40). Both printed inequalities include $FP = 0.4$.
#
# **Between the limits (p. 499).** At fixed liquid load and fixed limit references, the increments in holdup and interfacial area scale with the 13th power of the gas load:
# $h_L = h_{L,S} + (h_{L,Fl} - h_{L,S})(u_V/u_{V,Fl})^{13}$ (12), and the same form for $a_{Ph}/a$ (14), between
#
# $$\frac{a_{Ph}}{a} = 1.5\,(a d_h)^{-0.5}\left(\frac{u_L d_h}{\nu_L}\right)^{-0.2}
#   \left(\frac{u_L^2\rho_L d_h}{\sigma_L}\right)^{0.75}\left(\frac{u_L^2}{g d_h}\right)^{-0.45} (9), \qquad
#   \frac{a_{Ph,Fl}}{a} = 10.5\left(\frac{\sigma_L}{\sigma_W}\right)^{0.56}\times[\text{the same groups}]\ (15).$$
#
# **Transfer (p. 499).** $HTU_{OV} = u_V/(\beta_V a_{Ph}) + (m_{yx}\dot V/\dot L)\,u_L/(\beta_L a_{Ph})$ (5), with
# $\beta_L a_{Ph} = C_L 12^{1/6}\,\bar u_L^{1/2}(D_L/d_h)^{1/2}a\,(a_{Ph}/a)$ (6), $\bar u_L = u_L/h_L$ (7) and a
# gas-side coefficient (8). Above the loading point
#
# $$\bar u_L = \left(\frac{g\rho_V^2u_V^2}{12\,\eta_L a^2\rho_L}\right)^{1/3}\left(\frac LV\right)^{2/3} B, \qquad
#   B = 1 - \left(\frac{u_V - u_{V,S}}{u_{V,Fl} - u_{V,S}}\right)^2 \quad (16).$$
#
# The factor before $B$ is $u_L/h_{L,S}$. Eqs. (6) and (16) together therefore put $B^{1/2}$ into $\beta_L$. The 1995 paper (p. 376) prints Eq. 31, its counterpart of (16), in two forms: $u_L/h_L$ times the bracket, and
# the closed form of (16), which has $u_L/h_{L,S}$; its worked example (p. 379) uses $u_L/h_L$ with $h_L$ of its Eq. 27, the holdup of (12).
#
# **Pressure drop (p. 500, 503).** $\Delta p/H = \psi_L\,a\,(\varepsilon - h_L)^{-3}\,(F_V^2/2)/K$ (28), with the
# dry coefficient $C_{P,0}(64/Re_V + 1.8/Re_V^{0.08})$ times
# $[(\varepsilon - h_L)/\varepsilon]^{1.5}(h_L/h_{L,S})^{0.3}\exp(C_1\sqrt{Fr_L})$, $C_1 = 13300/a^{3/2}$ (29).
#
# **The film behind the load limits** (the film, its integral for $\beta = 0$ (Eq. 8 of the 1993 paper) and the conditions are those of the 1993 and 1995 papers; the algebra of the flooding point, the film with $\beta = 1$ and the solve are this page's). A laminar film of thickness
# $s = h_L/a$ on a vertical wall carries its own weight and the shear $\tau$ of the gas at its surface. The gas
# force on the film per volume of column is $\tau a = (\varepsilon - h_L)\Delta p/H$, with $\Delta p/H$ in the form of (28)
# without the wall factor, so $\tau = \psi\rho_V u_V^2/[2(\varepsilon - h_L)^2]$. With $\eta = y/s$ from the wall, $H = h_L/\varepsilon$,
# $U = u\,\nu_L a^2/(g\varepsilon^2)$, $W = \nu_L a^2u_L/(g\varepsilon^3)$ and $k = \psi\rho_V u_V^2a/(2g\rho_L\varepsilon^3)$:
#
# $$U'' = -H^2\left[1 - \beta\frac{k}{(1-H)^3}\right], \quad U(0) = 0, \quad U'(1) = -\frac{kH}{(1-H)^2}, \quad H\int_0^1U\,d\eta = W.$$
#
# $\beta = 0$: gravity and shear only. $\beta = 1$: the gas pressure gradient also acts on the film. The papers name the shear of the gas (1999, p. 499 and 503; 1993, p. 370; 1995, p. 371)
# and do not mention the gas pressure gradient on the film. For $\beta = 0$ the integral gives $W = H^3/3 - kH^2/[2(1-H)^2]$, and
#
# - **zero surface velocity**, $U(1) = 0$: $W = H^3/12$ and $k = H(1-H)^2/2$. These are (11) and (31);
# - **the turning point**, $dk/dH = 0$ at fixed $W$: $W = H^3(3H-1)/6$ and $k = H(1-H)^3$. These are (13) and (36);
# - **zero gradient at the wall**, $U'(0) = 0$: $k = H(1-H)^2$ and $W = -H^3/6$. This is neither (36) nor (13).
#
# The turning point is the largest gas velocity at which this film still carries the given liquid load down, with a
# resistance coefficient that does not depend on the holdup; it is the condition $du_V/dh_L = 0$ of the 1995 paper at a given liquid load.
#
# **Zero gradient at the wall with the gas pressure gradient on the film** ($\beta = 1$, also derived on this page). The
# shear equals the net weight of the film, $\tau = (\rho_Lg - \Delta p/H)\,h_L/a$, and the gas force gives
# $\Delta p/H = \tau a/(\varepsilon - h_L)$. Eliminating $\Delta p/H$:
#
# $$\tau = \frac{\rho_Lg\,h_L(\varepsilon - h_L)}{a\,\varepsilon} = \frac{\psi\rho_Vu_V^2}{2(\varepsilon - h_L)^2}
#   \quad\Rightarrow\quad u_V^2 = \frac{2g}{\psi}\frac{\rho_L}{\rho_V}\frac{h_L(\varepsilon - h_L)^3}{a\,\varepsilon},$$
#
# which is Eq. 36, or $k = H(1-H)^3$. The flow of this film is $W = -H^3(1-H)/6$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $U, H, k, W, \beta$ | film variables above | `Film` |
# | $h_{L,S}, h_{L,Fl}, h_L$ | theoretical holdup, (11), (13), (12) | `Column.h_S`, `h_Fl`, `h_L` |
# | $u_{V,S}, u_{V,Fl}$ | load limits at given $u_L$, or at given $FP$ | `Column.u_S`, `u_Fl`, `at_ratio` |
# | $\Delta p/H$ | pressure drop, (23) to (30) | `Column.dp` |
# | $a_{Ph}/a$ | interface, (9), (14), (15) | `Column.area`, `area_ratio` |
# | $q$ | power of $B$ in $\beta_L$ (1/2 as printed) | `Panel.curve` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** the empirical exponents and coefficients in the paper's correlations; $a$, $\varepsilon$ and the constants of Table 2; the conditions of
# Figs. 3 and 4 (p. 502); the liquid-load ranges of Table 1 (p. 499) of 4.88 to 144 m³/(m² h) for the load limits and
# 0.61 to 60.1 for the pressure drop; the average deviations of Table 3 (p. 503): 5 % for the load limits, 6.7 % for the
# holdup, 9.1 % for the pressure drop; a minimum of 0.03 kg/s² for $\sigma_L$ in (9) and (15) (p. 500); the load limits for a given flow ratio $L/V$ (Eqs. 13, 33 and 38;
# "the relations for a given L/V ratio can only be solved by iteration", p. 503). The worked example of the 1995 paper (pp. 378 and 379) takes the loading and flooding velocities at the flow ratio of the operating point,
# and $h_{L,Fl}$ and $a_{Ph,Fl}$ at its liquid load.
#
# **Not printed:** the value of $g$ and the numerical fluid-property inputs for the systems in Figs. 3 and 4. The paper does not say in words which flow ratio belongs to a point of a curve drawn at one liquid load; the page takes that of the
# point, as the worked example does, and the alternatives tables give the liquid load of the curve as well.
#
# **CHOSEN by the page:**
#
# - $g = 9.81$ m/s²; rounded properties typed in by the page: air at 1 bar and water at 20 °C (Table 2 and Fig. 3 b, c) and
#   6 °C (Fig. 4; the caption gives 6 °C for the gas only); for Fig. 3 a an ideal gas of 109.37 kg/kmol at 55 °C and
#   67 mbar, $\eta_V = 7.7\times10^{-6}$ Pa s, $\rho_L = 942$ kg/m³, $\nu_L = 0.52\times10^{-6}$ m²/s, and mass $L/V = 1$ for
#   the printed molar ratio of 1;
# - a resistance coefficient $\psi$ that does not depend on $h_L$ when the turning point is taken, as in Eq. 37, which has no holdup in it.
#   The choice matters: R1 gives the turning point with the holdup factors of Eq. 29 in $\psi$;
# - in Fig. 3 a, one flow ratio $L/V$ for the whole curve, which then has one loading and one flooding point;
# - the 50 mm Hiflow row with $a = 117.1$ m²/m³ as the plastic ring of Fig. 3 b (see *The data*);
# - in Fig. 3 a and c two lumps, one for the gas side and one for the liquid side, **fitted** to the drawn curve below the
#   loading point, and in Fig. 3 b the plateau 3.00 1/m **read** from the drawn curve. They replace the
#   diffusivities and the equilibrium slope, which are not printed, and their size is not interpreted;
# - Fig. 3 is scored up to 0.97 of the drawn flood end, and Fig. 4 is also compared at a pressure drop of 700 Pa/m;
# - the loads 10, 20, 40 and 60 m³/(m² h) and the flow parameters 0.01 to 0.4 at which Table 2 is scanned;
# - every threshold of a verdict.
#
# **How the thresholds were set.** All were set after a separate planning calculation with the same equations and data,
# so they are fixed before this page's run but not before any run. The window of 0.97 came after a first score over the whole drawn
# curve, where the near-vertical tail dominates; both results are printed below. The level of 700 Pa/m replaced 800,
# which lies above the last marker at 45.3 m³/(m² h). The bound on the coefficient 12 was widened from 1e-9 to 1e-8 when
# the planning run gave 1.5e-9.
#
# **Assumptions of the model:** a smooth laminar film on vertical walls, fully wetted, with one mean thickness. The paper itself
# says that this "theoretical column holdup" "deviates from the real column holdup" (p. 504) and gives separate
# equations (41) to (44) for the real one.

# %%
C0 = M.C0
for name, f in (("air/water 20 C", C0.aw), ("air/water 6 C", C0.fig4), ("Fig. 3 a", C0.organic)):
    print(f"{name:15s} rhoV {f.rhoV:.5g} kg/m3, etaV {f.etaV:.3g} Pa s, rhoL {f.rhoL:.5g} kg/m3, "
          f"etaL {f.etaL:.4g} Pa s, sigmaL {f.sigL:g} N/m")
print(f"g {C0.g} m/s2; film grids {M.GRIDS}; scan of FP {M.FPS}")

# %% [markdown]
# ## The data
#
# - **Tables 2a and 2b** (p. 501, 502): 69 packings, typed from the page image. The third Hiflow row (50 mm, 6815 1/m³,
#   $a = 117.1$ m²/m³) stands in the Metal block, but its void fraction, $C_S$ and $C_{Fl}$ are those of the plastic row
#   "50 hydr."; the page reads it as the plastic ring, a probable misprint.
# - **Fig. 4** (p. 502), DIGITISED: 136 markers of pressure drop against gas load at nine liquid loads, Raschig Super-Ring
#   No. 2, metal, water/air. The paper does not say that these markers are measured, nor whether they were used to fit the constants of
#   this ring, so the independence of the comparison is unknown.
# - **Fig. 3** (p. 502), DIGITISED: three curves labelled "Model calculated curve", and the points labelled "Experimental
#   data", drawn here for context.
#
# Fig. 2 cannot be run: its liquid loads and the constants of its 90 mm ring are not printed. The check values come from an
# independent script, not from the page.

# %%
FILES = ("billet-1999-table2-packings.csv", "billet-1999-fig3-model-curves.csv",
         "billet-1999-fig3-measured.csv", "billet-1999-fig4-markers.csv")
TAB, FIG3, MEAS, FIG4 = (load_data(f, page=PAGE) for f in FILES)
for f in (*FILES, "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
CTX = M.Context(TAB, FIG3, FIG4)
print(f"{len(TAB)} packings, {len(CTX.loaded)} with C_S and C_Fl; {len(FIG4)} markers in Fig. 4; "
      f"{len(FIG3)} points on the curves of Fig. 3, {len(MEAS)} experimental points")
_err = lambda f: load_meta(f, page=PAGE)["acquisition"]["estimated_error"].replace("+-", "±")   # noqa: E731
say("**Reading errors, from the sidecars.** Fig. 4: " + _err(FILES[3]) + ". Fig. 3, curves: " + _err(FILES[1]) + ". Two readings of the tail of "
    "panel b differ by about <<t:.2f>> in $F_V$, equivalent to about <<e:.1f>> % of the smallest drawn flood end. These errors are small against the ratios and the mean "
    "deviations scored below. They are not small against the distance to a threshold where a verdict is close to it.",
    t=M.TAIL_READ, e=100 * M.TAIL_READ / min(M.FLOOD_END.values()))

# %% [markdown]
# ## PyMRM implementation
#
# pymrm solves the film (`Film` in `model.py`). NumPy and SciPy evaluate the printed correlations and perform the page's fits and comparisons.
#
# - **Operators.** `construct_grad` and `construct_div` on $n$ uniform cells across the film, shape `(n, 1)`, Cartesian.
#   Boundary conditions use the outward normal: $U = 0$ at the wall is `{"a": 0, "b": 1, "d": 0}`; at the surface the
#   operator is built for a unit gradient, `{"a": 1, "b": 0, "d": 1}`, and its constant vector is multiplied by the shear,
#   so the operators are assembled once.
# - **The coupled system.** The unknowns are the $n$ velocities and the holdup, closed by the liquid load (structure S3 with
#   one algebraic row). `continuation` follows it in $k$ from the film without gas, with `newton` and the exact Jacobian. It
#   cannot pass a turning point (S10) and is expected to stop there.
# - **The turning point.** At given $H$ the discrete balance is linear in the velocities and $k$, so two solves with the operator
#   serve every state, and $dk/dH$ follows by implicit differentiation. `checks.find_roots` scans from just above the no-gas holdup
#   to $H = 0.95$. The page raises unless the scan returns one root and no failed brackets.
#
# Every row of the check table must agree within its tolerance before the Results section.

# %%
B, TIMES = {}, {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), CTX))
    TIMES[name] = time.time() - _s
LOADLIM = M.run(replace(C0, ratio_refs=False), ("fig4", "ends", "fig3", "step", "fit", "example"), CTX)     # references at the liquid load of the curve
CAPTION = M.run(replace(C0, ratio_refs=False, fig4_geometry=(98.0, 0.98)), ("fig4",), CTX)
with contextlib.redirect_stdout(io.StringIO()):          # its message carries a round-off digit; printed below
    CHECK = assert_check_values(M.check_rows(CTX, {**B, **LOADLIM}, CAPTION), page=PAGE)   # the independent script has the references at the liquid load
_rtol = load_data("check_values.csv", page=PAGE).set_index("name").rtol
print(f"{len(CHECK)} of {len(_rtol)} check values reproduced, each within its rtol "
      f"(here worst |deviation|/rtol {max(abs(CHECK[n]) / _rtol[n] for n in CHECK):.2f})")

# %%
# The comparisons again, at the alternatives of what the page chose
_s = time.time()
ALT4 = {"page: Table 2 geometry, liquid 6 °C, wall factor, limits at $L/V$": C0,
        "caption geometry (98, 0.98)": replace(C0, fig4_geometry=(98.0, 0.98)),
        "liquid 20 °C": replace(C0, fig4=M.air_water(6, 20)),
        "caption geometry, liquid 20 °C": replace(C0, fig4=M.air_water(6, 20), fig4_geometry=(98.0, 0.98)),
        "gas and liquid 20 °C": replace(C0, fig4=M.air_water(20, 20)),
        "no wall factor": replace(C0, d_S=None),
        "limits at the liquid load of the curve": replace(C0, ratio_refs=False)}
R4 = {k: M.run(c, ("fig4",), CTX) for k, c in ALT4.items()}
organic = M.chlorobenzene_ethylbenzene
ALT3 = {"page: window 0.97": C0, "window 0.95": replace(C0, window=0.95), "window 0.99": replace(C0, window=0.99),
        "whole drawn curve": replace(C0, window=1.001),
        "a: liquid density 5 % lower": replace(C0, organic=organic(rhoL=895.0)),
        "a: liquid density 5 % higher": replace(C0, organic=organic(rhoL=989.0)),
        "a: liquid viscosity 20 % lower": replace(C0, organic=organic(nuL=0.416e-6)),
        "a: liquid viscosity 20 % higher": replace(C0, organic=organic(nuL=0.624e-6)),
        "a: gas viscosity 20 % lower": replace(C0, organic=organic(etaV=6.16e-6)),
        "a: gas viscosity 20 % higher": replace(C0, organic=organic(etaV=9.24e-6)),
        "a: references at the liquid load of each point": replace(C0, point_refs=True),
        "b, c: limits at the liquid load of the curve": replace(C0, ratio_refs=False),
        "b, c: $h_{L,Fl}$, $a_{Ph,Fl}$ at the flooding liquid load": replace(C0, flood_end=True),
        "b: row 50 hydr. (a 118.4)": replace(C0, ring_b=118.4)}
R3 = {k: M.run(c, ("ends", "fig3"), CTX) for k, c in ALT3.items()}
COLD = M.run(replace(C0, aw=M.air_water(6, 6)), ("dropped", "fraction", "trend", "step", "flood_dp"), CTX)
SCORE = M.measured_scores(C0, CTX, MEAS)
TIMES["alternatives"] = time.time() - _s
PAN = B["panels"]

# %% [markdown]
# ## Results
#
# ### The message

# %%
_p = lambda key, rows: (min(rows[key + k] for k in "abc"), max(rows[key + k] for k in "abc"))   # noqa: E731
assert 0.091 < B["c12_in"] and B["c14_dev"] < 0.05       # Table 3: 9.1 % for the pressure drop, 5 % for the load limits
say("The opening in numbers. The markers of Fig. 4 inside the liquid-load range of Table 1 are returned with a mean relative deviation of <<i:.3f>>, more than the 9.1 % average that Table 3 gives for the pressure drop; "
    "the ends of the calculated curves in Fig. 3 within <<e:.3f>>, less than the average that Table 3 gives for the load limits. The load limits are taken at the flow ratio $L/V$ of each operating point, as the authors write them. "
    "The largest numbers of transfer units per metre above the loading point are <<a:.2f>>, <<b:.2f>> and <<c:.2f>> times the largest drawn value in panels a, b and c of Fig. 3 with Eq. 16 as printed, and <<h:.2f>>, <<j:.2f>> and <<k:.2f>> times with the holdup of Eq. 12 in it.\n\n"
    "**The condition of the 1999 paper.** That paper names a zero velocity gradient at the packing for flooding. It gives the flooding velocity only if the gas pressure gradient also acts on the film, and never the flooding holdup of Eq. 13.",
    i=B["c12_in"], e=B["c14_dev"], **dict(zip("abc", (B[f"c15_window_{k}"] for k in "abc"))), **dict(zip("hjk", (B[f"c15_window_own_{k}"] for k in "abc"))))

# %% [markdown]
# ### R1. The film and its two limits

# %%
W = CTX.loads["test"]
fold = B["folds"]["test"]
film, film_dp = M.Film(160), M.Film(160, 1.0)
H = np.linspace((3 * W) ** (1 / 3) * 1.0005, 0.97, 600)
u = lambda f: np.sqrt(np.clip([f.gas_load(h, W) for h in H], 0, None) / fold["k"])   # noqa: E731
HS = (12 * W) ** (1 / 3)
kS = HS * (1 - HS) ** 2 / 2
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
ax[0].plot(u(film), H, color="C0", label="film, gravity and shear")
ax[0].plot(u(film_dp), H, color="0.6", ls="--", label="film, with the gas pressure gradient on it")
ax[0].plot(np.sqrt(B["branch"][0] / fold["k"]), B["branch"][1], ".", color="C1", label="continuation in $k$ (n = 40)")
ax[0].plot(np.sqrt(kS / fold["k"]), HS, "s", color="k", mfc="w", label="Eqs. 11 and 31, loading")
ax[0].plot(1, fold["H"], "o", color="k", label="Eqs. 13 and 36, flooding")
ax[0].set(xlabel="gas velocity over that of Eq. 36, at one $\\psi$", ylabel="holdup $h_L/\\varepsilon$", xlim=(0, 1.1), ylim=(0, 1),
          title="Raschig Super-Ring 2, 22.6 m³/(m² h)")
ax[0].legend(fontsize=8)
eta = (np.arange(160) + 0.5) / 160
H0 = (3 * W) ** (1 / 3)
STATES = (("no gas", H0, 0.0, "C2", film), ("loading: zero surface velocity", HS, kS, "C0", film),
          ("flooding: turning point", fold["H"], fold["k"], "C3", film),
          ("zero gradient at the wall, no pressure gradient", fold["H"], fold["H"] * (1 - fold["H"]) ** 2, "C4", film),
          ("zero gradient at the wall, with pressure gradient", fold["H"], M.eq36(fold["H"]), "C5", film_dp))
for lab, h, k, c, f in STATES:
    ax[1].plot(eta, f.profile(h, k) / h**2, color=c, label=f"{lab}, $H$ = {h:.3f}")
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(xlabel="distance from the packing over film thickness", ylabel="downward velocity, $U/H^2$", title="velocity in the film")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**Loading.** At zero surface velocity the film gives $h_L^3 = c\\,\\nu_Lu_La^2/g$ with $c$ = <<c:.7f>>, extrapolated from 80 and 160 cells; "
    "Eq. 11 has 12. The film itself is thinner below the loading point: without gas $c = 3$, so its holdup grows by a factor "
    "$4^{1/3}$ = <<r:.3f>> up to loading, where Eq. 11 uses the loading value throughout.\n\n"
    "**Flooding.** The turning point of the film is the holdup of Eq. 13 and the gas velocity of Eq. 36:\n\n"
    "| $W$ | $h_{L,Fl}/\\varepsilon$, film | Eq. 13 | relative gap in $h$ | $k$, film | Eq. 36 | relative gap in $u_V$ |\n|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {v['W']:.3e} | {v['limit'][0]:.9f} | {v['H']:.9f} | (here {v['gap'][0]:.0e}) | {v['limit'][1] ** 2:.9f} | "
                f"{v['k']:.9f} | (here {v['gap'][1]:.0e}) |" for v in B["folds"].values())
    + "\n\nThe first row is Raschig Super-Ring 2 at 22.6 m³/(m² h); the other two are CHOSEN to test larger values of $W$. "
    "The largest gap is below $10^{-9}$ (here <<g:.1e>>).\n\n"
    "This holds for a resistance coefficient that does not depend on the holdup, as in Eq. 37. With the holdup factors of Eq. 29 in $\\psi$ the film turns at "
    "$h_L/\\varepsilon$ = " + ", ".join(f"{B['c2_psi_H_' + t]:.3f}" for t in B["folds"]) + " for the three rows, not at the "
    + ", ".join(f"{v['H']:.3f}" for v in B["folds"].values()) + " of Eq. 13.", c=B["c1_coefficient"], r=4 ** (1 / 3), g=B["c2_gap"])
say("**The condition the paper names**, zero velocity gradient at the packing, gives two different films.\n\n"
    "*With the gas pressure gradient on the film* ($\\beta = 1$) it gives the **velocity** equation (36). The gas load at which the wall gradient of the "
    "discrete film vanishes returns the velocity of Eq. 36 to below $10^{-10}$ relative (here <<v:.0e>>), over <<n:d>> holdups from 0.02 to 0.98 of the void.\n\n"
    "*With gravity and shear alone* ($\\beta = 0$) it does not: the gas velocity is $(1 - h_L/\\varepsilon)^{-1/2}$ times that of Eq. 36 at the same holdup, <<z:.1f>> % "
    "higher at the flooding holdup of the first row above.\n\n"
    "Neither film gives the **holdup** equation (13), whose liquid load runs down. The flow is $-H^3/6$ for $\\beta = 0$ (<<f:.6f>> $H^3$ on the grid) and $-H^3(1-H)/6$ for "
    "$\\beta = 1$, upwards for every holdup between 0 and 1. On the grid <<d:d>> and <<e:d>> of the <<n:d>> holdups give a downward flow. These are "
    "identities of the laminar film, not tests. At the shear-only turning point the film still runs down just off the wall. Its wall gradient is <<w:.4f>> of the no-gas value "
    "at the same holdup. This ratio equals $h_{L,Fl}/\\varepsilon$ in the closed form and is at least 1/3 by Eq. 13.",
    v=B["c4_wall_velocity"], z=100 * ((1 - fold["H"]) ** -0.5 - 1), f=B["c4_flow"], n=B["c4_n"], d=B["c4_down"], e=B["c4_down_dp"], w=fold["limit"][2])
_net = film_dp.at_share(HS, (1 - HS) / (2 - HS))[0]          # zero surface velocity with the pressure gradient on the film
assert abs(film_dp.profile(HS, (1 - HS) / (2 - HS) * HS * (1 - HS) ** 2)[-1]) < 1e-2 * HS**2
assert abs(_net / (HS**3 * (1 - HS) / 6 / (2 - HS)) - 1) < 1e-3
say("**The two routes to Eq. 36 rest on different assumptions about the gas pressure gradient.** The named condition needs it on the film; the turning point gives Eq. 36 "
    "without it. With it on the film the turning point still exists, but lies <<p:.0f>> to <<q:.0f>> % lower: over the liquid loads of "
    "Table 1 and the <<n:d>> packings with both constants, water at 20 °C ($W$ from <<a:.1e>> to <<b:.1e>>), its gas velocity is <<lo:.4f>> to <<hi:.4f>> of "
    "that of Eq. 36 at the same $\\psi$ (13 values of $W$, falling steadily). The loading equations also need the film without this term: with it, zero surface "
    "velocity gives $W = H^3(1-H)/[6(2-H)]$ instead of $H^3/12$, <<l:.1f>> % less at the loading holdup of the first row above.\n\n"
    "The factor at the turning point varies by <<s:.1f>> % across the water scan, less than the 5 % average in Table 3. A rescaling of $C_{Fl}$ at fixed flow parameter could approximate this factor. "
    "Extending the upper end of the $W$ scan using the maximum viscosity in Table 1's loading/flooding column increases the variation, as shown in the break table.",
    n=len(CTX.loaded), a=B["c6_W"][0], b=B["c6_W"][-1], lo=B["c6_min"], hi=B["c6_max"], s=100 * B["c6_spread"], p=100 * (1 - B["c6_max"]),
    q=100 * (1 - B["c6_min"]), l=100 * (1 - 12 * _net / HS**3))
assert np.all(np.diff(B["c6_ratio"]) < 0)

# %% [markdown]
# ### R2. The load equations over Table 2 (air and water, 20 °C)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
a_all = np.array([p.a for p in CTX.loaded])
for key, c, mk in (("C_S", "C0", "s"), ("C_Fl", "C3", "o")):
    ax[0].loglog(a_all, [getattr(p, key) for p in CTX.loaded], mk, color=c, mfc="none", label=f"${key[0]}_{{{key[2:]}}}$, Table 2")
_x = np.geomspace(a_all.min(), a_all.max(), 20)
_c = np.mean(np.log([p.C_Fl for p in CTX.loaded])) - B["c9_slope"] * np.mean(np.log(a_all))
ax[0].loglog(_x, np.exp(_c) * _x ** B["c9_slope"], color="C3", label=f"slope {B['c9_slope']:.2f}")
ax[0].set(xlabel="specific surface area $a$, m²/m³", ylabel="constant", title="the constants against the packing size")
ax[0].legend(fontsize=8)
ax[1].boxplot(list(B["c8_all"]), tick_labels=[f"{v:g}" for v in M.FPS], whis=(0, 100))
ax[1].axhspan(0.65, 0.75, color="C2", alpha=0.2, label="0.65 to 0.75 (CHOSEN band)")
ax[1].set(xlabel="flow parameter $FP$", ylabel="$u_{V,S}/u_{V,Fl}$ at one $L/V$", title=f"{len(CTX.loaded)} packings (whiskers: all)")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_fmt = lambda v, f=".3f": ", ".join(format(x, f) for x in v)   # noqa: E731
_in = [q for q, m in zip(M.FRACTION_LOADS, B["c8_load_medians"]) if 0.65 <= m <= 0.75]
say("**Loading at \"about 70% of the flooding load\"** (p. 504). At one mass ratio $L/V$ the median of $u_{V,S}/u_{V,Fl}$ over the <<n:d>> packings is "
    + _fmt(B["c8_medians"]) + " at $FP$ = " + ", ".join(f"{v:g}" for v in M.FPS) + ". Between " + f"{B['c8_inside'].min()} and {B['c8_inside'].max()}"
    " of the <<n:d>> packings lie within 0.65 to 0.75; the extremes are <<lo:.2f>> and <<hi:.2f>>. With water at 6 °C the medians run from "
    "<<cl:.3f>> to <<ch:.3f>>.\n\n"
    "At the sampled **liquid loads**, the medians are " + _fmt(B["c8_load_medians"]) + " at "
    + ", ".join(f"{q:g}" for q in M.FRACTION_LOADS) + " m³/(m² h), respectively, and are lower than the fixed-$L/V$ medians. They lie within 0.65 to 0.75 at " + " and ".join(f"{q:g}" for q in _in)
    + " m³/(m² h) only. At 80 m³/(m² h) the loading point of <<ab:d>> of the <<n:d>> packings lies above $FP = 0.4$, on the other branch of (32). The paper does not say "
    "whether its 70 % holds at one $L/V$ or at one liquid load; two of the three panels of Fig. 3 hold the liquid load.\n\n"
    "**The branches nearly meet.** At $FP = 0.4$ the two branches of $\\sqrt{g/\\psi_S}$ from (32) differ by <<js:.1e>> and those of $\\sqrt{g/\\psi_{Fl}}$ from (37) by <<jf:.1e>>, relative. The "
    "viscosity powers of (35) and (40) are the ones that make this hold for any $\\eta_L/\\eta_V$.\n\n"
    "**What $C_{Fl}$ does with the packing size.** The slope of $\\ln C_{Fl}$ on $\\ln a$ is <<b:.3f>> with a standard error of <<se:.3f>>; that of $C_S$ is "
    "<<bs:.3f>> ± <<ss:.3f>>. Across the scanned packings at 20 m³/(m² h), the fitted slope of $\\ln u_{V,Fl}$ on $\\ln a$ is <<u1:.2f>> with one common $C_{Fl}$ and <<ut:.2f>> with the Table 2 values. "
    "The tabulated constants make the fitted dependence on size weaker in this comparison. "
    "Several packings share one pair of constants: with one point per distinct pair (<<nd:d>>) the slope is <<bd:.3f>> ± <<sd:.3f>>, and without the ceramic rings "
    "and Table 2b <<bp:.3f>> ± <<sp:.3f>>.",
    ab=B["c8_above_80"], n=len(CTX.loaded), lo=B["c8_low"], hi=B["c8_high"], cl=COLD["c8_med_min"], ch=COLD["c8_med_max"], js=B["c7_jump_S"], jf=B["c7_jump_Fl"],
    b=B["c9_slope"], se=B["c9_se"], bs=M.slope_fit(np.log([p.C_S for p in CTX.loaded]), np.log(a_all))[0],
    ss=M.slope_fit(np.log([p.C_S for p in CTX.loaded]), np.log(a_all))[1], u1=B["c9_u_one"], ut=B["c9_u_table"],
    nd=B["n_distinct"], bd=B["c9_distinct"][0], sd=B["c9_distinct"][1], bp=B["c9_part"][0], sp=B["c9_part"][1])
_q = lambda loads: ", ".join(f"{v}" for v in loads)   # noqa: E731
say("**Eq. 12 at the loading point.** Below the loading point the holdup of (12) is \"practically\" $h_{L,S}$ (p. 499). At the loading point itself "
    "(12) exceeds (11) by a median of " + _fmt(100 * B["c10_medians"], ".1f") + " % at " + _q(M.STEP_LOADS) + " m³/(m² h); at 10 m³/(m² h) the median itself is above the 6.7 % that Table 3 gives for the holdup. It exceeds it by more than the "
    "6.7 % of Table 3 for " + _q(B["c10_above"]) + " of the <<n:d>> packings, and by <<x:.0f>> % for the worst, <<w>> <<z>> at 10 m³/(m² h). This takes the flooding point at the flow ratio $L/V$ "
    "of the loading point. With the flooding point at the liquid load the medians are " + _fmt(100 * LOADLIM["c10_medians"], ".1f") + " %, and " + _q(LOADLIM["c10_above"]) + " packings exceed 6.7 %.\n\n"
    "**The pressure drop at flooding, two ways.** For the air/water cases the gas pressure gradient implied by the shear-only turning point is $\\rho_Lg\\,h_{L,Fl}/\\varepsilon$, at least "
    "<<f:.0f>> Pa/m by Eq. 13 with the chosen water density and $g$. Eq. 28 at the same state (without wall factor) gives a median of " + _fmt(B["c11_medians"], ".2f") + " of it at "
    + _q(M.FLOOD_LOADS) + " m³/(m² h) and lies below it for " + _q(B["c11_below"]) + " of the <<m:d>> packings with $C_{P,0}$ (range <<l:.2f>> to <<h:.2f>>). "
    "At flooding the velocity formula uses $\\psi_{Fl}$ and the pressure-drop formula uses $\\psi_L$. The two coefficients give different pressure drops in the comparison above.",
    n=len(CTX.loaded), x=100 * B["c10_largest"], w=B["c10_where"].name, z=B["c10_where"].size, f=B["c11_floor"], m=B["c11_n"],
    l=B["c11_smallest"], h=B["c11_largest_10"])

# %% [markdown]
# ### R3. Fig. 4: pressure drop of Raschig Super-Ring 2 (DIGITISED)

# %%
col = M.Column(CTX.sr2, C0.fig4, C0, C0.d_S)
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8), width_ratios=(1.15, 1))
LOADS = sorted(FIG4.uL_m3_m2_h.unique())
for i, q in enumerate(LOADS):
    c = plt.cm.viridis(i / 9)
    r = FIG4[FIG4.uL_m3_m2_h == q]
    ax[0].loglog(r.FV_sqrtPa, r.dp_Pa_m, "o", ms=4, color=c, mfc="none")
    top = min(col.u_Fl(q / 3600) * col.F, 5) if q else 4.6
    F = np.linspace(0.68, top, 200)
    ax[0].loglog(F, [col.dp(v / col.F, q / 3600) for v in F], color=c, label=f"{q:g}")
    ax[1].plot(r.FV_sqrtPa / (col.u_Fl(q / 3600) * col.F) if q else r.FV_sqrtPa / 10, 100 * B["fig4_dev"][q],
               "o-" if q <= 60.1 else "s--", ms=4, color=c, mfc="none")
ax[0].axhline(700, color="0.5", ls=":")
ax[0].set(xlabel="$F_V$, Pa$^{0.5}$", ylabel="$\\Delta p/H$, Pa/m", ylim=(10, 1200), xlim=(0.6, 5), title="lines: Eqs. 23 to 30; markers: Fig. 4")
ax[0].legend(title="$u_L$, m³/(m² h)", fontsize=7, title_fontsize=8)
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(xlabel="$F_V/F_{V,Fl}$ (dry: $F_V/10$)", ylabel="Eq. 28 over marker minus 1, %", title="squares: beyond Table 1's 60.1 m³/(m² h)")
fig.tight_layout()
plt.show()

# %%
_l = B["fig4_load"]
_two = FIG4[(FIG4.uL_m3_m2_h == 45.3)].dp_Pa_m.iloc[-2:]           # the two markers on either side of 700 Pa/m
assert _two.iloc[0] < 700 < _two.iloc[1]
_high = (90.5, 113.2, 135.8, 158.4)
say("The paper says that Eq. 28 \"applies throughout the load range of a mass transfer column, i.e. up to the flooding point of the two-phase "
    "countercurrent flow, see Figure 4\" (p. 503). Eq. 28 is tested at every wetted marker and Eq. 23 at every dry marker, with the holdup of Eq. 12 and the load limits at the flow ratio $L/V$ of each marker.\n\n"
    "The mean absolute deviation is <<d:.1f>> % for the dry packing (<<nd:d>> markers), <<i:.1f>> % at the three wetted loads inside the range of "
    "Table 1 for the pressure drop (up to 60.1 m³/(m² h), <<ni:d>> markers) and <<o:.1f>> % at the five loads beyond it (<<no:d>> markers), <<r:.2f>> times as "
    "large. Table 3 prints a 9.1 % average for pressure drop, which serves as a reference scale for the Fig. 4 comparison; over the alternatives in the table below the mean in range runs from <<lo:.1f>> to <<hi:.1f>> %. "
    "That compares the equations and constants with a drawn figure; it is not an independent test. The rise beyond the range is not the same at each load:\n\n"
    "| $u_L$, m³/(m² h) | " + " | ".join(f"{q:g}" for q in LOADS) + " |\n|" + "---|" * (len(LOADS) + 1)
    + "\n| mean deviation, % | " + " | ".join(f"{100 * np.abs(B['fig4_dev'][q]).mean():.1f}" for q in LOADS)
    + " |\n| last marker, % | " + " | ".join(f"{100 * B['fig4_dev'][q][-1]:+.0f}" for q in LOADS)
    + " |\n| gas load at 700 Pa/m, % | not reached | " + " | ".join(f"{100 * _l[q]:+.1f}" for q in LOADS[1:])
    + " |\n| last marker over calculated flooding gas load | dry | " + " | ".join(f"{B['fig4_last'][q]:.2f}" for q in LOADS[1:]) + " |\n\n"
    "**Gas load at 700 Pa/m.** At the tested wetted loads of 22.6, 34.0 and 45.3 m³/(m² h), Eq. 28 reaches 700 Pa/m within <<ci:.1f>> % of the gas load interpolated between the markers. At 45.3 the two "
    "markers are <<ma:.0f>> and <<mb:.0f>> Pa/m, and the upper one lies to the right of the drawn line. Against the line itself, read at <<ln:.3f>> Pa$^{0.5}$ (DIGITISED), the error "
    "there is <<lc:+.1f>> % and not <<lm:+.1f>> % : both are inside the CHOSEN 3 %. At " + ", ".join(f"{q:g}" for q in _high) + " the error in gas load at 700 Pa/m is "
    + ", ".join(f"{100 * _l[q]:+.1f}" for q in _high) + " %; the smallest of the first three is <<co:.1f>> %, and the page draws no verdict from these four.",
    d=100 * B["c12_dry"], i=100 * B["c12_in"], o=100 * B["c12_out"], r=B["c12_ratio"], nd=int((FIG4.uL_m3_m2_h == 0).sum()),
    ni=int(((FIG4.uL_m3_m2_h > 0) & (FIG4.uL_m3_m2_h < 60.1)).sum()), no=int((FIG4.uL_m3_m2_h > 60.1).sum()),
    lo=100 * min(r["c12_in"] for r in R4.values()), hi=100 * max(r["c12_in"] for r in R4.values()),
    ci=100 * B["c13_in"], co=100 * B["c13_out"], ma=_two.iloc[0], mb=_two.iloc[1], ln=M.LINE_45, lc=100 * B["c13_line"], lm=100 * _l[45.3])
_miss = [k for k, r in R4.items() if not (r["c12_in"] <= 0.11 and r["c12_ratio"] >= 1.5)]
_ld = R4["limits at the liquid load of the curve"]
say("**The choices of the page on Fig. 4:**\n\n| reading | in range, % | beyond, % | ratio | largest error at 700 Pa/m up to 45.3, % | smallest at 90.5 to 135.8, % |\n|---|---|---|---|---|---|\n"
    + "\n".join(f"| {k} | {100 * r['c12_in']:.1f} | {100 * r['c12_out']:.1f} | {r['c12_ratio']:.2f} | {100 * r['c13_in']:.1f} | {100 * r['c13_out']:+.1f} |" for k, r in R4.items())
    + "\n\n<<n:d>> of the <<m:d>> readings keep at most 11 % in range and at least 1.5 times as much beyond it" + (": the rows that do not are " + "; ".join(_miss) if _miss else "") + ". "
    "With the load limits at the liquid load of the curve the smallest error at 90.5 to 135.8 is <<ld:+.1f>> %, and Eq. 28 overstates the capacity there by more than 5 % at all three loads.",
    n=len(R4) - len(_miss), m=len(R4), ld=100 * _ld["c13_out"])
assert all(r["c13_in"] <= 0.03 for r in R4.values()) and _ld["c13_out"] >= 0.05

# %% [markdown]
# ### R4. Fig. 3: transfer units up to flooding (DIGITISED)

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
NAMES = {"a": "a: 25 mm plastic, distillation", "b": "b: 50 mm plastic, desorption of CO₂", "c": "c: 50 mm metal, absorption of NH₃"}
for x, k in zip(ax, "abc"):
    p, raw, m = PAN[k]["panel"], FIG3[FIG3.panel == k], MEAS[MEAS.panel == k]
    F = np.linspace(max(raw.FV_sqrtPa.min(), 0.05), p.F_Fl * 0.9995, 400)
    x.plot(raw.FV_sqrtPa, raw.NTU_per_m, "k.", ms=5, label="drawn: Model calculated curve")
    x.plot(m.FV_sqrtPa, m.NTU_per_m, "^", color="0.6", mfc="none", ms=5, label="drawn: Experimental data")
    x.plot(F, p.curve(F, 0.5, 10.5), color="C3", label="Eqs. 6, 14 to 16 as printed")
    x.plot(F, p.curve(F, 1.0, 10.5), color="C0", label="bracket on $\\beta_L$ itself")
    x.plot(F, p.curve(F, 0.5, 7.0), color="C2", ls="--", label="coefficient 7 in Eq. 15")
    x.plot(F, p.curve(F, 0.5, 10.5, own=True), color="C1", ls="-.", label="holdup of Eq. 12 in Eq. 16")
    x.axvline(p.F_S, color="0.7", ls=":")
    x.axvline(0.97 * M.FLOOD_END[k], color="0.7", ls="-.")
    x.set(xlabel="$F_V$, Pa$^{0.5}$", title=NAMES[k], ylim=(1, 6.5))
ax[0].set_ylabel("transfer units per height, 1/m")
ax[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
plt.show()

# %%
_d = B["c14_devs"]
_e = [r["c14_dev"] for r in R3.values()]
say("Dotted: calculated loading point; dash-dotted: 0.97 of the drawn flood end, the end of the scored window.\n\n"
    "**Flood ends.** The calculated flood point deviates from the end of the drawn curve by <<a:+.1f>>, <<b:+.1f>> and <<c:+.1f>> % in panels a, b and c. The drawn curves are labelled \"Model calculated curve\", so this compares the calculation of the page with that of the paper, not with measurements. No "
    "constant of this comparison is fitted by the page. Over the alternatives below (properties of panel a, the other ring row) the largest deviation is <<m:.1f>> %; Table 3 has 5 %.\n\n"
    "**Plateau of panel b.** Eq. 6 with $D_L = 1.77\\times10^{-9}$ m²/s (CHOSEN) gives <<p:.2f>> 1/m against <<q:.2f>> drawn; with the row \"50 hydr.\" <<h:.2f>>.",
    a=100 * _d["a"], b=100 * _d["b"], c=100 * _d["c"], m=100 * max(_e), p=B["plateau"], q=M.PLATEAU, h=M.plateau(replace(C0, ring_b=118.4), CTX))
_row = lambda f: " | ".join(f(PAN[k]) for k in "abc")   # noqa: E731
_win = lambda key, rows=B: " | ".join(f"{rows[key + k]:.2f}" for k in "abc")   # noqa: E731
_lump, _part = B["lumps"], B["lump_share"]
_room = M.Panel("a", replace(C0, full_room=True), CTX).score(0.5, 10.5)["peak"]
say("**Above the loading point.** The fixed-form comparisons below use two lumps fitted by the page to the drawn curve below loading in panels a and c, and the plateau "
    "<<pl:.2f>> read from it in panel b. In panels a and c the liquid-side term contains the bracket that drives the fall at calculated flooding and accounts for "
    "<<s0:.0f>> to <<s1:.0f>> % and <<s2:.0f>> to <<s3:.0f>> % of the fitted height of a transfer unit below loading, respectively. With the liquid-side lump 25 % larger, and the "
    "gas-side lump refitted, the printed form is <<ua:.2f>> and <<uc:.2f>> times too high; with it 20 % smaller, <<da:.2f>> and <<dc:.2f>> times. The fit below loading then has an rms deviation of "
    "<<ra:.1f>> and <<rc:.1f>> %, and <<qa:.1f>> and <<qc:.1f>> %, against <<pa:.1f>> and <<pc:.1f>> %. Panel b has no such constant: there only the plateau is read. "
    "In panel a the gas lump takes $(\\varepsilon - h_{L,S})^{1/2}$ of Eq. 8 as constant; with it the ratio <<k0:.2f>> at the digitised loads becomes <<k1:.2f>>.\n\n"
    "The window ends at 0.97 of the drawn flood end.\n\n"
    "| up to 0.97 of the drawn end | a | b | c |\n|---|---|---|---|\n"
    "| drawn points above loading | " + _row(lambda d: f"{d['printed']['n']}") + " |\n"
    "| as printed: largest calculated over largest drawn | " + _win("c15_window_") + " |\n"
    "| the same at the digitised loads alone | " + _win("c15_peak_") + " |\n"
    "| peak searched to calculated flooding over largest drawn in the window | " + _row(lambda d: f"{d['full_ratio']:.2f}") + " |\n"
    "| as printed: rms ln deviation | " + _row(lambda d: f"{d['printed']['rms']:.2f}") + " |\n"
    "| bracket on $\\beta_L$: largest over largest | " + _win("c15_window_moved_") + " |\n"
    "| bracket on $\\beta_L$: rms ln deviation | " + _row(lambda d: f"{d['moved']['rms']:.2f}") + " |\n"
    "| coefficient 7 in Eq. 15: largest over largest | " + _win("c15_window_rival_") + " |\n"
    "| coefficient 7 in Eq. 15: rms ln deviation | " + _row(lambda d: f"{d['rival']['rms']:.2f}") + " |\n"
    "| holdup of Eq. 12 in Eq. 16: largest over largest | " + _win("c15_window_own_") + " |\n"
    "| holdup of Eq. 12 in Eq. 16: rms ln deviation | " + _row(lambda d: f"{d['own']['rms']:.2f}") + " |\n"
    "| best power $q$ of the bracket (printed 1/2) | " + _row(lambda d: f"{d['best']:.2f}") + " |\n"
    "| as printed, digitised loads up to 0.8 of flooding: largest deviation, % | " + _row(lambda d: f"{100 * d['printed']['d80']:.1f}") + " |\n\n"
    "In panels <<pn>> the largest value found for the printed form in the window lies at its end, so the ratio of largest calculated to largest drawn depends on where the window ends"
    "<<pi>>. The ratio is "
    "<<ea:.2f>>, <<eb:.2f>> and <<ec:.2f>> up to 0.97 of the drawn end and <<wa:.2f>>, <<wb:.2f>> and <<wc:.2f>> up to 0.95. Extending the calculated peak search to just below calculated flooding gives "
    "<<fa:.2f>>, <<fb:.2f>> and <<fc:.2f>> against the same drawn maxima as in the 0.97 window. At the digitised loads alone "
    "(the last lies at <<la:.3f>>, <<lb:.3f>> and <<lc:.3f>> of the drawn end) it is <<ta:.2f>>, <<tb:.2f>> and <<tc:.2f>>. At the digitised loads up to 0.8 of calculated flooding, the upper fraction of the range the paper gives for design (p. 504), the "
    "printed form stays within <<x:.1f>> % of the drawn curves; the last of these loads in panel b lies at <<xb:.2f>>. At 0.8 itself, with the drawn curves interpolated between the digitised loads, "
    "it is <<h1:.0f>>, <<h2:.0f>> and <<h3:.0f>> % above them in panels a, b and c.", **{f"h{i}": 100 * B[f"c18_at80_{k}"] for i, k in enumerate("abc", 1)},
    xb=max(f for f in PAN["b"]["panel"].F / PAN["b"]["panel"].F_Fl if f <= 0.8), x=100 * B["c18_dev"], pl=M.PLATEAU, pn=", ".join(k for k in "abc" if PAN[k]["peak_at"] == PAN[k]["window_end"]),
    pi="".join(f"; in panel {k} it lies just inside, at {PAN[k]['peak_at'] / M.FLOOD_END[k]:.3f} of the drawn end" for k in "abc" if PAN[k]["peak_at"] != PAN[k]["window_end"]),
    s0=100 * _part["a"][0], s1=100 * _part["a"][1], s2=100 * _part["c"][0], s3=100 * _part["c"][1], k0=B["c15_peak_a"], k1=_room,
    **{f"u{k}": _lump[k, 1.25][1] for k in "ac"}, **{f"d{k}": _lump[k, 0.8][1] for k in "ac"}, **{f"r{k}": 100 * _lump[k, 1.25][0] for k in "ac"},
    **{f"q{k}": 100 * _lump[k, 0.8][0] for k in "ac"}, **{f"p{k}": 100 * _lump[k, 1.0][0] for k in "ac"},
    **{f"e{k}": B[f"c15_window_{k}"] for k in "abc"}, **{f"t{k}": B[f"c15_peak_{k}"] for k in "abc"}, **{f"l{k}": PAN[k]["last"] for k in "abc"},
    **{f"w{k}": R3["window 0.95"][f"c15_window_{k}"] for k in "abc"}, **{f"f{k}": PAN[k]["full_ratio"] for k in "abc"})
assert sum(d["peak_at"] == d["window_end"] for d in PAN.values()) >= 2
_W = B["windows"]
_F = B["forms"]
_TOPS = (*M.WINDOWS, M.WHOLE)
_NAMES = dict(printed="as printed", moved="bracket on $\\beta_L$", rival="coefficient 7 in Eq. 15", own="holdup of Eq. 12 in Eq. 16")
_cell = lambda v: f"{v[0]:.3f} ({v[1]:.2f}, {v[2]:.2f}, {v[3]:.2f})"   # noqa: E731
_LF = LOADLIM["forms"]
say("**Three readings come closer; the holdup of Eq. 12 comes closest.** The rms ln deviation above loading, pooled over the three panels (in panels a, b, c), with the load limits at the flow ratio of each point:\n\n"
    "| reading | up to 0.95 | up to 0.97 | up to 0.99 | whole drawn curve |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {_NAMES[f]} | " + " | ".join(_cell(_F[t][f]) for t in _TOPS) + " |" for f in M.FORMS)
    + "\n\nThe first reading puts the bracket of Eq. 16 on $\\beta_L$ itself. The second takes a coefficient of 7 instead of 10.5 in Eq. 15 at the printed power; the 1995 paper (Eq. 34, p. 376) prints 7 as the factor on $a_{Ph,S}/a$, "
    "which holds the 1.5 of Eq. 9, so its coefficient on the groups of Eq. 15 is the 10.5 as well, and this reading is not the authors'. "
    "The third needs no new number: Eq. 16 as printed has $u_L/h_{L,S}$, and this reading takes $u_L/h_L$ with the holdup of Eq. 12, as Eq. 7 of the paper defines the mean liquid velocity and as the first form of Eq. 31 and "
    "the worked example of the 1995 paper (p. 379) have it, with the bracket and the coefficient as printed. It has the lowest pooled deviation in <<nl:d>> of the four windows. It follows panel a closely and stays <<ob:.0f>> and <<oc:.0f>> % below the largest drawn value in b and c. "
    "With the load limits at the liquid load of the curve instead, the holdup of Eq. 12 is lowest in <<nq:d>> of the four windows, the bracket on $\\beta_L$ in the others (rows of the table below). "
    "The holdup of Eq. 12 with the exponent 13 is what the authors print for the whole capacity range (Eq. 21 of the 1993 paper, p. 372; Eq. 27 of the 1995 paper); which reading of Eq. 16 drew Fig. 3 of the 1999 paper "
    "is an inference from these scores. The curves of Fig. 3, with the same measured points, are already in Figs. 5 to 7 of the 1995 paper, which says that they were calculated with its equations (p. 376); it prints Eq. 31 both with $u_L/h_L$ and in the closed form of Eq. 16.\n\n"
    "The best coefficient at the printed power also drifts with the window, <<h:.1f>>, <<i:.1f>> and <<j:.1f>>, and with coefficient and power both free the fit returns "
    "a coefficient of <<k:.2f>>, <<l:.2f>>, <<m:.2f>> and a power of <<n:.2f>>, <<o:.2f>>, <<p:.2f>> (windows 0.95, 0.97, 0.99). "
    "**The six measured points near flooding rank these three forms in the same order in every panel.** Between 0.8 of calculated flooding and the end of the window there are only "
    "<<na:d>>, <<nb:d>> and <<nc:d>> measured points in panels a, b and c. Their rms ln deviations are <<pa:.2f>>, <<pb:.2f>>, <<pc:.2f>> as printed, <<qa:.2f>>, <<qb:.2f>>, <<qc:.2f>> "
    "with the bracket on $\\beta_L$ (better than as printed in <<nbt:d>> of three panels), and <<ra:.2f>>, <<rb:.2f>>, <<rc:.2f>> with the holdup of Eq. 12. The constants are the lumps and the plateau from below loading.",
    nbt=sum(SCORE[k][2] < SCORE[k][1] for k in "abc"), nl=B["c17_own_lowest"], nq=LOADLIM["c17_own_lowest"], ob=100 * (1 - B["c15_window_own_b"]), oc=100 * (1 - B["c15_window_own_c"]), ra=SCORE["a"][3], rb=SCORE["b"][3], rc=SCORE["c"][3],
    h=_W[0.95]["rival_best"], i=_W[0.97]["rival_best"], j=_W[0.99]["rival_best"], k=_W[0.95]["c15"], l=_W[0.97]["c15"], m=_W[0.99]["c15"],
    n=_W[0.95]["q"], o=_W[0.97]["q"], p=_W[0.99]["q"], na=SCORE["a"][0], nb=SCORE["b"][0], nc=SCORE["c"][0], pa=SCORE["a"][1], pb=SCORE["b"][1],
    pc=SCORE["c"][1], qa=SCORE["a"][2], qb=SCORE["b"][2], qc=SCORE["c"][2])
assert [min(M.FORMS, key=lambda f: _F[t][f][0]) for t in _TOPS] == ["own"] * 4
_both = {k: PAN[k]["panel"].score(0.5, 10.5, q_gas=0.5)["rms"] for k in "ac"}
_low = min(B["c15_lump_min"], *(_p("c15_window_", r)[0] for r in R3.values()))
_kept = M.Panel("a", C0, CTX, area_at_loading=True)
_t = lambda r, key: ", ".join(f"{r[key + k]:.2f}" for k in "abc")   # noqa: E731
say("**The choices of the page on Fig. 3** (largest calculated over largest drawn over the whole window, and best power, each in panels a, b, c):\n\n"
    "| alternative | as printed | bracket on $\\beta_L$ | holdup of Eq. 12 | best $q$ |\n|" + "---|" * 5 + "\n"
    + "\n".join(f"| {k} | {_t(r, 'c15_window_')} | {_t(r, 'c15_window_moved_')} | {_t(r, 'c15_window_own_')} | {_t(r, 'c16_best_')} |" for k, r in R3.items())
    + "\n\nOver these alternatives and the two changed lumps the printed form is at least <<lo:.2f>> times too high in every panel, and the bracket on $\\beta_L$ at most <<hi:.2f>> times. The size of the excess depends on the lumps. Over the whole drawn "
    "curve, where the near-vertical tail carries the score, the best powers are <<qa:.2f>>, <<qb:.2f>> and <<qc:.2f>>. In panel a the best power changes from <<qx:.2f>> to <<qa:.2f>> when the cutoff moves from 1.0 to 1.001 of the drawn end. With $a_{Ph,S}$ of Eq. 14 kept at the loading load in panel a the best power is <<v:.2f>>. With the bracket "
    "to the power 1/2 on both film coefficients the rms is <<x:.2f>> in panel a, <<y:.2f>> in b and <<z:.2f>> in c: it fails b, where the gas side plays no part.",
    lo=_low, hi=max(*(_p("c15_window_moved_", r)[1] for r in R3.values()), *(v[2] for v in _lump.values())), qa=R3["whole drawn curve"]["c16_best_a"], qb=R3["whole drawn curve"]["c16_best_b"],
    qx=M.best_power(M.Panel("a", replace(C0, window=1.0), CTX), 10.5)[0],
    qc=R3["whole drawn curve"]["c16_best_c"], v=M.best_power(_kept, 10.5)[0], x=_both["a"], y=PAN["b"]["printed"]["rms"], z=_both["c"])
assert _low >= 1.3 and all(_p("c15_peak_", r)[0] >= 1.3 for r in R3.values())

# %% [markdown]
# ## Validation
#
# The film has two routes. The finite volumes above are compared with the closed forms (11), (13) and (36), and the film rows of the
# check table were computed with a double Gauss quadrature and a numerical derivative. The printed equations have a second route
# only in the solution method: the check table solves the load limits in closed form at given liquid load, the page by a bracketed root. The rows of the check table on Table 2 and on the
# figures check the equation transcription and arithmetic on the shared CSV inputs.

# %%
_names = [("u_V_S", "u_V,S, m/s", ".4f"), ("u_V_Fl", "u_V,Fl, m/s", ".4f"), ("u_L_Fl", "u_L,Fl, m/s", ".4e"),
          ("h_L_S", "h_L,S", ".5f"), ("h_L_Fl", "h_L,Fl", ".5f"), ("h_L", "h_L", ".5f")]
_rows = "\n".join(f"| {lab} | {M.EXAMPLE_PRINTED[k]:{f}} | {B['ex_' + k]:{f}} | {B['ex_devs'][k]:.1e} | "
                  f"{'yes' if abs(B['ex_' + k] - M.EXAMPLE_PRINTED[k]) <= M.EXAMPLE_UNIT[k] / 2 else 'no'} | {LOADLIM['ex_' + k]:{f}} |"
                  for k, lab, f in _names)
say("**The worked example of the 1995 paper** (pp. 378 and 379: 50 mm plastic Hiflow rings, air and water at 25 °C, operation at 0.8 of the flooding gas load) is recomputed with `Column`, "
    "with the loading and flooding velocities at the flow ratio of the operating point and $h_{L,Fl}$ evaluated with the operating gas velocity in its Eq. 12 (Eq. 13 above), as the example does. "
    "The ring is the Hiflow row of Table 1a of that paper; the example prints $C_L$ = 1.487 where its table prints 1.478; none of the six quantities below depends on it.\n\n"
    "| quantity | printed | page | relative deviation | printed digit returned | page, references at the liquid load |\n|---|---|---|---|---|---|\n" + _rows + "\n\n"
    "The largest relative deviation is <<d:.2e>>, and <<n>> of 6 printed values come back to the last printed digit. With the example's own rounded $\\psi_S$ = 0.307, "
    "$u_{V,S}$ is <<p:.4f>>, which rounds to the printed 2.470. The printed $u_{V,Fl}$, $u_{L,Fl}$ and $h_L$ do not come back to the last digit "
    "(deviations of the order of $10^{-3}$, consistent with rounded intermediate values), while $h_{L,S}$ and $h_{L,Fl}$ do. "
    "In its line for $a_{Ph,Fl}/a$ the example multiplies by 0.481, where the printed 3.509 needs 0.504; this is evidently a misprint and the page does not use that line. "
    "Its mean liquid velocity is printed as 0.0458 m/s: Eq. 16 with the holdup of Eq. 12 gives <<ub:.4f>>, and as printed, with the holdup of Eq. 11, <<up:.4f>>. "
    "With the flooding point at the liquid load of the example in place of its flow ratio the largest deviation is <<l:.2f>>.",
    d=B["ex_dev_max"], ub=B["ex_ubar"], up=B["ex_ubar_printed_form"], n=B["ex_digits_back"], p=B["ex_u_V_S_psi"], l=LOADLIM["ex_dev_max"])

# %%
print("turning point: values on 20, 40, 80, 160 cells minus Eqs. 13 and 36, and two definitions of the order")
for tag, v in B["folds"].items():
    ref = np.array([v["H"], v["k"] ** 0.5])
    for j, q in enumerate(("holdup", "gas velocity")):
        err = v["v"][:, j] - ref[j]
        own = checks.observed_orders(lambda n, col=v["v"][:, j]: col[M.GRIDS.index(n)], M.GRIDS)["orders"]
        print(f"  W {v['W']:.2e} {q:12s} " + " ".join(f"{e:+.2e}" for e in err) + "   from three grids: "
              + " ".join(f"{o:.4f}" for o in own) + "   against the exact value: " + " ".join(f"{o:.4f}" for o in np.log2(err[:-1] / err[1:])))
say("**Orders.** From three successive grids alone the orders of the holdup and of the gas velocity at the turning point lie between <<a:.4f>> and "
    "<<b:.4f>> (window 1.99 to 2.01, which applies to this definition). Against Eqs. 13 and 36 they lie between <<c:.4f>> and <<d:.4f>>. At the three tested loads the extrapolated values "
    "agree with the closed forms to below $10^{-9}$ relative (here <<g:.1e>>), consistent with convergence to those values.\n\n"
    "**Jacobian.** The Jacobian of the coupled system, checked at $H = 0.3$, $k = 0.05$, with the pressure gradient term on, agrees with central differences to below $10^{-4}$ (here <<j:.0e>>).\n\n"
    "**Continuation.** The march in $k$ on 40 cells does not reach its last value, 1.2 times the $k$ of Eq. 36 (success: <<s>>). It stops below the "
    "turning point of the same grid by less than $10^{-4}$ in gas velocity (here <<x:.1e>>). It follows the lower branch and does not use $dk/dH$, so it is a second "
    "route to the turning point.\n\n"
    "**Identities.** The film without wall gradient carrying no liquid down, and the equality of its velocity with (36) for $\\beta = 1$, hold by construction for any laminar film of this "
    "kind. They test the coding only.",
    a=B["c3_order_min"], b=B["c3_order_max"], c=B["c3_exact_min"], d=B["c3_exact_max"], g=B["c2_gap"], j=B["jacobian_error"], s=B["c5_success"], x=B["c5_short"])

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time, through the
# configuration, and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_gap", "bound", dict(max=1e-8, basis="tolerance", note="coefficient 12 of Eq. 11, Richardson (80, 160)")),
    ("c2_gap", "bound", dict(max=1e-9, basis="tolerance", note="turning point against Eqs. 13 and 36, six values, Richardson (80, 160)")),
    *((f"c2_psi_H_{t}", "value", V(1e-6)) for t in CTX.loads),
    ("c3_order_min", "bound", dict(min=1.99, max=2.01, basis="theory", note="second order from three grids, 12 orders, lowest")),
    ("c3_order_max", "bound", dict(min=1.99, max=2.01, basis="theory", note="the same, highest")),
    ("c3_exact_min", "value", V(1e-3)),
    ("c3_exact_max", "value", V(1e-3)),
    ("c4_down", "exact", dict(note="IDENTITY of the film: downward flows at zero wall gradient, of 49 holdups")),
    ("c4_flow", "value", V(1e-6)),
    ("c4_down_dp", "exact", dict(note="IDENTITY: the same with the gas pressure gradient on the film")),
    ("c4_wall_dp", "bound", dict(max=1e-10, basis="identity", note="wall gradient at k = H(1-H)^3 with beta = 1")),
    ("c4_wall_velocity", "bound", dict(max=1e-10, basis="identity", note="velocity at zero wall gradient with beta = 1 over Eq. 36, minus 1, largest of 49 holdups")),
    ("jacobian_error", "bound", dict(max=1e-4, basis="tolerance", note="central differences, checks.check_jacobian")),
    ("c5_success", "exact", dict(note="continuation up to 1.2 times the flooding load: 0, it stops")),
    ("c5_short", "bound", dict(min=0.0, max=1e-4, basis="tolerance", note="1 - u_last/u_turning point, 40 cells")),
    ("c6_spread", "bound", dict(max=0.05, basis=CH, note="5 % of Table 3 as the scale; water, Table 1 loads")),
    ("c6_min", "value", V(1e-6)), ("c6_max", "value", V(1e-6)),
    ("c7_jump", "bound", dict(max=1e-4, basis=CH, note="four printed digits of the branch constants")),
    ("c8_med_min", "bound", dict(min=0.65, max=0.75, basis=CH, note="'about 70 %' (p. 504), lowest median over six FP")),
    ("c8_med_max", "bound", dict(min=0.65, max=0.75, basis=CH, note="the same, highest median")),
    ("c8_inside_least", "exact", dict(margin=B["c8_margin"], min_margin=1e-6, note="of 65 packings within 0.65 to 0.75, least over six FP")),
    ("c8_load_4", "value", V(1e-6)), ("c8_load_40", "value", V(1e-6)), ("c8_load_144", "value", V(1e-6)),
    ("c8_above_80", "exact", dict(margin=B["c8_above_margin"], min_margin=1e-4, note="of 65 packings with the loading point above FP 0.4 at 80 m3/(m2 h)")),
    ("c9_low", "bound", dict(min=0.0, basis=CH, note="slope of ln C_Fl on ln a minus two standard errors")),
    ("c9_slope", "value", V(1e-6)),
    ("c9_u_table", "value", V(1e-4)), ("c9_u_one", "value", V(1e-4)),
    ("c10_median_max", "value", V(1e-5)),
    ("c10_above_10", "exact", dict(margin=B["c10_margin"], min_margin=1e-4, note="of 65 packings above 6.7 % at 10 m3/(m2 h)")),
    ("c10_largest", "value", V(1e-5)),
    ("c11_below_least", "exact", dict(margin=1 - B["c11_largest"], min_margin=1e-3, note="of 64 packings, least over 20, 40, 60 m3/(m2 h)")),
    ("c11_median_20", "value", V(1e-5)),
    ("c12_in", "bound", dict(max=0.11, basis=CH, note="DIGITISED Fig. 4, 56 markers at 22.6 to 45.3 m3/(m2 h)")),
    ("c12_ratio", "bound", dict(min=1.5, basis=CH, note="DIGITISED Fig. 4, 59 markers beyond Table 1 over 56 inside")),
    ("c12_out", "value", V(1e-4)), ("c12_dry", "value", V(1e-4)),
    ("c13_in", "bound", dict(max=0.03, basis=CH, note="DIGITISED: gas load at 700 Pa/m, 22.6 to 45.3 m3/(m2 h), largest")),
    ("c13_out", "value", V(1e-4)),
    ("c13_line", "value", dict(rtol=1e-3, note="DIGITISED: gas load at 700 Pa/m, 45.3 m3/(m2 h), against the drawn line")),
    ("c14_dev", "bound", dict(max=0.05, basis=CH, note="DIGITISED: flood ends of Fig. 3, largest of three; 5 % of Table 3 as the scale")),
    ("plateau", "value", V(1e-5)),
    ("c15_peak_min", "bound", dict(min=1.3, basis=CH, note="DIGITISED: largest calculated over largest drawn, lowest of three panels")),
    *((f"c15_peak_{k}", "value", V(1e-3)) for k in "abc"),
    *((f"c15_moved_{k}", "value", V(1e-3)) for k in "abc"),
    *((f"c15_rival_{k}", "value", V(1e-3)) for k in "abc"),
    *((f"c15_window_{f}{k}", "value", V(1e-3)) for f in ("", "moved_", "rival_", "own_") for k in "abc"),
    ("c15_lump_min", "value", V(1e-3)),
    ("c16_min", "bound", dict(min=0.75, max=1.5, basis=CH, note="DIGITISED: best power of the bracket, lowest of three panels")),
    ("c16_max", "bound", dict(min=0.75, max=1.5, basis=CH, note="the same, highest")),
    ("c17_c15_dev", "value", V(1e-3)),
    ("c17_q_min", "value", V(1e-3)), ("c17_q_max", "value", V(1e-3)),
    ("c17_own_lowest", "exact", dict(note="of four windows, those in which the holdup of Eq. 12 in Eq. 16 has the lowest pooled rms")),
    ("c17_rms_printed", "value", V(1e-3)), ("c17_rms_moved", "value", V(1e-3)), ("c17_rms_rival", "value", V(1e-3)),
    ("c17_rms_own", "value", V(1e-3)), *((f"c17_whole_{f}", "value", V(1e-3)) for f in ("moved", "rival", "own")),
    ("c18_dev", "value", V(1e-3)),
    *((f"c18_at80_{k}", "value", V(1e-3)) for k in "abc"),
    ("ex_ubar", "value", V(1e-3)), ("ex_ubar_printed_form", "value", V(1e-3)),
    ("ex_dev_max", "bound", dict(max=0.002, basis=CH, note="appendix example of the 1995 paper (pp. 378 and 379): largest relative deviation of six printed values")),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
FIGS = ("fig4", "ends", "fig3", "lumps", "fit")
ROWS = [  # (label, configuration, studies rerun)
    ("no gas shear on the film at the loading point", replace(C0, share_load=0.0), ("film",)),
    ("gas pressure gradient on the film", replace(C0, beta=1.0), ("film",)),
    ("slip length of half a cell at the wall", replace(C0, slip=0.5), ("film",)),
    ("zero surface velocity in place of zero wall gradient", replace(C0, share_wall=0.5), ("film",)),
    ("beta = 1: shear short of zero wall gradient by H/2", replace(C0, share_wall_dp=-0.5), ("film",)),
    ("half of the gas pressure gradient on the film without wall gradient", replace(C0, beta_wall=0.5), ("film",)),
    ("(1 - H)^1.5 of Eq. 29 left out of the film's resistance", replace(C0, psi_powers=(0.0, 0.3)), ("film",)),
    ("Jacobian without the derivative of the shear", replace(C0, jac_shear=0.0), ("film",)),
    ("reference turning point with the pressure gradient", replace(C0, beta_reference=1.0), ("continuation",)),
    ("gas load raised to 0.9 of the flooding value only", replace(C0, k_top=0.9), ("continuation",)),
    ("liquid of 104e-6 m2/s, the top of Table 1", replace(C0, nu_top=104e-6), ("dropped",)),
    ("half of the gas pressure gradient on the film", replace(C0, beta_dropped=0.5), ("dropped",)),
    ("viscosity powers of Eqs. 35 and 40 dropped", replace(C0, mu_power=False), ("jump", "fraction")),
    ("exponent -0.194 for -0.326 at loading", replace(C0, n_S=-0.194), ("fraction",)),
    ("C_S regressed in place of C_Fl", replace(C0, load_column="C_S"), ("trend",)),
    ("exponent 6 for 13 in Eqs. 12 and 14", replace(C0, n13=6.0), ("step", *FIGS)),
    ("psi_Fl of Eq. 37 in Eq. 28", replace(C0, own_psi=True), ("flood_dp",)),
    ("exponent -0.326 for -0.194 at flooding", replace(C0, n_Fl=-0.326), ("trend", "fig4", "ends")),
    ("10000 for 13300 in the Froude factor of Eq. 29", replace(C0, C1=10000.0), ("fig4",)),
    ("no wall factor", replace(C0, d_S=None), ("fig4",)),
    ("loading and flooding velocities at the liquid load of the point in place of its flow ratio", replace(C0, ratio_refs=False), ("example", "fit", "step", "fig4", "fig3")),
    ("12^(1/6) of Eq. 6 dropped", replace(C0, six=False), ("fig3",)),
    ("reading: bracket of Eq. 16 on beta_L itself", replace(C0, q_printed=1.0), ("fig3",)),
    ("coefficient 6 for 10.5 in Eq. 15", replace(C0, c15=6.0), ("fig3", "lumps")),
    ("sensitivity: rival coefficient 8 for the CHOSEN 7", replace(C0, c_rival=8.0), ("fig3", "fit")),
    ("drawn curves replaced by curves computed as printed", replace(C0, synthetic=True), ("fit",)),
]
claims.define_rows([r for r, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    R = M.run(cfg, only, CTX)
    BREAK += [(row, n, R[n], claims.breaks(row, n, float(R[n]) if k != "exact" else int(R[n]))) for n, k, _ in SPEC if n in R]
TIMES["break table"] = time.time() - _s
print(f"{'injected defect or competing reading':<68} {'failed':>6}  examples (claim: value with the defect)")
for r, _, _ in ROWS:
    hit = [(n, x) for q, n, x, c in BREAK if q == r and c]
    print(f"{r:<68} {len(hit):6d}  " + "; ".join(f"{n}: {x if abs(x) > 1e-12 else 0:.4g}" for n, x in hit[:4]))
_open = sorted(set(claims.metrics) - {n for _, n, _, c in BREAK if c})
print(f"\n{len(ROWS)} rows; claims no row fails: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the authors derived their equations as this page does: their papers print the film, the conditions and the results, not the steps from the flooding conditions to Eqs. 13 and 36. That the zero-gradient condition of the 1999 paper is wrong. That a turning point of a laminar film is the physical mechanism of flooding. That Eq. 16 is a proven misprint, or
# that measured data favour one of the readings. Agreement with the authors' database, or that Fig. 4 is an independent test. A cause for the larger
# deviations at high liquid load. That the fitted lumps are diffusivities or an equilibrium slope. That the theoretical holdup is the real one.

# %% [markdown]
# ## What pymrm adds
#
# Little beyond a check. pymrm solves the film balance (`construct_grad`, `construct_div`, `continuation` with `newton`,
# `checks.find_roots`), and that balance has a closed form: the film verifies the load equations and does not extend them.
# R2 to R4 are printed algebra, with `find_roots` for one crossing. The film, the loading condition, the flooding conditions of the 1995 paper and the equations are the authors'.
# The page's own work is the solved film and the algebra from the conditions to Eqs. 13 and 36; the test of the zero-gradient condition of the 1999 paper, which needs the gas pressure gradient on the film that no paper
# read for this page mentions; the scan over Table 2; the check against the worked example of the 1995 paper; and the scores on the digitised figures. The authors' other publications
# (references 1 to 12 of the 1999 paper, apart from the two papers above) were not read, so priority is not claimed. No column model is solved here: we found no case in the paper that would test a column model.

# %% [markdown]
# ## Reuse

# %%
_lastdev = [100 * B["fig4_dev"][q][-1] for q in (67.9, 90.5, 113.2)]
_last2 = [100 * B["fig4_dev"][q][-1] for q in (135.8, 158.4)]
_pan = PAN["a"]["panel"]
_uL01 = [3600 * M.FPS[0] * M.Column(r, C0.aw, C0).at_ratio(M.FPS[0])[0] / C0.aw.root for r in CTX.loaded]
_inr = [100 * np.abs(B["fig4_dev"][q]).mean() for q in (22.6, 34.0, 45.3)]
_oth = [100 * np.abs(B["fig4_dev"][q]).mean() for q in (67.9, 90.5, 113.2, 158.4)]
say("- **Mass transfer between loading and flooding:** `Column.liquid_velocity(uV, uL, \"h_L\")` takes the holdup of Eq. 12, as the authors' worked example does; without the last argument it is Eq. 16 as printed, which in that example, at 0.8 of flooding, gives <<um:.0f>> % more liquid velocity and so a shorter column; the difference grows towards flooding. "
    "Use it only between the two velocities of `Column.refs(uV, uL)`; below the first it returns too low a value without a warning.\n"
    "- **Load limits of a packing in Table 2:** `Column(packing, fluids).u_S(uL)` and `.u_Fl(uL)` at a given liquid load `uL` in m/s (the value in m³/(m² h) divided by 3600), or `.at_ratio(FP)` at a given flow ratio, where `FP` is the flow parameter $(L/V)\\sqrt{\\rho_V/\\rho_L}$, not $L/V$ itself; the paper writes the limits for a given flow ratio. "
    "State which of the two you mean: the ratio of loading to flooding depends on it. The authors' data for the load limits cover liquid loads of 4.88 to 144 m³/(m² h), liquid densities of 750 to 1026 kg/m³, kinematic liquid viscosities "
    "of 0.40 to 104 × 10⁻⁶ m²/s, gas densities of 0.30 to 1.37 kg/m³, kinematic gas viscosities of 8.15 to 41.5 × 10⁻⁶ m²/s and gas load factors of 0.47 to 4.59 Pa$^{0.5}$ (Table 1, p. 499). Some comparisons on this page go outside them: Fig. 3 a has a gas density of <<rho:.3f>> kg/m³ and its loading point at <<la:.1f>> m³/(m² h), Fig. 4 goes up to 158.4 m³/(m² h), and in the scan of Table 2 (R2) the loading points at the smallest flow parameter lie at <<s1:.1f>> to <<s2:.1f>> m³/(m² h), and many gas load factors at the lowest and highest liquid loads lie outside the range too. "
    "<<nx:d>> of the <<n:d>> packings have no $C_S$ and $C_{Fl}$, and the functions stop with an error for them.\n"
    "- **Pressure drop:** `Column(packing, fluids, d_S=D).dp(uV, uL)` with the column diameter `D` in m; without `d_S` the wall factor of Eq. 24 is left out. Use it below `u_Fl(uL)` only: above it the function returns a meaningless number without a warning. For a packing without $C_{P,0}$ in Table 2 it returns `nan` or stops with an error. "
    "On the one packing that could be checked, the mean deviation was <<a:.0f>> to <<b:.0f>> % at the three wetted loads up to 45.3 m³/(m² h), <<c:.0f>> to <<d:.0f>> % at 67.9, 90.5, 113.2 and 158.4, and <<m5:.0f>> % at 135.8. At the last gas load drawn Eq. 28 was <<e:.0f>> to <<f:.0f>> % too low for 67.9 to 113.2, <<l5:.0f>> % too low for 135.8 and <<l8:.0f>> % too high for 158.4. "
    "Do not read the pressure drop at flooding off Eq. 28 and off the film as if they were one number.\n"
    "- **Transfer near flooding:** in the scored windows of Fig. 3, Eqs. 6 and 14 to 16 as printed give higher peak transfer units per metre than the drawn curves. The paper designs for loads of 70 to 80 % of flooding and calls operation over 80 % of the flooding load uneconomical (p. 504); "
    "the scored windows begin at the loading point and end at 0.97 of the drawn flood end, so they reach beyond that range, and beyond the gas load factor of 2.77 Pa$^{0.5}$ at which the authors' mass transfer data end (Table 1). For a rectification in which the surface tension falls from the top to the bottom of the column, the paper reduces the interface with its Eq. 20, which `Column` does not contain.\n"
    "- **The flooding velocity and the flooding holdup are different statements about the film.** Eq. 36 follows from zero gradient at the packing with the "
    "gas pressure gradient on the film, and from the turning point with shear alone; Eq. 13 follows from the turning point. If you change the "
    "film model, take both from one condition and one assumption about the pressure gradient.\n"
    "- **Another film model:** `Film` takes the pressure gradient term (`beta`), and `Film.fold(W, powers=(p, m))` a resistance coefficient with the factor $(1-H)^pH^m$, which the returned `k` contains. "
    "For another factor or another shear law change `_gas_mean` (the value and its derivative) for the turning point, `residual` for the full system, `profile` and `wall_gradient` for the velocity profile, and `at_share`, which contains the inverse of the shear law, for the loading point. "
    "The search for the turning point stays the same, and it stops with an error when there is not exactly one.\n"
    "- **Related pages:** `A3.8` (wetted area and transfer coefficients of random packings, and an absorber), `A1.1` (pressure drop of a dry "
    "bed), `G1.3` (two-phase flow through a bed with relative permeabilities), `D2.4` (turning points of a stirred reactor).",
    um=100 * (B["ex_ubar_printed_form"] / B["ex_ubar"] - 1), rho=M.chlorobenzene_ethylbenzene().rhoV, nx=len(CTX.rows) - len(CTX.loaded), n=len(CTX.rows), a=min(_inr), b=max(_inr), c=min(_oth), d=max(_oth),
    e=-max(_lastdev), f=-min(_lastdev), la=3600 * float(_pan.liquid(np.array([_pan.F_S]))[0]), m5=100 * np.abs(B["fig4_dev"][135.8]).mean(), l5=-_last2[0], l8=_last2[1], s1=min(_uL01), s2=max(_uL01))
assert _last2[0] < 0 < _last2[1]

# %%
# Numbers written in the opening, tied to their claims.
for literal, name in (("2.2 %", "c14_dev"), ("10 %", "c12_in"), ("17 %", "c12_out"), ("0.90", "c15_window_own_c"), ("1.04", "c15_window_own_a"), ("1.70", "c15_window_c"), ("1.89", "c15_window_b"), ("7 %", "c18_at80_a"), ("23 %", "c18_at80_b")):
    claims.says(literal, name)
assert min(B["c15_window_own_" + k] for k in "abc") == B["c15_window_own_c"] and max(B["c15_window_own_" + k] for k in "abc") == B["c15_window_own_a"]
assert min(B["c15_window_" + k] for k in "abc") == B["c15_window_c"] and max(B["c15_window_" + k] for k in "abc") == B["c15_window_b"]

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

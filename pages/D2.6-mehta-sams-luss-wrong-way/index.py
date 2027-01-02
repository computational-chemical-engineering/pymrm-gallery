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
# title: "Mehta, Sams and Luss (1981): wrong-way behaviour of a packed bed"
# description: "After a drop of the feed temperature the outlet of a packed bed can first get hotter: the peak of Mehta, Sams and Luss (1981) for an adiabatic plug-flow bed, a misprint in their formula corrected, checked by an independent transient solution, and how much of it axial heat dispersion leaves."
# categories: [sec:D, struct:S4, tier:T1, data:tier0, phase:gas-solid]
# date: 2026-11-30
# ---
#
# # Mehta, Sams and Luss (1981): wrong-way behaviour of a packed bed
#
# **Catalog ID:** `D2.6` · **Structures:** `S4` (transient convection and reaction,
# hyperbolic) · **Tier:** T1
#
# Cut the feed temperature of a packed bed with an exothermic reaction, and the outlet can
# first get hotter: fresh reactant passes the slowly moving cold front and burns in the part
# of the bed that is still hot. Mehta, Sams and Luss (1981) give the height of that peak from
# the new steady state alone, without solving the transient, for an irreversible first-order
# reaction in an adiabatic bed with plug flow. At their condition (activation energy 12 times
# $RT_0$, adiabatic temperature rise 15 % of the old feed temperature $T_0$, residence time 2
# divided by the rate constant at $T_0$) a feed that is 2 % colder on the absolute scale raises the
# outlet from 1.150 to 1.302 times $T_0$, before it drops to 1.129. **Use
# their formula (eq 59, with a misprint corrected) for the peak of the plug-flow model, not for
# the peak of a real bed: axial heat dispersion flattens it, and with a Peclet number of 500 only
# 23.6 % of that rise is left at this condition.** The Peclet number (superficial velocity times bed length
# times volumetric heat capacity of the fluid, over the effective axial heat conductivity) is
# chosen by this page, and the share is computed for this bed only, with a reactant front 500 times
# faster than the temperature front: compute your own bed with `model.DispersedBed`.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D2.6-mehta-sams-luss-wrong-way"  # equals the page directory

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
# Imports. pymrm contributes the transient models (model.py: upwind convection with the
# moving inflow value through shapes_d, divergence, NumJac, newton per implicit Euler
# step) and the checks (find_roots, observed_orders); the closed forms, the steady
# states and the box scheme on the characteristic grid are scipy (characteristics.py).
import re
import warnings
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.interpolate import CubicSpline
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
from characteristics import (Case, J, box_scheme, eq59_printed_scan, f_arr, gap_longbed,
                             one_root, steady_dense, x_adiabatic, x_R4, y_lab, y_minus, y_n1,
                             y_R4, yp_eq34, yp_eq35, yp_eq3940, yp_eq41, z_n1, zc_cooled,
                             zc_cooled_event, zc_n0, zcr, eq46_residual)
from model import DispersedBed, FrontFrame, LabFrame

warnings.filterwarnings("ignore", category=RuntimeWarning)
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
# A packed bed with an exothermic reaction runs at a steady state in which the gas
# heats up along the bed as the reactant burns. Lower the feed temperature in a step
# and the bed is expected to cool. It cools eventually, but in the first-order adiabatic
# case the exit temperature first rises above its initial steady-state value, an instance
# of wrong-way behaviour. The paper credits the first prediction to Boreskov and Slinko (1965)
# and to Crider and Foss (1966), and cites several later observations (pp. 234, 235). The mechanism is
# the difference in propagation speeds. The solid carries most of the heat capacity, so
# a temperature change travels at the thermal speed; the reactant travels with the gas,
# $v_c$ times faster ($v_c \gg 1$ for gas-solid beds, p. 237). Cold feed that has
# not yet reacted much therefore arrives at hot catalyst ahead of the cold front and
# burns there: the reactant that the hot bed consumed near the inlet at steady state is released
# downstream, on top of a bed that is still hot.
#
# Mehta, Sams and Luss (part 1 of a series) solve the pseudo-homogeneous plug-flow model
# (no axial dispersion, no fluid-solid resistance) by the method of characteristics.
# For a zeroth-order reaction they build the transient from steady profiles; for a
# first-order reaction in an adiabatic bed they show that the highest temperature occurs
# at the exit, on the cold front, and that it follows from the new steady state alone
# (eqs 50 to 59). Eq 34, the long-bed limit, "depends only on" $\gamma$, $\beta$ and
# $\theta$ (p. 238). They add that the model predicts a highest transient temperature that is
# independent of $v_c$, which "violates physical intuition" (p. 244), and that, for $v_c$ close
# to unity, fluid-solid heat transfer and axial dispersion "are expected to reduce considerably
# the peak temperature" (p. 244). R7 adds the axial heat dispersion.
#
# This page complements `D1.1` (steady pseudo-homogeneous ladder), `D2.2` (steady
# runaway criteria), `D2.3` (generalised parametric sensitivity and runaway) and `I1.2` (a
# two-phase monolith, where interphase transfer smooths the front). Here the model is pseudo-homogeneous, the front is a jump, and the peak
# sits on it. Not covered: intraparticle diffusion ($\phi_0 > 0$; the paper does not
# state its effectiveness factor for intermediate $\phi_0$, so reproducing Figs 11, 13
# dashed and 14 would require assuming one), cooled first-order transients (not analysed
# in the paper),
# steady-state multiplicity (outside this model, p. 244) and part 2 of the series.

# %% [markdown]
# ## The published model
#
# In the paper's groups (eq 1, p. 235): $x = C_A/C_{A0}$, $y = T/T_0$,
# $f(y) = k(T)/k(T_0) = \exp[\gamma(1 - 1/y)]$, $\gamma = E/RT_0$,
# $\beta = (-\Delta H)C_{A0}/(\rho_f c_f T_0)$, $z$ the length scaled by $u/[k(T_0)C_{A0}^{n-1}]$ and $t$
# **thermal** time: the time scale holds the bed's whole heat capacity, so the temperature
# characteristic has unit slope (eqs 25 to 27) and "After one thermal residence time
# ($t = z_r$) the peak exits the reactor" (p. 240). One fluid residence time is $z_r/v_c$.
#
# $$\frac{1}{v_c}\frac{\partial x}{\partial t} + \frac{\partial x}{\partial z} = -x^n H(x) f(y),
# \qquad \frac{\partial y}{\partial t} + \frac{\partial y}{\partial z} = \beta x^n H(x) f(y) + U(y_w - y)
# \qquad\text{(eqs 2, 3)}$$
#
# where $H(x)$ is the unit step (it matters only for $n = 0$ after depletion; the page's
# transient model is first order, $x > 0$).
#
# with $x(0,t) = 1$, $y(0,t) = \theta$ for $t \ge 0$ and the steady state with feed
# temperature 1 as initial state (eqs 4a to 4d). The steady states (eqs 5, 6) are $x_i, y_i$
# (feed 1) and $x_n, y_n$ (feed $\theta$). With $J(y) = y e^{\gamma/y} - \gamma\,\mathrm{Ei}(\gamma/y)$
# ($dJ/dy = e^{\gamma/y}$); the paper credits the closed steady states, eqs 13a and 13b, to
# Douglas and Eagleton (1962) (p. 236):
#
# | eq | as the page uses it | note |
# |---|---|---|
# | 13a | $z = e^{-\gamma}[J(y) - J(y_0)]/\beta$, $n = 0$, adiabatic | as printed |
# | 13b | $z = e^{-\gamma}[\mathrm{Ei}(\gamma/y) - \mathrm{Ei}(\gamma/y_0)] - e^{\gamma/a - \gamma}[\mathrm{Ei}(\gamma/y - \gamma/a) - \mathrm{Ei}(\gamma/y_0 - \gamma/a)]$, $a = y_0 + \beta$ | corrected: printed without $e^{-\gamma}$ on the second term (M1) |
# | 34 | $J(y_p) - J(1) = J(\theta + \beta) - J(\theta)$ | the limiting transient peak, as printed |
# | 35 | $\int_1^{y_p} dy/F = \int_\theta^{y_{cn}} dy/F$, $F = f + U(y_w - y)/\beta$ | cooled, $n = 0$ |
# | 39, 40, 41 | $dy_p/d\theta$ along $\theta$ | integrated as cross-checks of 35 and 34 |
# | 45, 46 | $G(y) = \mathrm{Ei}(\gamma/y) - e^{\gamma/(1+\beta)}\mathrm{Ei}[\gamma(1/y - 1/(1+\beta))]$; $G(y(T)) = \zeta e^\gamma + G(y_-(\tau))$ | 46 corrected: printed with minus signs on both $E_1$ terms (M3) |
# | 48 | $x(T) = x_n(\tau)\,[y(T) - 1 - \beta]/[y_-(\tau) - 1 - \beta]$ | |
# | 59 | $J(y_-) - J(1) = J(y_n(z)) - J(\theta)$ | corrected: printed with $\theta e^{\gamma/\theta}$ not divided by $\gamma$, at T the printed equation's sole positive root lies below $\theta$ (M2) |
#
# Here $(\zeta, \tau)$ are the characteristic coordinates of eq 25 ($z = \zeta + \tau$,
# $t = \zeta/v_c + \tau$), OE is the cold front $t = z$, and $y_-(z)$ is the temperature
# just ahead of it, which is the exit peak when $z = z_r$ (first order, adiabatic). The
# paper also cites eq 13a for the first-order case on p. 242 where 13b is meant, and dates
# Hansen and Jorgensen 1977 on p. 234 where the body and the reference list say 1974.
#
# | symbol | code |
# |---|---|
# | $\gamma, \beta, \theta, U, y_w, v_c, z_r$ | `Case(gamma, beta, theta, U, y_w, v_c, z_r)` |
# | $X(s, t), Y(s, t)$, $s = z - t$ | `FrontFrame.u[:, 0]`, `FrontFrame.u[:, 1]` |
# | $x_n, y_n, y_-$ on the front | `FrontFrame.front` |

# %% [markdown]
# ## Parameters and assumptions
#
# The parameters taken from the paper are read as strings from the data file below. The test condition T of Figs 9, 10 and 13: $\gamma = 12$, $\beta = 0.15$,
# $\theta = 0.98$, $v_c = 500$, $z_r = 2$, first order, adiabatic, $\phi_0 = 0$.
#
# - **A1 Time.** $t$ is thermal time, from the paper's definition (eq 1), its unit
#   slope of the temperature characteristic (eq 26) and Fig. 13, whose exit temperature
#   drops at the time labelled 2.0, like the exit position ($z$ = 2.0). A break row below treats the
#   plotted times as fluid-time numbers and divides them by $v_c$, placing the plotted
#   front exit at $z_r/v_c$ in thermal units.
# - **A2 Bed length** of Figs 7, 8 and 10 is not printed (an axis tick $Z_r$ only). The
#   page uses $z_r = 2$ from Fig. 13 for the baseline first-order case and varies $z_r$ in R4.
# - **A3 The paper's $\theta^*$** (p. 239, "a certain critical value") is not defined.
#   The page marks the feed temperature at which $y_p = 10$, a labelled tick of the log axis
#   of Figs 4 and 5, as its own marker.
# - **A4 Physics range.** The paper calls high peaks "unrealistically high values"
#   (p. 239). The page runs the transient model only where $y \le 2.5$ and shades
#   $y > 2$ in the figures.

# %%
PR = load_data("mehta-sams-luss-1981-printed.csv", page=PAGE, dtype=str, keep_default_na=False)
print(cite_data(load_meta("mehta-sams-luss-1981-printed.csv", page=PAGE)))


def printed(pr, item):
    """A printed entry, as the string printed."""
    return pr.loc[pr["item"] == item, "printed"].iloc[0]


def num(pr, item):
    return float(Fraction(printed(pr, item)))


def half_units(pr, item, exact):
    """Signed offset of a printed entry from the exact value (printed minus exact), in
    half-units of the entry's last digit."""
    s = printed(pr, item)
    dec = len(s.split(".")[1]) if "." in s else 0
    return (float(s) - exact) / (0.5 * 10.0 ** (-dec))


TOBS = (1.6, 1.9, 1.98)              # exit times of the R3 values (Fig. 13)
TAUS = (1.5, 1.9, 1.98)              # tau of the R5 collapse points at the exit
TPROF = (0.4, 0.8, 1.2, 1.6)         # profile times of Fig. 10
H_LAD = (200, 400, 800, 1600)        # V3: cells, at DT_H
DT_H = 2e-3
DT_LAD = (4e-3, 2e-3, 1e-3, 5e-4)    # V3 and the R3 peak: steps, at N_DT cells
N_DT = 800
N_PEAK = 10                          # the peak sees no grid (front ODEs): any N
VCS = (2.0, 50.0, 500.0, 5000.0)     # R5
LAB_LAD = (100, 200, 400, 800, 1600)  # R6, dt = h
PLUG_LAD = (400, 800, 1600)          # R7 without dispersion, dt = h
DISP_LAD = (100, 200, 400)           # R7 with dispersion, dt = h
PES = (500.0, 1600.0)                # R7: Peclet numbers of heat, chosen by this page
BOX_LAD = (1000, 2000, 4000)         # V2: nodes per unit length
R4_PTS = ((0.98, 1.0, (4e-3, 2e-3, 1e-3)),         # R4 model peaks: theta, z_r, dt ladder
          (0.98, 5.0, (8e-3, 4e-3, 2e-3)),
          (0.97, 2.0, (2e-3, 1e-3, 5e-4)))
N_R4 = 4


@dataclass(frozen=True)
class Cfg:
    """Everything the study reads; every break row changes one field."""
    pr: object = field(default_factory=lambda: PR)
    dgamma: float = 0.0            # every gamma read this much high
    printed13b: bool = False       # eq 13b as printed (M1)
    printed59: bool = False        # eq 59 as printed (M2)
    printed46: bool = False        # eq 46 as printed (M3)
    fluid_time: bool = False       # time read as fluid residence time t' = v_c t
    eq40_F: bool = True            # F(theta) in eq 40 (False: f(theta))
    box_oe: str = "trapezoid"      # rule of the box scheme's OE data
    inflow: str = "x_n"            # concentration fed to the front
    vc_read: str = "tau"           # R5: exit read at the time of tau, or at t = tau
    frame: str = "front"           # frame of the R3 transient
    mislabel: bool = False         # second level of every ladder at 5/8, read as a halving
    event_x: float = 0.0           # x of the DOP853 completion event (Fig. 8 cross-check)
    zcr_read: str = "front"        # z_cr from y_- on the front, or from the first cell's Y
    first_cell: float = None       # first cell fixed on every grid of the h ladder
    comp_dtheta: float = 0.0       # theta offset of the round-off companion
    lab_read: str = "max"          # R6: the refined maximum, or the value at t = 1.6
    pe_plug: float = np.inf        # R7: Peclet number of the run without dispersion
    pes: tuple = PES               # R7: Peclet numbers of the runs with dispersion


C0 = Cfg()


def cases(cfg):
    """The printed cases, gamma shifted by ``cfg.dgamma``."""
    pr, dg = cfg.pr, cfg.dgamma
    c0 = Case(gamma=num(pr, "gamma_fig7") + dg, beta=num(pr, "beta_fig7"),
              theta=num(pr, "theta_fig7"))
    c8 = Case(gamma=num(pr, "gamma_fig8") + dg, beta=num(pr, "beta_fig8"),
              theta=num(pr, "theta_fig8"), U=num(pr, "U_fig8"), y_w=num(pr, "yw_fig8"))
    c1 = Case(gamma=num(pr, "gamma_fig13") + dg, beta=num(pr, "beta_fig13"),
              theta=num(pr, "theta_fig13"), v_c=num(pr, "vc_fig13"), z_r=num(pr, "z_fig13"))
    g4 = num(pr, "gamma_fig4") + dg
    ad = {f"g12_b{printed(pr, k).lstrip('.')}": Case(gamma=g4, beta=num(pr, k))
          for k in ("beta_fig4_a", "beta_fig4_b", "beta_fig4_c")}
    for k in ("gamma_fig5_a", "gamma_fig5_c", "gamma_fig5_d"):
        ad[f"b15_g{printed(pr, k)}"] = Case(gamma=num(pr, k) + dg, beta=num(pr, "beta_fig5"))
    co = {f"g12_b{printed(pr, k).lstrip('.')}": Case(gamma=g4, beta=num(pr, k),
                                                      U=num(pr, "U_fig4"), y_w=num(pr, "yw_fig4"))
          for k in ("beta_fig4_a", "beta_fig4_b", "beta_fig4_c")}
    return c0, c8, c1, ad, co


say("Printed parameters (strings): Fig. 7 $\\gamma$ = <<g>>, $\\beta$ = <<b>>, $\\theta$ = <<t>>; "
    "Fig. 8 $\\beta$ = <<b8>>, $U$ = <<u8>>, $y_w$ = <<w8>>; Fig. 13 $v_c$ = <<vc>> at $z$ = <<z>>; "
    "Figs 4, 5 cooled curves $U$ = <<u4>>, $y_w$ = <<w4>>.",
    g=printed(PR, "gamma_fig7"), b=printed(PR, "beta_fig7"), t=printed(PR, "theta_fig7"),
    b8=printed(PR, "beta_fig8"), u8=printed(PR, "U_fig8"), w8=printed(PR, "yw_fig8"),
    vc=printed(PR, "vc_fig13"), z=printed(PR, "z_fig13"), u4=printed(PR, "U_fig4"),
    w4=printed(PR, "yw_fig4"))

# %% [markdown]
# ## The data
#
# One file, `mehta-sams-luss-1981-printed.csv` with its `.meta.yaml` sidecar: the
# parameters printed in the legends and captions of Figs 4, 5, 7, 8 and 13 and the
# completion lengths labelled in Figs 7 and 8 ($z_{ci}$, $z_{cn}$), kept as the printed
# strings and read from 300 ppi page images (the text layer garbles formulas). The paper
# prints no table and no experiment; its numbers are dimensionless model results.
# No curve is digitised into a data file; R3 compares two peaks of Figs 10 and 13, read by
# eye, with the formula. No dataset is borrowed from another page. A
# second file, `check_values.csv`, holds values of the page's functions at the test
# conditions computed by a separate route; it is not data about the world.
#
# Agreement with a printed number is the signed offset of the printed entry from the
# exact value (printed minus exact) in half-units of its last printed digit: a magnitude
# below 1 means the exact value rounds to the printed entry.

# %% [markdown]
# ## PyMRM implementation
#
# **Closed forms and steady states** (`characteristics.py`, scipy): eqs 13a, 13b, 34,
# 35, 45, 46, 48 and 59 with the exponential integral, each root the single root of
# `pymrm.checks.find_roots` on its physical range. Eqs 39 to 41 are integrated in
# $\theta$ (DOP853) as a cross-check of eqs 34 and 35, and eq 13b against DOP853 of the
# steady balance.
#
# **A general solver on the characteristic grid** (`characteristics.box_scheme`): the
# trapezoidal rule along both families of characteristics, second order, with the
# initial state on OBC and the front ODEs (eqs 50 to 53) on OE. It uses no
# closed forms and checks the first-order characteristic solution at the points in V2.
#
# **The transient model in the front frame** (`model.FrontFrame`, pymrm). In
# $s = z - t$ the temperature has no transport and the concentration moves at $v_c - 1$:
#
# $$\frac{\partial Y}{\partial t} = \beta X f(Y),\qquad
# \frac{1}{v_c}\frac{\partial X}{\partial t} + \Big(1 - \frac{1}{v_c}\Big)\frac{\partial X}{\partial s}
# = -X f(Y),\qquad X(0, t) = x_n(t),$$
#
# an exact change of variables ($\partial_t + \partial_z$ at fixed $z$ is $\partial_t$ at
# fixed $s$). Behind the front ($z < t$) the bed is the new steady state exactly: its
# domain of dependence is inlet data for $t > 0$ only. The front carries three ODEs in
# $t$: $x_n, y_n$ of the new steady state at $z = t$ and $y_-$ just ahead of the front
# (eqs 50 to 53). They are unknowns of the same Newton system: $x_n$ enters the upwind
# flux of $X$ as an external boundary value (`construct_convflux_upwind` with `shapes_d`,
# $d = 1$ as a coefficient, so the operator is assembled once), `construct_div` gives the
# divergence ($\nu = 0$), `NumJac` the Jacobian of the pointwise source, and each implicit
# Euler step is one `pymrm.newton` solve whose `success` is checked. The exit at lab time
# $t$ is at $s = z_r - t$, read by linear interpolation between cell centres and by the nearest cell value beyond them. The part
# $s > z_r - t$ is the bed continued past its exit, which nothing upstream sees.
#
# **The same physics in the lab frame** (`model.LabFrame`): upwind for $x$ and $y$ on a
# fixed grid in $z$, inlet $x = 1$, $y = \theta$, outflow at $z_r$, implicit Euler with
# $\Delta t = h$. The temperature jump is then a contact discontinuity that the numerical
# diffusion of upwind with an implicit Euler step smears.
#
# **The bed with axial heat dispersion** (`model.DispersedBed`), also on a fixed grid in $z$:
#
# $$\frac{\partial y}{\partial t} + \frac{\partial y}{\partial z} = \beta x f(y)
# + \frac{z_r}{Pe}\frac{\partial^2 y}{\partial z^2},\qquad
# Pe = \frac{\epsilon u\,\rho_f c_f L}{\lambda_{ax}}$$
#
# with $u$ the interstitial velocity (the paper's nomenclature), so that $\epsilon u$ is the
# superficial velocity, $L$ the bed length and $\lambda_{ax}$ the effective axial heat
# conductivity of the bed. The group follows from adding $\lambda_{ax}\,\partial^2 T/\partial z'^2$
# to the balance behind eq 3 and dividing by $\epsilon\rho_f c_f k(T_0) T_0$: the coefficient is
# $\lambda_{ax} k(T_0)/(\epsilon\rho_f c_f u^2)$, and $z_r = k(T_0)L/u$ turns it into $z_r/Pe$.
# Each step moves the temperature exactly one cell ($\Delta t = h$), which has no numerical
# diffusion, and then solves the source, the dispersion (`construct_grad`, `construct_div`)
# and the implicit upwind balance of $x$ in one `pymrm.newton` call. No dispersive heat flux
# passes the two end faces (outward normal, $\partial y/\partial n = 0$), so the feed brings in
# all the heat at $z = 0$. Species dispersion is left out, as in eq 2. The model knows nothing
# about the front, so with the dispersion switched off it checks the peak without eqs 50 to 53.
#
# ### Check values
#
# Before any claim is registered, selected steady-state and characteristic values are
# checked against values computed by a second route (numpy and scipy, written apart from
# this page) at T, at Fig. 8 and on the sweeps.

# %%
STEADY = {}


def initial(c):
    """DOP853 of the initial steady state (feed 1) on [0, z_r], cached per case."""
    if c not in STEADY:
        st = steady_dense(1.0, c, c.z_r * (1 + 1e-9))
        STEADY[c] = (lambda z: st.sol(z)[0], lambda z: st.sol(z)[1])
    return STEADY[c]


RUNS = {}


def front_run(c, n_s, dt, obs, inflow="x_n", y_over_vc=False, dt_last=None,
              first_cell=None, tol=1e-10, permc="COLAMD"):
    """A front-frame march to t = z_r, cached by everything it depends on."""
    key = (c, n_s, dt, tuple(obs), inflow, y_over_vc, dt_last, first_cell, tol, permc)
    if key not in RUNS:
        x0, y0 = initial(c)
        s_f = None
        if first_cell is not None:   # a break row: one cell of fixed width at s = 0
            s_f = np.concatenate([[0.0], np.linspace(first_cell, c.z_r, n_s)])
        m = FrontFrame(c, x0, y0, n_s=n_s, tol=tol, inflow=inflow,
                       cy=1.0 / c.v_c if y_over_vc else 1.0, permc_spec=permc, s_f=s_f)
        r = m.march(c.z_r, dt, obs=obs, dt_last=dt_last)
        if abs(r.t[-1] - c.z_r) > 1e-9:
            raise RuntimeError(f"march ended at t = {r.t[-1]}, not z_r")
        RUNS[key] = (m, r)
    return RUNS[key]


LAB = {}


def lab_run(c, n):
    """Lab-frame march with dt = h, the refined maximum of the last cell, cached."""
    if (c, n) not in LAB:
        x0, y0 = initial(c)
        L = LabFrame(c, x0, y0, n_z=n)
        dt = c.z_r / n
        r = L.march(c.z_r, dt)
        tau, pk = L.peak(r.obs["before_max"], dt)
        k = int(np.argmax(r.exit))      # the sampled maximum's level; L.peak refines it in time
        LAB[(c, n)] = {"t": r.t, "exit": r.exit, "peak": pk, "t_peak": r.t[k - 1] + tau,
                       "z_c": L.z_c[-1]}
    return LAB[(c, n)]


def lad(seq, cfg, coarse_first=True):
    """A ladder (coarsest first); a break row puts its second level at 5/8 of the first
    step (or 8/5 of the first cell count) while the orders still read it as a halving."""
    seq = list(seq)
    if cfg.mislabel:
        seq[1] = seq[0] * 5 / 8 if isinstance(seq[0], float) else seq[0] * 8 // 5
    return seq


def ladder(vals, ns):
    """observed_orders on stored values (``vals[n]``), one quantity at a time."""
    return observed_orders(lambda n: vals[n], ns)

# %% [markdown]
# ### The study
#
# `study(cfg, parts)` computes the numerical results used for the claims; the break table
# reruns it with one defect at a time, for the parts that defect reaches. Model runs are cached
# by every argument they depend on, so a defect that enters only the closed forms or a
# read reuses the runs.

# %%
def exit_closed(cfg, c1):
    """The characteristic solution at the exit at the times TOBS (A1: thermal time)."""
    ts = 1.0 / c1.v_c if cfg.fluid_time else 1.0       # thermal time per unit read
    return {t: y_lab(c1.z_r, t * ts, c1, cfg.printed46) for t in TOBS}


def part_sweep(cfg, M):
    """R2: the y_p = 10 markers of Figs 4, 5 and the cooled-adiabatic crossings."""
    _, _, _, ad, co = cases(cfg)
    for k, c in ad.items():
        M[f"r2_th10_ad_{k}"] = one_root(lambda th: yp_eq34(replace(c, theta=th)) - 10.0,
                                        0.94, 0.999, f"y_p = 10, {k}", n_scan=16)
    for k, c in co.items():
        M[f"r2_th10_co_{k}"] = one_root(lambda th: yp_eq35(replace(c, theta=th)) - 10.0,
                                        0.94, 0.999, f"cooled y_p = 10, {k}", n_scan=12)
    # where the cooled y_p overtakes the adiabatic one (p. 239), per beta of Fig. 4
    n_cross = 0
    for k in co:
        def d(th, k=k):
            return (np.log(yp_eq35(replace(co[k], theta=th)))
                    - np.log(yp_eq34(replace(ad[k], theta=th))))
        r = find_roots(d, 0.94, 0.999, n_scan=16)
        if len(r["roots"]) > 1:
            raise ValueError(f"cooled - adiabatic, {k}: {r['message']}")
        if r["roots"]:
            n_cross += 1
            M[f"r2_cross_{k}"] = r["roots"][0]
            M[f"r2_cross_yp_{k}"] = yp_eq34(replace(ad[k], theta=r["roots"][0]))
        else:
            M[f"r2_nocross_logratio_{k}"] = d(0.94)
    M["r2_n_cross"] = n_cross


def part_closed(cfg, M):
    """R1, the closed-form parts of R3 and R4, and V1."""
    c0, c8, c1, ad, co = cases(cfg)
    pr = cfg.pr
    p13, p59 = cfg.printed13b, cfg.printed59
    # R1: completion lengths of Figs 7, 8 against the printed labels
    M["r1_zci_fig7"], M["r1_zcn_fig7"] = zc_n0(1.0, c0), zc_n0(c0.theta, c0)
    (M["r1_zci_fig8"], M["r1_yci_fig8"]), (M["r1_zcn_fig8"], M["r1_ycn_fig8"]) = (
        zc_cooled(1.0, c8), zc_cooled(c8.theta, c8))
    for k in ("zci_fig7", "zcn_fig7", "zci_fig8", "zcn_fig8"):
        M[f"r1_hu_{k}"] = half_units(pr, k, M[f"r1_{k}"])
    M["v1_zc_event_gap"] = abs(zc_cooled_event(1.0, c8, x_event=cfg.event_x)[0] - M["r1_zci_fig8"])
    M["r1_yp_eq34"] = yp_eq34(c0)
    M["r1_yp_eq35"] = yp_eq35(c8)
    M["v1_eq41_gap"] = abs(yp_eq41(c0) - M["r1_yp_eq34"])
    M["v1_eq3940_gap"] = abs(yp_eq3940(c8, eq40_F=cfg.eq40_F) - M["r1_yp_eq35"])
    # V1: eq 13b against DOP853 of the steady balance at 200 cell centres
    zc = (np.arange(200) + 0.5) * c1.z_r / 200
    _, y0 = initial(c1)
    M["v1_13b_vs_dop853"] = max(abs(y_n1(z, 1.0, c1, p13) - y0(z)) for z in zc)
    # R3, closed form at the exit of T (n = 1)
    zr = c1.z_r
    yi, yn = y_n1(zr, 1.0, c1, p13), y_n1(zr, c1.theta, c1, p13)
    ym = y_minus(zr, c1, p13, p59)
    M["r3_eq59"], M["r3_yi_exit"], M["r3_yn_exit"] = ym, yi, yn
    M["r3_excursion"] = ym - yi
    M["r3_jump"] = ym - yn
    M["r3_jump_over_step"] = (ym - yn) / (1.0 - c1.theta)
    M["r3_yp_eq34"] = yp_eq34(c1)
    M["r3_gap"] = M["r3_yp_eq34"] - ym
    M["r3_gap_frac"] = M["r3_gap"] / M["r3_excursion"]
    M["r3_zcr"] = zcr(c1, p13)
    M["r3_eq59_printed_root"] = y_minus(zr, c1, p13, True)    # the only root of eq 59 as printed
    for t, v in exit_closed(cfg, c1).items():
        M[f"r3_exit_closed_t{t:g}"] = v
    # R4: the finite-bed peak against eq 34 (beta = 0.15, gamma = 12)
    c97 = replace(c1, theta=0.97)
    M["r4_yp_97"] = yp_eq34(c97)
    M["r4_ym_97_zr2"] = y_minus(2.0, c97, p13, p59)
    M["r4_ym_97_zr1"] = y_minus(1.0, c97, p13, p59)
    M["r4_ym_98_zr1"] = y_minus(1.0, c1, p13, p59)

    def gap(th):
        cc = replace(c1, theta=th)
        return yp_eq34(cc) - y_minus(zr, cc, p13, p59)
    for g_, nm in ((0.01, "001"), (0.1, "01")):
        rr = find_roots(lambda th: gap(th) - g_, 0.97, 0.999, n_scan=12, xtol=1e-15)["roots"]
        if len(rr) > 1:
            raise ValueError(f"gap {g_}: {len(rr)} roots")
        M[f"r4_theta_gap_{nm}"] = rr[0] if rr else float("nan")   # nan: none on the range
    # R4: long-bed approach (eq 56 by quadrature, no cancellation)
    lb = {}
    for z in (3.0, 4.0, 5.0):
        cz = replace(c1, z_r=z)
        g_ = gap_longbed(cz) if not p13 else float("nan")
        xn = float(x_adiabatic(y_n1(z, c1.theta, c1, p13), c1.theta, c1))
        lead = c1.beta * xn * float(f_arr(M["r3_yp_eq34"], c1) / f_arr(c1.theta + c1.beta, c1))
        lb[z] = (g_, lead)
    M["r4_longbed_rate_45"] = np.log(lb[4.0][0] / lb[5.0][0])
    M["r4_longbed_rate_34"] = np.log(lb[3.0][0] / lb[4.0][0])
    M["r4_f_thb"] = float(f_arr(c1.theta + c1.beta, c1))
    M["r4_longbed_rate_dev"] = M["r4_longbed_rate_45"] / M["r4_f_thb"] - 1.0
    M["v1_eq59p_left_min"], M["v1_eq59p_left_max"], M["v1_eq59p_right"] = (
        eq59_printed_scan(c1, c1.z_r))


BOX = {}


def part_box(cfg, M):
    """V2: the box scheme on the characteristic grid against the closed forms."""
    c1 = cases(cfg)[2]
    tg = [(0.5, 1.5), (0.02, 1.98), (0.1, 1.9), (0.0, 2.0)]
    vals = {}
    for n in BOX_LAD:
        if (c1, n, cfg.box_oe) not in BOX:    # cached: the box scheme uses no closed form
            o = box_scheme(c1, 1.0 / n, tg, oe=cfg.box_oe)
            BOX[(c1, n, cfg.box_oe)] = np.array([v[0] for v in o] + [o[0][1]])
        vals[n] = BOX[(c1, n, cfg.box_oe)]
    r = observed_orders(lambda n: vals[n], BOX_LAD)
    closed = np.array([y_R4(z, t, c1, cfg.printed46, cfg.printed13b) for z, t in tg]
                      + [x_R4(0.5, 1.5, c1, cfg.printed46)])
    M["v2_box_order"] = r["orders"][-1]
    M["v2_box_max_rel"] = float(np.max(np.abs(r["extrapolated"] / closed - 1.0)))
    # eqs 45, 46 evaluated on the box solution at the three interior points (all in R4b)
    M["v2_eq46_residual"] = max(abs(eq46_residual(y, z, t, c1, cfg.printed46))
                                for y, (z, t) in zip(r["extrapolated"][:3], tg[:3]))


def _peak_ladder(c, n_s, dts, cfg, zcr_ref=None):
    """y_-(z_r) on a dt ladder: values, orders, Richardson, z_cr from the front history."""
    vals, zv = {}, {}
    for k, dt in enumerate(lad(dts, cfg)):
        _, r = front_run(c, n_s, dt, (), inflow=cfg.inflow)
        vals[2 ** k] = r.front[-1, 2]
        if zcr_ref is not None:     # crossing of 1 + beta: root of a spline through the steps
            g = r.front[:, 2] - (1.0 + c.beta)
            if cfg.zcr_read == "cell":     # a break row: the first cell's history, not y_-
                g = r.y_cell0 - (1.0 + c.beta)
            rr = find_roots(CubicSpline(r.t, g), 0.0, c.z_r, n_scan=200, xtol=1e-13)["roots"]
            zv[2 ** k] = rr[0] if len(rr) == 1 else float("nan")   # nan: no single crossing
    ks = list(vals)
    o = ladder(vals, ks)
    out = {"o": o}
    if zcr_ref is not None:
        out["z"] = ladder(zv, ks)
    return out


def part_peak(cfg, M):
    """R3: the model's peak on the dt ladder, against eq 59; z_cr from the model."""
    c1 = cases(cfg)[2]
    ym = y_minus(c1.z_r, c1, cfg.printed13b, cfg.printed59)
    if cfg.frame == "lab":
        M["r3_peak_ext"] = lab_run(c1, LAB_LAD[-1])["peak"]
        M["r3_peak_in_err"] = M["r3_eq34_in_err"] = float("nan")
        return
    P = _peak_ladder(c1, N_PEAK, DT_LAD, cfg, zcr_ref=True)
    o = P["o"]
    M["v3_peak_dt_order_min"], M["v3_peak_dt_order_max"] = min(o["orders"]), max(o["orders"])
    M["r3_peak_dt1e3"] = o["values"][2]
    M["r3_peak_ext"], M["r3_peak_err"] = o["extrapolated"], o["error_estimate"]
    M["r3_peak_in_err"] = abs(o["extrapolated"] - ym) / o["error_estimate"]
    M["r3_peak_err_dt1e3"] = o["values"][2] - o["extrapolated"]
    M["r3_eq34_in_err"] = abs(yp_eq34(c1) - o["extrapolated"]) / o["error_estimate"]
    z = P["z"]
    zc = zcr(c1) if not cfg.printed59 else float("nan")
    M["r3_zcr_model_ext"] = z["extrapolated"]
    M["r3_zcr_model_in_err"] = abs(z["extrapolated"] - zc) / z["error_estimate"]
    M["r3_zcr_model_order"] = z["orders"][-1]


def part_peak4(cfg, M):
    """R4: the model's peak at three more (theta, z_r) points against eq 59."""
    c1 = cases(cfg)[2]
    worst, orders = 0.0, []
    for th, zr, dts in R4_PTS:
        c = replace(c1, theta=th, z_r=zr)
        o = _peak_ladder(c, N_R4, dts, cfg)["o"]
        orders += o["orders"]
        worst = max(worst, abs(o["extrapolated"] - y_minus(zr, c)) / o["error_estimate"])
        M[f"r4_model_peak_{th:g}_{zr:g}"] = o["extrapolated"]
    M["r4_model_in_err_max"] = worst
    M["r4_model_order_min"], M["r4_model_order_max"] = min(orders), max(orders)


def part_exit(cfg, M):
    """V3: exit values on the h and dt ladders, extrapolated on both axes; eq 43; companion."""
    c1 = cases(cfg)[2]
    obs = TOBS + TPROF
    hl = lad(H_LAD, cfg)
    hv = {n: front_run(c1, n2, DT_H, obs, first_cell=cfg.first_cell) for n, n2 in zip(H_LAD, hl)}
    dv = {2 ** k: front_run(c1, N_DT, dt, obs) for k, dt in enumerate(lad(DT_LAD, cfg))}

    def ex(run, t):
        m, r = run
        return m.exit_value(r.obs[t][0], t)
    ho, do, ext, err = [], [], {}, {}
    for t in TOBS:
        oh = ladder({n: ex(hv[n], t) for n in H_LAD}, H_LAD)
        od = ladder({k: ex(dv[k], t) for k in dv}, list(dv))
        ho += oh["orders"]
        do += od["orders"]
        base = ex(hv[H_LAD[-1]], t)                    # N = 1600, dt = DT_H
        corr_h = oh["extrapolated"] - oh["values"][-1]
        corr_dt = od["extrapolated"] - od["values"][DT_LAD.index(DT_H)]
        ext[t] = base + corr_h + corr_dt
        err[t] = oh["error_estimate"] + od["error_estimate"]
        M[f"r3_exit_ext_t{t:g}"] = ext[t]
        M[f"_exit_err_t{t:g}"] = err[t]
        M[f"_exit_finest_diff_t{t:g}"] = abs(oh["values"][-1] - oh["values"][-2])
    M["v3_h_order_min"], M["v3_h_order_max"] = min(ho), max(ho)
    M["v3_dt_order_min"], M["v3_dt_order_max"] = min(do), max(do)
    closed = exit_closed(cfg, c1)
    M["r3_exit_in_err_max"] = max(abs(ext[t] - closed[t]) / err[t] for t in TOBS)
    M["r3_exit_err_max"] = max(err.values())
    # the peak sees no grid: its differences across the h ladder
    pk = [hv[n][1].front[-1, 2] for n in H_LAD]
    M["v3_peak_h_diff"] = float(np.max(np.abs(np.diff(pk))))
    # round-off companion at N = 800: newton tol 1e-12, and a second ordering
    cc = replace(c1, theta=c1.theta + cfg.comp_dtheta)
    comp = 0.0
    for kw in ({"tol": 1e-12}, {"permc": "MMD_AT_PLUS_A"}):
        run = front_run(cc, H_LAD[-2], DT_H, obs, **kw)
        comp = max(comp, max(float(np.max(np.abs(np.asarray(run[1].obs[t][0]) - np.asarray(hv[H_LAD[-2]][1].obs[t][0]))))
                             for t in TOBS))
    M["v3_companion"] = comp
    dmin = min(M[f"_exit_finest_diff_t{t:g}"] for t in TOBS)
    M["v3_companion_over_diff"] = comp / dmin if dmin > 0 else float("nan")
    # eq 43: the exit history rises on every step between OBC (t = z_r/v_c) and OE (t = z_r)
    if cfg.frame == "lab":
        L = lab_run(c1, LAB_LAD[-1])
        t, y = L["t"], L["exit"]
    else:
        _, r = hv[H_LAD[-1]]
        t, y = r.t, r.exit
    sel = (t > c1.z_r / c1.v_c) & (t <= c1.z_r + 1e-12)
    M["_eq43_inc"] = np.diff(y[sel])
    M["_profiles"] = hv[H_LAD[-1]]


def part_vc(cfg, M):
    """R5: exit histories at four v_c against tau; collapse after extrapolation."""
    c1 = cases(cfg)[2]
    ks = (1, 2, 4)
    ext, err, peaks = {}, {}, []
    for vc in VCS:
        c = replace(c1, v_c=vc)
        tob = tuple((c.z_r - tau) / vc + tau for tau in TAUS)   # exit time of each tau
        runs = {k: front_run(c, 100 * k, 4e-3 / k, tob + TAUS) for k in ks}
        peaks.append(runs[4][1].front[-1, 2])
        # a break row reads the exit at t = tau, without the delay and the factor of tau
        tread = tob if cfg.vc_read == "tau" else TAUS
        for tau, t in zip(TAUS, tread):
            o = ladder({k: runs[k][0].exit_value(runs[k][1].obs[t][0], t) for k in ks}, ks)
            ext[(vc, tau)], err[(vc, tau)] = o["extrapolated"], o["error_estimate"]
    M["_vc_runs"] = (ext, err)
    worst_rows = 0.0
    for tau in TAUS:
        e = [ext[(vc, tau)] for vc in VCS]
        M[f"r5_spread_tau{tau:g}"] = max(e) - min(e)
        M[f"r5_spread_over_err_tau{tau:g}"] = (max(e) - min(e)) / max(err[(vc, tau)] for vc in VCS)
        row = y_R4(c1.z_r - tau, tau, c1, cfg.printed46)
        worst_rows = max(worst_rows, max(abs(ext[(vc, tau)] - row) / err[(vc, tau)] for vc in VCS))
    M["r5_rows_in_err_max"] = worst_rows
    M["r5_peak_spread"] = max(peaks) - min(peaks)


def part_lab(cfg, M):
    """R6: the lab frame at dt = h, N = 100 to 1600."""
    c1 = cases(cfg)[2]
    q, share = {}, {}
    for n in LAB_LAD:
        L = lab_run(c1, n)
        z = L["z_c"]                  # the last cell centre
        yi = y_n1(z, 1.0, c1)
        if cfg.lab_read == "max":
            q[n], ref = L["peak"], y_minus(z, c1)
        else:                         # a break row: the value at t = 1.6
            k = int(round(1.6 / (c1.z_r / n)))
            q[n], ref = L["exit"][k], y_lab(z, 1.6, c1)
        share[n] = (q[n] - yi) / (ref - yi)
    o = ladder(q, LAB_LAD)
    M["r6_share_1600"] = share[LAB_LAD[-1]]
    M["r6_share_100"] = share[LAB_LAD[0]]
    M["r6_peak_1600"] = q[LAB_LAD[-1]]
    M["r6_order_max"] = max(o["orders"])
    M["r6_order_min"] = min(o["orders"])
    M["r6_t_peak_1600"] = lab_run(c1, LAB_LAD[-1])["t_peak"] if cfg.lab_read == "max" else 1.6
    M["_lab_orders"] = o["orders"]


DISP = {}


def disp_run(c, pe, n):
    """Outlet history of the bed with axial heat dispersion on ``n`` cells, cached."""
    if (c, pe, n) not in DISP:
        DISP[(c, pe, n)] = DispersedBed(c, pe, n).march(*initial(c), c.z_r)
    return DISP[(c, pe, n)]


def disp_ladder(c, pe, ns, cfg):
    """Peak and rise (peak minus initial outlet value) extrapolated on the last two grids at
    the scheme's first order; the error is the change from the previous pair of grids."""
    q = {}
    for n, n2 in zip(ns, lad(ns, cfg)):
        _, ex = disp_run(c, pe, n2)
        q[n] = np.array([ex.max(), ex.max() - ex[0]])
    v = list(q.values())
    e0, e1 = 2 * v[1] - v[0], 2 * v[2] - v[1]
    order = ladder({n: q[n][0] for n in ns}, ns)["orders"][-1]
    return {"peak": e1[0], "rise": e1[1], "peak_err": abs(e1[0] - e0[0]),
            "rise_err": abs(e1[1] - e0[1]), "order": order, "finest_rise": v[2][1]}


def part_disp(cfg, M):
    """R7: the peak on a fixed grid without front equations, and with axial heat dispersion."""
    c1 = cases(cfg)[2]
    ym = y_minus(c1.z_r, c1)
    exc = ym - y_n1(c1.z_r, 1.0, c1)
    d = disp_ladder(c1, cfg.pe_plug, PLUG_LAD, cfg)
    M["r7_plug_peak"], M["r7_plug_peak_err"] = d["peak"], d["peak_err"]
    M["r7_plug_in_err"] = abs(d["peak"] - ym) / d["peak_err"]
    M["r7_eq34_in_err"] = abs(yp_eq34(c1) - d["peak"]) / d["peak_err"]
    M["r7_plug_order"] = d["order"]
    M["_plug_finest_share"] = d["finest_rise"] / exc
    orders = []
    for pe, pe_run in zip(PES, cfg.pes):
        d = disp_ladder(c1, pe_run, DISP_LAD, cfg)
        M[f"r7_peak_{pe:.0f}"] = d["peak"]
        M[f"r7_share_{pe:.0f}"] = d["rise"] / exc
        M[f"_share_err_{pe:.0f}"] = d["rise_err"] / exc
        orders.append(d["order"])
    M["r7_disp_order_min"], M["r7_disp_order_max"] = min(orders), max(orders)


PARTS = {"closed": part_closed, "sweep": part_sweep, "box": part_box, "peak": part_peak, "peak4": part_peak4,
         "exit": part_exit, "vc": part_vc, "lab": part_lab,
         "disp": part_disp}
ORDER = ("closed", "sweep", "box", "peak", "peak4", "exit", "vc", "lab", "disp")


def study(cfg, parts=ORDER):
    M = {}
    for p in ORDER:
        if p in parts:
            PARTS[p](cfg, M)
    return M


M = study(C0)

# %%
def check_values(M):
    """The page's value of every check-value row, from M and direct calls."""
    c0, c8, c1, ad, co = cases(C0)
    cv = {k: M[v] for k, v in {
        "T0_zci_eq13a": "r1_zci_fig7", "T0_zcn_eq13a": "r1_zcn_fig7",
        "T0_zci_halfunits_0488": "r1_hu_zci_fig7", "T0_zcn_halfunits_0608": "r1_hu_zcn_fig7",
        "T_yp_eq34": "r1_yp_eq34", "T8_zci": "r1_zci_fig8", "T8_zcn": "r1_zcn_fig8",
        "T8_yci": "r1_yci_fig8", "T8_ycn": "r1_ycn_fig8",
        "T8_zci_halfunits_0526": "r1_hu_zci_fig8", "T8_zcn_halfunits_0673": "r1_hu_zcn_fig8",
        "T8_yp_eq35": "r1_yp_eq35", "T1_yi_exit": "r3_yi_exit", "T1_yn_exit": "r3_yn_exit",
        "T1_yminus_exit_eq59": "r3_eq59", "T1_jump_exit_eq58": "r3_jump",
        "T1_gap_eq34_minus_eq59": "r3_gap", "T1_gap_over_excursion": "r3_gap_frac",
        "T1_excursion_exit": "r3_excursion", "T1_zcr": "r3_zcr",
        "T1_exit_y_t1p6_vc500": "r3_exit_closed_t1.6", "T1_exit_y_t1p9_vc500": "r3_exit_closed_t1.9",
        "T1_exit_y_t1p98_vc500": "r3_exit_closed_t1.98", "T1_longbed_rate_f_thb": "r4_f_thb",
        "yp10_theta_adiabatic_g12_b0p15": "r2_th10_ad_g12_b15",
        "yp10_theta_adiabatic_g12_b0p2": "r2_th10_ad_g12_b2",
        "yp10_theta_adiabatic_g12_b0p3": "r2_th10_ad_g12_b3",
        "yp10_theta_adiabatic_b0p15_g10": "r2_th10_ad_b15_g10",
        "yp10_theta_adiabatic_b0p15_g16": "r2_th10_ad_b15_g16",
        "yp10_theta_adiabatic_b0p15_g20": "r2_th10_ad_b15_g20",
        "yp10_theta_cooled_g12_b0p15": "r2_th10_co_g12_b15",
        "yp10_theta_cooled_g12_b0p2": "r2_th10_co_g12_b2",
        "yp10_theta_cooled_g12_b0p3": "r2_th10_co_g12_b3",
        "T_yp_eq34_th0p97": "r4_yp_97", "T1_yminus_zr2_th0p97": "r4_ym_97_zr2",
        "T1_yminus_zr1_th0p97": "r4_ym_97_zr1", "T1_yminus_zr1_th0p98": "r4_ym_98_zr1",
        "T1_theta_gap_0p01_zr2": "r4_theta_gap_001", "T1_theta_gap_0p1_zr2": "r4_theta_gap_01",
    }.items()}
    cv["T1_xi_exit"] = float(x_adiabatic(M["r3_yi_exit"], 1.0, c1))
    cv["T1_xn_exit"] = float(x_adiabatic(M["r3_yn_exit"], c1.theta, c1))
    cv["T1_y_zeta0p5_tau1p5"] = y_R4(0.5, 1.5, c1)
    cv["T1_x_zeta0p5_tau1p5"] = x_R4(0.5, 1.5, c1)
    cv["T1_y_zeta0p02_tau1p98"] = y_R4(0.02, 1.98, c1)
    cv["T1_y_zeta0p1_tau1p9"] = y_R4(0.1, 1.9, c1)
    cv["T1_yn_t1p2_at_front"] = y_n1(1.2, c1.theta, c1)
    cv["T1_yminus_t1p2_at_front"] = y_minus(1.2, c1)
    cv["T1_y_z1p6_t1p2_vc500"] = y_lab(1.6, 1.2, c1)
    cv["T1_longbed_coeff"] = float(f_arr(M["r3_yp_eq34"], c1) / f_arr(c1.theta + c1.beta, c1))
    return cv


CV = check_values(M)
assert_check_values(CV, page=PAGE);

# %% [markdown]
# ## Results
#
# ### R1: the scaling, pinned by the printed completion lengths (Figs 7, 8)

# %%
for k in ("zci_fig7", "zcn_fig7", "zci_fig8", "zcn_fig8"):
    claims.value(f"r1_hu_{k}", M[f"r1_hu_{k}"], rtol=1e-6)
n_hu = claims.count("r1_n_within_half_unit", [abs(M[f"r1_hu_{k}"]) for k in
                    ("zci_fig7", "zcn_fig7", "zci_fig8", "zcn_fig8")], 1.0, above=False,
                    min_margin=0.05, note="printed completion lengths that the exact value rounds to")
claims.value("r1_yp_eq34", M["r1_yp_eq34"], rtol=1e-9)
for k in ("zci_fig7", "zcn_fig7", "zci_fig8", "zcn_fig8"):
    claims.value(f"r1_{k}", M[f"r1_{k}"], rtol=1e-9)
claims.value("r1_yp_eq35", M["r1_yp_eq35"], rtol=1e-9)
say("The completion lengths of the zeroth-order beds are $z_{ci}$ = <<a:.6f>> and $z_{cn}$ = "
    "<<b:.6f>> for Fig. 7 (adiabatic, eq 13a; printed <<pa>>, <<pb>>: <<ha:+.3f>> and <<hb:+.3f>> "
    "half-units) and <<c:.6f>>, <<d:.6f>> for Fig. 8 (cooled, eqs 10 and 17; printed <<pc>>, <<pd>>: "
    "<<hc:+.3f>> and <<hd:+.3f>> half-units). <<n:d>> of <<nt:d>> printed lengths are what the exact "
    "values round to, consistent with the paper's length scale and its labels $t = z_{ci}$ and "
    "$t = z_{cn}$. The limiting peaks are $y_p$ = <<p34:.6f>> (eq 34, Fig. 7) and <<p35:.6f>> "
    "(eq 35, Fig. 8).",
    a=M["r1_zci_fig7"], b=M["r1_zcn_fig7"], c=M["r1_zci_fig8"], d=M["r1_zcn_fig8"],
    pa=printed(PR, "zci_fig7"), pb=printed(PR, "zcn_fig7"), pc=printed(PR, "zci_fig8"),
    pd=printed(PR, "zcn_fig8"), ha=M["r1_hu_zci_fig7"], hb=M["r1_hu_zcn_fig7"],
    hc=M["r1_hu_zci_fig8"], hd=M["r1_hu_zcn_fig8"], n=n_hu, nt=4, p34=M["r1_yp_eq34"],
    p35=M["r1_yp_eq35"])

# %% [markdown]
# ### R2: the long-bed limit over the feed temperatures of Figs 4 and 5
#
# The right panel leaves out the four cooled curves of Fig. 5.

# %%
c0_, c8_, c1_, AD, CO = cases(C0)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for i, (keys, title) in enumerate(((("g12_b15", "g12_b2", "g12_b3"), "Fig. 4: gamma = 12"),
                                   (("g12_b15", "b15_g10", "b15_g16", "b15_g20"),
                                    "Fig. 5: beta = 0.15"))):
    for k in keys:
        th = np.linspace(0.94, 0.9995, 120)
        y = [yp_eq34(replace(AD[k], theta=t)) for t in th]
        l, = ax[i].semilogy(th, y, label=f"adiabatic {k}")
        ax[i].plot(M[f"r2_th10_ad_{k}"], 10, "o", color=l.get_color(), ms=4)
        if i == 0:
            yc = [yp_eq35(replace(CO[k], theta=t)) for t in th[::3]]
            ax[i].semilogy(th[::3], yc, "--", color=l.get_color(), label=f"cooled {k}")
            ax[i].plot(M[f"r2_th10_co_{k}"], 10, "s", mfc="none", color=l.get_color(), ms=5)
    ax[i].axhspan(2.0, 1e4, color="0.9", zorder=0)
    ax[i].set(xlabel="new feed temperature theta", ylabel="limiting peak y_p (eqs 34, 35)",
              ylim=(1, 1e4), title=title)
    ax[i].legend(fontsize=7)
plt.suptitle("shaded: y > 2, a caution limit chosen by this page; markers: y_p = 10")
plt.tight_layout()
plt.show()

for k in AD:
    claims.value(f"r2_th10_ad_{k}", M[f"r2_th10_ad_{k}"], rtol=1e-9)
for k in CO:
    claims.value(f"r2_th10_co_{k}", M[f"r2_th10_co_{k}"], rtol=1e-7)
claims.bound("v1_eq41_gap", M["v1_eq41_gap"], max=1e-10, basis="identity", structural=True,
             note="eq 34 is eq 41 integrated in theta; the gap is the DOP853 tolerance")
claims.bound("v1_eq3940_gap", M["v1_eq3940_gap"], max=1e-9, basis="tolerance",
             note="eqs 39, 40 by DOP853 (rtol 1e-12) against eq 35 by quadrature")
claims.bound("v1_zc_event_gap", M["v1_zc_event_gap"], max=1e-10, basis="tolerance",
             note="z_ci of Fig. 8 by quadrature against a DOP853 event on x = 0")
claims.exact("r2_n_cross", M["r2_n_cross"], note="betas of Fig. 4 with a crossing on [0.94, 0.999]")
for k in CO:
    if f"r2_cross_{k}" in M:
        claims.value(f"r2_cross_{k}", M[f"r2_cross_{k}"], rtol=1e-7)
        claims.value(f"r2_cross_yp_{k}", M[f"r2_cross_yp_{k}"], rtol=1e-5)
    else:
        claims.value(f"r2_nocross_logratio_{k}", M[f"r2_nocross_logratio_{k}"], rtol=1e-7)
say("Eq 41 integrated in $\\theta$ meets eq 34 to <<a:.1e>> (an identity; DOP853 tolerance), "
    "eqs 39, 40 meet eq 35 to <<b:.1e>>. Marker of each curve, $\\theta$ at $y_p$ = 10: adiabatic "
    "$\\gamma$ = 12 with $\\beta$ = 0.15, 0.2, 0.3: <<c:.5f>>, <<d:.5f>>, <<e:.5f>>; $\\beta$ = 0.15 "
    "with $\\gamma$ = 10, 16, 20: <<f:.5f>>, <<g:.5f>>, <<h:.5f>>; cooled ($U$ = 1, $y_w$ = 0.9), "
    "$\\beta$ = 0.15, 0.2, 0.3: <<i:.5f>>, <<j:.5f>>, <<k:.5f>>. Below these the peaks climb by "
    "orders of magnitude within a few hundredths of $\\theta$: the paper's \"unrealistically high "
    "values\" (p. 239).",
    a=M["v1_eq41_gap"], b=M["v1_eq3940_gap"], c=M["r2_th10_ad_g12_b15"], d=M["r2_th10_ad_g12_b2"],
    e=M["r2_th10_ad_g12_b3"], f=M["r2_th10_ad_b15_g10"], g=M["r2_th10_ad_b15_g16"],
    h=M["r2_th10_ad_b15_g20"], i=M["r2_th10_co_g12_b15"], j=M["r2_th10_co_g12_b2"],
    k=M["r2_th10_co_g12_b3"])
say("The paper states that for sufficiently small $\\theta$ the limiting peak \"attained in a "
    "cooled reactor is higher\" (p. 239). On $\\theta$ in [0.94, 0.999] the cooled curve of Fig. 4 "
    "overtakes the adiabatic one for <<n:d>> of the 3 values of $\\beta$: at $\\theta$ = <<a:.5f>> "
    "($\\beta$ = 0.2) and <<b:.5f>> ($\\beta$ = 0.3), where both peaks are already near $y$ = "
    "<<ya:.0f>> and <<yb:.0f>>, far outside the model's physics. For $\\beta$ = 0.15 the cooled "
    "peak stays below the adiabatic one down to $\\theta$ = 0.94 (natural logarithm of the ratio <<c:.3f>> there). The "
    "statement is borne out for two of the three pairs in the scanned interval, with both "
    "crossings at peaks in the paper's unrealistically high range.",
    n=M["r2_n_cross"], a=M["r2_cross_g12_b2"], b=M["r2_cross_g12_b3"],
    ya=M["r2_cross_yp_g12_b2"], yb=M["r2_cross_yp_g12_b3"], c=M["r2_nocross_logratio_g12_b15"])

# %% [markdown]
# ### R3: the exit history and temperature profiles (Figs 13 and 10) by the full model
#
# The pymrm model at $N$ = 1600 cells and $\Delta t = 2 \times 10^{-3}$: the exit history (Fig. 13)
# and the profiles at the times of Fig. 10, with the characteristic solution (eqs 13b,
# 45, 46, 59) as lines.

# %%
m16, r16 = M["_profiles"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
tt = np.linspace(0.0, 2.0, 201)
ax[0].plot(r16.t, r16.exit, lw=1.5, label="pymrm, front frame (N 1600, dt 2e-3)")
ax[0].plot(tt[1:-1], [y_lab(2.0, t, c1_) for t in tt[1:-1]], "k--", lw=1,
           label="characteristics (eqs 13b, 45, 46, 59)")
ax[0].plot([2.0, 2.0], [M["r3_yn_exit"], M["r3_eq59"]], "k:", lw=1)
ax[0].axhline(M["r3_yp_eq34"], color="C3", lw=0.8, label="eq 34 (long-bed limit)")
ax[0].set(xlabel="thermal time t", ylabel="exit temperature y(z_r, t)", ylim=(1.10, 1.35),
          title="computed exit history, condition of Fig. 13, phi_0 = 0")
ax[0].legend(fontsize=7)
for t in TPROF:
    u, fr = r16.obs[t]
    s = m16.s_c[m16.s_c <= 2.0 - t]
    zz = s + t
    behind = r16.t[r16.t <= t]
    l, = ax[1].plot(np.concatenate([behind, zz]),
                    np.concatenate([r16.front[r16.t <= t, 1], u[: len(s), 1]]), label=f"t = {t:g}")
    zg = np.linspace(t + 1e-3, 2.0, 40)
    ax[1].plot(zg, [y_lab(z, t, c1_) for z in zg], "k--", lw=0.8)
ax[1].set(xlabel="z", ylabel="y", title="computed profiles, condition of Fig. 10; dashed: characteristics")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.show()

# %%
claims.value("r3_eq59", M["r3_eq59"], rtol=1e-9)
claims.value("r3_yp_eq34", M["r3_yp_eq34"], rtol=1e-9)
claims.value("r3_gap", M["r3_gap"], rtol=1e-8)
claims.value("r3_gap_frac", M["r3_gap_frac"], rtol=1e-8)
claims.value("r3_excursion", M["r3_excursion"], rtol=1e-9)
claims.value("r3_yi_exit", M["r3_yi_exit"], rtol=1e-9)
claims.value("r3_yn_exit", M["r3_yn_exit"], rtol=1e-9)
claims.value("r3_peak_err", M["r3_peak_err"], rtol=1e-3)
claims.value("r3_exit_err_max", M["r3_exit_err_max"], rtol=1e-3)
claims.value("r3_jump", M["r3_jump"], rtol=1e-9)
claims.value("r3_jump_over_step", M["r3_jump_over_step"], rtol=1e-9)
claims.value("r3_zcr", M["r3_zcr"], rtol=1e-9)
claims.value("r3_eq59_printed_root", M["r3_eq59_printed_root"], rtol=1e-9)
claims.value("r3_peak_ext", M["r3_peak_ext"], rtol=1e-8)
claims.value("r3_peak_err_dt1e3", M["r3_peak_err_dt1e3"], rtol=1e-4)
claims.bound("r3_peak_in_err", M["r3_peak_in_err"], max=1.0, basis="chosen",
             note="the extrapolated model peak within 1 of its own error estimates of eq 59; "
                  "eq 34 lies about 10 estimates away, so the bound separates the two")
claims.value("r3_eq34_in_err", M["r3_eq34_in_err"], rtol=1e-3)
claims.bound("v3_peak_dt_order_min", M["v3_peak_dt_order_min"], min=0.9, max=1.1, basis="theory")
claims.bound("v3_peak_dt_order_max", M["v3_peak_dt_order_max"], min=0.9, max=1.1, basis="theory")
claims.bound("v3_peak_h_diff", M["v3_peak_h_diff"], max=1e-12, basis="identity", structural=True,
             note="the front ODEs see no grid: the peak differs across N only by newton round-off")
claims.value("r3_zcr_model_ext", M["r3_zcr_model_ext"], rtol=1e-7)
claims.bound("r3_zcr_model_in_err", M["r3_zcr_model_in_err"], max=1.0, basis="chosen",
             note="z_cr from the model's front history within 1 error estimate of the closed form")
inc = M["_eq43_inc"]
n_rise = claims.count("r3_eq43_rising_steps", inc, 0.0, min_margin=1e-12, relative=False,
                      note="sampled exit increments after OBC through front arrival on which the temperature rises (eq 43)")
claims.exact("r3_eq43_n_steps", len(inc), structural=True,
             note="steps of dt = DT_H between z_r/v_c and z_r: set by the step, no defect moves it")
for t in TOBS:
    claims.value(f"r3_exit_closed_t{t:g}", M[f"r3_exit_closed_t{t:g}"], rtol=1e-9)
    claims.value(f"r3_exit_ext_t{t:g}", M[f"r3_exit_ext_t{t:g}"], rtol=1e-6)
claims.bound("r3_exit_in_err_max", M["r3_exit_in_err_max"], max=10.0, basis="chosen",
             note="each extrapolated exit value within 10 of its error estimates of the closed form")
claims.bound("v3_h_order_min", M["v3_h_order_min"], min=0.7, max=1.3, basis="theory")
claims.bound("v3_h_order_max", M["v3_h_order_max"], min=0.7, max=1.3, basis="theory")
claims.bound("v3_dt_order_min", M["v3_dt_order_min"], min=0.7, max=1.3, basis="theory")
claims.bound("v3_dt_order_max", M["v3_dt_order_max"], min=0.7, max=1.3, basis="theory")
claims.bound("v3_companion_over_diff", M["v3_companion_over_diff"], max=1e-2, basis="tolerance",
             note="newton tol 1e-12 and a second permc_spec against the finest h difference")
say("**The peak.** The model's exit peak is $y_-(z_r)$ on its front, integrated from the paper's "
    "front ODEs (eqs 50 to 53); corrected eq 59 gives $y_-(z_r)$ once $y_n(z_r)$ is known. It converges in $\\Delta t$ with "
    "orders <<o1:.4f>> to <<o2:.4f>> and extrapolates to <<pe:.8f>>; eq 59 (corrected) gives "
    "<<p59:.8f>>, a distance of <<r:.4f>> error estimates (the error at $\\Delta t = 10^{-3}$ is "
    "<<e3:.2e>>). This checks the closed form and its correction; "
    "the box scheme on the characteristic grid (V2 below) uses no closed form, but takes its front "
    "values from the same eqs 50 to 53. R7 reaches the peak without them. Across the $h$ ladder the peak differs by at most 1e-12 (here <<hd:.1e>>): "
    "the front ODEs see no grid. The long-bed limit eq 34 gives <<p34:.6f>>, <<g:.5f>> higher "
    "(<<e34:.1f>> error estimates of the peak): "
    "<<gf:.2%>> of the excursion <<ex:.6f>> above the initial exit temperature <<yi:.6f>>. "
    "The jump across the front at the exit is <<j:.6f>>, <<js:.3f>> times the feed step "
    "$1 - \\theta$ (eq 58 says more than 1 times), down to the new steady state <<yn:.6f>>.",
    o1=M["v3_peak_dt_order_min"], o2=M["v3_peak_dt_order_max"], pe=M["r3_peak_ext"],
    p59=M["r3_eq59"], r=M["r3_peak_in_err"], e3=M["r3_peak_err_dt1e3"], hd=M["v3_peak_h_diff"],
    e34=M["r3_eq34_in_err"],
    p34=M["r3_yp_eq34"], g=M["r3_gap"], gf=M["r3_gap_frac"], ex=M["r3_excursion"],
    yi=M["r3_yi_exit"], j=M["r3_jump"], js=M["r3_jump_over_step"], yn=M["r3_yn_exit"])
say("**The paper's own curves** support the correction. Digitised by eye on a 600 ppi image (line "
    "width about 0.002), the peak of Fig. 13 is at about 1.307 and the front of Fig. 10 at $t$ = 1.6 "
    "at about 1.297; corrected eq 59 gives <<a:.3f>> and <<b:.3f>>. The printed curves lie slightly "
    "higher, in Fig. 13 even above the upper limit eq 34 (<<d:.3f>>), cause not established. Eq 59 as printed has its only positive root at <<c:.3f>>, below "
    "the feed temperature.",
    a=M["r3_eq59"], b=y_minus(1.6, c1_), c=M["r3_eq59_printed_root"], d=M["r3_yp_eq34"])
say("**The exit history.** Among the <<n:d>> increments between sampled exit values after OBC "
    "($t = z_r/v_c$) through the front arrival ($t = z_r$), the model's exit temperature rises "
    "on <<nr:d>> (eq 43). "
    "Extrapolated on both axes (orders in $h$ <<h1:.3f>> to <<h2:.3f>>, in $\\Delta t$ <<d1:.3f>> to "
    "<<d2:.3f>>), the exit values at $t$ = 1.6, 1.9, 1.98 are <<a:.6f>>, <<b:.6f>>, <<c:.6f>> "
    "against <<ac:.6f>>, <<bc:.6f>>, <<cc:.6f>> from the characteristics, at most <<w:.2f>> error "
    "estimates apart (largest estimate <<ee:.1e>>). Separate runs at $N$ = 800 with Newton tolerance "
    "$10^{-12}$ or a second ordering change the state at the three output times by less than 1 % of the smallest "
    "finest-grid difference of the exit samples (here <<cp:.1e>>). The "
    "critical length where the front first exceeds $1 + \\beta$ is $z_{cr}$ = <<zc:.6f>> "
    "(closed form), and <<zm:.6f>> from the model's front history (<<zr:.2f>> error estimates).",
    n=len(inc), nr=n_rise, h1=M["v3_h_order_min"], h2=M["v3_h_order_max"],
    d1=M["v3_dt_order_min"], d2=M["v3_dt_order_max"], a=M["r3_exit_ext_t1.6"],
    b=M["r3_exit_ext_t1.9"], c=M["r3_exit_ext_t1.98"], ac=M["r3_exit_closed_t1.6"],
    bc=M["r3_exit_closed_t1.9"], cc=M["r3_exit_closed_t1.98"], w=M["r3_exit_in_err_max"],
    ee=M["r3_exit_err_max"], cp=M["v3_companion_over_diff"], zc=M["r3_zcr"],
    zm=M["r3_zcr_model_ext"], zr=M["r3_zcr_model_in_err"])

# %% [markdown]
# ### R4: how far the long-bed limit (eq 34) lies above the exit peak of a finite bed
#
# Eq 59 (checked against the front ODEs in R3 and V2, and without them in R7) against eq 34 over $\theta$ in [0.97, 0.999] for
# $\gamma = 12$, $\beta = 0.15$ and three bed lengths.

# %%
th = np.linspace(0.97, 0.999, 59)
yp = np.array([yp_eq34(replace(c1_, theta=t)) for t in th])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(th, yp, "k", lw=2, label="eq 34 (long-bed limit)")
for zr in (1.0, 2.0, 5.0):
    ym_ = np.array([y_minus(zr, replace(c1_, theta=t)) for t in th])
    yi_ = y_n1(zr, 1.0, c1_)
    ax[0].plot(th, ym_, "--", label=f"eq 59, z_r = {zr:g}")
    ax[1].semilogy(th, (yp - ym_) / (ym_ - yi_), label=f"z_r = {zr:g}")
for (t_, zr, _) in R4_PTS + ((0.98, 2.0, None),):
    key = f"r4_model_peak_{t_:g}_{zr:g}"
    ax[0].plot(t_, M[key] if key in M else M["r3_peak_ext"], "o", color="C3", ms=4)
ax[0].axhspan(2.0, 2.5, color="0.9", zorder=0)
ax[0].set(xlabel="theta", ylabel="peak temperature", ylim=(1.1, 2.5),
          title="dots: pymrm model, extrapolated in dt")
ax[0].legend(fontsize=7)
ax[1].set(xlabel="theta", ylabel="(eq 34 - eq 59) / excursion", title="relative overshoot of eq 34")
ax[1].legend(fontsize=7)
plt.tight_layout()
plt.show()

claims.value("r4_yp_97", M["r4_yp_97"], rtol=1e-9)
claims.value("r4_ym_97_zr2", M["r4_ym_97_zr2"], rtol=1e-9)
claims.value("r4_ym_97_zr1", M["r4_ym_97_zr1"], rtol=1e-9)
claims.value("r4_ym_98_zr1", M["r4_ym_98_zr1"], rtol=1e-9)
claims.value("r4_theta_gap_001", M["r4_theta_gap_001"], rtol=1e-9)
claims.value("r4_theta_gap_01", M["r4_theta_gap_01"], rtol=1e-9)
claims.bound("r4_model_in_err_max", M["r4_model_in_err_max"], max=10.0, basis="chosen",
             note="each extrapolated model peak within 10 of its error estimates of eq 59")
claims.bound("r4_model_order_min", M["r4_model_order_min"], min=0.8, max=1.2, basis="theory")
claims.bound("r4_model_order_max", M["r4_model_order_max"], min=0.8, max=1.2, basis="theory")
claims.value("r4_longbed_rate_45", M["r4_longbed_rate_45"], rtol=1e-6)
claims.value("r4_longbed_rate_34", M["r4_longbed_rate_34"], rtol=1e-6)
claims.value("r4_f_thb", M["r4_f_thb"], rtol=1e-9)
claims.value("r4_longbed_rate_dev", M["r4_longbed_rate_dev"], rtol=1e-4)
say("At $\\theta$ = 0.97 eq 34 gives <<a:.4f>>; the exit peak of a bed of length 2 is <<b:.4f>> "
    "and of length 1 <<c:.4f>> (at $\\theta$ = 0.98, length 1: <<d:.4f>>). On the R4 interval, the "
    "reported crossings of the 0.01 and 0.1 overshoots of eq 34 over the peak of the $z_r$ = 2 bed "
    "are $\\theta$ = <<e:.6f>> and <<f:.6f>>, respectively, with the larger gaps on the "
    "lower-$\\theta$ side. The model reproduces eq 59 at the three further points "
    "($\\theta$, $z_r$) = (0.98, 1), (0.98, 5), (0.97, 2) within <<w:.2f>> error estimates "
    "(orders <<o1:.3f>> to <<o2:.3f>>). The approach to eq 34 is asymptotically exponential in the bed length, "
    "with leading term $\\beta x_n(z_r) f(y_p)/f(\\theta + \\beta)$: the gap decays at <<k1:.5f>> per "
    "unit length between $z_r$ = 3 and 4 and <<k2:.5f>> between 4 and 5, against the rate "
    "$f(\\theta + \\beta)$ = <<fr:.5f>> of $x_n$ (<<dv:.2e>> relative).",
    a=M["r4_yp_97"], b=M["r4_ym_97_zr2"], c=M["r4_ym_97_zr1"], d=M["r4_ym_98_zr1"],
    e=M["r4_theta_gap_001"], f=M["r4_theta_gap_01"], w=M["r4_model_in_err_max"],
    o1=M["r4_model_order_min"], o2=M["r4_model_order_max"],
    k1=M["r4_longbed_rate_34"], k2=M["r4_longbed_rate_45"], fr=M["r4_f_thb"],
    dv=M["r4_longbed_rate_dev"])

# %% [markdown]
# ### R5: a peak independent of $v_c$, which "violates physical intuition" (p. 244)
#
# The front ODEs hold no $v_c$, so the peak is independent of it by construction (a
# structural statement, measured below as a check). The exit history depends on $v_c$
# only through the time at which a characteristic point reaches the exit:
# $\tau = (t - z_r/v_c)/(1 - 1/v_c)$. The model at four values of $v_c$ on a combined
# ladder ($N$ = 100, 200, 400 with $\Delta t$ = 4e-3, 2e-3, 1e-3):

# %%
ext_vc, err_vc = M["_vc_runs"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
for vc in VCS:
    c = replace(c1_, v_c=vc)
    m_, r_ = front_run(c, 400, 1e-3, tuple((c.z_r - tau) / vc + tau for tau in TAUS) + TAUS)
    ax[0].plot(r_.t, r_.exit, label=f"v_c = {vc:g}")
    ax[1].plot((r_.t - c.z_r / vc) / (1 - 1 / vc), r_.exit, label=f"v_c = {vc:g}")
ax[0].set(xlabel="t", ylabel="exit temperature", ylim=(1.10, 1.35), title="against lab time")
ax[1].set(xlabel="tau = (t - z_r/v_c)/(1 - 1/v_c)", ylabel="exit temperature",
          ylim=(1.10, 1.35), xlim=(0, 2), title="against tau: one curve")
ax[0].legend(fontsize=7)
plt.tight_layout()
plt.show()

for tau in TAUS:
    claims.value(f"r5_spread_tau{tau:g}", M[f"r5_spread_tau{tau:g}"], rtol=1e-2)
    claims.bound(f"r5_spread_over_err_tau{tau:g}", M[f"r5_spread_over_err_tau{tau:g}"], max=1.0,
                 basis="chosen", note="spread across v_c below the largest error estimate")
claims.bound("r5_rows_in_err_max", M["r5_rows_in_err_max"], max=10.0, basis="chosen",
             note="every extrapolated exit value within 10 error estimates of the tau row")
claims.bound("r5_peak_spread", M["r5_peak_spread"], max=1e-12, basis="identity", structural=True,
             note="the front ODEs contain no v_c")
say("The peaks at the four $v_c$ differ by <<p:.1e>> (round-off). After extrapolation the exit "
    "values at $\\tau$ = 1.5, 1.9, 1.98 spread across $v_c$ by <<a:.1e>>, <<b:.1e>>, <<c:.1e>>: "
    "<<ra:.2f>>, <<rb:.2f>>, <<rc:.2f>> of the largest error estimate at that $\\tau$, and every value "
    "is within <<w:.2f>> error estimates of the characteristic solution. The exit histories "
    "agree within the estimated errors at the sampled $\\tau$; the characteristic time map accounts "
    "for both the delay $z_r/v_c$ and the time scale $1 - 1/v_c$. That is a property of this model, which leaves out fluid-solid heat transfer "
    "resistance and axial heat dispersion. The paper expects them to cut the peak considerably when "
    "$v_c$ is close to 1 (p. 244); R7 shows that dispersion does so at $v_c$ = 500 too.",
    p=M["r5_peak_spread"], a=M["r5_spread_tau1.5"], b=M["r5_spread_tau1.9"],
    c=M["r5_spread_tau1.98"], ra=M["r5_spread_over_err_tau1.5"], rb=M["r5_spread_over_err_tau1.9"],
    rc=M["r5_spread_over_err_tau1.98"], w=M["r5_rows_in_err_max"])

# %% [markdown]
# ### R6: what upwind with implicit Euler loses on a fixed grid
#
# The same physics on a fixed grid in $z$ (upwind, implicit Euler, $\Delta t = h$): the
# refined maximum of the last cell against eq 59 at that cell's centre.

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.0))
for n in LAB_LAD:
    L = lab_run(c1_, n)
    ax.plot(L["t"], L["exit"], lw=1, label=f"lab frame, N = {n}")
ax.plot(r16.t, r16.exit, "k", lw=1.5, label="front frame, N = 1600")
ax.set(xlabel="t", ylabel="exit temperature", ylim=(1.10, 1.35), title="exit history, T")
ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

claims.value("r6_share_1600", M["r6_share_1600"], rtol=1e-6)
claims.value("r6_share_100", M["r6_share_100"], rtol=1e-6)
claims.value("r6_peak_1600", M["r6_peak_1600"], rtol=1e-8)
claims.value("r6_t_peak_1600", M["r6_t_peak_1600"], rtol=1e-6)
claims.bound("r6_order_max", M["r6_order_max"], max=0.5, basis="chosen",
             note="no measurable convergence: every observed order below 0.5")
claims.value("r6_order_min", M["r6_order_min"], rtol=1e-3)
say("At $N$ = 1600 the lab-frame model reaches <<p:.5f>> at $t$ = <<tp:.4f>>, <<s:.1%>> of the "
    "excursion at the last cell centre (<<s1:.1%>> at $N$ = 100). The successive differences grow: "
    "observed orders <<o1:.2f>> to <<o2:.2f>> on <<nl:d>> levels, so these levels give no basis for "
    "a limit extrapolation. The spike just ahead of the front is narrow (the exit history climbs "
    "from <<a:.4f>> at $t$ = 1.98 to <<b:.4f>> at 2.0), while upwind with an implicit "
    "Euler step $\\Delta t = h$ has a numerical diffusivity $h$ and smears a contact "
    "discontinuity over a width of order $(h t)^{1/2}$, which shrinks only as the square root "
    "of the cell size. This is a property of that scheme in any code, not of the fixed grid: "
    "moving the temperature exactly one cell per step on a fixed grid keeps <<sx:.1%>> of the "
    "excursion at the same $N$ (R7). In the front frame the temperature is not transported, so it "
    "has no numerical diffusion.",
    p=M["r6_peak_1600"], tp=M["r6_t_peak_1600"], s=M["r6_share_1600"], s1=M["r6_share_100"],
    o1=M["r6_order_min"], o2=M["r6_order_max"], nl=len(LAB_LAD), a=M["r3_exit_closed_t1.98"],
    b=M["r3_eq59"], sx=M["_plug_finest_share"])

# %% [markdown]
# ### R7: the peak without the front equations, and with axial heat dispersion
#
# `model.DispersedBed` at the condition of Fig. 13 ($v_c$ = 500), first without dispersion and
# then with it. The two Peclet numbers are chosen by this page, not taken from the paper.

# %%
fig, ax = plt.subplots(figsize=(6.5, 4.0))
t_, e_ = disp_run(c1_, np.inf, PLUG_LAD[-1])
ax.plot(t_, e_, "k", lw=1.2, label=f"no dispersion, N = {PLUG_LAD[-1]}")
for pe in reversed(PES):
    t_, e_ = disp_run(c1_, pe, DISP_LAD[-1])
    ax.plot(t_, e_, label=f"Peclet number {pe:.0f}, N = {DISP_LAD[-1]}")
ax.axhline(M["r3_eq59"], color="C3", lw=0.8, ls="--", label="eq 59 (corrected)")
ax.set(xlabel="thermal time t", ylabel="exit temperature", ylim=(1.10, 1.35),
       title="axial heat dispersion flattens the exit peak")
ax.legend(fontsize=7)
plt.tight_layout()
plt.show()

claims.value("r7_plug_peak", M["r7_plug_peak"], rtol=1e-7)
claims.bound("r7_plug_in_err", M["r7_plug_in_err"], max=1.0, basis="chosen",
             note="the peak without front equations within 1 of its own error estimates of eq 59")
claims.value("r7_eq34_in_err", M["r7_eq34_in_err"], rtol=1e-3)
claims.bound("r7_plug_order", M["r7_plug_order"], min=0.8, max=1.2, basis="theory")
for pe in PES:
    claims.value(f"r7_peak_{pe:.0f}", M[f"r7_peak_{pe:.0f}"], rtol=1e-7)
    claims.value(f"r7_share_{pe:.0f}", M[f"r7_share_{pe:.0f}"], rtol=1e-6)
claims.bound("r7_disp_order_min", M["r7_disp_order_min"], min=0.8, max=1.2, basis="theory")
claims.bound("r7_disp_order_max", M["r7_disp_order_max"], min=0.8, max=1.2, basis="theory")
say("**Without dispersion** the peak extrapolates to <<p:.5f>> (first order, observed <<o:.2f>>; "
    "error estimate <<e:.1e>>), <<r:.2f>> error estimates from corrected eq 59 (<<p59:.5f>>) and "
    "<<r34:.1f>> from the long-bed limit eq 34. This run holds no front equation, so it is an "
    "independent check of eq 59.",
    p=M["r7_plug_peak"], o=M["r7_plug_order"], e=M["r7_plug_peak_err"], r=M["r7_plug_in_err"],
    p59=M["r3_eq59"], r34=M["r7_eq34_in_err"])
say("**With dispersion** the exit peak is <<a:.4f>> at a Peclet number of <<pa:.0f>> and <<b:.4f>> at "
    "<<pb:.0f>>. The rise above the bed's own initial exit temperature is <<sa:.1%>> and <<sb:.1%>> "
    "of the plug-flow excursion (grid error estimates <<ea:.0e>> and <<eb:.0e>> of the excursion). "
    "At both Peclet numbers eq 59 is an upper bound, and far above the peak, although $v_c$ is 500. "
    "The lab-frame run of R6 at $N$ = <<n:d>> has the numerical diffusivity of a Peclet number of "
    "<<n:d>> and leaves <<sl:.1%>>, close to the <<sb:.1%>> of the physical dispersion at that value.",
    a=M["r7_peak_500"], b=M["r7_peak_1600"], pa=PES[0], pb=PES[1], sa=M["r7_share_500"],
    sb=M["r7_share_1600"], ea=M["_share_err_500"], eb=M["_share_err_1600"], n=LAB_LAD[-1],
    sl=M["r6_share_1600"])

# %% [markdown]
# ## Validation
#
# - **Check values**: every row of `check_values.csv` (second route) reproduced above.
# - **V1 limits and identities**: eq 41 integrated equals eq 34; eqs 39, 40 integrated
#   equal eq 35; eq 34 is eq 59 with $y_n = \theta + \beta$ (the same formula, by
#   construction); eq 13b against DOP853 of the steady balance.
# - **V2 a general solver**: the box scheme on the characteristic grid against the
#   closed-form temperatures at three interior points and on the front, with one concentration comparison and
#   an eq 46 residual.
# - **The peak without the front equations** (R7): a fixed grid in $z$ with the temperature
#   moved one cell per step, against corrected eq 59.
# - **V3 the pymrm model**: orders in $h$ and $\Delta t$, Richardson, a round-off
#   companion (above).

# %%
claims.bound("v1_13b_vs_dop853", M["v1_13b_vs_dop853"], max=1e-11, basis="tolerance",
             note="eq 13b (corrected) against DOP853 (rtol 1e-13) at 200 cell centres")
claims.bound("v2_box_order", M["v2_box_order"], min=1.9, max=2.1, basis="theory")
claims.bound("v2_box_max_rel", M["v2_box_max_rel"], max=1e-9, basis="tolerance",
             note="box scheme, Richardson on 1000, 2000, 4000 nodes per unit, against the closed forms")
claims.bound("v2_eq46_residual", M["v2_eq46_residual"], max=1e-8, basis="tolerance",
             note="eqs 45, 46 (corrected) evaluated on the box solution, relative to zeta e^gamma")
say("Eq 13b (corrected) meets DOP853 of the steady balance to <<a:.1e>> at 200 cell centres. The box "
    "scheme converges with order <<o:.4f>> and, extrapolated, meets the characteristic solution at four "
    "points to <<b:.1e>> (relative), and eq 46 (corrected) evaluated on the box solution leaves a "
    "relative residual of <<c:.1e>>, supporting the corrections to eqs 46 and 59 (break rows below).",
    a=M["v1_13b_vs_dop853"], o=M["v2_box_order"], b=M["v2_box_max_rel"], c=M["v2_eq46_residual"])
claims.value("v1_eq59p_left_min", M["v1_eq59p_left_min"], rtol=1e-9)
claims.value("v1_eq59p_left_max", M["v1_eq59p_left_max"], rtol=1e-9)
claims.value("v1_eq59p_right", M["v1_eq59p_right"], rtol=1e-9)
lo, hi, rt = M["v1_eq59p_left_min"], M["v1_eq59p_left_max"], M["v1_eq59p_right"]
say("Eq 59 as printed has no solution with $y_-$ in [1, 50] at T: its left side spans "
    "[<<lo:.4g>>, <<hi:.4g>>] there while its right side is <<rt:.4g>>. Its only positive root at T is "
    "<<pr:.6f>>, below the feed temperature $\\theta$ and outside the peak range, so it cannot be the peak. Eq 56 integrated "
    "(here by quadrature, in `gap_longbed`) has the right one, and it is the corrected eq 59.",
    lo=lo, hi=hi, rt=rt, pr=M["r3_eq59_printed_root"])

# %% [markdown]
# ### The break table
#
# Every non-structural registered claim has a break row that fails it. Each row injects
# one defect through `Cfg` (a misprint, a reading of the paper, a model or solver
# setting) and reruns the parts of the study the defect reaches; the claims it fails are
# counted. Only finite values are recorded. The row for eq 59 as printed uses the computed
# positive root (below $\\theta$ at T) in place of the peak and fails the claims it reaches. The
# control fails nothing.

# %%
def printed_row(item, new, parts):
    """A break row that mistypes one printed entry."""
    pr = PR.copy()
    i = pr.index[pr["item"] == item][0]
    old = pr.at[i, "printed"]
    pr.at[i, "printed"] = new
    return f"printed {item} {old} -> {new}", replace(C0, pr=pr), parts


DEFECTS = [
    ("gamma read 0.1 high (12.1 for 12)", replace(C0, dgamma=0.1), ("closed", "sweep")),
    ("eq 13b as printed (M1)", replace(C0, printed13b=True), ("closed", "box")),
    ("eq 59 as printed (M2)", replace(C0, printed59=True), ("closed",)),
    ("eq 46 as printed (M3)", replace(C0, printed46=True), ("closed", "box", "exit", "vc")),
    ("time read as fluid residence time (t' = v_c t)", replace(C0, fluid_time=True),
     ("closed", "exit")),
    ("DOP853 completion event at x = 0.001, not 0", replace(C0, event_x=1e-3), ("closed",)),
    ("z_cr read from the first cell, not the front", replace(C0, zcr_read="cell"), ("peak",)),
    ("F(theta) replaced by f(theta) in eq 40", replace(C0, eq40_F=False), ("closed",)),
    ("box scheme: OE data by explicit Euler", replace(C0, box_oe="euler"), ("box",)),
    ("x_i in place of x_n as the front inflow", replace(C0, inflow="x_i"), ("peak", "peak4")),
    ("R5 exit read at t = tau (no delay z_r/v_c, no factor 1 - 1/v_c)",
     replace(C0, vc_read="lab"), ("vc",)),
    ("R3 run in the lab frame at N = 1600", replace(C0, frame="lab"), ("peak", "exit")),
    ("second level of the selected R3 and R4 ladders at 5/8, read as a halving", replace(C0, mislabel=True),
     ("peak", "peak4", "exit")),
    ("first cell fixed at 0.05 on the h ladder", replace(C0, first_cell=0.05), ("exit",)),
    ("round-off companion with theta 1e-6 high", replace(C0, comp_dtheta=1e-6), ("exit",)),
    ("R6 read at t = 1.6, not the maximum", replace(C0, lab_read="t1.6"), ("lab",)),
    ("R7 run without dispersion made at Peclet number 1600", replace(C0, pe_plug=1600.0),
     ("disp",)),
    ("R7 dispersion runs at Peclet numbers 200 and 500, not 500 and 1600",
     replace(C0, pes=(200.0, 500.0)), ("disp",)),
    ("second level of the R7 ladders at 8/5 of the first cell count, read as a doubling",
     replace(C0, mislabel=True), ("disp",)),
    printed_row("zci_fig7", ".498", ("closed",)),
    printed_row("yw_fig4", ".95", ("sweep",)),
]
CONTROLS = [("control: clean rerun of the closed forms", C0, ("closed",))]
claims.define_rows([r_ for r_, _, _ in CONTROLS + DEFECTS])
BREAK, CRASH = [], set()
for row, c_, parts in CONTROLS + DEFECTS:
    try:
        with np.errstate(all="ignore"):
            Mb = study(c_, parts)
    except (ValueError, RuntimeError, ZeroDivisionError) as e:
        print(f"{row}: {type(e).__name__}: {e}")
        Mb = {}
    if "_eq43_inc" in Mb:
        Mb["r3_eq43_rising_steps"] = int(np.sum(Mb["_eq43_inc"] > 0))
    if "r1_hu_zci_fig7" in Mb:
        Mb["r1_n_within_half_unit"] = int(sum(abs(Mb[f"r1_hu_{k}"]) < 1.0 for k in
                                              ("zci_fig7", "zcn_fig7", "zci_fig8", "zcn_fig8")))
    for name in claims.metrics:
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if isinstance(x_, (float, np.floating)) and not np.isfinite(x_):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(name in Mb for name in claims.metrics):
        CRASH.add(row)

# %%
# The break table: one line per row, with the claims it fails.
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [r_ for r_ in by_row if r_.startswith("control") and any(by_row[r_])]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<52} {'claims failed':>13}")
for r_, cs in by_row.items():
    print(f"{r_[:52]:<52} {sum(cs):13d}")
_caught = {m_ for r_, m_, c_ in BREAK if c_ and r_ not in CRASH}
print(f"rows that only crash: {', '.join(sorted(CRASH)) or 'none'}")
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught
               and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at "
      f"least one finite row; open: {', '.join(_open) or 'none'}")

# %% [markdown]
# ### Findings
#
# The closing numbers, each against its own error.

# %%
say("- **Eq 59 is the peak of the plug-flow model, not of a real bed.** A fixed-grid run without front "
    "equations extrapolates to <<pp:.4f>> against corrected eq 59's <<p59:.4f>> (<<rp:.2f>> error "
    "estimates). With axial heat dispersion at a Peclet number of 500, <<s5:.1%>> of the excursion is "
    "left, and <<s16:.1%>> at 1600 ($v_c$ = 500).\n"
    "- **The front equations give the same peak.** The front-frame model's exit peak $y_-(z_r)$ on its front, extrapolated in "
    "$\\Delta t$, is <<pe:.8f>> against eq 59's <<p59:.8f>>: <<r:.2f>> of its error estimates "
    "(<<e:.1e>>), a check of the closed form and its correction; the box scheme repeats that "
    "check with a second code. Both take the peak from the equations that eq 59 integrates.\n"
    "- **Eq 34 is an upper limit, not the finite-bed peak.** At the printed condition it is <<g:.5f>> high "
    "(<<gf:.2%>> of the excursion). For $\\theta$ in [0.97, 0.999] and a bed of length 2, eq 34 exceeds eq 59 by 0.01 at $\\theta$ = "
    "<<t1:.5f>> and by 0.1 at <<t2:.5f>>, and by more at lower $\\theta$; at $\\theta$ = 0.97 it gives <<a:.3f>> against "
    "<<b:.3f>> ($z_r$ = 2) and <<c:.3f>> ($z_r$ = 1). The gap closes asymptotically exponentially with length, at "
    "<<k:.4f>> per unit between $z_r$ = 4 and 5 against the limiting rate $f(\\theta + \\beta)$ = <<fr:.4f>>.\n"
    "- **The peak is independent of $v_c$** by construction (spread at most 1e-12, here <<ps:.0e>>). "
    "At the sampled $\\tau$, the exit values spread by at most <<sr:.2f>> of the largest error "
    "estimate at each $\\tau$.\n"
    "- **Upwind with implicit Euler on a fixed grid** captures <<s:.1%>> of the excursion at $N$ = 1600, "
    "with negative observed orders on the tested ladder.",
    pp=M["r7_plug_peak"], rp=M["r7_plug_in_err"], s5=M["r7_share_500"], s16=M["r7_share_1600"],
    pe=M["r3_peak_ext"], p59=M["r3_eq59"], r=M["r3_peak_in_err"], e=M["r3_peak_err"],
    g=M["r3_gap"], gf=M["r3_gap_frac"], t1=M["r4_theta_gap_001"], t2=M["r4_theta_gap_01"],
    a=M["r4_yp_97"], b=M["r4_ym_97_zr2"], c=M["r4_ym_97_zr1"], k=M["r4_longbed_rate_45"],
    fr=M["r4_f_thb"], ps=M["r5_peak_spread"],
    sr=max(M[f"r5_spread_over_err_tau{t:g}"] for t in TAUS), s=M["r6_share_1600"])

# %% [markdown]
# ## What pymrm adds
#
# Not the peak value: the front-frame peak is the temperature given by the paper's ODE on
# OE at the exit (eqs 50 to 53), integrated with the model and given in closed form by
# corrected eq 59. The closed forms, the
# $y_p$ curves of Figs 4 and 5, the sweeps and the box scheme are scipy. pymrm contributes
# the transient models and their checks: the interior of the bed in the front frame (the
# exit history, the profiles, the $v_c$ collapse), with `construct_convflux_upwind` taking
# the moving inflow value $x_n(t)$ through `shapes_d` so the operator is assembled once,
# `construct_div`, `NumJac` for the source and one `pymrm.newton` solve per implicit
# Euler step with the three front ODEs in the same system; the lab-frame contrast model
# with the same operators; the bed with axial heat dispersion, which the paper leaves out
# (`construct_grad` and `construct_div`, R7); `pymrm.checks.find_roots` for every root (the completion
# lengths, the $y_p = 10$ markers, the crossings, the threshold feed temperatures, $z_{cr}$)
# and `pymrm.checks.observed_orders` for every ladder.

# %% [markdown]
# ## Reuse
#
# - `characteristics.y_minus(z_r, case)` gives the exit peak of this model after a sudden step
#   down of the feed temperature (eq 59, corrected), from the new steady state alone: an
#   irreversible first-order reaction in an adiabatic bed, plug flow, gas and solid at one
#   temperature, no diffusion resistance in the particles. Within this model use it, not eq 34, for a bed of finite length.
#   Below a critical feed temperature the limiting peak rises to "unrealistically high values" (p. 239),
#   and in a long bed so does this function. When the
#   reactant is consumed to machine precision it raises `ValueError`; there the peak is
#   `characteristics.yp_eq34(case)`.
# - **Do not read it as the peak of a real bed.** The peak is a thin spike on the front, and
#   axial heat dispersion flattens it, also at large $v_c$ (R7). With
#   `s = characteristics.steady_dense(1.0, case, case.z_r).sol` (the starting guess of the initial
#   steady state of the bed), `model.DispersedBed(case, peclet, n_z).march(lambda z: s(z)[0],
#   lambda z: s(z)[1], case.z_r)` gives the times and the exit temperatures with that term; double
#   `n_z` until the peak no longer changes. Heat transfer resistance between
#   fluid and solid is in none of the models here.
# - `model.FrontFrame` is the pattern for a moving discontinuity whose speed is known: put
#   the grid in its frame, carry the front's own ODEs as extra unknowns, and pass the
#   inflow through `shapes_d`. With dispersion the temperature is continuous and those front
#   ODEs no longer hold.
# - Related pages: `D1.1` (steady pseudo-homogeneous bed), `D2.2` (runaway criteria), `D2.3` (parametric sensitivity),
#   `I1.2` (monolith light-off, two-phase), `I1.7` (reverse-flow reactor).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

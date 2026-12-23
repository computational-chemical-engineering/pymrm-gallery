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
# title: "One- and two-phase packed-bed heat models (Vortmeyer and Schaefer, 1974)"
# description: "For a packed bed heated by a step in the gas temperature, one temperature with the axial conductivity of Eq. 15 matches the spreading of the two-phase model exactly in an unbounded adiabatic bed with a gas of negligible heat capacity; pymrm measures what is left over, in the paper's own Fig. 4 bed."
# categories: [sec:D, struct:S4, struct:S7, tier:T1, data:tier4]
# date: 2026-11-29
# ---
#
# # Vortmeyer and Schaefer: one-phase against two-phase bed heat models
#
# **Catalog ID:** `D2.5` · **Structures:** `S4`, `S7` · **Tier:** T1
#
# **When gas heats a cold packed bed, one temperature with a larger axial conductivity can
# replace the solid's: in the adiabatic bed of the paper's Fig. 4 (Re = 15) it stays within
# about 1 % of the step of the two-phase solid, while the front moves from 5 % (τ = 0.05) to
# 15 % (τ = 0.15) of the bed length.** The gas is up to 0.060 of the step hotter at
# τ = 0.05. Vortmeyer and Schaefer (1974) derive the conductivity (Eq. 15); both numbers
# are for this bed, without reaction. If a steady bed loses heat from the gas to the wall,
# the added term does not belong (Cresswell and Dixon 1982).
#
# **What the comparisons are.** The paper prints no measurement of its own. Fig. 4 is the
# authors' computed solution, digitised: a reproduction test of a model. Figs. 1 and 2
# compare two correlations (lines only); Yagi's data are not reprinted and are not used.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "D2.5-vortmeyer-schaefer-equivalence"  # equals the page directory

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
import math
import time
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sympy as sp
from IPython.display import HTML, Markdown, display
from scipy.optimize import least_squares
from pymrm import upwind
from pymrm.checks import find_roots

from gallery_utils import Claims, assert_check_values, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text):
    display(Markdown(text))


def show(frame, uuid, digits=None):
    """Display a table with a pinned id, so two runs print the same HTML."""
    sty = frame.style.hide(axis="index")
    if digits:
        num = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
        sty = sty.format({c: "{:." + digits + "}" for c in num})
    display(HTML(sty.set_uuid(uuid).to_html()))


# %% [markdown]
# ## Background
#
# Fixed-bed heat transfer is modelled at two levels. The two-phase model keeps a gas and a
# solid temperature, coupled by the gas-solid heat transfer coefficient h; the one-phase
# model has a single temperature and lumps every axial spreading mechanism into one
# effective conductivity. Yagi, Kunii and Wakao measured that conductivity as
# $\lambda_0 + \delta\,Re\,Pr\,\lambda_f$ with $0.7 < \delta < 0.8$ (the paper's
# Eqs. 8 and 9; the legend of Fig. 1 ties the lower limit to lead shot and steel balls and the upper to
# glass beads and limestone, so the two limits are material-specific). Vortmeyer and Schaefer derived the flow-dependent part instead from h:
# heat that must pass between gas and solid spreads the thermal front as a
# conductivity would. Their statements under test:

# %%
ST_ = load_data("vortmeyer-schaefer-1974-statements.csv", page=PAGE, dtype=str)
say("\n".join(f"- **{r.id}** (p. {r.journal_page}): \"{r.quote}\"" for r in ST_.itertuples()))

# %% [markdown]
# S0 and S2 rest on Fig. 4, S1 on Figs. 1 and 2. This page tests each at its own
# strength: Fig. 4 by solving both models and measuring their difference, Figs. 1 and 2
# by recomputing the two lines and locating where they meet. Not repeated here: the
# Danckwerts conditions themselves (page `A2.1`) and dispersion from exchange across a tube
# section (page `A2.3`, Taylor-Aris).

# %% [markdown]
# ## The published model
#
# Two-phase model with the gas heat capacity neglected (Eqs. 5 and 6, p. 486):
#
# $$\dot m_f c_f \frac{\partial T}{\partial x} + h a (T - \theta) = 0,\qquad
# (1-\varepsilon)\rho_s c_s \frac{\partial \theta}{\partial t} = h a (T - \theta)
# + \lambda_0 \frac{\partial^2 \theta}{\partial x^2}$$
#
# One-phase model (Eq. 7):
#
# $$(1-\varepsilon)\rho_s c_s \frac{\partial \vartheta}{\partial t} =
# \lambda_{ax} \frac{\partial^2 \vartheta}{\partial x^2}
# - \dot m_f c_f \frac{\partial \vartheta}{\partial x}$$
#
# Eq. 6 minus Eq. 5, with Eq. 5 differentiated, gives Eq. 12; the assumption
# $\partial^2 T/\partial x^2 = \partial^2\theta/\partial x^2$ (Eq. 13) turns it into
# Eq. 7 with
#
# $$\lambda_{ax} = \lambda_0 + \frac{\dot m_f^2 c_f^2}{h a}\qquad (15)$$
#
# and, with $a = 6(1-\varepsilon)/d$ and Yagi's form, $\delta\,Re\,Pr =
# Re^2 Pr^2/(6(1-\varepsilon)Nu)$ (Eq. 17). Boundary conditions (p. 488): at the inlet
# $\dot m_f c_f (T_{-\infty} - T) = (1-\varepsilon) h (T_{-\infty} - \theta)$ (Eq. 20) and
# $-\lambda_0\,\partial\theta/\partial x = (1-\varepsilon) h (T_{-\infty} - \theta)$
# (Eq. 21); at the exit Eq. 24,
# $(1-\varepsilon) h [\theta - T + (\lambda_0/(\dot m_f c_f))\,\partial\theta/\partial x]
# + \lambda_0\,\partial\theta/\partial x = 0$, which follows from Eqs. 22 and 23 and
# also gives the exit gas temperature
# $T_+ = T(L) - (\lambda_0/(\dot m_f c_f))\,\partial\theta/\partial x$. The one-phase
# model has Danckwerts' conditions (Eqs. 25 and 26). The paper's Eqs. 27 to 30 argue
# that the two sets correspond by differentiating conditions that hold at one point;
# this page does not take that as shown and measures the correspondence (R5).
#
# **Dimensionless form** (scaled equations derived here; the Notation prints $\zeta = x/L$ and $w$): $\zeta = x/L$,
# $\tau = t\,w/L$ with the front speed $w = \dot m_f c_f/((1-\varepsilon)\rho_s c_s)$, and
#
# | group | definition | code |
# |---|---|---|
# | $St$ | $h a L/(\dot m_f c_f) = 6(1-\varepsilon)Nu (L/d)/(Re\,Pr)$ | `St` |
# | $\beta_0$ | $(1-\varepsilon) h/(\dot m_f c_f) = (1-\varepsilon)Nu/(Re\,Pr)$ | `beta0` |
# | $Pe_0$ | $\dot m_f c_f L/\lambda_0$ | `Pe0` |
# | $Pe$ | $\dot m_f c_f L/\lambda_{ax}$, so $1/Pe = 1/Pe_0 + 1/St$ (Eq. 15) | `Pe` |
#
# Two-phase: $u_\zeta = St(\theta - u)$, $\theta_\tau = St(u - \theta) +
# \theta_{\zeta\zeta}/Pe_0$; one-phase: $\varphi_\tau = \varphi_{\zeta\zeta}/Pe -
# \varphi_\zeta$; cold bed (0) at $\tau = 0$, inlet gas at 1.
#
# **Why Eq. 15 is exact to second order.** Cresswell and Dixon (1982, AIChE J. 28,
# 511-513) showed, with the conduction in the fluid, that Eq. 13 amounts to matching the
# second moments of the temperature response, for an adiabatic bed and a gas of negligible
# heat capacity. Here the same is derived for the solid profile of Eqs. 5 and 6, together
# with the terms that are left out. In an unbounded bed Eq. 5
# makes the gas profile the solid profile smoothed by an exponential kernel of mean
# $1/St$. With the transform $\tilde\theta(q) = \int \theta\,e^{q\zeta}\,d\zeta$ the
# two-phase model gives $d\tilde\theta/d\tau = g(q)\,\tilde\theta$ with
# $g(q) = q/(1 - q/St) + q^2/Pe_0$, so the cumulants of the solid profile grow at the
# rates $n!\,[q^n]\,g$: speed 1, variance $2(1/Pe_0 + 1/St) = 2/Pe$, third cumulant
# $6/St^2$, fourth $24/St^3$. The one-phase model has the same speed and variance rate
# and no higher cumulants: Eq. 15 matches the first two cumulants exactly, and what Eq. 13
# discards is, to leading order, the skewness, $\gamma = (6/St^2)\tau/(2\tau/Pe)^{3/2}$, which decays as
# $\tau^{-1/2}$.

# %% [markdown]
# ## Parameters and assumptions
#
# The printed numbers come from `vortmeyer-schaefer-1974-printed-numbers.csv` (each row
# with its equation and page). Not reproduced: the paper's Appendix (beds where the fluid
# heat capacity matters, liquid beds) and its Eqs. 31 to 33 and 36 to 37. Assumptions of this page:
#
# - **A1** Pr = 0.71 for Fig. 4 (the value of the Figs. 1 and 2 legends; Fig. 4 prints no Pr).
# - **A2** $\lambda_s/\lambda_f$ is not printed. The check values and the model results
#   use 40, the value the fit of R3 recovers from Fig. 4 (sensitivity to 20 and 60 in R2).
# - **A3** The paper does not print $\rho_s c_s$, so R3 fits the two times. Vortmeyer and
#   Berninger (1982, AIChE J. 28, 508-510, Table 1) print one set of properties, used for
#   their own calculations at Re = 5 to 1000 in beds of 0.1 to 1.0 m: a bed of 3 mm
#   particles heated from 293 to 433 K; R3 converts the two times with them and with
#   ε = 0.38, and takes their stagnant conductivity to $\lambda_s/\lambda_f$ through
#   Krupiczka's relation. They do not say that Fig. 4 was computed with these values. R2
#   reports round times $\tau$ = 0.05 and 0.15 near the fitted Fig. 4 times.
# - **A4** Spheres, $a = 6(1-\varepsilon)/d$, as the paper states after Eq. 17.
# - **A5** ε = 0.4 in Figs. 1 and 2 (printed for Eqs. 19 and 19a only).

# %%
PN = load_data("vortmeyer-schaefer-1974-printed-numbers.csv", page=PAGE, dtype=str).set_index("quantity")


def P(q):
    """A printed number as a float (fractions such as 1/3 included)."""
    return float(Fraction(PN.loc[q, "value"]))


CONST = ("nu18_c", "nu18_m", "nu19_c", "nu19_m", "nu19a_c", "nu19a_m", "pr_exp",
         "krup_a", "krup_b", "krup_c")
K = {q: P(q) for q in CONST}                      # every published constant, one dictionary
BED = dict(Re=P("Re_fig4"), Pr=P("Pr_fig12"), eps=P("eps_fig4"),
           L_over_d=P("L_fig4") / P("d_fig4"))    # Fig. 4 bed (p. 489), Pr by assumption A1
LAM = 40.0                                        # lambda_s/lambda_f, assumption A2
TAUS = (0.05, 0.15)                               # round times near the fitted Fig. 4 times
LADDER = (810, 2430, 7290)                        # cells; zeta = 0.05 and 0.15 are cell centres
DTS = (1e-4, 5e-5)                                # BDF2 steps, Richardson in time
show(PN.reset_index()[["quantity", "value", "unit", "where", "journal_page"]], "d25pn")

# %% [markdown]
# ## The data
#
# - `vortmeyer-schaefer-1974-fig4.csv`: Fig. 4 digitised at temperature levels 0.10 to
#   0.90, the centres of the two parallel solid lines of each curve. The two lines are the
#   gas (right) and solid (left) temperatures of the two-phase model: the text defines both
#   u and $\vartheta$ for that model, and their horizontal gap is the gas lead of Eq. 5
#   (R3). The dashed one-phase line shows only at the foot and the top and is not
#   digitised. Rows that hit the legend are flagged and dropped by that flag.
# - `check_values.csv`: values from an independent route (Laplace transform in time,
#   solved exactly in space and inverted numerically), asserted below before any result.

# %%
FIG4_ALL = load_data("vortmeyer-schaefer-1974-fig4.csv", page=PAGE)
FIG4 = FIG4_ALL[FIG4_ALL["use"] == "yes"].reset_index(drop=True)
FIG4_META = load_meta("vortmeyer-schaefer-1974-fig4.csv", page=PAGE)
PX_PER_ZETA = 3534.0                              # calibration of the sidecar
acq = FIG4_META["acquisition"]
print(f"{FIG4_META['title']}; {acq['method']} from {acq['figure']}; reading error: "
      f"{' '.join(acq['estimated_error'].split())}")
print(f"Fig. 4: {len(FIG4)} of {len(FIG4_ALL)} digitised levels used "
      f"({(FIG4_ALL['use'] == 'legend').sum()} on the legend lines)")
CV = load_data("check_values.csv", page=PAGE).set_index("name")

# %% [markdown]
# ## PyMRM implementation
#
# Both models are linear, so each is assembled once (`model.py`) as one constant system
# $M\,dx/d\tau = A x + b$ and each scheme factorises its matrix once.
#
# - **Layout.** The two-phase state is `(n, 2)`, fields $(\theta, u)$ last, placed with
#   `BlockLayout.from_fields`; each field's operators are built on the `(n, 1)` shape. Gas
#   rows are algebraic (no gas capacity): $M$ is 1 on solid rows, 0 on gas rows.
# - **Solid.** `construct_grad`/`construct_div` (`nu=0`, Cartesian) with Eq. 21 at
#   $\zeta = 0$ as `{"a": 1/Pe0, "b": beta0, "d": 1}` (outward normal $-\zeta$:
#   $(1/Pe_0)\,d\theta/dn + \beta_0\theta = \beta_0$) and Eq. 24 at $\zeta = 1$ as
#   `{"a": (1+beta0)/Pe0, "b": beta0, "d": 1}` ($n = +\zeta$:
#   $((1+\beta_0)/Pe_0)\,d\theta/dn + \beta_0\theta = \beta_0 u(1)$). Both `d` are
#   coefficients on external vectors (`shapes_d`); the right one carries the gas exit
#   value, an unknown of the same system, so the coupling sits in the constant matrix as a
#   sparse rank-one block, never lagged.
# - **Gas.** `ConvFluxTVD` with Eq. 20 as a Dirichlet inlet whose value
#   $1 - \beta_0 + \beta_0\theta(0)$ comes from the solid face value
#   (`construct_boundary_value_matrices`), and `{"outflow": True}` at the exit.
# - **Convection scheme.** First-order upwind adds a numerical diffusion of order
#   $\Delta\zeta/2$ to $1/Pe$, the very quantity under test (the break row "first-order
#   upwind convection" shows what it does to the profile claims). The page uses linear
#   second-order upwind, written as a `ConvFluxTVD` limiter (`model.linear_upwind`): its flux is affine in the cell values,
#   which `model.py` checks, so the operator is a constant matrix. The profiles are smooth;
#   the space orders of V3 are printed there, with the lowest also one grid level finer.
# - **Time.** BDF2 with one implicit Euler start step, two step sizes and Richardson in
#   time; then Richardson in space on 810, 2430 and 7290 cells (ratio 3, so $\zeta$ = 0.05
#   and 0.15 are cell centres at every level). Boundary values and the exit temperature
#   $T_+$ come from `compute_boundary_values` under the same conditions.
# - **Exit moments.** With the deficit $y = 1 - x$, $M\,y_\tau = A y$; integrating with
#   weights 1 and $\tau$ gives two steady solves with the same $A$:
#   $A Y_0 = -M y(0)$, $A Y_1 = -M Y_0$, exit mean $L Y_0$ and variance
#   $2 L Y_1 - (L Y_0)^2$ with $L$ the exit functional.

# %%
def nu_of(nu_eq, Re, Pr, k):
    """Nusselt number from Eq. 18 or Eq. 19."""
    return float(M.nu_eq18(Re, k) if nu_eq == "18" else M.nu_eq19(Re, Pr, k))


def bed(lam_ratio=LAM, nu_eq="19", k=K, exchange_factor=1.0, eps=None, lam0_zero=False):
    """Groups of the Fig. 4 bed (EQUATIONS E10)."""
    eps = BED["eps"] if eps is None else eps
    return M.bed_groups(BED["Re"], BED["Pr"], eps, BED["L_over_d"], lam_ratio, k,
                        nu=nu_of(nu_eq, BED["Re"], BED["Pr"], k),
                        lam0_over_lamf=0.0 if lam0_zero else None,
                        exchange_factor=exchange_factor)


def series_rates(St, Pe0):
    """Cumulant rates n! [q^n] g(q) of the exact growth exponent, by sympy series."""
    q = sp.symbols("q")
    g = q / (1 - q / sp.Float(St, 30)) + q ** 2 / sp.Float(Pe0, 30)
    ser = sp.series(g, q, 0, 5).removeO()
    return [float(math.factorial(m) * ser.coeff(q, m)) for m in range(1, 5)]


def groups_study(k=K, nu_eq="19", exchange_factor=1.0):
    """R1: groups, Eq. 15 and the cumulant rates of the Fig. 4 bed at lambda_s/lambda_f = 40."""
    g = bed(nu_eq=nu_eq, k=k, exchange_factor=exchange_factor)
    _, k2, k3, k4 = M.cumulant_rates(g["St"], g["Pe0"])
    ser = series_rates(g["St"], g["Pe0"])
    return dict(
        Nu_eq19_Re15=g["Nu"], St_fig4=g["St"], inv_St_fig4=g["inv_St"], beta0_fig4=g["beta0"],
        lam0_over_lamf_r40=g["lam0"], Pe0_fig4_r40=g["Pe0"], Pe_fig4_r40=g["Pe"],
        exchange_share_fig4_r40=g["exchange_share"], kappa2_rate_r40=k2, kappa3_rate=k3,
        kappa4_rate=k4, skewness_unbounded_tau005_r40=M.skewness(0.05, g["St"], g["Pe0"]),
        skewness_unbounded_tau015_r40=M.skewness(0.15, g["St"], g["Pe0"]),
        kappa2_series_vs_eq15=abs(ser[1] - 2.0 / g["Pe"]) / (2.0 / g["Pe"]),
        cumulant_series_gap=max(abs(ser[0] - 1.0), abs(ser[2] / k3 - 1), abs(ser[3] / k4 - 1)))


def one_root(f, lo, hi, log=False):
    """The single root of f on [lo, hi]; raises unless find_roots returns exactly one."""
    res = find_roots(f, lo, hi, n_scan=128, log=log, xtol=1e-13)
    if len(res["roots"]) != 1:
        raise RuntimeError(f"[{lo}, {hi}]: {res['message']}")
    return res["roots"][0]


def figs12_study(k=K, eps=None):
    """R4: Eq. 17 solved for delta along Figs. 1 and 2, and where it meets Yagi's band."""
    eps = P("eps_fig12") if eps is None else eps
    Pr, dlo, dhi = P("Pr_fig12"), P("delta_lo"), P("delta_hi")
    lo18, hi18, hi2 = P("nu18_Re_lo"), P("nu18_Re_hi"), P("fig2_Re_hi")
    lo19, hi19 = P("nu19_Re_lo"), P("nu19_Re_hi")
    d18 = lambda Re: float(M.delta_eff(Re, Pr, eps, M.nu_eq18(Re, k)))
    d19 = lambda Re: float(M.delta_eff(Re, Pr, eps, M.nu_eq19(Re, Pr, k)))
    lamH = lambda Re, nu: Re ** 2 * Pr ** 2 / (6 * (1 - eps) * nu)
    out = dict(delta_eff_eq18_Re0p6=d18(lo18), delta_eff_eq18_Re13=d18(hi18),
               delta_eff_eq19_Re13=d19(lo19), delta_eff_eq19_Re36=d19(hi2),
               Re_cross_eq18_delta07=one_root(lambda r: d18(r) - dlo, lo18, hi18),
               Re_cross_eq18_delta08=one_root(lambda r: d18(r) - dhi, lo18, hi18),
               Re_cross_eq19_delta07=one_root(lambda r: d19(r) - dlo, lo19, hi2),
               Re_eq19_delta08=one_root(lambda r: d19(r) - dhi, lo19, hi19),
               Nu_jump_eq19_over_eq18_Re13=float(M.nu_eq19(hi18, Pr, k) / M.nu_eq18(hi18, k)),
               Re_cross_eq19_eq19a=one_root(lambda r: float(M.nu_eq19(r, Pr, k) - M.nu_eq19a(r, Pr, k)),
                                            lo19, 10 * hi19, log=True),
               Nu_eq19a_over_eq19_Re180=float(M.nu_eq19a(hi19, Pr, k) / M.nu_eq19(hi19, Pr, k)),
               lamH_fig1_Re13=lamH(hi18, float(M.nu_eq18(hi18, k))),
               lamH_fig2_Re13=lamH(lo19, float(M.nu_eq19(lo19, Pr, k))))
    out["share_fig1_in_band"] = ((out["Re_cross_eq18_delta08"] - out["Re_cross_eq18_delta07"])
                                 / (hi18 - lo18))
    out["share_fig2_in_band"] = (hi2 - out["Re_cross_eq19_delta07"]) / (hi2 - lo19)
    return out


# %%
EQ13_LO, EQ13_HI = 0.02, 0.6                       # window of the Eq. 13 residual
INNER = 0.02                                      # interior window starts here (4 gas layers 1/St)


@lru_cache(maxsize=None)
def profile_level(n, dt, lam_ratio=LAM, nu_eq="19", exchange_factor=1.0, bc21_sign=1.0,
                  limiter="linear", order=2, beta_factor=1.0, st_factor=1.0,
                  permc=None):  # codehealth: allow params -- one solve's physics and numerics, each a break-row argument
    """Both models at one grid and step: the reads at tau = 0.05 and 0.15."""
    g = bed(lam_ratio=lam_ratio, nu_eq=nu_eq)
    St = g["St"] * st_factor
    lim = M.linear_upwind if limiter == "linear" else upwind
    tp = M.TwoPhase(St, g["beta0"] * beta_factor, g["Pe0"], n=n, limiter=lim, bc21_sign=bc21_sign)
    op = M.OnePhase(1.0 / (1.0 / g["Pe0"] + exchange_factor / St), n=n, limiter=lim)
    steps = [int(round(t / dt)) for t in TAUS]
    H2 = tp.march(dt, steps[-1], at=steps, order=order, permc_spec=permc)
    H1 = op.march(dt, steps[-1], at=steps, order=order, permc_spec=permc)
    out = {}
    for t, s in zip(TAUS, steps):
        tag = f"t{int(round(100 * t)):03d}"
        th, u = tp.split(H2[s])
        b2, b1 = tp.boundary(H2[s]), op.boundary(H1[s])
        i = int(round(t * n - 0.5))                      # zeta = tau is a cell centre
        s_th = M.cell_spline(tp.z_c, th, ends=(b2["theta0"], b2["theta1"]))
        s_u = M.cell_spline(tp.z_c, u, ends=(b2["u0"], b2["u1"]))
        s_ph = M.cell_spline(op.z_c, H1[s], ends=(b1["phi0"], b1["phi1"]))
        md, mz = M.largest_difference(s_th, s_ph)
        mi, zi = M.largest_difference(s_th, s_ph, lo=INNER)   # away from the inlet face
        zt, zu, zp = (M.level_position(sp_, 0.5) for sp_ in (s_th, s_u, s_ph))
        out.update({f"theta2_z0_{tag}": b2["theta0"], f"theta2_zt_{tag}": th[i],
                    f"u2_zt_{tag}": u[i], f"phi1_z0_{tag}": b1["phi0"], f"phi1_zt_{tag}": H1[s][i],
                    f"zhalf_theta2_{tag}": zt, f"zhalf_phi1_{tag}": zp,
                    f"lead_gas_solid_half_{tag}": zu - zt, f"half_offset_{tag}": zp - zt,
                    f"maxdiff_signed_{tag}": md, f"maxdiff_zeta_{tag}": mz,
                    f"maxdiff_interior_{tag}": mi, f"maxdiff_interior_zeta_{tag}": zi,
                    f"foot_diff_{tag}": M.largest_positive_difference(s_th, s_ph),
                    f"eq13_rms_{tag}": M.second_derivative_gap(s_u, s_th, EQ13_LO, EQ13_HI),
                    f"gas_solid_max_{tag}": M.largest_positive_difference(s_u, s_th),
                    f"gas_onephase_max_{tag}": M.largest_positive_difference(s_u, s_ph)})
    return out


def extrapolate(levels, ladder):
    """Richardson in time (two steps, order 2) per grid, then in space (order 2, ratio 3).

    Returns the extrapolated values, the observed space orders of the three grids and
    each value's space-error estimate (finest grid against the extrapolated value).
    """
    per_n = [{k: M.richardson(levels[(n, DTS[1])][k], levels[(n, DTS[0])][k], 2, 2)
              for k in levels[(n, DTS[1])]} for n in ladder]
    ratio = ladder[1] / ladder[0]
    val, orders, err = {}, {}, {}
    for k in per_n[0]:
        q = [p[k] for p in per_n]
        val[k] = M.richardson(q[2], q[1], ratio, 2)
        d1, d2 = abs(q[0] - q[1]), abs(q[1] - q[2])
        orders[k] = math.log(d1 / d2) / math.log(ratio) if d1 > 0 and d2 > 0 else float("nan")
        err[k] = abs(q[2] - val[k])
    return val, orders, err


NO_ORDER = ("lead_", "half_offset", "maxdiff_zeta", "maxdiff_interior_zeta")  # differences of reads and positions of extrema
PROFILE_ROWS = [r for r in CV.index if any(r.startswith(p) for p in (
    "theta2_", "u2_", "phi1_", "zhalf_", "lead_gas", "maxdiff_"))]


def profile_study(ladder=LADDER, **kw):
    """R2: both models on the Fig. 4 bed, Richardson-extrapolated reads, orders, check gap."""
    levels = {(n, dt): profile_level(n, dt, **kw) for n in ladder for dt in DTS}
    val, orders, err = extrapolate(levels, ladder)
    ends = {abs(levels[(n, DTS[1])]["maxdiff_zeta_t005"] - 0.5) > 0.4999 for n in ladder}
    if len(ends) > 1:
        raise RuntimeError("largest difference moves between the bed end and the interior")
    out = dict(val)
    g = bed(lam_ratio=kw.get("lam_ratio", LAM), nu_eq=kw.get("nu_eq", "19"))
    out["lead_over_invSt_t005"] = val["lead_gas_solid_half_t005"] * g["St"] - 1.0
    out["lead_over_invSt_t015"] = val["lead_gas_solid_half_t015"] * g["St"] - 1.0
    out["onepct_max_abs_diff"] = max(abs(val["maxdiff_signed_t005"]), abs(val["maxdiff_signed_t015"]))
    keys = [k for k in orders if not k.startswith(NO_ORDER)]
    out["space_order_min"] = min(orders[k] for k in keys)
    out["space_order_max"] = max(orders[k] for k in keys)
    out["space_err_max"] = max(err[k] for k in keys)
    out["check_profiles_worst"] = max(abs(val[r] / CV.loc[r, "value"] - 1) / CV.loc[r, "rtol"]
                                      for r in PROFILE_ROWS)
    return out, orders, err


# %%
LADDER_MOM = (2430, 7290, 21870)                  # two steady solves per grid: cheap


def moment_study(ladder=LADDER_MOM, lam_ratio=LAM, nu_eq="19", exchange_factor=1.0, bc21_sign=1.0,
                 limiter="linear", beta_factor=1.0, exit_read="T+"):  # codehealth: allow params -- each a break-row argument
    """R5: exit-curve mean and variance of both models from the steady moment solves."""
    g = bed(lam_ratio=lam_ratio, nu_eq=nu_eq)
    lim = M.linear_upwind if limiter == "linear" else upwind
    Pe = 1.0 / (1.0 / g["Pe0"] + exchange_factor / g["St"])
    v2, v1, means = [], [], []
    for n in ladder:
        tp = M.TwoPhase(g["St"], g["beta0"] * beta_factor, g["Pe0"], n=n, limiter=lim,
                        bc21_sign=bc21_sign)
        row = None
        if exit_read == "u(1)":                         # the gas exit alone, without the solid term
            row = np.zeros(2 * n)
            tp.layout.put(row, "u", tp.r_out)
        m2, var2 = tp.exit_moments(row)
        m1, var1 = M.OnePhase(Pe, n=n, limiter=lim).exit_moments()
        v2.append(var2), v1.append(var1), means.append(max(abs(m2 - 1), abs(m1 - 1)))
    r = ladder[1] / ladder[0]
    e2, e1 = M.richardson(v2[2], v2[1], r, 2), M.richardson(v1[2], v1[1], r, 2)
    order = lambda q: math.log(abs(q[0] - q[1]) / abs(q[1] - q[2])) / math.log(r)
    closed = M.one_phase_exit_variance(Pe)
    return dict(exit_var_two_phase_r40=e2, exit_var_one_phase_pymrm=e1,
                exit_var_one_phase_r40=closed, exit_var_gap_r40=e2 - e1,
                exit_var_gap_rel=(e2 - e1) / e1, exit_mean_dev=max(means),
                exit_var_one_phase_vs_closed=abs(e1 / closed - 1),
                exit_var_order_min=min(order(v2), order(v1)),
                exit_var_order_max=max(order(v2), order(v1)))


# %% [markdown]
# ### Check values
#
# Every row of `check_values.csv` is reproduced by this page's functions before any
# result is shown: closed forms to their 1e-11, the pymrm profiles, positions and exit
# variances, Richardson-extrapolated, to the tolerance of each row.

# %%
GR = groups_study()
F12 = figs12_study()
PR, PR_ORD, PR_ERR = profile_study()


def fine_order_study(limiter="linear"):
    """V3: the space order of the lowest read, theta2(0, 0.05), one grid level finer."""
    ladder = (2430, 7290, 21870)
    q = [M.richardson(*(profile_level(n, dt, limiter=limiter)["theta2_z0_t005"] for dt in DTS[::-1]), 2, 2)
         for n in ladder]
    return dict(space_order_theta0_fine=math.log(abs(q[0] - q[1]) / abs(q[1] - q[2])) / math.log(3))


FO = fine_order_study()
MO = moment_study()
COMPUTED = {**GR, **F12, **PR, **MO}
DEV = assert_check_values({r: COMPUTED[r] for r in CV.index}, page=PAGE)
print(f"{len(DEV)} check values reproduced; worst |computed/value - 1| "
      f"{max(abs(v) for v in DEV.values()):.1e} ({max(DEV, key=lambda r: abs(DEV[r]))})")

# %% [markdown]
# ## Results
#
# ### R1: the groups, Eq. 15 and what it leaves out

# %%
say(f"At the Fig. 4 bed (Re = {BED['Re']:g}, ε = {BED['eps']:g}, L/d = {BED['L_over_d']:g}, "
    f"Nu = {GR['Nu_eq19_Re15']:.4f} from Eq. 19) the groups are St = {GR['St_fig4']:.2f}, "
    f"β0 = {GR['beta0_fig4']:.4f} and, at λs/λf = {LAM:g} (λ0/λf = "
    f"{GR['lam0_over_lamf_r40']:.3f}), Pe0 = {GR['Pe0_fig4_r40']:.2f} and Pe = "
    f"{GR['Pe_fig4_r40']:.2f}: the exchange term of Eq. 15 is "
    f"{100 * GR['exchange_share_fig4_r40']:.1f} % of λax. The sympy series of g(q) gives the "
    f"variance rate 2/Pe = {GR['kappa2_rate_r40']:.5f} per unit τ, equal to twice Eq. 15's 1/Pe to "
    f"below 1e-12 (here {GR['kappa2_series_vs_eq15']:.0e}, relative). The third cumulant grows at "
    f"6/St² = {GR['kappa3_rate']:.3e} and the fourth at 24/St³ = {GR['kappa4_rate']:.3e}; the "
    f"skewness the one-phase model misses is {GR['skewness_unbounded_tau005_r40']:.4f} at τ = 0.05 "
    f"and {GR['skewness_unbounded_tau015_r40']:.4f} at τ = 0.15 (unbounded bed).")

# %% [markdown]
# ### R2: both models in the Fig. 4 bed
#
# Both models solved on the same grids from the cold bed; all values are
# Richardson-extrapolated in time and space (V3 gives the orders and errors).

# %%
LAMS = (20.0, 60.0)                               # the unprinted conductivity ratio, bracketed


def sensitivity_study(lams=LAMS, **kw):
    """R2: the largest difference at tau = 0.05 for two other lambda_s/lambda_f."""
    return {f"maxdiff_signed_t005_r{lam:g}": profile_study(lam_ratio=lam, **kw)[0]["maxdiff_signed_t005"]
            for lam in lams}


SE = sensitivity_study()
rows = []
for t in TAUS:
    tag = f"t{int(round(100 * t)):03d}"
    rows.append((t, PR[f"theta2_z0_{tag}"], PR[f"phi1_z0_{tag}"], PR[f"zhalf_theta2_{tag}"],
                 PR[f"zhalf_phi1_{tag}"], PR[f"lead_gas_solid_half_{tag}"],
                 PR[f"maxdiff_signed_{tag}"], PR[f"maxdiff_zeta_{tag}"]))
show(pd.DataFrame(rows, columns=["tau", "theta2(0)", "phi1(0)", "zeta(theta2 = 0.5)",
                                 "zeta(phi1 = 0.5)", "gas lead at 0.5", "largest theta2 - phi1",
                                 "at zeta"]), "d25r2", digits="5f")
say(f"The largest difference between the two-phase solid and the one-phase temperature is "
    f"{PR['maxdiff_signed_t005']:.5f} at τ = 0.05 (ζ = {PR['maxdiff_zeta_t005']:.4f}, just "
    f"behind the half-temperature point) and {PR['maxdiff_signed_t015']:.5f} at τ = 0.15: "
    f"{100 * abs(PR['maxdiff_signed_t005']):.2f} % of the temperature rise at τ = 0.05 and {100 * abs(PR['maxdiff_signed_t015']):.2f} % at τ = 0.15. It stays near 1 % for the unprinted "
    f"conductivity: {SE['maxdiff_signed_t005_r20']:.5f} at λs/λf = {LAMS[0]:g} and "
    f"{SE['maxdiff_signed_t005_r60']:.5f} at {LAMS[1]:g}. The gas leads the solid at half temperature by "
    f"{PR['lead_gas_solid_half_t005']:.6f} at τ = 0.05, which is 1/St = {GR['inv_St_fig4']:.6f} to "
    f"{100 * PR['lead_over_invSt_t005']:.2f} %; the one-phase curve sits "
    f"{PR['half_offset_t005']:.5f} downstream of the two-phase solid at half temperature. The 1 % is for the solid: "
    f"the gas is above the one-phase temperature by up to {PR['gas_onephase_max_t005']:.3f} at τ = 0.05 and "
    f"{PR['gas_onephase_max_t015']:.3f} at τ = 0.15, against {abs(PR['maxdiff_signed_t005']):.3f} and "
    f"{abs(PR['maxdiff_signed_t015']):.3f} for the solid.")

# %%
def r2_figure():
    """Profiles at the two times and the difference theta2 - phi1."""
    g = bed()
    n, dt = LADDER[0], DTS[1]
    tp, op = M.TwoPhase(g["St"], g["beta0"], g["Pe0"], n=n), M.OnePhase(g["Pe"], n=n)
    steps = [int(round(t / dt)) for t in TAUS]
    H2, H1 = tp.march(dt, steps[-1], at=steps), op.march(dt, steps[-1], at=steps)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for t, s, c in zip(TAUS, steps, ("C0", "C1")):
        th, u = tp.split(H2[s])
        ax[0].plot(tp.z_c, th, c, label=f"two-phase solid, τ = {t:g}")
        ax[0].plot(tp.z_c, u, c, lw=0.8, label=f"two-phase gas, τ = {t:g}")
        ax[0].plot(op.z_c, H1[s], c + "--", label=f"one-phase, τ = {t:g}")
        ax[1].plot(tp.z_c, th - H1[s], c, label=f"τ = {t:g}")
    ax[0].set(xlim=(0, 0.3), xlabel="ζ", ylabel="temperature", title=f"{n} cells")
    ax[1].set(xlim=(0, 0.3), xlabel="ζ", ylabel="θ2 - φ1")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.show()


r2_figure()

# %% [markdown]
# ### R3: Fig. 4 digitised
#
# (a) The two solid lines are the gas and the solid temperature of the two-phase model:
# their horizontal gap is tested against the gas lead 1/St with a one-sample t test over
# the digitised levels. (b) A fit of $\lambda_s/\lambda_f$ and the two times $\tau_{200}$,
# $\tau_{600}$ to the solid-line points recovers what the paper does not print.

# %%
FIT_WIN = ((0.045, 0.065), (0.150, 0.175))       # tau windows of the 200 s and 600 s curves


@lru_cache(maxsize=8)
def fig4_history(lam_ratio, n=LADDER[0], dt=DTS[0], nu_eq="19", lam0_zero=False):
    """Two-phase states at every step inside the fit windows."""
    g = bed(lam_ratio=lam_ratio, nu_eq=nu_eq, lam0_zero=lam0_zero)
    tp = M.TwoPhase(g["St"], g["beta0"], g["Pe0"], n=n)
    steps = [k for lo, hi in FIT_WIN for k in range(int(lo / dt) - 2, int(hi / dt) + 3)]
    return tp, tp.march(dt, max(steps), at=steps), dt


def fig4_splines(lam_ratio, tau, **kw):
    """Solid and gas splines at any tau: cubic Lagrange in time through four stored steps."""
    tp, H, dt = fig4_history(lam_ratio, **kw)
    i = int(math.floor(tau / dt))
    s = tau / dt - i
    w = (-s * (s - 1) * (s - 2) / 6, (s + 1) * (s - 1) * (s - 2) / 2,
         -(s + 1) * s * (s - 2) / 2, (s + 1) * s * (s - 1) / 6)
    x = sum(wk * H[i - 1 + k] for k, wk in enumerate(w))
    th, u = tp.split(x)
    b = tp.boundary(x)
    return (M.cell_spline(tp.z_c, th, ends=(b["theta0"], b["theta1"])),
            M.cell_spline(tp.z_c, u, ends=(b["u0"], b["u1"])))


FIT_BOUND_HITS = []


def fig4_fit(off=0.0, ratio=None, **kw):
    """Least squares of the solid-line temperatures: (lam, tau200, tau600) or (lam, tau200, offset)."""
    m2 = (FIG4["curve"] == "200s").to_numpy()

    def resid(p):
        t1, t2, o = (p[1], p[2], off) if ratio is None else (p[1], ratio * p[1], p[2])
        r = np.empty(len(FIG4))
        r[m2] = fig4_splines(p[0], t1, **kw)[0](FIG4["zeta_solid"][m2] + o) - FIG4["T"][m2]
        r[~m2] = fig4_splines(p[0], t2, **kw)[0](FIG4["zeta_solid"][~m2] + o) - FIG4["T"][~m2]
        return r

    if ratio is None:
        lo, hi = (10.0, FIT_WIN[0][0], FIT_WIN[1][0]), (100.0, FIT_WIN[0][1], FIT_WIN[1][1])
        x0, scale = (40.0, 0.055, 0.165), (10.0, 0.01, 0.01)
    else:
        lo, hi = (10.0, FIT_WIN[0][0], -0.005), (100.0, FIT_WIN[0][1] / ratio * 3, 0.005)
        x0, scale = (40.0, 0.055, 0.0), (10.0, 0.01, 0.001)
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=scale, diff_step=1e-4,
                        ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not sol.success:
        raise RuntimeError(f"Fig. 4 fit failed: {sol.message}")
    dof = len(sol.fun) - 3
    cov = np.sum(sol.fun ** 2) / dof * np.linalg.pinv(sol.jac.T @ sol.jac)
    FIT_BOUND_HITS.append(int(np.count_nonzero(sol.active_mask)))   # a parameter held by its bound
    return sol.x, np.sqrt(np.diag(cov)), float(np.sqrt(np.mean(sol.fun ** 2)))


def gap_study(nu_eq="19", eps=None, keep_legend=False):
    """R3 (a): the digitised gap between the two lines against the gas lead 1/St."""
    d = FIG4_ALL if keep_legend else FIG4
    gap = (d["zeta_gas"] - d["zeta_solid"]).to_numpy()
    mean, se = gap.mean(), gap.std(ddof=1) / math.sqrt(len(gap))
    t_of = lambda **b: (mean - bed(**b)["inv_St"]) / se
    widths = np.r_[d["solid_px_last"] - d["solid_px_first"] + 1, d["gas_px_last"] - d["gas_px_first"] + 1]
    return dict(fig4_gap_mean=mean, fig4_gap_se=se, fig4_gap_t=t_of(nu_eq=nu_eq, eps=eps),
                fig4_gap_abs_t=abs(t_of(nu_eq=nu_eq, eps=eps)),
                fig4_inv_St_eq18=bed(nu_eq="18", eps=eps)["inv_St"],
                fig4_gap_t_eq18=t_of(nu_eq="18", eps=eps), fig4_gap_t_eps04=t_of(nu_eq=nu_eq, eps=0.4),
                fig4_line_width_zeta=float(np.mean(widths)) / PX_PER_ZETA)


def fig4_study(nu_eq="19", origin_px=0.0, lam0_zero=False, n=LADDER[0], dt=DTS[0]):  # codehealth: allow params -- each a break-row argument
    """R3 (b): the fit of lambda_s/lambda_f and the two times to Fig. 4, and the reads at the fit."""
    off = origin_px / PX_PER_ZETA
    kw = dict(n=n, dt=dt, nu_eq=nu_eq, lam0_zero=lam0_zero)
    FIT_BOUND_HITS.clear()
    x, err, rms = fig4_fit(off=off, **kw)
    x3, _, rms3 = fig4_fit(off=off, ratio=3.0, **kw)
    shift = [fig4_fit(off=off + d / PX_PER_ZETA, **kw)[0] for d in (-5.0, 5.0)]
    pos, gres = [], []
    for curve, tau in (("200s", x[1]), ("600s", x[2])):
        s_th, s_u = fig4_splines(x[0], tau, **kw)
        for r in FIG4[FIG4["curve"] == curve].itertuples():
            zt, zu = M.level_position(s_th, r.T, 0, 0.5), M.level_position(s_u, r.T, 0, 0.5)
            pos.append(zt - (r.zeta_solid + off))
            gres.append((zu - zt) - (r.zeta_gas - r.zeta_solid))
    gres = np.array(gres)
    return dict(fig4_fit_bound_hits=sum(FIT_BOUND_HITS), fig4_fit_lam=x[0], fig4_fit_lam_se=err[0],
                fig4_fit_lam_origin_lo=min(s[0] for s in shift), fig4_fit_lam_origin_hi=max(s[0] for s in shift),
                fig4_fit_tau200=x[1], fig4_fit_tau600=x[2],
                fig4_fit_tau_ratio=x[2] / x[1], fig4_fit_rms=rms,
                fig4_fit3_lam=x3[0], fig4_fit3_offset=x3[2], fig4_fit3_rms=rms3,
                fig4_ratio_origin_shift=max(abs(s[2] / s[1] - x[2] / x[1]) for s in shift),
                fig4_pos_rms_zeta=float(np.sqrt(np.mean(np.square(pos)))),
                fig4_gap_resid_mean=gres.mean(), fig4_gap_resid_se=gres.std(ddof=1) / math.sqrt(len(gres)))


F4 = {**gap_study(), **fig4_study()}
if F4["fig4_fit_bound_hits"] or F4["fig4_fit_rms"] > 0.006:   # the stop rule fixed before the fit
    raise RuntimeError("Fig. 4 not reproduced: a fit parameter on its bound or rms above 0.006")
say(f"(a) Over the {len(FIG4)} levels the gap between the two solid lines is "
    f"{F4['fig4_gap_mean']:.5f} ± {F4['fig4_gap_se']:.5f} (mean ± standard error) against the "
    f"model's 1/St = {GR['inv_St_fig4']:.6f}: t = {F4['fig4_gap_t']:.2f}. With Eq. 18 instead of "
    f"Eq. 19 the lead would be {F4['fig4_inv_St_eq18']:.4f} (t = {F4['fig4_gap_t_eq18']:.0f}): Fig. 4 "
    f"was computed with Eq. 19, as the text says. The void fraction cannot be told apart this way "
    f"(ε = 0.4 gives t = {F4['fig4_gap_t_eps04']:.2f}).\n\n"
    f"(b) The fit returns λs/λf = {F4['fig4_fit_lam']:.1f} ± {F4['fig4_fit_lam_se']:.1f} "
    f"(the standard error of the fit alone; with the digitised origin moved 5 px either way the fit gives "
    f"{F4['fig4_fit_lam_origin_lo']:.1f} and {F4['fig4_fit_lam_origin_hi']:.1f}), "
    f"τ200 = {F4['fig4_fit_tau200']:.4f} and τ600 = {F4['fig4_fit_tau600']:.4f}, a ratio of "
    f"{F4['fig4_fit_tau_ratio']:.3f} where 600 s/200 s = 3 is expected; moving the digitised origin "
    f"by 5 px either way moves the ratio by up to {F4['fig4_ratio_origin_shift']:.3f}. The rms "
    f"residual is {F4['fig4_fit_rms']:.4f} in temperature. With the ratio held at 3 and an origin "
    f"offset fitted instead, λs/λf = {F4['fig4_fit3_lam']:.1f} and the offset is "
    f"{F4['fig4_fit3_offset']:.4f} in ζ (rms {F4['fig4_fit3_rms']:.4f}). At the fit the model puts "
    f"the solid line at the digitised positions to rms {F4['fig4_pos_rms_zeta']:.4f} in ζ (compare the "
    f"reading error of a line centre printed under The data) and "
    f"reproduces the per-level gaps with a mean residual of {F4['fig4_gap_resid_mean']:.5f} ± "
    f"{F4['fig4_gap_resid_se']:.5f}. The value of λs/λf is a fit to a digitised figure, not a "
    f"property of the authors' glass.")

# %%
VB = load_data("vortmeyer-berninger-1982-table1.csv", page=PAGE, dtype=str).set_index("quantity")["value"].astype(float)
VB_MDOT = BED["Re"] * VB["eta"] / VB["dp"]                         # mass flux of the Re = 15 profile
VB_TAU = {t: t * VB_MDOT * VB["cf"] / ((1 - BED["eps"]) * VB["rho_s"] * VB["cs"] * (P("L_fig4")))
          for t in (P("t1_fig4"), P("t2_fig4"))}                    # tau = t w/L with the Fig. 4 voidage
VB_RATIO = VB["ks"] / VB["kf_molecular"]
VB_LAM = one_root(lambda lam: M.krupiczka(lam, VB["eps"], K) - VB_RATIO, 5.0, 500.0)
say(f"Vortmeyer and Berninger (1982), Table 1, print the properties of a bed of {VB['dp'] * 1e3:g} mm particles "
    f"heated from {VB['T0']:g} to {VB['Tin']:g} K, with ε = {VB['eps']:g}, ρs = {VB['rho_s']:g} kg/m³ and "
    f"cs = {VB['cs']:g} J/(kg K). With these and the Fig. 4 voidage ε = {BED['eps']:g}, the two times "
    f"{P('t1_fig4'):g} s and {P('t2_fig4'):g} s of Fig. 4 are τ = {VB_TAU[P('t1_fig4')]:.4f} and "
    f"{VB_TAU[P('t2_fig4')]:.4f} (the fit above gives {F4['fig4_fit_tau200']:.4f} and "
    f"{F4['fig4_fit_tau600']:.4f}); their stagnant conductivity, {VB_RATIO:.2f} λf at ε = {VB['eps']:g}, corresponds to "
    f"λs/λf = {VB_LAM:.1f} in Krupiczka's relation (the fit above gives {F4['fig4_fit_lam']:.1f}). "
    f"The note does not say that Fig. 4 of 1974 was computed with this table, so these numbers "
    f"are a comparison with the fit, not a check of it.")

# %%
def r3_figure():
    """Digitised Fig. 4 points over the fitted model curves."""
    x = (F4["fig4_fit_lam"], F4["fig4_fit_tau200"], F4["fig4_fit_tau600"])
    g = bed(lam_ratio=x[0])
    z = np.linspace(0, 0.32, 641)
    fig, ax = plt.subplots(figsize=(7, 4))
    for curve, tau, c in (("200s", x[1], "C0"), ("600s", x[2], "C1")):
        s_th, s_u = fig4_splines(x[0], tau)
        op = M.OnePhase(g["Pe"], n=LADDER[0])
        k = int(round(tau / DTS[0]))
        phi = op.march(DTS[0], k, at=[k])[k]
        ax.plot(z, s_th(z), c, label=f"solid, fitted τ = {tau:.4f}")
        ax.plot(z, s_u(z), c, lw=0.8, label="gas")
        ax.plot(op.z_c, phi, c + "--", lw=0.8, label="one-phase")
        d = FIG4[FIG4["curve"] == curve]
        ax.plot(d["zeta_solid"], d["T"], "k.", ms=4)
        ax.plot(d["zeta_gas"], d["T"], "kx", ms=4)
    ax.set(xlim=(0, 0.32), ylim=(0, 1.02), xlabel="ζ", ylabel="temperature",
           title="Fig. 4 digitised (dots: left line, crosses: right line) and the fit")
    ax.legend(fontsize=7)
    plt.show()


r3_figure()

# %% [markdown]
# ### R4: Figs. 1 and 2, what Eq. 17 says about Yagi's delta
#
# Eq. 17 solved for $\delta$ gives $\delta_{eff} = Re\,Pr/(6(1-\varepsilon)Nu)$ with
# ε = 0.4 and Pr = 0.71 as on p. 487; the paper compares it with Yagi's 0.7 to 0.8
# in Fig. 1 (0.7 for lead shot and steel balls, 0.8 for glass beads and limestone) and with 0.7
# alone in Fig. 2 (lead shot and steel balls); the page tests both figures against the band.

# %%
say(f"Along Fig. 1 (Eq. 18, Re {P('nu18_Re_lo'):g} to {P('nu18_Re_hi'):g}) δeff rises from "
    f"{F12['delta_eff_eq18_Re0p6']:.3f} to {F12['delta_eff_eq18_Re13']:.3f}; it is inside Yagi's "
    f"{P('delta_lo'):g} to {P('delta_hi'):g} only for Re {F12['Re_cross_eq18_delta07']:.3f} to {F12['Re_cross_eq18_delta08']:.3f}, "
    f"{100 * F12['share_fig1_in_band']:.1f} % of the plotted range. Along Fig. 2 (Eq. 19, Re "
    f"{P('nu19_Re_lo'):g} to {P('fig2_Re_hi'):g}) it rises from {F12['delta_eff_eq19_Re13']:.3f} to "
    f"{F12['delta_eff_eq19_Re36']:.3f}; it reaches {P('delta_lo'):g} at Re = {F12['Re_cross_eq19_delta07']:.2f}, so "
    f"it is in the band over {100 * F12['share_fig2_in_band']:.1f} % of the plotted range, and 0.8 only at Re = "
    f"{F12['Re_eq19_delta08']:.2f}, beyond the plotted range. At their common bound Re = {P('nu18_Re_hi'):g} the two "
    f"correlations differ by a factor {F12['Nu_jump_eq19_over_eq18_Re13']:.3f} in Nu, so the plotted "
    f"exchange term jumps from {F12['lamH_fig1_Re13']:.2f} (end of Fig. 1) to "
    f"{F12['lamH_fig2_Re13']:.2f} (start of Fig. 2); the paper does not mention it. Eqs. 19 and 19a "
    f"are consistent with each other: they cross at Re = {F12['Re_cross_eq19_eq19a']:.1f} and differ "
    f"by {100 * (1 - F12['Nu_eq19a_over_eq19_Re180']):.2f} % at the stated switch Re = {P('nu19_Re_hi'):g}. Whether "
    f"this is S1's \"good agreement within experimental accuracy\" cannot be decided from the paper: it "
    f"prints neither Yagi's points nor their scatter. The figures compare two correlations, so they "
    f"neither prove nor disprove Eq. 13. The comparison was questioned later. Cresswell and Dixon "
    f"(1982, AIChE J. 28, 511-513) plot the axial data of Yagi et al. among \"steady state\" data "
    f"(their Fig. 2); they say that these data scatter widely and that their trend is in line with a "
    f"conductivity without the exchange term, and that dynamic data on glass spheres (Gunn and De Souza "
    f"1974, their Fig. 3) confirm the relation with it.")

# %%
def r4_figure():
    """delta_eff along Figs. 1 and 2 against Yagi's band."""
    eps, Pr = P("eps_fig12"), P("Pr_fig12")
    r1 = np.linspace(P("nu18_Re_lo"), P("nu18_Re_hi"), 200)
    r2 = np.linspace(P("nu19_Re_lo"), P("fig2_Re_hi"), 200)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(r1, M.delta_eff(r1, Pr, eps, M.nu_eq18(r1, K)), "C0", label="Eq. 17 with Eq. 18 (Fig. 1)")
    ax.plot(r2, M.delta_eff(r2, Pr, eps, M.nu_eq19(r2, Pr, K)), "C1", label="Eq. 17 with Eq. 19 (Fig. 2)")
    ax.axhspan(P("delta_lo"), P("delta_hi"), color="0.85", label="Yagi et al., 0.7 to 0.8")
    for k in ("Re_cross_eq18_delta07", "Re_cross_eq18_delta08", "Re_cross_eq19_delta07"):
        ax.axvline(F12[k], color="0.5", lw=0.6)
    ax.set(xlabel="Re", ylabel="δ implied by Eq. 17", xlim=(0, 37))
    ax.legend(fontsize=8)
    plt.show()


r4_figure()

# %% [markdown]
# ### R5: the boundary conditions, through the exit-curve moments
#
# The exit response to an inlet step has, by energy conservation, mean 1 for both models;
# its variance compares the two-phase conditions (Eqs. 20, 21, 24) with Danckwerts'
# (Eqs. 25, 26) on the whole bed.

# %%
say(f"Exit-curve variance: {MO['exit_var_two_phase_r40']:.7f} for the two-phase model and "
    f"{MO['exit_var_one_phase_pymrm']:.7f} for the one-phase model (closed form "
    f"{MO['exit_var_one_phase_r40']:.7f}, agreement to below 1e-6 relative, here "
    f"{MO['exit_var_one_phase_vs_closed']:.0e}). The gap is {MO['exit_var_gap_r40']:.3e}, "
    f"{100 * MO['exit_var_gap_rel']:.2f} % of the variance: the two models, each with its own boundary conditions, give "
    f"exit variances {100 * MO['exit_var_gap_rel']:.2f} % apart in this bed of {BED['L_over_d']:.0f} particle diameters. "
    f"The mean is 1 for both to below 1e-9 (here {MO['exit_mean_dev']:.0e}).")

# %% [markdown]
# ## Validation
#
# - **V1 two routes.** The check values above come from a Laplace transform in time, solved
#   exactly in space; the pymrm profiles, positions and exit variances agree with them to
#   each row's tolerance.
# - **V2 energy.** Summing the discrete model over the cells, the solid energy changes by
#   exactly what enters minus the exit gas $T_+$: the BDF2 form of
#   $d/d\tau\int\theta\,d\zeta = 1 - T_+$ holds at every step, with $T_+$ read by
#   `compute_boundary_values`. The march runs until the front has left the bed, so the
#   solid term of $T_+$ matters.
# - **V3 grids and steps.** Time orders on three steps at 810 cells; space orders on the
#   three grids, after Richardson in time; each against the round-off of the march (a
#   second `splu` column ordering).
# - **V4 limit.** With St ten times larger at fixed β0 and Pe0 the gas follows the solid
#   more closely and the two models must approach each other.
# - **Fit grid.** The Fig. 4 fit repeated on 2430 cells.

# %%
def energy_study(exit_read="T+", n=270, dt=5e-4, tau_end=1.5):
    """V2: the discrete energy balance of the two-phase march at every BDF2 step."""
    g = bed()
    tp = M.TwoPhase(g["St"], g["beta0"], g["Pe0"], n=n)
    ns = int(round(tau_end / dt))
    H = tp.march(dt, ns)
    dz = np.diff(tp.z_f)
    E = np.array([dz @ tp.split(H[k])[0] for k in range(ns + 1)])
    key = "T_exit" if exit_read == "T+" else "u1"
    Tp = np.array([tp.boundary(H[k])[key] for k in range(ns + 1)])
    res = np.r_[(E[1] - E[0]) / dt - (1 - Tp[1]),
                (1.5 * E[2:] - 2 * E[1:-1] + 0.5 * E[:-2]) / dt - (1 - Tp[2:])]
    return dict(energy_identity_max=float(np.max(np.abs(res))), energy_exit_final=float(Tp[-1]))


def time_order_study(n=LADDER[0], dts=(2e-4, 1e-4, 5e-5), order=2):
    """V3: observed time orders of every read at 810 cells, and the round-off companion."""
    q = [profile_level(n, dt, order=order) for dt in dts]
    keys = [k for k in q[0] if not k.startswith(NO_ORDER)]
    ords, fin = [], []
    for k in keys:
        d1, d2 = abs(q[0][k] - q[1][k]), abs(q[1][k] - q[2][k])
        ords.append(math.log(d1 / d2) / math.log(dts[0] / dts[1]) if d1 > 0 and d2 > 0 else float("nan"))
        fin.append(d2)
    alt = profile_level(n, dts[-1], order=order, permc="NATURAL")
    roundoff = max(abs(alt[k] - q[2][k]) for k in keys)
    return dict(time_order_min=float(np.min(ords)), time_order_max=float(np.max(ords)),
                time_roundoff_ratio=float(np.min(fin)) / max(roundoff, 1e-300),
                time_roundoff=roundoff)


def roundoff_study(ladder=LADDER):
    """V3: the smallest finest-pair space difference against the round-off of the finest march."""
    per_n = [{k: M.richardson(profile_level(n, DTS[1])[k], profile_level(n, DTS[0])[k], 2, 2)
              for k in profile_level(n, DTS[1])} for n in ladder]
    keys = [k for k in per_n[0] if not k.startswith(NO_ORDER)]
    alt = profile_level(ladder[-1], DTS[0], permc="NATURAL")
    base = profile_level(ladder[-1], DTS[0])
    roundoff = max(abs(alt[k] - base[k]) for k in keys)
    finest = min(abs(per_n[2][k] - per_n[1][k]) for k in keys)
    return dict(space_roundoff_ratio=finest / max(roundoff, 1e-300), space_roundoff=roundoff)


LADDER_LIMIT = (2430, 7290, 21870)       # the gas layer 1/St is ten times thinner


def limit_study(st_factor=10.0):
    """V4: the largest difference at tau = 0.05 with St times st_factor (beta0, Pe0 fixed)."""
    out = profile_study(ladder=LADDER_LIMIT, st_factor=st_factor)[0]
    if not INNER < out["maxdiff_interior_zeta_t005"] < 1.0:
        raise RuntimeError("interior extremum on the edge of the interior window")
    return dict(limit_maxdiff_t005=out["maxdiff_signed_t005"], limit_maxdiff_zeta=out["maxdiff_zeta_t005"],
                limit_maxdiff_interior_t005=out["maxdiff_interior_t005"])


def fit_grid_study(n=LADDER[1]):
    """Fit grid: the change of the fitted lambda_s/lambda_f on another grid, in standard errors."""
    x = fig4_fit(n=n, dt=DTS[0])[0]
    return dict(fig4_fit_grid_shift=abs(x[0] - F4["fig4_fit_lam"]) / F4["fig4_fit_lam_se"])


EN = energy_study()
TO = time_order_study()
RO = roundoff_study()
LI = limit_study()
FG = fit_grid_study()
say(f"**V2.** The discrete energy balance holds at every step to below 1e-10 (here "
    f"{EN['energy_identity_max']:.0e}); by τ = 1.5 the exit gas is at {EN['energy_exit_final']:.4f}, "
    f"so the exit terms are exercised.\n\n"
    f"**V3.** Time orders {TO['time_order_min']:.3f} to {TO['time_order_max']:.3f} (steps 2e-4, "
    f"1e-4, 5e-5 at 810 cells); space orders {PR['space_order_min']:.2f} to "
    f"{PR['space_order_max']:.2f} over every read (810, 2430, 7290 cells; the lowest is "
    f"{min((k for k in PR_ORD if not k.startswith(NO_ORDER)), key=PR_ORD.get)}, which rises to "
    f"{FO['space_order_theta0_fine']:.2f} one level finer (2430, 7290, 21870 cells); its error estimate is inside the largest one below) and "
    f"{MO['exit_var_order_min']:.2f} to {MO['exit_var_order_max']:.2f} for the exit variances "
    f"({LADDER_MOM[0]}, {LADDER_MOM[1]}, {LADDER_MOM[2]} cells). The "
    f"largest space-error estimate of a quoted read is {PR['space_err_max']:.1e}. The smallest "
    f"finest-level difference is {RO['space_roundoff_ratio']:.0e} times the round-off of the finest "
    f"march (time: {TO['time_roundoff_ratio']:.0e} times).\n\n"
    f"**V4.** With St × 10 the largest difference at τ = 0.05 falls from "
    f"{PR['maxdiff_signed_t005']:.5f} to {LI['limit_maxdiff_t005']:.5f}, now on the inlet face "
    f"(ζ = {LI['limit_maxdiff_zeta']:g}), where the two sets of boundary conditions differ (R5); "
    f"away from the inlet face (ζ > {INNER:g}) it is {LI['limit_maxdiff_interior_t005']:.5f}, "
    f"{PR['maxdiff_interior_t005'] / LI['limit_maxdiff_interior_t005']:.0f} times smaller than "
    f"at the paper's St.\n\n"
    f"**Fit grid.** On 2430 cells the fitted λs/λf moves by {FG['fig4_fit_grid_shift']:.3f} "
    f"standard errors.")

# %% [markdown]
# ### Claims and the break table
#
# Every number above is registered here. Each break row injects one defect through a
# study's argument, reruns the studies that defect enters and records every claim those
# studies return; every claim that is not structural must be failed by at least one row.

# %%
OFFSET_RATIO = PR["half_offset_t005"] / F4["fig4_line_width_zeta"]
ALL = {**GR, **F12, **PR, **SE, **MO, **F4, **EN, **TO, **RO, **LI, **FG,
       "offset_over_line_width": OFFSET_RATIO}
TIGHT = 1e-9       # closed forms on printed numbers
SOLVE = 1e-6       # Richardson values of the linear pymrm solves
FIT = 1e-5         # least-squares fits converged to 1e-12
for n_ in GR:
    if n_ not in ("kappa2_series_vs_eq15", "cumulant_series_gap"):
        claims.value(n_, GR[n_], rtol=TIGHT)
claims.bound("kappa2_series_vs_eq15", GR["kappa2_series_vs_eq15"], max=1e-12, basis="identity",
             note="sympy series coefficient of g(q) against twice Eq. 15's 1/Pe")
claims.bound("cumulant_series_gap", GR["cumulant_series_gap"], max=1e-12, basis="identity", structural=True,
             note="the closed-form rates are the series coefficients of the same g(q)")
for n_ in F12:
    claims.value(n_, F12[n_], rtol=TIGHT)
for n_ in PR:
    if n_.startswith(("theta2_", "u2_", "phi1_", "zhalf_", "lead_gas", "maxdiff_", "half_offset", "foot_diff", "gas_solid_max", "gas_onephase_max")):
        claims.value(n_, PR[n_], rtol=SOLVE)
    elif n_.startswith("eq13_rms"):
        claims.value(n_, PR[n_], rtol=1e-3)
claims.value("lead_over_invSt_t005", PR["lead_over_invSt_t005"], rtol=1e-3)
claims.value("lead_over_invSt_t015", PR["lead_over_invSt_t015"], rtol=1e-3)
claims.bound("onepct_max_abs_diff", PR["onepct_max_abs_diff"], max=0.01, basis="chosen",
             note="the opening's 1 % of the step: the larger of the two largest differences, at tau = 0.05 and 0.15")
claims.bound("space_order_min", PR["space_order_min"], min=1.5, max=2.2, basis="chosen",
             note="theory 2; the inlet face at tau = 0.05 is short of asymptotic on 810 cells")
claims.bound("space_order_theta0_fine", FO["space_order_theta0_fine"], min=1.7, max=2.2, basis="theory",
             note="theta2(0, 0.05) on 2430, 7290 and 21870 cells, Richardson in time first")
claims.bound("space_order_max", PR["space_order_max"], min=1.5, max=2.2, basis="theory")
claims.bound("space_err_max", PR["space_err_max"], max=1e-5, basis="chosen",
             note="finest grid against the extrapolated value, largest over the reads")
claims.bound("check_profiles_worst", PR["check_profiles_worst"], max=1.0, basis="chosen",
             note="largest |page/check - 1| over the profile check rows, in units of each row's rtol")
for n_ in SE:
    claims.value(n_, SE[n_], rtol=SOLVE)
for n_ in ("exit_var_two_phase_r40", "exit_var_one_phase_pymrm", "exit_var_gap_r40", "exit_var_gap_rel"):
    claims.value(n_, MO[n_], rtol=SOLVE if "gap" not in n_ else 1e-4)
claims.value("exit_var_one_phase_r40", MO["exit_var_one_phase_r40"], rtol=TIGHT)
claims.bound("exit_mean_dev", MO["exit_mean_dev"], max=1e-9, basis="identity",
             note="energy conservation of the discrete model; round-off grows with the grid")
claims.bound("exit_var_one_phase_vs_closed", MO["exit_var_one_phase_vs_closed"], max=1e-6, basis="theory")
claims.bound("exit_var_order_min", MO["exit_var_order_min"], min=1.8, max=2.2, basis="theory")
claims.bound("exit_var_order_max", MO["exit_var_order_max"], min=1.8, max=2.2, basis="theory")
for n_ in ("fig4_gap_mean", "fig4_gap_se", "fig4_line_width_zeta", "fig4_gap_t", "fig4_inv_St_eq18", "fig4_gap_t_eq18", "fig4_gap_t_eps04"):
    claims.value(n_, F4[n_], rtol=TIGHT)
claims.bound("fig4_gap_abs_t", F4["fig4_gap_abs_t"], max=2.0, basis="chosen",
             note="one-sample t of the digitised gap against 1/St; |t| < 2 is consistent")
for n_ in ("fig4_fit_lam", "fig4_fit_lam_se", "fig4_fit_lam_origin_lo", "fig4_fit_lam_origin_hi", "fig4_fit_tau200", "fig4_fit_tau600", "fig4_fit_tau_ratio",
           "fig4_fit_rms", "fig4_fit3_lam", "fig4_fit3_offset", "fig4_fit3_rms", "fig4_ratio_origin_shift",
           "fig4_pos_rms_zeta", "fig4_gap_resid_mean", "fig4_gap_resid_se"):
    claims.value(n_, F4[n_], rtol=FIT)
claims.exact("fig4_fit_bound_hits", F4["fig4_fit_bound_hits"])
claims.bound("fig4_fit_grid_shift", FG["fig4_fit_grid_shift"], max=0.1, basis="chosen",
             note="fitted lambda_s/lambda_f on 2430 against 810 cells, in standard errors")
claims.value("offset_over_line_width", OFFSET_RATIO, rtol=SOLVE)
claims.bound("energy_identity_max", EN["energy_identity_max"], max=1e-10, basis="identity",
             note="BDF2 balance of the summed cells; round-off of differences divided by dt")
claims.value("energy_exit_final", EN["energy_exit_final"], rtol=SOLVE)
claims.bound("time_order_min", TO["time_order_min"], min=1.9, max=2.1, basis="theory")
claims.bound("time_order_max", TO["time_order_max"], min=1.9, max=2.1, basis="theory")
claims.bound("time_roundoff_ratio", TO["time_roundoff_ratio"], min=1e3, basis="theory")
claims.bound("space_roundoff_ratio", RO["space_roundoff_ratio"], min=1e3, basis="theory")
for n_ in ("limit_maxdiff_t005", "limit_maxdiff_interior_t005"):
    claims.value(n_, LI[n_], rtol=1e-5)
claims.exact("limit_maxdiff_zeta", LI["limit_maxdiff_zeta"])
claims.exact("fig4_levels_used", len(FIG4), structural=True, note="digitised rows, a data count")
claims.exact("fig4_levels_total", len(FIG4_ALL), structural=True, note="digitised rows, a data count")
claims.exact("tau_round_first", TAUS[0], structural=True, note="the chosen round time of the profile reads")
claims.exact("tau_round_second", TAUS[1], structural=True, note="the second round time of the profile reads")
claims.exact("check_values_reproduced", len(DEV), structural=True, note="rows of check_values.csv")


def profile_metrics(**kw):
    return profile_study(**kw)[0]


def offset_ratio(**kw):
    out = profile_metrics(**kw)
    return {**out, "offset_over_line_width": out["half_offset_t005"] / F4["fig4_line_width_zeta"]}


ROWS = [
    ("Nu from Eq. 18 for Eq. 19", [(groups_study, dict(nu_eq="18")), (offset_ratio, dict(nu_eq="18")),
                                   (moment_study, dict(nu_eq="18")), (gap_study, dict(nu_eq="18")),
                                   (fig4_study, dict(nu_eq="18"))]),
    ("exchange term of Eq. 15 halved", [(groups_study, dict(exchange_factor=0.5)),
                                        (profile_metrics, dict(exchange_factor=0.5)),
                                        (moment_study, dict(exchange_factor=0.5))]),
    ("one-phase with lambda_ax = lambda_0", [(profile_metrics, dict(exchange_factor=0.0)),
                                             (moment_study, dict(exchange_factor=0.0)),
                                             (sensitivity_study, dict(exchange_factor=0.0))]),
    ("Eq. 21 with the inward normal", [(profile_metrics, dict(bc21_sign=-1.0)),
                                       (moment_study, dict(bc21_sign=-1.0))]),
    ("first-order upwind convection", [(profile_metrics, dict(limiter="upwind")),
                                       (fine_order_study, dict(limiter="upwind")),
                                       (moment_study, dict(limiter="upwind"))]),
    ("implicit Euler for BDF2", [(time_order_study, dict(order=1))]),
    ("beta0 doubled in Eqs. 20, 21 and 24", [(moment_study, dict(beta_factor=2.0))]),
    ("exit temperature read as u(1)", [(moment_study, dict(exit_read="u(1)")),
                                       (energy_study, dict(exit_read="u(1)"))]),
    ("Pr^(1/3) dropped from Eqs. 19 and 19a", [(figs12_study, dict(k={**K, "pr_exp": 0.0})),
                                               (groups_study, dict(k={**K, "pr_exp": 0.0}))]),
    ("eps = 0.38 in Figs. 1 and 2", [(figs12_study, dict(eps=0.38))]),
    ("Eq. 19a constant 1.08 for 1.03", [(figs12_study, dict(k={**K, "nu19a_c": 1.08}))]),
    ("Krupiczka relation without its log10(ls/lf) term", [(groups_study, dict(k={**K, "krup_c": 0.0}))]),
    ("eps = 0.4 in the Fig. 4 gap test", [(gap_study, dict(eps=0.4))]),
    ("legend rows kept in the Fig. 4 gap statistics", [(gap_study, dict(keep_legend=True))]),
    ("lambda_0 = 0 in the Fig. 4 fit", [(fig4_study, dict(lam0_zero=True))]),
    ("Fig. 4 origin 5 px to the left", [(fig4_study, dict(origin_px=-5.0))]),
    ("space ladder with 2000 cells for 2430", [(profile_metrics, dict(ladder=(810, 2000, 7290)))]),
    ("space ladder with the finest level repeated", [(roundoff_study, dict(ladder=(810, 7290, 7290)))]),
    ("time ladder with the finest step repeated", [(time_order_study, dict(dts=(2e-4, 5e-5, 5e-5)))]),
    ("St x 1 in the limit study", [(limit_study, dict(st_factor=1.0))]),
    ("Fig. 4 fit on 270 cells", [(fit_grid_study, dict(n=270))]),
]
claims.define_rows([label for label, _ in ROWS])
BREAK, CRASH = [], []
for label, runs in ROWS:
    got = {}
    for fn, kw in runs:
        try:
            with np.errstate(all="ignore"):
                got.update(fn(**kw))
        except (RuntimeError, ValueError, FloatingPointError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            CRASH.append(f"{label}: {fn.__name__}: {type(e).__name__}: {str(e)[:100]}")
    for name, x in got.items():
        if name in claims.metrics and not claims.metrics[name].get("structural"):
            if isinstance(x, (float, np.floating)) and not np.isfinite(x):
                continue
            BREAK.append((label, name, claims.breaks(label, name, x)))
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
show(pd.DataFrame([(r_, sum(cs), len(cs)) for r_, cs in by_row.items()],
                  columns=["injected defect", "claims failed", "claims recorded"]), "d25bt")
caught = {m_ for r_, m_, c_ in BREAK if c_}
open_ = sorted(k_ for k_ in claims.metrics if k_ not in caught and not claims.metrics[k_].get("structural"))
print(f"studies that could not run under a row (the row's other studies recorded): {'; '.join(CRASH) or 'none'}")
print(f"{len(ROWS)} rows; {len(caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(open_) or 'none'}")

# %% [markdown]
# ### The finding

# %%
say(f"**How equivalent are the two models?** Eq. 15 matches the variance of the two-phase "
    f"model exactly in an unbounded adiabatic bed with a gas of negligible heat capacity (derived above; Cresswell and Dixon 1982 showed the same second-moment matching with the conduction in the gas): in an unbounded bed the one-phase model with λax = λ0 + ṁ²c²/(ha) has the same front "
    f"speed and the same spreading rate (2/Pe = {GR['kappa2_rate_r40']:.5f} per unit τ, equal to the "
    f"series of the two-phase exponent to below 1e-12), and misses only the third and higher cumulants: "
    f"the third grows at 6/St² = {GR['kappa3_rate']:.3e} per unit τ. It is not an identity: in the "
    f"paper's own Fig. 4 bed the largest two-phase minus one-phase temperature difference is "
    f"{PR['maxdiff_signed_t005']:.5f} at τ = 0.05 and {PR['maxdiff_signed_t015']:.5f} at τ = 0.15, "
    f"{100 * abs(PR['maxdiff_signed_t005']):.2f} % of the rise at τ = 0.05 and {100 * abs(PR['maxdiff_signed_t015']):.2f} % at τ = 0.15, against a grid error below 1e-5 (largest estimate "
    f"{PR['space_err_max']:.0e}) and a check-value agreement inside each row's tolerance; at τ = 0.05 it is "
    f"{SE['maxdiff_signed_t005_r60']:.4f} at λs/λf = {LAMS[1]:g} and "
    f"{SE['maxdiff_signed_t005_r20']:.4f} at {LAMS[0]:g}. At half temperature that difference displaces the one-phase "
    f"curve by {PR['half_offset_t005']:.5f} in ζ, {OFFSET_RATIO:.2f} of the drawn line's mean horizontal "
    f"width ({F4['fig4_line_width_zeta']:.4f}), too little to see there. The paper's "
    f"dashed one-phase line emerges beside the solid line at the foot and at the top; at the foot the two-phase solid lies up to "
    f"{PR['foot_diff_t005']:.4f} above the one-phase curve. The dashed line is not digitised, so that part "
    f"is not tested. S2 holds to {100 * abs(PR['maxdiff_signed_t005']):.2f} % of the rise at τ = 0.05 and {100 * abs(PR['maxdiff_signed_t015']):.2f} % at τ = 0.15. That 1 % belongs to this bed: "
    f"stagnant conduction is {100 * (1 - GR['exchange_share_fig4_r40']):.0f} % of λax here (Re = {BED['Re']:g}), and the page has not run "
    f"other Reynolds numbers, where the exchange term has another share of λax. Vortmeyer and Berninger (1982, Fig. 1) plot the comparison at Re = 5, 15, 100 and 1000, with dispersion in the gas and a fixed inlet temperature; at Re = 100 their one-phase curve lies about 0.08 (read by eye, ±0.02) above the solid curve at η = 0.4 (p. 510). Eq. 13 "
    f"itself, which S0 says Fig. 4 shows well fulfilled, holds less closely: gas and solid second "
    f"derivatives differ by {100 * PR['eq13_rms_t005']:.0f} % (τ = 0.05) and "
    f"{100 * PR['eq13_rms_t015']:.0f} % (τ = 0.15) of the rms solid second derivative over "
    f"{EQ13_LO:g} < ζ < {EQ13_HI:g}; the two models still agree to {100 * abs(PR['maxdiff_signed_t005']):.2f} % (τ = 0.05) and {100 * abs(PR['maxdiff_signed_t015']):.2f} % (τ = 0.15) of the rise because that residual enters "
    f"the solid balance only at order 1/St². S3 holds the same way: its conclusion to those percentages of the rise, its premise (Eq. 13 well fulfilled) only to the residual just quoted. The one-phase temperature stands for the solid's: the gas runs up to "
    f"{PR['gas_solid_max_t005']:.3f} above the two-phase solid at τ = 0.05. The two models, each with its own boundary conditions, give exit "
    f"variances {100 * MO['exit_var_gap_rel']:.2f} % apart in this bed of {BED['L_over_d']:.0f} particle diameters. For the paper's correlation check (S1), "
    f"Eq. 17 gives a δ inside Yagi's band only for Re {F12['Re_cross_eq18_delta07']:.1f} to "
    f"{F12['Re_cross_eq18_delta08']:.1f} in Fig. 1 and from {F12['Re_cross_eq19_delta07']:.1f} to "
    f"{P('fig2_Re_hi'):g} in Fig. 2; the paper prints no data and no scatter, so its \"within "
    f"experimental accuracy\" is not tested here. Over Fig. 1 Eq. 17 gives δ from "
    f"{F12['delta_eff_eq18_Re0p6']:.2f} to {F12['delta_eff_eq18_Re13']:.2f}, and the two figures are "
    f"joined by a jump in Nu by a factor of {F12['Nu_jump_eq19_over_eq18_Re13']:.2f} at Re = {P('nu18_Re_hi'):g}.")
print(f"notebook run time (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ## What pymrm adds
#
# The paper solved both models numerically but printed neither the method nor the
# solid properties. pymrm fits the solid line of its Fig. 4 with the two-phase model (three fitted parameters) and runs both models on one grid
# (`construct_grad`, `construct_div`, `ConvFluxTVD` with a linear second-order upwind
# limiter, `shapes_d` for the gas exit value in the solid's outlet condition,
# `construct_boundary_value_matrices` for the solid face value in the gas inlet,
# `BlockLayout` for the `(n, 2)` state, `compute_boundary_values` for every boundary read),
# and with that it measures what the paper only illustrates: the size of the one-phase
# error, the correspondence of the boundary conditions through exit moments from two steady
# solves of the same operator, and the unprinted λs/λf by a fit to the digitised figure.
# `find_roots` locates every crossing and half-temperature point. The models themselves are
# the paper's; pymrm does not improve them.
#
# ## Reuse
#
# `model.TwoPhase` and `model.OnePhase` hold one problem: a cold adiabatic bed heated by a
# step in the gas temperature, with negligible gas capacity, no axial dispersion in the gas,
# no reaction and constant properties. For another bed of this kind, compute St, β0 and Pe0
# with `bed_groups` and solve both models at the times you need: the largest difference
# between the two-phase solid and the one-phase temperature is the error of the one-phase
# model for that bed. `bed_groups` uses Krupiczka's λ0 and, unless you pass `nu`,
# Eq. 19 at every Re. Eq. 19 holds for 13 < Re < 180 (`bed_groups` warns outside it): pass
# `nu=model.nu_eq18(Re, K)` for 0.6 < Re < 13 and `nu=model.nu_eq19a(Re, Pr, K)` above 180,
# with `K` the dictionary of printed constants of this notebook; pass `lam0_over_lamf` for
# another stagnant conductivity. At fixed β0 and Pe0 the difference falls as St rises (V4);
# over the tested window (τ = 0.05 to 0.15) it falls with time. The 1 % does not carry over
# to other problems. In a
# steady bed that loses heat from the gas to a wall, λax should not contain the exchange
# term (Cresswell and Dixon 1982, AIChE J. 28, 511-513). The paper applies the same
# λax to a reaction on the solid (its Eq. 33), but warns that with a strongly exothermic
# reaction Eq. 13 may be poorly fulfilled at the end of the reaction zone (p. 489); this
# page does not test it. In the adiabatic bed, the one-phase temperature stands for the solid's, and the gas runs ahead of the two-phase solid (the gas-solid difference is quoted in the finding above). Before reusing the numbers:
# λs/λf = 40 is a fit to a digitised figure; Pr = 0.71 for Fig. 4 is an assumption; Figs. 1 and 2
# compare correlations, not data. Related pages: `A2.1` (Danckwerts conditions), `A2.3`
# (Taylor-Aris dispersion, a comparable exchange-driven closure), `A2.6` (axial dispersion
# correlations), `A3.12` (stagnant bed conductivity), `D1.1` (fixed-bed model ladder) and `D2.1`
# (runaway of a cooled fixed bed).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

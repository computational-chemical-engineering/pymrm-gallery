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
# title: "Sohn's law of additive reaction times: where its error is largest"
# description: "Sohn (1978) adds the kinetic time and the diffusion time of a reacting pellet. For a porous isothermal sphere with first-order gas kinetics, constant diffusivity and no gas-film resistance the law runs ahead of the exact conversion by up to 0.092 (Erofeev kinetics n = 1) and 0.083 (n = 3), at a modulus of 2.97 and 2.45, not at 1, where the paper places it. The page solves the exact pellet with pymrm as a boundary-value problem for moduli from 0.3 to 10, and by a time march at modulus 1 and for rate constants that rise in time. Independent shooting and Chebyshev values check them."
# categories: [sec:B, struct:S3, struct:S1, tier:T1, data:tier4, phase:gas-solid]
# date: 2026-12-09
# ---
#
# # Sohn's law of additive reaction times: where its error is largest
#
# **Catalog ID:** `B3.4` · **Structures:** `S3` (steady pellet BVP at every time), `S1` (the law's differential form in time) · **Tier:** T1
#
# **Sohn's law estimates the time a reacting pellet needs as the time without pore diffusion resistance plus the time under
# diffusion control. For a nonporous pellet (the shrinking core) with an isothermal reaction of first order in the gas it is exact. For a porous isothermal sphere with
# first-order gas kinetics, constant diffusivity, no gas-film resistance and Erofeev solid kinetics, the conversion it
# predicts runs ahead of the exact one by up to 0.092 ($n = 1$) and 0.083 ($n = 3$) for a modulus (reaction rate against pore diffusion) from 0.3 to 10. This largest
# error lies at a modulus $\hat\sigma_N$ of 2.97 and 2.45, near the edge of the diffusion-controlled regime, not at 1, where
# Sohn places it and where it is 0.043 and 0.056. The law runs ahead because the time it adds
# for diffusion is too short at low conversion: that time grows with the square of the conversion, but the delay that
# diffusion causes in the exact pellet grows about in proportion to the conversion.**
#
# Sohn (1978) proposes that the time a solid pellet needs to reach a conversion $X$ is the sum of the time it needs
# without intrapellet diffusion resistance and the time it needs under diffusion control (his Eq. [1]). He calls the law
# "exact for the reaction of a nonporous solid" (p. 89), extends to other solid kinetics a rule already shown for the
# shrinking core and the grain model (pp. 89, 90), compares it with exact porous-pellet curves at one constant
# modulus (Figs. 1 and 2) and for two rate constants that rise in time (Figs. 7 and 8), and states that the modulus of
# Figs. 1 and 2 is the one "for which the deviation between the exact and the
# approximate solutions is largest" (p. 92). He prints no number for the deviation. This page computes the exact
# pellet two ways (a time-free BVP and Sohn's time march, which share the grid and the spatial operators), checks both against independent shooting and Chebyshev values, measures the law's error across the modulus range 0.3 to 10, and tests where it peaks.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B3.4-sohn-additive-reaction-times"  # equals the page directory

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
# Imports. pymrm contributes the two exact-pellet routes (model.py: construct_grad, construct_div,
# compute_boundary_values, newton, BlockLayout, construct_coefficient_matrix), B3.1's Shell, find_roots and
# observed_orders. closed_form.py is the second route (numpy and scipy only): shooting and a Chebyshev march.
import contextlib
import importlib.util
import io
import math
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import NewtonBreakdown
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def page_module(page):
    """Import another page's model.py: from the checkout, else from GitHub at GALLERY_REF."""
    src = next((p / "pages" / page / "model.py" for p in (Path.cwd(), *Path.cwd().parents)
                if (p / "pages" / page / "model.py").is_file()), None)
    if src is None:
        src = _shared / f"{page}-model.py"
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/computational-chemical-engineering/"
            f"pymrm-gallery/{GALLERY_REF}/pages/{page}/model.py", src)
    name = page.split("-")[0].replace(".", "_") + "_model"
    spec = importlib.util.spec_from_file_location(name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


B31 = page_module("B3.1-shrinking-core")     # Shell: the nonporous ash shell by pymrm
B32 = page_module("B3.2-grain-model")        # G_of_xi: the grain law, used as an identity only
C, lab = cf.CONST, cf._lab

# %% [markdown]
# ## Background
#
# A gas reacting with a porous solid pellet meets two resistances: the chemical reaction at the local solid and the
# diffusion of the gas through the pellet. Exact conversion-time curves need a coupled solve of the gas profile and the
# solid conversion. Sohn's law replaces that solve by a sum of two closed forms, the limit without diffusion
# resistance and the limit of diffusion control, and he states that it applies to any kinetics in the solid reactant
# (p. 94) and, in differential form, to multiparticle reactors (p. 89).
#
# **The question the printed material can decide.** Is the law exact where Sohn says (nonporous solid)? How large is
# its error across the modulus range 0.3 to 10 for a porous pellet with his own kinetics? Where does that error peak? And do
# his two ordering statements hold: that the deviation is "largest" at $\hat\sigma_N = 1$ and "better for larger or
# smaller values" (p. 92), and that for a temperature that "changes either more rapidly or less rapidly" than in his
# Figs. 7 and 8 the agreement "is expected to be better" (p. 95)?
#
# **Where this page's siblings sit.** `B3.1` (Yagi and Kunii's shrinking core) is the nonporous case where the law is
# exact; this page reuses its pymrm `Shell` for that check (R1). `B3.2` (the grain model) supplies the grain law
# $G$, Sohn's Eq. [17], used only as an identity: B3.2's exact solution is for a semi-infinite slab of grains and has no
# pellet conversion, so it does not apply here. `B1.1` (Thiele) gives the effectiveness factor that sets the initial
# rate (D5 below); `B1.2` (Aris) the $V_p/A_p$ length scale of Sohn's modulus.

# %% [markdown]
# ## The published model
#
# H. Y. Sohn, "The law of additive reaction times in fluid-solid reactions", *Metallurgical Transactions B* **9B**,
# 89-96 (1978), doi [10.1007/bf02822675](https://doi.org/10.1007/bf02822675), read in full from the page images. A published
# Discussion of the paper exists (Rao, El-Rahaiby and Al-Kahtany, *Metall. Trans. B* **10** (1979) 295-296,
# doi [10.1007/bf02652474](https://doi.org/10.1007/bf02652474)); it was not consulted.
# Symbols: $X$ pellet conversion, $\omega$ local conversion, $\psi = C_A/C_{Ab}$, $\eta$ the position scaled by
# $F_p V_p/A_p$ (in $[0, 1]$), $F_p$ = 1, 2, 3 for slab, long cylinder, sphere.
#
# | Eq. (page) | as printed | code |
# |---|---|---|
# | [2] (p. 90) | $t^{\ast}_s = g_{F_p}(X) + \sigma_s^2 [p_{F_p}(X) + 2X/Sh^{\ast}]$, nonporous shrinking core | `closed_form.t_law`, `model.shell_dtdX` |
# | [3], [4] (p. 90) | $g_F = 1 - (1-X)^{1/F}$; $p_1 = X^2$, $p_2 = X + (1-X)\ln(1-X)$, $p_3 = 1 - 3(1-X)^{2/3} + 2(1-X)$ | `g_F`, `p_F` |
# | [6], [7] (p. 90) | $\sigma_s^2 = (k/2D_e)(V_p/A_p)$; $Sh^{\ast} = (k_m/D_e)(F_p V_p/A_p)$ | `shell_dtdX` |
# | [17] (p. 91) | grain law $g_{F_g}(X) + \sigma_g^2 p_{F_g}(X)$ | `B3.2` `G_of_xi` |
# | [24], [25] (p. 91) | $\nabla^{\ast 2}\psi - 2F_p\hat\sigma_N^2\,\psi/f'(\omega) = 0$; $\partial\omega/\partial t^{\ast}_N = \psi/f'(\omega)$ | `model.Pellet`, `model.March` |
# | [28] (p. 92) | $\hat\sigma_N = (V_p/A_p)\sqrt{\alpha_B F_p k \rho_B/(2D_e)}$ | `s` |
# | [29]-[32] (p. 92) | $\psi'(0) = 0$, $\psi(1) = 1$, $\omega(t=0) = 0$, $X = F_p\int_0^1 \eta^{F_p-1}\omega\,d\eta$ | `bc`, `X_vol` |
# | [36] (p. 92) | $f(\omega) = g_N(\omega) = [-\ln(1-\omega)]^{1/n}$ | `f_kin`, `W` |
# | [37] (p. 92) | $t^{\ast}_N \cong g_N(X) + \hat\sigma_N^2 p_{F_p}(X)$ | `t_law`, `X_law` |
# | [39], [42] (p. 94) | $dX/dt^{\ast}_{Ni} \cong Y/\{g_N'(X)/Z + \hat\sigma_{Ni}^2[p_{F_p}'(X) + 2/Sh^{\ast}]\}$ | `rate_law`, `law_history` |
#
# **Misprints** (none changes a number): [2] and the legends of Figs. 1 and 2 print a capital $P$ for $p_{F_p}$
# (pp. 90, 92, 93); the criteria sentence of p. 92 prints $\sigma_N$ without the hat; three typographical slips in the
# text. **Two meanings of $k$:** a surface constant (m/s) in [5], [6], [12], [13], a volumetric one in [20], [27], [28].
# The page is dimensionless throughout, so its results do not depend on which.
#
# **Derivations used on this page** (D1 and D2 are published, as stated there; D5 and D6 are worked out here):
#
# - **D1 exposure identity** (not used in the paper). Let $z = f(\omega)$, the local kinetic time. By [25], $\partial z/\partial t = \psi$, so
#   $z(\eta, t) = \int_0^t \psi\,dt'$ and $\omega = W(z)$ with $W = f^{-1}$ ($W = 1 - e^{-z^n}$). Integrating [24] in
#   time from $\omega = 0$: $\nabla^{\ast 2} z = 2F_p\hat\sigma_N^2 W(z)$, $z'(0) = 0$, $z(1) = t^{\ast}_N$, and by the
#   divergence theorem $X = z'(1)/(2\hat\sigma_N^2)$. So the exact $X(t)$ at each time is one steady nonlinear BVP: no
#   time integration. It holds because $\psi$ enters [24] and [25] linearly, with constant $D_e$ and $k$; a varying
#   $C_{Ab}$ only changes the surface value to $z(1) = \int_0^t Y\,dt'$ (D2). The transformation is published:
#   Problem 4.2 of Froment, De Wilde and Bischoff, *Chemical Reactor Analysis and Design* (3rd ed., 2011,
#   pp. 264 to 266), states it for a reaction of first order in the gas, any pellet shape and any dependence on the solid, and refers to
#   Del Borghi, Dunn and Bischoff, *Chem. Eng. Sci.* **31** (1976) 1065, for more general results. That paper is named
#   here as the book cites it; it was not read. With a gas film at the surface, $\psi'(1) = Sh^{\ast}[1 - \psi(1)]$, the same
#   integration gives $t^{\ast}_N = z(1) + 2\hat\sigma_N^2 X/Sh^{\ast}$: at a given $X$ the film adds to the exact time exactly
#   the film term of the law [38a] (p. 93), so the absolute time error $t_{law} - t_{exact}$ at that $X$ does not depend on $Sh^{\ast}$; the relative error M2 becomes smaller as the film resistance grows.
# - **D2 varying bulk concentration.** With $Y(t)$ and constant $k$, $\psi = Y\tilde\psi$, so the state at $t$ is the
#   constant-concentration state at $\tau = \int_0^t Y\,dt'$; [42] with $Z = 1$ is [39] in $\tau$. The law's error
#   under any $Y(t)$ is therefore its error at constant conditions at equal $\tau$. Sohn gives this argument in words
#   (p. 94): with varying concentration the profile of $\omega$ at a given $X$ stays the same and only the time changes.
# - **D3 varying $k$.** The gas equation integrates with the unweighted exposure, the kinetics with the $Z$-weighted
#   one, so the profile of $\omega$ at a given $X$ changes. Sohn says the same of a changing temperature (p. 94).
#   Figs. 7 and 8 need the time march (route P2).
# - **D5 why the law errs early.** At low conversion the law's diffusion time $\hat\sigma_N^2\,p_{F_p}(X)$ is proportional to
#   $X^2$, while the exact delay $t^{\ast}_N - f(X)$ is about proportional to $X$: the law's diffusion time is too short there, also at the
#   largest gaps of R3 ($X$ about 0.2). For
#   $n = 1$ the rates differ from the start: the law's initial rate is $1/g_N'(0) = 1$, the exact one (sphere) is the
#   effectiveness factor $3(\phi\coth\phi - 1)/\phi^2$, $\phi^2 = 6\hat\sigma_N^2$. For $n = 3$ both start alike, because
#   $W'(0) = 0$ and the solid consumes no gas at $t = 0$. The gap opens after that: to first order
#   $z = t^{\ast}_N - \hat\sigma_N^2 t^{\ast 3}_N (1 - \eta^2)$ in the sphere, which gives a delay of $\tfrac{2}{5}\hat\sigma_N^2 X$ for $X \to 0$.
#   The law runs ahead early and, at $\hat\sigma_N = 1$, behind late (R2).
# - **D6 march variable.** The march advances $z$, not $\omega$: for $n = 3$, $d\omega/dt \propto \omega^{2/3}$ at
#   $\omega = 0$ admits the spurious solution $\omega = 0$; in $z$ the rate is $\psi$, smooth.

# %% [markdown]
# ## Parameters and assumptions
#
# Every quantity is dimensionless. From the paper: $F_p$, $n$ and $\hat\sigma_N$ of Figs. 1 and 2, the two criteria of
# pp. 92-93, the two rate-constant histories of Figs. 7 and 8 and their $\hat\sigma_{Ni}$ (p. 94). Everything else is
# **CHOSEN** by the page, with the reason in the table printed below. Assumptions as in the paper: isothermal pellet at
# each instant, first order in the gas, constant $D_e$, pseudo-steady gas. **CHOSEN: $Sh^{\ast} = \infty$** in every porous
# case: the figure legends print no $Sh^{\ast}$, and BC [30] fixes the surface concentration.

# %%
SIGMAS = cf.SIGMAS
CHOSEN = [
    ("Sh* (porous cases)", "inf", "BC [30]; the legends print no Sh*"),
    ("modulus scan SIGMAS", ", ".join(f"{s:g}" for s in SIGMAS), "from the lower criterion to 3.3 times the upper one"),
    ("deviation metric M1", "max over t of X_law - X_exact", "what Figs. 1-2 display; 'deviation' is not defined in the paper"),
    ("second reading M2", "(t_law - t_exact)/t_exact at X = 0.5, 0.9", "the law is a statement about times"),
    ("time windows", "(0, inf) for R3; (0, t_0.999] for R5", "the whole history; R5 stops where X = 0.999"),
    ("ramp factors", f"{C['ramp_slow']:g}, {C['ramp_fast']:g} and {C['ramp_fastest']:g}",
     f"Fig. 8's printed factor divided and multiplied by 10, and times {C['ramp_fastest'] / C['fig8_a']:g}"),
    ("Y(t) of the D2 check", "1/(1 + t) to tau = 2", "a concentration falling by a factor e^2"),
    ("R1 shell", f"sigma_s = {C['s_R1']:g}, Sh* = {C['Sh_R1']:g}, X = " + ", ".join(f"{x:g}" for x in C["X_R1"]), "a finite film so all three terms of [2] act"),
    ("grain kinetics", f"F_g = {C['F_g']}", "spherical grains, Sohn's [16]"),
    ("P1 grid", "eta = 1 - sinh(4(1 - xi))/sinh 4, xi uniform; 400 and 800 cells", "cells crowd at the surface, where z is steep at large modulus"),
    ("P2 steps", "law's t_0.999/200 halved; CN", "a fixed fraction of each history"),
    ("verdict thresholds", "(a)-(e) in Results", "fixed before the run"),
]
print(f"{'quantity':<24} {'value':<52} why")
for q, v, w in CHOSEN:
    print(f"{q:<24} {v:<52} {w}")
print(f"\nFrom the paper: Figs. 1-2 sigma = {C['s_fig']:g}, F_p = {C['F_p']}, n = 3 and 1; criteria "
      f"{C['crit_kin']:g} and {C['crit_diff']:g}; Fig. 7 Z = exp({C['fig7_E']:g} t/(1 + {C['fig7_b']:g} t)), "
      f"Fig. 8 Z = 1 + {C['fig8_a']:g} t, sigma_i = {C['s_i']:g}, n = 1, F_p = {C['F_p']}")

# %% [markdown]
# ## The data
#
# No experimental data: Sohn's figures plot computed curves. Two datasets, each with a `data/*.meta.yaml` sidecar:
#
# - `sohn-1978-figs1-2.csv`: Sohn's Figs. 1 and 2 **digitised** at fixed times (solid "exact" curve and dashed law [37]),
#   used only for an overlay and one count. The dashed curve is a closed form, so its readings measure the reading error.
#   Sohn's exact curves come from a numerical method the paper cites from other papers but does not describe.
# - `check_values.csv`: values of the page's quantities at the test condition and the named points, computed by a script
#   of the build plan (numpy and scipy, no pymrm, no page code) from the equations above. The contract below asserts
#   `closed_form.py` and B3.2's grain law against every row before the first claim; the pymrm routes are then compared
#   with them (V4). No other page's dataset is loaded.

# %%
FIG = load_data("sohn-1978-figs1-2.csv", page=PAGE)
print(cite_data(load_meta("sohn-1978-figs1-2.csv", page=PAGE)))
print(FIG.groupby(["figure", "curve"]).size().to_string())
CHECK = load_data("check_values.csv", page=PAGE)
REF = dict(zip(CHECK.name, CHECK.value))
print(f"{len(CHECK)} check values; {cite_data(load_meta('check_values.csv', page=PAGE))}")

# %% [markdown]
# **The contract.** Every check value is reproduced by `closed_form.check_rows` (route A: shooting on D1 from the
# centre exposure; route B: the time march of [24]-[25] on Chebyshev points), and the grain row by B3.2's `G_of_xi`,
# before the first claim is registered.

# %%
T0 = time.time()
CF = cf.check_rows()
CF["R1_grain_eq17_x0p5_g0p5"] = float(B32.G_of_xi((1.0 - 0.5) ** (1.0 / 3.0), C["g_R1"]))
with contextlib.redirect_stdout(io.StringIO()):   # its own summary prints a round-off digit
    CHECK_DEV = assert_check_values(CF, page=PAGE)
print(f"check values: {len(CHECK_DEV)} of {len(CHECK)} reproduced within each row's rtol")
T_CONTRACT = time.time() - T0

# %% [markdown]
# ## PyMRM implementation
#
# **Route P1, the exposure BVP D1** (`model.Pellet`). $\nabla^{\ast 2} z = 2F_p\hat\sigma_N^2 W(z)$ on a stretched grid,
# `construct_grad` and `construct_div(nu = 2)` assembled once. The centre is a symmetry face
# (`{"a": 1, "b": 0, "d": 0}`: $dz/d\eta = 0$, outward normal); the surface is Dirichlet $z = t$, written with
# `shapes_d` and `d = 1` so the time enters as an external value multiplying a constant matrix (pitfall P5).
# `newton` with the analytic Jacobian, `scale` per unknown (the exposure spans many decades at large modulus, P7),
# bounds $z \ge 0$, and a warm start from the last solved time; every result's `success` is checked, a failed solve
# is retried along a geometric continuation in time and raises after twelve halvings. $X$ is read twice: the volume sum
# of $W$ with exact cell volumes, and the surface flux $F_p z'(1)/(2F_p\hat\sigma_N^2)$ from
# `compute_boundary_values` (pitfall P8). Each P1 number is the Richardson value of 400 and 800 cells at the order
# that V2 measures.
#
# **Route P2, Sohn's own march** (`model.March`). State $(z, \psi)$ per cell in a `BlockLayout`; per Crank-Nicolson
# step one `newton` solves $z - z_{old} - \Delta t[\tfrac12 Z\psi + \tfrac12 Z_{old}\psi_{old}] = 0$ and
# $-\nabla^{\ast 2}\psi + 2F_p\hat\sigma^2 Z W'(z)\psi = 0$, $\psi(1) = Y$ (again by `shapes_d`), with the 2 x 2 cell block
# from `construct_coefficient_matrix`. The law [42] is integrated by `solve_ivp` (DOP853, status checked). R5 numbers
# are the Richardson value of (200 cells, $\Delta t_0/4$) and (400 cells, $\Delta t_0/8$), both errors of order 2.
#
# **R1** uses B3.1's `Shell` unchanged (imported from its `model.py`), with $D_e$ from [6] and $k_m$ from [7].
#
# The parts below compute every claimed number; each takes the defects of the break table as arguments whose default
# is the correct model, so the check and its break row call one function.

# %%
NP = (400, 800)          # CHOSEN production pair of route P1
STRICT = True            # the baseline raises on a failed solve or a stop rule; break rows record nan instead


def guarded(f):
    """``f()``, or nan when it raises outside the baseline (a break row whose study cannot run)."""
    try:
        return f()
    except (RuntimeError, ValueError, NewtonBreakdown):
        if STRICT:
            raise
        return float("nan")


def rich(f):
    """Richardson value at order 2 of ``f(n)`` on the pair NP, and the raw value at NP[0]."""
    a, b = np.asarray(f(NP[0]), float), np.asarray(f(NP[1]), float)
    return b + (b - a) / 3.0, a


def put(o, name, f):
    """Store the Richardson value under ``name`` and the raw one under ``_raw:name``."""
    v = guarded(lambda: tuple(float(x) for x in rich(f)))
    o[name], o["_raw:" + name] = v if isinstance(v, tuple) else (v, v)


def gx(k, s, sign=1, **d):
    """M1 extreme (Richardson) and its time."""
    v = guarded(lambda: rich(lambda n: M.gap_extreme_P1(k, s, n, sign=sign, **d))[0])
    return (float(v[0]), float(v[1])) if np.ndim(v) else (v, v)


def part_r1(d6_half=True, read="face"):
    o = {}
    gaps = [abs(a / b - 1.0) for a, b in
            (M.shell_dtdX(B31.Shell, X, 1, half_in_sigma_s=d6_half, read=read) for X in C["X_R1"])]
    o["r1_slab_relgap"], o["_r1_slab_gaps"] = max(gaps), gaps
    o["R1_dtdX_F1_X0p5_sig1_Sh10"] = M.shell_dtdX(B31.Shell, 0.5, 1, half_in_sigma_s=d6_half, read=read)[0]
    inside = []
    for F in (2, 3):
        f = lambda n: M.shell_dtdX(B31.Shell, 0.5, F, n=n, half_in_sigma_s=d6_half, read=read)[0]
        put(o, f"R1_dtdX_F{F}_X0p5_sig1_Sh10", f)
        lad = observed_orders(f, (25, 50, 100, 200, 400))
        o[f"r1_order_finest_F{F}"] = lad["orders"][-1]
        o[f"_r1_orders_F{F}"] = lad["orders"]
        inside += [1.9 <= p <= 2.1 for p in lad["orders"]]
        sh, law = M.shell_dtdX(B31.Shell, 0.5, F, n=400, half_in_sigma_s=d6_half, read=read)
        o[f"r1_gap400_F{F}"] = abs(sh / law - 1.0)
    o["r1_orders_in_window"] = int(sum(inside))
    o["_r1_orders_total"] = len(inside)
    return o


def part_r2(modulus_factor=1.0, law_shape=None):
    o, d = {}, dict(modulus_factor=modulus_factor)
    for k in ("n1", "n3"):
        for t in (0.5, 1.0, 2.0):
            put(o, f"R2_Xexact_{k}_s1_t{lab(t)}", lambda n: M.Pellet(n, 1.0, k, **d).X(t))
            o[f"R2_Xlaw_{k}_s1_t{lab(t)}"] = float(cf.X_law(t, k, 1.0, shape=law_shape))
        put(o, f"R2_tcross_{k}_s1", lambda n: M.crossing_P1(k, 1.0, n, law_shape=law_shape, **d))
    put(o, "R2_Xexact_n1_F1_s1_t1", lambda n: M.Pellet(n, 1.0, "n1", F=1, **d).X(1.0))
    put(o, "R2_initial_rate_n1_s1", lambda n: M.Pellet(n, 1.0, "n1", **d).initial_rate())
    o["v1_initial_rate_gap"] = abs(o["R2_initial_rate_n1_s1"] - 3.0 * (math.sqrt(6) / math.tanh(math.sqrt(6)) - 1) / 6)
    o["v1_slab_gap"] = abs(o["R2_Xexact_n1_F1_s1_t1"] - REF["R2_Xexact_n1_F1_s1_t1"])
    for fig, k in ((1, "n3"), (2, "n1")):
        dash, solid = FIG[(FIG.figure == fig) & (FIG.curve == "law")], FIG[(FIG.figure == fig) & (FIG.curve == "exact")]
        err = max(abs(x - float(cf.X_law(t, k, 1.0, shape=law_shape))) for t, x in zip(dash.t_star_N, dash.X))
        ex = rich(lambda n: [M.Pellet(n, 1.0, k, **d).X(t) for t in solid.t_star_N])[0]
        ratio = np.abs(solid.X.to_numpy() - ex) / err
        o[f"r2_read_err_fig{fig}"] = err
        o[f"r2_count_fig{fig}"] = int(np.sum(ratio <= 1.0))
        o[f"r2_max_offset_fig{fig}"] = float(np.max(ratio))
        o[f"_r2_count_margin_fig{fig}"] = float(np.min(np.abs(ratio - 1.0)))
        o[f"_r2_total_fig{fig}"] = len(solid)
    return o


def part_r3_map(law_shape=None, length_scale="half"):
    o, d = {}, dict(law_shape=law_shape, length_scale=length_scale)
    for k in ("n1", "n3"):
        vals = []
        for s in SIGMAS:
            g, t = gx(k, s, **d)
            o[f"R3_dXmax_{k}_s{lab(s)}"] = g
            vals.append(g)
            if s in (1.0, 3.0):
                o[f"R3_t_at_dXmax_{k}_s{lab(s)}"] = t
        def peak():
            i = int(np.argmax(vals))           # grid scan, refined by the bounded maximisation below
            if i in (0, len(SIGMAS) - 1) or np.sum(np.diff(np.sign(np.diff(vals))) != 0) != 1:
                raise RuntimeError(f"dXmax not unimodal with an interior peak ({k})")
            r = cf.minimize_scalar(lambda ls: -gx(k, math.exp(ls), **d)[0],
                                   bounds=(math.log(SIGMAS[i - 1]), math.log(SIGMAS[i + 1])), method="bounded",
                                   options={"xatol": 1e-6})
            return math.exp(r.x)
        o[f"R3_peak_sigma_{k}"] = guarded(peak)
        o[f"R3_peak_dXmax_{k}"] = gx(k, o[f"R3_peak_sigma_{k}"], **d)[0] if np.isfinite(o[f"R3_peak_sigma_{k}"]) else math.nan
        o[f"R3_ratio_peak_to_s1_{k}"] = o[f"R3_peak_dXmax_{k}"] / o[f"R3_dXmax_{k}_s1"]
        o[f"R3_margin_s1p5_minus_s1_{k}"] = o[f"R3_dXmax_{k}_s1p5"] - o[f"R3_dXmax_{k}_s1"]
        o[f"r3_peak_minus_1p5_{k}"] = o[f"R3_peak_sigma_{k}"] - 1.5
        o[f"_map_{k}"] = vals
    return o


def part_r3_rest(law_shape=None, F=3):
    o = {}
    for k in ("n1", "n3"):
        for s in (1.0, 1.5, 2.0, 3.0):
            for X in (0.5, 0.9):
                def relt(n):
                    pel = M.Pellet(n, s, k, F=F)
                    roots = find_roots(lambda t: pel.X(t) - X, 1e-3, float(cf.t_law(0.999, k, s)), n_scan=24,
                                       log=True, xtol=1e-13)["roots"]
                    if len(roots) != 1:
                        raise RuntimeError(f"{len(roots)} roots of X = {X}")
                    return (float(cf.t_law(X, k, s, shape=law_shape)) - roots[0]) / roots[0]
                o[f"R3_relt_X{lab(X)}_{k}_s{lab(s)}"] = guarded(lambda: float(rich(relt)[0]))
    A = {(X, s): abs(o[f"R3_relt_X{lab(X)}_n3_s{lab(s)}"]) for X in (0.5, 0.9) for s in (1.0, 1.5, 2.0, 3.0)}
    o["r3_m2_gap_1p5_minus_1_n3"] = min(A[(X, 1.5)] - A[(X, 1.0)] for X in (0.5, 0.9))
    o["r3_m2_gap_1p5_over_rest_n3"] = min(A[(X, 1.5)] - max(A[(X, s)] for s in (1.0, 2.0, 3.0)) for X in (0.5, 0.9))
    mins = []
    for s in (0.7, 1.0, 1.5):
        o[f"R3_dXmin_n3_s{lab(s)}"] = gx("n3", s, sign=-1, law_shape=law_shape)[0]
        mins.append(o[f"R3_dXmin_n3_s{lab(s)}"])
    def peak():
        if STRICT and int(np.argmin(mins)) != 1:
            raise RuntimeError("dXmin peak not inside (0.7, 1.5)")
        r = cf.minimize_scalar(lambda ls: gx("n3", math.exp(ls), sign=-1, law_shape=law_shape)[0],
                               bounds=(math.log(0.7), math.log(1.5)), method="bounded", options={"xatol": 1e-6})
        return math.exp(r.x)
    o["R3_dXmin_peak_sigma_n3"] = guarded(peak)
    o["R3_dXmin_peak_value_n3"] = (gx("n3", o["R3_dXmin_peak_sigma_n3"], sign=-1, law_shape=law_shape)[0]
                                   if np.isfinite(o["R3_dXmin_peak_sigma_n3"]) else math.nan)
    for s in (1.0, 2.0, 3.0):
        o[f"R3_dXmax_grainFg3_s{lab(s)}"] = gx("grain", s, law_shape=law_shape)[0]
    return o


def part_r4(modulus_factor=1.0):
    o, dk, dd = {}, [], []
    for k, lb in (("n1", "n1"), ("n3", "n3"), ("grain", "grainFg3")):
        for which, s, nm, acc in (("kin", C["crit_kin"], f"R4_devkin_s0p3_{lb}", dk),
                                  ("diff", C["crit_diff"], f"R4_devdiff_s3_{lb}", dd)):
            put(o, nm, lambda n: M.departure_P1(k, s, which, n, modulus_factor=modulus_factor))
            acc.append(o[nm])
    o["R4_devkin_s0p3_shrinkcore"] = M.departure_core(C["crit_kin"], "kin", modulus_factor)
    o["R4_devdiff_s3_shrinkcore"] = M.departure_core(C["crit_diff"], "diff", modulus_factor)
    dk.append(o["R4_devkin_s0p3_shrinkcore"])
    dd.append(o["R4_devdiff_s3_shrinkcore"])
    o["R4_spread_kin_s0p3"], o["R4_spread_diff_s3"] = max(dk) / min(dk), max(dd) / min(dd)
    return o


CASES = ("fig7", "fig8", "ramp50", "ramp5000", "ramp100000")
LINEAR = CASES[1:]                       # the linear ramps, whose time error at X = 0.9 is claimed
DT0 = {c: M.law_history("n1", C["s_i"], Z=cf.Z_case(c), t_end=5.0, x_stop=0.999).t_events[0][0] / 200
       for c in CASES}                     # CHOSEN base step: the law's t_0.999 / 200 (no defect enters it)


def t_sigma3(case, length_scale="half"):
    """Time at which s_i sqrt(Z) reaches 3 (closed form in the printed ramps)."""
    Zt = (C["crit_diff"] / M._s_eff(C["s_i"], 3, length_scale)) ** 2
    if case == "fig8":
        return (Zt - 1.0) / C["fig8_a"]
    L = math.log(Zt)
    return L / (C["fig7_E"] - C["fig7_b"] * L)


def part_r5(modulus_factor=1.0, length_scale="half", cases=CASES, slow=None):
    """R5 by route P2. ``slow`` replaces the slow ramp factor (a defect of the constant)."""
    o, d, H = {}, dict(modulus_factor=modulus_factor, length_scale=length_scale), {}
    run = {c: c for c in cases}
    if slow is not None:
        run["ramp50"] = f"ramp{slow:g}"
    for case, zc in run.items():
        ts = t_sigma3(case, length_scale) if case in ("fig7", "fig8") else None
        a = M.ramp_P2(cf.Z_case(zc), C["s_i"], 200, DT0[zc] / 4, t_sigma3=ts, strict_roots=STRICT, **d)
        b = M.ramp_P2(cf.Z_case(zc), C["s_i"], 400, DT0[zc] / 8, t_sigma3=ts, strict_roots=STRICT, **d)
        H[case] = b["hist"]
        for key, nm in (("gap", "R5_dXmax_"), ("t_gap", "R5_t_at_dXmax_"), ("t999", "R5_t_X0p999_"),
                        ("relt90", "R5_relt_X0p9_"), ("relt30", "R5_relt_X0p3_"),
                        ("X_sigma3", "R5_Xexact_at_sigma3_")):
            if key in a:
                o[nm + case] = b[key] + (b[key] - a[key]) / 3.0
                o["_raw:" + nm + case] = b[key]
        if ts is not None:
            o[f"R5_t_sigma3_{case}"] = ts
    if {"ramp50", "fig8", "ramp5000"} <= set(cases):
        g = {c: abs(o["R5_dXmax_" + c]) for c in ("ramp50", "fig8", "ramp5000")}
        o["R5_margin_fast_ramp5000_minus_500"] = g["ramp5000"] - g["fig8"]
        o["R5_margin_slow_ramp500_minus_50"] = g["fig8"] - g["ramp50"]
    o["_hist"] = H
    return o


def part_r5y(Y_twice=False, theta=0.5, steps=(200, 400, 800)):
    """D2 shown: the march under Y = 1/(1 + t) to t = e^2 - 1 against the constant march at tau = 2."""
    tY = math.exp(C["tau_Y"]) - 1.0

    def gap(m):
        a = M.March(200, 1.0, "n1", Y=lambda t: 1.0 / (1.0 + t), theta=theta, Y_twice=Y_twice)
        b = M.March(200, 1.0, "n1", theta=theta)
        return a.run(tY / m, t_end=tY)[1][-1] - b.run(C["tau_Y"] / m, t_end=C["tau_Y"])[1][-1]
    lad = observed_orders(gap, steps)
    law = M.law_history("n1", 1.0, Y=lambda t: 1.0 / (1.0 + t), t_end=tY)
    return {"r5_Yvar_gap": abs(lad["values"][-1]), "r5_Yvar_order": lad["orders"][-1],
            "_r5_Yvar_ladder": lad["values"],
            "r5_law_Y_identity": abs(float(law.y[0, -1]) - float(cf.X_law(C["tau_Y"], "n1", 1.0)))}


V2_N = (50, 100, 200, 400, 800)


def part_v2(reaction_shift=0, local_richardson=False, flux_read="face"):
    o, comp, diffs = {}, [], []
    d = dict(reaction_shift=reaction_shift, flux_read=flux_read)

    def lr(q):
        return (lambda n: (4.0 * q(n) - q(n // 2)) / 3.0) if local_richardson else q

    def xq(s):
        def q(n):
            pel = M.Pellet(n, s, "n1", **d)
            z = pel.solve(1.0)
            comp.append(abs(pel.X_vol(z) - pel.X_flux(z, 1.0)) / pel.X_vol(z))
            return pel.X_vol(z)
        return q
    quants = {"X1_n1_s1": (xq(1.0), REF["R2_Xexact_n1_s1_t1"]),
              "X1_n1_s10": (xq(10.0), CF_X1_S10),
              "dXmax_n1_s3": (lambda n: M.gap_extreme_P1("n1", 3.0, n, **d)[0], REF["R3_dXmax_n1_s3"]),
              "dXmax_n3_s3": (lambda n: M.gap_extreme_P1("n3", 3.0, n, **d)[0], REF["R3_dXmax_n3_s3"])}
    for nm, (q, ref) in quants.items():
        lad = observed_orders(lr(q), V2_N)
        o[f"v2_order_lo_{nm}"], o[f"v2_order_hi_{nm}"] = min(lad["orders"]), max(lad["orders"])
        o[f"_v2_orders_{nm}"] = lad["orders"]
        v = lad["values"]
        o[f"v2_rich_gap_{nm}"] = abs(v[-1] + (v[-1] - v[-2]) / 3.0 - ref)
        diffs.append(abs(v[-1] - v[-2]))
    o["v2_companion"] = max(comp)
    o["v2_finest_diff_over_companion"] = min(diffs) / max(max(comp), 1e-300)
    return o


def part_v3(theta=0.5, local_richardson=False):
    o = {}

    def lr(q):
        return (lambda m: (4.0 * q(m) - q(m // 2)) / 3.0) if local_richardson else q
    for k in ("n1", "n3"):
        q = lambda m: M.March(200, 1.0, k, theta=theta).run(1.0 / m, t_end=1.0)[1][-1]
        lad = observed_orders(lr(q), (50, 100, 200, 400, 800))      # dt = 0.02 / 2^j
        o[f"v3_order_lo_X1_{k}"], o[f"v3_order_hi_X1_{k}"] = min(lad["orders"]), max(lad["orders"])
        o[f"_v3_orders_X1_{k}"] = lad["orders"]
        v = lad["values"]
        o[f"v3_vs_P1_{k}"] = abs(v[-1] + (v[-1] - v[-2]) / 3.0 - M.Pellet(200, 1.0, k).X(1.0))
    q = lambda m: abs(M.ramp_P2(cf.Z_case("fig8"), C["s_i"], 200, DT0["fig8"] * 200 / m, theta=theta)["gap"])
    lad = observed_orders(lr(q), (200, 400, 800, 1600, 3200))
    o["v3_order_lo_gap_fig8"], o["v3_order_hi_gap_fig8"] = min(lad["orders"]), max(lad["orders"])
    o["_v3_orders_gap_fig8"] = lad["orders"]
    return o


CF_X1_S10 = cf.X_exact(1.0, "n1", 10.0)    # second route for the one V2 quantity with no check row

# %% [markdown]
# ## Results

# %%
T0 = time.time()
R = {}
for part in (part_r1, part_r2, part_r3_map, part_r3_rest, part_r4, part_r5, part_r5y):
    R.update(part())
T_RESULTS = time.time() - T0

# %% [markdown]
# ### R1. The law against the nonporous shrinking core
#
# Verdict (a), fixed before the run: B3.1's pymrm shell (slab) equals [2] within 1e-12 relative at the five chosen
# conversions.

# %%
gG = max(abs(float(B32.G_of_xi((1 - x) ** (1 / 3), C["g_R1"])) - float(cf.g_F(x, 3) + C["g_R1"] / 6 * cf.p_F(x, 3)))
         for x in np.linspace(0.05, 0.95, 19))
claims.bound("r1_slab_relgap", R["r1_slab_relgap"], max=1e-10, basis="chosen",
             note="set after the planned 1e-12 window (verdict (a)) was missed: the measured round-off of the 400-cell solve is 3.0e-12")
for F in (1, 2, 3):
    claims.value(f"R1_dtdX_F{F}_X0p5_sig1_Sh10", R[f"R1_dtdX_F{F}_X0p5_sig1_Sh10"], rtol=0, atol=1e-10)
for F in (2, 3):
    claims.bound(f"r1_order_finest_F{F}", R[f"r1_order_finest_F{F}"], min=1.9, max=2.1, basis="theory")
    claims.bound(f"r1_gap400_F{F}", R[f"r1_gap400_F{F}"], max=1e-5, basis="chosen",
                 note="plan's window for the second-order shell at 400 cells")
claims.exact("r1_orders_in_window", R["r1_orders_in_window"], note="triples of 25-400 cells inside [1.9, 2.1], F = 2, 3")
claims.bound("r1_grain_G_identity", gG, max=1e-14, basis="identity", structural=True,
             note="B3.2 G_of_xi = Sohn [17] with sigma_g^2 = g/6: the same polynomial")
o2, o3 = R["_r1_orders_F2"], R["_r1_orders_F3"]
say("""**R1.** For the slab the shell and [2] agree to round-off, as they must (the ash profile is linear): the largest
relative gap of the five conversions is <<a:.1e>>, round-off. **Verdict (a) as fixed before the run (1e-12)
is missed** at round-off level: the window was set below the round-off of a 400-cell solve. For the cylinder and the sphere $dt^{\\ast}_s/dX$ at $X = 0.5$ is
<<f2:.10f>> and <<f3:.10f>> (Richardson), the 400-cell gap to [2] <<g2:.1e>> and <<g3:.1e>>, and the observed orders on
25 to 400 cells are <<o2>> and <<o3>>: <<cnt>> of <<tot>> triples lie in the window [1.9, 2.1] fixed before the run; the
coarsest triple of each misses it (pre-asymptotic, recorded as a miss), the finest gives <<p2:.3f>> and <<p3:.3f>>.
B3.2's grain law equals Sohn's [17] with $\\sigma_g^2 = g/6$ to <<gG:.1e>> (an identity, structural).""",
    a=R["r1_slab_relgap"], f2=R["R1_dtdX_F2_X0p5_sig1_Sh10"], f3=R["R1_dtdX_F3_X0p5_sig1_Sh10"],
    g2=R["r1_gap400_F2"], g3=R["r1_gap400_F3"], o2=", ".join(f"{p:.3f}" for p in o2), o3=", ".join(f"{p:.3f}" for p in o3),
    cnt=R["r1_orders_in_window"], tot=R["_r1_orders_total"], p2=o2[-1], p3=o3[-1], gG=gG)

# %% [markdown]
# ### R2. Figs. 1 and 2 compared

# %%
for k in ("n1", "n3"):
    for t in (0.5, 1.0, 2.0):
        claims.value(f"R2_Xexact_{k}_s1_t{lab(t)}", R[f"R2_Xexact_{k}_s1_t{lab(t)}"], rtol=0, atol=1e-7)
        claims.value(f"R2_Xlaw_{k}_s1_t{lab(t)}", R[f"R2_Xlaw_{k}_s1_t{lab(t)}"], rtol=0, atol=1e-7)
    claims.value(f"R2_tcross_{k}_s1", R[f"R2_tcross_{k}_s1"], rtol=0, atol=1e-7)
claims.value("R2_initial_rate_n1_s1", R["R2_initial_rate_n1_s1"], rtol=0, atol=1e-7)
for fig in (1, 2):
    claims.value(f"r2_read_err_fig{fig}", R[f"r2_read_err_fig{fig}"], rtol=0.01)
    claims.value(f"r2_max_offset_fig{fig}", R[f"r2_max_offset_fig{fig}"], rtol=0.01,
                 note="largest |solid - exact| over the reading error")
    claims.exact(f"r2_count_fig{fig}", R[f"r2_count_fig{fig}"], margin=R[f"_r2_count_margin_fig{fig}"], min_margin=0.01,
                 note="Sohn's solid points within the reading error measured on his dashed curve")

tt = np.linspace(0.0, 2.0, 81)
fig_, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (fig, k, n_) in zip(axs, ((1, "n3", 3), (2, "n1", 1))):
    pel = M.Pellet(400, 1.0, k)
    ax.plot(tt, [pel.X(t) if t > 0 else 0.0 for t in tt], "k-", label="exact (P1, 400 cells)")
    ax.plot(tt, cf.X_law(tt, k, 1.0), "C0--", label="law [37]")
    for curve, mk in (("exact", "ks"), ("law", "C0o")):
        dd = FIG[(FIG.figure == fig) & (FIG.curve == curve)]
        ax.plot(dd.t_star_N, dd.X, mk, mfc="none", label=f"Sohn Fig. {fig}, {'solid' if curve == 'exact' else 'dashed'} (digitised)")
    ax.set(title=f"n = {n_}, sigma = 1, sphere (Sohn Fig. {fig})", xlabel="t*_N")
axs[0].set_ylabel("X")
axs[1].legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.show()

say("""**R2.** At $\\hat\\sigma_N = 1$ the exact conversion at $t^{\\ast}_N$ = 0.5, 1, 2 is <<e1>> ($n = 1$) and <<e3>>
($n = 3$); the law gives <<l1>> and <<l3>>. The law runs ahead first and crosses below the exact curve at
$t^{\\ast}_N$ = <<c1:.6f>> ($n = 1$) and <<c3:.6f>> ($n = 3$), each the one root on (0.2, 5). The exact initial rate at
$n = 1$ is <<ir:.6f>>, the law's is 1 (D5). The reading error measured on Sohn's dashed curve is <<r1:.4f>> (Fig. 1)
and <<r2:.4f>> (Fig. 2); <<n1c>> of <<n1t>> solid points of Fig. 1 and <<n2c>> of <<n2t>> of Fig. 2 lie within it of
the page's exact curve. His exact curves sit up to <<m1:.2f>> (Fig. 1) and <<m2:.2f>> (Fig. 2) reading errors off the page's; his
numerical method is cited, not described, and the page draws no conclusion about it.""",
    e1=", ".join(f"{R[f'R2_Xexact_n1_s1_t{lab(t)}']:.6f}" for t in (0.5, 1.0, 2.0)),
    e3=", ".join(f"{R[f'R2_Xexact_n3_s1_t{lab(t)}']:.6f}" for t in (0.5, 1.0, 2.0)),
    l1=", ".join(f"{R[f'R2_Xlaw_n1_s1_t{lab(t)}']:.6f}" for t in (0.5, 1.0, 2.0)),
    l3=", ".join(f"{R[f'R2_Xlaw_n3_s1_t{lab(t)}']:.6f}" for t in (0.5, 1.0, 2.0)),
    c1=R["R2_tcross_n1_s1"], c3=R["R2_tcross_n3_s1"], ir=R["R2_initial_rate_n1_s1"],
    r1=R["r2_read_err_fig1"], r2=R["r2_read_err_fig2"], n1c=R["r2_count_fig1"], n1t=R["_r2_total_fig1"],
    n2c=R["r2_count_fig2"], n2t=R["_r2_total_fig2"],
    m1=R["r2_max_offset_fig1"], m2=R["r2_max_offset_fig2"])

# %% [markdown]
# ### R3. The error map: where the law errs most
#
# Verdicts fixed before the run: **(b)** Sohn's "largest" at $\hat\sigma_N = 1$ (p. 92, said of Fig. 1, $n = 3$)
# fails if $\Delta X_{max}(1.5) - \Delta X_{max}(1) > 0$; **(c)** the peak lies beyond 1.5 for both $n$.

# %%
for k in ("n1", "n3"):
    for s in SIGMAS:
        claims.value(f"R3_dXmax_{k}_s{lab(s)}", R[f"R3_dXmax_{k}_s{lab(s)}"], rtol=0, atol=1e-6)
    for s in (1.0, 3.0):
        claims.value(f"R3_t_at_dXmax_{k}_s{lab(s)}", R[f"R3_t_at_dXmax_{k}_s{lab(s)}"], rtol=1e-4)
    claims.value(f"R3_peak_sigma_{k}", R[f"R3_peak_sigma_{k}"], rtol=1e-4)
    claims.value(f"R3_peak_dXmax_{k}", R[f"R3_peak_dXmax_{k}"], rtol=0, atol=1e-6)
    claims.value(f"R3_ratio_peak_to_s1_{k}", R[f"R3_ratio_peak_to_s1_{k}"], rtol=1e-4)
    claims.bound(f"R3_margin_s1p5_minus_s1_{k}", R[f"R3_margin_s1p5_minus_s1_{k}"], min=0.0, basis="chosen",
                 note="verdict (b): Sohn's 'largest at sigma = 1' fails when this margin is positive")
    claims.bound(f"r3_peak_minus_1p5_{k}", R[f"r3_peak_minus_1p5_{k}"], min=0.0, basis="chosen",
                 note="verdict (c): the peak lies beyond sigma = 1.5")
    for s in (1.0, 1.5, 2.0, 3.0):
        for X in (0.5, 0.9):
            claims.value(f"R3_relt_X{lab(X)}_{k}_s{lab(s)}", R[f"R3_relt_X{lab(X)}_{k}_s{lab(s)}"], rtol=0, atol=1e-6)
claims.bound("r3_m2_gap_1p5_minus_1_n3", R["r3_m2_gap_1p5_minus_1_n3"], min=0.0, basis="chosen",
             note="|M2| at 1.5 minus |M2| at 1, n = 3, the smaller of the two conversions: positive when 1.5 is larger")
claims.bound("r3_m2_gap_1p5_over_rest_n3", R["r3_m2_gap_1p5_over_rest_n3"], min=0.0, basis="chosen",
             note="|M2| at 1.5 minus the largest |M2| at the other printed moduli, n = 3, the smaller over the two conversions")
for s in (0.7, 1.0, 1.5):
    claims.value(f"R3_dXmin_n3_s{lab(s)}", R[f"R3_dXmin_n3_s{lab(s)}"], rtol=0, atol=1e-6)
claims.value("R3_dXmin_peak_sigma_n3", R["R3_dXmin_peak_sigma_n3"], rtol=1e-4)
claims.value("R3_dXmin_peak_value_n3", R["R3_dXmin_peak_value_n3"], rtol=0, atol=1e-6)
for s in (1.0, 2.0, 3.0):
    claims.value(f"R3_dXmax_grainFg3_s{lab(s)}", R[f"R3_dXmax_grainFg3_s{lab(s)}"], rtol=0, atol=1e-6)

# the numbers of the opening statement and of the page description
for k, peak_, at_, one_ in (("n1", "0.092", "2.97", "0.043"), ("n3", "0.083", "2.45", "0.056")):
    claims.says(peak_, f"R3_peak_dXmax_{k}")
    claims.says(at_, f"R3_peak_sigma_{k}")
    claims.says(one_, f"R3_dXmax_{k}_s1")

fig_, ax = plt.subplots(figsize=(6.4, 4))
for k, c_ in (("n1", "C0"), ("n3", "C1")):
    ax.semilogx(SIGMAS, R[f"_map_{k}"], "o-", color=c_, label=f"Erofeev n = {k[1]}")
    ax.plot(R[f"R3_peak_sigma_{k}"], R[f"R3_peak_dXmax_{k}"], "*", ms=12, color=c_)
ax.plot((1.0, 2.0, 3.0), [R[f"R3_dXmax_grainFg3_s{lab(s)}"] for s in (1.0, 2.0, 3.0)], "s", color="C2",
        label="grain, F_g = 3")
for x_, ls_ in ((C["crit_kin"], ":"), (C["crit_diff"], ":"), (1.0, "--")):
    ax.axvline(x_, color="grey", ls=ls_, lw=1)
ax.set(xlabel="sigma-hat_N (log)", ylabel="max over t of X_law - X_exact",
       title="Law error against modulus (sphere); dotted: Sohn's criteria, dashed: Sohn's sigma = 1")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

say("""**R3.** The law's largest ahead-gap (M1) at $\\hat\\sigma_N = 1$ is <<a1:.4f>> ($n = 1$) and <<a3:.4f>>
($n = 3$). It is not largest there: it peaks at $\\hat\\sigma_N$ = <<s1:.3f>> with <<p1:.4f>> ($n = 1$) and at
<<s3:.3f>> with <<p3:.4f>> ($n = 3$), <<q1:.2f>> and <<q3:.2f>> times the value at 1, near the lower edge of Sohn's
diffusion-control regime ($\\hat\\sigma_N > 3$). **Verdict (b): FAILS** for the paragraph's $n = 3$, margin
$\\Delta X_{max}(1.5) - \\Delta X_{max}(1)$ = <<m3:.4f>> (<<m1:.4f>> for $n = 1$). **Verdict (c): holds**, the peaks lie
<<c1:.2f>> and <<c3:.2f>> beyond 1.5. The relative time error M2 (printed below) is also larger in magnitude at 1.5 than at 1 for $n = 3$ at both conversions
(by <<w1:.4f>>), and on the printed moduli it is largest at 1.5, not near 3 (by at least <<w2:.4f>> over the
next): for $n = 3$ M2 is largest at 1.5 among the moduli 1, 1.5, 2, 3, and the peak near the diffusion-control edge belongs to the law-ahead gap M1. The one reading where Sohn
is nearly right is the late underprediction for $n = 3$: its most negative value over 0.7 to 1.5 peaks at $\\hat\\sigma_N$ =
<<sm:.4f>> (<<vm:.4f>>). The grain model ($F_g = 3$) has the same shape: <<g1:.4f>>, <<g2:.4f>>, <<g3:.4f>> at
$\\hat\\sigma_N$ = 1, 2, 3. Why (D5): at low conversion the law's diffusion time grows with $X^2$ and the exact delay about with $X$, so the law runs ahead early; at $\\hat\\sigma_N = 1$ it falls behind late (R2).""",
    a1=R["R3_dXmax_n1_s1"], a3=R["R3_dXmax_n3_s1"], s1=R["R3_peak_sigma_n1"], p1=R["R3_peak_dXmax_n1"],
    s3=R["R3_peak_sigma_n3"], p3=R["R3_peak_dXmax_n3"], q1=R["R3_ratio_peak_to_s1_n1"], q3=R["R3_ratio_peak_to_s1_n3"],
    m3=R["R3_margin_s1p5_minus_s1_n3"], m1=R["R3_margin_s1p5_minus_s1_n1"], c1=R["r3_peak_minus_1p5_n1"],
    c3=R["r3_peak_minus_1p5_n3"], w1=R["r3_m2_gap_1p5_minus_1_n3"], w2=R["r3_m2_gap_1p5_over_rest_n3"],
    sm=R["R3_dXmin_peak_sigma_n3"], vm=R["R3_dXmin_peak_value_n3"], g1=R["R3_dXmax_grainFg3_s1"],
    g2=R["R3_dXmax_grainFg3_s2"], g3=R["R3_dXmax_grainFg3_s3"])
print("M2 = (t_law - t_exact)/t_exact")
print(f"{'':>8}" + "".join(f"{f'X = {X:g}, n = {k[1]}':>18}" for k in ("n1", "n3") for X in (0.5, 0.9)))
for s_ in (1.0, 1.5, 2.0, 3.0):
    print(f"s = {s_:<4g}" + "".join(f"{R[f'R3_relt_X{lab(X)}_{k}_s{lab(s_)}']:18.4f}" for k in ("n1", "n3") for X in (0.5, 0.9)))

# %% [markdown]
# ### R4. The regime criteria
#
# Sohn expects the kinetic regime below 0.3 and the diffusion regime above 3 (p. 92) and reads the same from his
# Figs. 3-6 (p. 93). "Approached" has no tolerance in the paper, so the page reports the departure from each asymptote
# at the threshold for four systems, to compare with his statement that the criteria are the same for all of them (p. 93).

# %%
KL = (("n1", "Erofeev n = 1"), ("n3", "Erofeev n = 3"), ("grainFg3", "grain F_g = 3"), ("shrinkcore", "nonporous core [2]"))
for lb, _ in KL:
    claims.value(f"R4_devkin_s0p3_{lb}", R[f"R4_devkin_s0p3_{lb}"], rtol=0, atol=1e-6)
    claims.value(f"R4_devdiff_s3_{lb}", R[f"R4_devdiff_s3_{lb}"], rtol=0, atol=1e-6)
claims.value("R4_spread_kin_s0p3", R["R4_spread_kin_s0p3"], rtol=1e-4)
claims.value("R4_spread_diff_s3", R["R4_spread_diff_s3"], rtol=1e-4)
print(f"{'kinetics':<22} {'max|X - kinetic| at 0.3':>24} {'max|X - diffusion| at 3':>24}")
for lb, name in KL:
    print(f"{name:<22} {R[f'R4_devkin_s0p3_{lb}']:24.6f} {R[f'R4_devdiff_s3_{lb}']:24.6f}")
say("""**R4.** At the kinetic threshold the departures span a factor <<sk:.2f>>. At $\\hat\\sigma_N = 3$ the Erofeev kinetics $n = 1$ and $n = 3$ are still <<d1:.3f>> and <<d3:.3f>> in
$X$ from the diffusion asymptote, the nonporous core <<dc:.3f>>. Sohn writes that the asymptote is approached above 3 and that
the criteria are "numerically identical" to those of the grain and shrinking-core models (p. 93); his Figs. 4 and 6 show the
$\\hat\\sigma_N = 3$ curves off the asymptote. In $X$ the same threshold leaves a departure that differs by a factor
<<sd:.1f>> between the four systems of the table.""", sk=R["R4_spread_kin_s0p3"], sd=R["R4_spread_diff_s3"], d1=R["R4_devdiff_s3_n1"],
    d3=R["R4_devdiff_s3_n3"], dc=R["R4_devdiff_s3_shrinkcore"])

# %% [markdown]
# ### R5. Varying bulk conditions
#
# Verdicts fixed before the run: **(d)** Sohn's expectation of better agreement for a faster change (p. 95), tested on
# Fig. 8's linear rate-constant ramp only, fails if $|gap|$ at the ramp factor 5000 exceeds that of Fig. 8's 500; it holds on the slow side if $|gap|$ at 50 is below
# that of 500. **(e)** The march under $Y = 1/(1 + t)$ equals the constant march at equal $\tau$ within the time
# error, at order 2 (D2).

# %%
for case in CASES:
    for nm in ("R5_dXmax_", "R5_t_at_dXmax_", "R5_t_X0p999_"):
        claims.value(nm + case, R[nm + case], rtol=0, atol=1e-5)
for case in LINEAR:
    claims.value("R5_relt_X0p9_" + case, R["R5_relt_X0p9_" + case], rtol=0, atol=1e-5,
                 note="the law's relative time error (t_law - t_exact)/t_exact at X = 0.9")
for case in ("fig8", "ramp100000"):
    claims.value("R5_relt_X0p3_" + case, R["R5_relt_X0p3_" + case], rtol=0, atol=1e-5,
                 note="the law's relative time error (t_law - t_exact)/t_exact at X = 0.3")
for case in ("fig7", "fig8"):
    claims.value(f"R5_t_sigma3_{case}", R[f"R5_t_sigma3_{case}"], rtol=1e-6)
    claims.value(f"R5_Xexact_at_sigma3_{case}", R[f"R5_Xexact_at_sigma3_{case}"], rtol=0, atol=1e-5)
claims.bound("R5_margin_fast_ramp5000_minus_500", R["R5_margin_fast_ramp5000_minus_500"], min=0.0, basis="chosen",
             note="verdict (d), fast side: Sohn's expectation fails when this margin is positive")
claims.bound("R5_margin_slow_ramp500_minus_50", R["R5_margin_slow_ramp500_minus_50"], min=0.0, basis="chosen",
             note="verdict (d), slow side: the expectation holds when this margin is positive")
claims.bound("r5_Yvar_gap", R["r5_Yvar_gap"], max=1e-6, basis="chosen", note="verdict (e): equal within the time error")
claims.bound("r5_Yvar_order", R["r5_Yvar_order"], min=1.9, max=2.1, basis="theory")
claims.bound("r5_law_Y_identity", R["r5_law_Y_identity"], max=1e-9, basis="identity", structural=True,
             note="D2: [42] with Z = 1 is [39] in tau; the gap is the integrator tolerance")

fig_, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, case, ttl in ((axs[0], "fig8", f"Fig. 8: Z = 1 + {C['fig8_a']:g} t"),
                      (axs[1], "ramp5000", f"CHOSEN: Z = 1 + {C['ramp_fast']:g} t")):
    t_, X_, L_ = R["_hist"][case]
    ax.plot(t_, X_, "k-", label="exact (P2, 400 cells)")
    ax.plot(t_, L_, "C0--", label="law [42]")
    ax.axvline(R["R5_t_X0p999_" + case], color="grey", ls=":", lw=1)
    ax.set(title=f"{ttl}, sigma_i = {C['s_i']:g}, n = 1", xlabel="t*_Ni", xlim=(0, 1.15 * R["R5_t_X0p999_" + case]))
axs[0].set_ylabel("X")
axs[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

lad = R["_r5_Yvar_ladder"]
say("""**R5.** Under Fig. 7's and Fig. 8's rate-constant histories the largest gap over $(0, t_{0.999}]$ is
<<g7:.4f>> and <<g8:.4f>>, late and with the law behind. At the time $\\hat\\sigma_N$ reaches 3, $t^{\\ast}_{Ni}$ =
<<ts7:.6f>> and <<ts8:.6f>>, the exact conversion is <<x7:.4f>> and <<x8:.4f>> (Sohn: "$X \\approx 0.99$";
reported, no verdict). With the ramp factor <<rs:g>> the gap is <<g50:.4f>>, with <<rf:g>> it is <<g5k:+.4f>>, the law
now ahead. **Verdict (d): at the factor 5000 the fast side FAILS** (margin <<mf:.4f>>), **the slow side holds** (margin <<ms:.4f>>).
On a much faster ramp the answer depends on the reading and on the conversion. With the factor <<rx:g>> the gap is <<g1e5:+.4f>>, still larger in magnitude than on Fig. 8's
ramp, but the law's relative time error at $X = 0.9$ is <<tx:.3f>>, against <<t8:.3f>> on Fig. 8's ramp and <<tf:.3f>> at <<rf:g>>: at this
conversion Sohn's expectation fails for the ramp ten times faster and holds for the fastest one. At $X = 0.3$ it fails for the fastest one too: <<t3x:+.3f>> against <<t38:+.3f>> on Fig. 8's ramp.
**Verdict (e) holds:** the march under $Y = 1/(1 + t)$ at $t = e^2 - 1$ and the constant march at $\\tau = 2$ differ by
<<l0:.2e>>, <<l1:.2e>>, <<l2:.2e>> on 200, 400, 800 steps, order <<yo:.3f>>; the law under $Y$ equals the law at
$\\tau$ to <<li:.1e>>.""",
    g7=R["R5_dXmax_fig7"], g8=R["R5_dXmax_fig8"], ts7=R["R5_t_sigma3_fig7"], ts8=R["R5_t_sigma3_fig8"],
    x7=R["R5_Xexact_at_sigma3_fig7"], x8=R["R5_Xexact_at_sigma3_fig8"], rs=C["ramp_slow"], rf=C["ramp_fast"],
    g50=R["R5_dXmax_ramp50"], g5k=R["R5_dXmax_ramp5000"],
    rx=C["ramp_fastest"], g1e5=R["R5_dXmax_ramp100000"], tx=R["R5_relt_X0p9_ramp100000"], t8=R["R5_relt_X0p9_fig8"],
    tf=R["R5_relt_X0p9_ramp5000"], t3x=R["R5_relt_X0p3_ramp100000"], t38=R["R5_relt_X0p3_fig8"], mf=R["R5_margin_fast_ramp5000_minus_500"],
    ms=R["R5_margin_slow_ramp500_minus_50"], l0=lad[0], l1=lad[1], l2=lad[2], yo=R["r5_Yvar_order"],
    li=R["r5_law_Y_identity"])

# %% [markdown]
# ## Validation
#
# **V1** analytical: R1 above; P1's initial rate against D5 and P1's slab ($F_p = 1$) against the slab check value.
# **V2** grid ladder of P1, 50 to 800 cells (every cell halved): orders in [1.9, 2.1], the Richardson value of 400 and
# 800 cells within 1e-7 of the check value, and the round-off companion $|X_{vol} - X_{flux}|/X$ at most 1e-11 at every
# level and at least 1e3 times below the finest difference. **V3** time ladder of P2 (200 cells): Crank-Nicolson step
# halved four times, orders in [1.9, 2.1]; the Richardson value at constant $k$ within 1e-7 of P1 on the same grid
# (exact in time). **V4** the page's values against the check values: P1 Richardson within 1e-7, raw 400 cells within
# 5e-6; P2 raw within 1e-5, Richardson within 1e-7; the locations of extrema within 1e-4 relative.

# %%
T0 = time.time()
R.update(part_v2())
R.update(part_v3())
T_VALID = time.time() - T0


def mx(it):
    """Largest finite value (a break row may leave nan)."""
    return float(np.nanmax(list(it)))


def v4(o):
    """V4 from a part's output: the worst deviations from the check values, by class."""
    loc = ("peak_sigma", "t_at_dXmax", "dXmin_peak_sigma")
    p2 = [k for k in o if k.startswith(("R5_dXmax_", "R5_t_X0p999_", "R5_Xexact_at_sigma3_")) and k in REF]
    p1 = [k for k in o if k.startswith(("R2_Xexact", "R2_tcross", "R2_initial", "R3_", "R4_")) and k in REF
          and not any(x in k for x in loc)]
    out = {}
    if p1:
        out["v4_p1_rich_maxdev"] = mx(abs(o[k] - REF[k]) for k in p1)
        raw = [k for k in p1 if "_raw:" + k in o]
        if raw:
            out["v4_p1_raw_maxdev"] = mx(abs(o["_raw:" + k] - REF[k]) for k in raw)
            out["_v4_p1_raw_worst"] = max(raw, key=lambda k: abs(o["_raw:" + k] - REF[k]))
    if p2:
        out["v4_p2_rich_maxdev"] = mx(abs(o[k] - REF[k]) for k in p2)
        out["v4_p2_raw_maxdev"] = mx(abs(o["_raw:" + k] - REF[k]) for k in p2 if "_raw:" + k in o)
    lk = [k for k in o if any(x in k for x in loc) and k in REF] + [k for k in o if k.startswith("R5_t_at") and k in REF]
    if lk:
        out["v4_location_maxrel"] = mx(abs(o[k] / REF[k] - 1.0) for k in lk)
    return out


R.update(v4(R))
claims.bound("v1_initial_rate_gap", R["v1_initial_rate_gap"], max=1e-7, basis="chosen", note="V1 window")
claims.bound("v1_slab_gap", R["v1_slab_gap"], max=1e-7, basis="chosen", note="V1 window, slab check value (D4 route)")
for nm in ("X1_n1_s1", "X1_n1_s10", "dXmax_n1_s3", "dXmax_n3_s3"):
    claims.bound(f"v2_order_lo_{nm}", R[f"v2_order_lo_{nm}"], min=1.9, max=2.1, basis="theory")
    claims.bound(f"v2_order_hi_{nm}", R[f"v2_order_hi_{nm}"], min=1.9, max=2.1, basis="theory")
    claims.bound(f"v2_rich_gap_{nm}", R[f"v2_rich_gap_{nm}"], max=1e-7, basis="chosen", note="V2 window")
claims.bound("v2_companion", R["v2_companion"], max=1e-11, basis="identity",
             note="telescoping sum of the finite-volume divergence: the newton residual")
claims.bound("v2_finest_diff_over_companion", R["v2_finest_diff_over_companion"], min=1e3, basis="theory",
             note="orders fitted to differences far above round-off")
for nm in ("X1_n1", "X1_n3", "gap_fig8"):
    claims.bound(f"v3_order_lo_{nm}", R[f"v3_order_lo_{nm}"], min=1.9, max=2.1, basis="theory")
    claims.bound(f"v3_order_hi_{nm}", R[f"v3_order_hi_{nm}"], min=1.9, max=2.1, basis="theory")
for k in ("n1", "n3"):
    claims.bound(f"v3_vs_P1_{k}", R[f"v3_vs_P1_{k}"], max=1e-7, basis="chosen", note="V3 window")
V4W = dict(v4_p1_rich_maxdev=1e-7, v4_p1_raw_maxdev=5e-6, v4_p2_rich_maxdev=1e-7, v4_p2_raw_maxdev=1e-5,
           v4_location_maxrel=1e-4)
for nm, w in V4W.items():
    if R[nm] <= w:
        claims.bound(nm, R[nm], max=w, basis="chosen", note="V4 window, fixed before the run")
    else:                                  # a missed window is recorded as a measured value, never re-windowed
        claims.value(nm, R[nm], rtol=0.05, note=f"V4 window {w:g} missed")

print(f"{'ladder':<18} orders")
for nm in ("X1_n1_s1", "X1_n1_s10", "dXmax_n1_s3", "dXmax_n3_s3"):
    print(f"V2 {nm:<15} " + ", ".join(f"{p:.4f}" for p in R[f"_v2_orders_{nm}"]))
for nm in ("X1_n1", "X1_n3", "gap_fig8"):
    print(f"V3 {nm:<15} " + ", ".join(f"{p:.4f}" for p in R[f"_v3_orders_{nm}"]))
say("""**V1.** P1's initial rate differs from D5, and P1's slab from the slab check value, by at most 1e-7 (here <<a:.1e>>
and <<b:.1e>>).
**V2.** Every order of the four P1 ladders lies in [<<lo:.3f>>, <<hi:.3f>>]; the Richardson values are within
<<rg:.1e>> of the reference; the round-off companion is at most 1e-11 (here <<cp:.1e>>), <<cr:.1e>> times below the
finest difference. **V3.** The P2 time orders lie in [<<tlo:.3f>>, <<thi:.3f>>]; the Richardson value at constant $k$
is within 1e-7 of P1 (here <<tv:.1e>>). **V4.** P1 Richardson values are within <<p1:.1e>> of the check values (raw 400 cells
<<p1r:.1e>>, worst at `<<p1w>>`), P2 within <<p2:.1e>> (raw <<p2r:.1e>>), locations of extrema within <<lr:.1e>>
relative. Windows missed (recorded, not widened): <<miss>>.
The smallest verdict margin on the page is <<vmin:.4f>> (verdict (d)), against a worst raw 400-cell deviation of <<rawmax:.1e>>
from the check values. The factor 100000 and the time errors on the ramps (at $X$ = 0.9 and 0.3) have no check value; they rest on the march alone.""",
    a=R["v1_initial_rate_gap"], b=R["v1_slab_gap"],
    lo=min(R[f"v2_order_lo_{n}"] for n in ("X1_n1_s1", "X1_n1_s10", "dXmax_n1_s3", "dXmax_n3_s3")),
    hi=max(R[f"v2_order_hi_{n}"] for n in ("X1_n1_s1", "X1_n1_s10", "dXmax_n1_s3", "dXmax_n3_s3")),
    rg=max(R[f"v2_rich_gap_{n}"] for n in ("X1_n1_s1", "X1_n1_s10", "dXmax_n1_s3", "dXmax_n3_s3")),
    cp=R["v2_companion"], cr=R["v2_finest_diff_over_companion"],
    tlo=min(R[f"v3_order_lo_{n}"] for n in ("X1_n1", "X1_n3", "gap_fig8")),
    thi=max(R[f"v3_order_hi_{n}"] for n in ("X1_n1", "X1_n3", "gap_fig8")),
    tv=max(R["v3_vs_P1_n1"], R["v3_vs_P1_n3"]), p1=R["v4_p1_rich_maxdev"], p1r=R["v4_p1_raw_maxdev"], p1w=R["_v4_p1_raw_worst"],
    miss=", ".join(f"{k} ({R[k]:.1e} against {w:g})" for k, w in V4W.items() if R[k] > w) or "none",
    p2=R["v4_p2_rich_maxdev"], p2r=R["v4_p2_raw_maxdev"], lr=R["v4_location_maxrel"],
    vmin=min(R["R5_margin_fast_ramp5000_minus_500"], R["R5_margin_slow_ramp500_minus_50"], R["R3_margin_s1p5_minus_s1_n3"]),
    rawmax=max(R["v4_p1_raw_maxdev"], R["v4_p2_raw_maxdev"]))

# %% [markdown]
# ### The break table
#
# Every non-structural claim has a row: a defect injected through an argument of the part that computes it. A row's
# label names the call. Finite values only are recorded; a part that raises records nothing for its claims.

# %%
DEFECTS = [
    ("D_e from [6] without its 1/2", [(part_r1, dict(d6_half=False))]),
    ("core gradient from the first two cells (P8)", [(part_r1, dict(read="cell"))]),
    ("2 F_p s^2 -> F_p s^2 in [24]", [(part_r2, dict(modulus_factor=0.5)), (part_r4, dict(modulus_factor=0.5)),
                                      (part_r5, dict(modulus_factor=0.5))]),
    ("pellet shape factor F_p = 2 in place of 3 in the M2 scan", [(part_r3_rest, dict(F=2))]),
    ("slab p_1 in place of p_3 in the law [37]", [(part_r2, dict(law_shape=1)), (part_r3_map, dict(law_shape=1)),
                                                  (part_r3_rest, dict(law_shape=1))]),
    ("F_p V_p/A_p in place of V_p/A_p in [28]", [(part_r3_map, dict(length_scale="radius")),
                                                 (part_r5, dict(length_scale="radius"))]),
    (f"slow ramp factor typed as {C['ramp_fast']:g}", [(part_r5, dict(slow=C["ramp_fast"], cases=("ramp50", "fig8", "ramp5000")))]),
    ("Y on the boundary and on the kinetics", [(part_r5y, dict(Y_twice=True))]),
    ("W at the outer neighbour cell", [(part_v2, dict(reaction_shift=1))]),
    ("Richardson at every level of the P1 ladder", [(part_v2, dict(local_richardson=True))]),
    ("surface flux from the last two cells (P8)", [(part_v2, dict(flux_read="cell"))]),
    ("theta = 0.55 in the march", [(part_v3, dict(theta=0.55)), (part_r5y, dict(theta=0.55))]),
    ("Richardson at every level of the P2 ladder", [(part_v3, dict(local_richardson=True))]),
]
claims.define_rows([lab_ for lab_, _ in DEFECTS])
STRICT = False
BREAK, CRASH = [], {}
T0 = time.time()
for lab_, parts in DEFECTS:
    Mb = {}
    for fn, kw in parts:
        try:
            with np.errstate(all="ignore"):
                Mb.update(fn(**kw))
        except (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, ZeroDivisionError) as e_:
            CRASH.setdefault(lab_, []).append(f"{fn.__name__}: {type(e_).__name__}: {str(e_)[:70]}")
    Mb.update(v4(Mb))
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or not np.isfinite(float(x_)):
            continue
        BREAK.append((lab_, name, claims.breaks(lab_, name, x_)))
T_BREAK = time.time() - T0

by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<48} {'recorded':>8} {'failed':>7}")
for r_, _ in DEFECTS:
    print(f"{r_:<48} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  part raised in row '{r_}': {m_}")
caught = {m_ for _, m_, c_ in BREAK if c_}
open_ = sorted(k_ for k_ in claims.metrics if k_ not in caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(caught)} of {len(claims.metrics)} claims failed by at least one row; open: {', '.join(open_) or 'none'}")
RUNTIME = dict(contract=T_CONTRACT, results=T_RESULTS, validation=T_VALID, breaks=T_BREAK, total=time.time() - T_START)

# %% [markdown]
# ## What pymrm adds
#
# pymrm solves the exact pellet two ways on this page: the exposure BVP D1 by `construct_grad`, `construct_div`
# (spherical, `nu = 2`), `shapes_d` for the moving surface value and `newton`, with the conversion read on the face by
# `compute_boundary_values`; and Sohn's own march of [24]-[25] by one `newton` per Crank-Nicolson step on a
# `BlockLayout` state with `construct_coefficient_matrix` for the cell blocks. It also supplies B3.1's `Shell` for the
# nonporous check, `find_roots` for the crossings and the time of $X = 0.999$, and `observed_orders` for the ladders.
# It adds no capability that scipy lacks: the check values come from shooting with `solve_ivp` and from Chebyshev
# collocation. What the page adds to the paper is the measurement: a number for the law's error at nine moduli from 0.3 to 10 and at its peak, the
# place where it peaks, and two of Sohn's statements tested against those numbers.

# %% [markdown]
# ## Reuse
#
# - **Another solid kinetics:** add $f$ and $f'$ to `closed_form.f_kin` and `df_kin` (the law), $W = f^{-1}$ and its first
#   derivative to `closed_form.W` and `dW` (the pellet), and the second derivative to `model.d2W` (the march). All five are
#   needed for the whole comparison, and the shooting check route also needs an entry in `closed_form.Z_MAX`
#   (indexed by name, `KeyError` when missing); each function raises a `ValueError` for a name it does not know. D1 holds for any $f$ as
#   long as the gas kinetics are first order and $D_e$ and $k$ are constant.
# - **Another shape:** `F=1` is the slab, `F=2` the long cylinder and `F=3` (the default) the sphere. Give `F` to the pellet
#   and to the law: `Pellet(400, s, kin, F=1)` (400 cells; `kin` is "n1", "n3" or "grain"; `March` and `ramp_P2` take only "n1" and "n3") and `closed_form.X_law(t, kin, s, F=1)`. `gap_extreme_P1`, `crossing_P1`,
#   `departure_P1` and `ramp_P2` pass one `F` on to both. R2 to R5 are for the sphere.
# - **Varying conditions:** `March(..., Z=..., Y=...)` takes your own histories, and `law_history` gives the law under the
#   same ones. $Z$ and $Y$ are ratios to the values at $t = 0$, so both start at 1; a march stops with an error
#   when $Y$ or $Z$ starts at zero. It can also stop when $Y$ rises again later from zero or nearly zero. `law_history`
#   needs $Z > 0$ at all times (a zero gives a `ZeroDivisionError`, or only a warning when `Z` returns a NumPy number). A varying concentration alone needs no march: use `Pellet` at $\tau = \int Y\,dt$ (D2).
# - **Not covered:** the conversion gap at a finite $Sh^{\ast}$ (D1 gives the time), a non-isothermal pellet, a varying $D_e$, gas kinetics other than first order,
#   check values for temperature histories other than Fig. 7's and the linear family.
# - Related: `B3.1` (nonporous limit, `Shell`), `B3.2` (grain law [17]), `B3.3`, `B1.1` (effectiveness factor in D5),
#   `B1.2` (the $V_p/A_p$ length scale).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

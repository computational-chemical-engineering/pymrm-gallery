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
# title: "Luo and Svendsen (1996): a breakage kernel with its daughter distribution built in"
# description: "The breakage rate of drops and bubbles in isotropic turbulence, rebuilt from the paper: the printed equations closely redraw its daughter distributions, the rates drawn in Fig. 5 average about twice Eq. 28 at the digitised points from 4 mm up, and the lower eddy size, left open, affects the rate of small bubbles and the bubble count in the example balance."
# categories: [sec:J, struct:S11, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Luo and Svendsen (1996): a breakage kernel with its daughter distribution built in
#
# **Catalog ID:** `J2.8` · **Structures:** `S11` · **Tier:** T1
#
# Luo and Svendsen derive the rate at which a drop or bubble breaks into any pair of daughters from the
# statistics of the eddies that hit it. The daughter size distribution then follows from the rate. The paper
# states that the breakage-rate models it cites depend on a predefined daughter particle size distribution (p. 1230). This page rebuilds the kernel from the printed equations, writes its
# eddy integral in incomplete gamma functions, tests the paper's statements on its own seven figures
# (digitised), and puts the kernel in a breakage-only population balance (the page's own case).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J2.8-luo-svendsen-breakage-kernel"  # equals the page directory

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
# Imports. pymrm (in model.py): newton, checks.check_jacobian, checks.observed_orders and
# checks.find_roots. numpy and scipy: the kernel, its quadratures and the fixed pivot.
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
# A population balance for a dispersion needs two breakage functions: how often a particle of volume $v$
# breaks, and what it breaks into. The paper states that the rate models it cites take the second one as a predefined
# distribution (p. 1230), as in `J2.7`, although it also names Nambiar (1992) for a method that predicts the daughter
# sizes, with zero probability for equal halves (p. 1226). Luo and Svendsen compute both from one picture:
# eddies of the inertial subrange bombard the particle, and an eddy breaks it when its kinetic energy
# exceeds the surface energy that the new area costs. A split into very unequal parts creates little new
# area, so it needs little energy and is the most frequent.
#
# The abstract makes two claims that this page tests: the model "contains no unknown or adjustable
# parameters", and "The daughter particle size distribution is a result and can be calculated directly
# from the model" (p. 1225).

# %% [markdown]
# ## The published model
#
# **Fraction and surface (Eqs. 9, 21, 22).** A particle of diameter $d$ breaks into two parts with volume
# fractions $f$ and $1-f$, $0 < f < 1$. The surface energy rises by $c_f \pi d^2 \sigma$ with
# $c_f = f^{2/3} + (1-f)^{2/3} - 1$.
#
# **Eddies (Eqs. 11 to 18).** An eddy of size $\lambda$ has velocity $\bar u_\lambda = \beta^{1/2}
# (\varepsilon\lambda)^{1/3}$, with $\beta = 8\tilde\beta/(3\pi)$ and $\tilde\beta = (3/5)\,\Gamma(1/3)\,
# \alpha$; the number density of eddies is $c_3(1-\varepsilon_d)/\lambda^4$. With $\xi = \lambda/d$ the
# arrival frequency carries the constant $c_4 = c_3\pi\beta^{1/2}/4$.
#
# **Breakage probability (Eqs. 19 to 26).** Eddy energies follow an exponential distribution with mean $\bar e(\lambda)$, so
# $P_B = e^{-\chi_c}$ with $\chi_c = 12 c_f\sigma/(\beta\rho_c\varepsilon^{2/3}d^{5/3}\xi^{11/3})$.
#
# **Partial rate, total rate, daughter distribution (Eqs. 27, 28, 29).** Per particle and per
# $(1-\varepsilon_d)$, with $\omega(f) = \Omega_B(v{:}vf)/[(1-\varepsilon_d)n]$:
#
# $$\omega(f) = c_4\left(\frac{\varepsilon}{d^2}\right)^{1/3}\int_{\xi_{min}}^1
#   \frac{(1+\xi)^2}{\xi^{11/3}}\,e^{-\chi_c}\,d\xi, \qquad
#   \Omega = \frac12\int_0^1\omega\,df, \qquad \eta v = \frac{2\,\omega}{\int_0^1\omega\,df}.$$
#
# On the factor in Eq. 28 the paper writes: "where the factor 1/2 takes into account that the effective
# range of $f_{BV}$ is either 0-0.5 or 0.5-1 (the integrand is symmetrical with $f_{BV}$ = 0.5)" (p. 1230).
# The integral of $\eta v$ over $0 < f < 1$ is 2, two daughters per breakage; a flat distribution is
# $\eta v = 2$.
#
# **Lower limit (p. 1229).** $\xi_{min} = \lambda_{min}/d$ with $\lambda_{min}/\lambda_d$ "≈ 11.4-31.4",
# the smallest eddy of the inertial subrange, after Tennekes and Lumley (as cited). The paper prints a
# range, not the value it used, and no formula for $\lambda_d$, the "eddy size of viscous dissipation"
# (p. 1233).
#
# **What the page works out from these equations.** Without an eddy limit, the dimensionless eddy integral and the normalized daughter shape depend on conditions through one group,
# $b = 12\sigma/(\beta\rho_c\varepsilon^{2/3}d^{5/3})$, so $\chi_c = b\,c_f\,\xi^{-11/3}$. The paper says
# that the integrand of Eq. 27 "can be expressed by the incomplete gamma functions" (p. 1230) without giving the form;
# it is worked out here. The same form is in Bannari et al. (2008), Comput. Chem. Eng. 32, 3224-3237, Eq. 49, as cited by the
# [OpenFOAM documentation](https://cpp.openfoam.org/dev/classFoam_1_1populationBalance_1_1breakupModels_1_1LuoSvendsen.html)
# (the paper itself was not read). With
# $t = B\xi^{-11/3}$, $B = b\,c_f$ and $p_j = 8/11, 5/11, 2/11$ for $j = 0, 1, 2$:
#
# $$\int_{\xi_{min}}^1 \frac{(1+\xi)^2}{\xi^{11/3}}e^{-B\xi^{-11/3}}d\xi = \frac{3}{11}\sum_{j=0}^{2}
#   \binom{2}{j} B^{-p_j}\left[\Gamma(p_j, B) - \Gamma(p_j, B\,\xi_{min}^{-11/3})\right].$$
#
# Three limits follow, all without an eddy limit unless stated, and each is checked below. They are derived on this page;
# no search for other derivations was made.
#
# - $f \to 0$: $\omega \propto c_f^{-8/11} \propto f^{-16/33}$, infinite at the edge but integrable; with
#   $\xi_{min} > 0$ the edge value is finite.
# - Small particles ($b \to \infty$): $\Omega \to c_4(\varepsilon/d^2)^{1/3}\,\Gamma(5/2)\,S\,b^{-3/2}$ with
#   $S = 6/17 + 12/23 + 6/29$, so $\Omega \propto d^{11/6}$, a power law.
# - Large particles ($b \to 0$): $\eta v \to c_f^{-8/11}/\int_0^{1/2}c_f^{-8/11}df$, one fixed U shape.
#
# | symbol | meaning | code |
# |---|---|---|
# | $f$ | breakage volume fraction $f_{BV}$ | `f` |
# | $c_f$ | fractional increase in surface area | `area_increase` |
# | $\omega$ | partial rate, Eq. 27, 1/s | `Kernel.partial` |
# | $\Omega$ | total rate, Eq. 28, 1/s | `Kernel.total` |
# | $\eta v$ | daughter distribution, Eq. 29 | `Kernel.eta_v` |
# | $b$ | the one group | `Kernel.group` |
# | $r$ | $\lambda_{min}/\lambda_d$, 0 for no limit | `r` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** $\alpha = 1.5$, $\tilde\beta$ "about 2.41", a measured $\tilde\beta$ of 2.0 (p. 1228);
# $c_3 \approx 0.822$ (Eq. 16), $c_4 \approx 0.923$ (Eq. 18); $\lambda_{min}/\lambda_d$ from 11.4 to 31.4;
# oil-water interfacial tension 0.05 N/m (Figs. 3, 6, 7).
#
# **Not printed:** the surface tension, density and viscosity behind the air-water figures, the density and
# viscosity of the water in the oil-water figures, the eddy limit used in any figure, and the quadrature
# over $f$.
#
# **CHOSEN by the page:** rounded values for water at 25 °C, typed in by the page: the paper prints none and no
# handbook was read for this page (surface tension 0.0720 N/m, density
# 997 kg/m³, kinematic viscosity $0.893\times10^{-6}$ m²/s), with the scores for 20 °C (0.0728 N/m,
# 998.2 kg/m³, $1.004\times10^{-6}$ m²/s) printed beside them; $\lambda_d = (\nu^3/\varepsilon)^{1/4}$;
# the whole population balance of R8 (6 mm feed, $\varepsilon$ = 1 m²/s³, residence times 1, 2 and 10 s,
# no coalescence, dilute, $1-\varepsilon_d = 1$ (CHOSEN), steady stirred vessel, geometric pivots); and every threshold used in a verdict. The
# thresholds were fixed from a separate planning calculation before this page was run. **Every number
# that depends on $\lambda_{min}$ rests on the CHOSEN viscosity and on the page's formula for $\lambda_d$.**
#
# **Assumptions of the paper:** isotropic turbulence, binary breakage, only eddies up to the particle size
# act, one eddy with enough energy breaks the particle. No property of the dispersed phase enters.

# %%
C0 = M.C0
K0, KO = M.Kernel(C0), M.Kernel(C0, "ow")
print(f"beta~ = {K0.betat:.5f}, beta = {K0.beta:.5f}, c3 = {K0.c3:.6f}, c4 = {K0.c4:.6f}")
print(f"water (CHOSEN, 25 C): sigma {C0.sigma_aw} N/m, rho {C0.rho} kg/m3, nu {C0.nu:g} m2/s; "
      f"oil-water sigma {C0.sigma_ow} N/m (printed)")
print(f"balance (CHOSEN): feed {C0.d0 * 1e3:g} mm, eps {C0.eps_pbe:g} m2/s3, tau {C0.taus} s, "
      f"pivots {C0.pivots}, first pivot {C0.v_first:g} of the feed volume")
print("quadrature in f: ten intervals of 0.05; "
      f"f = 0.05 s^5 with {C0.n_first} Gauss points in the first, {C0.n_rest} points in each other")

# %% [markdown]
# ## The data
#
# The paper has no table. Its seven figures were digitised (tier 4) from the page scans; each file has a
# provenance sidecar with the pixel size. **Figs. 1, 2, 3, 5, 6 and 7 are the paper's model curves, not
# measurements**: they show which reading of the equations the paper drew. The only measurements are the bars
# of Hesketh et al. (1991) in Fig. 4, read **second hand** from Luo and Svendsen's drawing; their bubble
# sizes and counts are not printed. The curve of Laso et al. (1987) in Fig. 7 is another model, also second
# hand. The check values are computed by an independent script, not by the page.

# %%
DATA = {f"fig{i}": load_data(f"luo1996-fig{i}.csv", page=PAGE) for i in range(1, 8)}
for f in [f"luo1996-fig{i}.csv" for i in range(1, 8)] + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "points per figure")

# %% [markdown]
# ## PyMRM implementation
#
# pymrm's role on this page is small. It has no breakage operator and no quadrature rule, so the kernel,
# its gamma form (`scipy.special.gammaincc`), the Gauss-Legendre rules and the fixed pivot are NumPy and
# SciPy in `model.py`. pymrm supplies:
#
# - **`newton`** for the steady balance of R8. The balance is linear, the Jacobian is exact, and one linear
#   step solves it (a second iteration confirms the step size);
# - **`checks.check_jacobian`** for that Jacobian;
# - **`checks.observed_orders`** for the self-convergence orders in R5 and R8;
# - **`checks.find_roots`** for the crossings: the bubble size where the eddy limit costs 10 % of the rate,
#   and the property values at which a verdict changes.
#
# Two numerical points. The surface increase is coded as $f^{2/3}$ + `expm1`$(\frac23$ `log1p`$(-f))$,
# because the plain form loses all digits near $f = 0$. And the integral over $f$ has an integrable
# singularity at $f = 0$, which the map $f = 0.05\,s^5$ in the first interval removes.
#
# Every row of the check table must agree within its tolerance before the Results section. Its balance rows use the same adjoint scheme.

# %%
_t = time.time()
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _s
CV = M.check_rows(C0, B)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
_s = time.time()
FLIP = M.sigma_flips(C0, DATA)
PASS = M.sigma_pass(C0, DATA)
NU7 = M.nu_flip(C0)
C20 = M.at_20C(C0)
B20 = M.run(C20, ("limit", "forbidden", "balance"), DATA)
TIMES["sensitivities"] = time.time() - _s
assert B["c2_gamma_gap"] < 1e-10 and 1.95 <= B["c6_ratio_mean"] <= 2.05, "stop rule"
assert B["c17_turns"] == 2, "stop rule: one turning point per extreme"

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**Computed from the printed equations with no fitted constant, the breakage model of Luo and Svendsen (1996) for drops"
    " and bubbles in a turbulent liquid closely redraws the daughter size distributions that the paper draws for air "
    "bubbles of 3 and 6 mm in water, but not its breakage rates: at the points read from the paper's rate figure for "
    "bubbles of 4 mm and larger, the drawn rates average <<q:.2f>> times the printed rate equation, close to that equation "
    "without its factor 1/2.** The paper prints no water properties, so the page takes those at 25 °C. It also leaves open "
    "the size of the smallest eddy that counts, for which it prints a range. From the low to the high end of that range the"
    " rate falls by <<c:.2f>> % or less at the six conditions of the redrawn distributions, but by <<s:.1f>> % for a bubble"
    " of 1.5 mm at 1 m²/s³, and the number of bubbles leaving a vessel with breakage only (6 mm feed, 1 m²/s³) changes by "
    "<<a:.1f>> % at a residence time of 1 s and by <<b:.1f>> % at 10 s.",
    q=B["c6_ratio_mean"], c=100 * B["c7_rate_change"], s=100 * B["c7_change_small"],
    a=100 * B["c21_number_change_tau1"], b=100 * B["c21_number_change_tau10"])

# %% [markdown]
# ### R1. The constants

# %%
say("| constant | recomputed | printed |\n|---|---|---|\n"
    "| $\\tilde\\beta$ (Eq. 12) | <<bt:.5f>> | about 2.41 |\n| $\\beta$ | <<b:.5f>> | not printed |\n"
    "| $c_3$ (Eq. 16) | <<c3:.6f>> | 0.822 |\n| $c_4$ (Eq. 18) | <<c4:.6f>> | 0.923 |\n"
    "| $\\lambda_{min}/\\lambda_d$ from $2\\pi\\lambda_d/\\lambda_{min}$ = 0.55, 0.2 | <<lo:.4f>>, <<hi:.4f>> | 11.4, 31.4 |\n\n"
    "The exact $c_4$ rounds to <<c4r:.3f>>. Using the rounded inputs 0.822 and 2.41 gives "
    "<<c4p:.6f>>, which rounds to the printed 0.923. The page uses the exact constants.",
    bt=B["betat"], b=B["beta"], c3=B["c1_c3"], c4=B["c1_c4"], lo=B["r_low"], hi=B["r_high"],
    c4r=B["c1_c4_round"], c4p=B["c1_c4_rounded_inputs"])

# %% [markdown]
# ### R2. The eddy integral in incomplete gamma functions

# %%
say("The gamma form agrees with adaptive quadrature in $\\xi$ to below $10^{-10}$ relative (here <<g:.1e>>) over 52 cases: "
    "13 values of $B$ from 0.001 to 300 at four lower limits, $\\xi_{min}$ = 0.06, 0.13, 0.36 and 0.8. "
    "Without an eddy limit the local exponent of $\\omega$ in $f$ at $f = 10^{-24}$ (3 mm, 0.5 m²/s³) is <<e:.5f>>; "
    "the derived edge exponent is $-16/33$ = <<x:.5f>>. The symmetry $\\omega(f) = \\omega(1-f)$ is an identity "
    "of $c_f$ and holds to below $10^{-12}$ (here <<s:.1e>>).",
    g=B["c2_gamma_gap"], e=B["c2_edge_exponent"], x=-16 / 33, s=B["id_symmetry"])
say("**The edge exponent is no general quadrature weight.** It holds only for $f \\ll b^{-3/2}$, which is <<fb:.1e>> for an oil drop of "
    "<<d:.2f>> mm at 1 m²/s³. For that drop, without an eddy limit, a <<n:d>>-point Gauss-Jacobi rule with the weight $f^{-16/33}$ in the first "
    "interval of 0.05 gives <<j:.3f>> times the exact rate. The map $f = 0.05\\,s^5$ with the same number of points gives <<m:.4f>> times.",
    fb=B["edge_f"], d=1e3 * C0.edge_weight_d, n=C0.edge_weight_n, j=B["c2_edge_weight_ratio"], m=B["map_ratio"])

# %% [markdown]
# ### R3. The daughter distribution of Figs. 1 and 2 (DIGITISED)

# %%
CONDS = [(3.0, 0.5, "C0"), (3.0, 1.0, "C1"), (6.0, 0.5, "C2"), (6.0, 1.0, "C3")]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
ff = np.linspace(0.06, 0.5, 200)
F1, F2 = DATA["fig1"], DATA["fig2"]
for d, e, c in CONDS:
    lab = f"{d:g} mm, {e:g} m²/s³"
    ax[0].plot(ff, K0.eta_v(ff, d * 1e-3, e), color=c, label=lab)
    q = F1[(F1.d_mm == d) & (F1.eps_m2_s3 == e)]
    ax[0].plot(q.f_BV, q.eta_v, "o" if d == 3 else "^", color=c, mfc="none")
    ax[1].plot(np.arange(10) * 0.05 + 0.025, K0.fractions(d * 1e-3, e), "-", color=c, label=lab)
    q = F2[(F2.d_mm == d) & (F2.eps_m2_s3 == e)]
    ax[1].plot(q.f_mid, q.fraction, "o" if d == 3 else "^", color=c, mfc="none")
ax[0].axhline(2, color="0.5", ls=":", label="flat distribution")
ax[0].set(xlabel="breakage volume fraction $f$", ylabel="$\\eta v$", ylim=(0, 3), title="Fig. 1: daughter distribution")
ax[1].set(xlabel="middle of the 0.05 interval in $f$", ylabel="breakage fraction", yscale="log",
          title="Fig. 2: fraction per interval")
ax[0].legend(title="Eq. 29 (lines), digitised (markers)")
ax[1].legend()
fig.tight_layout()
plt.show()

# %%
say("rms of Eq. 29 minus the digitised figure, exact integral over $f$, no eddy limit:\n\n"
    "| figure | points | water 25 °C | water 20 °C | CHOSEN threshold |\n|---|---|---|---|---|\n"
    "| Fig. 1, circles (3 mm) | <<n1:d>> | <<a:.4f>> | <<b:.4f>> | 0.03 |\n"
    "| Fig. 2, bars | <<n2:d>> | <<c:.4f>> | <<d:.4f>> | 0.005 |\n\n"
    "The 6 mm triangles of Fig. 1 are read less surely and are not scored. Both pass at both temperatures, at thresholds the page chose. The verdicts depend on the surface tension, which the paper does not print: "
    "keeping the other 25 °C values, Fig. 1 passes from <<s3a:.4f>> to <<s3b:.4f>> N/m and Fig. 2 from <<s4a:.4f>> to <<s4b:.4f>> N/m "
    "(roots on 0.060 to 0.076 N/m).",
    n1=B["n_fig1"], n2=B["n_fig2"], a=B["c3_fig1_rms_25"], b=B["c3_fig1_rms_20"], c=B["c4_fig2_rms_25"],
    d=B["c4_fig2_rms_20"], s3a=PASS["c3"][0], s3b=PASS["c3"][1], s4a=PASS["c4"][0], s4b=PASS["c4"][1])
say("One pixel is <<x1:.4f>> on Fig. 1 and <<x2:.4f>> on Fig. 2, so at 25 °C the exact integral lies <<p1:.1f>> and <<p2:.1f>> pixels from the "
    "drawn values, and <<ns:d>> of the <<n1:d>> residuals on Fig. 1 have the same sign (mean <<mr:.4f>>). The residuals show a same-sign offset, which could include a shared digitisation error. "
    "The sidecar gives a reading error of <<re:.2f>> on the circles: <<i25:d>> of <<n1:d>> circles lie within it at 25 °C and <<i20:d>> at 20 °C. "
    "So the figures are redrawn within the CHOSEN thresholds (three times the reading error on Fig. 1), with an offset of one sign. Three unprinted "
    "choices each bring the RMS difference to about one pixel on Figs. 1 and 2. The RMS differences are <<r1:.4f>> and <<r2:.4f>> at a surface tension of <<sb:.4f>> N/m, "
    "<<g1:.4f>> and <<g2:.4f>> with the 10-point reading of R6, and <<l1:.4f>> and <<l2:.4f>> with the eddy limit 31.4. "
    "These scores do not decide between the three. The page does not refit the surface tension.",
    x1=C0.px_fig1, x2=C0.px_fig2, p1=B["c3_fig1_px"], p2=B["c4_fig2_px"], ns=B["fig1_same_sign"], n1=B["n_fig1"], mr=B["fig1_mean_res"],
    re=C0.read_err_fig1, i25=B["c3_fig1_inside_25"], i20=B["c3_fig1_inside_20"], sb=C0.sigma_alt, r1=B["alt_sigma"][0], r2=B["alt_sigma"][1],
    g1=B["alt_gauss"][0], g2=B["alt_gauss"][1], l1=B["alt_limit"][0], l2=B["alt_limit"][1])
_bar = float(F2[(F2.d_mm == 6) & (F2.eps_m2_s3 == 1.0)].sort_values("f_mid").fraction.iloc[-1])
say("The text on p. 1230 reports four values for the conditions in Fig. 2:\n\n| interval | condition | printed | Eq. 29 |\n|---|---|---|---|\n"
    "| first | 3 mm, 0.5 m²/s³ | ~0.6 | <<a:.4f>> |\n| last | 3 mm, 0.5 m²/s³ | about 0.02 | <<b:.4f>> |\n"
    "| first | 6 mm, 1 m²/s³ | 0.29 | <<c:.4f>> |\n| last | 6 mm, 1 m²/s³ | 0.07 | <<d:.4f>> |\n\n"
    "**The printed 0.07 is not the value of Eq. 29.** The largest of four evaluations (exact integral and the quadrature "
    "reading of R6, water at 25 and 20 °C) is <<m:.4f>>, below the 0.065 that would round to 0.07, and the paper's own "
    "bar reads <<bar:.3f>>. With the other 25 °C properties fixed, the search found no crossing of 0.065 from 0.068 to 0.076 N/m for the two quadrature readings. The first three rows give "
    "the printed and computed values for comparison.",
    a=B["first_T"], b=B["last_T"], c=B["first_d6e1"], d=B["c5_last_d6e1"], m=B["c5_last_max"], bar=_bar)
assert not FLIP["c5"]
assert B["fig1_same_sign"] == B["n_fig1"], "the same-sign statement of the text"

# %% [markdown]
# ### R4. Fig. 5 rates (DIGITISED) average about twice Eq. 28 from 4 mm up

# %%
F5 = DATA["fig5"]
dd = np.linspace(1.0, 19.5, 60)
fig, ax = plt.subplots(figsize=(6.4, 4.3))
for e, c in ((0.25, "C0"), (0.5, "C1"), (1.0, "C2")):
    w = np.array([K0.total(x * 1e-3, e) for x in dd])
    ax.plot(dd, 2 * w, color=c, label=f"{e:g} m²/s³")
    ax.plot(dd, w, color=c, ls="--")
    q = F5[F5.eps_m2_s3 == e]
    ax.plot(q.d_mm, q.rate_1_s, "o", color=c, mfc="none", ms=4)
ax.set(xlabel="bubble diameter, mm", ylabel="specific breakage rate, 1/s",
       title="Fig. 5 (markers), Eq. 28 (dashed), twice Eq. 28 (solid)")
ax.legend()
fig.tight_layout()
plt.show()

print("eps = 1 m2/s3:   d, mm   Eq. 28   2 x Eq. 28   figure (1/s)")
for x in (5, 10, 15, 19):
    w = K0.total(x * 1e-3, 1.0)
    q = F5[(F5.eps_m2_s3 == 1.0) & (F5.d_mm == x)].rate_1_s
    print(f"{'':16s}{x:5d} {w:9.2f} {2 * w:11.2f} {float(q.iloc[0]) if len(q) else float('nan'):10.2f}")
say("At the digitised points at 4 mm and above, the drawn rates are close to the integral of $\\omega$ over the whole interval $0 < f < 1$, equivalent to Eq. 28 with its "
    "printed factor 1/2 omitted. Figure over Eq. 28, for the <<n:d>> digitised points at 4 mm and above: mean <<m:.4f>>, range "
    "<<a:.4f>> to <<b:.4f>> (CHOSEN window for the mean: 1.95 to 2.05). With the other 25 °C values kept, "
    "the mean leaves the window below <<lo:.4f>> or above <<hi:.4f>> N/m; at the ends of the scan, 0.068 and 0.076 N/m, it is <<z0:.2f>> and <<z1:.2f>>, still far from 1.",
    n=B["n_fig5"], m=B["c6_ratio_mean"], a=B["c6_ratio_min"], b=B["c6_ratio_max"], lo=FLIP["c6_low"][0], hi=FLIP["c6_high"][0],
    **{f"z{i}": M.study_rates(replace(C0, sigma_aw=v), DATA)["c6_ratio_mean"] for i, v in enumerate((0.068, 0.076))})

# %% [markdown]
# What this means for a user: the captions define the ordinate as $\Omega_B/[(1-\varepsilon_d)n]$, the
# quantity of Eq. 28. R8 measures the effect on the Sauter mean diameter of doubling the Eq. 28 rate, using the approximate factor
# suggested by the Fig. 5 points from 4 mm up.

# %% [markdown]
# ### R5. The lower eddy limit
#
# The paper prints a range for $\lambda_{min}/\lambda_d$ and says that replacing $\lambda_d$ by
# $\lambda_{min}$ is acceptable because the very small eddies have "a negligible effect on the breakage of
# particles" (p. 1229). The rates below change the limit from the low end of the range to the high end.

# %%
print("     d, mm   eps, m2/s3   rate at 11.4   rate at 31.4   change")
for (tag, d, e), ch in zip(M.CONDITIONS, B["c7_all"]):
    print(f"{d * 1e3:10g} {e:12g} {K0.total(d, e, 11.4):14.4f} {K0.total(d, e, 31.4):14.4f} {-100 * ch:8.2f} %")
say("At the six conditions of Figs. 1, 2 and 4 (3 and 6 mm) the rate falls by at most <<a:.2f>> % and the first interval changes by at "
    "most <<b:.2f>> %, so the limit is indeed of little importance there (CHOSEN threshold 3 %). This rests on the CHOSEN "
    "viscosity: the largest change reaches 3 % at $\\nu$ = <<nu:.3e>> m²/s, and it is <<a20:.2f>> % with water at 20 °C.",
    a=100 * B["c7_rate_change"], b=100 * B["c7_first_change"], nu=NU7, a20=100 * B20["c7_rate_change"])
_f5 = F5.sort_values("d_mm").iloc[0]
assert (_f5.d_mm * 1e-3, _f5.eps_m2_s3) == C0.c7_small, "the smallest digitised point of Fig. 5"
say("It is not negligible for smaller bubbles. At the smallest digitised point of Fig. 5, <<ds:.1f>> mm at <<es:g>> m²/s³, the rate falls by "
    "<<cs:.1f>> %. The change from 11.4 to 31.4 costs 10 % of the rate at "
    "<<d1:.3f>> mm for 1 m²/s³ and at <<d2:.3f>> mm for 0.5 m²/s³ (each scan from 1.02 times the upper cutoff diameter to "
    "20 mm found one crossing; at 20 °C the crossings found are <<e1:.3f>> and <<e2:.3f>> mm).",
    ds=_f5.d_mm, es=_f5.eps_m2_s3, cs=100 * B["c7_change_small"], d1=B["c9_d10_e1_mm"], d2=B["c9_d10_e05_mm"], e1=B20["c9_d10_e1_mm"], e2=B20["c9_d10_e05_mm"])
say("**The law of the deficit.** The rate removed by a limit $\\xi_{min}$ follows $\\xi_{min}^{17/6}$ for small "
    "$\\xi_{min}$ (exponent <<th:.4f>>). At 3 mm and 0.5 m²/s³, for $\\xi_{min}$ = 0.4, 0.2, 0.1, 0.05, the orders against the "
    "exact reference (the rate without a limit) are <<o1:.3f>>, <<o2:.3f>>, <<o3:.3f>>: they fall towards 17/6 and the "
    "last lies in the CHOSEN window (2.8333, 3.0). The self-convergence orders, from successive differences of the "
    "same rates without the reference, are <<s1:.3f>> and <<s2:.3f>>.",
    th=17 / 6, o1=B["c8_orders"][0], o2=B["c8_orders"][1], o3=B["c8_orders"][2], s1=B["c8_self_orders"][0], s2=B["c8_self_orders"][1])
say("**A larger open choice.** The paper also prints a measured $\\tilde\\beta$ of 2.0 beside its 2.41. At 3 mm and "
    "0.5 m²/s³ it changes the rate by <<a:.1f>> % when $c_3$ keeps its value from the Gamma-function form of Eq. 16, and by <<b:.1f>> % when $c_3$ is "
    "recomputed from $\\alpha = 1.5$. The smaller of the two is <<r:.1f>> times the largest effect of the eddy limit at the six conditions.",
    a=100 * B["c10_change_c3_kept"], b=100 * B["c10_change_alpha"], r=B["c10_over_limit"])

# %% [markdown]
# ### R6. Small drops (Figs. 6 and 7, DIGITISED)

# %%
F7 = DATA["fig7"].sort_values("d_mm")
g10, g46 = M.gauss_rule(C0.gauss_n), M.gauss_single(C0.single_n)
dd = np.geomspace(0.08, 0.4, 60)
fig, ax = plt.subplots(figsize=(6.8, 4.6))
ax.semilogy(dd, [2 * KO.total(x * 1e-3, 1.0) for x in dd], "C0-", label="2 x Eq. 28, no eddy limit")
_lam = B["c11_lambda_um"] * 1e-3
_dl = np.linspace(1.002 * _lam, 0.4, 40)
ax.semilogy(_dl, [2 * KO.total(x * 1e-3, 1.0, 11.4) for x in _dl], "C2-", label="2 x Eq. 28, limit 11.4 $\\lambda_d$")
ax.semilogy(dd, [2 * KO.total(x * 1e-3, 1.0, rule=g10) for x in dd], "C1-", label="2 x Eq. 28, 10-point Gauss reading")
ax.semilogy(F7.d_mm, 10**F7.log10_rate_this_work, "ko", mfc="none", label='Fig. 7, "This work" (digitised)')
ax.semilogy(F7.d_mm, 10**F7.log10_rate_laso1987, "s", color="0.5", ms=4, mfc="none", label="Fig. 7, Laso et al. (digitised)")
ax.axvline(_lam, color="C2", lw=0.8, ls=":")
ax.set(xlabel="drop diameter, mm", ylabel="specific breakage rate, 1/s", ylim=(1e-6, 1), title="Oil in water, 1 m²/s³")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**(a) Without an eddy limit** the exact Eq. 28 rate falls less steeply than the rate drawn for small drops in Fig. 7 and approaches a power law as the diameter tends to zero. The local exponent is <<e1:.5f>> at 10 µm and "
    "<<e2:.5f>> at 100 µm; the small-diameter limit is 11/6 = <<x:.5f>>. At 0.10 mm twice Eq. 28 is <<r:.4f>> 1/s, which is <<q:.0f>> times the drawn "
    "curve. The exact no-eddy-limit reading of Eq. 28 gives a shallower fall than the one drawn in Fig. 7.",
    e1=B["c12_exponent_10um"], e2=B["c12_exponent_100um"], x=11 / 6, r=2 * KO.total(1e-4, 1.0), q=B["c13_ratio_100um"])
say("**(b) With the printed limit** the rate is zero for $d \\le \\lambda_{min}$, because the allowed eddy-size interval has zero width or is empty. At "
    "1 m²/s³, 11.4 $\\lambda_d$ is <<l:.1f>> µm (CHOSEN viscosity, the page's $\\lambda_d$), and the rate is zero at <<n:d>> of the "
    "<<m:d>> digitised nodes of Fig. 7. Using the dissipation rate of each Fig. 6 point gives zero rates at <<k:d>> of <<k6:d>> digitised points. "
    "The paper draws positive rates at those points in both figures, although it speaks of a \"bubble size under which no breakage occurs\" that "
    "decreases as the energy dissipation rate increases (p. 1232). The Fig. 7 count changes "
    "when $\\nu$ falls below <<a:.3e>> or rises above <<b:.3e>> m²/s; it is <<n20:d>> with water at 20 °C. To allow the first node, "
    "0.10 mm, $\\nu$ would have to be below <<c:.3e>> m²/s, <<fr:.2f>> times the value for water.",
    l=B["c11_lambda_um"], n=B["c11_count"], m=B["c11_n"], k=B["fig6_forbidden"], k6=B["fig6_n"], a=B["c11_nu_flip"][0],
    b=B["c11_nu_flip"][1], n20=B20["c11_count"], c=B["c11_nu_needed"], fr=B["c11_nu_needed"] / C0.nu)
print("rms on Fig. 7 (decades) and Fig. 6 (1/s) for n Gauss points per 0.05 interval, factor 2, no eddy limit")
for n in C0.gauss_scan:
    print(f"  n = {n:2d}: {B['s7'][n]:8.4f} {B['s6'][n]:8.4f}")
say("**(c) A quadrature reading that reproduces the drawn curve.** The paper sums its fractions over intervals of 0.05 in $f$. A "
    "fixed Gauss-Legendre rule in each interval cannot see the integrable peak at $f = 0$ when the peak is narrower than "
    "the distance to the first node. Scanning $n$ = 6 to 16 points per interval, each figure alone picks $n$ = <<n7:d>> (Fig. 7) and "
    "$n$ = <<n6:d>> (Fig. 6). With it, twice Eq. 28 without an eddy limit coincides with the drawn curve: over "
    "15 nodes the largest gap is <<mx:.3f>> decades (rms <<r7:.4f>>; one pixel is 0.0086) and with Fig. 6 to rms <<r6:.3f>> 1/s. The number $n$ is **fitted** to the figures. "
    "One Gauss rule with <<N:d>> points on the whole interval is nearly as good: rms <<a7:.4f>> decades and <<a6:.3f>> 1/s. The two "
    "rules put their first node at nearly the same place, $f$ = <<f1:.2e>> and <<f2:.2e>>. **The two tested rules that fit well have similar first-node locations, "
    "and both are consistent with the figures at the reported residuals**; the page does not know which rule was used.",
    n7=B["c14_best_n_fig7"], n6=B["c14_best_n_fig6"], mx=B["c14_fig7_maxdev"], r7=B["c14_fig7_rms"], r6=B["c14_fig6_rms"],
    N=C0.single_n, a7=B["c14_alt_fig7_rms"], a6=B["c14_alt_fig6_rms"], f1=B["c14_first_node"], f2=B["c14_alt_first_node"])
say("**Against Laso et al.** The paper says that its rates are higher than theirs above 0.2 mm and lower for smaller drops "
    "(p. 1232). That is true of the drawn curve. Eq. 28 as printed, integrated exactly and without an eddy limit, lies above the digitised "
    "Laso curve at <<n:d>> of <<m:d>> nodes, by at least <<g:.3f>> decades (at <<d:.2f>> mm). "
    "The abstract's claim that the model gives breakage-rate values \"bracketed by other models\" (p. 1225) is not tested on this page.",
    n=B["c15_above"], m=B["c15_n"], g=B["c15_margin"], d=B["c15_d_mm"])

# %% [markdown]
# **Scores for the tested readings on Figs. 1 to 7, where available.** A reading is a factor on Eq. 28, a lower limit $\lambda_{min}/\lambda_d$ and a
# quadrature over $f$. The scores are the rms of model minus digitised figure; one pixel is 0.0054 on Figs. 1
# and 3, 0.0013 on Fig. 2, 0.0015 on Fig. 4, 0.16 1/s on Fig. 5, 0.019 1/s on Fig. 6 and 0.0086 decades on Fig. 7.

# %%
print(f"{'factor; limit; quadrature':32s}" + "".join(f"{'Fig. ' + str(i):>10s}" for i in range(1, 8)))
for lab, s in B["readings"]:
    print(f"{lab:32s}" + "".join(f"{'-' if s[i] is None else format(s[i], '.4f'):>10s}" for i in range(1, 8)))
print("- : no rate at a drawn point (lambda_min >= d), or, for the single rule, intervals of 0.05 that hold too few nodes")

# %% [markdown]
# On Figs. 1 to 5 the exact integral and the 10-point rule both stay close to the drawn curves. The two
# quadratures differ most clearly on Figs. 6 and 7, for small drops with a narrow peak at $f = 0$. On Fig. 5 at 25 °C and with no eddy limit,
# factor 2 scores much better than factor 1 with either quadrature.

# %%
say("On Figs. 6 and 7 the factor belongs to the reading: no exact row fits them, with factor 1 or 2. With the 10-point rule and the "
    "factor left free, Fig. 7 alone gives <<f7:.2f>> and Fig. 6 alone <<f6:.2f>>. With the factor 1 the best of $n$ = 6 to 16 is "
    "$n$ = <<n1:d>> at <<s1:.3f>> decades on Fig. 7, against <<s2:.4f>> for $n$ = 10 with the factor 2. The claim that the model has "
    "no adjustable parameter is therefore scoped here: no fitted constant is needed for Figs. 1, 2 and 4, while the lower eddy size "
    "is an open choice, and its effect is what R5 and R8 measure.",
    f7=B["free_factor_fig7"], f6=B["free_factor_fig6"], n1=B["factor1_best_n_fig7"], s1=B["factor1_best_score_fig7"],
    s2=B["s7"][C0.gauss_n])

# %% [markdown]
# ### R7. Large bubbles, the Hesketh bars, and oil against air
#
# The paper writes: "For even larger bubbles, the effect of the energy dissipation rate becomes
# insignificant and the daughter bubble size distribution tends to become flat" (p. 1230). Without an
# eddy limit the distribution depends on $b$ alone, so one curve over $b$ holds every bubble size and
# dissipation rate; $b$ falls as the bubble grows.

# %%
gb, gs = B["scan"]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.1))
for a, j, lim, flat, yl in ((ax[0], 1, B["c16_first"], 0.1, "first-interval fraction"),
                            (ax[1], 0, B["c16_etav_half"], 2.0, "$\\eta v$ at $f$ = 1/2")):
    a.semilogx(gb, gs[:, j], "C0-")
    a.axhline(lim, color="C3", ls="--", label="limit $b \\to 0$")
    a.axhline(flat, color="0.5", ls=":", label="flat distribution")
    for tag, d, e in M.CONDITIONS:
        b = K0.group(d, e)
        a.plot(b, K0.shape(b)[j], "ko", ms=4)
    a.set(xlabel="group $b$ (large bubbles to the left)", ylabel=yl)
    a.legend()
ax[0].set_title("dots: the six conditions of Figs. 1, 2 and 4")
fig.tight_layout()
plt.show()

# %%
_d3, _d6 = K0.fractions(3e-3, 0.5)[0], K0.fractions(6e-3, 0.5)[0]
say("The distribution does get flatter from 3 to 6 mm, as the paper shows: at 0.5 m²/s³ the first interval falls from <<a:.4f>> to "
    "<<b:.4f>> (flat is 0.1). Its limit for large bubbles is a fixed U shape: first interval <<f:.4f>>, last interval <<l:.4f>>, "
    "$\\eta v$ = <<h:.4f>> at equal halves against 2 for a flat one. The no-eddy-limit scan found one turning point for each measure. Its bounded "
    "searches gave a first-interval minimum of <<m:.4f>> at $b$ = <<bm:.4f>> and a maximum of $\\eta v(1/2)$ of <<x:.4f>> at $b$ = <<bx:.4f>> "
    "(scan of $b$ from <<b0:.0e>> to <<b1:.0f>>, exact without an eddy limit). Against the paper's statement quoted above, without an eddy limit the lowest first-interval share found is <<m:.4f>> against 0.1 for a flat "
    "distribution, more than twice the flat value, and the limit for $b \\to 0$ is <<f:.4f>>. At 1 m²/s³ the minimum is reached by a bubble of <<dm:.1f>> mm. "
    "On the way down to the minimum the first interval passes through the large-bubble limit <<f:.4f>>; it is <<va:.4f>> at 20 mm, "
    "<<vb:.4f>> at <<dd:.0f>> mm and <<vc:.4f>> at 1 m. With the eddy limits 11.4 and 31.4 "
    "the 20 mm value is <<e1:.4f>> and <<e2:.4f>>: the eddy limit does not matter here.",
    b0=B["scan"][0][0], b1=B["scan"][0][-1],
    a=_d3, b=_d6, f=B["c16_first"], l=B["c16_last"], h=B["c16_etav_half"], m=B["c17_min_first"], bm=B["c17_b_min_first"],
    x=B["c17_max_half"], bx=B["c17_b_max_half"], dm=B["c17_d_min_first_mm"], dd=B["c17_d_min_first_mm"],
    va=K0.fractions(20e-3, 1.0)[0], vb=K0.fractions(B["c17_d_min_first_mm"] * 1e-3, 1.0)[0], vc=K0.fractions(1.0, 1.0)[0],
    e1=K0.fractions(20e-3, 1.0, 11.4)[0], e2=K0.fractions(20e-3, 1.0, 31.4)[0])

# %%
F4 = DATA["fig4"]
xm = F4.f_mid.to_numpy()
fig, ax = plt.subplots(figsize=(7.2, 4.1))
for k, (y, lab, c) in enumerate(((F4.data_hesketh, "Hesketh et al., measured (second hand)", "k"),
                                 (K0.fractions(3e-3, 13.3), "Eq. 29, 3 mm", "C0"),
                                 (K0.fractions(6e-3, 13.3), "Eq. 29, 6 mm", "C2"),
                                 (F4.model_hesketh, "model of Hesketh et al., as drawn", "C1"))):
    ax.bar(xm + (k - 1.5) * 0.01, y, 0.0095, color=c, label=lab)
ax.axhline(0.1, color="0.5", ls=":", label="flat")
ax.set(xlabel="middle of the 0.05 interval in $f$", ylabel="breakage fraction", title="Fig. 4: pipeline flow, 13.3 m²/s³")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**Fig. 4.** The paper calls the agreement with the measured bars \"very good\" (p. 1231). Over ten bars the rms distance is <<a:.4f>> for "
    "Eq. 29 at 3 mm, <<b:.4f>> for a flat distribution and <<c:.4f>> for the model of Hesketh et al. as drawn. The same order holds in "
    "<<n:d>> of 10 cases when one bar is left out (smallest gap <<g:.4f>>). The largest miss is the first interval: <<f:.3f>> against the "
    "measured <<fd:.3f>>. With 6 mm the order also holds in <<n6:d>> of 10 (rms <<r6:.4f>>). The bars are second hand and the bubble sizes behind them are not printed, so this ranks three laws; it does "
    "not test the kernel's rate.",
    a=B["c18_rms_ls"], b=B["c18_rms_flat"], c=B["c18_rms_hesketh"], n=B["c18_count"], g=B["c18_min_gap"], f=B["c18_first"], fd=B["c18_first_data"],
    n6=B["c18_count_6mm"], r6=B["c18_rms_ls_6mm"])
say("**Oil against air.** The paper explains the low oil-water rates by \"the increased density and viscosity of the fluid "
    "particles\" (p. 1232). The next sentence adds that smaller drops need higher energy levels to break. Eqs. 27 and 28 contain neither the density nor the viscosity of the particles. At equal diameter and dissipation rate only the surface tension differs, "
    "and it favours the oil: at 1 m²/s³ Eq. 28 gives oil drops <<a:.4f>> times the rate of air bubbles at 0.38 mm and <<b:.4f>> times at 1 mm "
    "(no eddy limit). The largest digitised diameters are <<d6:.2f>> mm in Fig. 6 and <<d5:.1f>> mm in Fig. 5, and the rate rises with the diameter.",
    a=B["c19_ratio_380um"], b=B["c19_ratio_1mm"], d6=DATA["fig6"].d_mm.max(), d5=DATA["fig5"].d_mm.max())

# %% [markdown]
# ### R8. A breakage-only population balance (CHOSEN, not in the paper)
#
# A steady stirred vessel is fed with bubbles of one size $v_0$; there is no coalescence, and the dispersion is dilute, $1-\varepsilon_d = 1$ (CHOSEN). For every size,
#
# $$n(v)\,[1 + \tau\,\Omega(v)] = n_{in}(v) + \tau\int_v^{v_0}\omega(v/v';v')\,\frac{n(v')}{v'}\,dv'.$$
#
# Each breakage removes one parent and adds the daughters $f$ and $1-f$. The page solves this on fixed
# pivots (the method of `J2.4`): geometric pivots, each daughter shared between its two neighbours so
# that number and mass are kept. Daughters below the first pivot go to it with their mass, not their number.
# The second route is the adjoint equation: $a_m(v)$, the expected exit sum of $v^m$ per bubble fed at size
# $v$, divided by $v^m$, solves a Volterra equation on a different grid (Chebyshev collocation). Both routes call the same kernel
# function, so their agreement tests the balance and not the kernel.

# %%
BB = M.BreakageBalance(K0, 41, 11.4)
_gap = BB.jacobian_gap(1.0)
assert _gap < 1e-6
print(f"check_jacobian on 41 pivots: relative mismatch below 1e-6 (here {_gap:.1e})")
print("lambda_min/lambda_d, tau (s): d32 (mm) fixed pivot and adjoint; number per fed bubble, fixed pivot and adjoint")
for t in B["table"]:
    print(f"  {t['r']:5.1f} {t['tau']:4g}: {t['d32'] * 1e3:9.5f} {t['d32_adj'] * 1e3:9.5f}   {t['number']:10.3f} {t['number_adj']:10.3f}")
x = B["x"]
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for r, c in ((0.0, "C0"), (11.4, "C1"), (31.4, "C3")):
    y = B["sol"][r, C0.pivots[-1], 10.0]["y"]
    keep = slice(1, -1)
    ax.loglog(C0.d0 * 1e3 * x[keep] ** (1 / 3), y[keep] / (np.log(x[1] / x[0]) / 3), color=c,
              label="no eddy limit" if r == 0 else f"$\\lambda_{{min}}/\\lambda_d$ = {r:g}")
ax.set(xlabel="bubble diameter, mm", ylabel="number per fed bubble per unit $\\ln d$", ylim=(1e-1, None),
       title="Breakage only, 6 mm feed, 1 m²/s³, $\\tau$ = 10 s")
ax.legend()
fig.tight_layout()
plt.show()

# %%
_y = B["sol"][11.4, C0.pivots[-1], 10.0]["y"]
_small = C0.d0 * x ** (1 / 3) < 0.2e-3
_num, _area = (float((_y * w)[_small].sum() / (_y * w).sum()) for w in (1.0, x ** (2 / 3)))
say("**The open eddy limit.** Going from $\\lambda_{min}/\\lambda_d$ = 11.4 to 31.4 changes the Sauter mean diameter by <<a:.3f>> % at "
    "$\\tau$ = 1 s and <<b:.2f>> % at 10 s, but the number of bubbles by <<c:.1f>> % and <<d:.1f>> %. Small bubbles "
    "carry much of the number and little of the surface: with the limit 11.4 at 10 s, those below 0.2 mm are <<sn:.0f>> % of the number and <<sa:.1f>> % of the surface. With water at 20 °C the diameter changes by <<b20:.2f>> % and the number by <<d20:.1f>> % "
    "at 10 s. The changes are read from the adjoint route. At 25 °C the fixed pivot on 321 pivots gives <<fa:.3f>> % and <<fb:.2f>> % on the diameter "
    "and <<fc:.1f>> % and <<fd:.1f>> % on the number. The CHOSEN thresholds (3 % on the diameter, 10 % on the number) hold at both temperatures.",
    sn=100 * _num, sa=100 * _area, a=100 * B["c21_d32_change_tau1"], b=100 * B["c21_d32_change_tau10"], c=100 * B["c21_number_change_tau1"],
    d=100 * B["c21_number_change_tau10"], fa=100 * B["fixed_d32_change_tau1"], fb=100 * B["fixed_d32_change_tau10"],
    fc=100 * B["fixed_number_change_tau1"], fd=100 * B["fixed_number_change_tau10"], b20=100 * B20["c21_d32_change_tau10"], d20=100 * B20["c21_number_change_tau10"])
assert B20["c21_d32_worst"] < 0.03 and B20["c21_number_least"] < -0.10
say("**The factor 2.** Motivated by Fig. 5, this study doubles the Eq. 28 breakage rate and the daughter birth rates per parent, equivalent in this steady balance to "
    "doubling $\\tau$. At $\\tau$ = 1 s and without an eddy limit it lowers the Sauter mean diameter by <<a:.1f>> % (adjoint route; the fixed pivot on 321 pivots gives <<f:.1f>> %).",
    a=-100 * B["c22_change"], f=-100 * B["fixed_c22_change"])

# %% [markdown]
# ## Validation
#
# The kernel has three independent checks: the table of values computed by another script with the order of
# integration swapped and no gamma functions, the quadrature in R2, and the limits below. The balance has the
# adjoint route.

# %%
print("small drops, check of the asymptote (oil-water, 1 m2/s3, no eddy limit): Omega over the asymptote")
for um in (1, 10, 100, 380):
    print(f"  {um:4d} um: {KO.total(um * 1e-6, 1.0) / M.small_drop_rate(KO, um * 1e-6, 1.0):.5f}")
print("large bubbles: first interval and eta v(1/2) as b falls towards the limit "
      f"({B['c16_first']:.5f}, {B['c16_etav_half']:.5f})")
for b in (1e-2, 1e-4, 1e-6, 1e-9, 1e-12):
    h, f1 = K0.shape(b)
    print(f"  b = {b:g}: {f1:.5f} {h:.5f}")
print("fixed pivot against the adjoint, relative error of d32 on 81, 161, 321 pivots; order against the adjoint; self-convergence order")
for t in B["table"]:
    print(f"  r {t['r']:4.1f} tau {t['tau']:3g}: " + " ".join(f"{e:.2e}" for e in t["err"])
          + "   " + " ".join(f"{o:.3f}" for o in t["orders"]) + f"   {t['self_order']:.3f}")
say("**Fixed pivot against the adjoint.** Two definitions of the order of $d_{32}$ are printed. Against the adjoint value the "
    "18 orders run from <<a:.3f>> to <<b:.3f>> (window 1.70 to 2.0, fixed for this definition before the run), and the largest error on "
    "321 pivots is <<e:.2e>> (threshold 5e-4). From the three grids alone they run from <<sa:.3f>> to <<sb:.3f>>. Across the baseline cases, "
    "the values extrapolated from the three grids agree with the adjoint to within a maximum relative difference of <<x:.1e>>. "
    "The window and the error bound are examined at 20 °C below.",
    a=B["c20_order_min"], b=B["c20_order_max"], e=B["c20_err_max"], sa=B["c20_self_min"], sb=B["c20_self_max"],
    x=B["c20_extrap_gap"])
_o20 = [(o, t) for t in B20["table"] for o in t["orders"]]
_in20 = [o for o, _ in _o20 if 1.70 <= o <= 2.0]
_low20 = min(_o20, key=lambda q: q[0])
_fine = M.adjoint(K0, C0.r_high, (10.0,), n=96, nq=48)[10.0]
_ad = max(abs(_fine[q] / B["adj"][C0.r_high][10.0][q] - 1) for q in ("d32", "number"))
print("first pivot placed so that lambda_min (limit 31.4, 10 s) lies on a pivot of the 81-pivot grid (th = 0) or halfway (th = 0.5):")
print("  water   th   first pivot   error on 81, 161, 321 pivots     orders 81-161, 161-321")
for t in B["onpivot"]:
    print(f"  {t['water']:6s} {t['th']:4.1f}  {t['v1']:.3e}   " + " ".join(f"{e:.2e}" for e in t["err"])
          + "      " + " ".join(f"{o:.3f}" for o in t["orders"]))
_hw = {t["water"]: min(t["orders"]) for t in B["onpivot"] if t["th"] == 0.5}
say("**The window at 20 °C.** <<k:d>> of the 18 orders stay in the window at 20 °C (<<a20:.3f>> to <<b20:.3f>>; outside it: <<nm:d>>). The lowest, "
    "<<o20:.3f>>, is for the limit <<rm:.1f>> at <<tm:.0f>> s; the largest error on 321 pivots is <<e20:.2e>>. The grid-placement test above was added after the miss. At the upper limit and 10 s, "
    "placing $\\lambda_{min}$ on a pivot of the 81-pivot grid gives a lowest order over both temperatures of <<on:.3f>> (window 1.70 to 2.0), and placing it "
    "halfway between two pivots of that grid gives lowest orders of <<h25:.3f>> at 25 °C and <<h20:.3f>> at 20 °C. So whether the order passes or misses "
    "depends on where $\\lambda_{min}$ falls on the grid, and the error bound is the robust statement: the largest error on 321 pivots over the four runs is "
    "<<oe:.2e>> (threshold 5e-4). At the upper limit of 60 the break table also misses the order window and exceeds the 321-pivot error bound. "
    "At 25 °C, the upper limit and 10 s, the adjoint diameter and number change by less than <<ad:.0e>> relative from 64 to 96 collocation points with 1.5 times "
    "the quadrature points (maximum <<adh:.1e>>).",
    k=len(_in20), a20=min(_in20), b20=max(_in20), nm=18 - len(_in20), o20=_low20[0], rm=_low20[1]["r"], tm=_low20[1]["tau"],
    e20=B20["c20_err_max"], on=B["c20_onpivot_order_min"], h25=_hw["25 C"], h20=_hw["20 C"], oe=B["c20_onpivot_err_max"], ad=2e-8, adh=abs(_ad))
assert abs(_ad) < 2e-8
_pbe = [n for n in CHECK if n.startswith("pbe_")]
say("**What the balance rows of the check table are.** The <<n:d>> balance rows of the check table come from the same adjoint scheme (the same panels and "
    "collocation points) with the gamma form of the kernel and check transcription. They agree "
    "within their tolerance <<x:.0e>> (worst deviation <<xh:.1e>>). In the 25 °C upper-limit case at 10 s, refining the adjoint grid and quadrature changes the diameter and number by up to about <<y:.0e>> relative. The independent check of the balance is the fixed pivot against the "
    "adjoint. These two routes share `Kernel.partial`, the factor of Eq. 28 and $\\lambda_d$, and nothing of the discretisation.",
    n=len(_pbe), x=max(r for n, r in zip(_tab.name, _tab.rtol) if n in _pbe), xh=max(abs(CHECK[n]) for n in _pbe), y=abs(_ad))
say("**Identities (they hold by construction and test the coding only).** Mass out over mass in differs from 1 by less than $10^{-5}$ on the pivots "
    "(here <<m:.1e>>; the gap is the difference between the quadrature sums for $f$ and for $1-f$) and by less than $10^{-11}$ in the adjoint "
    "(here <<am:.1e>>). The largest bubble gives <<n:.6f>> daughters per breakage with the limit 11.4. At 10 s without an eddy limit, the 321-pivot number is <<nd:.2f>> % "
    "below the adjoint value. The pivot scheme retains only the mass of daughters below the first pivot.",
    m=B["c23_mass"], am=B["adj_mass"], n=M.BreakageBalance(K0, 81, 11.4).daughters(),
    nd=-100 * [t for t in B["table"] if t["r"] == 0 and t["tau"] == 10][0]["number_err"])

# %% [markdown]
# ### Claims and break table
#
# Each claim below is registered with its check. The break table injects one defect or one competing reading at
# a time and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_c3", "value", V(1e-6)),
    ("c1_c4", "value", V(1e-6)),
    ("c1_c4_rounded_inputs", "value", V(1e-6)),
    ("c1_c3_round", "value", V(1e-9)),
    ("c1_c4_round", "value", V(1e-9)),
    ("c1_c4_rounded_round", "value", V(1e-9)),
    ("c2_gamma_gap", "bound", dict(max=1e-10, basis="tolerance", note="gamma form against scipy quad, 52 cases")),
    ("c2_edge_exponent", "bound", dict(min=-0.486, max=-0.483, basis="theory", note="-16/33")),
    ("c2_edge_weight_ratio", "value", V(1e-6)),
    ("id_symmetry", "bound", dict(max=1e-12, basis="identity", note="c_f(f) = c_f(1 - f)")),
    ("c3_fig1_rms_25", "bound", dict(max=0.03, basis=CH, note="DIGITISED Fig. 1, 16 circles; 6 px")),
    ("c3_fig1_rms_20", "bound", dict(max=0.03, basis=CH, note="the same with water at 20 C")),
    ("c3_fig1_px", "value", V(1e-4)),
    ("c3_fig1_inside_25", "exact", dict(margin=B["c3_fig1_inside_margin_25"], min_margin=1e-4, note="of 16 DIGITISED circles within the sidecar reading error 0.01, water at 25 C; margin in eta v")),
    ("c4_fig2_rms_25", "bound", dict(max=0.005, basis=CH, note="DIGITISED Fig. 2, 40 bars; 4 px")),
    ("c4_fig2_rms_20", "bound", dict(max=0.005, basis=CH, note="the same with water at 20 C")),
    ("c5_last_d6e1", "value", V(1e-6)),
    ("c5_last_max", "bound", dict(max=0.065, basis=CH, note="0.065 rounds to the printed 0.07")),
    ("c6_ratio_mean", "bound", dict(min=1.95, max=2.05, basis=CH, note="DIGITISED Fig. 5 over Eq. 28, 48 points")),
    ("c6_ratio_min", "value", V(1e-5)),
    ("c6_ratio_max", "value", V(1e-5)),
    ("c7_rate_change", "bound", dict(max=0.03, basis=CH, note="rate change 11.4 to 31.4, worst of 6 conditions")),
    ("c7_first_change", "value", V(1e-5)),
    ("c7_change_small", "value", V(1e-6)),
    ("c8_order_last", "bound", dict(min=17 / 6, max=3.0, basis="theory", note="order against the exact reference; law 17/6")),
    ("c8_falling", "exact", dict(note="falls between successive orders, of 2")),
    ("c8_self_last", "value", V(1e-5)),
    ("c9_d10_e1_mm", "value", V(1e-6)),
    ("c9_d10_e05_mm", "value", V(1e-6)),
    ("c10_change_c3_kept", "value", V(1e-6)),
    ("c10_change_alpha", "value", V(1e-6)),
    ("c10_over_limit", "bound", dict(min=5.0, basis=CH, note="beta-tilde 2.0 against the eddy limit")),
    ("c11_count", "exact", dict(margin=B["c11_margin"], min_margin=0.01, note="of 15 DIGITISED nodes of Fig. 7, nu CHOSEN")),
    ("c11_nu_needed", "bound", dict(max=2e-7, basis=CH, note="m2/s, to allow 0.10 mm; water has 0.893e-6")),
    ("c12_exponent_10um", "bound", dict(min=11 / 6, max=1.84, basis="theory", note="11/6 law")),
    ("c12_exponent_100um", "bound", dict(max=1.9, basis=CH, note="still close to the 11/6 law")),
    ("c13_ratio_100um", "bound", dict(min=1000.0, basis=CH, note="2 x Eq. 28 over DIGITISED Fig. 7 at 0.10 mm")),
    ("c14_fig7_maxdev", "bound", dict(max=0.05, basis=CH, note="decades, 15 DIGITISED nodes; 6 px")),
    ("c14_fig7_rms", "value", V(1e-4)),
    ("c14_fig6_rms", "value", V(1e-4)),
    ("c14_best_n_fig7", "exact", dict(margin=B["c14_margin_fig7"], min_margin=0.5, note="fitted integer, n = 6 to 16")),
    ("c14_best_n_fig6", "exact", dict(margin=B["c14_margin_fig6"], min_margin=0.5, note="fitted integer, n = 6 to 16")),
    ("c14_alt_fig7_rms", "value", V(1e-4)),
    ("c14_alt_fig6_rms", "value", V(1e-4)),
    ("c14_first_node", "value", V(1e-9)),
    ("c14_alt_first_node", "value", V(1e-9)),
    ("c15_above", "exact", dict(margin=B["c15_margin"], min_margin=0.1, note="of 15 DIGITISED nodes; margin in decades")),
    ("c15_margin", "value", V(1e-5)),
    ("c16_etav_half", "value", V(1e-9)),
    ("c16_first", "value", V(1e-9)),
    ("c17_min_first", "bound", dict(min=0.2, basis=CH, note="flat is 0.1")),
    ("c17_min_first_value", "value", V(1e-8)),
    ("c17_max_half", "value", V(1e-8)),
    ("c17_b_min_first", "value", V(1e-3)),
    ("c17_d_min_first_mm", "value", V(1e-3)),
    ("c17_b_max_half", "value", V(1e-3)),
    ("c18_count", "exact", dict(margin=B["c18_min_gap"], min_margin=0.005, note="of 10 deletions, DIGITISED second-hand bars")),
    ("c18_rms_ls", "value", V(1e-5)),
    ("c18_first", "value", V(1e-6)),
    ("c19_ratio_min", "bound", dict(min=1.5, basis=CH, note="oil over air rate at 0.38 and 1 mm")),
    ("c19_ratio_380um", "value", V(1e-6)),
    ("c19_ratio_1mm", "value", V(1e-6)),
    ("read_gauss_fig1", "value", V(1e-4)), ("read_gauss_fig2", "value", V(1e-4)), ("read_gauss_fig3", "value", V(1e-4)),
    ("read_gauss_fig4", "value", V(1e-4)), ("read_gauss_fig5", "value", V(1e-4)), ("read_exact_fig3", "value", V(1e-4)),
    ("read_exact_fig4", "value", V(1e-4)), ("read_exact_fig6", "value", V(1e-4)), ("read_exact_fig7", "value", V(1e-4)),
    ("read_factor1_fig5", "value", V(1e-4)), ("read_factor1_fig7", "value", V(1e-4)),
    ("c20_order_min", "bound", dict(min=1.70, basis=CH, note="order of d32 against the adjoint, 9 cases, 2 orders each")),
    ("c20_order_max", "bound", dict(min=1.70, max=2.0, basis=CH, note="the same, largest")),
    ("c20_err_max", "bound", dict(max=5e-4, basis=CH, note="relative error of d32 on 321 pivots")),
    ("c20_self_min", "value", V(1e-3)),
    ("c20_extrap_gap", "value", V(1e-2)),
    ("c20_onpivot_order_min", "bound", dict(min=1.70, max=2.0, basis=CH, note="the window of c20_order_max reused: lowest order with a pivot on lambda_min, limit 31.4 at 10 s, 25 and 20 C")),
    ("c20_onpivot_err_max", "bound", dict(max=5e-4, basis=CH, note="largest error of d32 on 321 pivots over the four runs of the pivot-position test")),
    ("c21_d32_worst", "bound", dict(max=0.03, basis=CH, note="d32, 11.4 to 31.4, tau 1 and 10 s")),
    ("c21_number_least", "bound", dict(max=-0.10, basis=CH, note="number, 11.4 to 31.4, tau 1 and 10 s")),
    ("c21_d32_change_tau1", "value", V(1e-4)),
    ("c21_d32_change_tau10", "value", V(1e-4)),
    ("c21_number_change_tau1", "value", V(1e-5)),
    ("c21_number_change_tau10", "value", V(1e-5)),
    ("c22_change", "bound", dict(max=-0.15, basis=CH, note="d32 with twice the rate, tau 1 s")),
    ("c22_change_value", "value", V(1e-5)),
    ("c23_mass", "bound", dict(max=1e-5, basis="identity", note="mass out over mass in, 321 pivots")),
]


def derive(R):
    """Claim values from a result dictionary (two claims share a source with a verdict)."""
    D = dict(R)
    for a, b in (("c17_min_first_value", "c17_min_first"), ("c22_change_value", "c22_change")):
        if b in R:
            D[a] = R[b]
    return D


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("beta-tilde = 2.0, c3 kept", replace(C0, betat=2.0), ("constants", "shapes", "rates", "small", "hesketh", "readings")),
    ("beta-tilde = 2.0, c3 from alpha", replace(C0, betat=2.0, c3_from="alpha"), ("constants",)),
    ("2.0 for 2.41 in the rounded-input c4", replace(C0, printed_betat=2.0), ("constants",)),
    ("beta = 2.41 (beta-tilde used for beta)", replace(C0, beta=2.41), ("shapes", "rates")),
    ("gamma route only: exponent 5/11 replaced by 6/11", replace(C0, gamma_p2=6 / 11), ("gamma",)),
    ("edge exponent as a weight tried on a 3 mm drop instead of 0.10 mm", replace(C0, edge_weight_d=3e-3), ("gamma",)),
    ("c_f replaced by f", replace(C0, cf_kind="f"), ("gamma", "deficit", "small")),
    ("eddy density as lambda^(-3)", replace(C0, eddy_power=3.0), ("gamma", "large")),
    ("sigma = 0.040 N/m", replace(C0, sigma_aw=0.040), ("shapes", "large")),
    ("Eq. 28 without its factor 1/2", replace(C0, half=1.0), ("rates",)),
    ("a 1.5 mm bubble at 1 m2/s3 added to the six conditions", replace(C0, c7_extra=((1.5e-3, 1.0),)), ("limit",)),
    ("small bubble of the eddy-limit test 2 mm instead of 1.5 mm", replace(C0, c7_small=(2e-3, 1.0)), ("limit",)),
    ("deficit against xi_min = 0.04 instead of no limit", replace(C0, c8_reference_xi=0.04), ("deficit",)),
    ("upper end of the eddy limit 20 instead of 31.4", replace(C0, r_high=20.0), ("limit",)),
    ("beta-tilde alternative 2.40 instead of 2.0", replace(C0, betat_alt=2.40), ("limit",)),
    ("lower end of the eddy limit 3 instead of 11.4", replace(C0, r_low=3.0), ("forbidden",)),
    ("small drops integrated with the 10-point Gauss reading", replace(C0, exponent_rule="gauss", fig7_rule="gauss"), ("small",)),
    ("Laso comparison made with the drawn curve (Gauss, factor 2)", replace(C0, laso_curve="drawn"), ("small",)),
    ("9 Gauss points per interval", replace(C0, gauss_n=9), ("small", "readings")),
    ("11 Gauss points per interval", replace(C0, gauss_n=11), ("small", "readings")),
    ("factor 1 instead of 2 on Figs. 6 and 7", replace(C0, figure_factor=1.0), ("small",)),
    ("single Gauss rule with 40 points instead of 46", replace(C0, single_n=40), ("small",)),
    ("limit shape c_f^(-5/11)", replace(C0, limit_power=5 / 11), ("large",)),
    ("Fig. 4 compared with 1 mm, 0.5 m2/s3", replace(C0, hesketh_cond=(1e-3, 0.5)), ("hesketh",)),
    ("oil-water tension set to the air-water one", replace(C0, sigma_ow=C0.sigma_aw), ("systems",)),
    ("fixed pivot only: one-point daughter cells", replace(C0, one_point=True), ("balance", "onpivot")),
    ("balance: upper eddy limit 12 instead of 31.4", replace(C0, r_high=12.0), ("balance",)),
    ("balance: upper eddy limit 60 instead of 31.4", replace(C0, r_high=60.0), ("balance",)),
    ("balance: rate factor 1.1 instead of 2", replace(C0, pbe_factor=1.1), ("balance",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** How the authors computed their figures, or that they made an error: the
# drawn curves coincide with a reading, and that is all the figures can show. That Fig. 7 is wrong for real
# drops. That Fig. 4 tests the rate. Which surface tension, density, viscosity or eddy limit the paper used.
# That the eddy limit can be ignored in general. That the missing smallest fragment is physical: the paper
# gives no endpoint value or limiting behaviour for the partial rate at $f = 0$. Anything about coalescence.

# %% [markdown]
# ## What pymrm adds
#
# Little. The kernel, its gamma form, the quadratures and the fixed pivot are NumPy and SciPy; pymrm has no
# breakage operator. It supplies `newton` for the steady balance, where one linear step with the exact
# Jacobian is enough, and the checks: `check_jacobian`, `observed_orders` and `find_roots`. The paper solves
# no population balance; that part, the limits and the scores of the readings are worked out on this page.

# %% [markdown]
# ## Reuse
#
# - **Use Eq. 28 with its factor 1/2 for a population balance with binary daughters.** Do not read rates off
#   Figs. 5 to 7.
# - **State the lower eddy limit.** `Kernel.total(d, eps, r)` and `Kernel.partial(f, d, eps, r)` take
#   $r = \lambda_{min}/\lambda_d$; `r=0` is no limit. If the number of small bubbles matters, run both ends of
#   the printed range.
# - **Integrate the first interval in $f$ with a map** such as $f = h s^5$ (`exact_rule`). A plain rule loses the
#   rate of small particles. The edge exponent $-16/33$ is no safe substitute: it holds only for $f \ll b^{-3/2}$ and only
#   without an eddy limit (R2).
# - **Another fluid pair:** set `sigma_aw`, `rho` and `nu` in `Config` and use `Kernel(cfg)`. `sigma_ow` is read only by
#   `Kernel(cfg, "ow")`; when it is changed, `Kernel(cfg)` without a system stops with an error. The dispersed phase does not
#   enter; a viscous drop needs another model.
# - **Later work:** Hagesaether, Jakobsen and Svendsen (2002), Chem. Eng. Sci. 57, 3251-3267, is a later revision of this
#   model. It was not consulted for this page.
# - **Related pages:** `J2.1` (the general population balance), `J2.6` (coagulation), `J2.7` (a kernel with a chosen
#   daughter distribution and fitted constants).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

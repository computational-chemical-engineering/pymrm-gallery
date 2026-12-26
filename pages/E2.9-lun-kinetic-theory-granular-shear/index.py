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
# title: "Lun et al. kinetic theory of granular shear flow: the printed curve fits miss the collision integrals by up to 7 %"
# description: "Works out what the printed fits, numbers and closures of Lun, Savage, Jeffrey and Chepurniy (1984) withstand. The curve fits for the shear stress and the dissipation reproduce the exact small-R series through R^3 and match the large-R limits to the precision of the printed fit constants, but for R from 0.01 to 100 they miss the integrals by up to 6.7 % for the dissipation and 1.7 % for the shear stress, beyond three significant figures, read as a relative deviation of at most half a percent (CHOSEN); R at zero restitution is 2.78 from the fits and 2.96 from the integrals, neither the printed 2.73. Both maxima lie where eq 3.17 gives e < 0; for 0 <= e <= 1 (R up to 2.96) the largest deviations are 5.5 % for the dissipation and 0.4 % for the shear stress. The checked identities among the section 4 closures (eqs 4.14-4.28) agree to round-off, and the sampled slopes of tan phi_D above nu = 0.3 at four restitution values are positive, consistent with the rise the paper reports and attributes to a failure of the model at large nu. pymrm solves a sheared granular layer between walls held at a chosen temperature, a case the paper does not pose."
# categories: [sec:E, struct:S3, struct:S10, tier:T1, data:tier6]
# date: 2026-12-20
# ---
#
# # Lun, Savage, Jeffrey and Chepurniy kinetic theory of granular shear flow
#
# **Catalog ID:** `E2.9` · **Structures:** `S3`, `S10` · **Tier:** T1
#
# Lun, Savage, Jeffrey and Chepurniy (1984) give two kinetic theories for a granular material of smooth inelastic
# spheres. Section 3 writes the collisional stresses and the dissipation of fluctuation energy in simple shear as
# integrals over the collision sphere (eqs 3.10-3.11), replaces them by curve fits (eqs 3.12-3.16), and relates the
# restitution coefficient $e$ to the ratio $R$ of the mean velocity change across one particle diameter to the root-mean-square fluctuation speed through the energy balance
# (eq 3.17). Section 3.3 compares them with other theories. Section 4 derives the closures for nearly elastic
# particles (eqs 4.14-4.28). This page computes
# the integrals and asks what the printed fits, numbers and closures withstand; with the closures, pymrm then solves a
# sheared layer between walls held at a chosen temperature, a problem the paper does not pose; it names the wall boundary conditions as needing further investigation (p. 255).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E2.9-lun-kinetic-theory-granular-shear"  # equals the page directory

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
# Imports. pymrm: construct_grad, construct_div, interp_cntr_to_stagg, NumJac and newton (the Couette layer as one
# Newton system on an (n, 2) layout), checks.find_roots (every root and extremum), checks.observed_orders (the cell
# ladder). numpy and scipy: the quadrature of the collision integrals, the fits, solve_bvp (second route).
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M
import studies as S
from studies import C0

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
# A granular material sheared fast enough behaves like a dense gas of inelastic particles: the particles' velocity
# fluctuations carry a granular temperature $T = \langle C^2 \rangle/3$, collisions transfer momentum and dissipate
# fluctuation energy. In steady homogeneous simple shear, the balance of shear work against dissipation fixes $T$. Lun et al. (1984) follow the derivations of Savage and
# Jeffrey (1981) and of Jenkins and Savage (1983) in part, as they cite them. In simple shear $u = u(y)\,e_x$ the
# dimensionless collision integrals of section 3 depend on one group,
#
# $$R = \frac{\sigma\,|du/dy|}{\langle v^2 \rangle^{1/2}} = \frac{\sigma\,|du/dy|}{(3T)^{1/2}},$$
#
# with $\sigma$ the particle diameter. The stresses and the dissipation are exact integrals over the collision sphere
# of a pair distribution that Savage and Jeffrey (1981) proposed. By the paper's account the stress differs from theirs
# only by the factor (1+e)/2, the numerical evaluation of the stress integral is unchanged and that of the dissipation is
# similar (p. 229); the paper states that its curve fits "predict the numerical results to within 3
# significant figures for all values of R" (p. 229), and that "it is only for R > 2.73 that physically possible values
# of e are obtained" (p. 230). Section 4 derives, for slightly inelastic particles in a general flow, the stress
# tensor, the flux of fluctuation energy and the dissipation rate, and evaluates them in simple shear. Of its comparison
# with the shear-cell data in section 3.3.4 the paper writes "we have tacitly assumed that the conditions of no-slip and zero flux of
# fluctuation energy were achieved at the shearing walls of the test apparatus" and "The validity of the second
# assumption is hard to establish at the present time" (p. 242).
#
# The paper gives the integral, fit and section 4 curve values in figures, with fit constants and selected numerical values in the text. The
# page therefore tests the fits against the integrals they were built to mimic, recomputes selected printed numbers, and checks the section 4 closures for consistency. Savage and Jeffrey (1981), Jenkins and Savage
# (1983), Ogawa et al. (1980), Shen (1981), Carnahan and Starling (1969), Chapman and Cowling (1970), Campbell and
# Brennen (1982) and the Savage and Sayed (1980) data are cited as the paper cites them; none was consulted.

# %% [markdown]
# ## The published model
#
# **Section 3** (pp. 228-230). With $\Phi = \tfrac{\sqrt3}{2} R\,k_x k_y$ for the unit vector $k$ along the line of
# centres (eq 3.2) and $g_0(\nu)$ of Carnahan and Starling (eq 3.3), the dimensionless stresses
# $p^* = 2p/[(1+e)\rho\nu g_0\sigma^2(du/dy)^2]$ and dissipation $\gamma^* = \gamma/[(1-e^2)\rho\nu g_0\sigma^2(du/dy)^3]$
# (eqs 3.8-3.9) are
#
# $$p^* = \frac{4\pi^{-3/2}}{R^2}\int_0^\infty\!\!\oint \zeta^2\,kk\,\mathrm{erfc}(\Phi)\,e^{-(\zeta+\Phi)^2}\,d\Omega\,d\zeta,
# \qquad
# \gamma^* = \frac{2\pi^{-3/2}}{3^{1/2}R^3}\int_0^\infty\!\!\oint \zeta^3\,\mathrm{erfc}(\Phi)\,e^{-(\zeta+\Phi)^2}\,d\Omega\,d\zeta
# \qquad (3.10\text{-}3.11)$$
#
# The paper prints $3^{1/3}$ in eq 3.11 and $\theta$ limits $0$ to $\pi$ with weight $\cos\theta$; the page reads
# $3^{1/2}$ and the full sphere (both CHOSEN, forced: see the readings below). The fits use $\rho_n = R^2/(R^2+d_n)$
# (eq 3.12):
#
# $$p^*_{xy} = -\frac{(d_3\rho_3)^{-1/2}}{5(3\pi)^{1/2}}\Big[12 + (d_3-6)\rho_3 - \big(\tfrac{285}{8008}d_3^2 - \tfrac12 d_3 + \tfrac32\big)\rho_3^2\Big] \qquad (3.15)$$
#
# $$\gamma^* = \frac{(d_4\rho_4)^{-3/2}}{(3\pi)^{1/2}}\Big[4 + (\tfrac65 d_4-6)\rho_4 + (\tfrac{9}{280}d_4^2 - \tfrac35 d_4 + \tfrac32)\rho_4^2
#   + (-\tfrac{9}{8008}d_4^3 + \tfrac{9}{560}d_4^2 - \tfrac{3}{20}d_4 + \tfrac14)\rho_4^3\Big] \qquad (3.16)$$
#
# with $d_3$ and $d_4$ chosen so that the fits reach $-32/(35\pi)$ and $8/(35\pi)$ as $R \to \infty$, and the normal
# stresses $p^*_{yy}$, $p^*_{zz}$ by eqs 3.13-3.14 with "$d_1^2 = 858(4-\pi)$" and "$d_2^2 = \tfrac{2574}{7}(4-\pi)$".
# The energy balance of simple shear (eq 3.1) gives eq 3.17, printed $e = 1 - \tfrac12 p^*_{xy}/\gamma^*$; the page
# uses $e = 1 - \tfrac12 |p^*_{xy}|/\gamma^*$ (CHOSEN, forced: $p^*_{xy} < 0$).
#
# **Section 4** (pp. 246-249), with $\eta = (1+e)/2$ and the dilute viscosity and conductivity $\mu$, $\lambda$
# (eqs 4.12-4.13), $\mu_i = \mu/(\eta(2-\eta))$, $\lambda_i = 8\lambda/(\eta(41-33\eta))$ (eqs 4.9-4.10):
#
# $$\mathbf p = \big[\rho T(1+4\eta\nu g_0) - \eta\mu_b\nabla\!\cdot\!u\big]\mathbf I - \Big\{\frac{2\mu}{\eta(2-\eta)g_0}\big(1+\tfrac85\eta\nu g_0\big)\big[1+\tfrac85\eta(3\eta-2)\nu g_0\big] + \tfrac65\mu_b\eta\Big\}\mathbf S \qquad (4.17)$$
#
# $$\mathbf q = -\frac{\lambda_i}{g_0}\Big\{\big(1+\tfrac{12}{5}\eta\nu g_0\big)\big[1+\tfrac{12}{5}\eta^2(4\eta-3)\nu g_0\big] + \frac{64}{25\pi}(41-33\eta)(\eta\nu g_0)^2\Big\}\nabla T
#   - \frac{\lambda_i}{g_0}\big(1+\tfrac{12}{5}\eta\nu g_0\big)\tfrac{12}{5}\eta(2\eta-1)(\eta-1)\frac{d(\nu^2g_0)}{d\nu}\frac{T}{\nu}\nabla\nu \qquad (4.21)$$
#
# $$\gamma = \frac{48}{\pi^{1/2}}\eta(1-\eta)\frac{\rho_p\nu^2}{\sigma}g_0T^{3/2} \qquad (4.23)$$
#
# with $\mu_b = 256\mu\nu^2g_0/(5\pi)$ (eq 4.18). In simple shear (eqs 4.24-4.28):
# $p_{xy} = -F\tfrac{5}{96}\rho_p(\pi T)^{1/2}\sigma\,du/dy$, $p_{yy} = \rho T(1+4\eta\nu g_0)$,
# $R^2 = \tfrac{1536}{5\pi}\eta(1-\eta)\nu^2g_0/F$, $\tan\phi_D = [\tfrac52\eta(1-\eta)g_0F]^{1/2}/(1+4\eta\nu g_0)$ and
# $F = (1+\tfrac85\eta\nu g_0)[1+\tfrac85\eta\nu g_0(3\eta-2)]/(\eta(2-\eta)g_0) + \tfrac{768}{25\pi}\eta\nu^2g_0$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $R$ | $\sigma\,|du/dy|/(3T)^{1/2}$ | `R` |
# | $p^*_{yy}, p^*_{zz}, p^*_{xy}, \gamma^*$ | eqs 3.10-3.11 | `M.collision_integrals` |
# | $d_1 \ldots d_4$ | fit constants | `C["d3"]`, `C["d4"]`, `M.d12` |
# | $\nu$, $g_0$ | solids fraction, eq 3.3 | `v`, `M.g0_cs` |
# | $\eta$, $F$, $\tan\phi_D$ | eqs 4.24-4.28 | `cl.eta`, `cl.F`, `cl.tanphi` |
# | $k_T$, $k_\nu$ | coefficients of $\nabla T$, $\nabla\nu$ in eq 4.21 | `cl.kT`, `cl.kv` |

# %% [markdown]
# ## Parameters and assumptions
#
# The comparisons use dimensionless quantities without assigning a physical particle size, density or shear rate. R6 uses the scales specified below. The printed
# constants are read from the data file as strings. Page choices, each labelled CHOSEN where it is used:
#
# - the integrals over the full unit sphere with $3^{1/2}$ in eq 3.11, and $|p^*_{xy}|$ in eq 3.17 (forced by the
#   misprints, see the readings);
# - the scan $R \in [0.01, 100]$, 161 points equally spaced in $\log R$, each maximum refined by a bounded maximisation
#   between the neighbours of the largest scan value;
# - "3 significant figures" read as a relative deviation of at most 5e-3, half a unit of the third digit at leading digit 1; with a
#   full unit (1e-2) both fits still fail (C1b, C2b);
# - the comparison condition of section 3.3, $\nu$ = 0.5 with $\nu^*$ = 0.64 and 0.74, as the paper takes it;
#   $\nu$ = 0.3 and 0.5 for the Chapman-Enskog ratio beside the paper's 0.2, and 0.6 for $g_0/\chi_0$;
# - section 4 at $e$ = 0.9 (one of the four $e$ of Fig. 17) and $\nu$ = 0.5 (the $\nu$ of the section 3.3 comparison); the minima for $e$ = 0.95, 0.9, 0.8 and 0.6 (Figs 13-17);
# - all of R6: steady plane Couette flow between walls $\sigma H$ apart, no gravity, no interstitial gas, the shear
#   stress fixed at $\tau/P = \tan\phi_D(\nu = 0.5, e = 0.9)$ so that the homogeneous state is $\nu_h$ = 0.5,
#   $H = 10$, walls held at $T_w = 0.9\,T_h$ (and 0.99 for the linearisation check), the wall $\nu$ from $p_{yy} = P$.

# %%
PR = dict(load_data("lun-1984-printed-numbers.csv", page=PAGE, dtype=str)[["name", "printed"]].values)
C = M.constants(PR)
print("printed: d3 =", PR["d3"], " d4 =", PR["d4"], " R(e = 0) bound", PR["R_e0"], " gamma* small R", PR["gam_small_R"],
      " Ogawa", PR["ogawa_gam_064"], PR["ogawa_gam_074"], " Jenkins-Savage R", PR["js_R0"])
print(f"CHOSEN: scan R in [{S.R_SCAN[0]:g}, {S.R_SCAN[-1]:g}], {S.R_SCAN.size} points; 3 s.f. read as rel <= "
      f"{S.FIT_THRESHOLD:g}; Couette gap H = {S.H_GAP:g}, wall temperature {S.THETA:g} (and {S.THETA_LIN:g}) of T_h, "
      f"cells {S.LADDER[0]} to {S.LADDER[-1]} doubling")

# %% [markdown]
# ## The data
#
# The paper gives no tabulated values of the integrals, fits, section 4 curves or shear-cell data used in its comparison. The fit constants of eqs 3.13-3.16 and the numbers stated in the
# text (2.73, 1.303, 0.648, 0.398, 1.83, the comparison conditions) are read from the page images into one file with a
# provenance sidecar, and every verdict on a printed number takes half a unit of its last printed digit from the
# string. A check table computed before the page was written (a separate script with numpy and scipy, no pymrm, no page code; its quadrature has the layout of the page's first route) holds the values
# the page's functions must reproduce before the first result.

# %%
meta = load_meta("lun-1984-printed-numbers.csv", page=PAGE)
print(cite_data(meta))
print(load_data("lun-1984-printed-numbers.csv", page=PAGE, dtype=str).to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# **R1-R5 call no pymrm operator.** The integrals of eqs 3.10-3.11 are quadratures: Gauss-Legendre in $k_y$ (300 nodes) times
# the trapezoid rule in the azimuth (600 nodes; 600 by 1600 for $R \ge 20$), the $\zeta$ integral in closed form. A
# second route (polar axis along $z$, $\zeta$ by Gauss-Legendre) checks them (V1). For single-root checks, including the derivative roots for the friction minima, `pymrm.checks.find_roots` searches a specified interval and the wrapper requires one returned root. Fit deviations are refined locally with scipy `minimize_scalar`.
#
# **R6, the CHOSEN Couette layer, is one pymrm Newton system.** Units: $\sigma$ for length, the uniform normal stress
# $P = p_{yy}$ for stress, $P/\rho_p$ for $T$. With $\tau$ the uniform shear stress and $\mu_s = F\tfrac{5}{96}(\pi T)^{1/2}$,
#
# $$\frac{dq}{dy} = \frac{\tau^2}{\mu_s} - \gamma, \qquad q = -k_T\frac{dT}{dy} - k_\nu\frac{d\nu}{dy}, \qquad
# \nu T(1 + 4\eta\nu g_0) = 1,$$
#
# the last the y-momentum balance, an algebraic row in every cell (S10). The unknowns $(T/T_h, \nu)$ share one
# `(n, 2)` layout; `construct_grad` gives the face gradients of both fields with Dirichlet walls ($T = T_w$,
# $\nu = \nu_w$; `a = 0`, so the outward normal does not enter), `interp_cntr_to_stagg` the face conductivities from the
# cells (the wall state at the two walls), `construct_div` with `nu = 0` (slab) the balance. The operators are built
# once per grid. `NumJac((n, 2), axes_diagonals=[0])` builds the Jacobian (the fluxes read neighbouring cells) and
# `newton` solves from $T = T_w$, $\nu = \nu_w$. Mean $\nu = \sum h\nu_i/H$, $U = \sum h\tau/\mu_{s,i}$, and $T(H/2)$ is the central cell value on odd grids and the mean
# of the two central cells on even grids. A second route solves the same problem with scipy `solve_bvp` (tol 1e-10).

# %%
_t = time.time()
RES = {}
for sn, f in S.STUDIES.items():
    _t1 = time.time()
    RES[sn] = f(PR, C0)
    TIMES[sn] = time.time() - _t1
CV = {}
for d_ in RES.values():
    CV.update(d_["_cv"])
with contextlib.redirect_stdout(io.StringIO()):     # its summary line prints a round-off digit
    _dev = assert_check_values(CV, page=PAGE)
print(f"{len(_dev)} check values met, each within its own rtol "
      f"(here worst relative deviation {max(abs(v) for v in _dev.values()):.1e})")
BASE = {}
for d_ in RES.values():
    BASE.update({k_: v for k_, v in d_.items() if not k_.startswith("_")})
_cvref = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
for k_, n_ in (("maxrel_gam", "S3_maxrel_gam"), ("maxrel_pxy", "S3_maxrel_pxy")):
    if abs(BASE[k_] / _cvref[n_] - 1) > 1e-6:
        raise RuntimeError(f"stop rule: {k_} differs from the planning value by more than 1e-6")
if "_failed" in RES["s6"]:
    raise RuntimeError("stop rule: the Couette solves failed: " + RES["s6"]["_failed"])
if BASE["c13_maxdev"] > 1e-12:
    raise RuntimeError("stop rule: the tacit walls do not give the homogeneous state")
if BASE["max_nit"] > 20:
    raise RuntimeError("stop rule: Newton needed more than 20 steps")
print("Newton iterations per pymrm solve: " + ", ".join(f"{k} {v}" for k, v in RES["s6"]["_nits"].items())
      + "; no restart logic (restarts: 0)")

# %% [markdown]
# ## Results
#
# ### R1: the fits against the integrals they mimic

# %%
_R = np.logspace(-2, 2, 400)
_ex = np.array([S.exact(r) for r in _R])
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(_R, np.abs(M.fit_gam(_R, C) / _ex[:, 3] - 1), label=r"$\gamma^*$, eq 3.16")
ax.loglog(_R, np.abs(M.fit_pxy(_R, C) / _ex[:, 2] - 1), label=r"$p^*_{xy}$, eq 3.15")
_n = M.fit_normal(_R, C, "RA")
ax.loglog(_R, np.abs(_n[0] / _ex[:, 0] - 1), "--", label=r"$p^*_{yy}$, eq 3.13 as printed")
ax.loglog(_R, np.abs(_n[1] / _ex[:, 1] - 1), ":", label=r"$p^*_{zz}$, eq 3.14 as printed")
ax.axhline(S.FIT_THRESHOLD, color="k", lw=0.8, label="3 s.f. (CHOSEN reading)")
ax.set(xlabel="R", ylabel="|fit / integral - 1|", ylim=(1e-8, 0.2))
ax.legend(fontsize=8)
plt.show()

# %%
B = BASE
say("**The curve fits of Lun, Savage, Jeffrey and Chepurniy (1984) for the shear stress and energy dissipation of a granular flow "
    "do not hold to the three significant figures the paper states for all R.** R is the velocity change by shear across one particle "
    "diameter, over the rms random velocity. Up to R = <<rh:.1f>> both fits match the paper's integrals to half a percent, our reading "
    "of three figures (CHOSEN). In the theory's steady simple shear that covers restitution coefficients down to <<el:.2f>>. From "
    "there to zero (R = <<re:.2f>>) the dissipation fit is up to <<g1:.1f>> % too low, the stress fit within <<p1:.1f>> %; beyond, "
    "errors reach <<g:.1f>> % and <<p:.1f>> %.",
    rh=B["R_half_gam"], el=B["e_half_gam_up"], re=B["R_e0_exact"], g1=100 * B["maxrel_gam_e01"], p1=100 * B["maxrel_pxy_e01"],
    g=100 * B["maxrel_gam"], p=100 * B["maxrel_pxy"])
say("- The paper states that its curve fits \"predict the numerical results to within 3 significant figures for all values of R\" "
    "(p. 229) and that \"it is only for R > 2.73 that physically possible values of e are obtained\" (p. 230).\n"
    "- A full unit of the third digit, 1 %, does not rescue the fits (C1b, C2b below). The page compares them with its own integration of "
    "the paper's integrals, not with measurements.\n"
    "- The fits reproduce the exact small-R series through R^3 and match the large-R limits to the precision of the printed fit constants.\n"
    "- Over R from 0.01 to 100 the largest deviations are <<g:.5f>> for eq 3.16 (dissipation, at R = <<gR:.2f>>) and <<p:.5f>> for "
    "eq 3.15 (shear stress, at R = <<pR:.2f>>); against the CHOSEN threshold 5e-3 the margins are <<gm:.4f>> and <<pm:.4f>> (C1, C2), "
    "against a full unit, 1e-2, they are <<gu:.4f>> and <<pu:.4f>> (C1b, C2b).\n"
    "- Eq 3.17 with the integrals gives e = <<eg:.2f>> and <<ep:.2f>> at those two R, both negative. For 0 <= e <= 1, that is R up to "
    "<<re:.2f>>, the largest deviations are <<g1:.5f>> (eq 3.16) and <<p1:.5f>> (eq 3.15), both at that end; the dissipation fit "
    "stays within 5e-3 for R up to <<rh:.2f>>, where e = <<eh:.4f>>.\n"
    "- R at e = 0 is <<rf:.2f>> from the fits and <<re:.2f>> from the integrals, neither the printed <<p273>>.\n"
    "- The page does not say why the fits miss or why the paper prints its bound.",
    g=B["maxrel_gam"], gR=B["maxrel_gam_atR"], p=B["maxrel_pxy"], pR=B["maxrel_pxy_atR"], gm=B["c1_gam_margin"],
    pm=B["c2_pxy_margin"], gu=B["c1b_gam_unit_margin"], pu=B["c2b_pxy_unit_margin"], eg=B["e_at_max_gam"],
    ep=B["e_at_max_pxy"], g1=B["maxrel_gam_e01"], p1=B["maxrel_pxy_e01"], re=B["R_e0_exact"], rh=B["R_half_gam"],
    eh=B["e_half_gam"], rf=B["R_e0_fit"], p273=PR["R_e0"])

# %% [markdown]
# The paper prints only curves of $p^*_{yy}$ and $p^*_{zz}$ (Figs 3 and 5 have a logarithmic stress axis), and eqs 3.13-3.14 admit
# several readings (next table). The headline finding uses $p^*_{xy}$ and $\gamma^*$, whose fit forms are unambiguous.

# %%
_rd = {"RA": "as printed: rho_n, d_n from the printed d_n^2", "RA2": "d_n^2 printed for d_n",
       "RB": "rho_n squared", "RC": "rho_n squared, d_1 and d_2 exchanged", "RD": "d_1 and d_2 exchanged"}
print(pd.DataFrame([dict(reading=k, meaning=v, max_rel_pyy=f"{B[f'maxrel_pyy_{k}']:.3e}",
                         max_rel_pzz=f"{B[f'maxrel_pzz_{k}']:.3e}") for k, v in _rd.items()]).to_string(index=False))
say("Of the five readings tested, only RC reproduces both $R^4$ coefficients (gap below 1e-12, here <<rc:.1e>>) and has no $R^2$ "
    "term. As printed, eq 3.13 has an $R^2$ coefficient <<c2:.4e>> where the exact series has none (C8), so the "
    "paper's \"correct to O(R4)\" (p. 230) holds only under RC. Even RC misses 3 significant figures for "
    "$p^*_{yy}$ (<<rcy:.2e>>).", rc=B["c8_rc_gap"], c2=B["c8_c2"], rcy=B["maxrel_pyy_RC"])

# %% [markdown]
# ### R2: the fit constants and the fits' series

# %%
say("The R -> infinity conditions give $d_3$ = <<d3:.6f>> (positive root found; printed <<p3>>, margin <<m3:.1e>> inside the "
    "half unit) and the smaller positive root $d_4$ = <<d4:.8f>> (printed <<p4>>, margin <<m4:.1e>>) (C3). The $d_4$ condition has a second "
    "root, <<d4l:.3f>>. With it the largest deviation of eq 3.16 found for R from 0.01 to 100 is <<gl:.4f>> (at R = <<glR:.2f>>). "
    "Expanding eqs 3.15-3.16 for small R gives the exact series of eqs 3.10-3.11 through $R^3$ for any $d_3$, $d_4$: "
    "largest relative gap of the coefficients below 1e-12 (here <<s:.1e>>) (C4, an identity of the printed fractions, labelled so: it tests "
    "the transcription, not the fits' accuracy).",
    d3=B["d3_root"], p3=PR["d3"], m3=B["c3_d3_margin"], d4=B["d4_root_small"], p4=PR["d4"], m4=B["c3_d4_margin"],
    d4l=B["d4_root_large"], gl=B["maxrel_gam_d4large"], glR=B["maxrel_gam_d4large_atR"], s=B["c4_series_gap"])

# %% [markdown]
# ### R3: R at given e

# %%
_e_ex = M.e_of_R(_ex[:, 2], _ex[:, 3])
_e_fit = M.e_of_R(M.fit_pxy(_R, C), M.fit_gam(_R, C))
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogx(_R, _e_ex, label="integrals, eqs 3.10-3.11")
ax.semilogx(_R, _e_fit, "--", label="fits, eqs 3.15-3.16")
ax.axvline(float(PR["R_e0"]), color="k", lw=0.8, label="printed 2.73")
ax.axhline(0, color="gray", lw=0.6)
ax.set(xlabel="R", ylabel="e (eq 3.17 with |p*_xy|)", xlim=(0.1, 30))
ax.legend(fontsize=8)
plt.show()
say("R where e = 0: <<rf:.4f>> from the fits and <<re:.4f>> from the integrals, against the printed 2.73 (its upper "
    "rounding edge 2.735 lies <<mf:.4f>> and <<me:.4f>> below them; C5 thresholds 0.02 and 0.10, CHOSEN). The two routes "
    "differ by <<gap:.4f>> (C6, threshold 0.10). At e = 0.9: <<f9:.5f>> and <<e9:.5f>>; at e = -0.5: <<f5:.3f>> and "
    "<<e5:.3f>>; at e = -0.8: <<f8:.3f>> and <<e8:.3f>>. Under both routes the sampled e values decrease with R, placing nonnegative restitution on the low-R side of the computed crossings in the scan. "
    "The paper's discussion of upper bounds suggests reversing the printed \"R > 2.73\" inequality. Eq 3.17 as printed, $e = 1 - \\tfrac12 p^*_{xy}/\\gamma^*$, gives e = <<ep:.4f>> at R = 2.73 "
    "(C7: above 1.5), so the page uses $|p^*_{xy}|$. With the other root of $d_4$ the fits give R(e = 0) = <<rl:.4f>>.",
    rf=B["R_e0_fit"], re=B["R_e0_exact"], mf=B["c5_fit_excess"], me=B["c5_exact_excess"], gap=B["c6_gap"],
    f9=B["R_e09_fit"], e9=B["R_e09_exact"], f5=B["R_em05_fit"], e5=B["R_em05_exact"], f8=B["R_em08_fit"],
    e8=B["R_em08_exact"], ep=B["e_printed_273"], rl=RES["s3"]["_cv"]["S3_R0_fit_d4large"])

# %% [markdown]
# ### R4: section 3.3, the other theories as the paper restates them

# %%
say("The first small-R term of eq 3.16 is <<g:.6f>> $R^{-3}$ (printed 1.303, margin <<mg:.1e>>). Ogawa et al. as "
    "restated give <<o4:.6f>> $R^{-3}$ at $\\nu^*$ = 0.64 (printed 0.648, margin <<m4:.1e>>) and <<o7:.6f>> $R^{-3}$ at "
    "0.74 (printed 0.398, margin <<m7:.1e>>): ratios <<r4:.3f>> and <<r7:.3f>> to the present theory, which the paper "
    "calls \"about ½ or ⅓\" (p. 233). Jenkins and Savage's eq 3.50 gives R(e = 0) = <<js:.6f>> (printed 1.83, margin "
    "<<mj:.1e>>) (C9: each within half a unit of its last printed digit). Ogawa et al.'s eq 3.27 gives R(e = 0) = "
    "<<og4:.3f>> and <<og7:.3f>>. Shen's eq 3.41 as printed gives <<s4:.3f>> and <<s7:.3f>> (the paper: \"R has a "
    "'physical' upper limit of about 2 when e = 0\", p. 237); balancing eq 3.38 against eq 3.39 instead gives a factor "
    "5/4 more under the root, <<d4:.3f>> and <<d7:.3f>>. The ratio of shear-stress magnitudes in eqs 3.58 and 3.60, using $g_0$ for "
    "$\\chi_0$ in eq 3.58, is <<c2:.4f>>, <<c3:.4f>>, <<c5:.4f>> at $\\nu$ = 0.2, 0.3, 0.5 (the paper: \"quite close to the "
    "present one, especially at concentrations of ν = 0.2 and higher\", p. 244). The normal stresses (3.57) with $g_0$ "
    "and (3.59) are the same expression. $g_0/\\chi_0$ at $\\nu$ = 0.6 is <<gc:.3f>>.",
    g=B["gam_small_R"], mg=B["c9_margin_1303"], o4=B["ogawa_coef_064"], m4=B["c9_margin_ogawa_064"],
    o7=B["ogawa_coef_074"], m7=B["c9_margin_ogawa_074"], r4=B["ogawa_ratio_064"], r7=B["ogawa_ratio_074"],
    js=B["js_R0"], mj=B["c9_margin_js"], og4=B["ogawa_R0_064"], og7=B["ogawa_R0_074"], s4=B["shen_R0_064"],
    s7=B["shen_R0_074"], d4=B["shen_R0_064_derived"], d7=B["shen_R0_074_derived"], c2=B["ce_ratio_nu0.2"],
    c3=B["ce_ratio_nu0.3"], c5=B["ce_ratio_nu0.5"], gc=B["g0_over_chi0_nu0.6"])

# %% [markdown]
# ### R5: the section 4 closures

# %%
_nu = np.linspace(0.05, 0.6, 300)
fig, ax = plt.subplots(figsize=(7, 4))
for e in S.E_FIG:
    ax.plot(_nu, S.closures(C, C0, e).tanphi(_nu), label=f"e = {e:g}")
ax.axvline(float(PR["tanphi_nu"]), color="k", lw=0.8)
ax.set(xlabel=r"$\nu$", ylabel=r"$\tan\phi_D$, eq 4.27")
ax.legend(fontsize=8)
plt.show()
say("Eq 4.17 is the sum of eqs 4.14 and 4.15 term by term, eq 4.21 the sum of eqs 4.19 and 4.20, eq 4.27 the ratio "
    "of the shear-stress magnitude in eq 4.24 to the normal stress in eq 4.25 with T from eq 4.26, and eq 4.26 the balance of eq 3.1 with eqs 4.23-4.24. The largest relative "
    "gap is below 1e-13 (here <<id:.1e>>) at the tested $\\nu$ in [0.05, 0.6] and five values of e (C10, identities, labelled so). At e = 0.9, "
    "$\\nu$ = 0.5: F = <<F:.4f>>, R = <<R:.5f>>, $\\tan\\phi_D$ = <<t:.5f>>. $\\tan\\phi_D$ has its minimum at $\\nu$ = "
    "<<a95:.4f>>, <<a9:.4f>>, <<a8:.4f>>, <<a6:.4f>> for e = 0.95, 0.9, 0.8, 0.6 (roots of the derivative). For $\\nu$ > 0.3 within the sampled range, "
    "the smallest checked slope is <<sl:.4f>> (C11). The paper states \"they show an increase in tan "
    "φd with increasing ν for ν > 0.3\" (p. 254), sets this rise against the decrease of tan φD with ν in the simulations of Campbell and Brennen and in the shear-cell data of Savage and Sayed, and calls the discrepancy \"no doubt a failure of the present model at large ν\" (p. 254). The instability of section 4.2.2, \"unstable for small values of ν "
    "where ∂pyy/∂ν < 0\" (p. 251), sets in at $\\nu_c$ = <<nc:.6f>> at e = 0.9 (root of the derivative at fixed shear "
    "rate; the paper prints no value) (C12). Eq 4.41 with $a_1T^{3/2}/\\sigma$ (the printed bracket is not "
    "dimensionless) gives peak heights <<p5:.4f>> and <<p3:.4f>> at e = 0.8 for $\\nu$ = 0.5 and 0.3, and eq 4.42 with "
    "$\\alpha$ = 1 gives <<pj:.4f>>; the page does not compare them with Fig. 18.",
    id=B["c10_identity_gap"], F=B["F_05"], R=B["R_05"], t=B["tanphi_05"], a95=B["argmin_tanphi_e0.95"],
    a9=B["argmin_tanphi_e0.9"], a8=B["argmin_tanphi_e0.8"], a6=B["argmin_tanphi_e0.6"], sl=B["c11_min_slope"],
    nc=B["nu_c"], p5=B["peak18_05"], p3=B["peak18_03"], pj=B["peak18_js"])

# %% [markdown]
# ### R6 (pymrm, CHOSEN problem): a sheared layer between walls held at 0.9 of the homogeneous temperature
#
# The paper does not pose this problem. With the paper's tacit wall conditions of no slip and zero fluctuation-energy flux, the
# homogeneous simple-shear state is a solution. C13 checks recovery from a perturbed start. The wall condition $T_w = 0.9\,T_h$, the gap
# $H = 10$ and $\tau/P$ are the page's choices; the paper names wall conditions as open ("The appropriate boundary
# conditions for flows adjacent to solid boundaries and 'free' surfaces require further investigation", p. 255).

# %%
_lad, _vals, _ord, _res, _sols, _bvp = RES["s6"]["_ladder"]
_s = _sols[_lad[-1]]
_p = _s.p
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
_yb = np.linspace(0, S.H_GAP, 201)
axs[0].plot(_s.x_c, _s.x[:, 0], label="pymrm, n = 1600")
_lin = _p.linear_solution(S.THETA)
_ell = _lin["ell"]
axs[0].plot(_yb, 1 + (S.THETA - 1) * np.cos((_yb - S.H_GAP / 2) / _ell) / np.cos(S.H_GAP / (2 * _ell)), "--",
            label="linearised")
axs[0].set(xlabel="y / sigma", ylabel="T / T_h")
axs[1].plot(_s.x_c, _s.x[:, 1])
axs[1].set(xlabel="y / sigma", ylabel=r"$\nu$")
axs[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
say("With adiabatic walls Newton returns the homogeneous state from a 2 % perturbed start: largest $|T/T_h - 1|$ "
    "below 1e-12 (here <<td:.1e>>) (C13, an identity of the closures, labelled so). With the walls held at $T_w = 0.9\\,T_h$, the centre "
    "cools more than the walls: $(T_h - T(H/2))/(T_h - T_w)$ = <<cr:.4f>> (C14, threshold 1.1). The linearised "
    "temperature deviation has the shape $\\cos((y - H/2)/\\ell)$, scaled to the imposed wall deviation, with $\\ell = (k_{eff}/S')^{1/2}$ = <<ell:.4f>>, because the source grows with "
    "T along the isobar, $S'$ = <<sp:.5f>> > 0; $S' = (2\\tau/\\mu_s)(d\\tan\\phi_D/d\\nu)|d\\nu/dT|$ to below 1e-12 (here <<c15:.1e>>) "
    "(C15, an identity of the closures), so $S' > 0$ exactly where $\\tan\\phi_D$ rises with $\\nu$, as at $\\nu_h$ = 0.5. "
    "The amplification therefore rests on the rise of $\\tan\\phi_D$ that the paper calls \"no doubt a failure of the present "
    "model at large ν\" (p. 254); R6 shows what the closures do in the dense range where the paper attributes the rise of tan phi_D with nu to a failure of its model, not what a granular layer does. "
    "The linear problem is singular at $H = \\pi\\ell$ = <<pe:.3f>>; the page "
    "stays at H = 10. At n = 1600: mean $\\nu$ = <<nb:.6f>>, $U/U_h$ = <<uu:.4f>>, $\\tan\\phi_D$(mean $\\nu$) - $\\tau$ = "
    "<<tm:.3e>>, energy flux into the layer at each wall <<q0:.5f>> (in units of $P(P/\\rho_p)^{1/2}$).",
    td=B["c13_maxdev"], cr=B["c14_ratio"], ell=B["ell"], sp=B["Sp"], c15=B["c15_identity_gap"], pe=B["pi_ell"],
    nb=B["nubar"], uu=B["U_over_Uh"], tm=B["tanphi_mean_minus_tau"], q0=B["q0"])

# %% [markdown]
# ## Validation
#
# V1-V3 check the quadrature, V4 the closures (C10, above), V5 the pymrm route (C13-C19).

# %%
say("**V1** Two quadratures of eqs 3.10-3.11 (the production route and the polar-axis route) and grid refinement "
    "(300 x 600 against 600 x 1600) at R = 0.5, 2.73, 4.22, 7.08 and 20 give a largest relative gap below 1e-12 (here <<v1:.1e>>). "
    "**V2** At R = 1000, the largest relative gap between the integrals and the printed limits 12/35, 4/35, -32/(35π), 8/(35π) is <<v2:.1e>> (bound "
    "1e-4). **V3** The exact small-R series against the quadrature (Richardson in $R^2$ from "
    "R = 0.4 and 0.2): <<v3:.1e>> (bound 5e-3).", v1=B["v1_gap"], v2=B["v2_gap"], v3=B["v3_gap"])
print("pymrm ladder (theta = 0.9): n, mean nu, U, T(H/2), Newton iterations, companion")
for n_, v_ in zip(_lad, _vals):
    print(f"  {n_:5d}  {v_[0]:.12f}  {v_[1]:.10f}  {v_[2]:.12f}  {_res[n_]['nit']}  (here {_res[n_]['companion']:.1e})")
print("observed orders (consecutive triples):")
for j_, k_ in enumerate(("mean nu", "U", "T(H/2)")):
    print(f"  {k_:8s} " + " ".join(f"{x_:.4f}" for x_ in _ord[:, j_]))
say("**V5** Observed orders on the four finest triples (window [1.95, 2.05], fixed before the run, per quantity): mean "
    "$\\nu$ <<o1:.4f>> to <<o2:.4f>>, U <<o3:.4f>> to <<o4:.4f>>, T(H/2) <<o5:.4f>> to <<o6:.4f>> (C16). The first triple of T(H/2) is not used: n = 25 is odd, so T(H/2) is a cell value there and the mean of two cells on the even grids. Richardson "
    "values from n = 800 and 1600 against `solve_bvp`: each below 1e-9 (here <<g1:.1e>>, <<g2:.1e>>, <<g3:.1e>>) (C17). The "
    "discrete energy balance $|\\sum h S_i - (q_N - q_0)|/\\max|q|$ stays below 1e-10 on every level (C18) (here <<cm:.1e>> at most), "
    "and the finest difference is more than 1e3 times the change of the quantities when Newton restarts from the "
    "converged state perturbed by 1e-9 (here <<fl:.1e>> times). The nonlinear-minus-linear gap of mean $\\nu$, relative to its "
    "deviation, is <<l9:.4f>> at $T_w = 0.9\\,T_h$ and <<l99:.5f>> at 0.99. The ratio <<lr:.2f>> (C19, window [8, 12]) is consistent with first-order "
    "scaling in the wall-temperature deviation.",
    o1=B["order_min_nubar"], o2=B["order_max_nubar"], o3=B["order_min_U"], o4=B["order_max_U"],
    o5=B["order_min_Tc"], o6=B["order_max_Tc"], g1=B["c17_gap_nubar"], g2=B["c17_gap_U"], g3=B["c17_gap_Tc"],
    cm=B["companion_max"], fl=B["finest_diff_over_floor"], l9=B["lin_gap09"], l99=B["lin_gap099"], lr=B["c19_ratio"])

# %% [markdown]
# ### Claims
#
# The value claims use relative tolerances of 1e-9 for the fit-constant roots and the listed closed-form and printed-number calculations, 1e-6 for the fit deviations, R and $\nu$ roots and most pymrm outputs, and 1e-4 for the maximum locations and the finest-grid friction difference. Verdicts are bounds on their margins with the
# thresholds fixed before the run (CHOSEN); identities are labelled so, and the break table perturbs eq 4.21 in the pooled identity check.

# %%
V9 = ["d3_root", "d4_root_small", "d4_root_large", "c8_c2", "e_printed_273", "gam_small_R",
      "ogawa_coef_064", "ogawa_coef_074", "ogawa_ratio_064", "ogawa_ratio_074", "ogawa_R0_064", "ogawa_R0_074",
      "shen_R0_064", "shen_R0_074", "shen_R0_064_derived", "shen_R0_074_derived", "js_R0", "ce_ratio_nu0.2",
      "ce_ratio_nu0.3", "ce_ratio_nu0.5", "g0_over_chi0_nu0.6", "F_05", "R_05", "tanphi_05", "peak18_05",
      "peak18_03", "peak18_js", "Sp", "ell", "pi_ell"]
for n_ in V9:
    claims.value(n_, B[n_], rtol=1e-9)
V6 = (["maxrel_gam", "maxrel_pxy", "maxrel_gam_d4large", "maxrel_gam_e01", "maxrel_pxy_e01", "R_half_gam", "e_half_gam", "e_half_gam_up"] + [f"maxrel_{k}_{r}" for r in M.READINGS
                                                            for k in ("pyy", "pzz")]
      + [f"R_{t}_{r}" for t in ("e0", "e09", "em05", "em08") for r in ("exact", "fit")]
      + [f"argmin_tanphi_e{e:g}" for e in S.E_FIG]
      + ["nu_c", "nubar", "U_over_Uh", "q0", "c14_ratio", "lin_gap09", "lin_gap099"])
for n_ in V6:
    claims.value(n_, B[n_], rtol=1e-6)
for n_ in ("maxrel_gam_atR", "maxrel_pxy_atR", "maxrel_gam_d4large_atR", "e_at_max_gam", "e_at_max_pxy"):
    claims.value(n_, B[n_], rtol=1e-4, note="location of a maximum")
claims.value("tanphi_mean_minus_tau", B["tanphi_mean_minus_tau"], rtol=1e-4, note="a difference at n = 1600")
CH = "threshold fixed before the run (CHOSEN)"
CH2 = "second reading, added after the first run (CHOSEN)"
BOUNDS = [  # name, min, max, basis, note
    ("c1_gam_margin", 0.0, None, "chosen", "largest deviation of eq 3.16 minus 5e-3; " + CH),
    ("c2_pxy_margin", 0.0, None, "chosen", "largest deviation of eq 3.15 minus 5e-3; " + CH),
    ("c1b_gam_unit_margin", 0.0, None, "chosen", "largest deviation of eq 3.16 minus 1e-2, a full unit of the third digit; " + CH2),
    ("c2b_pxy_unit_margin", 0.0, None, "chosen", "largest deviation of eq 3.15 minus 1e-2, a full unit of the third digit; " + CH2),
    ("c3_d3_margin", 0.0, None, "chosen", "half unit of the printed d3 minus |root - printed|"),
    ("c3_d4_margin", 0.0, None, "chosen", "half unit of the printed d4 minus |root - printed|"),
    ("c4_series_gap", None, 1e-12, "identity", "fit series against the exact series through R^3, any d (transcription check)"),
    ("c5_fit_excess", 0.02, None, "chosen", "R(e = 0) of the fits minus 2.735; " + CH),
    ("c5_exact_excess", 0.10, None, "chosen", "R(e = 0) of the integrals minus 2.735; " + CH),
    ("c6_gap", 0.10, None, "chosen", "R(e = 0) integrals minus fits; " + CH),
    ("c8_margin", 0.0, None, "chosen", "|R^2 coefficient of eq 3.13| minus 1e-4; " + CH),
    ("c8_rc_gap", None, 1e-12, "identity", "reading RC against both exact R^4 coefficients"),
    ("c9_margin_1303", 0.0, None, "chosen", "half unit minus |computed - printed|"),
    ("c9_margin_ogawa_064", 0.0, None, "chosen", "half unit minus |computed - printed|"),
    ("c9_margin_ogawa_074", 0.0, None, "chosen", "half unit minus |computed - printed|"),
    ("c9_margin_js", 0.0, None, "chosen", "half unit minus |computed - printed|"),
    ("c10_identity_gap", None, 1e-13, "identity", "section 4 sums and ratios (transcription check)"),
    ("c11_min_slope", 0.0, None, "chosen", "smallest d tan phi_D/d nu on [0.3, 0.6], four e; " + CH),
    ("c13_maxdev", None, 1e-12, "identity", "adiabatic walls give the homogeneous state (transcription check)"),
    ("c15_identity_gap", None, 1e-12, "identity", "S' against (2 tau/mu_s)(d tan phi_D/d nu)|d nu/dT|"),
    ("v1_gap", None, 1e-12, "tolerance", "two quadrature routes and grid doubling"),
    ("v2_gap", None, 1e-4, "theory", "R = 1000 against the limits; tail 1/R^2"),
    ("v3_gap", None, 5e-3, "theory", "series against quadrature, Richardson in R^2"),
    ("companion_max", None, 1e-10, "chosen", "discrete energy balance over max|q|, every level; " + CH),
    ("finest_diff_over_floor", 1e3, None, "theory", "finest ladder difference over the Newton restart change"),
    ("c17_gap_nubar", None, 1e-9, "chosen", "Richardson(800, 1600) against solve_bvp; " + CH),
    ("c17_gap_U", None, 1e-9, "chosen", "Richardson(800, 1600) against solve_bvp; " + CH),
    ("c17_gap_Tc", None, 1e-9, "chosen", "Richardson(800, 1600) against solve_bvp; " + CH),
    ("c14_margin", 0.0, None, "chosen", "(T_h - T(H/2))/(T_h - T_w) minus 1.1; " + CH),
    ("c19_ratio", 8.0, 12.0, "theory", "first order of the linearisation in (theta - 1); window fixed before the run"),
]
B["c14_margin"] = B["c14_ratio"] - 1.1
for k_ in ("nubar", "U", "Tc"):
    BOUNDS += [(f"order_min_{k_}", 1.95, None, "theory", "second-order scheme, four finest triples"),
               (f"order_max_{k_}", None, 2.05, "theory", "second-order scheme, four finest triples")]
for n_, lo_, hi_, b_, note_ in BOUNDS:
    claims.bound(n_, B[n_], min=lo_, max=hi_, basis=b_, note=note_)
claims.says("7 %", "maxrel_gam")
print(f"{len(claims.metrics)} claims registered")

# %% [markdown]
# ### The break table
#
# The first row reruns the clean configuration. Each other row injects one defect through a configuration field,
# everywhere that field enters, and reruns the studies that read it. A row that applies a defect to one route or one
# check only says so in its label.

# %%
ROWS = [  # (label, configuration)
    ("control: clean rerun", C0),
    ("scan only R <= 0.5 and R >= 40", replace(C0, scan="tails")),
    ("eq 3.15: 285/8000 for 285/8008", replace(C0, const=(("pxy_c2", "285/8000"),))),
    ("eq 3.16: 9/8000 for 9/8008", replace(C0, const=(("gam_c3a", "9/8000"),))),
    ("eq 3.16: 9/208 for 9/280", replace(C0, const=(("gam_c2a", "9/208"),))),
    ("eq 3.11: 3^(1/3) as printed", replace(C0, root3=3 ** (1 / 3))),
    ("e(R) from the first terms (3.47)-(3.49) in both routes", replace(C0, first_terms=True)),
    ("d4 = the other root of its condition", replace(C0, d4_large=True)),
    ("C7 check only: eq 3.17 with |p*_xy|", replace(C0, printed_abs=True)),
    ("C8 check only: eq 3.13 read with rho^2", replace(C0, c8_reading="RB")),
    ("eqs 3.13-3.14: 885 for 858 and 2574/5 for 2574/7", replace(C0, const=(("d1sq_factor", "885"),
                                                                             ("d2sq_factor", "2574/5")))),
    ("Ogawa et al.: psi1 for psi3", replace(C0, ogawa_psi="psi1")),
    ("eq 3.50: 3 for 10/3", replace(C0, const=(("js_c", "3"),))),
    ("comparison nu 0.55 for 0.5", replace(C0, const=(("nu_cmp", "0.55"),))),
    ("g0 = 1 in sections 3.3 and 4 and in R6", replace(C0, g0_one=True)),
    ("Fig. 18 e = 0.9 for 0.8", replace(C0, const=(("e_fig18", "0.9"),))),
    ("eq 4.21: 64/25 for 64/(25 pi)", replace(C0, c64=64 / 25)),
    ("768/(25 pi) dropped from mu_s in the energy source", replace(C0, drop768_source=True)),
    ("C13 check only: wall energy flux 1e-4", replace(C0, wall_flux=1e-4)),
    ("homogeneous state nu_h = 0.18", replace(C0, nu_h=0.18)),
    ("pymrm route only: source x (1 + h/H)", replace(C0, fv_src_h=1.0)),
    ("pymrm route only: k_nu = 0", replace(C0, fv_drop_kv=True)),
    ("pymrm route only: finest level solved at n = 800", replace(C0, fv_repeat_finest=True)),
    ("pymrm route only: ladder n - 10 cells, ratio 2 assumed", replace(C0, fv_n_offset=-10)),
    ("companion sum only: tau of e = 0.95", replace(C0, tau_sum_e=0.95)),
    ("linear closed form with cosh (sign of S' flipped)", replace(C0, lin_cosh=True)),
    ("V1 check only: 30 azimuthal nodes in the first route", replace(C0, v1_nf=30)),
]
_t = time.time()
claims.define_rows([r_ for r_, _ in ROWS])
BREAK, CRASH, T_ROW = [], set(), {}
for row, cfg in ROWS:
    _tr = time.time()
    ctl = row.startswith("control")
    Mb = {}
    for sn, f in S.STUDIES.items():
        if not (ctl or S.changed(cfg, sn)):
            Mb.update(RES[sn])
            continue
        try:
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                out_ = f(PR, cfg)
        except (ValueError, RuntimeError, ZeroDivisionError) as e:
            print(f"{row} [{sn}]: {type(e).__name__}: {str(e)[:90]}")
            CRASH.add(row)
            continue
        if "_failed" in out_:
            print(f"{row} [{sn}]: {out_['_failed']}")
            CRASH.add(row)
        Mb.update(out_)
    if "c14_ratio" in Mb:
        Mb["c14_margin"] = Mb["c14_ratio"] - 1.1
    for name in claims.metrics:
        x_ = Mb.get(name, None)
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    T_ROW[row] = time.time() - _tr
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
_bad = [(r_, m_) for r_, m_, c_ in BREAK if r_.startswith("control") and c_]
assert not _bad, f"a control row failed a claim: {_bad}"
print(f"{'injected defect':<56} {'claims failed':>13}")
for r_, _ in ROWS:
    print(f"{r_[:56]:<56} {sum(by_row.get(r_, [])):13d}   (here {T_ROW[r_]:.1f} s)")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}; rows with a study that raised: {', '.join(sorted(CRASH)) or 'none'}")
_verdicts = {"C1 (scan)": "c1_gam_margin", "C2 (scan)": "c2_pxy_margin", "C3 (285/8000)": "c3_d3_margin",
             "C4 (9/208)": "c4_series_gap", "C5 (first terms)": "c5_fit_excess", "C6 (other d4)": "c6_gap",
             "C7 (|p*_xy|)": "e_printed_273", "C8 (rho^2)": "c8_margin", "C11 (g0 = 1)": "c11_min_slope",
             "C14 (nu_h 0.18)": "c14_margin", "C16 (source x (1 + h/H))": "order_min_nubar",
             "C19 (cosh)": "c19_ratio"}
print("verdict rows: " + "; ".join(f"{k} caught" if any(m_ == v and c_ for _, m_, c_ in BREAK) else f"{k} NOT caught"
                                    for k, v in _verdicts.items()))
print(f"\nrun time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** Why the fits miss the integrals, or why the paper prints 2.73: the page computes
# that neither route gives it and names no cause. That the paper's figures were drawn from the fits or from the
# integrals. That the paper is wrong beyond the misprints listed in the README, each with the evidence computed here.
# Any agreement with the Savage and Sayed data: the Savage and Sayed experiments left e unmeasured ("the values of e were not
# measured", p. 239), and the page leaves their data unused. The paper states that eqs 4.14-4.21 reduce to the classical dense hard-sphere results as $e \to 1$. The page leaves that limit unchecked. Anything about two-fluid codes or later kinetic theories. For R6: that the closures hold at $\nu$ = 0.5, in the range where the paper attributes the rise of tan phi_D with nu to a failure of its model, that real walls
# hold the granular temperature at 0.9 of the homogeneous one, that the layer behaves so at any gap other than
# H = 10, that the oscillatory response or the length $\pi\ell$ is new, or that the paper solves this problem.

# %% [markdown]
# ## What pymrm adds
#
# Nothing to R1-R5: they use quadrature and algebra in numpy and scipy, and `pymrm.checks.find_roots`
# for bracketed root searches. pymrm solves R6, a wall-bounded layer the paper does not pose, as one Newton system
# on an `(n, 2)` layout with the isobar as an algebraic row in every cell: `construct_grad` and `construct_div` built
# once per grid, face conductivities by `interp_cntr_to_stagg`, the Jacobian by `NumJac((n, 2), axes_diagonals=[0])`,
# `newton` converging in a few steps from the wall state. `checks.observed_orders` gives the orders of the cell
# ladder, and the discrete energy balance is the round-off companion. scipy `solve_bvp` solves the same problem as a
# second route. For R6, the calculation uses $\nu$ = 0.5, in the range where the paper attributes the rise of tan phi_D with nu to a failure of its model ("a failure of the present model at large ν", p. 254). The wall temperature and gap are the chosen values, and the calculation establishes no priority for the oscillatory response or the length $\pi\ell$. It shows what the closures do there, not what a
# granular layer does.

# %% [markdown]
# ## Reuse
#
# - The section 4 closures are in `model.Closures` (one class, the constants of eqs 4.21 and 4.28 as arguments). To
#   exchange $g_0$, pass the function and its derivative, `Closures(e, g0=f, dg0=df)`: the derivative of eq 3.3 enters the
#   energy flux and the response length, so `g0` alone raises a `ValueError`. `Couette` and `CouetteFV` take $e$, $\nu_h$, gap
#   and wall temperature as parameters. A prescribed fluctuation-energy flux, counted into the layer at both walls, is
#   set with `CouetteFV(prob, n, wall_flux=q)`.
# - The paper derives the closures for smooth, uniform, nearly elastic spheres and small gradients (pp. 245, 248, 255); interstitial
#   fluid and enduring contacts between particles are left out (p. 255). It calls the rise of the friction ratio at large $\nu$ a failure
#   of its model (p. 254), and a defect that in simple shear at fixed shear rate and constant $e$ the stresses grow without limit as
#   $\nu \to 0$ (p. 251).
# - Near the homogeneous state the response length is $\ell = (k_{eff}/S')^{1/2}$; where $\tan\phi_D$ rises with $\nu$
#   ($S' > 0$) the linear response to equal nonzero wall deviations is singular at $H = \pi\ell$. The nonlinear problem can fail well
#   before that gap. For the walls of R6 it has several steady states well below $\pi\ell$, and Newton from the wall state can stop, or
#   return a state with a hot centre without a message. For walls colder than $T_h$, start at $0.6\,\pi\ell$ or less, raise $H$ in steps of
#   $0.05\,\pi\ell$, start each solve from the previous profile (`solve(x0)`), and check that $T(H/2)$ stays below $T_w$. For walls warmer
#   than $T_h$ the state near $T_h$ can end well before $\pi\ell$.
# - The quadrature of eqs 3.10-3.11 implements the pair distribution of Savage and Jeffrey (1981) as eq 3.2 prints it, with $\mathrm{erfc}(\Phi)$ times a Maxwellian; a
#   curve fit printed beside an integral is worth checking against it, over the whole range, before it is used.
# - Related pages: E2.1 (Kunii and Levenspiel bubbling bed), E2.2 (Kato and Wen bubble assemblage), E2.3 (Grace regime
#   map), E2.4 (Thompson, Bi and Grace bubbling to turbulent model), E2.7 (Pugsley and Berruti core-annulus riser),
#   J3.6 (an `(n, 1)` membrane balance with state-dependent coefficients, the same face-interpolation pattern),
#   B1.1 (Thiele modulus, the steady diffusion-reaction balance). None of E2.1-E2.7 has a particle-phase stress, a
#   granular temperature or a restitution coefficient.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

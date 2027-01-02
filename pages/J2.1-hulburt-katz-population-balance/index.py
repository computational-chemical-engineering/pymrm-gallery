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
# title: "Population balance equation: how far Hulburt and Katz's Laguerre moment closure misses, and which adequacy guide tracks the miss"
# description: "Hulburt and Katz (1964) close the moment equations of a population balance with the leading term of a Laguerre series, outline higher-level closures and offer two guides to adequacy. On the paper's own batch case with diffusion-controlled growth, which has an exact solution, the page measures how large the closure's miss is and which guide tracks it."
# categories: [sec:J, struct:S1, struct:S11, tier:T0, data:tier6, phase:liquid-solid]
# date: 2026-12-07
# ---
#
# # Population balance equation: how far Hulburt and Katz's Laguerre moment closure misses, and which adequacy guide tracks the miss
#
# **Catalog ID:** `J2.1` · **Structures:** `S11` (the balance in the size coordinate, growth as an upwind flux), `S1` (the closed moment equations, a batch initial-value problem) · **Tier:** T0
#
# Hulburt and Katz (1964) write a number balance for particles with an internal coordinate (their size), reduce it to
# equations for the moments of the size distribution (Eq 2.15), close those exactly when growth is linear in size
# (Eq 2.17) and, for diffusion-controlled growth (Eq 3.9), close them with the leading term of a Laguerre series (Eq 3.12). They offer
# two guides to whether such a closure is adequate and give no numerical example. This page asks, on the paper's own
# batch case with nuclei of one size, **how large is the miss of the closure on the first moment, and which of the two adequacy guides tracks it?**
# That case has an exact solution (characteristics), so the miss can be measured. The answer, with the numbers of this run, is in "What the numbers say".

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J2.1-hulburt-katz-population-balance"  # equals the page directory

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
# Imports. pymrm contributes the finite-volume operators (construct_convflux_upwind, construct_div, ConvFluxTVD), newton
# (every implicit time step), observed_orders and find_roots. The closed forms, closures and second routes are in
# closed_form.py (NumPy and SciPy), the finite-volume balance in model.py.
import re
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.special import gammaln
import pymrm
from pymrm import NewtonBreakdown
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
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
# **The paper read.** Hulburt and Katz, *Some problems in particle technology: a statistical mechanical formulation*, Chem. Eng. Sci. **19**(8), 555-574 (1964), doi 10.1016/0009-2509(64)85047-8,
# was read in full from the page images (journal pages 555 to 574). It is a theory paper. **It prints no table, no figure, no numerical example and no parameter value**, so nothing on this page is compared with a number
# printed by the paper and nothing is digitised. What the page uses: the number balance in the phase space of a particle (Eq 2.5), the moment equations (Eqs 2.12 to 2.15) and their closure
# for a growth rate linear in size (Eqs 2.16, 2.17, 3.5 to 3.8); nucleation at one size (Eq 3.2); diffusional growth and the leading Laguerre closure
# (Eqs 3.9 to 3.14, pp. 563 to 564); the well-stirred vessel and its batch form (Eqs 3.16 to 3.20, 3.23, pp. 564 to 566); and the Laguerre series of the Appendix (Eqs A.1 to A.13, pp. 572 to 574).
# Sections 4 (two internal coordinates), 5 (agglomeration; the Smoluchowski closed forms are page `J2.6`) and 6 (residence times) are not built.
#
# **What the paper claims about the closure and its checks.** On p. 563 the leading term is "determined by the first three moments" and the validity of Eq 3.12 is conditional:
# "(We must here be certain that" the second moment is below twice the first moment squared over the zeroth). The paper's first guide is a consistency check (p. 564):
# the moment mu3 computed from Eq 3.14 against the one from its own moment equation (3.15), "If (3.14) is sufficiently closely satisfied" the leading term is taken as
# "a sufficiently close approximation to the underlying particle size distribution". The second guide (p. 574): carry the truncation for successive numbers l of terms and be
# "guided in our final choice of l by the stability of the earlier moments"; "This is likely to be as good a guide as any formal consistency check." On p. 564 "A modest amount of numerical experience, reinforced by the appearance of typical empirical distributions," leads the authors
# to believe "that a very small number of terms of the Laguerre series will generally be found adequate" (they print none of that experience), and on p. 560 that the moment equations for a linear growth rate "may be consistently closed off at any convenient value of n".
# The paper gives no tolerance for "sufficiently closely" or "adequate".
#
# **What the page chooses** (each choice is labelled CHOSEN where it is made): the paper's own batch case (Eq 3.23, constant g and b, p. 566) with diffusion-controlled growth (Eq 3.9) and nuclei of one size, empty at the start,
# because that case has an exact solution; a second case with growth linear in size, where the closure is exact; the judged moment, the test times, the grid and every numerical parameter.
#
# **What is not consulted.** The catalogue cites Ramkrishna (2000), *Population Balances* (a monograph, not on disk), next to the paper. It was not consulted and nothing on this page is taken from it. The page does not
# call the 1964 paper the origin of the population balance: the paper itself names earlier studies of the crystal size distribution in continuous equipment (Saeman 1956, its reference [1]) and of the diffusional growth of aerosol particles (Frisch and Collins 1952 and 1953, [2]), and refers to Cramer (1946, [5]) for orthogonal series about suitable standard distributional forms. None of these was read for this page.

# %% [markdown]
# ## The published model
#
# The paper's batch balance in a well-stirred vessel (Eq 3.18 with the feed-takeoff rate $w = 0$, constant $g$ and $b$, nuclei of one size $r_0$, Eq 3.2):
#
# $$\frac{\partial f}{\partial t} + g\,\frac{\partial\{\phi(r) f\}}{\partial r} = b\,\delta(r - r_0), \qquad \mu_n = \int r^n f\,dr, \qquad \frac{d\mu_n}{dt} = n g \langle r^{n-1}\phi(r)\rangle + b\,r_0^n \quad (3.23)$$
#
# with $\langle P\rangle = \int P f\,dr$ a total, not an average (Eq 2.13). Two growth laws are used:
#
# * **Case L**, $\phi = \beta_0 + \beta_1 r$ (Eqs 2.16, 3.5): $\langle r^{n-1}\phi\rangle = \beta_0\mu_{n-1} + \beta_1\mu_n$, so the moment equations close at every $n$ (Eqs 2.17, 3.6, 3.8).
# * **Case D**, $\phi = \beta/r$ (Eq 3.9, "as suggested by certain forms of diffusional growth analysis"): $\langle r^{n-1}\phi\rangle = \beta\mu_{n-2}$ (Eq 3.10), so the equation for $\mu_1$ needs $\mu_{-1}$ and does not close. The paper closes it with the leading term of a Laguerre series (Eq 3.12):
#
# $$\mu_{-1} = \frac{\mu_0^2\mu_1}{2\mu_1^2 - \mu_0\mu_2}\quad(3.12),\qquad \text{checked by}\quad \mu_3 = \frac{\mu_2}{\mu_0\mu_1}(2\mu_0\mu_2 - \mu_1^2)\quad(3.14)\ \text{against}\ \frac{d\mu_3}{dt} = 3 g\beta\mu_1 + b r_0^3\quad(3.15\text{ in batch form}).$$
#
# The Laguerre series of the Appendix is $f(r) = \frac{\lambda}{a}\,p^{(\lambda)}\!\left(\frac{\lambda r}{a}\right)\sum_n k_n L_n^{(\lambda)}\!\left(\frac{\lambda r}{a}\right)$ (A.5) with the Gamma weight $p^{(\lambda)}(z) = z^{\lambda-1}e^{-z}/(\lambda-1)!$ (A.1),
# $a = \mu_1/\mu_0$ and $\lambda = a^2/(\mu_2/\mu_0 - a^2)$ (A.9) make $k_1 = k_2 = 0$; the coefficients are $k_n = \sum_j (-1)^j\frac{(\lambda-1)!}{j!(n+\lambda-1-j)!}\frac{(\lambda/a)^{n-j}}{(n-j)!}\mu_{n-j}$ (A.7), and
# truncating at $n = l$ gives the nonnegative integer moments of the truncated density in terms of $\mu_0 \ldots \mu_l$ (A.12 and corrected A.13). The factorials of the non-integer $\lambda$ are read as Gamma functions. Leading term: $l = 2$ (Eq 3.12). Next level: $l = 3$, which
# needs $\mu_{-1}$ from the four moments $\mu_0 \ldots \mu_3$ (p. 564); the Appendix prints only the general A.7 and A.13, so the page derives that closure from A.13 at $n = -1$
# (the derivation holds for any $n > -\lambda$, while A.6 lists $n \ge 0$ only): $\mu_{-1} = \frac{\lambda}{a(\lambda-1)}(\mu_0 - 6k_3)$ with $k_3$ from A.7. Its sums are cross-checked against the general A.13 (Validation, V1).
#
# **Two misprints.** (M1) p. 564 prints "taking $n = \psi$ in (3.10)" for the sentence that carries the next moment $\mu_4$: it must be $n = 4$. (M2) Eq A.13 (p. 574) is printed with the factor $(m + n + \lambda - 1 - j)$ without its factorial,
# $\ldots(m+n+\lambda-1-j)\,/\,[\,j!\,(m-j)!\,(\lambda-1)!\,(m+\lambda-1-j)!\,]$ in place of $\ldots(m+n+\lambda-1-j)!\,/\,[\ldots]$. With the factorial the equation returns $\mu_0$ at $n = 0$ (the orthogonality of A.4); as printed it does not. The page evaluates both forms and
# shows the effect (Results R3, Validation V1). Everything else read from the pages (Eqs 2.15, 2.17, 3.6, 3.8, 3.10, 3.12 to 3.15, 3.20, 3.23, A.2 to A.4, A.7 to A.9) was re-derived and agrees as printed.
#
# **One sentence narrower than the paper's own equation.** The introduction (p. 556) says "If the internal coordinates do appear in the equations of motion, the reduction is no longer exact." Eq 2.17 (p. 560) closes exactly for $\phi = \beta_0 + \beta_1 r$, which does contain the internal coordinate. Case L shows that closure (R2).
#
# **Dimensionless groups** (the page's, from the printed equations). Case D: $\rho = r/r_0$, $\tau = g\beta t/r_0^2$, $m_n = \mu_n\, g\beta/(b\,r_0^{n+2})$, $f^* = f g\beta/(b r_0)$; the moment equations are $dm_n/d\tau = n\,m_{n-2} + 1$.
# Case L: $\kappa = \beta_1 r_0/\beta_0$, $\tau = g\beta_0 t/r_0$, $m_n = \mu_n\, g\beta_0/(b\,r_0^{n+1})$; $dm_n/d\tau = n(m_{n-1} + \kappa m_n) + 1$.
# **Exact solutions** (derived on this page by characteristics; the paper prints none): case D, $f^* = \rho$ on $1 \le \rho \le R = \sqrt{1 + 2\tau}$, so $m_n = (R^{n+2} - 1)/(n+2)$ for $n \ne -2$ ($m_{-1} = R - 1$, $m_0 = \tau$, $m_2 = \tau + \tau^2$);
# case L, $f^* = f g\beta_0/b = 1/(1 + \kappa\rho)$ on $1 \le \rho \le R_L = (1 + 1/\kappa)e^{\kappa\tau} - 1/\kappa$.
#
# | symbol | meaning | in the code |
# |---|---|---|
# | $\rho,\ \tau$ | size and time in the groups above | `x_f`, `tau` |
# | $m_n$ | moment $n$ | `FVBalance.moment`, `cf.m_D`, `cf.m_L_quad` |
# | $a,\ \lambda,\ k_n$ | Gamma parameters and Laguerre coefficients (A.9, A.7) | `cf.gamma_params`, `cf.k_n` |
# | $\mu_{-1}$ closures | Eq 3.12; level 3 from A.13 at $n = -1$ | `cf.mm1_l2`, `cf.mm1_l3`, `cf.a13` |
# | guides | Eq 3.14 against Eq 3.15; stability of the earlier moments | `cf.guides` |

# %% [markdown]
# ## Parameters and assumptions
#
# Assumptions of the paper's case: batch, constant particle environment (the paper's own simplification, p. 566, "assuming the particle environment to be constant in time"), one growth law, nuclei of one size, no agglomeration or breakage. Each choice below is **CHOSEN** by the page, not by the paper.
#
# | choice | value | why |
# |---|---|---|
# | CHOSEN start | empty vessel at $t = 0$ | the paper (p. 566) leaves the initial moments $\mu_n(0)$ open ("assignments of the $\mu_n(0)$"); an empty start gives the exact solution and a moment system that starts from known values |
# | CHOSEN case L growth ratio $\kappa$ | 1 | the simplest linear law with both terms |
# | CHOSEN test time of case D | $\tau = 12$, so $R = 5$ | the front is well inside the domain; the closure has already left its start-up regime |
# | CHOSEN test time of case L | $\tau = \ln 3$, so $R_L = 5$ | the same front position as case D |
# | CHOSEN judged moment | $m_1$ | $\mu_1$ drives the solute balance (Eqs 3.3, 3.11: $3 g\beta\mu_1$) |
# | CHOSEN time grid of the guides | $\tau = 10^{k/2}$, $k = 0 \ldots 16$ | 17 points over eight decades |
# | CHOSEN start of the closed systems | $\tau_0 = 10^{-6}$ on the exact moments | the closure is 0/0 at $\tau = 0$ |
# | CHOSEN finite volumes | uniform cells on $[1, 8]$ (D) and $[1, 12]$ (L), $h = 1/64/2^k$ | at the test times, negligible fractions of the checked moments lie beyond the outer ends in the extended-domain runs (Validation, V4) |
# | CHOSEN band of the stability guide | $0.5 \le \text{stab}/|e_1(2)| \le 2$ | "within a factor of 2", fixed before the run |
# | CHOSEN order windows | $[0.9, 1.1]$ per quantity and case | first order, fixed before the run |
# | CHOSEN time ladder | $h = 1/256$, $\text{round}(16\tau) \cdot 2^k$ steps | a space grid fine enough that the time error is what the ladder measures; a step of about 1/16 at the coarsest level, halved per level (V3) |
# | CHOSEN test densities | Gamma $(\mu_0, a, \lambda)$ = (1.3, 2.2, 3.7) and Gamma + $k_3 L_3$ = (1, 2, 6.5, 0.05) | a $\lambda$ well above 1 where the closures are valid and a small level-3 term, so that the closure formulas are tested at values no limit or special case simplifies (V1) |
# | CHOSEN second ODE routes | Radau in $\tau$ from $\tau_0$ = 1e-4 at rtol 1e-12, and DOP853 in $\ln\tau$ at rtol 1e-10 | a different method and start, and a looser tolerance: V5 uses Radau as the second method with a later start, and DOP853 for the looser-tolerance run |
# | CHOSEN limit ladder | $\tau$ = 1e6, 1e7, 1e8 | three levels for an order in $1/R$, far enough out that the extrapolation error is below the bound (V6) |
# | CHOSEN threshold for the check against the first-moment miss | $\text{chk}_2/|e_1(2)| > 2$ | the same factor of 2 as the band of the stability guide |
# | CHOSEN crossover bracket | $\tau \in [100, 1000]$ | search interval for the crossover of $|\text{chk}_3|$ and $|\text{chk}_2|$ |
#
# The page defines numerical versions of the two guides and chooses the tolerances. The error of the closure on the first moment is $e_1(l) = m_1(l)/m_1^{\text{exact}} - 1$; the consistency guide is
# $\text{chk}_2 = (\text{Eq 3.14 on the closed moments})/m_3 - 1$ and, one level up, $\text{chk}_3 = (\mu_4\ \text{from A.13 at}\ n = 4,\ l = 3)/m_4 - 1$ with $m_4$ from its own moment equation; the stability guide is
# $\text{stab} = m_1(3)/m_1(2) - 1$, the change of the earlier moment $m_1$ when the next term is added.

# %%
P = cf.PAR
CASES = (("D", P["tau_D"]), ("L", P["tau_L"]))
QS = (-1, 1, 3)                                   # moments whose orders are judged
NPU0 = 64                                         # cells per unit of rho at the coarsest level: h = 1/64
LEVELS = 6                                        # space ladder k = 0 .. 5
LEVELS_ROW = 4                                    # a defect row runs its first four levels
WIN = (0.9, 1.1)                                  # window of every observed order, fixed before the run
BAND = (0.5, 2.0)                                 # band of stab/|e1(2)|, fixed before the run
CHK_MIN = 2.0                                     # chk2/|e1(2)| above this the check is more than twice the first-moment miss
TAUS = cf.grid_taus(P)
say("Parameters: $\\kappa$ = <<k:g>>, test times $\\tau$ = <<tD:g>> (case D) and $\\ln 3$ = <<tL:.6f>> (case L), $\\tau_0$ = <<t0:.0e>>, grid of <<ng:d>> points from $\\tau$ = <<g0:g>> to <<g1:.0e>>; "
    "finite volumes with $h$ = 1/<<h0:d>> at the coarsest level and <<lv:d>> levels; order windows [<<w0:g>>, <<w1:g>>]; stability band [<<b0:g>>, <<b1:g>>].",
    k=P["kappa"], tD=P["tau_D"], tL=P["tau_L"], t0=P["tau0"], ng=len(TAUS), g0=TAUS[0], g1=TAUS[-1], h0=NPU0, lv=LEVELS, w0=WIN[0], w1=WIN[1], b0=BAND[0], b1=BAND[1])

# %% [markdown]
# ## The data
#
# **There are no data.** The paper presents no measurements or numerical examples, so there is nothing to digitise and no `data/*.csv` of printed values. The only dataset is `check_values.csv` with its sidecar: the independent check
# values computed from the paper's equations by a second route written before the page (characteristics and quadrature for the exact solution, the matrix exponential of the semi-discrete operator for the finite volumes,
# DOP853 in $\ln\tau$ against Radau for the closed systems, `find_roots` for the limits and the crossover). The page's own functions must reproduce every row before the first claim is registered; a row they miss stops the page.

# %%
print(cite_data(load_meta("check_values.csv", page=PAGE)))
CV = load_data("check_values.csv", page=PAGE).set_index("name")
print(f"check values: {len(CV)} rows")

# %% [markdown]
# ## PyMRM implementation
#
# The balance in the size coordinate is a convection problem: particles move to larger sizes with the velocity $G(\rho)$ and the nuclei enter at $\rho = 1$. `model.py` builds it with
# `construct_convflux_upwind` (the face velocity $G(\rho_f)$ as an array, the inflow face value that carries the nucleation flux as a boundary value of the left face, `{"outflow": True}` at the outer end so that
# the face value is the adjacent cell value) and `construct_div`, once, into a constant semi-discrete operator $df/d\tau = A f + s$ (the source $s$ is the boundary vector). Moments of the cell values are
# $\sum_i f_i \int_{\text{cell}}\rho^n d\rho$ with exact cell integrals, fixed before any run.
#
# Time: the operator is constant and the system linear, so the exact-in-time solution is `expm_multiply` of the augmented operator (the first two ladders isolate space). The implicit time ladder uses backward Euler with one
# `pymrm.newton` solve per step (the Jacobian $I/\Delta\tau - A$ is assembled once; Newton converges in its first step and the second iteration confirms; every result is checked for `success`).
# What pymrm does not do here: the exact solution is closed form, the moment equations and the closures are SciPy, and the case has no coupling for pymrm to assemble.

# %%
def fv_rows():
    """The finite-volume rows of the check table: moments at the coarsest level, exact in time."""
    rows = {}
    for case, tau in CASES:
        fb = M.FVBalance(case, NPU0, P)
        f = fb.solve_exact_time(tau)
        for n in QS:
            rows[f"R1_FV_{case}_h64_m{n}"] = fb.moment(f, n)
    return rows


t_ = time.time()
CHECK_ROWS = cf.check_rows(fv_rows(), P)
CHECK_DEV = assert_check_values(CHECK_ROWS, page=PAGE)
TIMES["check values"] = time.time() - t_

# %% [markdown]
# ## Results
#
# The functions below are the studies of the page. Each takes the defect of its break-table row as an argument, so that a claim and its break row call the same function.

# %%
def exact_m(case, n, tau):
    return float(cf.m_D(n, tau)) if case == "D" else cf.m_L_quad(n, tau, P)


SCHEMES = {"vanleer": pymrm.vanleer, "smart": pymrm.smart}


def f_v2(vcoef=0.0, nucleation_scale=1.0, scheme="upwind", levels=LEVELS):
    """V2 and V7: the space ladder (time exact for the upwind scheme), orders, Richardson values, round-off companion.

    ``vcoef`` is a defect: the face velocity is evaluated at ``rho_f + vcoef sqrt(h)``. ``nucleation_scale`` multiplies
    the nucleation flux. ``scheme`` other than ``"upwind"`` replaces the upwind flux by ``ConvFluxTVD`` with that limiter.
    """
    npus = [NPU0 * 2 ** k for k in range(levels)]
    orders, gaps, over, ratios, m0dev, detail, store = [], [], [], [], [], {}, {}
    for case, tau in CASES:
        vals, dev = {}, []
        for npu in npus:
            fb = M.FVBalance(case, npu, P, vshift=vcoef * np.sqrt(1.0 / npu), nucleation_scale=nucleation_scale)
            f = fb.solve_exact_time(tau) if scheme == "upwind" else fb.solve_tvd(tau, SCHEMES[scheme])
            vals[npu] = fb.moments(f, (-1, 0, 1, 3))
            dev.append(abs(vals[npu][0] - tau) / tau)
            store[(case, npu)] = (fb.x_f, np.ravel(f))
        m0dev.append(max(dev))
        for n in QS:
            o = observed_orders(lambda npu, n=n: vals[npu][n], npus)
            ex = exact_m(case, n, tau)
            orders += o["orders"]
            gaps.append(abs(o["extrapolated"] - ex) / ex)
            over.append(abs(o["extrapolated"] - ex) / o["error_estimate"])
            ratios.append(abs(vals[npus[-1]][n] - vals[npus[-2]][n]) / abs(vals[npus[-1]][n]) / max(dev))
            detail[(case, n)] = {"orders": o["orders"], "rich": o["extrapolated"], "est": o["error_estimate"], "exact": ex}
    o_ = np.array(orders)
    ex1 = float(cf.m_D(1, P["tau_D"]))
    m1c = float(cf.solve_closed(np.array([P["tau_D"]]), 2, par=P)[0][0])
    e1_fv = m1c / detail[("D", 1)]["rich"] - 1.0
    return {"v2_orders_outside_window": int(np.sum((o_ < WIN[0]) | (o_ > WIN[1]))),
            "v2_orders_outside_window__margin": float(np.min(np.minimum(np.abs(o_ - WIN[0]), np.abs(o_ - WIN[1])))),
            "v2_orders_total": len(o_), "v2_order_min": float(o_.min()), "v2_order_max": float(o_.max()),
            "v2_richardson_over_estimate": float(max(over)),
            "v2_m0_invariant": float(max(m0dev)), "v2_resolution_over_roundoff": float(min(ratios)),
            "v7_fv_miss_h64": abs(_m1_h64(store, npus) / ex1 - 1.0),
            "v7_e1_gap": abs(e1_fv - (m1c / ex1 - 1.0)), **({"v2_richardson_gap": float(max(gaps))} if levels >= LEVELS else {}), "_detail": detail, "_store": store, "_npus": npus}


def _m1_h64(store, npus):
    """Moment m1 of case D at the coarsest level from stored cell values."""
    x_f, f = store[("D", npus[0])]
    return float(np.sum(f * (x_f[1:] ** 2 - x_f[:-1] ** 2) / 2.0))


def f_v3(theta=1.0, nucleation_scale=1.0, levels=5):
    """V3: the time ladder at h = 1/256 (backward Euler, or ``theta`` steps); the value at dt -> 0 against the exact-in-time run."""
    orders, over, nit_max, detail = [], [], 0, {}
    for case, tau in CASES:
        fb = M.FVBalance(case, 4 * NPU0, P, nucleation_scale=nucleation_scale)
        fb0 = M.FVBalance(case, 4 * NPU0, P)
        ref = fb0.moments(fb0.solve_exact_time(tau), QS)
        n0 = int(round(16 * tau))                                  # CHOSEN: dt of about 1/16 at the coarsest level
        steps = [n0 * 2 ** k for k in range(levels)]
        vals = {}
        for ns in steps:
            f, nit = fb.solve_implicit(tau, ns, theta)
            vals[ns] = fb.moments(f, QS)
            nit_max = max(nit_max, nit)
        for n in QS:
            o = observed_orders(lambda ns, n=n: vals[ns][n], steps)
            orders += o["orders"]
            over.append(abs(o["extrapolated"] - ref[n]) / o["error_estimate"])
            detail[(case, n)] = {"orders": o["orders"], "rich": o["extrapolated"], "ref": ref[n], "est": o["error_estimate"], "steps": steps}
    o_ = np.array(orders)
    return {"v3_orders_outside_window": int(np.sum((o_ < WIN[0]) | (o_ > WIN[1]))),
            "v3_orders_outside_window__margin": float(np.min(np.minimum(np.abs(o_ - WIN[0]), np.abs(o_ - WIN[1])))),
            "v3_orders_total": len(o_), "v3_time_gap_over_estimate": float(max(over)), "v3_newton_iterations_max": int(nit_max),
            "_detail": detail}


def f_v4(cuts=None, levels=4):
    """V4: the share of every moment carried beyond the page's outer end, in a run to four units further."""
    cuts = cuts or dict(M.RHO_MAX)
    worst = 0.0
    for case, tau in CASES:
        for k in range(levels):
            fb = M.FVBalance(case, NPU0 * 2 ** k, P, rho_max=cuts[case] + 4.0)
            f = fb.solve_exact_time(tau)
            tot, tail = fb.moments(f, QS), M.moments_beyond(fb, f, cuts[case], QS)
            worst = max(worst, max(abs(tail[n]) / abs(tot[n]) for n in QS))
    return {"v4_tail_fraction_max": float(worst)}


def f_r2(no_n=False):
    """R2: the moment equations 3.8 (batch form) of case L against the exact moments by quadrature, two routes."""
    tau = P["tau_L"]
    gaps = []
    for route in ("expm", "ivp"):
        m = cf.m_L_ode(tau, P, route, no_n=no_n)
        gaps += [abs(m[n] / cf.m_L_quad(n, tau, P) - 1.0) for n in range(4)]
    return {"r2_ode_gap": float(max(gaps))}


TMU = cf.laguerre_test_density(P)


def f_v1(printed=False):
    """V1: the closure formulas on a Gamma density and on a Gamma + k3 L3 density against the check values."""
    g0, ga, gl = P["gamma_test"]
    gm = {n: g0 * float(cf.poch(gl, n)) * (ga / gl) ** n for n in (0, 1, 2)}
    a_, l_ = cf.gamma_params(TMU[0], TMU[1], TMU[2])
    k3 = cf.k_n(3, [TMU[0], TMU[1], TMU[2], TMU[3]], a_, l_)
    comp = {"V_gamma_mm1_eq312": cf.mm1_l2(gm[0], gm[1], gm[2]), "V_gamma_mu3_eq314": cf.mu3_l2(gm[0], gm[1], gm[2]),
            "V_gamma_lambda_A9": cf.gamma_params(gm[0], gm[1], gm[2])[1], "V_testdens_lambda_A9": l_, "V_testdens_k3_A7": k3,
            "V_testdens_mu4_A13": cf.a13(4, TMU[0], {3: k3}, a_, l_, printed=printed),
            "V_testdens_mum1_A13": cf.a13(-1, TMU[0], {3: k3}, a_, l_, printed=printed),
            "V_testdens_mum1_E12": cf.mm1_l3(TMU[0], TMU[1], TMU[2], TMU[3]),
            "V_testdens_mu0_A13": cf.a13(0, TMU[0], {3: k3}, a_, l_, printed=printed)}
    gaps = {k: abs(v / CV.loc[k, "value"] - 1.0) for k, v in comp.items()}
    return {"v1_closure_gap": float(max(gaps.values())), "_gaps": gaps}


def f_m2(printed=True):
    """M2: Eq A.13 at n = 0 on the Gamma + k3 L3 density returns mu0; as printed it does not."""
    a_, l_ = cf.gamma_params(TMU[0], TMU[1], TMU[2])
    k3 = cf.k_n(3, [TMU[0], TMU[1], TMU[2], TMU[3]], a_, l_)
    return {"m2_mu0_printed_rel_gap": cf.a13(0, TMU[0], {3: k3}, a_, l_, printed=printed) / TMU[0] - 1.0}


T12 = np.concatenate([[P["tau_D"]], TAUS])                         # the test time, then the grid


def f_r3(l2_closure="laguerre", l3_closure="laguerre", k3_scale=1.0, printed=False):
    """R3: the closures at the test time, on the grid and in the limit, and the static closures on the exact moments."""
    a2 = cf.solve_closed(T12, 2, par=P, closure=l2_closure)
    a3 = cf.solve_closed(T12, 3, par=P, closure=l3_closure, k3_scale=k3_scale)
    g = cf.guides(T12, *a2, *a3)
    e2, e3 = g["e1_l2"], g["e1_l3"]
    lim2, lim3 = cf.limit_l2(l2_closure), cf.limit_l3(k3_scale)
    m0, m2 = T12, T12 + T12 ** 2
    mm1 = cf.mm1_mono(m0[0], a2[0][0]) if l2_closure == "mono" else cf.mm1_l2(m0[0], a2[0][0], m2[0])
    ex = {n: float(cf.m_D(n, P["tau_D"])) for n in (-1, 0, 1, 2, 3, 4)}
    st3 = cf.static_l3(ex[0], ex[1], ex[2], ex[3], printed=printed)
    st = cf.static_limits(l2_closure)
    ref2, ref3 = cf.limit_l2(), cf.limit_l3()                    # the limits of the paper's closures: the thresholds of the counts
    b2, b3 = abs(ref2["e1"]) - np.abs(e2[1:]), abs(ref3["e1"]) - np.abs(e3[1:])
    better = np.abs(e2[1:]) - np.abs(e3[1:])
    lam = cf.gamma_params(m0, a2[0], m2)[1]
    return {"r3_e1_l2_tau12": float(e2[0]), "r3_e1_l3_tau12": float(e3[0]),
            "r3_e1_l2_gap": abs(float(e2[0]) - CV.loc["R3_e1_l2_tau12", "value"]), "r3_e1_l3_gap": abs(float(e3[0]) - CV.loc["R3_e1_l3_tau12", "value"]),
            "r3_em1_l2_tau12": float(mm1 / ex[-1] - 1.0), "r3_lambda_l2_tau12": float(lam[0]), "r3_lambda_min_grid": float(lam[1:].min()),
            "r3_e1_l2_limit_abs": abs(lim2["e1"]), "r3_e1_l3_limit_abs": abs(lim3["e1"]),
            "r3_e1_l2_grid_below_limit": int(np.sum(b2 > 0)), "r3_e1_l2_grid_below_limit__margin": float(np.min(np.abs(b2)) / abs(ref2["e1"])),
            "r3_e1_l3_grid_below_limit": int(np.sum(b3 > 0)), "r3_e1_l3_grid_below_limit__margin": float(np.min(np.abs(b3)) / abs(ref3["e1"])),
            "r3_count_l3_better": int(np.sum(better > 0)), "r3_count_l3_better__margin": float(np.min(np.abs(better))),
            "r3_grid_points": len(TAUS), "r3_static_mm1_l2_limit": float(st["mm1_l2"]),
            "r3_static_mm1_l3_miss_tau12": float(st3[0] / ex[-1] - 1.0), "r3_static_mu4_l3_miss_tau12": float(st3[1] / ex[4] - 1.0),
            "_e": (e2, e3), "_lim": (lim2, lim3), "_a": (a2, a3), "_st": st}


def f_r4(l2_closure="laguerre", k3_scale=1.0, chk_on="closed", printed=False, cross=True):
    """R4: the two guides on the grid and in the limit, the ratios to |e1(2)| and the crossover of the two consistency checks."""
    a2 = cf.solve_closed(TAUS, 2, par=P, closure=l2_closure)
    a3 = cf.solve_closed(TAUS, 3, par=P, k3_scale=k3_scale)
    g = cf.guides(TAUS, *a2, *a3, printed=printed, chk_on=chk_on)
    e = np.abs(g["e1_l2"])
    rs, rc = g["stab"] / e, g["chk2"] / e
    # miss of the third moment itself: Eq 3.14 on the closed level-2 moments against the exact mu3; chk2 tests this moment
    miss3 = cf.mu3_l2(TAUS, a2[0], TAUS + TAUS ** 2) / cf.m_D(3, TAUS) - 1.0
    r3m = g["chk2"] / miss3
    lim2, lim3 = cf.limit_l2(l2_closure), cf.limit_l3(k3_scale)
    out = {"r4_stab_in_band": int(np.sum((rs >= BAND[0]) & (rs <= BAND[1]))),
           "r4_stab_in_band__margin": float(np.min(np.minimum(rs - BAND[0], BAND[1] - rs))),
           "r4_stab_ratio_min": float(rs.min()), "r4_stab_ratio_limit": lim3["stab"] / abs(lim2["e1"]),
           "r4_chk2_over_count": int(np.sum(rc > CHK_MIN)), "r4_chk2_over_count__margin": float(np.min(np.abs(rc - CHK_MIN))),
           "r4_chk2_ratio_min": float(rc.min()), "r4_chk2_ratio_limit": lim2["chk2"] / abs(lim2["e1"]),
           "r4_chk2_over_mu3_miss_min": float(r3m.min()), "r4_chk2_over_mu3_miss_max": float(r3m.max()), "_g": g, "_rs": rs, "_rc": rc, "_lim": (lim2, lim3)}
    if cross:
        tc = cf.tau_cross(P, printed=printed, k3_scale=k3_scale)
        worse = np.abs(g["chk3"]) - np.abs(g["chk2"])
        beyond = TAUS > tc
        out.update({"r4_tau_cross": tc, "r4_tau_cross_gap": abs(tc / CV.loc["R4_tau_cross_chk3_chk2", "value"] - 1.0),
                    "r4_beyond_points": int(beyond.sum()), "r4_worse_beyond": int(np.sum(worse[beyond] > 0)),
                    "r4_worse_beyond__margin": float(np.min(np.abs(worse[beyond]))), "r4_better_below": int(np.sum(worse[~beyond] < 0)),
                    "r4_better_below__margin": float(np.min(np.abs(worse[~beyond]))), "_worse": worse})
    return out


def f_v5(tau0_second=P["tau0_second"]):
    """V5: DOP853 in ln tau (rtol 1e-12) against Radau in tau from ``tau0_second`` (rtol 1e-12) and against DOP853 at rtol 1e-10."""
    base = cf.guides(TAUS, *cf.solve_closed(TAUS, 2, par=P), *cf.solve_closed(TAUS, 3, par=P))
    gaps = {}
    for label, kw in (("Radau", {"method": "radau", "tau0": tau0_second}), ("DOP853 at the second tolerance", {"method": "dop853", "rtol": P["rtol_second"]})):
        g = cf.guides(TAUS, *cf.solve_closed(TAUS, 2, par=P, **kw), *cf.solve_closed(TAUS, 3, par=P, **kw))
        gaps[label] = {k: float(np.max(np.abs(g[k] - base[k]))) for k in base}
    v5 = float(max(max(d.values()) for d in gaps.values()))
    return {"v5_gap_second_route": v5, "v5_ratio_uncertainty": v5 / float(np.min(np.abs(base["e1_l2"]))), "_gaps": gaps}


def f_v6(r_ladder=None):
    """V6: the closed systems at large times, extrapolated in 1/R, against the closed forms of the limit."""
    tl = np.array(P["tau_limit"]) if r_ladder is None else (np.array(r_ladder) ** 2 - 1.0) / 2.0
    R = cf.R_D(tl)
    g = cf.guides(tl, *cf.solve_closed(tl, 2, par=P), *cf.solve_closed(tl, 3, par=P))
    lim2, lim3 = cf.limit_l2(), cf.limit_l3()
    lim = {"e1_l2": lim2["e1"], "e1_l3": lim3["e1"], "chk2": lim2["chk2"], "chk3": lim3["chk3"], "stab": lim3["stab"]}
    orders, gaps = [], {}
    for k, v in lim.items():
        o = observed_orders(lambda r, k=k: g[k][int(np.argmin(np.abs(R - r)))], list(R))
        orders += o["orders"]
        gaps[k] = abs(o["extrapolated"] - v)
    o_ = np.array(orders)
    return {"v6_limit_gap": float(max(gaps.values())), "v6_orders_outside_window": int(np.sum((o_ < WIN[0]) | (o_ > WIN[1]))),
            "v6_orders_outside_window__margin": float(np.min(np.minimum(np.abs(o_ - WIN[0]), np.abs(o_ - WIN[1])))), "v6_orders_total": len(o_),
            "_order_min": float(o_.min()), "_order_max": float(o_.max()), "_gaps": gaps}


# %%
# R1 and R2 and the ladders: the baseline runs.
t_ = time.time()
F_V2 = f_v2()
TIMES["V2 space ladders"] = time.time() - t_
t_ = time.time()
F_V3 = f_v3()
TIMES["V3 time ladders"] = time.time() - t_
t_ = time.time()
F_V4, F_R2, F_V1, F_M2 = f_v4(), f_r2(), f_v1(), f_m2()
TIMES["V4, R2, V1"] = time.time() - t_

# %% [markdown]
# ### R1 and R2: the balance and its exact solution against the finite volumes
#
# Case D: the exact solution $f^* = \rho$ on $[1, R]$ and its moments are compared with the finite-volume solution at the test time on two grids (figure) and over time (figure). Case L: the moment equations (3.8 in batch form, linear and closed at every $n$) are solved by the matrix exponential and by an integrator and compared with the exact moments from quadrature of $1/(1 + \kappa\rho)$ (R2).

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
tD = P["tau_D"]
rr = np.linspace(1, 8, 800)
axs[0].plot(rr, np.where(rr <= cf.R_D(tD), rr, 0.0), "k", lw=1.6, label="exact $f^* = \\rho$ on $[1, R]$")
for npu, st in ((F_V2["_npus"][0], "C0"), (F_V2["_npus"][2], "C1")):
    x_f, f_ = F_V2["_store"][("D", npu)]
    axs[0].step(0.5 * (x_f[1:] + x_f[:-1]), f_, where="mid", color=st, lw=1, label=f"finite volumes, $h$ = 1/{npu}")
axs[0].set_xlim(3.5, 6.5); axs[0].set_xlabel("$\\rho$"); axs[0].set_ylabel("$f^*$"); axs[0].set_title("case D, $\\tau$ = 12: the front"); axs[0].legend(fontsize=7)
tt = np.linspace(0, 12, 200)
fbm = M.FVBalance("D", NPU0, P)
for n, st in ((1, "C0"), (3, "C1")):
    axs[1].plot(tt, cf.m_D(n, tt), "k", lw=1.2)
    axs[1].plot(tt[::25], [fbm.moment(fbm.solve_exact_time(t_), n) for t_ in tt[::25]], "o", color=st, ms=4, label=f"finite volumes $m_{n}$")
axs[1].set_yscale("log"); axs[1].set_xlabel("$\\tau$"); axs[1].set_title("case D: moments over time (line: exact)"); axs[1].legend(fontsize=7)
tL = P["tau_L"]
mode = cf.m_L_ode(tL, P, "expm")
axs[2].bar(np.arange(4) - 0.2, [cf.m_L_quad(n, tL, P) for n in range(4)], 0.4, label="quadrature of $1/(1 + \\kappa\\rho)$")
axs[2].bar(np.arange(4) + 0.2, mode, 0.4, label="moment equations 3.8")
axs[2].set_yscale("log"); axs[2].set_xlabel("$n$"); axs[2].set_title("case L, $\\tau = \\ln 3$: $m_n$"); axs[2].legend(fontsize=7)
fig.tight_layout(); plt.show()

d_ = F_V2["_detail"]
say("**R1** (case D) and **R2** (case L), finite volumes exact in time. Observed orders of $m_{-1}$, $m_1$, $m_3$ on the ladder $h$ = 1/<<h0:d>> to 1/<<h1:d>> (successive differences), window [<<w0:g>>, <<w1:g>>] per quantity and case: "
    "D: <<dm1:s>>; <<d1:s>>; <<d3:s>>. L: <<lm1:s>>; <<l1:s>>; <<l3:s>>. Of the <<nt:d>> orders, <<no:d>> lie outside the window (the closest approach to a window edge is <<mg:.3f>>). "
    "The Richardson values equal the exact moments to a relative <<rg:.1e>> at most (bound 1e-5, at most <<ro:.2f>> of their own error estimates, bound 3). "
    "The first moment of case D at the coarsest level misses the exact one by a relative <<h64:.2e>>. The relative deviation $|m_0 - \\tau|/\\tau$ from the zero-outflow identity is at most <<m0:.1e>> here (bound for the round-off companion); the relative differences between the finest two grids are at least <<rr:.1e>> times larger. "
    "**R2**: the moment equations 3.8 (matrix exponential and DOP853) differ from the quadrature moments $m_0 \\ldots m_3$ by at most <<r2:.1e>> relative (bound 1e-9).",
    h0=NPU0, h1=NPU0 * 2 ** (LEVELS - 1), w0=WIN[0], w1=WIN[1],
    dm1=", ".join(f"{o:.3f}" for o in d_[("D", -1)]["orders"]), d1=", ".join(f"{o:.3f}" for o in d_[("D", 1)]["orders"]), d3=", ".join(f"{o:.3f}" for o in d_[("D", 3)]["orders"]),
    lm1=", ".join(f"{o:.3f}" for o in d_[("L", -1)]["orders"]), l1=", ".join(f"{o:.3f}" for o in d_[("L", 1)]["orders"]), l3=", ".join(f"{o:.3f}" for o in d_[("L", 3)]["orders"]),
    nt=F_V2["v2_orders_total"], no=F_V2["v2_orders_outside_window"], mg=F_V2["v2_orders_outside_window__margin"], rg=F_V2["v2_richardson_gap"],
    ro=F_V2["v2_richardson_over_estimate"], h64=F_V2["v7_fv_miss_h64"], m0=F_V2["v2_m0_invariant"], rr=F_V2["v2_resolution_over_roundoff"], r2=F_R2["r2_ode_gap"])

# %% [markdown]
# **A1 (R2).** The paper's introduction (p. 556) says "If the internal coordinates do appear in the equations of motion, the reduction is no longer exact." Case L has a growth rate $\phi = \beta_0 + \beta_1 r$ that contains the size, and its moment equations close exactly at every $n$, as Eq 2.17 (p. 560, "may be consistently closed off at any convenient value of n") says. The exact moment closure for case L is an exception to the introduction's statement.

# %%
t_ = time.time()
F_R3 = f_r3()
F_R4 = f_r4()
TIMES["R3, R4"] = time.time() - t_
e2, e3 = F_R3["_e"]

# %% [markdown]
# ### R3: the closures
#
# Case D on the grid $\tau = 10^{k/2}$ and at the test time: the closed systems of Eq 3.12 ($l = 2$) and of the next level ($l = 3$, the derived closure above) integrated in $\ln\tau$ from $\tau_0$ on the exact moments, the error of the first moment $e_1(l)$, and the limits $\tau \to \infty$ in closed form
# (from the self-similar form with the front at $\rho/R = 1$; for $l = 2$, $m_1 \sim cR^3$ with $3c(2c^2 - 1/8) = c/4$). The static closures (the closure formulas on the exact moments) are shown against the dynamic ones.

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
axs[0].loglog(TAUS, np.abs(e2[1:]), "o-", label="$|e_1(2)|$, Eq 3.12")
axs[0].loglog(TAUS, np.abs(e3[1:]), "s-", label="$|e_1(3)|$, next term")
axs[0].axhline(F_R3["r3_e1_l2_limit_abs"], color="C0", ls=":"); axs[0].axhline(F_R3["r3_e1_l3_limit_abs"], color="C1", ls=":")
axs[0].set_xlabel("$\\tau$"); axs[0].set_ylabel("miss of $m_1$"); axs[0].set_title("closure miss (dotted: limits)"); axs[0].legend(fontsize=7)
ex = {n: float(cf.m_D(n, tD)) for n in (0, 1, 2, 3)}
a_, l_ = cf.gamma_params(ex[0], ex[1], ex[2])
k3x = cf.k_n(3, [ex[0], ex[1], ex[2], ex[3]], a_, l_)
rho = np.linspace(0.05, 9, 600)
z = l_ * rho / a_
p_ = np.exp((l_ - 1) * np.log(z) - z - gammaln(l_))
L3 = z ** 3 - 3 * (l_ + 2) * z ** 2 + 3 * (l_ + 1) * (l_ + 2) * z - l_ * (l_ + 1) * (l_ + 2)
axs[1].plot(rho, np.where((rho >= 1) & (rho <= 5), rho, 0.0), "k", lw=1.4, label="exact $f^*$ (ramp)")
axs[1].plot(rho, l_ / a_ * p_ * ex[0], "C0", label="leading term (A.11, $l = 2$)")
axs[1].plot(rho, l_ / a_ * p_ * (ex[0] + k3x * L3), "C1", label="with $k_3 L_3$ ($l = 3$)")
axs[1].set_xlabel("$\\rho$"); axs[1].set_title("reconstructed $f^*$ at $\\tau$ = 12 (exact moments)"); axs[1].legend(fontsize=7)
lim2, lim3 = F_R3["_lim"]
static_exact = {"static $\\mu_{-1}$, Eq 3.12": F_R3["_st"]["mm1_l2"], "dynamic $m_1$, $l = 2$": 1 + lim2["e1"]}
axs[2].bar(range(2), list(static_exact.values()), color=["C2", "C0"]); axs[2].axhline(1.0, color="k", lw=0.8)
axs[2].set_xticks(range(2)); axs[2].set_xticklabels(["static $\\mu_{-1}$\n(exact moments)", "dynamic $m_1$\n($l = 2$)"], fontsize=8)
axs[2].set_ylim(0.8, 1.02); axs[2].set_title("ratio to the exact value, $\\tau \\to \\infty$")
fig.tight_layout(); plt.show()

say("**R3.** At the test time the first moment misses the exact one by <<e2:.3e>> with the leading term (Eq 3.12) and by <<e3:.3e>> with the next term (the gaps to the check values are <<g2:.1e>> and <<g3:.1e>>, bound 1e-7). "
    "The leading closure's $\\mu_{-1}$ has a relative error of <<em:.3f>> there. $\\lambda$ of A.9 on the leading-level closed moments is <<lam:.3f>> at the test time and at least <<lmin:.4f>> on the grid, so the guard of Eq 3.12 ($\\mu_2 < 2\\mu_1^2/\\mu_0$, so that $\\lambda > 1$) holds at those outputs. The guard also checks the states at which the right-hand side is evaluated. "
    "On the grid the misses stay below their respective limits $1 - \\sqrt{15}/4$ = <<l2:.5f>> and <<l3:.5f>> at <<c2:d>> and <<c3:d>> of <<n:d>> points; "
    "the next term beats the leading term at <<cb:d>> of <<n:d>> points. Static against dynamic, in the limit: Eq 3.12 on the exact moments gives <<st:.4f>> times the exact $\\mu_{-1}$, while in the closed system the first moment, "
    "which feeds on the closure, reaches <<dy:.4f>> of its exact value. "
    "**M2.** Eq A.13 as printed returns $\\mu_0$ with a relative error of <<m2:.4f>> on a Gamma + $k_3 L_3$ density (the corrected form: <<m2c:.1e>>); on the exact moments at the test time the corrected level-3 closure misses $\\mu_{-1}$ by <<s1:.4f>> and $\\mu_4$ by <<s4:.4f>>.",
    e2=F_R3["r3_e1_l2_tau12"], e3=F_R3["r3_e1_l3_tau12"], g2=F_R3["r3_e1_l2_gap"], g3=F_R3["r3_e1_l3_gap"], em=F_R3["r3_em1_l2_tau12"], lam=F_R3["r3_lambda_l2_tau12"],
    lmin=F_R3["r3_lambda_min_grid"], l2=F_R3["r3_e1_l2_limit_abs"], l3=F_R3["r3_e1_l3_limit_abs"], c2=F_R3["r3_e1_l2_grid_below_limit"], c3=F_R3["r3_e1_l3_grid_below_limit"], n=F_R3["r3_grid_points"],
    cb=F_R3["r3_count_l3_better"], st=F_R3["r3_static_mm1_l2_limit"], dy=1 + lim2["e1"], m2=F_M2["m2_mu0_printed_rel_gap"], m2c=f_m2(printed=False)["m2_mu0_printed_rel_gap"],
    s1=F_R3["r3_static_mm1_l3_miss_tau12"], s4=F_R3["r3_static_mu4_l3_miss_tau12"])

# %% [markdown]
# ### R4: the two adequacy guides
#
# The paper's two guides, as defined above, on the grid and in the limit: $\text{chk}_2$ (Eq 3.14 against Eq 3.15 at the leading level), $\text{chk}_3$ (the same one level up), and $\text{stab}$ (the change of the earlier moment $m_1$ when the next term is added).
# The stability guide and the leading-level consistency check are compared with the actual leading-term miss $|e_1(2)|$ through the ratios $\text{stab}/|e_1(2)|$ and $\text{chk}_2/|e_1(2)|$. The point where $|\text{chk}_3| = |\text{chk}_2|$ is a root in $\ln\tau$ located by `find_roots`.

# %%
g_ = F_R4["_g"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].loglog(TAUS, np.abs(g_["e1_l2"]), "k-", lw=2, label="$|e_1(2)|$ (the miss)")
for key, st, lab in (("stab", "C0", "stab"), ("chk2", "C3", "$\\mathrm{chk}_2$"), ("chk3", "C2", "$\\mathrm{chk}_3$")):
    axs[0].loglog(TAUS, np.abs(g_[key]), st + "o-", ms=4, label="|" + lab + "|")
axs[0].axvline(F_R4["r4_tau_cross"], color="gray", ls="--", lw=0.8)
axs[0].set_xlabel("$\\tau$"); axs[0].set_title("the guides against the miss (dashed: $|\\mathrm{chk}_3| = |\\mathrm{chk}_2|$)"); axs[0].legend(fontsize=7)
axs[1].semilogx(TAUS, F_R4["_rs"], "C0o-", label="stab / $|e_1(2)|$"); axs[1].semilogx(TAUS, F_R4["_rc"], "C3o-", label="$\\mathrm{chk}_2$ / $|e_1(2)|$")
axs[1].axhspan(BAND[0], BAND[1], color="C0", alpha=0.12); axs[1].axhline(CHK_MIN, color="C3", ls=":")
axs[1].set_yscale("log"); axs[1].set_xlabel("$\\tau$"); axs[1].set_title("ratio to the miss (shaded: band of the stability guide)"); axs[1].legend(fontsize=7)
fig.tight_layout(); plt.show()

lim2, lim3 = F_R4["_lim"]
say("**R4.** The stability guide $\\text{stab}/|e_1(2)|$ lies in the band [<<b0:g>>, <<b1:g>>] at <<sb:d>> of <<n:d>> grid points; its minimum is <<smin:.4f>> (distance to the band edge <<smg:.3f>>) and its limit is <<slim:.5f>>. "
    "The consistency guide $\\text{chk}_2/|e_1(2)|$ exceeds <<cm:g>> at <<cc:d>> of <<n:d>> points; its minimum is <<cmin:.3f>> and its limit is <<clim:.4f>>. "
    "The root search locates a crossover of $|\\text{chk}_3|$ and $|\\text{chk}_2|$ at $\\tau$ = <<tc:.3f>> in [100, 1000] (gap to the check value <<tg:.1e>>). At <<ba:d>> of <<bt:d>> grid points beyond it the higher-level check is the larger, "
    "at <<be:d>> of <<bn:d>> points below it the smaller. The two checks test different moments (the third and the fourth), so their sizes do not rank the closures.",
    b0=BAND[0], b1=BAND[1], sb=F_R4["r4_stab_in_band"], n=len(TAUS), smin=F_R4["r4_stab_ratio_min"], smg=F_R4["r4_stab_in_band__margin"], slim=F_R4["r4_stab_ratio_limit"],
    cm=CHK_MIN, cc=F_R4["r4_chk2_over_count"], cmin=F_R4["r4_chk2_ratio_min"], clim=F_R4["r4_chk2_ratio_limit"], tc=F_R4["r4_tau_cross"], tg=F_R4["r4_tau_cross_gap"],
    ba=F_R4["r4_worse_beyond"], bt=F_R4["r4_beyond_points"], be=F_R4["r4_better_below"], bn=len(TAUS) - F_R4["r4_beyond_points"])

# %% [markdown]
# ## Validation
#
# **V1** the closure formulas are exact by construction: Eqs 3.12, 3.14 and A.9 on a Gamma density (they must return its moments and shape), A.7, the corrected A.13 (at $n = -1, 0, 4$) and the derived level-3 closure on a Gamma + $k_3 L_3$ density whose moments are quadratures.
# **V2** the space ladder of both cases (Results R1, R2). **V3** the time ladder at fixed $h$: backward Euler, one `newton` solve per step. **V4** the domain truncation: the share of $m_{-1}$, $m_1$ and $m_3$ carried beyond the page's outer end in a run extended by four units.
# **V5** the closed systems by a second route: DOP853 in $\ln\tau$ against Radau in $\tau$ from $\tau_0$ = 1e-4 and against DOP853 at a looser tolerance. **V6** the limits: the closed systems at very large $\tau$, extrapolated in $1/R$, against the closed forms.
# **V7** the closure miss against the finite volumes: $e_1(2)$ at the test time with the Richardson finite-volume $m_1$ in place of the exact one.

# %%
t_ = time.time()
F_V5, F_V6 = f_v5(), f_v6()
TIMES["V5, V6"] = time.time() - t_
d3 = F_V3["_detail"]
say("**V1**: the closure formulas agree with their check values to a relative <<v1:.1e>> at most (bound 1e-9), corrected A.13 included. "
    "**V3**: backward Euler at $h$ = 1/<<h:d>>: observed orders D <<o1:s>> ($m_1$), L <<o2:s>> ($m_3$), <<no:d>> of <<nt:d>> orders outside the window [<<w0:g>>, <<w1:g>>] (closest approach <<mg:.3f>>); "
    "the extrapolated $\\Delta\\tau \\to 0$ values equal the exact-in-time runs at the same $h$ within <<ov:.2f>> of their error estimates (bound 3); every Newton solve converged, with at most <<nit:d>> iterations per step. "
    "**V4**: at most <<tail:.1e>> of each of $m_{-1}$, $m_1$ and $m_3$ lies beyond the outer end at the test times on the first four levels of both cases (bound 1e-12). "
    "**V5** compares the grid values of the misses and adequacy guides: Radau (started at $\\tau_0$ = <<t02:.0e>>) and DOP853 at rtol <<rt2:.0e>> differ from the DOP853 reference in those quantities by at most <<v5:.1e>> (bound 1e-7). "
    "**V6**: extrapolated in $1/R$ from $\\tau$ = 1e6, 1e7, 1e8 (orders <<vo1:.4f>> to <<vo2:.4f>>, <<vn:d>> of <<vt:d>> outside the window), the five limits differ from their closed forms by at most <<v6:.1e>> (bound 1e-6). "
    "**V7**: $e_1(2)$ at the test time computed with the Richardson finite-volume $m_1$ differs from the exact-route value by <<v7:.1e>> (bound 1e-6).",
    v1=F_V1["v1_closure_gap"], h=4 * NPU0, o1=", ".join(f"{o:.3f}" for o in d3[("D", 1)]["orders"]), o2=", ".join(f"{o:.3f}" for o in d3[("L", 3)]["orders"]),
    no=F_V3["v3_orders_outside_window"], nt=F_V3["v3_orders_total"], w0=WIN[0], w1=WIN[1], mg=F_V3["v3_orders_outside_window__margin"], ov=F_V3["v3_time_gap_over_estimate"],
    nit=F_V3["v3_newton_iterations_max"], tail=F_V4["v4_tail_fraction_max"], t02=P["tau0_second"], rt2=P["rtol_second"], v5=F_V5["v5_gap_second_route"], vo1=F_V6["_order_min"], vo2=F_V6["_order_max"],
    v6=F_V6["v6_limit_gap"], vn=F_V6["v6_orders_outside_window"], vt=F_V6["v6_orders_total"], v7=F_V2["v7_e1_gap"])

# %%
out_ = [f"{c} $m_{{{n}}}$" for (c, n), v in d3.items() if any(o < WIN[0] or o > WIN[1] for o in v["orders"])]
above_ = [f"{c} $m_{{{n}}}$ ({', '.join(f'{o:.3f}' for o in v['orders'])})" for (c, n), v in d3.items() if any(o < WIN[0] or o > WIN[1] for o in v["orders"])]
say("**Orders per quantity and case.** The windows were fixed before the run and are applied to each quantity and case: a miss is recorded, never re-windowed. "
    "Time ladders with an order outside the window [<<w0:g>>, <<w1:g>>]: <<out:s>>. The space ladders have <<so:d>> of <<st:d>> orders outside it.",
    w0=WIN[0], w1=WIN[1], out="; ".join(above_) if above_ else "none", so=F_V2["v2_orders_outside_window"], st=F_V2["v2_orders_total"])

# %%
# Every claim, with a break-table row that moves it. The functions above take the defect as an argument.
M0 = {}
for d_ in (F_V2, F_V3, F_V4, F_R2, F_V1, F_M2, F_R3, F_R4, F_V5, F_V6):
    M0.update({k_: v_ for k_, v_ in d_.items() if not k_.startswith("_")})
M0["check_values_worst_gap"] = float(max(abs(v) for v in CHECK_DEV.values()))
M0["check_values_rows"] = len(CHECK_DEV)
STRUCT = {
    "check_values_worst_gap": "assert_check_values raises before any claim when a row misses its rtol (1e-11 to 1e-5), so a defect in a function stops the page instead of moving this number",
    "check_values_rows": "the number of rows of data/check_values.csv",
    "v2_orders_total": "the number of orders of the space ladders (three moments, two cases, four triples)",
    "v3_orders_total": "the number of orders of the time ladders (three moments, two cases, three triples)",
    "v3_newton_iterations_max": "the system is linear: the first Newton step solves it and the second confirms a step at round-off; no argument of the page changes that",
    "r3_grid_points": "the number of points of the page's grid",
    "v6_orders_total": "the number of orders of the limit ladder (five quantities, one triple)",
}
BOUNDS = {
    "v2_order_min": (WIN[0], WIN[1], "theory", "first-order upwind: observed orders in [0.9, 1.1]"),
    "v2_order_max": (WIN[0], WIN[1], "theory", "first-order upwind: observed orders in [0.9, 1.1]"),
    "v2_richardson_gap": (None, 1e-5, "chosen", "the Richardson value within 1e-5 of the exact moment (planning run: 4e-12 to 2.5e-6)"),
    "v2_richardson_over_estimate": (None, 3.0, "chosen", "within three Richardson error estimates"),
    "v2_m0_invariant": (None, 1e-11, "identity", "the total number is an invariant of the scheme up to round-off"),
    "v2_resolution_over_roundoff": (1e3, None, "theory", "the finest successive difference at least 1000 times the round-off companion"),
    "v7_e1_gap": (None, 1e-6, "chosen", "the finite-volume route within 1e-6 absolute of the exact route"),
    "v3_time_gap_over_estimate": (None, 3.0, "chosen", "within three Richardson error estimates"),
    "v4_tail_fraction_max": (None, 1e-12, "chosen", "at most 1e-12 of any moment beyond the outer end"),
    "r2_ode_gap": (None, 1e-9, "tolerance", "matrix exponential and DOP853 against quadrature"),
    "v1_closure_gap": (None, 1e-9, "tolerance", "the closure formulas against the check values (their rtol is 1e-9 to 1e-11)"),
    "r3_e1_l2_gap": (None, 1e-7, "chosen", "the first-moment miss at the test time within 1e-7 absolute of the check value"),
    "r3_e1_l3_gap": (None, 1e-7, "chosen", "the first-moment miss at the test time within 1e-7 absolute of the check value"),
    "r4_chk2_ratio_min": (5.2, None, "chosen", "the lower end of the statement that the consistency check is at least 5.2 times the first-moment miss"),
    "r4_tau_cross_gap": (None, 1e-6, "chosen", "the crossover within 1e-6 relative of the check value"),
    "v5_gap_second_route": (None, 1e-7, "tolerance", "the closed systems by a second route within 1e-7 absolute"),
    "v5_ratio_uncertainty": (None, 1e-4, "chosen", "the integration uncertainty moves the ratios to |e1(2)| by at most 1e-4, far below the band margin"),
    "v6_limit_gap": (None, 1e-6, "tolerance", "the extrapolated limits within 1e-6 absolute of the closed forms"),
}
MIN_MARGIN = {"v2_orders_outside_window": 1e-3, "v3_orders_outside_window": 1e-3, "v6_orders_outside_window": 1e-3, "r3_e1_l2_grid_below_limit": 1e-4, "r3_e1_l3_grid_below_limit": 1e-4,
              "r3_count_l3_better": 1e-6, "r4_stab_in_band": 1e-2, "r4_chk2_over_count": 0.5, "r4_worse_beyond": 1e-4, "r4_better_below": 1e-4}
VALUE_RTOL = {"r4_tau_cross": 1e-6, "r3_e1_l2_limit_abs": 1e-8, "r3_e1_l3_limit_abs": 1e-8, "r4_stab_ratio_limit": 1e-6, "r4_chk2_ratio_limit": 1e-8,
              "r3_static_mm1_l2_limit": 1e-8, "m2_mu0_printed_rel_gap": 1e-6}


def register(M0):
    n = 0
    for name, v in M0.items():
        if name.endswith("__margin"):
            continue
        if name in STRUCT:
            if isinstance(v, float):
                claims.bound(name, v, max=1e-5, basis="identity", structural=True, note=STRUCT[name])
            else:
                claims.exact(name, v, structural=True, note=STRUCT[name])
        elif name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
        elif name + "__margin" in M0:
            claims.exact(name, v, margin=M0[name + "__margin"], min_margin=MIN_MARGIN.get(name, 1e-6))
        elif isinstance(v, (bool, int, np.integer)):
            claims.exact(name, v)
        else:
            claims.value(name, v, rtol=VALUE_RTOL.get(name, 1e-4))
        n += 1
    return n


print(f"{register(M0)} claims registered; page computations so far (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ### Break table
#
# Each claim above is registered with the check that decides it. The table injects one defect per row through a call argument of the same function the claim uses (never by editing a result) and records the value every claim it
# moves takes with the defect. A row that leaves no finite value for a claim catches nothing, so a study that raises is listed apart. Some space and time break rows run the first four levels, so their order-miss counts cover the triples available on those levels. The Richardson gap is recorded only from the full space ladder.
# The claims marked structural are the page's own counts and the check-value gap, which is asserted before the claims.

# %%
DEFECTS = [
    ("face velocity evaluated at rho_f + sqrt(h)/8", [(f_v2, {"vcoef": 0.125, "levels": LEVELS_ROW})]),
    ("nucleation flux multiplied by 1.001", [(f_v2, {"nucleation_scale": 1.001}), (f_v3, {"nucleation_scale": 1.001, "levels": LEVELS_ROW})]),
    ("van Leer ConvFluxTVD in place of upwind", [(f_v2, {"scheme": "vanleer", "levels": LEVELS_ROW})]),
    ("Crank-Nicolson in place of backward Euler", [(f_v3, {"theta": 0.5, "levels": LEVELS_ROW})]),
    ("outer end of the domain at rho = 5.2 (D) and 5.5 (L)", [(f_v4, {"cuts": {"D": 5.2, "L": 5.5}})]),
    ("factor n dropped from n beta1 mu_n in Eq 3.8", [(f_r2, {"no_n": True})]),
    ("one-size closure mu_(-1) = mu0^2/mu1 in place of Eq 3.12", [(f_r3, {"l2_closure": "mono"}), (f_r4, {"l2_closure": "mono", "cross": False})]),
    ("one-size closure in place of the level-3 closure", [(f_r3, {"l3_closure": "mono"})]),
    ("Eq A.13 as printed", [(f_r3, {"printed": True}), (f_v1, {"printed": True}), (f_r4, {"printed": True, "cross": False})]),
    ("Eq A.13 with its factorial in the M2 test", [(f_m2, {"printed": False})]),
    ("k3 halved in the level-3 closure", [(f_r3, {"k3_scale": 0.5}), (f_r4, {"k3_scale": 0.5, "cross": False})]),
    ("k3 raised by 5 % in the level-3 closure", [(f_r4, {"k3_scale": 1.05})]),
    ("consistency checks fed the exact moments", [(f_r4, {"chk_on": "exact", "cross": False})]),
    ("second route started at tau = 1", [(f_v5, {"tau0_second": 1.0})]),
    ("limit ladder at R = 20, 63, 200", [(f_v6, {"r_ladder": (20.0, 20.0 * np.sqrt(10.0), 200.0)})]),
]
claims.define_rows([r_ for r_, _ in DEFECTS])
BREAK, CRASH = [], {}
T_BREAK = time.time()
for row, parts in DEFECTS:
    Mb = {}
    for fn, kw in parts:
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Mb.update(fn(**kw))
        except (ValueError, RuntimeError, NewtonBreakdown, np.linalg.LinAlgError, IndexError, KeyError, ZeroDivisionError, OverflowError) as e_:
            CRASH.setdefault(row, []).append(f"{fn.__name__}: {type(e_).__name__}: {str(e_)[:70]}")
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue                                    # only finite values are recorded
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))
TIMES["break table"] = time.time() - T_BREAK

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<62} {'recorded':>8} {'failed':>7}")
for r_, _ in DEFECTS:
    print(f"{r_[:62]:<62} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
for r_, msgs in CRASH.items():
    for m_ in msgs:
        print(f"  study raised in row '{r_[:40]}': {m_}")
_caught = {m_ for r_, m_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
n_struct = sum(1 for k_ in claims.metrics if claims.metrics[k_].get("structural"))
print(f"\n{len(by_row)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row ({n_struct} structural); open: {', '.join(_open) or 'none'}")
print("\nclaims no row can move (structural), with the reason:")
for k_ in sorted(k_ for k_ in claims.metrics if claims.metrics[k_].get("structural")):
    print(f"  {k_}: {STRUCT[k_]}")

# %% [markdown]
# ## What the numbers say

# %%
say("**For the empty-start batch case with the paper's diffusion-controlled growth law, the first-moment misses have limits ($\\tau \\to \\infty$) of 1 - $\\sqrt{15}/4$ = <<l2:.2%>> for the leading term and <<l3:.2%>> for the next term, "
    "and on the grid both misses stay below them (at <<g2:d>> and <<g3:d>> of <<n:d>> grid times). "
    "The stability of the earlier moments estimates the leading-term miss within a factor of 2 at <<sb:d>> of <<n:d>> grid times, understating it at long times (smallest ratio <<smin:.3f>>), "
    "while the consistency check of Eq 3.14, which tests the third moment and not the first, is at least <<cm:.1f>> times the first-moment miss at <<cc:d>> of <<n:d>> grid times; the check is <<m3a:.2f>> to <<m3b:.2f>> times the error of the third moment that Eq 3.14 computes, not of the one that the closed equations carry (Eq 3.15). "
    "Beyond $\\tau$ = <<tc:.1f>> the check one level up, which tests the fourth moment, is the larger of the two checks although its closure has the smaller first-moment miss, at <<wb:d>> of <<bp:d>> grid times.** "
    "Within a factor of 2 means $0.5 \\le \\text{stab}/|e_1(2)| \\le 2$, which holds at <<sb:d>> of <<n:d>> grid points (the smallest ratio is <<smin:.3f>>, so the band's margin is <<smg:.3f>>) and in the limit (<<slim:.4f>>); "
    "The check exceeding the first-moment miss at least twofold means $\\text{chk}_2/|e_1(2)| > 2$, which holds at <<cc:d>> of <<n:d>> points (smallest <<cmin:.3f>>, limit <<clim:.4f>>). The next term beats the leading term at <<cb:d>> of <<n:d>> points. "
    "In V5 the largest second-route gap across the guide quantities is <<v5:.1e>>; dividing it by the smallest reference $|e_1(2)|$ gives <<ru:.0e>>, compared with the band margin of <<smg:.3f>>. "
    "The tested finite-volume moments converge at observed first order under space refinement; at the test time, using the Richardson finite-volume $m_1$ changes the closure miss by <<v7:.1e>> absolute.",
    l2=F_R3["r3_e1_l2_limit_abs"], l3=F_R3["r3_e1_l3_limit_abs"], cm=F_R4["r4_chk2_ratio_min"], tc=F_R4["r4_tau_cross"], sb=F_R4["r4_stab_in_band"], n=len(TAUS),
    smin=F_R4["r4_stab_ratio_min"], smg=F_R4["r4_stab_in_band__margin"], slim=F_R4["r4_stab_ratio_limit"], cc=F_R4["r4_chk2_over_count"], cmin=F_R4["r4_chk2_ratio_min"],
    clim=F_R4["r4_chk2_ratio_limit"], m3a=F_R4["r4_chk2_over_mu3_miss_min"], m3b=F_R4["r4_chk2_over_mu3_miss_max"], cb=F_R3["r3_count_l3_better"], v7=F_V2["v7_e1_gap"],
    g2=F_R3["r3_e1_l2_grid_below_limit"], g3=F_R3["r3_e1_l3_grid_below_limit"], wb=F_R4["r4_worse_beyond"], bp=F_R4["r4_beyond_points"],
    v5=F_V5["v5_gap_second_route"], ru=F_V5["v5_ratio_uncertainty"])

# %% [markdown]
# **What the page does not claim.** That the closure is inadequate in general: it tests one growth law, one nucleation law, an empty start and a constant environment. That the paper's statement that "a very small number of terms of the Laguerre series will generally be found adequate" is refuted: the page quantifies this case, and the paper gives no numerical tolerance for adequacy. That the paper computed this case (it prints no example). That the consistency check is useless: it is several times the first-moment miss, but close to the error of the third moment that Eq 3.14 computes, which is what it tests. That the paper is the origin of the population balance. Anything from Ramkrishna (2000). Any experimental agreement (there are no data). That the page's ladders say anything about other growth laws.

# %% [markdown]
# ## What pymrm adds
#
# **pymrm adds the finite-volume operators, Newton for the implicit steps, and the root finder and order checks.** The balance in the size coordinate is assembled by `construct_convflux_upwind` (the face velocity, the nucleation flux as the inflow face value, the outflow boundary) and `construct_div`;
# `pymrm.newton` solves each backward-Euler step (linear, so it converges in its first step and the second iteration confirms); `ConvFluxTVD` supplies the higher-order break row; `checks.observed_orders` gives the orders and Richardson values and `checks.find_roots` the crossover of the two guides and the self-similar limit of the level-3 system.
# Nothing else is pymrm: the exact solutions are closed form, the moment equations and the closures are NumPy and SciPy (`solve_ivp`, `expm`), and the case has no coupling of domains or phases for pymrm to assemble.

# %% [markdown]
# ## Reuse
#
# `model.FVBalance(case, cells_per_unit, par, rho_max=...)` builds the constant operator for a growth law $G(\rho) > 0$ and a constant flux of nuclei of one size at the lower end of the domain. For another growth law replace both `growth` and `nucleation_value`; the second must return the nucleation flux divided by $G(1)$.
# Set `rho_max` well beyond the largest size reached: what passes it is lost without a warning. Read the moments with `moment`.
#
# To test another closure in the closed system of case D, replace `closed_form.mm1_l2`, call `solve_closed(taus, level=2)` and compare the first moment with `m_D(1, taus)`. `solve_closed` has levels 2 and 3 only. It stops when $\lambda$ falls to 1, also with your closure.
# `closed_form.gamma_params`, `k_n` and `a13` evaluate the Laguerre closures from given moments. For $\mu_{-1}$ they need $\lambda > 1$, that is $\mu_2 < 2\mu_1^2/\mu_0$, and they do not test it: below that the result is negative. For a narrow size distribution (large $\lambda$) round-off spoils the higher levels, so compare successive levels.
#
# Related pages: `J2.2` (MSMPR crystalliser, steady population balance; planned), `J2.6` (Smoluchowski coagulation, closed forms),
# `J2.7` (drop breakage and coalescence by fixed pivots) and `J5.6` (the Smith-Ewart equations for emulsion polymerisation, a batch moment problem). `J2.5` tests another closure, the quadrature method of moments, on the same growth law. `J2.12` solves growth on a size axis with high-resolution schemes, also for growth that depends on size.
#
# ## References
#
# Hulburt, H. M. and Katz, S. (1964). *Some problems in particle technology: a statistical mechanical formulation.* Chemical Engineering Science **19**(8), 555-574, doi 10.1016/0009-2509(64)85047-8. Read in full for this page (journal pages 555 to 574).
#
# Ramkrishna, D. (2000). *Population Balances.* Academic Press: the catalogue's second reference, the monograph not on disk, not consulted.

# %%
# Prose literals of README.md and meta.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r3_e1_l2_limit_abs": ["3.18%"], "r3_e1_l3_limit_abs": ["1.46%"],
    "r3_e1_l2_grid_below_limit": ["17"], "r3_e1_l3_grid_below_limit": ["17"], "r3_count_l3_better": ["17"], "r3_grid_points": ["17"],
    "r4_stab_in_band": ["17"], "r4_stab_ratio_min": ["0.556"], "r4_chk2_over_count": ["17"], "r4_chk2_ratio_min": ["at least 5.2"], "r4_chk2_over_mu3_miss_min": ["1.02"], "r4_chk2_over_mu3_miss_max": ["1.29"], "r4_tau_cross": ["277.5"],
    "r4_worse_beyond": ["12"], "r4_beyond_points": ["12"],
    "v2_orders_outside_window": ["0"], "v2_orders_total": ["24"], "v3_orders_outside_window": ["2"], "v3_orders_total": ["18"],
    "m2_mu0_printed_rel_gap": ["-0.2117"], "v4_tail_fraction_max": ["at most 1e-12"],
    "v6_limit_gap": ["at most 1e-6"], "v5_gap_second_route": ["at most 1e-7"], "r2_ode_gap": ["at most 1e-9"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
print(f"run time (here {time.time() - T_START:.0f} s); split: " + ", ".join(f"{k_} (here {v_:.0f} s)" for k_, v_ in TIMES.items()))
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

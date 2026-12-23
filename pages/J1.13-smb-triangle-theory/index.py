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
# title: "The SMB triangle: where equilibrium theory puts complete separation, and the purities just outside it"
# description: "Storti, Mazzotti, Morbidelli and Carra (1993) turn complete separation in a four-section countercurrent adsorber into a region of the (m2, m3) plane. Where a point leaves that region across a curved edge, equilibrium theory keeps one product pure and a flux balance gives the purity of the other. The page derives these purities, confirms them with a pymrm staged true moving bed and compares them with the calculated purities of the paper's Table 3."
# categories: [sec:J, struct:S5, struct:S7, tier:T1, data:tier2]
# date: 2026-12-21
# ---
#
# # The SMB triangle: where equilibrium theory puts complete separation, and the purities just outside it
#
# **Catalog ID:** `J1.13` · **Structures:** `S5`, `S7` · **Tier:** T1
#
# A simulated moving bed (SMB) separates two components, A (more adsorbed) and B, with a desorbent D of
# intermediate strength, by moving the ports of a ring of columns so that the solid appears to move against the
# fluid. Storti, Mazzotti, Morbidelli and Carra (1993) treat the equivalent true countercurrent unit with
# equilibrium theory (no mass-transfer resistance, no axial mixing) and a constant-selectivity isotherm, and find the
# region of the flow rate ratios $m_2$ and $m_3$ of the two central sections in which both products are pure,
# provided the two outer sections regenerate the solid and the desorbent.
# **Where an operating point leaves that region across one of its two curved edges, one product stays pure, as the
# paper says, and a flux balance over one section gives the purity of the other: 80.9, 84.7 and 99.6 % for the
# paper's runs G, C and J, where its Table 3 prints 81.0, 84.6 and 99.4 % as calculated.** Each difference is within
# what the rounding of the printed inputs allows. A pymrm staged true moving bed, extrapolated in its number of
# equilibrium stages, gives the same three purities to within 0.0001 percentage points.
#
# The paper prints no formula for the purities outside the region; it refers to Storti et al. (1989) for their
# calculation (p. 481). That paper was not read, so whether it has the closed forms derived here is not known. The page
# also gives the purities for the zone in which sections 2 and 3 both sit at the feed state. On a grid, the paper's
# explicit boundaries and its implicit conditions describe the same region for the three printed systems. The rounding
# of run J's printed inputs allows either side of the boundary, but its printed calculated purity is reached only
# outside, where the paper places the run. With one feed composition for all runs, the search finds no set of inputs that meets all
# the printed purities at once.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.13-smb-triangle-theory"  # equals the page directory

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
# Imports. pymrm: construct_convflux_upwind, construct_div and newton (the staged true moving bed, in model.py),
# checks.check_jacobian, checks.observed_orders and checks.find_roots. numpy and scipy: the region, the closed
# forms, the joint min-max (SLSQP) and the equilibrium-dispersive route (solve_bvp).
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
# In a four-section countercurrent unit the solid moves from section 4 to section 1 and the fluid the other
# way. Desorbent enters before section 1, the extract (rich in A) leaves between sections 1 and 2, the feed enters
# between sections 2 and 3 and the raffinate (rich in B) leaves between sections 3 and 4. Each section $j$ is
# characterised by the ratio $m_j$ of the net fluid flow to the solid flow. Sections 1 and 4 regenerate the solid
# and the fluid; sections 2 and 3 do the separation, so complete separation is a region of the
# $(m_2, m_3)$ plane. For $\Omega_F$ not close to $K_D$ the paper calls "the triangle WUD" "a good approximation of
# the complete separation region" (p. 483). The page treats only the constant-selectivity stoichiometric isotherm with a desorbent of intermediate
# strength.
#
# The paper tests its region against six SMB runs of Storti et al. (1992), which it cites and this page does not
# consult, and states that the agreement between experimental and calculated purities "is not very close,
# because of the approximations intrinsic in the equilibrium theory model" (p. 485). It adds that the location of the
# runs relative to the region is "fully coherent with the observed separation performance of the unit". The page asks
# three things of the printed material: whether the explicit boundaries and the optimum W are exact consequences of the
# implicit conditions, where the runs fall once the rounding of the printed inputs is allowed for, and what
# equilibrium theory gives for the purities outside the region, the numbers Table 3 prints as "Calculated".

# %% [markdown]
# ## The published model
#
# Steady state of Eq. 1 (p. 472) in section $j$, with $x \in [0, 1]$, fluid entering at $x = 0$ and solid at
# $x = 1$, makes the net flux of each component constant:
# $$\frac{\mathrm d}{\mathrm dx}\left[m_j\, y_i - \theta_i\right] = 0,$$
# with $y_i$ the fluid mole fraction and $\theta_i$ the adsorbed fraction of the constant-selectivity
# stoichiometric isotherm, Eq. 8 (p. 473),
# $$\theta_i = \frac{K_i\, y_i}{K_A y_A + K_B y_B + K_D y_D}, \qquad K_B < K_D < K_A .$$
# Only ratios of $K$ enter. The feed (free of D) is characterised by Eq. 14 (p. 475),
# $$\Omega_F = \frac{K_A K_B}{K_A y_A^F + K_B y_B^F}.$$
# Storti et al. (1989, not consulted) gave the boundaries of the region in implicit form; the explicit ones are the
# aim of the 1993 paper (p. 474).
#
# **Implicit conditions.** With $b_1 = K_B + K_D m_3 - (K_D - K_B)\,y_B^F (m_3 - m_2)$, $c_1 = K_B K_D m_3$,
# $b_2 = K_A + K_D m_2 - (K_A - K_D)\,y_A^F (m_3 - m_2)$, $c_2 = K_A K_D m_2$ (Eqs. 39-42, p. 478), complete
# separation requires (Eqs. 60-64, p. 480)
# $$b_2 - \sqrt{b_2^2 - 4c_2} > b_1 - \sqrt{b_1^2 - 4c_1},\quad b_2 + \sqrt{b_2^2 - 4c_2} > b_1 + \sqrt{b_1^2 - 4c_1},
# \quad b_2^2 - 4c_2 > 0,\quad b_1^2 - 4c_1 > 0,\quad m_3 > m_2 .$$
# The page calls the five left-minus-right sides $e_{60}, \dots, e_{64}$.
#
# **Explicit boundaries** (Eqs. 65-69, pp. 480-481): line WD,
# $K_A(K_D - K_B) m_2 + K_B(K_A - K_D) m_3 = \Omega_F (K_A - K_B)$; line WU, $y_B^F m_2 + y_A^F m_3 = 1$;
# curve QA, $m_3 = m_2 + (\sqrt{K_A} - \sqrt{K_D m_2})^2 / (y_A^F (K_A - K_D))$; curve RB,
# $m_2 = m_3 - (\sqrt{K_B} - \sqrt{K_D m_3})^2 / (y_B^F (K_D - K_B))$; and the diagonal. Vertices (Eqs. 70-78,
# p. 481): A and B on the diagonal at $K_A/K_D$ and $K_B/K_D$, $W = (\Omega_F/K_A, \Omega_F/K_B)$, $U = (1, 1)$,
# and the tangent points Q, R (for $\Omega_F < K_D$) or S, T (for $\Omega_F > K_D$). Eqs. 58-59 (p. 480) make
# W the optimum. Sections 1 and 4 regenerate for $m_1 > K_A/K_D$ and $m_4 < K_B/K_D$ above a small negative bound
# (Table 1, p. 477). Table 3's $m_j$ come from the SMB through Eq. 82 (p. 484), the paper's kinematic similarity
# between SMB and true countercurrent unit; switch time and flow rates are not printed.
#
# **Derived by this page.** Outside the region the paper refers to Storti et al. (1989, not consulted), whose
# solution of Eqs. 1 and 2 gives "the composition of every stream leaving the unit", and it states which product stays pure on
# each side: the raffinate left of line WB, the extract above line WA; far from the region it draws no conclusion
# (p. 481). It prints no formula for the purities, and it calls Table 3's values those of "the equilibrium theory model in Eqs. 1
# to 3" (p. 485). The page derives closed forms of its own; whether the 1989 paper has them is not known. With no A in section 3, the net upward flux of B is
# $f_B = m_3 y - K_B y/(K_D - (K_D - K_B) y)$, largest at $y^{\ast} = (K_D - \sqrt{K_B K_D/m_3})/(K_D - K_B)$, where it is
# the tangency capacity $g^{\ast}(m_3) = (\sqrt{K_D m_3} - \sqrt{K_B})^2/(K_D - K_B)$; likewise the maximum net downward flux of A in
# section 2 is $h^{\ast}(m_2) = (\sqrt{K_A} - \sqrt{K_D m_2})^2/(K_A - K_D)$. Eq. 68 is exactly
# $(m_3 - m_2)\, y_B^F = g^{\ast}(m_3)$ and Eq. 67 exactly $(m_3 - m_2)\, y_A^F = h^{\ast}(m_2)$. With sections 1 and 4
# regenerating and $a = m_3 - m_2$:
# - RB zone ($e_{63} < 0 < e_{62}$, below R, $m_3 > K_B/K_D$): raffinate pure, the B in excess of $g^{\ast}$ leaves with the extract,
#   $P_E = a\, y_A^F / (a - g^{\ast}(m_3))$;
# - QA zone ($e_{62} < 0 < e_{63}$, right of Q, $m_2 < K_A/K_D$): extract pure, $P_R = a\, y_B^F / (a - h^{\ast}(m_2))$;
# - feed zone ($m_2 < \Omega_F/K_A$, $m_3 > \Omega_F/K_B$): sections 2 and 3 at the feed state,
#   $P_E = (\theta_A^F - m_2 y_A^F)/(1 - m_2)$, $P_R = (m_3 y_B^F - \theta_B^F)/(m_3 - 1)$.
#
# The RB and QA formulas approach 100 % at their corresponding tangency curves. In the feed zone the extract and raffinate approach 100 % at $m_2 = \Omega_F/K_A$ and $m_3 = \Omega_F/K_B$, respectively. Between the zones (below line WR but above curve RB, for example) the page
# derives none, and `model.et_purities` raises there and wherever sections 1 or 4 do not regenerate.
#
# The two limits on $m_3$ and $m_2$ come from the slope of the flux at $y = 0$. In section 3 it is
# $m_3 - K_B/K_D$: for $m_3 < K_B/K_D$ the flux $f_B$ falls from $y = 0$ on, so $y^{\ast}$ is negative, no B moves up and all
# of it leaves with the extract, which then has the A to B ratio of the feed. For $m_2 > K_A/K_D$, in the same way, no
# A moves down in section 2 and the raffinate has the ratio of the feed. $g^{\ast}$ and $h^{\ast}$ do not hold there, and
# `model.et_purities` raises (R4 shows one point beyond each limit). For linear isotherms Mazzotti, Storti and
# Morbidelli (1997, J. Chromatogr. A 769, p. 7) give the limits $m_2 < H_A$ and $m_3 > H_B$ in the same way.
#
# | symbol | code | meaning |
# |---|---|---|
# | $K_A, K_B, K_D$ | `P[0], P[1], P[2]` | equilibrium ratios of Eq. 8 |
# | $y_A^F, y_B^F$ | `P[3], P[4]` | feed mole fractions |
# | $m_j$ | `m[j-1]` | flow rate ratio of section $j$ (Eq. 4) |
# | $e_{60} \dots e_{64}$ | `model.conds` | the five implicit conditions |
# | $g^{\ast}, h^{\ast}$ | `model.gstar`, `model.hstar` | tangency capacities (page's derivation) |
# | $N$ | `StagedTMB.N` | equilibrium stages (cells) per section |

# %% [markdown]
# ## Parameters and assumptions
#
# - Table 2 (p. 484) gives the experimental system; the paper says $\Gamma^\infty$ and the $K_i$ were estimated
#   "by fitting the results of some preliminary breakthrough experiments performed directly on the SMB pilot
#   plant" (p. 484), with no uncertainty. **CHOSEN readings:** $K_B = 1$ exact (the reference of the ratios);
#   $y_B^F = 1 - y_A^F$ (the feed free of D); one feed composition for all six runs.
# - The page uses the caption parameters for Figs. 8 and 9 (p. 480) and the Fig. 13 cases (p. 484), whose plotted markers are checked in R7.
# - **Rounding corners (CHOSEN):** half a unit of the last printed digit of $K_A$, $K_D$, $y_A^F$, $m_2$ and $m_3$,
#   all $2^5$ sign combinations; a run is "inside" or "outside" only when every corner agrees.
# - The staged model, its stage ladder, the cut through run F and the purity target of its edges are CHOSEN by
#   the page; they are set in `model.Config` and printed below.

# %%
t2 = load_data("storti-1993-table2.csv", page=PAGE)
TABLE2 = {r.symbol: float(r.value) for r in t2.itertuples()}
print(t2.to_string(index=False))
print(f"\nsigma = rho_s Gamma_inf / rho_f = {TABLE2['rho_s'] * TABLE2['Gamma_inf'] / TABLE2['rho_f']:.6f}, "
      f"eps* = eps + eps_p (1 - eps) = {TABLE2['eps'] + TABLE2['eps_p'] * (1 - TABLE2['eps']):.4f}")
C0 = M.C0
print(f"CHOSEN: stages per section {C0.ladder} (runs G, C, J, B), {C0.ladder_short} (F, H); cut m3 - m2 = "
      f"{C0.cut_a:.3f} with N = {C0.cut_levels}; purity target {C0.target:g} %; dispersion {C0.ed_deltas}")

# %% [markdown]
# ## The data
#
# Two printed tables (tier 2) and three DIGITISED figure reads (tier 4), each with a provenance sidecar. Table 3
# keeps the experimental purities as printed text, ">" marking a lower bound. The figure reads are 600 ppi
# reads of the Fig. 11 sketch, the Fig. 13 markers and the Fig. 14 run dots. The page uses them for the misprint and
# figure comparisons. `check_values.csv` holds independent check values computed from the
# same equations by a second route (numpy and scipy, not the page's code). No data is borrowed from another page.

# %%
T3 = load_data("storti-1993-table3.csv", page=PAGE, dtype=str)
for c in ("m1", "m2", "m3", "m4"):
    T3[c] = T3[c].astype(float)
DATA = dict(table2=TABLE2, table3=T3, fig11=load_data("storti-1993-fig11-points.csv", page=PAGE),
            fig13=load_data("storti-1993-fig13-points.csv", page=PAGE),
            fig14=load_data("storti-1993-fig14-run-points.csv", page=PAGE))
print(T3.to_string(index=False))
for name in ("storti-1993-table2.csv", "storti-1993-table3.csv", "storti-1993-fig14-run-points.csv"):
    print(cite_data(load_meta(name, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# **The staged true moving bed (CHOSEN, not the paper's model).** Each section has $N$ cells with unknowns
# $(y_A, y_B)$ in an array of shape $(N, 2)$, spatial axis first. The fluid flux $m_j y$ is one
# `construct_convflux_upwind` operator with unit velocity scaled by $m_j$ (upwind for $m_j > 0$), the solid flux $-\theta(y)$ a second one with velocity
# $-1$ applied to $\theta(y)$; streams in opposite directions need one operator each. Each operator's inlet value is
# an external unknown through `shapes_d` (with `d = 1` as the coefficient on that vector) and its outlet is
# `{"outflow": True}`; `construct_div` uses `nu = 0` (Cartesian). First-order upwind then gives
# $m_j (y_k - y_{k-1}) = \theta(y_{k+1}) - \theta(y_k)$, the countercurrent cascade of $N$ equilibrium stages per
# section, with zero dispersion. The 16 inlet values (fluid and solid of four sections) close with 16 node rows,
# the page's reading of the node balances of Eqs. 19-30 (pp. 477-478): $m_1 y_{in,1} = m_4 y_{out,4}$ (desorbent free of A and B),
# $y_{in,2} = y_{out,1}$ (extract), $m_3 y_{in,3} = m_2 y_{out,2} + (m_3 - m_2) y^F$ (feed),
# $y_{in,4} = y_{out,3}$ (raffinate), and the solid entering section $j$ is the solid leaving section $j+1$
# (section 4 receives section 1's). Outlet values are the outlet face fluxes divided by the velocity. All of it is
# one sparse system of $8N + 16$ unknowns, solved by `pymrm.newton` (tol 1e-12) with the analytic Jacobian
# ($\partial\theta/\partial y$ in closed form), checked once with `pymrm.checks.check_jacobian`. The operators are
# built once per $N$. The page solves the steady true moving bed, never the port switching of an SMB; Eq. 82 is
# the paper's statement of what $m_j$ means for the SMB runs.
#
# The ladders start cold at $N = 100$, with cell and fluid inlet compositions at $0.3\,y^F$ and solid inlet
# fractions at $\theta(0.3\,y^F)$, and continue in $N$ by interpolation. On the cut through run F each solve is
# warm-started from the nearest solved $m_2$ and continued in $m_2$, with bounds $[0, 1]$ on every fraction
# (CHOSEN). The 99 % edges are roots found by `find_roots`. The equilibrium-dispersive route (scipy's
# `solve_bvp`, tol 1e-8) adds a fluid dispersion $\delta$ to each section, keeps the fluid fractions continuous
# at the nodes and lets the total flux jump by each external stream; it uses a separate transport discretisation and
# node equations, shares the equilibrium isotherm with the staged route, and uses the staged profile as its initial
# guess.
#
# The cell below runs every study once and asserts the page's functions against the independent check table
# before any claim is registered.

# %%
_t = time.time()
B, CV = M.run(C0, DATA, ("region", "runs", "cut_et", "joint", "ladder", "cut", "limits", "ed", "jac"), times=TIMES)
CHECK = assert_check_values(CV, page=PAGE)
print(f"{len(CHECK)} check values reproduced (here study times " + ", ".join(f"{k} {v:.1f} s" for k, v in TIMES.items())
      + ")")

# %% [markdown]
# ## Results

# %%
c5 = {r: B[f"c5_{r}"] for r in "GCJ"}
c7 = B["c7"]
say("**Main result. Beyond the curved edges of the region the flux balance gives <<cG:.1f>> % extract purity for run G "
    "and <<cC:.1f>> and <<cJ:.1f>> % raffinate purity for runs C and J; Table 3 prints <<pG:.1f>>, <<pC:.1f>> and "
    "<<pJ:.1f>> % as calculated.** The pymrm staged true moving bed tends to the same values: the Richardson "
    "extrapolation (1600, 3200, $p = 2$) differs from them by <<gG:+.1e>> (G), <<gC:+.1e>> (C) and <<gJ:+.1e>> (J) "
    "percentage points. For <<n7>> of <<n7t>> calculated purities below 100 % (run B's two included), Table 3's printed rounding interval "
    "overlaps the closed-form range over the rounding corners. The nominal predictions fall outside those intervals, "
    "with differences from the printed values from <<dmin:+.3f>> to <<dmax:+.3f>> points. With one feed composition "
    "for all runs, the search found no input set that meets all five, and the smallest largest excess found was "
    "<<w1:+.4f>> points.\n\nThe explicit region of Eqs. 65-78 agrees with the implicit region of Eqs. 60-64 on a "
    "<<g>> x <<g>> grid for all three printed systems (<<mm>> mismatches in <<cells>> cells), and the boundary search "
    "approaches the paper's optimum W for $m_3 - m_2$. Run J is inside at <<nJ>> of <<nc>> rounding corners of its "
    "inputs; its printed calculated purity of <<pJ:.1f>> % is reached only outside. At <<N2>> stages per section the "
    "99 % purity edges on the cut through run F lie within <<d200:.1e>> in $m_2$ of the equilibrium-theory 99 % "
    "edges.".replace("99 %", f"{C0.target:g} %"),
    cG=c5["G"]["cf"], cC=c5["C"]["cf"], cJ=c5["J"]["cf"], pG=c7["G_PE"]["printed"], pC=c7["C_PR"]["printed"],
    pJ=c7["J_PR"]["printed"], g=1201, mm=B["c2_mismatch"], cells=B["c2_cells"], gG=c5["G"]["rich_gap"],
    gC=c5["C"]["rich_gap"], gJ=c5["J"]["rich_gap"], n7=B["c7_n_ok"], n7t=B["c7_n"],
    dmin=min(d["diff"] for d in c7.values()), dmax=max(d["diff"] for d in c7.values()),
    nJ=B["c4"]["J"]["n_in"], nc=B["c4_n_corners"], N2=C0.cut_levels[1], d200=B["c8_dev_200"],
    w1=B["c9"]["w1"])

# %% [markdown]
# ### R1: Eq. 14 against the captions, and the region for Figs. 8, 9 and 14

# %%
print(f"{'case':<14} {'Eq. 14':>14} {'rounded':>8} {'printed':>8}")
for key, w, r, p, ok in B["c1_rows"]:
    print(f"{key:<14} {w:14.11f} {r:>8} {p:>8} {'equal' if ok else 'DIFFERENT'}")
say("Eq. 14 rounded half up (exact rational arithmetic) matches <<n>> of <<t>> printed caption values of "
    "$\\Omega_F$; the closest call is Fig. 8, <<mg:.2e>> above the rounding edge 1.455.",
    n=B["c1_n_match"], t=B["c1_n"], mg=B["c1_margin"])
print(f"\n{'system':<7} {'inside (implicit)':>18}   vertex conditions")
for k in M.SYSTEMS:
    print(f"{k:<7} {B[f'c2_inside_{k}']:18d}")
say("At the checked vertices the two defining conditions vanish to numerical precision: the discriminant "
    "residuals reach <<d:.1e>> (here round-off) and the root-condition residuals for $e_{60}, e_{61}$ reach "
    "<<r:.1e>> (the square root of a round-off discriminant). The minimum of the other checked conditions is about "
    "<<o:.3f>>. The paper gives the straight sides from Eqs. 60 or 61, the curves from Eqs. 62 and 63, and the "
    "diagonal from Eq. 64 (pp. 480-481). The page checks which two conditions vanish at each tested vertex.",
    d=B["c2_vertex_disc"], r=B["c2_vertex_root"], o=B["c2_vertex_others"])


def region_plot(ax, P, runs=None, lim=None):
    """The implicit region (shaded) and the explicit boundary (lines) of one system."""
    v = M.vertices(P)
    top = lim or max(v["W"][1], v["A"][1]) + 0.1
    g = np.linspace(0.0, top, 601)
    G2, G3 = np.meshgrid(g, g, indexing="ij")
    ax.contourf(G2, G3, M.implicit_inside(G2, G3, P).astype(float), levels=[0.5, 1.5], colors=["#cde"])
    ax.contour(G2, G3, M.explicit_inside(G2, G3, P).astype(float), levels=[0.5], colors="k", linewidths=1)
    for nm, pt in v.items():
        ax.plot(*pt, "o", mfc="w", mec="k", ms=4)
        ax.annotate(nm, pt, textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.plot([0, top], [0, top], "k:", lw=0.8)
    if runs is not None:
        for _, r in runs.iterrows():
            ax.plot(r["m2"], r["m3"], "s", color="C3", ms=4)
            ax.annotate(r["run"], (r["m2"], r["m3"]), textcoords="offset points", xytext=(5, -9), color="C3")
    ax.set_xlabel("$m_2$")
    ax.set_ylabel("$m_3$")


fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (k, ttl) in zip(axs, (("fig8", "Fig. 8 parameters"), ("fig9", "Fig. 9 parameters"),
                              ("fig14", "Table 2 system with the Table 3 runs"))):
    region_plot(ax, M.SYSTEMS[k], T3 if k == "fig14" else None)
    ax.set_title(ttl, fontsize=10)
axs[2].set_xlim(0.5, 1.4)
axs[2].set_ylim(0.6, 2.0)
plt.tight_layout()
plt.show()

# %% [markdown]
# Shaded: the implicit region (Eqs. 60-64). Black line: the explicit boundary (Eqs. 65-69 between the vertices of
# Eqs. 70-78). The two regions agree at the sampled grid points.
#
# ### R2: Checking the paper's optimum W for m3 - m2

# %%
print(f"{'system':<7} {'W: m3 - m2':>12} {'grid max':>12} {'W - grid (steps)':>17} {'search max':>14} "
      f"{'scan neighbours':>22}")
for k, d in B["c3"].items():
    s = d["search"]
    print(f"{k:<7} {d['W']:12.9f} {d['grid']:12.9f} {(d['W'] - d['grid']) / d['h']:17.2f} {s['max']:14.9f} "
          f"{s['lo']:10.6f} {s['hi']:10.6f}")
say("The largest $m_3 - m_2$ on the <<g>>-point grid never exceeds W's (smallest margin <<m:.2e>>). A scan of "
    "$m_3 - m_2$ along the implicit boundary around W (rays from an interior point, each boundary point a root) "
    "changes direction exactly once, and a bounded search between the scan neighbours ends within <<s:.1e>> of "
    "W's value in every system (here; the window CHOSEN is 5e-4, ten steps of the local "
    "grid). The search approaches the paper's optimum at W, where lines WD and WU meet.",
    g=1201, m=B["c3_W_minus_grid_min"], s=max(abs(d["W"] - d["search"]["max"]) for d in B["c3"].values()))

# %% [markdown]
# ### R3: the six runs under the rounding of the printed inputs

# %%
runs = M._runs(DATA)
P14 = M.SYSTEMS["fig14"]
print(f"{'run':<4} {'m2':>6} {'m3':>6} {'inside at corners':>18} {'by inputs':>10} {'zone (nominal)':>15}")
for r, d in B["c4"].items():
    m1, m2, m3, m4 = runs[r]
    print(f"{r:<4} {m2:6.3f} {m3:6.3f} {d['n_in']:>11d} of {B['c4_n_corners']:<4d} {d['label']:>10} "
          f"{M.et_zone(m2, m3, P14):>15}")
JM = B["c4_J_match"]
say("F and H are inside at every rounding corner, G, C and B outside at every corner. Run J is inside at "
    "<<nJ>> of <<nc>> corners. The paper lists \"the experimental runs C, G and J, which lie outside the complete "
    "separation region in Figure 14\" and calls J \"very close to the boundary of the complete separation region\" "
    "(p. 485). At the printed inputs $e_{62}$ = <<e62:+.4f>> and J is outside. Of the five inputs varied "
    "individually to their rounding endpoints, <<nf>> flips J (<<names>>). With the other rounded inputs fixed at "
    "their printed values, J is inside on the low side of the $y_A^F$ threshold near <<yf:.4f>> (rounding range "
    "<<lo:.3f>> to <<hi:.3f>>), so the printed inputs alone leave it undecided.\n\nThe "
    "printed calculated raffinate purity places it. Inside the region equilibrium theory gives 100 %, so the "
    "<<pr:.1f>> % of Table 3 can only come from a point outside. The rounding box of run J contains such points: of "
    "<<n>> random input sets (uniform, seed 2, CHOSEN), <<nin>> lie inside the region and <<nm>> give a purity that "
    "rounds to <<pr:.1f>> %, with a largest $e_{62}$ of <<em:+.4f>> (outside is negative). So the paper's own calculation has run J outside, as "
    "it says.\n\n\"Line WA\" (p. 485) and \"line WB\" "
    "(pp. 481, 485) are read as the whole upper and left boundaries (straight segment plus curve): \"above line WA\" "
    "(p. 485) holds for C and J, which lie right of Q ($m_2$ <<qC:.3f>> and <<qJ:.3f>> "
    "against Q's <<q:.3f>>), beyond the curve QA; G lies below R ($m_3$ <<g3:.3f>> against <<r3:.3f>>), beyond the "
    "curve RB.", nJ=B["c4"]["J"]["n_in"], nc=B["c4_n_corners"], e62=B["c4_J_e62"], nf=B["c4_J_n_flip_inputs"],
    names=", ".join(f"${n}$" for n in B["c4_J_flip_names"]), yf=B["c4_J_yA_flip"], lo=C0.yA_feed - M.HALF[2],
    hi=C0.yA_feed + M.HALF[2], qC=runs["C"][1], qJ=runs["J"][1],
    q=M.vertices(P14)["Q"][0], g3=runs["G"][2], r3=M.vertices(P14)["R"][1], pr=JM["printed"], n=JM["n"], nin=JM["n_in"], nm=JM["n_match"],
    em=JM["e62_max"])

# %% [markdown]
# ### R4: the purities outside the region, three routes
#
# The closed forms are the page's derivation (see The published model), not the paper's. The pymrm staged ladder
# and the equilibrium-dispersive route reach them independently.

# %%
print(f"{'run':<4} {'closed form':>12} " + " ".join(f"{'N=' + str(n):>11}" for n in C0.ladder)
      + f" {'Richardson':>12} {'gap':>10}")
for r in "GCJ":
    d = c5[r]
    print(f"{r:<4} {d['cf']:12.7f} " + " ".join(f"{v:11.7f}" for v in d["vals"]) + f" {d['rich']:12.7f} "
          f"{d['rich_gap']:+10.2e}")
print("\norder of the error against the closed form, per pair of levels:")
for r in "GCJ":
    print(f"  {r}: " + ", ".join(f"{o:.3f}" for o in c5[r]["orders_cf_all"]))
nit = [d["nit"] for L in B["ladder"].values() for d in L]
print(f"\nNewton iterations per ladder solve: {min(nit)} to {max(nit)} (here), {len(nit)} solves, "
      f"no pseudo-transient fallback; largest overall balance (here {B['c6_balance']:.1e})")
say("At <<N>> stages per section the staged purities differ from the closed forms by <<eG:.2e>> (G), <<eC:.2e>> "
    "(C) and <<eJ:.2e>> (J) points. The order of that error over the last pair of levels is <<oG:.3f>>, <<oC:.3f>> "
    "and <<oJ:.3f>>, inside the window [1.8, 2.1] (CHOSEN). The self-convergence order over the three "
    "finest levels (`observed_orders`, no reference) is <<sG:.3f>>, <<sC:.3f>> and <<sJ:.3f>>. Richardson "
    "extrapolation with $p = 2$ (CHOSEN, consistent with the rising error orders on the tested ladder) lands "
    "within the window 1e-4 for all three. Run B lies in the feed zone, where sections 2 and 3 sit at the feed "
    "state. The staged purities agree with the closed forms to <<bd:.1e>> (here) at the tested $N$.",
    N=C0.ladder[-1], eG=c5["G"]["err"][-1], eC=c5["C"]["err"][-1], eJ=c5["J"]["err"][-1], oG=c5["G"]["order_cf"],
    oC=c5["C"]["order_cf"], oJ=c5["J"]["order_cf"], sG=c5["G"]["order_self"], sC=c5["C"]["order_self"],
    sJ=c5["J"]["order_self"], bd=B["c5_B_dev"])
ed = B["ed"]
say("The equilibrium-dispersive route (`solve_bvp`) gives, at $\\delta$ = <<d1>> and <<d2>>, <<g1:.6f>> and "
    "<<g2:.6f>> for G, <<c1:.6f>> and <<c2:.6f>> for C; extrapolated at order 2 in $\\delta$ (CHOSEN) they differ "
    "from the closed forms by <<gg:+.1e>> and <<gc:+.1e>>. For run B, the extrapolated extract purity agrees with the feed-zone closed form to round-off.",
    d1=C0.ed_deltas[0], d2=C0.ed_deltas[1], g1=ed["G"]["vals"][0][0], g2=ed["G"]["vals"][1][0],
    c1=ed["C"]["vals"][0][1], c2=ed["C"]["vals"][1][1], gg=ed["G"]["gap"], gc=ed["C"]["gap"])

KA_, KB_, KD_ = P14[:3]
(l2, l3), (h2, h3) = M.LIMIT_POINTS["low"], M.LIMIT_POINTS["high"]
say("**Where the closed forms end.** The RB formula needs $m_3 > K_B/K_D$ = <<bd:.3f>> and the QA formula "
    "$m_2 < K_A/K_D$ = <<ad:.3f>>. One point beyond each limit, at <<N>> stages per section and run F's $m_1$ and "
    "$m_4$: at ($m_2$, $m_3$) = (<<l2:.2f>>, <<l3:.2f>>) the staged extract purity is <<ls:.2f>> %, the share of A in "
    "the feed, where the RB formula would give <<lf:.2f>> %; at (<<h2:.2f>>, <<h3:.2f>>) the staged raffinate purity is "
    "<<hs:.2f>> %, the share of B in the feed, where the QA formula would give <<hf:.2f>> %. `model.et_purities` "
    "raises at <<nr>> of <<nt>> points.", bd=KB_ / KD_, ad=KA_ / KD_, N=C0.limit_N, l2=l2, l3=l3, h2=h2, h3=h3,
    ls=B["c10_low_staged"], lf=B["c10_low_formula"], hs=B["c10_high_staged"], hf=B["c10_high_formula"],
    nr=B["c10_n_raise"], nt=len(M.LIMIT_POINTS))

fig, ax = plt.subplots(figsize=(5.5, 4))
for r, col in zip("GCJ", ("C0", "C1", "C2")):
    ax.loglog(C0.ladder, np.abs(c5[r]["err"]), "o-", color=col, label=f"run {r}")
Ns = np.array(C0.ladder, float)
ax.loglog(Ns, 0.5 * c5["C"]["err"][-1] * (Ns[-1] / Ns) ** 2, "k--", lw=0.8, label="slope 2")
ax.set_xlabel("stages per section $N$")
ax.set_ylabel("|staged - closed form| (points)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### R5: Table 3's calculated purities against the closed forms

# %%
print(f"{'run':<4} {'':>3} {'printed':>8} {'closed form':>12} {'difference':>11} {'corner window':>22} {'zone':>6}")
for k, d in c7.items():
    r, tag = k.split("_")
    print(f"{r:<4} {tag:>3} {d['printed']:8.1f} {d['nominal']:12.4f} {d['diff']:+11.3f} "
          f"[{d['lo']:8.3f}, {d['hi']:8.3f}] {d['zone']:>6}")
say("For each of the <<n>> printed values below 100 %, the closed-form range over the <<nc>> rounding "
    "corners meets the printed value's half-unit interval (smallest distance between opposite interval endpoints "
    "<<m:.3f>> points). At the nominal inputs the closed forms differ from the printed values by <<dG:+.3f>> (G), "
    "<<dC:+.3f>> (C), <<dJ:+.3f>> (J), <<dB1:+.3f>> and <<dB2:+.3f>> (B) points, each larger in magnitude than the "
    "printed half unit of 0.05. The comparison is with the page's closed forms; the paper refers to "
    "Storti et al. (1989) for the calculation outside the region (p. 481) and prints no formula.",
    n=B["c7_n"], nc=B["c4_n_corners"], m=B["c7_margin"], dG=c7["G_PE"]["diff"], dC=c7["C_PR"]["diff"],
    dJ=c7["J_PR"]["diff"], dB1=c7["B_PE"]["diff"], dB2=c7["B_PR"]["diff"])
c9 = B["c9"]
say("Jointly, with $K_A$, $K_D$ and $y_A^F$ shared by all runs (one feed composition for all runs, CHOSEN) and each "
    "run's $m_2, m_3$ free within half a unit (SLSQP from <<s>> starts, seed 1), the smallest largest excess beyond "
    "the printed ±0.05 found is <<w1:+.4f>> points with $y_B^F = 1 - y_A^F$ (at $y_A^F$ = <<y1:.4f>>), so the "
    "search found no joint match for the five printed values (an independent differential-evolution search, the "
    "check value `joint_minmax_excess_pp_yB_is_1_minus_yA`, gives the same value). Rounding "
    "$y_A^F$ and $y_B^F$ independently under $y_A^F + y_B^F \\le 1$, with the desorbent of the feed counted in the "
    "purity as a balance (the paper's feed carries none: \"In the feed stream, the desorbent is absent\", p. 475), "
    "gives <<w2:+.4f>> at $y_A^F + y_B^F$ = <<s2:.4f>>, the same result. With a feed composition for each run and "
    "$K_A$, $K_D$ shared, the largest excess is <<wp:+.4f>> points: all five values are met, so the joint excess "
    "rests on the one-feed reading. The page draws no verdict on the paper from these readings.",
    s=C0.joint_starts, w1=c9["w1"], y1=c9["yA1"], w2=c9["w2"], s2=c9["sum2"], wp=c9["wpr"])

# %% [markdown]
# ### R6: how far the 99 % edges lie from the equilibrium-theory 99 % edges

# %%
et = B["cut_ET"]
print(f"cut m3 - m2 = {C0.cut_a:.3f} through run F (m1 {runs['F'][0]}, m4 {runs['F'][3]}); ET boundary "
      f"m2 = {et['bL']:.6f} and {et['bR']:.6f}; ET 99 % edges {et['L99']:.6f} and {et['R99']:.6f}")
print(f"{'N':>5} {'left edge':>11} {'deviation':>11} {'right edge':>11} {'deviation':>11}")
for N, d in B["c8"].items():
    print(f"{N:5d} {d['L']:11.7f} {d['dL']:+11.2e} {d['R']:11.7f} {d['dR']:+11.2e}")
print(f"(here {B['cut_solves']} cut solves, {B['cut_nit']} Newton iterations, {B['cut_halvings']} step halvings)")
say("The staged <<tg:g>> % edges move closer to the equilibrium-theory edges at each step of the ladder. At <<N>> "
    "stages per section they lie <<dL:+.2e>> and <<dR:+.2e>> from them, inside the window 1e-4 (CHOSEN). At <<N2>> stages the larger deviation is <<d2:.1e>> in $m_2$, "
    "about <<f:.0f>> % of the width <<w:.4f>> between the equilibrium edges; at <<N0>> stages it is <<d0:.1e>>. The staged model has "
    "zero dispersion; the page claims nothing about dispersion or mass transfer resistance in general.",
    tg=C0.target, N=C0.cut_levels[-1], dL=B["c8_dL_800"], dR=B["c8_dR_800"], N2=C0.cut_levels[1], d2=B["c8_dev_200"],
    f=100 * B["c8_dev_200"] / B["cut_ET_width"], w=B["cut_ET_width"], N0=C0.cut_levels[0],
    d0=max(abs(B["c8"][C0.cut_levels[0]]["dL"]), abs(B["c8"][C0.cut_levels[0]]["dR"])))

store = {N: C0.cache[("cut", N, None, P14)] for N in C0.cut_levels}
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
x = np.linspace(0.74, 0.85, 400)
m1F, m4F = runs["F"][0], runs["F"][3]
ml = M.m4_low(TABLE2)


def cf_or_nan(m2, i):
    try:
        return M.et_purities(m2, m2 + C0.cut_a, P14, m1F, m4F, ml)[i]
    except ValueError:  # between zones: no closed form
        return np.nan


for i, (ax, lab_) in enumerate(zip(axs, ("extract purity $P_E$ (%)", "raffinate purity $P_R$ (%)"))):
    ax.plot(x, [cf_or_nan(v, i) for v in x], "k-", lw=1.2, label="closed form (page)")
    for N, col in zip(C0.cut_levels, ("C0", "C1", "C2")):
        pts = sorted((k, s["PE" if i == 0 else "PR"]) for k, s in store[N].items() if "PE" in s)
        ax.plot(*zip(*pts), ".", color=col, ms=4, label=f"staged, N = {N}")
    ax.axhline(C0.target, color="grey", lw=0.8, ls="--")
    ax.set_ylim(94, 100.3)
    ax.set_xlabel("$m_2$ on the cut $m_3 = m_2 + 0.369$")
    ax.set_ylabel(lab_)
axs[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# The dots are the staged solves the root finder made; the closed form has no value between the zones, where the
# line breaks.
#
# ### R7: reported figure readings

# %%
f11 = B["fig11"]
say("**Fig. 11.** The paper calls the robust region \"sketched\" (p. 483) and does not specify how the boundary "
    "is shifted. The digitised W calibrates to <<c:.1e>> against Eq. 73, and the digitised W' lies <<ww:.3f>> from it. "
    "Three erosions by $dm$ = 0.02 put W' at <<b:.4f>> (box), <<d:.4f>> (disk) and <<s:.4f>> (shift of each line "
    "along one axis) from the digitised W'.",
    c=B["fig11_W_cal"], ww=B["fig11_WWp"], b=f11["box"], d=f11["disk"], s=f11["shift"])
say("**Fig. 13 (misprint M1).** The four rings W_a, W_b, W_c and W'' lie at <<lo:.4f>> to <<hi:.4f>> times the "
    "coordinates that Eqs. 14 and 73 (and Eqs. 65-66 for W'') give at the caption's values. W_a's ordinate reads "
    "<<a:.2f>>, above <<bd:.0f>> = $1/y_A^F$, which $\\Omega_F/K_B = 1/(y_A^F + y_B^F K_B/K_A)$ cannot exceed for "
    "positive equilibrium constants. The four markers are at about 1.5 times their caption-based coordinates. "
    "Eq. 14 reproduces the printed $\\Omega_F$ values in the captions of Figs. 8, 9 and 14.", lo=B["fig13_ratio_min"], hi=B["fig13_ratio_max"], a=B["fig13_Wa_m3"], bd=B["fig13_Wa_bound"])
f14 = DATA["fig14"].set_index("run")
t3i = T3.set_index("run")
dev14 = {}
for r in ("B", "G", "J", "C"):
    dev14[r] = (f14.loc[r, "m2"] - t3i.loc[r, "m2"], f14.loc[r, "m3"] - t3i.loc[r, "m3"])
dev14["F+H"] = (f14.loc["F+H (merged)", "m2"] - 0.5 * (t3i.loc["F", "m2"] + t3i.loc["H", "m2"]),
                f14.loc["F+H (merged)", "m3"] - 0.5 * (t3i.loc["F", "m3"] + t3i.loc["H", "m3"]))
B["fig14_maxdev"] = max(np.hypot(*v) for v in dev14.values())
say("**Fig. 14.** The digitised dots lie within <<m:.3f>> of the Table 3 coordinates, using the F/H midpoint for the "
    "merged dot. Table 3 is the source of the run coordinates. **Experimental purities.** The paper says the agreement with experiment "
    "\"is not very close, because of the approximations intrinsic in the equilibrium theory model\", and that the "
    "location of the runs relative to the region is \"fully coherent with the observed separation performance of the "
    "unit\" (p. 485). The page models neither the SMB nor the experiments and makes no claim about them.", m=B["fig14_maxdev"])

# %% [markdown]
# ### Readings of the ambiguous steps, side by side
#
# | step | reading CHOSEN | alternative | score |
# |---|---|---|---|
# | feed composition | $y_B^F = 1 - y_A^F$ (feed free of D, Eq. 14) | $y_A^F$, $y_B^F$ rounded independently with a sum of at most 1 | the joint excess of R5 is the same |
# | $K_B$ | 1 exact (reference of the ratios) | rounded "1" | the corners vary $K_A$, $K_D$ only |
# | feed of the runs | one composition (Table 2) for all six | per-run feeds (not printed) | the per-run windows do not depend on it; the joint excess of R5 rests on it |
# | "line WA" (p. 485), "line WB" (pp. 481, 485) | the whole upper and left boundary | the straight segments only | with segments only, C, J and G would not lie beyond them (R3) |
# | Fig. 11 | no construction claimed | box, disk or shift erosion | all three miss the digitised W' (R7) |

# %% [markdown]
# ## Validation
#
# Checks that do not use the experimental purities: the independent check table (148 rows) before any result;
# the explicit against the implicit region on a full grid; the vertex conditions; the overall A and B balance of
# every staged ladder solve; the stage ladder with its observed orders, Richardson extrapolation and the order of the
# error against the closed forms, with a round-off companion; three routes for the purities outside the region
# (closed form, staged, equilibrium-dispersive); `check_jacobian` on the analytic Jacobian; and run B, where
# the staged solution must not depend on $N$. Every claim below is registered with its check, and every claim
# that is not structural has a break-table row that moves it.

# %%
def derived(Bx):
    """Recompute the derived entries of a break-table result (the same code as above)."""
    if "c5_G" in Bx:
        for r in "GCJ":
            for k in ("cf", "rich_gap", "order_cf", "order_self"):
                Bx[f"c5_{r}_{k}"] = Bx[f"c5_{r}"][k]
            Bx[f"c5_{r}_P{C0.ladder[-1]}"] = Bx[f"c5_{r}"]["vals"][-1]
        cps_ = {r: abs(Bx[f"c5_{r}"]["vals"][-2] - Bx[f"c5_{r}"]["vals"][-1]) for r in "GCJ"}
        sp = max(max(abs(d["PE"] - Bx["ladder"]["B"][0]["PE"]), abs(d["PR"] - Bx["ladder"]["B"][0]["PR"]))
                 for d in Bx["ladder"]["B"])
        Bx["c5_roundoff_ratio"] = min(cps_.values()) / max(sp, 1e-15)
    if "c7" in Bx:
        for k, d in Bx["c7"].items():
            Bx[f"c7_diff_{k}"] = d["diff"]
    if "c4" in Bx:
        for r in ("F", "H", "J", "G", "C"):
            Bx[f"c4_n_in_{r}"] = Bx["c4"][r]["n_in"]
        Bx["c4_n_outside"] = sum(d["label"] == "outside" for d in Bx["c4"].values())
        Bx["c4_n_undecided"] = sum(d["label"] == "undecided" for d in Bx["c4"].values())
    if "c3" in Bx:
        Bx["c3_W_search_absmax"] = max(abs(d["W"] - d["search"]["max"]) for d in Bx["c3"].values())
    if "ed" in Bx:
        for r in ("G", "C"):
            Bx[f"ed_{r}_gap"] = Bx["ed"][r]["gap"]
        Bx["ed_B_gap"] = abs(Bx["ed"]["B"]["gap"])
    if "c9" in Bx:
        for k in ("w1", "w2", "wpr", "sum2", "yA1"):
            Bx[f"c9_{k}"] = Bx["c9"][k]
    return Bx


derived(B)
for r in ("F", "H", "J", "G", "C"):
    B[f"c4_margin_{r}"] = B["c4"][r]["margin"]
B["c4_margin_min"] = min(d["margin"] for d in B["c4"].values())
for k in ("box", "disk", "shift"):
    B[f"fig11_{k}"] = f11[k]


Nf = C0.ladder[-1]
SPEC = [  # (claim name, kind, options)
    ("c1_n_match", "exact", dict(margin="c1_margin", min_margin=1e-5,
                                 note="captions whose Omega_F equals Eq. 14 rounded half up (margin: distance to the edge)")),
    ("c1_n", "exact", dict(structural=True, note="captions with a printed Omega_F")),
    ("c2_mismatch", "exact", dict(note="grid cells where explicit and implicit regions differ, three systems")),
    ("c2_cells", "exact", dict(structural=True, note="three grids of 1201 x 1201")),
    ("c2_vertex_disc", "bound", dict(max=1e-12, basis="theory", note="vanishing discriminant at tangent vertices")),
    ("c2_vertex_root", "bound", dict(max=1e-7, basis="theory", note="vanishing e60/e61 at vertices (sqrt of round-off)")),
    ("c2_vertex_others", "bound", dict(min=1e-3, basis="chosen", note="smallest non-vanishing condition at a vertex")),
    ("c3_W_minus_grid_min", "bound", dict(min=0.0, basis="theory", note="W's m3 - m2 minus the grid maximum")),
    ("c3_W_search_absmax", "bound", dict(max=5e-4, basis="chosen", note="|W - bounded search maximum|, window 10 x 5e-5")),
    ("c3_W14", "value", dict(rtol=1e-9)),
    ("c4_n_in_F", "exact", dict(margin="c4_margin_F", min_margin=1e-4, note="corners inside of 32")),
    ("c4_n_in_H", "exact", dict(margin="c4_margin_H", min_margin=1e-4, note="corners inside of 32")),
    ("c4_n_in_J", "exact", dict(margin="c4_margin_J", min_margin=1e-4, note="corners inside of 32")),
    ("c4_n_in_G", "exact", dict(margin="c4_margin_G", min_margin=1e-4, note="corners inside of 32")),
    ("c4_n_in_C", "exact", dict(margin="c4_margin_C", min_margin=1e-4, note="corners inside of 32")),
    ("c4_n_outside", "exact", dict(margin="c4_margin_min", min_margin=1e-4, note="runs outside at all 32 corners")),
    ("c4_n_undecided", "exact", dict(note="runs inside at some but not all corners")),
    ("c4_n_corners", "exact", dict(structural=True, note="2^5 corners")),
    ("c4_J_e62", "value", dict(rtol=1e-6, note="run J, e62 at the printed inputs")),
    ("c4_J_yA_flip", "value", dict(rtol=1e-6, note="run J is inside for y_A^F below this root, other inputs printed")),
    ("c4_J_match_inside", "exact", dict(margin="c4_J_match_margin", min_margin=1e-3,
                                        note="zero by construction: inside gives 100 %, so no input set there gives 99.4 %")),
    ("c4_J_match_e62", "bound", dict(max=0.0, basis="theory",
                                     note="largest e62 of the sets that give run J's printed purity: outside")),
    ("c4_J_n_flip_inputs", "exact", dict(note="rounded inputs that flip run J on their own")),
    ("c5_B_dev", "bound", dict(max=1e-9, basis="theory", note="staged minus closed form, run B, all N")),
    ("c5_roundoff_ratio", "bound", dict(min=1e3, basis="theory",
                                        note="finest ladder difference over the run-B round-off spread")),
    ("c10_low_staged", "value", dict(rtol=1e-9, note="staged P_E beyond m3 = K_B/K_D: the feed's share of A, %")),
    ("c10_high_staged", "value", dict(rtol=1e-9, note="staged P_R beyond m2 = K_A/K_D: the feed's share of B, %")),
    ("c10_low_formula", "value", dict(rtol=1e-9, note="the RB formula at the same point, outside its range")),
    ("c10_high_formula", "value", dict(rtol=1e-9, note="the QA formula at the same point, outside its range")),
    ("c10_n_raise", "exact", dict(note="points beyond a limit at which et_purities raises, of two")),
    ("c6_balance", "bound", dict(max=1e-12, basis="identity", note="overall A, B balance of every staged ladder solve")),
    ("c7_n_ok", "exact", dict(margin="c7_margin", min_margin=1e-2, note="corner windows meeting printed +-0.05")),
    ("c7_n", "exact", dict(structural=True, note="printed calculated purities below 100")),
    ("c8_dL_800", "bound", dict(min=-1e-4, max=1e-4, basis="chosen", note="left 99 % edge, staged N=800 minus ET")),
    ("c8_dR_800", "bound", dict(min=-1e-4, max=1e-4, basis="chosen", note="right 99 % edge, staged N=800 minus ET")),
    ("c8_decreasing", "exact", dict(note="both edge deviations shrink over the cut ladder")),
    ("c8_dev_200", "value", dict(rtol=1e-4)),
    ("cut_ET_width", "value", dict(rtol=1e-9)),
    ("ed_G_gap", "value", dict(rtol=0.05)),
    ("ed_C_gap", "value", dict(rtol=0.05)),
    ("ed_B_gap", "bound", dict(max=1e-9, basis="identity",
                               note="feed zone: sections 2 and 3 at the feed state for every delta")),
    ("jac_err", "bound", dict(max=1e-6, basis="theory", note="check_jacobian, N = 20")),
    ("c9_w1", "bound", dict(min=0.0, basis="chosen",
                            note="one feed composition for all runs, y_B = 1 - y_A: excess beyond +-0.05 is positive; "
                                 "a reading, no verdict")),
    ("c9_yA1", "bound", dict(min=0.485, max=0.495, basis="chosen", structural=True, note="inside the rounding")),
    ("c9_w2", "bound", dict(min=0.0, basis="chosen",
                            note="independent rounding with y_A + y_B <= 1 and the feed's desorbent in the balance; "
                                 "a reading, no verdict")),
    ("c9_sum2", "bound", dict(min=0.99, max=1.0 + 1e-9, basis="chosen", structural=True,
                              note="constrained to at most 1 (a physical feed)")),
    ("c9_wpr", "bound", dict(max=0.0, basis="chosen",
                             note="a feed composition per run: every printed value is met; a reading, no verdict")),
    ("fig13_ratio_min", "read", dict(structural=True, note="figure reading")),
    ("fig13_ratio_max", "read", dict(structural=True, note="figure reading")),
    ("fig13_Wa_m3", "read", dict(digits=2, structural=True, note="figure reading")),
    ("fig11_W_cal", "read", dict(structural=True, note="figure reading")),
    ("fig11_WWp", "read", dict(structural=True, note="figure reading")),
    ("fig11_box", "read", dict(structural=True, note="figure reading")),
    ("fig11_disk", "read", dict(structural=True, note="figure reading")),
    ("fig11_shift", "read", dict(structural=True, note="figure reading")),
    ("fig14_maxdev", "read", dict(structural=True, note="figure reading")),
]
for r in "GCJ":
    SPEC += [(f"c5_{r}_cf", "value", dict(rtol=1e-9)),
             (f"c5_{r}_rich_gap", "bound", dict(min=-1e-4, max=1e-4, basis="chosen",
                                                note="Richardson(1600, 3200, p = 2) minus closed form")),
             (f"c5_{r}_order_cf", "bound", dict(min=1.8, max=2.1, basis="chosen",
                                                note="order of the error against the closed form, 1600/3200")),
             (f"c5_{r}_order_self", "value", dict(rtol=1e-3, note="self-convergence, 800/1600/3200, no verdict")),
             (f"c5_{r}_P{Nf}", "value", dict(rtol=1e-9))]
SPEC += [(f"c7_diff_{k}", "value", dict(rtol=1e-6)) for k in c7]


def register(name, kind, opt):
    """Register one claim from the baseline results."""
    opt = dict(opt)
    if kind == "value":
        claims.value(name, float(B[name]), **opt)
    elif kind == "bound":
        claims.bound(name, float(B[name]), **opt)
    elif kind == "read":  # arithmetic on digitised reads, stated at the precision of the read
        claims.exact(name, round(float(B[name]), opt.pop("digits", 4)), **opt)
    else:
        if isinstance(opt.get("margin"), str):
            opt["margin"] = float(B[opt["margin"]])
        claims.exact(name, int(B[name]), **opt)


for spec in SPEC:
    register(*spec)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("y_A^F and y_B^F exchanged in Eq. 14 (captions)", replace(C0, c1_feed_swap=True), ("region",)),
    ("y_A^F and y_B^F exchanged in Eqs. 66-68 (explicit region)", replace(C0, explicit_swap=True), ("region",)),
    ("vertices (Eqs. 70-78) from the exchanged feed", replace(C0, vertex_feed_swap=True), ("region",)),
    ("sign of the y_A^F term in b2 flipped (Eq. 41)", replace(C0, b2_sign=-1.0), ("runs",)),
    ("rounding corners at 50 half units", replace(C0, half_scale=50.0), ("runs",)),
    ("pymrm only: feed node fed y_A^F + 0.01, y_B^F - 0.01", replace(C0, tmb_defect="feed_yF"),
     ("ladder", "cut", "limits")),
    ("pymrm only: section-3 cell velocity m3 (1 + 0.2 N^-1/2), runs G, C, J, B",
     replace(C0, tmb_defect="velocity", ladder_runs=("G", "C", "J", "B")), ("ladder",)),
    ("closed forms only: K_B, K_D exchanged in g*, K_A, K_D in h*", replace(C0, swap_K=True),
     ("runs", "ladder", "limits", "ed")),
    ("closed forms only: the limits m3 > K_B/K_D and m2 < K_A/K_D left out", replace(C0, zone_limits=False), ("limits",)),
    ("run J's calculated raffinate purity read as 100.0 %", replace(C0, PR_J=100.0), ("runs",)),
    ("closed forms only: theta^F of the feed zone from the exchanged feed", replace(C0, feed_theta_swap=True),
     ("runs", "ladder", "ed")),
    ("K_A of the Table 2 system read as 1.96", replace(C0, KA=1.96), ("runs",)),
    ("joint boxes at 1.5 half units (a sensitivity row)", replace(C0, joint_scale=1.5), ("joint",)),
    ("joint boxes at 0.2 half units (a sensitivity row)", replace(C0, joint_scale=0.2), ("joint",)),
    ("refinement ratio 3 in the order and Richardson formulas", replace(C0, order_ratio=3.0), ("ladder",)),
    ("cut ladder reversed (N = 800, 200, 50)", replace(C0, cut_levels=(800, 200, 50)), ("cut",)),
    ("cut ladder at N = 25, 100, 800 (middle level halved)", replace(C0, cut_levels=(25, 100, 800)), ("cut",)),
    ("purity target 98 % instead of 99 % (ET edges)", replace(C0, target=98.0), ("cut_et",)),
    ("Jacobian without the derivative of the isotherm denominator", replace(C0, jac_defect=True), ("jac",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Rb = derived(M.run(cfg, DATA, only)[0])
    for name, kind, opt in SPEC:
        if opt.get("structural") or name not in Rb:
            continue
        x = float(Rb[name])
        BREAK.append((row, name, x, claims.breaks(row, name, x)))
TIMES["break table"] = time.time() - _t

# %%
by_row = {}
for r_, m_, x_, c_ in BREAK:
    by_row.setdefault(r_, []).append((m_, x_, c_))
print(f"{'injected defect':<66} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for m_, x_, c_ in by_row.get(r_, []) if c_]
    ex = "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:2])
    print(f"{r_[:66]:<66} {len(hit):6d}  {ex}")
_caught = {m_ for r_, m_, x_, c_ in BREAK if c_}
_open = sorted(k_ for k_ in claims.metrics if k_ not in _caught and not claims.metrics[k_].get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("structural (no row can move them): the counts of inputs (captions, grid cells, corners, printed values), "
      "the feed-sum constraint and the inputs range of the joint min-max, and the figure reads (Figs. 11, 13, 14)")
print("planned row not used: 'feed node with m3 for the recycled stream' has no converged staged solution "
      "(newton fails from the cold start at N = 100; with bounds it stops on a bound)")
print(f"\nrun time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items())
      + ")")

# %% [markdown]
# **What the page does not claim.** That Table 3 is wrong or not reproducible: for its calculated purities below 100 %,
# the closed-form corner ranges overlap the printed rounding intervals value by value. That the closed forms are absent
# from Storti et al. (1989), to which the paper refers for the calculation outside the region (p. 481): that paper was
# not read. That any model here reproduces the experimental purities. That Fig. 11 is a box, disk or shift erosion.
# That more stages or dispersion raise purity in general. Anything about port switching: the page solves the true
# moving bed, and the SMB equivalence is the paper's Eq. 82. Anything about Langmuir isotherms or an inert desorbent.
# Which xylene is A: the paper implies p-xylene and does not write it as such.

# %% [markdown]
# ## What pymrm adds
#
# The triangle itself is equilibrium theory and needs no pymrm: R1 to R3 and the closed forms are algebra, root
# finding and a grid scan. pymrm adds the staged true moving bed: two streams in opposite directions
# (`construct_convflux_upwind` once for the fluid and once for the solid, `construct_div`), the 16 inlet values as
# external unknowns through `shapes_d` with their node rows, and one monolithic sparse Newton system (`newton`,
# with the analytic Jacobian checked by `check_jacobian`). That model reaches the purities outside the region by a
# route independent of the closed forms, measures its own convergence (`observed_orders`), and finds, by root
# finding on the staged purity (`find_roots`), where the staged 99 % purity edges lie and how far they are from the
# equilibrium-theory 99 % edges at three stage counts per section. The staged model is a CHOSEN cascade of equilibrium stages, not the paper's model.
# Treating the unit as a sequence of stages is older than the paper, which names Ruthven (1984) and Ching et al.
# (1985) for it (p. 472).

# %% [markdown]
# ## Reuse
#
# - `model.StagedTMB(N, (K_A, K_B, K_D))` with `.solve(m, y_F, z0)`: a four-section true moving bed for any
#   stoichiometric isotherm whose `theta` and Jacobian you supply in `model.theta`, with all $m_j > 0$ (the fluid
#   operator is upwind for unit velocity scaled by $m_j$; `solve` raises otherwise). Start on 20 stages with
#   `s = tmb.solve(m, y_F, tmb.initial(y_F), bounds=(0, 1))`, then build `fine = StagedTMB(2 * N, K)`, solve it from
#   `fine.refine_from(s["z"], N)` with the same bounds, and so on: a cold start without bounds, or directly on many stages, can fail to converge.
#   Replace the node rows for other port layouts.
# - `model.conds`, `model.explicit_inside`, `model.vertices`: the implicit and explicit region of any
#   constant-selectivity system with a desorbent of intermediate strength.
# - `model.et_purities`: the page's closed-form purities in the RB zone ($m_3 > K_B/K_D$), the QA zone ($m_2 < K_A/K_D$)
#   and the feed zone, and 100 % purities inside the separation region. It raises between the zones, beyond the two
#   limits and when sections 1 or 4 do not regenerate.
# - Related: `I1.10` (the port switching of a simulated moving bed), `J1.9` (Rhee's multicomponent chromatography), `J1.11` (an
#   equilibrium-theory boundary of a PSA cycle checked by a model), `J1.10` and `A2.4` (stages against
#   dispersion), `J1.1` (Eq. 8 is the saturated limit of competitive Langmuir).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

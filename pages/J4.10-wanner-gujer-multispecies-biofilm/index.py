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
# title: "Wanner and Gujer (1986): a multispecies biofilm that grows, is sheared and sloughs"
# description: "The multispecies biofilm model rebuilt from the printed equations and program listing: the printed output comes back with every row within one per cent of its largest entry, two of the paper's sentences on the freely growing film do not follow, as worded, from the converged model, and the composition of the sheared film settles much later than its thickness."
# categories: [sec:J, struct:S12, struct:S4, struct:S5, tier:T1, data:tier6]
# date: 2026-12-22
# ---
#
# # Wanner and Gujer (1986): a multispecies biofilm that grows, is sheared and sloughs
#
# **Catalog ID:** `J4.10` · **Structures:** `S12`, `S4`, `S5` · **Tier:** T1
#
# Heterotrophs and autotrophs grow in one biofilm. They compete for oxygen, which diffuses in from the water,
# and for space, because growing biomass pushes its neighbours aside. The film surface moves by growth, shear or
# sloughing. Wanner and Gujer print the model, all its constants and the program that solved it. This page
# rebuilds the model from those equations and asks two questions: do the printed numbers follow from the
# printed model, and do the paper's sentences follow from its numbers?
#
# **The printed program output of Wanner and Gujer follows from their printed model: every row of the printed table comes
# back within 1 % of its largest entry. Two sentences on the freely growing film do not follow, as worded, from the
# converged model. The relative growth rate drops below that of exponential growth well before the "first three
# days" are over, and at 6 d the autotroph turnover is largest 433 µm below the surface, not "about 350 µm". The sheared film has its final thickness
# within 1 % after 10 days while its composition lags, as the paper says. In the converged model the inerts make up
# 49.6 % of the biomass at the support then, 92.4 % at 30 days and 99.9 % in the steady film.**
#
# **The paper contains no measurement.** Every comparison on this page is computation against computation. The
# authors say the kinetics "are not meant to be a precise description of this particular microbiological
# problem" (p. 320), and nothing here says how a real biofilm behaves.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J4.10-wanner-gujer-multispecies-biofilm"  # equals the page directory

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
# Imports. pymrm is used in model.py (operators, BlockLayout, newton) and here for check_jacobian.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers ``<<name:fmt>>`` are written by code, so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# A biofilm is a layer of microorganisms that grows on a support in flowing water. Substrates reach the cells by
# diffusion, so the depth of a cell decides what it can eat. Heterotrophs use dissolved organics, autotrophs use
# ammonium, and both need oxygen. The paper derives "a multispecies biofilm model" in which the volume fractions
# of the species are unknown functions of time and depth, and demonstrates it on five cases:
#
# 1. unrestricted growth from a film of 5 µm;
# 2. the same film, with the organics removed from the water after six days;
# 3. growth with continuous shear;
# 4. growth with one sloughing event just before six days;
# 5. growth in a mixed reactor behind a laminar sublayer.
#
# The gallery pages `J4.1`, `J4.3` and `J4.8` use the same kind of growth kinetics in mixed tanks (`J4.8` also in a
# plug-flow lane). There every cell of a tank sees the same water. Here depth decides who grows, and growth itself moves the solids.

# %% [markdown]
# ## The published model
#
# The film occupies $0 < z < L(t)$, with the support at $z = 0$ and the water at $z = L$. With $\zeta = z/L(t)$ (Eq. 20):
#
# **Rates (Table II, p. 324).** Species 1 are heterotrophs, 2 autotrophs, 3 inerts; $S_1$ organics (COD), $S_2$ ammonium
# (N), $S_3$ oxygen. With $M = S_3/(K_O + S_3)$, $h_1 = \hat\mu_1 S_1/(K_{S1}+S_1)$ and $h_2 = \hat\mu_2 S_2/(K_{S2}+S_2)$ the net
# specific growth rates are
#
# $$\mu_{o1} = (h_1 - b_1)M - k_1,\qquad \mu_{o2} = (h_2 - b_2)M - k_2,\qquad \mu_{o3}f_3 = k_1f_1 + k_2f_2 .$$
#
# Endogenous respiration ($b$) needs oxygen, inactivation ($k$) does not. The mean rate is $\bar\mu_o = \sum_i \mu_{oi}f_i$ (Eq. 7).
#
# **Biomass velocity and thickness (Eqs. 22, 31, 32).** Growth at constant density pushes the biomass outwards:
#
# $$u = L\int_0^\zeta \bar\mu_o\,d\zeta',\qquad \frac{dL}{dt} = u_L = u(1) + \sigma .$$
#
# **Species (Eq. 23) and substrates (Eq. 24):**
#
# $$\frac{\partial f_i}{\partial t} = (\mu_{oi}-\bar\mu_o)f_i - \frac{u-\zeta u_L}{L}\frac{\partial f_i}{\partial\zeta},\qquad
#   \frac{\partial S_i}{\partial t} = r_i + \frac{D_i}{L^2}\frac{\partial^2 S_i}{\partial\zeta^2} + \frac{\zeta u_L}{L}\frac{\partial S_i}{\partial\zeta}.$$
#
# The species balance has no diffusion. Its velocity vanishes at the support, and also at the surface when $\sigma = 0$,
# so it needs no boundary value.
#
# **Boundary conditions.** $\partial S_i/\partial\zeta = 0$ at the support (Eq. 26); $S_i = S_{Li}$ at the surface (Eq. 28), or with a
# sublayer of thickness $L_l$ (Eq. 27) $\partial S_i/\partial\zeta = \frac{L D_{li}}{L_l D_i}(S_{Li}-S_i)$.
#
# **Exchange velocity.** $\sigma = 0$ in cases 1, 2 and 5; $\sigma = -\lambda L^2$ (Eq. 34) in case 3; $\sigma = -0.05$ m/d between 5.984 and
# 5.994 d in case 4 (p. 322). In case 5 the bulk organics and ammonium follow from a balance over the reactor (Eqs. 36 to 38).
#
# **What the page derives (not in the paper).**
#
# - *Surface composition.* In case 1 the surface always sees the bulk concentrations. With $m_i = \mu_{oi}(S_L)$ and
#   $a = f_1^0e^{m_1t}$, $b = f_2^0e^{m_2t}$, $c = k_1f_1^0\frac{e^{m_1t}-1}{m_1} + k_2f_2^0\frac{e^{m_2t}-1}{m_2}$, the surface fractions are
#   $(a, b, c)/(a+b+c)$, and a film without substrate gradients has $L = L_0(a+b+c)$.
# - *COD balance.* The stoichiometry gives $\alpha_1J_1 + \alpha_2J_2 - J_3 = \rho u$ at every depth when the substrates are quasi-steady
#   ($J$ positive for uptake).
# - *Terminal wave.* In a thick film without autotrophs the active layer keeps its shape below the moving surface. With
#   $y$ the depth, $W = U - u$ and $G = Wf_1$: $W' = \bar\mu_o$, $G' = \mu_{o1}f_1$, $US' = r + DS''$, $W(0) = 0$, and $U = W(\infty)$ is the terminal rate.
#   (The third equation is Eq. 24 with quasi-steady substrate at fixed depth below a surface that moves at $U$: $0 = r + DS'' - US'$.)
# - *Support of a steady film.* Two species can only share the support when their net rates are equal there (Eq. 33). With
#   $k_1 = k_2$ (true here, and needed) the oxygen factor cancels: $S_1(0) = K_{S1}g/(\hat\mu_1-g)$ with
#   $g = b_1 - b_2 + \hat\mu_2S_2(0)/(K_{S2}+S_2(0))$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $f_i$, $S_i$ | volume fractions, substrates | `f`, `S` in the state |
# | $w = u/L$ | scaled biomass velocity | `w` |
# | $\ln L$ | thickness, one global unknown | `l` |
# | $\lambda$, $\sigma$ | shear coefficient, exchange velocity | `Params.lam`, `Params.sig` |
# | $J_i$ | uptake flux at the surface (printed negative in Table VI) | `look(u)["J"]` |

# %% [markdown]
# ## Parameters and assumptions
#
# All constants are printed (Tables III to V, p. 325; cases, pp. 320 to 324; listing, pp. 325 and 326). The listing
# repeats the constants of the tables.

# %%
C0 = M.CASE1
print(f"growth rates {C0.mu} 1/d, K_S {C0.Ks} g/m3, K_O {C0.Ko} g/m3 for both species, yields {C0.Y} (Table III)")
print(f"respiration b {C0.b} 1/d, inactivation k {C0.k} 1/d, alpha {C0.alpha} g O2/g, density {C0.rho:g} g COD/m3 (Table III)")
print(f"diffusivities in the film {tuple(round(d * 1e6) for d in C0.D)} x 1e-6 m2/d (Table IV, 80 % of the values in water)")
print(f"start: L {C0.L0 * 1e6:g} um, fractions {C0.f0}, S and bulk {C0.Sb} g/m3 (Table V, p. 320)")
print(f"case 3: lambda {M.CASE3.lam:g} 1/(m d); case 4: sigma {M.CASE4.sig} m/d from {M.T_SLOUGH} to {M.T_END_SLOUGH} d (p. 322)")
print(f"case 5: sublayer {M.CASE5.Ll * 1e6:g} um, D/D_l {C0.ratio} (p. 323); Q {C0.Q} m3/d, V_R {C0.VR} m3, A_L {C0.AL} m2 (listing, p. 326)")

# %% [markdown]
# **CHOSEN by the page:** the grid (112 cells), the time steps (0.02 d after a doubling start; 0.00005 d in the sloughing
# pulse), BDF2, linear face values for the fractions in the ten-day runs, $\ln L$ as the unknown, every threshold in a
# verdict, and the measures used for words such as "exponentially", "about" and "constant", which the paper leaves
# without a tolerance. The thresholds come from a separate planning calculation made before this page was run, with
# three exceptions set after trial runs of this page: the windows on the approach to the terminal rate (R4), the floor for the
# fractions at the support (R5) and the sign of the case 5 deviation (R7). CHOSEN as well is the long march of R4:
# 336 cells with 168 as the coarser grid, faces crowded towards the surface (power 1.5), van Leer fluxes and time steps
# capped at 0.25 d; in the run without autotrophs, 168 cells and the change at 20 d.
#
# **Assumptions of the paper:** changes only normal to the support, biomass as a continuum,
# a constant density for each species (equal in the example), no transport of cells between layers other than
# displacement, substrate transport by diffusion only.

# %% [markdown]
# ## The data
#
# Table VI (p. 327) is the output of the authors' program for cases 1 and 4 at 6 d: eleven rows at eight depths, read digit by
# digit. Fig. 6a-e (p. 321) gives the thickness against time for the five cases; its curves are **DIGITISED** (11
# points per case). Fig. 8 (p. 323) gives the bulk organics of case 5; its solid curve is **DIGITISED** at 9 times. Fig. 6k (p. 321)
# gives the uptake of the same organics; its solid curve is **DIGITISED** at 6 times.
# All are model output, not measurements. The check values were computed by an independent script,
# not by the page, most of them by Chebyshev collocation with an implicit Runge-Kutta integrator.

# %%
TABLE = load_data("wanner-gujer-1986-table-vi.csv", page=PAGE)
FIG6 = load_data("wanner-gujer-1986-fig6-thickness.csv", page=PAGE)
CHECK = load_data("check_values.csv", page=PAGE)
FIG8 = load_data("wanner-gujer-1986-fig8-organics.csv", page=PAGE)
FIG6K = load_data("wanner-gujer-1986-fig6k-organics.csv", page=PAGE)
for f in ("wanner-gujer-1986-fig8-organics.csv", "wanner-gujer-1986-fig6k-organics.csv", "wanner-gujer-1986-table-vi.csv", "wanner-gujer-1986-fig6-thickness.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
PRINTED = M.table_vi(TABLE)
REF = dict(zip(CHECK.name, CHECK.value))
print(f"{len(TABLE)} rows of Table VI, {len(FIG6)} points of Fig. 6, {len(FIG8)} of Fig. 8, {len(FIG6K)} of Fig. 6k, {len(CHECK)} check values")

# %% [markdown]
# ## PyMRM implementation
#
# The equations are solved on a fixed grid in $\zeta$. With $a = u_L/L$ and the relative velocity $v = w - \zeta a$ the
# species balance in flux form is $\partial_t f_i + \partial_\zeta(vf_i) = \mu_{oi}f_i - af_i$, and
# $\zeta\,\partial_\zeta S = \partial_\zeta(\zeta S) - S$ turns the moving-grid term of the substrates into a divergence as well.
#
# **From pymrm:** `construct_grad` and `construct_div` on the $\zeta$ grid (outward normals: no flux at the support, the
# surface concentration as an external unknown), `interp_cntr_to_stagg` for linear face values, `construct_convflux_upwind`
# for the upwind defect, `ConvFluxTVD` with its Jacobian to the velocity for van Leer fluxes, `BlockLayout` for one state with
# $f$, $S$, $w$, the surface and bulk concentrations and $\ln L$, `newton`, and the checks `check_jacobian`, `observed_orders` and `find_roots`.
#
# **Written on the page (`model.py`):** the moving-grid terms, the exact Jacobian and the BDF2 march with variable steps. pymrm
# has no moving-boundary tool and no time integrator.
#
# **Which face value.** Linear face values keep $\sum f_i = 1$ to round-off and are second order at the surface, where the velocity
# vanishes when $\sigma = 0$. They serve all ten-day runs. The steady sheared film, the march towards it and the 150-day march use van Leer fluxes. With linear
# face values the 150-day march stops; R4 runs it on the coarsest grid.
#
# Every row of the check table must agree within its tolerance before the Results.

# %%
_s = time.time()
_rng = np.random.default_rng(0)
JAC = {}
for tag, p, scheme in (("case 1", M.CASE1, "central"), ("case 3", M.CASE3, "central"), ("case 4, pulse", M.CASE4, "central"),
                       ("case 5", M.CASE5, "central"), ("case 3, van Leer", M.CASE3, "vanleer")):
    F_ = M.Film(p, 14, scheme)
    u_ = F_.initial() * (1 + 0.05 * _rng.random(F_.N))
    u_[F_.i_l] = np.log(3e-4)
    JAC[tag] = check_jacobian(lambda x: F_.system(x, 50.0, -45 * u_, F_.mass()), u_)
print("exact Jacobian against central differences:", ", ".join(f"{k} {'ok' if v['ok'] else 'FAILS'}" for k, v in JAC.items()))
assert all(v["ok"] for v in JAC.values())
R, COST = M.baseline(PRINTED, FIG6)
COST["checks"] = time.time() - _s - sum(COST.values())
_s = time.time()
D = M.defects(PRINTED, FIG6, R["steady"]["u"])
COST["defect runs"] = time.time() - _s
CV = M.check_rows(R, D, PRINTED)
with contextlib.redirect_stdout(io.StringIO()):
    DEV = assert_check_values(CV, page=PAGE)
_worst = max(DEV, key=lambda q: abs(DEV[q]) / CHECK.set_index("name").rtol[q])
print(f"{len(DEV)} of {len(CHECK)} check values reproduced, each within its rtol")
_same = [n for n in DEV if n.startswith("fd15_")]
_tab = [n for n in DEV if n.startswith("tab_") or n.startswith("break_cod")]
print(f"of these, {len(_same)} rows come from the 15-node scheme that the page also uses and {len(_tab)} from printed numbers only: "
      "they guard the transcription, not the numerics")
T, S3, SS = R["table"], R["case3"], R["steady"]
UM = 1e6

# %% [markdown]
# ## Results
#
# ### The numbers behind the opening

# %%
_far = {c: np.unravel_index(np.abs(T[f"T{c}"] - PRINTED[c])[1:].argmax(), (10, 8)) for c in (1, 4)}
ROW = "ZET*L F(1) F(2) F(3) RHO*U S(1) J(1) S(2) J(2) S(3) J(3)".split()
P, Y = R["phase"], R["layer"]
U = R["wave"]["U"]
JP = {k: -v[6, -1] for k, v in R["nodes"].items()}
TL = (50.0, 100.0, 150.0)


def excess(h, U_=U, times=TL):
    """Rate of thickening over ``U_``, minus 1, at ``times``."""
    return h.spline("uL")(np.array(times)) / U_ - 1


def bracket(values):
    """Depths (um) of the neighbours of the largest of ``values`` at the positions of Table VI."""
    depth = PRINTED[1][0, -1] - PRINTED[1][0]
    i = int(np.argmax(values))
    return float(depth[min(i + 1, 7)]), float(depth[max(i - 1, 0)])


TURN = M.printed_turnover(C0, PRINTED[1])
BR = bracket(TURN)
NODE = (min(R["node_peaks"].values()), max(R["node_peaks"].values()))
LATE, LATE_C = R["late"], R["late_coarse"]
EX, EXR = excess(LATE), excess(R["removed"], times=(50.0, 75.0))
DEV8 = R["case5"]["h"].spline("SL", 0)(FIG8.t_d.to_numpy()) - FIG8.SL1_g_m3.to_numpy()
say("- **Printed output.** Both blocks of Table VI come back with every row within 1 % of its largest entry (<<a:.2f>> % and <<b:.2f>> % at worst), the three "
    "10-day fluxes of the sheared film in every printed digit, and the printed 56 % of the mixed reactor as <<s:.2f>> %. The table's surface flux of organics, "
    "2.412 g/(m² d) against a converged <<j:.3f>>, is what five-point formulas on its 15 nodes give.\n"
    "- **Exponential growth.** At 3 d the relative growth rate is <<r:.0f>> % of that of a film without gradients.\n"
    "- **Autotroph turnover.** At 6 d it is largest <<d:.0f>> µm below the surface, and the nine 15-node readings have their largest node value at <<n1:.0f>> to <<n2:.0f>> µm, on nodes "
    "<<nd:.0f>> µm apart. The paper's table, with positions <<g:.0f>> µm apart, only brackets it between <<bl:.0f>> and <<bh:.0f>> µm, which contains 350.\n"
    "- **Constant rate.** The \"finally constant\" rate does follow, and it is <<u:.1f>> µm/d. The ten days shown end at <<e:.1f>> µm/d, <<q:.1f>> times that, "
    "and the approach is slow because autotrophs survive inside the film.\n"
    "- **Sheared film.** The composition at the support is marched on from 10 d in R5.",
    a=100 * T["scaled1"].max(), b=100 * T["scaled4"].max(), s=100 * R["case5"]["share"], j=T["look1"]["J"][0], r=100 * P["at3"],
    d=UM * Y["depth"], n1=NODE[0], n2=NODE[1], nd=PRINTED[1][0, -1] / 14, g=PRINTED[1][0, 1] - PRINTED[1][0, 0], bl=BR[0], bh=BR[1],
    u=UM * U, e=UM * R["case1"]["look"]["uL"], q=R["case1"]["look"]["uL"] / U)
_late5 = R["fig6"][5][FIG6[FIG6.case == 5].t_d.to_numpy() >= 3]
say("**What stays unexplained.** The largest deviation from Table VI is <<u1:.1f>> units of the last printed digit in case 1 (row <<r1>>) and "
    "<<u4:.1f>> in case 4 (row <<r4>>). None of the four 15-node readings tried on both blocks is closest to both (R3). In case 5 the model lies <<lo:.3f>> to "
    "<<hi:.3f>> mm above the drawn thickness at the digitised times from 3 d on, and its bulk organics differ from the curve of Fig. 8 by up to <<w:.2f>> g/m³; "
    "the paper's own Fig. 6k disagrees with that curve as well (R7). The page names no cause for any of these remaining deviations.\n\n"
    "**Figures of the paper that the page does not score:** Figs. 1 to 3 (illustrations of the equations), Fig. 4 (thickness and volume fractions of case 1), "
    "Fig. 5 (substrate profiles at 6 d), the fluxes of Fig. 6f-k except the organics of Fig. 6k, the fraction profiles of Fig. 7, and the ammonium and oxygen curves of Fig. 8.",
    u1=T["units1"], r1=ROW[_far[1][0] + 1], u4=T["units4"], r4=ROW[_far[4][0] + 1], lo=_late5.min(), hi=_late5.max(), w=np.abs(DEV8).max())

# %% [markdown]
# ### R1. The surface composition of case 1

# %%
FS = M.uniform_film(C0, 6.0)[0]
F1 = T["look1"]["f1"][0]
say("| fraction at the surface, 6 d | closed form | finite volumes | Table VI |\n|---|---|---|---|\n"
    "| heterotrophs | <<a:.5f>> | <<d:.5f>> | 0.931 |\n| autotrophs | <<b:.5f>> | <<e:.5f>> | 0.005 |\n| inerts | <<c:.5f>> | <<f:.5f>> | 0.064 |\n\n"
    "The closed form needs no grid: it uses only the bulk concentrations, which the surface sees at all times in case 1. The autotrophs are "
    "outgrown there because their net rate is <<m2:.3f>> 1/d against <<m1:.3f>> 1/d. For large times the heterotrophs approach "
    "$m_1/(m_1+k_1)$ = <<l:.4f>> and the autotrophs zero, as the paper says: \"the species with the highest observed specific growth rate will "
    "displace the other species from the film surface\" (p. 320).",
    a=FS[0], b=FS[1], c=FS[2], d=F1[0], e=F1[1], f=F1[2], m1=M.surface_rates(C0)[0], m2=M.surface_rates(C0)[1], l=CV["cf_surface_f1_limit"])

# %% [markdown]
# ### R2. Table VI

# %%
fig, ax = plt.subplots(2, 3, figsize=(12, 7))
zk = np.arange(8) / 7
for r_, c in enumerate((1, 4)):
    q, L = T["film"].profile(T[c]), UM * T[f"look{c}"]["L"]
    for i, (lab, col) in enumerate((("heterotrophs", "C0"), ("autotrophs", "C1"), ("inerts", "C2"))):
        ax[r_, 0].plot(q["z"] * L, q["f"][:, i], color=col, label=lab)
        ax[r_, 0].plot(PRINTED[c][0], PRINTED[c][1 + i], "o", color=col, mfc="none")
    for i, (lab, col) in enumerate((("organics (COD)", "C0"), ("ammonium (N)", "C1"), ("oxygen", "C3"))):
        ax[r_, 1].plot(q["z"] * L, q["S"][:, i], color=col, label=lab)
        ax[r_, 1].plot(PRINTED[c][0], PRINTED[c][5 + 2 * i], "o", color=col, mfc="none")
        ax[r_, 2].plot(q["z"] * L, C0.D[i] * np.gradient(q["S"][:, i], q["z"], edge_order=2) / (L / UM), color=col, label=lab)
        ax[r_, 2].plot(PRINTED[c][0], -PRINTED[c][6 + 2 * i], "o", color=col, mfc="none")
    for a_, y_ in zip(ax[r_], ("volume fraction", "concentration, g/m³", "uptake flux, g/(m² d)")):
        a_.set(xlabel="distance from the support, µm", ylabel=y_, title=f"case {c}, 6 d")
ax[0, 0].legend(title="model (lines), Table VI (markers)", fontsize=8, title_fontsize=8)
ax[0, 1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
print("largest deviation of each row over the largest printed entry of that row, %")
print("  row     " + " ".join(f"{q:>6s}" for q in ROW))
for c in (1, 4):
    print(f"  case {c}  " + " ".join(f"{100 * q:6.3f}" for q in T[f"scaled{c}"]))
_cod = {c: np.abs(M.cod_residuals(PRINTED[c])) for c in (1, 4)}
_n = sum(int((v <= CV["tab_cod_rounding_allowance"]).sum()) for v in _cod.values())
_x1, _x4 = UM * T["look1"]["L"], UM * T["look4"]["L"]


def entry_max(r):
    """Largest relative deviation of one entry of Table VI, over the printed entries of at least 0.1."""
    out = []
    for c in (1, 4):
        big = np.abs(PRINTED[c]) >= 0.1
        out.append((np.abs(r[f"T{c}"] - PRINTED[c])[big] / np.abs(PRINTED[c][big])).max())
    return float(max(out))

say("The thickness is <<l1:.2f>> µm in case 1 (printed 678.1) and <<l4:.2f>> µm in case 4 (printed 178.1). Every row stays within 1 % of its largest entry "
    "(CHOSEN measure): at worst <<a:.2f>> % in case 1 and <<b:.2f>> % in case 4. In units of the last printed digit the largest deviations are "
    "<<u1:.1f>> and <<u4:.1f>>, both in the oxygen flux J(3). Entry by entry, over the printed entries of at least 0.1, the largest relative deviation is "
    "<<em:.2f>> %.\n\n"
    "**Do the printed digits fit together?** With quasi-steady substrates the stoichiometry requires $\\alpha_1J_1 + \\alpha_2J_2 - J_3 = \\rho u$ at every depth. <<n:d>> of <<m:d>> printed columns satisfy it "
    "within <<al:.6f>> g/(m² d), the most that rounding of the four entries allows (largest residual <<w:.5f>>). This is an identity of the kinetics: it "
    "tests the transcription and the printed digits, not the model.\n\n"
    "**Two entries to know about.** Appendix B announces the two blocks as \"Table V\" (p. 327); they are in Table VI. And the printed oxygen concentration at the support in case 1 is "
    "-0.001 g/m³, a numerical error of the printed solution; here it is <<o:.2e>>.",
    l1=_x1, l4=_x4, a=100 * T["scaled1"].max(), b=100 * T["scaled4"].max(), u1=T["units1"], u4=T["units4"], n=_n, em=100 * entry_max(T),
    m=sum(len(v) for v in _cod.values()), al=CV["tab_cod_rounding_allowance"], w=max(v.max() for v in _cod.values()), o=T["look1"]["S0"][2])

# %% [markdown]
# ### R3. What 15 nodes do to the flux
#
# The listing uses 15 nodes and `NCUP = 5`, explained only as "FORSIM difference scheme selector for spatial derivatives"
# (p. 327). The formula itself is not printed. The page re-creates the program with nine readings of it on case 1, and four of
# them on case 4. They are the paper's scheme as far as it is known, not a better solution.

# %%
_lab = {"fd15_5pt_even_slope": "five-point, even reflection at the support", "fd15_5pt_slope4_slope": "five-point, support node from zero slope and 4 nodes",
        "fd15_5pt_slope5_slope": "five-point, support node from zero slope and 5 nodes", "fd15_5pt_direct_value": "five-point, support value from zero slope",
        "fd15_5pt_twice_slope": "five-point first derivative twice", "fd15_5pt_twice_value": "five-point first derivative twice, support value from zero slope",
        "fd15_5pt_slope5_slope_natural": "as the third, natural spline", "fd15_3pt_twice_value": "three-point first derivative twice",
        "fd15_3pt_direct_value": "three-point second derivative"}
_rows = [f"| {t_} | {M.units(R['nodes'][k], PRINTED[1]):.1f} | {JP[k]:.4f} | "
         + (f"{M.units(R['nodes4'][k], PRINTED[4]):.1f}" if k in R["nodes4"] else "") + " |" for k, t_ in _lab.items()]
U1 = {k: M.units(v, PRINTED[1]) for k, v in R["nodes"].items()}
U4 = {k: M.units(v, PRINTED[4]) for k, v in R["nodes4"].items()}
display(Markdown("| reading on 15 nodes | case 1, largest deviation in last digits | surface flux of organics | case 4, largest deviation |\n|---|---|---|---|\n"
                 + "\n".join(_rows) + f"\n| converged model, 112 cells | {T['units1']:.1f} | {T['look1']['J'][0]:.4f} | {T['units4']:.1f} |"))
say("Table VI prints 2.412 g/(m² d) for the organics flux at the surface. The converged value is <<j:.4f>>. All <<n5:d>> five-point readings give <<lo:.4f>> to <<hi:.4f>>; "
    "the two three-point ones give <<t1:.4f>> and <<t2:.4f>>. So the last printed digits of that flux are what five-point formulas on 15 nodes give, and not the converged value.\n\n"
    "On case 1 the even reflection comes closest to the printed block (<<u:.1f>> last digits). On case 4 the closest of the four tested readings is the first derivative "
    "applied twice with the support value from the zero slope (<<v:.1f>>), which is among the poorer five-point readings of case 1 (<<w:.1f>>). The page does not say which formula the program used.",
    j=T["look1"]["J"][0], n5=sum(k.startswith("fd15_5") for k in JP), lo=min(v for k, v in JP.items() if k.startswith("fd15_5")),
    hi=max(v for k, v in JP.items() if k.startswith("fd15_5")), t1=JP["fd15_3pt_direct_value"], t2=JP["fd15_3pt_twice_value"],
    u=min(U1.values()), v=min(U4.values()), w=U1["fd15_5pt_twice_value"])
assert min(U1, key=U1.get) == "fd15_5pt_even_slope" and min(U4, key=U4.get) == "fd15_5pt_twice_value"

# %% [markdown]
# ### R4. The paper's sentences on the growing film
#
# On case 1 the paper writes (p. 320): "During the first three days, the biofilm thickness *L* increases exponentially", "Biofilm
# thickness continues to increase at a low but finally constant rate", and that the turnover rate $\mu_{oi}f_i$ has a maximum
# "about 350 µm below the surface for the autotrophs".

# %%
H1 = R["case1"]["h"]
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
tt = np.linspace(0.3, 6, 200)
ax[0].plot(tt, [100 * P["share"](t_) for t_ in tt])
ax[0].axvline(3, color="0.4", ls=":", label="\"first three days\"")
ax[0].axhline(90, color="C1", ls="--", lw=1, label="90 % (CHOSEN measure)")
ax[0].set(xlabel="time, d", ylabel="relative rate, % of the uniform film", title="is the growth exponential?", ylim=(0, 105))
ax[0].legend(fontsize=8)
q = T["film"].profile(T[1])
ax[1].plot((1 - q["z"]) * _x1, q["mo2"] * q["f"][:, 1], "C1", label="$\\mu_{o2}f_2$, model")
ax[1].plot((1 - q["z"]) * _x1, q["grow2"] * q["f"][:, 1], "C1--", lw=1, label="gross growth, model")
ax[1].plot(_x1 * (1 - zk), TURN, "ko", mfc="none", label="$\\mu_{o2}f_2$ from Table VI")
ax[1].axvline(350, color="0.4", ls=":", label="\"about 350 µm\"")
ax[1].set(xlabel="depth below the surface, µm", ylabel="1/d", title="autotroph turnover, 6 d")
ax[1].legend(fontsize=8)
ax[2].plot(LATE.t, UM * LATE.get("uL"), label="case 1")
ax[2].axhline(UM * U, color="k", ls="--", label="terminal wave")
ax[2].axvline(10, color="0.4", ls=":", label="end of the paper's figures")
ax[2].set(xlabel="time, d", ylabel="rate of thickening, µm/d", title="the finally constant rate", xlim=(0, 150))
ax[2].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**Exponential growth.** A film without substrate gradients thickens at a relative rate of <<g0:.2f>> to <<g3:.2f>> 1/d over the first three days, so exponential growth is what the "
    "model does while the film is thin. At 3 d the relative rate is <<r:.3f>> 1/d, only <<p:.1f>> % of that. When the growth stops being exponential needs a measure, which "
    "the paper does not give. With the page's CHOSEN 90 % of the uniform-film rate it is <<t90:.2f>> d; with 95 % it is <<t95:.2f>> d and with 80 % <<t80:.2f>> d. On none of these three measures "
    "does it last three days. Read as \"accelerates\", the sentence holds: the thickening rate rises until <<tr:.2f>> d (<<ul:.0f>> µm/d at 3 d) "
    "and then stays between <<ra:.1f>> and <<rb:.1f>> µm/d up to 5 d.\n\n"
    "**Depth of the autotroph maximum.** At 6 d the turnover $\\mu_{o2}f_2$ is largest <<d:.1f>> µm below the surface; it stays above 90 % of its maximum between <<lo:.0f>> and "
    "<<hi:.0f>> µm, and at 350 µm it is <<f:.0f>> % of the maximum. If \"turnover\" is read as growth without decay and inactivation, the maximum lies at <<gd:.1f>> µm. "
    "The nine 15-node readings all have their largest value at a node <<n1:.0f>> to <<n2:.0f>> µm deep; the nodes are <<nd:.0f>> µm apart. Table VI alone does not decide: its printed fractions and concentrations "
    "yield <<a1:.3f>>, <<a2:.3f>> and <<a3:.3f>> 1/d at <<p1:.1f>>, <<p2:.1f>> and <<p3:.1f>> µm below the surface, so it only brackets the maximum between the first "
    "and the last of these, a range that contains 350 µm. The evidence for the deeper maximum is the converged model and the 15-node readings.",
    g0=M.uniform_film(C0, 0.0)[2], g3=M.uniform_film(C0, 3.0)[2], r=P["rate3"], p=100 * P["at3"], t90=P["t90"], t95=P["t95"], t80=P["t80"],
    d=UM * Y["depth"], lo=UM * Y["lo"], hi=UM * Y["hi"], f=100 * Y["at350"], gd=UM * Y["gross"], a1=TURN[4], a2=TURN[3], a3=TURN[2], ul=UM * P["uL3"], tr=P["t_rise"], ra=UM * P["uL_lo"], rb=UM * P["uL_hi"], nd=PRINTED[1][0, -1] / 14, n1=NODE[0], n2=NODE[1],
    p1=BR[0], p2=PRINTED[1][0, -1] - PRINTED[1][0, int(np.argmax(TURN))], p3=BR[1])
assert int(np.argmax(TURN)) == 3 and np.all(np.diff(H1.get("uL")[(np.array(H1.t) > 0.5) & (np.array(H1.t) <= 3.0)]) > 0)
print("  t, d   rate, um/d   excess over U, %   on the coarser grid")
for t_, x_, c_ in zip(TL, EX, excess(LATE_C)):
    print(f"  {t_:4.0f}   {UM * LATE.spline('uL')(t_):9.2f}   {100 * x_:16.2f}   {100 * c_:19.2f}")
say("**The finally constant rate.** The sentence is right, and it can be made quantitative. The terminal wave gives $U$ = <<u:.2f>> µm/d. The march falls towards it: "
    "<<r10:.1f>> µm/d at 10 d, and above $U$ by <<x1:.1f>> % at 50 d, <<x2:.1f>> % at 100 d and <<x3:.1f>> % at 150 d on 336 cells; on 168 cells the excess differs by "
    "at most <<g:.2f>> percentage points. The approach is slow because autotrophs survive in the middle of the film, on oxygen that still crosses the thickening layer "
    "of inerts. Turned into inerts at 20 d, the film grows at the terminal rate to within <<rm:.2f>> % by 50 d (<<rm2:.2f>> % at 75 d); kept, it is still "
    "<<x1:.0f>> % above. The ten days of the paper's figures end at <<q:.2f>> times $U$.\n\n"
    "With linear face values the same march on 56 cells stops (here <<cs:.0f>> d).",
    u=UM * U, r10=UM * R["case1"]["look"]["uL"], x1=100 * EX[0], x2=100 * EX[1], x3=100 * EX[2], g=100 * np.abs(EX - excess(LATE_C)).max(),
    rm=100 * abs(EXR[0]), rm2=100 * abs(EXR[1]), q=R["case1"]["look"]["uL"] / U, cs=R["central_stop"])
E2 = R["case2"]
J6 = T["look1"]["J"]
S_at = {k: CV[k] for k in ("case1_S1_at_200um", "case1_S3_at_400um")}
say("**Penetration.** \"The 200 µm adjacent to the film surface are supplied with organics and about 400 µm are penetrated by oxygen\" (p. 320): in the model the organics are down to "
    "<<s1:.2f>> g/m³ at 200 µm (bulk 3) and the oxygen to <<s3:.2f>> g/m³ at 400 µm (bulk 8).\n\n"
    "**Case 2.** When the organics are taken away at 6 d, the paper expects \"an immediate drop in oxygen flux and a slight increase in ammonium flux\" (p. 322). After 0.01 d the oxygen flux is "
    "<<a:.3f>> and the ammonium flux <<b:.3f>> times the value before the change. The film then shrinks to <<l:.1f>> µm at <<t:.2f>> d and grows again after that.",
    s1=S_at["case1_S1_at_200um"], s3=S_at["case1_S3_at_400um"], a=E2["early"]["J"][2] / J6[2], b=E2["early"]["J"][1] / J6[1],
    l=CV["case2_min_L_um"], t=CV["case2_t_min_L_d"])

# %% [markdown]
# ### R5. The sheared film: ten days and the steady state

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a_, film_, u_, ttl in ((ax[0], S3["film"], S3["u"], "10 d"), (ax[1], SS["film"], SS["u"], "steady state")):
    q = film_.profile(u_)
    a_.stackplot(q["z"] * UM * np.exp(u_[film_.i_l]), q["f"][:, 1], q["f"][:, 2], q["f"][:, 0], labels=("autotrophs", "inerts", "heterotrophs"),
                 colors=("C1", "0.75", "C0"), alpha=0.8)
    a_.set(xlabel="distance from the support, µm", title=f"case 3, {ttl}", ylim=(0, 1))
ax[0].set_ylabel("volume fraction")
HS = R["settle"]
ax[2].semilogx(HS.t, 100 * HS.get("f0")[:, 0, 2], "0.4", label="march from 10 d")
ax[2].axhline(100 * SS["f0"][2], color="k", ls="--", lw=1, label="steady state")
ax[2].set(xlabel="time, d", ylabel="inerts at the support, % of the biomass", title="case 3, approach to the steady state", ylim=(40, 102))
ax[2].set_xticks([10, 20, 30, 50, 100], ["10", "20", "30", "50", "100"])
ax[2].minorticks_off()
ax[2].legend(loc="lower right", fontsize=8)
ax[0].legend(loc="upper right", fontsize=8)
fig.tight_layout()
plt.show()

# %%
J10, JS = S3["look"]["J"], SS["look"]["J"]
MIS, MIS_SURF = M.misplaced(SS["film"], S3["u"], SS["u"])
EXC, TSUP = S3["look"]["L"] / SS["look"]["L"] - 1, 1 / SS["mo"][0]
_edge = 0.005 - np.abs(J10 - np.array(M.PRINTED_10D))


def ammonium_errors(dt_pair, grid_pair):
    """Step and grid error of the 10-day ammonium flux from a run and its halved step or cell width (second order)."""
    return tuple(float(4 / 3 * abs(a_ - b_)) for a_, b_ in (dt_pair, grid_pair))


ERR = ammonium_errors((J10[1], R["ammonium_dt"]["look"]["J"][1]), (J10[1], R["ammonium_grid"]["look"]["J"][1]))
_slope = (D["lam_700"]["look"]["J"][1] - J10[1]) / (700 - 750)
# The steady organics flux once more on a grid of half the cell width (the ten-day run and the same march).
N_FINE = 224
_s_fine = M.study_shear(M.CASE3, n=N_FINE)
_u_fine = M.relax(M.CASE3, _s_fine["u"], N_FINE)[1]
B1_FINE = M.study_steady(M.CASE3, _u_fine, N_FINE)["look"]["J"][0]
say("| uptake flux, g/(m² d) | 10 d, model | 10 d, Fig. 7 | steady, model | steady, Fig. 7 |\n|---|---|---|---|---|\n"
    "| organics | <<a1:.4f>> | 1.54 | <<b1:.4f>> | 1.33 |\n| ammonium | <<a2:.4f>> | 2.14 | <<b2:.4f>> | 2.33 |\n| oxygen | <<a3:.4f>> | 10.38 | <<b3:.4f>> | 11.01 |\n\n"
    "**Ten days.** All three fluxes round to the print. The ammonium flux does so with only <<m:.4f>> to spare: a shear coefficient about <<dl:.1f>> 1/(m d) larger than the "
    "printed 750 would push it over the edge. The error of that flux from the step is <<es:.1e>> and from the grid <<eg:.1e>>, from a run with half the step "
    "and one with twice the cells.\n\n"
    "**Steady state.** The printed steady values are not from this program but from the authors' earlier work (their reference 11, not consulted here). The page's differ from them by at most <<w:.2f>> %. "
    "Ammonium (<<b2:.2f>>) and oxygen (<<b3:.2f>>) miss the last printed digit. Organics lies at the rounding edge: <<b1:.5f>> on this grid, just above it, "
    "and <<bf:.5f>> on <<nf:d>> cells, below it.\n\n"
    "**Thickness.** The steady film is <<l:.1f>> µm thick (paper: \"500 µm\", p. 322). At 10 d it is <<lt:.1f>> µm, <<e:.2f>> % more, in line with \"less than 1%\"; it still thickens "
    "at that moment. On the way to the steady state its thickness passes a maximum of <<lm:.1f>> µm at <<tm:.1f>> d and comes back; the paper says that under "
    "shear the increase \"may even temporarily become negative during rapid population shifts\" (p. 322).",
    a1=J10[0], a2=J10[1], a3=J10[2], b1=JS[0], b2=JS[1], b3=JS[2], m=_edge[1], dl=_edge[1] / -_slope if _slope < 0 else _edge[1] / _slope,
    w=100 * np.abs(JS / np.array(M.PRINTED_STEADY) - 1).max(), l=UM * SS["look"]["L"], lt=UM * S3["look"]["L"], e=100 * EXC, es=ERR[0], eg=ERR[1], lm=UM * SS["peak"][0], tm=SS["peak"][1], bf=B1_FINE, nf=N_FINE)
assert round(float(JS[0]), 2) > M.PRINTED_STEADY[0] == round(float(B1_FINE), 2)
assert S3["look"]["uL"] > 0 and _slope > 0
say("**Performance and distribution.** The paper finds the performance after 10 days \"much closer to its final value than is its microbial distribution\" (p. 322). With the page's CHOSEN measures this holds: "
    "the largest relative distance of a flux from its steady value is <<a:.3f>>, while a share of <<b:.3f>> of the biomass (depth mean of half the summed differences of the fractions) still belongs to another species. The "
    "verdict depends on the depth mean: at the surface alone the share is <<c:.3f>>.\n\n"
    "**The support.** At the support nothing is displaced, so a steady film with both species there needs equal net growth rates (Eq. 33). The closed form then requires <<r:.4f>> g/m³ organics at the support for the "
    "ammonium found there, and the steady solution has <<s:.4f>>. At 10 d it is <<t:.4f>>, <<d:.1f>> % less. "
    "The support closed form holds because the paper gives both species the same inactivation rate. The page does not claim that this steady film is unique: "
    "a film without autotrophs at the support is another solution of Eq. 33.",
    a=np.abs(J10 / JS - 1).max(), b=MIS, c=MIS_SURF, r=M.support_S1(M.CASE3, SS["S0"][1]), s=SS["S0"][0], t=S3["look"]["S0"][0],
    d=100 * (1 - S3["look"]["S0"][0] / M.support_S1(M.CASE3, S3["look"]["S0"][1])))
TS = np.array([10.0, 12.0, 20.0, 30.0, 50.0, 100.0])
SUP = M.support_history(M.CASE3, HS, TS)
_far10 = [float(np.abs(HS.spline("J")(t_) / JS - 1).max()) for t_ in TS]
print("case 3 marched on from 10 d: t, d; inerts at the support, %; organics there, g/m3; largest relative distance of a flux from steady")
for t_, i_, s_, j_ in zip(TS, SUP["inerts"], SUP["S1"], _far10):
    print(f"  {t_:4.0f}   {100 * i_:6.1f}   {s_:7.3f}   {j_:7.3f}")
print(f"  steady {100 * SS['f0'][2]:6.2f}   {SS['S0'][0]:7.3f}")
MO10 = M.support_rates(S3["film"], S3["u"])
say("**How long the composition takes.** Most of the difference is gone after about 100 d: the support holds <<a:.1f>> % inerts at 10 d, <<b:.1f>> % at 30 d and <<c:.1f>> % at 100 d, against <<d:.2f>> % in the "
    "steady film, and the organics there are then <<e:.1f>> % below the closed form. Only the last remainder is slow: the common net rate at the support of the steady film is <<mu:.2e>> 1/d, a time constant of <<ts:.2g>> d.\n\n"
    "**Equal rates are not enough.** At 10 d the net growth rates at the support are <<m1:.4f>> and <<m2:.4f>> 1/d. They are nearly equal because there is almost no oxygen, which leaves little but inactivation. "
    "Eq. 33 asks for more: the rate of every species present must equal the mean rate, which is <<mm:.1e>> 1/d at that moment.",
    a=100 * SUP["inerts"][0], b=100 * SUP["inerts"][3], c=100 * SUP["inerts"][5], d=100 * SS["f0"][2], e=100 * SUP["S1_low"][5],
    mu=SS["mo"][0], ts=TSUP, m1=MO10[0], m2=MO10[1], mm=MO10[2])

# %% [markdown]
# ### R6. The film in a mixed reactor

# %%
SH = R["case5"]["share"]
_sh21 = M.study_reactor(replace(M.CASE5, Ll=21e-6), t_end=6.0)["share"]
LL_FLIP = 20 + (SH - 0.555) / (SH - _sh21)
say("The feed brings at most $QS_{I1}/A_L$ = 1.5 g COD/(m² d), \"56% of which is reached after 5.5 days\" (p. 324). The model gives <<s:.2f>> %, which rounds to 56 %. The margin is small: with a sublayer of more than about "
    "<<f:.2f>> µm instead of the printed 20 µm the share would round to 55 %. The largest share during the run is <<m:.2f>> %. "
    "The share uses the flux across the moving surface (Eq. 39). The paper adds \"when the biofilm becomes oxygen limited\"; at 5.5 d the oxygen at the support is down to <<o:.2f>> g/m³.",
    s=100 * SH, f=LL_FLIP, m=100 * R["case5"]["share_max"], o=CV["case5_55d_S3_support"])

# %% [markdown]
# ### R7. Thickness histories, Fig. 6a-e (DIGITISED)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": (1.5, 1)})
for c in range(1, 6):
    h = R[f"case{c}"]["h"]
    t_ = np.linspace(6.0 if c in (2,) else 0.0, 10, 400)
    ax[0].plot(t_, 1e3 * h.thickness()(t_), color=f"C{c - 1}", label=f"case {c}")
    q = FIG6[FIG6.case == c]
    ax[0].plot(q.t_d, q.L_mm, "o", color=f"C{c - 1}", mfc="none", ms=5)
    ax[1].plot(q.t_d, R["fig6"][c], "o-", color=f"C{c - 1}", lw=1)
ax[0].set(xlabel="time, d", ylabel="thickness, mm", title="model (lines), Fig. 6a-e digitised (markers)")
ax[1].set(xlabel="time, d", ylabel="model minus figure, mm", title="deviation")
ax[1].axhline(0, color="k", lw=0.8)
ax[0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
F6 = {c: float(np.abs(d).max()) for c, d in R["fig6"].items()}


def uptake(Q, SL1):
    """Organics uptake, g/(m2 d), that the balance over the reactor gives for bulk organics ``SL1``."""
    return Q * (M.CASE5.Sb[0] - SL1) / M.CASE5.AL


_h5 = R["case5"]["h"]
SL8, UP6K = dict(zip(FIG8.t_d, FIG8.SL1_g_m3)), dict(zip(FIG6K.t_d, FIG6K.J1_g_m2_d))
UP8 = {t_: uptake(M.CASE5.Q, SL8[t_]) for t_ in (5.5, 9.5)}
UPM = {t_: float(_h5.spline("Jm", 0)(t_)) for t_ in (5.5, 9.5)}
print("bulk organics of case 5, g/m3: t, d; model; Fig. 8 (DIGITISED)")
for t_, m_, d_ in zip(FIG8.t_d, DEV8 + FIG8.SL1_g_m3.to_numpy(), FIG8.SL1_g_m3):
    print(f"  {t_:4.1f}   {m_:6.3f}   {d_:6.3f}")
say("Largest deviation from the digitised curves: <<a:.4f>>, <<b:.4f>>, <<c:.4f>>, <<d:.4f>> and <<e:.4f>> mm for cases 1 to 5 (11 points each; one pixel is 0.0032 mm, a drawn line 4 to 8 pixels). "
    "Case 5 deviates most, and always to the same side from 3 d on. Its bulk organics differ from the curve of Fig. 8 by at most <<w:.2f>> g/m³ (at <<tw:.1f>> d), "
    "with a reading error of 0.04 g/m³.\n\n"
    "**Two figures of the paper disagree.** The balance over the reactor turns the bulk organics into an uptake $Q(S_{I1}-S_{L1})/A_L$ (Eq. 37; in the model the terms left out are "
    "below 0.001 g/(m² d)). At 9.5 d the curve of Fig. 8 gives <<k8:.2f>> g/(m² d), with an error of 0.02 from the reading. Fig. 6k (DIGITISED) shows <<k6:.2f>>, with a reading error of 0.03, "
    "and the model has <<km:.2f>>, between the two. At 5.5 d the three are <<h8:.2f>>, <<h6:.2f>> and <<hm:.2f>>; the text gives 56 % of 1.5 g/(m² d), which is <<tx:.2f>>, and refers to Fig. 6k (p. 324). Why the two figures differ is not established here.\n\n"
    "Figs. 6 and 8 are the only tests of cases 2 and 5 over time, and no other result rests on the digitised points.",
    a=F6[1], b=F6[2], c=F6[3], d=F6[4], e=F6[5], w=np.abs(DEV8).max(), tw=FIG8.t_d.iloc[int(np.abs(DEV8).argmax())],
    k8=UP8[9.5], k6=UP6K[9.5], km=UPM[9.5], h8=UP8[5.5], h6=UP6K[5.5], hm=UPM[5.5], tx=0.56 * uptake(M.CASE5.Q, 0.0))
assert all(abs(uptake(M.CASE5.Q, float(_h5.spline("SL", 0)(t_))) - UPM[t_]) < 1e-3 for t_ in UPM)
assert _late5.min() > 0 and max(F6, key=F6.get) == 5

# %% [markdown]
# ### R8. Quasi-steady substrates
#
# The paper notes that the characteristic times of substrate conversion "are several orders of magnitude smaller than those of microbial
# growth" (p. 318). It still solves Eq. 24 with its time derivative, and so does this page.

# %%
QG = R["quasi"][100.0] / T["look1"]["L"] - 1
QX = R["quasi"][0.01] / T["look1"]["L"] - 1
say("Making the storage of substrate a hundred times smaller changes the thickness at 6 d by a fraction of <<g:.1e>>, <<um:.3f>> µm. The printed thickness (to 0.1 µm) cannot tell the two forms apart. A hundred times more storage would show: <<x:.1e>>.",
    g=abs(QG), um=abs(QG) * _x1, x=abs(QX))

# %% [markdown]
# ## Validation
#
# The page's route is finite volumes in flux form with three species, a velocity unknown and BDF2. Apart from the 15-node and printed-number
# rows, the check values use Chebyshev collocation of the non-conservative form with two species, a spectral integral for the velocity, and a Radau integrator. The two
# routes share the equations and the constants, and nothing numerical.

# %%
_s = time.time()
SPACE = {s_: M.space_ladder(PRINTED, REF, s_) for s_ in ("central", "upwind")}
TIME = {o: M.time_ladder(o, c_) for o, c_ in ((2, (75, 150, 300, 600)), (1, (75, 150, 300)))}
COST["ladders"] = time.time() - _s


def self_orders(v):
    """Order of every component from successive differences on grids refined by two."""
    d_ = np.abs(np.diff(np.array(v), axis=0))
    return np.log2(d_[:-1] / d_[1:])


GAP = {c: M.gap_to_check(T[f"T{c}"], REF, c) for c in (1, 4)}
OT = {o: self_orders(TIME[o]["values"]) for o in TIME}
print("space, case 1 at 6 d: largest Table VI gap to the collocation values (g/m3, g/(m2 d) or fraction), its order, self-convergence order of J2 and J3")
for s_, q in SPACE.items():
    print(f"  {s_:8s} n = {q['ns']}: " + " ".join(f"{g:.2e}" for g in q["gaps"]) + "   gap order " + " ".join(f"{o:.2f}" for o in q["orders"])
          + "   self " + " ".join(f"{o:.2f}" for o in self_orders(q["J"])[0, 1:]))
print("time, 56 cells: self-convergence orders of J2, J3 on 75, 150, 300, 600 steps to 6 d")
for o, q in OT.items():
    print(f"  {'BDF2' if o == 2 else 'implicit Euler'}: " + "; ".join(" ".join(f"{x:.3f}" for x in r_) for r_ in q))
_lim = np.abs(np.array(TIME[2]["extrapolated"]) / np.array([REF["case1_6d_j2"], REF["case1_6d_j3"]]) - 1)
say("**Two routes.** On 112 cells the largest gap to the collocation values over the check rows of Table VI is <<a:.5f>> in case 1 and <<b:.5f>> in case 4, less than one unit of the last printed digit (0.001).\n\n"
    "**Order in space (gap order, against the independent route).** <<o1:.2f>> and <<o2:.2f>> with linear face values, window 1.8 to 2.2 fixed before the run; <<p1:.2f>> and <<p2:.2f>> with upwind ones. The gap itself goes to zero, so both routes have one limit. Without the reference, the fluxes J(2) and J(3) converge with orders <<q1:.2f>> and <<q2:.2f>> on the same grids (self-convergence, no window).\n\n"
    "**Order in time (self-convergence, from three step sizes at a time).** <<t1:.3f>> to <<t2:.3f>> for BDF2, window 1.9 to 2.1; <<e1:.3f>> to <<e2:.3f>> for implicit Euler. The limit for small steps on 56 cells lies within a fraction of <<l:.1e>> of the collocation fluxes; what is left is the grid.\n\n"
    "**The surface.** The finite volumes meet the closed form of R1 to <<s:.1e>>.",
    a=GAP[1], b=GAP[4], o1=SPACE["central"]["orders"][0], o2=SPACE["central"]["orders"][1], p1=SPACE["upwind"]["orders"][0], p2=SPACE["upwind"]["orders"][1],
    q1=self_orders(SPACE["central"]["J"])[0, 1], q2=self_orders(SPACE["central"]["J"])[0, 2],
    t1=OT[2].min(), t2=OT[2].max(), e1=OT[1].min(), e2=OT[1].max(), l=_lim.max(), s=np.abs(F1 - FS).max())
_ten = (T["h1"], T["h4"], *(R[f"case{c}"]["h"] for c in range(1, 6)))
SUMF = max(h.get("sumf").max() for h in _ten)


def smallest_fraction(h):
    """Smallest volume fraction of any cell over the steps after the start (the inerts start at zero)."""
    return float(h.get("fmin")[np.array(h.t) > 0].min())


FMIN = min(smallest_fraction(h) for h in _ten)
_wb = abs((R["wave"]["J1"] - R["wave"]["J3"]) / (C0.rho * U) - 1)
say("**Terminal wave.** Its COD balance $J_1 - J_3 = \\rho U$ closes to <<w:.1e>> relative. That is a check of the boundary-value solution, not of the model.\n\n"
    "**Positivity.** All fractions stay positive in every cell at every step after the start of the ten days shown (the inerts start at zero): the smallest is (here <<fm:.1e>>).\n\n"
    "**Identity (it holds by construction and tests the coding only).** The three fractions sum to 1 within $10^{-12}$ in every cell and step of the five ten-day cases (here <<s:.0e>>). "
    "With van Leer fluxes in the steady film the sum departs from 1 by up to <<v:.1e>>, because the limiter acts on each species separately. The smallest fraction in the steady film is <<m:.1e>>, positive.\n\n"
    "**Not covered by a second route.** The rows named `break_` in the check table come from the same collocation code as the others. The 15-node readings are the page's transcription of a scheme that the paper "
    "describes only in part. The 150-day march is compared with the wave and with itself on half the cells.",
    w=_wb, s=SUMF, v=SS["worst"], m=SS["u"][SS["film"].i_f].min(), fm=FMIN)
assert FMIN > 0
assert GAP[1] < 1.5e-3 and GAP[4] < 1.5e-3 and max(T["scaled1"].max(), T["scaled4"].max()) < 0.01 and np.abs(F1 - FS).max() < 1e-4, "stop rule"

# %% [markdown]
# ### Claims and break table
#
# The numbers the verdicts rest on are registered with their checks. The break table changes one constant, one scheme or one reading at a time and
# shows which claims then fail.

# %%
def round_margin(x, digits):
    """Smallest distance of ``x`` to a rounding edge at ``digits`` decimals."""
    y = np.abs(np.asarray(x) * 10**digits - np.round(np.asarray(x) * 10**digits))
    return float((0.5 - y).min() * 10.0**-digits)


def g_surface(fs, face):
    return dict(c1_gap=np.abs(face - fs).max(), c1_rounds=int((np.round(fs, 3) == PRINTED[1][1:4, -1]).sum()), c1_f1=fs[0])


def g_table(r):
    return dict(c3_case1=r["scaled1"].max(), c3_case4=r["scaled4"].max(), c3_L1_gap_um=abs(UM * r["look1"]["L"] - 678.1),
                c3_L4_gap_um=abs(UM * r["look4"]["L"] - 178.1), c3_L1_um=UM * r["look1"]["L"], c3_L4_um=UM * r["look4"]["L"],
                c3_J1=r["look1"]["J"][0], c3_units1=r["units1"], c3_units4=r["units4"], c3_entry_max=entry_max(r))


def g_nodes(j1, even, twice, u1, u4):
    return dict(c4_converged_off=abs(j1 - 2.412), c4_readings=max(abs(even - 2.412), abs(twice - 2.412)), c4_units_case1=u1, c4_units_case4=u4)


def g_fine(J):
    return dict(c7_b1_fine=J[0])


def g_shear10(J):
    e = np.abs(np.asarray(J) - np.array(M.PRINTED_10D))
    return dict(c5_worst=e.max(), c5_ammonium=J[1], c5_organics=J[0], c5_oxygen=J[2], c5_margin=0.005 - e[1])


def g_errors(e):
    return dict(c5_err_step=e[0], c5_err_grid=e[1])


def g_peak(pk):
    return dict(c6_Lmax_um=UM * pk[0], c6_t_Lmax_d=pk[1])


def g_steady(look, S0, fmin):
    req = M.support_S1(M.CASE3, S0[1])
    return dict(c7_worst=np.abs(look["J"] / np.array(M.PRINTED_STEADY) - 1).max(), c8_gap=abs(S0[0] / req - 1), c8_S1=S0[0], c8_fmin=fmin)


def g_support(p, look10, rates, h):
    """Support of the sheared film: inerts (%) at 10, 30 and 100 d, organics deficit (%) at 100 d, net rates at 10 d."""
    q = M.support_history(p, h, np.array([30.0, 100.0]))
    return dict(c9_inerts_10=100 * look10["f0"][0, 2], c9_inerts_30=100 * q["inerts"][0], c9_inerts_100=100 * q["inerts"][1],
                c9_S1_low_100=100 * q["S1_low"][1], c9_mo1_10d=rates[0], c9_mo2_10d=rates[1], c9_mean_10d=rates[2])


def g_uptake(Q, h):
    """Organics uptake of case 5 at 9.5 d: from Fig. 8 with the feed ``Q``, its excess over Fig. 6k, and the model's."""
    v = uptake(Q, SL8[9.5])
    return dict(c22_fig8_uptake=v, c22_fig8_minus_6k=v - UP6K[9.5], c22_uptake_model=float(h.spline("Jm", 0)(9.5)))


def g_phase(q):
    return dict(c11_share_3d=q["at3"], c11_rate_3d=q["rate3"], c11_t95=q["t95"], c11_t90=q["t90"], c11_t80=q["t80"], c11_uL3_um=UM * q["uL3"], c11_t_rise_d=q["t_rise"],
                c11_uL_lo_um=UM * q["uL_lo"], c11_uL_hi_um=UM * q["uL_hi"])


def g_layer(q):
    return dict(c12_off_um=abs(UM * q["depth"] - 350), c12_depth_um=UM * q["depth"], c12_gross_um=UM * q["gross"],
                c12_band_lo_um=UM * q["lo"], c12_band_hi_um=UM * q["hi"])


def g_bracket(values):
    lo, hi = bracket(values)
    return dict(c12_bracket_lo_um=lo, c12_bracket_hi_um=hi)


def g_node_peaks(depths):
    return dict(c12_nodes_lo_um=min(depths), c12_nodes_hi_um=max(depths))


def g_rate(uL, U_):
    return dict(c13_ratio=uL / U_, c13_uL10=UM * uL, c13_U=UM * U_)


def g_approach(U_):
    x = excess(LATE, U_)
    return dict(c13_excess_50=x[0], c13_excess_100=x[1], c13_excess_150=x[2])


def g_grid(coarse):
    return dict(c13_excess_grid=np.abs(excess(LATE) - excess(coarse)).max())


def g_removed(h):
    return dict(c13_removed_50=abs(excess(h, times=(50.0,))[0]))


def g_fig8(h):
    dev = h.spline("SL", 0)(FIG8.t_d.to_numpy()) - FIG8.SL1_g_m3.to_numpy()
    return dict(c22_fig8_worst=np.abs(dev).max())


def g_removal(early, before):
    return dict(c14_oxygen=early["J"][2] / before[2], c14_ammonium=early["J"][1] / before[1])


def g_share(s_):
    return dict(c15_rounded=int(round(100 * s_)), c15_share=100 * s_)


base = {}
base.update(g_surface(FS, F1))
base["c2_columns"] = _n
base["c2_max_residual"] = max(v.max() for v in _cod.values())
base.update(g_table(T))
base.update(g_nodes(T["look1"]["J"][0], JP["fd15_5pt_even_slope"], JP["fd15_5pt_twice_slope"], U1["fd15_5pt_even_slope"], U4["fd15_5pt_twice_value"]))
base.update(g_shear10(J10))
base.update(c6_excess=EXC, c6_L_ss_off_um=abs(UM * SS["look"]["L"] - 500), c6_L_ss_um=UM * SS["look"]["L"])
base.update(g_steady(SS["look"], SS["S0"], SS["f0"][:2].min()))
base.update(c7_b1_fine=B1_FINE)
base.update(c9_support_d=TSUP, c10_margin=MIS - np.abs(J10 / JS - 1).max())
base.update(g_support(M.CASE3, S3["look"], MO10, HS))
base.update(c9_inerts_ss=100 * SS["f0"][2], c8_eq33=SS["film"].support_misfit(SS["u"]))
base.update(g_uptake(M.CASE5.Q, _h5))
base.update(g_phase(P))
base.update(g_layer(Y))
base["c12_printed_peak_um"] = float(np.round(PRINTED[1][0, -1] - PRINTED[1][0, int(np.argmax(TURN))], 1))
base.update(g_rate(R["case1"]["look"]["uL"], U))
base.update(g_approach(U))
base.update(g_removal(E2["early"], J6))
base.update(g_share(SH))
base.update(c16_worst_mm=max(F6.values()), c16_case5_least_mm=_late5.min(), c17_quasi=abs(QG))
base.update(c18_order_min=SPACE["central"]["orders"].min(), c18_order_max=SPACE["central"]["orders"].max(), c19_order_min=OT[2].min(), c19_order_max=OT[2].max())
base.update(c20_gap1=GAP[1], c20_gap4=GAP[4], c21_sum=SUMF, c21_fmin=FMIN, c23_central_stop_d=R["central_stop"])
base.update(g_errors(ERR))
base.update(g_peak(SS["peak"]))
base.update(g_bracket(TURN))
base.update(g_node_peaks(R["node_peaks"].values()))
base.update(g_grid(LATE_C))
base.update(g_removed(R["removed"]))
base.update(g_fig8(R["case5"]["h"]))

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_gap", "bound", dict(max=1e-4, basis="tolerance", note="finite volumes against the closed form at the surface, 6 d")),
    ("c1_rounds", "exact", dict(margin=round_margin(FS, 3), min_margin=5e-5, note="of 3 closed-form fractions that round to Table VI")),
    ("c1_f1", "value", V(1e-6)),
    ("c2_columns", "exact", dict(margin=CV["tab_cod_rounding_allowance"] - max(v.max() for v in _cod.values()), min_margin=1e-4,
                                 note="of 16 printed columns that close the COD balance within rounding; identity, tests the digits")),
    ("c2_max_residual", "bound", dict(max=0.003785, basis="identity", note="g/(m2 d); the sum of the four rounding errors")),
    ("c3_case1", "bound", dict(max=0.01, basis=CH, note="largest deviation over the largest entry of its row, Table VI")),
    ("c3_case4", "bound", dict(max=0.01, basis=CH, note="the same, case 4")),
    ("c3_L1_gap_um", "bound", dict(max=0.1, basis=CH, note="one unit of the last printed digit of L")),
    ("c3_L4_gap_um", "bound", dict(max=0.1, basis=CH, note="one unit of the last printed digit of L")),
    ("c3_L1_um", "value", V(1e-4)), ("c3_L4_um", "value", V(1e-4)), ("c3_J1", "value", V(1e-4)),
    ("c3_units1", "value", V(0.02)), ("c3_units4", "value", V(0.02)), ("c3_entry_max", "value", V(1e-2)),
    ("c4_converged_off", "bound", dict(min=0.002, basis=CH, note="g/(m2 d), converged flux against the printed 2.412")),
    ("c4_readings", "bound", dict(max=5e-4, basis="tolerance", note="half a last digit: two five-point readings on 15 nodes against 2.412")),
    ("c4_units_case1", "value", V(0.02)), ("c4_units_case4", "value", V(0.02)),
    ("c5_worst", "bound", dict(max=0.005, basis="tolerance", note="half a last digit of the three 10-day fluxes in Fig. 7")),
    ("c5_organics", "value", V(1e-4)), ("c5_ammonium", "value", V(1e-4)), ("c5_oxygen", "value", V(1e-4)), ("c5_margin", "value", V(1e-2)),
    ("c5_err_step", "bound", dict(max=1e-4, basis="tolerance", note="step error of the 10-day ammonium flux, well below its margin")),
    ("c5_err_grid", "bound", dict(max=1e-4, basis="tolerance", note="grid error of the same flux")),
    ("c6_excess", "bound", dict(min=-0.01, max=0.01, basis="theory", note="'less than 1%', p. 322")),
    ("c6_L_ss_off_um", "bound", dict(max=1.0, basis=CH, note="steady thickness against 500 um")),
    ("c6_L_ss_um", "value", V(1e-4)), ("c6_Lmax_um", "value", V(1e-4)), ("c6_t_Lmax_d", "value", V(1e-2)),
    ("c7_worst", "bound", dict(max=0.01, basis=CH, note="steady fluxes against Fig. 7 (their reference 11)")),
    ("c7_b1_fine", "value", V(1e-4)),
    ("c8_gap", "bound", dict(max=1e-3, basis="tolerance", note="organics at the support against the closed form of Eq. 33")),
    ("c8_S1", "value", V(1e-3)),
    ("c8_fmin", "bound", dict(min=1e-6, basis=CH, note="smaller active fraction at the support of the steady film; floor set after trial runs")),
    ("c9_support_d", "bound", dict(min=5e3, max=2e4, basis=CH, note="1/mu_o1 at the support of the steady film")),
    ("c8_eq33", "bound", dict(max=M.EQ33_MAX, basis=CH, note="Eq. 33 in the first cell of the steady film: largest relative departure of a rate from the mean")),
    ("c9_inerts_10", "value", V(1e-3)), ("c9_inerts_30", "value", V(1e-3)), ("c9_inerts_100", "value", V(1e-3)), ("c9_inerts_ss", "value", V(1e-3)),
    ("c9_S1_low_100", "value", V(2e-2)), ("c9_mo1_10d", "value", V(1e-3)), ("c9_mo2_10d", "value", V(1e-3)), ("c9_mean_10d", "value", V(2e-2)),
    ("c10_margin", "bound", dict(min=0.0, basis=CH, note="misplaced biomass minus the largest relative flux distance at 10 d")),
    ("c11_share_3d", "bound", dict(max=0.6, basis=CH, note="relative rate at 3 d over that of a film without gradients")),
    ("c11_rate_3d", "value", V(1e-3)), ("c11_t95", "value", V(1e-3)), ("c11_t90", "value", V(1e-3)), ("c11_t80", "value", V(1e-3)), ("c11_uL3_um", "value", V(1e-3)), ("c11_t_rise_d", "value", V(2e-2)),
    ("c11_uL_lo_um", "value", V(1e-3)), ("c11_uL_hi_um", "value", V(1e-3)),
    ("c12_off_um", "bound", dict(min=50.0, basis=CH, note="distance of the autotroph maximum from 350 um")),
    ("c12_depth_um", "value", V(1e-3)), ("c12_gross_um", "value", V(1e-3)),
    ("c12_printed_peak_um", "value", V(1e-3)),
    ("c12_band_lo_um", "value", V(1e-3)), ("c12_band_hi_um", "value", V(1e-3)),
    ("c12_bracket_lo_um", "value", V(1e-3)), ("c12_bracket_hi_um", "value", V(1e-3)),
    ("c12_nodes_lo_um", "value", V(1e-3)), ("c12_nodes_hi_um", "value", V(1e-3)),
    ("c13_ratio", "bound", dict(min=1.5, basis=CH, note="rate at 10 d over the terminal rate")),
    ("c13_uL10", "value", V(1e-3)), ("c13_U", "value", V(1e-4)),
    ("c13_excess_50", "value", V(1e-3)), ("c13_excess_100", "value", V(1e-3)), 
    ("c13_excess_150", "bound", dict(min=0.02, max=0.03, basis=CH, note="rate at 150 d over the terminal rate, minus 1")),
    ("c13_excess_grid", "bound", dict(max=2e-3, basis=CH, note="excess over U at 50, 100, 150 d, 168 against 336 cells")),
    ("c13_removed_50", "bound", dict(max=0.005, basis=CH, note="distance of the rate from U at 50 d, autotrophs inert from 20 d")),
    ("c14_oxygen", "bound", dict(max=0.9, basis=CH, note="oxygen flux 0.01 d after the change over before, 'immediate drop'")),
    ("c14_ammonium", "bound", dict(min=1.02, max=1.2, basis=CH, note="ammonium flux, 'slight increase'")),
    ("c15_rounded", "exact", dict(margin=round_margin(SH, 2), min_margin=5e-4, note="per cent; flips at a sublayer of about 20.5 um")),
    ("c15_share", "value", V(1e-3)),
    ("c16_worst_mm", "bound", dict(max=0.025, basis=CH, note="DIGITISED Fig. 6a-e, 55 points")),
    ("c16_case5_least_mm", "bound", dict(min=0.0, basis=CH, note="DIGITISED: least excess of case 5 from 3 d on; set after trial runs")),
    ("c17_quasi", "bound", dict(max=1e-3, basis=CH, note="change of L(6 d) with 100 times less storage of substrate")),
    ("c18_order_min", "bound", dict(min=1.8, max=2.2, basis="theory", note="gap order in space, against the collocation")),
    ("c18_order_max", "bound", dict(min=1.8, max=2.2, basis="theory", note="the same, largest")),
    ("c19_order_min", "bound", dict(min=1.9, max=2.1, basis="theory", note="self-convergence order in time, J2 and J3")),
    ("c19_order_max", "bound", dict(min=1.9, max=2.1, basis="theory", note="the same, largest")),
    ("c20_gap1", "bound", dict(max=1.5e-3, basis="tolerance", note="Table VI rows against the collocation, case 1")),
    ("c20_gap4", "bound", dict(max=1.5e-3, basis="tolerance", note="the same, case 4")),
    ("c21_sum", "bound", dict(max=1e-12, basis="identity", note="sum of the fractions minus 1, all steps of the five cases")),
    ("c21_fmin", "bound", dict(min=0.0, basis="theory", note="smallest fraction, all steps of the five cases")),
    ("c22_fig8_worst", "value", V(1e-2)),
    ("c22_fig8_uptake", "value", V(1e-3)), ("c22_uptake_model", "value", V(1e-3)),
    ("c22_fig8_minus_6k", "bound", dict(min=0.05, basis=CH, note="g/(m2 d), DIGITISED: uptake from Fig. 8 minus Fig. 6k at 9.5 d, against the sum of the reading errors")),
    ("c23_central_stop_d", "bound", dict(max=100.0, basis=CH, note="day at which newton stops with linear face values, 56 cells")),
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(base[name]), **opt)
    else:
        getattr(claims, kind)(name, float(base[name]), **opt)
assert set(base) == {q[0] for q in SPEC}
for lit, nm in (("at most 1 %", "c3_case1"), ("at most 1 %", "c3_case4"), ("at most 1 %", "c6_excess"), ("433", "c12_depth_um"), ("49.6", "c9_inerts_10"),
                ("92.4", "c9_inerts_30"), ("99.9", "c9_inerts_ss")):
    claims.says(lit, nm)          # the numbers of the opening

# %%
_s = time.time()
UP = M.study_table(C0, PRINTED, scheme="upwind")
P5 = np.round(PRINTED[1][0, -1] - PRINTED[1][0], 1)
b1 = D["b1_0"]
fb = replace(C0, b=(0.0, 0.05))
face_b1 = b1["h"].spline("f1")(6.0)[0]
three = "fd15_3pt_direct_value"
state10 = dict(S3["look"])
alpha_bad = {c: np.abs(M.cod_residuals(PRINTED[c], (1.0, 4.35))) for c in (1, 4)}
BREAKS = {
    "b1 = 0 in the finite volumes only": g_surface(FS, face_b1),
    "b1 = 0 in the closed form only": g_surface(M.uniform_film(fb, 6.0)[0], F1),
    "alpha2 = 4.35 instead of 4.57 in the COD balance": dict(
        c2_columns=sum(int((v <= CV["tab_cod_rounding_allowance"]).sum()) for v in alpha_bad.values()), c2_max_residual=max(v.max() for v in alpha_bad.values())),
    "k1 = 0.09 1/d": g_table(D["k1_009"]),
    "Y1 = 0.42": g_table(D["Y1_042"]),
    "K_O = 0.2 g/m3": {**g_table(D["Ko_02"]), **g_nodes(D["Ko_02"]["look1"]["J"][0], JP["fd15_5pt_even_slope"], JP["fd15_5pt_twice_slope"],
                                                        U1["fd15_5pt_even_slope"], U4["fd15_5pt_twice_value"])},
    "diffusivities of water in the film": g_table(D["D_water"]),
    "upwind face values in the finite volumes only": dict(
        c1_gap=np.abs(UP["look1"]["f1"][0] - FS).max(), c18_order_min=SPACE["upwind"]["orders"].min(), c18_order_max=SPACE["upwind"]["orders"].max(),
        c20_gap1=M.gap_to_check(UP["T1"], REF, 1), c20_gap4=M.gap_to_check(UP["T4"], REF, 4)),
    "implicit Euler instead of BDF2": dict(c19_order_min=OT[1].min(), c19_order_max=OT[1].max()),
    "score row: three-point formulas on the 15 nodes": g_nodes(T["look1"]["J"][0], JP[three], JP["fd15_3pt_twice_value"], U1[three], U4[three]),
    "score row: a five-point value in place of the converged flux": dict(c4_converged_off=abs(JP["fd15_5pt_even_slope"] - 2.412)),
    "lambda = 700 1/(m d)": {**g_shear10(D["lam_700"]["look"]["J"]), **g_peak(D["lam_700_peak"])},
    "thickness read at 8 d instead of 10 d": dict(c6_excess=S3["L8"] / SS["look"]["L"] - 1),
    "steady film with lambda = 800": dict(c6_L_ss_off_um=abs(UM * D["lam_800"]["look"]["L"] - 500), c6_L_ss_um=UM * D["lam_800"]["look"]["L"]),
    "10-day state taken for the steady state": {**g_steady(state10, state10["S0"], state10["f0"][0, :2].min()), **g_fine(_s_fine["look"]["J"]),
                                                "c9_inerts_ss": 100 * state10["f0"][0, 2]},
    "film seeded without autotrophs": dict(c8_fmin=D["no_autotrophs"]["f0"][0, :2].min()),
    "k1 = k2 = 0.05 1/d in the sheared film": g_support(D["k_005"]["film"].p, D["k_005"]["look"], M.support_rates(D["k_005"]["film"], D["k_005"]["u"]),
                                                       D["k_005_settle"]),
    "lambda = 1500, film at the end of the march to 3000 d": dict(c8_eq33=D["steady_try"][1500.0][3000.0]["start"]),
    "steady film with lambda = 900": dict(c9_support_d=1 / D["lam_900"]["mo"][0]),
    "distribution compared at the surface only": dict(c10_margin=MIS_SURF - np.abs(J10 / JS - 1).max()),
    "diffusivities ten times larger": g_phase(D["D_x10"]),
    "bulk oxygen 5 instead of 8 g/m3": g_layer(D["O2_5"]),
    "score row: printed f2 alone instead of the turnover": {"c12_printed_peak_um": float(P5[int(np.argmax(PRINTED[1][2]))]), **g_bracket(PRINTED[1][2])},
    "b1 = 0 in the march and in the wave": g_rate(b1["uL"], b1["U"]),
    "autotrophs kept in the film after 20 d": g_removed(LATE_C),
    "sensitivity: long march on 56 cells with evenly spaced faces": g_grid(D["late_even"]),
    "sensitivity: implicit Euler in the two ammonium step runs": dict(c5_err_step=ammonium_errors(D["ammonium_euler"], D["ammonium_euler"])[0]),
    "sensitivity: upwind face values in the two ammonium grid runs": dict(c5_err_grid=ammonium_errors(D["ammonium_upwind"], D["ammonium_upwind"])[1]),
    "sensitivity: van Leer fluxes in the same long march": dict(c23_central_stop_d=D["central_vanleer"]),
    "autotrophs seeded at a negative fraction": dict(c21_fmin=smallest_fraction(D["negative_seed"])),
    "bulk oxygen 5 g/m3 in a 15-node run": g_node_peaks([D["nodes_O2_5"]]),
    "K_S1 = 4.9 in the wave only": g_approach(M.terminal_wave(replace(C0, Ks=(4.9, 1.0)))["U"]),
    "organics kept in the water after 6 d": g_removal(D["kept"], J6),
    "feed 0.4 instead of 0.5 m3/d in the balance for Fig. 8": {k: v for k, v in g_uptake(0.4, _h5).items() if k != "c22_uptake_model"},
    "Q = 1 m3/d": g_share(D["Q_1"]["share"]),
    "no sublayer": g_share(D["no_film"]["share"]),
    "start from 10 um": dict(c16_worst_mm=np.abs(D["L0_10um"]).max()),
    "sublayer 100 um in case 5": {"c16_case5_least_mm": float(np.min(M.fig6_deviation(FIG6[FIG6.t_d >= 3], 5, D["Ll_100"]["h"].thickness()))),
                                  **g_fig8(D["Ll_100"]["h"]), "c22_uptake_model": g_uptake(M.CASE5.Q, D["Ll_100"]["h"])["c22_uptake_model"]},
    "storage of substrate 100 times larger": dict(c17_quasi=abs(QX)),
    "inactivated biomass that forms no inerts": dict(c21_sum=D["no_inerts"]["sumf"]),
}
claims.define_rows(list(BREAKS))
HIT = {}
for row, vals in BREAKS.items():
    HIT[row] = [(k, float(v), claims.breaks(row, k, int(v) if k in ("c1_rounds", "c2_columns", "c15_rounded") else float(v))) for k, v in vals.items()]
COST["break table"] = time.time() - _s
print(f"{'injected defect or competing reading':<64} {'failed':>6}  examples (claim: value with the defect)")
for row, vals in HIT.items():
    f_ = [(k, v) for k, v, c in vals if c]
    ex_ = "; ".join(f"{k}: {v:.4g}" for k, v in f_[:3])
    loose = any(abs(v) < 1e-12 or k in ("c23_central_stop_d", "c13_excess_150") for k, v in f_)   # round-off or solver tolerance shows in the digits
    print(f"{row:<64} {len(f_):3d}/{len(vals):<2d}  " + (f"(here {ex_})" if loose else ex_))
_caught = {k for vals in HIT.values() for k, _, c in vals if c}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(BREAKS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in COST.items()) + ")")

# %% [markdown]
# **What the page does not claim.** Agreement with any measurement, or that a real biofilm behaves like this. That the authors made
# an error in the model or the program. Which formula their program used. A cause for the remaining deviations of cases 1, 4 and 5. That the
# steady film is unique. That van Leer fluxes are worse in general.

# %% [markdown]
# ## What pymrm adds
#
# The paper already solved this model. pymrm supplies the operators on the $\zeta$ grid, the van Leer flux with its
# derivatives, one state for the profiles and the global unknowns, `newton`, and the checks. It has no moving-boundary tool
# and no time integrator: the moving-grid terms, the hand-written Jacobian and the BDF2 march in `model.py` are the page's own. So are
# the closed forms, the terminal wave (`scipy.integrate.solve_bvp`) and the 15-node readings. What the page adds to the paper is
# the converged numbers behind Table VI, the terminal rate, and, for the steady sheared film,
# the closed form of its support condition, its slowest time constant and the march towards it.

# %% [markdown]
# ## Reuse
#
# - **Another film:** change `Params` (kinetics, diffusivities, bulk, start) and call `grow(params, t_end)`. It returns the film, the final
#   state and the history; `film.profile(u)` and `film.look(u)` read them.
# - **More species or substrates:** the counts (two growing species and inerts, three substrates) are
#   written into `model.py`; extend `Params`, the `BlockLayout` shapes, `growth`, `rhs` and the read-outs, with the
#   derivatives, and run `check_jacobian` before anything else.
# - **Detachment:** `Params.lam` is the shear law of Eq. 34. For a sloughing pulse, stop the march at both ends of the pulse; an
#   adaptive integrator can step over it.
# - **Steady film for another shear coefficient:** `film.steady(u)` raises an error when the rate of a species present in the first cell at the
#   support is not near the mean rate (Eq. 33), so start it from more than one state of `relax`. The cell below tries two coefficients.
# - **Long times:** use `scheme="vanleer"` and faces crowded towards the surface, as in `late_growth`.
# - **Do not read a thickness that has settled as a film that has settled.** Compare the volume fractions at two times. At the support
#   the net growth rate of every species present must equal the mean rate (Eq. 33); that the rates equal each other is not enough (R5).
# - **Related pages:** `J4.8` (activated sludge, the same kind of kinetics in tanks), `J4.1` and `J4.3` (growth kinetics in mixed tanks), `J3.18` (a
#   growing layer with one diffusing substance and no competing solids).

# %%
TRY = D["steady_try"]
print("lambda, 1/(m d); start: relax to, d; result of film.steady: autotrophs and inerts at the support, or the error")
for lam_, runs_ in TRY.items():
    for t1_, q in runs_.items():
        err_ = q.get("error", "")
        if err_ and "rejected" not in err_:  # which solver message appears depends on round-off
            err_ = "no steady film: the solver stops (here " + err_.replace("(", "").replace(")", "") + ")"
        print(f"  {lam_:5.0f}  {t1_:5.0f}   " + (err_ if err_ else f"{q['f'][1]:.3f}, {q['f'][2]:.3f}; meets Eq. 33 within {100 * q['misfit']:.1f} % of the mean rate"))
assert all("error" in q[3000.0] and q[3000.0]["start"] > M.EQ33_MAX and any("error" not in r for r in q.values()) for q in TRY.values())
say("At both coefficients the march to 3000 d ends on a film that `steady` rejects, while at least one earlier state leads to a film that passes. "
    "Where `steady` raises, start it from another state of `relax`. Do not take the end of the march instead: at 3000 d it fails the same check "
    "(<<a:.2f>> and <<b:.2f>> times the mean rate). Why the march moves away from the film with both species at the support is not established.",
    a=TRY[1500.0][3000.0]["start"], b=TRY[1300.0][3000.0]["start"])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

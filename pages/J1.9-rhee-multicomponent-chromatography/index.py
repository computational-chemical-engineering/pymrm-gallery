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
# title: "Rhee, Aris and Amundson (1970): equilibrium theory of multicomponent chromatography"
# description: "By the wave formulas of Rhee, Aris and Amundson for an ideal column at local equilibrium, their three-solute pulse is completely separated at a dimensionless column length of 4.616; the paper says that 'about 4.7' is needed, and 4.616 rounded up to the next tenth is also 4.7. The paper maps the concentrations onto characteristic parameters omega (it remarks that the map corresponds to Helfferich's h-transformation) and builds the solutions from shocks and centred simple waves. A conservative finite-volume march, with the separation located from the exact wave states, gives the same length to within 3e-3."
# categories: [sec:J, struct:S5, tier:T0, data:tier2, phase:liquid-solid]
# date: 2026-12-08
# ---
#
# # Rhee, Aris and Amundson (1970): equilibrium theory of multicomponent chromatography
#
# **Catalog ID:** `J1.9` · **Structures:** `S5` (a hyperbolic conservation system, convection only, sharp fronts) · **Tier:** T0
#
# **By the wave formulas of Rhee, Aris and Amundson (1970) for an ideal column at local equilibrium, their three-solute pulse is completely separated at a dimensionless column length of 4.616,
# where the paper says that "about 4.7" is needed, which equals 4.616 rounded up to the next tenth.**
# The pulse (their Example 5) is fed to a clean bed for a dimensionless time of 3, which is the sample volume divided by the volume of a bed of unit length, and is then eluted with pure solvent; the solutes follow
# a competitive Langmuir isotherm, without dispersion or a mass-transfer rate. The paper maps the concentrations onto the roots $\omega$ of one equation, which it calls generalized characteristic parameters
# (it remarks that this map "corresponds to the $h$-transformation of Helfferich (1968)", p. 428), builds the solutions from shocks and centred simple waves, and gives closed forms for the interactions of waves.
# A conservative finite-volume march of the same balance, with the separation located from the exact wave states and extrapolated to zero cell size, differs from that length by at most 3e-3. The paper does not say how 4.7 was obtained.
#
# The page also tests the printed tables of $\omega$ and the figure labels against the paper's formulas (R1) and measures the convergence orders of the march on shocks and on centred waves (R2).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.9-rhee-multicomponent-chromatography"  # equals the page directory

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
# Imports. pymrm contributes the face values and boundary handling of the march (construct_convflux_upwind, interp_cntr_to_stagg_tvd with minmod,
# construct_div, construct_grad for a break row) and the helpers observed_orders and find_roots. The closed forms are in closed_form.py (NumPy and SciPy),
# the march in model.py, the studies in studies.py.
import multiprocessing as mp
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
import pymrm
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import closed_form as cf
import model as M
import studies as S

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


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
# **The paper read.** H.-K. Rhee, R. Aris and N. R. Amundson, *On the theory of multicomponent chromatography*, Phil. Trans. R. Soc. Lond. A **267**, 419-455 (1970), doi 10.1098/rsta.1970.0050, was read from the
# page images at 300 ppi: sections 1 to 5 and 7 to 10 (Eqs 1.1 to 5.7, 7.1 to 7.9 and 9.1 to 9.25) and section 11 for heat effects only, Examples 1 to 5 with Figs. 6, 8, 16 and 17. The approach of the paper is stated for Riemann problems (p. 421), but sections 8 and 9
# classify the interactions of waves and give closed forms for them, and section 10 works the three-solute pulse of Example 5 (pp. 449-453): the paper is not restricted to constant boundary data. D. M. Ruthven, *Principles of Adsorption and Adsorption Processes*
# (Wiley, 1984), section 8.4 only (Eqs 8.11, 8.13, 8.15, pp. 227-228), is the second printed route for **one solute**: that section gives no shock-path or decay formula for a finite pulse and no worked numerical example of equilibrium theory, and its chapter 9 was not consulted.
#
# **What the paper prints and the page tests.** The equations (the balance 1.1, the roots 3.13 and the inverse map 3.19, the characteristic direction 4.2, the jump 5.2, the constant states 7.4 and 7.5, the wave rules 7.6 to 7.8, absorption 9.8, transmission 9.21 to 9.24); the
# tables of $\omega$ of Examples 1 to 5 (pp. 438-440, 452); the labels of Figs. 6, 8 and 16; and the sentence on p. 453 about "about 4.7". The paper presents the solutions "in the form of graphs with little further discussion" (p. 438) and
# gives no independent numerical solve of Eq 1.1 for comparison and no experimental data for these examples. The paper does not say how 4.7 was obtained and the page does not guess.
#
# **What is not consulted.** Helfferich (1967, Ind. Engng Chem. Fund. 6, 362; 1968, Adv. Chem. Ser. no. 79) and Rhee (1968, Ph.D. thesis, University of Minnesota), as listed in the paper's references, are not on disk. The name $h$-transformation and its credit to Helfferich are taken from the paper (pp. 420 and 428); a footnote on p. 420 says that the present work "had been completed when we learned of Helfferich's discussions, but little overlap is observed"; nothing on this page is taken from these texts themselves.
#
# **What the page chooses** (each choice is labelled CHOSEN where it is made): Example 5 as the test condition (the paper's own), the column lengths of the finite-volume runs, the grids, the time step, the minmod limiter and the time integrator, the metrics (time-averaged L1, a half-height front locator, a spline window for the separation point, Richardson with first-order extrapolation), and every defect of the break table.

# %% [markdown]
# ## The published model
#
# For $M$ solutes in a fixed bed with void fraction $\epsilon$, plug flow and local equilibrium (assumptions 1 to 5 of p. 420: no dispersion, constant flow rate, isothermal), with $x = z/Z$ and $\tau = \epsilon u t/Z$ (Eqs 1.4, 1.5):
#
# $$\frac{\partial c_i}{\partial x} + \frac{\partial f_i}{\partial \tau} = 0,\qquad f_i = \epsilon c_i + (1-\epsilon) n_i,\qquad n_i = \frac{N K_i c_i}{1 + \sum_j K_j c_j}\qquad (1.1, 1.2, 2.1)$$
#
# With $\phi_i = K_i c_i$ and $D = 1 + \sum_j \phi_j$ (Eqs 3.1, 3.2). The characteristic parameters $\omega_{(k)}$ are the $M$ roots of the polynomial obtained by clearing denominators in $\sum_i K_i n_i/(N K_i - \omega) = 1$ (3.13), ordered $0 \le \omega_{(1)} \le N K_1 \le \omega_{(2)} \le \dots \le N K_{M-1} \le \omega_{(M)} \le N K_M$ (3.14, corrected: see M1),
# and the inverse map is $\phi_i = (N K_i/\omega_{(i)} - 1)\prod_{j\ne i}(N K_i/\omega_{(j)} - 1)/(K_i/K_j - 1)$ (3.19). A characteristic has $\sigma_{(k)} = d\tau/dx = \epsilon + (1-\epsilon)\omega_{(k)}/D = \epsilon + (1-\epsilon)\Lambda_{(k)}/D^2$ with $\Lambda_{(k)} = \omega_{(k)} D$ (4.1, 4.2, 3.17).
# A shock has $\sigma^s = [f_i]/[c_i]$ (5.2), $D$ falling from left to right across it (Theorem 5.1, p. 431). The constant state after $k$ waves is the vertex $(\omega^e_{(1)},\dots,\omega^e_{(k)},\omega^i_{(k+1)},\dots,\omega^i_{(M)})$ (7.1), also given by the recurrence (7.5).
# A $(k)$-wave is a centred simple wave where $\omega^e_{(k)} > \omega^i_{(k)}$ (7.6) and a shock where $\omega^e_{(k)} < \omega^i_{(k)}$, with $\sigma^s_{(k)} = \epsilon + (1-\epsilon)\omega^i_{(k)}/D^{(k)}$ (7.8). The interactions used by Example 5 (p. 450) are
# the absorption of a centred $(k)$-wave by a $(k)$-shock, $x^s = x^s_0\bigl((1 - D^r/D^*)/(1 - D^r/D)\bigr)^2$ (9.8), and the transmission of a centred $(k)$-wave through an $(m)$-shock, $m > k$,
# $x^s = x^s_0\bigl(\tfrac{D}{D^I}\tfrac{D^I - \Lambda^l_{(k)}/\omega^*_{(m)}}{D - \Lambda^l_{(k)}/\omega^*_{(m)}}\bigr)^2$ (9.21), with the transmitted slope (9.23) and state $\phi^r_i = \phi^l_i (1 - N K_i/\omega^*_{(m)})/(1 - N K_i/\omega_{(m)*})$ (9.24);
# $\omega^*_{(m)}$ is the higher root (right of the shock) and $\omega_{(m)*}$ the lower (left). Eq 9.22 is the non-centred form that gives the separation of $A_1$ from $A_2$.
#
# **Misprints and the page's reading** (as printed, corrected, evidence):
#
# - **M1** (3.14) prints $N K_{M-1} \ge \omega_{(M)}$ (p. 427). The ordering needs $N K_{M-1} \le \omega_{(M)} \le N K_M$ (3.21 on p. 428 prints it so); Example 4 prints $\omega^e_{(4)}$ = 15.434 > $N K_3$ = 12.5.
# - **M2** (7.7), $\phi_m = \phi^{(k)}_m - J^{(k)}_m (D - D^{(k)})$ (p. 437), has the wrong sign: (3.10), (5.5) and (7.2) give "+". With "+" the fan state equals (3.19) at $\omega_{(k)} = \Lambda/D$; with the printed "-" it misses it (the break table shows the size).
#   $J^{(k)}_m$ is taken on the initial side of the wave (it is invariant along $\Gamma^{(k)}$); on the entry side it is 0/0 for $m = k$ when $\omega^e_{(k)} = N K_k$.
# - **M3** the three cases of section 7(c) are numbered (i), (i), (ii) (pp. 436-437): a simple wave, a shock and an absent wave are three distinct cases.
# - **M4** (9.4) has an unbalanced parenthesis (p. 444); (9.17) prints the same expression as $(\sigma^s_{(m)} - \sigma^l_{(k)})\,dx^s/dD$.
#
# **Symbols to code.** $\epsilon$ `EPS`, $N$ `NCAP`, $K_i$ `K`, $\omega$ `omega`, $D$ `D`, $\sigma$ `sigma_of`, $\Lambda$ `A`; $c^i$, $c^e$ initial and entry concentrations; the conserved variable of the march is $f$, its flux in $x$ is $c$.

# %% [markdown]
# ## Parameters and assumptions
#
# $\epsilon$ = 0.4 and $N$ = 1.0 mol per litre of adsorbent are common to all examples (p. 438); $K$ in L/mol and $c$ in mol/L of fluid; the feed of Example 5 is 0.05 mol/L of each solute for $0 < \tau < \tau_0$ = 3.0 (p. 452). The paper gives no dimensional column length $Z$ for the examples; the reported positions and times are dimensionless.
# Assumptions are the paper's (no dispersion, no rate, local equilibrium, isothermal, constant flow). **CHOSEN** and listed with their reasons where they are used: the finite-volume grids, $\Delta\tau = 0.9\,\epsilon h$ (a printed inequality (4.3) bounds the speeds by $1/\epsilon$), minmod with SSP-RK2, the metrics.

# %%
EPS, NCAP = cf.EPS, cf.NCAP        # p. 438
K_EX = M.K_EX                      # K_1, K_2, K_3 of Examples 2, 3 and 5 (L/mol)
TAU0 = cf.TAU0                     # pulse length of Example 5 (p. 452)
say("Parameters: $\\epsilon$ = <<e:g>>, $N$ = <<n:g>>, $K$ = <<k0:g>>, <<k1:g>>, <<k2:g>> L/mol, $c^e$ = <<ce:g>> mol/L each, $\\tau_0$ = <<t0:g>>.",
    e=EPS, n=NCAP, k0=K_EX[0], k1=K_EX[1], k2=K_EX[2], ce=S.FEED, t0=TAU0)
SIG_MIN = cf.Riemann("ex3").fans[0][2]       # sigma of the fastest characteristic (head of the (1)-wave of Example 3)
say("At the head of the first fan of Example 3, the characteristic Courant number $0.9\\,\\epsilon/\\sigma_{(1)}$ is <<cfl:.4f>>, well below 1.", cfl=0.9 * EPS / SIG_MIN)

# %% [markdown]
# ## The data
#
# `rhee1970-examples.csv` and `rhee1970-fig-labels.csv` hold **printed numbers typed from the 300 ppi page images** (strings as printed, each with its journal page and a sidecar): the tables of Examples 1 to 5 and the labels printed on Figs. 6, 8 and 16.
# **Nothing is digitised**: no line, point or position is read from a figure, so there is no overlay of the page's curves on the paper's figures. `check_values.csv` holds independent check values from a second route written before the page
# (companion-matrix roots against brentq, the recurrence against the inverse map, the Rankine-Hugoniot relation as an ODE against the closed shock paths, an ODE in $\omega_1$ against Eq 9.22, quadrature of the exact profile, a plain NumPy explicit march). The page's functions must reproduce every row before the first claim is registered.

# %%
print(cite_data(load_meta("rhee1970-examples.csv", page=PAGE)))
TABLE = load_data("rhee1970-examples.csv", page=PAGE, dtype=str)
LABELS = load_data("rhee1970-fig-labels.csv", page=PAGE, dtype=str)
EX = cf.examples_from_table(TABLE)
PRINTED = dict(zip(LABELS["label_id"], LABELS["printed"]))
CV = load_data("check_values.csv", page=PAGE)
print(f"{len(TABLE)} table rows, {len(LABELS)} figure labels, {len(CV)} check values")

# %% [markdown]
# ## PyMRM implementation
#
# **The model.** The balance is a hyperbolic conservation system with no dispersion, so the page marches it explicitly in the conserved total concentration $f$ (per bed volume), whose time derivative is minus the divergence of the flux $c$.
# `model.Chromatogram` assembles, once, `construct_convflux_upwind` (the inlet value $c^e(\tau)$ enters through `shapes_d`, so the operator is constant; the outlet is `{"outflow": True}`) and `construct_div` (plane geometry, `nu = 0`). The minmod scheme adds the correction
# of `interp_cntr_to_stagg_tvd` with `minmod` (SSP-RK2, inlet value at each stage time). Each cell then recovers $c$ from $f$ by the **exact monotone inversion** $f \to c$ (a scalar convex Newton iteration for $D$ per cell, in NumPy): the conservative step uses $f(c^{k+1}) - f(c^k)$ for the accumulation; a direct explicit update of $c$ with $f'(c)\,dc/d\tau$ loses discrete conservation (that is a break row). Time step $\Delta\tau = 0.9\,\epsilon h$ (CHOSEN, with a Courant number well below 1 for the exact states: printed below). There is no `newton` and no `NumJac`: an explicit step is the right tool here.
#
# **CHOSEN, with its reason:** the minmod face values are computed on the grid extended by one **ghost cell** that holds the inlet value, so that the first interior face is limited with a full cell spacing, as every other face on the uniform grid is. Without it
# `interp_cntr_to_stagg_tvd` takes the inlet face value as the upwind-upwind neighbour of that face and the scheme differs at that one face from the classic minmod form; the break table has the row, and the check-value rows of the minmod march (rtol 1e-8) measure the effect.

# %%
def fv_rows():
    """The finite-volume rows of the check table: Example 2 at n = 100 on L = 3 to tau = 3, upwind and minmod."""
    rows = {}
    for sch in ("upwind", "minmod"):
        ch = M.Chromatogram(100, 3.0, scheme=sch)
        c = ch.run(S.cin_const(S.FEEDV), S.ZERO, [3.0])[3.0]
        for j in (24, 30, 41):
            for m in range(3):
                if c[j, m] > 1e-4:
                    rows[f"V_ex2_{sch}_n100_tau3_cell{j}_c{m + 1}"] = c[j, m]
        rows[f"V_ex2_{sch}_n100_tau3_f_total"] = ch.inventory().sum()
    return rows


CHECK_ROWS = cf.check_rows(EX, PRINTED, fv_rows())
CHECK_DEV = assert_check_values(CHECK_ROWS, page=PAGE)
print(f"all {len(CHECK_DEV)} check values reproduced; worst relative deviation {max(abs(v) for v in CHECK_DEV.values()):.1e}")

# %% [markdown]
# ## Results
#
# The functions of `studies.py` are the studies of the page. Each takes the defect of its break-table row as an argument, so that a claim and its row call the same function. The studies are independent; they run here in worker processes (every study, the baselines and every row of the break table)
# and nothing is cached. A study that raises comes back as text and is listed apart.

# %%
def job(fn, **kw):
    return (fn, kw)


EXK = dict(ex=EX, printed=PRINTED)
CHECK_V = {k_: float(v_) for k_, v_ in CV.set_index("name")["value"].items() if k_.startswith("V_")}
BASE = {
    "r2": job(S.f_r2), "r3": job(S.f_r3), "v4": job(S.f_v4),
    "r1": job(S.f_r1, **EXK), "r2x": job(S.f_r2x), "r3c": job(S.f_r3c), "v5": job(S.f_v5, check=CHECK_V),
}
DEFECTS = [
    ("minmod inlet face limited without the ghost cell", [job(S.f_v5, check=CHECK_V, ghost=False)]),
    ("N = 1.01 in the roots of Eq 3.13 and the states", [job(S.f_r1, N=1.01, **EXK)]),
    ("omega^e and omega^i exchanged in the recurrence (7.5)", [job(S.f_r1, recurrence_swap=True, **EXK)]),
    ("omega_(m)* in place of omega*_(m) in (9.16), (9.21) to (9.24)", [job(S.f_r1, transmission_omega="lower", **EXK), job(S.f_r3c, transmission_omega="lower")]),
    ("entropy rule reversed in (7.6) and (7.8)", [job(S.f_r1, entropy="reversed", **EXK)]),
    ("omega^i/D^r in place of omega^i/D^(k) in the jump (7.8)", [job(S.f_r2x, jump="swapped")]),
    ("Eq 7.7 with its printed sign", [job(S.f_r2x, fan_sign=-1)]),
    ("Eq 8.15 without the factor (1 - eps)", [job(S.f_r2x, ruthven_voidage=False)]),
    ("pulse length tau0 = 3.06", [job(S.f_r3c, tau0=3.06)]),
    ("pulse length tau0 = 3.6", [job(S.f_r3c, tau0=3.6)]),
    ("extra diffusive flux D = 0.01 h^(1/2)", [job(S.f_r2, extra_diffusion=0.01), job(S.f_r3, extra_diffusion=0.01)]),
    ("minmod in the upwind slot", [job(S.f_r2, slots=("up",), schemes={"up": "minmod"}), job(S.f_r3, slots=("up",), schemes={"up": "minmod"})]),
    ("Example 3 with minmod, Example 2 with upwind", [job(S.f_r2, slots=("up",), scheme_ex3="minmod")]),
    ("L1 over cells 0.1 from every wave edge only", [job(S.f_r2, slots=("mm",), window="smooth")]),
    ("N = 1.05 in the march only (R2, V4)", [job(S.f_r2, ncap=1.05), job(S.f_v4, ncap=1.05)]),
    ("N = 0.995 in the march only (R3)", [job(S.f_r3, ncap=0.995)]),
    ("march in c with f'(c) dc/dtau (not conservative)", [job(S.f_r2, slots=("up",), conservative=False), job(S.f_r3, slots=("up",), conservative=False), job(S.f_v4, slots=("up",), conservative=False)]),
]
ALL = [("base", k, v) for k, v in BASE.items()]
ALL += [("row", r, p) for r, parts in DEFECTS for p in parts]
HEAVY = {S.f_r2: 3, S.f_r3: 2, S.f_v4: 2}
order = sorted(range(len(ALL)), key=lambda i: -HEAVY.get(ALL[i][2][0], 0))
T_B = time.time()
workers = max(1, min(len(ALL), os.cpu_count() or 1, 8))
with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
    futs = {i: pool.submit(S.call_safe, ALL[i][2][0], ALL[i][2][1]) for i in order}
    DONE = {i: f.result() for i, f in futs.items()}
WALL_BATCH = time.time() - T_B
print(f"{len(ALL)} studies run in worker processes (here {workers} workers, {WALL_BATCH:.0f} s wall, {sum(d[2] for d in DONE.values()):.0f} s of study time)")
R = {(g, k): DONE[i][1] for i, (g, k, _) in enumerate(ALL) if g != "row" and DONE[i][0] == "ok"}
F_R1, F_R2X, F_R3C = R[("base", "r1")], R[("base", "r2x")], R[("base", "r3c")]
F_R2, F_R3, F_V4, F_V5 = R[("base", "r2")], R[("base", "r3")], R[("base", "v4")], R[("base", "v5")]
TIMES = {}
for i, (g, k, p) in enumerate(ALL):
    TIMES[(g, k)] = TIMES.get((g, k), 0.0) + DONE[i][2]

# %% [markdown]
# ### R1. The map onto $\omega$ against the printed tables and figure labels
#
# Roots of Eq 3.13 are computed from the printed concentrations of Examples 1 to 5 (the printed $c^i$ and $c^e$ are the inputs) and compared with the printed $\omega$ in half-units of the last printed digit (a computed value is within a printed entry when the distance is at most one half-unit).
# Individual roots with $\omega_{(k)} = N K_k$ are excluded from the count.

# %%
rows = cf.omega_table(EX)
df = pd.DataFrame(rows, columns=["example", "side", "m", "printed", "computed", "half-units"])
df["computed"] = df["computed"].map(lambda v: f"{v:.5f}")
df["half-units"] = df["half-units"].map(lambda v: f"{v:.2f}")
print(df.to_string(index=False))
miss = F_R1["_misses"]
say("**Roots.** <<w:d>> of <<t:d>> non-trivial printed $\\omega$ are within half a unit of the roots of (3.13) from the printed concentrations. The <<nm:d>> that are not are all initial-state roots $\\omega^i$ of Examples 1 and 4: "
    "<<ml:s>> (example, solute, printed, computed, half-units). Mapped back by (3.19), the printed $\\omega^i$ of those two examples give concentrations that round to the printed $c^i$ for <<br:d>> of <<bt:d>> entries; "
    "this is consistent with the printed $\\omega^i$ having been computed from unrounded concentrations, which the paper does not say, and the page uses the printed $c^i$ as its inputs. "
    "The two root finders (companion matrix and `find_roots` per bracket of (3.14)) differ by at most <<rg:.0e>> (here).",
    w=F_R1["r1_omega_within"], t=F_R1["r1_omega_total"], nm=len(miss), br=F_R1["r1_back_rounds"], bt=F_R1["r1_back_total"],
    ml="; ".join(f"Ex {a}{b}{c}: {d}, {e:.4f}, {f:.1f}" for a, b, c, d, e, f in miss), rg=F_R1["r1_omega_root_gap"])

# %%
c1, c2 = F_R1["_hu_c"], F_R1["_hu_w"]
lab = cf.r1_fig16(PRINTED)
dl = pd.DataFrame({"label": lab["ids"], "printed": [PRINTED[i] for i in lab["ids"]], "computed": [f"{v:.4f}" for v in lab["values"]], "half-units": [f"{h:.2f}" for h in lab["half_units"]]})
print(dl.to_string(index=False))
wt = cf.r1_wave_types(EX)
say("**Constant states and labels.** The plateau states of Example 1 from (3.19) and from the recurrence (7.5) differ by at most <<sg:.0e>> (here). The four plateau labels of Figs. 6 and 8 that are concentrations of a computed state "
    "(0.9, 0.53, 0.0145, 0.077) are within half a unit for <<c:d>> of 4 under the printed concentrations (by 7.5) and <<w:d>> of 4 under the printed $\\omega$ (by 3.19 at the printed vertex). "
    "**Fig. 16 (p. 451).** For the transmitted labels checked across $S^{(3)}$ and $S^{(2)}$, (3.19) and (9.24) agree to <<fg:.0e>> (here). "
    "Including the two plateau labels, <<n:d>> of <<t:d>> checked labels are within half a unit and all <<n25:d>> within 2.5 half-units (the largest distance is <<mx:.2f>> half-units). "
    "**Wave types.** The rule (7.6) and (7.8) reproduces <<wa:d>> of <<wt:d>> printed waves of Examples 1 to 4 (shock S or simple wave C: Example 1 S C C, Example 2 S S S, Example 3 C C C, Example 4 C S C S, from the text of pp. 438-440 and Figs. 5, 6 and 8).",
    sg=F_R1["r1_states_gap"], c=F_R1["r1_fig68_c"], w=F_R1["r1_fig68_omega"], fg=F_R1["r1_fig16_gap"], n=F_R1["r1_fig16_within"], t=F_R1["r1_fig16_total"],
    n25=F_R1["r1_fig16_within_25"], mx=F_R1["r1_fig16_max_half_units"], wa=F_R1["r1_wave_types"], wt=F_R1["r1_wave_total"])

# %% [markdown]
# ### R2. Front sharpening: Examples 2 and 3
#
# Example 2 saturates a clean bed with the feed: three shocks. Example 3 elutes the saturated bed with pure solvent: three centred simple waves. Both are exact from the wave rules ($\sigma^s$ by 7.8 and by 5.2; fan edges by 7.6; mid-fan states by 3.19 and by 7.7 with "+"); the midpoint of the single-solute $A_3$ fan is also checked with Ruthven's Eq 8.15, with $\xi/\tau$ mapped to Rhee's variables.
# **The finite-volume march** solves Eq 1.1 on $L$ = 3 to $\tau$ = 3 with $n = 100\cdot 2^k$ cells, $k$ = 0 to 5, for upwind and minmod. **CHOSEN metric:** the L1 distance of the cell values to cell averages of the exact profile (8-point Gauss-Legendre quadrature per smooth piece, split at the exact wave edges), summed over species and averaged over nine snapshots in $[2, 3]$
# (the time average reduces the sensitivity to the sub-cell phase of a shock); orders come from **successive differences** (a fine solution restricted by cell pairs), never from the exact solution. **Theory, stated in the plan after a planning run on these ladders:** a self-sharpening shock keeps a fixed width in cells, so it contributes $O(h)$ to the L1 error of the two schemes here; a centred fan starts from a jump that the first step smears over a cell,
# and that $O(h)$ offset is expected to be carried along the characteristics, so an order above 1 is not expected on it (minmod is not expected to give 2); first-order upwind also smooths the fan corners and the early narrow fan, which slows its approach to 1 (whether an $h\log(1/h)$ law would explain the measured fan orders is compared below).

# %%
def ladder_table(res, key):
    L = res["_ladders"]
    out = []
    for (slot, wt), r in L.items():
        out.append([f"{S.SLOTS[slot]} {wt}s" if wt == "shock" else f"{S.SLOTS[slot]} fans"] + [f"{o:.3f}" for o in r["orders"]])
    return pd.DataFrame(out, columns=["ladder"] + [f"pair {i + 1}" for i in range(len(next(iter(L.values()))["orders"]))])


print(ladder_table(F_R2, "r2").to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for slot, mk in (("up", "o-"), ("mm", "s-")):
    for wt, col in (("shock", "C0"), ("fan", "C1")):
        r = F_R2["_ladders"][(slot, wt)]
        h = 3.0 / np.array(r["ns"][:-1])
        ax[0].loglog(h, r["diffs"], mk, color=col, label=f"{S.SLOTS[slot]}, {wt}s")
        ax[1].semilogx(np.sqrt(h[:-1] * h[1:]), r["orders"], mk, color=col)
ax[0].set_xlabel("h"); ax[0].set_ylabel("successive L1 difference"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("h (geometric mean of the pair)"); ax[1].set_ylabel("observed order"); ax[1].set_ylim(0.4, 1.2)
fig.tight_layout(); plt.show()

# %%
xe = np.linspace(0.01, 3.0, 1500)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, kind, wt, ttl in ((ax[0], "ex2", "shock", "Example 2: three shocks"), (ax[1], "ex3", "fan", "Example 3: three centred waves")):
    Rm = cf.Riemann(kind)
    ce = Rm.state(3.0 / xe)
    xc, cm = F_R2["_ladders"][("mm", wt)]["profile"]
    xu, cu = F_R2["_ladders"][("up", wt)]["profile"]
    for i in range(3):
        a.plot(xe, ce[:, i], "k-", lw=0.8, label="exact" if i == 0 else None)
        a.plot(xc, cm[:, i], "C0.", ms=1.5, label="minmod" if i == 0 else None)
        a.plot(xu, cu[:, i], "C3.", ms=1.5, label="upwind" if i == 0 else None)
    a.set_title(ttl); a.set_xlabel("x"); a.legend(fontsize=8)
ax[0].set_ylabel("c (mol/L), solutes 1, 2, 3")
fig.tight_layout(); plt.show()
say("The finest successive-difference orders are upwind shocks <<us:.3f>>, upwind fans <<uf:.3f>>, minmod shocks <<ms:.3f>>, minmod fans <<mf:.3f>>; their last difference compares n = <<n:d>> against <<n2:d>> cells. The upwind fan order is below the upwind shock order at <<nb:d>> of <<np:d>> level pairs. Successive differences of the model error magnitudes $h\\log(1/h)$ give orders <<hl:s>> on this ladder; the measured orders from differences of the upwind fan solutions are lower at <<nh:d>> of <<np:d>> pairs (a miss, recorded). Against the exact solution the finest L1 error is within <<g1:.2f>> to <<g2:.2f>> times the last successive difference for the four ladders, and it falls at every level (non-decreasing steps: <<nd:d>>). "
    "The windows were fixed in the plan, after a planning run on these ladders and before the page was built, and are applied per scheme and wave type; a miss is recorded, never re-windowed.",
    n=F_R2["_ladders"][("up", "shock")]["ns"][-2], n2=F_R2["_ladders"][("up", "shock")]["ns"][-1],
    us=F_R2["r2_up_shock_order"], uf=F_R2["r2_up_fan_order"], ms=F_R2["r2_mm_shock_order"], mf=F_R2["r2_mm_fan_order"],
    nb=F_R2["_up_pairs"] - F_R2["r2_up_fan_not_below_shock"], np=F_R2["_up_pairs"], nbad=F_R2["r2_up_fan_not_below_shock"],
    g1=min(F_R2[f"r2_{s}_{w}_gap_ratio"] for s in ("up", "mm") for w in ("shock", "fan")), g2=max(F_R2[f"r2_{s}_{w}_gap_ratio"] for s in ("up", "mm") for w in ("shock", "fan")),
    nd=F_R2["r2_gap_nondecreasing"], hl=", ".join(f"{o:.3f}" for o in F_R2["_hlog_orders"]), nh=F_R2["r2_up_fan_below_hlog"])

# %% [markdown]
# ### R3. Example 5: where the three solutes separate
#
# The feed of Example 2 acts for $0 < \tau < \tau_0$ = 3 and is then replaced by pure solvent: Example 5 "corresponds to the superposition and interaction of examples 2 and 3" (p. 452). The $S^{(3)}$ front, the path of the shock that carries $A_3$, is closed form in six segments:
# a straight $(3)$-shock (7.8); the transmission of the centred $(1)$-wave through it (9.21 with $k$ = 1, $m$ = 3, ending at $\tau_\alpha$, where $A_1$ leaves the $A_3$ region); a straight segment; the transmission of the $(2)$-wave (9.21 with $k$ = 2, $m$ = 3, "with $k = 2$ and $m = 3$", p. 450), ending at the point where the tail of the $(2)$-wave meets $S^{(3)}$,
# $(x_\gamma, \tau_\gamma)$: the paper says "the complete separation of three solutes, $A_1$, $A_2$ and $A_3$, is accomplished at $\tau = \tau_\gamma$" (p. 450); a straight segment; and the absorption of the centred $(3)$-wave (9.8), which never ends (a shock can never disappear, p. 444). The separation of $A_1$ from $A_2$, at $(x_\beta, \tau_\beta)$, is the non-centred transmission (9.22).
# The functions cross-check the separation events with a Rankine-Hugoniot ODE (the left state read off the centred fan) and an ODE in $\omega_1$ (for 9.22), and check the $A_3$ inventory by quadrature of the exact profile. Positions and times scale with $\tau_0$ (the solution is self-similar).

# %%
E5 = cf.Example5()
say("**Message.** By the paper's own transmission formula (9.21), applied as the paper says (k = 2, m = 3, p. 450), the three solutes of Example 5 separate at **$x_\\gamma$ = <<xg:.3f>> ($\\tau_\\gamma$ = <<tg:.2f>>)**, which is <<d:.4f>> below the 4.7 quoted on p. 453 (<<hu:.2f>> half-units of the printed 4.7). "
    "The closed form and the ODE route agree to <<gg:.0e>> (here). Also $x_\\alpha$ = <<xa:.4f>> ($\\tau_\\alpha$ = <<ta:.3f>>) and $x_\\beta$ = <<xb:.4f>> ($\\tau_\\beta$ = <<tb:.3f>>). The paper says \"By $\\tau$ = 10, $A_1$ has been separated from $A_2$ and $A_3$\" (p. 453): $\\tau_\\alpha$ and $\\tau_\\beta$ are both below 10 (the smaller margin is <<mc:.3f>>), "
    "and $x_\\beta < x_\\gamma$, so the separation of $A_2$ from $A_3$ is the last event. Because the solution is self-similar, $x_\\gamma$ = <<kk:.5f>> $\\tau_0$ and the sample-to-bed volume ratio $\\tau_0/x_\\gamma$ is <<sb:.3f>>; the paper prints 3/4.7 = <<sp:.3f>>. "
    "The page reports a difference from the printed 4.7 and its size; the paper does not say how 4.7 was obtained "
    "(it prints the equations of the curved shock lines, (9.8), (9.9), (9.21) and (9.22), pp. 444 and 447, and assigns them to the shocks on pp. 449 to 451, but does not say how Fig. 16 was drawn). It is a length that \"is needed\": $x_\\gamma$ rounded up to the next tenth is also <<ru:.1f>>, so the difference by itself does not show an error.",
    xg=F_R3C["r3_x_gamma"], tg=F_R3C["r3_tau_gamma"], d=abs(F_R3C["r3_x_gamma_minus_printed"]), hu=cf.half_units(F_R3C["r3_x_gamma"], "4.7"), gg=F_R3C["r3_gap_gamma"],
    xa=F_R3C["r3_x_alpha"], ta=F_R3C["r3_tau_alpha"], xb=F_R3C["r3_x_beta"], tb=F_R3C["r3_tau_beta"], mc=F_R3C["r3_verdict_c_margin"], kk=F_R3C["r3_x_gamma_per_tau0"], sb=F_R3C["r3_sample_to_bed"], sp=TAU0 / float(cf.PRINTED_LENGTH), ru=F_R3C["r3_x_gamma_rounded_up"])

# %% [markdown]
# **The finite-volume check.** The conservative march of (1.1) on $L$ = 6 to $\tau$ = 30 with $n = 200\cdot 2^k$ cells, $k$ = 0 to 3, upwind and minmod, uses no wave theory to advance the solution. **CHOSEN post-processing**, fixed in the plan (it uses the exact wave states to locate the separation): the front of $A_3$ at $\tau$ = 10 and at $\tau$ = 27, 27.5, ..., 30 is the last
# downward crossing of half the exact left state of $c_3$ (closed form), linear between cell centres; the separation time is the single root returned by `find_roots` for the difference between the cubic spline through the seven front positions and the exact tail of the $(2)$-wave, $x = (\tau - \tau_0)/\sigma$, over $\tau \in [27, 30]$; Richardson extrapolation uses first order on the two finest levels.
# The L1 distance of $c_3$ at $\tau$ = 10 to the exact profile has successive-difference orders as in R2.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
tt = np.linspace(0.05, 36.0, 700)
ax[0].plot([E5.front(t) for t in tt], tt, "k-", lw=1.8, label="$S^{(3)}$, closed forms (9.21), (9.8)")
for k, (A, Dh, Dt, ls) in enumerate(((E5.A1, E5.DE, E5.DA2A3, "C0"), (E5.A2, E5.DA2A3, E5.DA3, "C1"), (E5.A3, E5.DA3, 1.0, "C2"))):
    for s in (float(cf.sigma_of(A, Dh)), float(cf.sigma_of(A, Dt))):
        try:
            tc = cf.one_root(lambda t: E5.front(t) - (t - TAU0) / s, TAU0 + 1e-3, 95.0, "ray meets S(3)")
        except RuntimeError:
            continue
        ax[0].plot([0, (tc - TAU0) / s], [TAU0, tc], color=ls, lw=0.7, label=f"fan of $A_{k + 1}$: head and tail" if s == float(cf.sigma_of(A, Dh)) else None)
for r_, mk in ((F_R3["_ladders"]["up"], "C3^"), (F_R3["_ladders"]["mm"], "C4v")):
    pts = r_["front_pts"]
    ax[0].plot(list(pts.values()), list(pts.keys()), mk, ms=5, label=f"finite volumes, n = {r_['ns'][-1]}, {'upwind' if mk == 'C3^' else 'minmod'}")
ax[0].plot([E5.xa, E5.x2, E5.xg], [E5.ta, E5.t2, E5.tg], "ko", ms=4)
ax[0].annotate("$\\gamma$", (E5.xg, E5.tg), textcoords="offset points", xytext=(6, -10))
be_ = E5.beta()
ax[0].plot([be_["x_a"]], [be_["t_a"]], "ks", ms=5); ax[0].annotate("$\\beta$", (be_["x_a"], be_["t_a"]), textcoords="offset points", xytext=(6, -10))
ax[0].plot([E5.xa], [E5.ta], "ko"); ax[0].annotate("$\\alpha$", (E5.xa, E5.ta), textcoords="offset points", xytext=(6, -10))
ax[0].axvline(4.7, color="gray", ls=":"); ax[0].text(4.72, 3, "printed 4.7", fontsize=8, color="gray")
ax[0].set_xlim(0, 6.2); ax[0].set_ylim(0, 36); ax[0].set_xlabel("x"); ax[0].set_ylabel("$\\tau$"); ax[0].legend(fontsize=7, loc="upper left")
ax[0].set_title("Example 5 redrawn from closed forms (not digitised)")
for slot, mk in (("up", "o-"), ("mm", "s-")):
    r_ = F_R3["_ladders"][slot]
    ax[1].plot(1.0 / np.array(r_["ns"]), r_["seps"], mk, label=S.SLOTS[slot])
ax[1].axhline(E5.xg, color="k", ls="--", label="$x_\\gamma$ by (9.21)"); ax[1].axhline(4.7, color="gray", ls=":", label="printed 4.7")
ax[1].set_xlabel("1/n"); ax[1].set_ylabel("separation point x"); ax[1].legend(fontsize=8); ax[1].set_title("separation point by the march")
fig.tight_layout(); plt.show()
LU, LM = F_R3["_ladders"]["up"], F_R3["_ladders"]["mm"]
say("Separation point by the march at n = 200, 400, 800, 1600: upwind <<u:s>> (orders <<uo:s>>), minmod <<m:s>> (orders <<mo:s>>); the minmod orders carry no claim, because the half-height locator has a sub-cell phase. Richardson (first order): upwind <<ur:.4f>>, minmod <<mr:.4f>>, "
    "that is <<ug:.1e>> and <<mg:.1e>> from $x_\\gamma$ = <<xg:.4f>>, and <<ud:.3f>> and <<md:.3f>> from the printed 4.7. "
    "**A3 at $\\tau$ = 10:** successive-difference orders upwind <<au:s>>, minmod <<am:s>>.",
    u=", ".join(f"{v:.4f}" for v in LU["seps"]), uo=", ".join(f"{v:.2f}" for v in LU["sep_orders"]), m=", ".join(f"{v:.4f}" for v in LM["seps"]), mo=", ".join(f"{v:.2f}" for v in LM["sep_orders"]),
    ur=LU["sep_richardson"], mr=LM["sep_richardson"], ug=F_R3["r3_up_sep_gap"], mg=F_R3["r3_mm_sep_gap"], xg=E5.xg, ud=F_R3["r3_up_sep_dist47"], md=F_R3["r3_mm_sep_dist47"],
    au=", ".join(f"{v:.3f}" for v in LU["l1_orders"]), am=", ".join(f"{v:.3f}" for v in LM["l1_orders"]))

# %% [markdown]
# ## Validation
#
# **V1** selected results of the closed forms are checked by second routes (R1 to R3: the gaps are printed above and registered as claims). **V2** conservation, the round-off companion: per species, inventory change minus inflow plus outflow integral (accumulated with the stage weights of the scheme), divided by $c^e \tau_0$, at every level and snapshot; and the inversion residual
# $\max|f(c(f)) - f|/\max f$. The finest successive L1 differences are compared with the round-off companion. **V3** the exact inventory of $A_3$ at $\tau$ = 10: the quadrature of the exact $A_3$ state agrees with $c^e\tau_0$ to the round-off level printed below (a weak-solution check of the closed-form front).
# **V4** absorption: $L$ = 16, $\tau$ = 90, $n$ = 400, 800, 1600: the front of the absorbed shock by the march against the closed form (9.8). **V5** the check values (119 rows, including the V rows of the march) are reproduced before the first claim.

# %%
say("**V2.** The largest inventory residual is <<c2:.1e>> (R2 ladders) and <<c3:.1e>> (R3 ladders) of $c^e\\tau_0$ (here); the largest inversion residual is <<i:.1e>> (here); the ratios of the smallest finest-grid successive L1 difference to the largest pulse-normalized inventory residual are about <<r2:.1e>> and <<r3:.1e>> (R2 and R3). "
    "**V3.** The exact $A_3$ inventory at $\\tau$ = 10 agrees with $c^e\\tau_0$ to a relative <<iv:.1e>> (here). **V4.** The front at $\\tau$ = 90 by the closed form is <<ex:.5f>>; Richardson extrapolation (first order) from the two finest levels gives <<up:.5f>> (upwind) and <<mm:.5f>> (minmod), within <<gu:.1e>> and <<gm:.1e>> of it. "
    "**V5.** All <<n:d>> check values are reproduced, the worst relative deviation is <<w:.1e>> (here).",
    c2=F_R2["r2_conservation"], c3=F_R3["r3_conservation"], i=max(F_R2["r2_inversion_residual"], F_R3["r3_inversion_residual"]), r2=F_R2["r2_resolution_over_roundoff"], r3=F_R3["r3_resolution_over_roundoff"],
    iv=F_R3C["r3_a3_inventory_gap"], ex=F_V4["_ladders"]["up"]["exact"], up=F_V4["_ladders"]["up"]["richardson"], mm=F_V4["_ladders"]["mm"]["richardson"], gu=F_V4["v4_up_front_gap"], gm=F_V4["v4_mm_front_gap"],
    n=len(CHECK_DEV), w=max(abs(v) for v in CHECK_DEV.values()))

# %%
# Every claim, with a break-table row that moves it. The functions above take the defect as an argument.
M0 = {}
for d_ in (F_R1, F_R2X, F_R3C, F_R2, F_R3, F_V4, F_V5):
    M0.update({k_: v_ for k_, v_ in d_.items() if not k_.startswith("_")})
M0["check_values_worst_gap"] = float(max(abs(v) for v in CHECK_DEV.values()))
M0["check_values_rows"] = len(CHECK_DEV)
STRUCT = {
    "check_values_worst_gap": "assert_check_values raises before any claim when a row misses its rtol (1e-11 to 1e-8), so a defect in a function stops the page instead of moving this number",
    "check_values_rows": "the number of rows of data/check_values.csv",
    "r1_omega_total": "the number of non-trivial printed omega of Examples 1 to 5",
    "r1_omega_distinct_total": "the number of distinct (K set, state, solute) non-trivial printed omega: Examples 2, 3 and 5 print the same state and roots; no argument of the page changes this count",
    "r1_back_total": "the number of printed omega^i of Examples 1 and 4 that are mapped back",
    "r1_fig16_total": "the number of Fig. 16 labels the page compares",
    "r1_wave_total": "the number of printed waves of Examples 1 to 4",
    "r1_omega_root_gap": "both root finders solve the same polynomial; no argument of the page changes one of them alone",
    "r3_x_gamma_minus_x_beta": "both events scale with tau0 and no row changes their order",
    "r2_inversion_residual": "the Newton iteration of the f to c inversion runs to round-off whatever the scheme",
    "r3_inversion_residual": "the Newton iteration of the f to c inversion runs to round-off whatever the scheme",
}
STRUCT_BOUND = {"check_values_worst_gap": (None, 1e-8), "r1_omega_root_gap": (None, 1e-12), "r3_x_gamma_minus_x_beta": (0.0, None),
                "r2_inversion_residual": (None, 1e-13), "r3_inversion_residual": (None, 1e-13)}
BOUNDS = {
    "r1_states_gap": (None, 1e-12, "tolerance", "(3.19) and (7.5) on the plateaus of Example 1 within 1e-12 relative"),
    "r1_fig16_gap": (None, 1e-11, "tolerance", "(3.19) at the transmitted omega and (9.24) within 1e-11 relative"),
    "r2_shock_gap": (None, 1e-12, "tolerance", "(7.8) and (5.2) within 1e-12 relative"),
    "r2_fan_gap": (None, 1e-11, "tolerance", "(3.19) and (7.7) with + within 1e-11 relative"),
    "r2_ruthven_gap": (None, 1e-12, "tolerance", "Ruthven (8.15) and (3.19) within 1e-12 relative"),
    "r3_gap_gamma": (None, 1e-10, "tolerance", "(9.21) and the Rankine-Hugoniot ODE within 1e-10 relative"),
    "r3_gap_alpha": (None, 1e-10, "tolerance", "(9.21) and the Rankine-Hugoniot ODE within 1e-10 relative"),
    "r3_gap_beta": (None, 1e-8, "tolerance", "(9.22) and the ODE in omega_1 within 1e-8 relative"),
    "r3_a3_inventory_gap": (None, 1e-11, "tolerance", "quadrature of the exact A3 profile equals c^e tau0 within 1e-11 relative"),
    "r3_verdict_a_margin": (0.03, None, "chosen", "x_gamma lies outside 4.7 plus or minus 0.05 (the rounding half-width of 4.7) by at least 0.03"),
    "r3_verdict_c_margin": (1.0, None, "chosen", "tau_alpha and tau_beta lie at least 1 below the printed 10"),
    "r2_up_shock_order": (0.85, 1.10, "theory", "first-order upwind on shocks: finest-pair order in [0.85, 1.10], window fixed in the plan"),
    "r2_up_fan_order": (0.60, 0.90, "chosen", "first-order upwind on fans: finest-pair order in [0.60, 0.90]"),
    "r2_mm_shock_order": (0.90, 1.10, "theory", "minmod on shocks: finest-pair order in [0.90, 1.10]"),
    "r2_mm_fan_order": (0.90, 1.10, "theory", "minmod on fans: finest-pair order in [0.90, 1.10]"),
    "r2_conservation": (None, 1e-12, "identity", "the inventory residual of a conservative scheme is round-off"),
    "r3_conservation": (None, 1e-12, "identity", "the inventory residual of a conservative scheme is round-off"),
    "r2_resolution_over_roundoff": (1e8, None, "theory", "the finest successive difference at least 1e8 times the round-off companion"),
    "r3_resolution_over_roundoff": (1e8, None, "theory", "the finest successive difference at least 1e8 times the round-off companion"),
    "r3_up_sep_gap": (None, 3e-3, "chosen", "verdict (b): the Richardson separation point within 3e-3 of x_gamma"),
    "r3_mm_sep_gap": (None, 3e-3, "chosen", "verdict (b): the Richardson separation point within 3e-3 of x_gamma"),
    "r3_up_sep_dist47": (0.08, None, "chosen", "verdict (b): at least 0.08 from the printed 4.7"),
    "r3_mm_sep_dist47": (0.08, None, "chosen", "verdict (b): at least 0.08 from the printed 4.7"),
    "r3_up_sep_order_min": (0.85, 1.15, "theory", "upwind separation-point orders in [0.85, 1.15] at both pairs"),
    "r3_up_sep_order_max": (0.85, 1.15, "theory", "upwind separation-point orders in [0.85, 1.15] at both pairs"),
    "r3_up_a3_order": (0.55, 0.95, "chosen", "upwind A3 L1 order at tau = 10, finest pair, in [0.55, 0.95]"),
    "r3_mm_a3_order": (0.85, 1.15, "theory", "minmod A3 L1 order at tau = 10, finest pair, in [0.85, 1.15]"),
    "v5_check_gap": (None, 1e-8, "tolerance", "the cell values of Example 2 at n = 100 within 1e-8 relative of the check values (upwind and minmod with the inlet ghost cell)"),
    "v4_up_front_gap": (None, 1e-2, "chosen", "the Richardson front within 1e-2 of the closed form (9.8)"),
    "v4_mm_front_gap": (None, 1e-2, "chosen", "the Richardson front within 1e-2 of the closed form (9.8)"),
}
for _s in ("up", "mm"):
    for _w in ("shock", "fan"):
        BOUNDS[f"r2_{_s}_{_w}_gap_ratio"] = (None, 4.0, "chosen", "the finest L1 error against the exact solution at most 4 times the last successive difference")
MIN_MARGIN = {"r1_omega_within": 0.05, "r1_omega_distinct_within": 0.05, "r1_back_rounds": 0.05, "r1_fig68_c": 0.05, "r1_fig68_omega": 0.05, "r1_fig16_within": 0.01, "r1_fig16_within_25": 0.05,
              "r3_verdict_a": 0.03, "r3_verdict_c": 0.1}
VALUE_RTOL = {"r1_fig16_max_half_units": 1e-4, "r3_x_gamma_minus_printed": 1e-5}


def register(M0):
    n = 0
    for name, v in M0.items():
        if name.endswith("__margin"):
            continue
        if name in STRUCT:
            if isinstance(v, (float, np.floating)):
                lo, hi = STRUCT_BOUND[name]
                claims.bound(name, v, min=lo, max=hi, basis="identity", structural=True, note=STRUCT[name])
            else:
                claims.exact(name, v, structural=True, note=STRUCT[name])
        elif name in BOUNDS:
            lo, hi, basis, note = BOUNDS[name]
            claims.bound(name, v, min=lo, max=hi, basis=basis, note=note)
        elif name + "__margin" in M0:
            claims.exact(name, v, margin=M0[name + "__margin"], min_margin=MIN_MARGIN.get(name, 1e-3))
        elif isinstance(v, (bool, int, np.integer)):
            claims.exact(name, v)
        else:
            claims.value(name, v, rtol=VALUE_RTOL.get(name, 1e-6))
        n += 1
    return n


print(f"{register(M0)} claims registered; page computations so far (here {time.time() - T_START:.0f} s)")

# %% [markdown]
# ### Break table
#
# Each claim above is registered with the check that decides it. The table injects one defect per row through an argument of the same function the claim uses (never by editing a result) and records the value of every claim the row moves; a row that leaves no finite value for a claim catches nothing, so a study that raises is listed apart.
# The finite-volume rows run the **same ladders as the claims** (an order window applies to the finest pair, so a shortened ladder would be judged against another pair); the values they give are printed beside the baseline below. A study that raises (a defect that leaves no separation root in the window) is listed separately and contributes no values; the successful studies of the same row can still catch claims.
# The claims marked structural are the page's own counts and root-finder gaps, the inversion residuals, the order of $x_\beta$ and $x_\gamma$ and the check-value gap, which is asserted before the claims.

# %%
claims.define_rows([r_ for r_, _ in DEFECTS])
ROW_RES, CRASH = {}, {}
for i, (g, k, p) in enumerate(ALL):
    if g != "row":
        continue
    st, res, _sec = DONE[i]
    if st == "ok":
        ROW_RES.setdefault(k, {}).update({a: b for a, b in res.items() if not a.startswith("_")})
    else:
        CRASH.setdefault(k, []).append(res)
BREAK = []
for row, _parts in DEFECTS:
    Mb = ROW_RES.get(row, {})
    for name in list(claims.metrics):
        if claims.metrics[name].get("structural") or name not in Mb:
            continue
        x_ = Mb[name]
        if x_ is None or (isinstance(x_, (float, np.floating)) and not np.isfinite(x_)):
            continue
        BREAK.append((row, name, claims.breaks(row, name, x_)))
    if not any(r_ == row for r_, _, _ in BREAK):
        claims.breaks(row, next(iter(claims.metrics)), float("nan"))

# %%
by_row = {}
for r_, m_, c_ in BREAK:
    by_row.setdefault(r_, []).append(c_)
print(f"{'injected defect':<64} {'recorded':>8} {'failed':>7}")
for r_, _ in DEFECTS:
    print(f"{r_[:64]:<64} {len(by_row.get(r_, [])):8d} {sum(by_row.get(r_, [])):7d}")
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

# %%
# For every finite-volume claim: the baseline and the value under each row that fails it.
fv_names = [k_ for k_ in M0 if k_.startswith(("r2_", "r3_up", "r3_mm", "r3_cons", "r3_res", "v4_")) and k_ in claims.metrics and not claims.metrics[k_].get("structural")]
print(f"{'claim':<32} {'baseline':>10}  rows that fail it (value)")
for k_ in fv_names:
    hit = [(rr, ROW_RES[rr][k_]) for rr, mm, cc in BREAK if mm == k_ and cc]
    print(f"{k_:<32} {M0[k_]:10.4g}  " + "; ".join(f"{rr[:24]}: {v:.3g}" for rr, v in hit[:3]))

# %% [markdown]
# ## What the numbers say

# %%
say("**By the paper's own transmission formula (9.21), applied as p. 450 says (k = 2, m = 3), Example 5 separates at $x_\\gamma$ = <<xg:.3f>> ($\\tau_\\gamma$ = <<tg:.2f>>), where the paper says that \"about 4.7\" is needed; $x_\\gamma$ rounded up to the next tenth is also <<ru:.1f>>, so the difference by itself does not show an error.** "
    "The conservative finite-volume march of (1.1) advances the solution without wave theory and locates separation with the exact wave states; the Richardson extrapolates of its separation point are within <<gu:.1e>> (upwind) and <<gm:.1e>> (minmod) of $x_\\gamma$ and at least <<d:.3f>> from 4.7. "
    "Verdict (a): $|x_\\gamma - 4.7|$ = <<xd:.4f>> exceeds the nearest-tenth rounding half-width of 0.05 by <<ma:.4f>>, with $x_\\gamma$ checked by a closed form and a numerical Rankine-Hugoniot ODE solve. "
    "Verdict (b): the first-order Richardson extrapolates of the finite-volume separation point are within 3e-3 of $x_\\gamma$ for both schemes and at least 0.08 from 4.7. "
    "Verdict (c): $x_\\beta < x_\\gamma$ (by <<xb:.3f>>) and $\\tau_\\alpha$, $\\tau_\\beta$ are below 10 (margin <<mc:.3f>>). "
    "The roots from (3.13) match <<w:d>> of <<wt:d>> non-trivial printed $\\omega$ within half a printed unit (the <<nm:d>> misses are the $\\omega^i$ of Examples 1 and 4). Of the Fig. 16 labels checked, <<fl:d>> of <<ft:d>> are within half a unit and all are within 2.5 half-units. The wave rules reproduce <<wv:d>> of <<wvt:d>> printed wave types. "
    "The finite-volume L1 orders (finest pair) are close to 1 and none is a second-order result: upwind <<us:.2f>> on shocks and <<uf:.2f>> on fans (slower, as the qualitative argument above expects); minmod <<ms:.2f>> and <<mf:.2f>>.",
    xg=F_R3C["r3_x_gamma"], tg=F_R3C["r3_tau_gamma"], gu=F_R3["r3_up_sep_gap"], gm=F_R3["r3_mm_sep_gap"], d=min(F_R3["r3_up_sep_dist47"], F_R3["r3_mm_sep_dist47"]),
    ru=F_R3C["r3_x_gamma_rounded_up"], xd=abs(F_R3C["r3_x_gamma_minus_printed"]), ma=F_R3C["r3_verdict_a_margin"], mc=F_R3C["r3_verdict_c_margin"], xb=F_R3C["r3_x_gamma_minus_x_beta"],
    w=F_R1["r1_omega_within"], wt=F_R1["r1_omega_total"], nm=F_R1["r1_omega_total"] - F_R1["r1_omega_within"], fl=F_R1["r1_fig16_within"], ft=F_R1["r1_fig16_total"], wv=F_R1["r1_wave_types"], wvt=F_R1["r1_wave_total"],
    us=F_R2["r2_up_shock_order"], uf=F_R2["r2_up_fan_order"], ms=F_R2["r2_mm_shock_order"], mf=F_R2["r2_mm_fan_order"])

# %%
_rmm = ROW_RES["minmod in the upwind slot"]
say("The break table fails the separation-point order claims of the upwind slot only in the row that runs minmod in that slot. Its separation orders are <<lo:.3f>> and <<hi:.2f>>, and the half-height locator can be sensitive to sub-cell phase. The baseline minmod separation orders are reported without a claim.",
    lo=_rmm["r3_up_sep_order_min"], hi=_rmm["r3_up_sep_order_max"])

# %% [markdown]
# **What the page does not claim.** That the authors erred in how they got 4.7 (the paper does not say how it was obtained; the page reports the difference and its size). That the printed $c^i$ of Examples 1 and 4 are rounded (the page says "consistent with"). Anything about experiments (the paper reports no experimental data for the examples) or mass-transfer rates (page `J1.5` owns finite-rate fronts).
# Anything about the positions of lines in Figs. 16 or 17 (nothing is digitised). Anything from Helfferich (1967, 1968), Rhee (1968) or Ruthven's chapter 9 (not consulted). A decay law for the absorbed shock as the paper's (the paper describes continuous decay without disappearance during absorption and gives the shock path in (9.8), which the page uses as printed). That pymrm adds capability. A second-order result for any scheme on these solutions.
# The minmod separation-point orders carry no claim (the locator has a sub-cell phase).

# %% [markdown]
# ## What pymrm adds
#
# **pymrm adds the face values and boundary handling of the march, and the helpers for orders and roots; it adds no capability beyond NumPy and SciPy here.** `construct_convflux_upwind` (inlet value through `shapes_d`, `{"outflow": True}` outlet), `interp_cntr_to_stagg_tvd` with `minmod`, `construct_div`
# and (for a break row) `construct_grad` assemble the explicit march; `checks.find_roots` locates roots inside the omega brackets, the separation point and the intersections of rays with the shock and `checks.observed_orders` gives the separation-point orders. The SSP-RK2 integrator and the f to c inversion are NumPy. There is no `newton` and no `NumJac`: for this dispersion-free hyperbolic system
# the characteristic speed bound $1/\epsilon$ from (4.3) gives a characteristic Courant number below 0.9 for $\Delta\tau = 0.9\,\epsilon h$. The exact theory needs no pymrm at all.

# %% [markdown]
# ## Reuse
#
# `closed_form.Langmuir` gives the roots, the inverse map and the states for positive, strictly increasing $K_i$ and positive $N$; `Example5(tau0)` scales the Example 5 paths with the pulse length; `model.Chromatogram(n, L, K, scheme)` marches a compatible competitive-Langmuir feed and `studies.riemann_ladder` measures orders for Examples 2 and 3; for another isotherm with an exact inversion, replace `f_of_c` and `c_of_f` (the march calls `c_of_f` in two ways: with `D0`, a warm start it may ignore, and `return_D=True` it expects a pair with $c$ in front; without these two it expects $c$ alone).
# A model of breakthrough with a finite rate, such as `J1.7`, can use the equilibrium front speed (the reciprocal of the dimensionless slope in (5.2), corresponding to Ruthven's single-solute (8.13) after rescaling) as a reference for finite-rate breakthrough. For the isothermal core of a cyclic process, the rules (7.6) to (7.9)
# cover a step with a constant feed into a uniform bed. They do not cover a step that starts from a bed profile, which is what an earlier step in general leaves behind (for stepwise constant data the paper adds the wave interactions of its sections 8 and 9). The map (3.13), (3.19) holds for every state, so also cell by cell in a profile.
# The f to c march can take such a step in the same flow direction: `run(cin, c, snaps)` accepts a profile `c` of shape `(n, M)`, such as the result of an earlier run, as well as one uniform state, and its time starts again at 0. Heat effects are in neither (section 11 of the paper, pp. 454-455, discusses them briefly). Related pages: `J1.1` (Langmuir isotherm), `J1.4` (mixture adsorption), `J1.5`, `J1.12`, `J1.13`.
#
# ## References
#
# Rhee, H.-K., Aris, R. and Amundson, N. R. (1970). *On the theory of multicomponent chromatography.* Phil. Trans. R. Soc. Lond. A **267**, 419-455, doi 10.1098/rsta.1970.0050. Read from the page images (sections 1 to 5 and 7 to 10, and section 11 for heat effects only).
#
# Ruthven, D. M. (1984). *Principles of Adsorption and Adsorption Processes.* Wiley, section 8.4 (Eqs 8.11, 8.13, 8.15), read as the second printed route for one solute.
#
# Helfferich, F. (1967), Ind. Engng Chem. Fund. 6, 362, and (1968), Adv. Chem. Ser. no. 79, 30, and Rhee, H. (1968), Ph.D. thesis, University of Minnesota, as listed in the paper's references; not on disk, not consulted.

# %%
# Prose literals of README.md and meta.yaml, each checked against its claim; then the claims report.
SAYS = {
    "r3_x_gamma": ["4.616"], "r3_tau_gamma": ["28.04"], "r3_x_gamma_minus_printed": ["-0.0838"], "r3_x_gamma_rounded_up": ["4.7"], "r3_verdict_a_margin": ["0.0338"], "r3_gap_gamma": ["at most 1e-10"],
    "r3_up_sep_gap": ["at most 3e-3"], "r3_mm_sep_gap": ["at most 3e-3"], "r3_up_sep_dist47": ["at least 0.08"], "r3_tau_alpha": ["6.152"], "r3_x_beta": ["2.402"], "r3_tau_beta": ["8.543"],
    "r3_x_gamma_per_tau0": ["1.539"], "r3_sample_to_bed": ["0.650"],
    "r1_omega_within": ["14"], "r1_omega_total": ["19"], "r1_omega_distinct_within": ["8"], "r1_omega_distinct_total": ["13"], "r1_back_rounds": ["5"], "r1_back_total": ["5"], "r1_fig16_within": ["10"], "r1_fig16_total": ["15"],
    "r1_fig16_within_25": ["15"], "r1_wave_types": ["13"], "r1_wave_total": ["13"],
    "r2_up_shock_order": ["0.97"], "r2_up_fan_order": ["0.71"], "r2_mm_shock_order": ["1.00"], "r2_mm_fan_order": ["1.03"], "r2_conservation": ["at most 1e-12"],
}
for _k, _lits in SAYS.items():
    for _lit in _lits:
        claims.says(_lit, _k)
TIMES_G = {}
for (g_, k_), s_ in TIMES.items():
    TIMES_G[k_ if g_ == "base" else f"{g_} {k_}"] = s_
print(f"run time (here {time.time() - T_START:.0f} s); batch wall (here {WALL_BATCH:.0f} s); study seconds: " + ", ".join(f"{k_} (here {v_:.0f} s)" for k_, v_ in TIMES_G.items()))
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

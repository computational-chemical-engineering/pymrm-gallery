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
# title: "Simulated against true moving bed: the cost of port switching, counted in tanks"
# description: "Mazzotti, Storti and Morbidelli (1997) design simulated moving beds as true moving beds. The page solves the switched ring of columns itself at cyclic steady state and counts how many mixed tanks per section a ring with one-tank port jumps needs for the same purities, for the paper's four printed runs and for one to five columns per section (runs 1 and 3 also with ten)."
# categories: [sec:I, struct:S4, struct:S5, struct:S7, tier:T1, data:tier2]
# date: 2026-12-22
# ---
#
# # Simulated against true moving bed: the cost of port switching, counted in tanks
#
# **Catalog ID:** `I1.10` · **Structures:** `S4`, `S5`, `S7` · **Tier:** T1
#
# A simulated moving bed separates two components in a ring of fixed columns whose ports jump one column per switch,
# imitating a solid that moves. **In a model of the four runs printed by Mazzotti, Storti and Morbidelli (1997), with
# three columns per section and 20 mixed tanks per column (CHOSEN: the paper prints no plate count), the jumps lower
# seven of the eight product purities as much as removing 13 to 19 % of the tanks would; the eighth, the
# raffinate of run 3, rises slightly.**
# The comparison is a ring whose ports jump one tank at a time, the finest motion that these tanks allow. With one
# column per section run 1 loses 60 to 62 % of its 60 tanks per section in this count, with five columns 6 %. For the
# same seven purities the count depends on what stands for the moving bed: against Fickian dispersion the loss is 11 to 16 %, while a cascade of
# equilibrium stages (page `J1.13`) needs 62 to 104 stages per section to match the 60 tanks.
#
# A tank is a perfectly mixed cell whose liquid is in equilibrium with its solid, and a column is a row of tanks; their
# number stands for the plate count. The share of its tanks that a unit keeps is the number of tanks per section with which
# the ring with one-tank port jumps gives the same purity, divided by the unit's own number; the loss is the rest. The
# change in purity points is printed beside it, but it depends on how strongly the purity still responds to the number of tanks; the share
# depends on that much less.
#
# The equilibrium theory of the paper is the moving bed without any mixing. What the four printed runs can and cannot
# say about it is a section of its own below. The triangle of complete separation itself is on page `J1.13`.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.10-simulated-moving-bed-port-switching"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_grad, construct_div, newton,
# checks.check_jacobian and checks.find_roots; here checks.observed_orders.
import time

import matplotlib.pyplot as plt
import numpy as np
from dataclasses import replace
from IPython.display import Markdown, display
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T0, TIMES = time.time(), {}
COLOR = {"1": "tab:blue", "2": "tab:orange", "3": "tab:green", "X": "tab:red"}
NAME = {0: "extract", 1: "raffinate"}


def say(text):
    """Prose whose numbers are written by code."""
    display(Markdown(text))


def timed(label, start):
    """Add the time since ``start`` to the runtime split."""
    TIMES[label] = TIMES.get(label, 0.0) + time.time() - start


# %% [markdown]
# ## Background
#
# Broughton and Gerhold (US Patent 2,985,589, 1961) keep the sorbent in place and move the inlets and outlets:
# "Although the solid sorbent remains in fixed position, a simulated countercurrent flow arrangement is thereby
# established" (col. 4). The patent prints two examples, neither with an isotherm, so they are not modelled here.
#
# Desorbent, extract, feed and raffinate ports divide the ring into four sections. The more adsorbed component A
# leaves with the extract, B with the raffinate. Mazzotti et al. replace the unit by a true countercurrent one
# (they write TCC; here: true moving bed, TMB): "Since the two unit configurations are equivalent, i.e. they achieve
# the same separation performances provided geometric and kinematic conversion rules are fulfilled, the simpler model
# of the equivalent TCC unit can be used" (p. 5). They subdivide the sections "in order to closely approximate the
# counter-current movement of the solid phase" (p. 4). Ruthven (1984, p. 400) writes of the commercial form:
# "Provided that the problems of flow distribution and backmixing can be overcome, which requires good engineering
# design of the injection and draw-off system, it is possible with sufficient sections in the column to obtain a close
# approximation to ideal countercurrent flow". These two passages give no number. For a periodic
# countercurrent adsorber (adsorption only, a regenerated bed always at hand) Ruthven does (p. 396): the adsorbent is used
# for about 33 % with one column, 78 % with two and about 85 % with six, and a true countercurrent system approaches 100 %
# when it is long enough. For simulated beds the question was studied before the 1997 paper: by their abstract, Hidajat, Ching
# and Ruthven (Chemical Engineering Science 41, 1986, 2953) compare steady counter-current profiles of fructose and glucose with
# 1, 2, 4 and 8 divisions per switch interval. Storti et al. (AIChE Journal 39, 1993, p. 472) refer to Ruthven and Ching (1989)
# for "an extensive review on the subject". The 1986 article (abstract only) and the review were not consulted, so the page
# claims no priority. It counts the cost in tanks for the runs below.
#
# The paper states the limits of its own model: equilibrium theory "assumes that the columns have infinite
# efficiency", and the switch time "can be chosen only on the base of a detailed model of the SMB unit which accounts
# for mass transport resistances and axial mixing" (p. 13).

# %% [markdown]
# ## The published model
#
# Conversion between the two units (Eqs. 1 to 3, p. 5), flow-rate ratio (Eq. 7, p. 6), purities (Eqs. 8 and 9, p. 7):
#
# $$V_j = S_j V, \qquad m_j = \frac{Q_j^{SMB}\,t^* - V\varepsilon^*}{V(1-\varepsilon^*)}, \qquad
# P_E = \frac{100\,c_A^E}{c_A^E + c_B^E}, \qquad P_R = \frac{100\,c_B^R}{c_A^R + c_B^R}$$
#
# Langmuir isotherm with an inert desorbent and a linear term (Eq. 16, p. 8, is the case $h=0$; Eq. 32, p. 10):
#
# $$n_i = h c_i + \frac{\gamma_i c_i}{1 + K_A c_A + K_B c_B}, \qquad \gamma_i = N_i K_i, \qquad m_j' = m_j - h$$
#
# Complete separation needs $m_1' > \gamma_A$ (Eq. 18), $m_4' < m_{4,max}$ (Eq. 20, with $m_2'$ and $m_3'$) and
# $(m_2', m_3')$ inside a triangle whose tip is the optimum (Eqs. 43 to 46, pp. 12 and 13); $m_j' = m_j$ when $h = 0$.
# With $\omega_G > \omega_F > 0$ the roots of Eq. 30 (p. 9),
#
# $$m_{2,opt} = \frac{\gamma_B\,\omega_G}{\gamma_A}, \qquad
# m_{3,opt} = \frac{\omega_G[\omega_F(\gamma_A-\gamma_B)+\gamma_B(\gamma_B-\omega_F)]}{\gamma_B(\gamma_A-\omega_F)}$$
#
# (plus $h$ for the second isotherm). The paper prints no model of the switched bed and no calculated purity outside the triangle.
#
# **The switched ring (the page's model).** Time $\theta$ is counted in switch periods and
# $\varphi_j = Q_j t^*/V = m_j(1-\varepsilon^*) + \varepsilon^*$, so $V$ and $t^*$ drop out. Tank $k$ of a column with $N_P$ tanks:
#
# $$\frac{d}{d\theta}\left[\varepsilon^* c_k + (1-\varepsilon^*)\,n(c_k)\right] = N_P\left(\varphi_{in} c_{k-1} - \varphi_{out} c_k\right)
# + N_P(\varphi_3-\varphi_2)\,c^F\ \text{(first tank of section 3 only)}$$
#
# The ring is closed, products leave with the concentration of the last tank before their port, and at $\theta = 1$ all ports move one
# column with the flow. At the cyclic steady state one march followed by one shift returns the same state.
#
# **The moving bed (the page's comparator).** In section $j$, with $P = S N_P$ tanks per section and $X$ from 0 to 1, the flux
#
# $$J_j = (1-\varepsilon^*)\,(m_j c - n) - \frac{\varphi_j}{2P}\frac{dc}{dX}$$
#
# is constant. It is Eq. 4 of the paper at steady state plus Fickian dispersion with the plate height of $P$ tanks to leading order.
#
# **The stage cascade (a second comparator, as on page `J1.13`).** Liquid and solid leave stage $k$ in equilibrium and move in opposite directions,
#
# $$m_{in}\,c_{k-1} + n(c_{k+1}) + (m_3 - m_2)\,c^F\ \text{(first stage of section 3 only)} = m_j\,c_k + n(c_k)$$
#
# where $m_{in}$ is the liquid ratio that arrives from the stage before; in the first stage of a section it is the smaller of the two sections' $m$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $S$, $N_P$, $P$ | columns per section, tanks per column, tanks per section | `S`, `NP`, `P` |
# | $m_j$, $\varphi_j$ | flow-rate ratio, fluid per switch over bed volume | `Case.m`, `Case.phi` |
# | $\varepsilon^*$ | total void fraction | `Case.eps` |
# | $\gamma_i$, $K_i$, $h$ | isotherm constants | `Case.g`, `Case.K`, `Case.h` |
# | $c_i^F$ | feed concentration of one component | `Case.cF` |

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | epoxide unit (p. 20) | EMD 53986 unit (p. 21) |
# |---|---|---|
# | isotherm | $N_A$ 165, $N_B$ 220 g/l, $K_A$ 0.0321, $K_B$ 0.0175 l/g, $h$ 0 | $h$ 3.96, $\gamma_A$ 15.96, $\gamma_B$ 7.07, $K_A$ 0.317, $K_B$ 0.140 l/g |
# | $\varepsilon^*$ | 0.67 | 0.358 |
# | layout | 12 ports, 3-3-3-3 | 12 ports, layout not printed |
#
# The feeds are racemates, $c_A^F = c_B^F = c_T^F/2$ ($c_T^F = c_A^F + c_B^F$, p. 10). Equations 49 and 50 (p. 21) print $c_A$ and $c_B$ on
# the left where Eq. 32 has $n_A$ and $n_B$; they are read as loadings.
#
# **CHOSEN by the page, because no source prints it:**
#
# - tanks in series for the columns, with 20 tanks per column as the standard case and 5 to 40 as the range, and 60 tanks per
#   section for the comparison of layouts; adsorption equilibrium in each tank;
# - 3-3-3-3 for run X (two other layouts are printed below);
# - the reference of the tank count: the ring whose ports jump one tank at a time. The Fickian moving bed and the stage cascade are
#   the alternatives, and the headline is repeated with them;
# - period means for the purities (the paper does not say how its products were sampled);
# - rounding intervals of half a unit of the last printed digit, 0.5 g/l for the feeds printed as 5 and 20;
# - the verdict windows. They were written down after exploratory runs of the same models, except the one for 15 tanks per column (claim C6), a
#   case that nobody had run.

# %% [markdown]
# ## The data
#
# Tables 1 and 2 of the paper as printed. The paper takes the runs from Küsters et al. (1995) and Charton and Nicoud (1995), which were
# not consulted. The paper prints the ratios $m_j$; the flow rates
# follow from them by Eq. 7 with the printed $V$ and $t^*$ of each unit (pp. 20 and 21). The check values come from separate codes.

# %%
_t1 = load_data("mazzotti-1997-table1.csv", page=PAGE, dtype=str).set_index("run")
_t2 = load_data("mazzotti-1997-table2.csv", page=PAGE, dtype=str).set_index("run")
RUNS = {}
for _t in (_t1, _t2):
    for _r in _t.index:
        _q = _t.loc[_r]
        RUNS[_r] = dict(cT=float(_q.cT), m=tuple(float(_q[f"m{j}"]) for j in (1, 2, 3, 4)), m_text=[_q[f"m{j}"] for j in (1, 2, 3, 4)],
                        P=(float(_q.PE.strip("~")), float(_q.PR.strip("~"))), P_text=(_q.PE, _q.PR))
for _r in "123":
    RUNS[_r].update(m1min=_t1.loc[_r, "m1_min"], m4max=_t1.loc[_r, "m4_max"])
CASE = {n: M.printed_case(RUNS, n) for n in M.RUNS}
for _f in ("mazzotti-1997-table1.csv", "mazzotti-1997-table2.csv"):
    print(cite_data(load_meta(_f, page=PAGE)))
print(_t1.to_string(), "\n\n", _t2.to_string(), sep="")

# %% [markdown]
# ## PyMRM implementation
#
# `SwitchedRing` holds the ring in the frame of the ports, shape `(tanks, 2)`. `construct_convflux_upwind` gives the face
# values: the outlet is `{"outflow": True}` and the inlet value enters through `shapes_d`, where the last tank is handed back in, which
# closes the ring. First-order upwinding is the physics of a mixed tank and not an approximation, so there is no grid error in space.
# `construct_div` makes the balances. The operator is assembled once per layout.
#
# - **Time:** two-stage SDIRK of order 2, with $\gamma = 1 - 1/\sqrt{2}$. `newton` solves each stage with the exact 2 by 2 isotherm blocks.
#   Steps per period times columns per section is 120 (at least 2 steps), and 240 for the case with 40 tanks per column and its reference.
# - **Cyclic steady state:** `newton` on "state minus shifted march", from the moving-bed profile, with the
#   sensitivity of the march as Jacobian. The sensitivity is taken from the same ring with fewer steps; the root does not depend on it.
# - **Moving bed:** `construct_grad` with the four node values as external unknowns (`shapes_d`), central face values, one sparse
#   `newton` system, continuation in $P$ from 1.
# - **Stage cascade:** the stage balances with the exact isotherm blocks, one sparse `newton` system from the moving-bed profile.
#
# Every solve is refused unless `newton` reports success and no concentration is negative.

# %%
_s = time.time()
LAB = M.Lab()
NPS = (5, 10, 15, 20)
for _n in M.RUNS:
    for _np in NPS:
        LAB.ring(CASE[_n], 3, _np)
timed("rings at 3-3-3-3", _s)
_s = time.time()


def eigenvalue(case):
    """Largest eigenvalue modulus of the switch map (20 tanks per column), extrapolated from 20 and 40 steps."""
    a, b = (M.SwitchedRing(case, 3, 20, nt).eigenvalue(LAB.ring(case, 3, 20, nt=nt)["c"]) for nt in (20, 40))
    return b + (b - a) / 3


RHO = {n: eigenvalue(CASE[n]) for n in M.RUNS}
# product extremes: 80 steps for run 3, where 40 steps leave the least B in the raffinate 2 % high
SERIES = {n: LAB.ring(CASE[n], 3, 20, nt=80 if n == "3" else 40) for n in M.RUNS}
timed("eigenvalues and extremes", _s)
_s = time.time()
LAB.ring(CASE["2"], 3, 40, nt=80)
timed("ring at 40 tanks per column", _s)
_s = time.time()
S_LADDER = (1, 2, 3, 5, 10, 15, 20, 30, 60)
for _n in "13":
    M.port_ladder(LAB, CASE[_n], S_LADDER)
for _n in "2X":
    M.port_ladder(LAB, CASE[_n], (1, 2, 5))
LONG = LAB.ring(CASE["1"], 1, 120, start=np.repeat(LAB.ring(CASE["1"], 1, 60)["c"], 2, axis=0))  # one column of 120 tanks per section
timed("columns per section", _s)


def check_table():
    """The page's value of every row of the check table."""
    out = {"m1min_epoxide": CASE["1"].g[0], "m4max_X": M.m4_max(CASE["X"]),
           "run2_min_feed_fraction_A": M.least_feed_share_of_A(*RUNS["2"]["P"]),
           "run2_min_feed_fraction_A_rounding": M.least_feed_share_of_A(RUNS["2"]["P"][0] - 0.05, RUNS["2"]["P"][1] + 0.05),
           "patent_bed_volume_in3": np.pi / 4 * 2.067**2 * 3.6 * 12}
    for j, v in enumerate(M.optimum(CASE["X"])):
        out[f"opt_m{j + 1}_X"] = v
    for n in M.RUNS:
        c = CASE[n]
        out[f"feed_ratio_to_max_run{n}"] = M.feed_ratio(c)
        if n != "X":
            pe, pr, w1 = M.equilibrium_purities(c)
            o = M.optimum(c)
            out.update({f"m4max_run{n}": M.m4_max(c), f"w_m2_run{n}": o[1], f"w_m3_run{n}": o[2], f"ET_PE_run{n}": pe,
                        f"ET_PR_run{n}": pr, f"omega1_sec2_run{n}": w1, f"omegaG_run{n}": M.omegas(c)[1]})
        for np_ in (5, 10, 20, 40):
            if np_ != 40 or n == "2":
                p = LAB.ring(c, 3, np_, nt=80 if np_ == 40 else None)["P"]
                out[f"SMB_PE_run{n}_S3_NP{np_}"], out[f"SMB_PR_run{n}_S3_NP{np_}"] = p
        r = LAB.ring(c, 3, 20)
        out[f"rho_run{n}_S3_NP20"] = RHO[n]
        for what in ("mean", "max", "min"):
            out[f"SMB_EA_{what}_run{n}_S3_NP20"] = SERIES[n][what][0, 0]
            out[f"SMB_RB_{what}_run{n}_S3_NP20"] = SERIES[n][what][1, 1]
        for P in (60, 120, 240):
            out[f"TMB_PE_run{n}_P{P}"], out[f"TMB_PR_run{n}_P{P}"] = LAB.bed(c, P)[0]
        if n in "13X":
            for k in (0, 1):
                out[f"equiv_tanks_run{n}_NP20_P{'ER'[k]}"] = LAB.equivalent(c, r["P"][k], k, 60)
    for n in "13":
        for S in S_LADDER:
            out[f"SMB_PE_run{n}_P60_S{S}"], out[f"SMB_PR_run{n}_P60_S{S}"] = LAB.ring(CASE[n], S, 60 // S)["P"]
    for S in ((2, 4, 4, 2), (4, 2, 2, 4)):
        tag = "".join(map(str, S))
        out[f"SMB_PE_runX_S{tag}_NP20"], out[f"SMB_PR_runX_S{tag}_NP20"] = LAB.ring(CASE["X"], S, 20)["P"]
    for tag, m in (("m4_8.50", dict(m4=8.50)), ("m3_11.16", dict(m3=11.16)), ("both", dict(m3=11.16, m4=8.50))):
        out[f"TMB_PE_runX_P120_{tag}"], out[f"TMB_PR_runX_P120_{tag}"] = LAB.bed(CASE["X"].with_m(**m), 120)[0]
    return out


_s = time.time()
CHECK_TABLE = check_table()
timed("other check rows", _s)
_dev = assert_check_values(CHECK_TABLE, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
_formula = _tab.name.str.match(r"m4max_|w_|opt_|omegaG_|m1min_|feed_ratio_|run2_|patent_")
say(f"**What the check rows test.** {int((~_formula).sum())} of the {len(_tab)} rows come from another method than the page's: explicit Runge-Kutta "
    "marches of the ring, `solve_bvp` for the moving bed, the closed purities re-derived. "
    f"The other {int(_formula.sum())} repeat a printed formula or simple arithmetic and guard the transcription only. "
    "The closed purities are one formula in both codes; their independent test is the moving bed at many tanks (Validation).")

# %% [markdown]
# ## Results
#
# ### R1. The printed inputs, and where each run lies
#
# Table 1 prints the bounds of $m_1$ and $m_4$, Table 2 the optimum. "Feed ratio" is $m_3 - m_2$ divided by its largest value inside
# the triangle, at the optimum; above 1 a run is outside. The closed purities are the page's derivation for a moving bed without
# mixing (sections 1 and 4 must regenerate). A corner moves every printed input to one end of its rounding interval.

# %%
_s = time.time()
IN = M.study_inputs(RUNS)
EQC = M.study_equilibrium_corners(RUNS)
EQ = {n: np.array(M.equilibrium_purities(CASE[n])[:2]) for n in "123"}
timed("inputs and corners", _s)
print("quantity              computed   printed  agrees")
for _l, _v, _p, _ok in IN["digits"]:
    print(f"{_l:<20} {_v:9.4f}  {_p:>8}  {_ok}")
print("\nrun  feed ratio (range over corners)   closed purities E, R        raffinate over corners   printed E, R")
for _n in "123":
    print(f"{_n:>3}  {M.feed_ratio(CASE[_n]):.3f} ({IN[f'c3_run{_n}_min']:.3f} to {IN[f'c3_run{_n}_max']:.3f})           "
          f"{EQ[_n][0]:7.3f} {EQ[_n][1]:7.3f}           {EQC[_n]['PR'][0]:.1f} to {EQC[_n]['PR'][1]:.1f}            {RUNS[_n]['P_text']}")
print(f"  X  {M.feed_ratio(CASE['X']):.3f} (at least {IN['c2_ratio_min']:.4f})           section 4 does not regenerate: no closed form      {RUNS['X']['P_text']}")
say(f"Reading $c_i^F = c_T^F/2$ returns {IN['c1_count']} of {len(IN['digits'])} printed bounds and optimum values at their printed digits. "
    f"Runs 2 and 3 lie outside the triangle at every corner (feed ratio at least {IN['c3_run2_min']:.3f} and {IN['c3_run3_min']:.3f}). "
    f"Run 1 is undecided: its ratio runs from {IN['c3_run1_min']:.3f} to {IN['c3_run1_max']:.3f}, and {EQC['1']['pure']} of its {EQC['1']['corners']} corners give a "
    f"pure raffinate. Run X is outside at all {IN['c2_count']} of {IN['c2_corners']} corners, with $m_3 - m_2$ too large and $m_4$ above its bound by at least "
    f"{IN['c2_m4_min']:.3f}; $m_1$ is below its bound at every corner too, by at least {-IN['c2_m1_max']:.3f}.")

# %% [markdown]
# ### R2. The switched ring at cyclic steady state
#
# Run 3, three columns per section, 20 tanks per column. Between two shifts the profile drifts one column downstream; the shift puts it back.

# %%
_r, _x = LAB.ring(CASE["3"], 3, 20), (np.arange(240) + 0.5) / 20
_z = LAB.bed(CASE["3"], 60)[1][:-8].reshape(-1, 2)
fig, ax = plt.subplots(figsize=(8.6, 3.7))
for _k, _c in ((0, "tab:red"), (1, "tab:blue")):
    ax.plot(_x, _r["c"][:, _k], color=_c, label=f"{'AB'[_k]}, just after a shift")
    ax.plot(_x, _r["c_end"][:, _k], "--", color=_c, label=f"{'AB'[_k]}, just before the next")
    ax.plot((np.arange(960) + 0.5) / 80, _z[:, _k], ":", color="k", lw=1, label="moving bed, 60 tanks per section" if _k == 0 else None)
_top = ax.get_ylim()[1]
for _p, _l in ((0, "desorbent"), (3, "extract"), (6, "feed"), (9, "raffinate")):
    ax.axvline(_p, color="0.6", lw=0.8)
    ax.text(_p + 0.05, _top * 0.95, _l, fontsize=8)
ax.set(xlabel="column, counted from the desorbent port", ylabel="concentration (g/l)", xlim=(0, 12), title="Run 3: the ring over one period")
ax.legend(fontsize=7, loc="center right")
fig.tight_layout()
plt.show()
print("run   ring E, R (20 tanks per column)   printed E, R      largest eigenvalue of the switch map")
for _n in M.RUNS:
    _q = LAB.ring(CASE[_n], 3, 20)
    print(f"{_n:>3}   {_q['P'][0]:8.3f} {_q['P'][1]:8.3f}             {str(RUNS[_n]['P_text']):<18} {RHO[_n]:.4f}")

# %% [markdown]
# ### R3. The cost of the jumps, in tanks
#
# For each product, the equivalent number of tanks $P'$ is found as a root: $P'$ tanks per section with the finest port motion give the
# purity of the ring with $P$ tanks. The share is $P'/P$. Costs are printed with their sign: a negative cost is a loss of purity.

# %%
_s = time.time()
SHARE, SHARE_BED = {}, {}
for _n in M.RUNS:
    for _np in NPS:
        SHARE[_n, _np] = M.cost(LAB, CASE[_n], 3, _np)
        SHARE_BED[_n, _np] = M.cost(LAB, CASE[_n], 3, _np, reference=M.bed_reference(LAB))
SHARE["2", 40] = M.cost(LAB, CASE["2"], 3, 40, nt=80, reference=M.fine_reference(LAB, 240))
SHARE_BED["2", 40] = M.cost(LAB, CASE["2"], 3, 40, nt=80, reference=M.bed_reference(LAB))
_steps4 = {n: M.cost(LAB, CASE[n], 3, 20, nt=160, reference=M.bed_reference(LAB))["share"] for n in M.RUNS}
DT_MOVE = max(np.abs(SHARE_BED[n, 20]["share"] - _steps4[n]).max() for n in M.RUNS)   # points, 40 to 160 time steps
LADDER = {n: {S: M.cost(LAB, CASE[n], S, 60 // S) for S in ((1, 2, 3, 5, 10) if n in "13" else (1, 2, 3, 5))} for n in M.RUNS}
STAGES = {n: M.stage_equivalents(LAB, CASE[n], 3, 20) for n in M.RUNS}
KEPT120 = LAB.equivalent(CASE["1"], LONG["P"][0], 0, 60)
PEAK = M.reference_peak(LAB, CASE["3"], 1, 45)


def lower_root(reference=None):
    """The second equivalent of run 3's raffinate, on the rising side of the maximum of the reference."""
    return LAB.equivalent(CASE["3"], LAB.ring(CASE["3"], 3, 20)["P"][1], 1, 34, reference, step=2)


LOW3 = lower_root()
timed("equivalent tanks", _s)


def cell(v, fmt):
    """A number, or a dash where no equivalent exists."""
    return "  none" if np.isnan(v) else format(v, fmt)


print("three columns per section; share of the tanks in %, extract/raffinate (none: the reference does not reach that purity)")
print("tanks per column    run 1          run 2          run 3          run X")
for _np in NPS + (40,):
    print(f"{_np:>8}        " + "  ".join(f"{cell(SHARE[n, _np]['share'][0], '6.1f')}/{cell(SHARE[n, _np]['share'][1], '6.1f')}" if (n, _np) in SHARE else "    not run  " for n in M.RUNS))
print("\nthe same with the Fickian moving bed as reference")
for _np in NPS + (40,):
    print(f"{_np:>8}        " + "  ".join(f"{cell(SHARE_BED[n, _np]['share'][0], '6.1f')}/{cell(SHARE_BED[n, _np]['share'][1], '6.1f')}" if (n, _np) in SHARE else "    not run  " for n in M.RUNS))
print(f"four times as many time steps move the row at 20 tanks per column by at most {DT_MOVE:.2f} percentage point of share")
print("\ncost in purity points, extract/raffinate, against the finest port motion")
for _np in NPS + (40,):
    print(f"{_np:>8}        " + "  ".join(f"{SHARE[n, _np]['cost'][0]:+6.3f}/{SHARE[n, _np]['cost'][1]:+6.3f}" if (n, _np) in SHARE else "    not run  " for n in M.RUNS))
print("\nfinest port motion minus Fickian moving bed, points")
for _np in NPS + (40,):
    print(f"{_np:>8}        " + "  ".join("{:+6.3f}/{:+6.3f}".format(*(SHARE[n, _np]["ref"] - SHARE_BED[n, _np]["ref"])) if (n, _np) in SHARE else "    not run  " for n in M.RUNS))
print("\n60 tanks per section: tanks kept (and cost in points), extract/raffinate")
print("columns per section   " + "".join(f"run {n:<31}" for n in M.RUNS))
for _S in (1, 2, 3, 5, 10):
    print(f"{_S:>8}         " + "   ".join("{}/{} ({:+.3f}/{:+.3f})".format(*(cell(v, "6.2f") for v in LADDER[n][_S]["tanks"]), *LADDER[n][_S]["cost"])
                                          if _S in LADDER[n] else "          not run              " for n in M.RUNS))
print("\nequilibrium stages per section with which a cascade gives the purities of the ring with 3 columns of 20 tanks, extract/raffinate")
print("  " + "    ".join(f"run {n}: {cell(STAGES[n][0], '.1f')}/{cell(STAGES[n][1], '.1f')}" for n in M.RUNS) + "    (none: not reached with 4 to 130 stages)")

# %%
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
for _n in M.RUNS:
    _nps = [q for q in NPS + (40,) if (_n, q) in SHARE]
    for _k, _ls, _mk in ((0, "-", "o"), (1, "--", "s")):
        a1.plot(_nps, [SHARE[_n, q]["share"][_k] for q in _nps], _ls, marker=_mk, ms=4, color=COLOR[_n], label=f"run {_n}, {NAME[_k]}")
        a2.plot(list(LADDER[_n]), [v["share"][_k] for v in LADDER[_n].values()], _ls, marker=_mk, ms=4, color=COLOR[_n])
a1.set(xlabel="tanks per column", ylabel="share of the tanks kept (%)", title="three columns per section", ylim=(20, 101))
a2.set(xlabel="columns per section", title="60 tanks per section", xscale="log", xticks=[1, 2, 3, 5, 10], xticklabels=["1", "2", "3", "5", "10"])
a2.minorticks_off()
a1.legend(fontsize=7, ncol=2)
fig.tight_layout()
plt.show()

# %%
def seven(table, np_, key):
    """``key`` of every run and product but the raffinate of run 3, which the jumps raise."""
    return np.array([table[n, np_][key][k] for n in M.RUNS if (n, np_) in table for k in (0, 1) if (n, k) != ("3", 1)])


def share_range(table, np_):
    """Smallest and largest share (%) of the purities of :func:`seven` that have an equivalent."""
    v = seven(table, np_, "share")
    return np.nanmin(v), np.nanmax(v)


_c20 = seven(SHARE, 20, "cost")
_gap = {q: max(np.abs(SHARE[n, q]["ref"] - SHARE_BED[n, q]["ref"]).max() for n in M.RUNS) for q in (5, 10, 20)}
_c15 = LAB.ring(CASE["3"], 3, 15)["P"][1]
_dt = abs(LAB.ring(CASE["3"], 3, 20)["P"][1] - SERIES["3"]["P"][1])
_s20, _b20, _s40 = share_range(SHARE, 20), share_range(SHARE_BED, 20), share_range(SHARE, 40)
say(f"At 20 tanks per column the ring keeps {_s20[0]:.0f} to {_s20[1]:.0f} % of its tanks for seven of the eight purities, although their costs in points differ "
    f"from {_c20.min():+.3f} to {_c20.max():+.3f}. For run 2 the two shares are {_s40[0]:.0f} and {_s40[1]:.0f} % at 40 tanks per column. With more tanks per column the loss in points falls in most "
    "columns of the table, while the share of tanks lost grows. The points measure how sensitive a run still is to its tanks; the share measures the jumps.")
say(f"**The raffinate of run 3 is the exception.** At 20 tanks per column the jumps raise it, by {SHARE['3', 20]['cost'][1]:.3f} point. Its purity with the finest port motion has a maximum "
    f"(at {PEAK[0]} tanks per section), so two numbers of tanks give the purity of the ring: {LOW3:.0f} and {SHARE['3', 20]['tanks'][1]:.0f} tanks per section. The table holds the larger one, and the ranges in the text leave this purity out.")
say(f"**The reference is a choice.** The finest port motion and the Fickian moving bed differ by up to {_gap[5]:.2f}, {_gap[10]:.2f} and {_gap[20]:.2f} point at 5, 10 and 20 "
    f"tanks per column. Counted against the Fickian moving bed the seven shares at 20 tanks per column are {_b20[0]:.0f} to {_b20[1]:.0f} %. At 5 "
    "tanks per column the two references give clearly different shares, and run 2 then has a purer extract than its Fickian moving bed, so no equivalent below its own number. "
    f"Against the cascade of equilibrium stages the sign of the comparison turns: {np.nanmin(list(STAGES.values())):.0f} to {np.nanmax(list(STAGES.values())):.0f} stages per section are needed to match the ring with 60 tanks "
    "in the same seven purities. This is what the balances lead one to expect, because a stage mixes both phases and so disperses more than a tank of a fixed column; it was not tested as a cause.")
_one, _five = ([LADDER[n][S]["tanks"][k] for n in M.RUNS for k in (0, 1) if (n, k) not in (("3", 1), ("X", 1))] for S in (1, 5))
_xr = {S: LADDER["X"][S]["tanks"][1] for S in (1, 2)}
say(f"**Columns per section, at 60 tanks per section.** The verdict windows (at most half of the tanks kept with one column, at least 90 % with five, tanks rising with the number of columns) were set for both products of run 1 and "
    f"the extract of run 3, and these three meet them. Both products of run 2 and the extract of run X do too: over the six, one column keeps {min(_one):.0f} to {max(_one):.0f} tanks and five keep {min(_five):.0f} to {max(_five):.0f}. "
    f"The raffinate of run X does not follow them: it keeps {_xr[1]:.0f} tanks with one column per section and {_xr[2]:.0f} with two.")
say(f"**The case nobody had run (15 tanks per column).** The rule was that all eight shares lie between 81 and 91 %. Seven do. The raffinate of run 3 has no "
    f"equivalent, so the rule is **missed**: with the finest port motion this purity has a maximum of {PEAK[1]:.3f} % at {PEAK[0]} tanks per section and falls for more tanks, "
    f"and the ring with three columns gives {_c15:.3f} %. (Doubling the time steps moves this purity by {_dt:.4f} point at 20 tanks per column.) "
    "With one or two columns per section at 60 tanks its equivalent does not exist or lies near the maximum, so "
    "the counts of tanks over columns per section leave this purity out.")
say("**Where the jump acts (an argument, not a computed result).** Inside a section the march and the shift of the state commute for any isotherm, because the tanks are identical, so jumping adds no mixing there. "
    "It acts at the ports: feed enters and products leave over a stretch of one column instead of at a point that moves with the profile.")

# %% [markdown]
# ### R4. How fast the cost falls with the number of columns

# %%
FINE = (15, 30, 60)
ORD8 = {n: M.self_orders(M.port_ladder(LAB, CASE[n], FINE)) for n in "13"}
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for _n in "13":
    _S = [s for s in S_LADDER if s < 60]
    _v = np.abs(M.port_ladder(LAB, CASE[_n], _S) - LAB.fine(CASE[_n], 60))
    for _k, _ls in ((0, "-"), (1, "--")):
        ax.loglog(_S, _v[:, _k], _ls, marker="o", ms=4, color=COLOR[_n], label=f"run {_n}, {NAME[_k]}")
ax.loglog([5, 30], [0.6, 0.1], "k:", label="slope 1")
ax.set(xlabel="columns per section (60 tanks per section)", ylabel="size of the cost (points)", title="Cost against the finest port motion (60)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
print("self-convergence orders in 1/S from S = 15, 30, 60 (three levels, no reference), extract and raffinate:")
for _n in "13":
    print(f"  run {_n}: {ORD8[_n][0]:.3f} {ORD8[_n][1]:.3f}")
say("The cost falls faster than first order in the length of a jump on this ladder. No limiting order is claimed, because the ladder ends at one tank per jump. "
    f"At the finest port motion the purities of run 1 differ from an independent explicit march by {max(abs(_dev['SMB_PE_run1_P60_S60']), abs(_dev['SMB_PR_run1_P60_S60'])):.0e} relative.")

# %% [markdown]
# ## What the printed runs can and cannot say
#
# ### R5. Switching against the distance between theory and print
#
# "Theory" is the closed purity of the moving bed without mixing.

# %%
FRAC = {}
print("run product   theory   printed  theory-print   cost of switching at 5, 10, 15, 20 tanks per column   |cost/(theory-print)| in % (runs 2 and 3)")
for _n in "123":
    for _k in (0, 1):
        _g = EQ[_n][_k] - RUNS[_n]["P"][_k]
        _c = [SHARE[_n, q]["cost"][_k] for q in NPS]
        if _n != "1":
            FRAC[_n, _k] = np.abs(np.array(_c) / _g)
        print(f"{_n:>3} {NAME[_k]:<9} {EQ[_n][_k]:7.2f}  {RUNS[_n]['P'][_k]:7.1f}  {_g:+9.2f}      " + " ".join(f"{v:+7.3f}" for v in _c)
              + "               " + " ".join(f"{100 * v:5.1f}" for v in FRAC.get((_n, _k), ())))
fig, ax = plt.subplots(figsize=(6.8, 3.6))
_w = {"theory, no mixing": ("k", lambda n: EQ[n][1]), "moving bed, 60 tanks": ("tab:gray", lambda n: LAB.bed(CASE[n], 60)[0][1]),
      "ring, 3 columns of 20 tanks": ("tab:blue", lambda n: LAB.ring(CASE[n], 3, 20)["P"][1]), "printed": ("tab:red", lambda n: RUNS[n]["P"][1])}
for _i, (_l, (_c, _f)) in enumerate(_w.items()):
    ax.plot(np.arange(3) + 0.1 * (_i - 1.5), [_f(n) for n in "123"], "Dos*"[_i], ms=8, color=_c, label=_l)
ax.set(xticks=range(3), xticklabels=["run 1", "run 2", "run 3"], ylabel="raffinate purity (%)", xlim=(-0.5, 2.5), ylim=(40, 104), title="Raffinate purity: theory, models, print")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
plt.show()
say(f"For the raffinate of runs 2 and 3 the switching cost is at most {100 * max(FRAC['2', 1][[1, 3]].max(), FRAC['3', 1][[1, 3]].max()):.1f} % of the distance between theory and print at 10 and 20 tanks per column "
    f"(and {100 * FRAC['3', 1][0]:.1f} % for run 3 at 5). It is far too small to explain it. Run 1 lies on the boundary within its rounding. "
    f"The theory then allows any raffinate purity from {EQC['1']['PR'][0]:.1f} to {EQC['1']['PR'][1]:.0f} %, so its distance to the print has no fixed size.")

# %% [markdown]
# ### R6. Run X beside its optimum
#
# The paper prints the ratios of run X and of the optimum one under the other (Table 2) and calls the operating point coincident with the optimum. It
# also says that the optimum "is not robust at all" (p. 14), that errors in the flow rates or the void fraction "may modify the flow-rate ratios" (p. 13), and that "it is
# not surprising that the experimental purities are not better than 97%" (p. 22). It prints no calculated purity for a point outside the triangle, so this section uses the page's
# moving bed, with 120 tanks per section.

# %%
_s = time.time()
XB = {k: LAB.bed(CASE["X"].with_m(**m), 120)[0] for k, m in
      {"as printed": {}, "m4 = 8.66 (optimum)": dict(m4=8.66), "m3 = 11.16 (optimum)": dict(m3=11.16), "m1 = 20.1 (CHOSEN)": dict(m1=20.1),
       "m3 and m4 at the optimum": dict(m3=11.16, m4=8.66)}.items()}
XOPT = LAB.bed(M.printed_case(RUNS, "optimum"), 120)[0]
XC = M.study_corners_x(LAB, RUNS)
XS = M.study_one_input(LAB, RUNS)
timed("run X", _s)
print("moving bed, 120 tanks per section        P_E       P_R")
for _l, _p in {**XB, "the printed optimum row": XOPT}.items():
    print(f"  {_l:<34} {_p[0]:8.3f}  {_p[1]:8.3f}")
print(f"\nover the {XC['n']} rounding corners of the ten printed inputs: P_E {XC['PE'][0]:.2f} to {XC['PE'][1]:.2f}, P_R {XC['PR'][0]:.2f} to {XC['PR'][1]:.2f} (printed ~97, ~97)")
print("\nchange in points when one input moves by +1 % and by -1 %")
print("input     P_E: +1 %   -1 %     P_R: +1 %   -1 %")
for _k, _v in XS.items():
    print(f"  {_k:<8} {_v[0, 0]:+7.2f} {_v[1, 0]:+7.2f}      {_v[0, 1]:+7.2f} {_v[1, 1]:+7.2f}")
XS_MAX = np.max(np.abs(list(XS.values())), axis=(0, 1))
ISO = ("gA", "gB", "KA", "KB", "h")
ISO_MAX = np.max(np.abs([XS[k] for k in ISO]), axis=(0, 1))
print("\nring, 20 tanks per column, other layouts of the 12 columns (columns and tanks per section both change):")
for _S in ((3, 3, 3, 3), (2, 4, 4, 2), (4, 2, 2, 4)):
    print(f"  {'-'.join(map(str, _S))}: " + "{:.2f} {:.2f}".format(*LAB.ring(CASE['X'], _S if _S != (3, 3, 3, 3) else 3, 20)["P"]))
say(f"At the printed digits, run X has {IN['c2_flow3_percent']:.1f} and {IN['c2_flow4_percent']:.1f} % more flow in sections 3 and 4 than the optimum and lies on the outer side of all three limits. In the moving-bed model it "
    f"gives {XB['as printed'][0]:.1f} and {XB['as printed'][1]:.1f} %, about 3 points below the optimum row in each product, which is the size of the printed shortfall. Of the two offsets, "
    f"$m_4$ moves the extract and $m_3$ the raffinate. Over the rounding of the inputs the model gives {XC['PE'][0]:.1f} to {XC['PE'][1]:.1f} % and {XC['PR'][0]:.1f} to {XC['PR'][1]:.1f} %, "
    f"which stays below the 99 % that was the objective of the run (p. 22). One per cent on one input moves the purities by up to {XS_MAX[0]:.1f} and {XS_MAX[1]:.1f} points. This puts a number on the paper's remark that the optimum is not "
    "robust. It does not show that the offset caused the printed ~97 %: one per cent on $m_4$ moves the extract by as much and one per cent on $m_3$ the raffinate, one per cent on one isotherm "
    f"constant moves them by at most {ISO_MAX[0]:.1f} and {ISO_MAX[1]:.1f} points, and the paper guesses that \"the main cause of disturbances may be related to uncertainties in the description of the competitive adsorption "
    "equilibrium\" (p. 22). A void fraction or a dead volume enters through the same ratios (Eq. 7), and none of these is removed here.")

# %% [markdown]
# ### R7. Run 2, and runs 1 and 3 together
#
# **Run 2.** At a cyclic steady state the feed is the sum of the two products, so its share of A lies between that of the raffinate, $1 - P_R$, and that
# of the extract, $P_E$. A racemate has one half.

# %%
_s = time.time()
F2 = {"run 2": CHECK_TABLE["run2_min_feed_fraction_A"], "run 2, rounding edge": CHECK_TABLE["run2_min_feed_fraction_A_rounding"]}
SHIFTS, TANKS = tuple(round(0.02 * -i, 2) + 0.0 for i in range(7)), (30, 60, 120, 200)
PAIRS = {n: np.array(RUNS[n]["P"]) for n in "13"}
MISS = M.study_shift(LAB, RUNS, PAIRS, SHIFTS, TANKS)
WORST = MISS.max(axis=2)
_i, _j = np.unravel_index(WORST.argmin(), WORST.shape)
SH = {n: np.array([LAB.bed(CASE[n].shifted(-0.12), P)[0] for P in (30, 60, 120)]) for n in "13"}
timed("common shift", _s)
say(f"The printed pair of run 2, {RUNS['2']['P'][0]} and {RUNS['2']['P'][1]:.1f} %, needs a feed with at least {100 * F2['run 2']:.1f} % A ({100 * F2['run 2, rounding edge']:.2f} % at the edge of the rounding). It therefore cannot both be averages over the "
    "products of a racemic feed at a cyclic steady state: both products would hold more A than B. This is arithmetic on the printed pair. The paper does not say whether the run had reached that state or how the products were sampled, "
    "and 43.0 read as the share of A would close the balance.")
print("largest miss (points) of the printed purities by a moving bed with all four m shifted; the larger of runs 1 and 3")
print("shift of m   " + "".join(f"P = {P:<8}" for P in TANKS))
for _d, _row in zip(SHIFTS, WORST):
    print(f"  {_d:+.2f}      " + "".join(f"{v:<12.2f}" for v in _row))
print("\nshift -0.12, 30, 60 and 120 tanks per section: run 3 raffinate " + ", ".join(f"{v:.1f}" for v in SH["3"][:, 1]) + f" (printed {RUNS['3']['P'][1]}); run 1 extract "
      + ", ".join(f"{v:.1f}" for v in SH["1"][:, 0]) + f" (printed {RUNS['1']['P'][0]})")
print("\nring, 3-3-3-3: larger of the two misses to the printed pair, against tanks per column")
MISS_NP = {n: {q: np.abs(SHARE[n, q]["P"] - RUNS[n]["P"]).max() for q in NPS + (40,) if (n, q) in SHARE} for n in M.RUNS}
for _n in M.RUNS:
    print(f"  run {_n}: " + ", ".join(f"{q}: {v:.2f}" for q, v in MISS_NP[_n].items()))
say(f"**Runs 1 and 3 are one unit.** Run 3 is where the paper puts it, \"well within the region where neither outlet stream is pure\" (p. 21), and the closed purities agree with that. But its printed raffinate is "
    f"{RUNS['3']['P'][1] - EQ['3'][1]:.1f} points purer than the theory. A dead volume shifts all $m_j$ by the same amount. A shift of -0.12 brings run 3's raffinate to its printed value within "
    f"{np.abs(SH['3'][:, 1] - RUNS['3']['P'][1]).max():.1f} point and takes run 1's extract {(RUNS['1']['P'][0] - SH['1'][:, 0]).min():.0f} to {(RUNS['1']['P'][0] - SH['1'][:, 0]).max():.0f} points below its printed one. "
    f"On the grid above no common shift brings both runs closer than {WORST.min():.1f} points (at {SHIFTS[_i]:+.2f} and {TANKS[_j]} tanks). So a dead volume is not the whole explanation, at the printed digits and with this isotherm.")

# %% [markdown]
# ### R8. The products swing within a period
#
# The patent describes streams withdrawn "in a continuous manner, without interruption, with respect to either the flow rate or composition of
# the several streams" (col. 4). The paper says that the unit "exhibits the same time dependent behavior during each time period" (pp. 4 and 5).

# %%
SWING = {n: M.swing(SERIES[n]) for n in M.RUNS}
SWING60 = {n: M.swing(LAB.ring(CASE[n], 60, 1)) for n in M.RUNS}
print("A in the extract, 3-3-3-3, 20 tanks per column; the value just after the shift is included")
print("run    mean     min      max     (max - min)/mean     the same with one tank per jump")
for _n in M.RUNS:
    _q = SERIES[_n]
    print(f"{_n:>3}  {_q['mean'][0, 0]:7.3f}  {_q['min'][0, 0]:7.3f}  {_q['max'][0, 0]:7.3f}       {SWING[_n]:.2f}                 {SWING60[_n]:.2f}")
say(f"The extract concentration of A varies by {min(SWING.values()):.1f} to {max(SWING.values()):.1f} times its mean within one period. A single sample is therefore not a period mean.")

# %% [markdown]
# ## Validation
#
# The check table above is the first validation: independent explicit marches and `solve_bvp`. Four further checks follow.

# %%
_s = time.time()
LIM = {n: M.study_limit(LAB, CASE[n]) for n in "13"}
LIM_FINE = {n: LAB.bed(CASE[n], 960, 1920)[0][0] - LAB.bed(CASE[n], 960)[0][0] for n in "13"}
C5 = {q: LAB.ring(CASE["2"], 3, q, nt=80 if q == 40 else None)["P"][1] - EQ["2"][1] for q in (20, 40)}


def time_study(scheme):
    """Orders of the ring's purities in the time step (run 1, 3-3-3-3, 20 tanks) and the extrapolated values."""
    extra = {} if scheme == "sdirk2" else dict(scheme=scheme)
    q = [observed_orders(lambda nt: LAB.ring(CASE["1"], 3, 20, nt=int(nt), **extra)["P"][k], (10, 20, 40)) for k in (0, 1)]
    return np.array([v["orders"][0] for v in q]), np.array([v["extrapolated"] for v in q]), np.array([v["values"] for v in q]).T


T_ORD, T_LIM, T_VAL = time_study("sdirk2")
_ref = _tab.set_index("name").value
T_REF = np.array([_ref["SMB_PE_run1_S3_NP20"], _ref["SMB_PR_run1_S3_NP20"]])
T_GAP = np.abs(T_LIM - T_REF).max()
JAC = M.study_jacobians(LAB, CASE["3"])
timed("validation", _s)
print("closed purity minus moving bed, extract, points:   P = 120      240      480      960     (960, cells doubled)")
for _n in "13":
    print(f"  run {_n}                                          " + " ".join(f"{v:8.4f}" for v in LIM[_n][0]) + f"     {LIM[_n][0][-1] - LIM_FINE[_n]:8.4f}")
print(f"ring minus closed purity, run 2 raffinate, points: 20 tanks per column {C5[20]:+.4f}, 40 {C5[40]:+.4f}")
print("time step, run 1: P_E, P_R at 10, 20, 40 steps: " + "; ".join("{:.5f} {:.5f}".format(*v) for v in T_VAL))
print(f"  self-convergence orders {T_ORD[0]:.3f} {T_ORD[1]:.3f}; extrapolated values against the explicit march: {T_GAP:.1e} points")
print(f"overall balance of A and B, every undefected solve: below 1e-10 (here {LAB.worst_balance:.1e})")
print(f"Jacobians of the stage and of the moving bed against central differences: below 1e-6 (here {JAC:.1e})")
say("The closed purities are the limit of the moving bed: each doubling of the tanks divides the gap by more than two. "
    f"Doubling the cells at 960 tanks changes the extract purity by {max(abs(v) for v in LIM_FINE.values()):.1e} point, well below the gap. For the ring the limit is tested on run 2, the "
    "run whose raffinate settles first; the ring of run 1 is still "
    f"{EQ['1'][0] - LAB.ring(CASE['1'], 3, 20)['P'][0]:.1f} points below its closed extract purity at 20 tanks per column. "
    "The balance is an identity of the scheme (the product means use the stage weights), so it tests the coding only.")

# %% [markdown]
# ### Claims and break table
#
# Every number the page states is registered with its check. The break table then injects one defect, or puts another reading in place of the page's, and
# recomputes the claims it touches through the same functions.

# %%
CH = "chosen"
PRODUCT = {0: "PE", 1: "PR"}


def v_share(table, prefix="share"):
    """Ranges of the share per number of tanks per column."""
    out = {}
    for q in (5, 10, 15, 20, 40):
        out[f"{prefix}_min_NP{q}"], out[f"{prefix}_max_NP{q}"] = share_range(table, q)
    return out


def v_loss(table, prefix):
    """Loss of tanks (%) at 20 tanks per column over the seven purities."""
    lo, hi = share_range(table, 20)
    return {f"{prefix}_least_NP20": 100 - hi, f"{prefix}_most_NP20": 100 - lo}


def v_loss_run1(S, result):
    """Loss of tanks (%) of run 1 with S columns per section, least and most of the two products."""
    return {f"loss_run1_S{S}_least": 100 - result["share"].max(), f"loss_run1_S{S}_most": 100 - result["share"].min()}


def v_stages(stages):
    return dict(stage_least=np.nanmin(list(stages.values())), stage_most=np.nanmax(list(stages.values())))


def v_run3(result, low):
    """The gain of run 3's raffinate (points) and its two equivalents."""
    return dict(gain_run3_PR=result["cost"][1], tanks_run3_PR_high=result["tanks"][1], tanks_run3_PR_low=low)


def v_runx(ladder):
    return {f"tanks_runX_PR_S{S}": ladder[S]["tanks"][1] for S in (1, 2)}


def v_iso(xs):
    m = np.max(np.abs([xs[k] for k in ISO]), axis=(0, 1))
    return dict(iso_one_percent_PE=m[0], iso_one_percent_PR=m[1])


def v_c6(shares, excess):
    """C6: the eight shares at 15 tanks per column against the window 81 to 91 %."""
    s = np.array(shares, float).ravel()
    ok = s[~np.isnan(s)]
    return dict(c6_min=ok.min(), c6_max=ok.max(), c6_inside=int(np.sum((ok >= 81) & (ok <= 91))), c6_peak_excess=excess)


def v_tanks(ladder):
    """C7: tanks kept at 60 tanks per section for the three purities whose reference is monotone."""
    return {f"c7_tanks_run{n}_{PRODUCT[k]}_S{S}": ladder[n][S]["tanks"][k] for n, k in (("1", 0), ("1", 1), ("3", 0)) for S in (1, 2, 3, 5, 10)}


def v_rise(values):
    """C7: smallest rise in purity from one S to the next (points); the tanks rise with it, because the reference is monotone."""
    return dict(c7_min_rise=np.min([np.diff(v).min() for v in values]))


def v_c9(x):
    return dict(c9_PE_low=x["PE"][0], c9_PE_high=x["PE"][1], c9_PR_low=x["PR"][0], c9_PR_high=x["PR"][1])


def v_c10(base, m4, m3):
    """C10: purity lifted by each offset, and the larger movement of the other product."""
    return dict(c10_PE_lifted=m4[0], c10_PR_lifted=m3[1], c10_cross=max(abs(m4[1] - base[1]), abs(m3[0] - base[0])))


def v_c11(cost_of):
    """C11: cost over theory minus print; ``cost_of(run, tanks per column)`` returns (E, R)."""
    f = {(n, q): np.abs(np.asarray(cost_of(n, q)) / (EQ[n] - np.array(RUNS[n]["P"]))) for n in "23" for q in (5, 10, 20)}
    return dict(c11_ratio=max(f[n, q][1] for n in "23" for q in (10, 20)), c11_run3_NP5=f["3", 5][1])


def v_cost(table):
    """Loss in points over the seven purities."""
    c = -seven(table, 20, "cost")
    return dict(cost_least_NP20=c.min(), cost_most_NP20=c.max())


def v_c13(rings):
    """C13: product extremes against the check rows, in units of each row's tolerance, and the swings."""
    t = _tab.set_index("name")
    dev = [abs(rings[n][w][i, i] / t.value[f"SMB_{p}_{w}_run{n}_S3_NP20"] - 1) / t.rtol[f"SMB_{p}_{w}_run{n}_S3_NP20"]
           for n in M.RUNS for w in ("mean", "max", "min") for i, p in ((0, "EA"), (1, "RB"))]
    return dict(c13_worst=max(dev), **{f"c13_swing_run{n}": M.swing(rings[n]) for n in M.RUNS})


def v_shift(sh):
    return dict(c14_run3_PR_low=sh["3"][:, 1].min(), c14_run3_PR_high=sh["3"][:, 1].max(), c14_run1_PE_low=sh["1"][:, 0].min(), c14_run1_PE_high=sh["1"][:, 0].max())


def v_limit(lim):
    return dict(c4_gap960=max(abs(g[-1]) for g, _ in lim), c4_least_factor=min(r.min() for _, r in lim))


def v_ref(bed_of):
    return {f"ref_gap_NP{q}": max(np.abs(LAB.fine(CASE[n], 3 * q) - bed_of(n, 3 * q)).max() for n in M.RUNS) for q in (5, 10, 20)}


def by_run(purity_of):
    """Best agreement of each run over the tanks per column tried."""
    return {f"read_miss_run{n}": min(np.abs(purity_of(n, q) - RUNS[n]["P"]).max() for q in MISS_NP[n]) for n in M.RUNS}


NEAR = dict(rtol=1e-3)
S15 = [SHARE[n, 15]["share"] for n in M.RUNS]
ALT = share_range(SHARE_BED, 20)
VALUES = {  # name: (value, kind, options)
    "c1_count": (IN["c1_count"], "exact", dict(note="of 8 printed bounds and optimum values, at the printed digits")),
    "c2_count": (IN["c2_count"], "exact", dict(margin=min(IN["c2_ratio_min"] - 1, IN["c2_m4_min"]), min_margin=1e-3, note="of 1024 rounding corners of run X with the feed ratio above 1 and m4 above its bound")),
    "c2_ratio_min": (IN["c2_ratio_min"], "bound", dict(min=1.0, basis="theory", note="least feed ratio of run X over the corners")),
    "c2_m1_max": (IN["c2_m1_max"], "bound", dict(max=0.0, basis="theory", note="m1 minus its lower bound, largest over the corners")),
    "c2_m4_min": (IN["c2_m4_min"], "bound", dict(min=0.0, basis="theory", note="m4 minus its upper bound, least over the corners")),
    "c2_flow3_percent": (IN["c2_flow3_percent"], "value", NEAR), "c2_flow4_percent": (IN["c2_flow4_percent"], "value", NEAR),
    "c3_run2_min": (IN["c3_run2_min"], "bound", dict(min=1.0, basis="theory", note="least feed ratio over 512 corners")),
    "c3_run3_min": (IN["c3_run3_min"], "bound", dict(min=1.0, basis="theory", note="least feed ratio over 512 corners")),
    "c3_run1_min": (IN["c3_run1_min"], "bound", dict(max=1.0, basis="theory", note="run 1 undecided: least ratio below 1")),
    "c3_run1_max": (IN["c3_run1_max"], "bound", dict(min=1.0, basis="theory", note="run 1 undecided: largest ratio above 1")),
    "eq_PE_run1": (EQ["1"][0], "value", dict(rtol=1e-6)), "eq_PR_run1": (EQ["1"][1], "value", dict(rtol=1e-6)), "eq_PR_run2": (EQ["2"][1], "value", dict(rtol=1e-6)),
    "eq_PE_run3": (EQ["3"][0], "value", dict(rtol=1e-6)), "eq_PR_run3": (EQ["3"][1], "value", dict(rtol=1e-6)),
    "eq_PR_run1_low": (EQC["1"]["PR"][0], "value", dict(rtol=1e-6)), "eq_pure_corners_run1": (EQC["1"]["pure"], "exact", dict(note="of 512 corners of run 1 with no A in the raffinate")),
}
VALUES.update(alt_min_NP20=(ALT[0], "value", dict(rtol=5e-3)), alt_max_NP20=(ALT[1], "value", dict(rtol=5e-3)))
VALUES["alt_dt_move"] = (DT_MOVE, "bound", dict(max=0.5, basis=CH, note="points of share at 20 tanks per column, Fickian reference, 40 against 160 time steps, four runs"))
for _d in (v_share(SHARE), v_tanks(LADDER)):
    VALUES.update({k: (v, "value", dict(rtol=5e-3)) for k, v in _d.items()})
for _d in (v_loss(SHARE, "loss"), v_loss(SHARE_BED, "alt_loss"), v_loss_run1(1, LADDER["1"][1]), v_loss_run1(5, LADDER["1"][5])):
    VALUES.update({k: (v, "value", dict(rtol=3e-2)) for k, v in _d.items()})
for _d in (v_stages(STAGES), v_runx(LADDER["X"]), dict(tanks_run1_PE_NP120=KEPT120)):
    VALUES.update({k: (v, "value", dict(rtol=5e-3)) for k, v in _d.items()})
VALUES.update({k: (v, "value", dict(rtol=3e-2 if k.startswith("gain") else 5e-3)) for k, v in v_run3(SHARE["3", 20], LOW3).items()})
_c = v_c6(S15, _c15 - PEAK[1])
VALUES.update({
    "c6_min": (_c["c6_min"], "bound", dict(min=81.0, basis=CH, note="% of the tanks, least of the seven shares that exist at 15 tanks per column")),
    "c6_max": (_c["c6_max"], "bound", dict(max=91.0, basis=CH, note="% of the tanks, largest of the seven")),
    "c6_inside": (_c["c6_inside"], "exact", dict(margin=_c["c6_peak_excess"], min_margin=1e-3, note="of 8 shares inside 81 to 91 %; the rule asked for 8, so it is missed; margin: points by which run 3's raffinate exceeds the reference's maximum")),
    "c6_peak_excess": (_c["c6_peak_excess"], "bound", dict(min=0.0, basis="theory", note="points; above 0 no equivalent exists for the raffinate of run 3")),
    "c7_S1_most": (max(LADDER[n][1]["share"][k] for n, k in (("1", 0), ("1", 1), ("3", 0))), "bound", dict(max=50.0, basis=CH, note="% of 60 tanks kept with one column per section")),
    "c7_S5_least": (min(LADDER[n][5]["share"][k] for n, k in (("1", 0), ("1", 1), ("3", 0))), "bound", dict(min=90.0, basis=CH, note="% of 60 tanks kept with five columns per section")),
    "c8_order_least": (min(ORD8["1"].min(), ORD8["3"].min()), "bound", dict(min=1.3, basis=CH, note="self-convergence orders in 1/S on S = 15, 30, 60; runs 1 and 3, both products")),
})
_rise = [M.port_ladder(LAB, CASE["1"], (1, 2, 3, 5, 10)).T, M.port_ladder(LAB, CASE["3"], (1, 2, 3, 5, 10)).T[:1]]
VALUES["c7_min_rise"] = (v_rise([v for q in _rise for v in q])["c7_min_rise"], "bound", dict(min=0.0, basis=CH, note="points, least rise between successive S; the reference is monotone, so the tanks rise too"))
_lim = v_limit([LIM["1"], LIM["3"]])
VALUES.update({
    "c4_gap960": (_lim["c4_gap960"], "bound", dict(max=0.05, basis=CH, note="points, closed form against the moving bed at 960 tanks, runs 1 and 3, extract")),
    "c4_least_factor": (_lim["c4_least_factor"], "bound", dict(min=2.0, basis=CH, note="least division of that gap per doubling from 120 tanks")),
    "c5_gap_NP20": (abs(C5[20]), "bound", dict(max=0.05, basis=CH, note="points, ring against the closed raffinate purity, run 2")),
    "c5_gap_NP40": (abs(C5[40]), "bound", dict(max=0.005, basis=CH, note="points, the same at 40 tanks per column")),
})
for _k, _v in v_c9(XC).items():
    VALUES[_k] = (_v, "bound", dict(dict(max=97.0) if _k.endswith("low") else dict(min=97.0, max=99.0), basis=CH, note="%, run X over its rounding corners; the range must contain 97 and stay below 99"))
_c = v_c10(XB["as printed"], XB["m4 = 8.66 (optimum)"], XB["m3 = 11.16 (optimum)"])
VALUES.update({
    "c10_PE_lifted": (_c["c10_PE_lifted"], "bound", dict(min=99.5, basis=CH, note="%, extract of run X with m4 at the printed optimum")),
    "c10_PR_lifted": (_c["c10_PR_lifted"], "bound", dict(min=99.5, basis=CH, note="%, raffinate of run X with m3 at the printed optimum")),
    "c10_cross": (_c["c10_cross"], "bound", dict(max=0.6, basis=CH, note="points, movement of the other product")),
    "x_PE": (XB["as printed"][0], "value", dict(rtol=1e-5)), "x_PR": (XB["as printed"][1], "value", dict(rtol=1e-5)),
    "x_one_percent_PE": (XS_MAX[0], "value", dict(rtol=1e-2)), "x_one_percent_PR": (XS_MAX[1], "value", dict(rtol=1e-2)),
})
VALUES.update({k: (v, "value", dict(rtol=1e-2)) for k, v in v_iso(XS).items()})
_cost = lambda n, q: SHARE[n, q]["cost"]                          # noqa: E731
_c = v_c11(_cost)
VALUES["c11_ratio"] = (_c["c11_ratio"], "bound", dict(max=0.1, basis=CH, note="cost over theory minus print, raffinate of runs 2 and 3, 10 and 20 tanks per column"))
VALUES.update({k: (_c[k], "value", dict(rtol=1e-2)) for k in ("c11_run3_NP5",)})
VALUES.update({k: (v, "value", dict(rtol=2e-2)) for k, v in v_cost(SHARE).items()})
VALUES.update({k: (v, "value", dict(rtol=1e-2)) for k, v in v_ref(lambda n, P: LAB.bed(CASE[n], P)[0]).items()})
VALUES.update({
    "c12_least_share_A": (F2["run 2, rounding edge"], "bound", dict(min=0.5, basis="theory", note="arithmetic on the printed pair of run 2 at the rounding edge; a racemate has 0.5")),
    "c12_printed": (F2["run 2"], "value", dict(rtol=1e-6)),
})
_c = v_c13(SERIES)
VALUES["c13_worst"] = (_c.pop("c13_worst"), "bound", dict(max=1.0, basis="tolerance", note="mean, largest and least product concentrations against the explicit march, in units of each row's tolerance"))
VALUES.update({k: (v, "value", dict(rtol=5e-3)) for k, v in _c.items()})
VALUES["c14_least_miss"] = (WORST.min(), "bound", dict(min=1.0, basis=CH, note="points; best common shift of m for runs 1 and 3 on the grid of shifts and tanks"))
VALUES.update({k: (v, "value", NEAR) for k, v in v_shift(SH).items()})
VALUES.update({k: (v, "value", NEAR) for k, v in by_run(lambda n, q: SHARE[n, q]["P"]).items()})
VALUES.update({
    "c16_balance": (LAB.worst_balance, "bound", dict(max=1e-10, basis="identity", note="A and B, all undefected rings and moving beds; an identity of the scheme at the cyclic state")),
    "c17_order_least": (T_ORD.min(), "bound", dict(min=1.8, max=2.2, basis="theory", note="self-convergence order in time, 10, 20, 40 steps, run 1")),
    "c17_order_most": (T_ORD.max(), "bound", dict(min=1.8, max=2.2, basis="theory", note="the larger of the two")),
    "c17_limit_gap": (T_GAP, "bound", dict(max=1e-3, basis="tolerance", note="points, extrapolated purities against the explicit march")),
    "c19_jacobian": (JAC, "bound", dict(max=1e-6, basis="tolerance", note="relative, stage and moving-bed Jacobians against central differences")),
})
for _k, (_v, _kind, _o) in VALUES.items():
    getattr(claims, _kind)(_k, int(_v) if _kind == "exact" else float(_v), **_o)

# %%
_s = time.time()
ROW = {}


def row(label, *parts):
    """Record the claims a defect changes; every value goes through the function that made the claim."""
    ROW[label] = {k: v for p in parts for k, v in p.items() if k in VALUES}


# readings and formulas
_in = lambda d: {k: d[k] for k in d if k in VALUES}               # noqa: E731
row("feed read as c_i = c_T instead of c_T/2", _in(M.study_inputs(RUNS, feed_share=1.0)),
    {f"eq_P{p}_run{n}": M.equilibrium_purities(M.printed_case(RUNS, n, 1.0))[i] for n in "13" for i, p in ((0, "E"), (1, "R"))},
    {"eq_PR_run2": M.equilibrium_purities(M.printed_case(RUNS, "2", 1.0))[1]})
row("the printed optimum row in place of run X", _in(M.study_inputs(RUNS, x_row="optimum")), v_c9(M.study_corners_x(LAB, RUNS, "optimum", signs=XC["ends"])),
    dict(x_PE=XOPT[0], x_PR=XOPT[1]))
row("m3 of run 3 read as 3.77", _in(M.study_inputs(RUNS, run3_m3=3.77)))
_alt = {**RUNS, "1": dict(RUNS["1"], m=RUNS["3"]["m"]), "2": dict(RUNS["2"], m=(5.52, 3.56, 4.0, 2.77))}
_ci = M.study_inputs(_alt)
_eqc = M.study_equilibrium_corners({**RUNS, "1": _alt["1"]})
row("run 1 with the ratios of run 3, run 2 with m3 = 4.00", _in(_ci), dict(eq_PR_run1_low=_eqc["1"]["PR"][0], eq_pure_corners_run1=_eqc["1"]["pure"]))
row("run 1 at twice its feed concentration", dict(c3_run1_min=M.study_inputs({**RUNS, "1": dict(RUNS["1"], cT=10.0)})["c3_run1_min"]))
row("closed form with w1 = gamma_B", v_limit([M.study_limit(LAB, CASE["3"], w1_defect=True)]))
row("printed pair of run 1 in place of run 2's", dict(c12_least_share_A=M.least_feed_share_of_A(*RUNS["1"]["P"]), c12_printed=M.least_feed_share_of_A(*RUNS["1"]["P"])))
# the ring
_e = LAB.ring(replace(CASE["2"], eps_flow=0.40), 3, 20)
row("flow formed from m with void fraction 0.40", dict(c5_gap_NP20=abs(_e["P"][1] - EQ["2"][1]), c5_gap_NP40=abs(_e["P"][1] - EQ["2"][1])))
_one = M.cost(LAB, CASE["3"], 1, 45)
row("one column of 45 tanks per section (run 3)", v_c6(_one["share"], _one["P"][1] - PEAK[1]))
row("5 tanks per column in place of 15", v_c6([SHARE[n, 5]["share"] for n in M.RUNS], SHARE["3", 5]["P"][1] - PEAK[1]))
_r = M.cost(LAB, CASE["1"], 1, 12)
row("sensitivity: 12 tanks per column at every S, in place of 60 per section", dict(c7_S1_most=_r["share"].max()), v_loss_run1(1, _r))
_r = M.cost(LAB, CASE["1"], 5, 12, scheme="euler")
row("backward Euler, five columns of 12 tanks (run 1)", dict(c7_S5_least=_r["share"].min()), v_loss_run1(5, _r))
row("stage cascade with the feed one stage late", v_stages({n: M.stage_equivalents(LAB, CASE[n], 3, 20, feed_late=1) for n in M.RUNS}))
_late = {n: M.port_ladder(LAB, CASE[n], FINE, feed_port_late=1) for n in "13"}
row("backward Euler, ten columns of 6 tanks (run 3)", dict(c7_tanks_run3_PE_S10=M.cost(LAB, CASE["3"], 10, 6, scheme="euler")["tanks"][0]))
row("printed extract and raffinate purities exchanged", {f"read_miss_run{n}": min(np.abs(SHARE[n, q]["P"] - RUNS[n]["P"][::-1]).max() for q in MISS_NP[n]) for n in "123"})
row("feed port one column late", dict(c8_order_least=min(M.self_orders(v).min() for v in _late.values())),
    v_rise(M.port_ladder(LAB, CASE["1"], (3, 5, 10), feed_port_late=1).T))
_c10 = M.cost(LAB, CASE["3"], 1, 10)
row("one column of 10 tanks per section for run 3's cost", dict(c11_ratio=max(abs(_c10["cost"][1] / (EQ["3"][1] - RUNS["3"]["P"][1])), 0.0)))
row("one tank per jump in place of one column", v_c13({n: LAB.ring(CASE[n], 60, 1) for n in M.RUNS}))
row("product means from the second stage only", dict(c16_balance=LAB.ring(CASE["1"], 3, 20, mean="second")["balance"]))
_eu = time_study("euler")
row("backward Euler", dict(c17_order_least=_eu[0].min(), c17_order_most=_eu[0].max(), c17_limit_gap=np.abs(_eu[1] - T_REF).max()))
row("isotherm derivative without its denominator term", dict(c19_jacobian=M.study_jacobians(LAB, CASE["3"], jac_defect=True)))
# the reference and the moving bed
bed = M.bed_reference(LAB)
row("sensitivity: Fickian moving bed as the reference", v_share(SHARE_BED), v_loss(SHARE_BED, "loss"), v_run3(SHARE_BED["3", 20], lower_root(bed)),
    v_runx({S: M.cost(LAB, CASE["X"], S, 60 // S, reference=bed) for S in (1, 2)}), dict(tanks_run1_PE_NP120=LAB.equivalent(CASE["1"], LONG["P"][0], 0, 60, bed)),
    v_tanks({n: {S: M.cost(LAB, CASE[n], S, 60 // S, reference=bed) for S in (1, 2, 3, 5, 10)} for n in "13"}),
    v_c11(lambda n, q: SHARE_BED[n, q]["cost"]), v_cost(SHARE_BED), by_run(lambda n, q: LAB.bed(CASE[n], 3 * q)[0]))
row("sensitivity: finest port motion in place of the Fickian moving bed", dict(zip(("alt_min_NP20", "alt_max_NP20"), share_range(SHARE, 20))), v_loss(SHARE, "alt_loss"))
row("backward Euler, 40 against 160 time steps (run 2)", dict(alt_dt_move=np.abs(np.subtract(*(
    M.cost(LAB, CASE["2"], 3, 20, nt=nt, scheme="euler", reference=bed)["share"] for nt in (40, 160)))).max()))
row("moving bed with twice the dispersion", v_ref(lambda n, P: LAB.bed(CASE[n], P / 2)[0]))
row("run X: m1 at 20.1 in place of m3 or m4 at the optimum", v_c10(XB["as printed"], XB["m1 = 20.1 (CHOSEN)"], XB["m1 = 20.1 (CHOSEN)"]))
row("run X: m3 and m4 moved together", v_c10(XB["as printed"], XB["m3 and m4 at the optimum"], XB["m3 and m4 at the optimum"]))
_half = M.study_one_input(LAB, RUNS, percent=0.5)
_h = np.max(np.abs(list(_half.values())), axis=(0, 1))
row("inputs moved by 0.5 % in place of 1 %", dict(x_one_percent_PE=_h[0], x_one_percent_PR=_h[1]), v_iso(_half))
_syn = {n: LAB.bed(CASE[n].shifted(-0.06), 60)[0] for n in "13"}
row("purities made by the model itself with shift -0.06", dict(c14_least_miss=M.study_shift(LAB, RUNS, _syn, SHIFTS, TANKS).max(axis=2).min()))
row("common shift -0.10 in place of -0.12", v_shift({n: np.array([LAB.bed(CASE[n].shifted(-0.10), P)[0] for P in (30, 60, 120)]) for n in "13"}))
claims.define_rows(list(ROW))
HITS = {r: [k for k, v in vals.items() if claims.breaks(r, k, float(v))] for r, vals in ROW.items()}
timed("break table", _s)
print(f"{'defect or other reading':<74} fails  examples (claim: value with the defect, page)")
for _r, _h in HITS.items():
    print(f"{_r:<74} {len(_h):4d}   " + "; ".join(f"{k}: {ROW[_r][k]:.4g} ({'here ' if abs(claims[k]) < 1e-5 else ''}{claims[k]:.4g})" for k in _h[:3]))
_open = sorted(set(claims.metrics) - {k for h in HITS.values() for k in h})
print(f"\n{len(ROW)} rows; {len(claims.metrics) - len(_open)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"(here {time.time() - T0:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %%
# the numbers written as text in the opening message and under Reuse
for _t, _k in (("13", "loss_least_NP20"), ("19", "loss_most_NP20"), ("60", "loss_run1_S1_least"), ("62", "loss_run1_S1_most"), ("6", "loss_run1_S5_least"), ("6", "loss_run1_S5_most"),
               ("11", "alt_loss_least_NP20"), ("16", "alt_loss_most_NP20"), ("62", "stage_least"), ("104", "stage_most"),
               ("23", "c7_tanks_run1_PE_S1"), ("33", "tanks_run1_PE_NP120"), ("52", "c7_tanks_run1_PE_S3")):
    claims.says(_t, _k)

# %% [markdown]
# **What the page does not claim.** That the units had 20 plates per column, or that tanks describe their mass transfer. That the runs had or had not reached a cyclic
# steady state. That run 2's numbers are a misprint. That the offset of run X is the cause of its purities. That runs 1 or 3 confirm or
# contradict the theory. A limiting order in the number of columns. That switching is always a small matter: with one column per section it costs run 1
# 5 to 6 points at 60 tanks per section.

# %% [markdown]
# ## What pymrm adds
#
# The switched ring, the moving bed with dispersion and the stage cascade are the page's additions; the paper solves none of them. pymrm supplies the upwind face values with an outlet that carries its own
# value and an inlet handed in through `shapes_d` (this closes the ring), the divergence and gradient operators, `newton` for four systems (a time stage, the cyclic
# state, the moving bed, the cascade), and the checks. The time stepper, the sensitivity of the march and the shift of the ports are the page's own code: pymrm has no
# switching operator and no periodic solver. The triangle and the closed purities need no pymrm.

# %% [markdown]
# ## Reuse
#
# - **For a designer:** do not add the lost tanks one for one. With one column per section, run 1's extract keeps 23 and 33 of 60 and 120 tanks per section;
#   three columns of 20 tanks keep 52. Compute your case with `M.cost(LAB, case, S, NP)` (`S` an integer).
# - **Another separation:** make a `Case` with its isotherm constants, void fraction, feed and $m_j$, and call `Lab().ring(case, S, NP)`; `S` may be a tuple such as `(2, 4, 4, 2)`.
#   For another isotherm replace `loading` and its derivative, and start a new `Lab()`: an old one returns its
#   stored result, of the old isotherm, for a `Case` it has already solved.
# - **Unequal sections, dead volume, mass transfer:** the first is in the code. A dead volume $V_D$ per column, spread over its tanks, enters as a
#   shift of all $m_j$ by $-V_D/[V(1-\varepsilon^*)]$: `case.shifted(-VD / (V * (1 - case.eps)))`. A mass-transfer
#   resistance needs the loading as a second unknown per tank.
# - **Start from the moving-bed profile** and find the cyclic state with a root finder. The largest eigenvalue of the switch map printed in R2 says how slowly plain
#   repetition of switches converges.
#
# Related pages: `J1.13` (the triangle and a staged true moving bed), `J1.9` (Langmuir fronts), `J1.11` and `I1.7` (other cyclic steady states), `J1.10` and `A2.4`
# (plates and tanks against dispersion).
#
# **Note on the patent.** Its Example I prints a raffinate rate of "10 gallons/hr." (col. 16) where the other streams have 1.0 gallon/hr and the feed and withdrawal lines are
# "set to operate at equal volumetric flow rates"; 1.0 closes the volume balance.
#
# **References.** M. Mazzotti, G. Storti, M. Morbidelli, J. Chromatogr. A 769 (1997) 3-24. D. B. Broughton, C. G. Gerhold, US Patent 2,985,589 (1961). D. M. Ruthven,
# Principles of Adsorption and Adsorption Processes, Wiley (1984). G. Storti, M. Mazzotti, M. Morbidelli, S. Carrà, AIChE J. 39 (1993) 471.
# Not consulted: D. M. Ruthven, C. B. Ching, Chem. Eng. Sci. 44 (1989) 1011; K. Hidajat, C. B. Ching, D. M. Ruthven, Chem. Eng. Sci. 41 (1986) 2953 (abstract only). Cited by the 1997 paper for the runs, not consulted: E. Küsters, G. Gerber, F. D. Antia, Chromatographia 40 (1995) 387;
# F. Charton, R.-M. Nicoud, J. Chromatogr. A 702 (1995) 97.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

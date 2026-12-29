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
# title: "A poison front in a catalyst pellet: can it replace a second type of site?"
# description: "One resolved pellet model holds the uniform and the shell limit of catalyst poisoning. In the stirred reactor of Markoš et al. (1987), at the printed rate constants, a front does not make up for the second type of site, but the constants of the two types depend on the rate on the fresh catalyst, for which the paper's table and figures give two different values."
# categories: [sec:B, struct:S12, struct:S3, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # A poison front in a catalyst pellet: can it replace a second type of site?
#
# **Catalog ID:** `B2.6` · **Structures:** `S12`, `S3` · **Tier:** T1
#
# **When both models have the same rate on the fresh catalyst (the printed one, or the median one of the paper's figures) and the constants of the two types are fitted at that rate, two types of site fit the exit curves of two poisoning runs of benzene hydrogenation on nickel better than a poison front in pellets with one type.**
# At the printed constants the front, refitted to each run and with a fresh pellet that benzene diffusion slows, has at best 4.5 (413 K) and 2.7 (346 K) times the squared misfit of two types.
# The paper's figures imply a fresh catalyst at 0.5 and 0.7 of the printed rate; there two types with refitted site constants (two constants more) fit better than one uniform type, but with the paper's site constants one type fits better at 413 K.
# With as many constants as the refitted two types, a front does about as well as they do only at 413 K, in one of the two ways used to weight the benzene and the thiophene curve, and with a fresh pellet slower than the figures imply.
#
# **Where the question comes from.** Markoš, Brunovská and Ilavský fitted three models to the hydrogenation of benzene on nickel poisoned by
# thiophene: uniform poisoning, a poisoned shell, and uniform poisoning of two types of sites. They kept the
# last one. They find the shell model "not as good as" the uniform ones for these pellets (pp. 387-388), and they name the case between the
# two limits themselves: it is the "real mechanism" of their Fig. 1b (p. 376), sketched but not computed. This
# page computes it. One pellet model with one type of sites resolves the poison front, contains the uniform limit (Fig. 1a) and a sharp shell that is limited by diffusion (the shell model with the printed constants is another case, see R3),
# and lets benzene diffuse too. Coupled to the reactor of the paper it is scored on the digitised exit curves
# against the two-type model.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.29.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "B2.6-poison-front-catalyst-pellet"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, newton, NumJac, compute_boundary_values,
# checks.find_roots and checks.observed_orders.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code (``<<name:fmt>>``), so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def timed(name, f, *a):
    t = time.time()
    r = f(*a)
    TIMES[name] = TIMES.get(name, 0.0) + time.time() - t
    return r


# %% [markdown]
# ## Background
#
# A poison that is chemisorbed irreversibly takes sites out of use. How much activity is lost depends on where
# it settles. If the poison diffuses fast and adsorbs slowly it spreads evenly, and the activity falls with
# the free fraction of the sites. If it adsorbs fast it fills a shell at the outside, a front moves inward, and
# the reactant must cross the dead shell. The paper credits the two limits to Wheeler (its reference 1, Wheeler
# and Robell, 1969; not consulted here) and adds that "Practical systems are between these two limit cases" (p. 375).
#
# In most of the runs the activity seen by the reaction falls faster than the free fraction found from the
# adsorbed poison (their Figs. 4 and 5). At 346 K the two stay together for the first hour (Fig. 4b). A second type of site, which takes up poison but does not catalyse, gives such
# a difference. So does a front in a pellet where the reactant meets a diffusion resistance. The question of the page is
# whether the front does it well enough.

# %% [markdown]
# ## The published model
#
# Equation numbers in round brackets are those of the paper. The rate on fresh catalyst (39) is
#
# $$\dot\xi^\circ = \frac{k_w K P_B P_H}{1+K P_B},\qquad k_w = k_{w\infty}e^{-E/RT},\quad K=K_\infty e^{-Q/RT}.$$
#
# The stirred reactor is quasi-steady, (46) and (47):
#
# $$\dot V_0(c_{B0}-c_B)=W\Phi\dot\xi^\circ,\qquad \dot V_0(c_{J0}-c_J)=W\,\frac{da_J}{dt}.$$
#
# $\Phi$ is the activity (rate over fresh rate) and $\Phi_c = 1-a_J/a_J^*$ the free fraction of all sites. The three models are:
#
# 1. **One type of sites, uniform (10):** $d\Phi/dt=-k_D c_J\Phi$ and $\Phi=\Phi_c$.
# 2. **Two types, uniform (23) to (29):** $\Phi_c=\gamma\Phi_1+(1-\gamma)\Phi_1^f$ and
#    $d\Phi_c/dt=-k_{D1}c_J\{\gamma\Phi_1+f(1-\gamma)\Phi_1^f\}$. The main reaction sees type 1 only, $\Phi=\Phi_1$.
# 3. **Shell (35) to (37):** with $x=r^j/R$,
#    $\dfrac{dx}{dt}=-\dfrac{k_S c_J}{\varrho_S a_J^* R}\,\dfrac{1}{1+\mathrm{Bi}\,x(1-x)}$, $\mathrm{Bi}=k_SR/D_J$ and
#    $\Phi=\Phi_c=x^3$. There is no diffusion resistance for benzene in it.
#
# The constants were fitted with (51), $F=\frac1{c_{B0}}\sum(\Delta c_B)^2+\frac1{c_{J0}}\sum(\Delta c_J)^2$, and
# $\gamma$ and $f$ with a sum over the activities of all runs (52).
#
# **Signs.** The uptake term in (44), (45) and (47) is printed with the opposite sign, (26) lacks its minus sign and (33) its factor
# $dr^j/dt$; (10), (36) and (50) have them right, and the page uses those.
#
# ### The resolved pellet (the page's model)
#
# A sphere with one type of sites, eq. (8) at every radius, Fick diffusion, no hold-up in the pores and no film
# (CHOSEN; the paper only sketches this case). With $r$ over the pellet radius, $s$ the free fraction and $c$ the
# poison over its surface value,
#
# $$\frac1{r^2}(r^2c')'=\phi_J^2\,s\,c,\qquad \frac{\partial s}{\partial\theta}=-s\,c,\qquad c(1)=1,\ c'(0)=0,\ s(\theta{=}0)=1,$$
#
# with the exposure $\theta=k_D\int_0^t c_{J,surface}\,dt$ and $\phi_J=R\sqrt{k_Da_J^*\varrho_S/D_J}$. Put $W=-\ln s$ and
# integrate over the exposure:
#
# $$\boxed{\ \frac1{r^2}(r^2W')'=\phi_J^2\,(1-e^{-W}),\qquad W'(0)=0,\quad W(1)=\theta\ }$$
#
# The history has gone: each exposure is one steady pellet problem, for any history of the surface concentration, so
# also in the reactor. This is the cumulative-concentration transformation of Problem 4.2 in Froment, De Wilde and Bischoff (Chemical Reactor
# Analysis and Design, 3rd ed., 2011, pp. 265-266), here for a sphere and sites of first order. The book refers for it to Del Borghi, Dunn and Bischoff (1976) and, for solids of
# first order, to Duduković (1976); neither was read. The poisoned fraction is $\alpha=3\int(1-s)r^2dr$ and its slope $\alpha'=3\int s\,c\,r^2dr$. The poison balance
# of the reactor then integrates exactly:
#
# $$\frac t\tau=\alpha+\frac\theta{\mathrm{Da}},\qquad \frac{c_J}{c_{J0}}=\frac1{1+\mathrm{Da}\,\alpha'},\qquad
# \tau=\frac{Wa_J^*}{\dot V_0c_{J0}},\quad \mathrm{Da}=\frac{k_Da_J^*W}{\dot V_0}.$$
#
# Benzene, $u=c_B/c_{B0}$, reacts by (39) on the free sites, and the reactor balance is its condition at the surface:
#
# $$\frac1{r^2}(r^2u')'=\phi_B^2\frac{s\,u}{1+\kappa u},\qquad \frac{3M}{\phi_B^2}u'(1)+u(1)=1,\qquad
# \phi_B^2=\frac{M\phi_J^2}{\mathrm{Da}\,\delta},\quad\delta=\frac{D_B}{D_J},$$
#
# with $\kappa=Kc_{B0}RT$ and $M=k_wP_HKRTW/\dot V_0$. The catalyst density, which the paper does not print, the pellet radius and
# the diffusivities themselves drop out: the family has the two constants $\phi_J$ and Da, and the ratio $\delta$.
# Thiophene and benzene have nearly the same molar mass (84 and 78 g/mol), so $\delta$ near 1 is the physical case; 0.3 and 3 are
# wide margins, and 0.03 and 0.1 are a stress test only.
#
# | symbol | meaning | in the code |
# |---|---|---|
# | $\phi_J,\ \theta,\ \alpha,\ \alpha'$ | poison modulus, exposure, poisoned fraction, slope | `phi`, `theta`, `alpha`, `dalpha` |
# | $\tau$, Da, $\kappa$, $M$ | feed time, uptake number, adsorption number, rate number | `tau`, `Da`, `kappa`, `M` |
# | $\delta$, $\phi_B$ | $D_B/D_J$, benzene modulus | `delta`, `phi_b2` ($\phi_B^2$) |

# %% [markdown]
# ## Parameters and assumptions
#
# Tables 1 and 2 (p. 383) and Table 3 (p. 386) are in `model.py`, each with its unit. The reduced groups follow from them.

# %%
print("run   T/K   tau/min     Da   Da (type 1)   kappa       M   D_J/m2 s-1   k_S/m s-1   D_J/(k_S R)")
for i in range(5):
    q = M.constants(i)
    print(f"{i + 1:3d} {M.T[i]:6.1f} {q['tau']:9.2f} {q['Da']:6.2f} {q['Da1']:11.2f} {q['kappa']:9.2f} {q['M']:8.2f}"
          f" {q['DJ']:11.3e} {q['kS']:10.4f} {q['DJ'] / q['kS'] / M.R_PELLET:12.2f}")

# %% [markdown]
# **CHOSEN by the page.** The resolved model itself; the hydrogen pressure $P_H=P-c_{B0}RT$ (the paper does not say; the other reading is
# scored below); the pellet radius from the mean of the printed diameters (1.25 to 1.4 mm) and a density of 1500 kg/m³, which
# matter for the printed shell model only; means instead of sums in (51), because the two curves have different numbers of
# points; the ranges of $\phi_J$, Da and $\delta$.
#
# **Two weightings.** As printed, the weights of (51) are $1/c_0$. In reduced units benzene then counts $c_{B0}/c_{J0}$, about 54 times, more than
# thiophene. Both are scored: $F_a=\overline{\Delta u^2}+(c_{J0}/c_{B0})\,\overline{\Delta c^2}$ as printed, and
# $F_b=\overline{\Delta u^2}+\overline{\Delta c^2}$, each curve relative to its inlet.
#
# **When the thresholds were set.** The verdict rules below (such as "more than 2 times") were fixed after planning runs had
# shown the values and before the runs of this page; those for $\delta$ from 0.03, for the exposures and for the order of the time march were
# added while the page was built. The rules at the fresh rate of Figs. 2 and 4 (which model scores lower at each temperature, with the printed and with the shared refitted site constants, and that a front does not lower $F_b$)
# were also set with the values known. All of them guard the results; they are not predictions. The refits with freed constants carry no threshold.

# %% [markdown]
# ## The data
#
# All measurements are in figures only, so every point here is **DIGITISED** from the 300 ppi page images. Reading errors: 0.7 to 1 min in
# time and 0.004 to 0.01 in the ordinate. Runs 1 (413 K) and 4 (346 K) are scored on
# the exit curves, because only these have them (Figs. 2 and 3). The authors' own two-type curve (curve 1 of Fig. 2) is read at 12 times in each panel and used in R4 only. Their activities (Fig. 4) give the fresh rate in R6, and Fig. 5 is scored for all five runs.
#
# **The panels of Fig. 3 are exchanged.** The caption of Fig. 3 ("Designation as in Fig. 2") makes panel a 413 K and panel b
# 346 K. The breakthrough times say the opposite, and the page assigns the points that way (the test is in R4).

# %%
raw = {k: load_data(f"markos1987-{k}.csv", page=PAGE) for k in ("fig2-benzene", "fig2-curve1", "fig3-thiophene", "fig4-activity", "fig5-activity", "fig6-core")}
print(cite_data(load_meta("markos1987-fig2-benzene.csv", page=PAGE)))


def points(key, i):
    d = raw[key][raw[key].temperature_K == M.T[i]]
    return d[["time_min", "value"]].to_numpy(float).T


def activity(i, quantity):
    d = raw["fig4-activity"]
    d = d[(d.temperature_K == M.T[i]) & (d.quantity == quantity)]
    return d[["time_min", "value"]].to_numpy(float).T


FIG5 = raw["fig5-activity"]
DATA = dict(obs={i: (points("fig3-thiophene", i), points("fig2-benzene", i)) for i in M.RUNS},
            curve1={i: points("fig2-curve1", i) for i in M.RUNS},
            fig4={(i, k): activity(i, k) for i in M.RUNS for k in ("Phi", "Phi_c")},
            fig5={i: FIG5[FIG5.temperature_K == M.T[i]][["Phi", "Phi_c"]].to_numpy(float).T for i in range(5)},
            fig6=raw["fig6-core"][["temperature_K", "core_radius", "time_min"]].to_numpy(float))
for i in M.RUNS:
    print(f"{M.T[i]:g} K: {DATA['obs'][i][0].shape[1]} thiophene points, {DATA['obs'][i][1].shape[1]} benzene points")

# %% [markdown]
# ## PyMRM implementation
#
# `Pellet` holds many pellets at once: a field has the shape `(n_exposures, n_r)`, the radius is axis 1, and `construct_grad` and
# `construct_div` (`nu=2`, sphere) are assembled once per shape. `newton` solves all exposures of a curve together, with the exact Jacobian. The
# pellets are independent, so the Jacobian has three bands, and a small banded solver is passed to `newton`.
#
# - **Boundary conditions** (outward normal). Centre: `{"a": 1, "b": 0, "d": 0}`. Surface, poison: `{"a": 0, "b": 1, "d": theta}`. Surface, benzene:
#   `{"a": 3*M/phi_B**2, "b": 1, "d": 1}`: the stirred reactor is a Robin condition of the pellet. The code solves for the converted fraction
#   $1-u$, which has `d = 0`, because a used-up pellet is then exactly zero.
# - **Newton starts from a bound.** For $W$ it starts from the sharp-front profile, for benzene from $u=0$: the rate is concave, so the iterates rise
#   to the solution. The interval 0 to 1 for $u$ is asserted.
# - **One table for many curves.** At fixed $\phi_J$ the exit benzene depends on $\mathrm{Da}\,\delta$ only. It is solved at 16 values and interpolated with a cubic
#   spline; times and thiophene need no interpolation in Da. So Da can be scanned densely.

# %%
CHECK = load_data("check_values.csv", page=PAGE)
REF = dict(zip(CHECK.name, CHECK.value.astype(float)))
_ = assert_check_values(timed("check values", M.check_rows, DATA), page=PAGE)

# %% [markdown]
# The check table was computed without pymrm and without this page's code. Its rows for the resolved pellet (names with `TC` and `FC`), the 5 % edges and
# the activities at half poisoning come from collocation (`solve_bvp`) and are an independent route. The rows `tau`, `Da`,
# `Da1`, `kappa`, `M` and `DJ_over_kS_R` repeat the same formulas and guard the transcription only. The rows with `_F_` rest on digitised points.

# %%
# All studies behind the results. The scan is the slow one.
C0 = M.C0
SCAN = timed("scan", M.study_scan, C0, DATA)
GRID = timed("grid check", M.study_grid, C0, DATA, SCAN)
APPARENT = timed("readings", M.study_apparent, DATA)
HYDROGEN = timed("readings", M.study_hydrogen, DATA)
FREE = timed("free constants", M.study_free, C0, DATA)
FRESH = timed("fresh rate", M.study_fresh, C0, DATA)
FRESH_FRONT = timed("fresh rate", M.study_fresh_front, DATA, FRESH)
REFIT = timed("fresh rate", M.study_refit, C0, DATA, FRESH)
SHARED = timed("fresh rate", M.study_shared, C0, DATA, FRESH)
MATCHED = timed("matched rate", M.study_matched, DATA, FRESH)
READING = timed("reading errors", M.study_reading, DATA, FRESH)
BASE = dict(scan=SCAN, grid=GRID, apparent=APPARENT, hydrogen=HYDROGEN, free=FREE, fresh=FRESH, fresh_front=FRESH_FRONT, refit=REFIT,
            shared=SHARED, matched=MATCHED, reading=READING)
STUDIES = ("numerics", "limits", "half", "source", "models", "ratio", "skipped", "flat", "grid", "table", "thiophene", "free",
           "fresh", "refit", "shared", "fig5", "reading", "curve1", "edges")
D0 = timed("other studies", M.claims_from, C0, STUDIES, DATA, REF, BASE)
RATIO = M.study_ratio(C0, DATA, SCAN, GRID["fine"])
print(f"scan: {SCAN['solved']} benzene curves solved, {SCAN['points']} combinations of phi_J, Da and delta scored; "
      f"failed solves: {M.STATS['failed']}")

# %% [markdown]
# ## Results
#
# ### The numbers of the message

# %%
_s = lambda t: sorted(D0[f"shared_ratio_{w}_{t}"] for w in "ab")
_g, _f = (sorted(D0[f"shared_{k}_{w}"] for w in "ab") for k in ("gamma", "f"))
say("""- **At the printed rate constants** the front has at best <<a:.1f>> (413 K) and <<b:.1f>> (346 K) times the squared misfit of the two types with the constants of Table 3. Two of its constants are refitted to each run, the diffusivity ratio runs from 0.3 to 3, and benzene diffusion slows its fresh pellet below the printed rate.
- **The fresh rate behind Figs. 2 and 4** is <<fa:.1f>> of the printed one at 413 K and <<fb:.1f>> at 346 K (medians; <<fh:.1f>> early in the run at 346 K, lower at its end). There, with the printed site constants, one uniform type fits better than two types at 413 K, but not at 346 K.
- **With one refitted pair of site constants for both runs** two types fit better than one uniform type in both: one uniform type, with two constants fewer, has <<s0:.1f>> to <<s3:.0f>> times their misfit.
- **A front with as many constants** has <<h:.1f>> times the misfit of these two types at 413 K in one of the two weightings, which is inside the reading error of the points, with a fresh pellet slower than the figures give. With its fresh pellet at the rate of the figures the factor is <<m:.2f>>, no better than one uniform type.
- **Fig. 5** speaks against one uniform type, not against a front.""",
    a=min(D0["c12_a_413"], D0["c12_b_413"]), b=min(D0["c12_a_346"], D0["c12_b_346"]), fa=D0["kwfig_413"], fb=D0["kwfig_346"], fh=D0["kwfig_high_346"],
    s0=_s(413)[0], s3=_s(346)[1], h=D0["shared_front_ratio_a_413"], m=D0["matched_a_413"])

# %%
say("**Who fitted what.** Of the two weightings the first two numbers above are the lower ones; the range for one uniform type covers both. The one-site family has two constants per run ($\\phi_J$, Da) and the scanned ratio $\\delta$, all fitted by the page to each run; without a front only Da is left. In the two-type model "
    "the authors fitted $\\gamma$ and $f$ to the activities of all runs (52) and $k_{D1}$ to each run (51), then smoothed it with an Arrhenius law (pp. 385-386). "
    "This favours the one-site family: with its three constants Da, $\\gamma$ and $f$ refitted to each run as well, the two-type misfit falls to <<a:.2f>> (413 K) and <<b:.2f>> (346 K) of the printed one (weights b), "
    "and the lowest ratios for a front rise from <<c:.1f>> and <<d:.1f>> to <<e:.1f>> and <<f:.1f>>.",
    a=D0["refit_two_b_413"], b=D0["refit_two_b_346"], c=D0["c12_b_413"], d=D0["c12_b_346"], e=D0["c12_b_413"] / D0["refit_two_b_413"], f=D0["c12_b_346"] / D0["refit_two_b_346"])
say("The refitted pair for both runs is $\\gamma$ = <<g0:.2f>> to <<g1:.2f>> and $f$ = <<f0:.2f>> to <<f1:.2f>> over the two weightings, far from the printed <<g:.4f>> and <<f:.3f>>. "
    "The two-type law holds one type as a special case, so more constants can only lower its summed misfit; the comparison with an equal number of constants is in R6.",
    g0=_g[0], g1=_g[1], f0=_f[0], f1=_f[1], g=C0.gamma, f=C0.f)

# %% [markdown]
# ### R1. Two limits from one model

# %%
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
p1 = M.pellet(1, 400)
for a, phi in zip(ax, (1.0, 5.0, 20.0)):
    for k, target in enumerate((0.25, 0.5, 0.75)):
        g = lambda t: p1.poison(phi, t)["alpha"][0] - target
        t = M.one_root(g, 1e-3, phi**2 / 6 + 8, 12)
        a.plot(p1.x_c, p1.poison(phi, t)["s"][0], f"C{k}-", label=f"{100 * target:.0f} % poisoned")
        a.axvline((1 - target) ** (1 / 3), color=f"C{k}", ls=":", lw=1)
    a.set(title=f"$\\phi_J$ = {phi:g}", xlabel="radius $r/R$", ylim=(0, 1.02))
ax[0].set_ylabel("free fraction of the sites $s$")
ax[0].legend(fontsize=8)
fig.suptitle("Site profiles; dotted: where a sharp front would stand", fontsize=10)
fig.tight_layout()
plt.show()

# %%
ph = np.geomspace(0.3, 80, 15)
eu = np.array([M.limit_error(p, "uniform", 200)[0] for p in ph if p <= 5])
es = np.array([M.limit_error(p, "shell", 400)[0] for p in ph if p >= 5])
fig, ax = plt.subplots(figsize=(6.8, 4.0))
ax.loglog(ph[ph <= 5], eu, "C0o-", label="uniform law")
ax.loglog(ph[ph >= 5], es, "C1s-", label="sharp shell")
x = np.geomspace(0.3, 5, 40)
ax.loglog(x, x**2 / 60, "C0--", lw=1, label="$\\phi_J^2/60$")
x = np.geomspace(5, 80, 40)
ax.loglog(x, REF["shell_error_slab_constant"] / x, "C1--", lw=1, label="1.677$/\\phi_J$")
ax.axhline(0.05, color="0.4", ls=":")
ax.plot([D0["c4_phi"], D0["c5_phi"]], [0.05, 0.05], "k*", ms=10)
ax.set(xlabel="poison modulus $\\phi_J$", ylabel="largest error in poisoned fraction")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("The largest error is taken over the whole exposure, as an absolute error in the poisoned fraction. It is 5 % (0.05) for the uniform law at $\\phi_J$ = <<a:.4f>> and for the sharp "
    "shell at $\\phi_J$ = <<b:.2f>>: between them neither limit is that good. The dashed laws are the page's: the first correction to the uniform "
    "law is $e^{-\\theta}(1-e^{-\\theta})\\phi_J^2/15$, and the shell errs early, when the front has the thickness of its own diffusion layer. The computed error is "
    "<<c:.4f>> of $\\phi_J^2/60$ at $\\phi_J$ = 0.3, and $\\phi_J$ times the shell error is <<d:.4f>> at 80.",
    a=D0["c4_phi"], b=D0["c5_phi"], c=D0["c6_uniform"], d=D0["c6_shell"])

# %% [markdown]
# ### R2. The same free fraction, two activities
#
# A first-order reaction with modulus $\phi_B=5$ (CHOSEN) at a fixed surface concentration, in a pellet that is half poisoned. The comparison of the two limits at equal poison
# is that of Fig. 5.2.3-2 in Froment, De Wilde and Bischoff (2011, p. 280); the pellets between them are computed here.

# %%
xs = np.geomspace(0.5, 80, 15)
ys = [M.half_activity(p, C0.phi_b_half, 400) for p in xs]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.semilogx(xs, ys, "C0o-", ms=4)
ax.axhline(0.5, color="0.4", ls=":", label="free fraction")
ax.axhline(D0["c7_uniform"], color="C2", ls="--", lw=1, label="uniform poison")
ax.axhline(D0["c7_sharp"], color="C3", ls="--", lw=1, label="sharp front")
ax.set(xlabel="poison modulus $\\phi_J$", ylabel="activity at half poisoning")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("The activity is <<a:.4f>> with a uniform poison and <<b:.4f>> with a sharp front, at the same free fraction of 0.5. A uniform poison lets the reactant penetrate deeper, which "
    "makes up for part of the loss; a front puts the dead sites where the reaction ran. The two effects cancel at $\\phi_J$ = <<c:.3f>>. "
    "So with diffusion of the reactant a front can push the activity below the free fraction, the direction seen in Fig. 5 of the paper. Whether it does so by the right amount is the question of R6.",
    a=D0["c7_uniform"], b=D0["c7_sharp"], c=D0["c7_phi"])

# %% [markdown]
# ### R3. The printed shell constants
#
# A half space of fresh sites takes up poison at the rate $c\sqrt{D_Jk_Da_J^{\ast}\varrho_S}$. The surface constant of (31) that belongs to the
# resolved pellet is therefore $k_S=\sqrt{D_Jk_Da_J^{\ast}\varrho_S}$, and $D_J/k_S=R/\phi_J$ is the thickness of the front (this identification is
# CHOSEN by the page).

# %%
src = M.study_source(C0, DATA)
say("With Table 3, $D_J/(k_SR)$ runs from <<a:.2f>> to <<b:.2f>> over the five runs. The front would be that many radii thick, so the fitted model is a shrinking core with nearly all "
    "its resistance at the core surface, not a diffusion shell. With the same printed $D_J$, the printed $k_D$ gives $\\phi_J$ of runs 1 to 5 of at most <<runs>> (largest printed "
    "radius, 0.7 mm, and the density of solid nickel, 8900 kg/m³, as a CHOSEN upper bound). This describes the printed constants and does not show that the poisoning was uniform.",
    a=D0["c8_front_min"], b=D0["c8_front_max"], runs=", ".join(f"{np.ceil(1e3 * x) / 1e3:.3f}" for x in src["phi_bound"]))
say("The runs hardly fix $D_J$ from above either: 100 times lower, it changes $F_b$ of the printed shell by <<a:+.1f>> % (413 K) and <<b:+.1f>> % (346 K). "
    "With that $D_J$ the printed $k_D$ gives $\\phi_J$ from <<c:.1f>> to <<d:.1f>> (1500 kg/m³, mean radius), between the two edges of R1. "
    "The fit is insensitive to $D_J$ around and above the printed value; it does not say what $D_J$ is.", a=100 * src["dj_changes"][0], b=100 * src["dj_changes"][1],
    c=D0["phi_low_dj_min"], d=D0["phi_low_dj_max"])

# %% [markdown]
# ### R4. The source's models rebuilt, and the panels of Fig. 3

# %%
fig, ax = plt.subplots(figsize=(6.8, 3.9))
xx = np.linspace(1, 0, 200)
for k, tk in enumerate(np.unique(DATA["fig6"][:, 0])[::-1]):
    i = int(np.abs(M.T - tk).argmin())
    ax.plot(M.shell_time(i, xx)[0], xx, f"C{k}-", label=f"run {i + 1}, {M.T[i]:g} K")
    d = DATA["fig6"][DATA["fig6"][:, 0] == tk]
    ax.plot(d[:, 2], d[:, 1], f"C{k}o", ms=4)
ax.set(xlabel="time (min)", ylabel="core radius $r^j/R$", title="Fig. 6: page (lines) and DIGITISED curves of the paper (dots)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("The largest relative deviation in time over the <<n:d>> digitised points of Fig. 6 is <<a:.1f>> %, <<b:.1f>> % and <<c:.1f>> % for a density of 1000, 1500 and 2500 kg/m³. The page's shell model "
    "is the paper's to that accuracy, and the missing density hardly matters.", n=len(DATA["fig6"]), a=100 * src["fig6"][1000.0], b=100 * src["fig6"][1500.0], c=100 * src["fig6"][2500.0])
_cap = M.study_source(replace(C0, as_captioned=True), DATA)["ads"]
say("**Fig. 3.** Equation (50) turns a breakthrough curve into the adsorbed amount $a_J^*$ (with the exit taken as zero until 10 min before the first point). As assigned here it gives <<a:.3f>> and <<b:.4f>> mol/kg at 413 and 346 K, "
    "against 0.513 and 0.449 in Table 2. With the panels as captioned it gives <<c:.3f>> and <<d:.3f>>. The feed times $\\tau$ (<<e:.0f>> and <<f:.0f>> min) agree with "
    "the steep rise of panels b and a. The panels are therefore exchanged against the caption.",
    a=src["ads"][0], b=src["ads"][3], c=_cap[0], d=_cap[3], e=M.constants(0)["tau"], f=M.constants(3)["tau"])

# %%
C1 = M.study_curve1(C0, DATA)
print("temperature  points  rms of the measured benzene from: curve 1 as drawn   two types from Table 3")
for i in M.RUNS:
    print(f"{M.T[i]:7g} K {C1[i]['n']:8d} {C1[i]['drawn']:47.3f} {C1[i]['table3']:24.3f}")
say("**The curve the authors drew.** The two-type curves of this page are computed from Table 3. The authors' own curve 1 in Fig. 2 (DIGITISED) lies closer to the measured benzene at both temperatures. "
    "At 346 K it runs up to <<a:.2f>> above the curve from Table 3, and a factor <<b:.2f>> on the printed $k_w$ reproduces it (rms <<c:.3f>>); at 413 K no factor on $k_w$ brings the two closer than an rms of <<d:.3f>>. "
    "So curve 1 of Fig. 2, like the activities of Fig. 4 (R6), does not follow from Table 3 as this page reads it, while the curves of Fig. 6 do. Which constants the authors plotted is not established.",
    a=D0["curve1_above_346"], b=D0["curve1_factor_346"], c=D0["curve1_left_346"], d=D0["curve1_left_413"])

# %% [markdown]
# ### R5. The three printed models on the exit curves (DIGITISED)

# %%
MODELS = M.study_models(C0, DATA)
print("temperature  model                     rms thiophene  rms benzene      F_a      F_b")
for i in M.RUNS:
    for k, lab in (("two", "two types (printed)"), ("uniform", "one type, uniform (printed)"), ("shell", "shell (printed, 1500 kg/m3)")):
        v = MODELS[i, k]
        print(f"{M.T[i]:7g} K    {lab:28s} {v[0]:8.4f} {v[1]:13.4f} {v[2]:10.5f} {v[3]:8.5f}")

# %% [markdown]
# As the authors found, the two-type model is the best of the three printed ones at both temperatures and with both weightings. The other two change places with the weighting: with the weights as printed the shell scores lower than one uniform type, with weights b higher. No model here comes near the reading error of about 0.01.
#
# ### R6. One type of sites with a front, in the reactor (DIGITISED)
#
# The scan covers $\phi_J$ from 0.5 to 80 and the sharp-front limit, Da up to $10^5$ and $\delta$ from 0.03 to 3. For sharp fronts the misfit has several narrow minima in Da,
# because the steep end of the breakthrough passes one measured point after another; a scan of about ten values of Da can miss them. The page
# uses 400 values and refines the four lowest minima.

# %%
print("lowest misfit of the one-site family over that of the printed two-type model (cells doubled, 192 exposures)")
print("constants refitted to each run: one-site family phi_J and Da at each delta; two-type model none (as printed)")
print("temperature  delta   ratio a   ratio b   best point for b: phi_J    Da (Da_D for phi_J = inf)")
for i in M.RUNS:
    for d in M.DELTAS:
        b = SCAN["best"][i, d, "b"]
        print(f"{M.T[i]:7g} K   {d:5g} {RATIO['ratio'][i, d, 'a']:9.2f} {RATIO['ratio'][i, d, 'b']:9.2f} {b[0]:22g} {b[2]:12.4g}   {b[3]}")
ends = [(M.T[k[0]], k[1], k[2]) for k, v in SCAN["best"].items() if v[3] != "interior"]
print("best points at an end of the Da range:", "; ".join(f"{a:g} K delta {b:g} weight {c}" for a, b, c in ends) or "none")

# %%
fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex="row")
BEST = {}
for r, i in enumerate(M.RUNS):
    pt = SCAN["best"][i, 0.3, "b"]
    BEST[i] = M.curve_at(i, pt, 0.3, n_exp=192)
    two, uni = M.curve_two_type(i), M.curve_uniform(i)
    for a, col, ob, lab in ((ax[r, 0], 2, 1, "benzene"), (ax[r, 1], 1, 0, "thiophene")):
        a.plot(*DATA["obs"][i][ob], "ko", ms=4, label="measured (DIGITISED)")
        for c, st, nm in ((two, "C0-", "two types (printed)"), (uni, "C2--", "one type, uniform (printed)"),
                          (BEST[i], "C3-", "one type with a front, best, $\\delta$ = 0.3")):
            a.plot(c[:, 0], c[:, col], st, label=nm)
        if ob == 1:
            a.plot(*DATA["curve1"][i], "C0x", ms=5, label="two types as drawn by the authors (DIGITISED)")
        a.set(xlim=(0, 360 if i == 0 else 340), ylim=(-0.02, 1.05), title=f"{M.T[i]:g} K, {lab}", ylabel="exit over inlet")
for a in ax[1]:
    a.set_xlabel("time (min)")
ax[0, 0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**Not an effect of one point.** With one point left out at a time, at the best points for $\\delta$ = 0.3 and 1 (weights b), the ratio stays between "
    "<<a:.2f>> and <<b:.2f>> at 413 K and between <<c:.2f>> and <<d:.2f>> at 346 K.",
    a=min(RATIO["loo"][0, d][0] for d in (0.3, 1.0)), b=max(RATIO["loo"][0, d][1] for d in (0.3, 1.0)),
    c=min(RATIO["loo"][3, d][0] for d in (0.3, 1.0)), d=max(RATIO["loo"][3, d][1] for d in (0.3, 1.0)))
_ii, _sk = M.apparent_ratios(APPARENT, RATIO["two"])
_hy = M.hydrogen_ratios(HYDROGEN, DATA)
say("**Other readings.** (i) If the printed constants of (39) already contain the diffusion resistance of the fresh pellet, the intrinsic rate is higher; the lowest ratio (two constants refitted against the printed two-type model) over both weights and $\\delta$ = 0.3 and 1 is then "
    "<<a:.2f>> (413 K) and <<b:.2f>> (346 K). This scan is coarse (six values of Da per $\\phi_J$, no refinement), and <<s:d>> and <<t:d>> of its <<n:d>> points per temperature are left out because the grid cannot "
    "resolve them ($\\phi_B$ above 200). (ii) With $P_H=P$ and $\\delta$ = 0.3 ($\\phi_J$ = 8, 20, 40 and the sharp limit) the lowest ratios are <<c:.2f>> and <<d:.2f>>.",
    a=min(v for k, v in _ii.items() if k[0] == 0), b=min(v for k, v in _ii.items() if k[0] == 3), s=_sk[0], t=_sk[3], n=len(APPARENT) // 2,
    c=min(v for k, v in _hy.items() if k[0] == 0), d=min(v for k, v in _hy.items() if k[0] == 3))

# %% [markdown]
# **What the verdict rests on.** Apart from the other readings, all ratios so far hold the main reaction ($k_w$, $K$) and the capacity $a_J^*$ at the printed values. With the printed site constants the rate on the fresh catalyst decides which model scores lower at 413 K,
# and the paper holds a second source for it.

# %%
_n = lambda i, k: len(FRESH["factors"][i]) if k == "n" else FRESH["at"][i][k]
say("**The fresh rate behind the activities of Fig. 4, without a deactivation model (DIGITISED).** The activity of Fig. 4 is the measured rate over the fresh rate at the same concentration (eqs. (1), (49)); the paper says the fresh rate follows from (39) (p. 385). With the exit benzene of Fig. 2 at the same time it returns the fresh rate: "
    "$k_w/k_{w,printed}=(1-u)(1+\\kappa u)/(M\\,u\\,\\Phi)$. The median over the points with $u>0.03$ and $\\Phi>0.05$ (CHOSEN) is <<a:.2f>> at 413 K (<<n:d>> points, <<b:.2f>> to <<c:.2f>>) and <<d:.2f>> at 346 K "
    "(<<m:d>> points, <<e:.2f>> to <<f:.2f>>). The symbol at $t=0$ of Fig. 2b, read as about <<u:.3f>> and not among the scored points, gives <<g:.2f>> without Fig. 4; the printed law puts it at <<h:.3f>>.",
    a=_n(0, "median"), n=_n(0, "n"), b=_n(0, "low"), c=_n(0, "high"), d=_n(3, "median"), m=_n(3, "n"), e=_n(3, "low"), f=_n(3, "high"), u=M.U_FRESH_346, g=_n(3, "t0"), h=D0["fresh_exit_346"])
say("Table 3 and the plotted activities of the paper therefore disagree. The page names no cause.")
print("uniform poisoning, one type over two types; one constant (the poison rate) refitted to each run in both, gamma and f as printed")
print("temperature   fresh rate over printed    ratio a   ratio b")
for i in M.RUNS:
    for k, lab in (("low", "lowest point"), ("median", "median"), ("t0", "symbol at t = 0"), ("high", "highest point")):
        if k in FRESH["at"][i]:
            print(f"{M.T[i]:7g} K   {FRESH['at'][i][k]:6.2f}  {lab:17s} {FRESH['ratio'][i, k, 'a']:9.2f} {FRESH['ratio'][i, k, 'b']:9.2f}")
print("factor along the run at 346 K, time (min) and value: " + ", ".join(f"{t:.0f}: {x:.2f}" for t, x in zip(FRESH["factors"]["time", 3], FRESH["factors"][3])))
_first = {}
for w, b in FRESH["below"].items():
    k = int(np.argmax(b))
    assert b[k:].all() and not b[:k].any()  # one type scores lower at the last points only
    _first[w] = FRESH["factors"]["time", 3][k]
say("At 413 K one type scores lower over the whole range of the points, with both weightings. At 346 K two types score lower at the median and at the rate of the $t=0$ symbol. But the factor falls along the run, from <<hi:.2f>> to <<lo:.2f>>, where one fresh rate would give a constant, "
    "and at the last <<a:d>> (weights a, from <<ta:.0f>> min) and <<b:d>> (weights b, from <<tb:.0f>> min) of the <<n:d>> points the rate is so low that one type scores lower. The size of each ratio depends strongly on the rate. "
    "A front, whose fresh pellet is slower still, lowers the misfit in one case only: with $\\phi_J$ from 3 to the sharp limit and $\\delta$ = 0.3 and 1, its lowest score at 413 K with weights a is <<e:.2f>> times that at $\\phi_J$ = 0.5. "
    "It is <<f:.2f>> times at 346 K with weights a, and <<c:.2f>> (413 K) and <<d:.2f>> (346 K) times with weights b (the front has the constant $\\phi_J$ more).",
    hi=D0["kwfig_high_346"], lo=D0["kwfig_low_346"], ta=_first["a"], tb=_first["b"], a=D0["kwfig_turned_a_346"], b=D0["kwfig_turned_b_346"], n=D0["kwfig_points_346"], c=D0["kwfig_front_b_413"], d=D0["kwfig_front_b_346"], e=D0["kwfig_front_a_413"], f=D0["kwfig_front_a_346"])
_ft = {(w, t): D0[f"kwfig_front_{w}_{t}"] * D0[f"kwfig_ratio_{w}_{t}"] for w in "ab" for t in (413, 346)}  # front over two types, printed site constants
assert max(_ft["a", 413], _ft["b", 413]) == D0["kwfig_front_two_413"] < 1 < min(_ft["a", 346], _ft["b", 346])
say("**With the printed site constants a front fits better than two types at 413 K.** At the median fresh rate its lowest score is <<a:.2f>> (weights a) and <<b:.2f>> (weights b) times that of two types, "
    "the product of the front's factor above and the ratio of one uniform type to two types. At 346 K it is <<c:.2f>> and <<d:.2f>> times, so two types fit better there. "
    "The front has one constant more ($\\phi_J$), and its fresh pellet is slower than the figures give. With its fresh pellet at the rate of the figures its lowest score at 413 K is <<e:.2f>> (weights a) and <<f:.2f>> (weights b) times that of these two types; with refitted site constants as well, two types fit better in all four cases (below).",
    **{k: D0[f"matched_{w}_413"] / D0[f"shared_ratio_{w}_413"] * D0[f"kwfig_ratio_{w}_413"] for k, w in (("e", "a"), ("f", "b"))},
    a=_ft["a", 413], b=_ft["b", 413], c=_ft["a", 346], d=_ft["b", 346])

# %%
print("two types refitted with one gamma and one f for both runs and Da per run (4 constants for two runs), at the fresh rate named")
print("one type: uniform, Da per run (2 constants); front: phi_J and Da per run (4 constants), best of delta 0.3 and 1")
print("fresh rate               weight  gamma      f    one/two 413 K  346 K    front/two 413 K  346 K")
for rate, lab in (("median", "median of the figures"), ("top", "highest point, t = 0"), ("printed", "as printed (Table 3)")):
    for w in "ab":
        g, f = SHARED["sites"][rate, w]
        end = "".join(f"{D0[f'shared_front_ratio_{w}_{t}']:12.2f}" for t in (413, 346)) if rate == "median" else ""
        print(f"{lab:24s} {w:>5s} {g:7.2f} {f:6.2f} {SHARED['ratio'][rate, w, 0]:12.2f} {SHARED['ratio'][rate, w, 3]:9.2f} {end}")
print("gamma, f and Da refitted to each run (3 constants per run), median rate, weights b: one/two "
      f"{D0['refit_fresh_b_413']:.1f} (413 K) and {D0['refit_fresh_b_346']:.1f} (346 K); site constants different for each run, not a physical model")
say("**Two types with refitted site constants.** The page minimises the sum over the two runs of the misfit over the misfit with the printed $\\gamma$ and $f$. At the fresh rates of the figures two types then score lower than one uniform type in both runs and with both weightings. "
    "A front has as many constants as the shared two-type fit, and $\\delta$ is scanned on top; benzene diffusion slows its fresh pellet below the rate the two types are given. Its lowest score is <<a:.2f>> (weights a) and <<b:.2f>> (weights b) times that of two types at 413 K, and <<c:.2f>> and <<d:.2f>> times at 346 K. "
    "Only the first is a front: with weights b the best member of the family is $\\phi_J$ = 0.5, the uniform end, and at 346 K with weights a the misfit hardly depends on $\\phi_J$. "
    "With weights a at 413 K the front is as good within the reading error, though with a slower fresh pellet (next paragraph), and at $\\delta$ = 0.1, outside the physical range, it is better (<<e:.2f>> times). "
    "The site constants depend on the fresh rate: at the printed rate the same fit gives $\\gamma$ = <<g:.2f>> and $f$ = <<f:.2f>> (weights b), at the median rate of the figures <<h:.2f>> and <<k:.2f>>.",
    a=D0["shared_front_ratio_a_413"], b=D0["shared_front_ratio_b_413"], c=D0["shared_front_ratio_a_346"], d=D0["shared_front_ratio_b_346"], e=D0["shared_front_stress_a_413"],
    g=D0["shared_gamma_printed_b"], f=D0["shared_f_printed_b"], h=D0["shared_gamma_b"], k=D0["shared_f_b"])

# %%
print("one type with a front, fresh pellet at the median rate of the figures, over two types with the shared site constants (best of delta 0.3 and 1)")
print("temperature  weight  one uniform type" + "".join(f"{'phi_J = ' + format(p, 'g'):>14s}" for p in M.MATCHED_PHIS))
for i in M.RUNS:
    for w in "ab":
        print(f"{M.T[i]:7g} K {w:>9s} {SHARED['ratio']['median', w, i]:17.2f}" + "".join(f"{v:14.2f}" for v in M.matched_ratios(MATCHED, SHARED, i, w).values()))
say("**The front at the same fresh rate.** Here the intrinsic rate is raised until the fresh pellet, with its diffusion resistance, has the rate of the figures. The advantage of the front at 413 K with weights a is then gone: its lowest score over $\\phi_J$ = 3, 8 and the sharp limit is <<a:.2f>> times that of two types "
    "(<<s:.2f>> for the sharp limit), against <<u:.2f>> for one uniform type. In the other three cases it is <<b:.2f>> (413 K, weights b), <<c:.2f>> and <<d:.2f>> (346 K, weights a and b).",
    a=D0["matched_a_413"], s=D0["matched_sharp_a_413"], u=D0["shared_ratio_a_413"], b=D0["matched_b_413"], c=D0["matched_a_346"], d=D0["matched_b_346"])
say("**Reading errors.** With every point of both runs moved at random by the reading errors of Figs. 2 and 3 (standard deviations <<x:g>> min and <<y:g>>; <<n:d>> draws, fixed seed, fresh rate held), the factor <<h:.2f>> of the front with the slower fresh pellet lies between <<l:.2f>> and <<m:.2f>>. "
    "The points do not tell on which side of 1 it is. The same draws leave one uniform type above two types: its lowest ratio over the draws is <<u:.2f>>.",
    x=M.READING[0], y=M.READING[1], n=len(READING), h=D0["shared_front_ratio_a_413"], l=D0["reading_low_413"], m=D0["reading_high_413"], u=D0["reading_uniform_low_413"])

# %% [markdown]
# **Sensitivity: constants of the main reaction and the capacity refitted.** The next table frees them, one or two at a time, for **uniform** poisoning, which is
# the limit $\phi_J\to0$ of the one-site family, and gives the two-type model the same freedom ($\gamma$ and $f$ stay as printed). In every row both models have the poison rate and the listed constants
# refitted to each run: one, two or three constants on each side.

# %%
print("F_b over that of the printed two-type model; in brackets the fitted factors on the freed constants")
print(f"{'freed constants':20s}" + "".join(f"{h:>30s}" for h in ("413 K, one type", "413 K, two types", "346 K, one type", "346 K, two types")))
for lab in M.FREE:
    row = ""
    for i in M.RUNS:
        for m in ("one", "two"):
            v = FREE[i, m, lab, "b"]
            fac = " (" + ", ".join(f"{x:.2f}" for x in v[2:]) + ")" if len(v) > 2 else ""
            row += f"{format(v[0] / RATIO['two'][i, 'b'], '.2f') + fac:>30s}"
    print(f"{lab:20s}{row}")

# %%
say("With $k_w$ free, uniform poisoning of one type scores <<a:.2f>> and <<b:.2f>> times the printed two-type model (weights b; <<aa:.2f>> and <<bb:.2f>> with weights a), with $k_w$ "
    "at <<fa:.2f>> and <<fb:.2f>> of its printed value: two constants refitted against none. With $k_w$ and the poison rate refitted in both models the ratios are <<c:.2f>> and <<d:.2f>> (weights a: <<ca:.2f>> and <<da:.2f>>).",
    a=D0["free_kw_b_413"], b=D0["free_kw_b_346"], aa=D0["free_kw_a_413"], bb=D0["free_kw_a_346"], fa=D0["free_kw_factor_413"], fb=D0["free_kw_factor_346"],
    c=D0["free_kw_both_b_413"], d=D0["free_kw_both_b_346"], ca=D0["free_kw_both_a_413"], da=D0["free_kw_both_a_346"])
say("These refitted factors are lower than the fresh rate of the figures. At 346 K the factor is also too low for the data: from Fig. 2 alone it puts the largest activity at <<q:.2f>>, above 1, and the exit benzene of the fresh catalyst at "
    "<<r:.3f>> against the <<u:.3f>> read at $t=0$. At 413 K the corresponding <<p:.2f>> rests on one point with $u$ below the cut of 0.03, so there only the fresh rate of the figures speaks against it. They are a sensitivity test, not an admissible alternative.",
    p=D0["free_activity_413"], q=D0["free_activity_346"], r=D0["free_exit_346"], u=M.U_FRESH_346)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.1))
for i, c in zip(M.RUNS, ("C0", "C1")):
    pr = [z for z in SCAN["profile"][i, 1.0, "b"] if np.isfinite(z[0])]
    ax[0].semilogx([z[0] for z in pr], [z[1] / RATIO["two"][i, "b"] for z in pr], c + "o-", label=f"{M.T[i]:g} K, $k_w$ as printed")
    fr = [z for z in FRESH_FRONT[i][1.0, "b"] if np.isfinite(z[0])]
    ax[0].semilogx([z[0] for z in fr], [z[1] / RATIO["two"][i, "b"] for z in fr], c + "s:", label=f"{M.T[i]:g} K, $k_w$ times {D0[f'kwfig_{int(M.T[i])}']:.2f} (Figs. 2, 4)")
ax[0].axhline(1, color="0.4", ls="--", lw=1)
ax[0].set(xlabel="poison modulus $\\phi_J$", ylabel="best $F_b$ over that of the printed two-type model", title="$\\delta$ = 1, Da refitted", ylim=(0, 9.5))
ax[0].legend(fontsize=8, loc="upper right")
d5 = raw["fig5-activity"]
for k, (tk, g) in enumerate(d5.groupby("temperature_K", sort=False)):
    ax[1].plot(g.Phi, g.Phi_c, "os^vD"[k], ms=4, color=f"C{k + 4}", label=f"{tk:g} K (DIGITISED)")
p = np.linspace(0, 1, 200)
ax[1].plot(p, C0.gamma * p + (1 - C0.gamma) * p**C0.f, "k-", label="two types, eq. (28)")
ax[1].plot([0, 1], [0, 1], "k:", lw=1, label="one type, uniform")
for i, c in zip(M.RUNS, ("C0", "C1")):
    ax[1].plot(BEST[i][:, 4], BEST[i][:, 3], c + "--", label=f"front, best at {M.T[i]:g} K, $\\delta$ = 0.3")
ax[1].set(xlabel="activity $\\Phi$ from the rate, eq. (49)", ylabel="free fraction $\\Phi_c$", title="Fig. 5: scored below")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %% [markdown]
# In the right panel the activity of the front curves is the rate over the fresh rate without diffusion resistance, so they start below 1.

# %%
F5 = M.study_fig5(C0, DATA, SHARED)
_r = lambda k: dict(lo=min(v[k] for v in F5.values()), hi=max(v[k] for v in F5.values()))
print("rms deviation of the free fraction in Fig. 5 (DIGITISED) at the measured activity")
print("run   T/K   two types, eq. (28)   one type, uniform   sharp front   its phi_B   two types refitted (a, b)")
for i, v in F5.items():
    print(f"{i + 1:3d} {M.T[i]:6.1f} {v[0]:20.3f} {v[1]:19.3f} {v[2]:13.3f} {v[3]:11.2f} {v[4]:14.3f} {v[5]:7.3f}")
_w = [f"{M.T[i]:g}" for i in sorted(F5, key=lambda i: M.T[i]) if F5[i][2] < F5[i][0]]
say("**Fig. 5 needs no exit curve and no poison rate.** The rms deviation in $\\Phi_c$ of eq. (28), whose two constants the authors fitted to these points of all runs, is <<a:.2f>> to <<b:.2f>> over the five runs, that of "
    "uniform poisoning of one type ($\\Phi_c=\\Phi$, no constant) <<c:.2f>> to <<d:.2f>>. A sharp front with a first-order reactant and one modulus $\\phi_B$ fitted to each run gives <<e:.2f>> to <<f:.2f>>: "
    "lower than two types at <<w>> K, not in the other <<n:d>> runs. This front is an approximation, because it has no thickness and the rate law (39) is not first order in benzene at any of these temperatures.",
    a=_r(0)["lo"], b=_r(0)["hi"], c=_r(1)["lo"], d=_r(1)["hi"], e=_r(2)["lo"], f=_r(2)["hi"], w=" and ".join(_w), n=len(F5) - len(_w))
say("One uniform type is worse than two types in <<a:d>> of the <<n:d>> runs with the printed $\\gamma$ and $f$, and in <<b:d>> (weights a) and <<c:d>> (weights b) with the pair refitted to the exit curves, which no point of Fig. 5 entered. "
    "The refitted pairs describe Fig. 5 worse than the printed pair in <<pa:d>> (weights a) and <<pb:d>> (weights b) of the runs. "
    "The sharp front, with its own constant for each run, is better than the refitted pair in <<d:d>> and <<e:d>> of them. So Fig. 5 speaks against uniform poisoning of one type, not against a front.",
    a=D0["fig5_uniform_worse_printed"], n=len(F5), b=D0["fig5_uniform_worse_shared_a"], c=D0["fig5_uniform_worse_shared_b"], d=D0["fig5_front_wins_shared_a"], e=D0["fig5_front_wins_shared_b"],
    pa=sum(v[4] > v[0] for v in F5.values()), pb=sum(v[5] > v[0] for v in F5.values()))

# %%
_sp = [max(v[1] for v in FRESH_FRONT[i][1.0, "b"]) / min(v[1] for v in FRESH_FRONT[i][1.0, "b"]) for i in M.RUNS]
FLAT = M.study_flat(C0, DATA, SCAN)["flat"]
UNI = M.study_uniform(DATA)
say("**Where the poison sits.** With $k_w$ as printed and Da refitted at each $\\phi_J$ ($\\delta$ = 1), the best $F_b$ varies by a factor <<a:.3f>> at 413 K and <<b:.3f>> at 346 K over $\\phi_J$ from 0.5 to 80. With $k_w$ at the median "
    "fresh rate of the figures it varies by <<c:.2f>> and <<d:.2f>> over the values drawn and the sharp limit. At $\\delta$ = 1 the joint misfit hardly tells where the poison sits; at smaller $\\delta$ it tells more.",
    a=FLAT[0], b=FLAT[3], c=_sp[0], d=_sp[1])
say("The thiophene curve alone, which does not depend on the main reaction, also prefers the uniform end: its best rms deviation is <<a:.4f>> at $\\phi_J$ = 0.5 against at least <<b:.4f>> for $\\phi_J$ from 8 up at 413 K, and "
    "<<c:.4f>> against at least <<d:.4f>> at 346 K (capacity as printed).", a=D0["thio_uniform_413"], b=np.floor(1e4 * D0["thio_sharp_413"]) / 1e4, c=D0["thio_uniform_346"], d=np.floor(1e4 * D0["thio_sharp_346"]) / 1e4)
say("For the uniform law the printed poison rate (Da = <<p:.1f>> and <<q:.1f>>) minimises neither weighting on these points: weights b give Da = <<b1:.0f>> and <<b2:.0f>>, the thiophene curve alone <<t1:.0f>> and <<t2:.0f>>, and "
    "with weights a the misfit still falls at the end of the scan, Da = 10⁵.", p=M.constants(0)["Da"], q=M.constants(3)["Da"], b1=UNI[0, "b"][1], b2=UNI[3, "b"][1], t1=UNI[0, "thiophene"][1], t2=UNI[3, "thiophene"][1])

# %% [markdown]
# ## Validation
#
# 1. **Second route.** Finite volumes against the collocation rows of the check table.
# 2. **Orders, two definitions.** From successive differences (which the window applies to) and against the collocation value.
# 3. **Time march.** The original system, $c$ and $s$ as unknowns, marched in pymrm by backward Euler with `NumJac((n, 2))`. It does not use the reduction to $W$; it shares the grid and the diffusion operator.
# 4. **Identity.** Wall flux against volume integral of the uptake. This holds by construction of the finite volumes and tests nothing but the volumes and the solve.
# 5. **Grid of the scan.** The best points solved directly, with the cells doubled and the exposures doubled.

# %%
num = M.study_numerics(C0, REF)
print("alpha at FC on 100, 200, 400, 800 cells:", " ".join(f"{v:.9f}" for v in num["ladder"]))
print("  orders from successive differences    :", " ".join(f"{v:.3f}" for v in num["orders"]))
print("  orders against the collocation value  :", " ".join(f"{v:.3f}" for v in num["orders_ref"]))
print(f"  finest difference over round-off: above 1e3 (here {num['c2_over_roundoff']:.0e})")
print(f"extrapolated values against collocation, largest relative gap of six: below 1e-6 (here {num['c1_gap']:.1e})")
print("alpha at TC by the march, 50, 100, 200 steps:", " ".join(f"{v:.7f}" for v in num["march_values"]), f"; W form on the same grid {num['march_ref']:.7f}")
print(f"  order from successive differences {num['c3_order']:.3f}; against the W form", " ".join(f"{v:.3f}" for v in num["march_orders_ref"]))
print(f"  extrapolated march against the W form: {num['c3_gap']:.1e} relative")
print(f"identity, wall flux against volume integral: below 1e-10 (here {num['id_flux']:.0e})")
print(f"best points of the scan, relative change of F: cells doubled {GRID['grid_change']:.1e}, exposures doubled {GRID['exposure_change']:.1e}, spline against direct solve {GRID['spline_change']:.1e}")
print(f"cells per front thickness R/phi_J in the scan: at least {min(M.cells(p) / p for p in M.PHIS if np.isfinite(p)):.0f}")
print(f"benzene solves stayed inside [0, 1] to {M.U_SLACK:g}; failed solves: {M.STATS['failed']}")

# %% [markdown]
# TC is $\phi_J=5$, $\theta=3$; FC is $\phi_J=20$, $\theta=30$.
#
# ### Claims and break table

# %%
V = lambda r: dict(rtol=r)
CH, DG = "chosen", "DIGITISED points"
SPEC = [
    ("c1_gap", "bound", dict(max=1e-6, basis="tolerance", note="finite volumes extrapolated from 200 and 400 cells against collocation, 6 values")),
    ("c2_order_min", "bound", dict(min=1.9, max=2.1, basis="theory", note="orders from successive differences")),
    ("c2_order_max", "bound", dict(min=1.9, max=2.1, basis="theory", note="the same, largest")),
    ("c2_over_roundoff", "bound", dict(min=1e3, basis="tolerance", note="finest difference over the gap between two linear solvers")),
    ("c3_gap", "bound", dict(max=5e-5, basis="tolerance", note="time march extrapolated in the step against the W form, 100 cells")),
    ("c3_order", "bound", dict(min=0.95, max=1.05, basis="theory", note="backward Euler")),
    ("id_flux", "bound", dict(max=1e-10, basis="identity", note="wall flux = volume integral, by construction")),
    ("c4_phi", "value", V(1e-3)), ("c5_phi", "value", V(2e-3)),
    ("c6_uniform", "bound", dict(min=0.99, max=1.0, basis="theory", note="error over phi_J^2/60 at 0.3")),
    ("c6_shell", "bound", dict(min=1.66, max=1.677, basis="theory", note="phi_J times error at 80; limit 1.6769")),
    ("c7_phi", "value", V(1e-3)), ("c7_uniform", "value", V(1e-6)), ("c7_sharp", "value", V(1e-6)),
    ("c8_front_min", "bound", dict(min=5.0, basis=CH, note="D_J/(k_S R), smallest of 5 runs")), ("c8_front_max", "value", V(1e-6)),
    ("c9_bound", "bound", dict(max=1.80, basis=CH, note="largest phi_J from printed constants; 1.80 is the uniform edge")),
    ("c10_dev", "bound", dict(max=0.04, basis=CH, note="Fig. 6, 21 " + DG + ", three densities")),
    ("c11_dev", "bound", dict(max=0.03, basis=CH, note="a_J* from eq. (50) against Table 2, " + DG)),
    ("c11_aj_413", "value", V(1e-6)), ("c11_aj_346", "value", V(1e-6)),
    ("c12_min", "bound", dict(min=2.0, basis=CH, note="one-site over two-type misfit, delta 0.3 to 3, both weights and runs, main reaction as printed; " + DG)),
    ("c12_wide", "bound", dict(min=2.0, basis=CH, note="the same from delta 0.03; threshold carried over from c12_min")),
    ("c13_min", "bound", dict(min=2.0, basis=CH, note="leave one of the " + DG + " out, delta 0.3 and 1")),
    ("c14_spread", "bound", dict(max=1.10, basis=CH, note="best F_b over phi_J 0.5 to 80, delta 1, main reaction as printed")),
    ("c15_change", "bound", dict(max=0.05, basis=CH, note="F_b of the printed shell with D_J/100")),
    ("grid_change", "bound", dict(max=0.01, basis=CH, note="F at the best points, cells doubled")),
    ("exposure_change", "bound", dict(max=0.02, basis=CH, note="the same, exposures doubled")),
    ("spline_change", "bound", dict(max=0.01, basis=CH, note="the same, spline against direct solve")),
    ("read_ii_min", "bound", dict(min=2.0, basis=CH, note="lowest ratio, kinetics with the fresh resistance in them, coarse scan")),
    ("read_hydrogen_min", "bound", dict(min=2.0, basis=CH, note="lowest ratio with P_H = P, delta 0.3")),
    ("read_ii_skipped_413", "exact", dict(note="points with phi_B above 200, of 72")), ("read_ii_skipped_346", "exact", dict(note="the same at 346 K")),
]
SPEC += [(k, "value", V(1e-3)) for k in D0 if re.match(r"c12_(wide_)?[ab]_|c13_\d", k)]
SPEC += [(k, "value", V(1e-4)) for k in D0 if k.startswith(("r5_", "thio_", "fresh_"))]
SPEC += [(k, "value", V(2e-3)) for k in D0 if k.startswith(("free_", "refit_"))]
SPEC += [("kwfig_sign_413", "bound", dict(max=1.0, basis=CH, note="one over two types, largest over the fresh rates of the " + DG + " and both weights; one constant refitted in each")),
         ("kwfig_sign_346", "bound", dict(min=1.0, basis=CH, note="the same, smallest over the median and the t = 0 symbol"))]
SPEC += [("kwfig_front_two_413", "value", dict(rtol=2e-3, note="front (phi_J from 3 up) over two types at the median fresh rate, printed site constants, 413 K: larger of the two weightings"))]
SPEC += [(f"kwfig_front_b_{t}", "bound", dict(min=1.0, basis=CH, note="phi_J from 3 up over phi_J = 0.5, F_b at the median fresh rate")) for t in (413, 346)]
SPEC += [(k, "exact", dict(note=DG)) for k in D0 if re.match(r"kwfig_(points|turned)_|fig5_(front_wins|uniform_worse)", k)]
SPEC += [(k, "bound", dict(min=1.0, basis=CH, note="one type over two types with one refitted gamma and f for both runs, median fresh rate; " + DG))
         for k in D0 if re.match(r"shared_(front_)?ratio_[ab]_", k)]
SPEC += [("edge_uniform_max", "bound", dict(max=0.05, basis=CH, note="activity error of the uniform law at phi_J = 1.8, phi_B 1 to 50, first order"))]
SPEC += [(k, "value", V(1e-3)) for k in D0 if k.startswith(("edge_shell_", "phi_low_dj_", "curve1_"))]
SPEC += [("reading_uniform_low_413", "bound", dict(min=1.0, basis=CH, note="one uniform type over two types (shared site constants, weights a, 413 K), lowest over the reading-error draws"))]
SPEC += [(k, "value", V(1e-2)) for k in D0 if k.startswith("reading_") and k != "reading_uniform_low_413"]
SPEC += [(k, "value", V(2e-3)) for k in D0 if re.match(r"kwfig_|fig5_|shared_|matched_", k) and k not in {n for n, _, _ in SPEC}]
assert sorted(n for n, _, _ in SPEC) == sorted(D0), set(D0) ^ {n for n, _, _ in SPEC}
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, int(D0[name]) if kind == "exact" else float(D0[name]), **opt)

# %%
R = lambda **k: replace(C0, **k)
ROWS = [  # (label, configuration, studies rerun)
    ("cylinder instead of sphere, finite-volume route only", R(nu_route=1), ("numerics",)),
    ("wall value a full cell from the last centre, finite-volume route only", R(wall=1.0), ("numerics",)),
    ("round-off companion stored in single precision", R(companion_single=True), ("numerics",)),
    ("march: free sites left out of the sink of c", R(march_sites=False), ("numerics",)),
    ("march: trapezoidal rule instead of backward Euler", R(march_implicit=0.5), ("numerics",)),
    ("cell volumes by the midpoint rule in the identity", R(exact_volumes=False), ("numerics",)),
    ("cylinder instead of sphere, pellet and limit laws", R(nu=1), ("limits",)),
    ("sensitivity: activity at half poisoning with phi_B = 6 instead of 5", R(phi_b_half=6.0), ("half",)),
    ("no diffusion resistance for the reactant (both ends 0.5, so no crossing)", R(benzene_diffusion=False), ("half",)),
    ("D_J,inf 1000 times smaller", R(dj_factor=1e-3), ("source", "models")),
    ("sensitivity: insensitivity tested with D_J/1000 instead of D_J/100", R(dj_cut=1000.0), ("source",)),
    ("sensitivity: density 1000 instead of 1500 kg/m3", R(rho=1000.0), ("source", "models")),
    ("panels of Fig. 3 as captioned", R(as_captioned=True), ("source", "models", "thiophene", "free", "refit")),
    ("two-type model with gamma = f = 1 (one type)", R(gamma=1.0, f=1.0), ("models", "ratio", "free", "fig5", "curve1")),
    ("sensitivity: P_H = P in the main reaction", R(hydrogen_total=True), ("models", "free")),
    ("Da kept at its printed value over phi_J 0.5 to 20", R(refit_da=False), ("flat",)),
    ("40 times fewer cells at the best points", R(base_divisor=40), ("grid",)),
    ("12 exposures instead of 96 at the best points", R(n_exposures=12), ("grid",)),
    ("benzene table with 5 nodes instead of 16", R(n_table=5), ("table",)),
    ("sensitivity: coarse reading scan, points left out above phi_B = 100", R(phi_b_max=100.0), ("skipped",)),
    ("free fraction instead of the activity of Fig. 4 in the fresh rate", R(fig4_quantity="Phi_c"), ("fresh",)),
    ("adsorption term left out of the fresh rate from Figs. 2 and 4", R(fig4_kappa=0.0), ("fresh",)),
    ("sensitivity: fresh rate as printed instead of from Figs. 2 and 4", R(fresh_as_printed=True), ("fresh",)),
    ("sensitivity: printed gamma and f kept instead of the shared refit", R(shared_refit=False), ("shared", "reading")),
    ("the same, and two types at the rate of the lowest point", R(shared_refit=False, shared_at_low=True), ("shared",)),
    ("intrinsic rate of the front not raised, so its fresh pellet is slower than the figures", R(matched_rate=False), ("shared",)),
    ("sensitivity: reading errors doubled, 4 draws", R(reading_scale=2.0), ("reading",)),
    ("curve 1 of Fig. 2 read 5 min late", R(curve1_shift=5.0), ("curve1",)),
    ("sensitivity: activity of the limit laws at twice the edge moduli", R(edge_factor=2.0), ("edges",)),
    ("axes of Fig. 5 exchanged", R(fig5_exchanged=True), ("fig5",)),
    ("poisoned instead of free fraction in Fig. 5", R(fig5_poisoned=True), ("fig5",)),
]
claims.define_rows([r for r, _, _ in ROWS])
BREAK = []
for row, cfg, only in ROWS:
    Db = timed("break table", M.claims_from, cfg, only, DATA, REF, BASE)
    BREAK += [(row, n, Db[n], claims.breaks(row, n, Db[n])) for n, _, _ in SPEC if n in Db]

# %%
print(f"{'injected defect or competing reading':<74} failed  examples (claim: value with the defect)")
for r, _, _ in ROWS:
    hit = [(m, x) for q, m, x, c in BREAK if q == r and c]
    print(f"{r:<74} {len(hit):6d}  " + "; ".join(f"{m}: {x:.4g}" for m, x in hit[:3]))
_open = sorted(set(claims.metrics) - {m for _, m, _, c in BREAK if c})
print(f"\n{len(ROWS)} rows; claims that no row fails: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That two types of sites exist: it shows that, with the printed constants of the main reaction, one type with a front fits less well, and that
# at the fresh rate of Figs. 2 and 4 two types with refitted site constants fit better than one. Why that rate and Table 3 disagree. That the poisoning was uniform. That the authors
# chose wrongly. That $D_J$ is a pore diffusivity, or that its value is wrong. Anything about the large pellets for which the paper reports a good shell fit (its reference 6). The verdicts on the exit
# curves rest on two of the five runs.

# %% [markdown]
# ## What pymrm adds
#
# The paper computes the two limits; the resolved pellet between them is added here. pymrm supplies the finite-volume operators in spherical coordinates (`construct_grad`, `construct_div`), `newton` for
# all exposures at once, `NumJac` for the time march, and the checks `find_roots` and `observed_orders`. The reactor enters as a Robin condition of the pellet. The reduction to $W$ is a
# published method (see the published model). The reactor integral, the limits' error laws, the refits (also the shared site constants) and the scoring were made for this page and need no pymrm.

# %% [markdown]
# ## Reuse
#
# - **Choose the limit for the poisoned fraction by $\phi_J$.** R1 gives the two edges for an absolute error of 0.05 in the poisoned fraction of a sphere. Between them solve the $W$ equation; it costs one steady pellet problem per exposure.
# - **For the activity the shell edge is not enough when the reactant is diffusion limited.** The numbers are in the next cell; solve the $W$ equation there as well.
# - **Another feed history:** the pellet part is unchanged, because only the exposure counts, at constant temperature and without hold-up in the pores. Replace the reactor integral.
# - **Another main reaction:** change the rate in `Pellet.benzene` and its derivative, and the closed forms of (39) that go with it (`exit_flat`, the activity in `curve_one_site` and `curve_sharp`, `fresh_from_figures`). The start from $u=0$ relies on a concave, increasing rate with a finite slope at zero.
# - **Fitting such runs:** measure the rate on the fresh catalyst first, because the site constants depend on it. Compare models at an equal number of constants and the same fresh-pellet rate, with one set of site constants for all runs. Scan Da densely when the front is sharp. At a large Da also double the number of exposures (`n_exposures`) until the score stays the same: the breakthrough is then so steep that the default of 96 can miss it.
# - **Related pages:** `B3.2` and `B3.4` (the same exposure method for gas-solid reactions), `B3.1` (a sharp front without catalysis), `B1.1` (a pellet with uniform activity), `B2.2` and `B2.3` (deactivation without a pellet interior).

# %%
say("At $\\phi_J$ = 33.1, where a sharp shell errs by 0.05 in the poisoned fraction, it errs at equal exposure by up to <<a:.2f>> in the activity for $\\phi_B$ = 5 and by <<b:.2f>> for $\\phi_B$ = 20 (first-order reactant, fixed surface concentration). "
    "At $\\phi_J$ = 1.8 the uniform law errs by at most <<c:.3f>> in the activity for $\\phi_B$ = 1, 5, 20 and 50.", a=D0["edge_shell_phiB5"], b=D0["edge_shell_phiB20"], c=D0["edge_uniform_max"])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

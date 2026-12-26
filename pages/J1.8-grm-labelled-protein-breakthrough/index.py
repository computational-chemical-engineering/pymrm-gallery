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
# title: "How early a labelled protein leaves an ion-exchange column depends on the column (model of von Lieres and Andersson, 2010)"
# description: "In a calculated ion-exchange column a labelled protein that binds less than the native one leaves earlier: far ahead in the column of the paper, almost together with the native protein in the same column without dispersion, film and bead resistance. The ratio of the areas above the two curves is the same in all these columns."
# categories: [sec:J, struct:S4, struct:S8, struct:S10, tier:T1, data:tier4]
# date: 2026-12-25
# ---
#
# # How early a labelled protein leaves an ion-exchange column depends on the column (model of von Lieres and Andersson, 2010)
#
# **Catalog ID:** `J1.8` · **Structures:** `S4`, `S8`, `S10` · **Tier:** T1
#
# To see a protein inside the beads of a chromatography column, a few of its molecules are given a fluorescent dye, the
# label. A label can change how strongly the molecule binds. Von Lieres and Andersson calculate a column that is fed with
# lysozyme, a small protein, of which a few molecules are labelled and bind less. This page rebuilds that calculation from the
# printed equations and asks how much earlier than the native (unlabelled) protein the labelled one leaves, and what the
# difference depends on. In this column the label is far ahead; with the same binding but no dispersion, film or bead
# resistance it would leave almost together with the native protein.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.8-grm-labelled-protein-breakthrough"  # equals the page directory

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
# Imports. pymrm (in model.py): the operators, NumJac, newton and checks.find_roots.
import contextlib
import io
import re
import time
import warnings
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.optimize import brentq
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Markdown whose numbers ``<<name:format>>`` are filled in by code, so they cannot drift."""
    display(Markdown(re.sub(r"<<(\w+):?([^<>]*)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


# %% [markdown]
# ## Background
#
# **The column.** An ion-exchange column is a tube packed with porous beads that carry charges. Salt ions sit on these charges
# until a protein with several opposite charges takes their place. A salt solution with protein is fed; the beads take the protein up, and for some
# time none leaves. Then the protein **breaks through**: its concentration at the outlet rises to that of the
# feed. The **half-feed time** is the time at which the outlet reaches half the feed concentration. The rise is not
# a step: the liquid mixes along the column (dispersion), and the protein must cross a film of still liquid around the bead and
# diffuse through the pores of the bead.
#
# **The label.** Microscopy of the beads needs a fluorescent dye on some of the protein. If the dyed molecules bind differently, they
# compete with the native ones, and their concentration can rise above that of the feed, an **overshoot**.
#
# **What the paper already says.** The paper is about a fast solver, and the labelled protein is its test case. On p. 1187 it
# states that the interstitial profiles of labeled and native lysozyme "appear quite similar, but the outlet concentration of
# labeled lysozyme temporarily exceeds the feed concentration", that this overshoot "is more pronounced in the mobile and stationary
# phases" (those of the bead), and that it "can be explained by competitive adsorption of labeled and native molecules at the inner
# bead surfaces". It compares with microscopy data in words only: the agreement is qualitative, "but the measured overshoots are less
# sharp", and the authors believe that "the quantitative discrepancies are predominantly caused by the rapid equilibrium assumption".
# They chose that assumption and the square injection pulse on purpose, as "a particularly hard benchmark with very steep
# concentration fronts" (p. 1190), and name a "controversial discussion on the origin of concentration overshoots" in confocal microscopy
# (p. 1187). It calls the values of column length and porosity,
# flow rate, dispersion and film coefficients "hypothetical" (p. 1186). It gives no
# breakthrough time as a number; its concentrations are the nine surfaces of Fig. 3.

# %% [markdown]
# ## The published model
#
# This is the *general rate model*: axial flow, film and a resolved bead at every position. Components: 0 salt, 1 native
# protein, 2 label. Eqs. 1 to 13, p. 1182.
#
# **Liquid between the beads (Eqs. 1 to 3).** With $\beta_c = \varepsilon_c/(1-\varepsilon_c)$ and $u$ the velocity between the beads,
#
# $$\frac{\partial c_i}{\partial t} = -u\frac{\partial c_i}{\partial z} + D_{ax}\frac{\partial^2 c_i}{\partial z^2}
#   - \frac{1}{\beta_c}\frac{3}{r_p}\,j_{f,i}, \qquad j_{f,i} = k_{f,i}\,(c_i - c_{p,i}(r_p)).$$
#
# **Bead (Eqs. 4, 5, 12, 13).** The page uses Eq. 4 multiplied by $\varepsilon_p$, as a balance of the content $w_i = \varepsilon_p c_{p,i} + (1-\varepsilon_p) q_i$ per bead volume,
#
# $$\frac{\partial w_i}{\partial t} = \frac{1}{r^2}\frac{\partial}{\partial r}\left(r^2 \varepsilon_p D_{p,i}
#   \frac{\partial c_{p,i}}{\partial r}\right), \qquad \varepsilon_p D_{p,i}\frac{\partial c_{p,i}}{\partial r}(r_p) = j_{f,i},
#   \qquad \frac{\partial c_{p,i}}{\partial r}(0) = 0.$$
#
# Eqs. 12 and 13 print $\partial r^2$ in the denominator of these two first derivatives; the text says "vanishing slope", and only the
# first derivative closes the mass balance with Eq. 4.
#
# **Binding (Eqs. 6 to 9): the steric mass-action isotherm** (Brooks and Cramer 1992, as cited). A protein of charge $\nu_i$ releases $\nu_i$ salt
# ions and covers $\sigma_i$ more. With $\bar q_0$ the salt ions that are still free to be exchanged and binding at equilibrium ($a = 0$ in Table 1),
#
# $$q_i = k_{eq,i}\,c_{p,i}\left(\frac{\bar q_0}{c_{p,0}}\right)^{\nu_i}, \qquad
#   \Lambda = \bar q_0 + \sum_{i=1}^{2}(\nu_i+\sigma_i)\,q_i, \qquad q_0 = \Lambda - \sum_{i=1}^{2}\nu_i q_i .$$
#
# **Ends, start and feed (Eqs. 10, 11, 38, 39).** $u c_{in} = u c - D_{ax}\partial c/\partial z$ at the inlet, $\partial c/\partial z = 0$ at the outlet. The bed starts with
# salt only; protein is fed until 5000 s and then the bed is washed with the salt solution.
#
# **What the page works out from these equations.** Two relations that need only the state of the feed (with the free salt ions as the root of Eq. 8) and one root problem, none of them printed in the paper; no search for other derivations was made. The jump conditions are those of equilibrium theory (page `J1.9`, "Equilibrium theory / shock-wave"), here with the salt as a third component.
#
# - *Slope and selectivity.* $K_i = q_i/c_{p,i}$ and $S = K_1/K_2$: the native protein binds $S$ times more than the label at the same concentration.
# - *The area.* Until the outlet equals the feed, the column takes up what the balance says, so
#   $t_i = \int(1 - c_i/c_{i,feed})\,dt = \tau\,[1 + w_i(\text{feed})/(\beta_c c_{i,feed})]$ with $\tau = L/u$. Dispersion, film and
#   bead diffusion do not enter. It is the area above the breakthrough curve, and it counts negative where the outlet exceeds the feed. For a bed that
#   ends in equilibrium with the feed this is a balance, not a finding.
# - *The ideal column*, without dispersion, film or bead resistance. During the feed the changes of the native protein and of the label are then sharp fronts (checked under *Results*). A front that leaves at time $t_f$ must conserve each component $i$ across its jump $[\;]$:
#
# $$\left(\frac{t_f}{\tau} - 1\right)[c_i] = \frac{1}{\beta_c}\,[w_i].$$
#
# In the ideal column a band with salt and label, but without native protein, runs between the native front and the label front. The unknowns are five: the times of the two
# fronts, the salt ahead of the label front, the salt in the band and the label in the band. The equations are five as well: native protein, label
# and salt over the native front, label and salt over the label front. The first gives the native time directly; `ideal_column` finds the band concentration with `find_roots`.
#
# | symbol | meaning | code |
# |---|---|---|
# | $c_i$, $c_{p,i}$, $q_i$ | concentration between the beads, in the pores, on the solid | `y`, `y`, `sorbed` |
# | $w_i$ | content per bead volume | `content` |
# | $\bar q_0$ | free salt ions on the solid | `free_sites` |
# | $\varepsilon_c$, $\varepsilon_p$ | porosity of the bed, of the bead | `eps_c`, `eps_p` |
# | $k_{eq}$, $\nu$, $\sigma$, $\Lambda$ | isotherm constants | `keq`, `nu`, `sigma`, `capacity` |
# | $D_{ax}$, $k_f$, $D_p$ | dispersion, film coefficient, pore diffusivity | `dax`, `kf`, `dp` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (Table 1, p. 1187).** $L$ = 1300 mm, $r_p$ = 45 µm, $\varepsilon_c$ = 0.7, $\varepsilon_p$ = 0.6, $u$ = 30 mm/s,
# $D_{ax}$ = 1000 mm²/s, $D_p$ = 700, 40, 40 µm²/s (salt, native, label), $k_{eq}$ = 0.0355 and 0.0611, $\nu$ = 4.70 and 3.93, $\sigma$ = 11.83 for
# both, $\Lambda$ = 1200 mM per volume of solid, salt 94.2 mM, feed 0.143 and 0.00143 mM: one labelled molecule per 100 native ones.
# The paper takes the bead and isotherm values from Teske et al. (2006), which was not consulted here.
#
# **Not printed.** The unit of $k_f = 10^{-5}$. The page reads m/s, and Fig. 3 supports that (*Results*); the axes of that figure run in metres too.
#
# **CHOSEN by the page.** Half the feed as the mark of breakthrough. The factors 4, 8 and 16 on the resistances and the factor 10 in the comparison of the three
# resistances. "Resistances divided by 4" means $D_{ax}/4$, $4k_f$ and $4D_p$ for all three components; dividing the equations by $L$ shows that this is the same as a column
# 4 times longer at the same velocity, with time counted in units of $\tau$. The label with native binding and another pore diffusivity: Table 1 prints equal
# diffusivities for label and native protein. The 300 mM of the linear limit and the cases in *Reuse*. Feeding longer than the 5000 s of the paper where an area is read.
#
# **All thresholds and windows of the claims were set with the values of a separate planning calculation known.** None is a blind test.
#
# **Assumptions of the model.** Binding at equilibrium (the paper believes that this assumption is the main cause of the quantitative discrepancies with the measured
# overshoots, which are less sharp), constant properties and constant flow, one bead size. The dispersion coefficient is very large
# for beads of this size (the printed numbers below compare it with $u\,d_p$); a tenth of it changes the ratio of the half-feed times very little (*Results*).

# %%
C = M.TABLE1
E = M.equilibrium(C)
print(f"u L/Dax = {C.u * C.length / C.dax:.0f}, L/u = {C.tau:.2f} s, r_p^2/D_p = {C.radius ** 2 / C.dp[1]:.1f} s (proteins)")
print(f"u d_p = {C.u * 2 * C.radius:.1f} mm2/s, Dax is {C.dax / (C.u * 2 * C.radius):.0f} times that")
print(f"slopes q/c at the feed: native {E['K'][0]:.1f}, label {E['K'][1]:.1f}, S = {E['S']:.4f}; "
      f"on the empty bed: native {E['K_clean'][0]:.0f}, label {E['K_clean'][1]:.0f}")

# %% [markdown]
# ## The data
#
# The paper prints no table of concentrations. Panels (d) and (g) of Fig. 3 (p. 1186) show the native protein and the label between the beads as surfaces over time and
# position. Their outlet edges were digitised (tier 4), the feed period and the washing separately. **These are curves that the paper
# calculated, not measurements**, so they test whether the page solves the same model with the same parameters, and nothing else. The reading error is about
# 25 s and 0.02 of the feed. The other panels were not scored: (a) to (c) show the salt, (e), (f), (h) and (i) the inside of one bead, where
# the sharp peaks depend on the times at which the surface was drawn.
#
# The check values come from other programs, written for the plan of this page, its check and its review, not from the paper.

# %%
FILES = {(k, part): f"vonlieres2010-fig3{k}-{part}.csv" for k in "dg" for part in ("load", "wash")}
RAW = {key: load_data(f, page=PAGE) for key, f in FILES.items()}


def drawn_start(k, z_edge=1.292):
    """The first 80 s drawn of one panel at one edge: times and concentrations over the feed."""
    load = RAW[k, "load"]
    load = load[np.isclose(load.z_edge_m, z_edge)]
    early = load.t_s < load.t_s.min() + 80
    return load.t_s[early].to_numpy(float), load.c_over_feed[early].to_numpy(float)


def edges(z_edge=1.292, offset=True):
    """Digitised outlet edges; one offset per panel, the median of the first 80 s drawn."""
    out = {}
    for k in "dg":
        zero = np.median(drawn_start(k, z_edge)[1]) if offset else 0.0
        for part in ("load", "wash"):
            d = RAW[k, part]
            d = d[np.isclose(d.z_edge_m, z_edge)]
            out[k, part] = (d.t_s.to_numpy(float), d.c_over_feed.to_numpy(float) - zero)
    return out


EDGES = edges()
for f in [*FILES.values(), "check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
print({f"{k} {p}": len(v[0]) for (k, p), v in EDGES.items()}, "pixel columns used")

# %% [markdown]
# ## PyMRM implementation
#
# The liquid is an array `(n_z, 3)`, the beads are `(n_z, n_r, 3)`; the unknowns are divided by their feed values.
#
# - **Axial.** `ConvFluxTVD` with the van Leer limiter and `construct_grad`/`construct_div`. The convective flux through the inlet face carries
#   $u c_{in}$ and the dispersive flux there is zero, which is Eq. 10. The outlet has zero slope (Eq. 11). The page reads the outlet concentration as the value which that face
#   transports, for the half-feed times as well as for the areas.
# - **Bead.** `construct_grad` with `shapes_d`: the concentration between the beads is an external value of the film condition, so the matrices stay constant. `construct_div` with `nu=2` (sphere).
#   `BlockLayout.pick` takes the flux at the surface for the balance of the liquid.
# - **Content.** pymrm has no isotherm. `content` finds the free salt ions by Newton steps in NumPy, and `NumJac` differentiates the content of one shell to its three concentrations.
# - **Time.** BDF2 with one Euler step at the start and at the change of feed; `newton` with a lower bound of zero. A step that does not converge is repeated from the old state with
#   `damping="monotone"`, and if that fails as well the step is halved; the numbers of repeated solves and halvings of the runs above are printed.
# - **Linear solve.** A bead touches only its own axial cell, so the beads are eliminated first (Schur complement) and one small axial system remains. The paper's solver
#   also uses a Schur complement (Eq. 37c, p. 1185), but eliminates the liquid between the beads as well and solves the remaining system for the film concentrations iteratively.

# %%
FEED, LONG = ((25.0, 5000.0),), M.LONG
RETRY = {}


def run(name, cfg, n_z=40, n_r=30, plan=((50.0, 5000.0),)):
    """One column; returns its readings, times and outlet, and counts repeated Newton solves and halved steps."""
    r, t, out, col, state = M.breakthrough(cfg, n_z, n_r, plan)
    RETRY[name] = (col.retries, col.halvings)
    return dict(r=r, t=t, out=out, col=col, state=state)


# Table 1 on the grid of the paper: feed for 5000 s, then two branches (washing, or feeding on)
BASE = M.fig3_run(C, EDGES, 80, 50, 25.0)
_, t2, o2 = BASE["col"].march(BASE["state"], LONG[1:])
BASE["t_long"], BASE["out_long"] = np.append(BASE["t"], t2[1:]), np.vstack([BASE["out"], o2[1:]])
BASE["r"] = M.readings(BASE["t_long"], BASE["out_long"])
RETRY["Table 1"] = (BASE["col"].retries, BASE["col"].halvings)
# all resistances times 4, divided by 4 and by 16
COL = {1: BASE,
       0.25: run("x 4", C.resistances(0.25), 20, 30, ((10.0, 1000.0), (50.0, 6000.0), (200.0, 40000.0))),
       4: run("/ 4", C.resistances(4), 60, 16, ((25.0, 4000.0),)),
       16: run("/ 16", C.resistances(16), 120, 16, ((15.0, 3000.0),))}
SHORT = {m: run(f"x {1 / m:.0f}", C.resistances(m), 20, n_r, p)
         for m, p, n_r in ((1 / 8, ((5.0, 1000.0),), 60), (1 / 16, ((1.0, 120.0),), 120))}
# one resistance at a time, the same factor 10, and the reference on the same grid
SAME = C.label_binds_as_native()
TEN = {"base": run("base, coarse", C), "k_f": run("10 k_f", replace(C, kf=10 * C.kf)),
       "Dax": run("Dax / 10", replace(C, dax=C.dax / 10)),
       "D_p": run("10 D_p", replace(C, dp=tuple(10 * d for d in C.dp)), plan=FEED)}
# native binding, another pore diffusivity (CHOSEN)
REST = ((50.0, 5000.0), (250.0, 15000.0), (1000.0, 40000.0))
HALF = run("native binding, D_p / 2", replace(SAME, dp=(C.dp[0], C.dp[1], C.dp[2] / 2)), plan=REST)
TWICE = run("native binding, 2 D_p", replace(SAME, dp=(C.dp[0], C.dp[1], C.dp[2] * 2)), plan=REST)
# the converse (CHOSEN): a label that binds 1.3 times less, with twice the pore diffusivity
WEAKER = C.label_weaker(1.3)
CONV = run("label 1.3 times weaker, 2 D_p", replace(WEAKER, dp=(C.dp[0], C.dp[1], C.dp[2] * 2)), plan=REST)
print("repeated Newton solves, halved steps:", RETRY)

# %%
# The ideal column, and the linear limit (trace proteins, 300 mM salt)
IDEAL = M.ideal_column(C)
IDEAL10, IDEAL1000 = (M.ideal_column(replace(C, feed=(C.feed[0], f * C.feed[0]))) for f in (0.1, 0.001))


def ideal_noting(cfg):
    """The ideal column and the text of its warning, if any."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        return M.ideal_column(cfg), " ".join(str(x.message) for x in w)


IDEAL30, WARN30 = ideal_noting(C.label_weaker(30))
IDEAL_HALF = ideal_noting(replace(C, feed=(C.feed[0], 0.5 * C.feed[0])))[0]       # one label per 2 native molecules


def label_at_factor(cfg, factor):
    """The label of ``cfg`` with only its equilibrium constant changed, so that its slope on the empty bed is ``factor`` times the native slope at the feed."""
    def gap(log_k):
        e = M.equilibrium(replace(cfg, keq=(cfg.keq[0], float(np.exp(log_k)))))
        return e["K_clean"][1] / e["K"][0] - factor
    log_k = brentq(gap, np.log(cfg.keq[1]) - 6, np.log(cfg.keq[1]) + 1)
    return replace(cfg, keq=(cfg.keq[0], float(np.exp(log_k))))


FACTORS = (1.05, 1.1, 1.25, 1.5, 2.0, 3.0)
BY_FACTOR = {f: ideal_noting(label_at_factor(C, f))[0]["ratio"] for f in FACTORS}


def fronts(cfg):
    """Slopes dw/dc behind, at and ahead of the native front and of the label front of the ideal column, and whether both are sharp.

    Behind the native front is the feed, ahead of it the band; behind the label front is the band, ahead of it the empty bed. The
    families are the native protein (largest slope) and the label (middle one). A front is sharp when its own slope lies between
    the slopes behind and ahead; ``margin`` is the smallest relative distance from that rule.
    """
    i, f = ideal_noting(cfg)[0], M.feed_state(cfg)
    own = [(i[t] / cfg.tau - 1) / cfg.phase for t in ("t_native", "t_label")]
    band = M.slopes(cfg, [i["salt_band"], 0.0, i["plateau"] * f[2]])
    native = (M.slopes(cfg, f)[2], own[0], band[2])
    label = (band[1], own[1], M.slopes(cfg, [i["salt_ahead"], 0.0, 0.0])[1])
    margin = min(min(x[1] / x[0], x[2] / x[1]) - 1 for x in (native, label))
    return dict(native=native, label=label, margin=margin, sharp=bool(margin > 0), salt_time=cfg.tau * (1 + cfg.phase * cfg.eps_p),
                salt_ahead=i["salt_ahead"])


FRONTS = fronts(C)
EMPTY_OVER_FEED = E["K_clean"][1] / E["K"][0]
LIN = M.linear_ladder(C)

# every row of the check table, before the first claim
S60, S150, S300 = (M.equilibrium(replace(C, salt=s)) for s in (60.0, 150.0, 300.0))
EB, rb, D_NU = E, BASE["r"], C.nu[0] - C.nu[1]
r_eq = (C.keq[1] / C.keq[0]) ** (1 / D_NU)
LM = M.linear_moments(replace(C, salt=300.0))
CV = dict(
    free_sites_feed_mM=E["free"], r_feed=E["r"], K_native_feed=E["K"][0], K_label_feed=E["K"][1], q_native_feed_mM=E["q"][0],
    q_label_feed_mM=E["q"][1], S_feed=E["S"], K_native_clean=E["K_clean"][0], K_label_clean=E["K_clean"][1],
    S_clean=E["K_clean"][0] / E["K_clean"][1], r_equal_binding=r_eq, K_equal_binding=C.keq[0] * r_eq ** C.nu[0],
    salt_clean_bed_equal_binding_mM=C.capacity / r_eq, S_feed_salt60=S60["S"], S_feed_salt150=S150["S"],
    stoich_time_native_s=E["stoich"][0], stoich_time_label_s=E["stoich"][1], stoich_ratio=E["stoich"][1] / E["stoich"][0],
    bead_content_native_mM=E["content"][1], bead_content_label_mM=E["content"][2], sorbed_salt_end_mM=E["salt_sorbed"],
    lin300_mean_native_s=LM[0][0], lin300_var_native_s2=LM[0][1], lin300_mean_label_s=LM[1][0], lin300_var_label_s2=LM[1][1],
    t50_native_s=rb["t50_native"], t50_label_s=rb["t50_label"], t10_native_s=rb["t10_native"], t10_label_s=rb["t10_label"],
    outlet_label_max_over_feed=rb["max"], outlet_label_max_time_s=rb["max_time"], t50_ratio=rb["t50_ratio"], t10_ratio=rb["t10_ratio"],
    ideal_t_native_s=IDEAL["t_native"], ideal_t_label_s=IDEAL["t_label"], ideal_ratio=IDEAL["ratio"],
    ideal_label_plateau_over_feed=IDEAL["plateau"], ideal_salt_before_label_mM=IDEAL["salt_ahead"],
    ideal_salt_with_label_mM=IDEAL["salt_band"], ideal_ratio_label_1in10=IDEAL10["ratio"], ideal_ratio_familyA_S30=IDEAL30["ratio"],
    t50_ratio_resistances_x4=COL[0.25]["r"]["t50_ratio"], t50_ratio_resistances_div4=COL[4]["r"]["t50_ratio"],
    t50_ratio_resistances_div16=COL[16]["r"]["t50_ratio"], label_max_resistances_div4=COL[4]["r"]["max"],
    label_max_resistances_div16=COL[16]["r"]["max"], t50_ratio_kf_x10=TEN["k_f"]["r"]["t50_ratio"],
    t50_ratio_Dax_div10=TEN["Dax"]["r"]["t50_ratio"], t50_ratio_Dp_x10=TEN["D_p"]["r"]["t50_ratio"],
    label_max_kf_x10=TEN["k_f"]["r"]["max"], label_max_Dax_div10=TEN["Dax"]["r"]["max"], label_max_Dp_x10=TEN["D_p"]["r"]["max"],
    t50_ratio_native_binding_half_Dp=HALF["r"]["t50_ratio"], label_area_to_first_return_to_feed_s=rb["area_first_return"],
    wash_native_over_feed_7000s=np.interp(7000.0, BASE["tw"], BASE["ow"][:, 1]),
    wash_label_over_feed_7000s=np.interp(7000.0, BASE["tw"], BASE["ow"][:, 2]))
with contextlib.redirect_stdout(io.StringIO()):
    DEV = assert_check_values(CV, page=PAGE)
TAB = load_data("check_values.csv", page=PAGE).set_index("name")
print(f"{len(DEV)} of {len(TAB)} check values reproduced within their rtol; the closest to its limit uses "
      f"{max(abs(DEV[n]) / TAB.rtol[n] for n in TAB.index):.2f} of it (here {max(TAB.index, key=lambda n: abs(DEV[n]) / TAB.rtol[n])})")

# %% [markdown]
# ## Results
#
# ### The message

# %%
R = {m: v["r"] for m, v in COL.items()}
say("**In one calculated ion-exchange column a protein with a fluorescent label, which binds less than the unlabelled (native) protein, leaves earlier; how much earlier depends on the column as well as on the "
    "binding.** In this example of von Lieres and Andersson (2010) there is one labelled lysozyme molecule per `100` native ones, and the label binds <<s:.1f>> times less than "
    "the native protein at the composition of the feed, with the same diffusivity in the beads. The label reaches half its feed concentration at the outlet after <<a:.3f>> of the time of the native protein; "
    "with the same binding but without dispersion, film and bead resistance that would be <<b:.3f>>, because the native protein then pushes the label along just "
    "ahead of its own front. The area above an outlet curve, counted negative where the curve exceeds the feed, measures how much of that protein the column holds in the end per unit of its feed concentration; "
    "the ratio of the two areas, label to native, is <<d:.3f>> in both columns. These ratios are worked out on this page, with binding at equilibrium, for a column whose length, flow and dispersion the paper calls "
    "hypothetical, and no measurement is tested.",
    s=E["S"], a=R[1]["t50_ratio"], b=IDEAL["ratio"], d=R[1]["area_ratio"])
say("**Condition of the ideal value.** The ideal ratio is this close to 1 because there is little label and it binds the empty bed <<f:.1f>> times as strongly as the native protein binds at its feed; "
    "it falls gradually when there is more label or when that factor is smaller. With one label per 10 native molecules the ideal ratio is <<i10:.3f>>, with one per 1000 it is <<i1000:.4f>>. "
    "For a label with the native charge and an equilibrium constant 30 times smaller, which binds the empty bed ($K$ = <<k30:.0f>>) less than the native protein binds at its feed ($K$ = <<kn30:.0f>>), "
    "it is <<i30:.2f>>: that label runs ahead by itself. The label of Table 1 with only its equilibrium constant changed:\n\n"
    "| slope of the label on the empty bed over that of the native protein at its feed | ideal ratio |\n|---|---|\n"
    + "".join(f"| {f:.2f} | {v:.3f} |\n" for f, v in BY_FACTOR.items()) + f"| {EMPTY_OVER_FEED:.2f} (Table 1) | {IDEAL['ratio']:.3f} |\n",
    f=EMPTY_OVER_FEED, i10=IDEAL10["ratio"], i1000=IDEAL1000["ratio"], i30=IDEAL30["ratio"], k30=M.equilibrium(C.label_weaker(30))["K_clean"][1],
    kn30=M.equilibrium(C.label_weaker(30))["K"][0])

# %% [markdown]
# ### R1. The outlet curves of the same proteins in three columns

# %%
ts = E["stoich"][0]
fig, ax = plt.subplots(figsize=(8.6, 4.6))
x_n, x_l = 1.0, IDEAL["ratio"]
ax.plot([0, x_n, x_n, 2.6], [0, 0, 1, 1], color="C0", ls=":", lw=2)
ax.plot([0, x_l, x_l], [0, 0, 2.6], color="C1", ls=":", lw=2)
ax.plot([x_n, x_n, 2.6], [2.6, 1, 1], color="C1", ls=":", lw=2)
for m, ls in ((4, "--"), (1, "-")):
    for i, col in ((1, "C0"), (2, "C1")):
        ax.plot(COL[m].get("t_long", COL[m]["t"]) / ts, COL[m].get("out_long", COL[m]["out"])[:, i], ls=ls, color=col)
ax.axhline(0.5, color="0.6", lw=0.8)
ax.annotate(f"ideal column: band of label,\n{IDEAL['plateau']:.0f} times the feed, {IDEAL['t_native'] - IDEAL['t_label']:.0f} s wide",
            (x_l, 2.45), (1.25, 2.2), arrowprops=dict(arrowstyle="->"), fontsize=9)
ax.plot([], [], color="C0", label="native protein")
ax.plot([], [], color="C1", label="label")
for ls, lab in (("-", "Table 1"), ("--", "resistances / 4"), (":", "ideal column")):
    ax.plot([], [], color="0.3", ls=ls, label=lab)
ax.set(xlim=(0, 2.6), ylim=(0, 2.6), xlabel="time / area time of the native protein", ylabel="outlet concentration / feed",
       title="The same feed and the same binding in three columns")
ax.legend(loc="lower right")
plt.show()

# %%
AT_HALF = M.profile_at(C, R[1]["t50_label"])    # 80 cells, 50 shells, steps of 25 s: the grid of Table 1
say("**Why the label cannot run ahead by itself in the ideal column.** It binds the empty bed ahead of the native front with a slope of <<kl:.0f>>, against <<kn:.0f>> for the native protein "
    "at its feed. So the label alone would travel more slowly than the native front, and the native protein, which takes its place on the beads behind, pushes it along. All the label that the "
    "loaded bed cannot hold gathers in a band just ahead of the native front, <<w:.1f>> s wide and <<p:.0f>> times as concentrated as the feed. The two fronts leave after <<tn:.1f>> and <<tl:.1f>> s. "
    "In the column of Table 1 there is no such band: when the label reaches half its feed at the outlet, its largest concentration between the beads is <<lm:.3f>> of its feed, "
    "and the point where the native protein has half its feed is still at <<zn:.2f>> of the length.",
    kl=E["K_clean"][1], kn=E["K"][0], w=IDEAL["t_native"] - IDEAL["t_label"], p=IDEAL["plateau"], tn=IDEAL["t_native"], tl=IDEAL["t_label"],
    lm=AT_HALF["label_max"], zn=AT_HALF["native_half"])
say("**During the feed the changes of the native protein and of the label are sharp fronts**, because a composition behind a front would travel faster than the one ahead of it. "
    "The slopes $dw/dc$ (a smaller slope is a faster wave) are <<a:.1f>> behind, <<b:.1f>> at and <<c:.1f>> ahead of the native front, and <<d:.1f>> behind, <<e:.1f>> at and <<f:.1f>> ahead of the label front. "
    "A front of salt alone leaves first, after <<g:.1f>> s; behind it the salt has the <<h:.1f>> mM that lies ahead of the label front.",
    a=FRONTS["native"][0], b=FRONTS["native"][1], c=FRONTS["native"][2], d=FRONTS["label"][0], e=FRONTS["label"][1], f=FRONTS["label"][2],
    g=FRONTS["salt_time"], h=FRONTS["salt_ahead"])
rows = ""
for tag, m in (("resistances x 4", 0.25), ("**Table 1**", 1), ("resistances / 4", 4), ("resistances / 16", 16)):
    q = R[m]
    rows += f"| {tag} | {q['t50_native']:.0f} | {q['t50_label']:.0f} | {q['t50_ratio']:.3f} | {q['max']:.2f} | {q['area_native']:.0f} | {q['area_label']:.0f} | {q['area_ratio']:.4f} |\n"
rows += (f"| ideal column | {IDEAL['t_native']:.0f} | {IDEAL['t_label']:.0f} | {IDEAL['ratio']:.3f} | {IDEAL['plateau']:.1f} | "
         f"{E['stoich'][0]:.0f} | {E['stoich'][1]:.0f} | {IDEAL['area_ratio']:.4f} |\n")
say("| column | half-feed time, native, s | label, s | ratio | maximum of the label / feed | area, native, s | area, label, s | ratio of areas |\n|---|---|---|---|---|---|---|---|\n" + rows +
    "\nThe native half-feed time stays near its area time except with 4 times the resistances, where both proteins start to leave almost at once. The ratio rises as the resistances fall and is still below the ideal value at a sixteenth. "
    "**This trend does not go on in the other direction.** With 8 times the resistances (a column of an eighth of the length) the ratio is <<e8:.2f>>, about as with 4 times, and with 16 times it rises to <<e16:.2f>>: so much of both proteins then "
    "passes without entering the beads that the outlet reaches half the feed almost at once.",
    e8=SHORT[1 / 8]["r"]["t50_ratio"], e16=SHORT[1 / 16]["r"]["t50_ratio"])

# %% [markdown]
# ### R2. The ratio of the areas is the same in every column

# %%
say("The areas of Table 1 are <<an:.1f>> s for the native protein and <<al:.1f>> s for the label, ratio <<ar:.4f>>. The balance of the published model gives <<bn:.1f>> and <<bl:.1f>> s. It holds "
    "for each column in the table above, because dispersion, film and bead diffusion do not enter it. The ratio of the areas is not exactly $1/S$ = <<si:.3f>>, because the liquid between the beads and in the pores holds protein as well.\n\n"
    "Two conditions. The feed must last until both curves are flat; the 5000 s of the paper leave the label's area at <<a5:.0f>> s. And the overshoot must be counted as negative: whoever stops where the label first returns to its "
    "feed concentration reads <<fr:.0f>> s instead of <<al:.0f>> s.",
    an=R[1]["area_native"], al=R[1]["area_label"], ar=R[1]["area_ratio"], bn=E["stoich"][0], bl=E["stoich"][1], si=1 / E["S"],
    a5=BASE["readings"]["area_label"], fr=R[1]["area_first_return"])

# %% [markdown]
# ### R3. Which resistance does it

# %%
q = {k: v["r"] for k, v in TEN.items()}
say("One resistance at a time, each by the same factor of 10 (40 cells and 30 shells for all four; steps of 25 s for the last, 50 s for the others):\n\n| change | ratio of the half-feed times | change of the ratio | maximum of the label / feed |\n|---|---|---|---|\n"
    + "".join(f"| {lab} | {q[k]['t50_ratio']:.4f} | {q[k]['t50_ratio'] - q['base']['t50_ratio']:+.4f} | {q[k]['max']:.3f} |\n"
              for k, lab in (("base", "none (Table 1)"), ("k_f", "film coefficient x 10"), ("Dax", "dispersion / 10"), ("D_p", "pore diffusivities x 10")))
    + "\nAt the values of Table 1 a ten times smaller bead resistance changes the ratio and the overshoot; a ten times smaller film resistance or dispersion hardly does. Ten times the pore diffusivities "
    "closes <<cl:.0f>> % of the distance between the ratio of Table 1 and that of the ideal column; the run does not say how much of the rest belongs to the film, the dispersion or the tenth of the bead resistance that is left.",
    cl=100 * (q["D_p"]["t50_ratio"] - q["base"]["t50_ratio"]) / (IDEAL["ratio"] - q["base"]["t50_ratio"]))

# %% [markdown]
# ### R4. A label with exactly the native binding can be early or overshoot as well (CHOSEN case)

# %%
say("Table 1 prints the same pore diffusivity for both proteins. Give the label the binding of the native protein and change only its diffusivity:\n\n"
    "| label with native binding | ratio of the half-feed times | maximum / feed | ratio of areas |\n|---|---|---|---|\n"
    "| half the pore diffusivity | <<h:.3f>> | <<hm:.3f>> | <<ha:.4f>> |\n| twice the pore diffusivity | <<w:.3f>> | <<wm:.3f>> | <<wa:.4f>> |\n\n"
    "**So neither an early label nor an overshoot by itself proves weaker binding; within this model the area does.** With slower diffusion the label is early and does not overshoot; with faster diffusion it is late and overshoots. "
    "Neither run shows both at once, as Table 1 does. The converse holds as well: a label that binds <<sl:.1f>> times less but has twice the pore diffusivity leaves later, at <<cv:.3f>> of the time of the native protein, "
    "although its ratio of areas, <<ca:.3f>>, shows the weaker binding. The paper itself mentions a \"controversial discussion on the origin of concentration overshoots\" in microscopy of beads (p. 1187); "
    "the three studies it cites there were not consulted.",
    h=HALF["r"]["t50_ratio"], hm=HALF["r"]["max"], ha=HALF["r"]["area_ratio"], w=TWICE["r"]["t50_ratio"], wm=TWICE["r"]["max"], wa=TWICE["r"]["area_ratio"],
    sl=M.equilibrium(WEAKER)["S"], cv=CONV["r"]["t50_ratio"], ca=CONV["r"]["area_ratio"])

# %% [markdown]
# ### R5. Fig. 3(d) and (g) of the paper (DIGITISED, calculated curves)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for a, k, i, name in ((ax[0], "d", 1, "native protein, Fig. 3(d)"), (ax[1], "g", 2, "label, Fig. 3(g)")):
    for part in ("load", "wash"):
        a.plot(*EDGES[k, part], ".", ms=4, color="0.55", label="digitised outlet edge" if part == "load" else None)
    a.plot(np.append(BASE["t"], BASE["tw"][1:]), np.append(BASE["out"][:, i], BASE["ow"][1:, i]), color=f"C{i - 1}", label="this page, Table 1")
    a.set(title=name, xlabel="time, s")
    a.legend(loc="lower center")
ax[0].set_ylabel("outlet concentration / feed")
plt.show()

# %%
READ = {"film 1e-5 cm/s": replace(C, kf=1e-4), "film 1e-5 mm/s": replace(C, kf=1e-5), "film 0.5e-5 m/s": replace(C, kf=0.5 * C.kf),
        "film 2e-5 m/s": replace(C, kf=2 * C.kf), "film 2e-5 m/s, twice the dispersion": replace(C, kf=2 * C.kf, dax=2 * C.dax),
        "film 1.4e-5 m/s, twice the dispersion": replace(C, kf=1.4 * C.kf, dax=2 * C.dax),
        "30 mm/s read as superficial velocity": replace(C, u=C.u / C.eps_c)}
SCORE = {"**Table 1, film 1e-5 m/s**": BASE["rms"]}
for name, cfg in READ.items():
    SCORE[name] = M.fig3_run(cfg, EDGES, washing="cm/s" not in name and " mm/s" not in name or "superficial" in name)["rms"]
PARTS = ("d_load", "g_load", "d_wash", "g_wash")
OTHER = {(z, o): M.edge_rms(BASE["t"], BASE["out"], BASE["tw"], BASE["ow"], edges(z, o)) for z in (1.292, 1.3) for o in (True, False)}


def t50_edge(e):
    """Half-feed times of the digitised curves, s."""
    return [M.crossing(*e[k, "load"], 0.5) for k in "dg"]


DN, DL = t50_edge(EDGES)
ZERO = {k: float(np.median(drawn_start(k)[1])) for k in "dg"}
MODEL_ZERO = {k: float(np.median(np.interp(drawn_start(k)[0], BASE["t"], BASE["out"][:, i]))) for k, i in (("d", 1), ("g", 2))}
say("Rms distance to the digitised edges, over the feed:\n\n| reading | (d) feed | (g) feed | (d) washing | (g) washing |\n|---|---|---|---|---|\n"
    + "".join(f"| {n} | " + " | ".join(f"{s[p]:.4f}" if p in s else "not run" for p in PARTS) + " |\n" for n, s in SCORE.items())
    + "\nTable 1 lies within the reading error (0.02) on both panels, in the feed period and in the washing, once the zero offset of each panel is subtracted. Before the protein arrives the drawn edges lie at "
    "<<od:.3f>> (d) and <<og:.3f>> (g) of the feed instead of zero (median of the first 80 s drawn; the model has <<md:.3f>> and <<mg:.3f>> there); the page subtracts this. Without it the largest distance is <<w0:.3f>>, "
    "above the reading error, so the verdict on Table 1 needs the offset; the verdicts on the unit and on the velocity do not. "
    "The digitised curves alone give half-feed times of <<dn:.0f>> and <<dl:.0f>> s, "
    "ratio <<dr:.2f>>; the page computes <<cn:.0f>> and <<cl:.0f>> s, ratio <<cr:.3f>>. With the edge taken at 1.300 instead of 1.292 m the largest of the four distances is <<wz:.4f>>.\n\n"
    "**What this settles.** The unit of the film coefficient: in cm/s or mm/s the protein would hardly enter the beads, and the outlet would follow the feed within minutes. It does not settle its value: "
    "with the printed dispersion half or twice the coefficient fits worse than the reading error on both panels during the feed, but with twice the dispersion a coefficient 1.4 times as large fits within the reading error, as Table 1 does. "
    "The velocity is the one between the beads, as the text says.",
    dn=DN, dl=DL, dr=DL / DN, cn=R[1]["t50_native"], cl=R[1]["t50_label"], cr=R[1]["t50_ratio"], w0=max(OTHER[1.292, False].values()), wz=max(OTHER[1.3, True].values()),
    od=ZERO["d"], og=ZERO["g"], md=MODEL_ZERO["d"], mg=MODEL_ZERO["g"])

# %% [markdown]
# ## Validation
#
# The rows of the check table for the isotherm, the areas, the linear limit and the ideal column are closed forms or roots computed by other programs from the same equations: they guard the
# transcription. The rows for the column come from other solvers of the same model, finite-volume in space like this page, but with other time integrators, other treatments of the outlet and no pymrm. All share the reading of the units and
# of the concentration bases, which Fig. 3 tests. The linear limit below is independent of any grid.

# %%
AX, AXUP, AXOUT = M.axial_ladder(C), M.axial_ladder(C, "upwind"), M.axial_ladder(C, outflow=True)
V1 = M.root_gap(C)
AREA_GAP = {m: max(abs(R[m]["area_native"] / E["stoich"][0] - 1), abs(R[m]["area_label"] / E["stoich"][1] - 1)) for m in COL}
say("**Isotherm.** The free salt ions agree with a bracketing root to below $10^{-8}$ (here <<g:.0e>>) over 60 states with 40 to 300 mM salt.\n\n"
    "**Areas.** The largest gap between the area of the column and the balance, over both proteins and the four columns, is <<a:.1e>> (rule: 1e-3).\n\n"
    "**Linear limit.** With traces of protein at 300 mM salt the isotherm is linear, and the mean and variance of the outlet curve are known exactly (first and second moment, all three resistances included). On 20, 40 and 80 cells, with "
    "shells and time step refined along, the extrapolated moments of both proteins agree within <<l:.1e>> (rule: 2e-3). The order of the variance against the exact value, between the two finest levels, is <<o1:.2f>> (native) and <<o2:.2f>> (label).\n\n"
    "**Axial scheme, Table 1.** Self-convergence of the native concentration between the beads on 20, 40 and 80 cells, 12 shells, mean difference over all cells and times: order <<vl:.2f>> with van Leer, <<up:.2f>> with first-order upwind. "
    "**The window fixed for van Leer was 1.70 to 2.05, so this is a miss.** Either change alone brings the order into the window, so the miss has more than one cause on these coarse grids: without the first 500 s, after the step at the inlet, it is <<late:.2f>>, "
    "and with an extrapolated outlet face (the outflow condition of the operator) in place of the printed zero slope it is <<out:.2f>>. In the maximum norm the orders are <<mvl:.2f>> and <<mup:.2f>>. "
    "The paper prints slopes of -2.05 (L1 norm, its scaling not given) and -1.93 (maximum norm) for the native protein (Fig. 4, p. 1187); its scheme is of fifth order inside the column, and the paper explains that "
    "the lower-order cells at the ends limit the whole to second order (p. 1184). The error that matters here is small: against the check values, extrapolated in the grid, "
    "the half-feed times are off by <<e1:.1e>> and <<e2:.1e>>.",
    g=V1, a=max(AREA_GAP.values()), l=LIN["gap"].max(), o1=LIN["exact_orders"][-1, 1], o2=LIN["exact_orders"][-1, 3],
    vl=AX["order_mean"][0], up=AXUP["order_mean"][0], late=AX["order_late"], out=AXOUT["order_mean"][0], mvl=AX["order_max"][0], mup=AXUP["order_max"][0],
    e1=abs(DEV["t50_native_s"]), e2=abs(DEV["t50_label_s"]))
say("**Identity.** The label's area computed from the fronts of the ideal column equals the balance to below $10^{-8}$ (here <<i:.0e>>). This follows from the jump conditions and tests only their solution.",
    i=abs(IDEAL["area_label"] / E["stoich"][1] - 1))

# %% [markdown]
# ## What pymrm adds
#
# The model is the paper's, and so are its assumptions; pymrm gives no better physics. It supplies the transport: the limited convective flux with its exact Jacobian (`ConvFluxTVD`), gradient and
# divergence for the column and the spheres, the film condition with an external bulk value (`shapes_d`), the pointwise Jacobian (`NumJac`), `newton` with bounds, and `find_roots`. The isotherm, the
# elimination of the beads, the time stepping and the ideal column are NumPy and SciPy in `model.py`.
#
# The paper reports the overshoot of the label and its cause. What this page works out from its model is how early the label is, the comparison with the ideal column, the areas, and the label with native binding.

# %% [markdown]
# ## Reuse
#
# `ideal_column(cfg)` takes the isotherm constants, the feed (native, label), the salt, the porosities and $L/u$ from a `Config` and returns the half-feed times, the band and the ratio of the areas of the ideal column.
# `breakthrough(cfg)` runs the full column. Without a `plan` it takes its step and the length of the feed from the balance of that configuration, and warns when they are too coarse or too short for the column. With a `plan` of your own it does not warn: read `end_gap`, the distance of the outlet from the feed at the end, and use the areas only when it is below 0.001. Repeat the run with a finer grid and step before you quote a half-feed time.

# %%
CASES = {"new label (charge 4.3, k_eq 0.045), 120 mM salt": replace(C, salt=120.0, nu=(4.70, 4.3), keq=(0.0355, 0.045)),
         "the label of Table 1, 40 mM salt": replace(C, salt=40.0),
         "the label of Table 1, 300 mM salt": replace(C, salt=300.0)}
TRY, rows = {}, ""
for name, cfg in CASES.items():
    (i, note), f = ideal_noting(cfg), run(name, cfg, 40, 60, None)["r"]
    TRY[name] = dict(ideal=i, full=f, S=M.equilibrium(cfg)["S"], warned=bool(note))
    rows += (f"| {name} | {TRY[name]['S']:.2f} | {i['ratio']:.3f} | {'yes' if note else 'no'} | {f['t50_ratio']:.3f} | {i['area_ratio']:.4f} | {f['area_ratio']:.4f} |\n")
say("| case | $S$ at the feed | ideal ratio | warning | ratio in the column | ratio of areas, balance | in the column |\n|---|---|---|---|---|---|---|\n" + rows)
print("label 30 times weaker, ideal column:", f"ratio {IDEAL30['ratio']:.4f}, band {IDEAL30['plateau']:.2f} times the feed; warning: {WARN30}")
try:
    M.ideal_column(C.label_weaker(0.9))
    STOPPED = False
except ValueError as err:
    STOPPED = True
    print("label that binds more, S = 0.9: ValueError:", err)
R_SHORT = SHORT[1 / 8]["r"]["t50_ratio"]
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    EIGHTH = M.breakthrough(C.resistances(1 / 8), 40, 20)[0]
EIGHTH_WARNED = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
print(f"a column of an eighth of the length with the default plan: ratio {EIGHTH['t50_ratio']:.3f} (with a plan {R_SHORT:.3f}), "
      f"area ratio {EIGHTH['area_ratio']:.3f}, end_gap {EIGHTH['end_gap']:.3f}; warning: {EIGHTH_WARNED}")
try:
    replace(C, feed=(C.feed[0], 0.0))
except ValueError as err:
    print("no label in the feed: ValueError:", err)
NEW = TRY["new label (charge 4.3, k_eq 0.045), 120 mM salt"]
C300 = CASES["the label of Table 1, 300 mM salt"]
E300 = M.equilibrium(C300)
K_FROM_AREA = [(1 / C300.phase * (t / C300.tau - 1) - C300.eps_p) / (1 - C300.eps_p) for t in E300["stoich"]]
STRONG = {f: M.equilibrium(replace(C, feed=(C.feed[0], f * C.feed[0])))["stoich"][0] for f in (1e-6, 0.01, 0.1)}

# %%
say("- **Compare areas, not times.** With a labelled protein as a stand-in for the native one, feed until both curves are flat and compare the areas above them. In the three cases above, at 40, 120 and 300 mM salt, the areas of the column "
    "give the ratio of the balance within <<g:.1e>>; the ratio of the half-feed times differs from it by up to <<d:.2f>>. "
    "The slope of binding follows from an area time $t_i$ as $K_i = [\\beta_c (t_i/\\tau - 1) - \\varepsilon_p]/(1 - \\varepsilon_p)$; without this correction for the protein in the liquid the ratio of the areas understates the difference in binding "
    "(<<ar:.3f>> against <<iv:.3f>> at 300 mM salt, where the formula returns the slopes <<k1:.2f>> and <<k2:.2f>> of the isotherm, to below 1e-10 (here <<kg:.0e>>)).\n"
    "- **Keep the fraction of label small.** The label takes sites as well: at the feed of Table 1, one label per 10 native molecules lowers the area time of the native protein itself by <<f10:.1f>> %, one per 100 by <<f100:.1f>> %.\n"
    "- **Where the ideal function stops.** For a label that binds at the feed as strongly as the native protein or more, it raises a `ValueError`: there is no band of label ahead. For a label that binds the empty bed less than the "
    "native protein binds at its feed, it returns the fronts and warns that the label runs ahead by itself (the last case, and the label 30 times weaker). "
    "For more label the warning does not come although the ratio falls: with one label per 2 native molecules it is <<h:.3f>>. Without the warning the ratio can already lie well below 1, so read `ratio`.\n"
    "- **Another column or protein:** change `Config`, all in mm, s and mM, and refine `n_z` when $uL/D_{ax}$ is large (the page uses 120 cells at <<pe:.0f>>) and `n_r` when the salt is low (at 40 mM the ratio is 0.691 with 20 shells and <<sh:.3f>> with 60). Another isotherm replaces `sorbed` and `content` (the slopes on the empty bed follow from `sorbed`); `ideal_column` then needs one whose slope falls with the concentration, so that the fronts are sharp. "
    "`free_sites` and `linear_moments` hold for the steric mass-action isotherm only. Both proteins need a positive feed: without a label `Config` raises a `ValueError`.\n"
    "- **Related pages.** `J1.19` has the same isotherm without any mass-transfer resistance, `J1.9` several solutes at local equilibrium, `J1.7` a resolved bead with one linear solute, `J1.5` a single bead without a column, and "
    "`J1.10` plate heights. This page puts axial flow, film, a resolved bead and the competition of two proteins and salt together and sets the result against the ideal column.\n\n"
    "**Cite the source, not this page:** von Lieres, E. and Andersson, J., *A fast and accurate solver for the general rate model of column liquid chromatography*, Computers & Chemical Engineering **34**, 1180-1191 (2010), "
    "[doi:10.1016/j.compchemeng.2010.03.008](https://doi.org/10.1016/j.compchemeng.2010.03.008).",
    pe=16 * C.u * C.length / C.dax, h=IDEAL_HALF["ratio"], ar=E300["stoich"][1] / E300["stoich"][0], iv=1 / E300["S"], k1=K_FROM_AREA[0], k2=K_FROM_AREA[1], sh=TRY["the label of Table 1, 40 mM salt"]["full"]["t50_ratio"],
    kg=max(abs(k / x - 1) for k, x in zip(K_FROM_AREA, E300["K"])),
    g=max(abs(v["full"]["area_ratio"] / v["ideal"]["area_ratio"] - 1) for v in TRY.values()),
    d=max(abs(v["full"]["t50_ratio"] - v["full"]["area_ratio"]) for v in TRY.values()),
    f10=100 * (1 - STRONG[0.1] / STRONG[1e-6]), f100=100 * (1 - STRONG[0.01] / STRONG[1e-6]))

# %% [markdown]
# ### Claims and the break table
#
# The numbers that carry the message are claims with their own checks. Each row of the break table puts one mistake or one changed case through the same functions and shows which claims notice it.

# %%
KNOWN = "set with the planning value known"


def closed(cfg, iterations=60):
    """Claims that need the isotherm and the balances only."""
    e = M.equilibrium(cfg)
    t = M.equilibrium(replace(cfg, feed=(cfg.feed[0], 1e-6 * cfg.feed[0])))["stoich"][0]
    lo = 100 * (1 - M.equilibrium(replace(cfg, feed=(cfg.feed[0], 0.1 * cfg.feed[0])))["stoich"][0] / t)
    return dict(S_feed=e["S"], K_native_feed=e["K"][0], K_label_clean=e["K_clean"][1], area_time_native=e["stoich"][0],
                area_time_label=e["stoich"][1], native_loss_1in10=lo, label_empty_over_native_feed=e["K_clean"][1] / e["K"][0])


def ideal_claims(cfg):
    """Claims of the ideal column for one feed."""
    i = ideal_noting(cfg)[0]
    return dict(ideal_ratio=i["ratio"], ideal_t_native=i["t_native"], ideal_t_label=i["t_label"], ideal_plateau=i["plateau"],
                ideal_band_s=i["t_native"] - i["t_label"])


def ideal_other(cfg):
    """The ideal ratio at other fractions of label, and for a label 30 times weaker."""
    weak = cfg.label_weaker(30)
    ew = M.equilibrium(weak)
    return dict(ideal_ratio_1in10=ideal_noting(replace(cfg, feed=(cfg.feed[0], 0.1 * cfg.feed[0])))[0]["ratio"],
                ideal_ratio_1in1000=ideal_noting(replace(cfg, feed=(cfg.feed[0], 0.001 * cfg.feed[0])))[0]["ratio"],
                ideal_ratio_S30=ideal_noting(weak)[0]["ratio"], K_label_clean_S30=ew["K_clean"][1])


def column_claims(r):
    """Claims read from the outlet of Table 1."""
    return dict(t50_native=r["t50_native"], t50_label=r["t50_label"], t50_ratio=r["t50_ratio"], label_max=r["max"],
                ratio_gap=abs(r["t50_ratio"] / TAB.value["t50_ratio"] - 1), t50_native_gap=abs(r["t50_native"] / TAB.value["t50_native_s"] - 1),
                t50_label_gap=abs(r["t50_label"] / TAB.value["t50_label_s"] - 1), area_first_return=r["area_first_return"] if "area_first_return" in r else 0.0)


VAL = {**closed(C), **ideal_claims(C), **ideal_other(C)}
for k, v in VAL.items():
    claims.value(k, v, rtol=5e-5 if k == "ideal_ratio_1in1000" else 2e-3)
claims.bound("free_sites_gap", V1, max=1e-8, basis="tolerance", note="Newton stops at 1e-12 of the capacity")
claims.bound("ideal_ratio_min", IDEAL["ratio"], min=0.99, basis="chosen", note=KNOWN)
claims.bound("ideal_area_identity", abs(IDEAL["area_label"] / E["stoich"][1] - 1), max=1e-8, basis="identity", structural=True,
             note="follows from the label balances over the two fronts for any salt in the band")
claims.exact("ideal_fronts_are_sharp", FRONTS["sharp"], margin=FRONTS["margin"], min_margin=0.1,
             note="each front's own slope lies between the slopes behind and ahead; margin: smallest relative distance from that rule")
claims.value("half_feed_label_max_between_beads", AT_HALF["label_max"], rtol=5e-3)
claims.value("half_feed_native_position", AT_HALF["native_half"], rtol=2e-2)
claims.value("converse_ratio_weaker_binding", CONV["r"]["t50_ratio"], rtol=5e-3)
col = column_claims(R[1])
for k in ("t50_native", "t50_label", "t50_ratio", "label_max", "area_first_return"):
    claims.value(k, col[k], rtol=2e-3)
for k in ("ratio_gap", "t50_native_gap", "t50_label_gap"):
    claims.bound(k, col[k], max=1.5e-3, basis="chosen", note="rtol of the check value from another solver")
claims.value("area_label_5000s", BASE["readings"]["area_label"], rtol=2e-3)
for p in PARTS:
    claims.bound(f"rms_{p}", BASE["rms"][p], max=0.02, basis="chosen", note="the reading error of the digitised curves; " + KNOWN)


def rival(a, b):
    """Largest distance of a rival set, and the smaller of the largest distances of two sets."""
    return max(SCORE[a].values()), min(max(SCORE[a].values()), max(SCORE[b].values()))


claims.bound("rms_rival_film14_disp2", rival("film 1.4e-5 m/s, twice the dispersion", "film 2e-5 m/s")[0], max=0.02, basis="chosen", note="the same rule as for Table 1")
claims.bound("rms_film_factor2", rival("film 0.5e-5 m/s", "film 2e-5 m/s")[1], min=0.02, basis="chosen", note="the same rule as for Table 1")
claims.value("rms_no_offset", max(OTHER[1.292, False].values()), rtol=5e-2)
claims.value("drawn_t50_native", DN, rtol=1e-3)
claims.value("drawn_t50_label", DL, rtol=1e-3)
claims.value("drawn_ratio", DL / DN, rtol=1e-3)


def ladder(ratios, ideal):
    """Smallest rise of the ratio from column to column, and its distance to the ideal column."""
    return dict(ratio_smallest_rise=min(np.diff(ratios)), ratio_below_ideal=ideal - max(ratios))


LAD = ladder([R[m]["t50_ratio"] for m in (0.25, 1, 4, 16)], IDEAL["ratio"])
claims.bound("ratio_smallest_rise", LAD["ratio_smallest_rise"], min=0.01, basis="chosen", note="the ratio rises at each step; " + KNOWN)
claims.bound("ratio_below_ideal", LAD["ratio_below_ideal"], min=0.01, basis="chosen", note="still below the ideal column; " + KNOWN)
for tag, m in (("x4", 0.25), ("div4", 4), ("div16", 16)):
    claims.value(f"t50_ratio_{tag}", R[m]["t50_ratio"], rtol=5e-3)
    claims.value(f"label_max_{tag}", R[m]["max"], rtol=5e-3)
claims.value("t50_ratio_x8", SHORT[1 / 8]["r"]["t50_ratio"], rtol=3e-3)
claims.value("t50_ratio_x16", SHORT[1 / 16]["r"]["t50_ratio"], rtol=1e-2)
for tag, m in (("x4", 0.25), ("table1", 1), ("div4", 4), ("div16", 16)):
    claims.bound(f"area_gap_{tag}", AREA_GAP[m], max=1e-3, basis="chosen", note="areas of both proteins against the balance; " + KNOWN)
claims.value("area_ratio", R[1]["area_ratio"], rtol=1e-3)


def ten(k_f, dax, dp, base=TEN["base"]["r"]["t50_ratio"]):
    """Changes of the ratio when one resistance is divided by 10."""
    return dict(ratio_change_film=abs(k_f - base), ratio_change_dispersion=abs(dax - base), ratio_change_bead=dp - base)


T10 = ten(*(TEN[k]["r"]["t50_ratio"] for k in ("k_f", "Dax", "D_p")))
claims.bound("ratio_change_film", T10["ratio_change_film"], max=0.01, basis="chosen", note=KNOWN)
claims.bound("ratio_change_dispersion", T10["ratio_change_dispersion"], max=0.01, basis="chosen", note=KNOWN)
claims.bound("ratio_change_bead", T10["ratio_change_bead"], min=0.1, basis="chosen", note=KNOWN)
claims.value("label_max_bead10", TEN["D_p"]["r"]["max"], rtol=5e-3)
claims.value("t50_ratio_bead10", TEN["D_p"]["r"]["t50_ratio"], rtol=5e-3)
claims.bound("linear_mean_gap", max(LIN["gap"][[0, 2]]), max=2e-3, basis="chosen", note="extrapolated from three levels; " + KNOWN)
claims.bound("linear_variance_gap", max(LIN["gap"][[1, 3]]), max=2e-3, basis="chosen", note="extrapolated from three levels; " + KNOWN)
claims.bound("linear_order_exact", min(LIN["exact_orders"][-1, [1, 3]]), min=1.8, max=2.2, basis="theory", note="variance against the exact value, two finest levels, lower of the two proteins")
claims.value("axial_order_mean", AX["order_mean"][0], rtol=2e-2)
claims.value("axial_order_late", AX["order_late"], rtol=2e-2)
claims.exact("axial_order_in_window", bool(1.70 <= AX["order_mean"][0] <= 2.05), margin=min(abs(AX["order_mean"][0] - w) for w in (1.70, 2.05)), min_margin=0.01,
             note="window 1.70 to 2.05 for the mean over all cells and times; False is a miss")
for tag, v in (("half", HALF), ("twice", TWICE)):
    claims.value(f"native_binding_ratio_{tag}", v["r"]["t50_ratio"], rtol=5e-3)
    claims.bound(f"native_binding_area_gap_{tag}", abs(v["r"]["area_ratio"] - 1), max=1e-3, basis="chosen", note="the areas must agree; " + KNOWN)
claims.value("native_binding_max_twice", TWICE["r"]["max"], rtol=5e-3)


def reuse(ideal, full):
    """Claims of the new case in Reuse."""
    return dict(new_ideal_ratio=ideal["ratio"], new_ratio=full["t50_ratio"], new_area_ratio=full["area_ratio"])


for k, v in reuse(NEW["ideal"], NEW["full"]).items():
    claims.value(k, v, rtol=5e-4 if k == "new_ideal_ratio" else 5e-3)
claims.bound("area_slope_formula_gap", max(abs(k / x - 1) for k, x in zip(K_FROM_AREA, E300["K"])), max=1e-10, basis="identity", structural=True,
             note="algebra of the area time, 300 mM case")
claims.bound("reuse_area_gap", max(abs(v["full"]["area_ratio"] / v["ideal"]["area_ratio"] - 1) for v in TRY.values()), max=2e-2, basis="chosen",
             note="column against balance, three cases on the coarse grid of the default plan")
claims.exact("reuse_stops_and_warnings", [STOPPED, bool(WARN30), *(bool(v["warned"]) for v in TRY.values())].__repr__(),
             note="S = 0.9 raises, 30 times weaker warns; 120, 40, 300 mM: no, no, yes")

# %%
# The break table. Each row changes an argument and runs the same functions again.
FAST = ((50.0, 5000.0),)
CATCH = []


def broken(row, **values):
    """Record a row and keep how many of its claims notice."""
    claims.define_rows([row])
    hit = [k for k, v in values.items() if claims.breaks(row, k, v)]
    CATCH.append((row, hit, [k for k in values if k not in hit]))


def on_fig3(cfg, washing=True):
    """Scores and column claims of a changed column on 40 x 20 cells."""
    f = M.fig3_run(cfg, EDGES, washing=washing)
    return f, {f"rms_{p}": v for p, v in f["rms"].items()}


bare = replace(C, sigma=(0.0, 0.0))
f, s = on_fig3(bare)
i_bare = ideal_claims(bare)
broken("no shielding, sigma = 0", **closed(bare), **i_bare, ideal_ratio_min=i_bare["ideal_ratio"], **ideal_other(bare), **s, area_label_5000s=f["readings"]["area_label"])
thick = replace(C, keq=(C.keq[0], 1.1 * C.keq[1]))
broken("k_eq of the label 10 % too high", K_label_clean=closed(thick)["K_label_clean"], label_empty_over_native_feed=closed(thick)["label_empty_over_native_feed"])
salt95 = replace(C, salt=1.02 * C.salt)
broken("salt 2 % too high", K_label_clean_S30=ideal_other(salt95)["K_label_clean_S30"])
broken("free sites after 3 Newton steps", free_sites_gap=M.root_gap(C, 3))
tenth = ideal_claims(replace(C, feed=(C.feed[0], 0.1 * C.feed[0])))
broken("one label in 10 instead of 100", **tenth, ideal_ratio_min=tenth["ideal_ratio"])
broken("label 30 times weaker", ideal_ratio_min=IDEAL30["ratio"], ideal_ratio=IDEAL30["ratio"])
for name in ("film 1e-5 cm/s", "film 1e-5 mm/s"):
    broken(name, **{f"rms_{p}": v for p, v in SCORE[name].items()})
broken("velocity read as superficial", **{f"rms_{p}": v for p, v in SCORE["30 mm/s read as superficial velocity"].items()})
broken("rival: film factor 2 without the second dispersion", rms_rival_film14_disp2=rival("film 2e-5 m/s", "film 2e-5 m/s")[0])
broken("factor 1.4 with twice the dispersion in the factor-2 test", rms_film_factor2=rival("film 0.5e-5 m/s", "film 1.4e-5 m/s, twice the dispersion")[1])
e2 = t50_edge(edges(1.3))
broken("edge at 1.300 m", drawn_t50_native=e2[0], drawn_t50_label=e2[1])
e3 = t50_edge(edges(1.292, False))
broken("no zero offset", drawn_ratio=e3[1] / e3[0], drawn_t50_label=e3[1])
broken("zero offset subtracted in the reading without it", rms_no_offset=max(OTHER[1.292, True].values()))
f, s = on_fig3(SAME)
broken("label = native", **column_claims(f["readings"]), rms_g_load=s["rms_g_load"], rms_g_wash=s["rms_g_wash"], area_label_5000s=f["readings"]["area_label"], area_ratio=f["readings"]["area_ratio"])
SAME_LAD = {m: M.breakthrough(SAME.resistances(m), 20, 8, p)[0]
            for m, p in ((0.25, ((25.0, 2500.0),)), (4, ((50.0, 4000.0),)), (16, ((50.0, 4000.0),)), (1 / 8, ((5.0, 1000.0),)), (1 / 16, ((1.0, 120.0),)))}
broken("label = native in every column (ratio 1 on any grid)", **ladder([SAME_LAD[0.25]["t50_ratio"], f["readings"]["t50_ratio"], SAME_LAD[4]["t50_ratio"], SAME_LAD[16]["t50_ratio"]], IDEAL["ratio"]),
       **{f"{c}_{t}": SAME_LAD[m][k] for t, m in (("x4", 0.25), ("div4", 4), ("div16", 16)) for c, k in (("t50_ratio", "t50_ratio"), ("label_max", "max"))},
       t50_ratio_x8=SAME_LAD[1 / 8]["t50_ratio"], t50_ratio_x16=SAME_LAD[1 / 16]["t50_ratio"])
charge = replace(C, nu=(C.nu[0], C.nu[0]))
f, s = on_fig3(charge)
broken("label with the charge of the native protein", **column_claims(f["readings"]), rms_g_load=s["rms_g_load"], rms_g_wash=s["rms_g_wash"])
broken("only the dispersion is divided, by 10", ratio_smallest_rise=T10["ratio_change_dispersion"])
wet = M.equilibrium(replace(C, q_basis_solid=False))["stoich"]
broken("q per bead volume in the balance", area_ratio=wet[1] / wet[0], area_time_native=wet[0], area_time_label=wet[1],
       **{f"area_gap_{t}": max(abs(R[m]["area_native"] / wet[0] - 1), abs(R[m]["area_label"] / wet[1] - 1)) for t, m in (("x4", 0.25), ("table1", 1), ("div4", 4), ("div16", 16))})
leak = M.breakthrough(replace(C, film_to_bulk=1.05), 40, 20, ((50.0, 5000.0), (200.0, 15000.0)))[0]
broken("film flux into the liquid 5 % too large (solver only)", area_gap_table1=max(abs(leak["area_native"] / E["stoich"][0] - 1), abs(leak["area_label"] / E["stoich"][1] - 1)), t50_native=leak["t50_native"], t50_native_gap=abs(leak["t50_native"] / TAB.value["t50_native_s"] - 1))
salt_only = M.breakthrough(replace(C, dp=(10 * C.dp[0], *C.dp[1:])), 40, 30, FAST)[0]
broken("10 D_p for the salt only", ratio_change_bead=salt_only["t50_ratio"] - TEN["base"]["r"]["t50_ratio"], label_max_bead10=salt_only["max"], t50_ratio_bead10=salt_only["t50_ratio"])
every = TEN["D_p"]["r"]
broken("10 D_p in place of the film or the dispersion", **{k: v for k, v in ten(every["t50_ratio"], every["t50_ratio"], every["t50_ratio"]).items() if k != "ratio_change_bead"})


def against(exact):
    """Gaps and orders of the linear ladder against another closed form."""
    ex = np.array(exact).ravel()
    lim = LIN["values"][2] + (LIN["values"][2] - LIN["values"][1]) / 3
    err = np.abs(LIN["values"] / ex - 1)
    g = np.abs(lim / ex - 1)
    return dict(linear_mean_gap=max(g[[0, 2]]), linear_variance_gap=max(g[[1, 3]]), linear_order_exact=min(np.log2(err[1] / err[2])[[1, 3]]))


g = against(M.linear_moments(replace(C, salt=300.0), film=False))
broken("film term left out of the exact variance", linear_variance_gap=g["linear_variance_gap"], linear_order_exact=g["linear_order_exact"])
broken("salt 1 % too high in the closed form", linear_mean_gap=against(M.linear_moments(replace(C, salt=303.0)))["linear_mean_gap"])
LUP = M.linear_ladder(C, "upwind")
broken("first-order upwind", axial_order_mean=AXUP["order_mean"][0], axial_order_late=AXUP["order_late"], linear_order_exact=min(LUP["exact_orders"][-1, [1, 3]]))
broken("the order after the first 500 s judged by the same window", axial_order_in_window=bool(1.70 <= AX["order_late"] <= 2.05))
both = M.breakthrough(replace(SAME, dp=(C.dp[0], C.dp[1] / 2, C.dp[2] / 2)), 40, 20, FAST)[0]
broken("the other diffusivity changed as well", native_binding_ratio_half=both["t50_ratio"], native_binding_ratio_twice=both["t50_ratio"], native_binding_max_twice=both["max"])
broken("the label's own binding", native_binding_area_gap_half=abs(R[1]["area_ratio"] - 1), native_binding_area_gap_twice=abs(R[1]["area_ratio"] - 1))
broken("the label binds as the native protein in the converse run (selectivity 1 in place of 1.3)", converse_ratio_weaker_binding=TWICE["r"]["t50_ratio"])
hard = replace(C, dp=tuple(4 * d for d in C.dp))
t_hard = run("D_p x 4, all components", hard)["r"]["t50_label"]
hard_at = M.profile_at(hard, t_hard, 40, 30, 50.0)
broken("pore diffusivities of all components x 4 (a column in which the label overshoots before its half-feed time)", half_feed_label_max_between_beads=hard_at["label_max"],
       half_feed_native_position=hard_at["native_half"])
sharp_case = fronts(replace(C, nu=(C.nu[0], 5.16), keq=(C.keq[0], 0.00031), salt=237.6, feed=(C.feed[0], 0.5 * C.feed[0])))
broken("sensitivity: a weak label of charge 5.16 at 237.6 mM and one in 2, where the label front is no sharp jump", ideal_fronts_are_sharp=sharp_case["sharp"])
old = CASES["new label (charge 4.3, k_eq 0.045), 120 mM salt"]
old = replace(old, nu=C.nu, keq=C.keq)
fo = M.breakthrough(old, 40, 20)[0]
broken("new case with the label of Table 1", **reuse(ideal_noting(old)[0], fo), reuse_area_gap=abs(fo["area_ratio"] / NEW["ideal"]["area_ratio"] - 1))
broken("a label that binds 1.1 times less where S = 0.9 and 30 are tried", reuse_stops_and_warnings=[False, bool(ideal_noting(C.label_weaker(1.1))[1]), *(bool(v["warned"]) for v in TRY.values())].__repr__())
say("| break row | claims that notice | claims that do not |\n|---|---|---|\n" + "".join(f"| {r} | {', '.join(f'`{x}`' for x in h)} | {', '.join(f'`{x}`' for x in m) or '-'} |\n" for r, h, m in CATCH))

# %%
print(f"run time (here {time.time() - T_START:.0f} s)")
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

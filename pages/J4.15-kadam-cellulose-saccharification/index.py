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
# title: "Kadam, Rydholm and McMillan (2004): what saccharification runs say about sugar inhibition"
# description: "A rate law for the enzymatic breakdown of cellulose, rebuilt from the paper: a tenfold exchange between rate and inhibition constants hardly moves its time courses. The calculated gain from holding glucose at 1 g/kg (below the glucose of every run; the paper does not calculate this case) stays near ten in this exchange but changes with refitted constants; at much lower glucose the exchange itself moves it."
# categories: [sec:J, struct:S1, struct:S10, tier:T1, data:tier4]
# date: 2026-12-24
# ---
#
# # Kadam, Rydholm and McMillan (2004): what saccharification runs say about sugar inhibition
#
# **Catalog ID:** `J4.15` · **Structures:** `S1`, `S10` · **Tier:** T1
#
# Enzymes break the cellulose of pretreated corn stover down to cellobiose and glucose, and these sugars slow the
# enzymes. This page rebuilds the rate law of Kadam et al. from its printed equations and constants, compares it with
# their digitised time courses, shows an exchange of constants that those runs hardly see, and computes what the
# exchange does to a process that removes glucose.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.8"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J4.15-kadam-cellulose-saccharification"  # equals the page directory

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
# Imports. pymrm (in model.py): NumJac, newton, checks.observed_orders, checks.find_roots; here
# checks.check_jacobian and checks.find_roots. numpy and scipy: the interpolants, the second route and the refits.
import contextlib
import io
import re
from functools import partial

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import NumJac
from pymrm.checks import check_jacobian, find_roots
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Glucose from cellulose is the feed of a fermentation. The enzymes are inhibited by the sugars they make, so a batch
# slows down as it proceeds, and removing glucose (for example by fermenting it in the same vessel) should help. How much
# it helps is a question about the rate at low sugar. Kadam et al. validated the model on batch runs, among them runs with
# up to 50 g/kg added glucose, write that inhibition by the three sugars "is well captured by the model" (p. 702) and that
# it "has the potential to be used for *in silico* optimization of the hydrolysis portion of a bioethanol process"
# (p. 704). They also write that it "is capable of predicting hydrolysis performance beyond the range of experimental
# conditions used to estimate the model parameters" (p. 704), and they make no forecast for glucose removal. Scott et al. (2015, p. 256) write that it "has been used in a
# number of biofuel production processes flowsheets evaluation". This page asks which predictions of glucose removal the
# paper's own runs support.
#
# **What was known.** Sin, Meyer and Gernaey (2010) analysed the identifiability of this model; their paper
# was not read. Scott et al. (2015, p. 256) report its result as 6 of 26 parameters identifiable from the original data. Scott et al.
# refit the law to other corn stover runs and write that, for correlated parameters, "one can calculate sets of parameter
# values showing the same fit to the experimental values" (p. 259). For their extended model on their data they write that
# "large variation in the value of K1IG only produces small changes in J" (p. 263), $J$ being their objective function;
# that is a low sensitivity, which they keep apart from correlation. That constants of this model are correlated is their result too (p. 259). This page adds one such exchange written out, its size on the runs of Kadam et al., and which
# predictions of glucose removal it moves.

# %% [markdown]
# ## The published model
#
# All concentrations are in g per kg of total mass (p. 701), time in h. $S$ is cellulose, $G_2$ cellobiose, $G$ glucose,
# $X$ xylose (constant). Enzyme 1 is the cellulase (CBH and EG), enzyme 2 the beta-glucosidase; B is bound, F free, T total.
#
# $$E_{iB} = \frac{E_{i\max}K_{i\mathrm{ad}}E_{iF}S}{1+K_{i\mathrm{ad}}E_{iF}}\ (2),\qquad E_{iT}=E_{iF}+E_{iB}\ (9),\qquad
# R_S = S/S_0\ (11)$$
#
# $$r_1=\frac{k_{1r}E_{1B}R_S S}{1+\frac{G_2}{K_{1IG2}}+\frac{G}{K_{1IG}}+\frac{X}{K_{1IX}}}\ (3),\qquad
# r_2=\frac{k_{2r}(E_{1B}+E_{2B})R_S S}{1+\frac{G_2}{K_{2IG2}}+\frac{G}{K_{2IG}}+\frac{X}{K_{2IX}}}\ (4)$$
#
# $$r_3=\frac{k_{3r}E_{2F}G_2}{K_{3M}\left(1+\frac{G}{K_{3IG}}+\frac{X}{K_{3IX}}\right)+G_2}\ (5)$$
#
# $$\frac{dS}{dt}=-r_1-r_2\ (6),\qquad \frac{dG_2}{dt}=1.056\,r_1-r_3\ (7),\qquad \frac{dG}{dt}=1.111\,r_2+1.053\,r_3\ (8)$$
#
# Cellulose goes to cellobiose ($r_1$) or directly to glucose ($r_2$) on the surface; cellobiose goes to glucose in
# solution ($r_3$). All three rate constants follow one Arrhenius law with $E_a = -5540$ cal/mol in the paper's sign
# convention (Eq. 10), and no inhibition or adsorption constant depends on temperature. The paper calls the single Arrhenius relationship
# "a simplification of reality" (p. 701).
#
# **The exchange (written out on this page).** Multiply $k_{1r}$ and $k_{2r}$ by $s$ and divide the six inhibition constants of $r_1$
# and $r_2$ by $s$; leave $r_3$ alone. With $\Sigma$ the sum of the three sugar terms at the printed constants, each of the
# two rates changes by the exact factor
#
# $$\frac{1+\Sigma}{1/s+\Sigma}.$$
#
# Where $\Sigma$ is much larger than 1 and than $1/s$ the factor is close to 1 and only the products $k K$ are left in the rate.
# With no sugar the factor is $s$. "k x10" below is $s=10$ (rate constants times ten, inhibition constants over ten), "k/10" is
# $s=0.1$ and "k/100" is $s=0.01$.
#
# **Glucose held at a level (the page's own case).** $dG/dt=0$ and $G$ = the level; everything else as in the standard run.
# Cellobiose stays in the solution and still inhibits $r_1$, so "no glucose" is not "no inhibition".
#
# | symbol | meaning | code |
# |---|---|---|
# | $S, G_2, G$ | cellulose, cellobiose, glucose | unknowns 0, 1, 2 |
# | $E_{1F}, E_{2F}$ | free enzymes | unknowns 3, 4 |
# | $r_1, r_2, r_3$ | Eqs. 3 to 5 | `rates` |
# | $s$ | the exchange | `scale(s)` |
# | Table 1 | constants | `P0` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (Table 1, p. 701).** Six entries were established independently, twelve by regression on the standard
# shake-flask runs. Conditions: 10 % solids with about 60 % cellulose, so 60 g/kg cellulose; 45 mg protein per g cellulose, so 2.7 g/kg; 45 °C.
#
# **Not printed, so CHOSEN or DIGITISED here.**
#
# - *The split of the protein over the two enzymes.* Two amounts, $E_{1T}$ = 1.77 and $E_{2T}$ = 0.0665 g/kg, are fitted to the
#   drawn curves of Fig. 4 and rounded. Together they are less than the 2.7 g/kg charged; the paper does not say what the rest is.
# - *The sugars of the first sample.* Read from the first markers of the figures. The cellobiose start of the
#   added-glucose runs and of the 40, 50 and 55 °C runs is not drawn: the standard value is used.
# - *The cellulose at the first sample.* 60 g/kg minus the sugar already present, over 1.111 or 1.056. This rule fits Fig. 4;
#   it does not explain where that sugar came from (R7).
# - *The page's own cases:* $s$ = 10, 0.1 and 0.01, the held levels, the 75 % criterion (the standard run gets there within its 168 h;
#   50 and 90 % are in the sensitivity table), the washed-solids cases, and every threshold in the claims.
#
# The thresholds were set with planning values known, so passing them is no surprise; the margins are printed.
# The windows of the refit claims (`c17_refit_*`, `c17_k10_*`, `c11_washed_refit_*`) were set after the page's own
# values had been seen; they guard against change and test nothing.
#
# **Units.** Table 1 gives $k_{1r}$ and $k_{2r}$ in g/(mg h), which equals the kg/(g h) of the Notation (p. 704) and gives
# $r$ in g/(kg h). The Notation prints that unit for $k_{3r}$ too, but Eq. 5 needs the 1/h of Table 1. $K_{ad}$ is called a dissociation constant with unit g/g, but Eq. 2 uses it as an association constant in kg/g.

# %%
print("Table 1 as used:", {k: v for k, v in M.P0.items()})
print("first samples: G, G2, X, added G, added G2 (g/kg), temperature (C), and S(0) by the rule")
for r, v in M.RUNS.items():
    print(f"  {r:13s}", *(f"{x:6.2f}" for x in v), f"  S(0) {M.s0_rule(r):.2f}")
print(f"enzymes (CHOSEN): E1T {M.E1T}, E2T {M.E2T} g/kg")

# %% [markdown]
# ## The data
#
# The paper prints no time course as numbers. Three files were digitised (tier 4) from the native figure images; the sidecars
# give method and reading error.
#
# - **Curves labelled "Predicted"** in Figs. 4 to 7 and 9: model output of the paper. They test this page's reading of the equations.
# - **Points labelled "Experimental"** in the same figures: 108 measured values.
# - **Fig. 8**: shares of the three sugar terms and the normalised rate $r_1$, calculated by the authors.
#
# *Not read:* the 55 °C curve, the 50 and 55 °C points, the cellobiose points of Fig. 4, and markers of the first
# hours that lie on each other. The paper reports that the model "falters after 24 h for 55 °C" (p. 703). *Not scored:* Figs. 2 and 3, the initial-rate experiments (R7). The check
# values come from other scripts than the page's.

# %%
CURVES = load_data("kadam-2004-drawn-curves.csv", page=PAGE)
POINTS = load_data("kadam-2004-measured-points.csv", page=PAGE)
FIG8 = load_data("kadam-2004-fig8.csv", page=PAGE)
for f in ("kadam-2004-drawn-curves.csv", "kadam-2004-measured-points.csv", "kadam-2004-fig8.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print(len(CURVES), "reads of drawn curves,", len(POINTS), "measured points")

# %% [markdown]
# ## PyMRM implementation
#
# Five unknowns per run and no space: the state has shape `(n_cases, 5)`. The balances of $S$, $G_2$ and $G$ advance by the trapezoidal
# rule; the two adsorption balances (Eq. 2 in Eq. 9) are algebraic rows of the same system. `NumJac((n_cases, 5))` couples
# the five unknowns of a case and nothing between cases, so all cases, each with its own constants and time grid, go into one `newton` call per
# step. The grid is uniform in $\log(1+t/a)$. Hours, largest changes and check values are extrapolated from 400 and 800
# steps unless stated here, the sensitivity table from 200 and 400. The hours of the refits come from one march of 400
# steps, R6 and Fig. 8 from one of 800. The scores against the figures and the refits use the explicit Runge-Kutta
# solver `rk4` of `model.py`, not pymrm. Hours
# to a conversion are roots (`checks.find_roots`) on the Hermite interpolant of the march, and the largest change between
# two sets is taken over all stationary points of their difference.
#
# The Jacobian is checked first, then the check table. No result is shown before both pass.

# %%
_q = M.Stack([M.run_case("standard"), M.held_case(0.0, p=M.scale(10.0)), M.washed_case(5.0)])
_y0 = np.stack([_q.S0, _q.C0 + 0.3, _q.G0 + 0.5, *M.free_both(_q, _q.S0)], axis=-1)
_jac = check_jacobian(M.step_function(_q, NumJac((_q.n, 5)), _y0, np.full(_q.n, 0.1), 0.5), 0.9 * _y0)
assert _jac["ok"]
print(f"Jacobian of one step against central differences: ok, relative mismatch below 1e-4 (here {_jac['max_rel_error']:.0e})")

X = M.exchange()
W = M.washed()
SH = M.shares()
EFF = M.efficiencies()
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(X, W, SH, EFF), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol "
      f"(here worst |deviation|/rtol {max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")

# %% [markdown]
# ## Results
#
# ### The message

# %%
R0, R1, G1 = M.ratios(X, 0.0), M.ratios(X, 1.0), M.gains(X)
H0, H1, HB = X["held"][0.0], X["held"][1.0], X["batch"]
ALL = M.Points(POINTS)
FITS = M.refits(ALL)
RANGE = M.refit_range(FITS)
SQ = M.exchange(s0=M.CELLULOSE, T=1000.0, levels=(0.0, 1.0), **M.RS2)
SQ_RMS = ALL.rms(M.CELLULOSE, **M.RS2)
RMS = {t: ALL.rms(p=M.scale(s)) for t, s in M.SETS.items()}
HELD0_RATIO = H0["div10"] / H0["x10"]
K10 = {r["free"]: r for r in FITS if r["K"] == 10.0}
say("**Enzymes that turn cellulose into sugar are slowed by the sugar they make, and Kadam, Rydholm and McMillan (2004) fitted "
    "a rate law with this effect to their runs. Every time course in their paper starts above 4 g/kg of glucose, where the "
    "fitted law is already strongly slowed, so the runs do not fix how fast the enzymes are at low sugar: make the inhibition "
    "constants of the two cellulose reactions ten times larger and their rate constants ten times smaller, or the reverse, and "
    "the calculated glucose moves by less than 0.2 g/kg. This page then uses the law for glucose removal, which the paper does "
    "not calculate and its runs do not cover. With glucose held at 1 g/kg all three sets of constants reach 75 % conversion "
    "about ten times sooner than the standard run without removal, but with constants refitted to the measured points the gain "
    "ranges at least from <<u:.1f>> to <<v:.0f>> times. With no glucose at all the times of the three sets differ by a factor of "
    "almost seventy, so these runs do not support a forecast of what is gained there.**",
    u=K10[7]["batch"] / K10[7]["held"][1.0], v=RANGE["gain"][1])
say("**Condition.** The paper does not calculate glucose removal, and 1 g/kg is below every glucose level in its time courses, "
    "so these hours come from the printed law used outside its data. The three sets give <<x:.0f>> to <<y:.0f>> h, against about "
    "<<b:.0f>> h without removal. They are less certain than the exchange suggests: with the other constants refitted to the "
    "measured points the hours are about <<lo:.0f>> to <<hi:.0f>> for $K_{1IG}$ from 0.01 to 3 g/kg, and <<t1:.0f>> or <<t2:.0f>> h "
    "with $K_{1IG}$ = 10 g/kg (11 or 7 constants free), where the fit is a little worse (rms <<e1:.2f>> or <<e2:.2f>> against "
    "<<e3:.2f>> to <<e4:.2f>> g/kg up to 3 g/kg; R4). That is no upper limit: with seven constants free the hours keep rising with $K_{1IG}$ (R4). "
    "With $R_S$ squared, a rival law that fits those points better than the printed law when 60 g/kg cellulose is taken at the "
    "first sample (R4), it is <<sq:.0f>> h. The batch with glucose held at 1 g/kg "
    "is <<g1:.1f>> to <<g2:.1f>> times faster in the three sets, about <<g3:.0f>> to <<g4:.0f>> times in the refits up to 3 g/kg, "
    "<<u1:.0f>> or <<u2:.1f>> times at 10 g/kg (11 or 7 free) and <<g5:.0f>> times with $R_S$ squared.",
    x=min(H1[t] for t in ("x10", "printed", "div10")), y=max(H1[t] for t in ("x10", "printed", "div10")), b=HB["printed"],
    lo=RANGE["hours"][0], hi=RANGE["hours"][1], t1=K10[11]["held"][1.0], t2=K10[7]["held"][1.0], e1=K10[11]["rms"],
    e2=K10[7]["rms"], e3=RANGE["rms"][0], e4=RANGE["rms"][1], sq=SQ["held"][1.0]["printed"], g1=min(G1), g2=max(G1),
    g3=RANGE["gain"][0], g4=RANGE["gain"][1], u1=K10[11]["batch"] / K10[11]["held"][1.0],
    u2=K10[7]["batch"] / K10[7]["held"][1.0], g5=M.gains(SQ)[1])

# %% [markdown]
# ### R1. The model redraws most of the paper's curves (DIGITISED)

# %%
FIT = M.redraw(CURVES)
SC = M.curves_at_chosen(CURVES)
T50_AS_55 = M.curves_at_chosen(CURVES, runs={**M.RUNS, "T50": M.RUNS["T55"]})["T50"]
FIG = {"standard": "Fig. 4, standard", "xylose40": "Fig. 6, 40 g/kg xylose", "cellobiose30": "Fig. 7, 30 g/kg cellobiose",
       "T40": "Fig. 9, 40 °C", "glucose50": "Fig. 5, 50 g/kg glucose", "glucose30": "Fig. 5, 30 g/kg glucose", "T50": "Fig. 9, 50 °C"}
fig, axs = plt.subplots(2, 4, figsize=(13, 6))
tt = np.linspace(0, 168, 300)
for a, (r, title) in zip(axs.flat, FIG.items()):
    for tag, col in (("printed", "C0"), ("div10", "C1")):
        y = X["m"].fine.at(X["at"][tag, r], tt)
        a.plot(tt, y[:, 2], color=col, ls="-" if tag == "printed" else "--", label=f"glucose, {'printed' if tag == 'printed' else 'k/10'}")
        a.plot(tt, y[:, 1], color=col, ls="-" if tag == "printed" else "--", lw=0.8)
    for d, mk, lab in ((CURVES, "k_", "drawn curve"), (POINTS, "r.", "measured")):
        q = d[d["run"] == r]
        a.plot(q.time_h, q.value_g_per_kg, mk, ms=8 if mk == "k_" else 4, label=lab)
    a.set_title(title, fontsize=9)
axs[0, 0].legend(fontsize=7)
axs[0, 3].set_xlabel("time (h)")
for a in axs[1, :3]:
    a.set_xlabel("time (h)")
for a in axs[:, 0]:
    a.set_ylabel("g/kg")
axs[1, 3].axis("off")
fig.suptitle("Glucose (thick) and cellobiose (thin); the printed set and k/10 lie almost on each other")
fig.tight_layout()
plt.show()
S54, S55 = 54.0, 55.0  # g/kg at the first sample, tried instead of the rule (CHOSEN)
ALT = {r: M.Points(CURVES, [r]).rms(v) for r, v in (("glucose30", S54), ("T50", S55), ("glucose50", S54))}
say("Fitting the two enzyme amounts to the 18 reads of Fig. 4 gives $E_{1T}$ = <<e1:.3f>> and $E_{2T}$ = <<e2:.4f>> g/kg. With the rounded values, the "
    "rms difference to the drawn curves in g/kg is:\n\n| curve | rms |\n|---|---|\n" + "\n".join(f"| {FIG[r]} | {SC[r]:.2f} |" for r in FIG)
    + "\n\nFig. 4 was used for the two amounts; the others are predictions. **Not reproduced:** the 30 g/kg glucose curve and the 50 °C "
    "curve. Both depend on the cellulose at the first sample, which the paper does not print: with a value chosen here to fit each curve, <<s1:.0f>> instead of <<r1:.1f>> g/kg "
    "(30 g/kg run) and <<s2:.0f>> instead of <<r2:.1f>> g/kg (50 °C run) the rms falls to <<a:.2f>> and <<b:.2f>>. The first change makes "
    "the 50 g/kg curve worse (rms <<c:.2f>> instead of <<d:.2f>>), so this does not show which start the authors used. The paper also draws "
    "its 50 and 55 °C curves almost on top of each other, which Eq. 10 does not give; the cause of that is not established.",
    e1=FIT["E1"], e2=FIT["E2"], s1=S54, r1=M.s0_rule("glucose30"), s2=S55, r2=M.s0_rule("T50"), a=ALT["glucose30"], b=ALT["T50"],
    c=ALT["glucose50"], d=SC["glucose50"])

# %% [markdown]
# ### R2. The two results printed as numbers

# %%
say("The paper prints 24-h hydrolysis efficiencies of \"53% vs 46%\" at 0 and 50 g/kg background xylose (p. 702). The model gives "
    "<<a:.1f>> and <<b:.1f>> % if the sugar of the first sample is counted, <<c:.1f>> and <<d:.1f>> % if it is not. The paper does not "
    "define the efficiency; the first reading is the one that matches.",
    a=EFF["counted"][0], b=EFF["counted"][1], c=EFF["net"][0], d=EFF["net"][1])

# %% [markdown]
# ### R3. The sugar terms dwarf the 1 in the denominator

# %%
TERMS = M.sugar_terms()
TERM_MIN = min(min(v) for v in TERMS.values())
FIG6_0H = 4.6  # g/kg glucose: the lowest marker at 0 h of Fig. 6, DIGITISED on this page
START_MIN = min(FIG6_0H, min(v[0] for v in M.RUNS.values()))
print("sum of the sugar terms at the first sample")
for r, (a, b) in TERMS.items():
    print(f"  {r:13s} r1 {a:7.1f}   r2 {b:7.1f}")
say("The smallest of the 16 sums is <<m:.1f>> (40 °C run, $r_2$; its first marker is read as 5.25 g/kg glucose). The lowest first marker is at about "
    "<<g:.1f>> g/kg glucose (Fig. 6, 0 h); the page starts that run at <<s:.1f>>, the next marker. With $K_{1IG2}$ = 6.1 and $K_{1IG}$ = 12.4 g/kg, the values the paper quotes from Oh et al. (p. 702), the sum for "
    "$r_1$ in the standard run would be <<o:.2f>> instead of <<p:.0f>>. The paper gives reasons: Oh et al. have no direct reaction to glucose, their lower inhibition of $r_1$ \"may be "
    "balanced by the higher inhibition they observed\" for $r_3$, and enzymes, loadings and temperatures differ (p. 702).",
    m=TERM_MIN, g=START_MIN, s=M.RUNS["xylose40"][0], o=M.sugar_terms(M.OH)["standard"][0], p=TERMS["standard"][0])

# %% [markdown]
# ### R4. What the runs say about the exchange

# %%
NAME = {"x10": "k x10", "printed": "printed", "div10": "k/10", "div100": "k/100"}
say("| set | $K_{1IG}$, $K_{2IG}$ (g/kg) | largest change of glucose, eight runs, 0 to 168 h (g/kg) | rms to the 108 points (g/kg) |\n|---|---|---|---|\n"
    + "\n".join(f"| {NAME[t]} | {0.1 / s:g}, {0.04 / s:g} | "
                + ("0" if t == "printed" else f"{X['change'][t]:.3f}") + f" | {RMS[t]:.3f} |" for t, s in M.SETS.items())
    + "\n\nThe points do not tell the first three sets apart. At k/100 the change is no longer hidden.")
print("other constants refitted to the 108 points at a held K_1IG (7 free: K_2IG = 0.4 K_1IG held; 11 free: only K_1IG held)")
print("  K_1IG  free   rms    hours to 75 %: batch, held at 1 g/kg   gain")
for r in FITS:
    print(f"  {r['K']:5g}   {r['free']:2d}   {r['rms']:.2f}   {r['batch']:8.0f} {r['held'][1.0]:14.1f} {r['batch'] / r['held'][1.0]:14.1f}")
_r7 = {r["K"]: r["rms"] for r in FITS if r["free"] == 7}
_r11 = {r["K"]: r["rms"] for r in FITS if r["free"] == 11}
say("**How far up can the constants go?** With both glucose constants raised together and seven others refitted, the rms goes from <<a:.2f>> "
    "($K_{1IG}$ = 0.1) and <<b:.2f>> (1) to <<c:.2f>> (10) and <<d:.2f>> g/kg (100). So the points speak against 100, and against 10 only mildly. Within a factor of ten the runs therefore show little more than "
    "products of a rate constant and an inhibition constant; k/100 without a refit, and $K_{1IG}$ = 100 g/kg with seven constants free, are visibly worse. "
    "With $K_{1IG}$ alone held and eleven others free the scores at 10 and 100 are <<e:.2f>> and <<f:.2f>>, both better than the <<p:.2f>> of the printed law. The refitted constants themselves are not quoted: several are not determined. Each refit stops after at most 30 "
    "iterations in a flat valley, so the hours it implies are rounded in the text. The paper's own regression used the standard shake-flask runs (p. 701), not all these points.",
    a=_r7[0.1], b=_r7[1.0], c=_r7[10.0], d=_r7[100.0], e=_r11[10.0], f=_r11[100.0], p=RMS["printed"])
say("**A rival law.** $R_S$ squared with 60 g/kg cellulose at the first sample, without refitting Table 1 (the two enzyme amounts follow from Fig. 4), scores <<q:.2f>> against <<p:.2f>> "
    "for the printed law on the points. The paper uses the first power (Eq. 11). The rival is here because it changes the hours: <<h:.0f>> h at 1 g/kg.",
    q=SQ_RMS, p=RMS["printed"], h=SQ["held"][1.0]["printed"])

# %% [markdown]
# ### R5. What the exchange does to glucose removal

# %%
rows = [("batch", HB)] + [(f"held at {g:g} g/kg", X["held"][g]) for g in M.LEVELS]
say("Hours to 75 % conversion of the cellulose of the first sample:\n\n| glucose | k x10 | printed | k/10 | k/100 | k/10 over printed |\n|---|---|---|---|---|---|\n"
    + "\n".join(f"| {n} | " + " | ".join(f"{h[t]:.3g}" for t in M.SETS) + f" | {h['div10'] / h['printed']:.2f} |" for n, h in rows))
fig, ax = plt.subplots(figsize=(6.5, 4))
g = np.array(M.LEVELS)
for t, mk in zip(M.SETS, "^osD"):
    ax.plot(g, [X["held"][v][t] for v in M.LEVELS], mk + "-", label=NAME[t], alpha=0.5 if t == "div100" else 1)
ax.axhline(HB["printed"], color="k", ls=":", label="batch, printed")
ax.axvspan(START_MIN, 6, color="0.85", label="glucose in the time courses (from here up)")
ax.set(xscale="symlog", yscale="log", xlabel="glucose held at (g/kg)", ylabel="hours to 75 % conversion", xlim=(0, 6),
       title="Three sets agree within a quarter at 1 g/kg and part below")
ax.set_xscale("symlog", linthresh=0.03)
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
say("At 1 g/kg the exchange moves the hours by a factor <<a:.2f>> (k x10) or <<b:.2f>> (k/10); at 0.1 g/kg by <<c:.2f>> or <<d:.2f>>; with no glucose by "
    "<<e:.2f>> or <<f:.1f>>. This holds for the exchange up to a factor ten. At k/100 the gain at 1 g/kg is <<h:.1f>> instead of "
    "<<i:.1f>>.", a=R1[0], b=R1[1], c=M.ratios(X, 0.1)[0], d=M.ratios(X, 0.1)[1], e=R0[0], f=R0[1],
    h=M.gains(X, sets=("div100",))[0], i=G1[1])
SENS_BOTH = M.sensitivity()
SENS = SENS_BOTH["div10"]
HOLD = sum(M.holds(v) for v in SENS.values())
print("sensitivity: largest change of glucose (k x10, k/10); hours over printed at no glucose and at 1 g/kg (k x10, k/10); smallest gain at 1 g/kg")
for n, v in SENS.items():
    print(f"  {n:48s} {v['change']:.3f} | {v['at0'][0]:.3f} {v['at0'][1]:.2f} | {v['at1'][0]:.3f} {v['at1'][1]:.3f} | {v['gain']:.1f}")
CONV = {}
for c in (0.5, 0.9):
    h = {(t, k): M.hours_to(X, t, k, c) for t in ("x10", "printed", "div10") for k in (0.0, 1.0)}
    CONV[c] = [h[t, k] / h["printed", k] for k in (0.0, 1.0) for t in ("x10", "div10")]
    print(f"  {'criterion ' + format(c, '.0%') + ' instead of 75 %':48s}   -   | {CONV[c][0]:.3f} {CONV[c][1]:.2f} | {CONV[c][2]:.3f} {CONV[c][3]:.3f} |")
GAIN50 = [M.hours_to(X, t, "standard", 0.5) / M.hours_to(X, t, 1.0, 0.5) for t in ("x10", "printed", "div10")]
F8 = find_roots(lambda c: M.hours_to(X, "div10", "standard", c) / M.hours_to(X, "div10", 1.0, c) - 8, 0.6, 0.75)["roots"][0]
say("All verdicts hold in <<n:d>> of <<m:d>> cases: the run as used and <<k:d>> variants of the starts, the enzyme amounts and "
    "$K_{ad}$; the refits and $R_S$ squared are not among them. At 50 % conversion the gain at 1 g/kg is smaller, <<a:.1f>> to "
    "<<b:.1f>>: the verdict of more than 8 times needs a conversion above <<f:.0%>>. At 90 % the batch lies far beyond the runs.",
    n=HOLD, m=len(SENS), k=len(SENS) - 1, a=min(GAIN50), b=max(GAIN50), f=F8)

# %% [markdown]
# ### R6. What slows the standard run

# %%
_l = SH["printed", 168.0]
_e = SH["printed", 24.0]
SHARE_MAX = max(SH[t, 168.0][1].max() for t in ("printed", "div10", "div100"))
say("From the first sample to 168 h the calculated rate of cellulose loss falls to <<r:.4f>> of its start. As shares of the logarithm of that factor: "
    "less cellulose <<a:.0%>>, lower reactivity $R_S$ <<b:.0%>>, less bound cellulase <<c:.0%>>, more sugar <<d:.0%>>. At 168 h no factor carries a "
    "third in the printed, k/10 or k/100 set. At 24 h the sugar terms carry the largest share, <<e:.0%>>. The shares split a product; they do not say what would happen if one factor were removed.",
    r=_l[0], a=_l[1][0], b=_l[1][1], c=_l[1][2], d=_l[1][3], e=_e[1][3])

# %% [markdown]
# ### R7. Which experiment would tell, and what the initial-rate figures say

# %%
def third(a, b):
    """The reading error that keeps a difference at three times the error."""
    return abs(a - b) / 3


W5, W2, W60 = W[5.0, 1.0], W[2.0, 4.0], W[60.0, 4.0]
AGREE = [r for r in FITS if (r["K"], r["free"]) in ((0.1, 7), (1.0, 11), (3.0, 11))]


def washed_refit(rows):
    """Glucose made (g/kg) in 1 h by washed solids at 5 g/kg, one value per refit."""
    return [float(M.march([M.washed_case(5.0, p=r["p"])], 400).at(0, 1.0)[2]) for r in rows]


W_REFIT = washed_refit(AGREE)
WC = M.washed(carried=1.0)
DESIGNS = (("5 g/kg, 1 h", W5), ("2 g/kg, 4 h", W2), ("60 g/kg, 4 h", W60))
NEED = {n: third(v["glucose"]["printed"], v["glucose"]["div10"]) for n, v in DESIGNS}
_two = POINTS[(POINTS["run"] == "standard") & (POINTS["quantity"] == "glucose")].groupby("time_h")["value_g_per_kg"]
_gap = (_two.max() - _two.min())[_two.count() == 2]
EARLY, LATE = _gap[_gap.index <= 48], _gap[_gap.index >= 96]
say("| washed solids, no sugar | glucose made: k x10 | printed | k/10 | conversion, printed over k/10 | error needed (g/kg) | as part of the glucose |\n|---|---|---|---|---|---|---|\n"
    + "\n".join(f"| {n} | " + " | ".join(f"{v['glucose'][t]:.3f}" for t in ("x10", "printed", "div10"))
                + f" | {v['conversion']['printed'] / v['conversion']['div10']:.2f} | {NEED[n]:.3f} | {NEED[n] / v['glucose']['printed']:.1%} |"
                for n, v in DESIGNS))
say("**A proposal, not a designed experiment.** The error needed is a third of the difference between the printed set and k/10. At 60 g/kg the solids make so much sugar that the sets differ by "
    "only <<r:.0%>> of the glucose. At 5 g/kg for 1 h they differ by <<q:.0%>>, and an error of about <<a:.2f>> g/kg is enough; "
    "at 2 g/kg for 4 h it must be about <<b:.2f>> g/kg. The test finds rate constants that are too high, hardly any that are too low: k x10 would need <<c:.3f>> g/kg at 5 g/kg. It separates members of the exchange, not the constants in general: the refits with "
    "$K_{1IG}$ = 0.1 (7 free), 1 and 3 g/kg (11 free), which fit the points about equally well (rms <<m1:.2f>> to <<m2:.2f>> g/kg), "
    "all give <<w1:.2f>> to <<w2:.2f>> g/kg here. It needs sugar-free solids and enzyme: if the "
    "first-sample sugar comes along, diluted, the conversion ratio falls from <<e:.2f>> to <<f:.2f>>. The paper states no measurement error; the two vessels of Fig. 4 differ by <<v1:.1f>> to <<v2:.1f>> g/kg up to 48 h and by <<v3:.1f>> to <<v4:.1f>> g/kg from 96 h.",
    r=1 - 1 / (W60["glucose"]["printed"] / W60["glucose"]["div10"]), q=1 - W5["glucose"]["div10"] / W5["glucose"]["printed"],
    a=NEED["5 g/kg, 1 h"], b=NEED["2 g/kg, 4 h"], c=third(W5["glucose"]["x10"], W5["glucose"]["printed"]),
    m1=min(r["rms"] for r in AGREE), m2=max(r["rms"] for r in AGREE), w1=min(W_REFIT), w2=max(W_REFIT),
    v1=min(EARLY), v2=max(EARLY), v3=min(LATE), v4=max(LATE),
    e=W5["conversion"]["printed"] / W5["conversion"]["div10"], f=WC[5.0, 1.0]["conversion"]["printed"] / WC[5.0, 1.0]["conversion"]["div10"])
# ASSAY: Fig. 2 in the model
ASSAY = {s: M.residue_assay(s) for s in (60.0, 20.0, 6.0)}
CLOSEST = {s: sorted(v, key=lambda t: abs(v[t] - 0.5)) for s, v in ASSAY.items()}
CLOSE_MARGIN = min(abs(ASSAY[s][c[1]] - 0.5) - abs(ASSAY[s][c[0]] - 0.5) for s, c in CLOSEST.items())
print("Fig. 2 in the model: relative 4-h glucose rate per g of residue at S/S0 = 0.5 (the drawn line gives 0.5; the paper does not say per what)")
for s, v in ASSAY.items():
    print(f"  {s:3.0f} g/kg solids at S/S0 = 1: " + ", ".join(f"{NAME[t]} {x:.2f}" for t, x in v.items()) + f"; closest: {NAME[CLOSEST[s][0]]}")
FIG3 = 10 ** (4.60 - 1232.11 / 318.15)
_h = W[60.0, 1.0]["glucose"]
_t0 = W["hours to first-sample glucose"]
R8 = M.fig8_rate(FIG8.iloc[0, 1:4], FIG8.time_h)
say("**Fig. 2** (washed residue, 4 h) has low sugar, but its solids level is not printed, and which set comes closest to its line depends on that level. It "
    "decides nothing. **Fig. 3** gives <<f:.2f>> at 45 °C from its printed line, in a unit that is not printed; if that is g/(kg h), washed solids at 60 g/kg over the first hour give "
    "<<a:.2f>>, <<b:.2f>> and <<c:.2f>> for the three sets, so it cannot separate them either.", f=FIG3, a=_h["x10"], b=_h["printed"], c=_h["div10"])
say("**The first sample.** From washed solids the model needs <<t:.1f>> h to make the 6.5 g/kg glucose of the \"0 h\" sample, so that sugar is not explained by the rule for $S(0)$. "
    "The paper's solids were washed with water (p. 701), and its first samples still hold <<g:.1f>> g/kg glucose or more. "
    "**Fig. 8.** Eq. 3 gives <<r:.3f>> of the starting rate $r_1$ at 168 h where the paper draws <<d:.3f>>: the drawn rate line is not reproduced, cause not established. The drawn shares are not "
    "compared with the model, because their cellobiose share rises from 96 to 168 h, while the drawn cellobiose curves of Figs. 4, 6 and 7 fall.",
    t=_t0["printed"], g=START_MIN, r=R8[-1], d=FIG8.r1_normalised.iloc[-1])

# %% [markdown]
# ## Validation
#
# The march is compared with a second route: the adsorption balance in closed form and an adaptive Runge-Kutta 8(5,3) integrator. Both routes
# share the function `rates` and the choices of this page (starts, enzyme amounts, $K_{ad}$ as association constant). The rate laws themselves are
# checked by the table of values from other codes, which has the same choices, so nothing here tests those.

# %%
REF = M.references()
ORD = M.time_order(REF[0, 2])
GAP = M.limit_gap(REF)
CLOSED = M.closed_form_gap(X["m"].coarse, len(M.RUNS))
DRIFT = M.mass_drift()
print("glucose at 168 h, standard run, error on 200, 400, 800 steps:", " ".join(f"{e:.2e}" for e in ORD["err"]))
say("- **Order in time, two definitions** (window 1.9 to 2.1 for each): against the second route <<a:.3f>> and <<b:.3f>>; from the three grids alone <<c:.3f>>.\n"
    "- **The limit:** the extrapolated march agrees with the second route within 2e-5 relative for $S$, $G_2$ and $G$ of all eight runs at 168 h (here <<g:.0e>>).\n"
    "- **The algebraic rows** agree with the closed form of the adsorption balance within 1e-8 relative at every step of the eight runs (here <<h:.0e>>).\n"
    "- **Mass (an identity that holds by construction up to the printed rounding):** $S+G_2/1.056+G/1.111$ rises by <<d:.2e>> relative over 168 h, because 1.056 x 1.053 = <<p:.5f>> is not 1.111.",
    a=ORD["exact"][0], b=ORD["exact"][1], c=ORD["self"], g=GAP, h=CLOSED, d=DRIFT, p=M.Y1 * M.Y3)
_same = {"S0_standard", "E1B_first_sample", "E2F_first_sample", "factor_product", "Ea_from_slope"}
_plain = [n for n in CHECK if n in _same or n.startswith(("kT_", "sugar_terms"))]
print(f"check table: {len(_plain)} of {len(CHECK)} rows are plain arithmetic and guard the transcription only; the others come from other integrators: Radau and LSODA, and for the {sum(n.startswith('t75_') for n in _tab.name)} rows `t75_*` a Runge-Kutta 5(4) and LSODA")

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. The break table injects one defect or one competing reading at a time.

# %%
CH = "chosen"
SPEC = {  # name: (value, kind, options)
    "c1_fig4_rms": (FIT["fit"], "bound", dict(max=0.15, basis=CH, note="DIGITISED Fig. 4, 18 reads, two amounts fitted")),
    "c1_E1T": (FIT["E1"], "bound", dict(min=1.765, max=1.775, basis=CH, note="rounds to the 1.77 used")),
    "c1_E2T": (FIT["E2"], "bound", dict(min=0.0655, max=0.0675, basis=CH, note="within 0.001 of the 0.0665 used")),
    "c2_fig6_rms": (SC["xylose40"], "bound", dict(max=0.35, basis=CH, note="DIGITISED, predicted")),
    "c2_fig7_rms": (SC["cellobiose30"], "bound", dict(max=0.35, basis=CH, note="DIGITISED, predicted")),
    "c2_T40_rms": (SC["T40"], "bound", dict(max=0.35, basis=CH, note="DIGITISED, predicted")),
    "c3_eff_0": (EFF["counted"][0], "bound", dict(min=52, max=54, basis=CH, note="printed 53 %, p. 702")),
    "c3_eff_50": (EFF["counted"][1], "bound", dict(min=45, max=47, basis=CH, note="printed 46 %, p. 702")),
    "c4_min_terms": (TERM_MIN, "bound", dict(min=100, basis=CH, note="smallest of 16 sums")),
    "c4_min_start": (START_MIN, "bound", dict(min=4, basis=CH, note="DIGITISED first markers, g/kg")),
    "c5_change_x10": (X["change"]["x10"], "bound", dict(max=0.2, basis=CH, note="g/kg glucose, eight runs")),
    "c5_change_div10": (X["change"]["div10"], "bound", dict(max=0.2, basis=CH, note="g/kg glucose, eight runs")),
    "c6_ratio_x10": (R0[0], "bound", dict(max=0.2, basis=CH, note="no glucose, hours to 75 % over printed")),
    "c6_ratio_div10": (R0[1], "bound", dict(min=4, basis=CH, note="no glucose, hours to 75 % over printed")),
    "c7_ratio_x10": (R1[0], "bound", dict(min=0.75, max=1.35, basis=CH, note="1 g/kg held")),
    "c7_ratio_div10": (R1[1], "bound", dict(min=0.75, max=1.35, basis=CH, note="1 g/kg held")),
    "c8_change_div100": (X["change"]["div100"], "bound", dict(max=2, basis=CH, note="g/kg glucose, eight runs")),
    "c8_ratio_div100": (H0["div100"] / H0["printed"], "bound", dict(min=20, basis=CH, note="no glucose")),
    "c9_points_gap": (abs(RMS["div10"] - RMS["printed"]), "bound", dict(max=0.02, basis=CH, note="g/kg rms, 108 DIGITISED points")),
    "c9_refit_gap": (_r7[1.0] - _r7[0.1], "bound", dict(max=0.02, basis=CH, note="g/kg rms, seven refitted, K_1IG 1 against 0.1")),
    "c9_points_rms": (RMS["printed"], "value", dict(rtol=1e-3)),
    "c10_max_share": (SHARE_MAX, "bound", dict(max=1 / 3, basis=CH, note="168 h, printed, k/10, k/100")),
    "c11_ratio_2": (W2["conversion"]["printed"] / W2["conversion"]["div10"], "bound", dict(min=2, basis=CH, note="2 g/kg washed, 4 h")),
    "c11_ratio_5": (W5["conversion"]["printed"] / W5["conversion"]["div10"], "bound", dict(min=2, basis=CH, note="5 g/kg washed, 1 h")),
    "c11_ratio_60": (W60["glucose"]["printed"] / W60["glucose"]["div10"], "bound", dict(max=1.05, basis=CH, note="60 g/kg washed, 4 h")),
    "c11_fig2_closest": (", ".join(NAME[c[0]] for c in CLOSEST.values()), "exact",
                         dict(margin=CLOSE_MARGIN, min_margin=0.005, note="set closest to the line of Fig. 2 at 60, 20, 6 g/kg")),
    "c12_order_self": (ORD["self"], "bound", dict(min=1.9, max=2.1, basis="theory", note="three grids alone")),
    "c12_order_exact_min": (min(ORD["exact"]), "bound", dict(min=1.9, max=2.1, basis="theory", note="against the second route")),
    "c12_order_exact_max": (max(ORD["exact"]), "bound", dict(min=1.9, max=2.1, basis="theory", note="against the second route")),
    "c12_limit_gap": (GAP, "bound", dict(max=2e-5, basis="tolerance", note="eight runs, 168 h")),
    "c13_closed_gap": (CLOSED, "bound", dict(max=1e-8, basis="tolerance")),
    "c14_mass_drift": (DRIFT, "bound", dict(min=1e-4, max=1e-3, basis="identity", note="printed rounding of 1.056, 1.111, 1.053")),
    "c15_gain_min": (min(G1), "bound", dict(min=8, basis=CH, note="batch over 1 g/kg held, smallest of three sets")),
    "c15_gain_max": (max(G1), "value", dict(rtol=1e-3)),
    "c16_batch_x10": (HB["x10"], "value", dict(rtol=1e-3)),
    "c16_batch_printed": (HB["printed"], "value", dict(rtol=1e-3)),
    "c16_batch_div10": (HB["div10"], "value", dict(rtol=1e-3)),
    "c16_held1_x10": (H1["x10"], "value", dict(rtol=1e-3)),
    "c16_held1_printed": (H1["printed"], "value", dict(rtol=1e-3)),
    "c16_held1_div10": (H1["div10"], "value", dict(rtol=1e-3)),
    "c16_held0_x10": (H0["x10"], "value", dict(rtol=1e-3)),
    "c16_held0_printed": (H0["printed"], "value", dict(rtol=1e-3)),
    "c16_held0_div10": (H0["div10"], "value", dict(rtol=1e-3)),
    "c17_refit_hours_min": (RANGE["hours"][0], "bound", dict(min=9, max=10.5, basis=CH, note="flat valley: the digits depend on the stop of the refit")),
    "c17_refit_hours_max": (RANGE["hours"][1], "bound", dict(min=20, max=22, basis=CH, note="flat valley: the digits depend on the stop of the refit")),
    "c17_refit_gain_min": (RANGE["gain"][0], "bound", dict(min=9.5, max=10.5, basis=CH, note="flat valley: the digits depend on the stop of the refit")),
    "c17_refit_gain_max": (RANGE["gain"][1], "bound", dict(min=20, max=21.5, basis=CH, note="flat valley: the digits depend on the stop of the refit")),
    "c17_refit_rms_min": (RANGE["rms"][0], "bound", dict(min=1.37, max=1.39, basis=CH, note="g/kg, refits with K_1IG up to 3 g/kg")),
    "c17_refit_rms_max": (RANGE["rms"][1], "bound", dict(min=1.41, max=1.44, basis=CH, note="g/kg, refits with K_1IG up to 3 g/kg")),
    "c17_k10_hours_11": (K10[11]["held"][1.0], "bound", dict(min=16.2, max=17.3, basis=CH, note="K_1IG = 10, 11 free, flat valley")),
    "c17_k10_hours_7": (K10[7]["held"][1.0], "bound", dict(min=36.5, max=38.5, basis=CH, note="K_1IG = 10, 7 free, flat valley")),
    "c17_k10_gain_11": (K10[11]["batch"] / K10[11]["held"][1.0], "bound", dict(min=11.5, max=12.3, basis=CH, note="K_1IG = 10, 11 free")),
    "c17_k10_gain_7": (K10[7]["batch"] / K10[7]["held"][1.0], "bound", dict(min=5.3, max=5.65, basis=CH, note="K_1IG = 10, 7 free")),
    "c17_k10_rms_11": (K10[11]["rms"], "bound", dict(min=1.43, max=1.46, basis=CH, note="g/kg, K_1IG = 10, 11 free")),
    "c17_k10_rms_7": (K10[7]["rms"], "bound", dict(min=1.50, max=1.52, basis=CH, note="g/kg, K_1IG = 10, 7 free")),
    "c11_washed_refit_min": (min(W_REFIT), "bound", dict(min=0.15, max=0.19, basis=CH, note="g/kg glucose, 5 g/kg washed, 1 h, three refits")),
    "c11_washed_refit_max": (max(W_REFIT), "bound", dict(min=0.15, max=0.19, basis=CH, note="g/kg glucose, 5 g/kg washed, 1 h, three refits")),
    "c15_gain50_min": (min(GAIN50), "value", dict(rtol=1e-3)),
    "c15_gain50_max": (max(GAIN50), "value", dict(rtol=1e-3)),
    "c16_held0_ratio": (HELD0_RATIO, "value", dict(rtol=1e-3)),
    "c18_glucose30_s54_rms": (ALT["glucose30"], "value", dict(rtol=1e-3)),
    "c18_T50_s55_rms": (ALT["T50"], "value", dict(rtol=1e-3)),
    "c18_glucose50_s54_rms": (ALT["glucose50"], "value", dict(rtol=1e-3)),
    "c17_rs2_hours": (SQ["held"][1.0]["printed"], "value", dict(rtol=1e-3)),
    "c17_rs2_gain": (M.gains(SQ)[1], "value", dict(rtol=1e-3)),
    "c17_rs2_rms": (SQ_RMS, "value", dict(rtol=1e-3)),
    "c18_glucose30_rms": (SC["glucose30"], "value", dict(rtol=1e-3)),
    "c18_T50_rms": (SC["T50"], "value", dict(rtol=1e-3)),
    "c18_T50_as_55_rms": (T50_AS_55, "value", dict(rtol=1e-3)),
    "c18_fig8_end": (R8[-1], "value", dict(rtol=1e-3)),
    "c19_variants_hold": (HOLD, "exact", dict(note=f"of {len(SENS)} variants")),
    "c20_wash_hours": (_t0["printed"], "value", dict(rtol=1e-3)),
}
for name, (v, kind, opt) in SPEC.items():
    getattr(claims, kind)(name, v, **opt)


# %%
# One function per defect or competing reading; each returns the claims it recomputes.
def row_s0():
    f = M.redraw(CURVES, M.CELLULOSE)
    return {"c1_fig4_rms": f["fit"], "c1_E1T": f["E1"], "c1_E2T": f["E2"]}


def row_no_rs():
    f = M.redraw(CURVES, power=0.0)
    s = f["score"]
    warm = {**M.RUNS, "T50": M.RUNS["T55"]}
    as55 = M.curves_at_chosen(CURVES, runs=warm, power=0.0, E1=f["E1"], E2=f["E2"])["T50"]
    return {"c2_fig6_rms": s["xylose40"], "c2_fig7_rms": s["cellobiose30"], "c2_T40_rms": s["T40"],
            "c18_glucose30_rms": s["glucose30"], "c18_T50_rms": s["T50"], "c18_T50_as_55_rms": as55}


def row_k_alone():
    c = M.exchange(family=partial(M.scale, inhibition=False), levels=(), batch=False)["change"]
    return {"c5_change_x10": c["x10"], "c5_change_div10": c["div10"], "c8_change_div100": c["div100"]}


def row_K_alone():
    fam = partial(M.scale, rate=False)
    x = M.exchange(family=fam, levels=(0.0,), batch=False, runs={"standard": M.RUNS["standard"]})
    h, r = x["held"][0.0], M.ratios(x, 0.0)
    score = ALL.rms(p=fam(0.1))
    return {"c6_ratio_x10": r[0], "c6_ratio_div10": r[1], "c8_ratio_div100": h["div100"] / h["printed"],
            "c9_points_gap": abs(score - RMS["printed"]), "c9_points_rms": score}


def row_backward_euler():
    o = M.time_order(REF[0, 2], theta=1.0)
    return {"c12_order_self": o["self"], "c12_order_exact_min": min(o["exact"]), "c12_order_exact_max": max(o["exact"])}


def row_squared():
    b, h1, h0 = SQ["batch"], SQ["held"][1.0], SQ["held"][0.0]
    out = {f"c16_{n}_{t}": h[t] for n, h in (("batch", b), ("held1", h1), ("held0", h0)) for t in ("x10", "printed", "div10")}
    g50 = [M.hours_to(SQ, t, "standard", 0.5) / M.hours_to(SQ, t, 1.0, 0.5) for t in ("x10", "printed", "div10")]
    return {**out, "c15_gain_max": max(M.gains(SQ)), "c15_gain50_max": max(g50),
            "c16_held0_ratio": h0["div10"] / h0["x10"]}


def row_refit_03():
    r = M.refit_range(FITS, 0.3)
    return {"c17_refit_hours_min": r["hours"][0], "c17_refit_hours_max": r["hours"][1],
            "c17_refit_gain_min": r["gain"][0], "c17_refit_gain_max": r["gain"][1]}


def row_k3_for_k10():
    out = {}
    for r in (r for r in FITS if r["K"] == 3.0):
        h = r["held"][1.0]
        out.update({f"c17_k10_hours_{r['free']}": h, f"c17_k10_gain_{r['free']}": r["batch"] / h,
                    f"c17_k10_rms_{r['free']}": r["rms"]})
    return out


def row_rms_at_10():
    r = [K10[11]["rms"], K10[7]["rms"]]
    return {"c17_refit_rms_min": min(r), "c17_refit_rms_max": max(r)}


def row_washed_k10():
    w = washed_refit([K10[7]])
    return {"c11_washed_refit_min": min(w), "c11_washed_refit_max": max(w)}


def row_s0_rule():
    return {f"c18_{r}_s{v}_rms": M.Points(CURVES, [r]).rms() for r, v in (("glucose30", 54), ("T50", 55), ("glucose50", 54))}


def closest_at(levels):
    """Set closest to the line of Fig. 2 at each solids level."""
    return ", ".join(NAME[CLOSEST[s][0]] for s in levels)


def lowest_start(factor):
    """Lowest glucose of the first samples when the xylose run is read on an axis with ``factor``."""
    return min(factor * FIG6_0H, min(v[0] for n, v in M.RUNS.items() if n != "xylose40"))


ROWS = {
    "cellulose at the first sample 60 g/kg": row_s0,
    "R_S left out (enzymes refitted to Fig. 4)": row_no_rs,
    "xylose terms left out": lambda: {"c3_eff_50": EFF["no xylose terms"][1]},
    "sugar of the first sample not counted": lambda: {"c3_eff_0": EFF["net"][0], "c3_eff_50": EFF["net"][1]},
    "K_1IG2 and K_1IG of Oh et al.": lambda: {"c4_min_terms": min(min(v) for v in M.sugar_terms(M.OH).values())},
    "first marker of Fig. 6 read on the cellobiose axis": lambda: {"c4_min_start": lowest_start(0.5)},
    "rate constants changed alone": row_k_alone,
    "inhibition constants changed alone": row_K_alone,
    "glucose held at 0 instead of 1 g/kg": lambda: {"c7_ratio_x10": R0[0], "c7_ratio_div10": R0[1]},
    "glucose held at 0.1 instead of 1 g/kg": lambda: {"c7_ratio_div10": M.ratios(X, 0.1)[1]},
    "sensitivity: refits at K_1IG = 3 g/kg in place of 10": row_k3_for_k10,
    "sensitivity: refits at K_1IG = 10 g/kg in place of up to 3": row_rms_at_10,
    "sensitivity: washed test with the K_1IG = 10, 7 free refit": row_washed_k10,
    "sensitivity: the page's rule for S(0) in place of 54 and 55 g/kg": row_s0_rule,
    "refit with K_1IG at 100 instead of 1 g/kg": lambda: {"c9_refit_gap": _r7[100.0] - _r7[0.1]},
    "all cellulase bound": lambda: {"c10_max_share": max(v[1].max() for (_, h), v in M.shares(all_bound=True).items() if h == 168.0),
                                    "c18_fig8_end": M.fig8_rate(FIG8.iloc[0, 1:4], FIG8.time_h, all_bound=True)[-1]},
    "sugar of the first sample carried into the washed runs": lambda: {
        "c11_ratio_2": WC[2.0, 4.0]["conversion"]["printed"] / WC[2.0, 4.0]["conversion"]["div10"],
        "c11_ratio_5": WC[5.0, 1.0]["conversion"]["printed"] / WC[5.0, 1.0]["conversion"]["div10"]},
    "washed solids 5 instead of 60 g/kg, 1 h": lambda: {"c11_ratio_60": W5["glucose"]["printed"] / W5["glucose"]["div10"]},
    "Fig. 2 assay at 60 g/kg solids only": lambda: {"c11_fig2_closest": closest_at((60.0, 60.0, 60.0))},
    "backward Euler in time": row_backward_euler,
    "factor 1.111 on r3 in the march only": lambda: {"c12_limit_gap": M.limit_gap(REF, y3=1.111)},
    "K_1ad 0.41 in the closed form only": lambda: {"c13_closed_gap": M.closed_form_gap(X["m"].coarse, len(M.RUNS), 0.41)},
    "factor 1.000 on r3": lambda: {"c14_mass_drift": M.mass_drift(1.0)},
    "k/100 among the three sets": lambda: {"c15_gain_min": min(M.gains(X, sets=("x10", "printed", "div100"))),
                                           "c15_gain50_min": min(M.hours_to(X, t, "standard", 0.5) / M.hours_to(X, t, 1.0, 0.5)
                                                                 for t in ("x10", "printed", "div100")),
                                           "c20_wash_hours": _t0["div100"]},
    "R_S squared, 60 g/kg at the first sample": row_squared,
    "R_S as printed in place of its square": lambda: {"c17_rs2_hours": H1["printed"], "c17_rs2_gain": G1[1], "c17_rs2_rms": RMS["printed"]},
    "refits with glucose held at 0.3 g/kg": row_refit_03,
    "k/100 in place of k/10 in the variants": lambda: {"c19_variants_hold": sum(M.holds(v) for v in SENS_BOTH["div100"].values())},
}
claims.define_rows(list(ROWS))
print(f"{'defect or competing reading':56s} claim: value on the page -> value in the row")
for label, run in ROWS.items():
    for name, broken in run().items():
        caught = claims.breaks(label, name, broken)
        v = claims[name]
        small = isinstance(v, float) and abs(v) < 1e-7
        digits = ".2g" if name.startswith(("c17_refit", "c17_k10")) else ".4g"
        shown = v if isinstance(v, (str, int)) else ("(below its bound)" if small else format(v, digits))
        print(f"{label:56s} {name}: {shown} -> {broken if isinstance(broken, (str, int)) else format(broken, digits)}"
              f"{'' if caught else '   NOT CAUGHT'}")

# %% [markdown]
# ## What pymrm adds
#
# Little in numerics: five unknowns and no space, so a SciPy integrator would do, and the second route here is one. pymrm supplies
# `NumJac` and `newton` for a march in which the adsorption balances stay implicit rows and many cases run at once, `checks.check_jacobian`,
# `checks.observed_orders` and `checks.find_roots`. The scores and the refits do not use it. The page extends the paper with the exchange written out, its size on the paper's runs, and
# the case with glucose held at a level. That few constants of this model can be identified from the original data was already in Sin et al. (2010), as
# Scott et al. (2015, p. 256) report, and that sets of correlated constants can fit equally well is in Scott et al. (p. 259).

# %% [markdown]
# ## Reuse
#
# - **Another enzyme or substrate:** give `Case` your own `p` (all 16 constants of `P0`), `E1` and `E2` (the split of the protein), `S0`,
#   `C0`, `G0` and `X`, and call `march([case])`. The split and the first sample are the inputs that this paper does not print; measure them. `T` must exceed the
#   time you ask for, or `time_of` and `at` stop with an error.
# - **Another held level:** `held_case(level)`, or `Case(..., held=True)` with `G0` as the level.
# - **Before you use fitted inhibition constants to forecast glucose removal,** run the exchange: solve with `p` and with `scale(s, p)`,
#   and compare both your own runs and the forecast. If your runs do not move and the forecast does, the runs do not support it.
#   If neither moves, the forecast still depends on the form of the law and on the other constants (R4).
# - **To test a forecast at low glucose,** measure the rate at low solids and low sugar (R7). That measures the speed
#   itself; it does not by itself fix the constants. Measure the bound enzyme at the same solids as well: Scott et al.
#   (p. 260) found that the adsorption law with these constants does not fit the adsorbed enzyme they measured, with
#   another enzyme preparation.
# - **Not covered:** other solids or enzyme loadings, binding to lignin, loss of enzyme activity.
# - **Related pages:** `J4.6` (steady rates that cannot split a Michaelis constant), `J4.2` (substrate inhibition in batch and chemostat), `J4.3` and `J4.4`
#   (refits of printed fermentation tables).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

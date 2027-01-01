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
# title: "Cechetto et al. (2021): hydrogen recovery from ammonia in a Pd-Ag membrane reactor, against the limit set by the pressure ratio"
# description: "Printed conversions and recoveries of an ammonia-cracking membrane reactor, turned into the hydrogen pressure of the leaving gas and compared with the recovery at which it meets the permeate. The paper has no reactor model; the page's own packed-bed model, with several rate and permeation laws, compares twice the reactor with twice the feed pressure and with half the permeate pressure at higher feed flow."
# categories: [sec:H, struct:S2, struct:S3, tier:T3, data:tier2]
# date: 2026-12-23
# ---
#
# # Cechetto et al. (2021): hydrogen recovery from ammonia in a Pd-Ag membrane reactor, against the limit set by the pressure ratio
#
# **Catalog ID:** `H1.15` · **Structures:** `S2`, `S3` · **Tier:** T3
#
# Ammonia is cracked over a ruthenium catalyst while a palladium-silver membrane inside the bed takes the
# hydrogen out. Which change would recover more hydrogen: a better membrane, a better catalyst, or another pressure?
#
# **Hydrogen stops passing a palladium membrane when its pressure in the gas has fallen to the pressure behind it,
# so for a feed of pure ammonia, without sweep and with only hydrogen behind the membrane, the feed pressure and the pressure behind the membrane alone set a
# highest possible recovery. At 450 °C, the lowest feed flow tested and 1 bar behind the membrane,
# doubling the feed pressure recovered more hydrogen than any better membrane or
# catalyst could have: from 3 to 6 bar the measured recovery rose by 13.8 points,
# while at 3 bar it was only 4.7 points below that limit. This is arithmetic on the printed measurements; the paper
# has no reactor model. At 5 bar and twice the feed flow little or nothing of this advantage is left: in this
# page's reactor models, fitted to runs at 2 to 6 bar, doubling the feed pressure to 10 bar then gains about as much as twice the membrane and catalyst.**
#
# The other doubling measured with 1 bar behind the membrane, 2 to 4 bar, gained 36.8 points where 16.9 were open. A third, 1 to 2 bar
# under vacuum (Fig. 7), gained only a few points; it cannot be set against its limit, because the permeate pressure is not printed.
# In the 450 °C runs of Table 3 (2 to 6 bar, 0.5 L_N/min) the gas leaves with 1.07 to 1.19 bar of hydrogen. At 400 °C and 4 bar the reactor ends 37.3 points below its limit,
# and no doubling of the pressure was measured there.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "H1.15-cechetto-ammonia-membrane-reactor"  # equals the page directory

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
# Imports. pymrm (in model.py): the finite-volume operators, NumJac, newton and checks.find_roots;
# here checks.check_jacobian and checks.observed_orders.
import math
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian, observed_orders
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}
INK, BLUE, RED, GREEN, GREY = "#222222", "#1f5fa8", "#c0392b", "#2e7d32", "#9a9a9a"


def say(text, **v):
    """Prose whose numbers are written by code (``<<name:format>>``), so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def up(x, nd=1):
    """Round outward (up): a bound in prose must hold for the unrounded value."""
    return math.ceil(x * 10**nd - 1e-9) / 10**nd


def down(x, nd=1):
    """Round outward (down)."""
    return math.floor(x * 10**nd + 1e-9) / 10**nd


def clock(name, t0):
    TIMES[name] = time.time() - t0


# %% [markdown]
# ## Background
#
# A palladium membrane passes hydrogen as long as its pressure in the bed exceeds the pressure on the permeate
# side. Nitrogen stays behind and dilutes what is left, so the hydrogen pressure falls along the bed. Where it meets
# the permeate pressure, permeation stops: the recovery has a ceiling that no membrane and no catalyst can pass.
#
# The paper reports experiments: conversion, recovery and purity at 400 to 450 °C, 2 to 6 bar (down to 1 bar under vacuum) and 0.5 to
# 1.0 L_N/min, with the permeate at atmospheric pressure or under vacuum. It explains its trends itself, and this page
# puts numbers on that explanation; it does not correct it. The paper says that recovery rises with pressure "As the
# driving force for hydrogen separation is higher" (p. 5), that vacuum raises that driving force (pp. 4, 6, 8), that a
# higher feed lowers recovery through the residence time (p. 6), that a higher pressure lowers the purity of the hydrogen and
# vacuum is a "potential solution" to that trade-off (p. 6), and that at 400 °C "the system is limited by kinetics"
# (p. 5). It gives no limiting recovery and no hydrogen pressure at the exit.
#
# The formula of the ceiling is not new here: it is the pinch recovery of `H1.6` (its row E13, with
# $\phi$ = 1/3 mol N$_2$ per mol H$_2$ and $\theta$ = $r$/0.75), there for a module without reaction or data. New are
# the measured runs set against it, a measured doubling of the pressure that gains more than all the room below it, and a comparison, in fitted reactor models, of both changes of pressure
# with twice the reactor at higher feed flow.

# %% [markdown]
# ## The published model
#
# The paper publishes measurements and three definitions and no reactor model; the model is the page's own. The
# definitions are the reaction (Eq. 1, p. 2), the conversion $X$ (Eq. 2, p. 3) and the hydrogen recovery $R$ (Eq. 3, p. 3):
#
# $$\mathrm{NH_3 \rightleftarrows \tfrac12 N_2 + \tfrac32 H_2}, \qquad
#   X = \frac{\mathrm{NH_{3,in} - NH_{3,out}}}{\mathrm{NH_{3,in}}}, \qquad
#   R = \frac{\mathrm{H_{2,permeated}}}{\tfrac32\,\mathrm{NH_{3,in}}}.$$
#
# The denominator of $R$ is the hydrogen fed as ammonia, not the hydrogen produced.
#
# **What follows from the definitions.** Per mol of ammonia fed, the retentate leaves with $1-X$ NH$_3$, $X/2$ N$_2$ and
# $\tfrac32(X-R)$ H$_2$. Its hydrogen pressure and, with $r = p_p/P$, the recovery at which that pressure equals the
# permeate pressure $p_p$ are
#
# $$p_{exit} = P\,\frac{\tfrac32 (X-R)}{1+X-\tfrac32 R}, \qquad
#   R_{max}(X) = \frac{\tfrac32 X - r(1+X)}{\tfrac32(1-r)}, \qquad R_{max}(1) = 1 - \frac{r}{3(1-r)}.$$
#
# $R_{max}$ rises with $X$, so $X = 1$ covers every catalyst. The *room* is $R_{max}(1) - R$, in points of percent.
#
# **What the ceiling assumes:** steady state; pure ammonia feed; a permeate of (nearly) pure hydrogen at one total pressure
# $p_p$; no sweep (none is mentioned); a retentate pressure nowhere above $P$. **What it does not assume:** a flow pattern,
# a rate law, a permeation law or a temperature profile. Once the gas holds more hydrogen than $p_p$ it cannot
# fall below $p_p$ again: there the membrane would only give hydrogen back, and the reaction adds it; axial mixing does not
# change that. Every run with a positive recovery has been above $p_p$. A run that converts too little to get there takes
# hydrogen from the permeate: its recovery is negative, so below $R_{max}(1)$ for $r$ < 3/4, but $R_{max}(X)$ is then no bound.
#
# **The page's own reactor (CHOSEN).** An isothermal, isobaric bed in plug flow, per mol of ammonia fed, with total flow $N$
# and mole fractions $y_i$:
#
# $$\frac{d(N y_i)}{dz} = \nu_i \frac{w}{L_b}\frac{\mathcal R}{F_0} - \delta_{i,\mathrm{H_2}}\frac{\pi d_o J}{F_0}, \qquad
#   J = \Pi\left(\sqrt{P y_w} - \sqrt{p_p}\right) = k_c \ln\frac{1-y_w}{1-y_{\mathrm{H_2}}}.$$
#
# The flux passes a stagnant film and a membrane that follows Sieverts' law, in series; $y_w$ is the hydrogen fraction at the
# membrane surface. The membrane runs from 5 cm to 24 cm. One member of the family adds axial dispersion.
#
# The rate $\mathcal R$ is one of: *complete* (no ammonia left where the membrane starts), first order in ammonia with the
# equilibrium term, $k(p_{\mathrm{NH_3}} - p_{\mathrm{N_2}}^{1/2}p_{\mathrm{H_2}}^{3/2}/K)$, or the Temkin-Pyzhev form
# with exponent $b$, $k[g^b - (p_{\mathrm{N_2}}/K^2) g^{b-1}]$ with $g = p_{\mathrm{NH_3}}^2/p_{\mathrm{H_2}}^3$. The
# exponents $b = 1-\alpha$ = 0.5 and 0.25 are the two $\alpha$ of Dyson and Simon (1968, p. 605), whose Eq. 1 is for
# synthesis on another catalyst and is used here in reverse.
#
# | symbol | meaning | code |
# |---|---|---|
# | $P$, $p_p$ | reactor and permeate pressure, bar absolute | `P`, `p_perm`, `pp` |
# | $X$, $R$ | conversion, recovery | `X`, `R` |
# | $p_{exit}$, $R_{max}$ | exit hydrogen pressure, ceiling | `p_exit`, `ceiling` |
# | $\Pi$ | membrane constant, mol/(m² s bar^0.5) | `Closure.Pi` |
# | $k_c$ | film coefficient $cD/\delta$, mol/(m² s) | `Closure.kc` |
# | $k$, $b$ | rate constant (per kg catalyst), Temkin exponent | `Closure.k`, `Closure.law` |
# | $K$ | $p_{\mathrm{N_2}}^{1/2}p_{\mathrm{H_2}}^{3/2}/p_{\mathrm{NH_3}}$, bar | `K_450` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** reactor inner diameter 4.5 cm, active length 28 cm, 250 g of catalyst, 3 mm pellets, membrane lengths
# 202 mm (dead-end) and 190 mm (double sealing), N$_2$ permeances $3\cdot10^{-12}$ and $3.7\cdot10^{-11}$ mol/s/m²/Pa at
# 450 °C (p. 3); support 14/10 mm (p. 2); H$_2$ permeance "> 1.5·10⁻⁶" (p. 4); membrane 5 cm above the distributor (p. 7);
# equilibrium conversions, and the conversion of the bed without membrane (Table 5, p. 7).
#
# **Pressures are read as absolute and the atmospheric permeate as 1 bar.** The captions of Figs. 2, 3, 5, 6, 8 and 9
# print bar(a). Table 3 and Fig. 4, which carry the headline, print only "bar". The paper uses both for the same runs:
# the note of Table 4 says 5 bar where Fig. 5 says 5 bar(a), and p. 6 says 3 bar where Fig. 6 says 3 bar(a). The 5 bar run
# of Table 3 has the conversion and recovery of the 0.5 L_N/min run of Table 4 (their purities differ, 99.980 and 99.978 %). Page 7 calls the permeate of these
# runs "at ambient conditions" and the 1 bar(a) runs "atmospheric conditions"; Figs. 2 and 3 (p. 4) print the permeate
# as 1 bar.
#
# **Not in the article** (its supplementary material, on the set-up and the catalyst, was not read): a rate law or rate
# constant, a Sieverts constant, the permeate pressure of any single vacuum run (Table 2 gives a range), the bed voidage,
# and a measurement uncertainty. On the pressure exponent it has only the wording of p. 6, discussed in R3.
#
# **CHOSEN by the page:** ideal gas; isothermal and isobaric bed; catalyst spread evenly over 28 cm; Sieverts' exponent 1/2;
# the film in series; the rate laws; voidage 0.4; one dispersion coefficient for all species; no permeate-side
# resistance; the factor 2 in the comparison of remedies and its calibration by one factor on all conductances; the list of closures; and every
# threshold used in a verdict. **Every rule was set with the planning values known**, so a passed rule says that this
# page's independent calculation agrees, not that a blind prediction came true.

# %%
kc_len, kc_bed = M.film_scale()
print(f"feed at 0.5 L_N/min: {M.feed(0.5):.6e} mol/s; membrane area {math.pi * M.D_OUT * M.L_DOUBLE * 1e4:.2f} cm2")
print("temperature   X_eq printed   K from it, bar   K Dyson-Simon Eq. 2   X_eq from Dyson-Simon at 4 bar")
T5 = load_data("cechetto2021-table5.csv", page=PAGE)
XEQ = {}
for r in T5.itertuples():
    kp, kd = M.k_from_equilibrium(4.0, r.X_equilibrium_pct / 100), M.k_dyson_simon(r.T_C + 273.15)
    XEQ[r.T_C] = (kp, kd, 100 * M.equilibrium_conversion(4.0, kd))
    print(f"  {r.T_C} C        {r.X_equilibrium_pct} %        {kp:8.3f}         {kd:8.3f}              {XEQ[r.T_C][2]:.3f} %")
print(f"dispersion (Edwards-Richardson, Fuller): Peclet number on the membrane length "
      f"{2 * M.feed(0.5) * M.L_DOUBLE / M.dispersion_group(0.5):.1f} at 0.5 and "
      f"{2 * M.feed(1.0) * M.L_DOUBLE / M.dispersion_group(1.0):.1f} at 1.0 L_N/min")
print(f"film coefficient expected from radial diffusion in the bed: {kc_bed:.3f} mol/m2/s (a scale, not a prediction)")

# %% [markdown]
# ## The data
#
# The headline uses numbers printed in Tables 3, 4 (p. 5) and 5 (p. 7) and in the text (pp. 6, 7). Figures 2, 4 and 5 show the
# same runs as Tables 5, 3 and 4. Five figures add runs that no table prints; they are **DIGITISED** and labelled so wherever
# they are used: Fig. 3 (5 bar, dead-end membrane, three temperatures), Fig. 6 (one 3 bar run without and with vacuum), Figs. 7 and 8 (vacuum
# runs) and Fig. 9 (a 3 bar run of about 560 h).

# %%
def pct(v):
    """Percent to fraction, free of binary noise in the last digits."""
    return round(float(v) / 100, 12)


tab = {n: load_data(f"cechetto2021-{n}.csv", page=PAGE)
       for n in ("table3", "table4", "text", "fig3-recovery", "fig6-plateaus", "fig7", "fig8", "fig9")}
print(cite_data(load_meta("cechetto2021-table3.csv", page=PAGE)))
RUNS = {f"T3_P{r.P_bar}": (float(r.P_bar), 0.5, pct(r.X_NH3_pct), pct(r.H2_recovery_pct), r.H2_purity_pct)
        for r in tab["table3"].itertuples()}
RUNS.update({f"T4_q{round(10 * r.feed_LN_min):02d}": (5.0, r.feed_LN_min, pct(r.X_NH3_pct), pct(r.H2_recovery_pct), r.H2_purity_pct)
             for r in tab["table4"].itertuples() if r.feed_LN_min > 0.5})      # the 0.5 run is the 5 bar run of Table 3
TX = tab["text"].set_index(["quantity", "P_bar", "feed_LN_min", "permeate"]).value_pct
rec = lambda P, q, side: pct(TX["H2_recovery", P, q, side])     # noqa: E731
RUNS["F6_P3"] = (3.0, 0.5, 0.996, rec(3, 0.5, "atmospheric"), None)     # X read by eye from Fig. 6 (p. 6)
D = dict(runs=RUNS,
         dead={r.T_C: (pct(r.X_atmospheric_pct), pct(r.R_atmospheric_pct)) for r in T5.itertuples()},
         vac=dict(V_P1_q05=(1.0, rec(1, 0.5, "vacuum")), V_P1_q10=(1.0, rec(1, 1.0, "vacuum")),
                  V_P3_q05=(3.0, rec(3, 0.5, "vacuum")), V_P4_q05_dead=(4.0, pct(T5.set_index("T_C").R_vacuum_pct[450]))),
         fig9=tab["fig9"][["X_NH3_pct", "H2_recovery_pct"]].to_numpy() / 100,
         fig3={r.T_C: r.H2_recovery_pct / 100 for r in tab["fig3-recovery"].itertuples()},
         fig7={float(r.P_bar): (r.X_NH3_pct / 100, r.H2_recovery_pct / 100) for r in tab["fig7"].itertuples()},
         fig8={r.feed_LN_min: (r.X_NH3_pct / 100, r.H2_recovery_pct / 100) for r in tab["fig8"].itertuples()},
         pure_dead=float(tab["text"].set_index("quantity").value_pct["H2_purity_dead_end"]))
TEN, FLOW, PRES = M.split_runs(D)
SEVEN = [a for a, r in RUNS.items() if r[1] == 0.5 or a == "T4_q06"]        # 0.5 L_N/min at 2 to 6 bar, and 5 bar at 0.6
R39 = 100 * D["fig9"][:, 1]
gap_repeat = 100 * (RUNS["F6_P3"][3] - RUNS["T3_P3"][3])
say("**How well do runs repeat?** The paper prints no uncertainty. Its own repeats at 3 bar, 450 °C and 0.5 L_N/min differ by <<a:.1f>> points "
    "(78.6 in Table 3, 80.2 on p. 6), and over the time of Fig. 9 the recovery climbs from <<b:.1f>> to <<c:.1f>> %, a span of <<d:.1f>> points (DIGITISED). "
    "The tables print 0.1 point, so rounding matters far less than repeatability. Every statement on a printed run is a statement on that run.",
    a=gap_repeat, b=R39.min(), c=R39.max(), d=R39.max() - R39.min())

# %% [markdown]
# ## PyMRM implementation
#
# **Unknowns.** Per cell: $y_{\mathrm{NH_3}}, y_{\mathrm{N_2}}, y_{\mathrm{H_2}}, N$ and $y_w$, shape `(n_z, 5)`. The flows
# $N y_i$ and $N$ are convected; $y_w$ has an algebraic row.
#
# **Operators, assembled once.** `construct_convflux_upwind` on the flows, with the feed as inlet value (in $x$: $N y_i = (N y_i)_{feed}$ at
# $z = 0$) and `{"outflow": True}` at the end; `construct_div` with `nu=0` (constant cross section). Dispersion adds
# `construct_grad` with $dy/dz = 0$ on both end faces, so that the total flux at the inlet is the feed, which is Danckwerts'
# condition.
#
# **Local terms.** `NumJac((n_z, 5))` differentiates reaction, permeation and the surface row; the convected products have their exact
# Jacobian block. `newton` runs with bounds that keep mole fractions positive.
#
# **Grid.** Upwind is first order, so every recovery is extrapolated from 280 and 560 cells per 28 cm. These counts are multiples
# of 28, which puts a face on both ends of the membrane. Before the membrane the cells are clustered as $z \propto i^3$: the Temkin rate is singular in pure
# ammonia. With complete decomposition the model covers the membrane length only.
#
# The next cell fits every closure, computes the remedies and compares the page's functions with independent check values before the first
# result.

# %%
t0 = time.time()
rx = M.Reactor()
START, K0 = M.starts()
FIT, ERR = {}, {}
for name, (cl, free) in START.items():
    FIT[name], ERR[name] = M.fit(rx, cl, TEN, free)
RMS = {a: M.rms(e) for a, e in ERR.items()}
A = FIT["complete_both"]
LEFT = {a: M.left_out(rx, FIT[a], D) for a in ("complete_both", "complete_membrane", "complete_film", "first_film", "tk50_both", "tk25_membrane")}
clock("fits", t0)
t0 = time.time()
LEV = M.lever_table(rx, D, FIT, RUNS)
MARGIN = {key: v["halve"] - v["double"] for key, v in LEV.items() if v is not None}
UNREACHED = [key for key, v in LEV.items() if v is None]
PPM, RATIO, PPM_DEAD, RATIO_DEAD = M.purity_study(rx, A, D)
clock("remedies and purity", t0)
BASE_RESTARTS = rx.restarts
TEN_CLOSURES = ["complete_both", "disp_both"] + [f"{a}_{f}" for a in M.LAWS for f in ("membrane", "film")]
print(f"{len(FIT)} closures fitted to {len(TEN)} recoveries; {len(LEV)} calibrations, {len(UNREACHED)} of them out of reach of their closure; "
      f"{rx.solves} Newton solves, {BASE_RESTARTS} restarts")

# %%
B = M.printed_study(D)
VAC_PP = 0.01               # bar, assumed for the vacuum runs (the lower end of Table 2)
VAC_RUNS = (("V_P1_q05", 0.5), ("V_P1_q10", 1.0), ("V_P3_q05", 0.5))


def vacuum_errors(cl, pp=VAC_PP):
    """Model minus measured recovery (points) of the vacuum runs at an assumed permeate pressure."""
    return {a: rx.recovery_pt(cl, D["vac"][a][0], q, pp=pp) - 100 * D["vac"][a][1] for a, q in VAC_RUNS}


def repeat_errors(cl, pp=1.0):
    """The two runs without vacuum that no fit used: the repeat at 3 bar and the dead-end membrane at 4 bar."""
    dead = M.Reactor(l_mem=M.L_DEAD)
    return {"F6_P3": rx.recovery_pt(cl, 3.0, 0.5, pp=pp) - 100 * RUNS["F6_P3"][3],
            "T5_450_dead_end": dead.recovery_pt(cl, 4.0, 0.5, pp=pp) - 100 * D["dead"][450][1]}


VERR, REP = vacuum_errors(A), repeat_errors(A)
T_COND = {"complete_both": M.Closure(), "complete_membrane": M.Closure(form="membrane"), "complete_film": M.Closure(form="film"),
          "complete_disp": M.Closure(dispersion=True), "first": M.Closure("first", k=2.7e-3), "tk50": M.Closure(0.5, k=9.6e-3),
          "tk25": M.Closure(0.25, k=2.8e-3)}


def solver_rows(change=None):
    """The rows of the check table at the test condition, from the pymrm route."""
    out = {}
    for a, cl in T_COND.items():
        cl = replace(cl, **change) if change else cl
        for q in (0.5, 1.0):
            X, R, leak = rx.run(cl, 5.0, q, tag=str(change))
            out[f"tc_{a}_q{q:g}_R_pct"] = 100 * R
            if a.startswith("complete") and a != "complete_disp":
                out[f"tc_{a}_q{q:g}_N2_ppm"] = M.impurity_ppm(leak, R)
            elif a != "complete_disp":
                out[f"tc_{a}_q{q:g}_X_pct"] = 100 * X
    return out


TC = solver_rows()
C = dict(TC)
for a in RUNS:
    lo, hi = M.p_exit_corners(RUNS[a][0], *RUNS[a][2:4])
    C.update({f"p_exit_{a}_bar": B[f"pexit_{a}"], f"gap_{a}_pt": B[f"room_{a}"], f"p_exit_{a}_corner_half_bar": (hi - lo) / 2})
for P in (2, 3, 4, 5, 6):
    C.update({f"ceiling_P{P}{t}_pct": 100 * M.ceiling(P, pp) for t, pp in (("", 1.0), ("_pp05", 0.5), ("_ppatm", M.ALT_PERM))})
for t, a, b in (("2to4", "T3_P2", "T3_P4"), ("3to6", "T3_P3", "T3_P6")):
    C.update({f"double_{a}_to_{b}_gain_pt": B[f"gain_{t}"], f"double_{a}_to_{b}_above_ceiling_pt": B[f"c2_excess_{t}"] + 0.05,
              f"double_{a}_to_{b}_flip_pp_bar": B[f"flip_{t}"]})
for T in (400, 425, 450):
    C.update({f"p_exit_T5_{T}_bar": B[f"pexit_T5_{T}"], f"gap_T5_{T}_pt": B[f"room_T5_{T}"], f"K_paper_{T}_bar": XEQ[T][0],
              f"K_dyson_{T}_bar": XEQ[T][1], f"Xeq_dyson_{T}_4bar_pct": XEQ[T][2]})
C.update({f"p_exit_{a}_bar": B[f"pexit_{a}"] for a in D["vac"]})
C.update(halve_flow_1p0_to_0p5_gain_pt=B["gain_flow"], above_1bar_ceiling_T5_450_vac_pt=100 * (D["vac"]["V_P4_q05_dead"][1] - M.ceiling(4)),
         above_1bar_ceiling_F6_vac_pt=100 * (D["vac"]["V_P3_q05"][1] - M.ceiling(3)), whsv_q05_per_h=0.5 * 60 / M.V_N * M.M_NH3 / 250,
         area_membrane_m2=math.pi * M.D_OUT * M.L_DOUBLE, feed_q05_mol_s=M.feed(0.5), tc_flux_at_feed_mol_m2_s=M.flux(M.Closure(), 5.0, 1.0, 0.75),
         cD_H2N2_mol_m_s=M.c_diffusivity(), film_length_annulus_mm=1e3 * kc_len, kc_bed_estimate_mol_m2_s=kc_bed,
         fitA_equiv_permeance_1bar_1e6=A.Pi / 2 / 1e5 * 1e6, fitA_F6_P3_error_pt=REP["F6_P3"], fitA_T5_450_dead_end_error_pt=REP["T5_450_dead_end"],
         purity_ratio_min=min(RATIO.values()), purity_ratio_max=max(RATIO.values()), selectivity_from_printed_permeances=B["c15_selectivity"],
         N2_permeance_for_400000=M.Q_H2 / 1e5 / 4e5, H2_permeance_for_400000=4e5 * M.Q_N2 / 1e5, selectivity_dead_end=M.Q_H2 / M.Q_N2_DEAD)
for a in ("first", "tk50", "tk25"):
    C[f"tc_{a}_X_at_membrane_start_pct"] = 100 * M.conversion_before_membrane(T_COND[a], 5.0, 0.5)
    C[f"k_{a}_450"] = K0[a]
for q in (0.5, 1.0):
    C[f"disp_group_q{q:g}_mol_m_s"] = M.dispersion_group(q)
    C[f"peclet_feed_q{q:g}"] = 2 * M.feed(q) * M.L_DOUBLE / M.dispersion_group(q)
for a, cl in FIT.items():
    C.update({f"fit10_{a}_rms_pt": RMS[a], f"fit10_{a}_Pi": cl.Pi, f"fit10_{a}_kc": cl.kc})
for a, ((_, e1), (_, e2)) in LEFT.items():
    C.update({f"fit_flow_{a}_leftout_rms_pt": M.rms(e1), f"fit_pressure_{a}_leftout_rms_pt": M.rms(e2),
              f"fit_flow_{a}_leftout_max_pt": abs(e1).max(), f"fit_pressure_{a}_leftout_max_pt": abs(e2).max()})
C.update({f"fitA_{a}_pp001_error_pt": e for a, e in VERR.items()})
for (a, run), v in LEV.items():
    if v is not None:
        C.update({f"lever_{a}_{run}_halve_pp_pt": v["halve"], f"lever_{a}_{run}_double_reactor_pt": v["double"]})
for run in RUNS:
    v = [MARGIN[a, run] for a in TEN_CLOSURES if (a, run) in MARGIN]
    C.update({f"lever_margin_min_{run}_pt": min(v), f"lever_margin_max_{run}_pt": max(v)})
C.update({f"purity_{a}_N2_ppm": x for a, x in PPM.items()})
CHECK = assert_check_values(C, page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
RTOL = dict(zip(_tab.name, _tab.rtol))
_n = lambda *p: sum(a.startswith(p) for a in CHECK)     # noqa: E731
print(f"of these, {_n('tc_')} rows test the reactor at rounded constants (computed by marching, quadrature or a boundary-value solver: an independent route); "
      f"{_n('fit', 'lever', 'purity')} rows are fits, remedies and leaks built on that same second solver; the other rows are closed forms and guard the transcription")

# %% [markdown]
# ## Results
#
# The order: first the arithmetic on printed numbers (R1, R2) and the series that tests it (Fig. 9); then the two changes of pressure against twice the reactor at higher feed flow (R4), the fits behind that statement (R3), purity (R5) and the vacuum runs (R6).
#
# ### R1. How far each run is from its limit

# %%
print("exit H2 pressure (bar; range over the rounding corners of X and R), room below the ceiling for X = 1 (points)")
for a, (P, q, X, R, _) in RUNS.items():
    lo, hi = M.p_exit_corners(P, X, R)
    print(f"  {a:7s} {P:g} bar {q:g} L_N/min  X {100 * X:5.1f}  R {100 * R:5.1f} %   p_exit {B['pexit_' + a]:.3f} ({lo:.3f} to {hi:.3f})"
          f"   ceiling {100 * M.ceiling(P):5.1f} %   room {B['room_' + a]:5.2f}   room at the measured X {100 * (M.ceiling(P, 1.0, X) - R):5.2f}"
          + ("   (X read by eye from Fig. 6)" if a == "F6_P3" else ""))
for T, (X, R) in D["dead"].items():
    print(f"  Table 5, {T} C, 4 bar, dead-end: X {100 * X:.1f}  R {100 * R:.1f} %   p_exit {B[f'pexit_T5_{T}']:.3f}   room {B[f'room_T5_{T}']:.2f}"
          f"   room at the measured X {100 * (M.ceiling(4.0, 1.0, X) - R):5.2f}")
for T, R in D["fig3"].items():
    print(f"  Fig. 3 (DIGITISED), {T} C, 5 bar, dead-end: R {100 * R:.1f} %   room {B[f'room_fig3_{T}']:.1f}")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
Pc = np.linspace(1.35, 6.4, 200)
ax[0].plot(Pc, [100 * M.ceiling(p) for p in Pc], color=INK, lw=1.8, label="ceiling, permeate 1 bar, X = 1")
ax[0].plot([r[1] for r in PRES], [100 * r[4] for r in PRES], "o", color=BLUE, label="Table 3, 0.5 L$_N$/min")
ax[0].plot(5.0, 77.9, "s", color=RED, label="Table 4, 1.0 L$_N$/min")
ax[0].plot([3, 4], [98.7, 96.5], "^", color=GREEN, label="permeate under vacuum")
ax[0].vlines([2, 3], [49.8, 78.6], [100 * M.ceiling(2), 100 * M.ceiling(3)], color=BLUE, ls=":", lw=1.5)
ax[0].set(xlabel="reactor pressure, bar", ylabel="hydrogen recovery, %", ylim=(0, 102), title="450 °C: recovery and its ceiling")
ax[0].legend(fontsize=8, loc="lower right")
ax[1].axhline(1.0, color=INK, lw=1.8, label="permeate, 1 bar")
ax[1].plot([r[2] for r in FLOW], [B["pexit_" + r[0]] for r in FLOW], "s-", color=RED, label="exit H$_2$ pressure, 5 bar")
ax[1].plot([0.5] * 5, [B["pexit_" + r[0]] for r in PRES], "o", color=BLUE, mfc="none", label="2 to 6 bar at 0.5 L$_N$/min")
ax[1].set(xlabel="ammonia feed, L$_N$/min", ylabel="hydrogen pressure, bar", ylim=(0.9, 2.0), title="450 °C: what the leaving gas still holds")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**At 450 °C and 0.5 L_N/min the gas leaves with <<a:.3f>> to <<b:.3f>> bar of hydrogen at every pressure from 2 to 6 bar of Table 3** (<<c:.3f>> to <<d:.3f>> bar "
    "over all rounding corners), against a permeate at 1 bar. The room goes from <<r2:.1f>> points at 2 bar to <<r6:.1f>> at 6 bar. "
    "With more feed at 5 bar the exit pressure rises in <<n:d>> of 5 steps, to <<q:.2f>> bar at 1.0 L_N/min, where <<rq:.1f>> points are open.",
    a=B["pexit_T3_P6"], b=B["pexit_T3_P2"], c=B["c1_pexit_min"], d=B["c1_pexit_max"], r2=B["room_T3_P2"], r6=B["room_T3_P6"], n=B["c5_steps"],
    q=B["c5_exit_q10"], rq=B["room_T4_q10"])
_low = [M.p_exit(P, X, R - M.SHIFTS[1] / 100) for _, P, q, X, R in PRES]
say("**A low exit pressure alone does not prove the pressure limit; read it with the room.** At 400 °C and 4 bar the exit pressure is also low, "
    "<<p:.2f>> bar, but <<r:.1f>> points are open, because the gas still holds unconverted ammonia. At 425 °C <<r25:.1f>> points are open. In the 5 bar runs of Fig. 3 "
    "(DIGITISED) the room is <<f45:.1f>>, <<f42:.1f>> and <<f40:.1f>> points at 450, 425 and 400 °C. And the exit pressures are "
    "those of the printed runs: with a recovery <<s:.1f>> points lower they would be <<lo:.2f>> to <<hi:.2f>> bar.",
    p=B["pexit_T5_400"], r=B["room_T5_400"], r25=B["room_T5_425"], f45=B["room_fig3_450"], f42=B["room_fig3_425"], f40=B["room_fig3_400"],
    s=M.SHIFTS[1], lo=min(_low), hi=max(_low))

# %% [markdown]
# ### R2. Doubling the pressure against everything below the ceiling
#
# Table 3 contains two doublings of the feed pressure at constant feed. Each measured gain is set against the room at the lower
# pressure, which is all that a perfect membrane and a perfect catalyst together could have added there. The assumptions of the ceiling are listed under *The
# published model*; the comparison needs no reactor model.

# %%
for t, a, b, P in (("2to4", "T3_P2", "T3_P4", 2), ("3to6", "T3_P3", "T3_P6", 3)):
    print(f"{P} to {2 * P} bar: measured {100 * RUNS[a][3]:.1f} to {100 * RUNS[b][3]:.1f} %, gain {B['gain_' + t]:.1f} points = {B['split_ceiling_' + t]:.1f} (the ceiling rises) "
          f"+ {B['split_closer_' + t]:.1f} (the run comes closer to it); room at {P} bar {B['room_' + a]:.2f}")
    print(f"      above the ceiling at {P} bar by {B['c2_excess_' + t] + 0.05:.2f} points ({B['c2_excess_' + t]:.2f} with rounding against it, "
          f"{B['c3_excess_' + t]:.2f} with the permeate at {M.ALT_PERM} bar, {B['shifted_excess_' + t]:.2f} with the higher-pressure recovery {M.SHIFTS[1]} points lower); "
          f"zero at a permeate pressure of {B['flip_' + t]:.3f} bar")
print(f"sensitivity only, if the pressures were gauge: {B['gauge_excess_2to4']:.1f} and {B['gauge_excess_3to6']:.1f} points"
      " (Table 3 prints only \"bar\"; its 5 bar run has the conversion and recovery of the 5 bar(a) run of Fig. 5)")
say("**Doubling the feed pressure gained <<g2:.1f>> points from 2 to 4 bar and <<g3:.1f>> points from 3 to 6 bar. No better membrane or catalyst could have "
    "added more than <<r2:.1f>> and <<r3:.1f>> points at the lower pressure.** Part of each gain is the run coming closer to its ceiling: a higher pressure also drives the membrane harder. "
    "The rise of the ceiling alone, <<c2:.1f>> and <<c3:.1f>> points, already exceeds the room at the lower pressure. "
    "This does not say that membrane and catalyst do not matter: at 2 bar those <<r2:.1f>> points are open to them.",
    g2=B["gain_2to4"], c2=B["split_ceiling_2to4"], c3=B["split_ceiling_3to6"], g3=B["gain_3to6"], r2=up(B["room_T3_P2"]), r3=up(B["room_T3_P3"]))
_vac = T5.set_index("T_C").R_vacuum_pct
say("**Vacuum passes the 1 bar ceiling**, as it must if that ceiling is set by the permeate pressure: at 450 °C the recovery under vacuum is at least <<v:.1f>> points above it "
    "(3 bar, p. 6, and 4 bar, Table 5), at 400 and 425 °C (4 bar, Table 5) <<a:.1f>> and <<b:.1f>> points. Without vacuum it stays below the ceiling in all <<n:d>> runs of the table above.",
    v=down(B["c4_above_min"]), a=_vac[400] - 100 * M.ceiling(4), b=_vac[425] - 100 * M.ceiling(4), n=len(RUNS) + len(D["dead"]) + len(D["fig3"]))

# %% [markdown]
# ### A series that was not used: 560 hours at 3 bar
#
# Figure 9 (p. 8) follows recovery at 450 °C, 3 bar(a) and 0.5 L_N/min with the permeate at atmospheric pressure. No number of this page was
# set with it, except the larger of the two shifts used as a sensitivity. The recovery climbs with time, so it could cross the ceiling. The paper
# reads the figure as stable: "No decrease in the hydrogen purity is observed, nor in the amount of hydrogen recovered."

# %%
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.axhline(100 * M.ceiling(3), color=INK, lw=1.8, label="ceiling at 3 bar, permeate 1 bar")
ax.plot(tab["fig9"].time_h, R39, "s", color=BLUE, ms=5, label="Fig. 9, DIGITISED")
ax.axhline(78.6, color=GREY, ls="--", lw=1.2, label="Table 3")
ax.axhline(80.2, color=GREY, ls=":", lw=1.6, label="text, p. 6")
ax.set(xlabel="time on stream, h", ylabel="hydrogen recovery, %", ylim=(76, 85))
ax.legend(fontsize=8, ncol=2, loc="lower right")
fig.tight_layout()
plt.show()
say("**<<n:d>> of <<m:d>> digitised points stay below the ceiling of <<c:.1f>> %.** The highest, <<h:.1f>> %, leaves <<g:.1f>> points of room and an exit hydrogen pressure of "
    "<<p:.2f>> bar. The reading error is 0.1 point, so the count does not depend on it.",
    n=B["c17_below"], m=len(R39), c=100 * M.ceiling(3), h=B["c17_max"], g=B["c17_room_least"], p=B["c17_pexit_top"])

# %% [markdown]
# ### R4. Higher feed flow: half the permeate pressure or twice the feed pressure against twice the reactor
#
# At higher feed the runs leave the ceiling, and arithmetic no longer decides. Two remedies of equal factor are compared for each run: *half the
# permeate pressure* against *twice the reactor* (membrane area and catalyst). Each closure is first scaled by one factor on all its conductances so that it
# returns the measured recovery of that run. The margin is the gain by the first minus the gain by the second, in points.

# %%
DESCRIBE = [a for a, cl in FIT.items() if cl.form == "both" and RMS[a] < M.RMS_CUT]
LABEL = {"complete_both": "complete, both", "disp_both": "complete, both, dispersion", "linear_both": "complete, both, linear membrane law",
         "first_free": "first order, both, k free", "tk50_free": "b = 0.5, both, k free", "tk25_free": "b = 0.25, both, k free",
         "tk50_both": "b = 0.5, both, k from 96.8 %", "first_film_free": "first order, film only, k free"}
for a in FIT:
    law, form = a.split("_")[0], a.split("_")[1]
    LABEL.setdefault(a, f"{ {'tk50': 'b = 0.5', 'tk25': 'b = 0.25', 'first': 'first order'}.get(law, law)}, {form} only")
QS = [("T3_P5", 0.5), ("T4_q06", 0.6), ("T4_q07", 0.7), ("T4_q08", 0.8), ("T4_q09", 0.9), ("T4_q10", 1.0)]
order = sorted(FIT, key=lambda a: (a not in DESCRIBE, RMS[a]))
print("margin at 5 bar, points: half the permeate pressure minus twice the reactor")
print(f"{'closure':38s} {'rms':>5s}  " + " ".join(f"{q:6.1f}" for _, q in QS) + "  L_N/min")
for a in order:
    if a == order[len(DESCRIBE)]:
        print("  not counted (one resistance alone):")
    print(f"{LABEL[a]:38s} {RMS[a]:5.2f}  " + " ".join(f"{MARGIN[a, r]:6.2f}" for r, _ in QS))
M06, M10 = [MARGIN[a, "T4_q06"] for a in DESCRIBE], [MARGIN[a, "T4_q10"] for a in DESCRIBE]
H10, D10 = [LEV[a, "T4_q10"]["halve"] for a in DESCRIBE], [LEV[a, "T4_q10"]["double"] for a in DESCRIBE]
LEAST = M.least_over_room(D, LEV, SEVEN)
t0 = time.time()
press = lambda a, r: (rx.recovery_pt(FIT[a], 2 * RUNS[r][0], RUNS[r][1], area=LEV[a, r]["scale"], tag="press")   # noqa: E731
                      - 100 * RUNS[r][3] - LEV[a, r]["double"])     # margin of twice the feed pressure over twice the reactor
PRESS10, PRESS06 = ([press(a, r) for a in DESCRIBE] for r in ("T4_q10", "T4_q06"))


def high_margins(s):
    """Margins at 1.0 L_N/min, half the permeate pressure minus twice the reactor, recovery raised by s points."""
    return [v["halve"] - v["double"] for v in M.lever_table(rx, D, {a: FIT[a] for a in DESCRIBE}, ["T4_q10"], shift=-s).values()]


def press_high(s):
    """The same for twice the feed pressure minus twice the reactor."""
    tab = M.lever_table(rx, D, {a: FIT[a] for a in DESCRIBE}, ["T4_q10"], shift=-s)
    P, q, _, R = RUNS["T4_q10"][:4]
    return [rx.recovery_pt(FIT[a], 2 * P, q, area=v["scale"], tag="press") - 100 * R - s - v["double"] for (a, _), v in tab.items()]


HIGH = {s: high_margins(s) for s in M.SHIFTS}
PHIGH = {s: press_high(s) for s in M.SHIFTS}
PLOW = {s: press_high(-s) for s in M.SHIFTS}
assert min(map(min, PHIGH.values())) > 0 > max(map(max, PLOW.values())), "the text says: positive in all closures when raised, negative in all when lowered"
clock("feed pressure and raised recovery", t0)
print("\nhalf the permeate pressure minus the WHOLE room (any enlargement of the reactor), smallest over "
      f"{len(FIT)} closures: " + ", ".join(f"{a} {v:.2f}" for a, v in LEAST.items()))
fig, ax = plt.subplots(figsize=(7.2, 4.0))
for a in order:
    y = [MARGIN[a, r] for r, _ in QS]
    if a in DESCRIBE:
        ax.plot([q for _, q in QS], y, "o-", lw=1.8, ms=4, label=LABEL[a])
    else:
        ax.plot([q for _, q in QS], y, color=GREY, lw=0.9, zorder=1, label="one resistance alone" if a == order[-1] else None)
ax.axhline(0, color=INK, lw=1.2)
ax.set(xlabel="ammonia feed, L$_N$/min", ylabel="margin, points", title="5 bar: half the permeate pressure minus twice the reactor")
ax.legend(fontsize=7.5)
fig.tight_layout()
plt.show()

# %%
t0 = time.time()
NEAR = sorted(LEAST, key=LEAST.get)[:2]
SHIFTED = {}
for s in M.SHIFTS:
    tab_s = M.lever_table(rx, D, FIT, NEAR, shift=s, both=False)
    SHIFTED[s] = {a: {r: v["halve"] - 100 * (M.ceiling(RUNS[r][0]) - RUNS[r][3]) - s for (b, r), v in tab_s.items() if b == a and v} for a in FIT}
clock("shifted runs", t0)
_least = lambda s: min((v, a, r) for a, d in SHIFTED[s].items() for r, v in d.items())     # noqa: E731
_fail = sorted({LABEL[a] for a, d in SHIFTED[M.SHIFTS[1]].items() if min(d.values()) <= 1.0})
S16, S33 = _least(M.SHIFTS[0]), _least(M.SHIFTS[1])
A33 = min(SHIFTED[M.SHIFTS[1]]["complete_both"].values())
say("**Near the ceiling half the permeate pressure wins in all <<c:d>> closures, at the printed recoveries and with the pressures read as absolute.** In <<n:d>> of <<m:d>> runs (0.5 L_N/min at 2 to 6 bar, the repeat at 3 bar, and 0.6 L_N/min at 5 bar) half the permeate pressure gains at least <<v:.1f>> points more than "
    "the whole room, so more than any enlargement of the reactor. At the two runs with the smallest margin, with the recovery lowered by <<s1:.1f>> points the least margin is <<v1:.2f>> points; lowered by "
    "<<s2:.1f>> points it is <<v2:.2f>> (<<w:s>>), below the CHOSEN rule of 1 point. The closures that miss the rule there: <<f:s>>. Among them is the linear membrane law with a film (<<l:.2f>>), which fits the runs; the complete closure with both resistances keeps <<a:.2f>>.",
    n=sum(x > 1.0 for x in LEAST.values()), m=len(LEAST), v=down(min(LEAST.values())), c=len(FIT), s1=M.SHIFTS[0], v1=S16[0], s2=M.SHIFTS[1], v2=S33[0],
    w=LABEL[S33[1]], f="; ".join(_fail) or "none", a=A33, l=min(SHIFTED[M.SHIFTS[1]]["linear_both"].values()))
_pos = [LABEL[a] for a in DESCRIBE if MARGIN[a, "T4_q10"] > 0]
_x = "first_film_free"
say("**At 1.0 L_N/min the advantage of half the permeate pressure is gone.** <<n:d>> closures with both resistances describe the ten runs within <<cut:.1f>> points. In all of them half the permeate pressure wins at 0.6 L_N/min, by at least <<a:.1f>> points, "
    "and in none of them does it win by more than <<b:.2f>> points at 1.0 L_N/min (lowest margin <<c:.1f>>). There half the permeate pressure would gain <<h0:.1f>> to <<h1:.1f>> points and twice the reactor <<d0:.1f>> to <<d1:.1f>>; "
    "the measured doubling of the reactor per feed (1.0 to 0.5 L_N/min) gave <<g:.1f>>. The margin is still positive in <<k:d>> of them (<<kn:s>>), so this is not a win for the larger reactor in every closure. "
    "The ranges are the spread of this list of closures, not bounds.",
    n=len(DESCRIBE), cut=M.RMS_CUT, a=down(min(M06)), b=up(max(M10), 2), c=min(M10), h0=down(min(H10)), h1=up(max(H10)), d0=down(min(D10)), d1=up(max(D10)), g=B["gain_flow"],
    k=len(_pos), kn="; ".join(_pos) or "none")
say("Doubling the feed pressure to 10 bar, above the 6 bar of the runs, instead of halving the permeate pressure is worth <<p0:+.1f>> to <<p1:+.1f>> points against twice the reactor at 1.0 L_N/min and <<p2:.1f>> to <<p3:.1f>> at 0.6. "
    "These are margins at the printed recoveries. With the recovery at 1.0 L_N/min <<s1:.1f>> or <<s2:.1f>> points higher, the largest margin of half the permeate pressure over twice the reactor "
    "becomes <<h1:.1f>> or <<h2:.1f>> points, above the CHOSEN 1 point. The closures with a positive margin then number <<m1:d>> and <<m2:d>> of <<n:d>>. "
    "Twice the feed pressure is more sensitive: with the recovery <<s1:.1f>> or <<s2:.1f>> points higher it gains <<a0:+.2f>> to <<a1:+.2f>> or <<b0:+.2f>> to <<b1:+.2f>> points more than twice the reactor, "
    "positive in all <<n:d>> closures; with the recovery as much lower it gains less in all <<n:d>>. **At 1.0 L_N/min the runs do not settle which of these two gains more: at the printed recovery that depends on the closure (twice the feed pressure is ahead in <<k0:d>> of <<n:d>>), and a recovery <<s1:.1f>> points higher or lower gives all <<n:d>> the same sign.**",
    k0=sum(v > 0 for v in PRESS10),
    a0=min(PHIGH[M.SHIFTS[0]]), a1=max(PHIGH[M.SHIFTS[0]]), b0=min(PHIGH[M.SHIFTS[1]]), b1=max(PHIGH[M.SHIFTS[1]]),
    p0=min(PRESS10), p1=max(PRESS10), p2=min(PRESS06), p3=max(PRESS06), s1=M.SHIFTS[0], s2=M.SHIFTS[1], h1=max(HIGH[M.SHIFTS[0]]), h2=max(HIGH[M.SHIFTS[1]]),
    m1=sum(v > 0 for v in HIGH[M.SHIFTS[0]]), m2=sum(v > 0 for v in HIGH[M.SHIFTS[1]]), n=len(DESCRIBE))
_sign = {a: next((f"{q0:g} and {q1:g}" for (r0, q0), (r1, q1) in zip(QS, QS[1:]) if MARGIN[a, r0] > 0 >= MARGIN[a, r1]), "none") for a in DESCRIBE}
say("At 5 bar the margin changes sign between two measured feeds: between 0.8 and 0.9 L_N/min in <<a:d>> of the closures with both resistances, between 0.9 and 1.0 in <<b:d>>, and not up to 1.0 in <<c:d>>.",
    a=sum(v == "0.8 and 0.9" for v in _sign.values()), b=sum(v == "0.9 and 1" for v in _sign.values()), c=sum(v == "none" for v in _sign.values()))
say("One film-only closure also passes the cut when its rate constant is freed (first order, rms <<r:.2f>>). Its margins, <<a:.1f>> at 0.6 and <<b:.1f>> at 1.0 L_N/min, lead to the same two statements. "
    "The membrane-only closure with b = 0.25 would keep a margin of <<c:.1f>> at 1.0 L_N/min, but it misses the runs by <<d:.1f>> points rms.",
    r=RMS[_x], a=MARGIN[_x, "T4_q06"], b=MARGIN[_x, "T4_q10"], c=MARGIN["tk25_membrane", "T4_q10"], d=RMS["tk25_membrane"])
OFF10 = {a: LEV[a, "T4_q10"]["double"] - B["gain_flow"] for a in FIT}
say("**A consistency check, not a test.** Calibrated at 1.0 L_N/min, every closure returns the measured doubling within <<x:.2f>> points (<<n:d>> closures). It could hardly fail: the room at that run is only "
    "<<r:.1f>> points, so the gain is squeezed below it.", x=up(max(map(abs, OFF10.values())), 2), n=len(OFF10), r=B["room_T4_q10"])

# %% [markdown]
# ### R3. The fits behind R4
#
# Each closure has two free constants or fewer (three when the rate constant is freed), fitted to the ten recoveries of Tables 3 and 4. A fit on the flow series is scored on the pressure runs it left out, and the reverse.
# With so few constants and such smooth series this tests the interpolation, not the mechanism.

# %%
t0 = time.time()
print(f"{'closure':38s} {'Pi':>8s} {'kc':>8s} {'k/k(96.8 %)':>12s} {'rms':>6s} {'X without membrane':>19s}")
BARE = {}
for a in order:
    cl = FIT[a]
    law = a.split("_")[0]
    BARE[a] = 100.0 if cl.law == "complete" else 100 * M.conversion_before_membrane(cl, 4.0, 0.5, M.L_BED)
    print(f"{LABEL[a]:38s} {cl.Pi if cl.form != 'film' else math.nan:8.4f} {cl.kc if cl.form != 'membrane' else math.nan:8.4f} "
          f"{cl.k / K0[law] if cl.k else math.nan:12.2f} {RMS[a]:6.3f} {BARE[a]:18.2f} %")
print("(printed for the bed without membrane: 96.8 %; nan: the closure does not have that constant)")
print("scored on the series left out, rms in points: fit on flow, fit on pressure")
for a, ((c1, e1), (c2, e2)) in LEFT.items():
    edge = " (the fit on the flow series ends on the search bound: film only)" if c1.form == "both" and max(c1.Pi, c1.kc) > 300 else ""
    print(f"  {LABEL[a]:36s} {M.rms(e1):6.2f} {M.rms(e2):6.2f}{edge}")
PLANNED = {"first_free": (0.308, 0.251, 0.47), "tk25_free": (0.274, 0.271, 0.47), "tk50_free": (0.273, 0.273, 0.48), "linear_both": (0.133, 0.230, 0.53)}
print("against an independent fit by other code (Pi, kc, rms), largest difference: "
      f"{max(abs(x - y) for a, p in PLANNED.items() for x, y in zip((FIT[a].Pi, FIT[a].kc, RMS[a]), p)):.4f} (they were given to two or three digits)")
READ_START = {"p^0.75, with film": (replace(A, m=0.75, Pi=0.179, kc=0.239), None),
              "(p - p_p)^0.5, with film": (replace(A, of_difference=True, Pi=0.0767, kc=0.51), None),
              "linear, no film": (replace(A, form="membrane", m=1.0, Pi=0.066), None),
              "p^0.75, no film": (replace(A, form="membrane", m=0.75, Pi=0.094), None),
              "(p - p_p)^0.5, no film": (replace(A, of_difference=True, kc=300.0, Pi=0.068), ("Pi",)),
              "film at its expected size": (replace(A, kc=kc_bed, Pi=0.208), ("Pi",)),
              "permeate-side resistance 1 bar m2 s/mol": (replace(A, r_support=1.0, Pi=0.315), None)}
READ = {a: M.fit(rx, c, TEN, free) for a, (c, free) in READ_START.items()}
print("other readings with complete decomposition, constants fitted again, rms in points:")
print(f"  Sieverts, with film {RMS['complete_both']:.2f}; linear, with film {RMS['linear_both']:.2f}; Sieverts, no film {RMS['complete_membrane']:.2f}")
for a, (c, e) in READ.items():
    print(f"  {a:42s} {M.rms(e):5.2f}   2 bar run {e[0]:+.1f}")
clock("readings", t0)

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
qf = np.linspace(0.45, 1.05, 13)
for a, c, ls in (("complete_both", BLUE, "-"), ("complete_membrane", RED, "--"), ("complete_film", GREEN, "-.")):
    ax[0].plot(qf, [rx.recovery_pt(FIT[a], 5.0, q, tag="plot") for q in qf], color=c, ls=ls, label=LABEL[a])
ax[0].plot([r[2] for r in FLOW], [100 * r[4] for r in FLOW], "s", color=INK, label="Table 4, 5 bar")
ax[0].axhline(100 * M.ceiling(5), color=INK, lw=1, ls=":")
ax[0].set(xlabel="ammonia feed, L$_N$/min", ylabel="hydrogen recovery, %", title="complete decomposition: what fits the flow series")
ax[0].legend(fontsize=8)
bed = rx.bed(560, FIT["first_free"])
for q, c in ((0.5, BLUE), (1.0, RED)):
    u = bed.solve(FIT["first_free"], 5.0, q)
    ax[1].plot(100 * bed.x_c, 5 * u[:, 2], color=c, label=f"bulk, {q:g} L$_N$/min")
    on = bed.zone[:, 0] > 0
    ax[1].plot(100 * bed.x_c[on], 5 * u[on, 4], color=c, ls="--", lw=1.1, label="at the membrane")
ax[1].axhline(1, color=INK, lw=1.2, ls=":")
ax[1].set(xlabel="position in the bed, cm", ylabel="hydrogen pressure, bar", title="5 bar, first order with k free")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
KC_RATIO = FIT["tk50_both"].kc / A.kc
(_, eF), (_, eP) = LEFT["complete_both"]
say("**With complete decomposition, membrane and film in series describe the ten runs (rms <<a:.2f>> points; <<b:.2f>> and <<c:.2f>> on the series left out), and neither does alone (<<d:.2f>> membrane, <<e:.2f>> film).** "
    "That sentence needs its first two words. With a finite rate and the rate constant from the printed 96.8 %, film only with first order reaches <<f:.2f>>, and with its rate constant raised by a factor <<g:.2f>> it "
    "reaches <<h:.2f>>. So the runs do not show that two resistances act.",
    a=RMS["complete_both"], b=M.rms(eF), c=M.rms(eP), d=RMS["complete_membrane"], e=RMS["complete_film"], f=RMS["first_film"], g=FIT[_x].k / K0["first"], h=RMS[_x])
say("**The film coefficient is not a measured property.** It is <<a:.3f>> mol/m²/s with complete decomposition and <<b:.3f>> with b = 0.5 and the printed 96.8 %, a factor <<r:.2f>>, at nearly the same membrane constant "
    "(<<p1:.3f>> and <<p2:.3f>>). **Nor do the runs tell Sieverts' law from a linear one** (<<s:.2f>> against <<l:.2f>> points). The wording on p. 6, that the hydrogen flux \"increases with the square root of the pressure difference\", "
    "is not Sieverts' law, which is a difference of square roots; taken literally it fits worse (<<w:.2f>> points with a film, <<wn:.2f>> without). Finite kinetics is not excluded either: with $k$ free the rate laws fit as well as complete "
    "decomposition. The freed rate constants are weakly determined: complete decomposition (no ammonia left where the membrane starts) fits nearly as well "
    "(<<s:.2f>> against <<kf:.2f>> points). With $k$ free, the bed without membrane would end at <<x0:.1f>> %, the equilibrium value, instead of the printed 96.8 %.",
    a=A.kc, b=FIT["tk50_both"].kc, r=KC_RATIO, p1=A.Pi, p2=FIT["tk50_both"].Pi, s=RMS["complete_both"], l=RMS["linear_both"], w=M.rms(READ["(p - p_p)^0.5, with film"][1]),
    wn=M.rms(READ["(p - p_p)^0.5, no film"][1]), x0=min(BARE[a] for a in ("first_free", "tk25_free", "tk50_free")), kf=min(RMS[a] for a in ("first_free", "tk25_free", "tk50_free")))
PERM = {"sieverts": A.Pi / 2 / 1e5 * 1e6, "linear": FIT["linear_both"].Pi / 1e5 * 1e6}     # 1e-6 mol/s/m2/Pa
say("**In the complete closure the fitted membrane is weaker than the printed one.** With 1 bar behind the membrane, the constant of the complete closure is a hydrogen permeance of at most <<a:.2f>>·10⁻⁶ mol/s/m²/Pa, "
    "and the linear law gives <<b:.2f>>·10⁻⁶; the paper prints more than 1.5·10⁻⁶ (p. 4). The cause is not established. The first-order closure with $k$ free allows up to <<c:.2f>>·10⁻⁶.", a=up(PERM["sieverts"], 2), b=PERM["linear"], c=up(FIT["first_free"].Pi / 2 / 1e5 * 1e6, 2))
say("**Two runs no fit used.** The complete closure with both resistances is <<a:+.1f>> points off on the repeat at 3 bar (80.2 %) and <<b:+.1f>> points on the dead-end membrane at 4 bar (85.4 %, Table 5); both exceed the "
    "<<g:.1f>> points between the printed repeats.", a=REP["F6_P3"], b=REP["T5_450_dead_end"], g=gap_repeat)

# %% [markdown]
# ### R5. Purity from the printed nitrogen permeance
#
# The leak is the printed N$_2$ permeance times the printed area times the nitrogen pressure along the membrane; nothing is fitted to a purity. The recovery profile comes from
# the complete closure, scaled to each run.

# %%
print("run      N2 leak, ppm   measured impurity, ppm   ratio")
for a in PPM:
    print(f"  {a:7s} {PPM[a]:9.1f}   {1e4 * (100 - RUNS[a][4]):13.0f} {RATIO[a]:16.2f}")
print(f"  dead-end membrane, 1 L_N/min, permeance 3e-12: {PPM_DEAD:.1f} ppm of {1e4 * (100 - D['pure_dead']):.0f} ppm, ratio {RATIO_DEAD:.2f} (5 bar and the recovery of the double-sealed run assumed)")
f6 = tab["fig6-plateaus"].set_index("permeate").loc["atmospheric"]
print(f"NH3 in the permeate at 3 bar (Fig. 6, DIGITISED): {f6.NH3_permeate_ppm:.1f} ppm; with the leak {PPM['T3_P3'] + f6.NH3_permeate_ppm:.0f} ppm, against {1e4 * (100 - RUNS['T3_P3'][4]):.0f} ppm (Table 3) "
      f"and {1e4 * (100 - f6.H2_purity_pct):.0f} ppm (Fig. 6)")
say("**For the double-sealed membrane the printed N$_2$ permeance gives <<a:.2f>> to <<b:.2f>> of the measured impurity in all <<n:d>> runs.** For the dead-end membrane, at its own permeance, it gives <<c:.2f>>, so the statement is "
    "limited to the double-sealed one. Ammonia in the permeate is measured by the paper and not modelled here.", a=min(RATIO.values()), b=max(RATIO.values()), n=len(RATIO), c=RATIO_DEAD)
say("**A printed selectivity that does not follow from the printed permeances.** Page 3 gives ideal H$_2$/N$_2$ selectivities \"above 500,000 and above 400,000\". With the printed H$_2$ permeance of 1.5·10⁻⁶ mol/s/m²/Pa (p. 4, \"very similar\" for both membranes, "
    "a lower bound) the dead-end pair gives <<d:,.0f>>, as printed, and the double-sealed pair <<s:,.0f>>, a factor <<f:.1f>> less than 400,000. The latter would need an N$_2$ permeance of <<q:.2e>> or an H$_2$ permeance of <<h:.2e>>.",
    d=M.Q_H2 / M.Q_N2_DEAD, s=B["c15_selectivity"], f=B["c15_factor"], q=M.Q_H2 / 1e5 / 4e5, h=4e5 * M.Q_N2 / 1e5)

# %% [markdown]
# ### R6. What the vacuum runs say about their permeate pressure
#
# The permeate pressure of a vacuum run is not printed. The exit hydrogen pressure bounds it from above, by the argument of the ceiling.

# %%
SUP = READ["permeate-side resistance 1 bar m2 s/mol"][0]
VSUP = vacuum_errors(SUP)
print("exit H2 pressure at X = 1, an upper bound of the permeate pressure, bar")
for a, t in (("V_P1_q05", "1 bar, 0.5 L_N/min"), ("V_P1_q10", "1 bar, 1.0 L_N/min"), ("V_P3_q05", "3 bar, 0.5 L_N/min"), ("V_P4_q05_dead", "4 bar, 0.5 L_N/min, dead-end")):
    print(f"  {t:30s} {B['pexit_' + a]:.3f}")
print(f"  DIGITISED: 2 bar, 0.5 L_N/min (Fig. 7) {B['pexit_fig7_P2']:.3f}; 1 bar, 0.75 L_N/min (Fig. 8) {B['pexit_fig8_q075']:.3f}")
print(f"model minus measured recovery at an ASSUMED permeate pressure of {VAC_PP} bar, points: "
      + ", ".join(f"{a} {VERR[a]:+.1f} (with permeate-side resistance {VSUP[a]:+.1f})" for a in VERR))
LSUP = M.least_over_room(D, M.lever_table(rx, D, {"support": SUP}, ["T4_q06", "T3_P6"], both=False), ["T4_q06", "T3_P6"])
say("At 0.5 L_N/min the exit gas puts the permeate below about <<a:.2f>> bar at 1 and 3 bar. At 1 bar and 1.0 L_N/min and in the 4 bar dead-end run the bound is weaker, <<b1:.2f>> and <<b2:.2f>> bar; "
    "a high bound does not say that the vacuum was poor, because the membrane may "
    "limit there. At an assumed 0.01 bar the fitted model misses the three vacuum recoveries by <<e0:+.1f>>, <<e1:+.1f>> and <<e2:+.1f>> points. The permeate pressure or a permeate-side resistance, neither printed, changes these errors: "
    "a resistance of 1 bar per mol/m²/s fits the ten runs equally well (rms <<r:.2f>>) and leaves <<s0:+.1f>>, <<s1:+.1f>> and <<s2:+.1f>>. With it, half the permeate pressure still beats the whole room by at least <<l:.1f>> points at 0.6 L_N/min and 5 bar and at 0.5 L_N/min and 6 bar.",
    a=up(B["c16_low_max"], 2), b1=B["pexit_V_P1_q10"], b2=B["pexit_V_P4_q05_dead"], e0=VERR["V_P1_q05"], e1=VERR["V_P1_q10"], e2=VERR["V_P3_q05"], r=M.rms(READ["permeate-side resistance 1 bar m2 s/mol"][1]),
    s0=VSUP["V_P1_q05"], s1=VSUP["V_P1_q10"], s2=VSUP["V_P3_q05"], l=down(min(LSUP.values())))

# %% [markdown]
# ## Validation
#
# Plug flow has a second route that shares no discretisation: scipy marching from the state at the start of the membrane, and for complete decomposition
# a quadrature of the membrane area. The two routes share the film and membrane laws, the rate laws and the balances; a wrong law would pass both.

# %%
t0 = time.time()
MCASES = [(a, q) for a in ("complete_both", "complete_film", "first", "tk50") for q in (0.5, 1.0)]
MARCH = {(a, q): 100 * M.march(T_COND[a], 5.0, q)[1] for a, q in MCASES}


def route_gap(rows):
    """Largest gap in recovery (points) between pymrm and marching at the test condition."""
    return max(abs(rows[f"tc_{a}_q{q:g}_R_pct"] - MARCH[a, q]) for a, q in MCASES)


def solver_share(rows):
    """Largest deviation of the independent solver rows, as a share of the row's tolerance."""
    ref = dict(zip(_tab.name, _tab.value))
    return max(abs(v / ref[a] - 1) / RTOL[a] for a, v in rows.items())


QUAD = max(abs(MARCH[a, q] / 100 - M.recovery_by_quadrature(T_COND[a], 5.0, q)) for a, q in MCASES if a.startswith("complete"))
print("recovery at 5 bar, %: pymrm (extrapolated) and marching")
for a, q in MCASES:
    print(f"  {a:14s} {q:g} L_N/min  {TC[f'tc_{a}_q{q:g}_R_pct']:.4f}  {MARCH[a, q]:.4f}")
print(f"largest gap {route_gap(TC):.1e} points; marching against quadrature below 1e-8 (here {QUAD:.0e})")

NS = (140, 280, 560, 1120)
LADDER = M.ladder(T_COND["complete_both"], NS)
study = observed_orders(lambda n: dict(zip(NS, LADDER))[n], NS)
REF = MARCH["complete_both", 0.5]
O_SELF, O_REF = M.orders(LADDER), M.orders(LADDER, REF)
LIMIT_GAP = abs(2 * LADDER[-1] - LADDER[-2] - REF)
COMPANION = float(np.max(np.abs(M.ladder(T_COND["complete_both"], NS, tol=1e-11) - M.ladder(T_COND["complete_both"], NS, tol=1e-9)))) / abs(LADDER[-1] - LADDER[-2])
print("grid ladder, cells per 28 cm: " + ", ".join(f"{n}: {v:.5f}" for n, v in zip(NS, LADDER)))
print("order from successive differences (window 0.9 to 1.1): " + ", ".join(f"{o:.3f}" for o in study["orders"])
      + "; order of the error against marching, for comparison: " + ", ".join(f"{o:.3f}" for o in O_REF))
print(f"limit of the two finest grids against marching: {LIMIT_GAP:.1e} points; Newton tolerance 1e-9 against 1e-11 moves the ladder by less than 1e-5 of its finest step (here {COMPANION:.0e})")

RATE = [M.Closure(M.LAWS[a], k=K0[a]) for a in ("first", "tk50", "tk25")]
ZERO = max(M.zero_rate(c) for c in RATE)
BAREFV = {a: M.bare_bed(c, rx) for a, c in zip(("first", "tk50", "tk25"), RATE)}
print(f"rates at the equilibrium conversion (2, 4, 6 bar) over the rate at half of it: below 1e-12 (here {ZERO:.0e}); bed without membrane by pymrm: "
      + ", ".join(f"{v:.4f}" for v in BAREFV.values()) + " % (96.8 imposed on the rate constant by quadrature)")
lim = [abs(rx.recovery_pt(replace(T_COND["complete_both"], Pi=300.0), 5.0, 1.0, tag="lim") - TC["tc_complete_film_q1_R_pct"]),
       abs(rx.recovery_pt(replace(T_COND["complete_both"], kc=300.0), 5.0, 1.0, tag="lim2") - TC["tc_complete_membrane_q1_R_pct"])]
print(f"limits: both resistances with a membrane constant of 300 against film only {lim[0]:.3f} points, with a film coefficient of 300 against membrane only {lim[1]:.3f} points")

bed_t = rx.bed(280, T_COND["tk50"])
u_t = bed_t.solve(T_COND["tk50"], 5.0, 0.5)
wave = u_t * (1 + 0.01 * np.sin(np.arange(u_t.size)).reshape(u_t.shape))
JAC = check_jacobian(lambda v: bed_t.residual(v, T_COND["tk50"], 5.0, 0.5, 1.0, 1.0, 1.0), wave)
X_t, R_t = bed_t.outlet(u_t)
J_t = M.surface_flux(T_COND["tk50"], 5.0, 1.0, u_t[:, 2], u_t[:, 4])[0]
H_BAL = abs(float(np.sum(bed_t.zone[:, 0] * J_t * bed_t.dz)) * math.pi * M.D_OUT / M.feed(0.5) / 1.5 - R_t)
N_BAL = abs(u_t[-1, 1] * u_t[-1, 3] - 0.5 * X_t)
OVER = max(max(rx.recovery_pt(c, P, q) - 100 * M.ceiling(P) for _, P, q, _, _ in TEN) for c in FIT.values())
print(f"Jacobian against central differences: {JAC['max_rel_error']:.0e}")
print(f"identities (hold by construction): hydrogen permeated against hydrogen missing at the exit below 1e-8 (here {H_BAL:.0e}), nitrogen below 1e-8 (here {N_BAL:.0e}); "
      f"recovery minus ceiling over {len(FIT)} closures and {len(TEN)} runs at most {OVER:.1e} points")
clock("validation", t0)
say("**Which check rows are independent.** The solver rows of the check table (marching, quadrature, boundary-value solver) test the pymrm reactor: the largest deviation is <<s:.2f>> of a row's tolerance. The rows of R1 and R2 "
    "come from the same closed forms as the page and guard the transcription only. Shared by the table and the page, and so not tested: the mole balance with a pure permeate, 22.414 L/mol, plug flow over 19 cm from 5 cm, and an isothermal bed.",
    s=solver_share(TC))

# %% [markdown]
# ### Claims and break table
#
# Each number the page rests on is registered with its check. The break table injects one defect or one competing reading at a time. The thresholds
# are CHOSEN and were set with the planning values known.

# %%
DSET = {a: FIT[a] for a in DESCRIBE}


def c8_values(runs):
    """Claim values of the near-ceiling statement over a list of runs."""
    least = M.least_over_room(D, LEV, runs)
    return {"c8_least": min(least.values()), "c8_missed": sum(v <= 1.0 for v in least.values())}


def c9_values(names, low="T4_q06", levs=LEV):
    """Claim values of the statement at 1.0 L_N/min over a list of closures."""
    m = lambda a, r: levs[a, r]["halve"] - levs[a, r]["double"]     # noqa: E731
    return {"c9_margin_06_min": min(m(a, low) for a in names), "c9_margin_10_max": max(m(a, "T4_q10") for a in names),
            "c9_margin_10_min": min(m(a, "T4_q10") for a in names),
            "c9_halve_min": min(levs[a, "T4_q10"]["halve"] for a in names), "c9_halve_max": max(levs[a, "T4_q10"]["halve"] for a in names),
            "c9_double_min": min(levs[a, "T4_q10"]["double"] for a in names), "c9_double_max": max(levs[a, "T4_q10"]["double"] for a in names)}


def score_values(drop=()):
    """RMS claims over the fitted runs, optionally leaving runs out of the score."""
    keep = np.array([r[0] not in drop for r in TEN])
    s = {f"rms_{a}": M.rms(ERR[a][keep]) for a in ("linear_both", "first_free", "tk50_free", "tk25_free", "first_film_free", "disp_both", "tk50_both", "first_film", "tk25_membrane")}
    s.update(rms_difference_film=M.rms(READ["(p - p_p)^0.5, with film"][1][keep]), rms_difference_nofilm=M.rms(READ["(p - p_p)^0.5, no film"][1][keep]),
             rms_support=M.rms(READ["permeate-side resistance 1 bar m2 s/mol"][1][keep]))
    return s


def fit_values(e, membrane, film, left):
    return {"c6_rms": M.rms(e), "c6_membrane_rms": membrane, "c6_film_rms": film, "c6_left_flow": M.rms(left[0][1]), "c6_left_pressure": M.rms(left[1][1])}


B0 = {k: v for k, v in B.items() if k not in ("c5_margin", "c17_margin", "c15_selectivity", "c3_excess_2to4", "c3_excess_3to6", "c2_excess_2to4", "c2_excess_3to6")}
B0.update({k: B[k] for k in ("c2_excess_2to4", "c2_excess_3to6", "c3_excess_2to4", "c3_excess_3to6")})
B0.update(fit_values(ERR["complete_both"], RMS["complete_membrane"], RMS["complete_film"], LEFT["complete_both"]))
B0.update(c6_Pi=A.Pi, c6_kc=A.kc, c7_kc_ratio=KC_RATIO, c9_count=len(DESCRIBE), c10_off=max(abs(LEV[a, "T4_q10"]["double"] - B["gain_flow"]) for a in TEN_CLOSURES),
          c8_shift_16=S16[0], c8_shift_33=S33[0], c8_shift_33_complete=A33, c8_support=min(LSUP.values()),
          c11_share=solver_share(TC), c11_gap=route_gap(TC), c12_order_min=min(O_SELF), c12_order_max=max(O_SELF), c12_order_ref_last=O_REF[-1], c12_limit_gap=LIMIT_GAP, c12_companion=COMPANION,
          c13_zero=ZERO, c13_bare_gap=max(abs(v - 96.8) for v in BAREFV.values()), c14_min=min(RATIO.values()), c14_max=max(RATIO.values()), c14_dead=RATIO_DEAD,
          k_factor_first=FIT["first_free"].k / K0["first"], k_factor_tk50=FIT["tk50_free"].k / K0["tk50"], k_factor_tk25=FIT["tk25_free"].k / K0["tk25"], k_factor_film=FIT[_x].k / K0["first"],
          error_repeat=REP["F6_P3"], error_dead_end=REP["T5_450_dead_end"], bare_first_free=BARE["first_free"], bare_film_free=BARE[_x])
B0.update({f"error_{a}": v for a, v in VERR.items()})
B0.update({f"error_support_{a}": v for a, v in VSUP.items()})
B0.update({f"xeq_dyson_{T}": XEQ[T][2] for T in XEQ})
B0.update(c8_values(SEVEN))
B0.update(c9_values(DESCRIBE))
B0.update({f"margin10_{a}": MARGIN[a, "T4_q10"] for a in DESCRIBE})
B0.update(score_values())
B0.update(c9_press_10_max=max(PRESS10), c9_press_10_min=min(PRESS10), c9_high_16=max(HIGH[M.SHIFTS[0]]), c9_high_33=max(HIGH[M.SHIFTS[1]]),
          permeance_sieverts_1e6=PERM["sieverts"], permeance_linear_1e6=PERM["linear"],
          c9_press_high_16_min=min(PHIGH[M.SHIFTS[0]]), c9_press_high_16_max=max(PHIGH[M.SHIFTS[0]]),
          c9_press_high_33_min=min(PHIGH[M.SHIFTS[1]]), c9_press_high_33_max=max(PHIGH[M.SHIFTS[1]]))
CH = "chosen"
BOUNDS = {  # name: (min, max, basis, note)
    "c1_pexit_min": (1.0, None, CH, "bar, 5 runs of Table 3, rounding corners"),
    "c1_pexit_max": (1.0, 1.25, CH, "bar, 5 runs of Table 3, rounding corners"),
    "c2_excess_2to4": (5.0, None, CH, "points above the 2 bar ceiling, rounding against it"),
    "c2_excess_3to6": (5.0, None, CH, "points above the 3 bar ceiling, rounding against it"),
    "c3_excess_2to4": (1.0, None, CH, "the same with the permeate at 1.01325 bar"),
    "c3_excess_3to6": (1.0, None, CH, "the same with the permeate at 1.01325 bar"),
    "c4_above_min": (5.0, None, CH, "points, vacuum runs above the 1 bar ceiling"),
    "c5_exit_q10": (1.7, None, CH, "bar, 5 bar and 1.0 L_N/min"),
    "c6_rms": (None, 1.0, CH, "points, ten runs, complete decomposition, two constants"),
    "c6_left_flow": (None, 1.6, CH, "points, pressure runs left out of the fit"),
    "c6_left_pressure": (None, 1.6, CH, "points, flow runs left out of the fit"),
    "c6_membrane_rms": (3.0, None, CH, "points, complete decomposition, membrane only"),
    "c6_film_rms": (3.0, None, CH, "points, complete decomposition, film only"),
    "c7_kc_ratio": (1.5, None, CH, "film coefficient, b = 0.5 over complete"),
    "c8_least": (1.0, None, CH, "points over the whole room, least of 16 closures and 7 runs"),
    "c9_margin_06_min": (1.0, None, CH, "points, 0.6 L_N/min, closures with both resistances and rms below 1.2"),
    "c9_margin_10_max": (None, 1.0, CH, "points, 1.0 L_N/min, the same closures"),
    "c9_press_10_max": (None, 1.0, CH, "points, 1.0 L_N/min, feed pressure doubled minus twice the reactor, the same closures"),
    "c10_off": (None, 1.6, CH, "points; consistency check, ten closures calibrated at 1.0 L_N/min"),
    "c11_share": (None, 1.0, "tolerance", "deviation from the independent solver rows over their rtol"),
    "c11_gap": (None, 2e-3, "tolerance", "points, pymrm against marching, 8 cases"),
    "c12_order_min": (0.9, 1.1, "theory", "first-order upwind, successive differences, 140 to 1120 cells"),
    "c12_order_max": (0.9, 1.1, "theory", "the same"),
    "c12_limit_gap": (None, 2e-3, "tolerance", "points, extrapolated ladder against marching"),
    "c12_companion": (None, 1e-5, "tolerance", "Newton tolerance effect over the finest step of the ladder"),
    "c13_zero": (None, 1e-12, "tolerance", "rate at equilibrium, 3 laws at 2, 4 and 6 bar"),
    "c13_bare_gap": (None, 0.01, "tolerance", "points, bed without membrane against 96.8 %"),
    "c14_min": (0.6, 1.1, CH, "leak over measured impurity, double-sealed membrane, 10 runs"),
    "c14_max": (0.6, 1.1, CH, "the same"),
    "c15_factor": (5.0, None, CH, "400,000 over the ratio of the printed permeances"),
    "c16_low_max": (None, 0.15, CH, "bar, 1 and 3 bar at 0.5 L_N/min"),
    "c16_high_min": (0.3, None, CH, "bar, 1 bar at 1.0 L_N/min and 4 bar dead-end"),
}
EXACT = {"c5_steps": (B["c5_margin"], 0.05, "of 5 steps of Table 4; margin in bar"), "c17_below": (B["c17_margin"], 0.3, "of 26 DIGITISED points of Fig. 9; margin in points"),
         "c8_missed": (min(abs(v - 1.0) for v in LEAST.values()), 0.5, "runs near the ceiling that miss the 1 point rule, of 7; margin in points"),
         "c9_count": (min(abs(RMS[a] - M.RMS_CUT) for a in FIT if FIT[a].form == "both"), 0.05, "closures with both resistances below 1.2 points; margin in points")}
for name, x in B0.items():
    if name in BOUNDS:
        lo, hi, basis, note = BOUNDS[name]
        claims.bound(name, x, min=lo, max=hi, basis=basis, note=note)
    elif name in EXACT:
        d, m, note = EXACT[name]
        claims.exact(name, int(x), margin=float(d), min_margin=m, note=note)
    else:
        claims.value(name, float(x), rtol=1e-3 if name in B or name.startswith("xeq") else 5e-3 if abs(x) > 1 else 1e-2)
claims.bound("id_hydrogen", H_BAL, max=1e-8, basis="identity", structural=True, note="the discrete balance closes for any law")
claims.bound("id_nitrogen", N_BAL, max=1e-8, basis="identity", structural=True, note="the same")
claims.bound("id_ceiling", OVER, max=1e-3, basis="identity", structural=True, note="points; recovery minus ceiling, holds for any closure with the permeate at 1 bar")

# %%
t0 = time.time()


def refit(change):
    """The complete closure refitted with a defect, and its scores on the series left out."""
    c, e = M.fit(rx, replace(A, **change), TEN)
    return c, e, M.left_out(rx, c, D)


def row_shrink():
    _, e, left = refit({"shrink": False})
    return dict(c6_rms=M.rms(e), c6_left_flow=M.rms(left[0][1]), c6_left_pressure=M.rms(left[1][1]))     # its constants lie in a flat minimum: not recorded


def row_back():
    c, e = M.fit(rx, replace(A, back_pressure=False, Pi=0.046, kc=0.93), TEN)
    return dict(c6_rms=M.rms(e), c6_Pi=c.Pi, c6_kc=c.kc)


def row_litre():
    """The complete closure refitted with the normal litre at 20 C."""
    keep, M.V_N = M.V_N, 24.055
    try:
        c, _ = M.fit(M.Reactor(), A, TEN)
        lin, _ = M.fit(M.Reactor(), FIT["linear_both"], TEN)
    finally:
        M.V_N = keep
    return dict(c6_Pi=c.Pi, c6_kc=c.kc, permeance_sieverts_1e6=c.Pi / 2 / 1e5 * 1e6, permeance_linear_1e6=lin.Pi / 1e5 * 1e6)


def row_stefan():
    rows = solver_rows({"stefan": False})
    v = M.ladder(replace(T_COND["complete_both"], stefan=False), NS)
    return dict(c11_share=solver_share(rows), c11_gap=route_gap(rows), c12_limit_gap=abs(2 * v[-1] - v[-2] - REF))


def row_uniform():
    v = M.ladder(T_COND["complete_both"], (100, 200, 400, 800), "uniform")
    o, r = M.orders(v), M.orders(v, REF)
    return dict(c12_order_min=min(o), c12_order_max=max(o), c12_order_ref_last=r[-1])


def row_reverse():
    c = [replace(x, reverse_h2=True) for x in RATE[1:]]
    return dict(c13_zero=max(M.zero_rate(x) for x in c), c13_bare_gap=max(abs(M.bare_bed(x, rx) - 96.8) for x in c))


def row_leak():
    _, ratio, _, _ = M.purity_study(rx, A, D, q_n2=M.Q_H2 / 4e5)
    return dict(c14_min=min(ratio.values()), c14_max=max(ratio.values()))


def row_factor():
    t = M.lever_table(rx, D, DSET, ["T4_q06", "T4_q10"], factor=1.5)
    v = c9_values(DESCRIBE, levs=t)
    return {**{k: v[k] for k in v if k not in ("c9_margin_06_min", "c9_margin_10_max")}, **{f"margin10_{a}": t[a, "T4_q10"]["halve"] - t[a, "T4_q10"]["double"] for a in DESCRIBE}}


def row_high_feed():
    """The 1.0 L_N/min run added to the runs near the ceiling, also for the shifted and the support reading."""
    out = c8_values(SEVEN + ["T4_q10"])
    room = 100 * (M.ceiling(5.0) - RUNS["T4_q10"][3])
    for s, k in zip(M.SHIFTS, ("c8_shift_16", "c8_shift_33")):
        out[k] = M.levers(rx, FIT["complete_film"], 5.0, 1.0, RUNS["T4_q10"][3] - s / 100, both=False)["halve"] - room - s
    out["c8_shift_33_complete"] = M.levers(rx, A, 5.0, 1.0, RUNS["T4_q10"][3] - M.SHIFTS[1] / 100, both=False)["halve"] - room - M.SHIFTS[1]
    out["c8_support"] = M.levers(rx, SUP, 5.0, 1.0, RUNS["T4_q10"][3], both=False)["halve"] - room
    return out


def row_bare():
    """Rate constants from a misread 95 % for the bed without membrane."""
    k = {a: M.rate_constant(M.Closure(M.LAWS[a]), X=0.95) for a in K0 if a != "complete"}
    return dict(k_factor_first=FIT["first_free"].k / k["first"], k_factor_tk50=FIT["tk50_free"].k / k["tk50"], k_factor_tk25=FIT["tk25_free"].k / k["tk25"], k_factor_film=FIT[_x].k / k["first"],
                bare_first_free=100 * M.conversion_before_membrane(replace(FIT["first_free"], k=k["first"]), 4.0, 0.5, M.L_BED),
                bare_film_free=100 * M.conversion_before_membrane(replace(FIT[_x], k=k["first"]), 4.0, 0.5, M.L_BED))


def row_area():
    c, e = FIT["first_film"], RUNS["T4_q10"]
    return dict(c10_off=abs(M.levers(rx, c, 5.0, 1.0, e[3], catalyst=False)["double"] - B["gain_flow"]))


def row_vacuum():
    a, b = vacuum_errors(A, 0.05), vacuum_errors(SUP, 0.05)
    return {**{f"error_{k}": v for k, v in a.items()}, **{f"error_support_{k}": v for k, v in b.items()}}


def row_repeat():
    v = repeat_errors(A, 1.1)
    return dict(error_repeat=v["F6_P3"], error_dead_end=v["T5_450_dead_end"])


P_ = lambda *keys, **kw: (lambda: {k: v for k, v in M.printed_study(D, **kw).items() if k in B0 and (not keys or k.startswith(keys))})     # noqa: E731
CUT1 = [a for a, c in FIT.items() if c.form == "both" and RMS[a] < 1.0]
ROWS = [  # (label, study that returns the claim values with the defect)
    ("mole change by permeation left out of the exit gas", P_("pexit", "c1", "c5", "c17_pexit", "c16", permeated=0.0)),
    ("nitrogen left out of the exit gas and the ceiling", P_(n2=0.0)),
    ("permeate at 0.5 bar in every ceiling", P_("room", "c2", "c4", "split", "shifted", "gauge", "c17_below", "c17_room", p_perm=0.5)),
    ("permeate at 0.5 bar as the other reading of atmospheric", P_("c3", p_alt=0.5)),
    ("atmospheric runs in place of the vacuum runs", P_("c4", vacuum=False)),
    ("Fig. 9 set against the ceiling at 2.5 bar", P_("c17", p_fig9=2.5)),
    ("recoveries read as per hydrogen produced", P_("gain", "split_closer", "flip", "c17_max", "c17_min", "room", produced=True)),
    ("selectivity of the dead-end pair", P_("c15", selectivity=(M.Q_H2, M.Q_N2_DEAD))),
    ("equilibrium of Dyson and Simon at 4 bar gauge", lambda: {f"xeq_dyson_{T}": 100 * M.equilibrium_conversion(4.0 + M.ALT_PERM, XEQ[T][1]) for T in XEQ}),
    ("refit without the mole change by permeation", row_shrink),
    ("refit without the permeate pressure in the flux", row_back),
    ("refit with the normal litre at 20 C", row_litre),
    ("one resistance alone with another rate law", lambda: dict(c6_membrane_rms=RMS["tk25_membrane"], c6_film_rms=RMS["first_film"])),
    ("film coefficient changed by dispersion instead of the rate law", lambda: dict(c7_kc_ratio=FIT["disp_both"].kc / A.kc)),
    ("1.0 L_N/min counted among the runs near the ceiling", row_high_feed),
    ("b = 0.25, membrane only, counted among the closures that fit", lambda: c9_values(DESCRIBE + ["tk25_membrane"])),
    ("feed pressure doubled at 0.6 instead of 1.0 L_N/min (sensitivity)", lambda: {"c9_press_10_max": max(PRESS06), "c9_press_10_min": min(PRESS06)}),
    ("recovery at 1.0 L_N/min lowered instead of raised (sensitivity)", lambda: {k: x for n, s in zip((16, 33), M.SHIFTS) for k, x in
        ((f"c9_high_{n}", max(high_margins(-s))), (f"c9_press_high_{n}_min", min(PLOW[s])), (f"c9_press_high_{n}_max", max(PLOW[s])))}),
    ("0.6 L_N/min statement evaluated at 1.0 L_N/min", lambda: {"c9_margin_06_min": c9_values(DESCRIBE, "T4_q10")["c9_margin_06_min"]}),
    ("cut at 1.0 instead of 1.2 points", lambda: {"c9_count": len(CUT1)}),
    ("factor 1.5 instead of 2 in both remedies", row_factor),
    ("membrane doubled without catalyst (first order, film only)", row_area),
    ("2 bar run left out of the score", lambda: score_values(("T3_P2",))),
    ("1.0 L_N/min run left out of the score", lambda: score_values(("T4_q10",))),
    ("rate constants from 95 % instead of 96.8 %", row_bare),
    ("permeate at 1.1 bar in the two runs no fit used", row_repeat),
    ("vacuum runs at 0.05 instead of 0.01 bar", row_vacuum),
    ("pymrm route only: film law without the Stefan logarithm", row_stefan),
    ("membrane ends inside cells", row_uniform),
    ("ladder rounded to single precision", lambda: dict(c12_companion=float(np.max(np.abs(M.ladder(T_COND["complete_both"], NS, single=True) - LADDER))) / abs(LADDER[-1] - LADDER[-2]))),
    ("p_H2^3 left in the reverse term of the Temkin law", row_reverse),
    ("N2 permeance that a selectivity of 400,000 needs", row_leak),
    ("dead-end leak with the permeance of the double-sealed membrane", lambda: dict(c14_dead=M.purity_study(rx, A, {**D, "runs": {"T4_q10": RUNS["T4_q10"]}}, q_dead=M.Q_N2)[3])),
]
claims.define_rows([label for label, _ in ROWS])
BREAK = []
for label, study_ in ROWS:
    for name, x in study_().items():
        BREAK.append((label, name, float(x), claims.breaks(label, name, float(x))))
clock("break table", t0)
print(f"{'injected defect or competing reading':<64} {'failed':>7}  examples (claim: value with the defect)")
for label, _ in ROWS:
    mine = [(m, x, c) for r_, m, x, c in BREAK if r_ == label]
    hit = [(m, x) for m, x, c in mine if c]
    print(f"{label:<64} {len(hit):3d}/{len(mine):<3d}  " + "; ".join(f"{m}: {x:.4g}" for m, x in hit[:4]))
_caught = {m for _, m, _, c in BREAK if c}
_open = sorted(m for m, c in claims.metrics.items() if m not in _caught and not c.get("structural"))
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; 3 identities are structural; open: {', '.join(_open) or 'none'}")
print(f"the Temkin law with p_H2^3 left in its reverse term would vanish at {100 * M.zero_conversion(replace(RATE[1], reverse_h2=True)):.1f} % at 4 bar instead of 98.2 %")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + f"; {rx.solves} Newton solves)")

# %%
# Numbers written by hand in the opening paragraph.
for text, name in (("13.8", "gain_3to6"), ("4.7", "room_T3_P3"), ("36.8", "gain_2to4"), ("16.9", "room_T3_P2"), ("1.07", "pexit_T3_P6"),
                   ("1.19", "pexit_T3_P2"), ("37.3", "room_T5_400")):
    claims.says(text, name)

# %% [markdown]
# **What the page does not claim.** That the membrane or the catalyst is unimportant: the room at 2 bar and at 1.0 L_N/min is open to them. That the
# paper overlooked the driving force: it names it, and the page adds the number and the bound. A value of the Sieverts constant, the film
# coefficient or the rate constant as a property: the split depends on the CHOSEN rate law. That the film limits the flux. That Sieverts' law
# holds or that the reaction is fast. Anything on temperature: 400 and 425 °C enter R1 and R2 only, and the paper reports that the bed cooled at the start of
# the 400 °C test (p. 4). A permeate pressure under vacuum: only upper bounds. Fuel-cell purity. The closures are fitted, and scored on runs left out.

# %% [markdown]
# ## What pymrm adds
#
# pymrm contributes the reactor solves of R3 and R4, and the profiles behind R5 and R6. The headline, R1 and R2, is arithmetic on printed numbers, and the paper has no model that pymrm
# could reproduce. For plug flow, scipy marching does the same job, as the validation shows. Marching cannot treat the closure with axial dispersion, a boundary-value
# problem; the finite-volume form does, in the same code as every other closure. scipy's boundary-value solver gives
# the same recovery (check rows). What the model adds to the arithmetic is the comparison of half the
# permeate pressure, and of twice the feed pressure, with twice the reactor at higher feed flow.

# %% [markdown]
# ## Reuse
#
# - **Compute the room before changing the hardware.** `ceiling(P, p_perm)` minus the measured recovery is all that a membrane or a catalyst can still add, for pure ammonia and a permeate of
#   pure hydrogen without sweep. Take the recovery per hydrogen fed as ammonia, not per hydrogen produced, and give both pressures as
#   absolute pressures. If the room is smaller than the gain you need, change the pressure ratio.
#   That has a price, which the paper names (p. 6). From 3 to 6 bar, with 1 bar behind the membrane, the impurity of the recovered
#   hydrogen rose from 110 to 200 ppm (Table 3). At the same feed pressure vacuum lowers the purity too, and it "makes the system more
#   complex". But vacuum allows a lower feed pressure (p. 6): at 1 bar with vacuum the recovery was 94.8 % (p. 7) with about 50 ppm
#   impurity (Figs. 7 and 8, DIGITISED), against 92.4 % with 200 ppm at 6 bar without vacuum (Table 3), both at 450 °C and 0.5 L_N/min.
# - **Know where the ceiling ends.** It falls to zero at $p_p/P$ = 3/4, the hydrogen fraction of cracked ammonia; above that no hydrogen can be recovered. The next cell runs the formula and the
#   reactor up to that edge.
# - **Do not take `Pi`, `kc` or `k` from this page.** Fit them to your own runs, with more than one rate law, and include runs
#   well below their ceiling: near it wrong constants fit as well. `fit` assumes a permeate at 1 bar and the membrane of
#   this paper: for other runs pass `pp` (bar) and `area` (your membrane area over 83.57 cm²).
#   That is enough with complete decomposition in plug flow. With a finite rate the place of the membrane in the bed counts too, and the page
#   has it from 5 to 24 cm in a bed of 28 cm. For another place scale all lengths so that the bed is 28 cm, set `M.W_CAT` to
#   your catalyst mass (kg, not scaled), use `rx = M.Reactor(l_mem=..., l_pre=...)` (m; the scaled membrane length and the scaled bed
#   before it), and take `area` as your membrane area over that of a tube of 1.4 cm and the scaled length `l_mem`. With bed before the
#   membrane, the code stops with an error when the membrane ends at the end of the bed or is longer than 23 cm on that scale. Then
#   calculate with a bed 1.5 times as long and 1.5 times the catalyst mass: in plug flow the bed behind the membrane does not change
#   the recovery. With a finite rate pass also
#   `free=("Pi", "kc", "k")` and a start for `k` from `rate_constant` (pass it the `X`, `P` and `q` of your own bed without membrane); otherwise `k` is held. `calibrate`, `levers`,
#   `lever_table` and `left_out` keep the permeate at 1 bar: for another one compare the remedies with
#   `rx.recovery_pt(cl, P, q, pp=..., area=..., cat=...)`. For another temperature give `Closure` its `K`; the catalyst mass
#   is `W_CAT` in `model.py`.
# - **A sweep gas, or a pressure that varies along the permeate side,** needs a second domain for the permeate: see `H1.4`.
# - **Related pages:** `H1.1` (Sieverts' law), `H1.3` (concentration polarisation), `H1.4` (a membrane reactor with sweep), `H1.6` (film limitation of a membrane module, the same ceiling),
#   `C2.3` (the kinetics of Dyson and Simon).

# %%
print("P, bar   p_perm, bar   p_perm/P   ceiling, %   reactor of this page at 0.5 L_N/min (complete closure), %")
for P, pp in ((10.0, 0.1), (10.0, 1.0), (3.0, 1.0), (1.5, 1.0), (1.35, 1.0), (1.34, 1.0)):
    print(f"{P:6.2f}   {pp:8.2f}   {pp / P:10.3f}   {100 * M.ceiling(P, pp):9.2f}   {rx.recovery_pt(A, P, 0.5, pp=pp, tag='reuse'):9.2f}")
print(f"p_perm/P = 0.75: ceiling {abs(100 * M.ceiling(4.0, 3.0)):.2f} %; p_perm/P = 0.80: {100 * M.ceiling(5.0, 4.0):.1f} %, no recovery possible")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

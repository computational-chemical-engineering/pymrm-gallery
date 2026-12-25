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
# title: "Abdul Halim, Szita and Baganz (2013): one film cannot explain the apparent Km of two immobilised enzymes"
# description: "The apparent Michaelis constants of two immobilised enzymes in a packed tube fall with the flow rate. A bed-and-bead model shows that one liquid film around the beads cannot give both falls."
# categories: [sec:I, struct:S3, struct:S8, tier:T3, data:tier4]
# date: 2026-12-24
# ---
#
# # Abdul Halim, Szita and Baganz (2013): one film cannot explain the apparent Km of two immobilised enzymes
#
# **Catalog ID:** `I1.32` · **Structures:** `S3`, `S8` · **Tier:** T3
#
# Abdul Halim, Szita and Baganz pack a narrow tube with agarose beads that carry an enzyme, run two enzymes in such tubes,
# one at a time, at five flow rates, and find that the apparent Michaelis constant of each falls as the flow rises. They suggest a liquid film
# around the beads and ask for further investigation. This page computes what such a film does in the printed bed, for both
# enzymes, and compares other descriptions of the 40 measured conversions (digitised).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "I1.32-iemr-packed-tube-apparent-km"  # equals the page directory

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
# Imports. pymrm is used in model.py: ConvFluxTVD, construct_grad, construct_div, construct_coefficient_matrix,
# BlockLayout, newton, checks.find_roots and checks.observed_orders; check_jacobian is called here.
import contextlib
import io
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display
from pymrm.checks import check_jacobian
from gallery_utils import Claims, assert_check_values, cite_data, load_data, load_meta
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# An enzyme bound to beads in a small tube can be reused and run continuously. To design such a reactor one needs its kinetic
# constants, and the usual way to get them is to fit a plug-flow Michaelis-Menten model to the outlet conversion. If the
# substrate must first cross a slow liquid film around each bead, the fitted Michaelis constant is larger than the true
# one, and it falls when a faster flow thins the film.
#
# The paper sees such a fall for both of its enzymes: a transketolase (TK, substrate glycolaldehyde, GA) and a
# transaminase (TAm, substrate erythrulose, ERY). It writes that this "can be explained by the presence of a diffusion
# layer surrounding the immobilized enzyme" (p. 572), that the increase at low flow "was possibly due to the diffusional
# resistance imposed by the liquid layer surrounding each particle" (p. 574), and that "further investigations are
# required to evaluate the effect of the external and internal mass transfer" (pp. 573-574). It also reports that Toda (1975)
# named "film diffusion or liquid channelling factor" (p. 572), and writes that "This diffusion layer theory fits the trend
# displayed in Fig. 8" (p. 572). The page evaluates the film part of that question by calculation. The paper cites three
# studies with a similar dependence on flow rate, and one, by Matosevic, Lye and Baganz on transketolase in a coated
# capillary, in which the constant rises with the flow (2011b; p. 573; none consulted).

# %% [markdown]
# ## The published model
#
# **The paper's fit (p. 572, no equation number).** Lilly, Hornby and Crook (1966), as reprinted in the paper (the original
# was not consulted):
#
# $$f[A_0] = K_{m(app)}\ln(1-f) + \frac{C}{Q}$$
#
# with $f$ the fraction converted, $[A_0]$ the feed concentration, $C$ the reactor capacity and $Q$ the flow rate. It is the
# integral of Michaelis-Menten kinetics in plug flow. At each flow rate the paper plots the product $P = f[A_0]$ of four
# feeds against the logarithm; the slope gives $K_{m(app)}$ and the intercept gives $C$.
#
# Two readings are needed. The abscissa of Fig. 7 is labelled $\ln(1-f)$ but its values are positive, so it is $-\ln(1-f)$. And $C$
# is printed in mM/min with $Q$ in µL/min, so $C/Q$ is a concentration when it is read as $CV/Q = C\tau$ with $V$ the tube
# volume; the paper's lines have intercepts of that size (R3).
#
# **What this page adds to it: film and bead.** Per tube volume, with $\tau = V/Q$ and $z$ from 0 to 1 along the tube,
#
# $$\frac{dC_b}{dz} = -\tau\,k_f a\,(C_b - c_s), \qquad
#   \frac{D_e}{r^2}\frac{d}{dr}\left(r^2\frac{dc}{dr}\right) = \frac{C}{1-\varepsilon}\,\frac{c}{K_m + c}, \qquad
#   D_e\left.\frac{dc}{dr}\right|_R = k_f (C_b - c_s),$$
#
# with $a = 6(1-\varepsilon)/d_p$ and $k_f = \mathrm{Sh}\,D/d_p$. These are textbook balances, not equations of the paper.
# The computed outlets are then fitted exactly as the paper fits its data.
#
# | symbol | meaning | code |
# |---|---|---|
# | $C$ | reactor capacity, mM/min per tube volume | `Bed.capacity` |
# | $K_m$ | Michaelis constant of the enzyme itself, mM | `Bed.km` |
# | $k_f a$ | film coefficient times bead surface, 1/s | `film` |
# | $K_{m(app)}$ | constant from the paper's fit, mM | `lilly_hornby` |
# | $P$ | product at the outlet, $f[A_0]$, mM | `product` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** tube of 500 µm by 5 cm (p. 569); beads of 45 to 165 µm (p. 570), with "Average 105 µm" in the drawing of Fig. 1b;
# flow rates 2 to 30 µL/min; GA feeds 10 to 50 mM with 100 mM hydroxypyruvate, ERY feeds 50 to 300 mM with 10 mM
# methylbenzylamine (p. 572); $C$ = 12.88 ± 0.27 mM/min for GA and 0.28 ± 0.027 mM/min for ERY (p. 573).
#
# **Not printed** (searched in the text and all captions): bed voidage, any diffusivity, the porosity of the beads, any
# mass-transfer coefficient, the Michaelis constants of the two co-substrates, and a blank measurement.
#
# **CHOSEN by the page:** base bead 100 µm, voidage 0.40, liquid diffusivity 1.0e-9 m²/s (GA) and 0.75e-9 m²/s (ERY), diffusivity in
# the bead 0.5e-9 m²/s, water with a kinematic viscosity of 1e-6 m²/s, $K_m$ of 40 mM (GA) and 46 mM (ERY). The scan covers beads
# of 45, 100 and 165 µm, voidage 0.26 and 0.40, liquid diffusivity 0.3e-9 and 1.5e-9, bead diffusivity 0.2e-9 and 1.0e-9 m²/s, and
# $K_m$ over about the range of Fig. 8 (28 to 75 mM for GA, 46 to 140 mM for ERY). The paper describes the packing as dense, because the
# beads are compressible (p. 571); a lower voidage gives more bead surface and a smaller film effect.
#
# **The Sherwood correlation** is that of Wakao and Funazkri, $\mathrm{Sh} = 2 + 1.1\,\mathrm{Sc}^{1/3}\mathrm{Re}^{0.6}$ (page `A3.4`).
# It is used here far below the Reynolds numbers it was fitted on (from about 3), so the page also computes at which Sherwood number each
# conclusion fails, and one conclusion that needs no correlation.
#
# **Assumptions:** plug flow, steady state, enzyme spread evenly through the beads and along the tube (the paper does not
# say how it is distributed, and names a non-uniform distribution within the support as an influence, p. 573), one
# substrate in the rate, and the printed $C$ as the true maximum rate.

# %%
C0 = M.BASE
BED = M.make_bed(C0, "GA")
for q in (2.0, 30.0):
    print(f"Q = {q:4.0f} uL/min: residence time {M.residence_time(q):.3f} min (tube volume), Re = {BED.reynolds(q):.3f}, "
          f"Sh = {BED.sherwood(q):.2f}, film coefficient {BED.film(q):.2f} 1/s")

# %% [markdown]
# ## The data
#
# The paper prints no table of the kinetic runs. All numbers here are **DIGITISED** (tier 4) from its figures: the 20 products of each
# enzyme from Figs. 6 and 7, which show the same points in two ways, and the ten constants of Fig. 8, which are the paper's fitted values and not
# measurements. The fits below use the Fig. 6 readings for GA and the Fig. 7 readings for ERY, because in Fig. 6b one ERY marker is
# hidden and two are half covered. One point differs inside the paper: ERY at 100 mM and 2 µL/min is 0.330 mM in Fig. 6b and 0.362 mM in Fig. 7b.
# Figs. 6 to 8 have no error bars.
#
# Other figures with outlet conversions are not used. Fig. 9b shows the TK tube with three times the enzyme and equal feeds of both
# substrates (60 mM), so the second substrate runs out as well; Fig. 9a is the two tubes in series, with side
# reactions. Figs. 3 to 5 are about stability and reuse. The check values are computed by independent scripts.

# %%
FILES = ["abdulhalim2013-ga-points.csv", "abdulhalim2013-ery-points.csv", "abdulhalim2013-fig8.csv"]
DATA = M.prepare(*(load_data(f, page=PAGE) for f in FILES))
for f in FILES + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
print("Km(app) of Fig. 8, mM, at", *(f"{q:g}" for q in M.FLOWS), "uL/min")
for s in M.SERIES:
    print(f"  {s:4s}", *(f"{v:6.1f}" for v in DATA["fig8"][s]))

# %% [markdown]
# ## PyMRM implementation
#
# `BedAndBead` in `model.py` solves the liquid and all beads as one system, for the four feeds of a series at once. The state
# has the shape `(n_z, n_r + 1, 4)`: the bead cells and, as last row, the liquid (`BlockLayout`).
#
# - **Bead:** `construct_div` with `nu=2` (sphere) and `construct_grad`. At the bead surface the film condition
#   $(1/\mathrm{Bi})\,dc/dx + c = C_b$ (outward normal, $x = r/R$) has the liquid as external unknown (`shapes_d`), so the matrix is constant.
#   An infinite film coefficient is the same line with $1/\mathrm{Bi} = 0$.
# - **Liquid:** `ConvFluxTVD` with the van Leer limiter, feed at the inlet and `{"outflow": True}` at the outlet. It is second order;
#   the change of $K_{m(app)}$ is a small difference of two large numbers and needs that.
# - **Solve:** `newton` with the exact Jacobian. The Michaelis-Menten term is the only nonlinear source.
# - **Crossings** (a film coefficient, a Sherwood number, a bypass fraction) come from `checks.find_roots` and must be single.
#
# A second route, `product`, is the exact integral of plug flow with a film and no bead interior. The fits of R3 use it with an
# infinite film coefficient or, for the film law, a finite one. Every row of the check table must agree within its tolerance first.

# %%
_m = M.BedAndBead(BED, M.FEEDS["GA"], 10, 4)
_lin = _m._linear(2.0, BED.film(2.0))
_y = np.linspace(1.0, 0.4, _m.layout.size).reshape(_m.layout.shape)
_jac = check_jacobian(lambda y: _m.residual(y, _lin), _y)
assert _jac["ok"]
B, TIMES = {}, {}
for name in M.STUDIES:
    _t = time.time()
    B.update(M.run(C0, DATA, (name,)))
    TIMES[name] = time.time() - _t
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(C0, B, DATA), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"Jacobian agrees with central differences: {_jac['ok']}")
print(f"{len(CHECK)} of {len(_tab)} check values reproduced within their tolerance (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")

# %% [markdown]
# ## Results
#
# ### The message

# %%
say(f"**Abdul Halim, Szita and Baganz (2013) ran two enzymes, one at a time, on beads in a packed microtube, and found that "
    f"the fitted Michaelis constant (the substrate concentration at half the maximum rate) of each falls when the flow is raised "
    f"from 2 to 30 µL/min: by about {B['printed_GA']:.0f} and {B['printed_ERY']:.0f} mM, read from their Fig. 8. They suggest a "
    f"liquid film around the beads, which a faster flow makes thinner, and call for further investigation. This page computes "
    f"that a film that lets through what the first enzyme converts raises the constant of the second, whose printed capacity "
    f"(maximum rate per tube volume) is {B['capacity_ratio']:.0f} times lower, by at most about {B['same_ERY_bound']:.0f} mM in "
    f"the same kind of bed. The slower reaction draws too little substrate through the film to lower the concentration behind it by much, "
    f"so one such film cannot explain both falls. Their size is uncertain, as each constant is fitted to only four points, "
    f"and their cause is not established.**")
say(f"**Where it holds.** The statement on one film for both enzymes assumes the same beads, tube and flow rates for both "
    f"enzymes, both enzymes over the same part of the tube, one substrate in each rate (behind the same film the 10 mM "
    f"methylbenzylamine could lower the second constant at low flow, against the trend of Fig. 8), a film coefficient for the second substrate of at least "
    f"{min(C0.film_ratios):.1f} times that of the first, and no film resistance at all at 30 µL/min, which favours the film most. "
    f"It needs no Sherwood number and no kinetics of the first enzyme. The statement for the first enzyme alone does depend on "
    f"a Sherwood number: a film gives it the change of Fig. 8 when Sh at 2 µL/min is as low as {B['sh_needed_GA'][0]:.3f} "
    f"(100 µm beads), {B['sh_needed_GA'][1]:.3f} (165 µm) or {B['sh_needed_GA'][2]:.2f} (165 µm and a diffusivity of 0.3e-9 m²/s); "
    f"the correlation gives {BED.sherwood(2.0):.2f} for the base bead. The second enzyme would need {B['sh_needed_ERY_min']:.4f} "
    f"to {B['sh_needed_ERY_max']:.4f}. These Sherwood numbers hold for an enzyme spread evenly along the tube: if it sat only "
    f"near the inlet, the same film would act on a faster local reaction and change the first constant more. The bound on the "
    f"second does not depend on this, as long as both occupy the same part of the tube, evenly over it: without the bead the outlet "
    f"depends on capacity and film coefficient only through $C\\tau$ and $k_f a\\,\\tau$ of the active part, and the conversion fixes "
    f"the lower limit of $k_f a\\,\\tau$, so a shorter part changes neither.")

# %% [markdown]
# ### R1. Film and bead with a textbook coefficient

# %%
say("| quantity | GA | ERY |\n|---|---|---|\n"
    + "".join(f"| {label} | {B[key.format('GA')]:{f}} | {B[key.format('ERY')]:{f}} |\n" for label, key, f in (
        ("Km of the enzyme plus film and bead, 2 µL/min, mM", "film_{}_low", ".3f"),
        ("the same at 30 µL/min, mM", "film_{}_high", ".3f"),
        ("change from 2 to 30 µL/min, base bed, mM", "film_{}_change", ".4f"),
        ("largest change in the scan, mM", "scan_{}_change_max", ".3f"),
        ("smallest change in the scan, mM", "scan_{}_change_min", ".5f"),
        ("largest excess over Km at 2 µL/min in the scan, mM", "scan_{}_excess_max", ".3f"),
        ("**change read from Fig. 8 (digitised), mM**", "printed_{}", ".1f"))))
_n = {s: len(B[f"scan_{s}"]) for s in M.SERIES}
_eta = min(r[2] for r in B["scan_GA"] + B["scan_ERY"])
say(f"The scan has {_n['GA']} beds for GA and {_n['ERY']} for ERY. The largest change of each enzyme is at the largest bead, the higher voidage, both low diffusivities and the "
    f"highest $K_m$ ({B['scan_GA'][int(np.argmax([r[0] for r in B['scan_GA']]))][-1]:.0f} and {B['scan_ERY'][int(np.argmax([r[0] for r in B['scan_ERY']]))][-1]:.0f} mM); for ERY it stays below 0.03 mM. "
    f"With the average bead of 105 µm that Fig. 1b prints, the GA change is {B['film_GA_change_105']:.3f} mM instead of {B['film_GA_change']:.3f} mM. "
    f"The first-order effectiveness factor of the bead is at least {_eta:.3f} in the scan.")
say(f"Two hand estimates give the same order of magnitude: at low concentration the film adds about $C/(k_f a)$ to $K_m$ and "
    f"the bead about $K_m\\phi^2/15$, together {B['hand_GA_excess']:.2f} mM for GA at 2 µL/min, where the model with the paper's fit "
    f"gives {B['film_GA_excess']:.2f} mM. The two are not the same quantity, because the paper's fit takes a slope over the feeds "
    f"and counts a film about twice: without a bead and in the limit of low feeds it returns $K_m\\,(1 + C/(k_f a K_m))^2$ (a short "
    f"expansion of the exact integral). Here the resolved bead confirms the size of an estimate; it is not needed for the verdict.")

# %% [markdown]
# ### R2. The same film for both enzymes
#
# This result uses no Sherwood correlation. The film coefficient is adjusted until the model gives GA the constant that Fig. 8
# shows at each flow rate, starting from the constant at 30 µL/min with no film resistance there. That film is then put around the beads of the ERY
# tube. The film coefficient of ERY may be smaller, because ERY diffuses more slowly: the ratio is taken as 1, as 0.75 to the power 2/3, and as 0.5.

# %%
_r = list(C0.film_ratios)
say("| flow, µL/min | film coefficient that gives GA its value, 1/s | " + " | ".join(f"ERY change, ratio {r:.3f}, mM" for r in _r)
    + " | ERY change in Fig. 8, mM |\n|---|---|---|---|---|---|\n"
    + "".join(f"| {M.FLOWS[i]:.0f} | {B['same_films'][i]:.5f} | " + " | ".join(f"{B['same_curves'][r][i]:.3f}" for r in _r)
              + f" | {DATA['fig8']['ERY'][i] - DATA['fig8']['ERY'][-1]:.1f} |\n" for i in range(4)))
say(f"At 2 µL/min the ERY change in Fig. 8 is {B['same_ERY_ratio']:.0f} times the largest of the three. The capacity makes the difference: with the "
    f"GA capacity in the ERY tube the same film would change the ERY constant by {B['same_ERY_ga_capacity']:.0f} mM (exact integral, ratio 0.825). Even at Sh = 0.01 a film changes the ERY "
    f"constant by at most {B['sh_change_ERY_max']:.1f} mM for the three beds of the table below.")
say(f"**With the printed capacity as true rate, this film gives GA its constant but not its outlets:** the paper's fit then returns "
    f"{B['film_capacity_returned']:.1f} mM/min instead of {C0.capacity_ga:.2f}. Matching both at 2 µL/min (a true capacity of "
    f"{B['matched_capacity']:.2f} mM/min and a film of {B['matched_film']:.5f} 1/s, exact integral without a bead) changes the three "
    f"ERY numbers to {B['matched_ERY_same']:.2f}, {B['matched_ERY_scaled']:.2f} and {B['matched_ERY_half']:.2f} mM.")
say(f"**A bound needs no kinetics.** The liquid loses $k_f a\\,(C_b - c_s) \\le k_f a\\,C_b$ per unit time, so a film passes at most "
    f"$1 - e^{{-k_f a\\tau}}$ of a feed. Of the 10 mM GA feed {100 * B['bound_conversion']:.0f} % is converted at 2 µL/min (Fig. 6a, "
    f"digitised), so $k_f a \\ge -\\ln(1-f)/\\tau$ = {B['bound_film']:.4f} 1/s. With the ERY film at {min(C0.film_ratios):.1f} times that, "
    f"the largest capacity of the five ERY lines ({B['bound_capacity']:.2f} mM/min), the 30 µL/min constant of Fig. 8 as the constant "
    f"without a film and the worst bead size and bead diffusivity of the scan, the ERY change is at most {B['same_ERY_bound']:.2f} mM.")
say(f"Another reading does not rescue one film. The transaminase tube held {B['protein_ratio']:.0f} times more protein (0.4 against "
    f"0.05 mg/mL, Fig. 6). A film that many times thicker than the one that gives GA its constant (ratio {C0.film_ratios[1]:.3f}) changes "
    f"the ERY constant by {B['same_ERY_thick']:.1f} mM, and one that many times thicker than the film of the bound (exact integral "
    f"without a bead) by {M.film_km_app('ERY', B['bound_capacity'], DATA['fig8']['ERY'][-1], min(C0.film_ratios) * B['bound_film'] / B['protein_ratio'], 2.0) - DATA['fig8']['ERY'][-1]:.0f} mM, "
    f"against {B['printed_ERY']:.0f} mM in Fig. 8.")
say("| bed | GA, Sh needed | GA change at Sh = 0.1, mM | at 0.01 | ERY, Sh needed | ERY change at Sh = 0.1, mM | at 0.01 |\n|---|---|---|---|---|---|---|\n"
    + "".join(f"| {n} | {B['sh_needed_GA'][i]:.3f} | {B['sh_change_GA_0.1'][i]:.1f} | {B['sh_change_GA_0.01'][i]:.0f} | {B['sh_needed_ERY'][i]:.5f} | "
              f"{B['sh_change_ERY_0.1'][i]:.2f} | {B['sh_change_ERY_0.01'][i]:.1f} |\n"
              for i, n in enumerate(("100 µm, base diffusivity", "165 µm, base diffusivity", "165 µm, 0.3e-9 m²/s"))))
say(f"**Channelling,** which the paper also names, is possible for the first enzyme: with $K_m$ = 40 mM a bypass of {100 * B['bypass_GA']:.0f} % of the flow gives GA the change "
    f"in Fig. 8, though not its shape ({', '.join(f'{v:.0f}' for v in B['bypass_GA_kapp'])} mM at the five flow rates). It is not a common cause: the same bypass gives ERY ($K_m$ = 46 mM) "
    f"{B['bypass_ERY_change']:.2f} mM, and the ERY change in Fig. 8 needs all but {100 * B['treated_ERY']:.1f} % of the flow to miss the enzyme.")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
_same = {s: B["same_free"][s] for s in M.SERIES}
_kt = {s: M.make_model(C0, M.make_bed(C0, s, km=DATA["fig8"][s][-1]), s) for s in M.SERIES}
for s, c, mk in (("GA", "C0", "o"), ("ERY", "C1", "s")):
    ax[0].plot(M.FLOWS, DATA["fig8"][s], mk, color=c, label=f"{s}, Fig. 8 (digitised)")
    ax[0].plot(M.FLOWS, [_kt[s].km_app(q) for q in M.FLOWS], ":", color=c, label=f"{s}, textbook film")
ax[0].plot(M.FLOWS, _same["GA"] + np.append(DATA["fig8"]["GA"][:-1] - DATA["fig8"]["GA"][-1], 0), "-", color="C0",
           label="GA, film adjusted to GA")
ax[0].plot(M.FLOWS, _same["ERY"] + np.append(B["same_curves"][_r[1]], 0), "-", color="C1", label="ERY, that same film")
ax[0].set(xlabel="flow rate, µL/min", ylabel="apparent Michaelis constant, mM", ylim=(0, 150), title="One film, two enzymes")
ax[0].legend(fontsize=8)
_tau, _p = M.residence_time(M.FLOWS), DATA["ERY"]["used"][:, 0]
_c = B["fits"]["ERY", "offset"]["constants"]
_g = np.linspace(0, 5.2, 50)
ax[1].plot(_tau, _p, "s", color="C1", label="300 mM ERY, Fig. 7b (digitised)")
ax[1].plot(_g, _c[2] + M.product(300.0, np.maximum(_g, 1e-9), _c[1], _c[0]), "k-", label="one Km, one capacity, product offset")
_c1 = B["fits"]["ERY", "one"]["constants"]
ax[1].plot(_g, M.product(300.0, np.maximum(_g, 1e-9), _c1[1], _c1[0]), "k--", label="one Km, one capacity")
ax[1].set(xlabel="residence time in the tube volume, min", ylabel="product, mM", xlim=(0, 5.2), ylim=(0, 0.75),
          title="Product does not extrapolate to zero")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### R3. The 40 points, described in other ways (a side result)
#
# These fits rest on digitised points and need no pymrm. First the paper's own fit, repeated on the points:

# %%
say("| flow, µL/min | GA: Km(app) ± 95 % half width, mM | Fig. 8 | C, mM/min | ERY: Km(app) ± 95 % half width, mM | Fig. 8 | C, mM/min |\n|---|---|---|---|---|---|---|\n"
    + "".join(f"| {q:.0f} | " + " | ".join(
        f"{B[f'lines_{s}'][i, 0]:.0f} ± {B[f'lines_{s}'][i, 2]:.0f} | {DATA['fig8'][s][i]:.0f} | {B[f'line_capacity_{s}'][i]:.{d}f}"
        for s, d in (("GA", 1), ("ERY", 3))) + " |\n" for i, q in enumerate(M.FLOWS)))
say(f"The repeated fit returns Fig. 8 to within {100 * B['refit_dev_GA']:.1f} % (GA) and {100 * B['refit_dev_ERY']:.1f} % (ERY). Each line has four points, and "
    f"the half widths run from {B['half_width_GA_min']:.0f} to {B['half_width_GA_max']:.0f} mM for GA and from {B['half_width_ERY_min']:.0f} to {B['half_width_ERY_max']:.0f} mM for ERY. "
    f"The paper calls $C$ nearly constant (p. 573); for ERY the capacity from the lines is {B['capacity_spread_ERY']:.1f} times larger at 30 than at "
    f"2 µL/min, where it rises at every step in flow; for GA that ratio is {B['capacity_end_ratio_GA']:.2f}, with no trend.")
say(f"From the two end lines alone (2 and 30 µL/min) the fall of the constant is {B['fall_GA']:.0f} ± {B['fall_GA_half']:.0f} mM for GA and "
    f"{B['fall_ERY']:.0f} ± {B['fall_ERY_half']:.0f} mM for ERY (95 %, each line with its own residual variance, Welch degrees of freedom): four points per "
    f"line do not resolve either. The 20 points of a series together do exclude one Km with one C in plug flow: that misses them by "
    f"{100 * B['GA_one_rms']:.1f} % (GA) and {100 * B['ERY_one_rms']:.1f} % (ERY), rms of the logarithm of the product, against {100 * B['GA_perflow_rms']:.1f} and "
    f"{100 * B['ERY_perflow_rms']:.1f} % with a Km per flow rate. They do not settle whether the constant, the capacity or both change: one Km with a capacity per flow rate misses them by "
    f"{100 * B['GA_capacity_perflow_rms']:.1f} and {100 * B['ERY_capacity_perflow_rms']:.1f} %, about as little.")
say(f"**The verdict on one film does not rest on the size of the falls.** With one Km, one C and any film coefficient at or above the bound of R2 at each "
    f"flow rate, the best fit still misses the 20 ERY points by {100 * B['ERY_bound_film_rms']:.1f} %.")
say(f"The product does not go to zero with the residence time. At 300 mM ERY at most {100 * B['conversion_300']:.2f} % of the ERY and "
    f"{100 * B['conversion_mba']:.1f} % of the methylbenzylamine is converted, so with a constant capacity the rate would be nearly the same at every flow rate; the mean rate $P/\\tau$ rises "
    f"{B['mean_rate_ratio']:.2f} times from 2 to 30 µL/min. The offset line in the figure is fitted to all 20 ERY points; at 300 mM and 2 µL/min it lies "
    f"{100 * (B['fits']['ERY', 'offset']['model'][0, 0] / DATA['ERY']['used'][0, 0] - 1):.0f} % above the point.")

# %%
LABEL = {"one": "one Km, one C", "perflow": "one Km per flow rate, one C (the paper's reading)", "perflow_capacity": "Km and C per flow rate",
         "film": "one Km, one C, film coefficient $aQ^n$", "capacity_perflow": "one Km, C per flow rate",
         "offset": "one Km, one C, constant product offset",
         "time": "one Km, one C, constant extra time", "capacity_flow": "one Km, C proportional to $Q^m$", "bypass": "one Km, one C, bypass"}
say("| description | constants | GA rms, % | GA AICc | ERY rms, % | ERY AICc |\n|---|---|---|---|---|---|\n"
    + "".join(f"| {LABEL[n]} | {B['fits']['GA', n]['constants'].size} | " + " | ".join(
        f"{100 * B[f'{s}_{n}_rms']:.1f} | {B[f'{s}_{n}_aicc']:.1f}" for s in M.SERIES) + " |\n" for n in M.MODELS))
say("The rms is that of the logarithm of the product over the 20 points of a series, with all constants refitted for each description. AICc is "
    "$n\\ln(\\mathrm{SSE}/n) + 2K + 2K(K+1)/(n-K-1)$ with $n$ = 20 and $K$ the number of constants plus one for the variance; lower is better, and differences of a few units mean little.")
_flat = ("offset", "time", "capacity_flow")
_d = {s: [B[f"{s}_{n}_aicc"] - B[f"{s}_perflow_aicc"] for n in _flat] for s in M.SERIES}
say(f"Three descriptions with a Michaelis constant that does not depend on flow (offset, extra time, capacity that rises with flow) have an AICc within {max(abs(v) for v in _d['GA']):.1f} of the paper's reading for GA, and "
    f"lower than it by {-max(_d['ERY']):.0f} to {-min(_d['ERY']):.0f} for ERY. For GA the offset and the paper's reading are not distinguished (difference {B['GA_aicc_difference']:.1f}). "
    f"At 30 µL/min the fitted offset would be {100 * B['offset_share_GA_min']:.0f} to {100 * B['offset_share_GA_max']:.0f} % of the measured GA product and "
    f"{100 * B['offset_share_ERY_min']:.0f} to {100 * B['offset_share_ERY_max']:.0f} % of the ERY product, and the fitted Michaelis constants are "
    f"{B['offset_km_GA']:.0f} and {B['offset_km_ERY']:.0f} mM, above every value of Fig. 8. The description fits; that does not make it likely. "
    f"The film law misses the ERY points by "
    f"{100 * B['ERY_film_rms']:.0f} %, {B['ERY_film_over_offset']:.1f} times the offset. **None of these is a cause**: they show what the points can and cannot tell apart. "
    f"With all points taken from Fig. 6 the difference between offset and paper is {B['GA_fig6_aicc_difference']:.1f} (GA) and {B['ERY_fig6_aicc_difference']:.1f} (ERY, the three hidden or half-covered markers of Fig. 6b taken from Fig. 7b); "
    f"from Fig. 7 it is {B['GA_fig7_aicc_difference']:.1f} and {B['ERY_fig7_aicc_difference']:.1f}.")
say("The paper's fit, applied to the offset description, which has one Km, returns a constant that falls with flow by itself:\n\n| flow, µL/min | "
    + " | ".join(f"{q:.0f}" for q in M.FLOWS) + " |\n|---|---|---|---|---|---|\n"
    + "".join(f"| {s}, offset description, mM | " + " | ".join(f"{v:.0f}" for v in B[f"{s}_offset_kapp"]) + f" |\n| {s}, Fig. 8, mM | "
              + " | ".join(f"{v:.0f}" for v in DATA["fig8"][s]) + " |\n" for s in M.SERIES)
    + f"\nThe computed falls are {B['GA_offset_fall_fraction']:.1f} and {B['ERY_offset_fall_fraction']:.1f} times those in Fig. 8. The Km of this description is itself not determined: "
      f"held at 100 or at 1000 mM, with the rest refitted, the rms is {100 * B['GA_offset_rms_km100']:.1f} or {100 * B['GA_offset_rms_km1000']:.1f} % for GA and "
      f"{100 * B['ERY_offset_rms_km100']:.1f} or {100 * B['ERY_offset_rms_km1000']:.1f} % for ERY.")

# %% [markdown]
# **The cause of the trend is not established.** Open are, among others: product already present in the samples or formed after the
# tube (the samples were quenched with 0.1 % trifluoroacetic acid, p. 570), reaction time outside the packed length, and a capacity that changes between runs. On the last, Fig. 3b shows the TAm tube at about 60 % of its
# productivity after 8 h at 1 µL/min, but the paper prints neither the order nor the duration of the kinetic runs. The paper reports a
# test for protein adsorption on an empty tube (p. 571), not a product blank.

# %% [markdown]
# ## Validation

# %%
say("**Grid.** Orders from three successive grids (self-convergence), GA at 2 µL/min; window 1.7 to 2.3 on both axes:\n\n"
    "| axis | bed | quantity | values, coarse to fine | orders |\n|---|---|---|---|---|\n"
    + "".join(f"| {axis} | {tag} | {name}, mM | {', '.join(f'{v:.4f}' for v in vals)} | {', '.join(f'{o:.3f}' for o in np.atleast_1d(orders))} |\n"
              for axis, rows in B["orders"].items() for tag, name, vals, orders in rows)
    + "\nAxial grids have 40 to 320 cells (8 in the bead), radial grids 8 to 32 cells (40 along the tube). \"Worst\" is the 165 µm bead with both low diffusivities and Km = 40 mM. Eight cells in the bead are enough.")
say(f"The page uses 160 by 8 cells. The change of $K_{{m(app)}}$ in the base bed is then {B['film_GA_change']:.4f} mM, against {B['change_extrapolated']:.4f} mM extrapolated in the axial grid ({100 * B['change_grid_error']:.1f} % apart). "
    f"Round-off is below 1e-6 of the last grid step (here {B['roundoff_share']:.0e}), measured with a companion solve at a Km that differs by 1e-12.")
say(f"**Against the exact integral.** With almost no resistance inside the bead (diffusivity 1e-6 m²/s) the model must give the exact film integral. The error orders on 20 to 160 cells run from "
    f"{B['order_exact_min']:.2f} to {B['order_exact_max']:.2f} (same window, now against the reference), and the extrapolated limit agrees to below 1e-5 relative (here {B['exact_limit_gap']:.0e}).")
say(f"**Second route for R2.** The exact integral without a bead needs a film coefficient within {100 * B['exact_gap_needed']:.2f} % of the model's and gives an ERY change within {100 * B['exact_gap_ERY']:.2f} % of it; the "
    f"difference includes the bead interior.")
say(f"**Check table.** Its film, fit and bead rows come from scripts without pymrm (a boundary-value solver for the bead, an integrator along the tube, separate least squares). The rows for Re, Sh and the like repeat closed formulas and guard the transcription only.")
say(f"**Identities (they hold by construction).** The substrate lost by the liquid equals the rate summed over the beads to below 1e-10 (here {B['balance']:.0e}). The paper's fit applied to plug flow without a film "
    f"returns the Km that was put in, at every flow rate, to below 1e-10 (here {B['identity_km']:.0e}): a flow-dependent constant measures a departure from that model, whatever its cause.")
say(f"**Digitised points.** Each point of Fig. 7 has two coordinates, and $P/(1-e^{{-x}})$ must return its own feed. The 40 points do so within 3 % (largest {100 * B['feed_dev']:.1f} %).")

# %% [markdown]
# ### Claims and break table
#
# The numbers that carry the statements above are registered here with their checks; the other table entries are printed by the same code. **All thresholds and windows were set with the values known**
# from planning calculations and first runs; they guard the page against change and are not blind tests. The break table injects one defect at a time.

# %%
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("scan_GA_change_max", "bound", dict(max=5.0, basis=CH, note="mM, a tenth of the 47.9 read from Fig. 8")),
    ("scan_ERY_change_max", "bound", dict(max=0.03, basis=CH, note="mM, as stated for the textbook film")),
    ("same_ERY_max", "bound", dict(max=5.0, basis=CH, note="mM, largest over the three film ratios")),
    ("same_ERY_ratio", "bound", dict(min=100.0, basis=CH, note="ERY change of Fig. 8 over the largest computed one")),
    ("same_ERY_bound", "bound", dict(max=5.0, basis=CH, note="mM, no kinetics of the first enzyme; DIGITISED conversion")),
    ("exact_gap_needed", "bound", dict(max=0.01, basis=CH, note="model against exact integral; includes the bead interior")),
    ("exact_gap_ERY", "bound", dict(max=0.01, basis=CH, note="the same for the ERY change")),
    ("ERY_film_over_offset", "bound", dict(min=2.0, basis=CH, note="DIGITISED points; rms ratio")),
    ("GA_aicc_not_worse", "bound", dict(max=0.0, basis=CH, note="DIGITISED points; AICc of offset minus per-flow Km")),
    ("ERY_aicc_not_worse", "bound", dict(max=0.0, basis=CH, note="the same")),
    ("GA_offset_step_min", "bound", dict(min=0.0, basis=CH, note="mM, smallest fall between flow rates")),
    ("ERY_offset_step_min", "bound", dict(min=0.0, basis=CH, note="the same")),
    ("GA_offset_fall_fraction", "bound", dict(min=0.5, basis=CH, note="fall over the fall in Fig. 8")),
    ("ERY_offset_fall_fraction", "bound", dict(min=0.5, basis=CH, note="the same")),
    ("mean_rate_rise", "bound", dict(min=2.0, basis=CH, note="DIGITISED points, 300 mM ERY")),
    ("feed_dev", "bound", dict(max=0.03, basis=CH, note="40 DIGITISED points of Fig. 7")),
    ("order_axial_min", "bound", dict(min=1.7, max=2.3, basis="theory", note="self-convergence")),
    ("order_axial_max", "bound", dict(min=1.7, max=2.3, basis="theory", note="self-convergence")),
    ("order_radial_min", "bound", dict(min=1.7, max=2.3, basis="theory", note="self-convergence")),
    ("order_radial_max", "bound", dict(min=1.7, max=2.3, basis="theory", note="self-convergence")),
    ("order_exact_min", "bound", dict(min=1.7, max=2.3, basis="theory", note="against the exact integral")),
    ("order_exact_max", "bound", dict(min=1.7, max=2.3, basis="theory", note="against the exact integral")),
    ("exact_limit_gap", "bound", dict(max=1e-5, basis=CH, note="extrapolated model against the exact integral")),
    ("change_grid_error", "bound", dict(max=0.01, basis=CH, note="change of Km(app), 160 cells against the limit")),
    ("roundoff_share", "bound", dict(max=1e-6, basis="tolerance", note="round-off over the last grid step")),
    ("balance", "bound", dict(max=1e-10, basis="identity", note="substrate lost against rate in the beads")),
    ("identity_km", "bound", dict(max=1e-10, basis="identity", note="the paper's fit on plug flow without a film")),
]
VALUES = {  # plain values: relative tolerance, names
    1e-4: ["printed_GA", "printed_ERY", "capacity_ratio", "film_GA_change", "scan_GA_max_value", "scan_ERY_max_value",
           "same_film_needed", "same_ERY_same", "same_ERY_scaled", "same_ERY_half", "same_ERY_ga_capacity", "same_ERY_thick",
           "bound_conversion", "bound_film", "film_capacity_returned", "matched_ERY_same",
           "matched_ERY_scaled", "matched_ERY_half", "sh_needed_GA_min", "sh_needed_GA_max", "sh_needed_ERY_min",
           "sh_needed_ERY_max", "sh_change_ERY_max", "bypass_GA", "treated_ERY", "bypass_ERY_change", "change_extrapolated",
           "conversion_300", "conversion_mba", "mean_rate_ratio"],
    1e-3: ["refit_dev_GA", "refit_dev_ERY", "half_width_GA_max", "half_width_ERY_max", 
           "capacity_spread_ERY", "capacity_end_ratio_GA", "fall_GA", "fall_GA_half", "fall_ERY", "fall_ERY_half",
           "GA_one_rms", "ERY_one_rms", "ERY_film_rms", "ERY_film_aicc",
           "ERY_bound_film_rms", "GA_capacity_perflow_rms", "ERY_capacity_perflow_rms"]
          + [f"{s}_{n}_{q}" for s in M.SERIES for n in ("perflow", "offset") for q in ("rms", "aicc")]
          + [f"{s}_{q}" for s in M.SERIES for q in ("offset", "offset_rms_km100", "offset_rms_km1000", "aicc_difference")]
          + [f"offset_{q}" for q in ("km_GA", "km_ERY", "share_GA_min", "share_GA_max", "share_ERY_min", "share_ERY_max")]
          + ["GA_fig7_aicc_difference", "ERY_fig6_aicc_difference"],
}
SPEC += [(n, "value", dict(rtol=r)) for r, names in VALUES.items() for n in names]


def derive(R):
    """Claim values from a result dictionary (some numbers are both a verdict and a value)."""
    D = dict(R)
    for a, b in (("scan_GA_max_value", "scan_GA_change_max"), ("scan_ERY_max_value", "scan_ERY_change_max"),
                 ("GA_aicc_not_worse", "GA_aicc_difference"), ("ERY_aicc_not_worse", "ERY_aicc_difference"), ("mean_rate_rise", "mean_rate_ratio")):
        if b in R:
            D[a] = R[b]
    if "same_ERY_half" in R:
        D["same_ERY_max"] = max(R["same_ERY_same"], R["same_ERY_scaled"], R["same_ERY_half"])
    return D


D0 = derive(B)
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(D0[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("bead diameters x 20", replace(C0, dp_factor=20.0), ("film", "scan")),
    ("bead diameters x 1.1 in the Sherwood table", replace(C0, dp_factor=1.1), ("sherwood",)),
    ("ERY tube given the GA capacity", replace(C0, capacity_ery=12.88), ("same_film", "bound", "sherwood")),
    ("GA capacity 14 instead of 12.88 mM/min", replace(C0, capacity_ga=14.0), ("same_film", "sherwood")),
    ("sensitivity: change of Fig. 8 taken from 5 instead of 2 uL/min", replace(C0, fig8_flow=5.0), ("same_film",)),
    ("exact route only: GA capacity 5 % high", replace(C0, exact_capacity_factor=1.05), ("same_film",)),
    ("triangles read at the middle of the bounding box", replace(C0, triangle_shift=1.0), ("points", "fits", "readings", "profile", "bound")),
    ("competing reading: all ERY and GA points from Fig. 6 where visible", replace(C0, reading="fig6"), ("points", "profile")),
    ("points replaced by those of the fitted film law", replace(C0, film_law_data=True), ("fits",)),
    ("product offset forced to zero", replace(C0, offset="zero"), ("fits",)),
    ("fitted offset subtracted before the mean rates", replace(C0, subtract_offset=True), ("points",)),
    ("Km 20 % high in the bypass estimate", replace(C0, bypass_km_factor=1.2), ("bypass",)),
    ("first-order upwind instead of van Leer", replace(C0, limiter="upwind"), ("orders",)),
    ("film condition on the last bead cell instead of the surface", replace(C0, cell_film=True), ("orders",)),
    ("balance only: all shells of the bead weighed alike", replace(C0, flat_weights=True), ("orders",)),
    ("plug-flow identity with a film of 1 1/s", replace(C0, identity_film=1.0), ("orders",)),
    ("round-off companion with Km 1 % high", replace(C0, companion=1e-2), ("orders",)),
]
claims.define_rows([r for r, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, DATA, only))
    BREAK += [(row, name, Db[name], claims.breaks(row, name, float(Db[name]))) for name, _, _ in SPEC if name in Db]
TIMES["break table"] = time.time() - _t
SHOW = {n for n, k, _ in SPEC if k == "bound"}
print(f"{'injected defect or competing reading':<68} {'failed':>6}  examples (claim: value with the defect)")
for r, _, _ in ROWS:
    hit = sorted(((m, x) for q, m, x, c in BREAK if q == r and c), key=lambda h: h[0] not in SHOW)
    print(f"{r:<68} {len(hit):6d}  " + "; ".join(f"{m}: {x:.3g}" if abs(x) > 1e-10 else f"{m}: below 1e-10" for m, x in hit[:3]))
_open = sorted(set(claims.metrics) - {m for _, m, _, c in BREAK if c})
print(f"\n{len(ROWS)} rows; claims that no row fails: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That there is no film around the beads. That a product offset, an extra reaction time or a changing
# capacity is the cause. That the paper is mistaken: it writes that a film can explain the trend, calls it possible
# in its conclusion, and asks for further investigation. Anything about beds
# with other beads or enzymes than the scanned ones.

# %% [markdown]
# ## What pymrm adds
#
# Different amounts for the three results. For R1 the resolved bead confirms an estimate that two hand criteria give. For R2 the model
# supplies what the criteria do not: the constant that the paper's fit returns when film and reaction compete along the tube; the
# exact integral without a bead gives nearly the same. R3 needs no pymrm: it is NumPy and SciPy.
#
# pymrm supplies the coupled bed-and-bead system in one Newton solve, the second-order convective flux with its exact
# Jacobian, and the root and order checks.

# %% [markdown]
# ## Reuse
#
# - **Before reading a flow-dependent $K_{m(app)}$ as a film, compute the change that the same film gives another reaction in the
#   same bed.** Find the film coefficient from the first reaction with `one_root` and `film_km_app` (or `BedAndBead` when the bead interior
#   counts; for your own feeds pass `feeds=` to `film_km_app`, which then does not read the series name). Take the constant and the capacity
#   (the intercept of `lilly_hornby` divided by `residence_time`) from the line at the highest flow rate, where the film counts least; the film coefficient then comes out too high if a film is still felt there, but
#   the change it predicts for the second reaction stays close. Then apply the film to the second. If the second reaction shows a much larger change, also beyond the uncertainty of its fits, one film is not the common cause.
# - **Plot product against residence time, look whether it goes through zero, and measure a blank.** Do this at low conversion: at higher
#   conversion the curve bends and a straight line through the first points misses zero without any offset. If the blank is the same in every sample,
#   subtract it before the fit.
# - **Another bed:** set `Bed(capacity, km, dp, eps, diff, diff_bead, nu)` and the feeds; `BedAndBead(bed, feeds).km_app(flow, film)` returns the
#   constant that the paper's fit would give. The tube size and flow units are module constants of `model.py`.
# - **Related pages:** `J4.6` (Michaelis-Menten kinetics and what rate data can decide), `A3.4` (the Sherwood correlation), `B1.4` (the criterion for
#   the bead interior), `D1.4` (on page `D1.1`: a fixed bed
#   whose particles enter through an effectiveness factor).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

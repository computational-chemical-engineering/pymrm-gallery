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
# title: "Steric mass-action ion exchange: the salt that each displaced protein sees"
# description: "Brooks and Cramer (1992) give the steric mass-action isotherm for protein ion exchange and a closed form for the developed displacement train, with the salt that the displacer sets free. The page recomputes the train, shows what taking the carrier salt instead would cost, develops the same train with a transient column without mass-transfer resistance and sets the measured train that the paper reprints against it."
# categories: [sec:J, struct:S4, struct:S5, struct:S10, tier:T1, data:tier4]
# date: 2026-12-24
# ---
#
# # Steric mass-action ion exchange: the salt that each displaced protein sees
#
# **Catalog ID:** `J1.19` · **Structures:** `S4`, `S5`, `S10` · **Tier:** T1
#
# In displacement chromatography a strongly bound displacer pushes the proteins of a feed out of a column as a train of
# adjacent pure zones. On an ion exchanger each bound molecule sets salt free, and the salt in turn weakens the binding of
# the proteins. Brooks and Cramer (1992) describe this with the steric mass-action (SMA) isotherm. This page recomputes
# their train, solves a transient column with the same isotherm, and compares the train with the two figures of the paper
# that show it: a simulation (Fig. 4) and an experiment (Fig. 6).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.26.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.19-sma-ion-exchange-displacement"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, compute_boundary_values, newton and
# checks.find_roots; here checks.check_jacobian. numpy and scipy: the per-cell isotherm solve.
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
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# The usual construction of a displacement train takes the isotherm of each protein and draws a line from the origin to
# the point of the displacer: the crossings give the concentrations of the zones (p. 1973). On an ion exchanger this needs the
# salt concentration in each zone, because the isotherms depend on it. The displacer releases salt that travels ahead of
# it, so the proteins do not see the salt of the carrier. The paper states both the effect and the warning:
# "neglecting the altered salt *microenvironment* in the isotachic zones would produce erroneous results" (p. 1976).
#
# The paper treats the developed train only. It "gives no insight into the transient behavior of these systems", and "a model
# incorporating the effects of mass transfer ... will be the subject of a future article" (p. 1977). The column of this page
# has no mass transfer and no dispersion, so it is not that model.

# %% [markdown]
# ## The published model
#
# **Isotherm (Eqs. 5, 6, 10, 11).** A protein $i$ binds to $\nu_i$ sites and shields $\sigma_i$ more. With salt as
# component 1, exchangeable bound salt $\bar Q_1$ and bed capacity $\Lambda$:
#
# $$\frac{Q_i}{C_i} = K_{1i}\left(\frac{\bar Q_1}{C_1}\right)^{\nu_i}, \qquad
#   \Lambda = \bar Q_1 + \sum_i(\nu_i+\sigma_i)\,Q_i .$$
#
# **Developed train.** All zones move with the displacer, so $Q_i^*/C_i^* = \delta$ (Eq. 31). The displacer at its feed
# concentration $C_{f_d}$ and the carrier salt $C_1^0$ fixes $\delta$ (Eq. 30). Then, for each protein zone (Eqs. 39 to 42):
#
# $$(C_1)_i^* = C_1^0 + \nu_d C_{f_d} - \nu_i C_i^*
#   = \frac{\Lambda - (C_1^0+\nu_d C_{f_d})\,\delta\,(1+\sigma_i/\nu_i)}{(\delta/K_{1i})^{1/\nu_i} - \delta\,(1+\sigma_i/\nu_i)},$$
#
# $$C_i^* = \frac{\Lambda - (C_1)_i^*(\delta/K_{1i})^{1/\nu_i}}{(\nu_i+\sigma_i)\,\delta}, \qquad
#   V_i^* = V_f\,\frac{C_{f_i}}{C_i^*}.$$
#
# A protein zone holds more salt than the carrier only when $\nu_i C_i^* < \nu_d C_{f_d}$ (Eq. 39), as both zones do here.
# The salt rises by $\sum\nu_i C_{f_i}$ at the feed front (Eq. 33) and by $\nu_d C_{f_d}$ at the displacer salt front
# (Eq. 34). Protein A runs ahead of B when $(K_{1A}/\delta)^{1/\nu_A} < (K_{1B}/\delta)^{1/\nu_B}$ (Eq. 48).
#
# Two readings of the print. Eqs. 32, 40 and 41 contain a capital $\Delta$ that is the $\delta$ of Eq. 31: Eq. 32 is said to
# follow from Eqs. 6 and 31, and does so only with $\Delta = \delta$. The exponent of Eq. 13 is printed $\nu_a - 1$ where the
# index is $i$; Eqs. 14a to 14c have $\nu_2 - 1$ and $\nu_3 - 1$. Neither changes a result.
#
# **The column (this page).** Local equilibrium, constant flow, no dispersion term, position $\xi = z/L$ and delivered
# volume $\tau = V/V_0$ in dead volumes:
#
# $$\frac{\partial}{\partial\tau}\left(C_i + \beta Q_i\right) + \frac{\partial C_i}{\partial\xi} = 0, \qquad \beta = \frac{1-\epsilon_T}{\epsilon_T}.$$
#
# The bed starts clean at the carrier salt; the inlet carries the feed until $V_f$ and the displacer after it.
#
# | symbol | meaning | code |
# |---|---|---|
# | $C_i$, $Q_i$ | dissolved (per mobile phase) and bound (per stationary phase), mM | `C`, `Q` |
# | $\nu$, $\sigma$, $K$ | characteristic charge, steric factor, equilibrium constant | `nu`, `sigma`, `K` |
# | $\Lambda$ | bed capacity, mM | `Lam` |
# | $\delta$ | slope of the displacer operating line | `delta` |
# | $V_0$, $V_f$ | dead volume, feed volume, mL | `V0`, `Vf` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** the isotherm parameters of the three solutes and the bed capacity in the caption of Fig. 4, attributed there
# to Gadam et al. (1992); the carrier, displacer and feed concentrations, the feed volume and the column size in the caption
# of Fig. 6, which is the experiment (both p. 1976). The text gives 75 mM as the carrier of the simulation too (p. 1976).
# That Fig. 4 was simulated for the column of Fig. 6 is an assumption here.
#
# **Not printed:** the feed, dead volume and phase ratio behind Fig. 4 (searched: text, captions, notation, both
# appendices). The closed form for the zones needs neither $V_0$ nor $\beta$; the column needs both. The page takes
# $V_0 = 1.217$ mL, the first salt rise of Fig. 4 in `data/brooks-cramer-1992-fig4.csv` (reading error 0.01 mL), and
# $\beta = (V_{col}-V_0)/V_0$ with the printed column size. That this rise sits at $V_0$ is the paper's own reading of its
# Fig. 3 (p. 1974). So the column has one input that is not printed; it is varied from 1.19 to 1.29 mL below.
#
# **CHOSEN:** first-order upwind and explicit Euler at a Courant number of 0.5, grids of 100, 200 and 400 cells, and the
# thresholds in the claims. The thresholds were set with planning values known.
#
# **Assumptions:** ideal solutions, constant $K$, $\nu$ and $\sigma$, no co-ion effect (the paper's, p. 1970); in the column also
# local equilibrium and plug flow. The smoothing of the fronts is numerical only.

# %%
C0 = M.Config()
print("solute                     nu     sigma   K")
for name, a, b, k in zip(("alpha-chymotrypsinogen", "cytochrome-c", "40 kd DEAE-dextran"), C0.nu, C0.sigma, C0.K):
    print(f"{name:<24} {a:5g} {b:7g}   {k:.3g}")
print(f"bed capacity {C0.Lam:g} mM; carrier {C0.C10:g} mM salt; displacer {C0.Cd:g} mM; feed {C0.Vf:g} mL with "
      f"{C0.feed[0]:g} and {C0.feed[1]:g} mM")
print(f"column volume {C0.Vcol:.4f} mL; dead volume {C0.V0:g} mL (DIGITISED); phase ratio {C0.phase_ratio:.4f}")

# %% [markdown]
# ## The data
#
# Two figures of the paper, both on p. 1976, digitised by the page with the rotation of the scan removed (tier 4).
# **Fig. 4 is a simulation by the authors, not a measurement.** It was made with the paper's "ideal SMA displacement model"
# (p. 1976), the closed form used here, so its agreement tests this page's reading of the paper and not the model. **Fig. 6 is the measurement** of Jayaraman et al. (1992),
# read second hand from its reproduction in this paper: one value per 0.1 mL fraction. The check values
# are computed by a script that is not the page.

# %%
F4, F6 = "brooks-cramer-1992-fig4.csv", "jayaraman-1992-in-brooks-cramer-fig6.csv"
DATA = {"fig4": load_data(F4, page=PAGE), "fig6": load_data(F6, page=PAGE)}
for f in (F4, F6, "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "rows per figure")

# %% [markdown]
# ## PyMRM implementation
#
# - **Operators:** `construct_convflux_upwind` and `construct_div` on the shape `(n, 4)`, built once. The inlet value passes
#   through `shapes_d`; the outlet is `{"outflow": True}` and is read with `compute_boundary_values`.
# - **Isotherm in each cell:** the march carries $w_i = C_i + \beta Q_i$. With $r = \bar Q_1/C_1$, one scalar equation,
#   the salt balance, gives $\ln r$ and with it all concentrations. A bracketed Newton iteration (NumPy) solves it for all cells at once.
# - **Overflow:** $K r^{\nu}$ of the displacer ($\nu = 64$) overflows. The bound fraction is computed as a logistic function
#   of $\ln K + \nu\ln r + \ln\beta$ instead, which stays between 0 and 1 without clipping.
# - **Feed amount:** the switch from feed to displacer falls inside a time step; that step gets a weighted inlet, so
#   the fed amount is exact.
# - **`newton`** solves Eqs. 10, 11, 31 and 39 together, a second route to the closed form that uses neither Eq. 40 nor
#   Eq. 41. `find_roots` solves Eq. 30.

# %%
B = {}
TIMES = {}
for name in M.STUDIES:
    _t = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _t
CF, RB = M.closed_form(C0), M.route_b(C0)
JAC = check_jacobian(RB["fun"], RB["y0"])
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(C0, B["trains"][200]), page=PAGE)
print(f"{len(CHECK)} of {len(load_data('check_values.csv', page=PAGE))} check values reproduced, each within its tolerance")
print(f"Jacobian of the second route agrees with finite differences: {JAC['ok']}")
print(f"largest number of iterations of the per-cell solve: {B['iterations']} (it stops with an error at {M.SMAColumn.MAX_ITER})")

# %% [markdown]
# Of the check rows, the closed-form rows come from a script that shares no code with the page. The last five rows are arithmetic and guard
# the transcription. The two rows for the middle of a zone hold closed-form values, which the column must meet.

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**In displacement chromatography a strongly bound displacer drives the feed proteins out of an ion-exchange column "
    "as a row of adjacent pure zones, and each displacer molecule that binds sets salt free, so in the paper's case the proteins travel in more "
    "salt than the carrier holds. Brooks and Cramer (1992) give that salt, and the concentration of each zone, in closed form. "
    "At their Fig. 4 parameters, with a <<s:g>> mM carrier and <<d:g>> mM displacer, the salt is <<a:.0f>> mM around "
    "alpha-chymotrypsinogen and <<b:.0f>> mM around cytochrome-c, as they print. Taking the zone concentrations at the salt "
    "of the carrier instead, as if no salt were set free, puts them <<x:.0f>> % and <<y:.0f>> % too high. A transient column "
    "model with the same isotherm and no mass-transfer resistance develops the same train from a clean bed.**\n\n"
    "The effect and the warning are the paper's (p. 1976); the two percentages and the transient for this case are this page's.",
    a=B["c1_salt_chy"], b=B["c1_salt_cyt"], x=B["c3_excess_chy"], y=B["c3_excess_cyt"], s=C0.C10, d=C0.Cd)

# %% [markdown]
# ### R1. The developed train

# %%
say("| zone | salt, mM | printed (p. 1976) | plateau, mM | width at the Fig. 6 feed, mL |\n|---|---|---|---|---|\n"
    "| alpha-chymotrypsinogen | <<a:.3f>> | 120 | <<c:.4f>> | <<e:.4f>> |\n"
    "| cytochrome-c | <<b:.3f>> | 116 | <<d:.4f>> | <<f:.4f>> |\n\n"
    "The operating line has the slope $\\delta$ = <<g:.4f>>. Both salts round to the printed integers. For the first this is close: "
    "it lies <<m:.3f>> mM above the edge at 119.5. Moving every isotherm parameter and the bed capacity by half a unit of its last printed digit "
    "gives <<l1:.1f>> to <<h1:.1f>> mM and <<l2:.1f>> to <<h2:.1f>> mM, so the printed digits fix these salts to about a unit, not better.\n\n"
    "The paper also lists that \"The concentration of the displaced proteins exceeds the concentration of the displacer\" (p. 1976). "
    "At these plateaus that holds for cytochrome-c; alpha-chymotrypsinogen is at <<c:.3f>> mM against <<cd:.2f>> mM of displacer.",
    a=B["c1_salt_chy"], b=B["c1_salt_cyt"], c=B["c1_C_chy"], d=B["c1_C_cyt"], e=CF["width"][0], f=CF["width"][1],
    g=B["c1_delta"], m=B["c1_salt_chy"] - 119.5, l1=B["c1_low_chy"], h1=B["c1_high_chy"], l2=B["c1_low_cyt"],
    h2=B["c1_high_cyt"], cd=C0.Cd)
say("**Order.** Eq. 48 puts alpha-chymotrypsinogen first (left side over right side <<r:.3f>>, below 1), as Fig. 4 draws. By Eq. 49 the order "
    "would reverse at $\\delta$ = <<d:.5f>>, a slope <<q:.0f>> times smaller. The steric factors do not occur in Eqs. 47 to 49, "
    "as the paper says (pp. 1975-1976).", r=B["c7_order_ratio"], d=B["c7_delta_ab"], q=B["c7_reversal"])

# %% [markdown]
# ### R2. What the released salt is worth
#
# Fig. 5a of the paper draws the isotherms at the carrier salt together with the operating line, and Fig. 5b at the salt of the
# zones. The comparison below is the construction of Fig. 5a: the same line, the same proteins, only the salt kept at 75 mM.

# %%
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
cc = np.linspace(0.004, 1.9, 120)
FZ = M.frozen_salt(C0, CF["delta"])
for i, (nm, col) in enumerate((("alpha-chymotrypsinogen", "C0"), ("cytochrome-c", "C1"), ("displacer", "C2"))):
    for k, s in enumerate((C0.C10, [*CF["salt"], C0.C10][i])):
        ax[k].plot(cc, [M.isotherm(c, s, i, C0) for c in cc], color=col, label=f"{nm}, {s:.0f} mM")
for k, x in enumerate((FZ, CF["C"])):
    ax[k].plot(cc, CF["delta"] * cc, "k--", lw=1, label="operating line")
    ax[k].plot(x, CF["delta"] * x, "ko", ms=5)
    ax[k].axvline(1.4, color="0.6", ls=":", lw=1)
    ax[k].set(xlabel="dissolved, mM", ylim=(0, 7.5), title=("salt left at the carrier value", "salt of each zone")[k])
    ax[k].legend(fontsize=8, loc="lower right")
ax[0].set_ylabel("bound, mM")
plt.show()
say("With the salt left at 75 mM the crossings (dots) move to <<a:.3f>> and <<b:.3f>> mM, <<x:.1f>> % and <<y:.1f>> % above the "
    "plateaus of R1. Both lie beyond 1.4 mM, the end of the concentration axis of Fig. 5a (dotted line), so the paper's figure "
    "does not show them.", a=FZ[0], b=FZ[1], x=B["c3_excess_chy"], y=B["c3_excess_cyt"])
say("Moving the printed isotherm parameters and the bed capacity by half a unit of their last printed digit, as in R1, the "
    "excesses run from <<a:.0f>> to <<b:.0f>> % for alpha-chymotrypsinogen and from <<c:.0f>> to <<d:.0f>> % for cytochrome-c. "
    "This is the effect of rounding only, not of the measuring error of the parameters.",
    a=B["c3_low_chy"], b=B["c3_high_chy"], c=B["c3_low_cyt"], d=B["c3_high_cyt"])

# %% [markdown]
# ### R3. The simulated train of Fig. 4 and its feed

# %%
T4 = DATA["fig4"].set_index("name")
LAB = dict(salt_carrier="salt, carrier", salt_ahead="salt ahead of the train", salt_chy="salt, alpha-chymotrypsinogen zone",
           salt_cyt="salt, cytochrome-c zone", salt_behind="salt behind the displacer front", C_chy="plateau, alpha-chymotrypsinogen",
           C_cyt="plateau, cytochrome-c", C_displacer="plateau, displacer")
say("| level | read, mM | closed form, mM | gap / reading error |\n|---|---|---|---|\n"
    + "\n".join(f"| {LAB[k]} | {T4.value[k]:.5g} ± {T4.error[k]:g} | {m:.5g} | {B['fig4_score'][k]:.2f} |" for k, m in B["fig4_model"].items())
    + "\n\nAll of these <<n:d>> levels, none of which depends on the feed, agree within the reading error (<<t:d>> of <<n:d>>; largest <<w:.2f>> of it).",
    n=len(B["fig4_model"]), t=B["c4_inside"], w=B["c4_worst"])
say("The zone widths do depend on the feed, and the caption of Fig. 4 does not give one. With the feed of Fig. 6 (0.74 and 0.88 mM) Eq. 42 gives "
    "<<a:.3f>> and <<b:.3f>> mL; the figure shows <<c:.3f>> and <<d:.3f>> mL (± <<e:.3f>> mL). Solved for the feed at 0.9 mL, the two "
    "widths give **<<f:.2f>> and <<g:.2f>> mM** (± <<m:.2f>> and ± <<n:.2f>> mM from the reading error of the widths). The salt level between the feed front and the displacer salt front is a third, "
    "weak reading: that feed gives <<h:.2f>> mM, the feed of Fig. 6 <<i:.2f>> mM, and the figure reads <<j:.2f>> ± <<k:.2f>> mM. The "
    "three readings are consistent with one feed of about <<f:.2f>> and <<g:.2f>> mM; the paper does not print the feed of this simulation. "
    "The widths fix the fed amounts only; the volume of 0.9 mL is supported by the distance between the two salt rises, <<l:.2f>> mL.",
    a=CF["width"][0], b=CF["width"][1], c=B["c4_width_chy"], d=B["c4_width_cyt"], e=B["fig4_ew"], f=B["c4_feed_chy"],
    g=B["c4_feed_cyt"], m=B["c4_feed_err_chy"],
    n=B["c4_feed_err_cyt"], h=B["c4_level_onefeed"], i=B["c4_level_fig6"], j=T4.value["salt_feed"], k=T4.error["salt_feed"],
    l=T4.value["V_salt_displacer"] - T4.value["V_salt_feed"])
say("**Position of the train.** With the printed column size and the dead volume above, Eq. 19 lets the displacer appear at "
    "<<a:.2f>> mL. In Fig. 4 it appears at <<b:.2f>> mL, <<c:.2f>> mL sooner. At the same dead volume Fig. 4 by itself "
    "corresponds to a phase ratio of <<d:.3f>> instead of <<e:.3f>>. The cause is not established. The levels and widths above do not contain the phase ratio; the column is also run with "
    "the value from Fig. 4 (R5).",
    a=B["c4_front"], b=T4.value["V_cyt_displacer"], c=B["c4_front_gap"], d=B["c4_beta"], e=B["c4_beta_col"])

# %% [markdown]
# ### R4. The measured train of Fig. 6

# %%
q6 = B["fig6"]
L6 = {k: LAB[k] for k in q6}
say("| level | fractions | measured mean (range), mM | closed form, mM | difference |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {L6[k]} | {v['n']} | {v['mean']:.4g} ({v['lo']:.4g} to {v['hi']:.4g}) | {v['model']:.5g} | "
                + (f"{v['gap']:+.1f} mM |" if k.startswith("salt") else f"{v['pct']:+.0f} % |") for k, v in q6.items()))
say("The paper calls the experiment \"in excellent agreement with the predictions of the model\" (p. 1976). In numbers: the salt ahead of the train and "
    "around alpha-chymotrypsinogen agrees within the reading error of 0.56 mM. The salt around cytochrome-c is <<a:.1f>> mM lower and behind the displacer "
    "front <<b:.1f>> mM higher than the closed form. The two protein plateaus are <<c:.0f>> % lower and <<d:.0f>> % higher, and the displacer, "
    "which rises from <<g:.2f>> to <<h:.2f>> mM over the record, is on average <<e:.0f>> % below its feed. The page gives no cause for these differences, and the paper prints "
    "no measurement error. The means leave out the fractions starting at 3.9 and 4.5 mL, which hold two solutes in comparable amounts.",
    a=-B["c5_salt_cyt"], b=B["c5_salt_behind"], c=-B["c5_C_chy"], d=B["c5_C_cyt"], e=-B["c5_C_displacer"], g=q6["C_displacer"]["lo"], h=q6["C_displacer"]["hi"])
say("**Amounts.** The bars add up to <<a:.0f>> % of the alpha-chymotrypsinogen and <<b:.0f>> % of the cytochrome-c in the printed feed. "
    "Spread over 0.9 mL, these amounts are <<c:.2f>> and <<d:.2f>> mM, close to the <<e:.2f>> and <<f:.2f>> mM that the widths of Fig. 4 "
    "give (R3). Whether the authors used the eluted amounts in the simulation is not stated. The bar marked \"Impurity\" is left out.",
    a=B["c5_recovered_chy"], b=B["c5_recovered_cyt"], c=B["c5_feed_chy"], d=B["c5_feed_cyt"], e=B["c4_feed_chy"], f=B["c4_feed_cyt"])

# %%
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
t6 = DATA["fig6"]
COL = ("C0", "C1", "C2")


def steps(widths, end):
    """Edges of the closed-form zones for a displacer front at ``end``."""
    return [end - widths.sum(), end - widths[1], end]


for ax, end, widths, feed_level in ((axs[0], T4.value["V_cyt_displacer"], np.array([B["c4_width_chy"], B["c4_width_cyt"]]), B["c4_level_onefeed"]),
                                    (axs[1], B["c5_front"], CF["width"], B["c4_level_fig6"])):
    e = steps(widths, end)
    ax2 = ax.twinx()
    for (a, b, h), c in zip(((e[0], e[1], CF["C"][0]), (e[1], e[2], CF["C"][1]), (e[2], 5.5, C0.Cd)), COL):
        ax.plot([a, a, b, b], [0, h, h, 0], "--", color=c, lw=1.2)
    v = [1, T4.value["V_salt_feed"], T4.value["V_salt_displacer"], *e, 5.5]
    ax2.stairs([C0.C10, feed_level, CF["salt_ahead"], *CF["salt"], C0.C10], v, color="0.4", ls="--", baseline=None, lw=1.2)
    ax2.set(ylim=(0, 150))
    ax2.grid(False)
    ax.set(xlabel="elution volume, mL", ylim=(0, 1.6), xlim=(1, 5.5))
    if ax is axs[0]:
        for x, k, c in ((3.65, "C_chy", "C0"), (4.29, "C_cyt", "C1"), (5.05, "C_displacer", "C2")):
            ax.plot(x, T4.value[k], "o", color=c, mfc="none", label=LAB[k][9:])
        for x, k in ((1.1, "salt_carrier"), (1.7, "salt_feed"), (2.7, "salt_ahead"), (3.65, "salt_chy"), (4.29, "salt_cyt"), (5.05, "salt_behind")):
            ax2.plot(x, T4.value[k], "s", color="0.3", mfc="none", label="salt (right axis)" if k == "salt_carrier" else None)
    else:
        mid = t6.V_start + 0.05
        for k, c in zip(("chy", "cyt", "displacer"), COL):
            ax.bar(mid, t6[k], width=0.1, color=c, alpha=0.35)
        ax2.plot(mid, t6.salt, "s", ms=3, color="0.3")
        ax2.set_ylabel("salt, mM")
axs[0].set(ylabel="protein or displacer, mM", title="Fig. 4 (simulation), read; dashed: closed form")
axs[1].set_title("Fig. 6 (experiment), fractions; dashed: closed form")
axs[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.5))
plt.tight_layout()
plt.show()

# %% [markdown]
# In both panels the heights are those of the closed form, the displacer front is placed where the figure has it, and the two salt steps
# ahead of the train are placed where Fig. 4 has them. The widths in the left panel are those read from Fig. 4, so they test nothing there;
# in the right panel they are those of the closed form for the feed printed with Fig. 6.

# %% [markdown]
# ### R5. The column: from a clean bed to the train

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
for (n, r), ls in zip(B["runs"].items(), (":", "--", "-")):
    x = (np.arange(n) + 0.5) / n
    for v, c in zip(M.STATIONS, ("C3", "C4", "C5")):
        axs[0].plot(x, r["profiles"][v][:, 1], ls, color=c, lw=1.2, label=f"{v:g} mL" if ls == "-" else None)
    axs[1].plot(x, r["peak"][:, 1], ls, color="C0", label=f"{n} cells")
r = B["runs"][C0.grids[-1]]
for i, (nm, c) in enumerate(zip(("alpha-chymotrypsinogen", "cytochrome-c", "displacer"), COL)):
    axs[2].plot(r["V"], r["out"][:, i + 1], color=c, label=nm)
for a in axs[:2]:
    a.axhline(CF["C"][0], color="k", lw=0.8, ls="-.")
for h in (*CF["C"], C0.Cd):
    axs[2].axhline(h, color="k", lw=0.8, ls="-.")
axs[0].set(xlabel="position in the column", ylabel="alpha-chymotrypsinogen, mM", title="Profiles at three volumes, three grids")
axs[1].set(xlabel="position in the column", title="Largest value over time", ylim=(0, None))
axs[2].set(xlabel="elution volume, mL", title=f"Outlet, {C0.grids[-1]} cells", xlim=(3, None))
for a in axs:
    a.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %%
say("| cells | plateau gap, alpha-chymotrypsinogen | plateau gap, cytochrome-c | salt gap, first zone | salt gap, second zone |\n|---|---|---|---|---|\n"
    + "\n".join(f"| {n} | {B['gaps'][n][0]:.1e} | {B['gaps'][n][1]:.1e} | {B['salt_gaps'][n][0]:.1e} | {B['salt_gaps'][n][1]:.1e} |" for n in C0.grids)
    + "\n\nThe table gives the relative gap between the middle of each zone at the outlet and the closed form. The planned window was "
    "$10^{-5}$ on the finest grid. Both salts and the alpha-chymotrypsinogen plateau meet it; **the cytochrome-c plateau misses it** "
    "(<<a:.1e>>), and its gap does not fall between 200 and 400 cells. At 200 cells, a fifth of the time step brings the larger of the two plateau gaps "
    "from <<c:.1e>> to <<b:.1e>>; the grid of <<n:d>> cells was not run with the smaller step. No order of convergence is claimed.",
    a=B["c6_gap_cyt"], b=B["c6_gap_small_step"], c=max(B["gaps"][200]), n=C0.grids[-1])
say("**What converges and what does not.** The middle of each zone at the outlet is within $10^{-4}$ of the closed form on 200 and 400 cells; "
    "on <<m:d>> cells the alpha-chymotrypsinogen plateau is <<q:.1e>> away from it. The heights at the edges of the zones "
    "and of the transient peaks do not settle on these grids. At the rear edge of its zone, next to the displacer front, cytochrome-c stands <<t:.0f>> % above its plateau at <<n:d>> cells and "
    "<<u:.0f>> % at <<m:d>> cells; refining makes this peak <<w:.1f>> times narrower and changes its height by <<h:.1f>> %. Inside the bed alpha-chymotrypsinogen passes through a peak: at 0.3 of the length its largest "
    "value is at least <<p:.1f>> times its plateau on each grid, and it still grows by a factor <<g:.2f>> from the coarsest to the finest grid, so no height is given.",
    t=100 * (B["c6_edge_top"] - 1), u=100 * (B["c6_edge_top_coarse"] - 1), q=B["c6_gap_coarse"],
    h=100 * abs(B["c6_edge_top"] / B["c6_edge_top_coarse"] - 1), n=C0.grids[-1], m=C0.grids[0], w=B["c6_edge_width_ratio"], p=np.floor(10 * B["c6_peak_min"]) / 10, g=B["c6_peak_rise"])
say("**Other inputs** (<<n:d>> cells):\n\n| run | phase ratio | plateau gaps | highest value in the first zone / plateau |\n|---|---|---|---|\n"
    + "\n".join(f"| {r['label']} | {r['beta']:.3f} | {r['gaps'][0]:.1e}, {r['gaps'][1]:.1e} | {r['top']:.4f} |" for r in B["sweep"])
    + "\n\nIn all <<k:d>> runs the middle of both zones is within <<w:.1e>> of the closed form. At a dead volume of 1.29 mL and at the phase ratio "
    "read from Fig. 4 the front of the first zone is still up to <<t:.1f>> % above the plateau on this grid.",
    n=C0.grids[-1], k=len(B["sweep"]), w=np.ceil(B["c6_sweep_worst"] * 1e5) / 1e5, t=np.ceil(1000 * (B["c6_sweep_top"] - 1)) / 10)

# %% [markdown]
# ## Validation

# %%
say("- **Second route to the closed form.** `newton` on Eqs. 10, 11, 31 and 39 agrees with Eqs. 30, 40 and 41 in all six quantities to "
    "below $10^{-11}$ (here <<a:.1e>>).\n"
    "- **Column against closed form.** They share the isotherm with its parameters and nothing else: the column does not use Eqs. 31 to 41 (R5).\n"
    "- **Balances, identities by construction.** Fed amount = eluted + held for each protein, and eluted amount / plateau = Eq. 42, both to "
    "below $10^{-10}$ (here <<b:.1e>> and <<c:.1e>>). They test the feed switch and the bookkeeping, not the paper.\n"
    "- **Limit.** The bound displacer, <<q:.4f>> mM, is <<p:.1f>> % of its saturation capacity $\\Lambda/(\\nu_d+\\sigma_d)$ (Eq. 8), "
    "in line with the flat displacer isotherm of Fig. 5.",
    a=B["c2_route_gap"], b=B["c6_balance"], c=B["c6_width_gap"], q=CF["Qd"], p=100 * CF["Qd"] * (C0.nu[2] + C0.sigma[2]) / C0.Lam)

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. Every row of the break table injects one defect and shows which claims fail. The
# column rows run on 100 and 200 cells; the first line of the output shows that the shorter ladder without a defect passes the column bounds.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [
    ("c1_delta", "value", V(1e-9)), ("c1_salt_chy", "value", V(1e-9)), ("c1_salt_cyt", "value", V(1e-9)),
    ("c1_salt_chy_round", "exact", dict(margin=0.5 - abs(B["c1_salt_chy"] - 120), min_margin=0.01, note="printed 120; margin in mM")),
    ("c1_salt_cyt_round", "exact", dict(margin=0.5 - abs(B["c1_salt_cyt"] - 116), min_margin=0.01, note="printed 116; margin in mM")),
    ("c1_C_chy", "value", V(1e-9)), ("c1_C_cyt", "value", V(1e-9)),
    ("c1_low_chy", "value", V(1e-6)), ("c1_high_chy", "value", V(1e-6)), ("c1_low_cyt", "value", V(1e-6)), ("c1_high_cyt", "value", V(1e-6)),
    ("c2_route_gap", "bound", dict(max=1e-11, basis="tolerance", note="Eqs. 30, 40, 41 against newton on Eqs. 10, 11, 31, 39")),
    ("c3_excess_chy", "value", V(1e-8)), ("c3_excess_cyt", "value", V(1e-8)),
    ("c3_low_chy", "value", V(1e-6)), ("c3_high_chy", "value", V(1e-6)), ("c3_low_cyt", "value", V(1e-6)), ("c3_high_cyt", "value", V(1e-6)),
    ("c3_first_crossing", "bound", dict(min=1.4, basis=CH, note="mM; end of the concentration axis of Fig. 5a")),
    ("c4_inside", "exact", dict(margin=B["c4_margin"], min_margin=0.05, note="of 8 DIGITISED levels of Fig. 4 within the reading error")),
    ("c4_worst", "value", V(1e-6)),
    ("c4_width_chy", "value", V(1e-6)), ("c4_width_cyt", "value", V(1e-6)), ("c4_feed_chy", "value", V(1e-6)), ("c4_feed_cyt", "value", V(1e-6)),
    ("c4_feed_err_chy", "value", V(1e-6)), ("c4_feed_err_cyt", "value", V(1e-6)), ("c4_beta_col", "value", V(1e-6)),
    ("c4_level_onefeed", "value", V(1e-6)), ("c4_level_fig6", "value", V(1e-6)),
    ("c4_level_gap_onefeed", "bound", dict(max=1.0, basis=CH, note="reading errors, feed derived from the widths")),
    ("c4_level_gap_fig6", "bound", dict(min=2.0, basis=CH, note="reading errors, feed of Fig. 6")),
    ("c4_front", "value", V(1e-8)), ("c4_front_gap", "value", V(1e-6)), ("c4_beta", "value", V(1e-6)),
    ("c5_salt_ahead", "bound", dict(max=0.56, min=-0.56, basis=CH, note="mM; reading error of Fig. 6")),
    ("c5_salt_chy", "bound", dict(max=0.56, min=-0.56, basis=CH, note="mM; reading error of Fig. 6")),
    ("c5_salt_cyt", "value", V(1e-6)), ("c5_salt_behind", "value", V(1e-6)), ("c5_C_chy", "value", V(1e-6)),
    ("c5_C_cyt", "value", V(1e-6)), ("c5_C_displacer", "value", V(1e-6)),
    ("c5_feed_chy", "value", V(1e-6)), ("c5_feed_cyt", "value", V(1e-6)), ("c5_recovered_chy", "value", V(1e-6)), ("c5_recovered_cyt", "value", V(1e-6)),
    ("c6_gap_chy", "bound", dict(max=1e-5, basis=CH, note="plateau, planned window")),
    ("c6_gap_fine", "bound", dict(max=1e-4, basis=CH, note="both plateaus, 200 and 400 cells")),
    ("c6_gap_coarse", "value", V(0.05)),
    ("c6_salt_gap_chy", "bound", dict(max=1e-5, basis=CH, note="salt, planned window")),
    ("c6_salt_gap_cyt", "bound", dict(max=1e-5, basis=CH, note="salt, planned window")),
    ("c6_gap_cyt", "value", V(0.05)),
    ("c6_plateaus_inside", "exact", dict(margin=B["c6_plateau_margin"], min_margin=0.1, note="of 2 plateaus inside the planned window 1e-5")),
    ("c6_falls", "exact", dict(note="number of plateaus with a smaller gap on the finest than on the coarsest grid")),
    ("c6_gap_small_step", "bound", dict(max=1e-5, basis=CH, note="200 cells, a fifth of the time step, larger of both plateaus")),
    ("c6_edge_top", "value", V(0.02)), ("c6_edge_top_coarse", "value", V(1e-3)),
    ("c6_edge_width_ratio", "bound", dict(min=2.0, basis=CH, note="width above 1.01 plateau, 100 over 400 cells")),
    ("c6_peak_min", "bound", dict(min=2.0, basis=CH, note="peak over plateau at 0.3 of the length, smallest over the grids")),
    ("c6_peak_rise", "bound", dict(min=1.1, basis=CH, note="the same, finest over coarsest grid")),
    ("c6_sweep_worst", "bound", dict(max=1e-3, basis=CH, note="plateaus and salts, 6 runs")),
    ("c6_sweep_top", "value", V(1e-3)),
    ("c6_width_gap", "bound", dict(max=1e-10, basis="identity", note="eluted amount over plateau against Eq. 42")),
    ("c6_balance", "bound", dict(max=1e-10, basis="identity", note="fed = eluted + held")),
    ("c7_order_ratio", "bound", dict(max=1.0, basis="theory", note="Eq. 48, left over right")),
    ("c7_delta_ab", "value", V(1e-9)), ("c7_reversal", "value", V(1e-9)),
    ("c8_route_gap", "bound", dict(max=1e-11, basis="tolerance", note="made-up proteins, closed form against newton")),
    ("c8_col_gap", "bound", dict(max=1e-3, basis=CH, note="made-up proteins, column with 200 cells against the closed form")),
    ("c8_weak_plateau", "bound", dict(max=0.0, basis="theory", note="mM; Eq. 41 for a protein below the operating line")),
    ("c8_very_weak_plateau", "bound", dict(min=0.0, basis="theory", note="mM; Eq. 41 for binding close to none, not a plateau")),
    ("c8_very_weak_salt", "bound", dict(max=0.0, basis="theory", note="mM; Eq. 40 for the same case")),
    ("c8_weak_ahead", "bound", dict(min=0.99, basis=CH, note="fraction eluted more than one feed volume ahead of the train")),
]
for name, kind, opt in SPEC:
    x = int(B[name]) if kind == "exact" else float(B[name])
    getattr(claims, kind)(name, x, **opt)

SHORT = replace(C0, grids=(100, 200))
ROWS = [
    ("displacer charge 63 instead of 64", replace(C0, nu=(4.8, 6.0, 63.0)), ("closed", "range", "fig4", "fig6")),
    ("steric factor of alpha-chymotrypsinogen 44.2 instead of 49.2", replace(C0, sigma=(44.2, 53.6, 130.0)), ("closed", "range", "fig4")),
    ("factor on sigma/nu in Eq. 40 0.99 (route A only)", replace(C0, eq40_sigma=0.99), ("closed", "reuse")),
    ("salt frozen at 100 mM instead of 75 mM", replace(C0, frozen_salt=100.0), ("closed",)),
    ("characteristic charges of the two proteins exchanged", replace(C0, nu=(6.0, 4.8, 64.0)), ("closed",)),
    ("equilibrium constants of the two proteins exchanged", replace(C0, K=(C0.K[1], C0.K[0], C0.K[2])), ("closed",)),
    ("salt axis of Fig. 4 shifted by 10 px", replace(C0, fig4_salt=1.86), ("fig4",)),
    ("concentration axis of Fig. 4 shifted by 10 px", replace(C0, fig4_C=0.0198), ("fig4",)),
    ("first protein front of Fig. 4 read 30 px early", replace(C0, fig4_front=-0.1), ("fig4",)),
    ("displacer front of Fig. 4 read 30 px late", replace(C0, fig4_end=0.1), ("fig4",)),
    ("feed 0.48 and 0.85 mM taken for the feed of Fig. 6", replace(C0, feed=(0.48, 0.85)), ("fig4", "fig6")),
    ("dead volume 1.25 mL", replace(C0, V0=1.25), ("fig4",)),
    ("salt axis of Fig. 6 shifted by 10 px", replace(C0, fig6_salt=1.86), ("fig6",)),
    ("concentration axis of Fig. 6 shifted by 10 px", replace(C0, fig6_C=0.0199), ("fig6",)),
    ("column only: steric factors 1 higher", replace(SHORT, col_sigma_chy=50.2, col_sigma_cyt=54.6), ("column", "step", "sweep", "reuse")),
    ("column only: feed volume 10 % larger", replace(SHORT, col_feed=1.1), ("column",)),
    ("column only: feed window rounded to whole steps", replace(SHORT, whole_steps=True), ("column",)),
    ("column: Courant number 1", replace(SHORT, cfl=1.0), ("column",)),
    ("column: 200 cells only, no refinement", replace(C0, grids=(200,)), ("column",)),
    ("column: 0.1 mM alpha-chymotrypsinogen in the feed", replace(SHORT, feed=(0.1, 0.88)), ("column",)),
    ("weakly bound protein: K lowered 5 times instead of 20", replace(C0, weak=0.2), ("reuse",)),
    ("very weakly bound protein: K lowered 1000 times instead of 100 000", replace(C0, very_weak=1e-3), ("reuse",)),
]
claims.define_rows([r_[0] for r_ in ROWS])
_t = time.time()
S = M.run(SHORT, ("column",), DATA)
print("ladder of 100 and 200 cells without a defect: planned-window gaps "
      f"{S['c6_gap_chy']:.1e} (plateau), {S['c6_salt_gap_chy']:.1e} and {S['c6_salt_gap_cyt']:.1e} (salt); plateaus inside {S['c6_plateaus_inside']} of 2; "
      f"cytochrome-c edge {S['c6_edge_top']:.3f}; peak {S['c6_peak_min']:.2f}, rise {S['c6_peak_rise']:.2f}\n")
CAUGHT = {}
print(f"{'injected defect':<62} failed  examples (claim: value with the defect)")
for row, cfg, only in ROWS:
    D = M.run(cfg, only, DATA)
    hit = [(n_, float(D[n_])) for n_, _, _ in SPEC if n_ in D and claims.breaks(row, n_, D[n_])]
    CAUGHT.update({n_: row for n_, _ in hit})
    print(f"{row:<62} {len(hit):6d}  " + "; ".join(f"{a}: {b:.4g}" for a, b in hit[:3]))
TIMES["break table"] = time.time() - _t
print(f"\n{len(ROWS)} rows; {len(CAUGHT)} of {len(claims.metrics)} claims are failed by at least one row")
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# ## What pymrm adds
#
# The upwind and divergence operators, the outlet reading, `newton` for the second route and the checks. The per-cell
# isotherm solve is NumPy, and so is the time march. The closed form, the stability condition and the warning about the salt are the
# paper's. Column models with the SMA isotherm exist: Osberghaus et al. (2012, p. 56) solve one with axial dispersion and film transfer,
# which this column leaves out. New here are the two percentages of R2, the feed behind Fig. 4, the scores of Figs. 4 and 6, and the transient for this case;
# no search of the literature on this case was made.

# %% [markdown]
# ## Reuse

# %%
z = B["reuse"]
say("- **Supply** $\\nu$, $\\sigma$ and $K$ of each protein and of the displacer, the bed capacity (all per volume of stationary phase), the carrier salt and the "
    "displacer feed; `closed_form(cfg)` then gives the salt and plateau of each zone, and with the feed its width. The column also needs the column volume and the dead volume.\n"
    "- **Tested on two made-up proteins** (`REUSE` in `model.py`): the closed form agrees with the second route to below $10^{-11}$ (here <<a:.1e>>), "
    "and a column of 200 cells reaches both plateaus to <<b:.1e>>.\n"
    "- **Check the train before using it.** `displaced(cfg, delta)` tests $K_{1i}\\,[\\Lambda/(C_1^0+\\nu_d C_{f_d})]^{\\nu_i} > \\delta$. If it fails, the protein is not displaced "
    "and its zone in the closed form means nothing. With $K$ of the first made-up protein lowered 20 times Eq. 41 gives a negative plateau, <<c:.2f>> mM, and in the column "
    "<<d:.1f>> % of that protein leaves more than one feed volume ahead of the train. The sign of the plateau is no substitute for the test: with $K$ lowered $10^5$ times "
    "Eq. 41 gives <<e:.0f>> mM, with a negative salt (<<f:.0f>> mM) in Eq. 40. The test is one-sided: a protein bound more strongly than the displacer also passes it and has no zone "
    "ahead of the displacer, so check as well that $(K_{1i}/\\delta)^{1/\\nu_i}$ is below the value of the displacer.\n"
    "- **Order.** Check Eq. 48 (`order_numbers`): the closed form returns the same plateaus whichever protein runs first, since Eqs. 40 and 41 contain only the "
    "protein itself and the displacer.\n"
    "- **Length.** The closed form does not say whether the column is long enough. Run the column, and compare the middle of each zone, not its edges.\n"
    "- **Related pages:** `J1.9` (chromatography of Langmuir mixtures by equilibrium theory), `J1.13` (moving bed, equilibrium theory), `J1.5` and `J1.7` (rates in "
    "the particle, left out here), `J1.4` (mixture adsorption from pure isotherms), `J1.1` (Langmuir isotherm).",
    a=z["route_gap"], b=np.ceil(B["c8_col_gap"] * 1e5) / 1e5, e=B["c8_very_weak_plateau"], f=B["c8_very_weak_salt"], c=B["c8_weak_plateau"], d=np.floor(1000 * B["c8_weak_ahead"]) / 10)

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Gupta, Gattrell and MacDougall (2006): the pH and the CO2 at a cathode in bicarbonate, with the slow reactions of CO2"
# description: "The boundary layer of a copper cathode that reduces CO2 in bicarbonate solution, steady and with a pulsed current: the CO2 left at the electrode lies between two closed-form limits, and the reaction of CO2 with water, which the paper leaves out, brings the computed pH back to the bulk value sooner after the current of the paper's pulse stops."
# categories: [sec:J, struct:S3, struct:S4, tier:T1, data:tier4]
# date: 2026-12-24
# ---
#
# # Gupta, Gattrell and MacDougall (2006): the pH and the CO2 at a cathode in bicarbonate, with the slow reactions of CO2
#
# **Catalog ID:** `J3.22` · **Structures:** `S3`, `S4` · **Tier:** T1
#
# **A cathode that reduces CO2 in bicarbonate solution makes hydroxide, which raises the pH at its surface and uses up
# part of the CO2 there. Gupta, Gattrell and MacDougall (2006) computed both with one slow step, the reaction of CO2
# with hydroxide, and left out the reaction of CO2 with water as negligible above pH 7.4. This page adds it with the
# rate constant of Weng et al. (2018); it is then the faster of the two below pH 8.8. After the current of the paper's
# pulse stops (0.1 M KHCO3, a layer of 0.1 mm, 5 s at 50 A/m2), the computed pH comes back to within 0.3 of the bulk
# value in 4.0 s instead of 10.5 s; at the end of the paper's 5 s rest it is 6.9 instead of 8.3. In stronger solutions
# the pH at the end of that rest changes less, and no measurement on this page tests these results.**
#
# The 10.5 s needs a longer rest than the paper's; both times depend strongly on the thickness of the layer.
#
# In the steady state the CO2 at the electrode lies between two closed-form limits. In 0.5 M KHCO3 at 50 A/m² and a layer
# of 0.1 mm the paper's scheme leaves 0.0247 M. It would be 0.0052 M with all reactions at equilibrium and 0.0302 M if
# CO2 did not react. With the reaction with water it is 0.0230 M.
#
# Figs. 6a, 8 and 10 of the paper follow from its model within 0.05 pH when two printed inputs are corrected and the
# reference viscosity is 1.003 mPa s (CHOSEN); Fig. 6b also needs another value of the assumed $k_{2f}$, or depends on the
# mesh. The corrections: Eq. 16 leaves out the hydroxide made with hydrogen, and Table 2 lists the diffusion coefficients
# of bicarbonate and carbonate under each other's heading (section C of the Results). All numbers above use both.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.22-gupta-co2-reduction-surface-ph"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix,
# compute_boundary_values, newton, checks.find_roots, checks.observed_orders; here checks.check_jacobian.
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
T_START, TIMES = time.time(), {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


def table(head, rows):
    """A Markdown table from ready-made strings."""
    display(Markdown("\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                               + ["| " + " | ".join(r) + " |" for r in rows])))


# %% [markdown]
# ## Background
#
# A cathode that reduces CO2 in water makes hydroxide. Hydroxide raises the pH at the electrode, and it also consumes
# CO2, the reactant. The paper asks what pH and what CO2 concentration the electrode then sees, because the products
# formed on copper depend on both. It names the difficulty itself: the reactions of CO2 with water and with hydroxide
# "are limited" (p. 162), that is, slow. It credits Hori et al. (1989) with pointing out the change of the surface pH
# and with approximate calculations.
#
# This page rebuilds the model and asks three questions. Between which two states does the slow reaction put the
# electrode (A)? What does the reaction of CO2 with water add, which the paper leaves out (B)? Do the printed inputs
# give the drawn results (C)?

# %% [markdown]
# ## The published model
#
# A stagnant layer, $x=0$ at the bulk and $x=\delta$ at the electrode (Fig. 1, p. 163). $C$, $B$, $A$ and $O$ are the
# concentrations of CO2, HCO$_3^-$, CO$_3^{2-}$ and OH$^-$:
#
# $$\mathrm{CO_2 + OH^- \rightleftharpoons HCO_3^-}\ (3b):\quad r_1 = k_{1f}\,(C\,O - B/K_{1b}), \qquad
# \mathrm{HCO_3^- + OH^- \rightleftharpoons CO_3^{2-} + H_2O}\ (4):\quad r_2 = k_{2f}\,(B\,O - A/K_2)$$
#
# $$\partial_t C = D_C C'' - r_1,\quad \partial_t B = D_B B'' + r_1 - r_2,\quad \partial_t A = D_A A'' + r_2,\quad
# \partial_t O = D_O O'' - r_1 - r_2 \qquad (6\text{-}9)$$
#
# At $x=0$ all four have their bulk equilibrium values (Eqs. 17 to 20). At the electrode the current density $j$ sets two
# fluxes, $D_C C' = -J_C$ and $D_O O' = +J_O$, and $B'=A'=0$ (Eqs. 21 to 24). With current efficiency $e_i$ and $z_i$
# electrons per molecule of product $i$,
#
# $$J_C = \frac jF\left(\frac{e_{HCOO}}2+\frac{e_{CO}}2+\frac{e_{CH4}}8+2\,\frac{e_{C2H4}}{12}\right)\ (15),\qquad
# J_O = \frac jF\left(\frac{e_{HCOO}}2+2\frac{e_{CO}}2+8\frac{e_{CH4}}8+12\frac{e_{C2H4}}{12}
# \;\Big[+\,2\,\frac{e_{H2}}2\Big]\right)\ (16)$$
#
# The bracket is not printed in Eq. 16; it is what reaction (14), 2 H$_2$O + 2 e$^-$ = H$_2$ + 2 OH$^-$, makes.
#
# **What the paper leaves out, and why.** CO2 also reacts with water, through H$_2$CO$_3$ (reactions 1 and 2). The paper
# argues that H$_2$CO$_3$ "never constitutes more than 1% of the total CO2(aq) in solution, and so above a pH of 7.4,
# reaction (3b) dominates and reactions (1) and (2) can be ignored in the pH calculations" (p. 163, citing its ref. [3]).
# It prints no rate constant for that route.
# This page adds that route with the same equilibrium:
#
# $$r_1 = (k_{1f}\,O + k_w)\left(C - \frac{B}{K_{1b}\,O}\right).$$
#
# The two routes are equally fast at $O = k_w/k_{1f}$. With $k_w = 0$ this is the paper's $r_1$.
#
# | symbol | code | symbol | code |
# |---|---|---|---|
# | $j$, $\delta$ | `current`, `delta` | $k_{1f}, k_{2f}, k_w$ | `k1f`, `k2f`, `kw` |
# | $D_C, D_B, D_A, D_O$ | `diff` | $K_{1b}, K_2$ | `k1b`, `k2` |
# | bracket in Eq. 16 | `hydrogen` | reference viscosity | `mu_ref` |

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | value | source |
# |---|---|---|
# | $K_{1b}$, $K_2$ | 4.44e7, 4.66e3 1/M | Eqs. 3b and 4, p. 163 |
# | CO2 in the bulk | 0.0342 M | Table 4, p. 164 (the text has 0.03416, the caption of Fig. 8 3.41e-2) |
# | $k_{1f}$, $k_{2f}$ | 5.93e3, 1e8 1/(M s) | Table 1, p. 164; $k_{2f}$ is marked "(assumed)" there |
# | $k_w$ | 3.71e-2 1/s | Weng et al. (2018), Table 1, p. 16977 ($k_1$, citing their ref. 38) |
# | $D$ of CO2, HCO$_3^-$, CO$_3^{2-}$, OH$^-$ | 1.91, 1.19, 0.923, 5.27 (1e-9 m²/s) | numbers of Table 2, p. 164; the middle two interchanged, see C |
# | viscosity of the solution | 1.009 to 1.319 mPa s at 0.05 to 2 M | Table 4, linear in between; $D\mu/T$ constant (p. 164) |
# | reference viscosity | 1.003 mPa s | CHOSEN: not printed; the line through the first two rows of Table 4 at 0 M |
# | product mix | CH4 0.25, C2H4 0.20, CO 0.05, HCOO$^-$ 0.10, H2 0.40 | Table 3, p. 164, named on p. 165 for the calculations at different current densities; CHOSEN for all of Fig. 6, whose caption names no mix |
#
# For $k_w$ Weng et al. cite their ref. 38 (Schulz, Riebesell, Rost, Thoms and Zeebe, Mar. Chem. 100, 53-65, 2006; not
# read here) and call the constants apparent rate constants (p. 16978). Their Table 1 lists an operating temperature of
# 293.15 K; Gupta et al. work at 25 °C; `J3.11` uses 298.15 K, not the printed 293.15 K, to redraw the curves of Weng et al.
# The temperature at which $k_w$ holds has not been checked here, so section B also runs lower values.
#
# Assumptions of the paper: film theory with one thickness, no migration, a constant product mix during a pulse, no
# copper oxides. The potassium ion and the electric field do not appear in it. Formate leaves as an ion and takes 5 % of
# the charge with it (half of its efficiency); it is in neither the paper's model nor this one.

# %%
BASE = M.Case()                            # 0.5 M, 50 A/m2, 0.1 mm, Table 3, both corrections, no CO2 + H2O
PULSE = replace(BASE, khco3=0.1)           # the pulse of p. 171
QUICK = replace(PULSE, n=100)              # coarser mesh for one-change tables and break rows
FIT = replace(BASE, n=80)                  # coarser mesh for the figure scores and the fits
print("CO2 used and OH- made per electron:", ", ".join(f"{x:.6g}" for x in M.per_electron()),
      f"; OH- with Eq. 16 as printed: {M.per_electron(hydrogen=False)[1]:.6g}")
print("bulk pH: " + ", ".join(f"{c:g} M {M.ph_of(M.bulk_state(c)[3]):.2f}" for c in (0.05, 0.1, 0.2, 0.5, 1, 2)),
      "(Table 4: 6.5, 6.8, 7.1, 7.5, 7.8, 8.1)")

# %% [markdown]
# ## The data
#
# The paper compares its pH and CO2 with no measurement. The files below hold **digitised model curves and symbols of
# the paper**, so section C compares one calculation with another. The partial currents in Fig. 8 are measurements of
# Hori et al. (1989), read second hand; they are inputs here. The check values come from other codes than the page's (Validation).
#
# Used: Fig. 6 (28 surface symbols; the 14 bulk symbols are not used), Fig. 8 (14 potentials) and Fig. 10 (two pulses).
# Not used in the scores: Figs. 2 to 5 and 9 (surfaces in three dimensions). For the base case the text prints the end of
# Fig. 2, pH 9.3, and Fig. 3 ends at about 0.0246 M CO2 (read by eye, to about 0.0002); section C compares. Also not used:
# Fig. 7 (the shares of formate and CO are not printed) and Fig. 11, which draws the pulse of p. 171 from about pH 6.8 to
# 9.2 and back to 8.4, where the text prints 9.79 and 8.31.

# %%
f6 = load_data("gupta2006-fig6-surface-ph.csv", page=PAGE)
f8 = load_data("gupta2006-fig8-polarisation.csv", page=PAGE)
f10p = load_data("gupta2006-fig10-surface-ph.csv", page=PAGE)
f10c = load_data("gupta2006-fig10-surface-co2.csv", page=PAGE)
print(cite_data(load_meta("gupta2006-fig6-surface-ph.csv", page=PAGE)))
f6 = f6[f6.current_A_m2_or_bulk != "bulk"]
SYMBOLS6 = [(r.panel, r.delta_cm / 100, r.c_khco3_M, float(r.current_A_m2_or_bulk), r.pH) for r in f6.itertuples()]
SYMBOLS8 = [{"mix": {"H2": r.j_h2_A_m2, "HCOO": r.j_hcoo_A_m2, "CO": r.j_co_A_m2, "C2H4": r.j_c2h4_A_m2, "CH4": r.j_ch4_A_m2},
             "pH": r.surface_pH, "co2": r.co2_M} for r in f8.itertuples()]
FIGS = M.Figures(SYMBOLS6, SYMBOLS8)
IN_A = np.array([r[0] == "a" for r in SYMBOLS6])
print(f"{IN_A.sum()} symbols in Fig. 6a, {(~IN_A).sum()} in Fig. 6b, {len(SYMBOLS8)} potentials in Fig. 8, "
      f"{len(f10p)} and {len(f10c)} points of pH and CO2 in Fig. 10")

# %% [markdown]
# ## PyMRM implementation
#
# `model.Layer` holds the four species in one array of shape `(n, 4)`, each divided by its bulk value.
#
# - **Mesh.** With $k_{2f}$ = 1e8 the hydroxide made at the electrode is handed to bicarbonate within about
#   $\sqrt{D_O/(k_{2f}B)}$, 10 nm, inside a layer of 0.1 mm. The faces are stretched exponentially, the cell at the electrode is
#   0.5 nm.
# - **Operators once.** `construct_grad` and `construct_div` (`nu=0`, planar) are assembled in the constructor. The wall
#   fluxes enter through `shapes_d`, so switching the current changes a vector and no matrix.
# - **Boundary conditions with the outward normal.** The electrode is at $x=\delta$, where the normal is $+x$: `a = D`, `b = 0`,
#   `d = -J_C` for CO2 and `d = +J_O` for OH$^-$.
# - **Newton** with the exact Jacobian of both reactions; continuation in the current is there if a solve fails or
#   gives a negative ion. The surface state is read from the face with `compute_boundary_values`.
# - **Pulse.** The same residual in backward Euler with step doubling (second order after extrapolation), first step 1e-7 s
#   after each switch, growth 1.2, at most 0.1 s; a step with a negative ion is halved.
#
# All rows of the check table must agree before the first result.

# %%
_t = time.time()
L_ = M.Layer(replace(BASE, kw=M.KW_WENG, migration=True, n=30))
_u = L_.steady() * (1 + 0.1 * np.random.default_rng(0).random(L_.shape))
jac_check = check_jacobian(lambda u: L_.residual(u.reshape(L_.shape)), _u)
assert jac_check["ok"]
print(f"exact Jacobian against central differences: relative mismatch below 1e-6 (here {jac_check['max_rel_error']:.0e})")
assert jac_check["max_rel_error"] < 1e-6

STATE = {}


def state(label, **change):
    """Cached steady surface state of BASE with changes."""
    STATE[label] = M.surface_state(replace(BASE, **change))
    return STATE[label]


KW = M.KW_WENG
REST = M.study_rest(PULSE)
PAPER = M.study_pulse(PULSE)
cv = {"co2_per_electron": M.per_electron()[0], "oh_per_electron": M.per_electron()[1],
      "oh_per_electron_eq16_as_printed": M.per_electron(hydrogen=False)[1]}
for c in (0.1, 0.5):
    b_ = M.bulk_state(c)
    cv.update({f"bulk_hco3_{c}M": b_[1] / 1e3, f"bulk_co3_{c}M": b_[2] / 1e3, f"bulk_pH_{c}M": M.ph_of(b_[3])})
for c in (0.02, 0.1, 0.5, 2):
    for j in (50, 150):
        s = state((c, j), khco3=c, current=j)
        cv.update({f"pH_{c:g}M_{j}A_100um": s["pH"], f"co2_{c:g}M_{j}A_100um": s["co2"]})
for c, j in ((0.5, 50), (0.5, 150), (0.1, 50), (0.1, 150)):
    tag = f"{c}M_{j}A_100um"
    cv[f"pH_no_h2_{tag}"] = state(("no h2", c, j), khco3=c, current=j, hydrogen=False)["pH"]
    cv[f"pH_table2_as_printed_{tag}"] = state(("printed D", c, j), khco3=c, current=j, diff=M.D_PRINTED)["pH"]
    lim = M.limits(replace(BASE, khco3=c, current=j))
    cv.update({f"pH_equilibrium_{tag}": lim["equilibrium"]["pH"], f"co2_equilibrium_{tag}": lim["equilibrium"]["co2"],
               f"pH_no_co2_reaction_{tag}": lim["none"]["pH"], f"co2_no_co2_reaction_{tag}": lim["none"]["co2"]})
    w = state(("water", c, j), khco3=c, current=j, kw=KW)
    cv.update({f"pH_water_{tag}": w["pH"], f"co2_water_{tag}": w["co2"]})
    m = state(("migration", c, j), khco3=c, current=j, migration=True)
    cv.update({f"pH_migration_{tag}": m["pH"], f"co2_migration_{tag}": m["co2"]})
s = state("thin", delta=1e-5)
cv.update({"pH_0.5M_50A_10um": s["pH"], "co2_0.5M_50A_10um": s["co2"]})
s = state("k1f 2230", k1f=2.23e3)
cv.update({"pH_k1f_2230_base": s["pH"], "co2_k1f_2230_base": s["co2"]})
_w = M.pulse_end(M.run_pulse(replace(PULSE, kw=KW)), 0)[0]
cv.update({"pulse_pH_5s": PAPER["pulse_on_pH"], "pulse_pH_10s": PAPER["pulse_rest_pH"], "pulse_mean_co2_0_20s": PAPER["pulse_mean_co2"],
           "pulse_water_pH_5s": _w, "pulse_water_pH_10s": REST["rest"][M.K1F][1]})
for k, tag in ((2.23e3, "k1f2230"), (1.42 * M.K1F, "k1f8420")):
    cv.update({f"pulse_pH_10s_{tag}": REST["rest"][k][0], f"pulse_water_pH_10s_{tag}": REST["rest"][k][1]})
_tab = load_data("check_values.csv", page=PAGE)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(cv, page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol "
      f"(here worst |deviation|/rtol {max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
_ref = _tab.set_index("name").value
REFS = {"pH": _ref["pH_0.5M_50A_100um"], "co2": _ref["co2_0.5M_50A_100um"]}
TIMES["check values"] = time.time() - _t

# %% [markdown]
# ## Results
#
# ### A. Between two limits
#
# Adding the balances removes the reactions. In the steady state
#
# $$D_C C + D_B B + D_A A = S_1 - J_C\,x, \qquad D_O O + D_B B + 2 D_A A = S_2 + J_O\,x,$$
#
# with $S_1$, $S_2$ the bulk values. Two more relations fix the surface state without solving a differential equation:
#
# - **all reactions at equilibrium:** $C = B/(K_{1b}O)$ and $A = K_2 B O$, one equation for $O$ at $x=\delta$;
# - **CO2 does not react:** $C = C_b - J_C\delta/D_C$, with reaction (4) still at equilibrium.
#
# Both depend on $j$ and $\delta$ only through $j\delta$. The finite rate puts the CO2 between them, not always the pH (below).

# %%
_t = time.time()
HEAD = M.study_steady(BASE, REFS)
rows = []
ORDERED = []
for c in (0.1, 0.5, 1.0, 2.0):
    case = replace(BASE, khco3=c)
    lim, f_, w_ = M.limits(case), M.surface_state(case), M.surface_state(replace(case, kw=KW))
    ORDERED.append(lim["equilibrium"]["co2"] < w_["co2"] < f_["co2"] < lim["none"]["co2"])
    rows.append([f"{c:g}"] + [f"{q['co2']:.4f} ({q['pH']:.2f})" for q in (lim["equilibrium"], w_, f_, lim["none"])])
display(Markdown("CO2 at the electrode in mol/L, pH in brackets; 50 A/m², 0.1 mm:"))
table(["KHCO3, M", "all at equilibrium", "with CO2 + H2O", "paper's scheme", "CO2 does not react"], rows)
THIN = M.limits(replace(BASE, delta=1e-5))["none"]["pH"]
HA2 = M.K1F * STATE[(0.5, 50)]["oh"] * BASE.delta**2 / M.diffusivities(BASE)[0]
say("""In 0.5 M the paper's scheme leaves <<base_co2:.4f>> M at pH <<base_pH:.2f>>, which is <<pos:.0f>> % of the way from no reaction to
equilibrium. In all <<n>> rows (<<ok>> of <<n>>) the CO2 is ordered as the columns are. The measure of the slow step is the Hatta number
squared of `F3.1`, $k_{1f} O_s \\delta^2/D_C$, here <<ha:.2f>>: the reaction is neither slow enough to forget nor fast enough for equilibrium.

The pH need not lie between the two limits. Both take reaction (4) at equilibrium, and the finite $k_{2f}$ adds hydroxide in the
10 nm next to the electrode. In a layer of 0.01 mm the computed pH is <<thin:.2f>>, above the <<thin_none:.2f>> of the limit without CO2 reaction.
""", n=len(ORDERED), ok=sum(ORDERED), pos=100 * HEAD["position"], ha=HA2, thin=STATE["thin"]["pH"], thin_none=THIN, **HEAD)

# %%
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
for lab, change, st in (("paper's scheme", {}, "C0-"), ("with CO2 + H2O", {"kw": KW}, "C1-"),
                        ("all at equilibrium", {"k1f": 1e8 * M.K1F, "k2f": 1e13}, "k--"),
                        ("CO2 does not react", {"k1f": 1e-7 * M.K1F, "k2f": 1e12}, "k:")):
    lay = M.Layer(replace(BASE, **change))
    c_ = lay.steady() * lay.bulk
    ax[0].plot(1e3 * lay.x_c, c_[:, 0] / 1e3, st, label=lab)
    ax[1].plot(1e3 * lay.x_c, M.ph_of(c_[:, 3]), st, label=lab)
ax[0].set(xlabel="distance from the bulk, mm (electrode at 0.1)", ylabel="CO2, mol/L", ylim=(0, None))
ax[1].set(xlabel="distance from the bulk, mm (electrode at 0.1)", ylabel="pH")
ax[0].legend(fontsize=8)
fig.suptitle("0.5 M KHCO3, 50 A/m²: the slow reaction puts the CO2 between two limits", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# **How much depends on the inputs.** Each row changes one input of the state at 0.5 M, 50 A/m² and 0.1 mm.

# %%
SENS = [("as above", {}), ("reference viscosity 0.890 mPa s (water at 25 °C, handbook)", {"mu_ref": 0.890}),
        ("$k_{2f}$ = 6.4e8 (section C)", {"k2f": 6.4e8}), ("$k_{1f}$ = 2.23e3 ($k_3$ of Weng et al.)", {"k1f": 2.23e3}),
        ("$k_{1f}$ a factor 1.42 higher", {"k1f": 1.42 * M.K1F}), ("$D$ of Table 2 as printed", {"diff": M.D_PRINTED}),
        ("Eq. 16 as printed", {"hydrogen": False}), ("migration of the anions added", {"migration": True}),
        ("CO2 + H2O added", {"kw": KW})]
rows, kept = [], []
for lab, change in SENS:
    case = replace(BASE, **change)
    lim, s = M.limits(case), M.surface_state(case)
    kept.append(lim["equilibrium"]["co2"] < s["co2"] < lim["none"]["co2"])
    rows.append([lab, f"{s['co2']:.4f}", f"{s['pH']:.2f}", f"{lim['equilibrium']['co2']:.4f}", f"{lim['none']['co2']:.4f}"])
table(["change", "CO2, M", "pH", "CO2, equilibrium", "CO2, no reaction"], rows)
say("""The order equilibrium, finite rate, no reaction holds in <<ok>> of <<n>> rows. Migration follows from the condition that potassium does not move; it adds
<<dm:.3f>> pH here and <<dm2:.2f>> at 0.1 M and 150 A/m² (the limits in its row are without migration). At 0.1 mm and 150 A/m² the
model gives a negative surface CO2 at the two weakest solutions of Fig. 6a (<<n1:.4f>> M at 0.02 M, <<n2:.4f>> M at 0.05 M); the paper prints no CO2 there and does not mention it.
""", ok=sum(kept), n=len(kept), dm=STATE[("migration", 0.5, 50)]["pH"] - STATE[(0.5, 50)]["pH"],
    dm2=STATE[("migration", 0.1, 150)]["pH"] - STATE[(0.1, 150)]["pH"], n1=STATE[(0.02, 150)]["co2"],
    n2=state((0.05, 150), khco3=0.05, current=150)["co2"])
BETWEEN = M.study_between(FIT, FIGS)
say("""Over the <<n>> states of Fig. 6 the CO2 lies between the two limits in <<c>> (in the other <<neg>> the computed CO2 is negative), and the pH in <<p>>.""",
    n=len(SYMBOLS6), c=BETWEEN["between_co2"], neg=BETWEEN["n_negative"], p=BETWEEN["between_pH"])
TIMES["A"] = time.time() - _t

# %% [markdown]
# ### B. The reaction with water: steady state and rest
#
# The paper pulses the current: 50 A/m² for 5 s, none for 5 s, in 0.1 M KHCO3 with a layer of 0.1 mm (p. 171, Fig. 10). While
# the current is off, the carbonate left at the electrode diffuses away or turns back into bicarbonate with CO2. In the
# paper's scheme the second path slows down in proportion to the hydroxide. The reaction with water does not.

# %%
_t = time.time()
WATER = M.run_pulse(replace(QUICK, kw=KW), phases=4)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
for a, name, d_, col in ((ax[0], "pH", f10p, "pH"), (ax[1], "co2", f10c, "co2_M")):
    a.plot(d_.t_s, d_[col], "o", ms=3, mfc="none", color="0.5", label="paper, Fig. 10 (digitised model curve)")
    a.plot(PAPER["record"]["t"], PAPER["record"][name], "C0-", lw=1.2, label="paper's scheme")
    a.plot(WATER["t"], WATER[name], "C1-", lw=1.2, label="with CO2 + H2O")
    a.set_xlabel("time, s")
ax[0].axhline(M.ph_of(M.bulk_state(0.1)[3]), color="k", ls=":", lw=0.8)
ax[0].set(ylabel="pH at the electrode", ylim=(6.5, 10.2))
ax[1].set(ylabel="CO2 at the electrode, mol/L", ylim=(0, 0.036))
ax[1].legend(fontsize=8, loc="lower right")
fig.suptitle("Current pulse: the reaction with water brings the pH close to the bulk value (dotted) within the 5 s rest", fontsize=10)
fig.tight_layout()
plt.show()

# %%
VARIANTS = [("$k_{1f}$ = 5.93e3 (paper)", None), ("$k_{1f}$ = 2.23e3 ($k_3$ of Weng et al.)", 2.23e3), ("$k_{1f}$ a factor 1.42 higher", 1.42 * M.K1F)]
rows = [[lab, f"{M.crossover_ph(k or M.K1F):.2f}"] + [f"{x:.2f}" for x in REST["rest"][k or M.K1F]] for lab, k in VARIANTS]
for lab, change in (("$D$ of Table 2 as printed", {"diff": M.D_PRINTED}), ("reference viscosity 0.890 mPa s", {"mu_ref": 0.890}),
                    ("migration added (potassium at zero flux: exact in the steady state, an approximation here)", {"migration": True})):
    r_ = [M.pulse_end(M.run_pulse(replace(QUICK, kw=k, **change)), 1)[0] if "migration" in change
          else M.rest_equilibrium_route(replace(PULSE, kw=k, **change))[1] for k in (0.0, KW)]
    rows.append([lab, f"{M.crossover_ph():.2f}"] + [f"{x:.2f}" for x in r_])
table(["one change", "pH of equal rates", "pH after 5 s of rest, paper's scheme", "with CO2 + H2O"], rows)

# %% [markdown]
# **The difference is a matter of timing.** Both schemes go back to the bulk pH. The figure follows the pH at the electrode
# through a rest that goes on, by the route with reaction (4) at equilibrium (Validation); the horizontal line is 0.3 above the
# bulk pH.

# %%
COURSE = [M.rest_course(replace(PULSE, kw=k), t_max=25.0) for k in (0.0, KW)]
RETURN = M.study_return(PULSE)
_tr = np.linspace(0.05, 16.0, 120)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for f_, col, lab, key in zip(COURSE, ("C0", "C1"), ("paper's scheme", "with CO2 + H2O"), ("return_paper_s", "return_water_s")):
    ax.plot(_tr, [f_(t) for t in _tr], color=col, label=lab)
    ax.axvline(RETURN[key], color=col, ls="--", lw=0.8)
ax.axhline(M.ph_of(M.bulk_state(0.1)[3]) + 0.3, color="k", ls=":", lw=0.8)
ax.axvline(5.0, color="0.6", lw=0.8)
ax.set(xlabel="time since the current stopped, s (grey: end of the paper's rest)", ylabel="pH at the electrode")
ax.legend(fontsize=8)
fig.suptitle("Rest after 5 s at 50 A/m², 0.1 M KHCO3: with water the pH is back sooner (dashed)", fontsize=10)
fig.tight_layout()
plt.show()

# %%
TIME_ROWS = [(t, COURSE[0](t), COURSE[1](t)) for t in (1, 2, 3, 4, 5, 7, 10, 15)]
CUR_ROWS = [(j, *[M.rest_equilibrium_route(replace(PULSE, current=float(j), kw=k))[1] for k in (0.0, KW)]) for j in (5, 10, 20, 50, 75, 100, 150)]
CONC_ROWS = [(c, *[M.rest_equilibrium_route(replace(PULSE, khco3=c, kw=k))[1] for k in (0.0, KW)]) for c in (0.02, 0.05, 0.1, 0.2, 0.5, 2.0)]
display(Markdown("The paper's pulse, one input changed at a time: pH at the electrode, paper's scheme / with CO2 + H2O, and their difference."))
for head, data in (("rest, s", TIME_ROWS), ("current, A/m² (rest 5 s)", CUR_ROWS), ("KHCO3, M (rest 5 s)", CONC_ROWS)):
    table([head, "paper's scheme", "with CO2 + H2O", "difference"], [[f"{x:g}", f"{a:.2f}", f"{b:.2f}", f"{a - b:.2f}"] for x, a, b in data])
THIN_REST = [M.rest_equilibrium_route(replace(PULSE, delta=1e-5, kw=k))[1] for k in (0.0, KW)]
SLOWER = {k: M.rest_equilibrium_route(replace(PULSE, kw=k))[1] for k in (0.026, KW / 2, 0.010, 0.0037)}
W01, S01 = STATE[("water", 0.1, 50)], STATE[(0.1, 50)]
G8 = M.Figures(SYMBOLS6, SYMBOLS8)
F8 = M.study_fig8_water(FIT, G8)
S8, S8W = F8["paper"], F8["water"]
_rec = PAPER["record"]
_off = np.flatnonzero(_rec["phase"] == 0)[-1]
say("""**Steady state.** With $k_w$ = 0.0371 1/s the CO2 at the electrode goes from <<c0:.4f>> to <<c1:.4f>> M in 0.5 M KHCO3 (pH <<p0:.2f>> to <<p1:.2f>>)
and from <<c2:.4f>> to <<c3:.4f>> M in 0.1 M (pH <<p2:.2f>> to <<p3:.2f>>): the surface is at a pH where hydroxide is the faster route. At the <<nw>> smallest currents of Fig. 8 it is not. On the
steady states of Fig. 8 the water route lowers the pH by <<lo:.2f>> to <<hi:.2f>> at the <<n>> potentials with less than 14 A/m² and by at most <<rest:.2f>> at the others. At the
first (-0.815 V, <<j8:.1f>> A/m²) the drawn pH is <<d8:.2f>>, the paper's scheme gives <<s8:.2f>>, and with the water route it is <<w8:.2f>>.

**Rest.** Five seconds after the current stops the paper's scheme gives pH <<r0:.2f>> (printed: 8.31) and the scheme with water <<r1:.2f>>; the bulk is at <<rb:.2f>>.
At switch-off the paper's scheme holds <<co3:.0f>> mM carbonate at the electrode against <<oh:.2f>> mM hydroxide. The reaction with water converts $k_w C$, <<kc:.1f>> mM per
second at the bulk CO2. The two schemes are back within 0.3 of the bulk pH after <<t0:.1f>> and <<t1:.1f>> s.
With both constants of Weng et al. the rest ends at <<a1:.1f>> instead of <<a0:.1f>>.
The two routes are equally fast at pH <<cross:.2f>>, which needs no model: it is $k_w/k_{1f}$. A crossover at pH 7.4 would need $k_w$ = <<k74:.1e>> 1/s, <<f74:.0f>> times
less than the constant of Weng et al. A smaller constant still acts: 0.026 1/s gives the same rest pH (<<k26:.2f>>), half the constant gives <<khalf:.2f>>, 0.010 gives <<k10:.2f>>, and
0.0037, ten times less, gives <<k04:.2f>>.

**When the difference opens.** The CO2 that water can convert in a rest of length $t$, $k_w C_b t$, over the carbonate left at the electrode in the paper's scheme is
<<g3:.1f>> after 3 s and <<g4:.1f>> after 4 s; the difference goes from <<d3:.2f>> to <<d4:.2f>>. The ratio gives the order of magnitude of the onset, not the size of the difference.

**The size depends on the case.** In the paper's pulse the difference at one time is largest at rests of about 4 to 7 s (<<d4:.2f>>, <<d5:.2f>> and <<d7:.2f>> at 4, 5 and 7 s) and is
<<d15:.2f>> at 15 s. At the end of a 5 s rest it is smaller than the <<d5:.2f>> of the paper's pulse in the other cases of the current and concentration tables: at higher currents, where the fall only comes
later, at lower currents and in weaker solutions, where the paper's scheme is closer to the bulk pH as well, and in stronger solutions, where the pH with water is itself still clearly above the bulk value. In a layer of
0.01 mm both schemes are at pH <<th0:.2f>> and <<th1:.2f>> after 5 s, the bulk value.

The paper gives another reason why the swing "could be higher" in reality: "our model does not include the formation of copper oxides, which would consume local hydroxide
ions" (p. 171). From the pulse it reports a mean CO2 at the electrode above the steady state (0.0263 against 0.0181 M) and a pH that varies over almost 1.5 units. With the
water reaction the mean is <<mean:.4f>> M against <<steady:.4f>> M in the steady state with the water reaction, and from the end of the current to the end of the rest the pH
falls by <<sw:.1f>> instead of <<sp:.1f>>. **No measurement on this page decides between the two rest values.**
""", c0=HEAD["base_co2"], c1=HEAD["water_co2"], p0=HEAD["base_pH"], p1=HEAD["water_pH"], c2=S01["co2"], c3=W01["co2"], p2=S01["pH"], p3=W01["pH"],
    lo=F8["fig8_drop_small_min"], hi=F8["fig8_drop_small_max"], n=F8["n_small"], rest=F8["fig8_drop_rest_max"],
    nw=int((S8W[:, 0] < HEAD["crossover_pH"]).sum()), j8=sum(SYMBOLS8[0]["mix"].values()), d8=SYMBOLS8[0]["pH"], s8=S8[0, 0], w8=S8W[0, 0], r0=PAPER["pulse_rest_pH"], r1=REST["water_rest_pH"],
    co3=1e3 * _rec["co3"][_off], oh=1e3 * _rec["oh"][_off], kc=1e3 * KW * PULSE.co2_bulk, t0=RETURN["return_paper_s"], t1=RETURN["return_water_s"],
    a0=REST["rest"][2.23e3][0], a1=REST["rest"][2.23e3][1], khalf=SLOWER[KW / 2],
    rb=M.ph_of(M.bulk_state(0.1)[3]), cross=HEAD["crossover_pH"], k74=M.K1F * 10**-6.6, f74=KW / (M.K1F * 10**-6.6), k26=SLOWER[0.026], k10=SLOWER[0.010], k04=SLOWER[0.0037],
    **{f"g{t}": KW * PULSE.co2_bulk * t / np.interp(5 + t, _rec["t"][_rec["phase"] == 1], _rec["co3"][_rec["phase"] == 1]) for t in (3, 4)},
    **{f"d{t}": a - b for t, a, b in TIME_ROWS if t in (3, 4, 5, 7, 15)}, th0=THIN_REST[0], th1=THIN_REST[1],
    mean=M.pulse_mean_co2(WATER, 4), steady=W01["co2"], sw=M.pulse_end(WATER, 0)[0] - M.pulse_end(WATER, 1)[0],
    sp=PAPER["pulse_on_pH"] - PAPER["pulse_rest_pH"])
TIMES["B"] = time.time() - _t

# %% [markdown]
# ### C. The drawn results and two printed inputs
#
# Neither point is an error in the paper's results: Figs. 6a, 8 and 10 follow from the corrected inputs.
#
# 1. **Hydrogen.** The printed Eq. 16 leaves out a term that the paper's own calculation has. On p. 168 hydrogen evolution "results in a
#    local pH shifting from the bulk value of 6.81 to close to pH 9".
# 2. **Table 2** lists the two values under each other's heading. Weng et al. (2018), Table 1, print 1.185e-5 cm²/s for HCO$_3^-$ and 0.923e-5 for
#    CO$_3^{2-}$; Gupta et al. print 9.23e-10 m²/s under HCO$_3^-$ and 1.19e-9 under CO$_3^{2-}$. The page has this one printed source for the order.
#
# Other inconsistencies in print: Table 1 labels the reverse constant of reaction (4) $k_{1f}/K_2$, its value is $k_{2f}/K_2$; p. 171 names
# Table 2 for the product mix of Table 3; Fig. 11 draws other pulse values than p. 171 prints.
#
# The table gives the largest pH gap between model and figure. $k_{2f}$ is taken as printed (1e8, "assumed") and then fitted, one number for each row, to all of Figs. 6
# and 8 with equal weights (0.01 pH, 1 % CO2; CHOSEN). Fig. 10 is in no fit. The digitised pH is good to about 0.01 (Figs. 6 and 8) and 0.02 (Fig. 10).

# %%
_t = time.time()


def score(case):
    """Largest pH gaps on Figs. 6a, 6b, 8 and 10, and the largest relative CO2 gap on Fig. 8."""
    g6, g8, c8 = FIGS.gaps(case)
    p = M.run_pulse(replace(case, khco3=0.1, n=60), phases=4, dt_max=0.2)
    g10 = M.pulse_at(p, f10p.t_s, "pH") - f10p.pH.to_numpy()
    return [float(np.abs(g).max()) for g in (g6[IN_A], g6[~IN_A], g8, g10, c8)]


def score_row(label, case, k2f):
    q = score(case)
    return [label, k2f] + [f"{x:.3f}" for x in q[:4]] + [f"{100 * q[4]:.1f} %"], q


INPUTS = [("as printed", replace(FIT, diff=M.D_PRINTED, hydrogen=False)), ("hydrogen counted", replace(FIT, diff=M.D_PRINTED)),
          ("hydrogen counted, Table 2 interchanged", FIT)]
rows, SCORE = [], {}
for lab, case in INPUTS:
    r_, SCORE[lab, "1e8"] = score_row(lab, case, "1e8")
    rows.append(r_)
for lab, case in INPUTS:
    x_, _, _ = FIGS.fit(lambda p: replace(case, k2f=10 ** p[0]), [8.5], ([7], [10.0]))
    edge = " (at the lower bound of the fit)" if x_[0] < 7.01 else ""
    r_, SCORE[lab, "fit"] = score_row(lab, replace(case, k2f=10 ** x_[0]), f"fitted: {10 ** x_[0]:.1e}{edge}")
    rows.append(r_)
RIVALS = [("Table 2 as printed; $k_{2f}$, all $D$, $k_{1f}$, $K_2$ fitted",
           lambda p: replace(FIT, k2f=10 ** p[0], diff=tuple(p[1] * d for d in M.D_PRINTED), k1f=M.K1F * p[2], k2=M.K2 * p[3]),
           [8.5, 1.0, 0.9, 1.0], ([7, .3, .1, .1], [10.0, 3, 10, 10])),
          ("no hydrogen, Table 2 interchanged; $k_{2f}$, all $D$, $k_{1f}$ fitted",
           lambda p: replace(FIT, hydrogen=False, k2f=10 ** p[0], diff=tuple(p[1] * d for d in M.D_INTERCHANGED), k1f=M.K1F * p[2]),
           [8.5, 0.8, 0.5], ([7, .2, .05], [10.0, 4, 10]))]
for lab, make, start, bounds in RIVALS:
    x_, _, _ = FIGS.fit(make, start, bounds)
    r_, SCORE[lab] = score_row(lab, make(x_), f"fitted: {10 ** x_[0]:.1e}")
    rows.append(r_)
DRAWN_GAP = max(SCORE[INPUTS[2][0], "1e8"][i] for i in (0, 2, 3))
OTHER6 = M.study_fig6_other(BASE, FIGS)
table(["inputs", "$k_{2f}$, 1/(M s)", "Fig. 6a", "Fig. 6b", "Fig. 8 pH", "Fig. 10 pH", "Fig. 8 CO2"], rows)
FREE = M.study_free_fit(FIT, FIGS)
FREE2 = M.study_free_fit(FIT, FIGS, start=(8.5, 0.923, 1.19, 1.0))
CORR = M.study_corrections(FIT, FIGS)
SCAN = [float(np.abs(FIGS.ph6(replace(INPUTS[1][1], k2f=k)) - [q[4] for q in SYMBOLS6]).max()) for k in np.geomspace(1e7, 1e10, 13)]
_b, _p = SCORE[INPUTS[2][0], "fit"], SCORE[INPUTS[1][0], "fit"]
say("""With both corrections and nothing fitted the model is within <<a:.3f>> pH of all 14 symbols of Fig. 6a; as printed the largest gap is <<z:.2f>>. Fig. 6b (0.01 mm) is
then missed by up to <<b1:.3f>>. That depends on $k_{2f}$ or on the paper's mesh, which is not printed; this is not decided here. One fitted $k_{2f}$ brings both panels within <<b6:.3f>> with the
interchanged order. With the printed order the largest gap stays at <<p6:.3f>> or more for every one of 13 values of $k_{2f}$ from 1e7 to 1e10.
The match holds for the CHOSEN reference viscosity: the paper gives the coefficients at 25 °C (p. 163), and with the viscosity of water at 25 °C, 0.890 mPa s, the largest
gap on Fig. 6a is <<vw:.2f>>. With hydrogen counted and Table 2 as printed, Fig. 6b is missed by <<bh:.3f>>.

**Fig. 3.** For the base case the page computes <<f3:.4f>> M CO2 at the electrode; with Eq. 16 as printed it computes <<f3h:.4f>> M and with Table 2 as printed <<f3d:.4f>> M
(Fig. 3 ends at about 0.0246 M, read by eye).

**Other constants free.** With Table 2 as printed and four other constants fitted, Figs. 6 and 8 come within <<r1:.3f>>, but Fig. 10, which was not
fitted, is missed by <<r2:.2f>>. Without hydrogen and with three constants fitted, Fig. 8 is still missed by <<r3:.2f>>.

**Coefficients left free.** A fit of $k_{2f}$, both ion coefficients and the reference viscosity gives $D$ = <<db:.3f>> ± <<eb:.3f>> for bicarbonate and <<da:.3f>> ± <<ea:.3f>> for carbonate (1e-9 m²/s; formal standard
errors), from either order as the start (the ratio differs by less than 1e-3), and a reference viscosity <<mu:.3f>> times 1.003. Weng et al. have 1.185 and 0.923.

The printed pulse values, 9.79 and 8.31 and a mean CO2 of 0.0263 M, compare with <<q1:.2f>>, <<q2:.2f>> and <<q3:.4f>> M. The paper gives no averaging interval; 0 to 20 s is CHOSEN (0 to 10 s
gives <<q4:.4f>>). The steady 0.0181 M of p. 171 is the 0.1 M case of Fig. 7. Fig. 7 does not print the shares of formate and CO, so it gives a range, not a test to three digits; that the water column of table A also has <<wt:.4f>> M is no evidence for the water route, because the mix differs.
""", a=SCORE[INPUTS[2][0], "1e8"][0], z=SCORE["as printed", "1e8"][0], b1=SCORE[INPUTS[2][0], "1e8"][1], b6=np.ceil(1e3 * max(_b[:2])) / 1e3, p6=np.floor(1e3 * min(SCAN)) / 1e3,
    r1=np.ceil(1e3 * max(SCORE[RIVALS[0][0]][:3])) / 1e3, r2=SCORE[RIVALS[0][0]][3], r3=SCORE[RIVALS[1][0]][2], db=FREE["x"][1], eb=FREE["err"][1], da=FREE["x"][2], ea=FREE["err"][2],
    mu=FREE["x"][3], vw=OTHER6["fig6a_water_viscosity"], bh=OTHER6["fig6b_with_hydrogen"], f3=HEAD["base_co2"],
    f3h=STATE[("no h2", 0.5, 50)]["co2"], f3d=STATE[("printed D", 0.5, 50)]["co2"], wt=STATE[("water", 0.1, 50)]["co2"], q1=PAPER["pulse_on_pH"], q2=PAPER["pulse_rest_pH"], q3=PAPER["pulse_mean_co2"], q4=M.pulse_mean_co2(PAPER["record"], 2))
assert abs(FREE["free_fit_ratio"] - FREE2["free_fit_ratio"]) < 1e-3

# %%
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
_x = np.geomspace(0.02, 2, 13)
for a, pan, dl in ((ax[0], "a", 1e-4), (ax[1], "b", 1e-5)):
    for j, mk in ((50, "D"), (150, "s")):
        q = f6[(f6.panel == pan) & (f6.current_A_m2_or_bulk.astype(float) == j)]
        a.semilogx(q.c_khco3_M, q.pH, mk, ms=5, mfc="none", color="k", label=f"paper, {j} A/m² (digitised)")
        for lab, change, st in (("both corrections, fitted $k_{2f}$", {"k2f": CORR["k2f_corrected"]}, "C0-"), ("inputs as printed", {"diff": M.D_PRINTED, "hydrogen": False}, "C3--")):
            a.semilogx(_x, [M.surface_state(replace(FIT, khco3=c, current=j, delta=dl, **change))["pH"] for c in _x], st, lw=1.2, label=lab if j == 50 else None)
    a.set(xlabel="KHCO3, mol/L", title=f"Fig. 6{pan}, layer of {1e3 * dl:g} mm")
ax[0].set_ylabel("pH at the electrode")
ax[0].legend(fontsize=7)
fig.tight_layout()
plt.show()

E8 = f8.E_V_SHE.to_numpy()
_m = (f8.j_ch4_A_m2.to_numpy() > 0) & (E8 > -1.45)


def tafel(ph):
    """Tafel slope of methane (mV per decade) with its current multiplied by [H+]bulk/[H+]local."""
    y = np.log10(f8.j_ch4_A_m2.to_numpy()[_m]) + ph[_m]
    return -1e3 / np.polyfit(E8[_m], y, 1)[0]


say("""One conclusion of the paper can be checked with these states: the Tafel slope of methane corrected with the surface pH (printed: 50 mV per decade, p. 169, without the point at -1.46 V) is
<<t0:.0f>> mV with both corrections and <<t1:.0f>> mV with the water route added.""", t0=tafel(S8[:, 0]), t1=tafel(S8W[:, 0]))
TIMES["C"] = time.time() - _t

# %% [markdown]
# ## Validation
#
# **Which check is independent of what.** The check table (`data/check_values.csv`) was computed before the page. Its steady rows come from collocation (`solve_bvp`) in another coordinate, its limits from
# algebra, and its pulse rows from finite volumes with a BDF integrator. The rows with "water" and those of the pulse with another $k_{1f}$ come from a third code, also finite volumes with backward Euler and step doubling: they are the same scheme as the page's and guard the transcription. The
# independent test of the rest pH is the second route below.
#
# **Second route for the rest.** Reaction (4) is put at equilibrium, which leaves three unknowns; uniform mesh, method of lines, `scipy`'s BDF, no pymrm. It shares the equations and constants with the first route, not the
# discretisation. During the current it lacks the 10 nm layer of reaction (4) and is lower there; at the end of the rest that layer is gone.

# %%
_t = time.time()
LIM = M.study_limits(BASE)
LIM8 = M.study_limits(BASE, k2f_fast=M.K2F, k2f_slow=M.K2F)
SECOND = M.study_second_route(PULSE)
SECOND0 = M.study_second_route(PULSE, kw=0.0, kw_second=0.0)
THINBASE = replace(BASE, delta=1e-5)
GRID = M.study_grid(THINBASE)
GRID_U = M.study_grid(THINBASE, h_finest=0)
_more = M.study_grid(THINBASE, h_finest=1.25e-10, ns=(200, 400, 800, 1600, 3200))
WPULSE = replace(PULSE, kw=KW, n=60)
TIMEO = M.study_time(WPULSE)
_ref_thin = _ref["pH_0.5M_50A_10um"]
print("pH after 5 s of rest, four species / reaction (4) at equilibrium: "
      f"paper's scheme {SECOND0['routes'][0]:.4f} / {SECOND0['routes'][1]:.4f}, with CO2 + H2O {SECOND['routes'][0]:.4f} / {SECOND['routes'][1]:.4f}")
print(f"finite volumes with k1f x 1e8 against the equilibrium limit: {LIM['limit_gap_equilibrium']:.1e} pH; with k1f x 1e-7 against no reaction: {LIM['limit_gap_none']:.1e} pH")
print(f"  both with reaction (4) fast (k2f 1e13 and 1e12), as the limits assume; with k2f = 1e8 the gaps are {LIM8['limit_gap_equilibrium']:.3f} and {LIM8['limit_gap_none']:.3f}")
print("grid, layer of 0.01 mm, n = 50 to 800, stretched: pH " + ", ".join(f"{v:.6f}" for v in GRID["grid_values"]))
print("  self-convergence orders " + ", ".join(f"{o:.2f}" for o in GRID["grid_orders"]) + "; uniform mesh " + ", ".join(f"{o:.2f}" for o in GRID_U["grid_orders"]))
print("  error against the collocation value, orders " + ", ".join(f"{o:.2f}" for o in np.log2(np.abs((GRID["grid_values"][:-1] - _ref_thin) / (GRID["grid_values"][1:] - _ref_thin)))))
print(f"  extrapolated {GRID['grid_limit']:.6f}, collocation {_ref_thin:.6f}")
print("  two more levels, n = 200 to 3200: self-convergence orders " + ", ".join(f"{o:.2f}" for o in _more["grid_orders"]))
print(f"  a Newton tolerance of 1e-1 instead of 1e-9 moves the pH by less than 1e-3 of the finest grid difference (here {GRID['newton_share']:.0e})")
print("time steps, whole schedule refined by 2, largest step 0.4 to 0.05 s: orders of the rest pH " + ", ".join(f"{o:.2f}" for o in TIMEO["time_orders"]) + f", estimated error at the finest {abs(TIMEO['time_error']):.0e} pH")
_bal = PAPER["record"]["balance"]
assert _bal.max() < 1e-12
print(f"carbon and alkalinity balances over the pulse of 4 phases (identity of the time scheme): close to below 1e-12 mol/m2 (here {_bal[0]:.0e} and {_bal[1]:.0e}), "
      f"against {BASE.current * 5 / M.FARADAY:.1e} mol/m2 of charge per cathodic phase")
TIMES["validation"] = time.time() - _t

# %%
say("""**One window was missed.** The plan of this page set 1.8 to 2.2 for the last self-convergence order on the stretched mesh with 50 to 800 cells. The measured order is <<o:.2f>>, so the
window is missed and the claim below records the order itself. The error falls faster than second order on this ladder, and on two finer levels the order is <<o2:.2f>>. The extrapolated pH agrees with
the collocation value to <<g:.0e>>. A uniform mesh with 800 cells is still <<u:.3f>> pH off.""", o=GRID["grid_order"], o2=_more["grid_order"], g=abs(GRID["grid_limit"] - _ref_thin), u=abs(GRID_U["grid_values"][-1] - _ref_thin))

# %% [markdown]
# **Claims and the defects that move them.** The thresholds were set by the plan of this page when its planning values were known, so passing them shows that the page
# reproduces those calculations, not that the thresholds were risky. The exception is the window of the time order, which the page set itself, knowing the order of the
# first three levels; the levels and their orders are printed above. The hydroxide per electron is an identity of the electron count. The balances above are identities of
# the time scheme.

# %%
CH = "chosen"
PLAN = "threshold of the page's plan, set with the planning value known"
SPEC = [
    ("oh_per_electron", "bound", dict(min=0.95 - 1e-12, max=0.95 + 1e-12, basis="identity", note="electron count of Table 3 with hydrogen; zero gap by construction")),
    ("base_co2", "value", dict(rtol=2e-3, unit="mol/L")), ("base_pH", "value", dict(rtol=3e-4)),
    ("equilibrium_co2", "value", dict(rtol=2e-3, unit="mol/L")), ("equilibrium_pH", "value", dict(rtol=3e-4)),
    ("none_co2", "value", dict(rtol=2e-3, unit="mol/L")), ("none_pH", "value", dict(rtol=3e-4)),
    ("water_co2", "value", dict(rtol=2e-3, unit="mol/L")), ("water_pH", "value", dict(rtol=3e-4)),
    ("crossover_pH", "value", dict(rtol=1e-6)),
    ("return_paper_s", "value", dict(rtol=0.01, unit="s", note="second route, rest goes on beyond 5 s")),
    ("return_water_s", "value", dict(rtol=0.01, unit="s", note="second route, rest goes on beyond 5 s")),
    ("fig8_drop_small_min", "value", dict(rtol=0.03)), ("fig8_drop_small_max", "value", dict(rtol=0.03)), ("fig8_drop_rest_max", "value", dict(rtol=0.05)),
    ("between_co2", "value", dict(rtol=1e-9)), ("between_pH", "value", dict(rtol=1e-9)),
    ("drawn_gap", "value", dict(rtol=0.05)), ("fig6b_gap", "value", dict(rtol=0.02)), ("fig6b_with_hydrogen", "value", dict(rtol=0.02)),
    ("fig6a_water_viscosity", "value", dict(rtol=0.02)),
    ("colloc_gap_pH", "bound", dict(max=1e-3, basis=CH, note=PLAN)),
    ("colloc_gap_co2", "bound", dict(max=5e-3, basis=CH, note=PLAN)),
    ("position", "bound", dict(min=0.21, max=0.23, basis=CH, note=PLAN)),
    ("limit_gap_equilibrium", "bound", dict(max=1e-2, basis=CH, note=PLAN)),
    ("limit_gap_none", "bound", dict(max=1e-2, basis=CH, note=PLAN)),
    ("fig6a_gap", "bound", dict(max=0.04, basis=CH, note=PLAN)),
    ("fig6a_as_printed", "value", dict(rtol=0.02)), ("fig6a_with_hydrogen", "value", dict(rtol=0.02)),
    ("fig6_fitted_corrected", "value", dict(rtol=0.05)), ("fig6_fitted_printed", "value", dict(rtol=0.05)),
    ("free_fit_ratio", "bound", dict(min=1.1, basis=CH, note=PLAN)),
    ("pulse_gap_on", "bound", dict(max=0.02, basis=CH, note=PLAN)), ("pulse_gap_rest", "bound", dict(max=0.02, basis=CH, note=PLAN)),
    ("pulse_gap_mean", "bound", dict(max=2e-4, basis=CH, note=PLAN)),
    ("pulse_rest_pH", "value", dict(rtol=5e-4)), ("water_rest_pH", "value", dict(rtol=5e-4)),
    ("rest_drop_min", "bound", dict(min=0.5, basis=CH, note=PLAN)),
    ("rest_drop_half_molar", "value", dict(rtol=0.02, note="second route, 0.5 M KHCO3, otherwise the paper's pulse")),
    ("route_gap", "bound", dict(max=0.01, basis=CH, note=PLAN)),
    ("grid_order", "value", dict(rtol=0.02, note="misses the planned window 1.8 to 2.2")),
    ("newton_share", "bound", dict(max=1e-3, basis="tolerance", note="change of the pH from the Newton tolerance over the finest grid difference")),
    ("time_order", "bound", dict(min=1.8, max=2.2, basis="theory", note="backward Euler with step doubling and extrapolation")),
]
RESULT = {**RETURN, **F8, **BETWEEN, **OTHER6, "drawn_gap": DRAWN_GAP, **HEAD, **LIM, **M.study_fig6a(BASE, FIGS), **CORR, **FREE, **PAPER, **REST, **SECOND, **GRID, **TIMEO, **M.study_half_molar(PULSE)}
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(RESULT[name]), **opt)
for literal, name in (("0.0247", "base_co2"), ("0.0052", "equilibrium_co2"), ("0.0302", "none_co2"), ("0.0230", "water_co2"),
                      ("8.8", "crossover_pH"), ("6.9", "water_rest_pH"), ("8.3", "pulse_rest_pH"),
                      ("4.0", "return_water_s"), ("10.5", "return_paper_s"), ("0.05", "drawn_gap")):
    claims.says(literal, name)

# %%
_t = time.time()
ROWS = [  # (injected defect, study rerun with it)
    ("Eq. 16 as printed (no hydrogen), steady", lambda: M.study_steady(replace(BASE, hydrogen=False), REFS)),
    ("Eq. 16 as printed (no hydrogen), pulse", lambda: M.study_pulse(replace(QUICK, hydrogen=False))),
    ("Eq. 16 as printed (no hydrogen), Fig. 6a", lambda: M.study_fig6a(replace(BASE, hydrogen=False), FIGS)),
    ("Table 2 as printed, steady", lambda: M.study_steady(replace(BASE, diff=M.D_PRINTED), REFS)),
    ("Table 2 as printed, pulse", lambda: M.study_pulse(replace(QUICK, diff=M.D_PRINTED))),
    ("Table 2 as printed, Fig. 6a", lambda: M.study_fig6a(replace(BASE, diff=M.D_PRINTED), FIGS)),
    ("reference viscosity 0.890, steady", lambda: M.study_steady(replace(BASE, mu_ref=0.890), REFS)),
    ("reference viscosity 0.890, Fig. 6a", lambda: M.study_fig6a(replace(BASE, mu_ref=0.890), FIGS)),
    ("reference viscosity 0.890, corrections", lambda: M.study_corrections(replace(FIT, mu_ref=0.890), FIGS)),
    ("k1f = 2230", lambda: M.study_steady(replace(BASE, k1f=2.23e3), REFS)),
    ("k1f ten times higher", lambda: M.study_steady(replace(BASE, k1f=10 * M.K1F), REFS)),
    ("k1f x 100 instead of x 1e8, x 1e-2 instead of x 1e-7", lambda: M.study_limits(BASE, fast=1e2, slow=1e-2)),
    ("limits compared with k2f = 1e8", lambda: M.study_limits(BASE, k2f_fast=M.K2F, k2f_slow=M.K2F)),
    ("free fit to points computed with Table 2 as printed", lambda: M.study_free_fit(FIT, FIGS, made_with=replace(FIT, diff=M.D_PRINTED))),
    ("kw = 0.0037, rest", lambda: M.study_rest(QUICK, kw=0.0037, k1fs=(M.K1F,))),
    ("kw = 0.0037, rest in 0.5 M", lambda: M.study_half_molar(PULSE, kw=0.0037)),
    ("sensitivity: half the constant kw, return times", lambda: M.study_return(PULSE, kw=KW / 2)),
    ("sensitivity: k1f = 2230 of Weng et al., return times", lambda: M.study_return(PULSE, k1f=2.23e3)),
    ("kw = 0.0037, Fig. 8", lambda: M.study_fig8_water(FIT, G8, kw=0.0037)),
    ("reaction (4) fast (k2f = 1e13), Fig. 6 states", lambda: M.study_between(replace(FIT, k2f=1e13), FIGS)),
    ("half the current, Fig. 6 states", lambda: M.study_between(FIT, FIGS, current_factor=0.5)),
    ("Eq. 16 as printed, Fig. 6b", lambda: M.study_fig6_other(replace(BASE, hydrogen=False), FIGS)),
    ("sensitivity: reference viscosity 1.003 in the 0.890 run", lambda: M.study_fig6_other(BASE, FIGS, mu_water=1.003)),
    ("sensitivity: reference viscosity 0.890, drawn figures", lambda: {"drawn_gap": max(score(replace(FIT, mu_ref=0.890))[i] for i in (0, 2, 3))}),
    ("CO2 + H2O in the four-species route only", lambda: M.study_second_route(QUICK, kw_second=0.0)),
    ("uniform mesh", lambda: M.study_grid(THINBASE, h_finest=0)),
    ("Newton stopped after its first step", lambda: M.study_grid(THINBASE, tol_loose=1e6)),
    ("time steps without extrapolation", lambda: M.study_time(WPULSE, extrapolate=False)),
]
claims.define_rows([lab for lab, _ in ROWS])
names = [n for n, _, _ in SPEC]
TABLE = []
for lab, study in ROWS:
    broken = study()
    for name in names:
        if name in broken:
            TABLE.append((lab, name, float(broken[name]), claims.breaks(lab, name, float(broken[name]))))
for lab, _ in ROWS:
    hit = [f"{n} {x:.4g}" for r_, n, x, c_ in TABLE if r_ == lab and c_]
    print(f"{lab:<54} fails {len(hit):2d}: " + "; ".join(hit[:4]))
_open = sorted(set(names) - {n for _, n, _, c_ in TABLE if c_})
print(f"\n{len(ROWS)} rows; {len(names) - len(_open)} of {len(names)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
TIMES["break table"] = time.time() - _t
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** What the authors' program contained. That the paper's figures or conclusions are at fault. That either
# rest pH is what a real electrode shows. Which temperature the constant of Weng et al. belongs to. Why Fig. 6b and Fig. 11 differ from the text and the model.

# %% [markdown]
# ## What pymrm adds
#
# Four coupled species with a mesh refined at the wall, steady and with a pulsed current, in one Newton system: the same operators and the same exact Jacobian serve both, and the second slow step
# is one more term in the rate. The physics is the paper's plus one published rate constant.
#
# Part of the message needs no model. The two limits are closed form, and the pH at which water takes over is a division, $k_w/k_{1f}$. The model is needed for where the electrode lies between
# the limits and for how soon the pH falls during a rest. That CO2 reacts slowly, that hydrogen evolution raises the pH, and that stirring, buffer and current matter is in the paper; that hydroxide is the
# faster route at high pH is textbook knowledge.

# %% [markdown]
# ## Reuse
#
# Set a `Case` and run it: `surface_state` for a steady current, `limits` for the two bounds, `run_pulse` for a pulse. The cell below does this for 1 M KHCO3, 100 A/m² and a layer of 0.06 mm, with a pulse of 2 s on and 3 s off.

# %%
MINE = M.Case(khco3=1.0, current=100.0, delta=6e-5, kw=M.KW_WENG)
_s, _l = M.surface_state(MINE), M.limits(MINE)
_p = M.run_pulse(MINE, t_on=2.0, t_off=3.0)
print(f"steady: CO2 {_s['co2']:.4f} M, pH {_s['pH']:.2f}; limits {_l['equilibrium']['co2']:.4f} and {_l['none']['co2']:.4f} M")
print(f"after 2 s on: pH {M.pulse_end(_p, 0)[0]:.2f}; after 3 s off: pH {M.pulse_end(_p, 1)[0]:.2f} "
      f"(second route {M.rest_equilibrium_route(MINE, 2.0, 3.0)[1]:.2f}; bulk {M.ph_of(M.bulk_state(1.0)[3]):.2f})")

# %% [markdown]
#
# %%
# The CO2 of the gas is an input: 10 % CO2 instead of 101.3 kPa, at 5 A/m² in 0.5 M KHCO3.
_g = M.Case(current=5.0, kw=M.KW_WENG)
for lab_, case_ in (("101.3 kPa CO2", _g), ("10 % CO2", replace(_g, co2_bulk=0.1 * M.CO2_BULK))):
    q_ = M.surface_state(case_)
    print(f"{lab_}: CO2 at the electrode {q_['co2']:.4f} M, pH {q_['pH']:.2f}")

# %% [markdown]
# **What you must supply:**
#
# - the thickness of the layer. It is a property of your stirring, not of the solution, and the result depends on it strongly;
# - your product mix as pairs, with hydrogen: `mix=(("CO", 0.9), ("H2", 0.1))`;
# - the CO2 in the bulk, `co2_bulk` in mol/L. The default is 0.0342 M (101.3 kPa CO2, 25 °C);
# - rate and equilibrium constants at your temperature. The defaults are for 25 °C, `ph_of` takes 1e-14 for the ion product of water, and the temperature of $k_w$ is unchecked;
# - the viscosity `mu` of your solution (mPa s) if it is not KHCO3 up to 2 M (the table ends there).
#
# **Keep the reaction with water** (`kw=M.KW_WENG`; the default 0 is the paper's scheme) in the model: it costs one term. In a steady state it lowers the pH most at small currents (Fig. 8), but the CO2 most at intermediate ones. In a rest it changes when the pH falls to that of
# the bulk, so the difference rises to a maximum during the rest and is small once both schemes are back: run your own pulse with and without `kw`. How large it is at a given time depends on the solution, the current and the layer (tables in B). Look at the
# sign of the surface CO2: a negative value means that the layer cannot supply the current with that product mix. Migration (`migration=True`) matters for weak solutions at high current.
#
# **Related pages:** `J3.11` (the same kind of layer on silver, with both CO2 reactions, migration and electrode kinetics), `J3.1` (electrode kinetics alone), `F3.1` (the Hatta number), `F3.5` (reversible
# reactions of CO2 with amines in a film).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

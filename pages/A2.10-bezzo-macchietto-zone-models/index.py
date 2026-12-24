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
# title: "Bezzo and Macchietto (2004): zone models from a flow field, their spread and the rate of a slow reaction"
# description: "By the printed means and standard deviations, zone models drawn from the dissipation rate overstate the early rate of a slow reaction between old and new fluid in a computed tank flow; seven of the nine printed rms errors are smaller than the difference of the printed standard deviations, which the printed formula does not allow."
# categories: [sec:A, struct:S1, struct:S6, tier:T2, data:tier2]
# date: 2026-12-24
# ---
#
# # Bezzo and Macchietto (2004): zone models from a flow field, their spread and the rate of a slow reaction
#
# **Catalog ID:** `A2.10` · **Structures:** `S1`, `S6` · **Tier:** T2

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A2.10-bezzo-macchietto-zone-models"  # equals the page directory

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
# Imports. pymrm (in model.py): the convection, gradient, divergence and coefficient operators,
# newton, checks.observed_orders and checks.check_jacobian.
import contextlib
import io
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def fill(text, **v):
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``, else from the results ``B``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name] if name in v else B[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# A computed flow field (CFD) of a tank has many thousands of cells. That is too much for a process model with
# many reactions, so the field is often replaced by a network of well-mixed zones with the flows between them. Bezzo and
# Macchietto give algorithms that draw the zones automatically: a zone is a connected set of cells in which
# chosen properties stay within a tolerance. They test three networks of about a hundred zones on a step of
# tracer in the feed of a tank, with five numbers per time: the mean, the standard deviation, the third
# moment, and an absolute and a relative error against the CFD field.
#
# - **Case 1:** zones from the turbulent dissipation rate, inside strongly connected parts of the flow (105 zones, p. 519).
# - **Case 2:** zones from the dissipation rate alone (102 zones, p. 519).
# - **Case 3:** zones from the tracer field itself at 100, 200, 400 and 600 s (103 zones, p. 519); the same tracer run is the reference of the comparison.
#
# The paper concludes that Case 3 has "the best accuracy" (p. 521), that Cases 1 and 2 "result in too high a
# degree of mixing" and that their mixing simulation is "definitely incorrect" (p. 522). It adds that they are
# "capable of reproducing the general shape of the distribution" (p. 522), and that for other processes the
# distribution of a property such as the dissipation rate may matter more than the mixing phenomena (p. 518). The
# page puts numbers on the conclusion, tests the printed error against its own definition, and works out what the
# lost spread means for a reaction.

# %% [markdown]
# ## The published model
#
# For cells $c$ of volume $V_c$ and mass fraction $x_c$ of the injected species B, the paper defines (p. 517, no numbers)
#
# $$\bar x = \frac{\sum x_c V_c}{\sum V_c},\qquad \sigma = \left(\frac{\sum (x_c-\bar x)^2 V_c}{\sum V_c}\right)^{0.5},\qquad
# \varepsilon = \left(\frac{\sum (x_{c,hy}-x_{c,cfd})^2 V_c}{\sum V_c}\right)^{0.5},\qquad \varepsilon_r = \varepsilon/\bar x_{cfd}$$
#
# with hy the zone (hybrid) model and cfd the field. A zone with holdup $M_i$ obeys (Eqs. 5 to 7, p. 519)
#
# $$\frac{dM_i}{dt} = \sum_p \left(F_p^{in}x_{ip}^{in} - F_p x_i\right),\qquad M_T = M_A + M_B,\qquad x_i M_T = M_i ,$$
#
# where the flow between two zones is the sum of the cell-face flows in each direction (Eq. 19, p. 525). Eq. 5 has
# flows only, no dispersion between zones. A perfectly mixed tank gives $x = x^{in}(1-e^{-Ft/M_T})$ (Eq. 9).
#
# **Two relations used on this page.** Both are elementary identities, not results of the paper.
#
# 1. For any two fields on the same cells with the same weights,
#    $\varepsilon^2 = (\Delta\bar x)^2 + \sigma_{hy}^2 + \sigma_{cfd}^2 - 2\,\mathrm{cov}$ and
#    $|\mathrm{cov}| \le \sigma_{hy}\sigma_{cfd}$, so
#    $$\varepsilon \ge L = \sqrt{(\Delta\bar x)^2 + (\Delta\sigma)^2} \ge |\Delta\sigma| .$$
#    $L$ is the *floor* of the error.
# 2. With $x_A = 1 - x_B$ the volume average of the product is $\overline{x_A x_B} = \bar x(1-\bar x) - \sigma^2$. This is the
#    mean rate of a slow second-order reaction between the old fluid (A) and the new fluid (B).
#
# | symbol | meaning | name in the code |
# |---|---|---|
# | $\bar x, \sigma$ | mean and standard deviation | `mean`, `sigma` |
# | $\varepsilon$ | printed error, or the rms difference of two fields | `eps`, `rms` |
# | $L$ | floor of the error | `error_floor` |
# | $\Delta P$ | tolerance of a zone | `ZONING_TOL`, `strain_tol` |
# | $\psi$ | stream function of the chosen flow | `stream` |
# | $C$, $D$ | circulation strength, dispersion coefficient | `strength`, `dispersion` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (p. 518):** tank 10 m x 2 m x 10 m, inlet and outlet 1 m x 1 m, 25,000 cells "all of the same shape and
# size", density 1000 kg/m3, inlet velocity 0.5 m/s, 500 kg/s. The residence time is therefore 400 s.
#
# **Assumed for the tables:** the zone model and the CFD field are compared on the same cells with the same weights. The printed
# digits are correct to half a unit; every verdict is taken at the least favourable corner of that rounding.
#
# **Assumed for the rate:** A is only in the old fluid and B only in the new; density and temperature are constant; conversion
# is still small. Fluctuations that the CFD does not resolve are left out on both sides, so the statement is "than in the computed field".
#
# **CHOSEN by this page, not the paper's:** the velocity field and the diffusivity are not printed, so the pymrm part uses a flow of
# its own: a 10 m x 10 m section with
#
# $$\psi = Q\left[(1-\tfrac xL)\,s(y) + \tfrac xL\,(1 - s(L-y)) + C \sin\tfrac{\pi x}{L}\sin\tfrac{\pi y}{L}\right],\quad
# u = \partial\psi/\partial y,\ v = -\partial\psi/\partial x,\quad s(y) = y - \tfrac{\sin 2\pi y}{2\pi}\ (y<1),\ 1\ (y \ge 1)$$
#
# ($y$ in m), $Q = 0.25$ m2/s, $C = 2.4$ and $D = 0.02$ m2/s. $C$ and $D$ are rounded from a two-parameter fit to the printed mean and standard
# deviation of the CFD column (the misfit is printed below the check table). The strain rate squared stands in for the dissipation rate, with a tolerance of 0.1 1/s2 that gives about as many
# zones as the paper has. The reaction A + B → P with rate $k x_A x_B$ is chosen too.
#
# **Thresholds.** The windows and thresholds of the claims were set before the page was built, but with the values of a planning run known.

# %%
C0 = M.C0
print(f"section {M.LENGTH:g} m x {M.LENGTH:g} m, Q = {M.Q:g} m2/s per m depth, residence time {M.TAU:g} s")
print(f"chosen flow: C = {C0.strength}, D = {C0.dispersion} m2/s, inlet velocity up to {M.velocity_x(0., .5, C0.strength):.2f} m/s")
print(f"zoning: printed tolerances {M.ZONING_TOL.tolist()} on the tracer at {[int(t) for t in M.ZONING_TIMES]} s; "
      f"chosen tolerance {C0.strain_tol} 1/s2 on the strain rate squared")

# %% [markdown]
# ## The data
#
# - **Tables 1 and 2** (pp. 520 and 522) as printed. They are results of the paper's own models, not measurements.
# - **Figs. 5 and 6** (pp. 520 and 521): colour maps of the tracer at 200 s in two sections of the tank, DIGITISED by one reader. A second
#   reading by colour hue gave the same scores.
# - **Check values** computed by an independent script, not by the page.
#
# **Left out:** the third moment, the computing times, and the zone map of Fig. 1. Table 2 prints the error of Case 2'' as 0.335; the page
# uses 0.0335, which its printed relative error of 9.09 % gives over the zone model's own mean (numbers below the table of floors).

# %%
DATA = {"tables": load_data("bezzo-macchietto-2004-tables-1-2.csv", page=PAGE, dtype=str),
        "maps": load_data("bezzo-macchietto-2004-fig5-6-tracer-maps.csv", page=PAGE)}
_cv = load_data("check_values.csv", page=PAGE)
DATA["check"] = dict(zip(_cv.name, _cv.value))
for f in ("bezzo-macchietto-2004-tables-1-2.csv", "bezzo-macchietto-2004-fig5-6-tracer-maps.csv", "check_values.csv"):
    print(cite_data(load_meta(f, page=PAGE)).replace("\u2014", "-"))
T = M.read_tables(DATA["tables"])

# %% [markdown]
# ## PyMRM implementation
#
# The tests of the printed tables use NumPy only. pymrm solves the tracer and one reaction on the chosen flow:
#
# - The field has shape `(50, 50)` to `(200, 200)`, axis 0 from the inlet wall, axis 1 upward. The face velocities are differences of the stream
#   function, so every cell balance closes.
# - At the inlet wall the outward normal points to $-x$. The total flux is prescribed, $D\,\partial c/\partial n + u c = u\,c_{in}$, so the dictionary is
#   `{"a": D, "b": u, "d": u}`; where $u = 0$ it is a closed wall. The outlet is `{"outflow": True}`.
# - `construct_convflux_upwind` gives the flows, `construct_grad` with `construct_coefficient_matrix` the dispersion, `construct_div` the balance. A face
#   coefficient $D - |v|\Delta x/2$ on interior faces turns the upwind flux into the central one.
# - The upwind matrix without dispersion, summed over the cells of each zone, **is** the zone model of Eqs. 5 to 7.
# - Time: a two-stage L-stable Runge-Kutta scheme with one factorisation. Zone models are solved exactly in time by a matrix exponential, except one zone per cell (Runge-Kutta, 1 s).
# - The reaction product is one extra field; its implicit stages go to `newton` with the exact Jacobian.
#
# Every row of the check table must agree within its tolerance before the Results section.

# %%
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _s
_s = time.time()
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(DATA, B), page=PAGE)
TIMES["check values"] = time.time() - _s
print(f"{len(CHECK)} of {len(_cv)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_cv.name, _cv.rtol)):.2f})")
print(f"fit of C and D to the printed mean and standard deviation of the CFD column: rms misfit {B['fit_rms']:.3f}")
assert B["t1_count"] == 7 and B["limit_gap_sigma"] < 2e-6 and B["count_tracer"] == 14, "stop rule"

# %% [markdown]
# Which of these rows are independent of the page: the tracer moments (`X_`) come from bilinear finite elements, the zone models (`Z_`) and
# their reaction (`R_`) from an explicit network. The table rows (`T_`), the flow (`F_`) and the
# zoning test (`D_`) repeat the same arithmetic in other code and guard the transcription only.

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("A zone model replaces a computed flow field by well-mixed zones, so it can mix the fluid more than the field does. Bezzo and Macchietto (2004) compare "
    "zone models of about a hundred zones with the field by the mean, the spread (standard deviation, third moment), the rms error and colour maps, and find zones "
    "drawn from the tracer best, which the printed standard deviations bear out. **By the printed means and standard deviations, the rate of a slow reaction between "
    "old and new fluid, proportional to the product of their fractions, is <<rate_t100_case1:.0f>> and <<rate_t100_case2:.0f>> % higher than in the computed field for the two sets of zones "
    "drawn from the dissipation rate, and <<rate_t100_case3:.0f>> % higher for zones drawn from the tracer, 100 s after the feed is switched (residence time <<tau:.0f>> s) and while little has reacted.** The printed rms errors do not fit these standard deviations: "
    "<<t1_count_word>> of the nine are smaller than the difference of the two standard deviations, which the printed formula does not allow, and the cause is not established. "
    "So compare the standard deviations beside the error, as the paper does, and for such a reaction compare m(1 - m) - s² in both (m the volume-averaged tracer fraction, "
    "s its standard deviation).", tau=M.TAU, t1_count_word=["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][B["t1_count"]])

# %% [markdown]
# ### The printed error and the printed standard deviations

# %%
STYLE = {"1": ("#0072B2", "o"), "2": ("#D55E00", "s"), "3": ("#009E73", "^")}
fig, ax = plt.subplots(figsize=(6.4, 4.8))
ax.plot([0, 0.13], [0, 0.13], color="0.2", lw=1.3)
ax.fill_between([0, 0.13], [0, 0.13], color="0.88", zorder=0)
ax.text(0.045, 0.047, "error = difference of σ", rotation=45, rotation_mode="anchor",
        ha="center", va="bottom", fontsize=8.5, transform_rotates_text=True)
ax.text(0.127, 0.004, "smaller than the printed definition gives", ha="right", fontsize=9, color="0.25")
for c, (col, mk) in STYLE.items():
    X = [abs(T[t, c]["sigma"] - T[t, "CFD"]["sigma"]) for t in (100, 200, 300)]
    Y = [T[t, c]["eps"] for t in (100, 200, 300)]
    ax.plot(X, Y, mk, color=col, ms=8, ls="none", label={"1": "Case 1 (dissipation rate, strong parts)", "2": "Case 2 (dissipation rate)",
                                                          "3": "Case 3 (tracer)"}[c])
    for t, a, b in zip((100, 200, 300), X, Y):
        ax.annotate(f"{t} s", (a, b), textcoords="offset points", xytext=(7, -11 if (c, t) == ("1", 200) else 5), fontsize=8)
ax.set(xlim=(0, 0.13), ylim=(0, 0.08), xlabel="|printed standard deviation of the zone model - that of the CFD field|",
       ylabel="printed error (rms difference)", title="Seven of nine printed errors lie below the line")
ax.legend(loc="upper right", fontsize=8)
plt.show()

# %%
_rows = "\n".join(
    f"| {t} s | {c} | {T[t, c]['eps']:.4f} | {abs(T[t, c]['sigma'] - T[t, 'CFD']['sigma']):.4f} | {B['floor_' + g]:.4f} | {B['ratio_' + g]:.2f} | {B['corner_' + g]:.2f} |"
    for (t, c), g in [((t, c), M._tag(t, c)) for t in (100, 200, 300) for c in M.T1_CASES] + [((200, c), M._tag(200, c)) for c in M.T2_NEW])
say("| time | case | printed error | difference of σ | floor L | L / error | least L / error over the rounding corners |\n|---|---|---|---|---|---|---|\n"
    + _rows + "\n\n"
    "By the definitions on p. 517 the error is at least the difference between the two standard deviations. In Table 1 it is smaller than that in "
    "<<t1_count:d>> of 9 entries (all of Cases 1 and 2, and Case 3 at 100 s), by factors of <<sigma_factor_min:.2f>> to <<sigma_factor_max:.2f>>. So these errors "
    "and these standard deviations cannot both be the quantities defined there. Rounding does not explain it: at the least favourable corner the weakest of the seven, Case 3 at "
    "100 s, still has a ratio of <<t1_weakest:.3f>>. Case 3 at 200 and 300 s is above its floor.\n\n"
    "In Table 2 (small zones merged; no time is printed, its CFD, Case 2 and Case 3 columns are those of Table 1 at 200 s, except the third moment of Case 3, 0.60e-2 there and 9.68e-3 here; this page does not use the third moment) <<t2_count:d>> of the 4 new columns are below their floor at every corner. The "
    "exception is Case 3', which reaches its floor only within rounding (<<ratio_t200_case3a:.3f>>, least <<corner_t200_case3a:.3f>>).\n\n"
    "As relative errors the floors at 100 s are <<floor_percent_t100_case1:.1f>> % (Case 1) and <<floor_percent_t100_case2:.1f>> % (Case 2), against the printed 15.00 and "
    "16.99 %; at 300 s they are <<floor_percent_t300_case1:.1f>> and <<floor_percent_t300_case2:.1f>> %, against 4.15 and 4.70 %.\n\n"
    "Relative error: defined over the CFD mean on p. 517, over the \"average mass fraction\" on p. 518. Within rounding <<eps_r_as_defined:d>> of the nine entries of Table 1 are over the CFD mean; "
    "Case 3 at 200 s and Cases 1 and 2 at 300 s (<<eps_r_own_t1:d>>) and the <<eps_r_own_t2:d>> new columns of Table 2 are over the zone model's own mean; <<eps_r_neither:d>> "
    "(Case 3 at 300 s, <<e3:.2f>> %) is neither. Table 2 prints the error of Case 2'' as 0.335; its printed relative error of 9.09 % gives <<eps_2b_used:.4f>> over the zone model's own mean "
    "<<m2b:.4f>> (<<eps_2b_cfd:.4f>> over the CFD mean), and the page uses <<eps_2b_used:.4f>>.", e3=T[300, "3"]["eps_r"], m2b=T[200, "2''"]["mean"])

# %% [markdown]
# ### The two drawn sections support the standard deviations, not the errors

# %%
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
for i, c in enumerate(("CFD",) + M.T1_CASES):
    ax[0].bar(i - 0.27, T[200, c]["sigma"], 0.26, color="0.35", label="Table 1, whole tank" if i == 0 else None)
    for j, (f_, col) in enumerate((("fig5", "#56B4E9"), ("fig6", "#E69F00"))):
        ax[0].bar(i + 0.27 * j, B[f"sec_sigma_{f_}_{c}"], 0.26, color=col, label=f"section of {f_.replace('fig', 'Fig. ')} (DIGITISED)" if i == 0 else None)
        if c != "CFD":
            ax[1].bar(i + 0.27 * j, B[f"sec_rms_{f_}_{c}"], 0.26, color=col)
    if c != "CFD":
        ax[1].bar(i - 0.27, T[200, c]["eps"], 0.26, color="0.35")
ax[0].set(xticks=range(4), xticklabels=["CFD", "Case 1", "Case 2", "Case 3"], ylabel="standard deviation", ylim=(0, 0.29), title="Standard deviation at 200 s")
ax[1].set(xticks=(1, 2, 3), xticklabels=["Case 1", "Case 2", "Case 3"], ylabel="rms difference from CFD", title="Printed error, and error in the sections")
ax[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
say("With <<b:d>> border cells dropped, the standard deviations of the eight digitised panels support the printed ones: within <<dev:.3f>>, all eight below the print, by at most "
    "<<sec_low_cfd_max:.0f>> % for the CFD panels and <<sec_low_case_max:.0f>> % for the zone models. The difference of the standard deviations between the CFD panel and the panel of "
    "Case 1 or 2 is <<sec_dsigma_min:.3f>> to <<sec_dsigma_max:.3f>> (Table 1: <<tab_d1:.3f>> and <<tab_d2:.3f>>). The rms differences between the case and "
    "CFD panels are <<sec_factor_min:.1f>> to <<sec_factor_max:.1f>> times the printed errors (<<sec_ratio_min:.1f>> to <<sec_ratio_max:.1f>> times with 0 to 3 border cells dropped). "
    "Take each section as one of the ten layers of cells, and suppose no difference at all in the other eight: the whole-tank error would "
    "already be <<two_layers_1:.3f>>, <<two_layers_2:.3f>> and <<two_layers_3:.3f>> for Cases 1, 2 and 3, against the printed 0.0311, 0.0324 and 0.0224. If every cell is allowed the largest "
    "reading error in the favourable direction, Cases 1 and 2 still exceed the print (<<two_layers_worst_1:.4f>> and <<two_layers_worst_2:.4f>>). Case 3 does with 2 border cells dropped "
    "(<<two_layers_worst_3:.4f>>) and not with 3 (<<two_layers_worst_3_b3:.4f>>, just below the print), so it is not decided. The order of the cases in the sections, Case 3 best and Case 2 worst, is that of the printed errors in <<sec_order:d>> of 8 scores.",
    b=C0.border, dev=np.ceil(B["sec_sigma_dev"] * 1000) / 1000,
    tab_d1=abs(T[200, "CFD"]["sigma"] - T[200, "1"]["sigma"]), tab_d2=abs(T[200, "CFD"]["sigma"] - T[200, "2"]["sigma"]))

# %% [markdown]
# ### Which readings of the error remain

# %%
say("| reading of the printed error | Tables 1 and 2 | the two sections (DIGITISED) | state |\n|---|---|---|---|\n"
    "| as defined, rms over the cells | below the floor in <<t1_count:d>> of 9 and <<t2_count:d>> of 4 entries | two layers alone exceed it | excluded |\n"
    "| rms at another of the three printed times | Cases 1 and 2: floor at least <<other_time_case1:.2f>> and <<other_time_case2:.2f>> times the error | | excluded for Cases 1 and 2 |\n"
    "| fields smoothed over blocks of cells in the plane of the section before the comparison | Case 2 at 200 s needs the CFD standard deviation down to <<smooth_needed:.0f>> % | blocks of 1 m keep at least <<smooth_5:.0f>> %, "
    "blocks of 2 m at least <<smooth_10:.0f>> % | excluded up to 2 m |\n"
    "| a simple count left in or out: √25000 cells, √200 m³, √10 layers, √100 zones, 1/√(cell volume) | a common factor must lie between <<common_low:.2f>> and <<common_high:.2f>>; <<common_outside:d>> of these 5 do not | | excluded |\n"
    "| one common factor of <<common_low:.1f>> to <<common_high:.1f>> left out | fits all 13 entries | <<sec_factor_min:.1f>> to <<sec_factor_max:.1f>> | open |\n"
    "| mean square, square root forgotten | fits all 13 entries | the eight layers not drawn then need an rms of <<ms_other_layers_1:.2f>>, <<ms_other_layers_2:.2f>>, <<ms_other_layers_3:.2f>>; "
    "drawn are at most <<sec_rms_fig5_1:.2f>>, <<sec_rms_fig5_2:.2f>>, <<sec_rms_fig5_3:.2f>> | open, strained for Case 3 |\n"
    "| mean absolute difference (p. 518 calls the error \"an absolute measure of the average difference in a cell\") | some cell must differ by at least <<mabs_least_max_t200_case2:.2f>> (Case 2, 200 s) | with the sections: "
    "by at least <<mabs_cell_2_min:.2f>> to <<mabs_cell_2_max:.2f>> in Case 2 with 1 to 3 border cells dropped (largest drawn: <<mabs_drawn_2_max:.2f>>), and by at least <<mabs_cell_1:.2f>> in Case 1 | unlikely for Case 2 |\n"
    "| rms of the zone averages only | fits all 13 entries; the zones of Cases 1 and 2 then hide <<hidden_min:.0f>> to <<hidden_max:.0f>> % of the CFD variance in Table 1 | areas of equal value in the two sections "
    "alone give <<zone_average_layers_1:.3f>>, <<zone_average_layers_2:.3f>>, <<zone_average_layers_3:.3f>> | open only if the layers not drawn compensate |\n\n"
    "Of the readings tried, three stay open: a common factor, a forgotten square root, and an error of zone averages. The drawn sections fit neither of the last two well. "
    "A fourth, the mean absolute difference, is one way to read the words on p. 518 (\"an absolute measure of the average difference in a cell\"; \"absolute\" may also only mean \"not relative\"). Tables 1 and 2 allow it; with the two drawn sections it needs a cell of Case 2 that differs by at least "
    "<<mabs_cell_2_min:.2f>> to <<mabs_cell_2_max:.2f>>, against <<mabs_drawn_2_max:.2f>> at most in the drawn sections, so it is unlikely. "
    "**The cause is not established**, and the set of readings tried here is not complete.")

# %% [markdown]
# ### What the lost spread does to a reaction

# %%
_r = lambda q, f: "\n".join(f"| {t} s | " + " | ".join(format(B[q.format(c=c, t=t)], f) for c in M.T1_CASES) + " |" for t in (100, 200, 300))   # noqa: E731
say("Excess of the mean rate of a slow A + B over that in the CFD field, from the printed means and standard deviations (%):\n\n"
    "| time | Case 1 | Case 2 | Case 3 |\n|---|---|---|---|\n" + _r("rate_t{t}_case{c}", "+.1f") + "\n\n"
    "Rounding moves these by less than <<rb:.2f>> points. Cases 1 and 2 mix old and new fluid too much, so they react too fast. This is the paper's own finding of "
    "\"too high a degree of mixing\" (p. 522), put in numbers; the paper calls the standard deviation \"a helpful index to understand the species segregation in the vessel\" "
    "(pp. 517-518), and it reports no reaction for the test example; the zone balance with reactions is its Eq. 10 (p. 523). Case 2 is furthest, Case 1 second and Case 3 closest, in the difference of the standard deviations and in the size of the rate "
    "excess, at each of the three times (<<order_count:d>> of 6 comparisons). A perfectly mixed tank would give <<rate_mixed_100:+.0f>>, <<rate_mixed_200:+.0f>> and <<rate_mixed_300:+.0f>> %.",
    rb=np.ceil(B["rate_band"] * 100) / 100)

# %%
_o = "\n".join(f"| {t - 100} to {t} s | " + " | ".join(f"{B[f'outlet_{c}_{t}']:.3f}" for c in ("CFD",) + M.T1_CASES) + " |" for t in (100, 200, 300))
_m = "\n".join(f"| {t} s | " + " | ".join(f"{B[f'mean_dev_{c}_{t}']:.4f}" for c in M.T1_CASES) + " |" for t in (100, 200, 300))
say("**In the mean the order is another.** Distance of the tank mean from the CFD mean:\n\n| time | Case 1 | Case 2 | Case 3 |\n|---|---|---|---|\n" + _m + "\n\n"
    "The paper notes the high mean of Case 2 (p. 521). The tank balance at constant flow gives the mean outlet fraction from two tank means, $1 - (\\bar x_2 - \\bar x_1)\\,\\tau/(t_2 - t_1)$ with τ = 400 s, if both programs conserve the tracer:\n\n"
    "| interval | CFD | Case 1 | Case 2 | Case 3 |\n|---|---|---|---|---|\n" + _o + "\n\n"
    "In the spread the paper's ranking stands; in the tank mean at 200 and 300 s Case 1 is closest, and the outlet of Case 3 is <<outlet_dev_3_200:.3f>> too low between 100 and 200 s "
    "(Case 1 is off by <<outlet_dev_1_200:.4f>>, Case 2 by <<outlet_dev_2_200:.4f>>; rounding allows 0.0004 on each outlet value).")

# %% [markdown]
# ### The same check on a field that pymrm can solve
#
# The paper's velocity field is not printed, so its zone models cannot be rebuilt. The chosen flow serves another purpose: with both fields known, the floor can be compared with
# the true error. **No number of this section belongs to the paper's tank.**

# %%
X_, MAPS = M.zonings(C0)
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.7))
ext = (0, 10, 0, 10)
im = ax[0].imshow(X_[200.].reshape(50, 50).T, origin="lower", extent=ext, vmin=0, vmax=1, cmap="viridis")
g_ = np.linspace(0, 10, 101)
ax[0].contour(g_, g_, M.stream(g_[:, None], g_[None, :], C0.strength).T, 9, colors="w", linewidths=0.6)
fig.colorbar(im, ax=ax[0], fraction=0.046, label="mass fraction of B")
ax[0].set_title("Field at 200 s and streamlines")
rng_ = np.random.default_rng(3)
for a, k, title in ((ax[1], "tracer", "zones from the tracer"), (ax[2], "strain", "zones from the strain rate")):
    n_ = B[f"count_{k}"]
    a.imshow(rng_.permutation(n_)[MAPS[k]].reshape(50, 50).T, origin="lower", extent=ext, cmap="tab20", interpolation="nearest")
    a.set_title(f"{n_} {title}")
for a in ax:
    a.set(xlabel="x (m)", ylabel="y (m)")
    a.grid(False)
plt.tight_layout()
plt.show()

# %%
NAMES = {"one": "one zone", "blocks": "10 x 10 square blocks", "tracer": "zoning algorithm on the tracer, printed tolerances",
         "strain": "zoning algorithm on the strain rate", "strain_max": "the same, started at the maximum"}
_z = "\n".join(f"| {lab} | {B['count_' + k]} | " + " | ".join(
    f"{B[f'rms_{k}_{t}']:.3f} / {B[f'share_{k}_{t}']:.2f} / {B[f'rate_{k}_{t}']:+.0f}" for t in (100, 200, 300)) + " |" for k, lab in NAMES.items())
_c = "\n".join(f"| one zone per cell, {lab} | 2500 | " + " | ".join(f"{B[f'cells_{k}_{t}']:.3f}" for t in (100, 200, 300)) + " |"
               for k, lab in (("without", "Eq. 5 as printed (no dispersion)"), ("with", "with $D$ between the zones")))
say("rms error / floor over rms error / excess of the slow rate (%, whole per cent), against the field on 0.2 m cells:\n\n| zones | number | 100 s | 200 s | 300 s |\n|---|---|---|---|---|\n" + _z + "\n" + _c + "\n\n"
    "- **The floor holds, but it is not the error.** For the 100 square blocks it is at most <<sw:.2f>> of the error, for a single zone it is all of it. "
    "A small difference of the standard deviations alone does not show that a zone model is good.\n"
    "- **With the page's dispersion coefficient, refining the zones without dispersion between them does not lead to the field.** With one zone per cell, Eq. 5 is a first-order upwind scheme without the dispersion $D$. Its error is "
    "larger than that of the 100 blocks at <<cells_worse:d>> of 3 times. Adding $D$ between the same zones lowers the error to <<cells_with_100:.3f>>, <<cells_with_200:.3f>> and <<cells_with_300:.3f>>, so here the "
    "missing dispersion is the cause. This was computed for a $D$ (<<d:.3f>> m²/s) larger than the average numerical dispersion of the cells, $|u|\\Delta x/2$ = <<scheme_dispersion:.3f>> m²/s. "
    "**For a smaller dispersion coefficient, $D$ = <<small:.3f>> m²/s of the field, the same happens at smaller zones**: the error of Eq. 5 falls with every refinement down to zones of 0.2 m at <<refine_falls_small:d>> of 3 times "
    "(<<refine_small_25_100:.3f>>, <<refine_small_100_100:.3f>>, <<refine_small_625_100:.3f>> and <<refine_small_2500_100:.3f>> for 25, 100, 625 and 2500 zones at 100 s) and rises again for 10 000 zones of 0.1 m, at <<refine_rises_small:d>> of 3 times: against a field on 200 x 200 cells "
    "the error at 100 s is <<fine_2500_without_100:.3f>> for 2500 zones and <<fine_10000_without_100:.3f>> for 10 000, and <<fine_10000_with_100:.3f>> for 10 000 with $D$ between the zones. "
    "The flows between well-mixed zones act like a dispersion of about $|u|$ times half the zone width, <<scheme_dispersion:.4f>> m²/s at 0.2 m and <<half_fine:.4f>> m²/s at 0.1 m: "
    "it falls with the zone width, so on refinement the model without $D$ loses dispersion it needed. For zones of 1 m and 0.2 m the table below shows that dispersion between them raises the error in "
    "<<raised_small:d>> of 12 cases at this $D$. "
    "It cannot be judged for the paper's tank, whose diffusivity is not printed. There, more zones always gave a better simulation, \"although improvements after 150 zones were nearly insignificant\" (p. 522). "
    "The paper also warns there that zone models may have \"a upper bound to the precision which can be obtained\", and advises to verify the effect of the zone discretisation.\n"
    "- The printed tolerances give <<count_tracer:d>> zones on this flow with 100 cells per side, against 103 in the paper's three-dimensional field; on 50 cells per side they give <<count_tracer_n50:d>>. "
    "The numbers of zones differ between the rows, so the table does not rank the ways of drawing zones.",
    sw=np.ceil(B["share_worst"] * 100) / 100, d=C0.dispersion, small=C0.small_dispersion, half_fine=B["scheme_dispersion"] / 2,
    raised_small=sum(B[f"zd_{f}_small_{z}_with_{t}"] > B[f"zd_{f}_small_{z}_without_{t}"] for f in ("chosen", "other") for z in ("m1", "m02") for t in (100, 200, 300)))

# %%
_d = []
for _flow, _fl in (("chosen", "chosen flow"), ("other", "second flow")):
    for _dk, _dv in (("big", C0.dispersion), ("small", C0.small_dispersion)):
        for _zs, _zl in (("m1", "100 zones of 1 m"), ("m02", "2500 zones of 0.2 m")):
            _d.append(f"| {_fl} | {_dv:.3f} | {_zl} | " + " | ".join(
                f"{B[f'zd_{_flow}_{_dk}_{_zs}_without_{t}']:.3f} / {B[f'zd_{_flow}_{_dk}_{_zs}_with_{t}']:.3f}" for t in (100, 200, 300)) + " |")
say("**Dispersion between the zones, on two flows and two dispersion coefficients.** rms error against the field with the same $D$, without / with $D$ between the zones:\n\n"
    "| flow | $D$ (m²/s) | zones | 100 s | 200 s | 300 s |\n|---|---|---|---|---|---|\n" + "\n".join(_d) + "\n\n"
    "Dispersion between 0.2 m zones lowers the error on both flows for the larger $D$ (<<disp_lowers_big_02:d>> of 6 cases of flow and time) and raises it for the smaller one: at all "
    "<<disp_raises_small_02_chosen:d>> times on the chosen flow and at <<disp_raises_small_02_other:d>> of 3 on the second. For 1 m zones, with the larger $D$, it raises the error at "
    "<<disp_raises_big_m1_chosen:d>> of 3 times on the chosen flow and at <<disp_raises_big_m1_other:d>> of 3 on the second.")

# %%
say("**When is a reaction slow?** Production of A + B → P per tank volume up to 300 s, zone model against field (%):\n\n| zones | $k\\tau$ = 0.1 | $k\\tau$ = 10 |\n|---|---|---|\n"
    "| one zone | <<excess_one_slow:+.0f>> | <<excess_one_fast:+.0f>> |\n| 10 x 10 square blocks | <<excess_blocks_slow:+.0f>> | <<excess_blocks_fast:+.0f>> |\n\n"
    "For one zone the excess is smaller at the faster reaction. The rate statements above from the mean and the standard deviation are for conversion that is still small.")

# %% [markdown]
# ## Validation
#
# None of this tests the paper's numbers; it tests the page's own solution of the chosen flow.

# %%
_ord = "\n".join(f"| {q} | " + " | ".join(f"{B[f'order_{k}_{t}']:.3f} / {B[f'order_ref_{k}_{t}']:.3f}" for t in (100, 200, 300)) + " |"
                 for k, q in (("mean", "mean"), ("sigma", "standard deviation"), ("third", "third moment")))
say("**Orders** on 50, 100 and 200 cells per side with the time step 100/n s: self-convergence from the three levels / against the finite-element values (grids 100 and 200):\n\n"
    "| quantity | 100 s | 200 s | 300 s |\n|---|---|---|---|\n" + _ord + "\n\n"
    "The window 1.95 to 2.10 was set for the self-convergence orders of the standard deviation and the third moment; all six lie inside (<<order_min:.3f>> to <<order_max:.3f>>). The mean has no window. "
    "The other definition gives <<order_ref_min:.3f>> to <<order_ref_max:.3f>> for the same six.")
print(f"limit against finite elements: mean below 2e-6 (here {B['limit_gap_mean']:.1e}), standard deviation below 2e-6 (here {B['limit_gap_sigma']:.1e})")
print(f"round-off companion (another column ordering), share of the finest grid difference: below 1e-6 (here {B['roundoff_share']:.1e})")
print(f"tank balance of the tracer, an identity of the scheme: below 1e-11 (here {B['balance_gap']:.1e})")
print(f"5 x 5 zone model, summed matrix against explicit network: below 1e-9 (here {B['network_gap']:.1e})")
print(f"one zone against Eq. 9: below 1e-12 (here {B['one_zone_gap']:.1e}); Eq. 9 rounds to {B['mixed_rounds']} of 3 printed means")
print(f"split of the squared error into zone averages and spread within zones, an identity: below 1e-14 (here {B['split_gap']:.1e})")
print(f"reaction, newton stages against operator splitting, production at k tau = 10: below 1e-4 (here {B['newton_gap']:.1e})")
print(f"the same production on 100 instead of 50 cells per side: change below 1e-3 (here {B['production_grid']:.1e})")
print(f"check_jacobian of the reaction stage: below 1e-6 (here {B['jacobian_error']:.1e})")

# %% [markdown]
# ### Claims and break table
#
# Each number above is registered with its check, except the single errors of the dispersion table and of the refinement; there the counts are. The break table injects one defect or one competing reading at a time and shows which claims fail.

# %%
CH = "chosen"
V = lambda r=1e-6: dict(rtol=r)   # noqa: E731
SPEC = [
    ("t1_count", "exact", dict(margin=B["t1_margin"], min_margin=0.02, note="of 9 entries of Table 1 below the floor at every rounding corner; margin in L/error")),
    ("sigma_only_count", "exact", dict(note="of 9 entries smaller than the difference of the standard deviations alone")),
    ("t1_weakest", "bound", dict(min=1.1, basis=CH, note="Case 3 at 100 s, least ratio over the corners")),
    ("t2_count", "exact", dict(margin=B["t2_margin"], min_margin=1e-3, note="of 4 new columns of Table 2; Case 3' is decided by half a unit of the print")),
    ("floor_percent_t100_case1", "bound", dict(min=37, max=38, basis=CH, note="floor of the relative error, %")),
    ("floor_percent_t100_case2", "bound", dict(min=51, max=52, basis=CH, note="floor of the relative error, %")),
    ("rate_band", "bound", dict(max=0.12, basis=CH, note="points of %, half a printed unit in all four numbers")),
    ("order_count", "exact", dict(note="of 6: 2 > 1 > 3 in |difference of sigma| and |rate excess| at three times")),
    ("eps_r_as_defined", "exact", dict(note="of 9 printed relative errors that equal error over CFD mean within rounding")),
    ("eps_r_own_t1", "exact", dict(note="of 9 entries of Table 1: printed relative error over the zone model's own mean and not over the CFD mean")),
    ("eps_r_own_t2", "exact", dict(note="of 4 new columns of Table 2: over the zone model's own mean and not over the CFD mean")),
    ("eps_r_neither", "exact", dict(note="of 9 entries of Table 1: over neither mean")),
    ("eps_2b_used", "value", V(1e-9)), ("eps_2b_cfd", "value", V(1e-4)),
    ("eps_r_2b", "bound", dict(min=9.085, max=9.095, basis="theory", note="rounds to the printed 9.09 %")),
    ("outlet_worst_200", "exact", dict(note="case with the largest outlet deviation, 100 to 200 s")),
    ("mean_closest", "exact", dict(note="of 2 times (200, 300 s) at which Case 1 is closest in the mean")),
    ("mixed_rounds", "exact", dict(note="of 3 printed values of Eq. 9")),
    ("common_outside", "exact", dict(note="of 5 simple factors outside the common window")),
    ("sec_sigma_dev", "bound", dict(max=0.04, basis=CH, note="DIGITISED, border 2, eight panels against Table 1")),
    ("sec_ratio_min", "bound", dict(min=3.0, basis=CH, note="DIGITISED, least of 24 section scores over the printed error")),
    ("sec_low_count", "exact", dict(note="of 8 DIGITISED panels with a standard deviation below the print, border 2")),
    ("sec_low_cfd_max", "value", V(1e-4)), ("sec_low_case_max", "value", V(1e-4)),
    ("sec_dsigma_min", "value", V(1e-4)), ("sec_dsigma_max", "value", V(1e-4)),
    ("mabs_cell_2_min", "value", V(1e-4)), ("mabs_cell_2_max", "value", V(1e-4)), ("mabs_drawn_2_max", "value", V(1e-4)),
    ("mabs_unreached", "exact", dict(note="of 3 border choices (1 to 3 cells): cell needed in Case 2 above the largest difference drawn")),
    ("two_layers_worst_3_b3", "value", V(1e-4)),
    ("two_layers_worst_count_b3", "exact", dict(note="of 3 cases, border 3: Case 3 falls just below the print")),
    ("count_tracer_n50", "exact", {}),
    ("disp_lowers_big_02", "exact", dict(margin=B["disp_margin"], min_margin=0.01, note="of 6 (flow, time): dispersion between 0.2 m zones lowers the error, larger D")),
    ("disp_raises_small_02_chosen", "exact", dict(margin=B["disp_margin"], min_margin=0.01, note="of 3 times, chosen flow: raises, smaller D, 0.2 m zones")),
    ("disp_raises_small_02_other", "exact", dict(margin=B["disp_margin"], min_margin=0.01, note="of 3 times, second flow: raises, smaller D, 0.2 m zones")),
    ("disp_raises_big_m1_chosen", "exact", dict(margin=B["disp_margin"], min_margin=0.01, note="of 3 times, chosen flow: raises, larger D, 1 m zones")),
    ("disp_raises_big_m1_other", "exact", dict(margin=B["disp_margin"], min_margin=0.01, note="of 3 times, second flow: raises, larger D, 1 m zones")),
    ("refine_rises_small", "exact", dict(margin=B["refine_rises_margin"], min_margin=0.01, note="of 3 times: 10 000 zones of 0.1 m without D are further from a field on 200 x 200 cells than 2500 zones, smaller D")),
    ("crit_above", "exact", dict(note="of 24 cases of the dispersion table, those with D above |u| times half the zone width")),
    ("crit_above_lowered", "exact", dict(margin=B["crit_margin"], min_margin=0.01, note="of those with D above |u| w/2: dispersion between the zones lowers the error")),
    ("crit_below", "exact", dict(note="of 24 cases of the dispersion table, those with D below |u| times half the zone width")),
    ("crit_below_raised", "exact", dict(margin=B["crit_margin"], min_margin=0.01, note="of those with D below |u| w/2: dispersion between the zones raises the error")),
    ("refine_falls_small", "exact", dict(note="of 3 times: error of Eq. 5 falls with each of 25, 100, 625, 2500 zones, smaller D")),
    ("sec_order", "exact", dict(note="of 8 DIGITISED scores with Case 3 < Case 1 < Case 2")),
    ("two_layers_count", "exact", dict(note="of 3 cases, DIGITISED, border 2, a section taken as one layer of ten")),
    ("two_layers_worst_count", "exact", dict(note="the same with the largest band error in the favourable direction")),
    ("order_min", "bound", dict(min=1.95, max=2.10, basis="theory", note="self-convergence, sigma and third moment at three times")),
    ("order_max", "bound", dict(min=1.95, max=2.10, basis="theory", note="the same, largest")),
    ("order_ref_min", "value", V(2e-3)), ("order_ref_max", "value", V(2e-3)),
    ("limit_gap_mean", "bound", dict(max=2e-6, basis=CH, note="against finite elements")),
    ("limit_gap_sigma", "bound", dict(max=2e-6, basis=CH, note="against finite elements")),
    ("roundoff_share", "bound", dict(max=1e-6, basis="tolerance", note="round-off companion of the orders")),
    ("balance_gap", "bound", dict(max=1e-11, basis="identity", note="tank balance of the tracer")),
    ("network_gap", "bound", dict(max=1e-9, basis="tolerance", note="summed matrix against explicit network")),
    ("one_zone_gap", "bound", dict(max=1e-12, basis="identity", note="one zone against Eq. 9")),
    ("split_gap", "bound", dict(max=1e-14, basis="identity", note="zone averages plus spread within zones")),
    ("newton_gap", "bound", dict(max=1e-4, basis=CH, note="production, newton against splitting")),
    ("production_grid", "bound", dict(max=1e-3, basis=CH, note="production in the field, 100 against 50 cells per side")),
    ("jacobian_error", "bound", dict(max=1e-6, basis="tolerance", note="check_jacobian")),
    ("fit_rms", "value", V(1e-4)),
    ("count_tracer", "exact", {}), ("count_strain", "exact", {}), ("count_strain_max", "exact", {}),
    ("share_worst", "bound", dict(max=0.5, basis=CH, note="floor over rms, 10 x 10 blocks, three times")),
    ("cells_without_100", "bound", dict(min=0.12, basis=CH, note="rms, one zone per cell without dispersion")),
    ("cells_with_100", "bound", dict(max=0.025, basis=CH, note="rms, one zone per cell with D")),
    ("cells_worse", "exact", dict(margin=B["cells_worse_margin"], min_margin=0.05, note="of 3 times: 2500 zones without dispersion worse than 100 blocks")),
    ("excess_fall", "bound", dict(min=0.0, basis=CH, note="one zone: excess positive at k tau 10 and larger at 0.1")),
    ("reuse_rate_gap", "bound", dict(max=1e-9, basis="identity", note="slow rate from mean and sigma against the direct average, second flow")),
    ("reuse_share_max", "bound", dict(max=1.0, basis="theory", note="the floor holds on the second flow")),
]
TAGS = [M._tag(t, c) for t in (100, 200, 300) for c in M.T1_CASES]
NEW = [M._tag(200, c) for c in M.T2_NEW]
SPEC += [(f"{q}_{g}", "value", V()) for q in ("floor", "ratio", "corner") for g in TAGS + NEW]
SPEC += [(f"rate_{g}", "value", V()) for g in TAGS]
SPEC += [(f"floor_percent_{g}", "value", V()) for g in ("t300_case1", "t300_case2")]
SPEC += [(f"outlet_{c}_{t}", "value", V()) for t in (100, 200, 300) for c in ("CFD",) + M.T1_CASES]
SPEC += [(f"outlet_dev_{c}_200", "value", V()) for c in M.T1_CASES]
SPEC += [(f"mean_dev_{c}_{t}", "value", V()) for t in (100, 200, 300) for c in M.T1_CASES]
SPEC += [(n, "value", V()) for n in ("sigma_factor_min", "sigma_factor_max", "common_low", "common_high", "other_time_case1", "other_time_case2", "smooth_needed", "smooth_5", "smooth_10",
                                     "hidden_min", "hidden_max", "mabs_least_max_t200_case2", "mabs_cell_1", "mabs_cell_2", "sec_ratio_max", "sec_factor_min", "sec_factor_max",
                                     "rate_mixed_100", "rate_mixed_200", "rate_mixed_300")]
SPEC += [(f"{q}_{c}", "value", V()) for q in ("two_layers", "two_layers_worst", "ms_other_layers", "zone_average_layers") for c in M.T1_CASES]
SPEC += [(f"sec_sigma_{f}_{c}", "value", V()) for f in ("fig5", "fig6") for c in ("CFD",) + M.T1_CASES]
SPEC += [(f"sec_rms_{f}_{c}", "value", V()) for f in ("fig5", "fig6") for c in M.T1_CASES]
SPEC += [(f"order_{q}_{t}", "value", V(2e-3)) for q in ("mean", "sigma", "third") for t in (100, 200, 300)]
SPEC += [(f"order_ref_{q}_{t}", "value", V(2e-3)) for q in ("mean", "sigma", "third") for t in (100, 200, 300)]
SPEC += [(f"{q}_{k}_{t}", "value", V(1e-4)) for k in NAMES for t in (100, 200, 300) for q in ("rms", "share", "rate") if (k, q) != ("one", "share")]
SPEC += [(f"cells_{k}_{t}", "value", V(1e-4)) for k in ("without", "with") for t in (200, 300)] + [("scheme_dispersion", "value", V(1e-4))]
SPEC += [(f"excess_{z}_{k}", "value", V(1e-3)) for z in ("one", "blocks") for k in ("slow", "fast")]
SPEC += [("reuse_share_min", "value", V(1e-4)), ("reuse_rate_100", "value", V(1e-4))]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies run again)
    ("tables: variances in place of standard deviations", replace(C0, spread="var"), ("tables",)),
    ("tables: errors four times the print", replace(C0, eps_factor=4.0), ("tables", "sections")),
    ("tables: errors a third of the print", replace(C0, eps_factor=1 / 3), ("tables",)),
    ("tables: two printed decimals (half unit 5e-3)", replace(C0, half=5e-3), ("tables",)),
    ("tables: error of Case 2'' as printed, 0.335", replace(C0, eps_2b=0.335), ("tables",)),
    ("tables: rate without the variance", replace(C0, rate_sigma=False), ("tables", "reuse")),
    ("tables: residence time 440 s", replace(C0, tau_outlet=440.0), ("tables",)),
    ("tables: tank mean in place of the outlet", replace(C0, outlet_as_mean=True), ("tables",)),
    ("tables: CFD mean 2 % high", replace(C0, cfd_mean=1.02), ("tables", "sections")),
    ("sections: colour scale read as 0 to 0.5", replace(C0, scale=0.5), ("sections",)),
    ("sections: each case against itself blurred to 1 m", replace(C0, blur=True), ("sections",)),
    ("sections: mean absolute difference for the rms", replace(C0, measure="mabs"), ("sections",)),
    ("sections: no border cells dropped", replace(C0, border=0), ("sections",)),
    ("field: first-order upwind", replace(C0, antidiffusion=False), ("ladder",)),
    ("field: dispersion 10 % high", replace(C0, dispersion=0.022), ("ladder",)),
    ("companion only: dispersion 0.1 % high", replace(C0, companion=1e-3), ("companion",)),
    ("balance only: outlet read one cell upstream", replace(C0, outlet_column=-2), ("companion",)),
    ("field: circulation strength 2.0", replace(C0, strength=2.0), ("zones", "dispersion")),
    ("zoning: tolerances half as large again", replace(C0, tol_factor=1.5), ("zones",)),
    ("zoning: strain tolerance 0.5 1/s2", replace(C0, strain_tol=0.5), ("zones",)),
    ("zone averages: zones not weighted by volume", replace(C0, split_weights=False), ("zones",)),
    ("floor: one zone in place of the 100 blocks", replace(C0, floor_zones="one"), ("zones",)),
    ("2500 zones: half the dispersion between zones", replace(C0, cells_exchange=0.5), ("zones", "reuse")),
    ("2500 zones: dispersion in the model without it", replace(C0, cells_dispersion=1.0), ("zones", "reuse", "dispersion")),
    ("zones: no dispersion in the models that should have it", replace(C0, cells_exchange=0.0), ("dispersion",)),
    (f"sensitivity, not a defect: small dispersion {C0.dispersion:g} in place of {C0.small_dispersion:g}", replace(C0, small_dispersion=C0.dispersion), ("dispersion",)),
    ("summed matrix only: net flows between zones", replace(C0, net_flows=True), ("network",)),
    ("Eq. 9 only: tank volume 1 % high", replace(C0, volume_factor=1.01), ("network",)),
    ("reaction: rate constant doubled in the zone models only", replace(C0, k_zone=2.0), ("reaction",)),
    ("reaction: 100 blocks in place of the one zone", replace(C0, excess_zone="blocks"), ("reaction",)),
    ("reaction: slow rate constant halved in the zone models only", replace(C0, k_slow_zone=0.5), ("reaction",)),
    ("reaction: rate constant 1 % high in the newton route only", replace(C0, k_newton=1.01), ("reaction",)),
    ("reaction: rate constant 1 % high on the finer grid only", replace(C0, k_fine=1.01), ("reaction",)),
    ("reaction: derivative of the rate 1 % high in the Jacobian", replace(C0, jac_rate=1.01), ("jacobian",)),
    ("second flow: circulation not reversed", replace(C0, other_strength=2.4), ("reuse", "dispersion")),
    ("floor on the second flow: sum in place of the difference of sigma", replace(C0, floor_sum=True), ("reuse",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = M.run(cfg, only, DATA)
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
FIRST = ("disp_raises_small_02_chosen", "refine_falls_small", "eps_r_own_t1", "t1_count", "t1_weakest", "t2_count", "order_count", "outlet_worst_200", "sec_ratio_min", "sec_sigma_dev", "two_layers_count", "order_min", "limit_gap_sigma", "share_worst", "cells_with_100", "cells_worse",
         "excess_fall")
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = sorted(((m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_), key=lambda h: FIRST.index(h[0]) if h[0] in FIRST else 99)
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the paper's zone models are wrong, or why the printed errors are small. That the printed standard deviations are checked beyond the two drawn sections at 200 s; at 100 s, the time of the message, nothing is drawn.
# That the chosen flow is the paper's, or that any number computed on it holds for the paper's tank. That more zones are worse in general. That one way of drawing zones is better than another on the chosen flow.
# A rate excess once the reactants are used up. That dispersion between zones is a general remedy: for zones so wide that $|u|$ times half their width is more than twice the dispersion coefficient, it mostly raised the error.

# %% [markdown]
# ## What pymrm adds
#
# The tests of the printed tables use NumPy only. pymrm solves the tracer and one reaction on a flow chosen by this page; it does not compute the flow, and no number of that section belongs to
# the paper's tank. It supplies the convection, gradient, divergence and coefficient operators, the upwind matrix that becomes the zone model by summing rows and columns, `newton` for the
# reaction, and the checks `observed_orders` and `check_jacobian`. The zoning algorithm is plain Python after p. 515.
#
# The over-mixing of Cases 1 and 2 and the use of the standard deviation as a measure of segregation are the paper's. The floor of the error and the rate relation are elementary identities. What this
# page adds is the test of the printed error column with them, the rate numbers, and the outlet comparison.

# %% [markdown]
# ## Reuse

# %%
say("Each piece of advice was run on a second flow, the chosen one with the circulation reversed ($C$ = <<c:.1f>>), with 10 x 10 blocks.\n\n"
    "1. **Print the standard deviation of both fields beside the error**, and check that the error is at least their difference: `error_floor(mean_h, sigma_h, mean_c, sigma_c, half=...)` "
    "gives the floor, with `half` for rounded input. Take both means and standard deviations over the same cells, weighted by volume, not over the list of zones. On the second flow the floor is <<reuse_share_min:.2f>> to <<reuse_share_max:.2f>> of the error.\n"
    "2. **For a slow reaction between two unmixed feeds compare $\\bar x(1-\\bar x) - \\sigma^2$ of both fields** (`slow_rate`). On the second flow it gives the rate excess of the direct average, "
    "<<reuse_rate_100:+.1f>> % at 100 s, to round-off.\n"
    "3. **Do not use the standard deviation alone.** The floor can be a small part of the error, on both flows. The paper says the same: a single parameter is \"certainly not sufficient\" (p. 518).\n"
    "4. **Test dispersion between the zones; do not add it by rule.** The flows between well-mixed zones already spread the tracer like a dispersion of about $|u|$ times the zone width over 2. "
    "On both flows adding $D$ = <<d:.3f>> m²/s lowered the error of 0.2 m zones, where that product is <<scheme_dispersion:.3f>> m²/s on average. On the chosen flow it raised the error of 1 m zones at 200 and 300 s "
    "(at 300 s from <<zd_chosen_big_m1_without_300:.3f>> to <<zd_chosen_big_m1_with_300:.3f>>), on the second flow at all three times, and with $D$ = <<small:.3f>> m²/s it raised the error of 0.2 m zones at all three times "
    "on the chosen flow and at two of three on the second (table above). In the table above it lowered the error in <<crit_above_lowered:d>> of <<crit_above:d>> cases with $D$ at <<r_hi:.1f>> times that product, and raised it in "
    "<<crit_below_raised:d>> of <<crit_below:d>> with $D$ at most <<r_lo:.2f>> times it. The table has nothing in between. For zones of 0.1 m, with $D$ at <<r_fine:.2f>> times the product, "
    "it lowered the error at 100 s from <<fine_10000_without_100:.3f>> to <<fine_10000_with_100:.3f>>, so on the chosen flow the change lies below 1. "
    "Here $|u|$ is the mean size of a velocity component (<<u_c:.3f>> m/s), not the mean speed.\n\n"
    "**Your own flow:** replace `stream` in `model.py` by your stream function and restart the kernel, because results are cached (same 10 m section, inflow through the left wall and outflow through the right one; tried with the outlet at mid-height; a flow that enters through the outlet port raises `ValueError`, and the fractions must stay between 0 and 1); `delta_zones` takes any properties on a square grid and `zone_matrix` sums the matrix over the zones, for a map of 50 x 50 cells.\n\n"
    "**Related pages:** `A2.4` (a chain of tanks, the one-dimensional zone model), `A2.8` (bounds on mixing for a known residence time distribution), `A2.1` (inlet and outlet conditions of a vessel), `A2.9` (micromixing).",
    c=C0.other_strength, d=C0.dispersion, small=C0.small_dispersion, r_hi=C0.dispersion / B["scheme_dispersion"], r_lo=C0.small_dispersion / B["scheme_dispersion"],
    r_fine=2 * C0.small_dispersion / B["scheme_dispersion"], u_c=2 * B["scheme_dispersion"] / (M.LENGTH / M.M))

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

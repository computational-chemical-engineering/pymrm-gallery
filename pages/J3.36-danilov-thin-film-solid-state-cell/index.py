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
# title: "Danilov et al. (2011): a thin-film solid-state Li-ion cell and its recombination constant"
# description: "A lithium film, 1.5 um of Li3PO4 and 320 nm of LiCoO2: how much voltage the solid electrolyte costs, which recombination constant the paper's own electrolyte curves need, and how far that constant changes the largest steady current."
# categories: [sec:J, struct:S4, struct:S10, tier:T2, data:tier4]
# date: 2026-12-23
# ---
#
# # Danilov et al. (2011): a thin-film solid-state Li-ion cell and its recombination constant
#
# **Catalog ID:** `J3.36` · **Structures:** `S4`, `S10` · **Tier:** T2
#
# **In this model of a solid electrolyte most lithium is bound to the matrix. Only the part that has come loose
# crosses the film, and a recombination constant sets how fast the two forms return to equilibrium. Danilov et al.
# (2011) print 0.90e-8 m3/(mol s), but with the rest of their Table II the model follows their own electrolyte
# curves only with about 0.90e-6: at their highest current, 5.12 A/m2 (51.2 C, the nominal charge in 1/51.2 hour),
# the film then loses 101 mV after 50 s, as they draw, against 148 mV with the printed value. With about 0.90e-6
# the film can also carry that current in a steady state; with the printed value it can carry less than half of
# it. To reproduce the paper, use about 0.90e-6; the curves were computed by the paper, so which value holds for a
# real film stays open.**
#
# How well the curves fix the constant depends on the total lithium. At the measured 60.1 kmol/m3, with both
# diffusivities, the mobile fraction and a time offset refitted, 0.90e-6 meets Fig. 11 to 0.1 mV rms, 0.8e-6 and
# 1.0e-6 to 0.4 and 0.3 mV, and 0.5e-6 misses it by 1.5 mV. With the total free as well, but not
# below the 17.2 kmol/m3 of mobile lithium that Fig. 12 draws at the lithium wall after 50 s, 0.5e-6 to 1.1e-6 all
# reach about 0.3 mV, with totals from 17 to more than 1000 kmol/m3. What the curves fix is the rate at which a
# small departure from equilibrium dies out, about 2.2e-2 1/s; the printed constant allows at most 3.6e-4 1/s with
# such a total and the 10.8 kmol/m3 of mobile lithium that Fig. 12 draws before the discharge. The curves are model
# curves of the paper (digitised), not measurements.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.24.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.36-danilov-thin-film-solid-state-cell"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, interp_cntr_to_stagg, NumJac, newton,
# checks.observed_orders and checks.find_roots.
import contextlib
import io
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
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
# A thin-film cell has no liquid and no porous electrode: a dense lithium film, a dense solid electrolyte and a
# dense LiCoO2 film lie on top of each other. The cell of the paper holds 10 uAh on 1 cm2 and was discharged at
# up to 51.2 C. The paper models the whole cell and ranks the losses. At 51.2 C, from the second half of the
# discharge on, the electrolyte gives "at least half of the total overpotential" (p. A220; the abstract omits the
# condition), and diffusion in the LiCoO2 film ends the discharge (p. A221). This page does not dispute that
# ranking. It asks whether the drawn electrolyte curves follow from the printed constants, and what changes with
# the one constant that does not fit.
#
# **What later papers say.** Fabre et al. (2012, p. A104) call some of the fitted values "somewhat
# questionable": the transference number of only 0.15, and a lithium diffusivity in LiCoO2 one to two orders of
# magnitude below the usual values. Danilov et al. state that their diffusivity in LiCoO2 agrees with reported
# experimental results (p. A221). Kazemi et al. (2019), with Danilov as corresponding author, fit discharge curves
# of the same cell again (three are shown). Their Table II prints the recombination constant as 9.0e-9 m3/(mol s), the same
# number, with other values for the mobile fraction and for both diffusivities.

# %% [markdown]
# ## The published model
#
# **Dissociation (Eq. 14, p. A217).** Bound lithium Li0 gives a mobile ion Li+ and an uncompensated negative
# charge n-, and the two recombine. With $a_0$ the total lithium and $a$ the mobile part, the net rate is
# $r = k_d (a_0 - a) - k_r a^2$. At equilibrium a fraction $\delta$ is mobile, so
# $k_d = k_r a_0 \delta^2/(1-\delta)$. The **recombination constant** $k_r$ sets how fast this equilibrium is
# restored; it does not change the equilibrium.
#
# **Transport (Eqs. 15 to 17).** Both charges diffuse and migrate, with $\psi = F\varphi/(RT)$:
#
# $$J_\pm = -D_\pm\left(\frac{\partial a}{\partial y} \pm a\frac{\partial \psi}{\partial y}\right),\qquad
#   \frac{\partial a}{\partial t} = -\frac{\partial J_\pm}{\partial y} + r,\qquad a(y,0)=\delta a_0 .$$
#
# The negative charge cannot leave the film, $J_- = 0$ at both walls, and lithium carries the current there,
# $J_+ = i/F$. The page counts the current density $i$ positive on discharge and every loss negative, as the
# figures do. With the paper's own definitions the signs of Eqs. 16c and 16d are opposite to those of Eq. 18;
# Eq. 18 agrees with the drawn profiles and is used here.
#
# **The paper's reduction (Eqs. 18 to 20).** For the derivation the paper refers to Danilov and Notten,
# Electrochim. Acta 53, 5569 (2008), not read for this page. Elimination of the potential leaves one diffusion equation with
# $D_a = 2D_+D_-/(D_++D_-)$ and the slope $-i/(2FD_+)$ at both walls. The loss over the film is
#
# $$\eta = \frac{RT}{F}\ln\frac{a(L)}{a(0)} + \varphi(L)-\varphi(0),$$
#
# a diffusion part and a migration part.
#
# **Electrode (Eq. 21).** Lithium diffuses into the LiCoO2 film with one constant $D_{Li}$, a constant flux on
# the electrolyte side and no flux at the collector.
#
# | symbol | meaning | code |
# |---|---|---|
# | $a_0$, $\delta$, $a_{eq}=\delta a_0$ | total lithium, mobile fraction, mobile lithium at equilibrium | `Film.a0`, `delta`, `ae` |
# | $k_r$, $k_d$ | recombination and dissociation constants | `Film.kr`, `kd` |
# | $D_+$, $D_-$ | diffusivities of Li+ and n- in the electrolyte | `Film.Dp`, `Dn` |
# | $L$, $M$ | thickness of electrolyte and electrode | `Film.L`, `Electrode.M` |
# | $\ell=\sqrt{D_a/(k_d+2k_ra_{eq})}$ | reaction length | `Film.length` |
# | $x = a_{LiCoO_2}/a_{max}$ | lithium content of the electrode | `Electrode.content` |

# %% [markdown]
# ## Parameters and assumptions
#
# Table II (p. A220) prints the constants. Table II calls the thicknesses design parameters, the text says they
# were determined by electron microscopy (p. A221); the total lithium comes from neutron depth profiling, and $k_r$, $\delta$, $D_+$, $D_-$ and $D_{Li}$ were fitted by the authors. The number
# for $k_r$ is printed in the table and again in the text (p. A221).
#
# **Assumptions of the paper:** one dimension, activities equal to concentrations, constant diffusivities,
# electroneutrality, 25 C, no loss at the lithium metal.
#
# **Read from the paper's figures:** 1 C is 0.1 A/m2. The measured points of Fig. 5 (p. A219) stand at 16, 32, 64 and
# 128 uA/cm2, and their charges at 3.0 V are those of the 1.6, 3.2, 6.4 and 12.8 C curves of Fig. 3. The lithium
# content of the electrode in Fig. 12 rises between 20 and 50 s at a rate that is 5.11 A/m2. At 5.0 A/m2 the gap on
# Fig. 11 without the time offset is 1.15 mV, outside the 1 mV rule.
#
# **CHOSEN by this page:**
#
# - The lithium content of the electrode at the start is read from Fig. 12; it is not printed there. Kazemi et al.
#   print 11650 mol/m3 for this cell (x = 0.50), which gives 50.9 s for a full electrode surface in place of 50.6 s.
# - One time offset of 0.74 s between the drawn 51.2 C curves of Figs. 11 and 12 and the model. Every verdict on
#   Fig. 11 is also given without it.
# - The comparison points, the fit weights (1 mV on Fig. 11, 0.1 kmol/m3 on Fig. 12) and every threshold.
#
# The rate constant of the charge transfer at the LiCoO2 surface is not used in any result.

# %%
TABLE = load_data("danilov2011-table2.csv", page=PAGE, dtype=str).set_index("symbol")
print(TABLE[["value", "unit", "origin"]].to_string())
pv = lambda s: float(TABLE.value[s])
FILM = M.Film(L=pv("L") * 1e-9, a0=pv("a0"), kr=pv("kr"), delta=pv("delta"), Dp=pv("D_Li_plus"), Dn=pv("D_n_minus"))

# %% [markdown]
# ## The data
#
# All curves are DIGITISED from the vector paths of the paper's figures, read before any model was run.
#
# - **Model curves of the paper:** Fig. 8a and 8b (electrolyte line at 3.2 C and 51.2 C), Fig. 11 (diffusion,
#   migration and total loss of the electrolyte at 51.2 C) and Fig. 12 (profiles at 0, 20 and 50 s).
# - **Measured:** Fig. 3, the discharge curves; only the 51.2 C curve is used, for its charge at 3.0 V.
#
# Fig. 10 shows the electrolyte profiles of Fig. 12 as a surface in time and is not scored: it is a projection
# in three dimensions. Fig. 7 compares cell voltages; they depend on every layer and are not used for the electrolyte.

# %%
FILES = {n: load_data(f"danilov2011-{n}.csv", page=PAGE, dtype=({"c_rate": str} if n == "fig3" else None))
         for n in ("fig3", "fig8a", "fig8b", "fig11", "fig12")}
print(cite_data(load_meta("danilov2011-fig11.csv", page=PAGE)))
DRAWN = M.Drawn(FILES["fig11"], FILES["fig12"], FILES["fig8a"], FILES["fig8b"])
_c = FILES["fig3"][FILES["fig3"].c_rate == "51.2"]
_k = np.flatnonzero((_c.voltage_V.to_numpy()[:-1] >= 3.0) & (_c.voltage_V.to_numpy()[1:] < 3.0))
assert _k.size == 1                                   # the measured curve crosses 3.0 V once, on a vertical segment
Q_MEASURED = float(_c.q_out_uAh_cm2.to_numpy()[_k[0]])
T_END_8B = 60 * float(FILES["fig8b"].query("component == 'total'").time_min.max())
DATA = SimpleNamespace(
    drawn=DRAWN, check=load_data("check_values.csv", page=PAGE).set_index("name"),
    top12=1e3 * float(DRAWN.p12["electrolyte", 50].a_kmol_m3.max()),          # largest a drawn in Fig. 12, mol/m3
    q_measured=Q_MEASURED, q_fig8b=T_END_8B * 5.12 / 36)
ELECTRODE = M.Electrode(M=pv("M") * 1e-9, a_max=pv("a_max"), D=pv("D_Li"),
                        x0=1e3 * float(DRAWN.p12["electrode", 0].a_kmol_m3.iloc[0]) / pv("a_max"))
CFG = M.Config(printed=FILM, figure=replace(FILM, kr=0.90e-6), electrode=ELECTRODE,
               fit_start=replace(FILM, kr=0.90e-6), refit_kr=FILM.kr)
print(f"x at t = 0 from Fig. 12: {ELECTRODE.x0:.4f}")

# %% [markdown]
# ## PyMRM implementation
#
# `TwoSpecies` solves Eqs. 15 to 17 as they stand, on `(n, 2)`: field 0 is $a/a_{eq}$, field 1 is $\psi$.
#
# - `construct_grad` and `construct_div` act on faces graded towards both walls, where the profiles are steepest.
#   The gradient operator has zero slope for both fields at the walls, which is the condition $J_-=0$ there.
# - `interp_cntr_to_stagg` gives the face value of $a$ in the migration flux.
# - Row 0 of a cell is the balance of the negative charge. Row 1 states $J_+-J_-=i/F$ at the cell's left face,
#   and $\psi=0$ in the first cell. This algebraic row replaces the second balance.
# - `NumJac((n, 2))` differentiates the pointwise dissociation term; the flux Jacobian is analytic. `newton`
#   solves each step.
# - Time runs on $t=Ts^2$ with uniform $s$, because the wall layers grow as $\sqrt t$; variable-step BDF2.
# - The wall concentrations follow from the wall slope $-i/(2FD_+)$, not from the nearest cell centre.
#
# The migration flux, the current row and the wall values are the page's own code: pymrm has no electroneutral or
# battery component. All reported losses are extrapolated from 60 and 120 cells (120 and 240 steps). The refits use
# `reduced_march`, the paper's Eq. 18 with one tridiagonal system per step. Before any result, every function
# must reproduce the check table, computed with other numerics (collocation for Eq. 18).

# %%
_t = time.time()
ROWS_2S = M.two_species_rows(CFG)
CHECK = assert_check_values(ROWS_2S | M.closed_rows(CFG), page=PAGE)
_pde = {k: v for k, v in ROWS_2S.items() if "3.2C" not in k}
B = M.study_rows(CFG, DATA, _pde)
print(f"{len(ROWS_2S)} rows of the two-species model, {len(CHECK) - len(ROWS_2S)} rows of scales, limits and the electrode")
KEEP = {k: {} for k in ("figures", "refits", "free", "near")}
B |= M.study_end(CFG, DATA) | M.study_figures(CFG, DATA, KEEP["figures"])
B |= M.study_refits(CFG, DATA, KEEP["refits"]) | M.study_free_fit(CFG, DATA, KEEP["free"])
B |= M.study_near(CFG, DATA, KEEP["near"]) | M.study_total(CFG, DATA)
for _n in ("orders", "limit", "electrode", "scales", "alt"):
    B |= M.STUDIES[_n](CFG, DATA)
T_BASE = time.time() - _t

# %% [markdown]
# Rows of the check table for closed forms (scales, the electrode series) guard the transcription only. The rows of
# the profiles, losses, depletion time and limiting currents come from an independent discretisation.
#
# ## Results
#
# ### 1. The scales of the film

# %%
say(f"""At switch-on no gradient exists and the loss is ohmic: {-B['instant_loss']:.1f} mV at 51.2 C. The text gives a
"40 mV voltage drop" that is "instantaneously formed" (p. A221); with a recombination constant of 0.90e-6 the model
reaches 40 mV after {B['time_40mV']:.2f} s.

After that, mobile lithium builds up at the lithium side, where it recombines, and falls at the LiCoO2 side, where
bound lithium dissociates. Both act over a **reaction length**: {B['length_figure']:.2f} um with 0.90e-6 m3/(mol s) and
{B['length_printed']:.2f} um with the printed 0.90e-8, in a film of {1e6 * FILM.L:.1f} um. With the printed value the reaction
therefore does little at first: after 20 s the lithium wall is at {ROWS_2S['a_li_face_krprinted_20s'] / 1e3:.2f} kmol/m3, against
{M.wall_without_reaction(FILM, 5.12, 20.0) / 1e3:.2f} without any reaction and {ROWS_2S['a_li_face_kr100_20s'] / 1e3:.2f} with 0.90e-6.""")

# %% [markdown]
# ### 2. The electrolyte with both constants, against the drawn curves

# %%
SF, SP = KEEP["figures"]["figure"][0], KEEP["figures"]["printed"][0]
TF, TP = KEEP["figures"]["figure"][1], KEEP["figures"]["printed"][1]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
C1, C2 = "C0", "C3"
for tr, col, lab in ((TF, C1, "0.90e-6"), (TP, C2, "0.90e-8 (printed)")):
    t1, t2 = np.linspace(0, tr["on"].T_end, 300), np.linspace(0, 114, 300)
    t = np.r_[t1 + M.T_OFFSET, t2 + M.T_OFF]
    ax[0].plot(t, np.r_[tr["on"].at("tot", t1), tr["rest"].at("tot", t2)], color=col, label=f"total, {lab}")
    ax[0].plot(t, np.r_[tr["on"].at("dif", t1), tr["rest"].at("dif", t2)], color=col, ls="--", lw=1,
               label=f"diffusion part, {lab}")
    for time_, ls in ((20, "-"), (50, "--")):
        yy = np.linspace(0, FILM.L, 200)
        ax[1].plot(yy * 1e6, tr["on"].profile(time_ - M.T_OFFSET, yy) / 1e3, color=col, ls=ls, label=f"{time_} s, {lab}")
_ts = np.r_[np.arange(2, 65, 4.0), 68, 72, 80, 90, 105, 120, 150, 175]
ax[0].plot(_ts, DRAWN.fig11("tot", _ts), "ko", ms=4, mfc="none", label="Fig. 11, drawn")
ax[0].plot(_ts, DRAWN.fig11("dif", _ts), "ko", ms=4, mfc="none")
ax[0].axvline(B["c13_time_full"], color="0.5", lw=1, ls=":")
ax[0].text(B["c13_time_full"] - 1, -225, "electrode\nsurface full", ha="right", fontsize=8)
_ys = np.linspace(0, FILM.L, 16)
for time_ in (20, 50):
    ax[1].plot(_ys * 1e6, DRAWN.fig12(time_, _ys) / 1e3, "ko", ms=4, mfc="none",
               label="Fig. 12, drawn" if time_ == 20 else None)
ax[0].set(xlabel="time in Fig. 11, s", ylabel="loss over the electrolyte, mV", title="51.2 C, then rest")
ax[1].set(xlabel="distance from the lithium, um", ylabel="mobile lithium, kmol/m3", title="Profiles at 51.2 C")
ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
plt.show()

# %%
_tab = [("Fig. 11, 15 times from 4 to 64 s, diffusion and migration, rms, mV", "rms11_no_offset", "rms11"),
        ("Fig. 11, 32 times from 2 to 64 s, all three curves, rms, mV", "rms11_dense_no_offset", "rms11_dense"),
        ("Fig. 12, 31 points on each profile, largest gap, kmol/m3", "max12_no_offset", "max12"),
        ("Fig. 8b, 10 times from 5 to 50 s, rms, mV", "rms8b_no_offset", "rms8b")]
print(f"{'gap to the drawn curves':<68}{'no offset':>20}{'offset 0.74 s':>20}")
print(f"{'':<68}{'0.90e-6':>10}{'0.90e-8':>10}{'0.90e-6':>10}{'0.90e-8':>10}")
for lab, a, b in _tab:
    print(f"{lab:<68}{SF[a]:>10.2f}{SP[a]:>10.2f}{SF[b]:>10.2f}{SP[b]:>10.2f}")
print(f"{'not used in any fit: Fig. 11 at rest, 7 times from 72 to 180 s, rms, mV':<68}{SF['rest_no_offset']:>6.2f}{SP['rest_no_offset']:>10.2f}{SF['rest']:>10.2f}{SP['rest']:>10.2f}")
print(f"{'not used in any fit: Fig. 8a, 3.2 C loss at 1100 s, gap, mV':<68}{'':>16}{SF['low']:>10.2f}{SP['low']:>10.2f}")
print(f"\n{'loss of the electrolyte at 51.2 C, no offset, mV':<68}{'0.90e-6':>10}{'0.90e-8':>10}")
for t_, k_ in ((50, "c10_loss_50s"), (M.T_OFF, "c10_loss_end")):
    print(f"  after {t_:5.2f} s{'':<52}{B[k_ + '_figure']:>10.2f}{B[k_ + '_printed']:>10.2f}")
say(f"""**The drawn curves follow from Table II with 0.90e-6, not with the printed value.** Without a time offset or a refit
the gap on Fig. 11 is {SF['rms11_no_offset']:.2f} mV rms against {SP['rms11_no_offset']:.1f} mV. The printed value also misses the rest
period and the 3.2 C line, which no fit on this page uses.

*The offset.* The drawn 51.2 C curves lag the model slightly. One offset of 0.74 s lowers the gap on Fig. 11 to
{SF['rms11']:.2f} mV; it does not help the printed value, nor carry over to Fig. 8b. The cause is not established: the text has
the drop at switch-on form instantaneously (p. A221), but the drawn migration line reaches the model's switch-on loss,
{-B['instant_loss']:.1f} mV, only after {B['time_drawn_instant']:.1f} s. Without the offset the largest gap on Fig. 11 is {SF['max11_dense_no_offset']:.1f} mV, at {SF['time_of_max11']:.0f} s, the
earliest point compared.

*The end of the curve.* The paper gives "110 mV at the end of discharging" (p. A221). The current of Fig. 11 lasts
{M.T_OFF:.2f} s; there the model loses {B['c10_loss_end_figure']:.1f} mV with 0.90e-6 and {B['c10_loss_end_printed']:.1f} mV with the printed value.
The simulated cell of Fig. 8b ends after {T_END_8B:.1f} s, so the current of Fig. 11 lasts longer than the simulated discharge
and about as long as the measured one ({B['measured_time']:.1f} s to 3.0 V, from the charge in Fig. 3). At 50 s the losses are
{B['c10_loss_50s_figure']:.1f} and {B['c10_loss_50s_printed']:.1f} mV.

*What this does not say.* This page cannot say why the curves and the printed number (also in Kazemi et al.) differ.
A slip of units does not explain it: between m3, dm3 and cm3, or s, min and h, no conversion gives a factor of 100.
Kazemi et al. fitted a different set (mobile fraction {CFG.kazemi.delta:.2f}), whose dissociation constant, 9.0e-7 1/s,
belongs to 9.0e-9 by the equilibrium relation ({B['kd_kazemi']:.2e} 1/s): do not carry 0.90e-6 over to it.""")

# %% [markdown]
# ### 3. Can another constant do it?
#
# The other constants of Table II that enter the electrolyte are refitted at the printed recombination constant,
# each alone and four together, always with a free time offset. The fit uses the 15 times of Fig. 11 and the two
# profiles of Fig. 12.

# %%
RF, FR = KEEP["refits"], KEEP["free"]
_names = {"Dp": "D+", "Dn": "D-", "delta": "mobile fraction", "a0": "total lithium", "L": "thickness", "area": "area"}


def _line(label, r):
    f = r["film"]
    print(f"{label:<44}{r['rms11']:>8.2f}{r['max12']:>8.2f}{r['offset']:>8.2f}{f.kr:>10.2e}{f.Dp:>10.2e}{f.Dn:>10.2e}"
          f"{f'{f.a0 / 1e3:.1f}' if f.a0 < 1e6 else '> 1000':>8}{f.delta:>7.3f}{1e6 * f.L:>6.2f}{r['area']:>6.2f}")


print(f"{'':<44}{'Fig. 11':>8}{'Fig. 12':>8}{'offset':>8}{'kr':>10}{'D+':>10}{'D-':>10}{'a0':>8}{'delta':>7}{'L':>6}{'area':>6}")
print(f"{'free constants (and the time offset)':<44}{'mV rms':>8}{'max':>8}{'s':>8}{'m3/mol/s':>10}{'m2/s':>10}{'m2/s':>10}{'kmol/m3':>8}{'-':>7}{'um':>6}{'cm2':>6}")
for k_, r_ in RF["single"].items():
    _line(f"printed kr: {_names[k_]}", r_)
_line("printed kr: D+, D-, a0, delta", RF["best"])
_line(f"  the same, a0 at least {DATA.top12 / 1e3:.1f} kmol/m3", RF["held"])
_line("0.90e-6: none", FR["offset"])
_line("kr free", FR["alone"])
_line("kr, D+, D-, a0, delta free", FR["best"])
_line("  six free, offset 0 to 1.5 s, a0 at least 17.2", RF["wide"])
NEAR = KEEP["near"]["fits"]
for k_, r_ in NEAR.items():
    _line(f"kr held at {k_:.1e}: D+, D-, a0, delta", r_)
print("largest steady current of the three held fits, C: " + ", ".join(f"{v:.1f}" for v in KEEP["near"]["limits"].values()))
_a0 = [r_['film'].a0 / 1e3 for r_ in NEAR.values()]
say(f"""**One constant alone does not repair the printed value:** the best of the {len(RF['single'])} leaves {B['c8_single_best_rms']:.1f} mV rms on Fig. 11.
Four together come close ({B['c8_rms_free']:.2f} mV), but only with a total lithium of {B['c8_a0_free']:.1f} kmol/m3 and
{100 * RF['best']['film'].delta:.1f} % of it mobile, while Fig. 12 draws {DATA.top12 / 1e3:.1f} kmol/m3 of mobile lithium. With the total at or above
that value the best fit leaves {B['c8_rms_bounded']:.1f} mV, and {B['c8_rms_six']:.1f} mV with thickness and area free too (offset 0 to 1.5 s).
The measured total in Table II is {FILM.a0 / 1e3:.1f} kmol/m3.

**With the recombination constant free, the curves return about 0.9e-6:** {FR['alone']['film'].kr * 1e6:.3f}e-6 alone and
{FR['best']['film'].kr * 1e6:.3f}e-6 with the four others free. Held at 0.5e-6, 0.7e-6 and 1.1e-6 the fits reach {B['c14_near_worst_rms']:.1f} mV rms at worst, with
limits of {B['c14_near_limit_low']:.1f} to {B['c14_near_limit_high']:.1f} C ({B['c11_rate_figure']:.1f} C holds for the other constants of Table II), but they
take a total lithium of {_a0[0]:.1f}, {_a0[1]:.1f} and {'more than 1000' if _a0[2] > 1000 else f'{_a0[2]:.1f}'} kmol/m3. At the measured {FILM.a0 / 1e3:.1f} the
constants 0.5e-6 and 1.1e-6 leave {B['c15_rms_total_05']:.1f} and {B['c15_rms_total_11']:.1f} mV. The curves were read to about 0.15 mV.

**The rate of the reaction.** Near equilibrium it relaxes at $k_d+2k_ra_{{eq}}$, with $k_d=k_ra_{{eq}}^2/(a_0-a_{{eq}})$.
Table II with 0.90e-6 gives {B['rate_figure']:.1f}e-2 1/s and the held fits {B['c14_near_rate_low']:.1e} to {B['c14_near_rate_high']:.1e} 1/s. With the printed
constant, the drawn $a_{{eq}}$ of Fig. 12 and a total of at least {DATA.top12 / 1e3:.1f} kmol/m3 it is at most {B['rate_printed_max']:.1f}e-4 1/s,
whatever the diffusivities.""")

# %% [markdown]
# ### 4. The largest steady current
#
# In a steady state the lithium wall supplies the ions and the LiCoO2 wall takes them. The current is largest when the
# mobile concentration at the LiCoO2 wall is zero. Above that current this model has no steady state. The limit is computed by quadrature of the steady form of Eq. 18. For a film much thicker than
# the reaction length it has a closed form, worked out for this page (no search for earlier derivations was made):
#
# $$i_{lim}\to 2FD_+\sqrt{\frac{2k_ra_0^3}{D_a}\left[\frac{\delta^3(1-\delta/2)}{1-\delta}-\frac{\delta^3}{3}\right]}.$$

# %%
_kr = np.geomspace(1e-9, 1e-5, 41)
_il = np.array([M.limiting_current(replace(FILM, kr=k)) for k in _kr])
_cl = np.array([M.limit_long_film(replace(FILM, kr=k)) for k in _kr])
fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
ax.loglog(_kr, _il / M.A_PER_C, "C0", label="steady limit of the 1.5 um film")
ax.loglog(_kr, _cl / M.A_PER_C, "k--", lw=1, label="closed form, thick film")
ax.axhline(51.2, color="0.5", lw=1, ls=":")
ax.text(1.1e-9, 54, "51.2 C", fontsize=8)
for f_, c_, l_ in ((CFG.figure, C1, "0.90e-6"), (CFG.printed, C2, "0.90e-8 (printed)")):
    ax.plot(f_.kr, M.limiting_current(f_) / M.A_PER_C, "o", color=c_, label=l_)
ax.set(xlabel="recombination constant, m3/(mol s)", ylabel="largest steady current, C", title="Largest steady current of the film")
ax.legend(fontsize=8)
plt.show()
say(f"""The film can carry {B['c11_rate_figure']:.1f} C ({B['c11_limit_figure']:.2f} A/m2) with 0.90e-6 and {B['c11_rate_printed']:.1f} C
({B['c11_limit_printed']:.2f} A/m2) with the printed value. A limit of 51.2 C belongs to {B['c11_kr_at_51C']:.3f}e-6. With a vanishing constant
it is still {B['c11_rate_slow']:.1f} C: the profile is then a straight line down to zero at the LiCoO2 wall, its height set by
dissociation balancing recombination over the film. At 0.90e-6 the closed form is {100 * B['c11_closed_gap']:.1f} % low
({FILM.L / CFG.figure.length:.1f} reaction lengths); at the printed value ({FILM.L / CFG.printed.length:.2f}) it does not apply.

At 51.2 C the film with the printed value would run out of mobile lithium after {B['depletion_printed']:.1f} s. The simulated
electrode surface is full before that, after {B['c13_time_full']:.1f} s, and the measured cell reaches 3.0 V after
{B['measured_time']:.1f} s.""")

# %% [markdown]
# ### 5. The electrode film and the charge

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
_z = np.linspace(0, ELECTRODE.M, 200)
for t_, c_ in ((20, "C0"), (50, "C1")):
    _cc = DRAWN.p12["electrode", t_]
    ax[0].plot(_z * 1e9, ELECTRODE.content(5.12, t_ - M.T_OFFSET, _z) * ELECTRODE.a_max / 1e3, c_, label=f"model, {t_} s")
    ax[0].plot((_cc.y_um - 1.5) * 1e3, _cc.a_kmol_m3, "ko", ms=3, mfc="none", markevery=5)
ax[0].plot([], [], "ko", ms=3, mfc="none", label="Fig. 12, drawn")
ax[0].set(xlabel="depth in the LiCoO2 film, nm", ylabel="lithium, kmol/m3", title="Electrode at 51.2 C")
ax[1].plot(_c.q_out_uAh_cm2, _c.voltage_V, "k", label="Fig. 3, measured at 51.2 C")
ax[1].axvline(B["c13_charge"], color="C0", ls="--", label="model: electrode surface full")
ax[1].set(xlabel="charge, uAh/cm2", ylabel="cell voltage, V", title="Charge at 51.2 C")
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
plt.show()
say(f"""The electrode panel of Fig. 12 follows from Table II as printed: {B['c12_rms_20s']:.3f} and {B['c12_rms_50s']:.3f} kmol/m3 rms at 20 and
50 s. It does not contain the recombination constant, and it was drawn with the same time offset.

With that diffusivity the surface is full (x = 1) after {B['c13_charge']:.2f} uAh/cm2. The simulated cell of Fig. 8b ends at
{DATA.q_fig8b:.2f} uAh/cm2, but the measured one delivers {DATA.q_measured:.2f} uAh/cm2 down to 3.0 V: the model stops
{-100 * B['c13_against_measured']:.0f} % short. That a single constant diffusivity is the weak point is not a finding of this page: Fabre et al.
question its value (p. A104), and Kazemi et al. let it vary with the lithium content to improve the fit at high rates.

**The measured discharges do not settle the electrolyte.** Two published sets were fitted to measured discharges of the same cell: Table II,
with 15 % of the current carried by lithium and {-B['instant_loss']:.1f} mV lost at switch-on, and the set of Kazemi et al.
(their Table II), with {100 * CFG.kazemi.Dp / (CFG.kazemi.Dp + CFG.kazemi.Dn):.0f} % and {-B['instant_loss_kazemi']:.0f} mV.""")

# %% [markdown]
# ## Validation
#
# - **Two routes.** The two-species model (unknowns: concentration and potential) against the paper's reduction
#   Eq. 18, once by collocation (the check table, no page code) and once by the page's tridiagonal scheme.
# - **Order.** Two definitions: against the collocation value, and self-convergence from three grids. Both must lie
#   between 1.9 and 2.1; the limit itself is compared with the independent route in the check table.
# - **Current balance.** $J_+-J_-=i/F$ at every inner face and step is a row of the system. It holds by construction
#   and tests the solve, not the physics.
# - **Limiting current.** Quadrature against the check table (a boundary-value solver) and against the closed form.
#
# Every rule below was set with the values already known from planning runs. A rule that fails would be reported as failed.

# %%
CH = "chosen"
BD = lambda note, **kw: dict(basis=CH, note=note, **kw)
V = lambda r, **kw: dict(rtol=r, **kw)
SPEC = [
    ("c2_worst_over_rtol", "bound", dict(max=1.0, basis="tolerance", note="gap over rtol, 60 rows of the two-species model at 51.2 C")),
    ("c2_reduction_gap", "bound", BD("two species against the page's Eq. 18, total at 50 and 65.85 s, both constants", max=1e-4)),
    ("c3_order_reference_coarse", "bound", dict(min=1.9, max=2.1, basis="theory", note="total at 50 s, 30 to 60 cells, against collocation")),
    ("c3_order_reference_fine", "bound", dict(min=1.9, max=2.1, basis="theory", note="60 to 120 cells, against collocation")),
    ("c3_order_self", "bound", dict(min=1.9, max=2.1, basis="theory", note="self-convergence, 30, 60 and 120 cells")),
    ("c3_newton_effect", "bound", BD("change by a looser Newton tolerance over the error at 120 cells: the orders are not round-off", max=1e-6)),
    ("c4_current_gap", "bound", dict(max=1e-9, basis="identity", note="J+ - J- against i/F, all steps; a row of the system")),
    ("c5_rms_figure", "bound", BD("mV, Fig. 11, 15 times, two curves, offset 0.74 s", max=0.5, unit="mV")),
    ("c5_rms_printed", "bound", BD("as c5_rms_figure", min=10.0, unit="mV")),
    ("c5_rms_no_offset_figure", "bound", BD("mV, the same points, no offset", max=1.0, unit="mV")),
    ("c5_rms_no_offset_printed", "bound", BD("as c5_rms_no_offset_figure", min=10.0, unit="mV")),
    ("c5_dense_no_offset_figure", "bound", BD("mV, Fig. 11, 32 times, three curves, no offset", max=1.0, unit="mV")),
    ("c5_dense_no_offset_printed", "bound", BD("as c5_dense_no_offset_figure", min=10.0, unit="mV")),
    ("c6_max_figure", "bound", BD("kmol/m3, Fig. 12, 62 points, offset 0.74 s", max=0.1)),
    ("c6_max_printed", "bound", BD("as c6_max_figure", min=1.0)),
    ("fit_offset", "value", V(0.05, unit="s", note="time offset fitted on Figs. 11 and 12 with 0.90e-6, 120 cells")),
    ("c7_kr_alone", "bound", BD("fitted constant over 0.90e-6, others as printed", min=0.95, max=1.05)),
    ("c7_kr_all_free", "bound", BD("fitted constant over 0.90e-6, D+, D-, a0 and delta free", min=0.9, max=1.1)),
    ("c8_a0_over_drawn", "bound", BD("printed kr, four constants free: fitted total lithium over the largest mobile concentration of Fig. 12; it cannot be below 1", max=1.0)),
    ("c8_a0_free", "value", V(0.02, unit="kmol/m3")),
    ("c8_rms_bounded", "bound", BD("mV on Fig. 11, the same with the total at or above that concentration", min=2.0, unit="mV")),
    ("c8_single_best_rms", "bound", BD("mV on Fig. 11, printed kr, best of six single refits", min=2.0, unit="mV")),
    ("c9_low_current_figure", "bound", BD("mV, 3.2 C loss at 1100 s against Fig. 8a", max=0.2, unit="mV")),
    ("c9_low_current_printed", "bound", BD("as c9_low_current_figure", min=5.0, unit="mV")),
    ("c9_rest_figure", "bound", BD("mV, Fig. 11 after switch-off, 7 times, two curves", max=0.5, unit="mV")),
    ("c9_rest_printed", "bound", BD("as c9_rest_figure", min=10.0, unit="mV")),
    ("c9_rest_no_offset_figure", "bound", BD("as c9_rest_figure, without the time offset", max=0.5, unit="mV")),
    ("c9_rest_no_offset_printed", "bound", BD("as c9_rest_printed, without the time offset", min=10.0, unit="mV")),
    ("rms_no_offset_alt", "bound", BD("mV, Fig. 11 without offset with 51.2 C read as 5.0 A/m2: above the 1 mV rule", min=1.0, unit="mV")),
    ("time_drawn_instant", "value", V(0.02, unit="s", note="drawn migration line reaches the model's switch-on loss")),
    ("measured_time", "value", V(1e-3, unit="s")),
    ("current_from_fig12", "value", V(1e-2, unit="A/m2")),
    ("time_full_kazemi", "value", V(1e-3, unit="s")),
    ("kd_kazemi", "value", V(1e-3, unit="1/s")),
    ("rate_figure", "value", V(1e-3, unit="1e-2 1/s")),
    ("rate_printed_max", "value", V(1e-3, unit="1e-4 1/s")),
    ("c14_near_worst_rms", "bound", BD("mV on Fig. 11, constant held at 0.5e-6, 0.7e-6 and 1.1e-6, four constants free", max=0.35, unit="mV")),
    ("c14_near_limit_low", "value", V(0.005, unit="C")),
    ("c14_near_limit_high", "value", V(0.005, unit="C")),
    ("c14_near_rate_low", "value", V(0.02, unit="1/s")),
    ("c14_near_rate_high", "value", V(0.02, unit="1/s")),
    ("c14_near_a0_low", "value", V(0.01, unit="kmol/m3")),
    ("c14_near_a0_high", "bound", BD("largest fitted total of the held fits: above 1000", min=1000.0, unit="kmol/m3")),
    ("c15_rms_total_05", "value", V(0.03, unit="mV", note="total at 60.1, constant 0.5e-6")),
    ("c15_rms_total_08", "value", V(0.05, unit="mV")),
    ("c15_rms_total_09", "value", V(0.05, unit="mV")),
    ("c15_rms_total_10", "value", V(0.05, unit="mV")),
    ("c15_rms_total_11", "value", V(0.03, unit="mV")),
    ("c8_rms_six", "bound", BD("mV on Fig. 11, printed kr, six constants free, offset 0 to 1.5 s", min=2.0, unit="mV")),
    ("c9_fig8b_no_offset_figure", "value", V(0.02, unit="mV", note="rms on Fig. 8b, 10 times")),
    ("c9_fig8b_no_offset_printed", "value", V(0.01, unit="mV")),
    ("c10_total_65s_figure", "bound", BD("mV at 65.11 s, the end of Fig. 11 with the offset; the text gives 110 mV", min=-115.0, max=-105.0, unit="mV")),
    ("c10_total_65s_printed", "bound", BD("as c10_total_65s_figure", max=-200.0, unit="mV")),
    ("c10_loss_50s_figure", "value", V(1e-4, unit="mV")),
    ("c10_loss_50s_printed", "value", V(1e-4, unit="mV")),
    ("c10_loss_end_figure", "value", V(1e-4, unit="mV", note="at 65.85 s, no offset")),
    ("c10_loss_end_printed", "value", V(1e-3, unit="mV")),
    ("c11_limit_figure", "bound", dict(min=5.12, basis=CH, unit="A/m2", note="above the 51.2 C current")),
    ("c11_limit_printed", "bound", dict(max=2.56, basis=CH, unit="A/m2", note="below half the 51.2 C current")),
    ("c11_rate_figure", "value", V(1e-3, unit="C")),
    ("c11_rate_printed", "value", V(1e-3, unit="C")),
    ("c11_rate_slow", "value", V(1e-3, unit="C", note="constant 1e-12, the rest as printed")),
    ("c11_kr_at_51C", "value", V(1e-3, unit="1e-6 m3/(mol s)", note="the one root between 1e-7 and 9e-7")),
    ("c11_closed_gap", "bound", BD("closed form below the quadrature, 0.90e-6", min=0.0, max=0.01)),
    ("c12_rms_20s", "bound", BD("kmol/m3, electrode of Fig. 12", max=0.1)),
    ("c12_rms_50s", "bound", BD("as c12_rms_20s", max=0.1)),
    ("c13_against_measured", "bound", BD("charge at a full surface over the measured charge at 3.0 V, minus 1", max=-0.15)),
    ("c13_against_fig8b", "bound", BD("the same against the end of Fig. 8b", min=-0.01, max=0.01)),
    ("c13_time_full", "value", V(1e-3, unit="s")),
    ("instant_loss", "value", V(1e-3, unit="mV")),
    ("instant_loss_kazemi", "value", V(1e-3, unit="mV")),
    ("time_40mV", "value", V(1e-2, unit="s")),
    ("depletion_printed", "value", V(1e-3, unit="s")),
    ("reuse_worst", "bound", BD("closed-form limit against quadrature, 8 mobile fractions from 0.001 to 0.99, film of 5 reaction lengths, other constants than the page's", max=0.02)),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(B[name]), **opt)
claims.exact("c11_roots", B["c11_roots"], note="crossings of the 51.2 C current between 1e-7 and 9e-7")
for text, name in (("101", "c10_loss_50s_figure"), ("110", "c10_loss_end_figure"), ("148", "c10_loss_50s_printed"),
                   ("238", "c10_loss_end_printed")):
    claims.says(text, name)
claims.says("10.8", "c8_a0_free"); claims.says("59.5", "c11_rate_figure"); claims.says("22.5", "c11_rate_printed")
claims.says("50.6", "c13_time_full"); claims.says("22.0", "c11_rate_slow")
for text, name in (("0.1", "c15_rms_total_09"), ("0.4", "c15_rms_total_08"), ("0.3", "c15_rms_total_10"),
                   ("1.5", "c15_rms_total_05"), ("0.6", "c15_rms_total_11"), ("17", "c14_near_a0_low"),
                   ("2.2", "rate_figure"), ("3.6", "rate_printed_max")):
    claims.says(text, name)
assert f"{FILM.a0 / 1e3:.1f}" == "60.1"                # Table II, quoted in the opening
claims.says("0.3", "c14_near_worst_rms"); claims.says("60", "c14_near_limit_low"); claims.says("62", "c14_near_limit_high")
for text, name in (("5.11", "current_from_fig12"), ("1.15", "rms_no_offset_alt"), ("50.9", "time_full_kazemi")):
    claims.says(text, name)
assert f"{DATA.top12 / 1e3:.1f}" == "17.2"             # a value of the digitised table, quoted in the opening

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("two-species route only: upstream face value in the migration flux", replace(CFG, face="upstream", row_times=(50.0,)), ("rows", "end")),
    ("wall value taken from the cell centre", replace(CFG, wall="cell"), ("orders",)),
    ("wall current 1 % short", replace(CFG, charge=0.99), ("end",)),
    ("Newton tolerance 0.1 in the companion run", replace(CFG, loose_tol=0.1), ("orders",)),
    ("recombination constant 0.45e-6 for both values", replace(CFG, figure=replace(FILM, kr=0.45e-6), printed=replace(FILM, kr=0.45e-6)), ("figures", "limit", "scales")),
    ("recombination constant 0.60e-6 for both values", replace(CFG, figure=replace(FILM, kr=0.60e-6), printed=replace(FILM, kr=0.60e-6)), ("figures",)),
    ("mobile fraction 0.20", replace(CFG, figure=replace(CFG.figure, delta=0.20), printed=replace(FILM, delta=0.20)), ("figures", "limit", "scales")),
    ("limits compared with the two constants exchanged", replace(CFG, figure=CFG.printed, printed=CFG.figure), ("limit",)),
    ("D+ 30 % down in the limiting current", replace(CFG, figure=replace(CFG.figure, Dp=0.7 * FILM.Dp)), ("limit",)),
    ("D+ 20 % up, then only the recombination constant and the offset fitted", replace(CFG, fit_start=replace(CFG.fit_start, Dp=1.2 * FILM.Dp), fit_free=("kr",)), ("free",)),
    ("refits of the other constants at 0.90e-6", replace(CFG, refit_kr=0.90e-6), ("refits",)),
    ("electrode diffusivity 20 % up", replace(CFG, electrode=replace(ELECTRODE, D=1.2 * ELECTRODE.D)), ("electrode",)),
    ("electrode diffusivity 3.55e-15 m2/s", replace(CFG, electrode=replace(ELECTRODE, D=3.55e-15)), ("electrode",)),
    ("D- = 3.6e-15 m2/s", replace(CFG, printed=replace(FILM, Dn=3.6e-15)), ("scales",)),
    ("mobile fraction 0.18 in the set of Kazemi et al.", replace(CFG, kazemi=replace(CFG.kazemi, delta=0.18)), ("scales",)),
    ("closed form used for a film of 3 reaction lengths", replace(CFG, reuse_ratio=3.0), ("scales",)),
    ("only the two diffusivities fitted at the held constants", replace(CFG, near_free=("Dp", "Dn")), ("near",)),
    ("total lithium held at 17.2 in place of 60.1 kmol/m3", replace(CFG, total_held=DATA.top12), ("total",)),
    ("electrode thickness 10 % up", replace(CFG, electrode=replace(ELECTRODE, M=1.1 * ELECTRODE.M)), ("electrode",)),
    ("sensitivity: measured charge converted at 5.0 A/m2", replace(CFG, current=5.0), ("electrode",)),
    ("sensitivity: 51.2 C read as 5.12 A/m2 in the alternative reading", replace(CFG, alt_current=5.12), ("alt",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = M.run(cfg, only, DATA)
    for name in claims.metrics:
        if name in Db and np.isfinite(Db[name]):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
T_BREAK = time.time() - _t
print(f"{'injected defect':<72}{'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<72}{len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_open = sorted(set(claims.metrics) - {m_ for _, m_, _, c_ in BREAK if c_})
print(f"\nclaims that no row fails: {', '.join(_open) or 'none'}")
_short = M.study_rows(CFG, DATA, {k: v for k, v in _pde.items() if "_50s" in k})["c2_worst_over_rtol"]
print("the 50 s rows alone, without the defect, are inside their tolerance:", _short < 1)
print(f"run time (here {time.time() - T_START:.0f} s, break table {T_BREAK:.0f} s)")

# %%
say(f"""**Margins that a reader should know.**

- Fig. 12 without the time offset has a largest gap of {SF['max12_no_offset']:.3f} kmol/m3 with 0.90e-6, against a threshold of 0.1; the
  rule is stated for the offset, where it is {SF['max12']:.3f}.
- The end of Fig. 8b agrees with the full electrode surface to {100 * abs(B['c13_against_fig8b']):.1f} % when the drawn time is taken as it is.
  With 0.74 s subtracted from the drawn time it would be {100 * (B['c13_charge'] / ((T_END_8B - M.T_OFFSET) * 5.12 / 36) - 1):.1f} %, outside the 1 % rule.
- The measured voltages, the interface at the LiCoO2 and the equilibrium voltage are not modelled here.""")

# %% [markdown]
# ## What pymrm adds
#
# The paper solves the same equations, so the model is not new. pymrm supplies the gradient and divergence operators,
# the face interpolation, `NumJac` for the dissociation term, `newton`, and the checks `observed_orders` and
# `find_roots`. Solving both charges with the potential also checks the paper's reduction (Eq. 18), which holds. The
# comparison of the drawn curves with Table II, the refits and the limiting current with its closed form are
# this page's work; they are not in the papers read for it.

# %%
_g = {r_: M.reuse_gap(0.18, r_) for r_ in (1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 20.0)}
KZ = {"two": M.two_species(CFG.kazemi, 5.12, 50.0).tot[-1],
      "reduced": M.richardson(*(M.reduced_march(CFG.kazemi, 5.12, 50.0, n, 2 * n) for n in (60, 120))).tot[-1]}
print("closed-form limit against quadrature, film with other constants, mobile fraction 0.18:")
print("  thickness in reaction lengths " + "".join(f"{r_:>9.0f}" for r_ in _g))
print("  relative gap                  " + "".join(f"{100 * g_:>8.2f}%" for g_ in _g.values()))
print(f"set of Kazemi et al., 51.2 C, 50 s: two species {KZ['two']:.2f} mV, Eq. 18 {KZ['reduced']:.2f} mV")

# %% [markdown]
# ## Reuse
#
# - **Check a printed constant against a printed curve before you use it.** To match the paper's curves, the
#   electrolyte of this cell must lose 101 mV after 50 s at 51.2 C; a model that takes 0.90e-8 from Table II gives
#   148 mV.
# - **Estimate the largest steady current first.** Compute the reaction length (`Film.length`). When the film is at
#   least five reaction lengths thick, the closed form (`limit_long_film`) is within 2 % for mobile fractions from 0.001
#   to 0.99, and the limit then grows as the square root of the recombination constant and does not depend on the
#   thickness. It is always low in the table above, by a quarter at two reaction lengths and by more than half at one;
#   use `limiting_current` for thinner films.
# - **Another solid electrolyte with one mobile ion and an uncompensated charge:** change the constants in `Film` and call
#   `two_species(film, i, t_end)`. The set of Kazemi et al. was run this way above and agrees with Eq. 18. Stay below
#   the current or the time at which the wall runs out of mobile lithium; `depletion_time` gives that time, and returns
#   nan when the wall does not run out within `T_end`.
# - **Related pages:** `J3.4`, `J3.5` and `J3.17` (cells with a liquid electrolyte in porous electrodes) and `J3.1`
#   (charge-transfer kinetics, which this page leaves out).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

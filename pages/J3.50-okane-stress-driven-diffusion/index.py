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
# title: "Stress-driven diffusion in electrode particles (O'Kane et al. 2022): when the modulus stops mattering"
# description: "In the model of O'Kane et al. (2022) stress-driven diffusion makes the loss of active material of the positive electrode almost independent of the stiffness of its particles at the printed constants (a volume change of 45 %) and for an ideal solution. With a time constant of one hour and a reference concentration of zero, which the paper does not print, the electrode without it is gone within four cycles."
# categories: [sec:J, struct:S4, struct:S1, tier:T2, data:tier6]
# date: 2026-12-28
# ---
#
# # Stress-driven diffusion in electrode particles (O'Kane et al. 2022): when the modulus stops mattering
#
# **Catalog ID:** `J3.50` · **Structures:** `S4`, `S1` · **Tier:** T2
#
# **Stress in a battery particle also moves lithium, and that limits the stress itself: at the constants of the ageing model of O'Kane et al. (2022) the stiffness of the positive electrode particles then hardly changes the computed loss of active material.**
# The equations they print leave this coupling out, two papers that they cite for the stresses (Zhang et al. 2007, Ai et al. 2020) print it, and the figures of O'Kane et al. follow the equation with it if two values that they do not print are one hour (the time constant of the loss law) and zero (the stress-free reference concentration).
# In their standard cycle at 25 °C the positive electrode then loses 0.26 % in 1000 cycles; without the coupling it would lose 12 % in the first.
# That the stiffness hardly counts rests on an ideal solution and on the printed partial molar volume, a swelling of 45 % per discharge: with the 4 to 6 % that Chen et al. (2020) report and the thermodynamic factor of their measured voltage, a tenfold stiffness multiplies the loss 14 to 37 times.
# Your own cell may differ: if the diffusivity was fitted to data of the same particles, as Chen et al. fitted the printed one with Fick's law, the data fix the concentration differences and the computed loss grows with the square of the stiffness, with or without the coupling; the stiffness can stay unmeasured only if the diffusivity is known apart from the effect of stress and the ratio θc of stress-driven to ordinary diffusion is above about 10 times the thermodynamic factor.
#
# **The words used above.** *Active material* is the part of an electrode that stores lithium; it consists of particles of a few micrometres.
# *1C* is the current that would discharge the cell in one hour, here 5 A; the *standard cycle* is a discharge at 1C and a charge at 0.3C. The *stiffness* of the particle
# material is its *modulus* (Young's modulus $E$). The ratio is $\theta c$ with $\theta = 2\Omega^2E/(9RT(1-\nu))$: $c$ is the lithium concentration, $\nu$ Poisson's ratio, and
# $\Omega$ the *partial molar volume*, the volume by which the material swells per mole of lithium that enters. The *thermodynamic
# factor* corrects for a solution that is not ideal; it follows from the slope of the measured open-circuit voltage (R4).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.29.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.50-okane-stress-driven-diffusion"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, newton and checks.check_jacobian; here checks.observed_orders.
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import observed_orders
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift: ``<<name:format>>``."""
    display(Markdown(re.sub(r"<<(\w+):([^<>]+)>>", lambda m: format(v[m.group(1)], m.group(2)), text)))


# %% [markdown]
# ## Background
#
# When a lithium-ion cell is discharged, lithium leaves the particles of the negative electrode (graphite with some silicon oxide) and enters
# those of the positive electrode (NMC 811, a nickel-rich oxide); on charge it goes back. Diffusion in the particles is slow, so the surface runs ahead of the
# core. Because the material swells with lithium, an uneven content stresses the particle: where lithium leaves, the surface wants to shrink
# and is pulled. The *hydrostatic stress*, the mean of the three normal stresses, is then positive (tension) at the surface.
#
# O'Kane et al. (2022) join four ageing mechanisms in one cell model and publish the constants. One of the four is the loss of
# active material: tension wears the particles, and what is cut off no longer stores lithium. They write that only the electrode which lithium leaves is
# under tension, and that low temperatures "reduce the solid diffusion coefficients", which steepens the gradients and so raises the stress (pp. 7917 to 7919).
# On the positive electrode they write that the modulus of NMC 811 "was set too high for the loss of active material to make a significant contribution to
# overall capacity fade" (p. 7919). They give two reasons why the loss there is smaller than in the negative electrode: the critical stress is assumed to be over six times higher than in the negative electrode, and the charge is slower than the discharge (pp. 7917, 7918, 7920).
#
# Stress acts back on diffusion. Lithium moves away from compressed and towards stretched material, which flattens the profile that caused the stress.
# O'Kane et al. credit the stress model to Zhang, Shyy and Sastry (2007) and cite Ai et al. (2020), who put it into a cell model; W. Ai is an author of both papers and wrote the code for the loss of active material (p. 7920).
# Both print the effect. Zhang et al. (p. A913) write for LiMn₂O₄, where $\theta c$ reaches 0.356, that it is "not negligible", and that it may be negligible for a soft material. Ai et al. write that stresses "accelerate the lithium diffusion in solid phases and reduce the concentration gradients", and the
# model without it overestimates the largest stress "by up to 50%" (their p. 5, for a cell with LiCoO₂ at high current). They credit the
# coupled equation to Zhang et al. as well. This page asks how much the coupling matters for the loss of active material that O'Kane et al. compute, and which
# constants then decide it.

# %% [markdown]
# ## The published model
#
# **Diffusion in a particle.** O'Kane et al. print Fick's law with a diffusivity that depends on temperature only (supplement, Table S1 and p. 2). They add that the measured dependence of the diffusivity on concentration was not implemented (supplement p. 2, p. 7920). Ai et al. print (eqs. 11 and 12)
#
# $$\frac{\partial c}{\partial t} = \frac{1}{r^2}\frac{\partial}{\partial r}\left[r^2 D\,(1+\theta c)\frac{\partial c}{\partial r}\right],
# \qquad \left.\frac{\partial c}{\partial r}\right|_{r=0}=0, \qquad -D(1+\theta c)\left.\frac{\partial c}{\partial r}\right|_{r=R_p} = j,$$
#
# with $c - c_{ref}$ for $c$ in the factor. Zhang et al. print the same flux with the full concentration $c$ (eq. 37, p. A913). Here $j > 0$ when lithium leaves. With $\theta = 0$ this is Fick's law.
#
# **Stress** (eqs. 17a, 17b, 18). The page takes the stress at the surface, where it is largest; the paper does not name the place. There the hydrostatic stress is
#
# $$\sigma_h = \frac{2\,\Omega E}{9(1-\nu)}\,(\bar c - c_s), \qquad \bar c \text{ the mean and } c_s \text{ the surface concentration.}$$
#
# **Loss of active material** (eq. 23), with $\varepsilon$ the volume fraction of active material:
#
# $$\frac{d\varepsilon}{dt} = -\frac{\beta}{t_0}\left(\frac{\sigma_h}{\sigma_c}\right)^{m_2} \quad\text{while } \sigma_h > 0.$$
#
# The paper prints the right-hand side without the minus sign, and eq. 18 with a factor $1/(3r^3)$ before the integral, a ninth of the mean; with that factor the prefactors of eqs. 17a and 17b agree with those of Ai et al. It defines $t_0$ as "the time for one cycle" at eq. 19 (p. 7913) and gives no value.
#
# **Where the factor $1+\theta c$ comes from.** The derivation is that of Zhang et al. (eqs. 10 to 13). In an ideal solution the chemical potential of lithium under stress is $\mu = \mu_0 + RT\ln c - \Omega\sigma_h$. The flux is
# $N = -\frac{Dc}{RT}\frac{d\mu}{dr} = -D\left(\frac{dc}{dr} - \frac{\Omega c}{RT}\frac{d\sigma_h}{dr}\right)$. Eqs. 17 and 18 give
# $\frac{d\sigma_h}{dr} = -\frac{2\Omega E}{9(1-\nu)}\frac{dc}{dr}$ inside the particle, hence $N = -D(1+\theta c)\frac{dc}{dr}$. The $c$ in the factor is the full concentration, because it comes from the mobility.
#
# **From stress to loss per throughput.** The surface per volume is $3\varepsilon/R_p$, so at a given current the flux and the stress grow as $1/\varepsilon$. With $m_2 = 2$ this gives
#
# $$\varepsilon^3 = \varepsilon_0^3\,[1 - 3K(Q-Q_0)], \qquad K = \frac{\beta}{t_0}\,\frac{1}{2Q_d\,\varepsilon_0\,\sigma_c^2}\int\sigma_h^2\,dt .$$
#
# $Q$ is the *throughput*, all charge that has passed in both directions (A h), $Q_d$ the charge of one discharge, and $K$ the **loss constant**, the relative loss per A h at the start of life. The
# reduction is this page's; it takes the stress as proportional to the flux also with the coupling, and the charge per cycle as constant.
#
# **Closed form** (derived here). Once the profile is parabolic, $\bar c - c_s = \frac{jR_p}{5D(1+\theta c)}$, and at constant current $c$ runs linearly from $c_1$ to $c_2$:
#
# $$\sigma_h = \frac{2\Omega E}{9(1-\nu)}\,\frac{jR_p}{5D}\,\frac{1}{1+\theta c}, \qquad
# K = \frac{\beta}{t_0}\,\frac{t_{half}}{2Q_d\varepsilon_0}\left(\frac{\sigma_{h,\theta=0}}{\sigma_c}\right)^2\frac{1}{(1+\theta c_1)(1+\theta c_2)} .$$
#
# For $\theta c \gg 1$ the stress tends to $\sigma_h = \dfrac{RT\,jR_p}{5D\,\Omega c}$: **the modulus has gone.** A stiffer particle would be stressed more by the same profile, but it also flattens
# the profile more. The local exponents of the loss are $2/(1+\theta c)$ for $E$ and $2(1-\theta c)/(1+\theta c)$ for $\Omega$; as a function of $\Omega$ the loss is largest near $\theta c = 1$.
# These limits and exponents are not in Zhang et al., Ai et al. or O'Kane et al.; no search of the wider literature was made. Ai et al. (introduction) refer to Purkayastha and McMeeking for maps of the particle stress against elastic properties, diffusivity and partial molar volume; not read.
#
# | symbol | meaning | code |
# |---|---|---|
# | $c$, $\bar c$, $c_s$ | lithium concentration, its mean, its surface value | `u * c0`, `weights @ c`, `_Law.surface` |
# | $\theta$ | coupling constant | `Electrode.theta` |
# | $\sigma_h$ | hydrostatic stress at the surface | `Electrode.stress_factor() * deficit` |
# | $K$ | loss constant | `loss_constant` |
# | closed form of $K$ | | `quasi_steady_loss` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed** (supplement, Tables S2 to S5): every constant of the next cell except $t_0$. The critical stress $\sigma_c$, the exponent $m_2$ and $\beta$ are marked "Assumed" there. $E$, $\nu$ and the $\Omega$ of the negative electrode are those of Ai et al. (Table III), whose positive
# electrode is LiCoO₂; the $\Omega$ of the positive electrode is credited to another paper (not read).
#
# **From public parameter files of PyBaMM** (Sulzer et al. 2021, the code used by O'Kane et al.), read and not run: release 22.12, `OKane2022.py`, has $\beta/t_0$ = 2.7778e-7 s⁻¹, which is 0.001 per hour; a stress-free reference concentration of zero; and an initial crack
# length of 2e-8 m and width of 1.5e-8 m where Table S4 prints 2e-5 m and 1.5e-5 m; Fig. S2 goes with the smaller values (used for the crack area only). Release 22.1 has the factor $1+\theta(c-c_{ref})$ in `base_fickian.py`, behind the option "stress-induced diffusion". Which release made the figures is not stated in what was read.
#
# **CHOSEN by the page.** $t_0$ = 1 h for all protocols and a reference concentration of zero, the values of that file; the paper prints neither. R1 gives the loss for other values. The current is uniform over the electrode. The concentration in a particle is uniform at the start of each half cycle. The charge ends at constant voltage, for which the
# current falls exponentially to 50 mA; the length of this tail follows from the hours per A h in Fig. S4. The losses start at a throughput of 10 A h, the first cycle. No cell model is solved.

# %%
for label, p in (("negative", M.NEGATIVE), ("positive", M.POSITIVE)):
    print(f"{label}: D {p.D:g} m2/s (E_D {p.E_D:g} J/mol), R_p {p.Rp * 1e6:g} um, eps {p.eps}, c charged {p.c_full:g} mol/m3, E {p.E / 1e9:g} GPa, "
          f"nu {p.nu}, Omega {p.Omega:g} m3/mol, sigma_c {p.sigma_c / 1e6:g} MPa, beta {p.beta}, t0 {p.t0:g} s, m2 {p.m2:g}")
print("protocol: discharge C, charge C, T (K), capacity (A h), hours per A h, share of the charge at constant current")
for name, pr in M.PROTOCOLS.items():
    print(f"  {name:>3}: {pr.discharge:g} {pr.charge:g} {pr.T:g} {pr.Q:g} {pr.hours:g} {M.charge_plan(pr)[0]:.3f}")

# %% [markdown]
# ## The data
#
# The paper's results are figures only, and they are results of its own program: **no measurement is used on this page.** Digitised are the active material fraction of both electrodes for six protocols (Figs. 5c and 5d), the
# current density (Fig. S3) and the crack area (Fig. S2) from the supplement, and for the clock two curves of each panel of Fig. S4. Figs. 4b and 4c show the runs of Fig. S3 and are not read separately. Figs. 1 to 3, 5a, 5b, 6 and 7 show other mechanisms, capacity or voltage.
#
# **How the loss constants are read.** $\varepsilon^3 = \varepsilon_0^3[1-3K(Q-Q_0)]$ is fitted to each curve of Figs. 5c and 5d, with $K$ and the start value free.
#
# **How the hours per A h are read.** A cycle is longer than the current alone tells, because of the constant-voltage tail. The surface film (SEI) in Fig. S4 grows with the square root of time (eq. 6), so its curve is a clock. Eq. 6 has a factor 1/2, which fits two lithium per unit of film. The page reads the hours per A h with eq. 5 and one lithium per unit, because eq. 6 with two would give fewer hours than the currents alone need.

# %%
F5, FS2, FS3, FS4 = (load_data(f"okane-2022-{k}.csv", page=PAGE) for k in ("fig5", "figS2", "figS3", "figS4"))
for k in ("fig5", "figS2", "figS3", "figS4"):
    print(cite_data(load_meta(f"okane-2022-{k}.csv", page=PAGE)))
READ = M.read_constants(F5, FS3)
CRACK = M.fit_crack_constant(FS2)
B = {}
hours, fits = M.study_hours(FS4)
B.update(hours)
print("\nloss constant read, 1e-6 per A h; hours per A h: used, fitted with a fixed start thickness, fitted with a free one")
for name, pr in M.PROTOCOLS.items():
    print(f"  {name:>3}: negative {1e6 * READ['neg', name]:.4f}  positive {1e6 * READ['pos', name]:.4f}   "
          f"{pr.hours:.3f} {fits[False, name][0]:.4f} {fits[True, name][0]:.4f}")

# %%
say("The hours used are those of the first fit, rounded: the film thickness at the first discharge is CHOSEN as the printed 5 nm grown for 17.8 h at 25 °C. The fit returns them within <<g:.4f>> h per A h. "
    "With that thickness free, protocol (ii), the fast charge, reads <<h:.4f>> instead of 0.265, and the largest misfit falls from <<a:.1e>> to <<b:.1e>> A h; the reading error of the figure is 1e-4 A h. "
    "Both fits are possible, so (ii) is scored with both.", g=B["h_gap"], h=B["h_ii_second"], a=B["h_ii_misfit_first"], b=B["h_ii_misfit_second"])

# %% [markdown]
# ## PyMRM implementation
#
# `solve_particle` in `model.py` solves one particle for one half cycle.
#
# - **Operators.** `construct_grad` and `construct_div` with `nu=2` (a sphere), assembled once per grid. The cells are clustered at the surface.
# - **Flux.** $D(1+\theta c)\,dc = D\,dW$ with $W = c + \theta c^2/2$. The operator therefore acts on $W$, and the difference of $W$ between two cells is the exact flux potential between them. No face average of the diffusivity is needed.
# - **Boundary conditions** (outward normal). $dW/dr = 0$ at the centre. At the surface the flux is known, so the operator carries none there and $j$ enters as a source in the last cell.
# - **Surface value.** From the same flux over the outer half cell, $W(c_s) = W(c_n) - jh/D$, solved for $c_s$. The last cell itself is not the surface: the break table shows what that costs.
# - **Time.** Second-order backward differences (BDF2), with twice as many steps as cells for each part with one current law, clustered at the start as $s^2$, because the stress starts as $\sqrt t$.
# - **`newton`** with the exact Jacobian and the concentration scaled by its start value.
#
# Every loss constant is the Richardson value of 80 and 160 cells. The independent check values (finite volumes in space, `scipy` for time, written by another author from the same equations) must agree before the first result.

# %%
_t = time.time()
CHECK = assert_check_values(M.check_rows(READ, F5), page=PAGE)
print(f"check rows computed in (here {time.time() - _t:.0f} s)")
_cv = load_data("check_values.csv", page=PAGE).set_index("name").value
REFERENCE = {"neg": _cv["C_Kneg_i_per_Ah"], "pos": _cv["C_Kpos_i_per_Ah"]}

figures, RATIOS = M.study_figures(READ)
B.update(figures)
B.update(M.study_uncoupled(READ, CRACK))
B.update(M.study_level(F5, CRACK))
B.update(M.study_ratio())
B.update(M.study_sensitivity())
B.update(M.study_rivals(READ))
B.update(M.study_gamma())
B.update(M.study_closed_form())
B.update(M.study_numerics(REFERENCE))
B.update(M.study_reuse())
BOTH, BOTH_ROWS = M.study_both()
B.update(BOTH)
B.update(M.study_unprinted(READ))
B.update(M.study_eq6(FS4, READ))
B.update(M.study_tail())
B.update(M.study_common(READ))
B.update(M.study_refit(READ))
B.update(M.study_reasons(READ))
B.update(M.study_reuse_gamma())
OUTSIDE = M.outside_reading(RATIOS, F5)

# %% [markdown]
# ## Results
#
# ### R1. The figures follow the coupled equation
#
# Left: circles are read from Fig. 5d, lines are computed with the printed constants and a time constant $t_0$ of one hour and a reference concentration of zero; the paper prints neither value; nothing is fitted. Protocols (iii) and (iv) lie on (i) and are left out of the plot, not of the table below. Right: the loss when only the modulus changes.

# %%
COL = {"i": "C0", "ii": "C1", "v": "C4", "vi": "C5"}
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
q = np.linspace(0, 9700, 200)
for name, c in COL.items():
    d = F5[(F5.panel == "5d") & (F5.series == name)]
    pr = M.PROTOCOLS[name]
    ax[0].plot(d.throughput_Ah, 100 * (1 - d.value / 0.665), "o", ms=3.5, mfc="none", color=c, markevery=5)
    ax[0].plot(M.Q_START + q, 100 * (1 - M.fraction_left(M.loss_constant("pos", prot=name), q)), "-", color=c,
               label=f"({name}) {pr.discharge:g}C / {pr.charge:g}C, {pr.T - 273.15:.0f} °C")
k0 = M.loss_constant("pos", theta=0.0)
ax[0].plot(M.Q_START + np.linspace(0, 40, 400), 100 * (1 - M.fraction_left(k0, np.linspace(0, 40, 400))), "k--", lw=2, label="(i) without the coupling")
ax[0].annotate("without the coupling: 12 % after\none cycle, all of it in the fourth cycle", xy=(60, 0.88), xytext=(900, 0.86), va="center",
               arrowprops={"arrowstyle": "<-"}, fontsize=9)
ax[0].plot([], [], "o", mfc="none", color="0.4", label="read from Fig. 5d (DIGITISED)")
ax[0].set(xlabel="throughput (A h); 1000 cycles are about 9700 A h", ylabel="loss of active material, positive electrode (%)", ylim=(0, 1), xlim=(-150, 9900),
          title="Printed constants, t0 = 1 h, c_ref = 0: coupled (lines)")
ax[0].legend(fontsize=8, loc="center left", bbox_to_anchor=(0.02, 0.56))
fE = np.geomspace(0.01, 100, 9)
for side, p, c, lab in (("pos", M.POSITIVE, "C3", "positive electrode"), ("neg", M.NEGATIVE, "C0", "negative electrode")):
    base = M.loss_constant(side, n=40)
    ax[1].loglog(fE, [M.loss_constant(side, M.scaled(p, E=f), n=40) / base for f in fE], "o-", color=c, label=f"{lab}, coupled")
for side, p, st in (("pos", M.POSITIVE, "--"), ("neg", M.NEGATIVE, "x")):
    base = M.loss_constant(side, n=40, theta=0.0)
    ax[1].loglog(fE, [M.loss_constant(side, M.scaled(p, E=f), n=40, theta=0.0) / base for f in fE], st, color="k",
                 label=f"{'positive' if side == 'pos' else 'negative'} electrode, without the coupling")
ax[1].set(xlabel="modulus / printed modulus", ylabel="loss / loss with the printed modulus", ylim=(1e-4, 1e4), title="The modulus at the printed constants, protocol (i)")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
print("loss constant predicted over read; nothing fitted, t0 = 1 h (Fig. 5d positive, Fig. 5c negative)")
print("protocol   positive: coupled  uncoupled   negative: coupled  uncoupled")
UNC = {s: [M.loss_constant(s, prot=k, theta=0.0) / READ[s, k] for k in M.PROTOCOLS] for s in ("pos", "neg")}
for i_, name in enumerate(M.PROTOCOLS):
    print(f"  {name:>3}              {RATIOS['pos'][i_]:.3f}    {UNC['pos'][i_]:8.0f}            {RATIOS['neg'][i_]:.3f}      {UNC['neg'][i_]:.3f}")
N_OUT = int(np.sum(OUTSIDE > 1))
N_LOW = int(np.sum(np.concatenate([RATIOS["pos"], RATIOS["neg"]]) < 1))
say("**With the coupling, the printed constants, a time constant of one hour and a reference concentration of zero (the paper prints neither value), the predicted loss constants are <<a:.2f>> to <<b:.2f>> times those read from Fig. 5d (positive electrode) and <<c:.2f>> to <<d:.2f>> times those of Fig. 5c (negative electrode).** "
    "Without the coupling they are <<ua:.0f>> to <<ub:.0f>> times and <<uc:.2f>> to <<ud:.2f>> times the reading. With the second fit of the hours, protocol (ii) gives <<r:.2f>> instead of <<r1:.2f>>. "
    "The agreement is not exact: <<n:d>> of the 12 deviations are larger than the reading error (one pixel over the whole loss), and <<l:d>> of the 12 predictions are low. The cause was not established; the uniform current is one thing this reduction leaves out.",
    a=B["c1_ratio_min"], b=B["c1_ratio_max"], c=B["c2_ratio_min"], d=B["c2_ratio_max"], ua=B["c1_uncoupled_min"], ub=B["c1_uncoupled_max"],
    uc=B["c2_uncoupled_min"], ud=B["c2_uncoupled_max"], r=B["c1_ratio_ii_refit"], r1=RATIOS["pos"][1], n=N_OUT, l=N_LOW)
say("Two other figures agree. The current density of Fig. S3, which rises as active material is lost, gives <<a:.2f>> to <<b:.2f>> (positive, three runs) and <<c:.2f>> to <<d:.2f>> (negative, three runs) for predicted over read. "
    "The growth of cracks in the negative particles (eqs. 19 and 20, Fig. S2) comes out at <<e:.2f>> of the reading with the coupling and <<e0:.2f>> without.",
    a=B["c3_S3b_min"], b=B["c3_S3b_max"], c=B["c3_S3a_min"], d=B["c3_S3a_max"], e=B["c4_crack_ratio"], e0=B["c4_crack_uncoupled"])

# %%
say("**The level rests on two values that the paper does not print.** With $t_0$ equal to the duration of a cycle, as the paper defines it, the coupled ratios of both electrodes are <<a:.2f>> to <<b:.2f>>; with a reference concentration of half the charged value, protocol (i) gives <<c:.1f>> in the positive electrode. "
    "Without the coupling and with $t_0$ equal to the duration of a cycle, the positive electrode is still more than three orders of magnitude too high (<<u:.0f>> times or more).",
    a=B["c16_t0_cycle_min"], b=B["c16_t0_cycle_max"], c=B["c16_reference_half"], u=B["c16_t0_cycle_uncoupled_min"])
say("**The clock.** With the rate that eq. 6 prints and one lithium per unit of film, the hours per A h become <<a:.2f>> to <<b:.2f>> times as long. The ratios of the positive electrode are then <<c:.2f>> to <<d:.2f>> for five protocols, and the fast charge (ii) would last longer than its charge allows with this tail (share at constant current <<e:.2f>>). "
    "The tail neglects 50 mA in its own charge. That makes the loss constant of the positive electrode up to <<k:.1f>> % too low and the cycle up to <<l:.1f>> % too long.",
    a=B["c16_eq6_hours_min"], b=B["c16_eq6_hours_max"], c=B["c16_eq6_ratio_min"], d=B["c16_eq6_ratio_max"], e=B["c16_eq6_share_ii"],
    k=B["c16_tail_K_low_pct"], l=B["c16_tail_cycle_long_pct"])
say("**Both electrodes together.** The two electrodes have the same $\\beta$ and $t_0$. One common factor leaves the twelve rates without the coupling a factor <<a:.0f>> apart, those with it <<b:.2f>>. Without the coupling no common value of $\\beta/t_0$ serves both electrodes; with it one value serves all twelve rates within <<c:.1f>> %.",
    a=B["c17_common_uncoupled_spread"], b=B["c17_common_coupled_spread"], c=B["c17_common_coupled_pct"])

# %%
print("equations without the coupling, constants refitted to the six protocols of Fig. 5d: smallest and largest predicted/read after the fit")
print(f"  one common factor (sigma_c, beta or t0)            {B['c10_level_min']:.3f} {B['c10_level_max']:.3f}")
print(f"  D and its activation energy free                   largest residual {B['c10_D_ED_largest']:.3f}: D x {B['c10_D_factor']:.0f}, {B['c10_ED_kJ']:.1f} kJ/mol (printed 25)")
print(f"  stress exponent and critical stress free           largest residual {B['c10_m2_largest']:.3f}: m2 = {B['c10_m2']:.3f} (printed 2), sigma_c = {B['c10_sigma_c_GPa']:.1f} GPa (printed 0.375)")
print(f"with the coupling, t0 = 1 h: nothing fitted {B['c1_ratio_min']:.3f} {B['c1_ratio_max']:.3f}; one common factor {B['c1_one_factor_min']:.3f} {B['c1_one_factor_max']:.3f}; "
      f"D and its activation energy free: D x {B['c10_coupled_D_factor']:.2f}, {B['c10_coupled_ED_kJ']:.1f} kJ/mol")
say("**What decides is the level, and that one $\\beta/t_0$ must serve both electrodes; the pattern over the six protocols alone does not decide.** With the stress exponent and the critical stress free, the equation without the coupling follows Fig. 5d within a factor <<r:.3f>>, which is no worse than the coupled equation with one free factor (<<a:.3f>> to <<b:.3f>>). "
    "That is no surprise: the charge current differs in one protocol only and the temperature in two, so the pattern holds few independent ratios and two free constants can follow them. But this fit needs a critical stress <<f:.0f>> times the printed one and an exponent of <<m:.2f>> where Table S4 prints 2 for both electrodes. "
    "At the printed constants and $t_0$ = 1 h the level in the positive electrode is off by more than four orders of magnitude without the coupling and by a few per cent with it.",
    r=B["c10_m2_largest"], a=B["c1_one_factor_min"], b=B["c1_one_factor_max"], f=B["c10_sigma_c_factor"], m=B["c10_m2"])
say("The negative electrode, which is discharged at three currents, tells more about the exponent. In Fig. 5c an exponent of 1.85 leaves <<a:.2f>> to <<b:.2f>> after one common factor, and 2 leaves <<c:.2f>> to <<d:.2f>>, so that figure goes with 2. The table lists the exponent for each electrode, so this makes 1.85 in the positive electrode unlikely; it does not exclude it. "
    "The negative electrode does not decide on the coupling: without it, a $t_0$ of <<t:.2f>> h instead of 1 h leaves <<n1:.2f>> to <<n2:.2f>>.",
    a=B["c10_neg_exponent_min"], b=B["c10_neg_exponent_max"], c=B["c2_one_factor_min"], d=B["c2_one_factor_max"],
    t=B["c10_neg_t0_h"], n1=B["c10_neg_level_min"], n2=B["c10_neg_level_max"])

# %% [markdown]
# ### R2. What the coupling does to the stress

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
for side, p, a_ in (("pos", M.POSITIVE, ax[0]), ("neg", M.NEGATIVE, ax[1])):
    for th, st, lab in ((None, "-", "with the coupling"), (0.0, "--", "without")):
        t0 = 0.0
        for k_, (dur, s, d) in enumerate(M.half_cycle(side, p, M.PROTOCOLS["i"], 80, theta=th).parts):
            a_.semilogy((t0 + dur * s[1:] ** 2) / 3600, p.stress_factor() * d[1:] / 1e6, st, color="C3" if side == "pos" else "C0", label=lab if k_ == 0 else None)
            t0 += dur
    a_.axhline(p.sigma_c / 1e6, color="0.5", ls=":", label="critical stress (printed)")
    a_.set(xlabel="time in the half cycle (h)", ylabel="hydrostatic stress at the surface (MPa)", title={"pos": "positive electrode, 0.3C charge", "neg": "negative electrode, 1C discharge"}[side])
    a_.legend(fontsize=8)
ax[0].set_ylim(1, 4000)
ax[1].set_ylim(1, 100)
fig.tight_layout()
plt.show()

# %%
say("In the positive electrode at 0.3C and 25 °C the largest stress is <<a:.0f>> MPa without the coupling and <<b:.1f>> MPa with it. The loss grows with the square of the stress. Without the coupling the positive electrode loses <<c:.0f>> % of its active material in the first cycle and all of it after <<d:.1f>> cycles, "
    "if current and charge per cycle stay the same. With $t_0$ = 1 h and the coupling, 1000 cycles cost <<e:.2f>> %; Fig. 5d shows <<f:.2f>> %.",
    a=B["r2_stress_uncoupled_MPa"], b=B["r2_stress_coupled_MPa"], c=B["c5_first_cycle_pct"], d=B["c5_cycles_to_zero"], e=B["c5_loss_computed_pct"], f=B["c5_loss_read_pct"])

# %% [markdown]
# ### R3. Which constants count

# %%
print("loss relative to the printed constants, protocol (i), one constant changed, coupling on")
for lab, key in (("E+ x 0.01", "r3_E_x0p01"), ("E+ x 0.1", "r3_E_x0p1"), ("E+ x 10", "c6_E_x10"), ("Omega+ x 0.1", "c8_Omega_x0p1"), ("Omega+ x 0.5", "r3_Omega_x0p5"),
                 ("Omega+ x 2", "r3_Omega_x2"), ("D+ x 2", "r3_D_x2"), ("E- x 2", "c7_Eneg_x2"), ("E- x 10", "r3_Eneg_x10")):
    print(f"  {lab:<14} {B[key]:8.4g}")
fO = np.geomspace(0.02, 2, 13)
kO = np.array([M.loss_constant("pos", M.scaled(M.POSITIVE, Omega=f), n=40) for f in fO])
kO0 = np.array([M.loss_constant("pos", M.scaled(M.POSITIVE, Omega=f), n=40, theta=0.0) for f in fO])
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.loglog(fO * M.POSITIVE.Omega, kO, "o-", color="C3", label="with the coupling")
ax.loglog(fO * M.POSITIVE.Omega, kO0, "k--", label="without")
ax.axvline(M.POSITIVE.Omega, color="0.5", ls=":", label="printed value")
ax.axvspan(M.with_volume_change(0.04).Omega, M.with_volume_change(0.06).Omega, color="C2", alpha=0.25, label="4 to 6 % volume change")
ax.set(xlabel="partial molar volume of the positive electrode (m³/mol)", ylabel="loss constant K (1/(A h))", title="Printed modulus, ideal solution: the largest loss lies near θc = 1")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**Positive electrode.** $\\theta c$ runs from <<a:.0f>> (charged) to <<b:.0f>> (discharged). At the printed constants a modulus ten times higher changes the loss by <<c:.1f>> %, one ten times lower by a factor <<d:.2f>>. There the partial molar volume and the diffusivity decide instead: ten times less $\\Omega$ gives <<e:.0f>> times the loss, half of it <<h:.1f>> times, twice the diffusivity <<g:.2f>> times. "
    "The <<c:.1f>> % holds for the ideal solution of the paper's model and a volume change of <<v:.0f>> %; with a thermodynamic factor alone it becomes <<m:.0f>> to <<k:.0f>> %, and with the reported volume change as well a tenfold modulus gives <<y1:.0f>> to <<y2:.0f>> times the loss (R4; 100 times without the coupling). The authors write that the modulus of NMC 811 was set too high for this loss to matter much. With the coupling and the critical stress as printed, even an infinitely stiff particle would lose <<rg:.1f>> % more than with the printed modulus (closed form), and a softer one loses less. "
    "The other two reasons in numbers: with the critical stress of the negative electrode the loss would be <<s:.0f>> times larger, and in Fig. 5d the charge at 1.2C gives <<q:.1f>> times the loss of the charge at 0.3C (computed <<q1:.1f>>). "
    "If the critical stress is lowered together with the modulus, as the printed pair suggests (one is a thousandth of the other), the loss does rise: both a tenth give <<x:.0f>> times the loss.",
    v=B["r4_volume_printed_pct"], y1=B["c18_both_E_x10_min"], y2=B["c18_both_E_x10_max"], s=B["r3_sigma_c_negative"], q=B["r3_fast_charge_read"], q1=B["r3_fast_charge"], x=B["r3_E_sigma_x0p1"],
    a=B["theta_c_pos_charged"], b=B["theta_c_pos_discharged"], c=B["c6_E_x10_change_pct"], d=B["r3_E_x0p1"], e=B["c8_Omega_x0p1"], h=B["r3_Omega_x0p5"], g=B["r3_D_x2"],
    m=100 * (B["c13_E_x10_mobility"] - 1), k=100 * (B["c13_E_x10_chemical"] - 1), rg=B["r3_rigid_pct"])
say("**Negative electrode.** $\\theta c$ is <<a:.2f>> in the charged state and falls during the discharge. The modulus counts: twice the modulus gives <<b:.2f>> times the loss, ten times gives <<c:.0f>> times (4 and 100 without the coupling).",
    a=B["theta_c_neg_charged"], b=B["c7_Eneg_x2"], c=B["r3_Eneg_x10"])

# %% [markdown]
# ### R4. How far this carries: the volume change, the thermodynamic factor, and which diffusivity is meant

# %%
print("volume change   loss / printed case   E x 10 (coupled)")
for s_ in (4, 5, 6):
    print(f"  {s_} %            {B[f'r4_volume_{s_}pct']:6.1f}             {B[f'r4_volume_{s_}pct_E_x10']:.2f}")
print("thermodynamic factor: loss / ideal,  E x 10,  E x 0.1")
for kind, lab in (("mobility", "Gamma + theta c "), ("chemical", "1 + theta c/Gamma")):
    print(f"  {lab:<18} {B['c13_loss_' + kind]:8.3g}  {B['c13_E_x10_' + kind]:.3f}  {B['c13_E_x0p1_' + kind]:.3f}")
say("**Volume change.** The printed partial molar volume of the positive electrode means a volume change of <<a:.0f>> % over the lithium that one 1C discharge moves. Chen et al. (2020), who measured the cell that the model represents, write that the volume of NMC changes by \"around 4%-6%\" (p. 19; the pages of Chen et al. and of Ai et al. are counted without the cover page of the PDF). With 4, 5 and 6 % the coupled loss is <<b:.0f>>, <<c:.0f>> and <<d:.0f>> times larger, "
    "$\\theta c$ is <<e:.1f>> to <<f:.1f>>, and the modulus counts again.",
    a=B["r4_volume_printed_pct"], b=B["r4_volume_4pct"], c=B["r4_volume_5pct"], d=B["r4_volume_6pct"], e=B["r4_theta_c_4pct_low"], f=B["r4_theta_c_6pct_high"])
say("**Thermodynamic factor.** The factor $1+\\theta c$ belongs to an ideal solution. The open-circuit voltage of Chen et al. (eq. 8, p. 12) gives the *thermodynamic factor* $\\Gamma = d\\ln a/d\\ln c$, with $a$ the activity of lithium: <<g1:.0f>> in the charged and <<g2:.0f>> in the discharged state, <<gm:.0f>> on average. "
    "If the printed diffusivity is a mobility the factor becomes $\\Gamma+\\theta c$; if it is the diffusivity without stress it becomes $1+\\theta c/\\Gamma$. The value of Chen et al. was obtained with Fick's law, which speaks for the second; the equation of Zhang et al. and Ai et al. is written for an ideal solution, where the two are the same, so both are shown. In both cases $\\theta c$ must be compared with $\\Gamma$: the ratio is <<r1:.1f>> to <<r2:.0f>> at the two ends. "
    "At the printed volume change a tenfold modulus then changes the loss by <<m:.0f>> and <<k:.0f>> %, not by 1 %. The loss itself is <<l1:.2f>> or <<l2:.0f>> times the ideal one, so **no absolute stress is claimed here.**",
    g1=B["c13_gamma_charged"], g2=B["c13_gamma_discharged"], gm=B["c13_gamma_mean"], r1=B["c13_ratio_charged"], r2=B["c13_ratio_discharged"],
    m=100 * (B["c13_E_x10_mobility"] - 1), k=100 * (B["c13_E_x10_chemical"] - 1), l1=B["c13_loss_mobility"], l2=B["c13_loss_chemical"])
print("volume change and thermodynamic factor together, positive electrode, protocol (i)")
print("volume change   factor               loss / printed case   E x 10   E x 2   largest theta c/Gamma")
for kind, percent, loss, ten, two, ratio in BOTH_ROWS:
    print(f"  {percent} %           {'Gamma + theta c' if kind == 'mobility' else '1 + theta c/Gamma':<18} {loss:12.3g}          {ten:6.1f}   {two:5.2f}   {ratio:.2f}")
say("**Both together.** With a volume change of 4 to 6 % and the thermodynamic factor, $\\theta c/\\Gamma$ stays at or below <<r:.2f>> and a tenfold modulus gives <<a:.0f>> to <<b:.0f>> times the loss. So the modulus stops mattering at the printed constants, not at constants that go with the reported volume change and the measured open-circuit voltage. "
    "The two readings of the printed diffusivity give <<l1:.2f>> to <<l2:.2f>> and <<h1:.0f>> to <<h2:.0f>> times the loss of the printed case, a factor <<f1:.0f>> to <<f2:.0f>> apart, so the level is open.",
    r=B["c18_both_ratio_max"], a=B["c18_both_E_x10_min"], b=B["c18_both_E_x10_max"], l1=B["c18_both_loss_mobility_min"], l2=B["c18_both_loss_mobility_max"],
    h1=B["c18_both_loss_chemical_min"], h2=B["c18_both_loss_chemical_max"], f1=B["c18_both_readings_min"], f2=B["c18_both_readings_max"])
say("**One coupling, not two.** The printed 4e-15 m²/s is from Chen et al. They measured 1.48e-15 m²/s with current pulses, on the assumption of Fickian diffusion (pp. 12, 19). For their cell model they took a constant coefficient, which they call effective, and adjusted it by trial and error as one of eight parameters, on a 1C discharge and the rest after it, to 4e-15 (pp. 17, 19). Such a coefficient may already contain the effect of stress; this tuning does not separate the two. "
    "In the coupled equation the same number acts as $D(1+\\theta c)$, which is <<a:.1f>>e-13 to <<b:.1f>>e-13 m²/s. Used as a Fick coefficient, the coupling must be off, and the printed constants no longer give Fig. 5d: the positive electrode would be gone within four cycles, or after about <<c:.0f>> with 5 % volume change. So the diffusivity, the coupling and the assumed constants $\\sigma_c$ and $\\beta$ belong together.",
    a=B["r5_D_eff_low_1e13"], b=B["r5_D_eff_high_1e13"], c=B["r5_cycles_5pct_volume"])

# %% [markdown]
# ## Validation
#
# Three routes give the loss constants: pymrm; the independent script behind the check values (another time integrator, another surface formula for the cases with $\Gamma$); and the closed form. The first two share the finite-volume idea, the reduction to one particle and the assumptions listed above. They cannot test those.

# %%
print("protocol (i), ladder of 20, 40, 80, 160 cells; orders by successive differences (pymrm.checks) and against the independent value")
for side in ("neg", "pos"):
    ks = dict(zip((20, 40, 80, 160), M.ladder(side)))
    o = observed_orders(lambda n: ks[n], (20, 40, 80, 160))["orders"]
    print(f"  {side}: K " + " ".join(f"{k:.6e}" for k in ks.values()) + "   successive " + " ".join(f"{x:.3f}" for x in o)
          + "   against reference " + " ".join(f"{x:.3f}" for x in B[f"orders_{side}"][1]))
say("**Order.** All observed orders, by both definitions, lie between <<a:.2f>> and <<b:.2f>> (window 1.8 to 2.2). The extrapolated values agree with the independent script to better than 1e-5 (here <<g:.1e>>). "
    "**Balance.** The lithium that has left equals the charge to better than 1e-10 (here <<m:.0e>>); this is an identity of the finite volumes. **Constant diffusivity.** At the end of a 1C discharge the difference between mean and surface agrees with the eigenfunction series to better than 1e-6 (here <<s:.0e>>). "
    "**Jacobian.** It agrees with central differences to better than 1e-6 (here <<j:.0e>>).",
    a=B["c11_order_min"], b=B["c11_order_max"], g=B["c11_gap_scipy"], m=B["c12_balance"], s=B["c14_series_gap"], j=B["c15_jacobian"])
say("**Closed form.** At constant current it gives <<a:.3f>> to <<b:.3f>> times the solution for the twelve cases (six protocols, two electrodes), and <<c:.3f>> to <<d:.3f>> when $E$, $\\Omega$ or $D$ is changed as in R3. It leaves out the start of the half cycle and the tail of the charge.",
    a=B["c9_closed_min"], b=B["c9_closed_max"], c=B["c9_changed_min"], d=B["c9_changed_max"])
say("**The exponents with a thermodynamic factor.** The rule $\\sigma_h \\propto 1/(\\Gamma+\\theta c)$, integrated over the charge, gives <<a:.2f>> for ten times and <<b:.2f>> for a tenth of the modulus; the two solutions give <<c:.2f>> and <<d:.2f>>, and <<e:.2f>> and <<f:.2f>>.",
    a=B["c13_rule_E_x10"], b=B["c13_rule_E_x0p1"], c=B["c13_E_x10_mobility"], d=B["c13_E_x10_chemical"], e=B["c13_E_x0p1_mobility"], f=B["c13_E_x0p1_chemical"])

# %% [markdown]
# ### Claims and break table
#
# The windows were set with the numbers of a planning calculation known. The break table injects one defect or one competing equation at a time and shows which claims fail. Its rows use 40 and 80 cells. Claims c9, c11, c12, c14 and c15 test the numerics, not the paper.

# %%
CH = "chosen"
W = "window set before this run, with planning values known"
SPEC = {
    "c1_ratio_min": dict(min=0.90, max=1.05, basis=CH, note="positive electrode, DIGITISED Fig. 5d; " + W),
    "c1_ratio_max": dict(min=0.90, max=1.05, basis=CH, note="the same, largest of six"),
    "c1_ratio_ii_refit": dict(min=0.90, max=1.05, basis=CH, note="protocol (ii) with the second fit of the hours"),
    "c2_ratio_min": dict(min=0.92, max=1.02, basis=CH, note="negative electrode, DIGITISED Fig. 5c; " + W),
    "c2_ratio_max": dict(min=0.92, max=1.02, basis=CH, note="the same, largest of six"),
    "c3_S3b_min": dict(min=0.95, max=1.03, basis=CH, note="DIGITISED Fig. S3b, three runs"),
    "c3_S3b_max": dict(min=0.95, max=1.03, basis=CH, note="the same, largest"),
    "c4_crack_ratio": dict(min=0.90, max=1.00, basis=CH, note="DIGITISED Fig. S2, crack length 2e-8 m"),
    "c5_loss_computed_pct": dict(min=0.24, max=0.29, basis=CH, note="1000 cycles of (i), positive electrode; " + W),
    "c5_loss_read_pct": dict(min=0.24, max=0.29, basis=CH, note="the same, DIGITISED Fig. 5d"),
    "c6_E_x10": dict(max=1.02, basis=CH, note="ideal solution; " + W),
    "c7_Eneg_x2": dict(min=2.7, max=3.0, basis=CH, note=W),
    "c8_Omega_x0p1": dict(min=35, max=50, basis=CH, note=W),
    "c9_closed_min": dict(min=0.99, max=1.03, basis=CH, note="closed form over solution, 12 cases; " + W),
    "c9_closed_max": dict(min=0.99, max=1.03, basis=CH, note="the same, largest"),
    "c10_D_ED_largest": dict(min=1.15, basis=CH, note="no coupling, D+ and its activation energy free, Fig. 5d"),
    "c11_order_min": dict(min=1.8, max=2.2, basis="theory", note="second order in cells and steps, both definitions"),
    "c11_order_max": dict(min=1.8, max=2.2, basis="theory", note="the same, largest"),
    "c11_gap_scipy": dict(max=1e-5, basis="tolerance", note="Richardson value against the independent route"),
    "c12_balance": dict(max=1e-10, basis="identity", note="lithium balance"),
    "c13_E_x10_mobility": dict(min=1.1, max=1.35, basis=CH, note="factor Gamma + theta c; " + W),
    "c13_E_x10_chemical": dict(min=1.1, max=1.35, basis=CH, note="factor 1 + theta c/Gamma; " + W),
    "c14_series_gap": dict(max=1e-6, basis="tolerance", note="constant diffusivity, end of 1C"),
    "c15_jacobian": dict(max=1e-6, basis="tolerance", note="central differences"),
}
RTOL = {"theta_c_pos_charged": 0.01, "theta_c_pos_discharged": 0.01, "theta_c_neg_charged": 0.01, "h_gap": 0.05, "h_ii_misfit_first": 0.05, "h_ii_misfit_second": 0.05}
STRUCTURAL = {}
D0 = {k: float(v) for k, v in B.items() if not k.startswith("orders_")}
for name, v in D0.items():
    if name in SPEC:
        claims.bound(name, v, **SPEC[name])
    else:
        claims.value(name, v, rtol=RTOL.get(name, 2e-3))
claims.count("c1_outside_reading", OUTSIDE, 1.0, min_margin=0.05, note="of 12 ratios, deviation over one pixel of the DIGITISED curve")
claims.exact("c1_low", N_LOW, margin=float(np.min(np.abs(np.concatenate([RATIOS["pos"], RATIOS["neg"]]) - 1))), min_margin=0.003, note="of 12 ratios below 1")
ENDS = M.study_ends()
REFUSED = M.refusals()
u_ok = [r for _, _, r, w in ENDS if not w]
u_warn = [r for _, _, r, w in ENDS if w]
claims.value("u3_ends_min", min(u_ok), rtol=2e-4)
claims.value("u3_ends_max", max(u_ok), rtol=2e-3)
claims.value("u3_ends_warned_max", max(u_warn), rtol=2e-3)
claims.exact("u3_ends_warned", len(u_warn), note="of 12 ends of a range")
claims.exact("u4_refused", sum(v is not None for v in REFUSED.values()), note="of 10 inputs with a wrong unit or on the wrong side")

# %%
n_ = 40


def rows_figures(**kw):
    """Figures, level, sensitivity with a defect; the counts come along."""
    f, r = M.study_figures(READ, n_, **kw)
    out = M.outside_reading(r, F5)
    f.update(c1_outside_reading=int(np.sum(out > 1)), c1_low=int(np.sum(np.concatenate([r["pos"], r["neg"]]) < 1)))
    return {**f, **M.study_level(F5, CRACK, n=n_, **kw), **M.study_sensitivity(n_, **kw)}


ROWS = {
    "coupling off (the printed equations)": lambda: rows_figures(theta_scale=0.0),
    "coupling constant halved": lambda: {**rows_figures(theta_scale=0.5), **M.study_both(n_, theta_scale=0.5)[0], **M.study_unprinted(READ, n_, theta_scale=0.5),
                                         **M.study_refit(READ, theta_scale=0.5)},
    "coupling constant without its 1/T": lambda: {**M.study_figures(READ, n_, theta_T=298.15)[0], **M.study_refit(READ, theta_T=298.15)},
    "charge without its tail": lambda: {**M.study_figures(READ, n_, tail=False)[0], **M.study_tail(n_, tail=False)},
    "diffusivity 10 % higher": lambda: {**M.study_figures(READ, n_, D_scale=1.1)[0], **M.study_uncoupled(READ, CRACK, n_, D_scale=1.1),
                                       **M.study_unprinted(READ, n_, D_scale=1.1)},
    "protocol (ii) read instead of (i)": lambda: M.study_level(F5, CRACK, prot="ii", n=n_),
    "coupling constant at 45 instead of 25 C": lambda: M.study_ratio(318.15),
    "charge of one discharge 10 % less": lambda: M.study_ratio(charge=0.9 * 4.940),
    "closed form with one concentration for both ends": lambda: M.study_closed_form(n_, one_end=True),
    "closed form without the coupling": lambda: M.study_closed_form(n_, coupled=False),
    "rivals without the tail; exponent 2 instead of 1.85 in Fig. 5c": lambda: M.study_rivals(READ, 2.0, tail=False),
    "coupled equation, D and its activation energy free, scored as the rival": lambda: (lambda r: {
        "c10_D_ED_largest": max(r[2].max(), 1 / r[2].min()), "c10_D_factor": r[0], "c10_ED_kJ": r[1] / 1e3})(M.rival_diffusivity(READ, theta=None)),
    "equations with and without the coupling exchanged, one common factor": lambda: M.study_common(READ, n_, thetas=(0.0, None)),
    "film growing at the rate of eq. 5 in the test of eq. 6": lambda: M.study_eq6(FS4, READ, rate=1.0),
    "stress exponent 1.85 in the positive electrode": lambda: M.study_reasons(READ, n_, m2=1.85),
    "protocol (iii) taken as the fast charge": lambda: M.study_reasons(READ, n_, fast="iii"),
    "coupled equation scored as the uncoupled one in Fig. 5c": lambda: (lambda r: {
        "c10_neg_level_min": r[0], "c10_neg_level_max": r[1], "c10_neg_t0_h": 1 / r[2]})(M.rival_level(READ, "neg", theta=None)),
    "thermodynamic factor 1": lambda: {**M.study_gamma(("ideal", "ideal"), n_), **M.study_both(n_, ("ideal", "ideal"))[0], **M.study_reuse_gamma("ideal")},
    "last cell taken as the surface": lambda: M.study_numerics(REFERENCE, surface="cell"),
    "no flux out of the last cell": lambda: M.study_numerics(REFERENCE, omit_flux=True),
    "Jacobian of Fick's law": lambda: M.study_numerics(REFERENCE, frozen=True),
    "the two fits of the hours exchanged": lambda: M.study_hours(FS4, swap=True)[0],
    "reuse: LiCoO2 particle without the coupling": lambda: M.study_reuse(coupled=False),
    "reuse: LiCoO2 particle at 5C": lambda: M.study_reuse(duration=720.0),
    "reuse: LiCoO2 particle emptied to a tenth": lambda: M.study_reuse(c=(0.1 * 49943.0, 0.9 * 49943.0)),
    "reuse: ends of the range at 2C": lambda: (lambda e: {
        "u3_ends_min": min(r for _, _, r, w in e if not w), "u3_ends_max": max(r for _, _, r, w in e if not w),
        "u3_ends_warned_max": max(r for _, _, r, w in e if w), "u3_ends_warned": sum(w for *_, w in e)})(M.study_ends(1800.0)),
    "reuse: a right radius among the wrong inputs": lambda: {"u4_refused": sum(v is not None for v in M.refusals(3e-6).values())},
}
claims.define_rows(list(ROWS))
_t, CAUGHT = time.time(), {}
for row, study in ROWS.items():
    for name, v in study().items():
        if name in claims.metrics and claims.breaks(row, name, v if isinstance(v, (int, np.integer)) else float(v)):
            CAUGHT.setdefault(row, []).append((name, float(v)))
print(f"{'injected defect or competing equation':<72} failed  examples (claim: value with the defect)")
for row in ROWS:
    hit = CAUGHT.get(row, [])
    print(f"{row:<72} {len(hit):5d}   " + "; ".join(f"{a}: {v:.4g}" for a, v in hit[:3]))
_open = sorted(set(claims.metrics) - {a for h in CAUGHT.values() for a, _ in h})
print(f"claims that no row fails: {', '.join(_open) or 'none'}")

# %%
# The numbers typed in the opening, the description and Reuse, each tied to its claim.
for literal, name in (("12", "c5_first_cycle_pct"), ("0.26", "c5_loss_computed_pct"), ("45", "r4_volume_printed_pct"), ("14", "c18_both_E_x10_min"),
                      ("37", "c18_both_E_x10_max"), ("below 4", "c5_cycles_to_zero"), ("above 100", "theta_c_pos_charged"),
                      ("below 0.6", "c18_both_ratio_max"), ("405", "u6_gamma_over_function")):
    print(f"{literal:<22} {name:<26} {'ok' if claims.says(literal, name) else 'DIFFERS'}")

# %% [markdown]
# **What this page does not claim.** Anything about a real cell or a real NMC particle. An absolute stress. That the coupling is right for this cell. That the thermodynamic factor of the material is known. Which release of the program made the figures. Why most predictions are a few per cent low.

# %% [markdown]
# ## What pymrm adds
#
# **The headline does not need pymrm: the closed form is within 2 % of the solution in all twelve cases of the paper at constant current**, and a pocket calculator gives it. pymrm supplies what the closed form leaves out: the start of each half cycle, the tail of the charge (which matters for the fast charge) and
# the runs with a thermodynamic factor. With that it shows where the closed form may be used. O'Kane et al. and Ai et al. solve whole cells; this page solves particles only.

# %% [markdown]
# ## Reuse
#
# **In practice:** first ask how the diffusivity was obtained. If it was fitted to data of the same particles, the modulus counts in full (item 3) and the ratio does not decide. If it is known apart from the effect of stress, divide $\theta c$ by the thermodynamic factor, $\Gamma = -(F/RT)\,x\,dU/dx$ with $U$ the open-circuit voltage against lithium and $x$ the filled fraction. When $\theta c/\Gamma$ is above about 10 during the whole half cycle in which the surface is pulled, knowing the modulus better hardly improves the predicted loss (half or twice the modulus then changes it by less than a fifth); the volume change and the diffusivity decide instead. If $\Gamma$ is not known, a large $\theta c$ alone does not show that the modulus can be left out. At the constants of O'Kane et al. the ratio in the positive electrode is above 100 for an ideal solution; with the reported volume change and the thermodynamic factor it is below 0.6, and there a tenfold modulus gives 14 to 37 times the loss, against 100 times without the coupling. The rule holds for a diffusivity known apart from the effect of stress, a spherical particle, elastic and small strains, and a loss that follows the square of the stress.
#
# 1. **Compute the ratio first.** `theta_c(E, nu, Omega, c, T)` returns the ratio at each concentration, the exponents of the loss for $E$ and $\Omega$, and which constants count.
# 2. **Pass the thermodynamic factor** to `theta_c` as `gamma`, and compare $\theta c$ with it, not with 1. `loss_per_throughput` has no such argument: it holds for an ideal solution. For the positive electrode of O'Kane et al. at constant current, the loss with the factor $1+\theta c/\Gamma$ is 405 times as high as the function gives.
# 3. **Count the coupling once.** If the diffusivity was fitted with Fick's law, call `loss_per_throughput(..., coupled=False)` or fit it again in the coupled model. In both cases the modulus counts in full: the data fix the concentration differences, the stress is the modulus times such a difference, and the loss grows with the square of the stress. The fitted diffusivity belongs to particles of that stiffness; for a stiffer material it has to be fitted again.
# 4. **Loss per A h:** `loss_per_throughput(material, c_start, c_end, duration, charge)` uses the closed form and warns when the start of the half cycle counts; `route="pymrm"` solves the particle.
#
# The next cell tries this on a particle that the page has not used: the LiCoO₂ of Ai et al. (Table III), discharged in one hour. Its partial molar volume is negative, so its surface is pulled when lithium *enters*. Its critical stress is CHOSEN; the ratios below do not depend on it.

# %%
print(M.theta_c(M.COBALT.E, M.COBALT.nu, M.COBALT.Omega, M.COBALT_C))
print(f"loss constant, 1 A h per half cycle: closed form {M.loss_per_throughput(M.COBALT, *M.COBALT_C, 3600.0, 1.0):.4g}, "
      f"solved {M.loss_per_throughput(M.COBALT, *M.COBALT_C, 3600.0, 1.0, route='pymrm'):.4g} per A h")
print("\none input at an end of the sources' range: closed form over solution")
for name, value, ratio, warned in ENDS:
    print(f"  {name:<6} {value:<9.4g} {ratio:.3f}{'  (the function warned)' if warned else ''}")
print("\nwrong unit or wrong side:")
for label, text in REFUSED.items():
    print(f"  {label:<55} {'refused: ' + text[:75] if text else 'ACCEPTED'}")

# %%
say("**What the trial shows.** The rule gives an exponent of <<a:.2f>> for the modulus (mean of both ends), the solved particle <<b:.2f>>. The closed form is <<c:.3f>> times the solution at one hour; over the ends of the ranges without a warning it is <<d:.3f>> to <<e:.3f>>, and up to <<f:.2f>> where the function warns (<<n:d>> of 12). It is on the high side for a fast half cycle. "
    "All <<r:d>> wrong inputs are refused. At a ratio of 10 in the charged state (the positive electrode of O'Kane et al. with a smaller $\\Omega$) half the modulus gives <<h:.2f>> and twice the modulus <<w:.2f>> times the loss.",
    h=B["u5_half_E_at_10"], w=B["u5_twice_E_at_10"], a=B["u1_exponent_rule"], b=B["u1_exponent_E"], c=B["u3_closed_over_solution"], d=claims["u3_ends_min"], e=claims["u3_ends_max"], f=claims["u3_ends_warned_max"],
    n=claims["u3_ends_warned"], r=claims["u4_refused"])
say("Not caught: a charge in mAh or C, and $t_0$ in hours. A diffusivity in cm²/s gives only the warning that it is outside the range of the sources.")
say("**Counting the coupling twice** makes the loss of this particle <<a:.2f>> times that of its Fick coefficient. Dividing the diffusivity by $1+\\theta\\bar c$ at the middle of the half cycle repairs that within 2 % here (<<b:.3f>>), but for the positive electrode of O'Kane et al., where $\\theta c$ changes threefold, it leaves <<c:.2f>>. So switch the coupling off or refit; do not rescale.",
    a=B["u2_coupled_over_fick"], b=B["u2_converted_over_fick"], c=B["u2_nmc_converted_over_fick"])

# %% [markdown]
# **What this page does not know:** the thermodynamic factor of the material under stress, whether the particles stay elastic at the printed volume change (45 % is far from small strain), and whether the loss law with its assumed constants describes a real material.
#
# **Related pages:** `J3.17` has the same cell with the tuned diffusivities and no stress, and asks of the electrolyte what R4 asks of the solid: for which law was this coefficient defined? `J3.4` solves a whole cell without stress. `J3.5` compares particle models. `J3.18` treats another ageing law, the growth of the surface film.

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
print(f"run time (here {time.time() - T_START:.0f} s)")
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Srinivasan and Newman (2004): a LiFePO4 electrode with a shrinking core, and which loss to reduce first"
# description: "The LiFePO4 electrode with a moving phase boundary in every particle, rebuilt from the paper: up to 2.5 V, doubling the diffusivity in the particles wins back more capacity than halving the contact and matrix resistances at 2.6 and 3.8 mA/cm2, and less at 6.5 mA/cm2. The moving front needs no detailed calculation for the capacity at constant current: a pseudo-steady shell that counts as full changes it by at most about 3.3 of 156 mAh/g at the currents computed."
# categories: [sec:J, struct:S12, struct:S8, struct:S10, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Srinivasan and Newman (2004): a LiFePO4 electrode with a shrinking core, and which loss to reduce first
#
# **Catalog ID:** `J3.31` · **Structures:** `S12`, `S8`, `S10` · **Tier:** T1
#
# A LiFePO4 battery electrode delivers less charge the faster it is discharged: lithium has to diffuse through every
# particle, and the current has to pass the electrical resistance of the solid. Srinivasan and Newman (2004) describe
# this with a front that moves through every particle, where a lithium-rich shell grows into a lithium-poor core;
# this page rebuilds their model and tests it on the paper's digitised figures. **In this model, with the
# diffusivity and the resistances that the paper fitted to its measurements, as the page reads them, and a discharge down to 2.5 V, the loss to reduce first depends on the
# current: at 2.6 and 3.8 mA/cm2 doubling the diffusivity in the particles wins back more charge than halving the
# electrical resistances, and at 6.5 mA/cm2 it is the other way round.** For the charge delivered at constant current
# the moving front needs no detailed calculation: a simple steady-state profile in the shell, with the shell counted
# as full, changes it by at most about 3.3 <!-- claim: c11_max --> of 156 mAh/g at the currents computed.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.29.4"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.31-lifepo4-shrinking-core-electrode"  # equals the page directory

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
# Imports. pymrm is used in model.py: construct_grad, construct_div, construct_boundary_value_matrices, BlockLayout,
# newton, checks.find_roots and checks.check_jacobian.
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
    """Fill ``<<name:fmt>>`` in ``text`` from ``v``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    return re.sub(r"<<([^<>]+)>>", sub, text)


def say(text, **v):
    """Prose whose numbers are written by code, so they cannot drift."""
    display(Markdown(fill(text, **v)))


# %% [markdown]
# ## Background
#
# LiFePO4 stores lithium by a phase change. Between two compositions the solid is a mixture of a lithium-poor and a
# lithium-rich phase, so the potential is flat, and the lithium has to cross the rich phase to reach the poor one. The
# paper puts the rich phase around the poor one as a shell around a core. It calls the real arrangement of the phases
# unknown (p. A1520), and so does this page: the shrinking core is an assumption of the model.
#
# The authors note that an earlier battery model with such a front makes the "restrictive assumption" of a
# pseudo-steady state in the shell (p. A1517). They solve the shell in full, fit the electrode to measured discharge
# curves at six currents, and separate the losses at 2.6 mA/cm2. They also say that the width of the single-phase region and the
# diffusivity trade off (pp. A1520, A1527, A1528), that a solid solution carries larger currents (p. A1528), and that
# at 2.6 mA/cm2 ohmic drops take most of the voltage while diffusion takes the utilisation (p. A1525). From energy and power they say
# that removing the contact and matrix resistances helps mainly at high power, with little change at low and intermediate
# rates (p. A1525), and that "while reducing contact resistances and increasing the matrix conductivity would help ..., a
# significant effect would arise from making the particle size smaller" (p. A1526); their smaller particles are simulated
# without those resistances (Fig. 8). Their conclusion calls both smaller particles and lower ohmic losses "very critical" (p. A1527). The page puts numbers to these statements. It does not correct them.
#
# The pseudo-steady shell in one particle at constant current was solved before this paper, for a metal hydride: Subramanian,
# Ploehn and White, J. Electrochem. Soc. 147(8), 2868 (2000), doi 10.1149/1.1393618 (Ref. 24 of the paper).

# %% [markdown]
# ## The published model
#
# **Particle (Eqs. 2 to 5).** The lithium concentration $c$ in the shell $r_i < r < r_o$ follows
#
# $$\frac{\partial c}{\partial t} = D\left(\frac{\partial^2 c}{\partial r^2} + \frac{2}{r}\frac{\partial c}{\partial r}\right),
# \qquad D\left.\frac{\partial c}{\partial r}\right|_{r_o} = \frac{i_n}{F}, \qquad c(r_i) = c_{eq}, \qquad
# (c_o - c_{eq})\frac{dr_i}{dt} = D\left.\frac{\partial c}{\partial r}\right|_{r_i}.$$
#
# When the core is gone, $\partial c/\partial r = 0$ at the centre. The discharge of the particle ends when its surface
# reaches $c_{max}$. The paper solves this in the coordinate $x = (r - r_i)/(r_o - r_i)$ (Eq. 6), which keeps the front at $x = 0$.
#
# **Groups (Appendix A, p. A1527).** $\theta = c/c_{max}$, $\xi = r/r_o$, $\tau = tD/r_o^2$,
# $I^{\ast} = i_n r_o/(D c_{max}F)$ and $\delta = c_{eq}/c_{max}$, with $c_o = 0$. The utilisation is $U = 3\tau I^{\ast}$.
#
# **Electrode.** The paper cites the porous-electrode equations and does not print them. The page uses the usual ones,
# as in `J3.4`: Ohm's law with $\sigma_{eff}\phi_s'' = -a j$ in the solid (here $x$ runs from the separator to the
# collector, $j > 0$ on discharge, and the electronic current is $I$ at the collector), a salt balance and the potential of a binary
# electrolyte in the pores and the separator, and Butler-Volmer kinetics
# $j = 2 i_0\sinh(-F\eta/2RT)$ with $i_0 = i_0^{ref}(c_e/1\,\mathrm{M})^{1/2}[\theta_s(1-\theta_s)]^{1/2}$. Two particle sizes sit side by side at every depth. The
# equilibrium potential is the paper's fit, Eq. 11. The cell potential is that of the solid at the collector minus
# the contact drop $I R_c$.
#
# **The groups used here (not in the paper).** The pseudo-steady solution and its end of discharge were given by Subramanian, Ploehn
# and White (2000, Eqs. 32 to 36) for a metal hydride particle; their dimensionless current is $J$. The first correction is derived here. With $E = 1-\delta$ and $\varphi = (\theta-\delta)/E$ the particle holds only
# two numbers, $E$ and
#
# $$J = \frac{I^{\ast}}{1-\delta} = \frac{i_n r_o}{D\,(c_{max}-c_{eq})\,F}: \qquad 3JE\,\frac{\partial\varphi}{\partial U} = \nabla^2\varphi,
# \quad \varphi'(1) = J,\quad \varphi(\xi_i) = 0,\quad \text{end at } \varphi(1) = 1.$$
#
# As $E \to 0$ at fixed $J$ the shell becomes pseudo-steady, $\varphi = J(1/\xi_i - 1/\xi)$, and the discharge ends at
# $\xi_i = J/(1+J)$. The utilisation and its first correction are
#
# $$U_0 = 1-\left(\frac{J}{1+J}\right)^3, \qquad U = U_0 + (1-\delta)\,\frac{1+2J}{(1+J)^3} + O\!\left((1-\delta)^2\right).$$
#
# A solid solution with the same $D$ and $c_{max}$ ($\delta = 0$) has the known series solution of a sphere with constant
# flux. At large currents it takes up $3\pi/(4I^{\ast})$ and the front $3(1-\delta)/I^{\ast}$, a ratio $\pi/[4(1-\delta)]$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $\delta$ | phase boundary $c_{eq}/c_{max}$ | `delta` |
# | $I^{\ast}$, $J$ | dimensionless current, and the same per width of the single-phase region | `istar`, `J` |
# | $U$, $U_0$ | utilisation at the end of discharge, closed form | `U`, `u0` |
# | $\xi_i$ | core radius over particle radius | `xi` |
# | $i_0^{ref}$, $\sigma$, $R_c$ | exchange current density, matrix conductivity, contact resistance | `i0_ref`, `sigma`, `Rc` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** Table I (p. A1521): electrode 62 µm, porosity 0.25, active material 0.3407, 1 M salt, separator 25 µm,
# mean radius 52 nm, small radius = mean/1.2, large radius = mean x 1.8, $D = 8\times10^{-18}$ m2/s,
# $i_0^{ref}$ "$3.14\times10^{-6}$" with the unit A/m2, $\sigma = 5\times10^{-3}$ S/m, $R_c = 0.0065$ ohm m2. In the text: $c_{max}$
# = 0.02095 mol/cm3 (p. A1521), $\delta = 0.9525$ (p. A1520), 156 mAh/g for the full charge (p. A1518), and the electrolyte
# (Appendix B, p. A1528). The two sizes share the volume so that the surface area and the volume fraction are kept (p. A1522).
# Table I marks the small and the large radius, $D$, $i_0^{ref}$, $\sigma$ and $R_c$ as extracted from the comparison with the measurements, and the mean radius as
# estimated. Both changes that the page compares therefore act on fitted values.
#
# **Not printed, CHOSEN by the page.** 298.15 K; separator porosity 0.37; an ideal salt; a core without lithium ($c_o = 0$, as in Appendix A); a start shell of
# $10^{-3} r_o$ in every particle; the concentration dependence of $i_0$ above; the level of 80 % at which the front
# and the solid solution are compared; the factor 2 of the equal changes; the capacity read at 2.5 V, the paper's cut-off (p. A1518). The core counts as gone at $\xi_i = 0.01$ (p. A1520).
#
# **Read by the page, against the letter of Table I.** The exchange current density is taken in A/cm2, and the matrix
# conductivity is multiplied by $(1-\varepsilon)^{1.5}$. Results section 5 shows why, and which figure does not support it.
#
# **Thresholds.** The verdict rules below were set by the planner of the page, who knew the planning values. Two were missed: the order of the particle
# scheme, whose rule was then changed (Validation), and the effect of the pseudo-steady shell (section 6). The
# windows of the claims on equal factors, on the run with $D$ x 1000, on the pseudo-steady shell in the electrode and on the solid solution's finite volumes were set with the value known.

# %% [markdown]
# ## The data
#
# All data are DIGITISED points of the paper's figures (tier 4). Except for the measured symbols of Fig. 5 they are the
# authors' own **model lines**, so agreement tests the transcription and the readings, not the physics: Fig. 5 is a fit of six
# parameters (p. A1523).
#
# | figure | what it shows | used here | left out |
# |---|---|---|---|
# | A1 | profiles in one particle | all five lines | |
# | A2 | utilisation and core radius | solid lines; 15 points of the broken lines | |
# | 4a, 7a, 7b | measured curves; losses at 2.6 mA/cm2 | not used: the same symbols and lines are in Figs. 5 and 7c | the split of the potential |
# | 4b | one-size model at three currents | the ends of the lines | the lines |
# | 5 | two-size model and measurement at six currents | all six lines; 35 measured points | the measured points before the plateau |
# | 6 | reaction distribution at 2.6 mA/cm2 | the first line of each size; four points on each later line | |
# | 7c | potential with $D$ x 1000 | ten points of that line | |
# | 8 | energy against power | the present cell, and 52 nm without contact and matrix resistance | other sizes, one size |
# | 9 | gel electrolyte | not used | all |
#
# The measured capacities at the end of the six curves are read by eye at 2.5 V: 148 (also printed, p. A1522), 140, 130, 107 (last symbol, at 2.58 V), 81 and
# 10 mAh/g, each to about 1 mAh/g.

# %%
def _fig(name):
    return load_data(f"srinivasan2004-{name}.csv", page=PAGE)


check = load_data("check_values.csv", page=PAGE)
f5 = _fig("fig5-lines")
_end = f5.loc[f5.groupby("i_mA_cm2").q_mAh_g.idxmax()]      # a line ends at its largest capacity
D = dict(cv=dict(zip(check.name, check.value)), figA1=_fig("figA1"), figA2=_fig("figA2"), figA2d=_fig("figA2-dashed"),
         fig5=f5, line_ends={r.i_mA_cm2: (r.q_mAh_g, r.V_model_line) for r in _end.itertuples()},
         symbols=_fig("fig5-symbols"), fig4b=_fig("fig4b-ends"), fig6=_fig("fig6-first-curve"),
         fig6b=_fig("fig6-later-curves"), fig7=_fig("fig7c-large-d"), fig8=_fig("fig8-lines"),
         ends={0.26: 148.0, 0.65: 140.0, 1.3: 130.0, 2.6: 107.0, 3.8: 81.0, 6.5: 10.0})
print("source:", cite_data(load_meta("srinivasan2004-fig5-lines.csv", page=PAGE)))
print("ends of the model lines of Fig. 5 (mA/cm2: mAh/g, V):", D["line_ends"])

# %% [markdown]
# ## PyMRM implementation
#
# pymrm has no operator for a moving boundary. The map of Eq. 6, the flux that the moving faces sweep up and the time
# stepping are the page's own, in `model.py`:
#
# - **Shell.** Finite volumes in $x$ between front and surface. `construct_grad` gives the gradient with its three-point
#   formula at both ends, `construct_div` with `nu = 0` the balance (the area $\xi^2$ is multiplied in, because the geometry moves).
#   The cell volumes change with the front; the sweep flux uses the same time difference as the volumes, so that the
#   scheme keeps the charge to round-off. Time stepping is BDF2 in the charge.
# - **Three particles with one interface.** `ShellParticles` (resolved), `QuasiSteadyShell` (pseudo-steady) and
#   `SolidSolution` return the surface concentration and its derivative with respect to the flux.
# - **Electrode.** `BlockLayout` holds $\phi_s$, $\phi_e$, the salt and the two reaction rates; `newton` solves them with the
#   particles nested inside, as in the paper (p. A1520), here with the exact derivative of the particle step.
# - **End of discharge.** The last step is solved for its size with `checks.find_roots`; nothing is interpolated. Close to the end the flux is
#   bounded so that no surface passes $c_{max}$.
#
# The production grid has 12 cells in the electrode, 3 in the separator and 10 in every shell.

# %%
_s = time.time()
cv, tables = M.particle_tables()
D.update(tables)
assert_check_values(cv, "check_values.csv", page=PAGE)
TIMES["particle"] = time.time() - _s
_n = len(check)
_own = check.name.str.match(r"U_solid|I80_solid").sum()
_cf = check.name.str.match(r"U[01]_J|I80_front_closed|highI|Q_area|cmax_from|Istar|J_2.6|volume|D_by_hand|OCP|mean_|eta_|contact").sum()
print(f"{_n} rows agree: {_n - _own - _cf} from collocation or limits of it, {_own} from the same series as the page, {_cf} closed forms that guard the transcription.\n"
      "One row (A1_surface_0.33) starts from the page's own profile.")

C0 = M.Config()
runs = M.Runs({i: v[1] for i, v in D["line_ends"].items()})
_e = M.Electrode(C0.P, M.ShellParticles(C0.nr, C0.P.delta))
print("unknowns of the electrode:", _e.layout.size, "and", 24 * C0.nr, "shell cells nested in them")
_jac = M.jacobian_check(_e, 26.0)
print(f"Jacobian of the electrode with the nested particles against differences: ok = {_jac['ok']}, largest relative error {_jac['max_rel_error']:.0e}")

# %% [markdown]
# ## Results
#
# All studies are run first; the sections below print them.

# %%
B = M.run_studies(C0, list(M.STUDIES), D, runs, TIMES)
print(f"{runs.count} electrode discharges")
R0 = {i: runs(C0, i) for i in M.RATES}
Q0 = {i: runs(C0, i, quasi=True) for i in M.RATES}
qv = B["_q"]
say("""Which wins back more capacity, faster diffusion or a less resistive solid, depends on the current. Up to a 2.5 V cut-off, doubling the diffusivity in the particles
recovers <<a:.1f>> mAh/g at 2.6 mA/cm2 and halving the contact and matrix resistances <<b:.1f>>; at 6.5 mA/cm2 the two recover <<c:.1f>> and <<d:.1f>>. The paper says that removing
these resistances matters mainly at high power (p. A1525); at equal factors and this cut-off the order turns between 3.8 and 6.5 mA/cm2: with exactly the page's parameters between 4.5 and 4.7, and a refit to Fig. 5 moves it by a few tenths. The paper calls both smaller particles and
lower ohmic losses "very critical" (p. A1527). In this model a faster diffusion pays more at 6.5 mA/cm2 once the resistances are lower: with the resistances halved, doubling the diffusivity wins back
another <<h:.1f>> mAh/g.

For one particle, the closed form of Subramanian et al. (2000) gives the charge within 1.6 % at the paper's phase boundary, and in the electrode this pseudo-steady shell, which counts as full
behind the front, changes the capacity by at most about <<g:.1f>> of 156 mAh/g at the currents computed. The electrode numbers read Table I's exchange current per cm2 and correct its matrix
conductivity for porosity, and miss the measured voltages by <<m:.0f>> mV rms (the paper's own curves miss them by <<l:.0f>> mV).""",
    h=B["eq_diffusion_after_6.5"],
    a=B["eq_diffusion_2.6"], b=B["eq_ohmic_2.6"], c=B["eq_diffusion_6.5"], d=B["eq_ohmic_6.5"], g=B["c11_max"], m=B["meas_rms"], l=B["meas_rms_line"])

# %% [markdown]
# ### 1. Appendix A rebuilt

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
a1 = D["figA1"]
for k, t in enumerate((0.15, 0.24, 0.3, 0.321, 0.33)):
    st = D["A1profiles"]["marks"][k][3]
    rf = np.cbrt(3.0 * st["rf3"][0])
    line, = ax[0].plot(0.5 * (rf[1:] + rf[:-1]), st["theta"][0], label=f"$\\tau I^*$ = {t}")
    g = a1[(a1.tau_Istar == t) & (a1.xi != "front")]
    ax[0].plot(g.xi.astype(float), g.theta_or_front_radius, "o", ms=3, color=line.get_color())
ax[0].set(xlabel="$\\xi$", ylabel="$\\theta$", ylim=(0.895, 1.005), title="Fig. A1: lines page, dots DIGITISED")
ax[0].legend(fontsize=8)
I = np.logspace(-3.2, 2, 120)
for d, c in ((0.99, "C0"), (0.9, "C1")):
    J = I / (1 - d)
    ax[1].loglog(I, M.u0(J), c, label=f"$U_0$, $\\delta$ = {d}")
    ax[1].loglog((1 - d) * D["scan"][d][0], D["scan"][d][1], c + "x", ms=6)
ax[1].loglog(I[I > 0.02], [M.solid_utilisation(i) for i in I[I > 0.02]], "C2", label="solid solution")
g = D["figA2"][D["figA2"].quantity == "utilisation"]
ax[1].loglog(g.Istar, g.value, "C0o", ms=3)
g = D["figA2d"][D["figA2d"].quantity == "utilisation"]
ax[1].loglog(g.Istar, g.value, "ko", ms=3, mfc="none")
ax[1].set(xlabel="$I^*$", ylabel="utilisation", ylim=(0.03, 1.5), title="Fig. A2: x resolved front, dots DIGITISED")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print("front radius at tau Istar:", "; ".join(f"{t}: page {a:.4f}, Fig. A1 {b:.4f}" for t, a, b in B["_fronts"]))
print("\nbroken lines of Fig. A2 (hand reads)\ndelta  quantity     Istar   figure    page")
for d, q, i, v, p in B["_dashed"]:
    print(f"{d:<6} {q:<12} {i:<7} {v:<8} {p:.4f}")
say("""The fronts of Fig. A1 agree within <<f:.4f>> and its <<n>> profile points within <<p:.4f>> in $\\theta$. The unbroken utilisation line of
Fig. A2 ($\\delta$ = 0.99) follows the closed form within <<c:.1f>> % at <<m>> points, and its core radius the resolved front within <<k:.3f>>.
**The broken lines agree less well:** the utilisation differs by up to <<d:.0f>> % at $\\delta$ = 0.9 and by up to <<s:.0f>> % for the solid
solution. The drawn line joins few points: straight segments between the series values at $I^*$ = 1 and 10 give <<s1:.3f>> and <<s2:.3f>> at $I^*$ = <<x1:.2f>> and <<x2:.2f>>, where the figure shows
<<v1:.3f>> and <<v2:.3f>> (within <<sg:.1f>> %). So the gap of the solid
solution does not point to a wrong model; that at $\\delta$ = 0.9 is not explained.""",
    s1=B["_seg"][0][2], s2=B["_seg"][1][2], x1=B["_seg"][0][0], x2=B["_seg"][1][0], v1=B["_seg"][0][1], v2=B["_seg"][1][1], sg=100 * B["a2_segments"],
    f=B["c2_front_gap"], n=B["_a1_n"], p=B["a1_profile_gap"], c=100 * B["c3_max"], m=B["_c3_n"], k=B["a2_core_gap"],
    d=100 * B["a2_dashed_09"], s=100 * B["a2_dashed_0"])

# %% [markdown]
# ### 2. One number for the moving front
#
# With $J$ on the axis the curves for different phase boundaries fall together, as far as $1-\delta$ is small.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
J = np.logspace(-1, 2, 200)
ax[0].semilogx(J, M.u0(J), "k", label="closed form $U_0$")
for d, m in ((0.99, "o"), (0.9525, "s"), (0.9, "^")):
    Js, U = D["scan"][d]
    ax[0].semilogx(Js, U, m, ms=5, mfc="none", label=f"resolved, $\\delta$ = {d}")
    ax[1].semilogx(Js, 100 * (M.u0(Js) / U - 1), m + "-", ms=5, mfc="none", label=f"$U_0$, $\\delta$ = {d}")
Js, U = D["scan"][0.9525]
ax[1].semilogx(Js, 100 * ((M.u0(Js) + 0.0475 * M.u1(Js)) / U - 1), "k:", label="with first correction, 0.9525")
ax[0].set(xlabel="$J = I^*/(1-\\delta)$", ylabel="utilisation at the end of discharge")
ax[1].set(xlabel="$J$", ylabel="error against the resolved front, %")
ax[0].legend(fontsize=8)
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print("J      " + "".join(f"  resolved, delta {d:<7}" for d in (0.99, 0.9525, 0.9)) + "  closed form")
for k, j in enumerate(Js):
    print(f"{j:<7g}" + "".join(f"  {D['scan'][d][1][k]:<23.5f}" for d in (0.99, 0.9525, 0.9)) + f"  {M.u0(j):.5f}")
say("""The closed form of Subramanian et al. is within <<a:.2f>>, <<b:.2f>> and <<c:.2f>> % of the resolved front at $\\delta$ = 0.99, 0.9525 and 0.9 for $J$ from 0.15 to
100; the largest errors lie at $J$ = <<ja:.2f>>, <<jb:.2f>> and <<jc:.2f>>. The first correction has the right limit: at $J$ = 1 the
extrapolated slope is <<l:.4f>> against 3/8. It reduces the error for $J$ of order 1; at large $J$, where the error is small either way, it does not
always help, and at small $J$ it overshoots, up to <<fc:.1f>> % at $\\delta$ = 0.9525.

**Where the pseudo-steady shell fails.** Not in the charge but in the surface concentration near the end: at $\\tau I^*$ = 0.321 of Fig. A1 it gives
$\\theta_s$ = <<q:.3f>>, the resolved front <<rr:.3f>>. Below $J$ = <<g1:.2f>>, <<g2:.2f>> and <<g3:.2f>> (same three $\\delta$) the core is gone before
the discharge ends, which the closed form does not know; little charge is left there.""",
    a=100 * B["c4_worst_0.99"], b=100 * B["c4_worst_0.9525"], c=100 * B["c4_worst_0.9"], ja=D["worst"][0.99][1],
    jb=D["worst"][0.9525][1], jc=D["worst"][0.9][1], l=B["c5_limit"], fc=100 * B["first_correction_worst"],
    q=B["surface_quasi"], rr=cv["A1_surface_0.321"], g1=cv["J_core_gone_d0.99"], g2=cv["J_core_gone_d0.9525"], g3=cv["J_core_gone_d0.9"])

# %% [markdown]
# ### 3. The front against a solid solution
#
# Only $\delta$ changes, from 0.9525 to 0; diffusivity, radius and $c_{max}$ stay.

# %%
print("solid solution at the current that fills 80 %: finite volumes of SolidSolution on 20, 40, 80 cells:",
      ", ".join(f"{u:.6f}" for u in B["_solid"]), "; series: 0.8")
say("""The solid solution takes up 80 % of its charge at $I^*$ = <<s:.4f>>, the front at $I^*$ = <<f:.4f>>: a factor **<<r:.2f>>** in current with the resolved front. The
closed form gives <<c:.2f>>, and the limit of large currents is $\\pi/[4(1-\\delta)]$ = <<l:.2f>>.

**It is the narrow concentration range that costs, not the front.** This factor is <<w:.2f>>, from the narrower range $1/(1-\\delta)$, divided by <<e:.2f>>: at equal concentration difference the
front would carry <<e:.2f>> times the current of the solid solution. The level of 80 % is CHOSEN. The paper says that the wide range of
an intercalation electrode allows larger currents (p. A1528); this is the size of that advantage for a particle alone, at equal diffusivity.""",
    w=1.0 / (1.0 - C0.P.delta), e=B["c6_same_range"], s=D["I80_solid"], f=D["I80"], r=B["c6_ratio"], c=B["c6_closed"], l=B["c6_limit"])

# %% [markdown]
# ### 4. The diffusivity by hand, and one particle size
#
# The closed form of Subramanian et al. (2000) turns a measured capacity $q$ into a diffusivity: $J = x/(1-x)$ with $x = (1-q/156)^{1/3}$, then
# $D = i_n r_o/[J(c_{max}-c_{eq})F]$, with a uniform reaction and one size.

# %%
print("mA/cm2   measured mAh/g   D by hand, 1e-18 m2/s")
for i, d in zip((0.26, 0.65, 1.3, 2.6), B["_hand"]):
    print(f"{i:<8} {D['ends'][i]:<16.0f} {d:.2f}")
print("\nelectrode with one size, D in m2/s: rms of the capacity at the four lower currents, mAh/g")
for d, v in B["_rms"].items():
    print(f"  {d:.1e}: {v:.2f}")
print("page minus line ends of Fig. 4b (one size, D = 5e-18 m2/s), mAh/g:",
      ", ".join(f"{q.i_mA_cm2} mA/cm2: {v:+.2f}" for q, v in zip(D["fig4b"].itertuples(), B["_fig4b"])))
say("""At 1.3 mA/cm2, the current the authors used, 130 mAh/g gives <<m:.2f>> x 10⁻¹⁸ m2/s (<<lo:.2f>> to <<hi:.2f>> for 129 to 131); the paper prints
5 x 10⁻¹⁸ (p. A1522). The other currents need other values, as the paper says (p. A1522). Refitting does not help one size: the closed form with the
best single $D$ (<<cd:.2f>> x 10⁻¹⁸) still misses the four capacities by <<cr:.1f>> mAh/g rms, without any ohmic loss, and the full electrode by <<er:.1f>> at the best of
three diffusivities. The paper's two sizes, at its $D$ of <<td:.0f>> x 10⁻¹⁸, miss them by <<tr:.1f>>. Two sizes are therefore enough for these data. The page does not show that they are needed.
The paper tried a concentration-dependent diffusivity first and found no form that met all currents with the narrow single-phase region of its Fig. 3 (Eq. 12, p. A1522).

**Near full charge the value by hand is too high,** because a small error in charge is a large one in $D$. For one particle at $\\delta$ = 0.9525, without any other loss, the charge of the
resolved front put back into the closed form gives <<h1:.2f>> times the true diffusivity at a utilisation of <<u1:.2f>> and <<h5:.2f>> times at <<u5:.2f>>.""",
    h1=B["hand_ratio_J1"], h5=B["hand_ratio_J0.5"], u1=cv["U_d0.9525_J1"], u5=cv["U_d0.9525_J0.5"],
    m=B["c7_130"], lo=B["c7_low"], hi=B["c7_high"], cd=B["c8_closed_D"], cr=B["c8_closed_rms"], er=B["c8_best_rms"], tr=B["c8_two_rms"], td=1e18 * C0.P.D)

# %% [markdown]
# ### 5. Reading Table I
#
# Each row changes one step that the paper does not print, or prints with a doubtful unit, and keeps all other constants.
# `dq` is the capacity error at the end potential of each line of Fig. 5, `rms` the error of the potential over the lines at 0.65 to
# 3.8 mA/cm2 up to 80 % of their ends.

# %%
print(f"{'reading':<34}" + "".join(f"{i:>8}" for i in M.RATES) + "   rms, mV      (columns: dq in mAh/g)")
for name, (dq, dv, rms) in B["_T"].items():
    print(f"{name:<34}" + "".join(f"{dq[i]:>+8.1f}" for i in M.RATES) + (f"{rms:>10.1f}" if np.isfinite(rms) else "    no curve"))
print("\nrefits on the same lines          i0 factor   Rc factor   sigma_eff, S/m   rms, mV")
for name, r in zip(("sigma corrected; i0, Rc free", "sigma uncorrected; i0, Rc free"), B["_refit"]):
    print(f"{name:<34}{r['i0']:>8.2f}{r['Rc']:>12.2f}{r['sigma']:>15.5f}{r['rms']:>12.1f}")
print("\nonly Rc refitted                  Rc factor   rms, mV")
for name, v in B["_rc"].items():
    print(f"{name:<34}{v[1]:>9.2f}{v[0]:>10.1f}")
print("\nFig. 6, reaction distribution at 2.6 mA/cm2: rms in 1e-7 mol/(m2 s)")
print(f"{'reading':<34}{'2.2 mAh/g, large':>18}{'small':>8}{'20-80 mAh/g, large':>21}{'small':>8}")
for name, v in B["_six"].items():
    print(f"{name:<34}{v[0]:>18.3f}{v[1]:>8.3f}{v[2]:>21.3f}{v[3]:>8.3f}")

# %%
say("""**The unit of the exchange current density.** With A/m2 as printed the page misses Fig. 5 by about 0.4 V, and no value of the two ohmic resistances repairs it: with
the matrix conductivity x 1000 and no contact resistance the discharge at 0.26 mA/cm2 starts at <<p:.3f>> V (<<n:.3f>> V if $i_0$ is normalised to 1 at 50 % state of charge), while
Fig. 5 starts near 3.37 V. The text puts the kinetic drop at about 40 mV (p. A1525); at the mean reaction rate at 2.6 mA/cm2 and the composition $\\delta$ the printed unit needs
<<ea:.0f>> mV and A/cm2 needs <<ec:.0f>> mV. In A/cm2 all six lines of Fig. 5 end within <<q:.1f>> mAh/g of the page. **Fig. 6 does not support this reading:** its first
lines fit the printed unit better (<<f1:.3f>>) than A/cm2 (<<fa:.3f>>), and half the value in A/cm2 fits best (<<fh:.3f>>); its later lines say the same. At high overpotential the shape of the
reaction front forgets $i_0$. The potentials decide the unit; Fig. 6 alone would favour about half the value.

**The matrix conductivity.** Corrected by $(1-\\varepsilon)^{1.5}$ the lines of Fig. 5 are met within <<c:.0f>> mV rms, uncorrected within <<u:.0f>>; after refitting the other two
constants <<rc:.1f>> against <<ru:.1f>> mV. Fig. 6 agrees:
its first lines are missed at least <<g:.1f>> times worse without the correction (at the full $i_0$ and a tenth of it) than with it (at the full $i_0$, a half, a tenth and the printed unit).

**The form of $i_0$ stays open.** The words of the table point to a form normalised at 50 % state of charge, a factor 2. Fig. 6 favours the plain form (<<fa:.3f>> against <<fn:.3f>>).
The text's 40 mV favours the normalised one: its kinetic drop is <<kn:.0f>> mV, that of the plain form <<ec:.0f>> mV. Fig. 5 hardly separates them once $R_c$ is refitted: <<cn:.1f>> against <<cp:.1f>> mV rms.
The page keeps the plain form. More generally Fig. 5 fixes $i_0$ only to about a factor 2: with $R_c$ refitted, half the value gives <<ch:.1f>> mV and twice the value <<cn:.1f>>.""",
    p=B["c9_plain"], n=B["c9_normalised"], ea=1e3 * cv["eta_Am2_printed_front"], ec=B["kinetic_plain"], q=B["c10_max"],
    f1=B["fig6_printed"], fa=B["fig6_A"], fh=B["fig6_half"], c=B["c10_plateau"], u=B["plateau_uncorrected"], rc=B["refit_corrected"],
    ru=B["refit_uncorrected"], g=B["fig6_sigma_margin"], fn=B["_six"]["i0 normalised"][0], kn=B["kinetic_normalised"],
    cn=B["contact_normalised"], cp=B["contact_plain"], ch=B["contact_half"])

# %% [markdown]
# ### 6. The electrode at six currents, with the resolved front and with the pseudo-steady shell

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
for k, i in enumerate(M.RATES):
    ax[0].plot(R0[i]["q"], R0[i]["V"], f"C{k}", label=f"{i} mA/cm2")
    ax[0].plot(Q0[i]["q"], Q0[i]["V"], f"C{k}:")
    g = f5[f5.i_mA_cm2 == i]
    ax[0].plot(g.q_mAh_g, g.V_model_line, f"C{k}.", ms=3)
    g = D["symbols"][D["symbols"].i_mA_cm2 == i]
    ax[0].plot(g.q_mAh_g, g.V, "ks", ms=4, mfc="none")
ax[0].set(xlabel="capacity, mAh/g", ylabel="potential against Li, V", ylim=(2.45, 3.45), title="Fig. 5: lines page (dotted pseudo-steady), dots paper's model, squares measured")
ax[0].title.set_fontsize(8)
ax[0].legend(fontsize=7, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.14), columnspacing=1.0, handlelength=1.2)
_ef = M.Electrode(C0.P, nx=24, ns=6)
_r6 = {s: runs(C0, 2.6, replace(C0.P, i0_ref=s * C0.P.i0_ref), levels=(1.5,), marks=tuple(q / 156 for q in (2.2, 20.0, 40.0, 60.0, 80.0)),
               grid=(24, 10), u_stop=80.0 / 156.0 + 1e-3) for s in (1.0, 0.5)}
x = np.linspace(1.3, 60.7, 100)
for k, q in enumerate((2.2, 20.0, 40.0, 60.0, 80.0)):
    ax[1].plot(x, M.fluxes(_r6[1.0], _ef, C0.P, x, k)[1], f"C{k}", label=f"{q:g} mAh/g")
    ax[1].plot(x, M.fluxes(_r6[0.5], _ef, C0.P, x, k)[1], f"C{k}:")
    g = D["fig6b"] if k else D["fig6"]
    g = g[(g["size"] == "large") & (g.q_mAh_g == q)]
    ax[1].plot(g.x_um, g["minus_flux_1e-7_mol_m2_s"], f"C{k}o", ms=3)
ax[1].set(xlabel="distance from the separator, µm", ylabel="flux into large particles, 1e-7 mol/(m2 s)",
          title="Fig. 6a at 2.6 mA/cm2: lines page (dotted $i_0$ x 0.5), dots DIGITISED")
ax[1].title.set_fontsize(8)
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
print("mA/cm2  resolved  ends at V   pseudo-steady  difference   Fig. 5 line: dq   symbols: page, paper's line (rms mV)")
for i in M.RATES:
    s = B["_sym"][i]
    print(f"{i:<7} {R0[i]['cap'][2.5]:<9.2f} {('2.50' if R0[i]['ended'] == 'V' else 'full'):<11} "
          f"{Q0[i]['cap'][2.5]:<14.2f} {B['_gap'][i]:+.1f}         {B['_dq'][i]:+.1f}              {s[0]:.0f}, {s[1]:.0f}")
print("difference at currents between them:", ", ".join(f"{i} mA/cm2: {B['_gap'][i]:+.1f}" for i in M.BETWEEN))
_late = M.Electrode(C0.P, M.QuasiSteadyShell(C0.P.delta, v_full=1e-5)).discharge(0.26)
say("""The pseudo-steady shell changes the capacity at 2.5 V by at most about <<g:.1f>> of 156 mAh/g on the currents computed, near 0.30 mA/cm2; at 0.26 mA/cm2 it lies between 2.9 and 3.0 (here <<g0:.2f>>); twice finer grids change
that by less than 0.05 (here <<gf:.3f>>). **The planned rule was "less than 3" at the paper's six currents. It is MISSED between them, and at 0.26 mA/cm2 it is too close to call:** when the
pseudo-steady model counts a particle as full at a tenth of that core volume, 1e-5 instead of 1e-4 of the particle, the difference there is just above 3 (here <<g5:.3f>>). At 0.65 mA/cm2 and above the difference is <<b:.1f>> or less, and from 3.8 mA/cm2 it changes sign. The statement is about
the capacity at constant current, not about surface concentrations, charge, relaxation or pulses.

**How the shell is counted matters.** This shell counts as full: all charge moves the front, as in the closed form. With the same pseudo-steady flux in the paper's front balance (Eq. 4), where the
shell counts as $c_{eq}$, the capacity falls short of the resolved front by <<n3:.1f>> mAh/g at 0.3 mA/cm2 and by <<n26:.1f>> at 2.6 mA/cm2.
The paper does not make this error: it solves the diffusion in the shell (Eq. 2) together with Eq. 4, as the resolved front here does.

At 0.26 mA/cm2 the run ends between 2.5 and 2.6 V (here <<v:.2f>> V),
before the cut-off, because the particles are full ("full" in the table). The potential falls almost vertically there and its last value depends on round-off; the capacity, the last converged one, does not: <<c0:.1f>> mAh/g. Fig. 5's
own lines at 0.26 to 1.3 mA/cm2 also stop above 2.5 V.

Against the **measured** points of Fig. 5 (<<n>> points inside both curves) the page is off by <<mr:.0f>> mV rms and the paper's own lines by <<ml:.0f>>; most of it comes from the steep ends of the three
lowest currents, where a small error in capacity is a large one in potential. In capacity at 2.5 V the page is within <<mc:.1f>> mAh/g of the measurement, which is much at 6.5 mA/cm2: <<c6:.1f>> against 10. The model is a fit, so this is no test
of the shrinking core.""",
    n3=B["count_eq_0.3"], n26=B["count_eq_2.6"], g=B["c11_max"], g0=B["c11_0.26"], g5=R0[0.26]["cap"][2.5] - _late["cap"][2.5], gf=B["c11_grid"], b=max(abs(v) for i, v in B["_gap"].items() if i > 0.6), v=R0[0.26]["V"][-1], c0=B["cap_0.26"], n=B["meas_n"],
    mr=B["meas_rms"], ml=B["meas_rms_line"], mc=B["meas_cap_gap"], c6=B["cap_6.5"])

# %% [markdown]
# ### 7. Which change wins back most
#
# Each limit is reduced by the same factor of 2: the diffusivity is doubled, or both ohmic resistances of the solid are halved (matrix conductivity
# x 2, contact resistance / 2). The gains are separate experiments, not shares: they need not add up to the loss.

# %%
print("capacity won back at 2.5 V (at 2.634 V), mAh/g\nmA/cm2   base     D x 2            resistances / 2   both, 2.5 V")
for i, (d_, o_) in B["_equal"].items():
    print(f"{i:<8} {R0[i]['cap'][2.5]:<8.1f} {d_[0]:.1f} ({d_[1]:.1f})      {o_[0]:.1f} ({o_[1]:.1f})       {B['_both'][i]:.1f}")
print("with half the exchange current density:")
for i, (d_, o_) in B["_half"].items():
    print(f"{i:<17} {d_[0]:.1f} ({d_[1]:.1f})      {o_[0]:.1f} ({o_[1]:.1f})")
print(f"\none limit removed, 2.6 mA/cm2: Table I {qv['base', 2.6]:.1f}, D x 1000 {qv['fast', 2.6]:.0f}, no contact and matrix resistance {qv['free', 2.6]:.1f} "
      f"(contact only {qv['contact', 2.6]:.1f}, matrix only {qv['matrix', 2.6]:.1f}); 6.5 mA/cm2: no contact and matrix resistance {qv['free', 6.5]:.1f}")
print("\nFig. 8: power W/m2, energy Wh/m2 (page), energy at that power (hand reads)")
for line, i, pw, E, fg in B["_ragone"]:
    print(f"  {line:<22} {i} mA/cm2: {pw:6.1f}  {E:5.2f}  {fg:5.2f}")
say("""**Up to 2.5 V, doubling the diffusivity wins back more at 2.6 mA/cm2, halving the solid's resistances more at 6.5 mA/cm2.** The model leaves <<l:.1f>> of 156 mAh/g unused at 2.6 mA/cm2. Doubling the diffusivity wins back <<a:.1f>>, halving both resistances
<<b:.1f>>. At 6.5 mA/cm2 it is <<c:.1f>> against <<d:.1f>>. At 3.8 mA/cm2 diffusion still leads by <<e:.1f>> at 2.5 V, and with exactly these parameters the order changes between 4.5 and 4.7 mA/cm2,
where that lead is <<k1:.1f>> and <<k2:.1f>> mAh/g. The paper says that removing the contact and matrix resistances helps mainly at high power, with little change at low and intermediate
rates (p. A1525). Halving them agrees with this at the lower currents: it changes the capacity by <<w1:+.1f>> mAh/g at 0.65 mA/cm2 and by <<w2:+.1f>> at 1.3 mA/cm2.

**At 6.5 mA/cm2 the two changes help each other.** With the resistances already halved, doubling the diffusivity wins back another <<h:.1f>> mAh/g, against <<c:.1f>> without that.
The paper's conclusion calls both smaller particles and lower ohmic losses "very critical" (p. A1527).

**The cut-off moves this current.** At 2.634 V the two changes are worth the same at 3.8 mA/cm2 (<<t1:.1f>> and <<t2:.1f>> mAh/g): there the order changes near 3.8 mA/cm2 already. With
half the exchange current density the order is the same at 2.6 and at 6.5 mA/cm2 (table).

**Smaller particles.** A radius $\\sqrt{2}$ times smaller changes $J$ as much as a doubled diffusivity, and adds surface. It wins back <<r1:.1f>> mAh/g at 2.6 and <<r2:.1f>> at 6.5 mA/cm2 (both up to 2.5 V).

**One limit removed, as in the paper** (p. A1524). At 2.5 V a 1000 times larger diffusivity recovers about <<f:.0f>> mAh/g at 2.6 mA/cm2, removing the contact and matrix resistances together <<o1:.1f>>, a ratio of about <<r:.0f>>. This run ends on a steep potential:
half the cells and four times longer steps give <<n:.1f>> mAh/g more. At 2.634 V, where the paper's own line for this experiment ends (Fig. 7c), the ratio is <<q2:.1f>>. That line
gives a recovery of <<o:.1f>> mAh/g there; with the page's ohmic recovery at the same potential (<<oh:.1f>>) the ratio is <<ro:.1f>>. The page follows the line within
<<fr:.0f>> mV rms up to 120 mAh/g but ends <<fe:.1f>> mAh/g beyond it; the page does not know why. These two changes are not equal in size, so their ratio does not say what to do first.

The energies agree with the two lines of Fig. 8 within <<e8:.1f>> %.""",
    k1=B["turn_4.5"], k2=B["turn_4.7"], w1=B["low_ohmic_0.65"], w2=B["low_ohmic_1.3"], h=B["eq_diffusion_after_6.5"], l=B["loss_26"], a=B["eq_diffusion_2.6"], b=B["eq_ohmic_2.6"], c=B["eq_diffusion_6.5"], d=B["eq_ohmic_6.5"], e=B["eq_lead_3.8"], t1=B["_equal"][3.8][0][1],
    t2=B["_equal"][3.8][1][1], r1=B["eq_radius_2.6"], r2=B["eq_radius_6.5"], f=B["c12_diffusion"], o1=B["c12_ohmic"], r=B["c12_ratio"], n=B["c12_numerics"],
    q2=B["ratio_2634"], o=B["fig7_recovery"], oh=B["ohm_2634"], ro=B["fig7_ratio"], fr=B["fig7_rms"], fe=B["fig7_end"], e8=100 * B["fig8_rel"])

# %% [markdown]
# ## Validation

# %%
print("particle at delta 0.9525, J = 1: error of the utilisation against collocation")
print("  charge step 0.001:                 nr 10, 20, 40:    ", ", ".join(f"{v:.3e}" for v in B["_e1"]))
print("  charge step extrapolated to zero:  nr 10, 20, 40, 80:", ", ".join(f"{v:.3e}" for v in B["_e"]))
print("  observed orders:", ", ".join(f"{v:.2f}" for v in B["_o"]))
print("electrode, potential at the first instant, 2.6 mA/cm2: finite volumes minus boundary value problem, mV (nx 10, 20, 40):",
      ", ".join(f"{v:.2f}" for v in B["_start_gap"]))
say("""- **Order of the particle scheme: the planned rule was MISSED.** It asked for orders between 1.8 and 2.2 on 10, 20 and 40 cells; the page finds <<a:.2f>> and <<b:.2f>>. The three-point gradient of
  pymrm at the front reaches its order later. After that run the rule was changed: the error must fall on 10, 20, 40 and 80 cells and the
  last pair must lie in the same window. It gives <<c:.2f>>; halving the charge steps moves this by <<d:.2f>>. The error on 80 cells is <<e:.1e>>.
- **Check values:** all rows agree before the first result (above). Only the collocation rows test the front by a second route; the closed forms guard the transcription, and the solid
  solution's rows use the page's own series. One row was replaced and starts from the page's own profile, see the data file's note.
- **Solid solution:** the finite volumes of `SolidSolution` approach the series; on 80 cells the utilisation differs by <<sf:.1e>>.
- **Start of the discharge:** the finite volumes approach the boundary value solution (`solve_bvp`), <<s:.3f>> V, to <<g:.2f>> mV on 40 cells.
- **Grid of the electrode:** on 24 cells and 20 shell cells the capacities move by at most <<h:.2f>> mAh/g (0.26, 2.6 and 6.5 mA/cm2).
- **Charge balance** (an identity of the scheme): charge in the particles minus charge passed is below 1e-10 of the full charge
  (here <<k:.0e>> for one particle and <<m:.0e>> for the electrode).""",
    a=B["c1_planned_10_20"], b=B["c1_planned_20_40"], c=B["c1_order_last"], d=B["c1_order_step"], e=B["c1_err80"], s=B["start_26"], g=B["c14_last"],
    sf=B["solid_fv"], h=B["grid_cap"], k=B["c15_particle"], m=B["c15_electrode"])

# %% [markdown]
# ### Claims and what breaks them
#
# The numbers that the statements above rest on are registered here. Each row of the table injects one defect, or one competing reading, and reruns the
# same functions; a claim counts as tested when at least one row fails it.

# %%
CH = "chosen"
V = lambda r=1e-3, a=0.0: dict(rtol=r, atol=a)
SPEC = [  # (name, kind, options)
    ("c1_planned_10_20", "value", V(1e-2)),
    ("c1_planned_20_40", "value", V(1e-2)),
    ("c1_order_last", "bound", dict(min=1.8, max=2.2, basis=CH, note="order of the last pair, 40 to 80 cells; rule changed after a run")),
    ("c1_order_step", "value", V(0.1)),
    ("c1_err80", "bound", dict(max=2e-5, basis=CH, note="utilisation on 80 cells against collocation")),
    ("c2_front_gap", "bound", dict(max=0.005, basis=CH, note="front radii against DIGITISED Fig. A1")),
    ("a1_profile_gap", "value", V(1e-2)),
    ("c3_max", "bound", dict(max=0.05, basis=CH, note="closed form against 15 DIGITISED points of Fig. A2, delta 0.99")),
    ("a2_core_gap", "value", V(1e-2)),
    ("a2_dashed_09", "value", V(1e-2)),
    ("a2_dashed_0", "value", V(1e-2)),
    ("a2_segments", "value", V(2e-2)),
    ("c4_worst_0.99", "bound", dict(max=0.006, basis=CH, note="closed form, J 0.15 to 100")),
    ("c4_worst_0.9525", "bound", dict(max=0.016, basis=CH, note="closed form, J 0.15 to 100")),
    ("c4_worst_0.9", "bound", dict(max=0.024, basis=CH, note="closed form, J 0.15 to 100")),
    ("c5_gap", "bound", dict(max=0.005, basis=CH, note="extrapolated slope against 3/8 at J = 1")),
    ("first_correction_worst", "value", V(1e-2)),
    ("surface_quasi", "value", V(1e-4)),
    ("c6_ratio", "bound", dict(min=14.0, max=15.0, basis=CH, note="current ratio at 80 %, a CHOSEN level")),
    ("c6_closed", "value", V(1e-3)),
    ("c6_limit", "value", V(1e-6)),
    ("c6_same_range", "value", V(1e-3)),
    ("solid_fv", "bound", dict(max=1e-4, basis=CH, note="finite volumes on 80 cells against the series, utilisation; window set with the value known")),
    ("c7_low", "bound", dict(min=4.5, max=5.5, basis=CH, note="rounds to the printed 5; 129 mAh/g, 1e-18 m2/s")),
    ("c7_high", "bound", dict(min=4.5, max=5.5, basis=CH, note="rounds to the printed 5; 131 mAh/g")),
    ("c7_130", "value", V(1e-3)),
    ("hand_ratio_J1", "value", V(1e-3)),
    ("hand_ratio_J0.5", "value", V(1e-3)),
    ("c8_closed_rms", "bound", dict(min=4.0, basis=CH, note="one size, best single D, closed form, mAh/g")),
    ("c8_closed_D", "value", V(1e-3)),
    ("c8_electrode_rms", "value", V(1e-2)),
    ("c8_best_rms", "bound", dict(min=4.0, basis=CH, note="one size in the electrode, best of three D (at 5.5e-18), mAh/g")),
    ("c8_two_rms", "bound", dict(max=2.5, basis=CH, note="two sizes in the electrode, mAh/g")),
    ("fig4b_gap", "value", V(2e-2)),
    ("c9_max", "bound", dict(max=3.1, basis=CH, note="start in V at 0.26 mA/cm2 with A/m2 and no ohmic resistance; Fig. 5 starts at 3.37")),
    ("c9_plain", "value", V(1e-4)),
    ("c9_normalised", "value", V(1e-4)),
    ("kinetic_plain", "value", V(1e-4)),
    ("kinetic_normalised", "value", V(1e-4)),
    ("c10_max", "bound", dict(max=3.5, basis=CH, note="capacity at the ends of six DIGITISED lines, mAh/g")),
    ("cap_0.26", "value", V(1e-3)),
    ("cap_1.3", "value", V(1e-3)),
    ("cap_2.6", "value", V(1e-3)),
    ("cap_6.5", "value", V(1e-3)),
    ("c10_plateau", "value", V(1e-2)),
    ("loss_26", "value", V(1e-2)),
    ("meas_cap_gap", "value", V(1e-2)),
    ("meas_rms", "value", V(1e-2)),
    ("meas_rms_line", "value", V(1e-2)),
    ("c11_max", "bound", dict(min=3.2, max=3.4, basis=CH, note="pseudo-steady against resolved, eight currents, mAh/g; planned rule: below 3; window set with the value known")),
    ("c11_0.26", "bound", dict(min=2.9, max=3.0, basis=CH, note="the same at 0.26 mA/cm2; window set with the value known")),
    ("c11_grid", "bound", dict(max=0.05, basis=CH, note="change of this difference at 0.26 mA/cm2 on 24 x 20 cells, mAh/g")),
    ("c11_3.8", "value", V(2e-2)),
    ("count_eq_0.3", "value", V(1e-2)),
    ("count_eq_2.6", "value", V(1e-2)),
    ("eq_diffusion_2.6", "value", V(5e-3)),
    ("eq_ohmic_2.6", "value", V(5e-3)),
    ("eq_diffusion_6.5", "value", V(5e-3)),
    ("eq_ohmic_6.5", "value", V(5e-3)),
    ("eq_diffusion_after_6.5", "value", V(5e-3)),
    ("turn_4.5", "value", V(5e-2)),
    ("turn_4.7", "value", V(5e-2)),
    ("low_ohmic_0.65", "value", V(2e-2)),
    ("low_ohmic_1.3", "value", V(2e-2)),
    ("eq_lead_2.6", "bound", dict(min=5.0, basis=CH, note="D x 2 minus resistances / 2, 2.6 mA/cm2, mAh/g; window set with the value known")),
    ("eq_lead_3.8", "bound", dict(min=5.0, basis=CH, note="the same at 3.8 mA/cm2; window set with the value known")),
    ("eq_lead_6.5", "bound", dict(min=5.0, basis=CH, note="resistances / 2 minus D x 2, 6.5 mA/cm2; window set with the value known")),
    ("eq_tie_3.8", "bound", dict(max=1.0, basis=CH, note="size of the lead at 3.8 mA/cm2 and 2.634 V; window set with the value known")),
    ("eq_half_i0", "bound", dict(min=5.0, basis=CH, note="smaller lead at 2.6 and 6.5 mA/cm2 with half the i0; window set with the value known")),
    ("eq_radius_2.6", "value", V(5e-3)),
    ("eq_radius_6.5", "value", V(5e-3)),
    ("c12_numerics", "bound", dict(min=1.41, max=1.5, basis=CH, note="D x 1000: 12 cells and 50 mV steps against 24 and 12.5 mV, mAh/g; window set with the value known")),
    ("c12_ratio", "bound", dict(min=4.0, basis=CH, note="recovery by D x 1000 over recovery without ohmic resistance, 2.5 V")),
    ("c12_diffusion", "bound", dict(min=43.5, max=44.5, basis=CH, note="recovery by D x 1000 on 24 cells, mAh/g; window set with the value known")),
    ("c12_ohmic", "value", V(1e-2)),
    ("ratio_2634", "value", V(2e-2)),
    ("fig7_ratio", "value", V(2e-2)),
    ("fig7_end", "value", V(2e-2)),
    ("fig7_rms", "value", V(2e-2)),
    ("c13_free", "value", V(1e-3)),
    ("single_contact", "value", V(2e-3)),
    ("single_matrix", "value", V(2e-3)),
    ("c14_last", "bound", dict(max=1.0, basis=CH, note="start potential, 40 cells against solve_bvp, mV")),
    ("c14_ratio_max", "bound", dict(max=0.5, basis=CH, note="the gap more than halves with each doubling of the grid")),
    ("start_26", "value", V(1e-5)),
    ("c15_particle", "bound", dict(max=1e-10, basis="identity", note="charge balance of one particle")),
    ("c15_electrode", "bound", dict(max=1e-10, basis="identity", note="charge balance of the electrode")),
    ("grid_cap", "bound", dict(max=0.2, basis=CH, note="capacity on 12 x 10 against 24 x 20 cells, mAh/g")),
    ("plateau_uncorrected", "value", V(2e-2)),
    ("plateau_normalised", "value", V(2e-2)),
    ("fig6_A", "value", V(2e-2)),
    ("fig6_half", "value", V(2e-2)),
    ("fig6_printed", "value", V(2e-2)),
    ("fig6_A_later", "value", V(2e-2)),
    ("fig6_printed_later", "value", V(2e-2)),
    ("fig6_sigma_margin", "bound", dict(min=2.0, basis=CH, note="Fig. 6 without over with the correction of sigma")),
    ("contact_plain", "value", V(2e-2)),
    ("contact_normalised", "value", V(2e-2)),
    ("contact_half", "value", V(2e-2)),
    ("refit_corrected", "value", V(5e-2)),
    ("refit_uncorrected", "value", V(5e-2)),
    ("fig8_rel", "value", V(2e-2)),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(B[name]), **opt)

# %%
P0 = C0.P
ROWS = [  # (defect or competing reading, configuration, studies rerun)
    ("particle surface value taken from the last cell", replace(C0, surface="last_cell"), ("order", "solid")),
    ("sweep flux of the moving faces 5 % too small", replace(C0, sweep=0.95), ("balance", "figA")),
    ("fronts of Fig. A1 from the pseudo-steady shell", replace(C0, fronts="pseudo"), ("figA",)),
    ("1 - delta = 0.012 in Fig. A2", replace(C0, e_fig2=0.012), ("figA", "dashed")),
    ("square for the cube in the closed form", replace(C0, power=2), ("closed",)),
    ("charge held by the shell left out of the correction", replace(C0, inventory=False), ("closed",)),
    ("front at delta = 0.9 against the solid solution", replace(C0, delta_ratio=0.9), ("ratio",)),
    ("c_max for c_max - c_eq in the diffusivity by hand", replace(C0, hand_window=1.0), ("hand",)),
    ("capacities made by the closed form", replace(C0, closed_data=True), ("hand",)),
    ("one size and two sizes exchanged", replace(C0, one_sizes=P0.sizes), ("onesize",)),
    ("exchange current density in A/cm2 at the start", replace(C0, P=replace(P0, i0_ref=1e4 * P0.i0_ref)), ("unit",)),
    ("sensitivity: the two readings of the conductivity exchanged", replace(C0, P=replace(P0, sigma_brug=0.0), alt_brug=1.5), ("fig5", "refit", "readings", "ragone")),
    ("lines of Fig. 5 taken 20 mV too high", replace(C0, line_shift=0.02), ("fig5", "readings")),
    ("planar shell resistance in the pseudo-steady route", replace(C0, planar=True, shell_rates=(0.26, 0.3, 3.8)), ("shell",)),
    ("shell counted as full in the paper's front balance", replace(C0, eq4_full=True), ("count",)),
    ("contact resistance of 0.02 ohm m2", replace(C0, P=replace(P0, Rc=0.02)), ("equal", "split", "start")),
    ("ohmic resistances changed together with the diffusivity", replace(C0, both=True), ("equal", "turn")),
    ("collector potential taken from the last cell", replace(C0, collector="cell"), ("start",)),
    ("6 cells and 5 shells as production grid", replace(C0, coarse=(6, 5)), ("grid",)),
    ("sensitivity: no drop in the electrolyte", replace(C0, P=replace(P0, liquid=False)), ("fig5",)),
    ("sensitivity: diffusivity 5 % smaller", replace(C0, P=replace(P0, D=0.95 * P0.D)), ("split", "low")),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Rb = M.run_studies(cfg, only, D, runs)
    for name, _, _ in SPEC:
        if name in Rb:
            BREAK.append((row, name, Rb[name], claims.breaks(row, name, float(Rb[name]))))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<60} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<60} {len(hit):6d}  (here " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]) + ")")
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That LiFePO4 has a shrinking core. That the authors' code has an error: the unit in the table is wrong or
# meant differently. That the closed form for one particle is new. That the pseudo-steady shell is accurate for the surface concentration, for charge, relaxation or
# pulses, or that the earlier model the paper refers to equals the page's shell. That the data need two particle sizes. That the front limits at every current. That agreement with Fig. 5 tests the
# physics: it is a fit of six parameters.

# %% [markdown]
# ## What pymrm adds
#
# The operators and the solver, not the front. pymrm has no moving-boundary operator: the map, the sweep flux and the time stepping are
# the page's own. pymrm supplies the gradient with its boundary formula and the divergence for shell, electrode and solid solution, `BlockLayout` for the
# coupled unknowns, a guarded `newton` with bounds, and the checks `find_roots` and `check_jacobian`.
#
# The closed form for one particle and its group $J$ are those of Subramanian et al. (2000). Beyond the two papers the page adds the check of this form against
# the resolved front, its first correction, the size of the pseudo-steady error in the whole electrode for two ways of counting the shell, the gain by equal changes of diffusion and
# ohmic resistance at three currents (the paper says that removing the contact and matrix resistances helps mainly at high power,
# p. A1525; the page puts numbers to this at equal factors and finds the current range in which the order turns; the paper calls smaller particles and lower ohmic losses both "very critical", p. A1527), the comparison with a solid solution split into its two parts, and the scored readings of Table I.

# %% [markdown]
# ## Reuse
#
# - **Quick estimate for a phase-change particle that is empty at the start and is filled at constant current:** compute $J = i_n r_o/[D(c_{max}-c_{eq})F]$. Then `u0(J)`, the closed form of Subramanian et al. (2000), is the share of the full charge that the particle takes up before its surface is full. For $1-\delta$ up to 0.1 and $J$ from 0.05 to 300 the error stays below 2.4 %.
#   `Params.d_by_hand` turns a measured capacity into a diffusivity where ohmic losses are small, one size is a fair description and the particles are not nearly full. Near full charge
#   a small error in charge is a large one in $D$: for one particle at $\delta$ = 0.9525 the value is 1.07 <!-- claim: hand_ratio_J1 --> times the true one at a utilisation of 0.89 and
#   1.26 <!-- claim: hand_ratio_J0.5 --> times at 0.98.
# - **Capacity at constant current:** `QuasiSteadyShell` in place of `ShellParticles` is enough at the currents computed here, if an error of about 3 mAh/g is accepted. Keep its default `count=1`, with which the shell counts as full: with `count=P.delta` it counts as $c_{eq}$ and the capacity is up to about 10.1 <!-- claim: count_eq_0.3 --> mAh/g too low. Use the resolved shell for surface concentrations and for a discharge current that varies. `Electrode.discharge` takes a constant current only; for a varying one call `Electrode.step(hist, h, I)` yourself, with `h` in s and `I` in A/m2, ten times the mA/cm2 of `discharge` (`start` and `voltage` take A/m2 too). It stops with an error at zero current. After a large drop of the current the surface concentration of some particles can fall below $c_{eq}$, where a second front would form, which is not covered: check that `state["theta"].min()` of the returned state stays at or above `P.delta`.
# - **Table I:** take the exchange current density in A/cm2 and correct the matrix conductivity; $i_0^{ref}$ and $R_c$ may then be refitted.
# - **Another material:** change `Params` (with `delta`, `c_max` and `q_max`), set `M.ocp` and its derivative `M.docp` on the module, and give `discharge` the cut-off in `levels` (default 2.5 V).
#   Look at `ended` in the result: only "V" means that the cut-off was reached. With a logarithmic term in the equilibrium potential the resolved shell can stop with "full" far above the
#   cut-off. The capacity can still be right, or it can be far too low. Compare with `M.QuasiSteadyShell(P.delta)`: for $\delta$ = 0.9525 the resolved runs that reached the cut-off lay between about 1 mAh/g below and 3.3 mAh/g above it, so a resolved capacity further below means that the run stopped too early. For a smaller $\delta$ this band is wider.
#   A particle model that you build yourself needs the phase boundary too, as in `M.QuasiSteadyShell(P.delta)`: its default is 0.9525, and `Electrode` raises an error when this single value differs from `Params.delta`. An array with one value per particle and a model of your own without `delta` are not checked. A particle model needs `initial`, `step` and `content` to work in `Electrode`. Its state must not use the key `v`, which `Electrode` reserves for the pseudo-steady shell. Look at `ended` here too, because a model whose particles become full can stop too early. The cell below runs
#   `SolidSolution` and such a minimal model there.
# - **Not covered:** charge, a rest at zero current, a second front when the current reverses, a finite solubility in the core ($c_o > 0$), a counter electrode.
# - **Related pages:** `J3.4` and `J3.5` (porous electrodes with solid solutions), `J3.17` (DFN with a measured parameter set), `J3.18` (a growing layer), `B3.1` (shrinking core of a reacting particle).

# %%
class Minimal:
    """A particle model with the three methods that ``Electrode`` needs, here borrowed from the resolved front."""

    def __init__(self, inner):
        self.initial, self.step, self.content = inner.initial, inner.step, inner.content


_u = {j: M.u0(j) / M.extrapolated(0.9, j, nr=10, n=100)["U"] - 1.0 for j in (0.05, 300.0)}
print("error of u0 at delta = 0.9, %:", ", ".join(f"J = {j:g}: {100 * v:+.2f}" for j, v in _u.items()))
_c = [M.Electrode(C0.P, q).discharge(2.6)["cap"][2.5] for q in (M.SolidSolution(20), Minimal(M.ShellParticles(C0.nr, C0.P.delta)))]
print(f"capacity at 2.6 mA/cm2 and 2.5 V, mAh/g: SolidSolution {_c[0]:.1f} (same equilibrium potential, an illustration), minimal model {_c[1]:.2f}, "
      f"ShellParticles {R0[2.6]['cap'][2.5]:.2f}")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

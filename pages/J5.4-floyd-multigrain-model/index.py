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
# title: "Floyd, Choi, Taylor and Ray (1986): the multigrain model and what growth does to its diffusion resistances"
# description: "Diffusion in a growing polyolefin particle on two scales: the paper's criteria and regime maps tested against its own equations and Table I, and a particle whose shells grow at their own rates: when strongly diffusion-limited it loses rate for some seconds, then growth raises the rate."
# categories: [sec:J, struct:S8, struct:S12, struct:S3, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Floyd, Choi, Taylor and Ray (1986): the multigrain model and what growth does to its diffusion resistances
#
# **Catalog ID:** `J5.4` · **Structures:** `S8`, `S12`, `S3` · **Tier:** T1
#
# Polyethylene and polypropylene are made on porous catalyst grains that swell with the polymer formed inside
# them, and the monomer has to diffuse in through the pores. Floyd and co-workers (1986) conclude that this
# resistance falls as the particle grows (p. 2958). **In this page's growth model, where every layer of the
# grain swells at its own local rate, a strongly diffusion-limited grain first does the opposite: the outer
# layers swell fastest and lengthen the way in, so the rate falls for some seconds, until the diameter has about
# doubled; from then on growth raises the rate, as the paper says.** In the example, a 60 µm grain in propylene
# slurry with the slowest pore diffusion of the paper's Table I, the rate falls by 30 % and is back after
# about 2 minutes; a grain that starts three times as fast loses 69 % and is back after 50 minutes. That
# layers grow at their own rates is the idea of the multigrain model, which the paper credits to Yermakov and
# co-workers (1970); the growth equations were derived for this page, and no measurement is used.
#
# Both examples keep the monomer stored in the pores and a stagnant external film. The loss has conditions. For the
# first grain it is gone above a pore diffusivity of 4 to 5e-6 cm²/s, so at the upper end of Table I (1e-5) it
# shows practically none, and it is gone when the diffusivity of a layer rises about as the square root of the
# volume of that layer or faster. It is 20 % instead of 30 % if the site concentration counts per litre of
# crystallite instead of per litre of porous particle, and a product more porous than the catalyst can remove it.
# The examples are for 4 mol/L of propylene. With the flow that replaces consumed monomer (an estimate), the first
# grain loses nothing above about 9 mol/L; without that flow it still loses 27 % there. Pure liquid propylene has 10.9.
# With one growth factor for the whole particle, as in Eq. 31, and no micro resistance, the rate rises from the
# start. The table in "The growing particle" gives the loss for each set of terms, and the limits are computed there.
#
# In the model monomer diffuses through the pores of the whole particle (macro level) and then through the polymer
# shell round each catalyst fragment (micro level). The page also tests the paper's criteria and regime maps for both
# levels against its own equations and Table I.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.8"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J5.4-floyd-multigrain-model"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, compute_boundary_values, BlockLayout, NumJac,
# newton and the checks; scipy: the time integrators and the closed-form quadratures.
import re
import time

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v`` or from ``B``."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name] if name in v else B[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Industrial catalysts turn one gram of solid into kilograms of polymer. If monomer cannot reach the sites, or
# heat cannot leave them, rate and product quality suffer. The paper asks when that happens: "it may be
# concluded that under most conditions normally encountered in industry or the laboratory, *intraparticle
# temperature* gradients should be negligible" (p. 2957), with exceptions "for large highly active catalyst
# particles early in the lifetime of the polymer particles in gas phase reactors" (p. 2957). On growth it
# writes: "As the polymer particle grows, this macroparticle diffusion resistance will be reduced, contrary to
# some suggestions in the literature which ascribe the catalyst rate decay to an increase in the resistance to
# monomer transfer" (p. 2958). Diffusion control then shows as "an acceleration type rate behavior" (p. 2958).

# %% [markdown]
# ## The published model
#
# **Micro level (Eqs. 5 to 9, 23).** A crystallite of radius $r_c$ sits in a polymer shell of radius $R_s$.
# With $\alpha_s = r_c\sqrt{k_pC_*/D_s}$ and $\phi_g = R_s/r_c$, the quasi-steady effectiveness factor is
#
# $$\eta_s = \frac{1}{1 + a\,(1 - 1/\phi_g)}, \qquad a = \alpha_s^2/3 .$$
#
# **Macro level (Eqs. 1 to 4, 31, 38, 42).** Monomer diffuses in the pores with diffusivity $D_l$. The catalyst is
# diluted by one growth factor $\Phi_g = R_l/R_c$ for the whole particle, so
#
# $$\alpha_l^2 = \frac{R_c^2\,\eta_s k_pC_*}{D_l\,\Phi_g}, \qquad
#   \eta_l = \frac{3}{\alpha_l}\left[\frac{1}{\tanh\alpha_l} - \frac{1}{\alpha_l}\right].$$
#
# **Both (Eq. 40).** $R_{ob} = \eta_l\,\eta_s\,\eta_{eq}\,R_{kin}$. From an observed rate follows the observable
# $W = \alpha_l^2\eta_l = \rho_cR_{ob}R_c^2/(3.6\,M_S\,MW\,D_l\Phi_g)$ (Eq. 41 rearranged).
#
# **Temperature (Eqs. 21, 30, 32, 37).** The largest rise on either level is $(-\Delta H_p)D\,M/k_e$. Without
# concentration gradients the particle obeys the Frank-Kamenetskii equation with parameter $\delta$ (Eq. 32).
# With them, $\frac{1}{z^2}(z^2c')' = \alpha_l^2\,c\,\exp\frac{\theta}{1+\theta/\gamma}$ with
# $\theta = \beta\gamma(1-c)$ and $\beta = (-\Delta H_p)D_lM_S/(k_eT_S)$.
#
# **Growth: derived here.** That shells at different radii grow at different rates is the multigrain model itself:
# the paper says it was "originally suggested by Yermakov et al." (1970) and used in its authors' earlier work (Nagel
# et al. 1980, Taylor et al. 1983 and Taylor's thesis of 1983) and by Laurence and Chiovetta (p. 2936). Those texts were
# not read for this page; they may contain the balance below, and the initial loss. This paper announces "radial shell growth"
# (p. 2938) and draws shells, but prints no equation for it, no grid and no transient result, so the balance was
# derived for this page: polymer formed is polymer volume added where it forms; the porosity $\varepsilon$ is the same in catalyst and product; the shells stay spherical and
# conserve volume; the particle is isothermal. With $m$ the catalyst mass fraction inside a shell,
# $y = m^{1/3}$, $g$ the present over the original volume of a shell, $V = \int_0^m g\,dm$ and $\tau = k_gt$:
#
# $$\frac{\partial g}{\partial\tau} = \eta_s c, \qquad
#   \frac{1}{y^2}\frac{\partial}{\partial y}\left(y^2K\frac{\partial c}{\partial y}\right) = \alpha_0^2\,\eta_s c,
#   \qquad K = \frac{V^{4/3}}{y^4\,g}, \qquad \phi_g = g^{1/3},$$
#
# with $\alpha_0^2 = R_c^2k_pC_*/D_l$ and $k_g = k_pC_*M\,MW/[1000\rho_p(1-\varepsilon)]$. The rate over the
# kinetic rate is $E = \int_0^1\eta_sc\,dm$ and $\Phi_g^3 = V(1)$. $K$ is the surface stretch squared over the
# radial stretch of a shell. The two stretches differ, so this growth is not isotropic: a grown core makes the
# outer shells larger, which helps, and a grown shell is a longer path, which hurts. If all shells share one
# $g$, Eqs. 31 and 38 come back ("uniform growth" below).
#
# **Terms added one at a time, also derived here** (storage from Eq. 1, the film from Eq. 3a).
#
# - *Storage:* the pore fluid is at rest and new pores fill with it. The left side gets
#   $s\,\alpha_0^2[g\,\partial_\tau c - V_\tau c_y/(3y^2)]$ with $s = \kappa\varepsilon/(1-\varepsilon)$,
#   $\kappa = M\,MW/(1000\rho_p)$.
# - *Film (Eq. 3a):* $K\,c_y = Bi\,V(1)^{1/3}(1-c)$ at $y = 1$, with $Bi = k_sR_c/D_l$ at the start and a
#   constant Sherwood number.
# - *Monomer flow, an ESTIMATE:* liquid monomer that turns into polymer leaves room, so liquid is drawn in
#   through every face. The total inflow is $[\varepsilon + (1-\varepsilon)\rho_p/\rho_m]\,dV/d\tau$ and carries the
#   local concentration. It is present in the starting state too. Constant densities, the ideal volumes of
#   Table I and no convection in the film are assumed.
#
# | symbol | meaning | code |
# |---|---|---|
# | $\eta_s, \eta_l$ | effectiveness factors, Eqs. 23 and 42 | `eta_s`, `eta_l` |
# | $W$ | observable modulus | `observable` |
# | $\alpha_0^2, a$ | macro and micro modulus of the original particle | `a02`, `a` |
# | $E$ | rate over kinetic rate | `rate` |
# | $q$ | exponent in $D_l \propto g^q$ of a shell | `q` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed (Table I, p. 2941):** monomer concentration, temperature, heat of polymerisation, activation
# energy 10 kcal/mol, $k_e$, $\rho_p$, $\rho_m$, the ranges of $D_l$, $D_s$, $k_p$ and $C_*$, and $D_b$. The
# observed activities 400 and 4000 g/(g cat h) and the diameters 20, 60 and 100 µm are those of the captions.
#
# **Not printed:** the catalyst density $\rho_c$, which every map needs; the molar masses; whether the
# litre in $C_*$ ("mol sites/L cat", p. 2958) includes the pores of the catalyst; any
# value of the Sherwood number (p. 2959 defines it); any growth equation.
#
# **CHOSEN by the page:** $\rho_c$ = 2.0 g/cm³, inside the window that the drawn lines give below, with 1.83
# (Fig. 5) and 2.07 as its ends; molar masses 42.08 and 28.05 g/mol; no sorption resistance ($\eta_{eq} = 1$); the verdict lines at 2.5 K and
# 5 K (the 2 K line is the paper's, p. 2951). For growth: $\varepsilon$ = 0.4 ("0.4 or less", p. 2940), $C_*$ =
# 5e-3 mol/L inside the printed range and counted per litre of original porous particle (the reading of
# Eq. 31), a stagnant film ($Sh = 2$, so $Bi = D_b/D_l$), constant $k_pC_*$, and a start from the
# quasi-steady profile. All thresholds were set from a separate planning calculation before this page was run.
#
# The growing test particles also have no micro resistance ($a$ = 0), sites spread evenly over the catalyst, no
# deactivation, and a product as porous as the catalyst (Fig. 1 prints "constant porosity"). The last choice matters most:
# a more porous product raises $D_l$ and can remove the loss.
#
# Two activities occur. The **kinetic** activity is the rate with no resistance, set by $k_pC_*$; the
# **observed** activity, which the paper's captions give, includes every resistance and is smaller. The test
# particle, called A60, is propylene slurry at 343 K and 4 mol/L, 60 µm, $D_l$ = 1e-6 cm²/s and $k_pC_*$ = 13.2 1/s,
# a kinetic activity of 4000 g/(g cat h) at $\rho_c$ = 2.0. The particle called a60 has a tenth of that $k_pC_*$,
# a kinetic activity of 400.

# %%
S, PHI_M = M.storage_number(), M.monomer_fraction()
print("system    T K   M mol/L  gamma   largest rise K: micro   macro at both ends of D_l     beta at both ends")
for k, c in M.TABLE1.items():
    print(f"{k:6s} {c.T:6.0f} {c.M:7.1f} {c.gamma:8.3f} {c.max_rise(c.D_s[1]):19.4f} "
          f"{c.max_rise(c.D_l[0]):13.4f} {c.max_rise(c.D_l[1]):9.4f} {c.beta(c.D_l[0]):16.5f} {c.beta(c.D_l[1]):9.5f}")
print(f"A60: alpha_0^2 = {M.alpha02(60, 13.2, 1e-6):.4g}, k_g = {M.k_growth(13.2):.4f} 1/s, storage number s = {S:.4f}, "
      f"Bi = {M.TABLE1['PPs'].D_b / 1e-6:.0f}, monomer volume fraction {PHI_M:.4f}")

# %% [markdown]
# ## The data
#
# Figs. 4 to 12 were digitised (tier 4) from the page scans. **They are the paper's own model curves, not
# measurements:** they show which numbers the authors drew. The paper compares nothing with an experiment. The
# check values come from a separate script that shares no code with this page.

# %%
DATA = {f"fig{i}": load_data(f"floyd1986-fig{i}.csv", page=PAGE) for i in range(4, 13)}
for f in [f"floyd1986-fig{i}.csv" for i in range(4, 13)] + ["check_values.csv"]:
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items()}, "points per figure")

# %% [markdown]
# ## PyMRM implementation
#
# - **Growing particle** (`GrowingParticle`): the macro balance in $y$ with `construct_grad` and
#   `construct_div(nu=2)`, assembled once. The faces are $1-(1-u)^2$, fine at the surface. $1/g$ is the
#   conductance of a shell, so a face takes the mean of $g$. The boundary conditions are symmetry at the centre
#   and $c = c_s$ at the surface; `shapes_d` keeps $c_s$ an external value, 1 or the solution of the film
#   condition. `solve_ivp` marches the shells: DOP853 for the quasi-steady state, LSODA for the runs with
#   storage. The micro level needs no grid because Eq. 23 is exact for it.
# - **Both levels on grids** (`nested_effectiveness`): a frozen particle with a resolved polymer shell on every
#   macro cell, one sparse system laid out by `BlockLayout`.
# - **Non-isothermal particle** (`Pellet`): `newton` with `NumJac((n, 1))`. At a given observed rate $W$ is
#   known and $\alpha_l$ is not, so $\alpha_l^2$ is one more unknown.
#
# First the page's functions are held against the check values.

# %%
_s = time.time()
CHECK = assert_check_values(M.check_values(), page=PAGE)
TIMES["check values"] = time.time() - _s
B = dict(M.study_jacobian())
print(f"Jacobian of the particle with the modulus as unknown against central differences: relative mismatch below 1e-4 (here {B['jac_gap']:.1e})")

# %% [markdown]
# The rows for the growing particle, storage, film, the temperature rises and the two resolved levels were
# computed by other numerical methods than the page uses for them (collocation, shooting, the closed
# product). They test the page's solutions. The rows for Fig. 8, for the $\delta$ that gives a stated rise, for the
# literal shells and for the closed forms come from the same method on both sides, so they guard the
# transcription only. The monomer flow has no row in the table.

# %%
_row = load_data("check_values.csv", page=PAGE).set_index("name").loc["fk_theta0_delta1"]
_gap = abs(M.study_heat()["c7_theta0"] / _row["value"] - 1)
say("The rows of Eq. 32 (`fk_*`) are compared with a value extrapolated from 100 and 200 cells: 200 cells alone are <<gap:.1e>> off, "
    "outside the row's tolerance of <<tol:.0e>>.", gap=_gap, tol=_row["rtol"])

# %% [markdown]
# ## Results
#
# ### The growing particle

# %%
_s = time.time()
for st in (M.study_slope, M.study_critical, M.study_critical_film, M.study_limits, M.study_storage_cost, M.study_low_activity,
           M.study_diffusivity, M.study_q_flip, M.study_range, M.study_porosity, M.study_beyond, M.study_point4, M.study_size, M.study_micro):
    B.update(st())
LOW = dict(a02=M.A60 / 10, kC=1.32)
BASIS = dict(a02=M.A60 * (1 - M.EPS), kC=13.2 * (1 - M.EPS))       # C* per litre of crystallite
OBS400, OBS4000 = M.observed_particle(400.0), M.observed_particle(4000.0)      # the paper's two activities
obs_args = lambda o: dict(o, s=S, Bi=80.0, T=max(1000.0, 3600.0 * M.k_growth(o["kC"])))  # noqa: E731
CASES = {  # tag: (label, arguments of model.study_loss)
    "c17": ("quasi-steady", {}),
    "c21": ("storage", dict(s=S)),
    "film": ("film (Bi 80)", dict(Bi=80.0)),
    "c22": ("storage and film", dict(s=S, Bi=80.0)),
    "c25nf": ("storage and monomer flow (estimate)", dict(s=S, phi_m=PHI_M)),
    "c25": ("storage, film and monomer flow (estimate)", dict(s=S, Bi=80.0, phi_m=PHI_M)),
    "bqs": ("quasi-steady, C* per litre of crystallite", dict(BASIS)),
    "bsf": ("storage and film, C* per litre of crystallite", dict(BASIS, s=S, Bi=80.0)),
    "low": ("quasi-steady, kinetic 400", dict(LOW)),
    "big": ("storage and film, 100 µm", dict(a02=330.0, s=S, Bi=80.0, T=8000.0)),
    "full": ("storage, start from full pores", dict(s=S, start=1.0)),
    "o4": ("storage and film, observed 400", obs_args(OBS400)),
    "o4f": ("storage, film and monomer flow, observed 400", dict(obs_args(OBS400), phi_m=PHI_M)),
    "o40": ("storage and film, observed 4000", obs_args(OBS4000)),
    "o40f": ("storage, film and monomer flow, observed 4000", dict(obs_args(OBS4000), phi_m=PHI_M)),
    "o40q": ("quasi-steady, observed 4000", dict(OBS4000, T=3 * 3600.0 * M.k_growth(OBS4000["kC"]))),
}
print("(A60, a kinetic activity of 4000 g/(g cat h), unless stated; observed: the activity by Eq. 42, without the film;")
print(" E(0) is the quasi-steady rate of the original particle, with the monomer flow where it is kept)")
print("terms kept                                       E(0)    smallest E/E(0)   at s    back at s")
for tag, (label, kw) in CASES.items():
    B.update(M.study_loss(tag, **kw))
    print(f"{label:47s} {B[tag + '_E0']:.4f} {B[tag + '_min']:13.4f} {B[tag + '_t_min']:12.2f} {B[tag + '_back']:10.1f}")
B.update(t_min_first=min(B[t + "_t_min"] for t in CASES), t_min_last=max(B[t + "_t_min"] for t in CASES))
print(f"With storage and film the particle of observed 4000 shows {B['o40_obs']:.0f} g/(g cat h) at the start "
      f"({B['o40f_obs']:.0f} with the monomer flow).")
TIMES["growth"] = time.time() - _s

# %%
kg = M.k_growth(13.2)
t = np.geomspace(0.02, 240, 160)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
for tag, col in (("c17", "C0"), ("c22", "C2"), ("c25", "C3")):
    label, kw = CASES[tag]
    E0, rate, _ = M.run(1000.0, a02=M.A60, s=kw.get("s", 0.0), Bi=kw.get("Bi"), q=0.0, phi_m=kw.get("phi_m", 0.0))
    ax[0].semilogx(t, [rate(x * kg) / E0 for x in t], color=col, label=label)
_, Eu = M.uniform_growth(M.A60, 0.0, t * kg)
ax[0].semilogx(t, Eu / M.eta_l(M.A60), "k--", lw=1.2, label="uniform growth (Eq. 31), quasi-steady")
ax[0].axhline(1.0, color="k", lw=0.8)
ax[0].set(xlabel="time, s", ylabel="rate over starting rate", ylim=(0.5, 2.0), title="60 µm, propylene slurry, $D_l$ = 1e-6 cm²/s")
ax[0].legend(fontsize=7.5)
al = np.linspace(0.3, 14, 90)
ax[1].plot(al, [M.slope_shells(x) for x in al], label="each shell at its own rate")
ax[1].plot(al, [M.slope_uniform(x) for x in al], "k--", lw=1.2, label="uniform growth")
ax[1].plot(al, [M.slope_shells(x, 0.12) for x in al], "C1", label="own rate, a = 0.12")
ax[1].axhline(0.0, color="k", lw=0.8)
ax[1].axvline(B["c16_alpha"], color="C0", ls=":", lw=1)
ax[1].set(xlabel="$\\alpha_0$", ylabel="$dE/d\\tau$ at the start", title="quasi-steady, no film")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**The loss and its conditions.** The paper writes that \"as the polymer particle size increases, the diffusion resistance becomes smaller\" (p. 2957). "
    "A60 has a kinetic activity of <<kin:.0f>> g/(g cat h) and shows <<c17_obs:.0f>> at the start (quasi-steady); its loss for each set of terms is in the table above, "
    "with the monomer flow as an estimate. With storage and film it starts at <<c22_obs:.0f>>, and the rate is lowest after <<c22_t_min:.1f>> s, at <<c22_d_min:.2f>> times the original diameter; "
    "the particle of observed 4000 starts at <<o40_obs:.0f>> and is lowest after <<o40_t_min:.1f>> s, at <<o40_d_min:.2f>> times. In all runs of the table the minimum lies at <<t_min_first:.0f>> to <<t_min_last:.0f>> s, "
    "and the rate rises from there on. With storage and film the loss is gone above $D_l$ = <<lim_Dl:.2f>>e-6 cm²/s, where Table I runs to 1e-5 (with the flow above <<lim_Dl_flow:.2f>>e-6). "
    "With the flow and 1e-6 cm²/s it is gone above <<lim_M_flow:.1f>> mol/L of propylene, where the pure liquid has <<pureM:.1f>>; without the flow a loss of <<M9:.0f>> % remains at 9 mol/L. "
    "Without the flow it is also gone below $k_pC_*$ = <<lim_kC:.2f>> 1/s at 60 µm and 1e-6 cm²/s; and when $D_l$ of a shell rises as $g^{<<lim_q_storage_film:.2f>>}$ or faster (checked on eleven points "
    "beyond these limits, up to $g^1$ and 1e-5 cm²/s and down to 0.66 1/s: smallest ratio <<beyond_min:.4f>>). Without storage and film <<lowp:.1f>> % remains at 1e-5 cm²/s, "
    "which has the modulus of a60. If $C_*$ counts per litre of crystallite the loss is smaller (<<bsf_loss:.0f>> % with storage and film), back after <<bsf_back:.0f>> s. The density does not settle the basis: "
    "the paper calls $\\rho_c$ the density of the catalyst particle (p. 2959), and 2.0 g/cm³ at porosity 0.4 then means a solid of <<solid:.1f>> g/cm³, heavier than MgCl₂ (2.3) or TiCl₃ (2.6; both handbook values); as a crystallite density 2.0 is below both. "
    "Porosity 0.2 instead of 0.4 gives <<por_min:.3f>> and <<por_back:.0f>> s, and a start from full pores <<full_min:.3f>> (storage, no film). A 100 µm particle falls to <<big_min:.3f>> and needs <<big_bm:.0f>> minutes. "
    "A film ten times thicker ($Bi$ = 8) leaves <<bi8:.3f>>, and with the monomer flow no loss (<<bi8f:.3f>>): this is a sensitivity only, since it means $Sh$ = <<sh8:.1f>>, "
    "below the minimum of 2 for a sphere.",
    bi8=M.study_loss("x", s=S, Bi=8.0)["x_min"], bi8f=M.study_loss("x", s=S, Bi=8.0, phi_m=PHI_M)["x_min"], big_bm=B["big_back"] / 60, bsf_loss=100 * (1 - B["bsf_min"]), solid=2.0 / (1 - M.EPS), lowp=100 * (1 - B["low_min"]),
    M9=100 * B["loss_M9_no_flow"], pureM=1000.0 * M.TABLE1["PPs"].rho_m / M.TABLE1["PPs"].MW, sh8=2.0 * 8.0 / (M.TABLE1["PPs"].D_b / 1e-6), kin=round(M.kinetic_activity(13.2), -1))
say("**Why.** At the start the slope of the quasi-steady rate has a closed form (envelope theorem; $c$ is the starting profile $\\sinh(\\alpha_0y)/(y\\sinh\\alpha_0)$):\n\n"
    "$$\\left.\\frac{dE}{d\\tau}\\right|_0 = \\frac{3}{\\alpha_0^2}\\int_0^1y^2c_y^2\\,c\\left[\\tfrac43\\eta_l(\\alpha_0y) - 1 + q\\right]dy - a\\int_0^1y^2c^3dy .$$\n\n"
    "The term 4/3 is the larger surface outside a grown core, the $-1$ is the longer path. The slope is <<c15_shells_A60:.4f>> for A60 and <<c15_shells_a60:.4f>> for a60, "
    "against <<c15_uniform_A60:.4f>> and <<c15_uniform_a60:.4f>> for uniform growth. For $a$ = 0, $q$ = 0 and no film it changes sign once between $\\alpha_0$ = 1 and 6, at <<c16_alpha:.4f>> "
    "($\\eta_l$ = <<c16_eta:.4f>>, $W$ = <<c16_W:.3f>>). This is the quasi-steady value: with a film it is <<c16_alpha_film80:.2f>> ($Bi$ 80) or <<c16_alpha_film8:.2f>> ($Bi$ 8, a sensitivity with $Sh$ below 2). "
    "With storage the rate first rises a little, and it falls below its start only above <<lim_alpha_storage:.2f>>, with storage and film above <<lim_alpha_storage_film:.2f>>. "
    "A60 has $\\alpha_0$ = <<aa:.1f>>.\n\n"
    "**Kinetic activity 400 and a changing diffusivity.** a60, with a tenth of the kinetic activity of A60, loses <<lowp:.1f>> % in the quasi-steady calculation and nothing once storage is kept (smallest $E/E(0)$ for $\\tau$ from 0.01 to 251: "
    "<<c21_low:.4f>>, with the film <<c21_low_film:.4f>>). For A60 storage moves the minimum by <<c21_gap:.4f>>. With storage and film the smallest ratio over the same times is <<c23_q04:.4f>> for $q$ = 0.4 and <<c23_q05:.4f>> for 0.5, and "
    "<<c24_Dl4:.4f>> for $D_l$ = 4e-6 and <<c24_Dl6:.4f>> for 6e-6 cm²/s. The quasi-steady slope of A60 vanishes at $q$ = <<c23_q_flip:.3f>>.\n\n"
    "**The paper's own particles** are given by the activity they show. Its low-activity particle shows 400 g/(g cat h) (kinetic <<kin400:.0f>>): at its point 4 "
    "(propylene slurry, 60 µm, density 2.0) the rate falls to <<o4_min:.3f>> of its start with storage and film, and to <<o4f_min:.3f>> with the monomer flow as well. "
    "Its high-activity particle shows 4000 without the film (kinetic <<kin4000:.0f>>): the rate falls to <<o40_min:.3f>> with storage and film and is back after <<bm:.0f>> minutes; with the flow <<o40f_min:.3f>> and <<bmf:.0f>> minutes, and without storage, film and flow <<o40q_min:.3f>> and <<bhq:.1f>> hours. "
    "Point 4 has $W$ = <<c18_W:.2f>> at \"an actual value of $D_l$ ~ $10^{-6}$\" (p. 2955), beyond the limit <<c18_W_limit:.2f>> with storage and "
    "film; at the lowest density of the window it is <<c18_over_limit:.2f>> times the limit. At $D_l$ = 1e-5 it is a tenth of this and inside the limit.",
    aa=np.sqrt(M.A60), lowp=100 * (1 - B["low_min"]), kin400=M.kinetic_activity(OBS400["kC"]), kin4000=M.kinetic_activity(OBS4000["kC"]),
    bm=B["o40_back"] / 60, bmf=B["o40f_back"] / 60, bhq=B["o40q_back"] / 3600)

# %%
say("**Micro resistance.** In the quasi-steady calculation with constant porosity, $a$ (with $C_*$ per litre of crystallite) above <<c20_a_crit:.4f>> makes the rate fall at first for every particle size (the critical size is $\\alpha_0$ = <<c20_alpha:.3f>>): the largest "
    "slope over all sizes is <<c20_at_012:.4f>> at $a$ = 0.12 and <<c20_at_005:+.4f>> at 0.05. This is a statement about the start only.\n\n"
    "**Catalyst size.** The paper expects the effect of size \"in the initial rate for low activity catalyst\" and possibly \"on the overall yield for high activity catalysts\" (p. 2957). Between 20 and "
    "100 µm in propylene slurry ($D_l$ = 1e-6 cm²/s, quasi-steady) the initial rates differ by a factor <<c19_initial_low:.2f>> at a kinetic activity of 400 and the one-hour yields by <<c19_yield_low:.2f>>. At a kinetic 4000 it is the other way round: "
    "<<c19_initial_high:.2f>> and <<c19_yield_high:.2f>>. The shells agree with the paper here; uniform growth would give a yield ratio below the initial one at a kinetic 4000 too.")

# %% [markdown]
# ### The bounds from Table I
#
# The paper finds the micro rise "a fraction of a degree" (p. 2946) and in slurry "at most a 2–3 K temperature rise for
# propylene polymerization, and less than 1 K for ethylene polymerization" (p. 2950). For the gas phase it
# states "at most $\beta \cong 0.2$" and "$\beta < 0.02$ for $D_l < 10^{-4}$ cm²/sec" (p. 2953).

# %%
B.update(M.study_table())
say("Table I gives <<c1_micro_max:.4f>> K as the largest micro rise, and <<c1_macro_PP:.3f>> K and <<c1_macro_PE:.3f>> K for propylene and "
    "ethylene slurry: as printed. For propylene gas $\\beta$ reaches <<c2_beta_hi:.3f>>, and <<c2_beta_lo:.4f>> at $D_l$ = 1e-4 cm²/s. Even with "
    "every other entry of Table I at the favourable end of its rounding they are <<c2_beta_hi_least:.3f>> and <<c2_beta_lo_least:.4f>>. The two $\\beta$ statements hold for ethylene gas, not for "
    "propylene gas.")

# %% [markdown]
# ### The maps follow from the closed forms, with one density, two corrected labels and $\gamma$ = 20 in Fig. 7

# %%
_s = time.time()
B.update(M.study_maps(DATA))
RHO = M.implied_densities(DATA)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
lab = [f"{f[3:]}: {c.replace('um', ' µm')}" for f, c in RHO]
ax[0].plot(list(RHO.values()), range(len(RHO)), "o", ms=5)
ax[0].axvspan(B["c4_min"], B["c4_max"], alpha=0.15)
ax[0].axvline(2.0, color="k", lw=1, ls="--")
ax[0].set_yticks(range(len(RHO)), lab, fontsize=7)
ax[0].set_xlim(1.5, 2.5)
ax[0].set_xlabel("catalyst density that fits the drawn line, g/cm³")
ax[0].set_title("Figs. 5, 6, 9 to 12 (Fig. 5 read as $r_c$ = 0.01 µm)", fontsize=9)
for curve, beta, col in (("beta=0", 0.0, "C0"), ("beta=0.2", 0.2, "C3")):
    d = DATA["fig8"][DATA["fig8"].curve == curve]
    al, et = M.fig8_curve(beta, 20.0)
    ax[1].loglog(d.iloc[:, 1], d.iloc[:, 2], "o", ms=4, color=col, label=f"Fig. 8 digitised, β = {beta:g}")
    ax[1].loglog(al**2 * et, et, "-", color=col, lw=1, label="Eq. 37 against $\\alpha_l^2\\eta_l$")
    ax[1].loglog(al / 3, et, ":", color=col, lw=1.2, label="Eq. 37 against $\\alpha_l/3$ (as labelled)")
ax[1].set(xlim=(0.1, 100), ylim=(0.05, 5), xlabel="abscissa of Fig. 8", ylabel="$\\eta_l$")
ax[1].legend(fontsize=7)
fig.tight_layout()
plt.show()
TIMES["maps"] = time.time() - _s

# %%
say("**Fig. 4** follows from Eq. 23 with no free number (rms <<c3_fig4_rms:.4f>> decades). The paper then drops $\\phi_g$ because the figure "
    "\"shows very little sensitivity\" to it (p. 2947); at the right edge of that figure the curves for $\\phi_g$ = 2 and infinity differ by a factor <<c3_phi_ratio:.2f>>.\n\n"
    "**Density.** The <<n:d>> lines of Figs. 6 and 9 to 12 give $\\rho_c$ between <<c4_min:.2f>> and <<c4_max:.2f>> g/cm³, a spread of <<c4_spread:.3f>>. "
    "For Fig. 9 the lines are read as $W = 1$, after \"$\\alpha_l \\approx 1$, $\\eta_l \\approx 1$\" (p. 2954).\n\n"
    "**Fig. 5** has $r_c$ = 0.05 µm in its caption, but its 0.95 line lies at <<c5_over_005:.4f>> times the 0.05 µm line of Fig. 6 and at <<c5_over_001:.3f>> times "
    "the 0.01 µm line (no density needed): it is drawn for 0.01 µm.\n\n"
    "**Fig. 8** is labelled $\\alpha_l/3$. Against that abscissa the curves miss by <<c6_rms_A_b0:.2f>> ($\\beta$ = 0) and <<c6_rms_A_b02:.2f>> decades (0.2); against "
    "$\\alpha_l^2\\eta_l$ by <<c6_rms_W_b0:.4f>> and <<c6_rms_W_b02:.4f>>. All <<c6_nodes_b0:d>> and <<c6_nodes_b02:d>> digitised nodes are scored.\n\n"
    "**Fig. 7** needs $\\rho_c$ = <<fig7_rho_table_min:.2f>> to <<fig7_rho_table_max:.2f>> with the $\\gamma$ of Table I and <<fig7_rho_20_min:.2f>> to "
    "<<fig7_rho_20_max:.2f>> with $\\gamma$ = 20 (printed on Fig. 8), inside the window; a constant factor of another origin cannot be excluded.",
    n=B["c4_count"])

# %% [markdown]
# ### The temperature criteria are too generous, the conclusion on temperature stands
#
# The paper states that $\theta(0)$ "is less than 0.1 for $\delta < 1$", so that the rise "will be less than 2 K" (p. 2951) without a mass transfer limitation, and that
# for $\alpha_l < 1$ "there is no significant diffusion limitation or temperature rise in the pellet for the
# range of $\beta$, $0 < \beta < 0.2$" (p. 2953).

# %%
_s = time.time()
for st in (M.study_heat, M.study_heat_limit, M.study_criterion, M.study_typical, M.study_point2, M.study_growth_ends):
    B.update(st())
print("rise in K at the typical gas points, rho_c = 2.0, Phi_g = 1 (b, B propylene; d, D ethylene; capitals 4000 g/(g cat h))")
print("  point   d_c um   D_l 1e-4   D_l 1e-3")
for k, Rob, c in (("b", 400.0, "PPg"), ("B", 4000.0, "PPg"), ("d", 400.0, "PEg"), ("D", 4000.0, "PEg")):
    r = M.rises(Rob, (20.0, 60.0, 100.0), 2.0, (c,))
    for d in (20.0, 60.0, 100.0):
        print(f"  {k:5s} {d:8.0f} {r[c, d, 1e-4]:10.3f} {r[c, d, 1e-3]:10.3f}")
pel = M.Pellet(200)
de = np.linspace(0.05, 1.5, 30)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
t0 = np.array([pel.heat(x) for x in de])
ax[0].plot(de, t0 * 343 / M.TABLE1["PPg"].gamma, label="propylene, Eq. 32")
ax[0].plot(de, t0 * 353 / M.TABLE1["PEg"].gamma, label="ethylene, Eq. 32")
ax[0].axhline(2.0, color="k", ls="--", lw=1, label="2 K (p. 2951)")
ax[0].axvline(1.0, color="k", ls=":", lw=1)
ax[0].set(xlabel="δ", ylabel="centre rise, K", title="no concentration gradient")
ax[0].legend(fontsize=8)
Ph = np.geomspace(1, 20, 14)
for (c, d, D), ls in ((("PPg", 60, 1e-3), "-"), (("PPg", 100, 1e-3), "--"), (("PEg", 60, 1e-3), "-"), (("PEg", 100, 1e-3), "--")):
    ax[1].loglog(Ph, [pel.rise_at(4000.0, d, D, p, M.TABLE1[c], 2.0) for p in Ph], ls, color="C0" if c == "PPg" else "C1",
                 label=f"{'propylene' if c == 'PPg' else 'ethylene'}, {d} µm")
ax[1].axhline(2.0, color="k", ls="--", lw=1)
ax[1].set(xlabel="growth factor $\\Phi_g$", ylabel="centre rise, K", title="4000 g/(g cat h) observed, $D_l$ = 1e-3 cm²/s")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()
TIMES["temperature"] = time.time() - _s

# %%
say("**$\\delta = 1$ gives more than 2 K.** Eq. 32 gives $\\theta(0)$ = <<c7_theta0:.4f>>, a rise of <<c8_rise_PP:.2f>> K for propylene and <<c8_rise_PE:.2f>> K for "
    "ethylene. No solver is needed to see that 0.1 is too low: $e^\\theta \\ge 1$ gives $\\theta(0) > \\delta/6$. Seven variants (the $\\gamma$ of Table I or 20, the full Arrhenius form, "
    "and $\\delta$ built with the observed rate as in Eq. 36, <<c8_rise_obs_PP:.2f>> K) give <<c8_rise_least:.2f>> K or more. A rise of 2 K belongs to "
    "$\\delta$ = <<c8_delta_2K_PP:.3f>> (propylene) and <<c8_delta_2K_PE:.3f>> (ethylene), a catalyst diameter for propylene <<c8_dc_factor:.3f>> times that at $\\delta$ = 1 of Eq. 33.\n\n"
    "**$\\alpha_l < 1$ is no limit on temperature at $\\beta$ = 0.2.** At $\\alpha_l$ = 1, $\\gamma$ = 20 and 343 K the rise is <<c9_rise_alpha1:.1f>> K, and "
    "<<c9_rise_W1:.1f>> K at $W$ = 1, the line drawn in Fig. 9. Read on Fig. 8 as labelled, $\\alpha_l$ = 1 is the abscissa 1/3, which is really $W$ = 1/3: "
    "there the rise is <<c9_rise_W13:.1f>> K, below this page's 5 K line and still above the paper's 2 K.\n\n"
    "**At the typical points the conclusion holds.** With 2.5 K as the line and the three densities, a rise above it needs an observed 4000 g/(g cat h) and at least 60 µm: "
    "20 µm particles stay at or below <<c10_max_small:.2f>> K and those with an observed 400 at or below <<c10_max_low:.2f>> K, while the observed-4000 points at 60 and 100 µm start at "
    "<<c10_min_high:.2f>> K. The 2 K of the paper cannot serve as the line, because the 100 µm propylene point with an observed 400 lies on it "
    "(<<c10_line_lo:.2f>> to <<c10_line_hi:.2f>> K over the density window and the $D_l$ range). At a constant observed 4000 g/(g cat h) and $D_l$ = 1e-3 cm²/s the rise is down to 2 K at "
    "$\\Phi_g$ = <<c10_Phi_2K_PP_60:.2f>> and <<c10_Phi_2K_PP_100:.2f>> (propylene, 60 and 100 µm) and <<c10_Phi_2K_PE_60:.2f>> and <<c10_Phi_2K_PE_100:.2f>> (ethylene).\n\n"
    "**$D_l\\Phi_g$ of Fig. 9 does not fix the rise:** at point 2 and $D_l\\Phi_g$ = 1e-3 cm²/s it is <<c11_rise_1e4:.2f>> K at $\\Phi_g$ = 10 and <<c11_rise_1e3:.2f>> K at $\\Phi_g$ = 1.")

# %% [markdown]
# ### Two levels at once
#
# Eq. 40 multiplies the two effectiveness factors. For a frozen particle with one $\phi_g$ and a first-order rate the product is exact, so
# resolving both levels on grids tests the code. The paper concludes that gradients in the microparticles can be significant for active
# catalysts with large crystallites, "especially in gas phase polymerization", and that those in the macroparticles are "expected to be significant in many slurry systems" (p. 2958).

# %%
B.update(M.study_nested())
B.update(M.study_corner())
v, o_self, o_ref = B["table_nested"]
print("cells per level      20         40         80        160")
print("eta_l eta_s   " + " ".join(f"{x:.8f}" for x in v))
print("order from three grids: " + ", ".join(f"{x:.3f}" for x in o_self) + "; order against Eq. 40: " + ", ".join(f"{x:.3f}" for x in o_ref))
say("The extrapolated value agrees with Eq. 40 (<<c12_product:.5f>>) to better than 5e-5 relative (here <<c12_gap:.1e>>).\n\n"
    "**Which level limits** at the lower ends of $D_s$ and $D_l$, 60 µm, $r_c$ = 0.1 µm and $\\rho_c$ = 2.0. Eqs. 23 (thick polymer shell), 40 and 42 are solved together, because "
    "the macro level lowers the concentration round the crystallites. Eq. 28 with the bulk concentration would make $\\eta_s$ too high; the paper gives the same warning (p. 2957).\n\n"
    "These numbers are a bound: $\\phi_g \\to \\infty$ (p. 2947) together with $\\Phi_g$ = 1. With constant porosity $\\phi_g = \\Phi_g$, so no particle passes through this state; in the original "
    "particle $\\eta_s$ = 1 (Eq. 23) and a large enough $k_pC_*$ gives any rate.\n\n"
    "In this bound ethylene gas ($M_{eq} = M_b/2$, as in the caption of Fig. 6) needs $k_pC_*$ = <<c13_both_gas_kC:.0f>> 1/s for an observed 4000 g/(g cat h). "
    "Then $\\eta_s$ = <<c13_both_gas_eta_s:.3f>> is below $\\eta_l$ = <<c13_gas_eta_l:.3f>>, so the micro level costs more, for the three densities and also at $\\Phi_g$ = 10. "
    "In ethylene slurry $\\eta_sk_pC_*$ stays below $3D_s/r_c^2$ = <<b:.0f>> 1/s, which caps the rate at <<c13_slurry_cap:.0f>> g/(g cat h) "
    "(at most <<c13_slurry_cap_most:.0f>> over the three densities; <<cap10:.0f>> at $\\Phi_g$ = 10).\n\n"
    "In the same bound, at the <<kc_max:.0f>> 1/s at which Table I ends, $\\eta_s$ = <<c13_400_eta_s:.3f>>. In gas $\\eta_l$ = <<c13_400_gas_eta_l:.3f>> and the rate is <<c13_400_gas_rate:.0f>> g/(g cat h): again the micro level costs more. "
    "In slurry $\\eta_l$ = <<c13_400_slurry_eta_l:.3f>> and the rate is <<c13_400_slurry_rate:.0f>>: there the macro level costs more.\n\n"
    "Check: Eqs. 23, 42 and 40 in turn at the $k_pC_*$ found give back $\\eta_s$ and the 4000 to better than 1e-10 (here <<c13_identity_eta_s:.0e>> and <<c13_identity_rate:.0e>>).",
    kc_max=M.KC_TABLE_MAX, b=3 * 1e-8 / 1e-5**2, cap10=M.corner(M.TABLE1["PEs"], 2.0, Phi=10.0)["cap"])

# %% [markdown]
# ## Validation
#
# Two definitions of an observed order appear below: from three successive grids, and against a reference that
# does not come from these grids. The windows apply to the first.

# %%
_s = time.time()
B.update(M.study_convergence())
B.update(M.study_exact_limits())
v, o_self, o_ref, N, err, o0 = B["table_convergence"]
ref = M.shells_reference()
print("quasi-steady A60, E at tau = 10 and 100")
for n, x in zip((50, 100, 200), v):
    print(f"  {n:4d} cells      {x[0]:.7f}  {x[1]:.7f}")
print(f"  literal shells  {ref[0]:.7f}  {ref[1]:.7f}   (exact solution in each shell, true radii, extrapolated from 100 and 200 shells)")
print(f"  order from three grids {o_self[0]:.3f} {o_self[1]:.3f}; against the literal shells " + "; ".join(f"{a:.3f} {b:.3f}" for a, b in o_ref))
print("start of the same run, E(0) against Eq. 42 (relative error)")
print("  cells " + " ".join(f"{n:8d}" for n in N))
print("  error " + " ".join(f"{e:8.1e}" for e in err[:6]) + "  (here " + " ".join(f"{e:.1e}" for e in err[6:]) + ")")
print("  order          " + " ".join(f"{x:8.4f}" for x in o0[:5]))
TIMES["convergence"] = time.time() - _s
say("**Growth.** The orders from three grids are <<c14_order_min:.3f>> and <<c14_order_max:.3f>> (window 1.9 to 2.1). On 200 cells the rate agrees with the literal shells to <<c14_gap:.1e>> (bound 1e-4). "
    "That route has no mapped coordinate and no pymrm; it shares the growth law and Eq. 23. The start of the run converges to Eq. 42 at order <<c14_start_order_min:.3f>> to <<c14_start_order_max:.3f>> up to 3200 cells, "
    "and its error on 12800 cells is below 1e-7, so round-off is far below the differences the orders rest on.\n\n"
    "**Slopes.** The finite-volume slopes, extrapolated from 100 and 200 cells, agree with the closed forms to better than 1e-4 relative (here <<c15_gap:.1e>>). At $\\alpha_0$ = 2.6 and 2.8 they are <<c16_fv_low:+.5f>> and <<c16_fv_high:+.5f>>.\n\n"
    "**Limits.** With every shell at $\\Phi_g$ = 3 the scheme returns Eq. 42 with the modulus of Eq. 38 to <<lim_uniform_gap:.1e>> (macro resistance only). With a vanishing macro resistance and $a$ = 0.88 the growth follows "
    "$\\tau = (1+a)(g-1) - \\frac32a(g^{2/3}-1)$ to better than 1e-5 (here <<lim_micro_gap:.0e>>).\n\n"
    "**Minimum and return.** The scan in time holds one interior minimum in every run of the table (more than one stops the page); a bounded search refines it. "
    "The check values for storage and film come from collocation. The monomer flow rests on one derivation and has no check value: treat it as an estimate.")

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. A break row injects one defect, one other condition or one competing
# reading, and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH, TH = "chosen", "theory"
DG = "DIGITISED"
SPEC = [  # (name, kind, options)
    ("jac_gap", "bound", dict(max=1e-4, basis="tolerance", note="central differences")),
    ("c1_micro_max", "bound", dict(max=1.0, basis=CH, note="K, 'a fraction of a degree'")),
    ("c1_macro_PP", "bound", dict(min=2.0, max=3.0, basis=CH, note="K, printed '2-3 K'")),
    ("c1_macro_PE", "bound", dict(max=1.0, basis=CH, note="K, printed 'less than 1 K'")),
    ("c2_beta_hi_least", "bound", dict(min=0.25, basis=CH, note="rounding corner; printed 'at most 0.2'")),
    ("c2_beta_lo_least", "bound", dict(min=0.0205, basis=CH, note="rounding corner; printed '< 0.02'")),
    ("c2_beta_hi", "value", V(1e-9)), ("c2_beta_lo", "value", V(1e-9)),
    ("c3_fig4_rms", "bound", dict(max=0.01, basis=CH, note=f"decades, {DG} Fig. 4")),
    ("c3_phi_ratio", "value", V(1e-9)),
    ("c4_spread", "bound", dict(max=1.15, basis=CH, note=f"largest over smallest density, 20 lines, {DG}")),
    ("c4_min", "value", V(1e-3)), ("c4_max", "value", V(1e-3)),
    ("c5_over_005", "bound", dict(max=0.1, basis=CH, note=f"{DG} Figs. 5 and 6")),
    ("c5_over_001", "bound", dict(min=0.9, max=1.1, basis=CH, note=f"{DG} Figs. 5 and 6")),
    ("c5_rho_caption", "value", V(1e-3)),
    ("c6_rms_W_b0", "bound", dict(max=0.03, basis=CH, note=f"decades, {DG} Fig. 8")),
    ("c6_rms_W_b02", "bound", dict(max=0.03, basis=CH, note=f"decades, {DG} Fig. 8")),
    ("c6_rms_A_b0", "bound", dict(min=0.3, basis=CH, note=f"decades, {DG} Fig. 8, abscissa as labelled")),
    ("c6_rms_A_b02", "bound", dict(min=0.3, basis=CH, note=f"decades, {DG} Fig. 8, abscissa as labelled")),
    ("fig7_rho_table_min", "value", V(1e-3)), ("fig7_rho_table_max", "value", V(1e-3)),
    ("fig7_rho_20_min", "value", V(1e-3)), ("fig7_rho_20_max", "value", V(1e-3)),
    ("c7_theta0", "bound", dict(min=0.15, basis=CH, note="printed 'less than 0.1'")),
    ("c7_over_bound", "bound", dict(min=1.0, basis=TH, note="theta(0) over 1/6, the bound at delta = 1")),
    ("c8_rise_least", "bound", dict(min=3.0, basis=CH, note="K, least of seven variants; printed 'less than 2 K'")),
    ("c8_rise_PP", "value", V(1e-4)), ("c8_rise_PE", "value", V(1e-4)), ("c8_rise_obs_PP", "value", V(1e-4)),
    ("c8_delta_2K_PP", "value", V(1e-6)), ("c8_delta_2K_PE", "value", V(1e-6)), ("c8_dc_factor", "value", V(1e-6)),
    ("c9_rise_alpha1", "bound", dict(min=5.0, basis=CH, note="K at alpha_l = 1, beta 0.2")),
    ("c9_rise_W1", "bound", dict(min=5.0, basis=CH, note="K at W = 1, beta 0.2")),
    ("c9_rise_W13", "bound", dict(min=2.0, max=5.0, basis=CH, note="K at W = 1/3, beta 0.2")),
    ("c10_max_small", "bound", dict(max=2.5, basis=CH, note="K, 20 um, three densities")),
    ("c10_max_low", "bound", dict(max=2.5, basis=CH, note="K, observed 400, three densities")),
    ("c10_min_high", "bound", dict(min=2.5, basis=CH, note="K, observed 4000, 60 and 100 um, three densities")),
    ("c10_line_lo", "value", V(1e-3)), ("c10_line_hi", "value", V(1e-3)),
    ("c10_Phi_2K_PP_60", "value", V(1e-3)), ("c10_Phi_2K_PP_100", "value", V(1e-3)),
    ("c10_Phi_2K_PE_60", "value", V(1e-3)), ("c10_Phi_2K_PE_100", "value", V(1e-3)),
    ("c11_rise_1e4", "bound", dict(max=2.0, basis=CH, note="K, D_l 1e-4, Phi_g 10")),
    ("c11_rise_1e3", "bound", dict(min=2.0, basis=CH, note="K, D_l 1e-3, Phi_g 1")),
    ("c12_order_min", "bound", dict(min=1.9, max=2.5, basis=TH, note="from three grids")),
    ("c12_order_max", "bound", dict(min=1.9, max=2.5, basis=TH, note="from three grids")),
    ("c12_gap", "bound", dict(max=5e-5, basis=TH, note="extrapolated value against Eq. 40")),
    ("c13_both_gas_margin", "bound", dict(min=0.0, basis=CH, note="least eta_l - eta_s, ethylene gas, 60 um, observed 4000, both levels together")),
    ("c13_both_gas_eta_s", "value", V(1e-6)), ("c13_gas_eta_l", "value", V(1e-6)), ("c13_both_gas_kC", "value", V(1e-6)),
    ("c13_identity_eta_s", "bound", dict(max=1e-10, basis=TH, note="Eq. 23 at the k_p C* found against the eta_s used")),
    ("c13_identity_rate", "bound", dict(max=1e-10, basis=TH, note="Eqs. 23, 42 and 40 at the k_p C* found against 4000")),
    ("c13_slurry_cap", "value", V(1e-6)),
    ("c13_slurry_cap_most", "bound", dict(max=4000.0, basis=CH, note="g/(g cat h), largest cap of three densities, ethylene slurry, 60 um")),
    ("c13_400_eta_s", "value", V(1e-9)), ("c13_400_gas_eta_l", "value", V(1e-6)), ("c13_400_slurry_eta_l", "value", V(1e-6)),
    ("c13_400_gas_rate", "value", V(1e-6)), ("c13_400_slurry_rate", "value", V(1e-6)),
    ("c14_order_min", "bound", dict(min=1.9, max=2.1, basis=TH, note="E at tau 10 and 100, from 50, 100, 200 cells")),
    ("c14_order_max", "bound", dict(min=1.9, max=2.1, basis=TH, note="E at tau 10 and 100, from 50, 100, 200 cells")),
    ("c14_gap", "bound", dict(max=1e-4, basis=TH, note="200 cells against literal shells")),
    ("c14_start_order_min", "bound", dict(min=1.9, max=2.1, basis=TH, note="E(0) against Eq. 42, 100 to 3200 cells")),
    ("c14_start_order_max", "bound", dict(min=1.9, max=2.1, basis=TH, note="E(0) against Eq. 42, 100 to 3200 cells")),
    ("c14_start_err", "bound", dict(max=1e-7, basis="tolerance", note="round-off companion, 12800 cells")),
    ("c15_shells_max", "bound", dict(max=0.0, basis=TH, note="slope at t = 0, A60 and low activity")),
    ("c15_uniform_min", "bound", dict(min=0.0, basis=TH, note="slope at t = 0, A60 and low activity")),
    ("c15_shells_A60", "value", V(1e-4)), ("c15_uniform_A60", "value", V(1e-4)), ("c15_uniform_a60", "value", V(1e-4)),
    ("c15_gap", "bound", dict(max=1e-4, basis=TH, note="finite volumes against the closed forms, relative")),
    ("c16_alpha", "value", V(1e-8)), ("c16_eta", "value", V(1e-8)), ("c16_W", "value", V(1e-8)),
    ("c16_fv_low", "bound", dict(min=0.0, basis=TH, note="finite-volume slope at alpha_0 = 2.6")),
    ("c16_fv_high", "bound", dict(max=0.0, basis=TH, note="finite-volume slope at alpha_0 = 2.8")),
    ("c16_alpha_film80", "value", V(1e-4)), ("c16_alpha_film8", "value", V(1e-4)),
    ("lim_alpha_storage", "value", V(1e-3)), ("lim_alpha_storage_film", "value", V(1e-3)),
    ("lim_q_storage_film", "value", V(2e-3)), ("lim_Dl", "value", V(2e-3)), ("lim_Dl_flow", "value", V(2e-3)), ("lim_M_flow", "value", V(2e-3)), ("loss_M9_no_flow", "value", V(1e-3)), ("lim_kC", "value", V(2e-3)),
    ("c17_min", "bound", dict(max=0.7, basis=CH, note="A60, quasi-steady")),
    ("c17_back", "bound", dict(min=100.0, max=3600.0, basis=CH, note="s")),
    ("c17_t_min", "value", V(1e-3)), ("c17_obs", "value", V(1e-4)),
    ("o4_min", "value", V(1e-4)), ("o4_back", "value", V(1e-3)), ("o4f_min", "value", V(1e-4)), ("o4f_back", "value", V(1e-3)),
    ("o40_min", "value", V(1e-4)), ("o40_back", "value", V(1e-3)), ("o40f_min", "value", V(1e-4)), ("o40f_back", "value", V(1e-3)),
    ("o40q_min", "value", V(1e-4)), ("o40q_back", "value", V(1e-3)), ("o40q_t_min", "value", V(1e-3)),
    ("o40_t_min", "value", V(1e-3)), ("o40_d_min", "value", V(1e-3)), ("o40_loss", "value", V(1e-4)), ("o40_obs", "value", V(1e-4)), ("o40_back_min", "value", V(1e-3)),
    ("c22_t_min", "value", V(1e-3)), ("c22_d_min", "value", V(1e-3)), ("c22_loss", "value", V(1e-4)), ("c22_obs", "value", V(1e-4)), ("c22_back_min", "value", V(1e-3)),
    ("c18_over_limit", "bound", dict(min=1.0, basis=CH, note="least W of point 4 over the limit, storage and film")),
    ("c18_W", "value", V(1e-9)), ("c18_W_limit", "value", V(2e-3)),
    ("c19_low", "bound", dict(max=1.0, basis=CH, note="yield ratio over initial ratio, kinetic 400")),
    ("c19_high", "bound", dict(min=1.0, basis=CH, note="yield ratio over initial ratio, kinetic 4000")),
    ("c19_initial_low", "value", V(1e-6)), ("c19_yield_low", "value", V(1e-4)),
    ("c19_initial_high", "value", V(1e-6)), ("c19_yield_high", "value", V(1e-4)),
    ("c20_a_crit", "value", V(1e-6)),
    ("c20_at_012", "bound", dict(max=0.0, basis=TH, note="largest slope over all sizes, a = 0.12")),
    ("c20_at_005", "bound", dict(min=0.0, basis=TH, note="largest slope over all sizes, a = 0.05")),
    ("c21_min", "bound", dict(max=0.7, basis=CH, note="A60 with storage")),
    ("c21_gap", "bound", dict(max=0.03, basis=CH, note="change of the A60 minimum by storage")),
    ("c21_low", "bound", dict(min=1.0, basis=CH, note="kinetic 400, storage, tau 0.01 to 251")),
    ("c21_low_film", "bound", dict(min=1.0, basis=CH, note="kinetic 400, storage and film, tau 0.01 to 251")),
    ("film_min", "value", V(1e-4)),
    ("c22_min", "bound", dict(max=0.75, basis=CH, note="A60 with storage and film")),
    ("c22_back", "bound", dict(min=60.0, max=3600.0, basis=CH, note="s")),
    ("c23_q04", "bound", dict(max=1.0, basis=CH, note="smallest E/E(0), D_l as g^0.4")),
    ("c23_q05", "bound", dict(min=1.0, basis=CH, note="smallest E/E(0), D_l as g^0.5")),
    ("c23_q_flip", "bound", dict(min=0.6, max=0.7, basis=CH, note="quasi-steady slope of A60 zero")),
    ("c24_Dl4", "bound", dict(max=1.0, basis=CH, note="smallest E/E(0), D_l 4e-6, storage and film")),
    ("c24_Dl6", "bound", dict(min=1.0, basis=CH, note="smallest E/E(0), D_l 6e-6, storage and film")),
    ("beyond_min", "bound", dict(min=1.0, basis=CH, note="smallest E/E(0) on 11 points beyond the limits, storage and film")),
    ("c25_min", "bound", dict(max=0.85, basis=CH, note="A60, storage, film and monomer flow (estimate)")),
    ("c25_back", "value", V(1e-3)), ("c25_E0", "value", V(1e-4)), ("c25nf_min", "value", V(1e-4)),
    ("bqs_min", "value", V(1e-4)), ("bsf_min", "value", V(1e-4)), ("bsf_loss", "value", V(1e-3)), ("bsf_back", "value", V(1e-3)),
    ("low_min", "value", V(1e-4)), ("big_min", "value", V(1e-4)), ("big_back", "value", V(1e-3)), ("full_min", "value", V(1e-4)),
    ("por_min", "value", V(1e-4)), ("por_back", "value", V(1e-3)),
    ("lim_uniform_gap", "bound", dict(max=1e-4, basis=TH, note="Eq. 42 with the modulus of Eq. 38, Phi_g = 3")),
    ("lim_micro_gap", "bound", dict(max=1e-5, basis="tolerance", note="micro resistance only, tau = 9.2")),
]
for name, kind, opt in SPEC:
    getattr(claims, kind)(name, float(B[name]), **opt)
for text, name in (("30 %", "c22_loss"), ("20 %", "bsf_loss"), ("9", "lim_M_flow"), ("27 %", "loss_M9_no_flow"), ("2", "c22_back_min"), ("69 %", "o40_loss"), ("50", "o40_back_min")):
    claims.says(text, name)                       # the numbers of the opening

# %%
_loss = lambda tag, **new: (lambda: M.study_loss(tag, **dict(CASES[tag][1], **new)))      # noqa: E731
_st = lambda f, *a, **k: (lambda: f(*a, **k))                                              # noqa: E731
OBS500, OBS3000 = M.observed_particle(500.0), M.observed_particle(3000.0)
ROWS = [  # (label, studies rerun with one argument changed)
    ("Jacobian without the derivative to the modulus", [_st(M.study_jacobian, border=False)]),
    ("micro diffusivity 1e-5, above Table I", [_st(M.study_table, D_s_max=1e-5)]),
    ("slurry D_l 1e-4, above Table I", [_st(M.study_table, D_slurry=1e-4)]),
    ("k_e of ethylene gas for propylene gas", [_st(M.study_table, ke_PPg=4.8e-4)]),
    ("Fig. 4 read against alpha_s", [_st(M.study_maps, DATA, fig4_scale=3**-0.5)]),
    ("phi_g = 5 for infinity at the edge of Fig. 4", [_st(M.study_maps, DATA, phi_far=5.0)]),
    ("eta_l of a slab with the sphere's volume to surface", [_st(M.study_maps, DATA, law=M.eta_slab)]),
    ("Fig. 6 line of 0.05 um in place of the Fig. 5 line", [_st(M.study_maps, DATA, fig5_line=("fig6", "r_c=0.05um"))]),
    ("Fig. 5 read as r_c = 0.02 um", [_st(M.study_maps, DATA, fig5_rc=0.02)]),
    ("Fig. 7 drawn for delta = 1.4", [_st(M.study_maps, DATA, fig7_factor=1.4)]),
    ("Fig. 8 with the gamma of Table I", [_st(M.study_maps, DATA, gamma8=M.TABLE1["PPg"].gamma)]),
    ("Fig. 8 read against alpha_l^2/9 instead of W", [_st(M.study_maps, DATA, reading_W="alpha^2/9")]),
    ("Fig. 8 read against W instead of alpha_l/3", [_st(M.study_maps, DATA, reading_A="W")]),
    ("delta = 0.5", [_st(M.study_heat, delta=0.5)]),
    ("a rise of 2.34 K instead of 2 K", [_st(M.study_heat_limit, target=2.34)]),
    ("beta = 0.02", [_st(M.study_criterion, beta=0.02)]),
    ("observed-400 points at 4000 g/(g cat h)", [_st(M.study_typical, low=4000.0)]),
    ("60 um in place of the 20 um points", [_st(M.study_typical, small=60.0)]),
    ("observed-4000 points at 400 g/(g cat h)", [_st(M.study_typical, high=400.0)]),
    ("point 2 at Phi_g = 1 for both diffusivities", [_st(M.study_point2, Phi_a=1.0)]),
    ("point 2 at 400 g/(g cat h)", [_st(M.study_point2, Rob=400.0)]),
    ("end of the rise at 3000 g/(g cat h)", [_st(M.study_growth_ends, Rob=3000.0)]),
    ("Eq. 40 with alpha_s^2 for alpha_s^2/3", [_st(M.study_nested, a_closed=3 * 0.352)]),
    ("two levels: micro flux read one face inside", [_st(M.study_nested, flux="cells")]),
    ("corner with 100 um particles", [_st(M.study_corner, dc_um=100.0)]),
    ("corner with crystallites of 0.01 um", [_st(M.study_corner, rc_um=0.01)]),
    ("corner with eta_s from Eq. 28 at the bulk concentration", [_st(M.study_corner, coupled=False)]),
    ("growth factor of the inner cell on a face", [_st(M.study_convergence, face="cell"), _st(M.study_slope, face="cell")]),
    ("Eq. 42 at a modulus 0.1 % too high", [_st(M.study_convergence, ref_scale=1.001)]),
    ("slopes at alpha_0 = 2.6", [_st(M.study_slope, a02s=(2.6**2, 2.6**2))]),
    ("uniform growth with micro resistance a = 2", [_st(M.study_slope, a_uniform=2.0)]),
    ("critical modulus with D_l as g^0.1", [_st(M.study_critical, q=0.1), _st(M.study_critical_film, q=0.1)]),
    ("uniform growth in the slope signs", [_st(M.study_critical, uniform=True)]),
    ("alpha_0 = 3.0 in place of 2.6", [_st(M.study_critical, low=3.0)]),
    ("limits with twice the storage number", [_st(M.study_limits, s=2 * S)]),
    ("kinetic 400 in place of A60 (quasi-steady)", [_loss("c17", **LOW)]),
    ("Fig. 6 lines read as eta_s = 0.9", [_st(M.study_maps, DATA, fig6_eta=0.9)]),
    ("q = 0.4 among the points beyond the limits", [_st(M.study_beyond, q=(0.4,))]),
    ("point 4 against the limit with twice the storage", [_st(M.study_point4, s=2 * S)]),
    ("point 4 at D_l = 1e-5", [_st(M.study_point4, D=1e-5)]),
    ("size effect with uniform growth", [_st(M.study_size, uniform=True)]),
    ("size effect with kinetic 4000 for 400", [_st(M.study_size, kC=(13.2, 13.2))]),
    ("size effect with kinetic 400 for 4000", [_st(M.study_size, kC=(1.32, 1.32))]),
    ("solid catalyst with porous product (a times 0.6)", [_st(M.study_micro, scale=1 - M.EPS)]),
    ("a taken twice as large", [_st(M.study_micro, scale=2.0)]),
    ("ten times the storage number", [_loss("c21", s=10 * S), _st(M.study_storage_cost, s=10 * S), _loss("full", s=10 * S)]),
    ("kinetic 400 without storage", [_st(M.study_low_activity, s=0.0)]),
    ("sensitivity: film ten times thicker (Bi 8, Sh 0.2)", [_loss("film", Bi=8.0), _loss("c22", Bi=8.0), _loss("c25", Bi=8.0)]),
    ("D_l as g^q at kinetic 400", [_st(M.study_diffusivity, a02=M.A60 / 10), _st(M.study_q_flip, a02=M.A60 / 10)]),
    ("D_l as g^q without storage and film", [_st(M.study_diffusivity, s=0.0, Bi=None)]),
    ("D_l range with 100 um particles", [_st(M.study_range, dc_um=100.0)]),
    ("D_l range with 30 um particles", [_st(M.study_range, dc_um=30.0)]),
    ("D_l = 5e-6 with the monomer flow", [_loss("c25", a02=M.A60 / 5, Bi=16.0), _loss("c25nf", a02=M.A60 / 5)]),
    ("half the monomer flow", [_loss("c25", phi_m=PHI_M / 2), _loss("c25nf", phi_m=PHI_M / 2)]),
    ("sensitivity: C* per litre of original particle in the basis runs", [_loss("bqs", a02=M.A60, kC=13.2), _loss("bsf", a02=M.A60, kC=13.2)]),
    ("kinetic 400 at twice the modulus; 60 um for 100 um", [_loss("low", a02=M.A60 / 5), _loss("big", a02=M.A60)]),
    ("sensitivity: porosity 0.3 in place of 0.2", [_st(M.study_porosity, eps=0.3)]),
    ("point 4 observed at 500 g/(g cat h) in place of 400", [_loss("o4", **obs_args(OBS500)), _loss("o4f", **obs_args(OBS500))]),
    ("high activity observed at 3000 g/(g cat h) in place of 4000", [_loss("o40", **obs_args(OBS3000)), _loss("o40f", **obs_args(OBS3000)), _loss("o40q", **OBS3000)]),
    ("Eq. 38 with Phi_g^3 left in", [_st(M.study_exact_limits, Phi_power=3.0)]),
    ("closed micro growth law with a = 0.5", [_st(M.study_exact_limits, a_closed=0.5)]),
]
claims.define_rows([r_ for r_, _ in ROWS])
_s = time.time()
NAMES = [n for n, _, _ in SPEC]
BREAK = []
for row, studies in ROWS:
    D = {}
    for f in studies:
        D.update(f())
    for name in NAMES:
        if name in D:
            BREAK.append((row, name, float(D[name]), claims.breaks(row, name, float(D[name]))))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'defect, other condition or competing reading':<54} {'failed':>6}  examples (claim: value in that row)")
for r_, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<54} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %%
say("**What the page does not claim.** That the paper's statement on growth is wrong: in this model the resistance rises only until the minimum "
    "(<<t_min_first:.0f>> to <<t_min_last:.0f>> s in the runs of the table) and falls from then on. That the initial loss is new, or that it explains the decay of real catalysts over hours: for the test "
    "particle the rate is back after seconds to minutes, for one that shows 4000 g/(g cat h) at the start without the film after <<bm:.0f>> minutes with storage and film and <<bhq:.1f>> hours without, and deactivation and break-up are not "
    "in the model. That the authors used a density of 2.0, $\\gamma$ = 20 in Fig. 7 or 0.01 µm in Fig. 5: the drawn lines coincide with these. "
    "That the paper simulated growth or gave a value for the Sherwood number. Nothing here is tested against an experiment.", bm=B["o40_back"] / 60, bhq=B["o40q_back"] / 3600)

# %% [markdown]
# ## What pymrm adds
#
# The paper has closed forms and describes no numerical method. pymrm supplies the macro level of the growing particle
# (`construct_grad` and `construct_div` in the catalyst-mass coordinate, with the surface value as an external vector), the
# two resolved levels in one system (`BlockLayout`), the non-isothermal particle with its modulus unknown (`newton`, `NumJac`) and
# the checks (`observed_orders`, `find_roots`, `check_jacobian`). The time integration is SciPy, and the micro level during growth is
# Eq. 23. The growth balance, the slope formula and the limits were derived for this page (the idea of the growing shells is the
# multigrain model's, see above); they are not a feature of the library.

# %% [markdown]
# ## Reuse
#
# - **Another catalyst or monomer in slurry:** build a `System` `sys`. `GrowingParticle(alpha02(dc_um, kC, D_l), s=storage_number(sys),
#   phi_m=monomer_fraction(sys), Bi=sys.D_b/D_l)` is the particle with storage, monomer flow and stagnant film, and its
#   `march(T)` returns the rate over the kinetic rate, $E$, and the volume as functions of $\tau$ up to `T`. Seconds are
#   $\tau$ over `k_growth(kC, sys)`; the activity is $E$ times `kinetic_activity(kC, rho_c, sys)`. Do not use `study_loss`:
#   it holds the propylene-slurry values.
# - **State the volume basis of $C_*$.** Per litre of particle or of crystallite changes the modulus and the depth of the loss.
# - **From an observed rate use $W$,** and solve for the modulus (`Pellet.reaction(W=...)`). Do not read Fig. 8 against $\alpha_l/3$.
# - **For a 2 K limit use the $\delta$ computed above,** not $\delta = 1$. It holds at the temperatures of Table I (343 K for
#   propylene, 353 K for ethylene); a hotter particle needs a smaller $\delta$.
# - **A gas-phase particle:** the paper names two cases (p. 2950). In a one-component gas it expects a substantial
#   convective flow and assumes a negligible resistance of the pores: take $E$ = 1, no particle model is needed (`phi_m` = 1 says the same,
#   but from `phi_m` = 0.99 up, so also in pure liquid propylene, the starting iteration of `GrowingParticle` can stop with an
#   error above $\alpha_0^2$ of about 20). With an inert gas, a transfer agent or a comonomer, which the paper calls the usual case,
#   counterdiffusion applies. With an inert that stays in the pores, set `phi_m` to the mole fraction of monomer in the
#   gas and keep `s=storage_number(sys)` and `Bi=sys.D_b/D_l`: `march` refuses `phi_m` without `s`, and without a film it often
#   stops with an error at the small `s` of a gas. `phi_m` = 0 is plain diffusion, which the paper uses for this case (Eq. 37); it is right for dilute monomer and overstates the
#   resistance otherwise. Strong heating needs Eq. 37 in the growing particle, which is not done here.
# - **Related pages:** `J5.1`, `J5.3`, `J5.6` (polymerisation without gradients inside a particle), `B1.1`, `B1.4`, `B1.6`
#   (diffusion and reaction in a fixed pellet), `B3.2` (grains in a pellet that shrink instead of grow).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

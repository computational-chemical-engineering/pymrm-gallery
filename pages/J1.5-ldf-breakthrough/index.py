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
# title: "The linear driving force: Glueckauf's 15 holds for a gradual surface change, not for a step"
# description: "Many adsorption models replace diffusion inside a particle by one rate, 15 D/r² times the distance from equilibrium. Solving the single sphere shows that the 15 holds when the surface loading changes gradually, and how large the error is after a sudden step."
# categories: [sec:J, struct:S3, struct:S4, tier:T0, data:tier6, phase:gas-solid]
# date: 2026-07-27
# ---
#
# # The linear driving force: Glueckauf's 15 holds for a gradual surface change, not for a step
#
# **Catalog ID:** `J1.5` · **Structures:** `S3` (1-D BVP), `S4` (1-D transient PDE) · **Tier:** T0
#
# **Many adsorption models replace diffusion inside a particle by a single rate,
# $15D/r^2$ times the difference between the surface loading and the mean loading:
# the linear driving force (LDF), with $D$ the diffusivity in the particle and $r$ its
# radius. The 15 holds when the surface loading changes gradually: for a sphere with
# constant $D$ whose surface loading rises linearly over a time $r^2/D$, the mean
# loading is wrong by at most 0.0082 of the rise. After a sudden step it is wrong by up
# to 0.170 of the step, because the coefficient the sphere needs starts far above 15 and
# ends at 9.87. That error is the same for a small step close to equilibrium, because
# the problem is linear. The page solves one sphere, not a column, so it gives no
# break-through curve.**
#
# The constant is from Glueckauf (1955); its range of validity has been studied many
# times since (for example
# [Hills 1986](https://doi.org/10.1016/0009-2509(86)80009-4);
# [Sircar and Hufton 2000](https://doi.org/10.1023/a:1008965317983)).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J1.5-ldf-breakthrough"  # equals the page directory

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
# Imports. The page's model.py is put on sys.path by setup().
import numpy as np
import matplotlib.pyplot as plt
import pymrm
from scipy.special import jn_zeros
from pymrm.checks import observed_orders
from gallery_utils import Claims
from model import (Particle, crank_profile, crank_series, crank_tail, crank_uptake,
                   half_uptake_diffusivity_ratio, k_effective, k_effective_crossing,
                   ldf_constant, ldf_crossing, ldf_error_extremes, ldf_uptake, pulse_error,
                   ramp_k_effective, ramp_worst_error)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
BREAK = []   # (injected defect, claim, clean value, broken value, caught)
EPS = np.finfo(float).eps


def order_of(a, b, c, ratio=2.0):
    """Observed order from three values on a ladder, assuming ``ratio`` between rungs."""
    return float(np.log(abs(a - b) / abs(b - c)) / np.log(ratio))


def brk(row, metric, broken):
    """One injected defect: ``broken`` is what claim ``metric`` becomes with it."""
    caught = claims.breaks(row, metric, broken)
    BREAK.append((row, metric, claims[metric], broken, caught))

# %% [markdown]
# ## Background
#
# Model a packed adsorption column honestly and you have a problem inside a
# problem: a bed equation in the axial coordinate, and inside every particle a
# diffusion equation in the radial one. Solving the inner problem at every axial
# node and every time step is expensive, and in 1955 it was impossible.
#
# The shortcut is to keep only the particle's *mean* loading $\bar q$ and let it relax
# towards the surface value. The paper credits this form to Glueckauf and Coates
# (its Eq. 3, p. 1541), for which an empirical value of $14D/r^2$ had been recommended:
#
# $$
# \frac{\mathrm{d}\bar q}{\mathrm{d}t} = k\,(q^{*} - \bar q).
# $$
#
# The whole radial profile collapses into one number. The question the paper
# answers is what $k$ should be, and Glueckauf's answer is $k = 15D/r^2$. The rate is
# proportional to the difference $q^{*} - \bar q$: this is the *linear driving force* (LDF).
#
# The paper is careful about the limits: Glueckauf compares four candidate
# expressions and concludes that the LDF is "fully adequate" for linear or
# moderately curved isotherms ($K_d < 3$, with $K_d$ the distribution coefficient)
# held near equilibrium. For steeper fronts another expression follows the particle
# better, yet for the break-through curve of a column he finds the difference "hardly
# big enough to warrant the use of equations more complex than" the LDF, except for
# irreversible exchange ($K_d > 100$). The curves he shows for it belong to a front of
# constant shape (p. 1550). This page does not solve a column. It takes the
# hardest single change for the particle, a sudden step in surface concentration,
# and a gradual one, a linear rise, and puts numbers on both.

# %% [markdown]
# ## The published model
#
# **The real problem.** Diffusion into a sphere of radius $r$ with a step change
# of surface concentration to $q^{*}$ at $t = 0$:
#
# $$
# \frac{\partial q}{\partial t} = \frac{D}{r'^{2}}\frac{\partial}{\partial r'}
# \!\left(r'^{2}\frac{\partial q}{\partial r'}\right),
# \qquad \left.\frac{\partial q}{\partial r'}\right|_{0} = 0,
# \qquad q(r,t) = q^{*} .
# $$
#
# Its exact solution for the volume-mean loading is a classical series:
#
# $$
# \frac{\bar q}{q^{*}} = 1 - \frac{6}{\pi^{2}}\sum_{n=1}^{\infty}\frac{1}{n^{2}}
# \exp\!\left(-n^{2}\pi^{2}\,\tau\right),\qquad \tau = \frac{Dt}{r^{2}} .
# $$
#
# **Glueckauf's approximation** (his Eq. 24), written with $E = D/r^{2}$:
#
# $$
# \frac{\mathrm{d}\bar q}{\mathrm{d}(Et)} = 15\,(q^{*} - \bar q)
# \qquad\Longrightarrow\qquad
# \frac{\bar q}{q^{*}} = 1 - \mathrm{e}^{-15\tau}.
# $$
#
# **Where 15 comes from.** Assume the profile inside the particle is parabolic,
# $q = a + b(r'/r)^2$. Then $q^{*} - \bar q = \tfrac{2}{5}b$ while the surface
# flux gives $\mathrm{d}\bar q/\mathrm{d}t = 6Db/r^{2}$, and eliminating $b$
# leaves exactly $15D/r^{2}$. In a geometry with index $\nu$ ($\nu = 2$ sphere,
# $1$ long cylinder, $0$ slab) the same argument gives $(\nu+1)(\nu+3)$: 15, 8
# and 3. Glueckauf himself obtains 15 in another way, from a series expansion for a
# slowly changing surface concentration (his Eqs. 9, 10 and 3a); *Results* shows that
# the two agree, because such a surface makes the profile a parabola.
#
# **After a step no constant can be right at all times**, and that is structural rather
# than a matter of picking better. At short times the solute has only penetrated a thin
# shell, uptake grows as $\sqrt{\tau}$, and no exponential can match a square
# root: the implied coefficient diverges. At long times the exact solution decays
# into its slowest eigenmode, $\exp(-\pi^{2}\tau)$, so the coefficient tends to
# $\pi^{2} \approx 9.87$. The *Results* section measures where 15 sits between those
# two limits, and then does the same for a surface that keeps changing.

# %% [markdown]
# ## Parameters and assumptions
#
# **Assumptions:** a spherical particle; constant diffusivity; a prescribed surface
# concentration, either a step held constant thereafter or (one section of *Results*) a
# linear rise; no external film resistance; no coupling of the surface value to a bulk
# that the particle depletes.
#
# Everything is dimensionless. Lengths are in particle radii and time is
# $\tau = Dt/r^{2}$, so for the step **there are no parameters left at all**: one
# comparison between the exact solution and the LDF serves every particle. The linear
# rise adds one, its duration in units of $r^2/D$.
#
# **What serves as data.** The sources here are analytical: the series solution
# is exact, and $15D/r^2$ is a published approximation to it. This page is
# provenance tier 6, like [`B1.1`](../B1.1-thiele-weisz-hicks/) and
# [`F3.1`](../F3.1-hatta-regimes/). Glueckauf's Tables 3 to 5
# give the exact rate and four approximations for a surface concentration that
# approaches its final value as $1 - \mathrm{e}^{-kt}$, not for the step solved here, so
# they are not used.
#
# **Numerical parameters** (chosen, then measured in *Validation*): 200 uniform
# cells in $r'/r$, a backward-Euler step of $2\times10^{-5}$ in $\tau$, and the
# ten times $\tau = 0.001$ to $0.5$ at which the comparison is tabulated.

# %%
TAUS = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5])
N_R, DT = 200, 2e-5          # cells; backward-Euler step, in tau = D t / r^2

# %% [markdown]
# ## The data
#
# None to load: the reference is the analytic series above. It is summed to a
# **measured tail bound** rather than a fixed number of terms (*Validation 1*), and
# the check that matters is that the pymrm solution of the PDE converges onto it.

# %% [markdown]
# ## PyMRM implementation
#
# The particle is a sphere, so `nu=2` in `construct_div`: that single argument is
# the whole of the spherical geometry. The state has shape `(n_r, 1)` (space
# first, one field), the operator $(1/r'^2)\,\partial_{r'}(r'^2\,\partial_{r'})$
# and its boundary vector are assembled **once** from `construct_grad` and
# `construct_div`, and each boundary condition carries its physical equation in
# the code (outward normal).
#
# The problem is **linear with constant coefficients**, so a backward-Euler step
# is one linear solve with the constant matrix $I/\Delta\tau + J$, factorised once
# per step length (`scipy.sparse.linalg.splu`). A Newton iteration would converge
# in a single step, so `pymrm.newton` would add an iteration and nothing else;
# the linear solve is the right tool here.
#
# The volume-mean loading is what the LDF tracks, so the weights matter: they are
# the exact cell volumes, differences of $r'^3$, which sum to one **exactly** (the
# midpoint rule $3r_c'^2\,\Delta r'$ does not, and *Validation 4* uses that as a
# defect). The surface flux is read with `compute_boundary_values`, which gives
# the face value the operators transport, not a difference from the last cell
# centre.

# %%
p = Particle(n_r=N_R)
print(f"state shape {p.shape}, operator {p.jac.shape} with {p.jac.nnz} nonzeros (tridiagonal)")
print("boundary conditions as imposed:")
print(pymrm.describe_bc(p.bc, p.r_f))
WSUM = p.w.sum() - 1.0
print(f"\ncell-volume weights: |sum - 1| below 1e-14 (here {abs(WSUM):.1e})")
claims.bound("weights_sum_gap", abs(WSUM), max=1e-14, basis="identity",
             note="telescoping sum of r^3 differences")
brk("midpoint weights 3 r_c^2 dr (Particle(weights='midpoint'))", "weights_sum_gap",
    abs(Particle(n_r=N_R, weights="midpoint").w.sum() - 1.0))

PROD = p.march(TAUS, DT)
SER = crank_series(TAUS)
EX = 1.0 - SER["deficit"]
print(f"\nthe series needs {SER['n_terms']} terms at tau = {TAUS[0]} for a relative tail "
      f"bound below 1e-15 (here {SER['tail']:.1e}) on each sum")
rel = np.abs(PROD["mean"] / EX - 1.0)
print(f"\n{'tau':>7}{'series':>10}{'pymrm':>10}{'rel err':>11}{'LDF 15':>10}{'LDF err':>10}")
for t, e, n_, l in zip(TAUS, EX, PROD["mean"], ldf_uptake(TAUS)):
    print(f"{t:>7.3f}{e:>10.5f}{n_:>10.5f}{abs(n_ - e) / e:>11.2e}{l:>10.5f}"
          f"{(l - e) / e * 100:>9.1f}%")

# %% [markdown]
# ## Results
#
# ### The LDF against the sphere
#
# The left panel compares the uptake curves after a step. The right panel is why it matters: the parabolic profile gives the LDF its 15, and the
# dashed curve is the parabola that has the same mean loading as the profile at
# the instant the LDF's coefficient is exactly 15.

# %%
TAU15 = k_effective_crossing(15.0)          # the one tau at which k_eff = 15
Q15 = float(crank_uptake(TAU15)[0])
n15 = crank_series(TAU15)["n_terms"]
rho = np.linspace(0.0, 1.0, 2001)
q15 = crank_profile(rho, TAU15, n15)
b15 = 2.5 * (1.0 - Q15)                      # q = 1 - b (1 - rho^2) has mean 1 - 2b/5
parab15 = 1.0 - b15 * (1.0 - rho**2)
DEV15 = float(np.max(np.abs(q15 - parab15)))
pym15 = p.exact_in_time([TAU15])["profiles"][:, 0]
print(f"k_eff = 15 at tau = {TAU15:.4f}, where the particle is {Q15 * 100:.1f} % loaded")
print(f"the profile there (pymrm and series agree to {np.max(np.abs(pym15 - crank_profile(p.r_c, TAU15, n15))):.1e})"
      f" has centre loading {q15[0]:.1e}")
print(f"the parabola with the same mean and surface value has centre {parab15[0]:.3f}; "
      f"largest gap between the two {DEV15:.3f}")

tau_fine = np.logspace(-4, 0.1, 260)
n_fine = crank_series(tau_fine[0])["n_terms"]
ex_fine = crank_uptake(tau_fine, n_terms=n_fine)
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
axes[0].semilogx(tau_fine, ex_fine, color="k", lw=2.0, label="exact series")
axes[0].semilogx(tau_fine, ldf_uptake(tau_fine), color="tab:red", lw=1.7, ls="--",
                 label=r"Glueckauf LDF, $k=15$")
axes[0].semilogx(tau_fine, ldf_uptake(tau_fine, np.pi**2), color="tab:blue", lw=1.4, ls=":",
                 label=r"LDF with $k=\pi^2$ (slowest mode)")
axes[0].plot(TAUS, PROD["mean"], "o", ms=5, mfc="none", color="tab:green", mew=1.4,
             label="pymrm, sphere")
axes[0].set(xlabel=r"$\tau = Dt/r^2$", ylabel=r"$\bar q/q^*$", ylim=(0, 1.05),
            title="uptake into a sphere after a step")
axes[0].legend(fontsize=8, loc="upper left")
prof_taus = (0.002, 0.01, 0.05, 0.2)
for tau, col in zip(prof_taus, plt.cm.viridis(np.linspace(0.15, 0.85, 4))):
    axes[1].plot(p.r_c, PROD["profiles"][:, int(np.argmin(np.abs(TAUS - tau)))], color=col,
                 lw=1.8, label=fr"$\tau$={tau}")
axes[1].plot(p.r_c, pym15, color="tab:red", lw=2.0, label=fr"$\tau$={TAU15:.4f} ($k_\mathrm{{eff}}=15$)")
axes[1].plot(rho, parab15, color="tab:red", ls="--", lw=1.3, label="parabola, same mean")
axes[1].set(xlabel=r"$r'/r$", ylabel=r"$q/q^*$", ylim=(-0.5, 1.05),
            title="the profile the LDF replaces by a parabola")
axes[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
plt.show()

# %% [markdown]
# **What "15 is exact at one instant" means.** The coefficient the LDF would need,
# $k_{\mathrm{eff}} = (\mathrm{d}\bar q/\mathrm{d}\tau)/(1 - \bar q)$, equals 15
# when the *surface gradient* equals that of the parabola with the same mean. It
# does not mean the profile is parabolic: at that instant, $\tau = 0.0217$ with the
# particle 43 % loaded, the parabola that carries the particle's mean runs to a
# centre loading of $-0.42$, while the real centre is still empty (largest gap
# 0.417, printed above). The scan below measures the gap between the profile and
# the parabola of the same mean, in units of the unfilled fraction $1-\bar q$, at
# every time: the LDF's assumption is closest to true in the middle of the uptake,
# where $k_{\mathrm{eff}}$ is well below 15, and is no better met late in the
# uptake than at the instant of 15, because the profile settles into the
# first mode, not into a parabola.

# %%
ts = np.logspace(-3, 0, 121)
n_ts = crank_series(ts[0])["n_terms"]
q_ts = crank_uptake(ts, n_terms=n_ts)
# gap between the profile and the same-mean parabola, in units of the deficit 1 - qbar
dev_ts = np.array([np.max(np.abs(crank_profile(rho, t, n_ts)
                                 - (1.0 - 2.5 * (1.0 - q) * (1.0 - rho**2)))) / (1.0 - q)
                   for t, q in zip(ts, q_ts)])
i_min = int(np.argmin(dev_ts))
print("largest gap between the profile and the parabola with the same mean, over 1 - qbar:")
for t in (0.001, TAU15, 0.1, 1.0):
    j = int(np.argmin(np.abs(ts - t)))
    print(f"   tau = {ts[j]:.4f}   uptake {q_ts[j] * 100:5.1f} %   gap / (1 - qbar) {dev_ts[j]:.3f}")
print(f"on this scan the closest approach is at tau = {ts[i_min]:.3f} "
      f"(uptake {q_ts[i_min] * 100:.0f} %), gap / (1 - qbar) = {dev_ts[i_min]:.3f}, "
      f"where k_eff = {k_effective(ts[i_min], n_terms=n_ts)[0]:.1f}")

# %%
# The LDF error: its two extrema (zeros of its derivative) and its one crossing.
(t_lo, t_hi), (err_lo, err_hi) = ldf_error_extremes(15.0)
T_CROSS = ldf_crossing(15.0)
n_early = crank_series(1e-4)["n_terms"]
EARLY = float(1.0 - ldf_uptake(1e-4) / crank_uptake(1e-4, n_terms=n_early)[0])
print(f"under-prediction: largest {abs(err_lo):.4f} in qbar/q* at tau = {t_lo:.4f}")
print(f"the LDF crosses the exact curve at tau = {T_CROSS:.4f}")
print(f"over-prediction: largest {err_hi:.4f} at tau = {t_hi:.4f}")
print(f"at tau = 1e-4 the LDF is {EARLY * 100:.1f} % below the exact uptake, and the shortfall "
      "tends to 100 % as tau -> 0 (15 tau against 6 sqrt(tau/pi))")
claims.value("ldf_worst_abs_err", abs(err_lo), unit="-")
claims.value("ldf_worst_abs_err_tau", t_lo, unit="-")
claims.value("ldf_crossing_tau", T_CROSS, unit="-")
claims.value("ldf_over_prediction_tau", t_hi, unit="-")
claims.value("ldf_over_prediction_max", err_hi, unit="-")
claims.value("ldf_max_rel_err_early", EARLY, unit="-",
             note="relative shortfall at tau = 1e-4, the smallest tau of the scan")
claims.value("k_eff_equals_15_tau", TAU15, unit="-")
claims.value("uptake_at_k_eff_15", Q15, unit="-")
claims.value("profile_gap_at_k_eff_15", DEV15, unit="-")
_w = ldf_error_extremes(12.0)
_t12 = k_effective_crossing(12.0)
_n12 = crank_series(_t12)["n_terms"]
_q12 = float(crank_uptake(_t12)[0])
_dev12 = float(np.max(np.abs(crank_profile(rho, _t12, _n12) - (1.0 - 2.5 * (1.0 - _q12) * (1.0 - rho**2)))))
brk("LDF constant 12 instead of 15", "ldf_worst_abs_err", abs(_w[1][0]))
brk("LDF constant 12 instead of 15", "ldf_worst_abs_err_tau", _w[0][0])
brk("LDF constant 12 instead of 15", "ldf_over_prediction_max", _w[1][1])
brk("LDF constant 12 instead of 15", "ldf_crossing_tau", ldf_crossing(12.0))
brk("LDF constant 12 instead of 15", "ldf_over_prediction_tau", _w[0][1])
brk("LDF constant 60 instead of 15", "ldf_max_rel_err_early",
    float(1.0 - ldf_uptake(1e-4, 60.0) / crank_uptake(1e-4, n_terms=n_early)[0]))
brk("coefficient 12 instead of 15 (k_effective_crossing(12))", "k_eff_equals_15_tau", _t12)
brk("coefficient 12 instead of 15 (k_effective_crossing(12))", "uptake_at_k_eff_15", _q12)
brk("coefficient 12 instead of 15 (k_effective_crossing(12))", "profile_gap_at_k_eff_15", _dev12)

# %% [markdown]
# So the LDF with Glueckauf's 15 under-predicts the uptake after a step by
# at most $0.170$ (in $\bar q/q^*$) at $\tau = 0.0118$, crosses the exact curve at
# $\tau = 0.094$, and over-predicts by at most $0.036$ at $\tau = 0.178$. At
# $\tau = 0.0217$ (the instant at which 15 is the coefficient it would need) the
# particle is already 43 % loaded, and at $\tau = 10^{-4}$ the LDF is 96 % below
# the exact uptake, a shortfall that tends to 100 % as $\tau \to 0$, because
# 15$\tau$ cannot follow $6\sqrt{\tau/\pi}$.

# %% [markdown]
# ### The coefficient the LDF would need, instant by instant
#
# Glueckauf plots this ratio, $(\mathrm{d}\bar q/\mathrm{d}(Et))/(q^{*} - \bar q)$, against the
# loading: for a gradual rise of the surface concentration (his Fig. 2), for the rise
# $1 - \mathrm{e}^{-kt}$ at several values of $k$ (Figs. 3 and 4) and, as the limit of
# infinite $k$ in Fig. 4, for the step itself. The series of this page reproduces the five
# points he plots for the step to within the error of reading them off the printed figure,
# about 0.15 in the coefficient. Here the step is followed in time: **at each instant, what
# coefficient would the LDF have to use to be right?**
#
# $$
# k_{\mathrm{eff}}(\tau) = \frac{\mathrm{d}\bar q/\mathrm{d}\tau}{q^{*}-\bar q}
# $$
#
# If any single constant were correct, this would be flat. Both the deficit and
# its rate come straight from the series, so nothing is differentiated numerically
# and nothing is formed as $1 - (1 - \varepsilon)$, which loses all precision once
# the particle is nearly full. At short times a thin shell is penetrated,
# $\bar q \approx 6\sqrt{\tau/\pi}$, so
# $k_{\mathrm{eff}} \to 3/\sqrt{\pi\tau}$; at long times the first mode dominates,
# $k_{\mathrm{eff}} = \pi^2\,[1 + \tfrac34 \mathrm{e}^{-3\pi^2\tau} + \dots]$.

# %%
tau_k = np.logspace(-4, 0.6, 400)
k_eff = k_effective(tau_k, n_terms=n_fine)
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.loglog(tau_k, k_eff, color="tab:blue", lw=2.0, label=r"$k_{\mathrm{eff}}(\tau)$, step")
ax.loglog(tau_k, ramp_k_effective(tau_k), color="tab:orange", lw=2.0,
          label=r"$k_{\mathrm{eff}}(\tau)$, surface rising linearly (next section)")
ax.axhline(15.0, color="tab:red", lw=1.5, ls="--", label="Glueckauf 15 (parabolic profile)")
ax.axhline(np.pi**2, color="tab:green", lw=1.5, ls=":", label=r"$\pi^2$ = 9.87 (slowest eigenmode)")
early = tau_k < 3e-3
ax.loglog(tau_k[early], 3.0 / np.sqrt(np.pi * tau_k[early]), color="k", lw=1.1, ls="-.",
          label=r"thin shell, $3/\sqrt{\pi\tau}$")
ax.plot([TAU15], [15.0], "o", color="tab:red")
ax.set(xlabel=r"$\tau = Dt/r^2$", ylabel=r"$k_{\mathrm{eff}}\,r^2/D$", ylim=(5, 300),
       title="the coefficient the LDF would need, instant by instant")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

T_THIN = 1e-6
n_thin = crank_series(T_THIN)["n_terms"]
THIN = float(k_effective(T_THIN, n_terms=n_thin)[0] * np.sqrt(np.pi * T_THIN) / 3.0)
T_LATE = 0.5
K_LATE = float(k_effective(T_LATE)[0])
GAP_LATE = K_LATE / np.pi**2 - 1.0
print(f"thin shell: k_eff sqrt(pi tau)/3 = {THIN:.4f} at tau = {T_THIN:g} ({n_thin} terms)")
print(f"late: k_eff(tau = {T_LATE}) = {K_LATE:.7f}, pi^2 = {np.pi**2:.7f}; "
      f"k_eff/pi^2 - 1 = {GAP_LATE:.3e} against the first correction "
      f"3/4 exp(-3 pi^2 tau) = {0.75 * np.exp(-3 * np.pi**2 * T_LATE):.3e}")
print(f"below tau = 1e-3 it exceeds {k_effective(1e-3)[0]:.0f} and is still climbing")
claims.bound("k_eff_thin_shell_ratio", THIN, min=1.0, max=1.01, basis="theory",
             note="k_eff sqrt(pi tau)/3 tends to 1 from above (qbar ~ 6 sqrt(tau/pi))")
claims.value("k_eff_gap_pi2", GAP_LATE, unit="-")
claims.value("long_time_decay_constant", K_LATE, rtol=1e-3, unit="-")
_n3 = 3
brk("series cut at three terms", "k_eff_thin_shell_ratio",
    float(k_effective(T_THIN, n_terms=_n3, rtol=np.inf)[0] * np.sqrt(np.pi * T_THIN) / 3.0))
brk("series cut at one term (only the slowest mode)", "k_eff_gap_pi2",
    float(k_effective(T_LATE, n_terms=1, rtol=np.inf)[0] / np.pi**2 - 1.0))
brk("decay constant read early, at tau = 0.05", "long_time_decay_constant",
    float(k_effective(0.05)[0]))

# %% [markdown]
# So after a step 15 is the coefficient the particle needs at **one instant**,
# $\tau = 0.0217$ with the particle 43 % loaded, and there it is a statement about
# the surface gradient, not about the profile. Before it the true coefficient is
# higher, and at short times it is $3/\sqrt{\pi\tau}$, without bound; after it the coefficient
# settles towards $\pi^2 = 9.87$, which it reaches to within about
# $3\times10^{-7}$ (relative) by $\tau = 0.5$.
#
# ### Why 15 works: a surface that changes gradually
#
# The step is the wrong place to look for the reason the 15 works. Glueckauf derives it
# for a surface concentration that changes gradually (p. 1543): for $Et > 0.1$ his
# Eq. (10) is
#
# $$
# \frac{\mathrm{d}\bar q}{\mathrm{d}(Et)} = \pi^2 (q^{*} - \bar q)
# + \left(1 - \frac{\pi^2}{15}\right)\frac{\mathrm{d}q^{*}}{\mathrm{d}(Et)}
# $$
#
# plus smaller terms, and when the mean follows the surface at the same rate,
# $\mathrm{d}\bar q = \mathrm{d}q^{*}$, this becomes $15\,(q^{*} - \bar q)$. A surface
# that rises linearly in time reaches exactly this limit. The next cell takes that
# surface twice: from the time integral of the series above, and with the pymrm sphere,
# whose surface value is then a function of time.

# %%
T_RAMP, DT_RAMP = 1.0, 1e-3


def ramp_sphere(pt, tau, dt=DT_RAMP):
    """k_eff and the gap to the same-mean parabola (over q* - qbar), pymrm, q* = tau."""
    res = pt.march([tau - dt, tau], dt, surface=lambda t: t)
    deficit = tau - res["mean"][1]
    parabola = tau - 2.5 * deficit * (1.0 - pt.r_c**2)
    return (float((res["mean"][1] - res["mean"][0]) / dt / deficit),
            float(np.max(np.abs(res["profiles"][:, 1] - parabola)) / deficit))


K_RAMP = float(ramp_k_effective(T_RAMP)[0])
k_pym, PAR_GAP = ramp_sphere(p, T_RAMP)
KGAP = abs(k_pym / K_RAMP - 1.0)
print("surface rising linearly, q* = tau:")
for t in (0.1, 0.3, 0.5, 1.0):
    print(f"   tau = {t:.1f}   k_eff {ramp_k_effective(t)[0]:7.3f}   (after a step {k_effective(t)[0]:7.3f})")
print(f"pymrm at tau = {T_RAMP:g}: k_eff = {k_pym:.4f}; relative gap to the series below 1e-3 (here {KGAP:.1e})")
print(f"gap between that profile and the parabola with the same mean, over q* - qbar: below 1e-3 (here {PAR_GAP:.1e})")
claims.value("k_eff_ramp", K_RAMP, rtol=1e-3, unit="-")
claims.bound("k_eff_ramp_pymrm_gap", KGAP, max=1e-3, basis="chosen",
             note="relative gap between the pymrm sphere and the series, q* = tau at tau = 1")
claims.bound("ramp_parabola_gap", PAR_GAP, max=1e-3, basis="chosen",
             note="profile against the same-mean parabola, over q* - qbar, q* = tau at tau = 1")
brk("a step instead of a linear rise", "k_eff_ramp", float(k_effective(T_RAMP)[0]))
brk("geometry index 1 in construct_div for a sphere (nu_div=1)", "k_eff_ramp_pymrm_gap",
    abs(ramp_sphere(Particle(N_R, nu_div=1), T_RAMP)[0] / K_RAMP - 1.0))
brk("linear rise read early, at tau = 0.05", "ramp_parabola_gap", ramp_sphere(p, 0.05)[1])

print("\nsurface rising linearly from 0 to 1 over a time T, then constant:")
print("   T D/r^2   largest LDF error in the mean, as a fraction of the rise")
for T in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0):
    print(f"   {T:7.1f}   {ramp_worst_error(T):.4f}")
ERR_RAMP = ramp_worst_error(1.0)
claims.value("ramp_worst_err_T1", ERR_RAMP, unit="-")
brk("LDF constant 12 instead of 15", "ramp_worst_err_T1", ramp_worst_error(1.0, 12.0))

# Two consequences of the step error: a pulse, and a diffusivity read with the 15.
L_PULSE = float(t_hi - t_lo)
ERR_PULSE = pulse_error(t_hi, L_PULSE)
D_RATIO = half_uptake_diffusivity_ratio()
print(f"\npulse of length {L_PULSE:.3f} r^2/D: LDF error {ERR_PULSE:.3f}, against {abs(err_lo):.3f} for one step")
print(f"D read with the 15 from the half-uptake time of a step: {D_RATIO:.2f} times the true D")
claims.value("pulse_length", L_PULSE, unit="-")
claims.value("pulse_worst_err", ERR_PULSE, unit="-")
claims.value("half_uptake_D_ratio", D_RATIO, unit="-")
brk("LDF constant 12 instead of 15", "pulse_length", float(_w[0][1] - _w[0][0]))
brk("pulse of length 1 (the particle is full when it ends)", "pulse_worst_err",
    pulse_error(1.0 + t_lo, 1.0))
brk("LDF constant 12 instead of 15", "half_uptake_D_ratio", half_uptake_diffusivity_ratio(12.0))

# %% [markdown]
# On the rising surface the coefficient settles at 15.00 and the profile becomes the
# parabola. After a step the surface no longer changes, the second term of Eq. (10) is
# zero, and the coefficient settles at $\pi^2$, not at 15. Glueckauf's condition
# for the 15 is "close enough to equilibrium that, in the first approximation, we can
# replace" $\mathrm{d}q^{*}/\mathrm{d}(Et)$ by $\mathrm{d}\bar q/\mathrm{d}(Et)$ (p. 1543): the
# mean must change at the same rate as the surface. A small difference $q^{*} - \bar q$ is
# not enough. At the end of a step uptake that difference is small too, but the surface
# stands still while the mean still changes, so the condition is not met and 15 is wrong.
#
# So 15 is good when the surface changes slowly compared with $r^2/D$, as in a broad
# front. With a linear rise over $r^2/D$ the largest error in the mean loading is 0.0082
# of the rise, against 0.170 for the step, and it falls in inverse proportion to the
# duration (the table above, for every duration listed).
#
# For a front that is steep on the scale of $r^2/D$ the particle rate is wrong by tens of
# percent, as here for the step. Glueckauf's Fig. 5 shows how much of that reaches a
# break-through curve at $K_d = 10$: by his judgement little, above all at the
# break-through point; in the middle of the front the LDF curve (B) lies visibly below his
# near-theoretical curve (D).

# %% [markdown]
# ## Validation
#
# Five checks: the reference series against itself and against the discretisation,
# the discretisation against its own refinement in space and in time, a flux
# balance, and the geometry argument. The break table at the end of the section
# lists every defect injected and what it did.
#
# ### 1. The series, summed to a measured tail bound
#
# The terms $t_n = \mathrm{e}^{-n^2\pi^2\tau}/n^2$ have ratios $t_{m+1}/t_m$ that
# decrease with $m$, so the tail after $N$ terms is at most
# $t_{N+1}/(1 - t_{N+2}/t_{N+1})$. The number of terms is the smallest for which
# that bound, relative to each sum, is below $10^{-15}$ at the smallest $\tau$
# asked for. The independent check that the series itself is right is the
# discretised problem: solved exact in time (an eigendecomposition of the same
# operator, so the only error left is spatial) and extrapolated in $n_r$.

# %%
for t in (1e-6, 1e-4, 1e-3, 0.5, 4.0):
    s = crank_series(t)
    print(f"tau = {t:<7g} {s['n_terms']:5d} terms, relative tail bound below 1e-15 (here {s['tail']:.1e})")
TAIL = max(crank_series(TAUS)["tail"], crank_series(1e-4)["tail"], crank_series(1e-6)["tail"])
claims.bound("series_tail_bound", TAIL, max=1e-15, basis="tolerance",
             note="relative tail bound of both sums at the requested rtol 1e-15")
brk("series cut at 20 terms", "series_tail_bound", float(crank_tail(TAUS, 20).max()))

NS_X = (100, 200, 400, 800)
SP = {n: Particle(n).exact_in_time(TAUS)["mean"] for n in NS_X}
OBS_X = [observed_orders(lambda n, j=j: SP[n][j], NS_X) for j in range(len(TAUS))]
LIMIT = np.array([o["extrapolated"] for o in OBS_X])
GAP_SERIES = float(np.max(np.abs(LIMIT / EX - 1.0)))
print(f"\nspatial limit of the discretisation (exact in time, extrapolated in n_r) against the series:"
      f"\n   worst relative gap over the ten times: below 1e-6 (here {GAP_SERIES:.1e})")
claims.bound("series_vs_pymrm_limit", GAP_SERIES, max=1e-6, basis="chosen",
             note="Richardson-extrapolated spatial limit against the series, ten times; "
                  "set an order of magnitude above the measured gap")
_bad = [observed_orders(lambda n, j=j: Particle(n, nu_div=1).exact_in_time(TAUS)["mean"][j],
                        (100, 200, 400))["extrapolated"] for j in range(len(TAUS))]
brk("geometry index 1 in construct_div for a sphere (nu_div=1)", "series_vs_pymrm_limit",
    float(np.max(np.abs(np.array(_bad) / EX - 1.0))))

# %% [markdown]
# ### 2. Refinement in space
#
# The solution of the discretised problem is compared with itself on nested grids
# (`pymrm.checks.observed_orders`), which needs no reference, and the time is
# taken **exact** (the eigendecomposition route) so that the step does not enter.
# Every one of the ten times is checked separately. The finest difference must
# also be well above the round-off floor of the eigen route,
# $\mathrm{cond}(V)\,\varepsilon$ with $V$ the eigenvector matrix, or the order is
# fitted to noise.

# %%
print("   tau     orders (100,200,400,800)      finest triple")
ORD_X = []
for j, t in enumerate(TAUS):
    o = OBS_X[j]["orders"]
    ORD_X.append(o[-1])
    print(f"{t:>7.3f}   " + "  ".join(f"{x:5.3f}" for x in o) + f"      {o[-1]:5.3f}")
DEV_X = float(np.max(np.abs(np.array(ORD_X) - 2.0)))
COND_V = float(np.linalg.cond(Particle(800).spectrum()[1]))
FIN_X = float(np.min([abs(SP[800][j] - SP[400][j]) / SP[800][j] for j in range(len(TAUS))]) / (COND_V * EPS))
print(f"\nworst departure of the finest-triple order from 2: {DEV_X:.3f}, below 0.2")
print(f"smallest finest relative difference over round-off floor cond(V) eps (cond(V) = {COND_V:.0f}): above 1e3 (here {FIN_X:.1e})")
claims.bound("grid_order_worst_dev", DEV_X, max=0.2, basis="theory",
             note="|observed order - 2| at the finest triple, worst of ten times, midpoint "
                  "scheme with a Dirichlet face value")
claims.bound("grid_finest_over_roundoff", FIN_X, min=1e3, basis="theory",
             note="finest relative difference over cond(V) eps, smallest of ten times")
_m300 = Particle(300).exact_in_time(TAUS)["mean"]
_bad_ord = [order_of(SP[100][j], SP[200][j], _m300[j]) for j in range(len(TAUS))]
brk("ladder 100, 200, 300 read as a ratio of 2", "grid_order_worst_dev",
    float(np.max(np.abs(np.array(_bad_ord) - 2.0))))
_g4 = {n: Particle(n).exact_in_time([4.0])["mean"][0] for n in (400, 800)}
# the difference is zero or one ulp depending on the kernel: floor it at one ulp
brk("ladders read at tau = 4, mean 1 to round-off", "grid_finest_over_roundoff",
    max(abs(_g4[800] - _g4[400]), EPS) / _g4[800] / (COND_V * EPS))

# %% [markdown]
# ### 3. Refinement in time
#
# At fixed $n_r = 200$ the backward-Euler march is refined from 10 to 80 steps per
# $10^{-3}$ of $\tau$ (the production step is 50), again by successive
# differences. The semi-discrete value (exact in time) is the limit the ladder
# should approach, so the share of the total error that is the step follows.

# %%
NS_T = (10, 20, 40, 80)
TM = {m: p.march(TAUS, 1e-3 / m)["mean"] for m in NS_T}
OBS_T = [observed_orders(lambda m, j=j: TM[m][j], NS_T) for j in range(len(TAUS))]
print("   tau     orders (10,20,40,80)       finest")
for j, t in enumerate(TAUS):
    o = OBS_T[j]
    print(f"{t:>7.3f}   " + "  ".join(f"{x:5.3f}" for x in o["orders"]) + f"      {o['orders'][-1]:5.3f}")
EXTRAP = max(abs(o["extrapolated"] / SP[200][j] - 1) for j, o in enumerate(OBS_T))
print(f"\nthe ladder's Richardson limit against the value exact in time: below 1e-5 (here {EXTRAP:.1e})")
DEV_T = float(max(abs(o["orders"][-1] - 1.0) for o in OBS_T))
FIN_T = float(np.min([abs(TM[80][j] - TM[40][j]) / TM[80][j] for j in range(len(TAUS))])
              / (int(0.5 / (1e-3 / 80)) * EPS))
print(f"\nworst departure of the finest-triple order from 1 (backward Euler): below 0.1 (here {DEV_T:.3f})")
print(f"smallest finest relative difference over round-off floor (n_steps eps): above 1e3 (here {FIN_T:.1e})")
claims.bound("time_order_worst_dev", DEV_T, max=0.1, basis="theory",
             note="|observed order - 1| at the finest triple, backward Euler, worst of ten times")
claims.bound("dt_finest_over_roundoff", FIN_T, min=1e3, basis="theory",
             note="finest relative difference over n_steps eps, smallest of ten times")
_tm30 = p.march(TAUS, 1e-3 / 30)["mean"]
_bad_t = [order_of(TM[10][j], TM[20][j], _tm30[j]) for j in range(len(TAUS))]
brk("ladder 10, 20, 30 read as a ratio of 2", "time_order_worst_dev",
    float(max(abs(o - 1.0) for o in _bad_t)))
_t4 = {m: p.march([4.0], 1e-3 / m)["mean"][0] for m in (40, 80)}
brk("ladders read at tau = 4, mean 1 to round-off", "dt_finest_over_roundoff",
    max(abs(_t4[80] - _t4[40]), EPS) / _t4[80] / (int(0.5 / (1e-3 / 80)) * EPS))

# Where the production error comes from, at the worst time.
J0 = 0
tot, spa = abs(PROD["mean"][J0] / EX[J0] - 1), abs(SP[200][J0] / EX[J0] - 1)
SHARE = abs(PROD["mean"][J0] / SP[200][J0] - 1) / tot
print(f"\nat tau = {TAUS[J0]}: total error {tot:.2e}, spatial part {spa:.2e}, "
      f"the step is {SHARE * 100:.0f} % of it")
claims.value("time_error_share_tau1e3", SHARE, unit="-")
claims.value("spatial_err_tau1e3", spa, unit="-")
brk("25 cells instead of 200 (spatial error comparable to the step's)", "time_error_share_tau1e3",
    abs(Particle(25).march(TAUS[:1], DT)["mean"][0] / Particle(25).exact_in_time(TAUS[:1])["mean"][0] - 1)
    / abs(Particle(25).march(TAUS[:1], DT)["mean"][0] / EX[0] - 1))
brk("25 cells instead of 200 (spatial error comparable to the step's)", "spatial_err_tau1e3",
    abs(Particle(25).exact_in_time(TAUS[:1])["mean"][0] / EX[0] - 1))

print("\n   n_r    rel err vs the series at tau = 0.05 (production step)   ratio")
_prev = None
for n in (25, 50, 100, 200, 400):
    _e = abs(Particle(n).march(TAUS[5:6], DT)["mean"][0] / EX[5] - 1)
    print(f"{n:>5}    {_e:.2e}" + ("" if _prev is None else f"{_prev / _e:>52.2f}"))
    _prev = _e

WORST = float(rel.max())
N400 = float(abs(Particle(400).march(TAUS[5:6], DT)["mean"][0] / EX[5] - 1))
print(f"\nproduction march (n_r = {N_R}, dt = {DT:g}) against the series: worst {WORST:.2e} "
      f"at tau = {TAUS[int(rel.argmax())]}; at tau = 0.05 on 400 cells: {N400:.2e}")
claims.value("solver_worst_rel_err", WORST, unit="-")
claims.value("solver_rel_err_n400", N400, unit="-")
_bd = Particle(N_R, nu_div=1).march(TAUS, DT)["mean"]
brk("geometry index 1 in construct_div for a sphere (nu_div=1)", "solver_worst_rel_err",
    float(np.max(np.abs(_bd / EX - 1.0))))
brk("geometry index 1 in construct_div for a sphere (nu_div=1)", "solver_rel_err_n400",
    float(abs(Particle(400, nu_div=1).march(TAUS[5:6], DT)["mean"][0] / EX[5] - 1)))

# %% [markdown]
# Refining $n_r$ alone against the series stalls, because the backward-Euler step
# then dominates; at the worst time, 97 % of the error is the step. That is a
# property of the step, not of the grid, and the two ladders above separate them.
# The table shows the stall at $\tau = 0.05$ (production step).
#
# ### 4. A flux balance
#
# Because the weights are the cell volumes and the divergence is conservative, the
# increase of the mean over a step is **exactly** $(\nu+1)\,\Delta\tau$ times the
# surface flux that step: the mean-loading equation is the integral of the flux
# the operators transported. It holds for any backward-Euler step, so it checks
# the weights, the geometry index and the flux reading, not the physics.

# %%
def balance_gap(pt, tau_end=0.05, dt=DT):
    """Largest gap between the mean and the time integral of the surface flux."""
    res = pt.march(np.array([tau_end]), dt, keep=True)
    means = pt.mean(res["states"])
    cum = (pt.nu + 1) * dt * np.cumsum(pt.surface_flux(res["states"]))
    return float(np.max(np.abs(means - cum)))


BAL = balance_gap(p)
print(f"max |mean(tau) - (nu+1) integral of the surface flux| over 2500 steps: below 1e-12 (here {BAL:.1e})")
claims.bound("flux_balance_gap", BAL, max=1e-12, basis="identity",
             note="exact for backward Euler with cell-volume weights and the face flux")
brk("midpoint weights (Particle(weights='midpoint'))", "flux_balance_gap",
    balance_gap(Particle(N_R, weights="midpoint")))
brk("geometry index 1 in construct_div (nu_div=1)", "flux_balance_gap",
    balance_gap(Particle(N_R, nu_div=1)))
brk("flux from the last cell centre (Particle(flux_from='cell'))", "flux_balance_gap",
    balance_gap(Particle(N_R, flux_from="cell")))

# %% [markdown]
# ### 5. The geometry argument and the other particle shapes
#
# The same class with `nu=1` or `nu=0` is a long cylinder or a slab. Their slowest
# mode decays at $j_{0,1}^2 = 5.783$ and $(\pi/2)^2 = 2.467$ (the sphere's is
# $\pi^2$), and the discrete operator's lowest eigenvalue reproduces each at the
# second order of the scheme. The parabolic-profile constants follow from the
# argument in *The published model*, $(\nu+1)(\nu+3)$.

# %%
LAM_EXACT = {2: np.pi**2, 1: float(jn_zeros(0, 1)[0] ** 2), 0: (np.pi / 2) ** 2}
LAM_ERR = {}
print(f"{'nu':>3}{'shape':>10}{'lowest eigenvalue':>20}{'exact':>10}{'rel err':>11}{'parabolic constant':>20}")
for nu, name in ((2, "sphere"), (1, "cylinder"), (0, "slab")):
    lam1 = Particle(N_R, nu=nu).spectrum()[0][0]
    LAM_ERR[nu] = abs(lam1 / LAM_EXACT[nu] - 1)
    print(f"{nu:>3}{name:>10}{lam1:>20.5f}{LAM_EXACT[nu]:>10.5f}{LAM_ERR[nu]:>11.1e}{ldf_constant(nu):>20.0f}")
claims.value("lambda1_worst_rel_err", max(LAM_ERR.values()), unit="-")
claims.exact("ldf_constant_sphere", ldf_constant(2), note="(nu + 1)(nu + 3) at nu = 2")
claims.exact("ldf_constant_cylinder", ldf_constant(1))
claims.exact("ldf_constant_slab", ldf_constant(0))
for nu, name in ((2, "sphere"), (1, "cylinder"), (0, "slab")):
    _wrong = nu + 1 if nu < 2 else 1
    brk(f"geometry index {_wrong} in construct_div for the {name}", "lambda1_worst_rel_err",
        max(abs(Particle(N_R, nu=nu, nu_div=_wrong).spectrum()[0][0] / LAM_EXACT[nu] - 1),
            0.0))
    brk(f"parabola of geometry {_wrong} for the {name}", f"ldf_constant_{name}", ldf_constant(_wrong))

# %% [markdown]
# ### The break table

# %%
print(f"{'injected defect':<66} {'claim':<28} {'clean':>11} {'broken':>11}  caught")
for row, metric, clean, broken, caught in BREAK:
    if claims.metrics[metric]["kind"] == "bound":
        shown, br = f"(here {clean:.3g})", f"{float(broken):.3g}"
    else:
        shown, br = f"{float(clean):11.5g}", f"{float(broken):11.5g}"
    print(f"{row[:66]:<66} {metric[:28]:<28} {shown:>11} {br:>11}  {'yes' if caught else 'NO'}")
_caught = {mt for _, mt, _, _, c in BREAK if c}
_open = sorted(k for k in claims.metrics if k not in _caught and not claims.metrics[k].get("structural"))
print(f"\n{len(BREAK)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(_open) or 'none'}")
print("rows that do not fail their claim: "
      + ("; ".join(f"{r} -> {mt}" for r, mt, _, _, c in BREAK if not c) or "none"))

# %% [markdown]
# ## What pymrm adds
#
# **Nothing to the answer.** Everything this page concludes about the LDF (where
# 15 is exact, how it fails, the thin-shell and slowest-mode limits, the linear rise)
# comes from the closed-form series, which uses no pymrm; the pymrm sphere confirms it.
#
# **What the pymrm solve is for.** It is the *inner problem of a coupled column*,
# which has no closed form once the isotherm is nonlinear or the diffusivity
# varies: when the surface value tracks a bulk the particle is depleting, the LDF
# is the usual shortcut and the sphere has to be solved. This page shows that the
# discretisation of that inner problem is consistent, with its measured
# errors: second order in space (within 0.2 of 2 at every tabulated time),
# first order in time, an exact flux balance, and a geometry index (`nu`) that
# is a one-argument change. It also shows the cost of the plain backward-Euler
# step: at $\tau = 0.001$ it is 97 % of the error. The operators, the boundary
# conditions with their outward normal, the face-value flux and the checks
# (`observed_orders`, `find_roots`) are pymrm's; the coupled column itself is not
# solved here.

# %% [markdown]
# ## Reuse
#
# **The particle is the reusable part.** `Particle` is a bare transient
# diffusion solve; its `surface_flux` holds for a surface value of 1 only.
# `nu=1` is a long cylinder of radius $r$ and `nu=0` a slab of half-thickness $r$, open on
# both faces, with parabolic-profile constants 8 and 3 and slowest-mode constants 5.783
# and 2.467 (*Validation 5*).
#
# **Coupling it to a column.** In a real breakthrough calculation the surface
# value $q^*$ is not fixed: it tracks a bulk concentration that the particle is
# itself depleting. That is the `S8` nested coupling. Keep a surface condition that has
# the bulk value on its right-hand side: the loading in equilibrium with the bulk or, with a
# film, a film condition ($D\,\partial q/\partial r' + (k_f/K)\,q = k_f c$ for a linear
# isotherm $q = Kc$, with $q$ per volume of particle and $c$ per volume of fluid). Pass that value as an external unknown (`shapes_d` in
# `construct_grad`), and subtract the uptake of the particles from the bed balance: per
# volume of particles it is $(\nu+1)D/r$ times $\partial q/\partial r'$ at the surface. With a
# constant $D$ and a linear isotherm these operators are assembled once.
# [`J1.8`](../J1.8-grm-labelled-protein-breakthrough/) solves a column in this way, with a
# film and a resolved bead at every position. This page is the inner problem of such a
# column, and the LDF is what lets it be skipped.
#
# **When you can use the shortcut.** What counts is how fast the surface value changes
# compared with $r^2/D$, not how far the particle is from equilibrium. If it changes over
# a time long compared with $r^2/D$, as in a broad front with a linear or mildly curved
# isotherm, 15 is the right constant. If it jumps, the errors of the step apply in full,
# also for a small step close to equilibrium, because the problem is linear.
#
# - Do not take $D$ from a step-uptake experiment with the 15: read at half uptake, it
#   comes out at 1.51 times the true value. Fit the series instead, if the surface
#   concentration stays constant during the uptake and the film resistance is negligible.
# - Repeated steps, as in a fast pressure-swing cycle, can be worse than one step: a pulse
#   that lasts $0.166\,r^2/D$ gives an error of up to 0.206 of the pulse height. Solve the sphere there.
# - For a steep front in a long column, see what Glueckauf found for the break-through curve
#   (*Background*). The curves he shows for it (his Fig. 5, $K_d = 10$) belong to a front that
#   travels with a constant shape. In a short bed the front is still close to the jump at the
#   inlet: solve the sphere there. Short means that the feed saturates the bed in a time well
#   below $r^2/D$. That time is the amount the particles of the bed take up at the feed concentration, divided by
#   the amount fed per unit of time. It is not the residence time of the fluid. This page does
#   not test a column.
#
# **Related pages.** [`B1.1`](../B1.1-thiele-weisz-hicks/) (steady diffusion with
# reaction in a catalyst pellet),
# [`J1.8`](../J1.8-grm-labelled-protein-breakthrough/) (a column with a resolved bead at
# every position),
# [`J1.1`](../J1.1-langmuir-isotherm/) (the Langmuir isotherm),
# [`J1.7`](../J1.7-rosen-solid-diffusion-breakthrough/) (the coupled linear column with
# diffusion in spheres, in closed form).
#
# **Cite the source, not this page:** Glueckauf, E., *Theory of chromatography.
# Part 10. Formulae for diffusion into spheres and their application to
# chromatography*, Trans. Faraday Soc. **51** 1540-1551 (1955),
# [doi:10.1039/TF9555101540](https://doi.org/10.1039/TF9555101540)

# %%
# Numbers stated in the Markdown cells, each checked against its claim.
PROSE = [("0.0217", "k_eff_equals_15_tau"), ("43 %", "uptake_at_k_eff_15"),
         ("0.417", "profile_gap_at_k_eff_15"), ("0.170", "ldf_worst_abs_err"),
         ("0.0118", "ldf_worst_abs_err_tau"), ("0.094", "ldf_crossing_tau"),
         ("0.036", "ldf_over_prediction_max"), ("0.178", "ldf_over_prediction_max"),
         ("96 %", "ldf_max_rel_err_early"), ("9.87", "long_time_decay_constant"),
         ("3e-7", "k_eff_gap_pi2"), ("0.42", "profile_gap_at_k_eff_15"),
         ("97 %", "time_error_share_tau1e3"), ("0.0082", "ramp_worst_err_T1"),
         ("15.00", "k_eff_ramp"), ("0.166", "pulse_length"), ("0.206", "pulse_worst_err"),
         ("1.51", "half_uptake_D_ratio")]
PROSE = [(lit, name) if name != "ldf_over_prediction_max" or lit != "0.178"
         else (lit, "ldf_over_prediction_tau") for lit, name in PROSE]
for _lit, _name in PROSE:
    claims.says(_lit, _name)
print(f"{len(PROSE)} prose literals checked against {len({n for _, n in PROSE})} claims")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

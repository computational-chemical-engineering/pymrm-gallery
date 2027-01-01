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
# title: "MSMR open-circuit potential (Verbrugge et al. 2017): what one diffusion coefficient looks like in a potential-step experiment"
# description: "The open-circuit potential of an insertion electrode as a sum of galleries, rebuilt from the paper's parameter table, and simulated potential steps on a sphere of Table I graphite: with one constant lithium-vacancy coefficient the diffusivity that is read still changes with the potential and the direction of the step, and for 10 mV steps, read when half of the charge has passed, dividing by a weighted mean of the thermodynamic factor returns the constant within 5 %, if the surface is at equilibrium and the equilibrium curve is known exactly."
# categories: [sec:J, struct:S4, tier:T3, data:tier2]
# date: 2026-12-23
# ---
#
# # MSMR open-circuit potential (Verbrugge et al. 2017): what one diffusion coefficient looks like in a potential-step experiment
#
# **Catalog ID:** `J3.48` · **Structures:** `S4` · **Tier:** T3
#
# The diffusivity of lithium in graphite, the usual negative electrode of a lithium-ion battery, can be measured by changing the electrode
# potential in small steps and timing the charge that follows each step. **Even when the diffusion coefficient $D_0$ that multiplies the
# chemical driving force is constant, such a measurement on graphite reads a value that changes with the potential and with the direction of
# the step.** In simulated 10 mV steps on a sphere between 0.05 and 0.25 V, with the equilibrium curve (potential against lithium content) that
# Verbrugge et al. (2017) fitted to graphite and read when half of the charge has passed, the value varies 39- to 57-fold, and a step and its
# reverse differ by up to a factor of 2.85 (four series of steps at 298 K, each from another starting potential). Dividing by a mean over the step of the thermodynamic factor, which is Fick's diffusivity over $D_0$ and follows from the curve,
# returns $D_0$ within 5 % if the mean is weighted towards the end composition of the step, the surface is at equilibrium and the curve is known exactly; an error of 1 mV in
# potential can already put it more than 30 % off. A slow surface reaction without any diffusion resistance gives the same two effects, so
# they do not show that $D_0$ is constant.
#
# The open-circuit potential is Table I of the paper. $D_0$ is the constant lithium-vacancy coefficient of the flux law of Baker and
# Verbrugge (2012), who concluded that all of the variation of the measured diffusivity of graphite, "over two orders of magnitude", can be accounted for by
# including chemical potentials, with a coefficient that is approximately constant (p. A1348). A mean of the diffusivity weighted with a
# power of the distance from the starting composition is given by Crank (1956, The Mathematics of Diffusion, section 11.7, p. 256), with
# exponents of 2/3 and 0.85 for the initial rates of sorption and desorption. This page applies such a mean to potential steps on this
# table, for a sphere read at half uptake, with exponent 1. The temperature is
# 298 K and the stress is zero. The thermodynamic factor varies by a factor of 71 between 0.05 and 0.25 V; this is the printed curve
# rewritten, not a measurement. The exponent was chosen on these simulations; on four staircases the corrected single steps lie
# between 0.96 and 1.03 $D_0$. A reading from the long-time slope is not corrected this way. The surface reaction alone, with a rate
# coefficient that does not depend on composition, gives a raw spread of 124 or more and a largest direction ratio of 2.38 or more on
# each of the four staircases.
#
# Verbrugge and co-workers write the open-circuit potential as a sum of galleries (multi-species, multi-reaction, MSMR) and derive the
# chemical-potential gradient that a diffusion equation needs. This page rebuilds the model from the printed table, computes the
# factor between a constant coefficient and Fick's law, and solves the potential steps with pymrm.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.7"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J3.48-msmr-open-circuit-potential"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_coefficient_matrix, newton,
# checks.find_roots and checks.observed_orders. numpy and scipy: the isotherm and the quadratures.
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
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:fmt>>`` is filled from ``v``, so they cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# Lithium in an insertion electrode is often described by Fick's law with one diffusivity per electrode, as in `J3.5` and `J3.17`. Measured
# apparent diffusivities vary with composition; Chen et al. (2020), the source of `J3.17`, print averages of such values in their Table V (p. 14).
# Part of such a variation can be thermodynamic: the driving force is the gradient of the chemical potential, and on a potential plateau a
# large change in composition goes with a small change in chemical potential.
#
# **What the paper says.** "For diffusion phenomena, we will need (i) to calculate the Darken factor" (p. E3246). It derives Eq. 29 as "what is needed to write a
# single diffusion equation based on chemical potential or the open-circuit voltage" (p. E3247), and repeats in its conclusions that "a
# single diffusion equation can be employed" (p. E3252). It also reports that potential-step (PITT) data on graphite "could be well
# described using a Darken factor with only one fit diffusion constant" in its Ref. 7 (p. E3247), and it warns that the galleries may leave
# equilibrium at high current (p. E3247). It gives no value or plot of the factor for the total occupancy and says nothing on
# finite steps.
#
# **What the earlier paper already shows.** That Ref. 7, Baker and Verbrugge (2012, doi 10.1149/2.002208jes), prints the Fick diffusivity
# of this page, $-x(1-x)\,D\,(F/RT)\,dU/dx$ (Eq. 28, p. A1345), for an earlier fit of the potential of graphite. With one constant
# $D = 2\times10^{-10}$ cm²/s, fitted at 298 K, they set it beside the potential-step diffusivities of Levi et al. (Fig. 6, p. A1347) and
# conclude that the coefficient left over is "to within our ability to resolve it, approximately constant" (p. A1348). For current steps
# they ask that the step be "sufficiently small so that the effective diffusion coefficient" stays "close to constant" (p. A1348).
# This page takes the 2017 table and asks what a step that is not that small gives, and how to correct it.
#
# **The question.** Suppose lithium in graphite has one constant coefficient $D_0$. What diffusivity does an experimenter read from
# potential steps, and what returns the constant? That $D_0$ is constant is the hypothesis; the page does not show that graphite has such
# a constant, and it compares no measured diffusivity.

# %% [markdown]
# ## The published model
#
# **Galleries (Eqs. 9 to 12, p. E3246).** At one potential $U$ (against Li), with $f = F/(RT)$, gallery $j$ holds
#
# $$x_j = \frac{X_j}{1 + \exp[f(U - U_j^0)/\omega_j]}, \qquad x = \sum_j x_j, \qquad
#   \frac{dx}{dU} = -\sum_j \frac{X_j}{\omega_j}\,\frac{f\,e_j}{(1 + e_j)^2}, \quad e_j = \exp[f(U - U_j^0)/\omega_j].$$
#
# A small $\omega_j$ makes a flat plateau; $\omega_j = 1$ is the Nernst equation; $\omega_j \to 0$ is the two-phase limit (p. E3246). For one gallery
# $\omega_j = -[x_j(X_j - x_j)/X_j]\,(F/RT)\,dU/dx_j$ is its Darken factor (Eq. 22).
#
# **Diffusion (Eqs. 28, 29, p. E3247).** At constant temperature and pressure and zero stress, Gibbs-Duhem for occupied and vacant sites gives
#
# $$\nabla\mu = -F\,(1 - x)\,\frac{dU}{dx}\,\nabla x .$$
#
# **What the page adds to it.** The 2017 paper prints no flux law. The page takes that of Baker and Verbrugge (2012, Eq. 8, p. A1342), binary
# diffusion of lithium and vacancies on a fixed lattice, with one constant coefficient, $N = -c_T D_0\,(x/RT)\,\nabla\mu$, so that with Eq. 29 $N = -c_T D_0\,\chi\,\nabla x$ and
#
# $$\chi = -\frac{F}{RT}\,x(1 - x)\,\frac{dU}{dx} = \frac{x(1-x)}{g}, \qquad g = -\frac{dx}{du} = \sum_j \frac{X_j}{\omega_j}\,p_j(1 - p_j),
#   \qquad u = \frac{FU}{RT},\ p_j = \frac{x_j}{X_j}.$$
#
# $\chi$ is the Fick diffusivity divided by $D_0$ (their $df/dx$, Eq. 26a). It is a closed form of Table I. For any $\omega_j > 0$, $g > 0$: the potential falls
# strictly with $x$ and the model has no miscibility gap (an identity).
#
# **The sphere.** With $\tau = D_0t/R_p^2$ and the potential as the unknown, $x(u)$ is explicit:
#
# $$\frac{\partial x(u)}{\partial\tau} = -\frac{1}{r^2}\frac{\partial(r^2n)}{\partial r}, \qquad n = x(1-x)\,\frac{\partial u}{\partial r}, \qquad
#   \left.\frac{\partial u}{\partial r}\right|_{0} = 0, \quad u(1,\tau) = u_{end}, \quad u(r,0) = u_{start}.$$
#
# This equation is not new. Baker and Verbrugge (2018, doi 10.1149/2.0771816jes) print it for spheres with a constant coefficient (Eq. 21,
# p. A3954), rewrite it with the potential as the unknown (Eq. 24), and use it for slow voltammetry of a manganese oxide electrode. The MSMR example in the documentation of the battery
# package PyBaMM (read 2026-12-23) also solves it in that form.
#
# **Reading a step.** $q$ is the fraction of the step's charge that has passed. A sphere with a constant diffusivity reaches $q$ at the Fourier number
# $\theta(q)$ (Crank's series), so the experimenter reads $D_{app}/D_0 = \theta(q)/\tau(q)$. The page corrects one step with
#
# $$\langle\chi\rangle_w = \frac{\int \chi\,w\,dx}{\int w\,dx}, \qquad w = \frac{x - x_{start}}{x_{end} - x_{start}}, \qquad \chi\,dx = x(1-x)\,|du| ,$$
#
# which needs $x(U)$ over the step but not its derivative. The plain mean has $w = 1$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $U_j^0, X_j, \omega_j$ | gallery parameters, Table I | `Config.table` |
# | $x, g$ | occupancy, $-dx/du$ | `Isotherm.x`, `Isotherm.state` |
# | $\chi$ | Fick diffusivity over $D_0$ | `Isotherm.chi` |
# | $D_{app}/D_0$ | reading of one step | `solve` |
# | $\langle\chi\rangle_w$ | weighted ($e = 1$) or plain ($e = 0$) mean | `chi_mean` |
# | $\theta(q)$ | Fourier number of uptake $q$ | `fourier` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed:** Table I (p. E3244); $x_0 = 0.1325$ for NMC622 at 4.3 V (p. E3244); $T = 298$ K and $U^0 = 0.4$ V in Fig. 1 (p. E3245). The
# temperature of the fits is **not** stated. $F$ and $R$ are CODATA 2018 values.
#
# **CHOSEN by the page:** one constant lithium-vacancy coefficient $D_0$; a sphere; the surface at equilibrium with the applied potential (no
# surface reaction and no electrolyte resistance); steps that start from equilibrium; 298 K; steps of 5, 10 and 20 mV; staircases that start at 0.25 V
# minus an offset of 0, 2.5, 5 or 7.5 mV and stay above 0.05 V (the axis of the inset of Fig. 3); reading at half uptake, $q = 0.5$; the
# weight $w$; the occupancy range 0.02 to 0.98 for the two spinel sets.
#
# **The weight was chosen after a scan** of its exponent, $w^e$, on the staircases of this page. It belongs to a reading at half uptake; the
# scan is printed in the Results. The offsets 1.25 and 6.25 mV were not used to choose it.
#
# **Assumptions:** zero stress, as Eq. 28 requires; constant site density and radius; all galleries at one potential. Temperature enters through $F/RT$
# only, at fixed $U_j^0$ and $\omega_j$. $D_0$ is never given a number.

# %%
TABLE = load_data("verbrugge-2017-table1.csv", page=PAGE)
C0 = M.Config({k: g[["U0_V", "X", "omega"]].to_numpy() for k, g in TABLE.groupby("material", sort=False)})
print(TABLE.to_string(index=False))
print(f"\nT = {C0.T:g} K; steps {C0.step:g} mV; offsets {C0.offsets} mV; {C0.lo:g} to {C0.hi:g} V; reading at q = {M.QS[C0.q]:g}")

# %% [markdown]
# ## The data
#
# The parameters are typed from Table I (tier 2). Four files are **DIGITISED** (tier 4), each with its method and error in a sidecar: the solid
# lines of Fig. 1 (model curves), the inset of Fig. 3 (measured curve and drawn model line of graphite), the three measured peak heights in the main panel of
# Fig. 3, and Fig. 10 (iron phosphate). They support the reading of the table; the message above rests on none of them. The check values come from
# an independent script, not from the page.
#
# **Left out:** Fig. 4 shows the same graphite data as Fig. 3 with other filters; Figs. 2, 5 and 6 are model curves without data; Fig. 9 shows the iron
# phosphate curves on a wider scale than Fig. 10; Figs. 7, 8 and 11 to 13 (spinel and NMC622) show measured curves, in Figs. 8 and 13 with
# the model, and were not digitised; the silicon rows of Table I are values of the paper's Ref. 12, with hysteresis.

# %%
FILES = {"fig1": "verbrugge-2017-fig1-solid-lines.csv", "fig3": "verbrugge-2017-fig3-inset.csv",
         "peaks": "verbrugge-2017-fig3-peaks.csv", "fig10": "verbrugge-2017-fig10-lfp.csv"}
DATA = {k: load_data(v, page=PAGE) for k, v in FILES.items()}
_tab = load_data("check_values.csv", page=PAGE)
DATA["check"] = dict(zip(_tab.name, _tab.value))
for _f in ["verbrugge-2017-table1.csv", *FILES.values(), "check_values.csv"]:
    print(cite_data(load_meta(_f, page=PAGE)))

# %% [markdown]
# ## PyMRM implementation
#
# `SphereSteps` in `model.py` solves all steps of a staircase at once, one column per step:
#
# - **`construct_grad`** with the boundary conditions as dictionaries in the outward normal: `{"a": 1, "b": 0, "d": 0}` at $r = 0$ (no flux) and
#   `{"a": 0, "b": 1, "d": u_end}` at $r = 1$ (the surface follows the applied potential);
# - **`construct_div`** with `nu=2`, the sphere; both operators are assembled once;
# - **`newton`** for each implicit stage. The Jacobian is exact and sparse: every nonlinearity is pointwise and explicit in $u$, so no numerical
#   differencing is needed.
#
# The mobility $x(1-x)$ is evaluated at the potential interpolated to the face. The faces $r = \xi(2 - \xi)$ are refined towards the surface. Time stepping is a
# two-stage SDIRK2 on $t_k \propto k^2$. **Grids:** the staircase at offset 0 is the Richardson value of 60 cells with 120 steps and 120
# cells with 240 steps; the other staircases use 60 cells with 120 steps and are stated to two digits. The isotherm, $\chi$ and the
# corrections are numpy algebra.
#
# Every row of the check table must agree within its tolerance before the first result.

# %%
_s = M.SphereSteps(C0.iso(), [0.10, 0.09], [0.09, 0.10], 12, 10)
_jac = check_jacobian(lambda v: _s.residual(v, 0 * v, 0.01), np.linspace(3.2, 4.1, 24))
assert _jac["ok"]
print("exact Jacobian agrees with central differences:", _jac["ok"])
B = {}
for name in M.STUDIES:
    _t = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _t
CV = M.check_rows(C0, B)
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
_runs, _failed, _bal = M.solver_record()
assert _failed == 0 and _bal < 1e-8
print(f"{_runs} particle runs, {_failed} failed Newton solves; uptake minus surface flux integral below 1e-8 (here {_bal:.1e}), an identity")

# %% [markdown]
# ## Results
#
# ### The factor between $D_0$ and Fick's law

# %%
say("For Table I graphite, $\\chi$ falls to <<a:.4f>> at <<ua:.4f>> V, on the main plateau, and rises to <<b:.4f>> at <<ub:.4f>> V, between the two "
    "large plateaus: a **span of <<s:.1f>>** between 0.05 and 0.25 V. From 0 to 0.6 V it is <<w:.1f>>, so the range hides little. "
    "All <<n:d>> interior extremes from 0.05 to 0.6 V are roots of the analytic derivative:",
    a=B["chi_min"], ua=B["U_min"], b=B["chi_max"], ub=B["U_max"], s=B["chi_span"], w=B["chi_span_wide"], n=len(B["ext"]))
print("   U, V        x        chi")
for U_, x_, c_ in B["ext"]:
    print(f"{U_:8.5f} {x_:9.5f} {c_:9.5f}")

# %% [markdown]
# **Which coefficient is constant?** "One constant diffusion coefficient" can mean three things. They are choices, and none is an
# error; the 71 belongs to the first. On a fixed lattice the two fluxes are opposite, so only $\nabla(\mu - \mu_H) = -F\nabla U$ drives
# the exchange, and the law decides the factor in front of it.

# %%
say("| held constant | factor on it | smallest | largest | span, 0.05 to 0.25 V |\n|---|---|---|---|---|\n"
    "| lithium-vacancy coefficient $D_0$ (Eq. 29; this page) | $x(1-x)/g$ | <<a:.4f>> | <<b:.3f>> | <<c:.1f>> |\n"
    "| component diffusivity, $d\\ln a/d\\ln x$ with $a$ from $-FU$ | $x/g$ | <<d:.3f>> | <<e:.1f>> | <<f:.0f>> |\n"
    "| hops inside each gallery, equal coefficients | $\\sum X_jp_j(1-p_j)/g$ | <<g:.4f>> | <<h:.3f>> | <<i:.1f>> |\n\n"
    "The second span depends on where the range ends, because its maximum lies at 0.05 V, the end of the range: from 0.06 V it is <<j:.0f>>, from 0.07 V <<k:.0f>>, and "
    "from 0.08 to 0.23 V <<l:.0f>>.",
    a=B["chi_min"], b=B["chi_max"], c=B["chi_span"], d=B["component_min"], e=B["component_max"], f=B["component_span"],
    g=B["gallery_min"], h=B["gallery_max"], i=B["gallery_span"], j=B["component_span_60"], k=B["component_span_70"], l=B["component_span_80_230"])
_o = B["omega1_spans"]
say("**How firm is the 71?** Rounding of Table I moves it little: half a unit in the last digit of all 18 entries, each effect added in absolute "
    "value, gives <<r:.2f>>. At 288 and 308 K it is <<s1:.1f>> and <<s2:.1f>>. The width of the main plateau matters more: $\\omega_1$ times 0.8, 0.9, 1.1 and 1.25 gives <<a:.0f>>, <<b:.0f>>, <<c:.0f>> "
    "and <<d:.0f>>. That width comes from a filtered curve: of the four filters in Fig. 4 the one over 241 points alone gave "
    "no negative slope near 90 mV (p. E3248), so these data give no lower bound on $|dU/dx|$ there. The low end, <<m:.2f>> $D_0$, is a property of the "
    "fit. With the reciprocal of every $\\omega_j$ the span would be <<q:.1f>>; the section on the printed table shows why that reading does not apply to Table I.",
    r=B["span_rounding"], s1=B["chi_span_288"], s2=B["chi_span_308"], a=_o[0.8], b=_o[0.9], c=_o[1.1], d=_o[1.25], m=B["chi_min"], q=B["span_reciprocal"])

# %% [markdown]
# ### Potential steps: what is read and what returns $D_0$

# %%
ST = B["stairs"]
s0 = ST[0]
g0 = C0.iso()
UU = np.linspace(C0.lo, C0.hi, 1201)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].semilogy(UU, g0.chi(UU * g0.f), "k-", lw=1, label="$\\chi$, Table I")
mid = (s0["A"] + s0["B"]) / 2
ax[0].semilogy(mid, s0["down"], "v", color="C0", label="read, step down (lithiation)")
ax[0].semilogy(mid, s0["back"], "^", color="C1", mfc="none", label="read, same step back")
ax[0].set(xlabel="potential against Li, V", ylabel="diffusivity / $D_0$", title="10 mV steps, offset 0, half uptake")
ax[0].legend(fontsize=8)
for s in ST:
    n = len(s["A"])
    mm = (s["A"] + s["B"]) / 2
    for y, mk in ((s["one"][:n], "v"), (s["one"][n:], "^")):
        ax[1].plot(mm, y, mk, color="C2", ms=4, label="over the weighted mean" if s is s0 and mk == "v" else None)
    for y, mk in ((s["one_plain"][:n], "v"), (s["one_plain"][n:], "^")):
        ax[1].plot(mm, y, mk, color="0.6", ms=4, mfc="none", label="over the plain mean" if s is s0 and mk == "v" else None)
ax[1].axhspan(0.95, 1.05, color="C2", alpha=0.15, label="within 5 %")
ax[1].set_ylim(0.3, 1.5)
ax[1].set(xlabel="potential against Li, V", ylabel="one step, corrected / $D_0$", title="10 mV steps, four offsets, both directions")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
print("10 mV staircase, offset 0, q = 0.5, D/D0")
print(" from    to, V   read down  read back   ratio   down/weighted  back/weighted  average/plain")
_n = len(s0["A"])
for i in range(_n):
    print(f"{s0['A'][i]:5.2f} {s0['B'][i]:7.2f} {s0['down'][i]:11.4f} {s0['back'][i]:10.4f} {s0['ratio'][i]:8.3f} {s0['one'][i]:12.4f} "
          f"{s0['one'][_n + i]:14.4f} {s0['average'][i]:14.4f}")
say("**The raw reading.** Over a staircase the diffusivity that is read varies <<a:.1f>>- to <<b:.1f>>-fold (four offsets, two directions). A step and the same step back disagree by "
    "up to a factor of <<c:.2f>> to <<d:.2f>>, depending on the offset. Both follow from one constant $D_0$. The step from <<u1:.4f>> to <<u2:.4f>> V has the largest ratio of all.",
    a=B["raw_span_min"], b=B["raw_span_max"], c=B["ratio_least"], d=B["ratio_most"], u1=B["ratio_most_step"][0], u2=B["ratio_most_step"][1])
say("**One step returns $D_0$.** Divided by the mean of $\\chi$ weighted with the distance from the starting composition, <<n:d>> of <<N:d>> readings lie within 5 % of $D_0$ "
    "(<<a:.2f>> to <<b:.2f>>). The plain mean does not do this for a single direction: <<p:.2f>> to <<r:.2f>>, with <<o:d>> of <<N:d>> readings outside 0.8 to 1.25. The average of both "
    "directions over the plain mean gives <<v:.2f>> to <<w:.2f>>, so two directions work but are not needed. On the two offsets that were not used to choose the weight, one step gives "
    "<<sa:.2f>> to <<sb:.2f>>. The reading nearest to the edge of the 5 % band is <<mg:.4f>> away from it; at offset 0 the coarser grid changes no reading by more than <<gg:.2f>> %.",
    mg=B["one_inside_margin"], gg=100 * B["grid_gap"] + 0.005,
    n=B["one_inside"], N=B["n_readings"], a=B["one_min"], b=B["one_max"], p=B["one_plain_min"], r=B["one_plain_max"], o=B["one_plain_outside"],
    v=B["average_min"], w=B["average_max"], sa=B["one_spare_min"], sb=B["one_spare_max"])
say("**Conditions.** The 5 % holds for 10 mV steps, read at half uptake, with the surface at equilibrium and $x(U)$ known exactly.\n\n"
    "| case | one step / weighted mean | average / plain mean |\n|---|---|---|\n"
    "| 10 mV, 298 K, four offsets | <<a0:.2f>> to <<a1:.2f>> | <<b0:.2f>> to <<b1:.2f>> |\n"
    "| 10 mV, 288 and 308 K, offset 0 | <<c0:.2f>> to <<c1:.2f>> | <<d0:.2f>> to <<d1:.2f>> |\n"
    "| 5 mV, offset 0 | <<e0:.2f>> to <<e1:.2f>> | <<f0:.2f>> to <<f1:.2f>> |\n"
    "| 20 mV, offset 0 | <<g0:.2f>> to <<g1:.2f>> | <<h0:.2f>> to <<h1:.2f>> |\n"
    "| 10 mV, read at $q$ = 0.1, four offsets | <<i0:.2f>> to <<i1:.2f>> | <<j0:.2f>> to <<j1:.2f>> |\n"
    "| 10 mV, read at $q$ = 0.9, four offsets | <<k0:.2f>> to <<k1:.2f>> | <<l0:.2f>> to <<l1:.2f>> |\n\n"
    "At 20 mV the correction leaves the 5 % band. A 10 mV step is already <<dl:.1f>> times the width $\\omega_1RT/F$ = <<wd:.2f>> mV of the main plateau.",
    a0=B["one_min"], a1=B["one_max"], b0=B["average_min"], b1=B["average_max"], c0=B["one_T_min"], c1=B["one_T_max"], d0=B["average_T_min"],
    d1=B["average_T_max"], e0=B["one_5mV_min"], e1=B["one_5mV_max"], f0=B["average_5mV_min"], f1=B["average_5mV_max"], g0=B["one_20mV_min"],
    g1=B["one_20mV_max"], h0=B["average_20mV_min"], h1=B["average_20mV_max"], i0=B["one_q0.1_min"], i1=B["one_q0.1_max"], j0=B["average_q0.1_min"],
    j1=B["average_q0.1_max"], k0=B["one_q0.9_min"], k1=B["one_q0.9_max"], l0=B["average_q0.9_min"], l1=B["average_q0.9_max"], dl=B["delta_10mV"], wd=B["width1_mV"])

# %%
print("largest factor between one reading and D0 against the exponent e of the weight (10 mV, four offsets)")
print("  e     " + "  ".join(f"q = {q:g}" for q in M.QS))
for k in range(0, 26, 5):
    print(f"{0.1 * k:4.1f}  " + "  ".join(f"{np.exp(B[f'scan_q{q}'][k]):7.3f}" for q in M.QS))
say("The best exponent on a grid of 0.1 is <<a:.1f>> at $q$ = 0.1, <<b:.1f>> at $q$ = 0.5 and <<c:.1f>> at $q$ = 0.9. The linear weight is therefore a choice for the half-uptake "
    "reading, and another reading needs another weight. Where $x(U)$ is known, one can also fit this page's model to the whole step; with $D_0$ constant that returns $D_0$ by construction.",
    a=B["best_e_q0.1"], b=B["best_e_q0.5"], c=B["best_e_q0.9"])
say("**The long-time slope is another reading.** Linearised about the end of the step, where little of it remains, the logarithm of the current falls with a slope that reports $\\chi$ at the end composition. A step and its "
    "reverse then differ by up to a factor of <<a:.1f>> at 10 mV (offset 0), and the average of the two over the plain mean runs from <<b:.2f>> to <<c:.2f>>. The means above do not correct it.",
    a=B["slope_ratio_max"], b=B["slope_average_min"], c=B["slope_average_max"])
say("**Each law passes its own test.** With one of the two other laws in both the solver and the correction, one step gives <<a:.2f>> to <<b:.2f>> (component diffusivity) and "
    "<<c:.2f>> to <<d:.2f>> (hops inside galleries), while the raw values span at least <<e:.0f>>- and <<f:.0f>>-fold. So the success of the correction in these simulations does not say which law graphite "
    "follows. The laws do not replace each other: with the solver on the component law and the correction on Eq. 29, the average over the plain mean reaches <<g:.0f>>.",
    a=B["component_one_min"], b=B["component_one_max"], c=B["gallery_one_min"], d=B["gallery_one_max"], e=B["component_raw_span"], f=B["gallery_raw_span"], g=B["component_mismatch_max"])

# %% [markdown]
# ### A spread and an asymmetry without any diffusion resistance
#
# Take the opposite case: composition uniform in the sphere, and a slow surface reaction, linear in the overpotential,
# $\frac13\,dx/d\tau = k\,|u - u_{end}|$. No diffusion coefficient and no Darken factor enter, only the isotherm $x(U)$. The time to half uptake is a quadrature. Read as if diffusion
# controlled it, it gives a "diffusivity" up to the unknown factor $k$, so only ratios between steps are used.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
r0 = B["rival"][0]
for y, yb, col, lab in ((s0["down"], s0["back"], "C0", "constant $D_0$, surface at equilibrium"), (r0["down"], r0["back"], "C3", "surface reaction only")):
    k = np.median(np.r_[y, yb])
    ax[0].semilogy(mid, y / k, "v-", color=col, lw=0.6, ms=5, label=lab)
    ax[0].semilogy(mid, yb / k, "^--", color=col, lw=0.6, ms=5, mfc="none")
for y, col, lab in ((s0["one"], "C0", "constant $D_0$, surface at equilibrium"), (r0["one"], "C3", "surface reaction only")):
    k = np.median(y)
    ax[1].semilogy(mid, y[:_n] / k, "v-", color=col, lw=0.6, ms=5, label=lab)
    ax[1].semilogy(mid, y[_n:] / k, "^--", color=col, lw=0.6, ms=5, mfc="none")
ax[0].set(xlabel="potential against Li, V", ylabel="reading / its median", title="Raw reading (filled: down, open: back)")
ax[1].set(xlabel="potential against Li, V", ylabel="corrected value / its median", title="One step over the weighted mean of $\\chi$")
ax[0].legend(fontsize=8)
fig.tight_layout()
plt.show()
say("The reaction alone gives a raw spread of <<a:.0f>>- to <<b:.0f>>-fold and a largest direction ratio of <<c:.2f>> to <<d:.2f>> over the four offsets, against <<e:.1f>> to <<f:.1f>> and <<g:.2f>> to <<h:.2f>> for the constant "
    "$D_0$. These values are for a rate coefficient $k$ that does not depend on composition. With $k \\propto \\sqrt{x(1-x)}$ the raw spread is <<o:.0f>> to <<p:.0f>>, the largest direction ratio <<s:.2f>> to <<t:.2f>>, and the corrected value varies <<q:.1f>>- to <<r:.1f>>-fold. "
    "**So a spread or an asymmetry of measured diffusivities does not show a Darken factor, nor that $D_0$ is constant.** The corrected value separates these two cases: it varies <<i:.0f>>- to <<j:.0f>>-fold for the reaction with constant $k$ (one step over the weighted mean; "
    "<<k:.0f>> to <<l:.0f>> for the average over the plain mean), and for the constant $D_0$ it stays between <<m:.2f>> and <<n:.2f>> $D_0$. A real electrode can have both resistances; the page does not compute that case. A corrected value that stays the same agrees with a constant $D_0$ in the law used for the correction. It is not a proof: the only mechanism besides diffusion computed here is the surface reaction alone, with two rate coefficients.",
    a=B["rival_span_min"], b=B["rival_span_max"], c=B["rival_ratio_least"], d=B["rival_ratio_most"], e=B["raw_span_min"], f=B["raw_span_max"], g=B["ratio_least"], h=B["ratio_most"],
    i=B["rival_one_varies_least"], j=B["rival_one_varies_most"], k=B["rival_varies_least"], l=B["rival_varies_most"], m=B["one_min"], n=B["one_max"],
    o=B["rivalk_span_min"], p=B["rivalk_span_max"], q=B["rivalk_varies_least"], r=B["rivalk_varies_most"], s=B["rivalk_ratio_least"], t=B["rivalk_ratio_most"])

# %% [markdown]
# ### Reading the printed table

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
xx = np.linspace(0.01, 0.99, 300)
d1 = DATA["fig1"].dropna(subset=["U_V"])
for w, col in ((0.5, "C0"), (1.0, "C1"), (5.0, "C2")):
    ln = np.log((1 - xx) / xx) / g0.f
    ax[0].plot(xx, 0.4 + ln / w, color=col, label=f"panel $\\omega$ = {w:g}: reciprocal")
    if w != 1:
        ax[0].plot(xx, 0.4 + ln * w, color=col, ls=":", label=f"panel $\\omega$ = {w:g}: Eq. 3")
    k = d1.panel_omega == w
    ax[0].plot(d1.x[k], d1.U_V[k], "o", color=col, mfc="none")
ax[0].set(xlabel="occupancy $x$", ylabel="$U$, V", ylim=(0, 0.8), title="Fig. 1, solid lines (markers: DIGITISED)")
ax[0].legend(fontsize=7)
d3 = DATA["fig3"]
ax[1].semilogx(g0.slope(UU), UU, "k-", lw=1, label="Eq. 12 with Table I")
ax[1].semilogx(d3.drawn_model_mdxdU_per_V, d3.U_V, "s", color="0.5", mfc="none", ms=5, label="drawn model line (DIGITISED)")
ax[1].semilogx(d3.exp_mdxdU_per_V, d3.U_V, "o", color="C3", ms=3, label="measured (DIGITISED)")
ax[1].plot(DATA["peaks"].peak_mdxdU_per_V, DATA["peaks"].label_mV / 1e3, "*", color="C3", ms=9, label="measured peaks (DIGITISED)")
ax[1].set(xlabel="$-dx/dU$, 1/V", ylabel="$U$, V", title="Fig. 3, graphite")
ax[1].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1, 0.76))
fig.tight_layout()
plt.show()

# %%
_v = B["fig10_variation"]
say("**The width parameter.** Eq. 3, Eqs. 9 to 12, Eq. 22 and Table I agree with each other: a small $\\omega$ is a flat plateau. **Fig. 1 (p. E3245) and the Appendix (p. E3253) use the reciprocal.** The <<n:d>> digitised "
    "points of Fig. 1 lie within <<a:.2f>> mV of Eq. 3 with $1/\\omega$ and up to <<b:.0f>> mV from Eq. 3 as printed (the panel $\\omega = 1$ cannot tell them apart). The Appendix follows Fig. 1 when it says that Eq. 10 "
    "\"approaches a step function as $\\omega_j$ becomes large\"; in Eq. 10 the step is the limit of small $\\omega_j$. Its conclusion stands with that change.",
    n=B["n_fig1"], a=B["fig1_reciprocal_mV"], b=B["fig1_eq3_mV"])
_T = B["line_rms_T"]
say("**Table I redraws the paper's line.** The model line in the inset of Fig. 3 (<<n:d>> digitised points) lies at an rms of <<a:.3f>> 1/V from Eq. 12 with Table I at 298 K, against <<b:.2f>> 1/V with the reciprocal. On a scan "
    "in steps of 5 K the rms is lowest at 298 K, but 293 and 303 K give <<c:.3f>> and <<d:.3f>> 1/V, so the figure does not fix the temperature to better than about 5 K.",
    n=B["n_line"], a=B["line_rms"], b=B["line_rms_reciprocal"], c=_T[293], d=_T[303])
say("**Four places where the text or a definition differs from Table I or from Eq. 29.**\n\n"
    "- Iron phosphate (p. E3250): the potential between $x$ = 0.1 and 0.9 is said to vary \"on the order of 1 mV\". Table I gives <<a:.2f>> mV, and the curves drawn in Fig. 10 vary by <<b:.1f>> (oxidation), <<c:.1f>> (reduction) and <<d:.1f>> mV "
    "(average). The drawn average lies within <<e:.2f>> mV of Table I.\n"
    "- NMC622 (p. E3252): \"$\\omega_j \\geq 1$ for all four reactions\"; Table I has $\\omega_1$ = <<f:.5f>>, the one value of the four below 1.\n"
    "- NMC622 (Table I): the printed occupancy at 4.3 V is 0.1325; the gallery parameters give <<g:.4f>> at 4.3 V and reach 0.1325 at <<h:.4f>> V. This looks like a fit residual at the end of the range. The model's peak is <<i:.3f>> 1/V per "
    "accessible occupancy, where Fig. 11 prints 3.10 for the data.\n"
    "- Eqs. 26 and 28 (p. E3247) do not define the same $\\mu$. With $\\mu = \\sum\\mu_j\\,dx_j/dx$ (Eq. 26) and the whole of $U_j^0$ assigned to the filled sites, $d\\mu$ at 0.100 V is <<j:.0f>> times the $-F(1-x)\\,dU$ of Eq. 29. "
    "Eq. 29 follows from Gibbs-Duhem (Eq. 28) and Eq. 27, and the page uses only these.\n\n"
    "Small slips: $d\\mu_j = \\omega_jRT/x_j$ (p. E3246) lacks $dx_j$; the caption of Fig. 4 (p. E3248) refers to Fig. 1 for Fig. 3; pp. E3250 and E3251 have Li$_x$PO$_4$ for Li$_x$FePO$_4$.",
    a=B["lfp_plateau_mV"], b=_v["U_oxidation_V"], c=_v["U_reduction_V"], d=_v["U_model_and_average_V"], e=B["fig10_dev_mV"], f=B["nmc_omega1"], g=B["nmc_x_43"], h=B["nmc_U_x0"], i=B["nmc_peak_accessible"], j=B["eq26_ratio"])
say("**The other materials.** Extremes of $\\chi$, closed forms only (no steps were computed for these):\n\n| material | range, V | smallest $\\chi$ | largest $\\chi$ |\n|---|---|---|---|\n"
    "| LiFePO$_4$ | 3.38 to 3.48 | <<a:.4f>> | <<b:.4f>> |\n| LiMn$_2$O$_4$, three galleries | 3.8 to 4.25 | <<c:.3f>> | <<d:.3f>> |\n| LiMn$_2$O$_4$, two galleries | 3.8 to 4.25 | <<e:.3f>> | <<f:.3f>> |\n"
    "| NMC622 | 3.5 to 4.3 | <<g:.3f>> | <<h:.2f>> |\n\n"
    "The two printed spinel sets show what a different number of galleries does: between $x$ = 0.02 and 0.98 the potentials differ by <<i:.1f>> to <<j:.1f>> mV (three minus two galleries), and $\\chi$ by a ratio of <<k:.2f>> to <<l:.2f>>.",
    a=B["lfp_chi_min"], b=B["lfp_chi_max"], c=B["lmo3_chi_min"], d=B["lmo3_chi_max"], e=B["lmo2_chi_min"], f=B["lmo2_chi_max"], g=B["nmc_chi_min"], h=B["nmc_chi_max"],
    i=B["lmo_dU_min"], j=B["lmo_dU_max"], k=B["lmo_ratio_min"], l=B["lmo_ratio_max"])

# %% [markdown]
# ### How far the derivative of Table I can be trusted

# %%
print("measured (DIGITISED Fig. 3) over Table I, -dx/dU")
_note = {"low": "below the main plateau", "valley": "between the large plateaus", "shoulder": "0.145 to 0.205 V", "high": "above the 214 mV plateau"}
for tag, a, b, n, lo, hi in B["windows"]:
    print(f"  {a:.4f} to {b:.4f} V  {n:3d} points  {lo:5.2f} to {hi:5.2f}   {_note[tag]}")
for (v, s, e), lab in zip(B["peaks"], DATA["peaks"].label_mV):
    print(f"  peak near {lab:3d} mV: measured {e:5.1f}, Table I {s:6.2f} at {v:.5f} V, ratio {e / s:.2f}")
say("The paper calls its comparison of $U(x)$ and $dx/dU$ quantitative, in the sense that model and data differ by less than the experiment-to-experiment variation and that the difference is hard to see in the plot of $U(x)$ (p. E3248). $\\chi$ needs the derivative itself, which is a harder test. At equal $x$, $\\chi$ is inversely proportional to $-dx/dU$. The measured value is <<a:.2f>> to <<b:.2f>> times "
    "Table I at the valley near 0.105 V, where $\\chi$ is largest, and <<c:.2f>> to <<d:.2f>> times at the three peaks. Between 0.145 and 0.205 V, where the paper leaves two small measured peaks out of the model (p. E3248), it is <<e:.2f>> to <<f:.2f>> times, and at 0.0675 to 0.075 V <<g:.1f>> to <<h:.1f>> times. "
    "The filter is part of these measured values: in Fig. 4 shorter filters move the valley near 0.105 V to a lower $-dx/dU$. The 5 % of this page is the error of the correction when the surface is at equilibrium and $x(U)$ is known exactly; it does not hold for a measured electrode described by Table I.",
    a=B["dxdU_valley_min"], b=B["dxdU_valley_max"], c=B["peak_ratio_min"], d=B["peak_ratio_max"], e=B["dxdU_shoulder_min"], f=B["dxdU_shoulder_max"], g=B["dxdU_low_min"], h=B["dxdU_low_max"])
print("10 mV steps between 0.145 and 0.205 V; measured slope DIGITISED, linear between the points")
print(" from    to, V   change of chi_mean     chi_mean, measured slope over Table I")
print("                 under +-1 mV, %        as it is    times dx(Table I)/dx(measured)")
for a_, b_, mv, o_, r_ in B["slope_steps"]:
    print(f"{a_:6.3f} {b_:7.3f} {100 * mv:13.1f} {o_:19.2f} {r_:15.2f}")
say("**An error in the slope is not found by a shift of the potential.** On these <<n:d>> steps (both directions) $\\langle\\chi\\rangle_w$ from the measured slope is <<a:.2f>> to <<b:.2f>> times that from Table I, although a shift of 1 mV changes <<m:d>> of them "
    "by less than 3 %. The charge of the step repairs most of it: because $\\chi\\,dx = x(1-x)\\,|du|$ and $\\int w\\,dx = \\Delta x/2$, "
    "$\\langle\\chi\\rangle_w = (2/\\Delta x)\\int x(1-x)\\,w\\,|du|$, so between fixed potentials the slope enters mainly through $1/\\Delta x$. Multiplied by $\\Delta x$ of the isotherm over the measured $\\Delta x$, the mean of Table I is "
    "right to a factor of <<c:.2f>> to <<d:.2f>>. A slope does not give the occupancy itself, which is taken from Table I at 0.175 V; an occupancy that is 0.03 higher or lower makes this <<e:.2f>> to <<f:.2f>>.",
    n=len(B["slope_steps"]), m=B["slope_shift_below3"], a=B["slope_one_min"], b=B["slope_one_max"], c=B["slope_charge_min"], d=B["slope_charge_max"], e=B["slope_level_min"], f=B["slope_level_max"])

# %% [markdown]
# ## Validation

# %%
_pt = [n for n in CHECK if n.startswith("plateau") or (n.startswith("st10") and not n.endswith(("_sec", "_int")))]
say("**An independent route.** The <<n:d>> particle rows of the check table come from spectral elements with an adaptive Radau integrator, another discretisation of the same equations; the page agrees with them to <<w:.1e>> relative or better. The other "
    "<<m:d>> rows are the closed forms that the page also uses: they guard the transcription, not the method. Both routes share Eq. 29 with a constant $D_0$, the surface at equilibrium, a constant site density and radius, and $\\theta(q)$.",
    n=len(_pt), m=len(CHECK) - len(_pt), w=1.1 * max(abs(CHECK[n]) for n in _pt))
print("orders on 30, 60, 120 cells (60, 120, 240 steps); q = 0.1, 0.5, 0.9")
print("steps on the main plateau        self-convergence            against the independent route")
for lab, a, b in zip(("1 mV down", "10 mV down", "10 mV back"), B["orders"], B["ladder_exact_orders"]):
    print(f"  {lab:12s}           " + " ".join(f"{v:7.3f}" for v in a) + "      " + " ".join(f"{v:7.3f}" for v in b))
print("one gallery, q = 0.5, 0.9        self-convergence            against Fick's law (exact)")
for lab, a, b in zip(("down", "back"), B["one_self_orders"], B["one_exact_orders"]):
    print(f"  {lab:12s}           " + " ".join(f"{v:7.3f}" for v in a) + "      " + " ".join(f"{v:7.3f}" for v in b))
say("**Convergence.** At $q$ = 0.5 and 0.9 the self-convergence orders on the main plateau run from <<a:.3f>> to <<b:.3f>> (window 1.9 to 2.1, set for this definition), and the extrapolated values agree with the independent route within $10^{-3}$ at all three uptakes (here <<ch:.2e>>). At $q$ = 0.1 the ladder is not "
    "yet asymptotic and no order is claimed.", a=B["order_min"], b=B["order_max"], ch=B["ladder_gap"])
say("**One gallery is Fick's law.** For a single gallery $\\chi = \\omega$ at every composition (an identity, Eq. 22; it holds to below $10^{-11}$, here <<i:.1e>>), so the solver must read $D_{app} = \\omega D_0$ in both directions, for a step of any size. With a step of $4\\omega RT/F$ it does so within $10^{-4}$ (here <<g:.1e>>).",
    i=B["id_one_gallery"], g=B["one_gap"])
print("steps centred on 0.08843 V, average of both directions and their difference over the plain mean of chi")
for d, o_, e_ in zip((1, 2, 4), B["odd"], B["even"]):
    print(f"  {d} mV: back - down {o_:.5f}   average - 1 {e_:.2e}")
say("**Small steps.** For any smooth $\\chi$ the difference between the directions is odd and the average is even in the step, so they vanish with orders 1 and 2. This is a check of the solver, not a finding about graphite. The orders are <<a:.3f>> to <<b:.3f>> and <<c:.3f>> to <<d:.3f>>, against the exact limit zero.",
    a=B["odd_order_min"], b=B["odd_order_max"], c=B["even_order_min"], d=B["even_order_max"])
say("**Uptake to zero.** On a half space the 10 mV steps on the main plateau have a similarity solution: $D_{app}/D_0$ = <<a:.5f>> down and <<b:.5f>> back, against <<c:.5f>> and <<d:.5f>> on the sphere at $q$ = 0.1. "
    "**Surface reaction only:** the Gauss rule and adaptive quadrature agree to below $10^{-9}$ (here <<g:.1e>>).",
    a=B["half_down"], b=B["half_back"], c=B["ladder"][1][0], d=B["ladder"][2][0], g=B["rival_quad_gap"])

# %% [markdown]
# ### Claims and break table
#
# Each claim is registered with its check. **All windows and thresholds were set from planning runs, with their values known**; they are not predictions. The break table injects one defect
# or one competing reading at a time. The other constant-coefficient laws are choices and appear as sensitivities, except in the row where solver and correction use different laws.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [(n, "value", V(1e-7)) for n in (
    "RT_F_mV", "sum_X", "X5_X6", "chi_min", "chi_max", "chi_span", "chi_span_wide", "chi_x0", "chi_span_288", "chi_span_308",
    "component_min", "component_max", "component_span", "component_span_60", "component_span_70", "component_span_80_230",
    "gallery_min", "gallery_max", "gallery_span", "span_omega1_0.8", "span_omega1_0.9", "span_omega1_1.1", "span_omega1_1.25",
    "span_reciprocal", "width1_mV", "delta_10mV", "eq26_ratio", "lfp_chi_min", "lfp_chi_max", "lmo3_chi_min", "lmo3_chi_max", "lmo2_chi_min",
    "lmo2_chi_max", "nmc_chi_min", "nmc_chi_max", "lfp_plateau_mV", "nmc_omega1", "nmc_x_43", "nmc_U_x0", "nmc_peak_accessible")]
SPEC += [(n, "value", V(1e-6)) for n in ("U_min", "U_max", "lmo_dU_min", "lmo_dU_max", "lmo_ratio_min", "lmo_ratio_max", "line_rms_reciprocal",
                                         "fig10_dev_mV", "half_down", "half_back", "slope_ratio_max", "slope_average_min", "slope_average_max")]
SPEC += [
    ("span_rounding", "value", V(1e-3)),
    ("grid_gap", "value", V(1e-3)),
    ("id_one_gallery", "bound", dict(max=1e-11, basis="identity", structural=True, note="chi = omega for one gallery, Eq. 22")),
    ("fig1_reciprocal_mV", "bound", dict(max=3.0, basis=CH, note="DIGITISED Fig. 1, 21 points, Eq. 3 with 1/omega")),
    ("fig1_eq3_mV", "bound", dict(min=50.0, basis=CH, note="the same points, Eq. 3 as printed")),
    ("line_rms", "bound", dict(max=0.05, basis=CH, note="1/V, DIGITISED model line of the Fig. 3 inset, 298 K")),
    ("lfp_least_mV", "bound", dict(min=10**0.5, basis=CH, note="least of Table I and the drawn curves (DIGITISED); sqrt(10) is the upper edge of 'order of 1 mV'")),
    ("nmc_omega_below1", "exact", dict(margin=1 - B["nmc_omega1"], min_margin=0.01, note="of 4 galleries")),
    ("dxdU_shoulder_min", "bound", dict(max=0.8, basis=CH, note="DIGITISED, 0.145 to 0.205 V, leaves 0.8 to 1.25 at the low side")),
    ("dxdU_shoulder_max", "bound", dict(min=1.25, basis=CH, note="the same at the high side")),
] + [(n, "value", V(1e-4)) for n in ("dxdU_valley_min", "dxdU_valley_max", "dxdU_low_min", "dxdU_low_max", "peak_ratio_min", "peak_ratio_max")] + [
    ("slope_shift_below3", "exact", dict(margin=B["slope_shift_margin"], min_margin=0.001, note="of 12 steps, 0.145 to 0.205 V; margin of the nearest one to 3 %")),
    ("one_gap", "bound", dict(max=1e-4, basis=CH, note="D_app / (omega D0) - 1, one gallery, q 0.5 and 0.9, both directions, extrapolated")),
    ("order_min", "bound", dict(min=1.9, max=2.1, basis=CH, note="self-convergence, q 0.5 and 0.9, three steps on the main plateau")),
    ("order_max", "bound", dict(min=1.9, max=2.1, basis=CH, note="the same, largest")),
    ("ladder_gap", "bound", dict(max=1e-3, basis=CH, note="extrapolated against the independent route, 9 values")),
    ("odd_order_min", "bound", dict(min=0.9, max=1.1, basis="theory", note="solver check: odd in the step")),
    ("odd_order_max", "bound", dict(min=0.9, max=1.1, basis="theory", note="solver check: odd in the step")),
    ("even_order_min", "bound", dict(min=1.8, max=2.1, basis="theory", note="solver check: even in the step")),
    ("even_order_max", "bound", dict(min=1.8, max=2.1, basis="theory", note="solver check: even in the step")),
    ("raw_span_min", "bound", dict(min=25.0, basis=CH, note="10 mV, least of 4 offsets and 2 directions")),
    ("raw_span_max", "value", V(1e-3)),
    ("ratio_least", "bound", dict(min=2.0, basis=CH, note="largest direction ratio of a staircase, least of 4 offsets")),
    ("ratio_most", "value", V(1e-3)),
    ("one_min", "bound", dict(min=0.95, max=1.05, basis=CH, note="one step over the weighted mean, 10 mV, 4 offsets, q 0.5")),
    ("one_max", "bound", dict(min=0.95, max=1.05, basis=CH, note="the same, largest")),
    ("one_inside", "exact", dict(margin=B["one_inside_margin"], min_margin=0.003, note="readings within 5 %; margin of the nearest one")),
    ("one_plain_outside", "exact", dict(note="readings over the plain mean outside 0.8 to 1.25")),
    ("average_min", "bound", dict(min=0.95, max=1.05, basis=CH, note="average of both directions over the plain mean, 10 mV, 4 offsets")),
    ("average_max", "bound", dict(min=0.95, max=1.05, basis=CH, note="the same, largest")),
    ("average_T_min", "bound", dict(min=0.95, max=1.05, basis=CH, note="the same at 288 and 308 K")),
    ("average_T_max", "bound", dict(min=0.95, max=1.05, basis=CH, note="the same at 288 and 308 K")),
    ("average_20mV_min", "bound", dict(min=0.90, max=1.10, basis=CH, note="20 mV")),
    ("average_20mV_max", "bound", dict(min=0.90, max=1.10, basis=CH, note="20 mV")),
    ("rival_span_min", "bound", dict(min=25.0, basis=CH, note="surface reaction only, least of 4 offsets and 2 directions")),
    ("rival_ratio_least", "bound", dict(min=2.0, basis=CH, note="surface reaction only, least of 4 offsets")),
    ("rival_varies_least", "bound", dict(min=3.0, basis=CH, note="average over the plain mean, largest over smallest, least of 4 offsets")),
    ("rival_quad_gap", "bound", dict(max=1e-9, basis="tolerance", note="Gauss rule against adaptive quadrature")),
] + [(n, "value", V(1e-3)) for n in (
    "one_plain_min", "one_plain_max", "one_spare_min", "one_spare_max", "one_T_min", "one_T_max", "one_5mV_min", "one_5mV_max", "one_20mV_min", "one_20mV_max",
    "average_5mV_min", "average_5mV_max", "one_q0.1_min", "one_q0.1_max", "one_q0.9_min", "one_q0.9_max", "average_q0.1_min", "average_q0.1_max",
    "average_q0.9_min", "average_q0.9_max", "component_one_min", "component_one_max", "gallery_one_min",
    "gallery_one_max", "component_raw_span", "gallery_raw_span", "component_mismatch_max", "rival_span_max", "rival_ratio_most", "rival_varies_most",
    "rival_one_varies_least", "rival_one_varies_most", "rivalk_span_min", "rivalk_span_max", "rivalk_ratio_least", "rivalk_ratio_most", "rivalk_varies_least",
    "rivalk_varies_most", "shift_one_min", "shift_one_max", "shift_charge_min", "shift_charge_max",
    "slope_one_min", "slope_one_max", "slope_charge_min", "slope_charge_max", "slope_level_min", "slope_level_max")]
SPEC += [(f"best_e_q{q}", "value", dict(rtol=1e-3, note="weak: its break row fails it only because every exponent is equal there"))
         for q in M.QS]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)
for lit, name in (("71", "chi_span"), ("2.85", "ratio_most"), ("0.96", "one_min"), ("1.03", "one_max"), ("124", "rival_span_min"),
                  ("2.38", "rival_ratio_least"), ("0.70", "shift_one_min"), ("1.33", "shift_one_max"), ("0.81", "shift_charge_min"),
                  ("1.29", "shift_charge_max"), ("39", "raw_span_min"), ("57", "raw_span_max"), ("0.67", "slope_one_min"), ("1.29", "slope_one_max"),
                  ("11", "slope_shift_below3"), ("0.93", "slope_charge_min"), ("1.07", "slope_charge_max"),
                  ("0.77", "slope_level_min"), ("1.23", "slope_level_max")):   # the opening paragraphs and Reuse
    claims.says(lit, name)
assert B["one_inside"] == B["n_readings"], "'at every step' in the opening paragraph"

# %%
g_ = C0.table["graphite"]
_sw = g_.copy()
_sw[[0, 2], 2] = g_[[2, 0], 2]
_x5 = M.with_entry(C0, "graphite", 4, 1, value=0.06474)
_nx = M.with_entry(M.with_entry(C0, "nmc", 0, 2, value=1.09671), "lfp", 0, 2, factor=1.1)
AV = ("average_min", "average_max", "one_min", "one_max", "average_q0.1_max")
ONE_NAMES = tuple(n for n, _, _ in SPEC if n != "one_inside")   # its count depends on the number of staircases
ROWS = [  # (label, configuration, studies rerun, claims recorded or None for all)
    ("Fig. 1 read with omega as in Eq. 3", replace(C0, fig1_power=1), ("figures",), None),
    ("omega replaced by 1/omega in Table I", replace(C0, power=-1), ("isotherm", "printed", "figures", "half"), None),
    ("omega_1 and omega_3 of graphite exchanged", replace(C0, table={**C0.table, "graphite": _sw}), ("isotherm", "figures"), None),
    ("omega_1 of graphite ten times too large", M.with_entry(C0, "graphite", 0, 2, 10.0), ("isotherm", "rounding", "half"), None),
    ("omega_2 of graphite ten times too large", M.with_entry(C0, "graphite", 1, 2, 10.0), ("isotherm",), None),
    ("X_5 of graphite 0.06474 (digits exchanged)", _x5, ("isotherm",), None),
    ("omega_3 of the spinel ten times too large", M.with_entry(C0, "lmo3", 2, 2, 10.0), ("isotherm", "printed"), None),
    ("omega_1 of NMC 1.09671, omega_1 of LFP 10 % high", _nx, ("isotherm", "printed", "figures"), None),
    ("omega_1 of LFP ten times too small", M.with_entry(C0, "lfp", 0, 2, 0.1), ("isotherm", "printed", "figures"), None),
    ("drawn model line of Fig. 3 taken for the measured curve", replace(C0, fig3_curve="drawn_model_mdxdU_per_V"), ("figures", "slope"), None),
    ("310 K instead of 298 K in the closed forms", replace(C0, T=310.0), ("isotherm", "printed", "figures"), None),
    ("cylinder divergence (nu = 1)", replace(C0, nu=1), ("ladder",), None),
    ("backward Euler", replace(C0, euler=True), ("ladder",), None),
    ("mobility of the inner cell instead of the face", replace(C0, inner=True), ("ladder",), None),
    ("small steps divided by chi at the end of the step", replace(C0, end_chi=True), ("small",), None),
    ("small steps back shifted by 0.5 mV", replace(C0, back_shift=0.5), ("small",), None),
    ("one ideal gallery instead of Table I (offset 0)", replace(C0, stairs_model="one", richardson=False, offsets=(0.0,)), ("stairs", "uptakes"), ONE_NAMES),
    ("chi at mid-potential instead of the plain mean", replace(C0, plain_at_mid=True), ("stairs", "uptakes", "range", "laws"), None),
    ("plain mean instead of the weighted mean", replace(C0, weight=0.0), ("stairs", "uptakes", "range", "laws", "interface"), None),
    ("readings at q = 0.9 judged as readings at 0.5", replace(C0, q=2), ("stairs", "range", "laws"), None),
    ("solver on the component law, correction on Eq. 29 (offset 0)", replace(C0, solver_law="component", offsets=(0.0,)), ("stairs", "uptakes"), AV),
    ("surface reaction with a linear x(U)", replace(C0, rival="linear"), ("interface",), None),
    ("second rate coefficient x(1-x) instead of its square root (sensitivity)", replace(C0, rival_k=1.0), ("interface",), None),
    ("error of x(U) 2 mV instead of 1 mV (sensitivity)", replace(C0, shift_mV=2.0), ("shift", "slope"), None),
    ("Gauss route only: surface over volume of a slab", replace(C0, rival_area=1.0), ("interface",), None),
]
claims.define_rows([r[0] for r in ROWS])
_t = time.time()
BREAK = []
for row, cfg, only, names in ROWS:
    Db = M.run(cfg, only, DATA)
    for name, kind, opt in SPEC:
        if name in Db and (names is None or name in names) and not opt.get("structural"):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _t
assert M.solver_record()[1] == 0

# %%
print(f"{'injected defect or competing reading':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, *_ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    hit.sort(key=lambda h: dict((n, k == "value") for n, k, _ in SPEC)[h[0]])
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted({n for n, _, o in SPEC if not o.get("structural")} - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(SPEC)} claims are failed by at least one row, 1 is structural; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# The row on the component law runs the staircase at offset 0 only and is recorded for the corrected values, which lie inside the 5 % window at offset 0 without the defect (table above).
#
# **What the page does not claim.** That $D_0$ is constant in graphite: it is the hypothesis. That a spread or an asymmetry of measured diffusivities shows a Darken factor. That the diffusion equation in
# $U$, its use with this table, the averaging of two directions, or the correction of a single step is new. That a finite step on a
# composition-dependent diffusivity gives a reading that depends on the size and the direction of the step: Ruthven (1984, Principles of
# Adsorption and Adsorption Processes, pp. 170 to 173) shows this for adsorption with one constant $D_0$ and a Langmuir isotherm, and
# describes measured uptake and release of ethane in zeolite 4A with it. That the 5 % holds for a measured electrode, for a surface reaction in series, or for another way of reading the step. That the
# paper's fits are wrong. No statement here is about a measured diffusivity or a reaction rate.

# %% [markdown]
# ## What pymrm adds
#
# The nonlinear sphere: `construct_grad`, `construct_div` and `newton` solve all steps of a staircase as columns of one system, with the potential as the unknown and an exact sparse
# Jacobian; `checks.check_jacobian`, `checks.observed_orders` and `checks.find_roots` do the checks. The isotherm, the factor $\chi$, the means and the surface-reaction case are numpy and
# scipy. The check values show that scipy alone can solve the same problem; pymrm makes it short. The 2017 paper solves no diffusion problem; the flux law and $\chi$ are in Baker and Verbrugge (2012), the sphere in Baker and Verbrugge (2018). The weighted mean is of the type that Crank (1956, section 11.7, p. 256) gives for the initial rates of sorption and desorption; its use here, for potential steps on Table I graphite, a sphere and a reading at half uptake, is this page's.

# %% [markdown]
# ## Reuse
#
# - **Correct one step.** `chi_mean(iso, U_start, U_end, 1.0)` is the weighted mean for a reading at half uptake of a sphere; other shapes were not computed here. It needs $x(U)$ over the step, not a derivative. Use steps of 10 mV or less on a material with plateaus as
#   flat as these (width $\omega RT/F$ about 2 mV); flatter ones were not computed. The computed cases are 5, 10 and 20 mV and 288, 298 and 308 K; at 20 mV the error is larger than 5 %. The 5 % needs the surface at equilibrium and an exact $x(U)$.
# - **Check the error of $x(U)$ first.** The 5 % is the error of the formula when $x(U)$ is exact. With Table I shifted by 1 mV either way
#   along the potential axis (10 mV steps, offset 0, half uptake) the corrected value runs from 0.70 to 1.33 $D_0$; with $\Delta x$ from
#   the unshifted curve, as a measured charge would give it, and the shifted table for the rest, from 0.81 to 1.29 $D_0$. Other starting points of the steps can widen these ranges. The paper's
#   lithium-aluminium reference wires hold their potential within 1 to 2 mV over a week, but different wires lie between 0.375 and 0.385 V
#   (pp. E3243 and E3244). `chi_mean` takes $\Delta x$ from the isotherm.
#   Compute `chi_mean` also with both potentials shifted by plus and minus your own error, and leave out the steps where it changes by more
#   than the error you accept. The error of the formula itself, up to 5 % for 10 mV steps, can come on top of it. An error below 1 mV is not safe either.
# - **Compare the charge of each step with $\Delta x$ of the isotherm.** The shift finds an error in the potential, not one in the slope. On the
#   twelve 10 mV steps between 0.145 and 0.205 V, `chi_mean` with the measured slope of Fig. 3 (DIGITISED) is 0.67 to 1.29 times that of
#   Table I, although a shift of 1 mV changes 11 of them by less than 3 %. Multiply `chi_mean` by $\Delta x$ of the isotherm over the
#   measured $\Delta x$: on these steps that leaves 0.93 to 1.07. It needs the right occupancy as well; one that is 0.03 off makes it 0.77 to 1.23.
# - **Look at the corrected value over many steps.** A spread or a direction dependence alone does not show that $D_0$ is constant. If the
#   corrected value varies, $D_0$ may itself depend on composition, the constant may belong to another law, the surface may not be at
#   equilibrium, or $x(U)$ may be wrong; the correction does not say which. If it
#   stays the same, that agrees with a constant $D_0$ in the law used for the correction; it does not prove it, because the page computes
#   one mechanism besides diffusion, the surface reaction alone, with two rate coefficients.
# - **Other settings:** `staircase(replace(C0, hi=..., lo=...), step=..., off=..., T=...)`. For the other materials of Table I only $\chi$ was computed here, not the steps.
# - **Related pages:** `A4.7` makes the same separation of mobility and thermodynamic factor for two adsorption sites and shows the asymmetry of uptake and release; here the isotherm is the printed table of an electrode,
#   the experiment is a potential step, and the question is what a single step averages. `J3.5`, `J3.17` and `J3.4` use one Fick diffusivity per electrode. `J1.7` has diffusion in a sphere with a linear isotherm, and `J1.1` the ideal gallery ($\omega = 1$).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

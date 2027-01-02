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
# title: "Aillet et al. (2015): diffusion limitation in a microphotoreactor, light gradient and velocity profile together"
# description: "What slow diffusion over the depth costs in a thin channel lit through both walls: the light gradient alone, the velocity profile alone, and the part that arises only when both act."
# categories: [sec:J, struct:S6, struct:S5, tier:T2, data:tier2]
# date: 2026-12-23
# ---
#
# # Aillet et al. (2015): diffusion limitation in a microphotoreactor, light gradient and velocity profile together
#
# **Catalog ID:** `J6.7` · **Structures:** `S6`, `S5` · **Tier:** T2
#
# **In a thin channel lit through both walls, slow diffusion over the depth costs conversion in two ways that strengthen
# each other when the product absorbs light too: the light fades with depth, and the liquid at the lit walls flows
# slowest.** In the example of Aillet et al. (2015), with absorbance 10 and a product that absorbs as strongly as the
# reactant, ten times the light flux that they advise as the maximum gives 88.7 % conversion, where a channel mixed over
# its depth gives 95 % for the same light per volume of liquid. The paper names both causes, and this page switches them
# on one at a time in its model: the fading light alone costs 2.1 points, the velocity profile alone 1.1. The other half
# of the loss arises only when both act, because the liquid at the walls gets the most light and also stays the longest.
# An even velocity, or even light, would remove more than half of the loss here, but not at every absorbance.
#
# If the product does not absorb and the velocity is even, nothing is lost in this model, however slow the diffusion;
# the paper finds that slow diffusion matters little when only the reactant absorbs (p. 1294). These are results of a
# model, not of an experiment. "Alone" means that the other of the two is even over the depth.
#
# The *light dose* is the light received per volume of liquid during its stay; here it is the dose that gives 95 %
# when the depth is mixed. The *absorbance* is Napierian and is 10 in the example: reactant and product together,
# each at the inlet concentration of the reactant; the liquid itself has an absorbance of 5 at every conversion,
# which is 2.2 on the decadic scale. The table for a product that absorbs more, less or not at all, for
# light through one wall, and the limit without diffusion follow in the Results.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J6.7-aillet-microphotoreactor-diffusion-limitation"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_convflux_upwind, NumJac, newton,
# checks.find_roots; here checks.check_jacobian. numpy and scipy: the second routes.
import re
import time
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm import checks
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}
INF = np.inf


def say(text, **v):
    """Prose with ``<<name:format>>`` filled by code, so that its numbers cannot drift."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# A microreactor is used for photochemistry because its depth is small: light reaches the whole liquid, and
# diffusion evens out the concentration over the depth. Aillet, Loubiere, Prat and Dechy-Cabaret ask when the second
# part fails. They name two origins of concentration gradients over the depth, "the heterogeneous velocity field or
# the heterogeneous kinetic rate field (light attenuation)" (p. 1289), sort them by three characteristic times
# (Fig. 2), and compute the conversion that is lost (Figs. 5 to 8). They explain the loss by a film of product at
# the lit wall that diffusion does not renew (p. 1294).
#
# Every result at finite or infinite diffusion time in the article has the laminar velocity profile and the fading
# light together. The article does not separate what each costs. This page does, by making one of them even over the
# depth at a time. The Supporting Information of the paper (boundary conditions, two limit cases, concentration
# fields) was not read. A review by the same group (Loubiere et al., 2016, pp. 126 to 128) names both causes too and
# does not separate them on those pages. The review cites a conference paper of the group (IMRET13, 2014) for an
# experimental demonstration; it was not read.

# %% [markdown]
# ## The published model
#
# A liquid flows between two parallel plates; light enters through one or both plates, normal to them. The reactant
# A turns into B with a constant quantum yield, and both may absorb. With $y$ the depth over the channel depth $W$,
# $C$ the concentration of A over its inlet value and $s$ the light dose received so far, Eqs. 1 and 16 read
#
# $$6y(1-y)\frac{\partial C}{\partial s}=\frac{1}{Da_{II}}\frac{\partial^2 C}{\partial y^2}
#   -\frac{A}{1+v}\,C\,(E_++E_-)$$
#
# $$\frac{dE_+}{dy}=-A\,a\,E_+,\qquad \frac{dE_-}{dy}=+A\,a\,E_-,\qquad a=b\,C+(1-b)(1-C)$$
#
# | symbol | paper | meaning | code |
# |---|---|---|---|
# | $A$ | $A_e^0$ | absorbance, $(\kappa_A+\kappa_B)C_{A0}W$, Napierian (decadic times 2.303) | `A` |
# | $b$ | $\beta_A$ | share of the reactant in the absorption coefficients, $\kappa_A/(\kappa_A+\kappa_B)$: 0.5 when the product absorbs as strongly as the reactant, 1 when it is transparent | `b` |
# | $s$, $Da_I$ | $Da_I x^*$, $Da_I$ | dimensionless light dose, $\Phi\,b\,$(light received per volume of liquid during the stay)$/C_{A0}$ (Eq. 20), with $\Phi$ the quantum yield | `dose` |
# | $Da_{II}$ | $Da_{II}$ | time to diffuse over the depth divided by the time of the photoreaction: small means mixed over the depth | `daii` |
# | $v$ | $\upsilon$ | 1 with both walls lit, 0 with one | `v` |
# | $E_\pm$ | $E^*_+$, $\upsilon E^*_-$ | light in the two directions over the flux at the wall | `z[..., 1:]` |
#
# The conversion is the flux mean, $X=1-\int_0^1 u\,C\,dy$ at the outlet (Eq. 24). For $Da_{II}\to0$ the depth is
# mixed and Eq. 31 gives $dX/ds=\frac{1-X}{a}\,(1-e^{-Aa})$ with $a=b(1-X)+(1-b)X$.
#
# **Signs and factors.** The last line of Eq. 16 (p. 1287) prints $dE_-/dy$ with a minus sign, and so does the middle
# member of the second line of Eq. 13; the last member of Eq. 13 has the plus sign that light entering at $y=1$
# needs, and the page uses it. Eq. 30 (p. 1290) has the factor $A\,b\,Da_I$ where Eq. 16 gives $A\,Da_I/(1+v)$; the two
# are equal only if $b(1+v)=1$, which holds in the paper's case $b=0.5$, $v=1$. The page uses Eq. 16, which agrees with
# Eq. 31.
#
# **Boundary conditions.** The article refers to its Supporting Information for them. The page takes $E_+(0)=1$ and
# $E_-(1)=v$, as in Eq. 30, and no flux of A through the walls, as the flat ends of the profiles in Fig. 6 show. The
# walls do not reflect (p. 1286). $C_B=1-C_A$ over the depth holds only if A and B have the same diffusivity; the
# paper uses it (Table 2) and does not say it.
#
# **What the page changes.** *Even velocity*: $u=1$ over the depth. *Even light*: for the same mean composition, the
# light absorbed in the whole depth is the same, but every depth gets the same intensity, so the local rate is $C\,(1-e^{-A\bar a})/\bar a$ with $\bar a$
# the depth mean of $a$. At $b=1/2$ this is a constant, $2(1-e^{-A/2})\,C$. Both are CHOSEN by the page and are not in
# the paper.
#
# **When nothing is lost.** Let only the reactant absorb ($b=1$). Integrating the light equations over the depth gives
# $\frac{d}{ds}\int u\,C\,dy=-(1-e^{-Am})$ with $m=\int C\,dy$, at any $Da_{II}$. With $u=1$ the integral on the
# left is $m$ itself, so $m$ follows the equation of the mixed channel whatever the diffusion. It needs parallel plates,
# light normal to them, a constant quantum yield, no flux at the walls, and a velocity that is even over the depth.
# With the laminar profile and both walls lit $m<1-X$, because the slow liquid is converted further and counts more in
# $m$ than in the flux: less light is absorbed. For $A\,m\gg1$ the bracket is 1 and this loss disappears. With one wall
# lit the slow liquid at the dark wall keeps its reactant; at high absorbance and slow diffusion more light can then be
# absorbed than in the mixed channel, and the conversion is slightly higher.

# %% [markdown]
# ## Parameters and assumptions
#
# - **The example** (Eq. 44, p. 1297): depth 1 mm, both walls lit, 10 mol m⁻³, absorbance 10, $b=0.5$, quantum yield 1;
#   diffusivity 10⁻⁹ m² s⁻¹ (assumed in the paper, p. 1296). The paper's maximum flux follows from $Da_{II}=1$. Ten
#   times that flux is $Da_{II}=10$; both lie in the range of 10⁻⁵ to 10⁻³ einstein m⁻² s⁻¹ that the paper calls typical (p. 1289).
# - **$b=0.5$ is a convenient case, not a typical one.** The paper takes it "For pedagogic purposes" (p. 1292), because then
#   "the absorbance does no longer depend on the conversion" (p. 1293).
# - **Dose:** the one that gives 95 % conversion in the depth-mixed channel, as in Fig. 7 (p. 1293).
# - **Taken from the paper:** collimated light, no axial diffusion, isothermal, one wavelength.
# - **CHOSEN by the page:** even velocity, even light, the reversed profile, one-sided light at the same total light,
#   $Da_{II}=1$, 10, 100 and infinity, the scan grid, the grids and every threshold.

# %%
C0 = M.Config()
EX = M.example_rows()
_lab = dict(depth=1e-3, conc=10.0, diffusivity=1e-9, kappa_a=500.0, kappa_b=500.0)   # Eq. 44 (p. 1297), p. 1296
_levels = [M.numbers_from_lab(flux=f, **_lab)["daii"] for f in (1e-5, 1e-4, 1e-3)]
assert np.allclose(_levels, [1, 10, 100])
_tau = [M.mixed_dose(10.0, 0.5) * M.numbers_from_lab(flux=f, **_lab)["tau_r"] for f in (1e-5, 1e-4)]
say("The example channel at 10⁻⁵, 10⁻⁴ and 10⁻³ einstein m⁻² s⁻¹ has $Da_{II}$ = <<a:.0f>>, <<b:.0f>> and <<c:.0f>>. The residence "
    "time for the 95 % dose (mixed depth) is <<t:.1f>> min at the first flux (the paper prints about 25 min, p. 1297) and <<u:.0f>> s "
    "at the second.", a=_levels[0], b=_levels[1], c=_levels[2], t=_tau[0] / 60, u=_tau[1])

# %% [markdown]
# ## The data
#
# Table 5 is printed; the points of Figs. 5 to 8 are DIGITISED model curves and markers of the paper, not measurements.
# The paper has no experiment (p. 1298). They test whether this page solves the model of the paper; no number of the
# opening rests on them. The check values were computed by other scripts, without this page's code.

# %%
FILES = {"fig5": "fig5-conversion", "fig6": "fig6-centre-concentration", "fig7": "fig7-conversion",
         "fig8a": "fig8a-dose", "fig8b": "fig8b-dose", "table5": "table5"}
DATA = {k: load_data(f"aillet-2015-{f}.csv", page=PAGE) for k, f in FILES.items()}
CHECKS = ["check_values.csv", "check_values_added.csv"]
DATA["checks"] = [load_data(f, page=PAGE) for f in CHECKS]
for f in [f"aillet-2015-{f}.csv" for f in FILES.values()] + CHECKS:
    print(cite_data(load_meta(f, page=PAGE)))
print({k: len(v) for k, v in DATA.items() if k != "checks"}, "rows")

# %% [markdown]
# ## PyMRM implementation
#
# `model.Channel` marches a batch of cases along the channel. The unknowns are `(n_case, n_y, 3)`: concentration and the
# light leaving each cell in the two directions.
#
# - **Diffusion** with `construct_grad` and `construct_div` (`nu=0`, parallel plates), no flux at the walls.
# - **Light is transport without a time**: each direction is a first-order upwind flux
#   (`construct_convflux_upwind`) with the wall flux as inlet and `{"outflow": True}` where it leaves. In a cell of
#   constant $a$ the absorbed light is the light leaving times $e^{Aah}-1$, which makes the upwind step exact. The rate uses
#   this same absorbed light, so light in equals light out plus light absorbed in every cell.
# - **Speeds** are cell means of the parabola, so that the flow through the cells adds up.
# - **Along the channel** SDIRK2 on steps that end at $(k/n)^2$, as many steps as cells. Each stage is one `newton` solve
#   with the operators assembled once and `NumJac` for the local terms.
# - Values are Richardson extrapolations from 40 and 80 cells.
#
# Even light at $b\ne1/2$ needs the depth mean of the concentration in the local rate, which this stencil does not couple.
# Those runs use the SciPy route only (`model.Spectral`: Gauss collocation over the depth, Radau along the channel). pymrm
# covers $b=1/2$ and every case with the light gradient.

# %%
_s = time.time()
FV = M.fv_rows()
ALL = FV | M.other_rows(FV)
DEV = {}
for f, t in zip(CHECKS, DATA["checks"]):
    print(f, end=": ")
    DEV |= assert_check_values({n: ALL[n] for n in t.name}, f, page=PAGE)
_ch = M.Channel([10.0, 3.0], [0.5, 0.9], 1.2, [10.0, INF], n=8)
_z = _ch.initial() * np.linspace(0.6, 0.95, 8)[None, :, None]
_j = checks.check_jacobian(lambda x: _ch.residual(x, _ch.initial().ravel(), 0.1), _z)
print("Jacobian against central differences:", "ok" if _j["ok"] else "FAIL", f"(here {_j['max_rel_error']:.1e})")
assert _j["ok"]
TIMES["check values"] = time.time() - _s

# %% [markdown]
# ## Results
#
# ### R1. What each cause costs alone, and what needs both

# %%
_s = time.time()
B = M.run(C0, ("message", "levels", "dose", "middle", "roots", "removed"), DATA)
LEVELS = [("1", 1.0), ("10", 10.0), ("100", 100.0), ("infinity", INF)]
SPLIT = {"10": (B["loss_light"], B["loss_velocity"], B["loss_both"])}
for tag, key in (("1", "D1"), ("100", "D100"), ("infinity", "Dinf")):
    SPLIT[tag] = tuple(B[f"{q}_{key}"] for q in ("light", "velocity", "both"))
_rows = "".join(f"| {t} | {L:.2f} | {V:.2f} | {T:.2f} | {T - L - V:.2f} ({100 * (T - L - V) / T:.0f} %) | {L:.2f} / {T - V:.2f} | "
                f"{V:.2f} / {T - L:.2f} |\n" for t, _ in LEVELS for L, V, T in [SPLIT[t]])
display(Markdown("Points of conversion lost at absorbance 10, $b=0.5$, both walls lit, at the dose for 95 % in the mixed channel:\n\n"
                 "| $Da_{II}$ | light gradient only | velocity profile only | both | only when both act | light switched on first / last | "
                 "velocity first / last |\n|---|---|---|---|---|---|---|\n" + _rows))
_drows = "".join(f"| {t} | +{L:.1f} % | +{V:.1f} % | +{T:.1f} % | {100 * (T - L - V) / T:.0f} % |\n"
                 for (t, _), (L, V, T) in zip(LEVELS, B["dose_table"]))
display(Markdown("The same on the scale of the dose, extra light needed to reach 95 %:\n\n"
                 "| $Da_{II}$ | light gradient only | velocity profile only | both | share that needs both |\n|---|---|---|---|---|\n" + _drows))
say("**The two parts do not add up, so a share of one cause depends on the order.** At $Da_{II}=10$ the light gradient costs <<l:.2f>> points "
    "when it is the only cause and <<ll:.2f>> when it is added to the laminar profile; the velocity profile <<v:.2f>> and <<vl:.2f>>. What does not "
    "depend on the order: each cause alone, the part that needs both (<<j:.0f>> % of the loss in points, <<jd:.0f>> % in dose), and the ranking, light above "
    "velocity at this absorbance. An even velocity removes <<rf:.0f>> % of the loss, even light <<re:.0f>> %.",
    l=B["loss_light"], ll=B["loss_both"] - B["loss_velocity"], v=B["loss_velocity"], vl=B["loss_both"] - B["loss_light"],
    j=100 * B["joint_share"], jd=100 * B["dose_joint_share"], rf=100 * B["removed_by_flat_flow"], re=100 * B["removed_by_even_light"])
TIMES["message"] = time.time() - _s

# %%
_dose = M.mixed_dose(10.0, 0.5)
_ch = M.Channel(10.0, 0.5, _dose, 10.0, v=np.array([1.0, 1.0, 1.0, 0.0]), flow=np.array(["laminar", "flat", "laminar", "laminar"]),
                even=np.array([False, False, True, False]), n=80)
_ch.march()
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for k, (lab, st) in enumerate([("both causes", "-"), ("light gradient only", "--"), ("velocity profile only", "-."),
                               ("both causes, one wall lit", ":")]):
    ax[0].plot(_ch.y, _ch.C[k], st, color=f"C{k}", label=lab)
ax[0].axhline(0.05, color="0.5", lw=0.8, label="mixed over the depth")
ax[0].set(xlabel="depth, y / W", ylabel="exit concentration of A, C / C_A0", title="$Da_{II}$ = 10, absorbance 10, b = 0.5")
ax[0].legend(fontsize=8)
_d = np.logspace(-1, 4, 60)
_c = np.array([M.linear_losses(10.0, d) for d in _d])
for k, lab in ((2, "both causes"), (0, "light gradient only"), (1, "velocity profile only")):
    ax[1].semilogx(_d, _c[:, k], color=f"C{(1, 2, 0)[k]}", label=lab)
    ax[1].plot([1, 10, 100], [SPLIT[t][k] for t in ("1", "10", "100")], "o", color=f"C{(1, 2, 0)[k]}", ms=5)
    ax[1].axhline(SPLIT["infinity"][k], color=f"C{(1, 2, 0)[k]}", lw=0.7, ls=":")
ax[1].set(xlabel="$Da_{II}$ (diffusion time over reaction time)", ylabel="conversion lost, points",
          title="lines: eigenvalue route; circles: pymrm; dotted: no diffusion")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("**Why the joint part is large.** Without diffusion each layer gets its own dose, light times time. In the middle of the channel the light is "
    "<<m:.2f>> of the depth mean and the time <<t:.2f>> of the mean residence time, so the dose is <<d:.2f>> of the mean: the least lit liquid "
    "is also the fastest.",
    m=B["middle_light"], t=B["middle_dose"] / B["middle_light"], d=B["middle_dose"])
_t = [(X, *M.linear_losses(10.0, 10.0, X)) for X in (0.5, 0.8, 0.9, 0.95, 0.99)]
print("Other doses, DaII = 10, absorbance 10, b = 0.5 (eigenvalue route), points lost")
print("  X mixed   light only   velocity only   both   needs both")
for X, L, V, T in _t:
    print(f"  {X:5.2f}   {L:8.2f}   {V:10.2f}   {T:9.2f}   {100 * (T - L - V) / T:5.0f} %")

# %% [markdown]
# ### R2. Another product, and light through one wall

# %%
_s = time.time()
B |= M.run(C0, ("other_b", "half", "equal"), DATA)
_name = {"b025": "$b=0.25$, product absorbs 3 times as strongly", "b09": "$b=0.9$, product absorbs 1/9 as strongly",
         "b1": "$b=1$, product transparent", "one": "$b=0.5$, one wall lit, same total light"}
_all = [("$b=0.5$, the example", B["loss_light"], B["loss_velocity"], B["loss_both"])]
_all += [(_name[t], abs(L) if t == "b1" else L, V, T) for t, _, _, L, V, T, _ in B["other_rows"]]
display(Markdown("Points lost at $Da_{II}=10$, absorbance 10, each at its own dose for 95 % in the mixed channel:\n\n"
                 "| case | light gradient only | velocity profile only | both | only when both act |\n|---|---|---|---|---|\n"
                 + "".join(f"| {n} | {L:.2f} | {V:.2f} | {T:.2f} | {100 * (T - L - V) / T:.0f} % |\n" for n, L, V, T in _all)))
say("At $b=0.9$ the velocity profile is the larger cause. At $b=1$ the light gradient alone costs nothing (the identity above), but added to the "
    "laminar profile it still raises the loss, from <<v:.2f>> to <<t:.2f>> points, and even light then removes <<eb:.0f>> % of the loss. With one wall "
    "lit half of the slow liquid lies in the dark: the part that needs both causes falls from <<jp:.2f>> to <<jo:.2f>> points, while the light "
    "gradient alone costs <<lo:.1f>> points instead of <<l2:.2f>>, so the share that needs both falls to <<o:.0f>> %.\n\n"
    "A second test uses a *device* that is not a flow: both walls lit and the same speeds in reverse order, fast at the walls and slow in the middle. At "
    "$Da_{II}=10$ the loss is then <<r:.2f>> points, less than the <<l:.2f>> of the light gradient with an even velocity. The spread of the "
    "speeds is the same; only its place has changed.",
    v=B["velocity_b1"], t=B["both_b1"], eb=100 * B["removed_even_light_b1"], jp=B["joint_points"], jo=B["joint_points_one"],
    o=100 * B["joint_one"], lo=B["light_one"], l2=B["loss_light"], r=B["loss_reversed"], l=B["loss_light"])
print("share of the loss removed at absorbance 10, both walls lit")
print("  b      DaII   by even velocity   by even light")
for b, d, f, e in B["half_rows"]:
    print(f"  {b:4.2f}  {d:5g}   {100 * f:12.0f} %   {100 * e:12.0f} %")
say("At absorbance 10 and for $b$ from 0.1 to 0.9, not for a transparent product, either change removes more than half of the loss in <<n:d>> of "
    "<<k:d>> entries of this table (smallest <<m:.0f>> %). This is not general: see the scan.", n=B["removed_over_half"], k=2 * len(B["half_rows"]), m=100 * B["removed_min"])
TIMES["other b"] = time.time() - _s

# %% [markdown]
# ### R3. Scan of absorbance and product

# %%
_s = time.time()
B |= M.run(C0, ("joint",), DATA)
for d, (L, V, T) in B["scan"].items():
    print(f"DaII = {d:g}: points lost, both walls lit; absorbance " + " ".join(f"{a:6g}" for a in M.SCAN_A))
    for k, b in enumerate(M.SCAN_B):
        for lab, q in (("light only", np.abs(L) if b == 1 else L), ("velocity only", V), ("both", T), ("needs both, %", 100 * (T - L - V) / T)):
            print(f"  b = {b:4.2f}  {lab:14s}             " + " ".join(f"{x:6.2f}" if "%" not in lab else f"{x:6.0f}" for x in q[k]))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), sharex=True)
for a, b in zip(ax, (0.5, 0.9)):
    k = M.SCAN_B.index(b)
    L, V, T = (q[k] for q in B["scan"][10.0])
    for q, lab in ((T, "both"), (L, "light gradient only"), (V, "velocity profile only"), (T - L - V, "needs both")):
        a.plot(M.SCAN_A, q, "o-", ms=3, label=lab)
    a.set(xlabel="absorbance", ylabel="conversion lost, points", title=f"$Da_{{II}}$ = 10, b = {b}")
ax[0].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
print("absorbance above which the light gradient alone costs more than the velocity profile alone (bracket of the scan)")
for d, (L, V, T) in B["scan"].items():
    out = []
    for k, b in enumerate(M.SCAN_B[1:], 1):
        j = np.flatnonzero(np.diff(np.sign(L[k] - V[k])))
        assert len(j) == 1
        out.append(f"b = {b:g}: {M.SCAN_A[j[0]]:g} to {M.SCAN_A[j[0] + 1]:g}")
    print(f"  DaII = {d:g}   " + ";  ".join(out))
_L, _V, _T = B["scan"][INF]
_k, _i, _i5 = M.SCAN_B.index(0.5), M.SCAN_A.index(15), M.SCAN_A.index(5)
say("In all <<n:d>> cases of the scan some loss needs both causes (smallest <<m:.3f>> points, at low absorbance). For $b$ below 1 and both walls "
    "lit, the light gradient overtakes the velocity profile as the absorbance rises; for $b=0.5$ the two cost the same at absorbance <<e:.2f>> ($Da_{II}=10$: <<e10:.2f>>), <<q:.2f>> points each without "
    "diffusion. Outside absorbance 10 one change may not be enough: without diffusion and at $b=0.5$, an even velocity removes "
    "<<f:.0f>> % of the loss at absorbance 15, and even light <<g:.0f>> % at absorbance 5.",
    n=2 * len(M.SCAN_A) * len(M.SCAN_B), m=B["joint_min"], e=B["A_equal_Dinf"], e10=B["A_equal_D10"], q=B["equal_loss"],
    f=100 * (1 - _L[_k, _i] / _T[_k, _i]), g=100 * (1 - _V[_k, _i5] / _T[_k, _i5]))
_Ld, _Vd, _Td = B["scan"][10.0]
print("share of the loss removed at DaII = 10, b = 0.5, both walls lit")
print("  absorbance   by even velocity   by even light")
for a in (5, 10, 15, 20):
    j = M.SCAN_A.index(a)
    print(f"  {a:10g}   {100 * (1 - _Ld[_k, j] / _Td[_k, j]):14.0f} %   {100 * (1 - _Vd[_k, j] / _Td[_k, j]):11.0f} %")
_f8 = DATA["fig8a"]
_q = (_f8.DaI_no_diffusion / _f8.DaI_mixed).to_numpy(float)
_i1, _i3 = M.SCAN_A.index(1), M.SCAN_A.index(3)
say("The paper calls the doses at low absorbance and $b=0.5$ \"very close\" with and without diffusion (p. 1294). Without diffusion the model "
    "loses <<a:.1f>> points at absorbance 1 and <<b:.1f>> at 3, and Fig. 8A (DIGITISED) shows <<e:.0f>> % more light at absorbance <<x:g>>. At "
    "$Da_{II}=10$ the losses are <<c:.1f>> and <<d:.1f>> points.",
    a=_T[_k, _i1], b=_T[_k, _i3], e=100 * (_q[0] - 1), x=_f8.A.iloc[0], c=_Td[_k, _i1], d=_Td[_k, _i3])
say("The conclusion (p. 1298) says that the loss grows when $\\beta_A$ increases; Fig. 7A and p. 1293 show that at $A=10$ it grows when $\\beta_A$ "
    "decreases, as the authors write in 2016 (Loubiere et al., p. 128: \"The smallest the competitive absorption factor is ... the more "
    "pronounced the effect\"). The scan gives the same at absorbance 10. It is not a general rule: at absorbance 20 without diffusion the loss is "
    "<<a:.1f>> points at $b=0.25$ and <<c:.1f>> at $b=0.1$.",
    a=_T[M.SCAN_B.index(0.25), M.SCAN_A.index(20)], c=_T[M.SCAN_B.index(0.1), M.SCAN_A.index(20)])
TIMES["scan"] = time.time() - _s

# %% [markdown]
# ### R4. The page's model against Table 5 and Figs. 5 to 7

# %%
_s = time.time()
B |= M.run(C0, ("table5", "fig7", "figures"), DATA)
_p = DATA["table5"].eA.to_numpy(float)
_e15 = M.table5_ea(1.5, C0)
print("Table 5, mean rate of photon absorption by A (1000 b X / DaI)")
print("  DaII   printed   computed at the fitted dose   at the printed 1.5")
for d, p, q, r_ in zip(M.T5_DAII, _p, B["t5_ea"], _e15):
    print(f"  {d:5g}   {p:5.0f}   {q:14.2f}   {r_:22.2f}")
say("**Table 5.** The footnote prints $Da_I=1.5$. At exactly 1.5 the largest gap is <<w15:.2f>> units. One fitted dose, <<s:.4f>>, brings <<n:d>> of <<k:d>> "
    "rows within one unit, the largest gap being <<w:.2f>>; rounding explains 0.5. The same dose gives the <<nf:d>> centre concentrations of Fig. 6 at finite "
    "$Da_{II}$ (DIGITISED) within <<g:.4f>>. Why the fitted dose is not 1.5: cause not established. The drawn mixed-channel doses of "
    "Fig. 8A also lie at <<a:.3f>> to <<b:.3f>> of the exact ones. The footnote also says \"for a conversion of 95%\" (p. 1293); that "
    "dose, <<st:.3f>>, misses by up to <<sg:.1f>> units.",
    w15=np.abs(_e15 - _p).max(), s=B["t5_dose"], n=B["t5_within"], k=len(_p), w=B["t5_worst"], nf=len(B["fig6_mid"]), g=B["fig6_gap"],
    a=B["fig8a_mixed"].min(), b=B["fig8a_mixed"].max(), st=B["t5_stated_dose"], sg=B["t5_stated_gap"])
_read = load_meta("aillet-2015-fig7-conversion.csv", page=PAGE)["acquisition"]["estimated_error"]
say("**Fig. 7 (DIGITISED).** <<n:d>> markers, thirteen series of $b$ and absorbance, no fitted number: largest gap <<m:.4f>> in $X$, rms <<r:.4f>>. "
    "The estimated read error is <<err:s>>, so the largest gap is larger than the read error; all but <<nb:d>> of the <<na:d>> computed values of panel A lie "
    "above the reads; cause not established. "
    "**Fig. 5 (DIGITISED).** <<p:d>> reads at finite $Da_{II}$ within <<f:.4f>>. The curve labelled infinity lies up to <<i:.4f>> from the limit without "
    "diffusion and within <<j:.4f>> of the computed curve for $Da_{II}=1000$.",
    n=len(DATA["fig7"]), m=B["fig7_gap_max"], r=B["fig7_rms"], err=_read, nb=B["fig7_a_not_above"], na=B["fig7_a_points"], p=B["fig5_points"], f=B["fig5_gap"], i=B["fig5_gap_inf"], j=B["fig5_gap_1000"])
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, pan, key, lab in ((ax[0], "A", "beta", "b"), (ax[1], "B", "A", "absorbance")):
    q = DATA["fig7"].assign(x=B["fig7_x"])
    q = q[q.panel == pan]
    for i, (val, g) in enumerate(q.groupby(key)):
        a.semilogx(g.DaII, g.x, "-", color=f"C{i}", label=f"{lab} {val:g}")
        a.semilogx(g.DaII, g.X, "o", ms=4, mfc="none", color=f"C{i}")
    a.set(xlabel="$Da_{II}$", ylabel="exit conversion", title=f"Fig. 7{pan}: lines computed, circles digitised")
    if pan == "A":
        a.set_ylim(bottom=0.52)
    a.legend(fontsize=7, loc="lower left", ncol=2 if pan == "A" else 1)
_s5 = np.linspace(0.05, 4, 60)
for i, d in enumerate((1, 5, 10, 25, 50, 100, INF)):
    ax[2].plot(_s5, [M.linear_conversion(s, 10.0, d) for s in _s5], color=f"C{i}", lw=1)
    g = DATA["fig5"][DATA["fig5"].DaII == d]
    ax[2].plot(g.DaI, g.X, "o", ms=4, mfc="none", color=f"C{i}", label=f"$Da_{{II}}$ {d:g}")
ax[2].set(xlabel="$Da_I$ (dose)", title="Fig. 5: lines computed, circles digitised")
ax[2].legend(fontsize=7)
fig.tight_layout()
plt.show()

# %%
_lim = dict(A=10.0, daii=INF)
_x = M.conversion(A=[10.0, 10.0, 30.0, 10.0], b=[0.1, 0.9, 0.5, 0.5], dose=M.mixed_doses([10.0, 10.0, 30.0, 10.0], [0.1, 0.9, 0.5, 0.5]),
                  daii=[1000.0, 1000.0, INF, INF])
print("numbers printed in the text of the paper                          printed   computed")
for lab, p, q in [("dose for 95 %, b = 1, absorbance 1 (p. 1290)", "3.5", M.eq35(0.95, 1.0)),
                  ("dose for 95 %, b = 1, absorbance 3 (p. 1290)", "1.6", M.eq35(0.95, 3.0)),
                  ("dose for 95 %, b = 1, absorbance 10 (p. 1290)", "1", M.eq35(0.95, 10.0)),
                  ("dose for 95 %, b = 0.1, absorbance 10 (p. 1290)", "2", M.mixed_dose(10.0, 0.1)),
                  ("X at dose 1, mixed (p. 1293)", "almost 0.9", M.mixed_conversion_half(1.0, 10.0)),
                  ("X at dose 1, no diffusion (p. 1293)", "0.65", M.linear_conversion(1.0, 10.0, INF)),
                  ("X, b = 0.1, DaII = 1000 (p. 1293)", "0.7", _x[0]), ("X, b = 0.9, DaII = 1000 (p. 1293)", "0.87", _x[1]),
                  ("X, absorbance 30, no diffusion (p. 1293)", "0.32", _x[2]),
                  ("X, absorbance 10, no diffusion (p. 1293)", "0.78", _x[3])]:
    print(f"  {lab:60s} {p:>10s}   {q:8.4f}")
print(f"The text values differ by up to 0.04 from the computed ones; the markers of Fig. 7 by {B['fig7_gap_max']:.4f} at most.")
TIMES["paper"] = time.time() - _s

# %% [markdown]
# Not used: Figs. 3, 4 and 11 show the mixed channel. Fig. 10 is the paper's design diagram: the channel width at which
# $Da_{II}=1$, with the residence time of the mixed channel for a transparent product. Fig. 9 is the reciprocal of Fig. 8A (Eq. 36). Fig. 8 follows next.
# Every result above is either for the mixed channel or has the laminar profile and the fading light together, so none of
# them tests the split of R1.

# %% [markdown]
# ### R5. A product that does not absorb: how much more light

# %%
_s = time.time()
B |= M.run(C0, ("extra", "ten"), DATA)
_scan1 = M.study_extra_light(C0, tuple(float(a) for a in M.SCAN_A))["extra_all"]
assert np.all(np.diff(_scan1) < 0)
print("extra light for 95 % at b = 1 without diffusion, laminar flow")
print("  absorbance " + " ".join(f"{a:6g}" for a in M.SCAN_A))
print("  extra, %   " + " ".join(f"{100 * e:6.1f}" for e in _scan1))
print("Fig. 8 (DIGITISED), dose without diffusion over dose of the mixed channel")
print("  b = 1:  absorbance " + " ".join(f"{a:6g}" for a in DATA["fig8b"].A))
for lab, key in (("drawn", "fig8b_drawn"), ("computed, flux mean", "fig8b_flux"), ("computed, depth mean", "fig8b_depth")):
    print(f"  {lab:20s}" + " ".join(f"{x:6.3f}" for x in B[key]))
print("  b = 0.5: absorbance " + " ".join(f"{a:5g}" for a in DATA["fig8a"].A))
for lab, key in (("drawn / flux mean", "fig8a_flux"), ("drawn / depth mean", "fig8a_depth")):
    print(f"  {lab:20s}" + " ".join(f"{x:5.2f}" for x in B[key]))
say("The paper says of $b=1$ that \"for $1 \\le A_e^0 \\le 30$, the difference is smaller than 10%\" (p. 1294). With the conversion of Eq. 24 the "
    "computed difference is <<a:.1f>> % at absorbance 1, <<b:.1f>> % at 3, <<c:.1f>> % at 5 and <<d:.1f>> % at 10; it falls through 10 % at "
    "absorbance <<r:.2f>>, and is below 10 % from there to 30. Relative to the larger dose the first four are "
    "<<a2:.1f>>, <<b2:.1f>>, <<c2:.1f>> and <<d2:.1f>> %, and the same ones exceed 10 %. The curves drawn in Fig. 8B are closer together than the "
    "computed ones. A conversion defined by the plain depth mean would reproduce their ratio within <<e:.2f>> %, but it misses the "
    "curve without diffusion of Fig. 8A by up to <<f:.0f>> %, which the flux mean gives within <<g:.1f>> %. Cause not established.",
    a=100 * B["extra_b1_A1"], b=100 * B["extra_b1_A3"], c=100 * B["extra_b1_A5"], d=100 * B["extra_b1_A10"], r=B["A_ten_percent"],
    **{k: 100 * q / (1 + q) for k, q in zip(("a2", "b2", "c2", "d2"), B["extra_all"])},
    e=np.ceil(1e4 * B["fig8b_depth_off"]) / 100, f=100 * B["fig8a_depth_off"], g=np.ceil(1e3 * B["fig8a_flux_off"]) / 10)
_s10 = M.mixed_dose(10.0, 1.0)
_run = M.Spectral(10.0, 1.0, INF).solve(_s10)
_f7 = DATA["fig7"]
_x500 = _f7[(_f7.panel == "A") & (_f7.beta == 1) & (_f7.DaII == 500)].X.item()
say("Fig. 7A for $b=1$ follows the flux mean too (<<x:.3f>> at $Da_{II}=500$, DIGITISED; without diffusion the flux mean gives <<f:.3f>> and the depth "
    "mean would give <<d:.3f>>). The two figures do not agree with one definition of conversion; cause not established.",
    x=_x500, f=_run.conversion(_s10), d=_run.conversion(_s10, "depth"))
fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.semilogx(M.SCAN_A, 100 * _scan1, "-", label="computed, flux mean (Eq. 24)")
ax.semilogx(DATA["fig8b"].A, 100 * (B["fig8b_depth"] - 1), "--", label="computed, depth mean")
ax.semilogx(DATA["fig8b"].A, 100 * (B["fig8b_drawn"] - 1), "o", mfc="none", label="Fig. 8B, digitised")
ax.axhline(10, color="0.5", lw=0.8)
ax.set(xlabel="absorbance", ylabel="extra light for 95 %, %", title="b = 1, no diffusion")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
TIMES["b = 1"] = time.time() - _s

# %% [markdown]
# ### R6. The paper's rule for the maximum light
#
# The paper advises $Da_{II}\le1$ (pp. 1289, 1296 and 1297) and draws it as a design diagram (Fig. 10).
# P. 1289 also asks for a diffusion time shorter than the residence time; that follows from the first where the 95 % dose is
# above 1, as in the example. For a transparent product above absorbance 14 this dose is 0.95 to 1, and at $Da_{II}=1$ the
# diffusion time is up to 1.05 residence times.

# %%
_s = time.time()
B |= M.run(C0, ("rule",), DATA)
_AA, _bb = (q.ravel() for q in np.meshgrid(np.array(M.SCAN_A, float), M.SCAN_B))
_loss = 100 * (0.95 - M.conversion(A=_AA, b=_bb, dose=M.mixed_doses(_AA, _bb), daii=1.0)).reshape(len(M.SCAN_B), -1)
print("points lost at DaII = 1; absorbance " + " ".join(f"{a:5g}" for a in M.SCAN_A))
for b, q in zip(M.SCAN_B, _loss):
    print(f"  b = {b:4.2f}                         " + " ".join(f"{x:5.2f}" for x in q))
_g = [np.ptp(M.linear_profile(_dose, 10.0, 1.0, flow=f)[2]) for f in ("laminar", "flat")]
say("At $Da_{II}=1$ the loss is at most <<m:.2f>> points at absorbance 10 for the six values of $b$, and <<h:.2f>> points at absorbance 30 with $b=0.5$. "
    "For $b=0.5$ one point is lost at $Da_{II}=$ <<d10:.2f>> at absorbance 10 and at <<d30:.2f>> at absorbance 30: at absorbance 30 the limit "
    "must be stricter than 1 if one point matters. In the example at $Da_{II}=1$ the diffusion time is <<fo:.2f>> of the residence time, the border of the "
    "paper's zone D (no gradients, p. 1289; p. 1296 calls $Da_{II}\\le1$ zone D) and zone A, where gradients are "
    "\"only due to the heterogeneous kinetic rate field\" (p. 1289). That sentence is about concentration gradients: the exit concentration varies by "
    "<<g1:.4f>> of the inlet value over the depth, and by <<g2:.4f>> with an even velocity. Of the <<l:.2f>> points lost there, the light gradient alone gives <<ll:.2f>>.",
    m=np.ceil(100 * _loss[:, M.SCAN_A.index(10)].max()) / 100, h=B["rule_A30_b05"], d10=B["daii_one_point_A10"], d30=B["daii_one_point_A30"],
    fo=1 / _dose, g1=_g[0], g2=_g[1], l=B["both_D1"], ll=B["light_D1"])
TIMES["rule"] = time.time() - _s

# %% [markdown]
# ## Validation
#
# **Routes.** For $b=1/2$ the light does not depend on the conversion and the model is linear: eigenvalues give the exit
# conversion at any $Da_{II}$, one quadrature gives it without diffusion. For other $b$ `model.Spectral` integrates the
# collocation equations, and even light without diffusion follows from one scalar equation along the channel
# (`model.spectral_conversion`). None of them shares the grid, the light scheme or the time stepping of the pymrm route. All routes share
# the boundary conditions, equal diffusivities and collimated light, which no table of the paper tests.

# %%
_s = time.time()
B |= M.run(C0, ("identity", "ladder", "routes"), DATA) | M.check_worst(FV, DATA["checks"])
print("orders of the exit conversion, absorbance 10, b = 0.5, dose 1.5")
print("   DaII   three grids 40-80-160   against the second route 40-80, 80-160")
for d, o, p, q in zip(M.LADDER_DAII, B["order"], *B["order_ref"]):
    print(f"  {d:5g}   {o:12.3f}   {p:22.3f} {q:8.3f}")
say("**Order.** From three grids alone the orders are <<a:.3f>> to <<b:.3f>> (window 1.9 to 2.1, set for this definition); against the second route they are "
    "printed beside it. The limit itself: Richardson from 40 and 80 cells agrees with the second route to better than 1e-6 "
    "(here <<g:.1e>>). Round-off companion: another ordering of the factorisation moves the finest difference by less than 1e-6 of itself (here <<c:.1e>>).",
    a=B["order_min"], b=B["order_max"], g=B["limit_gap"], c=B["companion"])
say("**Check values.** <<n:d>> rows of the two check tables are computed here with the pymrm route; the worst uses <<w:.2f>> of its tolerance (`<<r>>`). The first "
    "table comes from scripts without finite volumes. In the second, the four rows with the light gradient at $b=0.25$ and 0.9 come from finite volumes "
    "too, so there they guard the transcription; the independent route for them is `model.Spectral`, which agrees with pymrm to better than 3e-6 "
    "(here <<g:.1e>>). The two rows with even light at those $b$ come from the checker's finite volumes and from `model.Spectral` here: gaps "
    "below 3e-6 (here <<e1:.1e>> and <<e2:.1e>>).",
    n=B["check_fv_rows"], w=B["check_worst"], r=B["check_worst_row"], g=B["route_gap"], e1=abs(DEV["x_even_b025_A10_D10"]), e2=abs(DEV["x_even_b09_A10_D10"]))
say("**Identities (they hold by construction and test the coding).** With $b=1$ and an even velocity the conversion is 95 % at absorbance 1, 10 and 30 and "
    "$Da_{II}=1$, 100 and infinity, to better than 5e-5 after extrapolation (here <<i:.1e>>), and on one grid it does not depend on $Da_{II}$ to 1e-10 "
    "(here <<s:.1e>>). Light in equals light out plus light absorbed to 1e-12 (here <<p:.1e>>); reactant converted equals reactant missing at the exit to 1e-9 "
    "(here <<m:.1e>>).", i=B["identity_gap"], s=B["identity_spread"], p=B["photon_gap"], m=B["mole_gap"])
TIMES["validation"] = time.time() - _s

# %% [markdown]
# ### Claims and break table
#
# Every threshold below was set with the planning values known, so none of them is a blind prediction; the margins are
# printed. The limit for Fig. 7 (0.008) is 1.2 times the largest gap that was then known.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
KNOWN = "set with the planning value known"
SPEC = [  # (name, kind, options)
    ("x_both_pct", "value", V(1e-4)), ("loss_both", "value", V(2e-3)), ("loss_light", "value", V(2e-3)),
    ("loss_velocity", "value", V(2e-3)), ("joint_share", "value", V(2e-3)),
    ("joint_share_window", "bound", dict(min=0.45, max=0.55, basis=CH, note="about half; " + KNOWN)),
    ("removed_by_flat_flow", "value", V(2e-3)), ("removed_by_even_light", "value", V(2e-3)),
    ("joint_points", "value", V(2e-3)), ("joint_points_one", "value", V(5e-3)),
    ("removed_flat_far", "value", V(2e-3)), ("removed_even_light_b1", "value", V(5e-3)),
    ("loss_reversed", "value", V(5e-3)),
    ("device_margin", "bound", dict(min=0.0, basis=CH, note="reversed profile loses less than the even one, points")),
    *[(f"{q}_{d}", "value", V(2e-3)) for d in ("D1", "D100", "Dinf") for q in ("light", "velocity", "both")],
    ("dose_light", "value", V(2e-3)), ("dose_velocity", "value", V(2e-3)), ("dose_both", "value", V(2e-3)),
    ("dose_joint_share", "value", V(2e-3)),
    ("middle_light", "value", V(1e-6)), ("middle_dose", "value", V(1e-6)),
    *[(f"{q}_{t}", "value", V(5e-3)) for t in ("b025", "b09", "b1", "one") for q in ("light", "velocity", "both", "joint")
      if (q, t) != ("light", "b1")],
    ("b09_velocity_minus_light", "bound", dict(min=0.0, basis=CH, note="the velocity is the larger cause at b = 0.9, points")),
    ("removed_min", "value", V(2e-3)),
    ("removed_over_half", "exact", dict(margin=B["removed_min"] / 0.5 - 1, min_margin=0.02)),
    ("joint_min", "bound", dict(min=0.0, basis=CH, note="part that needs both causes, smallest over the scan, points")),
    ("equal_gap", "bound", dict(max=0.01, basis=CH, note="points, at the absorbance of the check table; " + KNOWN)),
    ("equal_loss", "value", V(2e-3)), ("A_equal_Dinf", "value", V(1e-5)), ("A_equal_D10", "value", V(1e-5)),
    ("fig7_gap_max", "bound", dict(max=0.008, basis=CH, note="1.2 times the gap known when it was set")),
    ("fig7_rms", "value", V(0.02)), ("fig7_a_not_above", "exact", {}), ("fig5_gap", "value", V(0.02)), ("fig5_gap_inf", "value", V(0.02)), ("fig5_gap_1000", "value", V(0.05)),
    ("t5_dose", "bound", dict(min=1.45, max=1.55, basis=CH, note="doses that round to the printed 1.5")),
    ("t5_worst", "value", V(0.01)), ("t5_stated_gap", "value", V(0.01)),
    ("t5_within", "exact", dict(margin=1 - B["t5_worst"], min_margin=0.1, note="rows of Table 5 within one unit")),
    ("fig6_gap", "bound", dict(max=0.002, basis=CH, note="two pixels of Fig. 6; " + KNOWN)),
    *[(f"extra_b1_A{a}", "value", V(1e-3)) for a in (1, 3, 5, 10)],
    ("extra_above", "exact", dict(margin=B["extra_margin"], min_margin=0.05, note="of absorbance 1, 3, 5, 10: extra light above 10 %")),
    ("A_ten_percent", "value", V(1e-4)),
    ("fig8a_flux_off", "value", V(0.05)), ("fig8a_depth_off", "value", V(0.02)),
    ("fig8b_flux_off", "value", V(0.02)), ("fig8b_depth_off", "value", V(0.05)),
    ("rule_max_A10", "bound", dict(max=1.0, basis=CH, note="points at DaII = 1, absorbance 10, six values of b")),
    ("rule_A30_b05", "value", V(2e-3)),
    ("rule_A30_above_one", "bound", dict(min=1.0, basis=CH, note="points at DaII = 1, absorbance 30, b = 0.5")),
    ("daii_one_point_A10", "value", V(1e-4)), ("daii_one_point_A30", "value", V(1e-4)),
    ("order_min", "bound", dict(min=1.9, max=2.1, basis="theory", note="second order, three grids")),
    ("order_max", "bound", dict(min=1.9, max=2.1, basis="theory", note="second order, three grids")),
    ("limit_gap", "bound", dict(max=1e-6, basis=CH, note="extrapolated conversion against the second route")),
    ("companion", "bound", dict(max=1e-6, basis="tolerance", note="round-off over the finest difference")),
    ("check_worst", "bound", dict(max=1.0, basis="tolerance", note="largest gap over rtol of the pymrm check rows")),
    ("route_gap", "bound", dict(max=3e-6, basis=CH, note="pymrm against Spectral, b = 0.25 and 0.9")),
    ("identity_gap", "bound", dict(max=5e-5, basis="identity", note="b = 1, even velocity; discretisation error only")),
    ("identity_spread", "bound", dict(max=1e-10, basis="identity", note="over DaII on 80 cells")),
    ("photon_gap", "bound", dict(max=1e-12, basis="identity", note="light in - out - absorbed")),
    ("mole_gap", "bound", dict(max=1e-9, basis="identity", note="converted along the channel against the exit flux")),
]


def derive(R):
    """Claims that share a number with another claim."""
    D = dict(R)
    for a, b in (("joint_share_window", "joint_share"), ("rule_A30_above_one", "rule_A30_b05")):
        if b in R:
            D[a] = R[b]
    return D


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)
claims.says("88.7", "x_both_pct")
claims.says("2.1", "loss_light")
claims.says("1.1", "loss_velocity")
print(f"margins: joint share {B['joint_share']:.4f} in 0.45 to 0.55; smallest removed share {B['removed_min']:.4f} against 0.5; "
      f"reversed profile {B['device_margin']:.2f} points below the even one;\n  velocity minus light at b = 0.9 {B['b09_velocity_minus_light']:.2f} points; "
      f"Fig. 7 {B['fig7_gap_max']:.4f} of 0.008; fitted dose {B['t5_dose']:.4f} in 1.45 to 1.55; Fig. 6 {B['fig6_gap']:.4f} of 0.002")

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("one wall lit instead of two", replace(C0, v=0.0, dose_levels=(10.0,)), ("message", "levels", "dose", "half", "middle")),
    ("b = 0.25 instead of 0.5", replace(C0, b=0.25), ("message",)),
    ("DaII = 100 instead of 10", replace(C0, daii=100.0), ("message",)),
    ("reversed run made with the laminar profile", replace(C0, device="laminar"), ("message",)),
    ("velocity-only run made with an even velocity", replace(C0, flow_velocity="flat", dose_levels=(10.0,)), ("message", "levels", "dose", "equal", "other_b")),
    ("light-only run made with the laminar profile", replace(C0, flow_light="laminar"), ("message", "equal", "removed", "other_b")),
    ("(sensitivity) absorbance 15 instead of 20 for the higher one", replace(C0, A_far=15.0), ("removed",)),
    ("(sensitivity) absorbance 5 instead of 10", replace(C0, A=5.0), ("other_b", "middle")),
    ("b = 0.5 instead of 0.9 in the second case", replace(C0, b_other=0.5), ("other_b",)),
    ("scan of b = 1 with one wall lit", replace(C0, v=0.0, scan_b=(1.0,), scan_A=(10.0, 20.0)), ("joint",)),
    ("equal causes sought at absorbance 10", replace(C0, A_equal=10.0), ("equal",)),
    ("(sensitivity) roots and footnote dose at a mixed conversion of 0.90", replace(C0, target=0.90), ("roots", "table5")),
    ("even velocity instead of laminar", replace(C0, flow="flat"), ("fig7", "table5", "figures")),
    ("Table 5 at the printed dose 1.500", replace(C0, fit_dose=1.5), ("table5",)),
    ("Table 5 at dose 1.6", replace(C0, fit_dose=1.6), ("table5",)),
    ("identity with b = 0.9", replace(C0, b_identity=0.9), ("identity",)),
    ("identity with the laminar profile", replace(C0, flow_identity="laminar"), ("identity",)),
    ("depth mean instead of flux mean at b = 1", replace(C0, mean="depth"), ("extra",)),
    ("10 % taken of the larger dose", replace(C0, extra_level=1 / 0.9 - 1), ("ten",)),
    ("rule read as DaII = 10", replace(C0, daii_rule=10.0), ("rule",)),
    ("rule read as DaII = 0.1", replace(C0, daii_rule=0.1), ("rule",)),
    ("implicit Euler along the channel", replace(C0, scheme="euler"), ("ladder",)),
    ("no light leaves through the far wall", replace(C0, light_exit="closed"), ("ladder", "routes")),
    ("rate from the light leaving the cell", replace(C0, absorb="local"), ("check",)),
    ("speed at the cell centre", replace(C0, flow="point"), ("ladder",)),
    ("round-off companion made with implicit Euler", replace(C0, companion_scheme="euler"), ("ladder",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only, DATA))
    for name, _, _ in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<50} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<50} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** A share of either cause without the order in which they are switched on. That the paper
# overlooks the velocity: it names both causes. How its Fig. 8B was computed. Anything about an experiment, round
# capillaries, scattering liquids, a quantum yield that varies, temperature or selectivity.

# %% [markdown]
# ## What pymrm adds
#
# The paper already solves this coupled model, for several $b$ and $Da_{II}$, with a finite-element program (p. 1289,
# Fig. 7). What pymrm adds is the way of solving it: the light as upwind transport, many cases in one Newton system, and a
# light balance that closes to round-off. For $b=1/2$ eigenvalues or one quadrature do the same with less work, and even
# light at other $b$ was computed with SciPy only. Table 5 and Figs. 5, 6 and 8 are compared with the SciPy routes, Fig. 7
# with pymrm. The split into causes, the exact form of the result for $b=1$ (with an even velocity) and the losses at the
# paper's limit were worked out for this page and are not in the article; older photochemistry literature was not searched
# for them. The model, the two causes, the rule $Da_{II}\le1$ and the finding that slow diffusion
# matters little when only the reactant absorbs (p. 1294) are the paper's. That laminar flow without mixing gives a
# residence-time spread is textbook knowledge.

# %% [markdown]
# ## Reuse
#
# - **Your own channel.** `model.channel_report` takes the depth, the flux at each lit wall, the inlet concentration, the
#   diffusivity, the two molar absorption coefficients and the quantum yield (`quantum_yield`, 1 unless you give it),
#   and returns the loss and its parts at one light dose: the
#   dose that would give the conversion `X` (0.95 unless you give another) if the depth were mixed. Both walls are lit unless you pass `both_sides=False`. It also returns the
#   residence time that belongs to this dose. For your own residence time, vary `X` until the two agree. The coefficients are
#   NAPIERIAN, in m² mol⁻¹: multiply a decadic value in L mol⁻¹ cm⁻¹ by $0.1\ln 10$. The function was tried against a
#   separate finite-difference program in laboratory units, for absorbance 1 to 30, $b$ from 0.1 to 1, $Da_{II}$ from 0.3
#   to 21, one and both walls lit; the losses agreed to 0.001 points.
# - **Isotropic light** (`collimation=2`) acts as twice the absorbance in this model. Tried in the same way.
# - **An unstirred layer lit for a time $\tau$** without flow is the run with an even velocity, with $\tau$ as the
#   residence time. `channel_report` gives its loss as `light_only`; its `conversion` and `both` are for laminar flow.
#   For your own $\tau$, take `g = model.numbers_from_lab(...)` with the same arguments as `channel_report`, without
#   `X` (also `quantum_yield` and `both_sides`), and call `model.conversion(A=g["A"], b=g["b"],
#   dose=tau / g["tau_r"], daii=g["daii"], v=g["v"], flow="flat")`. Tried in the same way.
# - **To reduce the loss** at absorbance 10, lower the flux and lengthen the stay at the same dose (table of R1); the
#   amount converted per lit area and time then falls almost in proportion to the flux. If the solubility allows it,
#   halve the depth and double the inlet concentration and keep the flux (the geometry of the paper's second case,
#   p. 1297; the paper doubles its maximum flux there, but by its Eq. 40 the limit $Da_{II}=1$ allows four times that flux):
#   absorbance and residence time stay the same and $Da_{II}$ falls to a quarter.
#   The cell below computes both for the example at $Da_{II}=10$.
# - **Related pages:** `J6.1` (light in a scattering slurry, no flow), `A2.3` (laminar flow with diffusion over the
#   cross-section, no reaction), `H1.3` (a laminar march with a flux at the wall), `J6.9` (photon flux by actinometry
#   in a round microchannel, with a parallel beam along the chords of the circle).

# %%
for f in (1e-5, 1e-4):
    _r = M.channel_report(flux=f, **_lab)
    print(f"flux {f:g} einstein m-2 s-1: DaII {_r['daii']:.3g}, residence time {_r['residence_time']:.0f} s, conversion {100 * _r['conversion']:.2f} %, lost "
          f"{_r['both']:.2f} points (light only {_r['light_only']:.2f}, velocity only {_r['velocity_only']:.2f}, needs both {_r['needs_both']:.2f})")
_hi, _lo = (M.channel_report(flux=f, **_lab) for f in (1e-4, 1e-5))
_half = M.channel_report(flux=1e-4, **(_lab | dict(depth=0.5e-3, conc=20.0)))
say("From $Da_{II}$ = <<a:.0f>> to <<b:.0f>> by the flux, the loss falls from <<c:.2f>> to <<d:.2f>> points, and the amount converted per lit area "
    "and time to <<e:.3f>> of what it was. At half the depth and twice the inlet concentration, same flux: $Da_{II}$ = <<f:.1f>>, residence time "
    "<<g:.0f>> s, loss <<h:.2f>> points.",
    a=_hi["daii"], b=_lo["daii"], c=_hi["both"], d=_lo["both"], e=0.1 * _lo["conversion"] / _hi["conversion"],
    f=_half["daii"], g=_half["residence_time"], h=_half["both"])

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

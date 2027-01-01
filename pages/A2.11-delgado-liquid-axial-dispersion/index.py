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
# title: "Axial dispersion of a liquid in a packed bed: Delgado's review and a resolved simulation"
# description: "Liquids spread along a packed column more than a simple rule says, and Delgado's correlation carries the difference through the Schmidt number. A simulation of a bed 16 particle diameters long without a column wall gives less spreading; the page compares it with the correlation, with measurements and with a model of a short bed, in which the short bed accounts for a part of the difference or all of it at molecular Peclet numbers of 1421 to 7608."
# categories: [sec:A, struct:S4, tier:T2, data:tier4]
# date: 2026-12-30
# ---
#
# # Axial dispersion of a liquid in a packed bed: Delgado's review and a resolved simulation
#
# **Catalog ID:** `A2.11` · **Structures:** `S4` · **Tier:** T2
#
# The axial dispersion coefficient says how much a dissolved substance spreads along a packed column; in a liquid it can be
# several times larger than a simple rule for gases and liquids gives, and Delgado (2006) gives a correlation of measurements that contains this
# through the Schmidt number (kinematic viscosity over diffusivity). Augier, Idoux and Delenne (2010) computed it for a liquid
# in a bed 16 particle diameters long without a column wall, report good agreement with the simple rule, and warn that so
# short a bed can lead to errors. **Read from their figure, their coefficient is 3.8 to 5.3 times smaller than Delgado's
# correlation gives at the three lowest flow rates and 1.4 to 3.3 times smaller at the four highest (Schmidt numbers 300 to
# 700).** **At molecular Peclet numbers $Pe_m$ (flow against molecular diffusion) of 1421 to 7608 a part of this, or all of it, may
# come from the short bed, but that rests on a model carried beyond the measured distances; a later simulation study names the column
# wall as another possible reason.** So for a long
# column of liquid (at porosity 0.37, longer than about 0.10 $Pe_m$ particle diameters) use the correlation, which rests on measured columns, and not the coefficient of such a short simulated bed.
#
# The paper states a Schmidt number of 700, while the axes of its figures give about 330 with the printed definitions (R2). At the lowest flow rate the
# published measurements scatter so much that they include the simulated value.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.6"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "A2.11-delgado-liquid-axial-dispersion"  # equals the page directory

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
# Imports. pymrm (in model.py): the upwind flux, gradient, divergence and coefficient matrices of the bed,
# checks.observed_orders and checks.find_roots. numpy and scipy: the closed equations, the transform, the fits.
import re
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from matplotlib.ticker import NullFormatter
from gallery_utils import Claims, assert_check_values, load_data, load_meta, cite_data
import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START = time.time()
TIMES = {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``B`` or ``v``."""
    def fill(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name] if name in v else B[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", fill, text)))


def table(rows, header):
    """A Markdown table from formatted cells."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    display(Markdown("\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])))


# %% [markdown]
# ## Background
#
# **Axial dispersion** is the spreading of a dissolved substance along the flow, beyond the mean motion. In a packed bed, liquid parcels take paths of different speed, some liquid hardly moves, and molecules diffuse between them. A
# sharp front that enters the column leaves it blurred. The usual one-dimensional column model puts all of this in one number, the axial dispersion coefficient $D_L$.
#
# Three groups describe it, with the particle diameter $d$ and the interstitial velocity $u$ (superficial velocity over porosity):
#
# - the **molecular Peclet number** $Pe_m = u d/D_m$ (flow against molecular diffusion $D_m$), the horizontal axis of the figures;
# - the **axial Peclet number** $Pe_L = u d/D_L$, the vertical axis. **A low $Pe_L$ means much spreading.**
# - the **Schmidt number** $Sc = \nu/D_m$: about 1 for a gas, and 500 to 2,000 for the solutes in water near room temperature in Delgado's review (p. 286).
#
# The **simple rule** adds diffusion and mixing by the flow: $1/Pe_L = 1/(\tau Pe_m) + 1/2$, so $Pe_L$ becomes 2 at high flow. Delgado reports that liquids deviate from it over the wide range $2 < Pe_m < 10^6$, with "the experimental values
# of Pe_L being significantly lower than predicted by that equation", and ascribes the difference between gases and liquids to the Schmidt number (p. 286). His review ends in a correlation with $Sc$ in it.
#
# A **resolved simulation** computes the flow and the concentration between the particles themselves and reads $D_L$ from the result. Augier, Idoux and Delenne did this for a liquid. Their main domain has no column wall: its sides
# are symmetry planes, so that it stands for the inside of a wide bed ("**without wall**" below).

# %% [markdown]
# ## The published model
#
# **What the authors report.** Augier et al. simulate a step in concentration at the inlet of 440 particles without wall, and fit $D_L$ to the mean concentration at the outlet (p. 1061), with $Sc = 700$. They write that the simple
# expressions "are generally in better agreement with gas phase experiments than with liquid phase ones, but asymptotic values for small or large $P_{em}$ numbers are generally correct" and that "CFD longitudinal dispersion predictions are in good agreement with Eq. (15)", the simple rule (p. 1062). Their reservations:
# the domain is "very short (1 cm)" against experiments of about 1 m, and "This can potentially lead to errors because of the nonrespect of the criterion (13)" (p. 1061).
#
# **Equations used.**
#
# | what | equation | printed |
# |---|---|---|
# | the simple rule | $1/Pe_L = 1/(\tau Pe_m) + 1/2$, $\tau = \sqrt 2$ | Delgado Eq. 12, Augier Eq. 15 |
# | the correlation | $\dfrac{1}{Pe_L} = \dfrac{Pe_m}{5}(1-p)^2 + \dfrac{Pe_m^2}{25}\,p(1-p)^3\left\{\exp\left[-\dfrac{5}{p(1-p)Pe_m}\right]-1\right\} + \dfrac{1}{\tau Pe_m}$ | Delgado Eq. 18 |
# | | $p = \dfrac{0.48}{Sc^{0.15}} + \left(\dfrac12 - \dfrac{0.48}{Sc^{0.15}}\right)\exp\left(-\dfrac{75\,Sc}{Pe_m}\right)$ | Delgado Eq. 19 |
# | length criterion | $\dfrac{L}{d}\dfrac{1}{Pe_m}\left(\dfrac{1-\varepsilon}{\varepsilon}\right)^2 \ge 0.3$, "approximate", after Han et al. | Delgado Eq. 11 |
# | step response of plain dispersion | $\dfrac{c}{c_0} = \frac12\,\mathrm{erfc}\dfrac{z-ut}{2\sqrt{D_L t}} + \frac12 e^{uz/D_L}\,\mathrm{erfc}\dfrac{z+ut}{2\sqrt{D_L t}}$ | Augier Eq. 12 |
# | theory without a wall | $D_L/D_m = 1 + \frac34 P + \frac{\pi^2}{6}\phi P\ln P$, $P = Ua/D_m$ | Koch and Brady Table 1 for impermeable particles; their closed-streamline contribution, of order $\phi^2P^2$, is not included, as in their Fig. 2 (p. 420) |
#
# Delgado states that the correlation "will seldom differ by more than 20%" from the measured values and recommends it "only for random packings of 'isometric' spherical particles which are well-packed" (p. 289).
# In the theory $a$ is the particle radius, $\phi = 1-\varepsilon$, and $U$ is "equal to the volume flux per unit cross-sectional area of the bed" (p. 403), the superficial velocity.
#
# **The page's own model of a short bed (CHOSEN, for R3).** A part $1-\beta$ of the liquid moves; a part $\beta$ stands still
# and exchanges with it in a time $\theta$. With length $\zeta = z/d$ and time $T = ut/d$:
#
# $$(1-\beta)\frac{\partial c_m}{\partial T} + \frac{\partial c_m}{\partial\zeta} - \frac{1}{Pe_0}\frac{\partial^2 c_m}{\partial\zeta^2}
#   + \frac{\beta}{\theta}(c_m - c_s) = 0, \qquad \beta\frac{\partial c_s}{\partial T} = \frac{\beta}{\theta}(c_m - c_s).$$
#
# The step response has a closed transform, $G(s) = \exp\{\frac{Pe_0\Lambda}{2}[1-\sqrt{1+4\varphi(s)/Pe_0}]\}$ with
# $\varphi = s[(1-\beta)+\beta/(1+\theta s)]$ and $\Lambda = L/d$. In a very long bed $1/Pe_\infty = 1/Pe_0 + \beta\theta$. In a short
# bed the held liquid has had no time to act, and a fit of plain dispersion gives a higher $Pe_L$. In the baseline $Pe_\infty$ is the same at
# all flow rates, so that $\beta = (1/Pe_\infty - 1/Pe_0)/\theta$ follows the flow (where it would pass 1, $\theta$ is raised until it is 1);
# two variants take $\beta$ constant instead. The picture of a flowing and a nearly stagnant part is Gunn's (Delgado, p. 288); the exchange and the fit are the page's choice.
#
# | symbol | meaning | code |
# |---|---|---|
# | $Pe_m$, $Pe_L$, $Sc$ | see Background | `Pe_m`, `Pe_L`, `Sc` |
# | $\Lambda$ | bed length over particle diameter | `L` |
# | $Pe_0$ | $Pe_L$ of the moving liquid alone | `Pe0` |
# | $\theta = C Pe_m^n$ | exchange time in $d/u$ | `theta` |
# | $\beta$ | fraction of the liquid that is held; follows from the other constants in the baseline | `beta` |
# | $Pe_\infty$ | $Pe_L$ of a very long bed | `Pe_inf` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** Simulation without wall: mean particle diameter 610 µm with a standard deviation of 14 % (p. 1057), height 1 cm, so $L/d$ = 16.4; porosity
# 0.37 after the spheres are shrunk by 2 % (pp. 1059 and 1063); $Sc = 700$, "in the range (1 < Re < 100)" (p. 1061). With wall: 620 particles, a slice of a
# column of 1.5 cm. Han et al.: spheres of 0.35 cm, porosity 0.41, $Sc$ 560, one bed of 150 cm with probes at 73.4, 211, 320 and 422 particle diameters from the inlet (pp. 282 to 284).
#
# **Printed only in part.** How $D_L$ was obtained in the simulation: "by the method of Han (1985)" (p. 1058), with the step solution (Eq. 12).
# Han et al. treated the velocity and $D_L$ both as unknowns (p. 283); whether the simulation did so too, and the length of its record, we did not find in the paper.
#
# **CHOSEN by the page.** The model of held liquid, $Pe_0 = 2$ (the simple rule at high flow) in the baseline, one exchange time with a power law, equal
# weights in $\ln Pe_L$, a fitted record of three residence times, the points above $Pe_m$ 900 for the fit, a porosity of 0.40 for Jacques and Vermeulen (printed range
# 0.26 to 0.40), and the limit of 0.16 on the deviation of a fit in R3. The limits were set with the values known.

# %% [markdown]
# ## The data
#
# **Every measured or simulated point on this page was read from a figure** (digitised, tier 4); no paper used here prints a table of
# dispersion coefficients. Each file has a sidecar with the method and the reading error: 3 % in $D_L$ for the simulation, 0.004 in $Pe_L$ for
# Fig. 7, 2 % for Han et al., 3 % for Maier et al. Markers hidden under others are left out.
#
# Han, Bhakta and Carbonell (1985) are read from their own Fig. 9 (step responses). Their Peclet number (Eq. 5, p. 279) is $Pe_p = (ud/D_m)\,\varepsilon/(1-\varepsilon)$, so $Pe_m = Pe_p(1-\varepsilon)/\varepsilon$.
#
# **Left out.** Delgado's Figs. 6 and 9 collect liquid data of many laboratories, a "thick cloud" running parallel to the simple rule "though
# somewhat below it (at approximately, 0.3 < Pe_L < 2)" (p. 286). Read by eye, no point of Fig. 6 between $Pe_m$ 1000 and 70,000 lies above $Pe_L$ 1.0,
# so the simulated values there (R2) are outside the data of all these laboratories. At $Pe_m$ 70 they are not: the points of Pfannkuch between
# $Pe_m$ 50 and 170 run from about 0.4 to 2.6 and include the simulated one.

# %%
_f = {k: load_data(f"{n}.csv", page=PAGE) for k, n in {
    "fig2": "delgado-fig2-bed-length", "fig7": "delgado-fig7-schmidt", "fig8": "delgado-fig8-jacques-vermeulen",
    "a14": "augier-fig14", "a15": "augier-fig15", "maier": "maier2000-fig9", "han": "han1985-fig9"}.items()}
for n in ("delgado-fig2-bed-length", "delgado-fig7-schmidt", "delgado-fig8-jacques-vermeulen", "augier-fig14", "augier-fig15",
          "maier2000-fig9", "han1985-fig9", "check_values"):
    print(cite_data(load_meta(f"{n}.csv", page=PAGE)))


def series(*names):
    """``Pe_m`` and ``u d/D`` of the named series of Augier Fig. 14."""
    q = pd.concat([_f["a14"][_f["a14"].series == n] for n in names])
    return q.Pe_m.to_numpy(float), (q.Pe_m / q.D_over_Dm).to_numpy()


_han = _f["fig2"][_f["fig2"].source == "Han"]
_long = _f["fig2"][_f["fig2"].source != "Han"]
_c = _f["a15"][_f["a15"].series != "drawn_curve"]
_factors = {k: float((g.Pe_T_corrected / g.Pe_T_raw).mean()) for k, g in _c.groupby("series")}
DATA = {
    "fig7": tuple(_f["fig7"][k].to_numpy(float) for k in ("Sc", "Pe_m", "Pe_L")),
    "jv": tuple(_f["fig8"][k].to_numpy(float) for k in ("Re", "Pe_L")),
    "sim": series("DL_no_wall"), "wall": series("DL_wall_1.5cm"),
    "columns": series("DL_measured_1cm", "DL_measured_2cm"), "transverse": series("DT_no_wall"),
    "maier": (_f["maier"].Pe.to_numpy(float), _f["maier"].DL_over_Dm.to_numpy(float)),
    "han": tuple(_f["han"][k].to_numpy(float) for k in ("L_over_d", "Pe_p", "DL_over_Dm")),
    "han_fig2": (_han.L_over_d.to_numpy(float), _han.Pe_m.to_numpy(float), (_han.Pe_m / _han.DL_over_Dm).to_numpy()),   # check table only
    "long_beds": (_long.Pe_m / _long.DL_over_Dm).to_numpy(),
    "curve_max": float(_f["a15"][_f["a15"].series == "drawn_curve"].Pe_T_raw.max()),
    "factors": _factors, "contraction": _factors["0.98R"], "re15": {k: g.Re.to_numpy(float) for k, g in _c.groupby("series")}}
print({k: len(v[0]) for k, v in DATA.items() if isinstance(v, tuple)}, "points")
# the ranges used by the two reuse functions are those of the files
for k, (lo, hi) in M.FIG7_RANGE.items():
    q = _f["fig7"][_f["fig7"].Sc == k].Pe_m
    assert (q.min(), q.max()) == (lo, hi), k
Lh, qh, ph = M.han_points(M.Config(), DATA)
for k, (lo, hi) in M.HAN_RANGE.items():
    assert abs(qh[Lh == k].max() - hi) < 1, k

# %% [markdown]
# ## PyMRM implementation
#
# The correlation, the ratios and the front widths are closed formulas and need no pymrm. The model of held liquid is where pymrm
# works: `ExchangeBed` solves it in time.
#
# - **Shape** `(n_z, 2)`: axial cells, then moving and held liquid. The model is linear, so every operator is assembled once and each time
#   step is one back substitution (BDF2, a second-order implicit scheme, after one backward Euler step).
# - **Flux.** `construct_convflux_upwind` with velocity 1 for the moving liquid and 0 for the held liquid, minus the dispersion on
#   `construct_grad`. The upwind flux smears by $h/2$; the dispersion on the interior faces is lowered by the same $h/2$, so that the flux is central.
# - **Boundaries** (outward normal). Inlet: $c_m = 1$, `{a: 0, b: 1, d: 1}`. The bed runs on for 10 d behind the outlet face, with
#   $\partial c/\partial\zeta = 0$ there.
# - **Exchange.** `construct_coefficient_matrix` with a 2 by 2 block per cell.
#
# The second route inverts $G(s)/s$ numerically. The fits to the measured beds use that route, because it handles all beds at once; the pymrm
# solution checks it and gives the tail of the curve. Before any result, the page's functions must reproduce 94 values from an independent script (its fits use the points of Han et al. as Delgado's Fig. 2 draws them).

# %%
_t = time.time()
CFG = M.Config()
B = M.run(CFG, ("length",), DATA)
FITS = B["_fits"]
MODEL = FITS[0][1]
TIMES["fits of the variants"] = time.time() - _t
_t = time.time()
B |= M.run(CFG, ("correlation", "simulation", "criterion", "han", "transverse", "design", "front", "jv"), DATA)
TIMES["other studies"] = time.time() - _t
_t = time.time()
B |= M.run(CFG, ("pymrm",), DATA)
TIMES["pymrm"] = time.time() - _t
CHECK = M.check_rows(DATA, B)
assert_check_values(CHECK, page=PAGE)
assert np.allclose(M.delgado(DATA["sim"][0][1:4], 560.0), M.PE_INF_CORR, atol=0.005), "the held long-bed value is not the correlation's at Sc 560"
assert np.allclose(M.HAN_FIT, MODEL.parameters, rtol=2e-4), "the constants of the reuse function are not the fit"
say("""**Two differences between the sources.** Augier's Eq. 13 prints the length criterion with the Peclet number "based on the longitudinal or transverse dispersion" (p. 1058), Han's (their Eqs. 4 and 38) and Delgado's Eq. 11, which the page uses, with that of molecular diffusion.
For the transverse coefficient, Augier's Eq. 18 prints the constant 0.14 where Delgado's Eq. 44b has 14 (both read on the page images). With 0.14 the limit
at high flow is $Pe_T$ = <<pet_limit_printed:.2f>>, which is negative.

**Han et al. in two places.** Delgado's Fig. 2 draws their measurements with other values at low flow: at $Pe_m$ <<q:.0f>> and the greatest distance $Pe_L$ <<a:.2f>>, their own figure <<b:.2f>> (<<drawing_low:.1f>> times as high);
above $Pe_m$ 5000 the two agree within <<drawing_high:.0%>>. The page uses the original.""", q=B["_drawing"][0], a=B["_drawing"][1], b=B["_drawing"][2])

# %% [markdown]
# ## Results
#
# ### R1. The correlation and the measurements behind it

# %%
Sc7, q7, pe7 = DATA["fig7"]
fig, ax = plt.subplots(figsize=(8.2, 4.8))
x = np.geomspace(20, 1e5, 300)
for sc, color, mk in ((57, "#d95f02", "o"), (200, "#7570b3", "s"), (754, "#1b9e77", "^"), (1930, "#444444", "D")):
    ax.plot(q7[Sc7 == sc], pe7[Sc7 == sc], mk, color=color, ms=5, mfc="none", label=f"measured, Sc {sc}")
    ax.plot(x, M.delgado(x, sc), color=color, lw=1.6)
rest = ~np.isin(Sc7, (57, 200, 754, 1930))
ax.plot(q7[rest], pe7[rest], ".", color="0.7", ms=4, label="measured, seven other Sc", zorder=0)
ax.plot(x, M.simple_rule(x), "k--", lw=1.8, label="the simple rule")
ax.set(xscale="log", yscale="log", xlabel="molecular Peclet number $Pe_m = u d/D_m$ (flow)",
       ylabel="axial Peclet number $Pe_L = u d/D_L$\n(low = much spreading)", ylim=(0.3, 4.5),
       title="Lines: Delgado's correlation. The lower the diffusivity (high Sc), the more spreading")
ax.set_yticks([0.3, 0.5, 1, 2], ["0.3", "0.5", "1", "2"])
ax.yaxis.set_minor_formatter(NullFormatter())
ax.legend(fontsize=8, ncol=2, loc="upper left")
plt.tight_layout()
plt.show()

# %%
say("""All <<c1_count>> of <<N>> points read from Fig. 7 lie within 20 % of the correlation (largest deviation <<c1_largest_dev:.1%>>), the deviation taken relative to the measured value;
relative to the correlation <<c1_count_corr>> of them do. These are the data to which it was fitted, so this shows that the equation was transcribed correctly, not that it predicts. At its largest the rule's
$Pe_L$ is <<c1_max_factor:.2f>> times the measured one.

The data of Jacques and Vermeulen give a partly independent test, because Delgado draws his curve beside them (Fig. 11): of the <<NJ>> points, <<c2_count>> lie within 20 % (relative to the measured value; relative to the correlation
<<c2_count_corr>>), and the correlation is on average <<low:.0%>> below them (porosity 0.40 CHOSEN; with 0.26, the other end of the printed range, <<c2_count_026>> points are inside).

Not every liquid follows it at low flow: the points of Han et al. (Sc 560, drawn in R2) at 422 d with $Pe_m$ below 900 have <<han422_low_ratio_min:.1f>> to <<han422_low_ratio_max:.1f>> times the correlation's $Pe_L$.
Han et al. write that there is "a very good agreement between our results and previous values even though our data tend to be on the lower side of the previously published results" (a lower $D_L$), and believe this is due to their care to reduce the effects of a particle size distribution, a narrow column, uneven flow and natural convection (pp. 284 and 285).""",
    N=len(q7), NJ=len(DATA["jv"][0]), low=1 - B["c2_mean_ratio"])

# %% [markdown]
# ### R2. The simulation beside the correlation

# %%
qs, sim = DATA["sim"]
fig, ax = plt.subplots(figsize=(8.8, 5.4))
x = np.geomspace(40, 1e5, 300)
s754 = Sc7 == 754
ax.plot(x, M.simple_rule(x), "k--", lw=1.8, label="the simple rule")
ax.plot(x, M.delgado(x, 700.0), color="#1b9e77", lw=2.4, label="Delgado's correlation, Sc 700")
ax.plot(q7[s754], pe7[s754], "^", color="#1b9e77", ms=5, mfc="none", label="measured, Sc 754 (long columns)")
_far = Lh == M.HAN_D[5]
ax.plot(qh[_far], ph[_far], "s", color="k", ms=5, mfc="none", label="measured, Sc 560, at 422 d (Han et al.)")
ax.plot(qs, sim, "D", color="#c0392b", ms=8, label="simulation without wall (Augier et al.)")
ax.plot(*DATA["wall"], "D", color="#c0392b", ms=7, mfc="none", label="simulation with wall, 1.5 cm (Augier et al.)")
qc, pc = DATA["columns"]
ax.plot(qc, pc, "x", color="#5b2c83", ms=7, mew=1.8, label="measured columns, 1 and 2 cm (Augier et al.)")
qm, dm = DATA["maier"]
ax.plot(qm, qm / dm, "o", color="#2980b9", ms=7, mfc="none", mew=1.6, label="simulation without wall (Maier et al.)")
xk = x[x > 100]
ax.plot(xk, M.koch_brady(xk, 0.37), color="0.45", lw=1.0, ls="-.", label="theory without wall (Koch and Brady), porosity 0.37")
ax.annotate("", xy=(qs[1], sim[1] * 0.93), xytext=(qs[1], M.delgado(qs[1], 700.0) * 1.07), arrowprops=dict(arrowstyle="<->", color="0.25"))
ax.text(qs[1] * 1.1, 1.05, f"factor {B['ratio_1421']:.1f}", fontsize=10)
ax.set(xscale="log", yscale="log", ylim=(0.16, 11), xlabel="molecular Peclet number $Pe_m = u d/D_m$ (flow)",
       ylabel="axial Peclet number $Pe_L = u d/D_L$\n(low = much spreading)",
       title="Above $Pe_m$ 1000 the simulations without a wall give\nless spreading than the measured liquid columns")
ax.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
ax.yaxis.set_minor_formatter(NullFormatter())
ax.legend(fontsize=7.5, ncol=2, loc="upper right")
plt.tight_layout()
plt.show()

# %%
_left_out = M.figure_ratios(DATA["transverse"][0], DATA["re15"])[1]
_m = np.concatenate([M.measured_ratio(DATA, 754.0), [np.nan]])
_r = {sc: sim / M.delgado(qs, sc) for sc in (300.0, 700.0, 1000.0)}
qw, wall = DATA["wall"]
table([[f"{q:.0f}", f"{s:.2f}", f"{M.simple_rule(q):.2f}", *(f"{_r[sc][i]:.2f}" for sc in _r),
        f"{_m[i]:.1f}" if np.isfinite(_m[i]) else "beyond the data"] for i, (q, s) in enumerate(zip(qs, sim))],
      ["$Pe_m$", "simulated $Pe_L$, no wall", "simple rule", "no wall / correlation, Sc 300", "Sc 700", "Sc 1000",
       "no wall / measured points, Sc 754"])
say("""The columns with "/" are ratios of $Pe_L$, so 4 means a dispersion coefficient four times smaller. 

**At Sc 700, the value the authors state,** the coefficient without wall is <<c3_min:.2f>> to <<c3_max:.2f>> times smaller than the correlation gives at the three
lowest flow rates and <<c4_min:.2f>> to <<c4_max:.2f>> times at the four highest. Beside the measured points of Sc 754, to which the correlation was fitted, it is
<<c17_min:.1f>> to <<c17_max:.1f>> times smaller at the six flow rates they cover.

**At $Pe_m$ 70 the measurements disagree among themselves.** The liquid data in Delgado's Fig. 6 (read by eye) include the simulated value there; from $Pe_m$ 1421 up (simulated $Pe_L$ <<sim_min:.1f>> to <<sim_max:.1f>>) they do not.
Han et al. have $Pe_L$ <<han_low_min:.2f>> to <<han_low_max:.2f>> for $Pe_m$ 160 to 480, where the correlation gives about 0.47. For $6 < Pe_m < 300$ Delgado calls the data of Miyauchi and Kikuchi "higher than our experimental data" (p. 288).

**Conditions.** The Schmidt number of these runs is uncertain. The paper states 700 (p. 1061), but the <<_n_pairs>> flow rates that its Figs. 14 and 15 share have $Pe_m/Re$ between <<pe_re_min:.0f>> and <<pe_re_max:.0f>>.
(Paired from the highest flow rate down; $Pe_m$ <<left_out:,.0f>> has no partner in Fig. 15 and is left out.)
With the printed definitions (notation list, p. 1063: $Re = \\rho U d/\\mu$ with the superficial velocity, $Pe_m = Vd/D_m$ with the interstitial one, porosity 0.37) that is a Schmidt number of <<sc_fig_min:.0f>> to <<sc_fig_max:.0f>>,
<<sc_fig_mean:.0f>> on average; if $Re$ was made with the interstitial velocity it is about <<pe_re_mean:.0f>>. The ratio changes little with it at low flow, <<sc300_low_min:.1f>> to <<sc300_low_max:.1f>> at 300 and <<sc1000_low_min:.1f>> to <<sc1000_low_max:.1f>> at 1000 (the ends of the range named in the paper),
and more at high flow, <<sc300_high_min:.1f>> to <<sc300_high_max:.1f>> and <<sc1000_high_min:.1f>> to <<sc1000_high_max:.1f>>. At Sc 700 the two lowest flow rates ($Re$ <<re_70:.2f>> and <<re_1421:.2f>>)
are below the range 1 < Re < 100 that the paper prints. The page does not know which Schmidt number was used.""", left_out=_left_out[0], re_70=qs[0] * 0.37 / 700, re_1421=qs[1] * 0.37 / 700,
    sim_min=sim[1:].min(), sim_max=sim[1:].max())

# %% [markdown]
# **With a wall.** The same authors also simulate a slice of a 1.5 cm column, about 25 particles wide. They write: "The increase of longitudinal overall
# dispersion coefficient is well predicted. This confirms and quantifies the strong impact of the wall on global hydrodynamics inside small columns filled with
# particles, even when ∅/d > 20" (p. 1062). They call the agreement with the measured columns "reasonable", although those "are not strictly comparable" in diameter and length.
# Delgado's review reports that "the effect of D/d is not significant in the measured longitudinal dispersion coefficient when the ratio is greater than 12" (Hiby, p. 283).
# Augier et al. (2008, pp. 469 and 470) fitted $Pe_L$ = 0.25 to their 1 cm column, eight times the spreading of the rule's limit of 2, and reproduced the measured curve with a model of a faster flow near the wall. This concerns narrow columns.

# %%
say("""At Sc 700 those runs lie within <<c5_wall_dev:.0%>> of the correlation at their four lowest flow rates; at Sc 300 their $Pe_L$ is <<wall300_below_min:.0%>> to <<wall300_below_max:.0%>> below it. Above $Pe_m$ 7,500 they leave it on the other side at Sc 700: their $Pe_L$ is
<<wall_high_max:.2f>> down to <<wall_high_min:.2f>> of the correlation, so *more* spreading. The measured columns of 1 and 2 cm have <<columns_min:.2f>> to <<columns_max:.2f>> of its $Pe_L$. The two kinds
of run differ in more than the wall (620 and 440 particles, another cut of the bed), so the agreement at low flow does not show that the wall is the cause.

**Another simulation without a wall.** Maier et al. (2000) followed tracer particles through random packs of 10 d x 10 d x 20 d with periodic sides, porosity 0.44. For the five Peclet numbers between 900 and 5000 their circles give $Pe_L$
between <<c16_min:.2f>> and <<c16_max:.2f>>, near the simple rule, where the correlation has at most <<c16_correlation:.2f>> at their Schmidt number of <<sc:.0f>> (from their p. 2068: Pe = 476 corresponds to Re = 1).

**What they add on the cause.** "A partial explanation for the difference between our simulation results and earlier data may be the effect of container walls" (p. 2077), shown for cubic packings with argon in air at Peclet numbers up to about 12 (Fig. 6); their random packs have no runs with a wall.
They write that their results support NMR findings, made with a tracer spread evenly at the start, "that longitudinal dispersion rates are significantly lower than reported in earlier experimental literature" (abstract, p. 2065).

**A theory without a wall.** Koch and Brady (1985) treat an unbounded, dilute bed in slow flow, and set the result for a solid fraction of 0.5 beside measurements in packed beds, with "very good agreement" (p. 420). At $Pe_m$ 1421 and porosity 0.37 they give $Pe_L$ <<c18_bed:.2f>> with their velocity
(flux per area of bed) and <<c18_interstitial:.2f>> if the velocity is read as the interstitial one; the simulation has <<s:.2f>> and the correlation <<corr:.2f>>. The volume-fraction dependence of their terms in dense beds "cannot, however, be determined from the dilute-bed analysis"
(p. 419), and Maier et al. suggest "a much lower contribution from boundary-layer dispersion than predicted by theory" (p. 2074).

**Cause not established.** One simulation without a wall is low although its authors saw a plateau after about 3 d (R3), so the length need not be the only reason. A theory for a dilute bed without a wall, for long times, gives more spreading than the simulation, so the missing wall need not be the reason either.""", sc=CFG.Sc_maier, s=sim[1], corr=M.delgado(qs[1], 700.0))

# %% [markdown]
# ### R3. Is the short bed the reason?

# %%
say("""**Answer: it may be, at $Pe_m$ 1421 to 7608.** There the simulated bed of 16.4 d is far shorter than Delgado's length criterion asks: at 1421 the criterion gives at most <<c6_high:.3f>>, against the 0.3 needed.
Han et al. write that "if the column is too short one can measure a dispersion coefficient that is significantly lower than the final asymptotic value" (p. 285).
Above $Pe_m$ 1400 their $D_L$ at 73.4 d is <<near_far_min:.2f>> to <<near_far_max:.2f>> times its value at 422 d; the table gives what a model fitted to them predicts at 16.4 d.

The step from 73.4 to 16.4 d is the model's, not measured. Between 73.4 and 211 d the measurements show no clear change (ratio of $D_L$ <<near_mid_min:.2f>> to <<near_mid_max:.2f>>), the baseline model gives <<model_ratio_min:.2f>> to <<model_ratio_max:.2f>>,
and at 73.4 d it is above the measured $Pe_L$ at <<dev_73_above>> of the <<_dev_73_n>> flow rates (by <<dev_73_mean:.0%>> on average). Nothing measured tests its shape below 73.4 d.
Where Han et al.'s criterion is as small as the simulation's at 1421 (their least value <<han_theta_min:.3f>>, the simulation's <<crit_sim:.3f>>), their $D_L$ is still <<near_far_there:.2f>> times the value at 422 d
(read from their Fig. 9; the dot of their Fig. 10 at this criterion value, read by eye, is at 0.61).""")

# %%
TABLE1 = {   # Delgado's Table 1 (pp. 301 to 303), read on the page images: rows with a remark on the effect of bed height or length
    "no effect": ["Ebach and White", "Koump", "Cairns and Prausnitz", "Liles and Geankopolis", "Stoyanovskii", "Hennico et al.", "Nakanishi"],
    "effect": ["Carberry and Bretton", "Smith and Bretton", "Hiby", "Otake and Kunugita"]}
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
Ls = np.geomspace(12, 700, 60)
_by = {f[0]: f for f in FITS}
_shown = ((_by[M.BASE], "#2980b9", "-", "model, $Pe_0$ = 2"), (_by[M.PE0_10], "0.45", ":", "model, $Pe_0$ = 10"),
          (_by[M.PE0_1], "#e67e22", "--", "model, $Pe_0$ = 1"))
for ax, (lo, hi, q0, i) in zip(axs, ((1400, 1440, 1420.0, 1), (4400, 4800, 4680.0, 2), (7600, 7800, 7700.0, 3))):
    k = (qh > lo) & (qh < hi)
    for (_, m, _), color, ls, label in _shown:
        ax.plot(Ls, m.predict(Ls, np.full(60, q0)), color=color, lw=1.8, ls=ls, label=label)
    ax.plot(Lh[k], ph[k], "o", color="k", ms=6, label="measured (Han et al.)")
    ax.plot(16.4, sim[i], "D", color="#c0392b", ms=8, label="simulation without wall")
    ax.axhline(M.delgado(q0, 560.0), color="#1b9e77", lw=1.5, label="correlation, Sc 560")
    ax.set(xscale="log", yscale="log", xlabel="distance from inlet / particle diameter",
           title=f"measured at $Pe_m$ about {q0:.0f}\nsimulated at {qs[i]:.0f}", ylim=(0.3, 5.5))
    ax.set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    ax.minorticks_off()
axs[0].set_yticks([0.4, 0.6, 1, 2, 4], ["0.4", "0.6", "1", "2", "4"])
axs[0].set_ylabel("axial Peclet number $Pe_L$")
_h, _l = axs[0].get_legend_handles_labels()
fig.legend(_h, _l, fontsize=8, ncol=3, loc="lower center")
fig.tight_layout(rect=(0, 0.13, 1, 1))
plt.show()

table([[rd.label, f"{m.rms:.3f}", *(f"{v:.2f}" for v in p[1:4])] for rd, m, p in FITS] + [["**simulation without wall**", ""] + [f"**{v:.2f}**" for v in sim[1:4]]],
      ["variant", "rms of ln $Pe_L$", "$Pe_L$ at 16.4 d, $Pe_m$ 1421", "5638", "7608"])

# %%
_jl = (DATA["jv"][0] * CFG.Sc_jv / CFG.eps_jv > 100) & (DATA["jv"][0] * CFG.Sc_jv / CFG.eps_jv < 500)
say("""**The model.** It is the bed with held liquid described above, fitted to the <<_points>> points with $Pe_m$ above 900, where $D_L$ depends on the distance. As in Han et al. (p. 283), each step response is read with the velocity and $D_L$ both unknown;
they used "the best linear fit to the inverse complementary error function", the page least squares in $c$ over a record of three residence times.
The baseline has $Pe_\\infty$ = <<fit_Pe_inf:.2f>> and $n$ = <<fit_n:.2f>> ± <<fit_n_se:.2f>> (one standard error).

**The measurements give a lower end and no upper end.** The value at 16.4 d follows the assumed $Pe_0$. With $Pe_0$ = 1 the model gives <<pe0_1_1421:.2f>> at $Pe_m$ 1421, <<pe0_1_5638:.2f>> at 5638 and <<pe0_1_7608:.2f>> at 7608; with 2 it gives <<pred_1421:.2f>>, <<pred_5638:.2f>> and <<pred_7608:.2f>>; with 50 it gives <<pe0_50_1421:.1f>> at 1421 and fits as well as 10.
$Pe_0$ = 1 fits better than the baseline (rms <<pe0_1_rms:.3f>> against <<fit_rms:.3f>>), but its value for a very long bed, <<pe0_1_Pe_inf:.2f>>, is far below the correlation's <<pe_inf_corr:.2f>> at Sc 560. With that value held at <<pe_inf_corr:.2f>> the rms is <<held_rms:.3f>> and the value at 1421 is <<held_1421:.2f>>.
Below 1, with the same value held, the fit gets worse again: $Pe_0$ = 0.8 has an rms of <<held08_rms:.3f>> and gives <<held08_1421:.2f>>, and 0.7 has <<held07_rms:.3f>>, above the chosen limit of <<rms:.2f>>. So, with this value held, the lower end is between 0.7 and 0.8.
The simulated values (<<s1:.2f>>, <<s2:.2f>> and <<s3:.2f>>) are above it, which is no success of the model: any larger value would be too.
Augier et al. obtained $D_L$ "by the method of Han (1985)" (p. 1058), who fitted the velocity as well; whether they did so too we did not find. With its velocity taken as known the model gives <<known_1421_min:.2f>> to <<known_1421_max:.2f>> at 1421, below the simulated value, and <<known_5638_min:.2f>> to <<known_5638_max:.2f>> at 5638.
All values with an rms below <<rms:.2f>> are above the correlation's (<<corr_1421:.2f>> at Sc 700). So in this model the short bed accounts for a part of the gap, or all of it.
The variant with $n$ = 1 (exchange by diffusion) fits clearly worse (rms <<rms_n1:.2f>>). More extra spread than 5 d is unlikely: only 3 mm of water was left in the inlet manifold before it was filled with the salt solution (p. 283), as much liquid as in <<manifold_d:.0f>> d of bed (our inference).
The three highest flow rates are above the measured ones and are not judged. Above $Pe_p$ 5000 ($Pe_m$ <<pm5k:,.0f>>) Han et al. write that "it is possible that we have not achieved the final value of $D^*_{xx}$ even at the last probe location" (p. 284); 7608 is just above that.

**At $Pe_m$ 70** the criterion is met (at least <<c6_low:.2f>>), and Han et al. write that "for $Pe_p < 10^3$ the values of $D^*_{xx}$ are nearly identical for all values of $x = L$" (p. 284; with their Eq. 5 that is $Pe_m$ below <<pm3:,.0f>>, and Delgado writes $Pe_m$ < 700, p. 283). So the length is not expected to matter there.
The measurements disagree among themselves there (R2; Jacques and Vermeulen <<jl:.2f>> to <<jh:.2f>> for 110 to 430), so the data do not say whether the simulated <<s70:.1f>> is low.

**What speaks against the length as the only reason.** Maier et al. saw without a wall that $D_L$ "reaches an asymptote" after about 3 particle diameters of travel "for all values of Pe" (p. 2075), with the tracer spread through all the liquid at the start.
Delgado's Table 1 has remarks on the bed length for <<n_all>> studies besides Han et al.: <<n_no>> state no effect, <<n_yes>> state one. Among these, Hiby found a lower $D_L$ in beds shorter than 10 column diameters, and Otake and Kunugita, with rings and saddles, a $Pe_L$ that grows with the length (more spreading in a shorter bed).
Han et al. write that in "several of these previous studies" (those of their Table 1) their first, stricter criterion (Eq. 4, with the sign ≫ and no number, instead of the 0.3 of p. 284) "is either marginally satisfied, or not satisfied at all" (p. 279).

Koch and Brady write that the growth of $D_L$ with time that Han et al. observed can be explained by the time that the diffusive layer on the particles and the solute held in closed streamlines need to reach their long-time behaviour (p. 421).""",
    rms=CFG.rms_limit, N=len(Lh), pm3=1000 * (1 - CFG.eps_han) / CFG.eps_han, pm5k=5000 * (1 - CFG.eps_han) / CFG.eps_han, s70=sim[0], s1=sim[1], s2=sim[2], s3=sim[3], pe_inf_corr=M.PE_INF_CORR, corr_1421=M.delgado(1421.0, CFG.Sc),
    manifold_d=3.0 / (CFG.eps_han * 3.5), jl=DATA["jv"][1][_jl].min(), jh=DATA["jv"][1][_jl].max(),
    n_no=len(TABLE1["no effect"]), n_yes=len(TABLE1["effect"]), n_all=sum(map(len, TABLE1.values())))

# %% [markdown]
# **The column wall as another possible reason.** Maier et al. (2003, Phys. Fluids 15, 3795-3815) simulated random packs with and without a cylindrical wall.
# Without a wall $D_L$ reached its final value after about 7 particle diameters of travel (p. 3813; simulated at $Pe_m$ 476, p. 3803); inside a cylinder it went on growing, on a time scale
# set by the square of the cylinder radius (abstract). On the measurements of Han et al., to which the model above is fitted, they write that these data suggest "that the
# dispersion coefficient grows throughout the experiment and, contrary to their claims, does not indicate asymptotic behavior", that the last
# station divided by itself (always 1) stands in Fig. 10 of Han et al., and that "it seems possible that the growth in dispersion which they observed was the effect
# of confinement" (p. 3796). They end with "the conjecture that the enhancement of dispersion by confining walls affects virtually every set of
# experimental data published in the literature"; "if so", the well-known plots "overstate the magnitude of the unconfined dispersion coefficient by at
# least a factor of 2" (p. 3814).
#
# They also put their model of the wall beside the measurements of Han et al. (p. 3812, Fig. 30). In the model the growth of $D_L$ from the middle to the end
# of the column hardly depends on the flow rate (a factor of about 1.2 to 1.3, read by eye). They write that this "is not consistent with the experimental
# data", where the factor runs from about 0.9 to 1.7, and that "experimental error may play a role". With two laws for the
# transverse dispersion coefficient, one from simulations without a wall and one fitted to measurements of Han et al., the growth in the model does not
# depend on the flow rate; with certain other choices the model can
# follow such a dependence (p. 3813).
#
# This matters for the answer above in three ways. The model of this page gives the growth with distance to slowly exchanging liquid; if the wall causes
# it, the model says nothing about a bed without a wall, and the value simulated by Augier et al. may be right for such a bed. The length criterion with 0.3 comes from
# Fig. 10 of Han et al., so it is questioned as well. And the correlation then holds for columns with a wall like those measured, which is what an
# engineer has. In an extremely long column the wall may add more than the measured columns show: for a radius of 100 particle diameters, at $Pe_m$ 476,
# their model gives in the end about ten times the value without a wall, which takes a length of about 100,000 particle diameters. At a length of 16 radii,
# which they call more typical of experiments, it gives about twice the value without a wall (p. 3812). By this page's own comparison, at Sc 476, that is less than the correlation gives.
# The data read here do not decide between the two explanations: all measurements were made in columns with a wall.

# %%
T, c = M.pymrm_bed(CFG, 1421.0, 328).run(6 * 16.4, 2400)
T2, c2 = M.pymrm_bed(CFG, 68538.0, 328).run(6 * 16.4, 2400)
fig, ax = plt.subplots(figsize=(7.4, 3.9))
ax.semilogy(T[1:] / 16.4, 1 - c[1:], color="#2980b9", lw=2, label="held liquid, $Pe_m$ 1421 (pymrm)")
ax.semilogy(T2[1:] / 16.4, 1 - c2[1:], color="#e67e22", lw=2, label="held liquid, $Pe_m$ 68538 (pymrm)")
ax.semilogy(T[1:] / 16.4, 1 - M.plain_step(T[1:], 16.4, B["pe_fit_limit"]), "k--", lw=1.2, label=f"plain dispersion fitted at 1421, $Pe_L$ {B['pe_fit_limit']:.2f}")
ax.set(xlabel="time / mean residence time", ylabel="missing part of the step, $1 - c/c_0$", ylim=(1e-5, 1.5),
       title="The held liquid shows in the tail, which the fit does not follow")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
say("""**A fit or the variance?** In this model, at $Pe_m$ 1421, a fit of plain dispersion with the velocity known gives <<pe_fit_limit:.2f>>, but the variance of a record of six residence times gives <<record1_1421:.3f>>, the long-bed value <<fit_Pe_inf:.3f>>, because the tail carries the held liquid. In a real record noise and drift weigh heavily in the tail.""")

# %% [markdown]
# ### R4. What the difference does in a column
#
# A front or a pulse that leaves a long column has a width proportional to $\sqrt{D_L}$. The simple rule therefore makes it too narrow by the factor
# $\sqrt{Pe_{L,rule}/Pe_L}$ where the correlation holds.

# %%
_q = (70.0, 300.0, 1421.0, 1e4, 6e4)
_inside = lambda q, sc: M.data_limits(M.FIG7_RANGE, sc)[0] <= q <= M.data_limits(M.FIG7_RANGE, sc)[1]   # noqa: E731
table([[f"{sc:g}"] + [f"{np.sqrt(M.simple_rule(q) / M.delgado(q, sc)):.2f}" + ("" if _inside(q, sc) else " *") for q in _q] for sc in (57.0, 200.0, 700.0, 1930.0)],
      ["width by the correlation / width by the rule: Sc"] + [f"$Pe_m$ {q:g}" for q in _q])
say("""(* outside the measured points of Fig. 7.) At Sc 700 the factor is <<width_300:.2f>>, <<width_1421:.2f>> and <<width_10000:.2f>> at $Pe_m$ 300, 1421 and 10,000. **It needs a long bed.** In the baseline model of R3 at $Pe_m$ 1421, whose long-bed factor is
<<inf:.2f>>, the front (10 to 90 %) is <<front_73:.2f>> times as wide as the rule says after 73.4 d, <<front_160:.2f>> after 160 d and <<front_420:.2f>> after 420 d.

For a first-order reaction with rate constant times residence time $k\\tau$, the rule gives too little unconverted reactant. The correlation gives more than 5 % more than the rule in beds shorter than about
$L/d = (k\\tau)^2(1/Pe_L - 1/2)/\\ln 1.05$. At $k\\tau = 3$, $Pe_m$ 1421 and Sc 700 this estimate is <<length_estimate:.0f>> d; plain dispersion with closed ends gives <<length_closed:.0f>> d and the model with held liquid <<length_exchange:.0f>> d.
Take the estimate, the largest of the three. Use it for $k\\tau \\ge 3$ and beds above the length criterion only.""", inf=np.sqrt(2 / M.HAN_FIT[2]))
assert B["length_estimate"] == max(B["length_estimate"], B["length_closed"], B["length_exchange"])

# %% [markdown]
# ## Validation
#
# **Grid study of the pymrm bed** at $Pe_m$ 1421: the fitted $Pe_L$ and the $Pe_L$ from the variance, with time step and cell size halved together.

# %%
_n, _v, _o, _w = B["_ladders"]
table([[str(n), f"{16.4 / n:.3f}", f"{v:.6f}", f"{w[0]:.6f}" if w else ""] for n, v, w in zip(_n, _v, [[x] for x in _w] + [None])],
      ["cells over 16.4 d", "cell size / d", "fitted $Pe_L$", "$Pe_L$ from the variance, 20 residence times"])
_nodes = max(float(np.abs(m.predict(16.4, qs, n_nodes=1400, shift=15.0) / p - 1).max()) for _, m, p in FITS)
B["inversion_change"] = _nodes
_e = M.Exchange(*M.closure(np.array([1421.0]), *M.HAN_FIT))
_tl = np.arange(1, 301) / 100
B["inversion_gap"] = float(np.abs(M.step_response(_e, 16.4, _tl)[0] - M.step_euler(_e, 16.4, 16.4 * _tl)).max())
print(f"self-convergence orders (successive differences) {_o[0]:.3f}, {_o[1]:.3f}; variance {B['c12_order']:.3f}")
print(f"round-off: the same ladder in other units (a companion computation scaled by 1.1) moves the fitted values by less than 1e-5 of the last difference (here {B['c10_roundoff']:.0e})")
print(f"limit of the pymrm ladder against the transform: gap below 1e-5 (here {B['c11_gap']:.1e})")
print(f"variance limit against the closed form 1/Pe_inf = 1/Pe_0 + beta theta: gap below 1e-3 (here {B['c12_variance_gap']:.1e})")
print(f"two inversions of the transform, largest difference in c: below 1e-7 (here {B['inversion_gap']:.0e})")
print(f"twice the nodes in the inversion, all {len(FITS)} variants at seven flow rates: relative change of the predicted Pe_L below 1e-6 (here {B['inversion_change']:.0e})")

# %% [markdown]
# - The variance relation holds by construction for an exact solution, so its gap measures the discretisation and the cut-off of the tail.
# - Of the 94 check values, the rows for the fitted parameters, the seven predictions and their ratios belong to a fit to the points as Delgado's Fig. 2 draws them and come from an inversion of the same transform: they guard the
#   transcription of the model, not the results of R3. The rows for the correlations and ratios are a second transcription of the printed equations.

# %% [markdown]
# ### Claims and break table
#
# Each number of the page is registered with its check. The break table injects one defect, or one competing variant, at a time and shows which claims fail.

# %%
CH = "chosen"
_set = "CHOSEN with the value known"
BOUNDS = {   # name: (options); every other number below is a value
    "c1_share": dict(min=0.95, basis=CH, note=f"share within 20 %, DIGITISED Fig. 7; {_set}"),
    "c2_count_bound": dict(min=10, basis=CH, note=f"of 13 DIGITISED points; {_set}"),
    "c3_min": dict(min=4.0, basis=CH, note=f"three lowest flow rates, Sc 700, DIGITISED; {_set}"),
    "c4_min": dict(min=1.9, basis=CH, note=f"four highest flow rates, Sc 700, DIGITISED; {_set}"),
    "c4_max": dict(max=3.5, basis=CH, note=f"four highest flow rates, Sc 700, DIGITISED; {_set}"),
    "c5_wall_dev": dict(max=0.15, basis=CH, note=f"four lowest flow rates with wall, Sc 700; {_set}"),
    "c17_bound": dict(min=2.3, basis=CH, note=f"simulation over measured Sc 754 points; {_set}"),
    "c16_min": dict(min=1.7, basis=CH, note=f"Maier Fig. 9, 900 < Pe < 5000; {_set}"),
    "c16_max": dict(max=2.6, basis=CH, note=f"Maier Fig. 9, 900 < Pe < 5000; {_set}"),
    "c16_correlation": dict(max=0.6, basis=CH, note="Eq. 18 at the Schmidt number 476 of Maier et al., p. 2068; the bound is " + _set),
    "c6_low": dict(min=0.3, basis="theory", note="the criterion's own limit; least of porosity 0.33, 0.37, 0.414"),
    "c6_high": dict(max=0.3, basis="theory", note="the criterion's own limit; greatest of the three"),
    "inside": dict(min=1.0, basis="theory", note="the simulated Pe_L at Pe_m 1421, 5638 and 7608 over the least value of the variants with rms below 0.16, least of the three; 1 is that value itself"),
    "above_corr_min": dict(min=1.0, basis="theory", note="Pe_L at 16.4 d of every variant with rms below 0.16, at Pe_m 1421 and 5638, also with the velocity taken as known, over the correlation's at Sc 700, least of these; 1 is the correlation itself"),
    "known_gap": dict(min=1.0, basis="theory", note="simulated Pe_L at Pe_m 1421 over the greatest value of the variants with rms below 0.16 and the velocity taken as known; above 1 a part of the gap remains"),
    "c10_order_min": dict(min=1.9, max=2.1, basis="theory", note="second order"),
    "c10_order_max": dict(min=1.9, max=2.1, basis="theory", note="second order"),
    "c10_roundoff": dict(max=1e-5, basis="tolerance", note="round-off of the pymrm ladder: a companion computation in other units (factor 1.1) moves the fitted values by less than this fraction of the last difference of the ladder"),
    "c11_gap": dict(max=1e-5, basis="tolerance", note="pymrm limit against the transform"),
    "c12_variance_gap": dict(max=1e-3, basis="tolerance", note="variance of the pymrm curve, 20 residence times"),
    "inversion_change": dict(max=1e-6, basis="tolerance", note="truncation of the numerical inversion: twice the nodes change the predicted Pe_L of every variant at the seven flow rates by less than this relative amount"),
    "inversion_gap": dict(max=1e-7, basis="tolerance", note="two inversions"),
}
EXACT = {"c1_count": (0.2 - B["c1_largest_dev"], 0.004), "c1_gunn_count": None, "c1_rule_count": None, "c2_count": None, "c2_count_026": None,
         "c1_count_corr": None, "c2_count_corr": None, "dev_73_above": None}
SKIP = {"pe_fit_finest", "record2_1421", "record1_68538", "record2_68538", "c1_gunn_count", "c1_rule_count", "width_70", "width_60000"}
for name, x in B.items():
    if name in SKIP or name.startswith("_"):
        continue
    if name in BOUNDS:
        claims.bound(name, x, **BOUNDS[name])
    elif name in EXACT:
        m = EXACT[name]
        claims.exact(name, x, **({} if m is None else dict(margin=m[0], min_margin=m[1])))
    else:
        claims.value(name, x, rtol=1e-3 if name.startswith(("record", "c12", "front", "fit_n_se")) else 1e-5)
for lit, name in (("3.8", "sc300_low_min"), ("5.3", "c3_max"), ("1.4", "sc300_high_min"), ("3.3", "c4_max"), ("0.10", "crit_coef"), ("330", "sc_fig_round")):
    claims.says(lit, name)   # the numbers typed in the opening

# %%
ROWS = [   # (label, configuration, studies rerun)
    ("Sc 700 for every series of Fig. 7", replace(CFG, Sc_fig7=700.0), ("correlation",)),
    ("75 in Eq. 19 read as 7.5", replace(CFG, constant75=7.5), ("correlation",)),
    ("limit 1/2 instead of 2 in the simple rule", replace(CFG, rule_limit=0.5), ("correlation",)),
    ("Sc 1 for Jacques and Vermeulen", replace(CFG, Sc_jv=1.0), ("correlation",)),
    ("porosity 0.62 for Jacques and Vermeulen", replace(CFG, eps_jv=0.62), ("correlation", "jv")),
    ("simulation set beside the correlation at Sc 1 (a gas)", replace(CFG, Sc=1.0), ("simulation", "transverse")),
    ("simulation set beside the correlation at Sc 57", replace(CFG, Sc=57.0), ("simulation",)),
    ("variant: simulation at Sc 300", replace(CFG, Sc=300.0), ("simulation",)),
    ("measured points of Sc 57 instead of 754", replace(CFG, Sc_points=57.0), ("simulation",)),
    ("Peclet number of Maier et al. taken with the superficial velocity", replace(CFG, maier_factor=0.44), ("simulation",)),
    ("Peclet number of Maier et al. divided by the porosity", replace(CFG, maier_factor=1 / 0.44), ("simulation",)),
    ("Sc 1 for Maier et al.", replace(CFG, Sc_maier=1.0), ("simulation",)),
    ("porosity 0.50 in the theory, as its authors plot it", replace(CFG, eps_sim=0.50), ("simulation", "criterion")),
    ("variant: flow axis made with the superficial velocity", replace(CFG, axis_eps=0.37), ("simulation",)),
    ("criterion for a bed of 5 d", replace(CFG, crit_L=5.0), ("criterion",)),
    ("criterion at 1421 for a bed of 160 d", replace(CFG, crit_L_high=160.0), ("criterion",)),
    ("competing variant: only n = 1 with a constant held fraction", replace(CFG, variants=(M.N_ONE,), rms_limit=1.0), ("length",)),
    ("competing variant: moving liquid alone at $Pe_0$ = 0.4, below the correlation's value", replace(CFG, variants=(M.Reading("alone", Pe0=0.4, n=0.0),), rms_limit=9.0), ("length",)),
    ("sensitivity: fit to all points of Han et al., also below $Pe_m$ 900",
     replace(CFG, variants=tuple(replace(v, Pe_m_min=0.0) for v in (M.BASE, M.PE0_1, *M.LOW_HELD)), rms_limit=1.0), ("length",)),
    ("sensitivity: rms limit 0.145, which keeps the baseline and the variants that fit better", replace(CFG, rms_limit=0.145), ("length",)),
    ("sensitivity: velocity taken as known in the fits", replace(CFG, variants=tuple(replace(v, free_velocity=False) for v in (M.BASE, M.PE0_1, *M.LOW_HELD, M.N_ONE)), rms_limit=1.0), ("length",)),
    ("Peclet number of Han et al. taken without (1 - eps)/eps", replace(CFG, eps_han=0.5, variants=(M.BASE, M.PE0_1, *M.LOW_HELD, M.PE0_50), rms_limit=1.0), ("length", "han")),
    ("velocity taken as known: the fitted velocity, $Pe_0$ = 10 alone", replace(CFG, variants=(M.PE0_10,), rms_limit=1.0, known_velocity=False), ("length",)),
    ("distances of Han et al. compared with the wrong probes", replace(CFG, han_reference=3, han_middle=4), ("han",)),
    ("sensitivity: bed of 60 d instead of 114 d for Jacques and Vermeulen", replace(CFG, jv_length=60.0), ("jv",)),
    ("no held liquid", replace(CFG, held=False), ("length", "front")),
    ("numerical dispersion left in the pymrm bed", replace(CFG, central=False), ("pymrm",)),
    ("exchange time 10 % longer in the pymrm bed only", replace(CFG, theta_pymrm=1.1), ("pymrm",)),
    ("record of 3 residence times for the variance", replace(CFG, record=3.0), ("pymrm",)),
    ("companion curve stored in single precision", replace(CFG, companion_type=np.float32), ("pymrm",)),
    ("14 instead of 0.14 in Augier's Eq. 18", replace(CFG, eq18_constant=14.0), ("transverse",)),
    ("design at Sc 57", replace(CFG, design_Sc=57.0), ("design",)),
    ("design at k tau = 2", replace(CFG, k_tau=2.0), ("design",)),
]
EXTRA = ("inversion with 40 nodes", "second inversion with 8 terms")
claims.define_rows([r for r, _, _ in ROWS] + list(EXTRA))
_t = time.time()
BREAK = []


def record(row, name, x):
    BREAK.append((row, name, x, claims.breaks(row, name, x)))


for row, cfg, only in ROWS:
    D = M.run(cfg, only, DATA)
    for name in D:
        if name in claims.metrics:
            record(row, name, D[name])
record(EXTRA[0], "inversion_change", float(np.abs(MODEL.predict(16.4, qs, n_nodes=40) / FITS[0][2] - 1).max()))
record(EXTRA[1], "inversion_gap", float(np.abs(M.step_response(_e, 16.4, _tl)[0] - M.step_euler(_e, 16.4, 16.4 * _tl, M=4, K=4)).max()))
TIMES["break table"] = time.time() - _t
print(f"{'injected defect or competing reading':<66} {'failed':>6}  examples (claim: value with the defect)")
for r in [r for r, _, _ in ROWS] + list(EXTRA):
    hit = [(m, x) for q, m, x, caught in BREAK if q == r and caught]
    print(f"{r:<66} {len(hit):6d}  " + "; ".join(f"{m}: {x:.4g}" for m, x in hit[:3]))
_caught = {m for _, m, _, k in BREAK if k}
print(f"\n{len(ROWS) + len(EXTRA)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"open: {', '.join(sorted(set(claims.metrics) - _caught)) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s; " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That a simulation, the rule or a measurement is in error; why the simulated coefficients are low; anything at $Pe_m$ 70 or above the measured flow rates; that the wall runs confirm the correlation, or that the correlation holds beyond the measured points.

# %% [markdown]
# ## What pymrm adds
#
# To the comparison itself (R1, R2, R4) nothing: those are closed formulas. For the short bed (R3) pymrm solves the bed with held liquid in time from standard operators, which
# checks the numerical inversion of the transform and gives the long tail of the outlet curve; `checks.observed_orders` and `checks.find_roots` do the grid study and the design lengths.
#
# This page adds the size of the difference for the simulation of Augier et al., its test against the measured points, and a model of what the bed length can account for.

# %% [markdown]
# ## Reuse

# %%
say("""- **For a long column of liquid use `axial_peclet(Pe_m, Sc)`** (Delgado's Eqs. 18 and 19), with the Schmidt number at the column's temperature. The dispersion coefficient is $D_L = u d/Pe_L$ with $u$ the interstitial velocity, as in $Pe_m$.
  It is for random, well-packed spheres in columns much wider than the particles: the measured columns of 1 and 2 cm in R2 (about <<w1:.0f>> and <<w2:.0f>> particle diameters) have <<columns_min:.2f>> to <<columns_max:.2f>> of its $Pe_L$. It raises an error outside the points measured at nearby Schmidt numbers; above Sc 1930 no points were measured and it refuses.
- **A bed is long** when $(L/d)(1/Pe_m)((1-\\varepsilon)/\\varepsilon)^2 \\ge 0.3$, that is, at porosity 0.37, for $L/d$ of at least about <<crit_coef:.2f>> $Pe_m$. For a shorter bed **`fitted_axial_peclet(L_over_d, Pe_m)`** gives what a fit of plain dispersion would report,
  by the baseline model of R3. It holds for beds like that of Han et al. (Sc near 560, 73 to 422 particle diameters, $Pe_m$ 1,400 to about 12,000) and has no Schmidt number in it.
  At 73.4 d the range ends at $Pe_m$ <<r73:,.0f>>, and over the <<_dev_73_n>> flow rates measured there the model is <<dev_73_min:.0%>> to <<dev_73_max:.0%>> above the measured $Pe_L$, most at the highest. For a bed shorter than 73 d the page has no value to offer: at 16.4 d and $Pe_m$ 1421 the variants of R3 that fit run from <<span_1421_min:.1f>> to <<pe0_50_1421:.1f>>.
  Below $Pe_m$ 1,400, where the fitted points begin, it refuses: use the correlation, and expect the scatter shown in R2 at low flow: below $Pe_m$ 900 the bed of Han et al. (Sc 560) has <<han422_low_ratio_min:.1f>> to <<han422_low_ratio_max:.1f>> times the correlation's $Pe_L$ at 422 d. Between 422 d and the criterion the page has no tested value: a bed of 600 d at $Pe_m$ 8,000 and porosity 0.40 gives
  <<example:.2f>> against 0.3, and if its dispersion grows with length as Han et al. found, the correlation overstates its spreading.
- **Do not carry a coefficient from a short simulated bed without wall into a column model.** Compare it with the correlation first.
- **Check which velocity is in a Peclet number.** With the superficial one the comparison shifts by the porosity.
- **Related pages:** `A2.5` (dispersion of a gas), `A2.6` (Gunn's equation), `A2.1` (end conditions), `A2.3` (a tube before its long-time regime), `D1.8`, and `J1.10`
  (the same exchange model as plate height in chromatography).""", example=M.length_criterion(600.0, 8000.0, 0.40), r73=M.HAN_RANGE[min(M.HAN_RANGE)][1], w1=10.0 / 0.6, w2=20.0 / 0.6)

# %%
# another case: a salt solution in water at Sc 560, porosity 0.40, superficial velocity 2 mm/s, 0.5 mm spheres
_u, _d, _Dm = 2e-3 / 0.40, 0.5e-3, 0.893e-6 / 560
_pm = _u * _d / _Dm
B["reuse_long"], B["reuse_short"] = float(M.axial_peclet(_pm, 560.0)), M.fitted_axial_peclet(100.0, _pm)
print(f"Pe_m = {_pm:.0f}: long column Pe_L = {B['reuse_long']:.3f}, D_L = {_u * _d / B['reuse_long']:.2e} m2/s; "
      f"fit in a bed of 100 d: Pe_L = {B['reuse_short']:.3f}; simple rule: {M.simple_rule(_pm):.3f}")
for f, a in ((M.axial_peclet, (6e4, 57.0)), (M.axial_peclet, (-5.0, 700.0)), (M.axial_peclet, (500.0, 1.0)), (M.axial_peclet, (500.0, 3000.0)),
             (M.fitted_axial_peclet, (16.4, 1421.0)), (M.fitted_axial_peclet, (73.4, 1e4)), (M.fitted_axial_peclet, (100.0, 500.0))):
    try:
        f(*a)
        raise SystemExit("a wrong input was accepted")
    except ValueError as err:
        print(f"{f.__name__}{a}: ValueError, {err}")
_ends = [float(M.axial_peclet(q, sc)) for sc, r in M.FIG7_RANGE.items() for q in r] + [M.fitted_axial_peclet(L, q) for L, r in M.HAN_RANGE.items() for q in r]
print(f"at both ends of every measured series: {len(_ends)} values between {min(_ends):.3f} and {max(_ends):.3f}")
claims.value("reuse_long", B["reuse_long"], rtol=1e-6)
claims.value("reuse_short", B["reuse_short"], rtol=1e-3)
_row = "reuse case with the superficial velocity"
claims.define_rows(_row)
claims.breaks(_row, "reuse_long", float(M.axial_peclet(0.4 * _pm, 560.0)))
claims.breaks(_row, "reuse_short", M.fitted_axial_peclet(100.0, 0.4 * _pm, extrapolate=True))

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

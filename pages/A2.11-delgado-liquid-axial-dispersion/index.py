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
# description: "Liquids spread along a packed column more than a simple rule says, and Delgado's correlation carries the difference through the Schmidt number. Simulations without a column wall give less spreading than measured liquid columns; the page puts them beside the correlation and the measurements and tests how much of the gap a short bed can account for."
# categories: [sec:A, struct:S4, tier:T2, data:tier4]
# date: 2026-12-30
# ---
#
# # Axial dispersion of a liquid in a packed bed: Delgado's review and a resolved simulation
#
# **Catalog ID:** `A2.11` · **Structures:** `S4` · **Tier:** T2
#
# The axial dispersion coefficient says how much a dissolved substance spreads along a packed column. In a liquid it can be
# several times larger than a simple rule says, and Delgado (2006) gives a correlation of measurements that contains this
# through the Schmidt number (kinematic viscosity over diffusivity). Augier, Idoux and Delenne (2010) computed it for a liquid
# in a short bed without a column wall and report good agreement with the simple rule, which, as they note, generally fits
# gases better than liquids. **Read from their figure, their coefficient is 3.8 to 5.3 times smaller than Delgado's correlation
# gives at the three lowest flow rates and 1.4 to 3.3 times smaller at the four highest; these ranges cover Schmidt numbers
# from 300 to 700, because the paper states 700 while the axes of its figures, read with its printed definitions, give about
# 330.** The cause is open: another simulation without a wall (Maier and co-workers, 2000) also gives little spreading, and a
# theory without a wall (Koch and Brady, 1985) gives more; for a long column of liquid use the correlation, which rests on
# measured columns, and not the coefficient of such a simulation.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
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
# expressions "are generally in better agreement with gas phase experiments than with liquid phase ones" and that "CFD longitudinal dispersion predictions are in good agreement with Eq. (15)", the simple rule (p. 1062). Their reservations:
# the domain is "very short (1 cm)" against experiments of about 1 m, and "This can potentially lead to errors because of the nonrespect of the criterion (13)" (p. 1061). The spheres are shrunk by 2 % so that they do not touch;
# the effect of that on $D_L$ "has been found negligible compared with its effect on the transverse dispersion" (p. 1063).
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
# bed the held liquid has had no time to act, and a fit of plain dispersion gives a higher $Pe_L$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $Pe_m$, $Pe_L$, $Sc$ | see Background | `Pe_m`, `Pe_L`, `Sc` |
# | $\Lambda$ | bed length over particle diameter | `L` |
# | $Pe_0$ | $Pe_L$ of the moving liquid alone | `Pe0` |
# | $\theta = C Pe_m^n$ | exchange time in $d/u$ | `theta` |
# | $\beta$ | fraction of the liquid that is held | `beta` |
# | $Pe_\infty$ | $Pe_L$ of a very long bed | `Pe_inf` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** Simulation without wall: mean particle diameter 610 µm with a standard deviation of 14 % (p. 1057), height 1 cm, so $L/d$ = 16.4; porosity
# 0.37 after shrinking (p. 1059); $Sc = 700$, "in the range (1 < Re < 100)" (p. 1061). With wall: 620 particles, a slice of a
# column of 1.5 cm. Han et al.: porosity 0.41, $Sc$ 560 (Delgado, Table 1), one bed of 1,500 mm measured at 73.4, 210, 320 and 420 particle diameters from the inlet (Delgado, Fig. 2).
#
# **Not printed.** How $D_L$ was fitted in the simulation (velocity, length of the record); how Han et al. read $D_L$ (Delgado's Table 1 has step and
# pulse response, no details), and whether their values contain spreading at the inlet or in the probes.
#
# **CHOSEN by the page.** The model of held liquid, $Pe_0 = 2$ (the simple rule at high flow), one exchange time with a power law, equal
# weights in $\ln Pe_L$, a fitted record of three residence times, a porosity of 0.40 for Jacques and Vermeulen (printed range
# 0.26 to 0.40), and every threshold of the answers in R3. Each threshold was set with its values known; the limit of 0.14 on the fit was set after the variants were seen.

# %% [markdown]
# ## The data
#
# **Every measured or simulated point on this page was read from a figure** (digitised, tier 4); no paper used here prints a table of
# dispersion coefficients. Each file has a sidecar with the method and the reading error: 3 % in $D_L$ for the simulation, 0.004 in $Pe_L$ for
# Fig. 7, 1 % (3 % for the bed of 210 d) for Fig. 2, 3 % for Maier et al. Markers hidden under others are left out.
#
# Delgado plots data of others, cited to their origin and not consulted here: Guedes de Carvalho and Delgado (2003) in Figs. 2 and 7,
# Han, Bhakta and Carbonell (1985) in Fig. 2, Jacques and Vermeulen (1958) in Fig. 8.
#
# **Left out.** Delgado's Figs. 6 and 9 collect liquid data of many laboratories, a "thick cloud" running parallel to the simple rule "though
# somewhat below it (at approximately, 0.3 < Pe_L < 2)" (p. 286). Read by eye, no point of Fig. 6 between $Pe_m$ 1000 and 70,000 lies above $Pe_L$ 1.0,
# so the simulated values there (R2) are outside the data of all these laboratories. At $Pe_m$ 70 they are not: the points of Pfannkuch between
# $Pe_m$ 50 and 170 run from about 0.4 to 2.6 and include the simulated one.
# Delgado's Fig. 11 shows the fitted curve with his own data, those of Jacques and Vermeulen and points for gas flow (p. 289).

# %%
_f = {k: load_data(f"{n}.csv", page=PAGE) for k, n in {
    "fig2": "delgado-fig2-bed-length", "fig7": "delgado-fig7-schmidt", "fig8": "delgado-fig8-jacques-vermeulen",
    "a14": "augier-fig14", "a15": "augier-fig15", "maier": "maier2000-fig9"}.items()}
for n in ("delgado-fig2-bed-length", "delgado-fig7-schmidt", "delgado-fig8-jacques-vermeulen", "augier-fig14", "augier-fig15",
          "maier2000-fig9", "check_values"):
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
    "han": (_han.L_over_d.to_numpy(float), _han.Pe_m.to_numpy(float), (_han.Pe_m / _han.DL_over_Dm).to_numpy()),
    "long_beds": (_long.Pe_m / _long.DL_over_Dm).to_numpy(),
    "curve_max": float(_f["a15"][_f["a15"].series == "drawn_curve"].Pe_T_raw.max()),
    "factors": _factors, "contraction": _factors["0.98R"], "re15": {k: g.Re.to_numpy(float) for k, g in _c.groupby("series")}}
print({k: len(v[0]) for k, v in DATA.items() if isinstance(v, tuple)}, "points")
# the ranges used by the two reuse functions are those of the files
for tab, key, name in ((M.FIG7_RANGE, "Sc", "fig7"), (M.HAN_RANGE, "L_over_d", "fig2")):
    for k, (lo, hi) in tab.items():
        q = _f[name][_f[name][key] == k].Pe_m
        assert (q.min(), q.max()) == (lo, hi), (name, k)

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
# solution checks it and gives the tail of the curve. Before any result, the page's functions must reproduce 94 values from an independent script.

# %%
_t = time.time()
MODEL = M.LengthModel(M.LENGTH_READINGS[0], *DATA["han"])
CFG = M.Config()
FITS = M.all_readings(M.VERDICT_READINGS, DATA)
CORNER = M.all_readings(M.CORNERS + (M.TWO_TIMES,), DATA)
TIMES["fits of the variants"] = time.time() - _t
_t = time.time()
B = M.run(CFG, ("correlation", "simulation", "length", "transverse", "design", "front", "jv"), DATA)
B |= M.study_readings(CFG, DATA, FITS) | M.study_corners(CFG, DATA, [CORNER[1], CORNER[5], CORNER[6]])
B |= {"rms_n1over3": FITS[1][1].rms, "rms_n1": FITS[2][1].rms}
TIMES["other studies"] = time.time() - _t
_t = time.time()
B |= M.run(CFG, ("pymrm",), DATA)
TIMES["pymrm"] = time.time() - _t
CHECK = M.check_rows(DATA, B, MODEL)
_tab = load_data("check_values.csv", page=PAGE)
assert_check_values(CHECK, page=PAGE)
assert np.allclose(M.HAN_FIT, MODEL.parameters, rtol=2e-4), "the constants of the reuse function are not the fit"
say("""**One difference between the sources.** For the transverse coefficient, Augier's Eq. 18 prints the constant 0.14 where Delgado's Eq. 44b has 14 (both read on the page images). With 0.14 the limit
at high flow is $Pe_T$ = <<pet_limit_printed:.2f>>, which is negative.""")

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
<<c2_count_corr>>), and the correlation is on average <<low:.0%>> below them (porosity 0.40 CHOSEN; with 0.26, the other end of the printed range, <<c2_count_026>> points are inside).""",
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
       title="Simulations without a wall give less spreading\nthan measured liquid columns")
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
say("""The columns with "/" are ratios of $Pe_L$, so 4 means a dispersion coefficient four times smaller. The runs with a wall are in the next paragraph.

**At Sc 700, the value the authors state,** the coefficient without wall is <<c3_min:.2f>> to <<c3_max:.2f>> times smaller than the correlation gives at the three
lowest flow rates and <<c4_min:.2f>> to <<c4_max:.2f>> times at the four highest. Beside the measured points of Sc 754, to which the correlation was fitted, it is
<<c17_min:.1f>> to <<c17_max:.1f>> times smaller at the six flow rates they cover.

The liquid data of other laboratories in Delgado's Fig. 6 (read by eye) scatter so much at $Pe_m$ 70 that they include the simulated value, and from $Pe_m$ 1421 up (simulated $Pe_L$ <<sim_min:.1f>> to <<sim_max:.1f>>) they do not.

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

# %%
say("""At Sc 700 those runs lie within <<c5_wall_dev:.0%>> of the correlation at their four lowest flow rates; at Sc 300 their $Pe_L$ is <<wall300_below_min:.0%>> to <<wall300_below_max:.0%>> below it. Above $Pe_m$ 7,500 they leave it on the other side at Sc 700: their $Pe_L$ is
<<wall_high_max:.2f>> down to <<wall_high_min:.2f>> of the correlation, so *more* spreading. The measured columns of 1 and 2 cm have <<columns_min:.2f>> to <<columns_max:.2f>> of its $Pe_L$. The two kinds
of run differ in more than the wall (620 and 440 particles, another cut of the bed), so the agreement at low flow does not show that the wall is the cause.

**Another simulation without a wall.** Maier et al. (2000) followed tracer particles through random packs of 10 d x 10 d x 20 d with periodic sides, porosity 0.44. For the five Peclet numbers between 900 and 5000 their circles give $Pe_L$
between <<c16_min:.2f>> and <<c16_max:.2f>>, near the simple rule, where the correlation has at most <<c16_correlation:.2f>> at their Schmidt number of <<sc:.0f>> (from their p. 2068: Pe = 476 corresponds to Re = 1).

**What they add on the cause.** "A partial explanation for the difference between our simulation results and earlier data may be the effect of container walls" (p. 2077), shown for cubic packings only; their random packs have no runs with a wall.
Earlier simulations "have generally been in good agreement with the experimental results", which they suspect to be "a consequence of numerical artifacts" (p. 2074); two of them, in packs only 6 d or 7 d long, give $D_L/D_m$ of 1.18 and 1.25 times $Pe_m$
at $Pe_m$ 720 and 1000. NMR measurements mark all the liquid at once and, the abstract says, are supported by their results: "longitudinal dispersion rates are significantly lower than reported in earlier experimental literature" (p. 2065).
Beside three NMR studies the simulated $D_L$ differs by "a factor of two or more" in some cases and agrees "within 15%" in others, and "some results are preasymptotic" (p. 2075).

**A theory without a wall.** Koch and Brady (1985) treat an unbounded, dilute bed in slow flow, and set the result for a solid fraction of 0.5 beside measurements in packed beds, with "very good agreement" (p. 420). At $Pe_m$ 1421 and porosity 0.37 they give $Pe_L$ <<c18_bed:.2f>> with their velocity
(flux per area of bed) and <<c18_interstitial:.2f>> if the velocity is read as the interstitial one; the simulation has <<s:.2f>> and the correlation <<corr:.2f>>. The volume-fraction dependence of their terms in dense beds "cannot, however, be determined from the dilute-bed analysis"
(p. 419), and Maier et al. suggest "a much lower contribution from boundary-layer dispersion than predicted by theory" (p. 2074).

**Cause not established.** The wall is one proposed explanation; a theory without any wall gives more spreading than these simulations. The page did not remove either cause and watch the gap go.""", sc=CFG.Sc_maier, s=sim[1], corr=M.delgado(qs[1], 700.0))

# %% [markdown]
# ### R3. Is the short bed the reason?

# %%
TABLE1 = {   # Delgado's Table 1 (pp. 301 to 303), read on the page images: rows with a remark on the effect of bed height or length
    "no effect": ["Ebach and White", "Koump", "Cairns and Prausnitz", "Liles and Geankoplis", "Hennico et al.", "Nakanishi"],
    "effect": ["Carberry and Bretton", "Smith and Bretton"]}
_eps = CFG.eps_sim / (1 - CFG.eps_sim)
say("""**Answer.** At $Pe_m$ 70, no: in the variants that describe the measured beds the simulation stays at least <<c8_70_least:.1f>> times above the prediction. At 1421 and 5638 the length accounts for a part, and how large a part depends on the variant.
At the four highest flow rates a fitted model meets the simulated values, but this is weak and there is evidence against it.

The authors name the length themselves: their bed is <<L:.1f>> particles long. Their criterion (13), $z/d \\gg Pe\\,\\varepsilon/(1-\\varepsilon)$ with $Pe$ the Peclet number of the dispersion itself, is not Delgado's Eq. 11 used below.
For the axial coefficient it reads <<L:.1f>> >> <<ax:.1f>>, for the transverse one <<L:.1f>> >> <<t_lo:.0f>> to <<t_hi:.0f>>.

Han et al. measured at four distances from the inlet of one bed of 1,500 mm (73.4 to 420 d; "at different positions in the bed", Delgado, p. 283). For $Pe_m$ < 700 the coefficients were "nearly identical" at all distances;
above 700 they grew with distance. Their lowest flow rate is <<han_min:.0f>>, so $Pe_m$ 70 lies outside their data. Koch and Brady explain such a growth by the time that the diffusive layer on the particles needs to build up (p. 421). Besides Han et al., Delgado's Table 1 lists <<n_no>> studies that state no effect of the bed height
(<<names_no>>) and <<n_yes>> that state one (<<names_yes>>); two further rows mention $L$ or $L/D$ without saying what it is and are not counted.""",
    L=CFG.crit_L, ax=DATA["sim"][1].max() * _eps, t_lo=(DATA["transverse"][1] * _eps).min(), t_hi=(DATA["transverse"][1] * _eps).max(), han_min=DATA["han"][1].min(),
    n_no=len(TABLE1["no effect"]), n_yes=len(TABLE1["effect"]), names_no=", ".join(TABLE1["no effect"]), names_yes=", ".join(TABLE1["effect"]))

# %%
Lh, qh, ph = DATA["han"]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
Ls = np.geomspace(12, 700, 60)
for ax, (lo, hi, q0, i) in zip(axs, ((1500, 1600, 1565.0, 1), (4600, 5500, 4650.0, 2), (7700, 7800, 7770.0, 3))):
    k = (qh > lo) & (qh < hi)
    ax.plot(Ls, MODEL.predict(Ls, np.full(60, q0)), color="#2980b9", lw=2, label="model fitted to all 37 points")
    for rd, m, _ in (CORNER[1], CORNER[5]):
        ax.plot(Ls, m.predict(Ls, np.full(60, q0)), color="0.55", lw=1.1, ls=":" if rd.shortest else "--",
                label=("10 d extra spread in the data" if rd.shortest else "shortest bed left out") + ", $Pe_0$ = 3")
    ax.plot(Lh[k], ph[k], "o", color="k", ms=6, label="measured (Han et al.)")
    ax.plot(16.4, sim[i], "D", color="#c0392b", ms=8, label="simulation without wall")
    ax.axhline(M.delgado(q0, 560.0), color="#1b9e77", lw=1.5, label="correlation, Sc 560")
    ax.set(xscale="log", yscale="log", xlabel="bed length / particle diameter",
           title=f"measured at $Pe_m$ about {q0:.0f}\nsimulated at {qs[i]:.0f}", ylim=(0.35, 2.9))
    ax.set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    ax.minorticks_off()
axs[0].set_yticks([0.4, 0.6, 1, 2], ["0.4", "0.6", "1", "2"])
axs[0].set_ylabel("axial Peclet number $Pe_L$")
_h, _l = axs[0].get_legend_handles_labels()
fig.legend(_h, _l, fontsize=8, ncol=3, loc="lower center")
fig.tight_layout(rect=(0, 0.13, 1, 1))
plt.show()


_by = {rd: (m, p) for rd, m, p in FITS + CORNER}
_pick = lambda lab: next(r for r in M.VERDICT_READINGS + M.CORNERS if r.label == lab)   # noqa: E731
SHOWN = [("baseline: $Pe_0$ = 2, $n$ and $Pe_\\infty$ fitted", M.LENGTH_READINGS[0]), ("$n$ = 0", M.LENGTH_READINGS[3]), ("$n$ = 1", M.LENGTH_READINGS[2]),
         ("$Pe_0$ = 5 with 5 d of extra spread", _pick("Pe_0 = 5, spread 5 d, n fitted")), ("$Pe_0$ = 5, 5 d and $n$ = 0", _pick("Pe_0 = 5, spread 5 d, n = 0")),
         ("$Pe_0$ = 5, 5 d and $Pe_\\infty$ = 0.424", _pick("Pe_0 = 5, spread 5 d, Pe_inf = 0.424")),
         ("$Pe_0$ = 5, 5 d and velocity fitted", _pick("Pe_0 = 5, spread 5 d, Pe_inf fitted, velocity fitted")),
         ("$Pe_0$ = 3 with 10 d of extra spread", M.CORNERS[5]), ("without the 73.4 d bed, $Pe_0$ = 3 and $n$ = 0", M.CORNERS[1])]
_hd = ["variant (one change unless stated)", "rms of ln $Pe_L$", "$Pe_L$ at 16.4 d, $Pe_m$ 70", "1421", "5638", "17275",
       "simulation / prediction, $Pe_m$ 70", "1421"]
table([[name, f"{_by[rd][0].rms:.3f}", *(f"{_by[rd][1][i]:.2f}" for i in (0, 1, 2, 4)), f"{sim[0] / _by[rd][1][0]:.2f}", f"{sim[1] / _by[rd][1][1]:.2f}"]
       for name, rd in SHOWN], _hd)

# %%
_b = [B[f"pred_{k}"] for k in M.FLOWS]
_rall = sim[:2] / np.array([p for _, _, p in FITS])[:, :2]
_least = min((f for f in FITS if f[0].shortest and f[0].spread <= CFG.spread_limit), key=lambda f: sim[1] / f[2][1])
say("""The table shows <<n_shown>> of the <<n_all>> variants of the code. All <<n_all>> give the simulation <<a70:.1f>> to <<b70:.1f>> times the prediction at $Pe_m$ 70 and <<a1421:.1f>> to <<b1421:.1f>> at 1421.

**The fit.** <<N>> digitised points, rms deviation <<c7_rms:.3f>> in $\\ln Pe_L$ (about 12 % in $Pe_L$); $\\theta$ grows as $Pe_m^n$ with n = <<fit_n:.2f>> ± <<fit_n_se:.2f>> (one standard error), and the
long-bed value is $Pe_\\infty$ = <<fit_Pe_inf:.3f>>. The factor $C$ and $n$ are strongly correlated, so only predictions are quoted. The length criterion of Delgado (at least 0.3) is met at $Pe_m$ 70, where it gives <<c6_low:.2f>> or more for porosities 0.33 to 0.414, and missed by far at 1421 (at most <<c6_high:.3f>>).

**At $Pe_m$ 70 no variant explains the gap.** The <<_variants>> variants that keep the shortest measured bed, fit within an rms of <<rms_limit:.2f>> in $\\ln Pe_L$ and assume at most <<spread_limit:.0f>> d of extra spread give the simulation at least <<c8_70_least:.2f>> times the prediction.
The threshold of 1.5 and the limit of <<rms_limit:.2f>> were CHOSEN, the limit with the values known. With $n$ = 0 (rms <<_n0_rms:.3f>>, outside the limit) <<n0_70:.2f>> remain, with 10 d of extra spread and $Pe_0$ = 3 <<spread10_70:.2f>>, and without
the 73.4 d bed, with $Pe_0$ = 3 and $n$ = 0, <<no_short_bed_70:.2f>>. So the answer holds for the variants that describe the measured beds. Two reasons need no model: the length criterion is met at $Pe_m$ 70, and Han et al. found nearly the same
coefficient at all distances for $Pe_m$ < 700 (Delgado, p. 283).

**At 1421 and 5638 the page gives no answer.** Within the limits, <<c8_1421_least:.1f>> to <<c8_1421_greatest:.1f>> times remain at 1421. Over all variants that keep the shortest bed and have at most 5 d of extra spread the range is <<v1421_min:.1f>> to <<v1421_max:.1f>>;
the least belongs to a variant with rms <<rms_least:.3f>>, just outside the limit.

**The four highest flow rates.** The baseline model carried to 16.4 d gives $Pe_L$ <<a:.2f>>, <<b:.2f>>, <<c:.2f>> and <<d:.2f>> where the simulation has <<sa:.2f>>, <<sb:.2f>>, <<sc:.2f>> and <<sd:.2f>>. Of the four
simulated values, <<c9_inside>> lie inside the span of the variants with $Pe_0$ up to 3 and no extra spread, within the 3 % reading error. The evidence is weak: $Pe_0 = 2$ is
the simple rule's own limit, so the model returns to the rule for any bed short against the exchange; with $Pe_0 = 5$ the predictions run from <<p5a:.1f>> to <<p5b:.1f>>, above the simulation; and three of the four
flow rates lie above the highest one that Han et al. measured (13,440).""", n_shown=len(SHOWN), n_all=len(FITS), a70=_rall[:, 0].min(), b70=_rall[:, 0].max(), a1421=_rall[:, 1].min(), b1421=_rall[:, 1].max(),
    rms_limit=CFG.rms_limit, spread_limit=CFG.spread_limit, N=len(Lh), a=_b[3], b=_b[4], c=_b[5], d=_b[6], sa=sim[3], sb=sim[4], sc=sim[5], sd=sim[6], rms_least=_least[1].rms,
    p5a=_by[M.PE0_5][1][3:].min(), p5b=_by[M.PE0_5][1][3:].max())

# %%
_jq, _jm, _jp = B["_jv_pem"], B["_jv_model"], B["_jv_measured"]
_ls = lambda v, f: ", ".join(format(x, f) for x in v)   # noqa: E731
say("""**A test that speaks against it.** The beds of Jacques and Vermeulen were at most <<L:.0f>> d long (Delgado, Table 1: 304.8 to 640 mm, particles of 5.6 to 19.1 mm). At $Pe_m$ <<pem>>, above the flow rates of Han et al. and within five times
the highest of them, their $Pe_L$ is <<meas>>, near the correlation. The fitted model gives <<mod>> at <<L:.0f>> d and more in a shorter bed, which is <<jv_ratio_min:.2f>> to <<jv_ratio_max:.2f>> times too high. The model is carried
outside its measured flow range and to another Schmidt number (<<Sc:.0f>> against 560), as it is for the simulation. So the model overstates the effect of a short bed there, and that it meets the four simulated values does not show that the length is the reason.

Beside this stands what Maier et al. saw: without a wall $D_L$ "reaches an asymptote" after about 3 particle diameters of travel "for all values of Pe" (p. 2075), with the tracer spread through all the liquid at
the start and not as a step at the inlet.""", L=CFG.jv_length, pem=_ls(_jq, ",.0f"), meas=_ls(_jp, ".2f"), mod=_ls(_jm, ".2f"), Sc=CFG.Sc_jv)

# %% [markdown]
# **A fit or the variance?** In this model the variance of the outlet curve gives the long-bed value also in a bed of 16.4 d, because the tail carries the
# held liquid, which a fit of plain dispersion misses.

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
say("""At $Pe_m$ 1421 the fit gives <<pe_fit_limit:.3f>>; the variance of a record of six residence times gives <<record1_1421:.3f>>, against the long-bed value <<fit_Pe_inf:.3f>>. This holds for the model; in a real record noise and drift in the tail weigh heavily in a variance.""")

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
say("""(* outside the measured points of Fig. 7.) At Sc 700 the factor is <<width_300:.2f>>, <<width_1421:.2f>> and <<width_10000:.2f>> at $Pe_m$ 300, 1421 and 10,000. **It needs a long bed.** In the fitted model of R3 at $Pe_m$ 1421, whose long-bed factor is
<<inf:.2f>>, the front (10 to 90 %) is <<front_16.4:.2f>> times as wide as the rule says after 16.4 d, <<front_73.4:.2f>> after 73.4 d, <<front_160:.2f>> after 160 d and <<front_420:.2f>> after 420 d.
The length criterion asks about <<coef:.2f>> $Pe_m$ particle diameters at porosity 0.37: <<crit:.0f>> at 1421 and <<crit_1e4:.0f>> at 10,000.

For a first-order reaction with rate constant times residence time $k\\tau$, the rule gives too little unconverted reactant. The correlation gives more than 5 % more than the rule in beds shorter than about
$L/d = (k\\tau)^2(1/Pe_L - 1/2)/\\ln 1.05$. At $k\\tau = 3$, $Pe_m$ 1421 and Sc 700 this estimate is <<length_estimate:.0f>> d; plain dispersion with closed ends gives <<length_closed:.0f>> d and the model with held liquid <<length_exchange:.0f>> d.
All three lie between <<lo:.0f>> and <<hi:.0f>> d; take the estimate, which is the largest. Use it for $k\\tau \\ge 3$ and beds above the length criterion only.""", inf=np.sqrt(2 / M.HAN_FIT[2]), crit=CHECK["crit11_length_Pem1421"],
    coef=0.3 / M.length_criterion(1.0, 1.0, 0.37), crit_1e4=0.3 / M.length_criterion(1.0, 1e4, 0.37),
    lo=min(B["length_estimate"], B["length_closed"], B["length_exchange"]), hi=max(B["length_estimate"], B["length_closed"], B["length_exchange"]))
assert B["length_estimate"] == max(B["length_estimate"], B["length_closed"], B["length_exchange"])

# %% [markdown]
# ## Validation
#
# **Grid study of the pymrm bed** at $Pe_m$ 1421: the fitted $Pe_L$ and the $Pe_L$ from the variance, with time step and cell size halved together.

# %%
_n, _v, _o, _w = B["_ladders"]
table([[str(n), f"{16.4 / n:.3f}", f"{v:.6f}", f"{w[0]:.6f}" if w else ""] for n, v, w in zip(_n, _v, [[x] for x in _w] + [None])],
      ["cells over 16.4 d", "cell size / d", "fitted $Pe_L$", "$Pe_L$ from the variance, 20 residence times"])
_nodes = max(float(np.abs(m.predict(16.4, qs, n_nodes=1400, shift=15.0) / p - 1).max()) for _, m, p in FITS + CORNER)
B["inversion_change"] = _nodes
_e = M.Exchange(*M.closure(np.array([1421.0]), *M.HAN_FIT))
_tl = np.arange(1, 301) / 100
B["inversion_gap"] = float(np.abs(M.step_response(_e, 16.4, _tl)[0] - M.step_euler(_e, 16.4, 16.4 * _tl)).max())
print(f"self-convergence orders (successive differences) {_o[0]:.3f}, {_o[1]:.3f}; variance {B['c12_order']:.3f}")
print(f"round-off: the same ladder in other units (a companion computation scaled by 1.1) moves the fitted values by less than 1e-5 of the last difference (here {B['c10_roundoff']:.0e})")
print(f"limit of the pymrm ladder against the transform: gap below 1e-5 (here {B['c11_gap']:.1e})")
print(f"variance limit against the closed form 1/Pe_inf = 1/Pe_0 + beta theta: gap below 1e-3 (here {B['c12_variance_gap']:.1e})")
print(f"two inversions of the transform, largest difference in c: below 1e-7 (here {B['inversion_gap']:.0e})")
print(f"twice the nodes in the inversion, all {len(FITS + CORNER)} variants at seven flow rates: relative change of the predicted Pe_L below 1e-6 (here {B['inversion_change']:.0e})")

# %% [markdown]
# - The variance relation holds by construction for an exact solution, so its gap measures the discretisation and the cut-off of the tail.
# - Of the 94 check values, the rows for the fitted parameters, the seven predictions and their ratios come from an inversion of the same transform: they guard the
#   transcription of the model. The rows for the correlations and ratios are a second transcription of the printed equations.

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
    "c7_rms": dict(max=0.14, basis=CH, note=f"rms of ln Pe_L, 37 DIGITISED points; {_set}"),
    "c7_n": dict(min=0.1, max=0.5, basis=CH, note=f"exponent of the exchange time; {_set}"),
    "c8_70": dict(min=1.5, basis=CH, note=f"least over the variants with the 73.4 d bed, rms up to 0.14 and at most 5 d of spread; {_set}"),
    "c10_order_min": dict(min=1.9, max=2.1, basis="theory", note="second order"),
    "c10_order_max": dict(min=1.9, max=2.1, basis="theory", note="second order"),
    "c10_roundoff": dict(max=1e-5, basis="tolerance", note="round-off of the pymrm ladder: a companion computation in other units (factor 1.1) moves the fitted values by less than this fraction of the last difference of the ladder"),
    "c11_gap": dict(max=1e-5, basis="tolerance", note="pymrm limit against the transform"),
    "c12_variance_gap": dict(max=1e-3, basis="tolerance", note="variance of the pymrm curve, 20 residence times"),
    "inversion_change": dict(max=1e-6, basis="tolerance", note="truncation of the numerical inversion: twice the nodes change the predicted Pe_L of every variant at the seven flow rates by less than this relative amount"),
    "inversion_gap": dict(max=1e-7, basis="tolerance", note="two inversions"),
}
EXACT = {"c1_count": (0.2 - B["c1_largest_dev"], 0.004), "c1_gunn_count": None, "c1_rule_count": None, "c2_count": None, "c2_count_026": None,
         "c9_inside": None, "c1_count_corr": None, "c2_count_corr": None}
SKIP = {"rms_n1", "rms_n1over3", "pe_fit_finest", "record2_1421", "record1_68538", "record2_68538", "jump_flow", "jump_D", "c1_gunn_count", "c1_rule_count", "superficial_min", "superficial_max", "c16_at_95", "short_time_count", "short_time_max", "short_time_sim",
        "two_times_70", "two_times_1421", "no_short_bed_1421", "spread10_1421", "width_70", "width_60000", "front_2000", "c16_value_max", "c16_value_min"}
B["curve_max"] = DATA["curve_max"]
for name, x in B.items():
    if name in SKIP or name == "curve_max" or name.startswith("_"):
        continue
    if name in BOUNDS:
        claims.bound(name, x, **BOUNDS[name])
    elif name in EXACT:
        m = EXACT[name]
        claims.exact(name, x, **({} if m is None else dict(margin=m[0], min_margin=m[1])))
    else:
        claims.value(name, x, rtol=1e-3 if name.startswith(("record", "c12", "front", "fit_n_se")) else 1e-5)
for lit, name in (("3.8", "sc300_low_min"), ("5.3", "c3_max"), ("1.4", "sc300_high_min"), ("3.3", "c4_max"), ("330", "sc_fig_round")):
    claims.says(lit, name)   # the numbers typed in the opening

# %%
R_ = M.LENGTH_READINGS
_all = ("correlation", "simulation", "length", "readings", "corners", "front", "pymrm", "transverse", "design")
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
    ("porosity 0.50 in the theory, as its authors plot it", replace(CFG, eps_sim=0.50), ("simulation",)),
    ("variant: flow axis made with the superficial velocity", replace(CFG, axis_eps=0.37), ("simulation",)),
    ("criterion for a bed of 5 d", replace(CFG, crit_L=5.0), ("length",)),
    ("criterion at 1421 for a bed of 160 d", replace(CFG, crit_L_high=160.0), ("length",)),
    ("competing variant: n = 1", replace(CFG, fit=R_[2]), ("length",)),
    ("sensitivity: the variant without the 73.4 d bed, Pe_0 = 3, n = 0 joins the answer", replace(CFG, verdict_readings=M.VERDICT_READINGS + (M.CORNERS[1],), require_shortest=False), ("readings",)),
    ("sensitivity: the variant with 10 d of extra spread, Pe_0 = 3 joins the answer", replace(CFG, verdict_readings=M.VERDICT_READINGS + (M.CORNERS[5],), spread_limit=10.0), ("readings",)),
    ("sensitivity: rms limit 0.15 instead of 0.14", replace(CFG, rms_limit=0.15), ("readings",)),
    ("sensitivity: bed of 60 d instead of 114 d for Jacques and Vermeulen", replace(CFG, jv_length=60.0), ("jv",)),
    ("no held liquid", replace(CFG, held=False), ("length", "readings", "corners", "front")),
    ("a tenth of the exchange time in every reading", replace(CFG, theta_factor=0.1), ("readings",)),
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
# **What the page does not claim.** That a simulation, the rule or a measurement is in error. Why the simulated coefficients are low. That the length of the bed plays no part: the answer at $Pe_m$ 70 holds for the variants that describe
# the measured beds, and at 1421 and 5638 the page gives none. That the wall runs confirm the correlation. That the correlation holds beyond the measured points.

# %% [markdown]
# ## What pymrm adds
#
# To the comparison itself (R1, R2, R4) nothing: those are closed formulas. For the short bed (R3) pymrm solves the bed with held liquid in time from standard operators, which
# checks the numerical inversion of the transform and gives the long tail of the outlet curve; `checks.observed_orders` and `checks.find_roots` do the grid study and the design lengths.
#
# This page adds the size of the difference for the simulation of Augier et al., its test against the measured points, and the test of the bed length with its limits.

# %% [markdown]
# ## Reuse

# %%
say("""- **For a long column of liquid use `axial_peclet(Pe_m, Sc)`** (Delgado's Eqs. 18 and 19), with the Schmidt number at the column's temperature. The dispersion coefficient is $D_L = u d/Pe_L$ with $u$ the interstitial velocity, as in $Pe_m$.
  It is for random, well-packed spheres, and it raises an error outside the points measured at nearby Schmidt numbers; above Sc 1930 no points were measured and it refuses.
- **A bed is long** when $(L/d)(1/Pe_m)((1-\\varepsilon)/\\varepsilon)^2 \\ge 0.3$, that is, at porosity 0.37, for $L/d$ of at least about <<coef:.2f>> $Pe_m$. For a bed shorter than that **`fitted_axial_peclet(L_over_d, Pe_m)`** gives what a fit of plain dispersion would report.
  It holds for beds like those of Han et al. (Sc near 560, 73 to 420 particle diameters), has no Schmidt number in it and refuses beds above 420 d. Between 420 d and the criterion the page has no tested value: a bed of 600 d at $Pe_m$ 8,000 and porosity 0.40 gives
  <<example:.2f>> against 0.3, and if its dispersion grows with length as Han et al. found, the correlation overstates its spreading.
- **Do not carry a coefficient from a simulation without wall into a column model** before the cause of the gap is known. Compare it with the correlation at the same $Pe_m$ and $Sc$ first.
- **Check which velocity is in a Peclet number.** With the superficial one the comparison shifts by the porosity.
- **Related pages:** `A2.5` (dispersion of a gas), `A2.6` (Gunn's equation), `A2.1` (end conditions), `A2.3` (a tube before its long-time regime), `D1.8`, and `J1.10`
  (the same exchange model as plate height in chromatography).""", coef=0.3 / M.length_criterion(1.0, 1.0, 0.37), example=M.length_criterion(600.0, 8000.0, 0.40))

# %%
# another case: a salt solution in water at Sc 560, porosity 0.40, superficial velocity 1 mm/s, 0.5 mm spheres
_u, _d, _Dm = 1e-3 / 0.40, 0.5e-3, 0.893e-6 / 560
_pm = _u * _d / _Dm
B["reuse_long"], B["reuse_short"] = float(M.axial_peclet(_pm, 560.0)), M.fitted_axial_peclet(100.0, _pm)
print(f"Pe_m = {_pm:.0f}: long column Pe_L = {B['reuse_long']:.3f}, D_L = {_u * _d / B['reuse_long']:.2e} m2/s; "
      f"fit in a bed of 100 d: Pe_L = {B['reuse_short']:.3f}; simple rule: {M.simple_rule(_pm):.3f}")
for f, a in ((M.axial_peclet, (6e4, 57.0)), (M.axial_peclet, (-5.0, 700.0)), (M.axial_peclet, (500.0, 1.0)), (M.axial_peclet, (500.0, 3000.0)),
             (M.fitted_axial_peclet, (16.4, 1421.0)), (M.fitted_axial_peclet, (73.4, 1e4))):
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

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
# title: "Roibu et al. (2018): photon flux by actinometry in a flow microreactor, and what a flat flux does not fix"
# description: "The photon flux in a round microchannel from printed actinometer data: one fitted optical path, and the chords of the circle with a fitted mean length, fit the same table equally well and differ by 5 % in flux; a design rule for the experiment, and the channel cross-section resolved with pymrm."
# categories: [sec:J, struct:S2, struct:S6, tier:T2, data:tier2]
# date: 2026-12-23
# ---
#
# # Roibu et al. (2018): photon flux by actinometry in a flow microreactor, and what a flat flux does not fix
#
# **Catalog ID:** `J6.9` · **Structures:** `S2`, `S6` · **Tier:** T2
#
# A photochemical reactor is designed on the light that its liquid receives. An actinometer, a solution of known
# quantum yield, shows only how much light the liquid absorbs; for the received light (the photon flux) one must
# also know how far the rays travel through the liquid. Roibu et al. (2018) measured at six concentrations in a
# round glass channel and chose the one path length for which the six fluxes agree best. **That agreement does
# not prove the flux: when every ray keeps its own length across the circle and only the mean length is fitted,
# the same printed table fits as well and the flux is 5.0 % higher.** One run that absorbs nearly all the light,
# at an absorbance of 3.2 or more across the channel diameter and a conversion of 28 % or less, would bring the
# two fluxes within about 2 %.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.2"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J6.9-roibu-actinometry-photon-flux"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div and newton for the channel cross-section, and
# checks.check_jacobian, checks.observed_orders, checks.find_roots. numpy and scipy: light models, fits, statistics.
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
# The actinometer is a diarylethene whose coloured closed form absorbs between 480 and 620 nm and opens under
# green light. The solution runs through a serpentine channel of 0.1 cm diameter under a board of green LEDs, and
# a flow cell behind the reactor measures what is left of the closed form. The conversion depends on the photon
# flux $I_0$ and on the optical path $l$, because part of the light passes through. The path is not
# known in advance: the channel is round and the LEDs are not a parallel beam.
#
# **What the paper already says.** The path of a ray depends on where it enters the circle, from the full
# diameter at the centre to zero at the side; the paper describes this and then takes the average, $A/d$ (p. 5,
# Fig. 3a, Eq. 8), a procedure it takes from Russo et al. (its reference 25, caption of Fig. 3). A wrong average path makes the flux depend on concentration; the paper reads the right path from the
# absence of a trend, gives the direction of the error, and notes that the error is smallest at high
# concentration (p. 8). By the two criteria of its supplement, taken from Aillet et al. (2015), the channel is not mixed by
# diffusion, but no effect was observed; the supplement cites the same authors for the finding that with one absorbing
# species the outlet conversion is not affected (SI p. 13).
#
# **What the page adds.** The size of the change in the flux when the spread of the chords is kept, at an equally flat
# trend; a confidence interval for the path; the absorbance above which the two fitted light models, one path and
# chords, give the same flux from one run within about 2 %; and the size of the effect of laminar flow and slow diffusion.

# %% [markdown]
# ## The published model
#
# Page numbers are those of the article; "SI" is its supplement. Absorbances are decadic unless the
# text says Napierian (2.303 times the decadic one).
#
# In a mixed channel in plug flow, with residence time $t$ (Eq. 4, p. 5):
#
# $$\frac{dc}{dt} = -\phi\,\frac{I_0}{V}\left(1 - 10^{-\varepsilon c\,l}\right)$$
#
# The exact solution is a straight line in $t$ (Eq. 6, p. 5; Eq. 11, p. 6, with averages over the LED spectrum):
#
# $$S = \log\left(10^{\varepsilon_{avg}c(0)l}-1\right) - \log\left(10^{\varepsilon_{avg}c(t)l}-1\right)
#   = \varepsilon_{avg}\,l\,\phi_{avg}\,\frac{I_0}{V}\,t$$
#
# The paper calls the flux from this line the analytical estimation. Its numerical column integrates over the
# spectrum (Eq. 10, p. 6), with energy weights $g_\lambda$ (Eq. 9) and $\log\phi = -2.67 + 526/\lambda$ (Eq. 7, p. 5).
#
# | symbol | meaning | in `model.py` |
# |---|---|---|
# | $c$, $t$ | closed form (M), residence time (s) | `c0`, `y`, `times` |
# | $I_0$ | received photon flux (Einstein/s; the page prints it in 1e-8) | `I` |
# | $\varepsilon_{avg}$, $\phi_{avg}$ | averages over the spectrum | `Config.eps`, `Config.phi` |
# | $l$ | optical path, $\pi d/4$ = 0.0785 cm for the average chord (Eq. 8) | `path`, `Config.mu0` |
# | $V$, $d$ | channel volume and diameter | `Config.volume`, `Config.d` |
#
# **Light models (CHOSEN by the page, except the first).** Each replaces the absorbed fraction in Eq. 4.
#
# - **One path** (the paper): $f = 1-10^{-\varepsilon c l}$.
# - **Chords**: a parallel beam, uniform over the width, in which every ray keeps its own chord. With the Napierian
#   absorbance $a$ on the diameter,
#   $f = \int_0^{\pi/2}\cos q\,\left(1-e^{-a\cos q}\right)dq = \frac{\pi}{2}\left[I_1(a)-L_1(a)\right]$
#   (modified Bessel and Struve functions). A beam tilted along the channel axis makes all chords longer by one factor, so
#   the mean path is one free number, as in the paper. A tilt within the cross-section leaves the chords of a circle as they are.
# - **Chords, normal beam**: the same with the mean path $\pi d/4$. Nothing is fitted but the flux.
# - Others, to see what the table allows: light with radiance $\cos^m\theta$, gamma distributed and exponential
#   paths, and chords with some transmitted light sent back.
#
# These hold for a straight cylinder, uniform irradiance over its width, no scattering, and no loss by
# reflection near grazing incidence. Refraction at the wall then does not change the distribution of the chords, because
# glass has a higher index than hexane; with a wall of lower index the short chords are missing.
#
# **The resolved channel (CHOSEN).** A straight channel in laminar flow, $r$ in units of $R$, $t = z/U$, $C = c/c(0)$:
#
# $$2(1-r^2)\frac{\partial C}{\partial t} = \frac{D}{R^2}\nabla^2 C - K q,\qquad
#   q = \frac{\pi}{2}\,\alpha\,C\,\exp\left(-\alpha\int_{entry}^{y} C\,dy'\right),\qquad K = \frac{\phi I_0}{V c(0)}$$
#
# with $\alpha$ the Napierian absorbance on the radius and no flux through the wall. The outlet is the
# velocity-weighted mean. At infinite $D$ this is Eq. 4 with chords.

# %% [markdown]
# ## Parameters and assumptions
#
# | quantity | value | source |
# |---|---|---|
# | channel diameter, length | 0.1 cm, 69.95 cm | p. 9 |
# | concentrations, fluxes, standard deviations | Tables 2 and 3 | pp. 6, 9 |
# | flow rates, on-line runs | 10, 8, 5, 4, 3, 1.5, 1 ml/min | range printed (p. 4), the values between read from the markers of Fig. 2d |
# | flow rates, off-line run | 1, 0.5, 0.3, 0.16, 0.1 ml/min | range printed (p. 7), the values between read from Fig. 4c |
# | $\varepsilon_{avg}$ | 8765 M⁻¹ cm⁻¹ | not printed; CHOSEN, the middle of the window that the printed products allow |
# | $\phi_{avg}$ | 0.0209 mol/Einstein | not printed; Eq. 7 with the DIGITISED spectrum. It cancels from every flux |
# | diffusivity $D$ | 1e-5 cm²/s | "assumed" (SI p. 12); scanned from 5e-6 to 5e-5 |
# | conditions of the resolved channel | mean path 0.0847 cm, 8.23e-8 Einstein/s | CHOSEN, the fit with chords |
# | the same for the 8.1 mA run | 2.27e-7 Einstein/s, 3e-4 M | CHOSEN: the printed flux (exponent corrected) read with chords |
#
# **The fit (CHOSEN).** The paper does not print the norm behind its "minimum difference" (p. 8). The page rebuilds the outlet
# concentrations of each run from its flux in Table 2, reads them with a light model $f$ as the slope through the origin of
# $\int dc/f(c)$ against $t$, and minimises $Q = \sum n(\ln I - \overline{\ln I})^2/s^2$. Here $n$ is the number of
# replicates (4 or 1) and $s$ the pooled relative standard deviation (9 degrees of freedom). A fit is accepted when $Q$ per degree
# of freedom is below its 95 % limit; the interval of the path holds all values with $Q - Q_{min}$ below $F_{0.95}(1,9)$.
#
# **What the data can fix (identity).** The table holds $\varepsilon_{avg}$ and $l$ only as a product, and $c$ comes from an
# absorbance, $c = A/(\varepsilon_{562}\,l_{cell})$. So the fitted path stands for the paper's own absorbance per cm: it scales with
# the path of the flow cell, and an error of $\varepsilon_{562}$ goes into the flux and not into the path.

# %%
C0 = M.Config()
_t23 = load_data("roibu-2018-tables-2-3.csv", page=PAGE)
_col = lambda k: _t23[k].to_numpy(float)   # noqa: E731
_rep = np.flatnonzero(_col("replicates") == 4)
_si1 = load_data("roibu-2018-si-figs2-s3.csv", page=PAGE)
_si2 = load_data("roibu-2018-si-figs7c-s8.csv", page=PAGE)
_fig = lambda n: load_data(f"roibu-2018-{n}.csv", page=PAGE).to_numpy(float)   # noqa: E731
_pick = lambda d, k: d[d.figure == k].iloc[:, 1:].to_numpy(float)   # noqa: E731
_chk = load_data("check_values.csv", page=PAGE)
DATA = dict(
    c0=_col("c0_1e-4M") * 1e-4, A2=_col("eps_c_l_0.0785"), I2=_col("I0_analytical_l0.0785"),
    I2n=_col("I0_numerical_l0.0785"), I3=_col("I0_analytical_l0.0882"), I3n=_col("I0_numerical_l0.0889"),
    sd=_col("sd")[_rep], rep=_rep, n=_col("replicates"), spectrum=_fig("fig2b")[:, :3], fig2d=_fig("fig2d"),
    fig4c=_fig("fig4c"), fig4d=_fig("fig4d"), fig5=_fig("fig5"), s2=_pick(_si1, "S2"), s3=_pick(_si1, "S3"),
    S7c=_pick(_si2, "S7c"), S8=_pick(_si2, "S8"), check=_chk.set_index("name")["value"].to_dict())

# %% [markdown]
# ## The data
#
# The headline rests on printed numbers, the analytical column of Table 2. Everything read from a figure is labelled DIGITISED.
#
# | source | what the page does with it |
# |---|---|
# | Table 2 (p. 6), analytical | the fits; three rows are means of 4 replicates, three carry no replicate mark and are taken as single runs |
# | Table 2, numerical | the same fits with the DIGITISED spectrum of Fig. 2b |
# | Table 3 (p. 9) | the same runs evaluated at a longer path: checks the transcription |
# | Fig. 2d, DIGITISED (14 of 42 markers) | conversions of the same runs: checks the rebuilt outlets |
# | Figs. 4a, 4b | the same runs again, not used |
# | Fig. 4c, 4d, DIGITISED | the 330 s run and the 8.1 mA run |
# | Fig. 5, DIGITISED | the numerical column again; only its 0.1 cm series is in no table |
# | SI Figs. S7c and S8, DIGITISED | flux of each single residence time in two runs: refit with the real scatter |
# | SI Figs. S2 and S3, DIGITISED | calibration of the flow cell |

# %%
print(cite_data(load_meta("roibu-2018-tables-2-3.csv", page=PAGE)))
print("c (1e-4 M)   I0, 0.0785 cm: analytical, numerical   I0, 0.0882 / 0.0889 cm   replicates   (1e-8 Einstein/s)")
for r_ in _t23.itertuples(index=False):
    print(f"  {r_[0]:6.2f}            {r_[2]:.2f}        {r_[4]:.2f}              {r_[6]:.2f} / {r_[8]:.2f}            {r_[10]:d}")

# %% [markdown]
# ## PyMRM implementation
#
# The light models, the fits and the statistics are NumPy and SciPy, and the headline needs no pymrm. pymrm builds the
# channel cross-section (`Channel` in `model.py`):
#
# - **`construct_grad` and `construct_div`** on a half disk, cells in $(r,\theta)$ with $\theta$ from the direction of the light:
#   `nu=1` in $r$, `nu=0` in $\theta$ with the factor $1/r^2$. The boundary dictionaries are $\partial C/\partial n = 0$ at
#   the wall and on the symmetry line. The operators are assembled once per grid.
# - **The light** couples all cells along a ray. A matrix holds the exact length of each ray in every upstream cell (own code); the
#   Jacobian is dense and analytic, because the stencil of `NumJac` does not apply.
# - **`newton`** solves the two stages of an L-stable second-order Runge-Kutta step, two steps between outlets.
# - **`checks`**: `check_jacobian`, `observed_orders`, and `find_roots` for every crossing on the page.
#
# Results are extrapolated from grids of 12 x 12 and 24 x 24 cells. Every row of the check table must agree within
# its tolerance before the first result.

# %%
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, DATA, (name,)))
    TIMES[name] = time.time() - _s
_s = time.time()
CV = M.check_rows(C0, DATA, B)
TIMES["check rows"] = time.time() - _s
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(CV, page=PAGE)
print(f"{len(CHECK)} of {len(_chk)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_chk.name, _chk.rtol)):.2f})")
assert B["c1_inside"] == 6 and 1.6 <= B["c11_order"] <= 2.1, "stop rule"
D0 = M.claim_values(B)
s1, ch = B["single"], B["chords"]

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**An actinometer, a solution of known quantum yield, measures the light that the liquid in a photoreactor absorbs; to get the light "
    "it receives one also needs the path of the light through the liquid, and Roibu et al. choose the one path that makes the flux "
    "equal at all their concentrations. Equal fluxes do not prove that flux. In their round channel every ray has its own length; with "
    "that spread kept and the mean length fitted, the same printed table fits as well and the flux is <<g:.1f>> % higher. The table cannot "
    "choose between the two models, because over its absorbances (<<a1:.2f>> to <<a2:.2f>> across the channel diameter) they predict the same "
    "conversions within the scatter of the replicates. For one run at an absorbance of <<A:.1f>> or more and a conversion of <<xr:.0f>> % or less (<<t0:.0f>> to <<t1:.0f>> s with the light of their table), "
    "the fluxes from the two fitted models differ by about <<gl:g>> % or less.**",
    g=D0["c3_gain_pct"], A=B["A_run"], xr=100 * B["X_long_last"], a1=B["A_d_lo"], a2=B["A_d_hi"], t0=C0.times_long[0], t1=C0.times_long[-1], gl=100 * C0.gap_level)

# %% [markdown]
# ### The path of the analytical estimation recovered, with its interval

# %%
_nm = B["norms"]
say("One path fitted to the analytical column gives **<<l:.4f>> cm and <<I:.3f>>e-8 Einstein/s** (the paper: 0.0882 cm, p. 8, and the six fluxes of Table 3). "
    "Eight readings of the unprinted norm, on the paper's own grid of 0.0001 cm, give <<a:.4f>> to <<b:.4f>> cm. "
    "The 95 % interval of the path, which the paper does not give, is **<<lo:.4f>> to <<hi:.4f>> cm** (half width <<w:.1f>> % of the path), and the flux at its ends "
    "is <<f1:.2f>> and <<f2:.2f>>. It holds the 0.0889 cm of the numerical column and excludes the two paths known in advance: "
    "0.0785 cm (p = <<p1:.4f>>) and 0.1 cm (p = <<p2:.4f>>); the first would stay excluded up to a replicate scatter <<fs:.1f>> times larger. The path stands for the paper's own absorbance per cm. All 64 rounding corners of the six printed fluxes keep the path "
    "between <<c1:.4f>> and <<c2:.4f>> cm.",
    l=s1.p, I=s1.I, a=min(_nm.values()), b=max(_nm.values()), lo=B["single_interval"][0], hi=B["single_interval"][1], w=100 * B["c5_half"],
    f1=B["single_flux_ends"][0], f2=B["single_flux_ends"][1], p1=B["fixed"][0.0785][2], p2=B["fixed"][0.1][2],
    c1=B["corner_path"][0], c2=B["corner_path"][1], fs=np.sqrt((B["fixed"][0.0785][0] - s1.Q) / B["F1"]))
print("reading of 'minimum difference'      analytical (print 0.0882)   numerical, DIGITISED spectrum (print 0.0889)")
for k in _nm:
    print(f"  {k:<36} {_nm[k]:.4f}                      {B['norms_n'][k]:.4f}")

# %% [markdown]
# ### The same table with the chords of the circle

# %%
_q = lambda r: f"{r.Q / r.dof:.2f}"   # noqa: E731
_rows = [("one path (paper)", "path", s1.p, s1), ("chords", "mean path", ch.p, ch),
         ("$\\cos^m$ light", "m = " + format(B["cosm"].p, ".2f"), B["cosm_path"], B["cosm"]),
         ("**chords, normal beam**", "**nothing**", C0.mu0, B["normal"]),
         ("one path, $\\pi d/4$", "nothing", 0.0785, M.Fit(0.0785, *B["fixed"][0.0785][:2], 0)),
         ("one path, $d$", "nothing", 0.1, M.Fit(0.1, *B["fixed"][0.1][:2], 0)),
         ("diffuse light", "nothing", 0.1, M.Fit(0.1, *B["iso"], 0)),
         ("gamma law, variance of the chords", "mean path", B["gamma_same"].p, B["gamma_same"]),
         ("gamma law, mean $\\pi d/4$", "variance", C0.mu0, B["gamma_mu"]),
         ("exponential law", "mean path", B["exponential"].p, B["exponential"])]
_txt = "| light model | fitted besides the flux | mean path (cm) | flux (1e-8 Einstein/s) | against the paper's model | Q per degree of freedom | 95 % limit |\n|---|---|---|---|---|---|---|\n"
for nm_, what, p_, r_ in _rows:
    _txt += f"| {nm_} | {what} | {p_:.4f} | {r_.I:.3f} | {100 * (r_.I / s1.I - 1):+.1f} % | {_q(r_)} | {M.limit(r_.dof):.2f} |\n"
display(Markdown(_txt))
say("With chords and no fitted path the flux is <<n:.1f>> % higher than the paper's. The scatter alone does not reject that fit (p = <<p:.2f>>), but a "
    "fitted path is preferred over it (p = <<q:.4f>>).", n=D0["normal_gain_pct"], p=D0["normal_p"], q=B["c6_p"])
say("**5 % is the gap between one path and the chords, both fitted.** The ratio of the two fluxes is <<r:.4f>>. It is <<u:.4f>> with equal weights and <<a:.4f>> to <<b:.4f>> when each row in turn is left "
    "out; over the 64 rounding corners it runs from <<c:.4f>> to <<d:.4f>>. Between <<e1:.2f>> and <<e2:.2f>> × 10⁻⁴ M the two fitted models differ by at most <<g:.2f>> % in absorbed light, and one replicate scatters by <<s:.1f>> %, "
    "so these runs do not tell them apart. The numerical column with the DIGITISED spectrum gives the same verdict: <<np:.4f>> cm (print 0.0889) and a ratio of <<nr:.4f>>; "
    "there the chords with a normal beam give <<ng:.1f>> % more than one fitted path (p = <<n5:.2f>> on their own). "
    "The preference for the chords comes from the geometry and not from the fit: \"the distance travelled by each ray depends on its entry "
    "point relative to the center of the circle\" (p. 5, Fig. 3a), and one average path gives the light absorbed over the chords only in the limits of small absorbance and of complete absorption.",
    r=B["c3_ratio"], u=B["c3_unweighted"], a=B["c3_drop"].min(), b=B["c3_drop"].max(), c=B["corner_ratio"][0], d=B["corner_ratio"][1],
    e1=DATA["c0"][0] * 1e4, e2=DATA["c0"][-1] * 1e4, g=np.ceil(B["c4_gap"] * 100) / 100, s=100 * B["s_rel"], np=B["n_single"].p, nr=B["c7_ratio"],
    ng=100 * (B["n_normal"][1] / B["n_single"].I - 1), n5=B["n_normal"][3])
say("**The table alone gives no upper limit.** Path laws with a longer tail fit as well and give much more flux: <<gm:+.0f>> % for a gamma law with mean $\\pi d/4$ and "
    "<<ex:+.0f>> % for exponential paths. They are not models of this channel; they show that the path law has to come from the geometry. The variance does not fix the shift "
    "either: a gamma law with the variance of the chords gives <<gs:+.1f>> %.",
    gm=100 * (B["gamma_mu"].I / s1.I - 1), ex=100 * (B["exponential"].I / s1.I - 1), gs=100 * (B["gamma_same"].I / s1.I - 1))
say("**Is 5 % much?** It is more than the standard deviation of the replicates (1.2 to 1.9 % in Table 2) and than the 1.6 % by which the paper's analytical estimation is low at a fixed path (p. 9). "
    "With the path refitted, the spread of the absorption coefficient over the LED spectrum moves the flux by <<sp:.1f>> % and the spread of the chords by <<g:.1f>> %. "
    "It is not more than the differences between single residence times: from 1 to 10 ml/min the flux rises by <<r7:.1f>> % in one run (SI Fig. S7c; SI p. 7 prints 5.4 %), and from 1 to 8 ml/min it falls by "
    "<<r8:.1f>> % in another (SI Fig. S8, DIGITISED). With these patterns put into the runs, and with the slope taken through the origin or with an intercept, the ratio stays between <<pa:.4f>> and <<pb:.4f>>. "
    "The slope itself does depend on the choice: <<i1:.3f>> and <<i2:.3f>> for S7c, <<i3:.3f>> and <<i4:.3f>> for S8 (origin, intercept).",
    sp=100 * (B["n_single"].I / s1.I - 1), g=D0["c3_gain_pct"], r7=D0["rise_s7c_pct"], r8=-D0["fall_s8_pct"], pa=B["pattern_ratios"].min(), pb=B["pattern_ratios"].max(),
    i1=B["rows"][0][4], i2=B["rows"][1][4], i3=B["rows"][2][4], i4=B["rows"][3][4])

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.1))
c4 = DATA["c0"] * 1e4
y0 = M.outlets_eq11(C0, DATA["c0"], DATA["I2"])
_err = np.full(6, np.nan)
_err[_rep] = DATA["sd"] / DATA["I2"][_rep]
_series = [("one path 0.0785 cm (Table 2)", M.law(C0, "single", 0.0785), "0.55", "s"), ("one path, fitted (paper)", M.law(C0, "single", s1.p), "C0", "o"),
           ("chords, fitted", M.law(C0, "chords", ch.p), "C1", "^"), ("chords, normal beam, no fitted path", M.law(C0, "chords", C0.mu0), "C2", "v")]
for lab, f, col, mk in _series:
    I_ = M.fluxes(C0, f, DATA["c0"], y0)
    ax[0].errorbar(c4, I_, yerr=I_ * _err, fmt=mk, color=col, capsize=3, ms=5, label=lab)
    ax[0].axhline(M.score(I_, DATA["n"], 1.0)[1], color=col, lw=0.8, alpha=0.6)
ax[0].plot(c4, DATA["I3"], "x", color="k", ms=6, label="Table 3 as printed (0.0882 cm)")
ax[0].set(xlabel="concentration (1e-4 M)", ylabel="photon flux (1e-8 Einstein/s)", ylim=(7.4, 9.75), title="One table, four readings")
ax[0].legend(fontsize=8, loc="upper right")
_p = np.linspace(0.072, 0.102, 121)
_n, _s2 = DATA["n"], M.pooled_variance(DATA)
for lab, nm_, col in (("one path", "single", "C0"), ("chords", "chords", "C1")):
    ax[1].plot(_p, [M.score(M.fluxes(C0, M.law(C0, nm_, p_), DATA["c0"], y0), _n, _s2)[0] for p_ in _p], color=col, label=lab)
    _r = B[nm_]
    ax[1].hlines(_r.Q + B["F1"], *B[nm_ + "_interval"], color=col, ls="--", lw=1)
for x_, t_ in ((0.0785, "$\\pi d/4$"), (0.1, "$d$")):
    ax[1].axvline(x_, color="0.6", lw=0.8)
    ax[1].text(x_ + 0.0004, 38, t_, fontsize=9)
ax[1].set(xlabel="mean path (cm)", ylabel="Q", ylim=(0, 41), title="Scatter Q and 95 % intervals of the path (dashed)")
ax[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### What the longer path can mean

# %%
_c = B["cal"]
_se = lambda need: [abs(need - k_) / s_ for k_, s_ in _c.values()]   # noqa: E731
say("The fitted path is <<x1:.1f>> % longer than $\\pi d/4$ with one path and <<x2:.1f>> % longer with chords. The paper reads the excess as rays \"slightly deviating from fully collimated light\" (p. 8). "
    "About a third of it (<<sh:.0f>> %) is the spread of the chords. With 0.0785 cm as one path the flux at the lowest concentration is <<d1:.2f>> % higher than at the highest; with chords of the same mean it is <<d2:.2f>> % higher. "
    "A fitted longer path is still preferred when no light returns to the liquid (p = <<p1:.4f>>), and no longer when 4 % of the transmitted light does (p = <<p2:.2f>>; <<p3:.2f>> against a path refitted with the same return). "
    "The preference is lost at a return of <<fr:.1f>> %, or if the replicate scatter were <<fs:.2f>> times larger.",
    x1=D0["excess_single_pct"], x2=D0["excess_chords_pct"], sh=100 * (1 - B["excess_chords"] / B["excess_single"]), d1=100 * B["c6_drop_single"], d2=100 * B["c6_drop_chords"],
    p1=B["c6_p"], p2=B["c6_p_return"], p3=B["c6_p_return_nested"], fr=100 * B["c6_flip_return"], fs=B["c6_flip_scatter"])
say("Three candidates for the rest, which the table cannot tell apart:\n\n"
    "| candidate, all with chords | what it takes | flux (1e-8 Einstein/s) | Q per degree of freedom |\n|---|---|---|---|\n"
    "| a beam tilted along the channel | one tilt of <<ti:.0f>>° in the liquid, which is <<ta:.0f>>° in air (hexane, index <<nh:g>>, CHOSEN: a handbook value, not from the paper) | <<i1:.3f>> | <<q1:.2f>> |\n"
    "| light returned at a glass-air face | 3.6 % of the transmitted light, a CHOSEN value for normal incidence on glass; the paper prints no reflectance | <<i2:.3f>> | <<q2:.2f>> |\n"
    "| a flow cell that reads low at high absorbance | <<k:.1f>> % at the highest concentration | <<i3:.3f>> | <<q3:.2f>> |\n\n"
    "The calibration of the flow cell (SI Fig. S3, DIGITISED, nine points) bends by <<k0:.1f>> ± <<s0:.1f>> % at that concentration, or <<k1:.1f>> ± <<s1:.1f>> % with a free zero. "
    "Over these two fits and the same two without the last point, the <<k:.1f>> % lies <<a:.1f>> to <<b:.1f>> standard errors away. With one path at $\\pi d/4$ the cell would have to read <<ks:.1f>> % low, "
    "which lies <<c:.1f>> to <<d:.1f>> standard errors away.",
    ta=B["tilt_air"], nh=C0.n_hexane, ti=B["tilt"], i1=ch.I, q1=B["q_chords"], i2=B["return_036"].I, q2=B["return_036"].Q / 5, k=D0["cell_chords_pct"], i3=B["cell_chords"].I, q3=B["cell_chords"].Q / 4,
    k0=100 * _c[False, False][0], s0=100 * _c[False, False][1], k1=100 * _c[True, False][0], s1=100 * _c[True, False][1],
    a=min(_se(B["cell_chords"].p)), b=max(_se(B["cell_chords"].p)), ks=D0["cell_single_pct"], c=min(_se(B["cell_single"].p)), d=max(_se(B["cell_single"].p)))
_half = np.degrees(np.arccos(0.5 ** (1 / B["cosm"].p)))   # half intensity of the cos^m law, in the liquid
say("The LEDs have a viewing angle of 30° (p. 9), the angle θ of Fig. 3b, so 15° to either side. A tilt of 15° in air makes the chords only "
    "<<e:.1f>> % longer, against the <<x:.1f>> % of the fitted path, so the printed angle alone does not give the tilt that the fit needs. "
    "The $\\cos^m$ light of the table above is a broad pattern too: m = <<m:.2f>> in the liquid means half intensity at <<h:.0f>>° in air.",
    e=100 * (1 / np.cos(np.arcsin(np.sin(np.radians(15.0)) / C0.n_hexane)) - 1), x=D0["excess_chords_pct"], m=B["cosm"].p,
    h=np.degrees(np.arcsin(C0.n_hexane * np.sin(np.radians(_half)))))

# %% [markdown]
# ### A design rule for the experiment
#
# The paper notes that the error of a wrong path shrinks at high concentration, and vanishes at complete absorption (p. 8). Here is what that is worth
# for the two fitted models: runs are made with chords and read with one path.

# %%
_A = np.linspace(0.3, 20, 90)
_g = np.array([100 * B["gap"](a) for a in _A])
_gl = np.array([100 * B["gap"](a, C0.times_long) for a in _A])
_fine = np.linspace(1.0, 20, 60)
assert np.all(np.diff([B["gap"](a) for a in _fine]) < 0) and np.all(np.diff([B["gap"](a, C0.times_long) for a in _fine]) < 0)
_mM = np.array([1.5, 2.0, 2.5, 3.22, 4.0, 5.0, 6.7, 10.0, 20.0])
_add = [B["added"](m) for m in _mM]
say("**One run.** The flux of one run differs between the two fitted models by 3, 2 and 1 % at absorbances of <<a3:.2f>>, <<a2:.2f>> and <<a1:.2f>> over the diameter, and by less beyond (computed up to 20), for residence times of 3 to 33 s. "
    "The highest absorbance used in the paper is <<am:.2f>> over the diameter, where the difference is <<g0:.1f>> %. "
    "So: **measure one run at an absorbance of at least <<A:.1f>> over the diameter, with residence times of 33 to 330 s**, where the conversion reaches <<x3:.0f>> %. "
    "These times belong to the light of Table 2. With another light source keep the conversion and not the times: a brighter one needs shorter times. "
    "At 3 to 33 s an absorbance of <<a2:.2f>> is enough for the same gap, but the conversion is then at most <<x:.1f>> %. "
    "In concentration the rule is <<mM:.2f>> mM, which contains the CHOSEN $\\varepsilon_{avg}$.",
    a3=B["A_levels"][0.03], a2=B["A_level"], a1=B["A_levels"][0.01], am=B["A_d_hi"], g0=100 * B["gap"](B["A_d_hi"]), A=B["A_run"],
    x3=100 * B["X_long_last"], x=100 * B["X_short_last"], mM=B["c8_mM"])
print("added seventh concentration, 4 replicates, noise-free data made with chords; one path refitted to all seven")
print("  mM    abs./diam.  gap at old fit   miss after refit   rise of Q (limit %.2f)   flux of this run read with one path / chords" % B["F1"])
for m_, r_ in zip(_mM, _add):
    print(f"  {m_:5.2f}  {m_ * C0.eps * C0.d * 1e-3:6.2f}      {100 * r_['held']:5.2f} %          {100 * r_['miss']:5.2f} %             {r_['dQ']:5.2f}                     {r_['alone']:.3f} / {ch.I:.3f}")
_t, _s = B["fits"][1], B["fits"][0]
_X33 = lambda mM: 1 - np.ravel(M.march(C0, M.law(C0, "chords", _t.p), mM * 1e-3, _t.I))[-1] / (mM * 1e-3)   # noqa: E731
_Xt = 1 - M.outlets_eq11(C0, DATA["c0"], DATA["I2"])[:, -1] / DATA["c0"]
say("**The trend is the weaker tool.** At 3.22 mM the two models, held at their old fits, differ by <<h:.1f>> %, but a user refits the path after adding the run, and then one path misses it by only <<m:.2f>> %: Q rises by <<q:.2f>>, short of "
    "the <<F:.2f>> that would reject one path. An even chance (<<pe:.0f>> %) needs <<c5:.2f>> mM and 80 % power needs <<c8:.1f>> mM. "
    "Both assume the scatter of Table 2, measured at conversions of <<lo:.0f>> to <<hi:.0f>> % at 33 s; at these two concentrations the conversion is <<x5:.1f>> and <<x8:.1f>> %, so the power of a real run is probably lower.",
    h=100 * _add[3]["held"], m=100 * _add[3]["miss"], q=B["dQ"], F=B["F1"], pe=100 * B["power_even"], c5=B["mM_even"], c8=B["mM_80"],
    lo=100 * _Xt.min(), hi=100 * _Xt.max(), x5=100 * _X33(B["mM_even"]), x8=100 * _X33(B["mM_80"]))
# cost of the run: an error in the samples, for the short and the long residence times
_as = float(np.ceil(B["A_level"] * 10) / 10)
_e3 = {}
for _k, _A_, _tt in (("short", B["A_level"], C0.times), ("long", B["A_run"], C0.times_long)):
    _rand, _syst, _, _ = M.noise_cost(C0, B["fits"], _A_, _tt, 3 * C0.noise)
    _e3[_k] = np.hypot(_rand, _syst)
_X3s = M.noise_cost(C0, B["fits"], B["A_d_lo"], C0.times)[2]   # conversion after 3 s at the lowest concentration
say("**Use the long residence times.** At 3 to 33 s and an absorbance of <<as:.1f>> over the diameter the conversion is only <<x0:.1f>> to <<x:.1f>> %. "
    "The supplement gives a detection noise of 8 % of the change of absorbance after 3 s at 3 × 10⁻⁴ M (SI p. 7), which is about <<p:.1f>> % of the absorbance. "
    "An error of <<er:.1f>> % of $c(0)$ at each outlet (random, independent) moves the flux by <<n1:.1f>> %, and the same error in the inlet sample alone "
    "(it enters every difference $c(0)-c(t)$) by <<n2:.1f>> %, both more than the <<gl:g>> % that the run should settle. "
    "At 33 to 330 s and an absorbance of <<A:.1f>> over the diameter the conversion reaches <<x3:.0f>> % and the same errors give <<n3:.1f>> and <<n4:.1f>> %. "
    "The paper analysed its 33 to 330 s samples off-line (p. 7), and dilution needs that as well.\n\n"
    "**What it costs.** The paper calls 25 × 10⁻⁴ M difficult to use because of the on-line detection (SI p. 13). In its 0.0730 cm flow cell <<mM:.2f>> mM reads an absorbance of about <<cell:.2f>> (788.9 per M, SI Fig. S3). The paper sets a limit of 1 for all its experiments, because the calibration is straight only below it (p. 3): "
    "for the open form at 268 nm the same cell reads <<l1:.0f>> and <<l2:.0f>> % low at absorbances of <<b1:.2f>> and <<b2:.2f>> (SI Fig. S2, DIGITISED, against the printed line). "
    "So for this run use a shorter cell, or dilute the samples of the long run only: a random error of <<er3:.1f>> % in each diluted sample gives a standard deviation of the flux of "
    "<<d3:.1f>> % for 33 to 330 s at <<mM:.2f>> mM, and of <<ds:.0f>> % for 3 to 33 s at <<mMs:.2f>> mM. The inlet sample is included. An error that all samples share, such as the dilution factor, goes into the flux almost one to one. The solubility at this concentration is not printed.",
    x0=100 * B["X_short_first"], x=100 * B["X_short_last"], p=0.08 * 100 * _X3s, er=100 * C0.noise, n1=B["noise_short_out"], n2=B["noise_short_in"],
    gl=100 * C0.gap_level, A=B["A_run"], x3=100 * B["X_long_last"], n3=B["noise_long_out"], n4=B["noise_long_in"], mM=B["c8_mM"], cell=B["c8_cell"],
    l1=D0["s2_low_1"], l2=D0["s2_low_2"], b1=DATA["s2"][-2, 1], b2=DATA["s2"][-1, 1], er3=300 * C0.noise, d3=_e3["long"], ds=_e3["short"],
    mMs=B["A_level"] / (C0.eps * C0.d) * 1e3, **{"as": _as})
_ns, _nl = M.normal_levels(C0, DATA, B["fits"])
say("With chords and a normal beam the flux of one run comes within <<gl:g>> % of the one-path value at an absorbance of <<s:.2f>> (3 to 33 s) or <<l:.2f>> (33 to 330 s) over the diameter. "
    "A run at <<r:.1f>> or more at the long times therefore brings both fluxes with chords, fitted and normal beam, within <<gl:g>> % of the one-path value.",
    gl=100 * C0.gap_level, s=_ns, l=_nl, r=np.ceil(_nl * 10) / 10)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
ax[0].plot(_A, _g, "C0", label="3 to 33 s")
ax[0].plot(_A, _gl, "C0--", label="33 to 330 s")
ax[0].axhline(2, color="0.5", lw=0.8)
ax[0].axvspan(C0.eps * C0.d * DATA["c0"][0], C0.eps * C0.d * DATA["c0"][-1], color="C1", alpha=0.2, label="range of the paper")
ax[0].plot([B["A_long"]], [2], "ko", ms=5)
ax[0].set(xlabel="absorbance over the diameter", ylabel="chords over one path, flux of one run (%)", xlim=(0, 15), ylim=(0, 6), title="Choice of light model against absorbance")
ax[0].legend(fontsize=8)
ax[1].plot(_mM, [r_["dQ"] for r_ in _add], "C0o-", label="one path refitted")
ax[1].axhline(B["F1"], color="k", ls="--", lw=0.9, label="95 % limit (even chance)")
ax[1].axhline(B["nc80"], color="0.5", ls=":", lw=1.2, label="80 % power")
ax[1].set(xlabel="added concentration (mM)", ylabel="rise of Q", title="Telling the models apart by the trend")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### The channel resolved: laminar flow and slow diffusion
#
# The supplement tests mixing with $Fo = Dt/d^2$ and a Damköhler number, both from Aillet et al. (2015) (Eqs. S31 to S35), and made the 8.1 mA run
# to see whether slow mixing shows (SI p. 13). The article then infers from the straight line of $S$ against time, and from
# the good prediction of the concentrations, that its runs "are not affected by diffusion limitations" (p. 8). The model gives the size of the effect in a straight channel. Bends are not
# modelled; they are expected to mix better.

# %%
_fo = C0.D * np.array([C0.times[0], C0.times[-1], C0.times_long[-1]]) / C0.d**2
_b = B["cases"][C0.D]
_txt = "| D (cm²/s) | flow | flux of a single run against mixed: 3.04 / 11.74 × 10⁻⁴ M | refitted path | refitted flux |\n|---|---|---|---|---|\n"
for D_, r_ in B["cases"].items():
    _txt += f"| {D_:.1e} | laminar | {100 * (r_['app'][0] - 1):+.2f} / {100 * (r_['app'][-1] - 1):+.2f} % | {100 * (r_['path'] - 1):+.2f} % | {100 * (r_['flux'] - 1):+.3f} % |\n"
_a = B["alt"]
_txt += f"| {C0.D:.1e} | plug | {100 * (_a['app'][0] - 1):+.2f} / {100 * (_a['app'][-1] - 1):+.2f} % | {100 * (_a['path'] - 1):+.2f} % | {100 * (_a['flux'] - 1):+.3f} % |\n"
display(Markdown(_txt))
say("With the assumed diffusivity, $Fo$ is <<f1:.4f>>, <<f2:.3f>> and <<f3:.2f>> at 3.3, 33 and 330 s, and the Damköhler number, with the DIGITISED spectrum, is <<d1:.2f>> at 11.7 × 10⁻⁴ M, <<d2:.2f>> at 3 × 10⁻⁴ M and <<d3:.2f>> in the 8.1 mA run (SI p. 13: 1.6, 2.3, 6.8). "
    "Slow mixing lowers the flux of a single run at 2.76 mA by <<a:.2f>> to <<b:.2f>> %. In the fit over six concentrations this goes into the path (<<p:+.2f>> %) and hardly into the flux (<<i:+.2f>> %). "
    "The laminar profile makes most of the effect: in plug flow at the same diffusivity the path moves by <<pp:+.2f>> %.",
    f1=_fo[0], f2=_fo[1], f3=_fo[2], d1=B["DaII"][0], d2=B["DaII"][1], d3=B["DaII"][2], a=-B["app_last"], b=-B["app_first"], p=B["c10_laminar"], i=B["flux_base"], pp=100 * (_a["path"] - 1))
_lD = {D: M.study_strong(replace(C0, D_8mA=D), DATA)["c15_low"] for D in C0.D_all}
say("**A straight line of $S$ against time does not show that the channel is mixed.** In the 8.1 mA run (TEST CONDITION in the parameter table) the resolved channel gives a flux <<lo:.1f>> % below that of the mixed one, and yet $R^2$ of $S$ against $t$ is <<r2:.5f>>; "
    "the mixed channel gives <<r2m:.6f>>. (The paper prints $R^2$ above 0.9996 for its on-line runs (p. 7) and 0.9997 for the 330 s run (p. 8), and none for this one, which it made to test diffusion limitations (SI p. 13).) "
    "The size hangs on the assumed diffusivity: at 5e-6, 1.5e-5 and 5e-5 cm²/s the flux is <<l1:.1f>>, <<l3:.1f>> and <<l4:.1f>> % low. These are values for a straight channel; bends are not modelled. Over the six runs at 2.76 mA and the four diffusivities the lowest $R^2$ is <<r2r:.6f>>. A straight line does not show poor mixing either: in these runs it carries almost no information on mixing.\n\n"
    "**Why the flux changes with the flow rate.** The flux read from a single residence time rises by <<r7:.1f>> % from 1 to 10 ml/min in one run. The supplement names detection and gradients as "
    "possible causes and settles on \"mainly\" the detection, because another run shows the opposite trend (SI p. 7). The resolved channel is in line with that: its gradients raise the flux by only "
    "<<g1:.2f>> % at 3.04 × 10⁻⁴ M and <<g2:.2f>> % at 8.34 × 10⁻⁴ M, beyond what a mixed channel read with one path shows, and in neither case do they make it fall.",
    lo=-B["c15_low"], r2=np.floor(B["c15_r2"] * 1e5) / 1e5, r2m=B["c15_r2_mixed"], r2r=np.floor(B["r2_runs"] * 1e6) / 1e6, g1=B["rise_304"], g2=B["rise_834"],
    r7=D0["rise_s7c_pct"], l1=-_lD[5e-6], l3=-_lD[1.5e-5], l4=-_lD[5e-5])
_L1, _L2 = M.long_models(C0, DATA, s1, ch)
say("**The 330 s run.** Read with Eq. 11 at 0.0785 cm, the paper's flux at 33 to 330 s is <<pr:.4f>> times that at 3 to 33 s (8.31 and 8.18, p. 8). A mixed channel gives <<m1:.4f>> with one path and <<m2:.4f>> with chords, so this run does not rank the light models either. "
    "The laminar channel gives <<l1:.4f>> at $D$ = 1e-5 and <<l2:.4f>> at 1e-6 cm²/s. With two standard deviations of the on-line replicates as the margin (<<tol:.4f>>; the scatter of the off-line run is not printed), "
    "the run does not allow a diffusivity below about <<e:.1f>>e-6 cm²/s in a straight channel. That is a limit of this test and not a measured diffusivity.",
    pr=B["printed"], m1=_L1, m2=_L2, l1=B["long_base"], l2=B["long_low"], tol=B["long_tol"], e=B["c12_edge"])
_f = B["flow_rows"]
say("**The design rule in the resolved channel** ($D$ = 1e-5 cm²/s). A high absorbance also reduces the effect of slow mixing. At an absorbance of 10 the light layer is thin for these grids, and the effect is only known to be small (grids of 16 and 32 give <<g10:+.2f>> % for 3 to 33 s):\n\n"
    "| absorbance over the diameter | conversion at 33 s | flow effect on the flux, 3 to 33 s | conversion at 330 s | flow effect, 33 to 330 s |\n|---|---|---|---|---|\n"
    + "".join(f"| {A_:g} | {100 * X_:.1f} % | {a_:+.2f} % | {100 * Xl_:.0f} % | {b_:+.2f} % |\n" for A_, a_, X_, b_, Xl_ in _f),
    g10=M.design_flow(C0, 10.0, C0.D, C0.times, (16, 32))[0])

# %%
_c8, _K = C0.c_8mA, C0.phi * C0.flux_8mA * 1e-8 / C0.volume / C0.c_8mA
_map = M.Channel(24)
_map.march(C0.kap * _c8 * C0.path0 / (np.pi / 2), _K, C0.D / (C0.d / 2) ** 2, tuple(C0.times))
_C = _map.C.reshape(24, 24)
_e = np.linspace(0, 1, 25)
_th = np.linspace(0, np.pi, 25)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
for sg in (1, -1):   # the half disk and its mirror image; the light enters at the top
    _pc = ax[0].pcolormesh(sg * np.outer(_e, np.sin(_th)), -np.outer(_e, np.cos(_th)), _C, cmap="viridis", vmin=_C.min(), vmax=_C.max())
ax[0].annotate("", xy=(0, 1.02), xytext=(0, 1.4), arrowprops=dict(arrowstyle="->", color="C1", lw=2))
ax[0].text(0.08, 1.2, "light", color="C1")
ax[0].set(aspect="equal", ylim=(-1.1, 1.45), xlabel="x / R", ylabel="y / R", title="c / c(0) at 33 s, 8.1 mA run, D = 1e-5 cm²/s")
ax[0].grid(False)
fig.colorbar(_pc, ax=ax[0])
for D_, r_ in B["cases"].items():
    ax[1].plot(c4, 100 * (r_["app"] - 1), "o-", ms=4, label=f"laminar, D = {D_:.1e}")
ax[1].plot(c4, 100 * (_a["app"] - 1), "k--", label=f"plug, D = {C0.D:.1e}")
ax[1].set(xlabel="concentration (1e-4 M)", ylabel="flux of a single run against mixed (%)", title="Effect of flow and slow mixing at 2.76 mA")
ax[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Transcription checks and misprints

# %%
say("**Table 3 follows from Table 2.** Read at 0.0882 cm, the analytical column of Table 2 gives Table 3 with a largest gap of <<g:.4f>> in units of 1e-8 (<<n:d>> of 6 entries inside the propagated half units). "
    "The numerical column at 0.0889 cm with the DIGITISED spectrum: <<gn:.4f>>. The printed products $\\varepsilon_{avg}cl$ allow $\\varepsilon_{avg}$ from <<e1:.1f>> to <<e2:.1f>> M⁻¹ cm⁻¹; the DIGITISED spectrum with the energy weights of Eq. 9 gives <<ed:.0f>>. "
    "Over this window the ratio of the two fluxes moves by <<em:.1e>>.",
    g=B["c1_gap"], n=B["c1_inside"], gn=B["t3n_gap"], e1=B["eps_lo"], e2=B["eps_hi"], ed=B["eps_dig"], em=B["c3_eps_move"])
say("**Misprints.**\n\n"
    "- Table 3 (p. 9) repeats the column $\\varepsilon_{avg}cl$ of Table 2, which belongs to 0.0785 cm; at 0.0882 cm it would run from <<m1:.2f>> to <<m2:.2f>>.\n"
    "- The flux at 8.1 mA is printed as 2.37·10⁻⁸ (p. 8); it must be 2.37·10⁻⁷. Eq. 11 then gives a conversion of <<hi:.1f>> % at 33 s (print 31.8 %), against <<lo:.1f>> % with 10⁻⁸; the slope of Fig. 4d (DIGITISED) gives <<sl:.1f>> × 10⁻⁸. "
    "The supplement's $Da$ of 6.8 against 2.3 at the same concentration (SI p. 13) gives 7.9 × 10⁻⁸ × 6.8/2.3 = <<da:.2f>> × 10⁻⁷.\n"
    "- The caption of Fig. 4d (p. 7) gives 11.7·10⁻⁴ M; its legend and the text give 3·10⁻⁴ M. At 11.7·10⁻⁴ M the conversion would be <<cap:.1f>> %.\n"
    "- The text sends the reader to Fig. 2c for the quantum yield (p. 5), which is in Fig. 2b. The caption of SI Fig. S7 (SI p. 8) says 8.3·10⁻⁴ M, its legend 3·10⁻⁴ M.",
    m1=B["m1_first"], m2=B["m1_last"], da=7.9e-8 * 6.8 / 2.3 * 1e7, hi=B["c13_hi"], lo=B["c13_lo"], sl=B["I_4d"], cap=B["X_caption"])

# %% [markdown]
# ## Validation
#
# Second routes for the channel: a polynomial Galerkin method with another time integrator (rows of the check table), and the mixed
# equation at large diffusivity. For the light models: the closed form against quadrature.

# %%
_aa = np.linspace(0.5, 18, 71)
_v1 = np.max(np.abs(M.f_chords_quad(_aa) / M.f_chords(_aa) - 1))
_v2 = np.max(np.abs(M.f_chords_fast(_aa + 1e-3) / M.f_chords(np.minimum(_aa + 1e-3, 18.0)) - 1)[:-1])
_v3 = max(np.max(np.abs(M.resolved(C0, c_, 0.1, "laminar", C0.times) / M.mixed(C0, c_, C0.times) - 1)) for c_ in (DATA["c0"][0], DATA["c0"][-1]))
_X = B["X"]
print("resolved channel, conversion at 33 s, 11.74e-4 M, D = 1.5e-5 cm2/s (TEST CONDITION of the check table)")
for n_, x_ in zip(C0.ladder, _X):
    print(f"  {n_:2d} x {n_:2d}: {x_:.7f}")
print(f"  extrapolated (16, 32): {B['lim']:.7f};  Galerkin route: {DATA['check']['X33_laminar_11.74']:.7f}")
_s16 = M.study_strong(replace(C0, grids=(8, 16)), DATA)["c15_low"]
say("**Grid.** The order from the three levels alone is <<o:.2f>> (window 1.6 to 2.1, set for this definition). Against the Galerkin value the two orders are <<x1:.2f>> and <<x2:.2f>>. The extrapolated value differs from the Galerkin route by <<g:.1e>> relative (threshold 2e-4). "
    "Halving the time step moves the conversion by less than 1e-6 (here <<h:.1e>>). The <<lo:.2f>> % of the 8.1 mA run comes from grids 12 and 24; grids 8 and 16 give <<lo2:.2f>> %.\n\n"
    "**Limits.** At $D$ = 0.1 cm²/s the resolved outlets agree with the mixed equation to less than 2e-4 (here <<v3:.1e>>; two concentrations, seven times). The closed form for the chords agrees with quadrature to less than 1e-7 (here <<v1:.1e>>, $a$ from 0.5 to 18) and with the spline used in the fits to less than 1e-7 (here <<v2:.1e>>). "
    "Diffuse light has a mean path of $4V/S = d$: <<iso:.6f>> cm.\n\n"
    "**Figures, DIGITISED.** The outlets rebuilt from Table 2 give the conversions of Fig. 2d within <<f2:.2f>> points (14 markers). The markers of Fig. 4c give <<i1:.2f>> or <<i2:.2f>> (origin, intercept; print 8.31) and <<x4:.1f>> % conversion at 330 s (print 62 %). "
    "Table 2, numerical column, read at 0.1 cm gives the third series of Fig. 5 within <<f5:.4f>>e-8 Einstein/s; the reading error is about 0.01e-8 and the rounding of Table 2 adds up to 0.005e-8.\n\n"
    "**Identities (they hold by construction and test the coding only; the break table has one defect for each).** The mole balance of the march closes to less than 1e-12 (here <<cl:.1e>>). Raising $\\varepsilon_{avg}$ by 10 % inside the fit shortens the path by the same factor and leaves the flux, to less than 1e-9 (here <<id:.1e>>).",
    o=B["c11_order"], x1=B["c11_exact"][0], x2=B["c11_exact"][1], g=B["c11_limit"], h=B["halving"], lo=B["c15_low"], lo2=_s16, v1=_v1, v2=_v2, v3=_v3, iso=CV["mean_path_iso_cm"],
    f2=np.ceil(B["fig2d_gap"] * 100) / 100, i1=B["I_4c"], i2=B["I_4c_icpt"], x4=100 * B["X_4c"], f5=B["fig5_gap"], cl=B["closure"], id=B["id_scaling"])
assert _v1 < 1e-7 and _v2 < 1e-7 and _v3 < 2e-4 and B["halving"] < 1e-6
say("**What the check table guards.** Second routes are the rows for the chord and direction integrals, the fits (quadrature of Eq. 4 and another minimiser) and the resolved channel. Rows from the same closed forms as the page guard the transcription only: "
    "the volume, the residence time, the window of $\\varepsilon_{avg}$, Eq. 7 and the conversions from Eq. 11 (`X330_print_flux`, `X33_8mA_*`). The diffusivity of 1e-5 cm²/s and the 8.1 mA run are not in the table.")

# %% [markdown]
# ### Claims and break table
#
# Every rule and threshold below was set with planning values of these quantities known, so a pass is no blind prediction. The break table injects one defect or one competing
# reading at a time and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_gap", "bound", dict(max=0.015, basis=CH, note="Table 3 from Table 2, 1e-8 Einstein/s; half units propagate to 0.0095 to 0.0098")),
    ("c1_inside", "exact", dict(margin=B["c1_margin"], min_margin=1e-4, note="of 6 entries inside the propagated half units")),
    ("c2_worst", "bound", dict(max=5e-4, basis=CH, note="cm, eight readings of the norm against the printed 0.0882")),
    ("c2_path", "value", V(1e-5)), ("c2_flux", "value", V(1e-5)),
    ("c3_ratio", "bound", dict(min=1.04, max=1.06, basis=CH, note="flux with chords over flux with one path, both fitted")),
    ("c3_min", "bound", dict(min=1.04, max=1.06, basis=CH, note="lowest over base, equal weights and each row left out")),
    ("c3_max", "bound", dict(min=1.04, max=1.06, basis=CH, note="highest of the same")),
    ("c3_gain_pct", "value", V(1e-3)), ("c3_path", "value", V(1e-5)), ("c3_flux", "value", V(1e-5)),
    ("c3_corner_lo", "value", V(1e-4)), ("c3_corner_hi", "value", V(1e-4)),
    ("c3_eps_move", "bound", dict(max=2e-4, basis=CH, note="move of the ratio over the window of eps_avg")),
    ("pattern_far", "bound", dict(max=1e-3, basis=CH, note="ratio against 1.0498 with DIGITISED residence-time patterns, origin and intercept")),
    ("c4_q_single", "bound", dict(max=B["lim4"], basis="theory", note="F(0.95; 4, 9)")),
    ("c4_q_chords", "bound", dict(max=B["lim4"], basis="theory", note="F(0.95; 4, 9)")),
    ("c4_q_cosm", "bound", dict(max=B["lim4"], basis="theory", note="F(0.95; 4, 9)")),
    ("c4_q_normal", "bound", dict(max=B["lim5"], basis="theory", note="F(0.95; 5, 9), nothing fitted but the flux")),
    ("c4_gap", "bound", dict(max=0.3, basis=CH, note="percent, two fitted models, 3.04 to 11.74e-4 M")),
    ("c5_half", "bound", dict(min=0.03, max=0.07, basis=CH, note="half width of the 95 % interval over the path")),
    ("c5_lo", "value", V(1e-4)), ("c5_hi", "value", V(1e-4)), ("c5_chords_lo", "value", V(1e-4)), ("c5_chords_hi", "value", V(1e-4)),
    ("c5_holds", "exact", dict(margin=B["c5_holds_margin"], min_margin=5e-4, note="0.0889 cm inside; margin in cm")),
    ("c5_excluded", "exact", dict(margin=B["c5_excluded_margin"], min_margin=5e-4, note="of 0.0785 and 0.1 cm; margin in cm")),
    ("c6_p", "bound", dict(max=0.05, basis=CH, note="normal beam against a fitted mean path, no light returned")),
    ("c6_p_return", "bound", dict(min=0.05, basis=CH, note="the same with 4 % of the transmitted light returned")),
    ("c6_p_value", "value", V(1e-3)), ("c6_p_return_value", "value", V(1e-3)),
    ("c6_drop_single", "bound", dict(min=0.0525, max=0.0527, basis="identity", note="ratio of two printed entries of Table 2")),
    ("c6_drop_chords", "value", V(1e-4)), ("c6_flip_return", "value", V(1e-4)),
    ("normal_gain_pct", "value", V(1e-3)), ("normal_p", "value", V(1e-3)), ("excess_single_pct", "value", V(1e-3)), ("excess_chords_pct", "value", V(1e-3)),
    ("gamma_mu_flux", "value", V(1e-4)), ("exponential_flux", "value", V(1e-4)), ("gamma_same_flux", "value", V(1e-4)), ("return_flux", "value", V(1e-4)),
    ("cell_chords_pct", "value", V(1e-4)), ("cell_single_pct", "value", V(1e-4)), ("cell_chords_flux", "value", V(1e-4)),
    ("cal_pct", "value", V(1e-3)), ("cal_se_pct", "value", V(1e-3)), ("s2_low_1", "value", V(1e-3)), ("s2_low_2", "value", V(1e-3)),
    ("c7_ratio", "bound", dict(min=1.04, max=1.06, basis=CH, note="numerical column, DIGITISED spectrum")),
    ("c7_path", "bound", dict(max=5e-4, basis=CH, note="cm, against the printed 0.0889")),
    ("c7_spread_pct", "value", V(1e-3)), ("t3n_gap", "bound", dict(max=0.015, basis=CH, note="numerical Table 3 from Table 2; the bound of c1_gap")),
    ("eps_dig", "bound", dict(min=B["eps_lo"], max=B["eps_hi"], basis="theory", note="window of the printed products; DIGITISED spectrum")),
    ("fig5_gap", "value", V(1e-2)), ("da_low", "value", V(1e-4)), ("da_high", "value", V(1e-4)),
    ("c8_A", "bound", dict(min=2.6, max=3.0, basis=CH, note="absorbance over the diameter, one-run gap 2 %")),
    ("c8_A_value", "value", V(1e-4)), ("c8_A_long", "value", V(1e-4)), ("c8_mM", "value", V(1e-4)), ("c8_cell", "value", V(1e-4)),
    ("c8_A_run", "value", V(1e-6)), ("x_run_pct", "value", V(1e-4)), ("A_d_low", "value", V(1e-4)), ("A_d_high", "value", V(1e-4)), ("tilt_air_deg", "value", V(1e-3)),
    ("noise_short_out", "value", dict(rtol=0.01, note="percent, random error of the outlets, 3 to 33 s")),
    ("noise_short_in", "value", dict(rtol=0.01, note="percent, systematic error of the inlet, 3 to 33 s")),
    ("noise_long_out", "value", dict(rtol=0.01, note="percent, random error of the outlets, 33 to 330 s")),
    ("noise_long_in", "value", dict(rtol=0.01, note="percent, systematic error of the inlet, 33 to 330 s")),
    ("c8_dQ", "bound", dict(max=B["F1"], basis="theory", note="rise of Q at 3.22 mM after the refit, F(0.95; 1, 9)")),
    ("mM_even", "value", V(1e-3)), ("mM_80", "value", V(1e-3)),
    ("c9_flux", "bound", dict(max=0.3, basis=CH, note="percent, refitted flux, worst of four diffusivities")),
    ("c9_base_pct", "value", dict(rtol=0.02, atol=1e-3)),
    ("c10_laminar", "bound", dict(min=-1.8, max=-0.9, basis=CH, note="percent, path shift, D = 1e-5")),
    ("c10_laminar_value", "value", V(1e-3)),
    ("c10_plug", "bound", dict(max=0.2, basis=CH, note="percent, size of the path shift in plug flow")),
    ("app_first", "value", V(1e-3)), ("app_last", "value", V(1e-3)), ("r2_runs", "bound", dict(min=0.9999, basis=CH, note="S against t, six runs, four diffusivities")),
    ("c11_order", "bound", dict(min=1.6, max=2.1, basis=CH, note="self-convergence, 8, 16, 32 cells")),
    ("c11_limit", "bound", dict(max=2e-4, basis=CH, note="extrapolated value against the Galerkin route")),
    ("closure", "bound", dict(max=1e-12, basis="identity", note="mole balance of the march")),
    ("c12_low", "bound", dict(min=B["long_tol"], basis=CH, note="printed long/short ratio minus model, D = 1e-6; 2 s sqrt(1.25)")),
    ("c12_base", "bound", dict(max=B["long_tol"], basis=CH, note="the same at D = 1e-5")),
    ("long_base", "value", V(1e-4)), ("long_low", "value", V(1e-4)), ("c12_edge", "value", V(1e-2)),
    ("c13_hi", "bound", dict(min=30.8, max=32.8, basis=CH, note="percent, within 1 point of the printed 31.8")),
    ("c13_lo", "bound", dict(max=5.0, basis=CH, note="percent, with the exponent as printed")),
    ("I_4c", "value", V(1e-4)), ("I_4d", "value", V(1e-4)), ("X_4c", "value", V(1e-4)), ("X330", "value", V(1e-5)),
    ("fig2d_gap", "bound", dict(max=0.35, basis=CH, note="points of conversion, 14 DIGITISED markers")),
    ("c14_jac", "bound", dict(max=1e-6, basis="tolerance", note="largest relative error of checks.check_jacobian")),
    ("c15_low", "bound", dict(max=-2.0, basis=CH, note="percent, flux of the 8.1 mA run against mixed")),
    ("c15_low_value", "value", V(1e-3)), ("c15_r2", "bound", dict(min=0.9997, basis=CH, note="R2 of S against t; the value printed for the 330 s run")),
    ("rise_304", "value", V(1e-3)), ("rise_834", "value", V(1e-3)),
    ("flow_short_2.8", "value", dict(rtol=0.01, atol=1e-4)), ("flow_long_2.8", "value", dict(rtol=0.01, atol=1e-4)),
    ("rise_s7c_pct", "bound", dict(min=5.35, max=5.45, basis=CH, note="two DIGITISED markers of SI Fig. S7c; 5.4 printed on SI p. 7")),
    ("fall_s8_pct", "bound", dict(min=-8.3, max=-8.1, basis=CH, note="two DIGITISED markers of SI Fig. S8")),
    ("id_scaling", "bound", dict(max=1e-9, basis="identity", note="eps_avg enters only as a product with the path")),
]
D0["c8_dQ"] = B["dQ"]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("Table 3 read at 0.0889 instead of 0.0882 cm", replace(C0, table3_path=0.0889), ("table",)),
    ("Table 2 taken as evaluated at 0.1 cm", replace(C0, table_path=0.1), ("fits", "spectrum", "printed")),
    ("chords uniform in angle instead of in offset", replace(C0, chord_law="angle"), ("fits", "corners", "patterns", "design")),
    ("half of the light on one path, half on chords", replace(C0, chord_law="half"), ("fits", "corners", "patterns", "spectrum")),
    ("no free path: every model held at 0.1 cm", replace(C0, held_path=0.1), ("fits", "cosm")),
    ("normal beam read as one path 0.0785 cm", replace(C0, normal_law="single"), ("fits",)),
    ("replicate scatter 0.5 % instead of 1.5 %", replace(C0, scatter=1 / 3), ("fits",)),
    ("replicate scatter doubled", replace(C0, scatter=2.0), ("fits",)),
    ("replicate scatter tripled", replace(C0, scatter=3.0), ("fits",)),
    ("no light returned where 4 % is assumed", replace(C0, return_share=0.0), ("fits",)),
    ("gap of the two models taken up to 3.22 mM", replace(C0, gap_range=(3.04e-4, 3.22e-3)), ("fits",)),
    ("eps_avg 9200, outside the printed products", replace(C0, eps=9200.0), ("fits", "rivals")),
    ("window of eps_avg taken as 5 % either way", replace(C0, eps_spread=0.05), ("fits",)),
    ("SI Fig. S2 against 28381 x 0.073 per M", replace(C0, s2_slope=28381 * 0.073), ("rivals",)),
    ("first three points of SI Fig. S3 left out", replace(C0, s3_skip=3), ("rivals",)),
    ("photon weights instead of energy weights", replace(C0, weights="photon"), ("spectrum",)),
    ("channel 77 cm long", replace(C0, length=77.0), ("spectrum",)),
    ("trend of Table 2 read at 0.0882, not 0.0785 cm", replace(C0, trend_path=0.0882), ("fits",)),
    ("SI Figs. S7c, S8 read from the second marker", replace(C0, first_marker=1), ("patterns",)),
    ("concentrations, not eps_avg, 10 % off in the fit", replace(C0, scaled="c"), ("scaling",)),
    ("outlet taken as the area mean, not the flow mean", replace(C0, outlet_mean="area", ladder=(4, 8, 16)), ("ladder",)),
    ("added run at 5.0 instead of 3.22 mM", replace(C0, added_mM=5.0), ("design",)),
    ("added run with 8 replicates", replace(C0, added_reps=8.0), ("power",)),
    ("last on-line run taken at 0.5 ml/min", replace(C0, flow_rates=(10, 8, 5, 4, 3, 1.5, 0.5)), ("printed",)),
    ("8.1 mA run at 11.7e-4 M (caption of Fig. 4d)", replace(C0, c_8mA=11.7e-4), ("printed",)),
    ("ray matrix transposed in the Jacobian", replace(C0, transposed=True), ("jacobian",)),
    ("own cell counted fully in the ray", replace(C0, own_cell=1.0), ("ladder",)),
    ("plug and laminar profiles exchanged", replace(C0, flow="plug", flow_alt="laminar", D_all=(C0.D,), flow_absorbances=(2.8,)), ("channel", "designflow")),
    ("channel runs read with the path held", replace(C0, refit_path=False), ("channel",)),
    ("330 s run: D = 5e-6 for 1e-6, 1e-6 for 1e-5", replace(C0, D_low=5e-6, D=1e-6), ("long",)),
    ("limit of D with half the scatter", replace(C0, scatter=0.5), ("edge",)),
    ("8.1 mA run with D = 5e-5 cm2/s", replace(C0, D_8mA=5e-5), ("strong",)),
    ("conversion instead of S against time", replace(C0, straight="X"), ("strong", "channel")),
    ("sensitivity: index 1.45 in place of the CHOSEN 1.375", replace(C0, n_hexane=1.45), ("fits",)),
    ("sensitivity: sample error 0.2 % for the CHOSEN 0.1 %", replace(C0, noise=2e-3), ("design",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    _R = M.run(cfg, DATA, only)
    Db = M.claim_values(_R)
    if "dQ" in _R:
        Db["c8_dQ"] = _R["dQ"]
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<50} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    hit.sort(key=lambda h: dict((n_, k_ == "value") for n_, k_, _ in SPEC)[h[0]])   # verdicts first
    print(f"{r_:<50} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; moved by none: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items() if v > 0.3) + ")")

# %% [markdown]
# **What the page does not claim.** That the flux with chords is the true flux, or that the paper's flux is wrong: the flux depends on the light model. That 9 % is an upper limit. That
# the gap between the two fitted models is 5 % at other absorbances. That the light is tilted, that light returns at the glass, or that the flow cell reads low: these are candidates. That a straight line of $S$
# shows mixing or its absence. That slow mixing never matters, or anything about the bends of the serpentine. That the paper overlooks the chords: it describes them. That a low $Q$ supports any one model.

# %% [markdown]
# ## What pymrm adds
#
# To the headline, nothing: the light models and the fits are NumPy and SciPy. pymrm supplies the resolved cross-section, which the paper does not have: the operators in $(r,\theta)$, the Newton
# solver with a dense Jacobian, and the checks. With it the page puts a size on two effects: how far slow mixing in a straight channel lowers the flux
# although $S$ stays straight, and how much of the rise of the flux with flow rate gradients can explain, a rise that the supplement attributes mainly to the
# detection.

# %% [markdown]
# ## Reuse
#
# - **Report the light model with the flux.** `fit(cfg, family, c0, y, n, s2)` reads outlet concentrations with any absorbed fraction $f(c)$; run it with one path and with chords and give both fluxes.
# - **Plan one run at high absorbance** (the design rule above: at least the absorbance printed there, at residence times that give a
#   conversion of about 28 % in the last sample, which is 33 to 330 s with the light of Table 2). For another
#   accuracy set `Config.gap_level` (0.005 to 0.04 tried) in `study_design`. Do not change `Config.d` there: the function keeps the paths fitted to
#   Table 2 and raises an error. For another round channel with the same conversions the absorbance over the diameter stays the same, so the
#   concentration goes with $1/d$. The rule covers the choice between these two models; at high absorbance the reading of the flow cell becomes the
#   weak point.
# - **Fit another diameter:** pass `lo` and `hi` around $\pi d/4$ to `fit`, because its default bounds are for 0.1 cm; `Fit.dof` assumes six runs.
#   Set `d`, `length`, `eps`, `phi` and `flow_rates` of `Config` to your channel and actinometer first: with the defaults the flux comes out wrong without an error.
# - **Another channel shape:** replace the distribution of the paths in `law` and also the property `volume` of `Config`, which is that of a round channel (edit it in `model.py` or override it in a subclass: it is no field that `replace` can set). When you pass your own `times` to `fit`, the flux is proportional to it, and a wrong volume gives no error. `Channel` is for a round cross-section only. For a rectangular channel under a normal beam all paths are equal, and one path is exact.
# - **Another actinometer or slower mixing:** `Channel.march` holds when the species that absorbs is the one that reacts, at a constant quantum yield. For a photocatalyst of constant concentration, change the rate and the Jacobian in `absorbed`; without that change the conversion is wrong without an error. `Channel.march` takes the Napierian absorbance on the radius (2.303 times the decadic one), the rate constant $K$ in 1/s and $D/R^2$ in 1/s. For a second species that absorbs, the ray integral needs both concentrations.
# - **At high absorbance** the light is absorbed in a thin layer, and one grid gives a conversion that is too low: with 16 cells by about 4 % at an absorbance of 7 over the diameter, 7 % at 10 and 20 % at 20. Refine the grid, or extrapolate from two grids as `resolved` does; above an absorbance of about 10 pass it finer `grids` than its default. For the effect of slow mixing alone, compare two diffusivities on the same grid as `design_flow` does.
# - **Related pages:** `J6.7` (diffusion limits in a photochemical microreactor), `J6.1` (light absorption with scattering in a slab), `A2.3` (laminar flow and diffusion in a tube).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

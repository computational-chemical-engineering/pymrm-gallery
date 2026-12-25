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
# title: "Brucato and Rizzuti (1997): zero reflectance against the radiative transfer equation in a TiO2 slab"
# description: "What a light-transmission test tells about the light a TiO2 slurry absorbs: the extinction coefficient, when the detector sees only the unscattered beam, and not the absorbed fraction. The zero-reflectance model against the radiative transfer equation, with absorption and scattering coefficients digitised from Cassano and Alfano (2000)."
# categories: [sec:J, struct:S3, struct:S5, tier:T1, data:tier2]
# date: 2026-12-22
# ---
#
# # Brucato and Rizzuti (1997): zero reflectance against the radiative transfer equation in a TiO2 slab
#
# **Catalog ID:** `J6.1` · **Structures:** `S3`, `S5` · **Tier:** T1
#
# How much of the light that enters a slurry of TiO2 is absorbed by the catalyst? Brucato and Rizzuti (1997, BR
# below) answer with a zero-reflectance model (ZRM): every photon that meets a particle is absorbed. They test it
# by measuring the light transmitted through suspensions. Cassano and Alfano (2000, CA below) print the radiative
# transfer equation (RTE), in which a particle also scatters light, and draw absorption and scattering
# coefficients of three TiO2 powders. This page solves the RTE in a slab with one pymrm transport operator per
# direction, puts the two side by side, and asks what the transmission test can and cannot fix. The
# coefficients are digitised from a figure (tier 4), and the headline rests on them.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J6.1-zero-reflectance-radiative-transfer"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_convflux_upwind, construct_div, construct_grad,
# construct_coefficient_matrix, checks.observed_orders and checks.find_roots.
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
TIMES, USED = {}, set()


def say(text):
    """Prose with ``<<name:format>>`` filled from the results B, or ``<<#name:format>>`` from the counts and inputs N."""
    def sub(m):
        name, _, fmt = m.group(1).partition(":")
        if name.startswith("#"):
            return format(N[name[1:]], fmt)
        USED.add(name)
        return format(B[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", sub, text)))


# %% [markdown]
# ## Background
#
# A photocatalytic reaction starts when a TiO2 particle absorbs a photon, so the local volumetric rate of energy
# absorption (LVREA, as both papers write it) is the source term of the rate
# equation. In clear liquids it follows from Lambert-Beer. In a slurry a photon that meets a particle can also be
# scattered: "When scattering is present the well-known Lambert–Beer equation does not apply" (CA p. 173).
#
# BR leave scattering out on purpose. Their model has no adjustable parameter and gives closed formulas for the
# light profile and the critical loading. They are clear about its scope: it is for particles that absorb all
# the light that meets them. They expect this of useful light in general; for light just above the band gap "the resulting lack of
# precision of model predictions may be considered acceptable, for engineering purposes, in many cases", to be shown in their Part 2,
# and the model "represents one of the bounds of the real situation" (p. 4741). They also note that without scattering the RTE
# gives equations "practically identical" to their Eq. 8 (p. 4743); the page checks this limit under Validation.
# About their own test they write that the setup "actually measures the total
# extinction coefficient, independent of the fact that upon interaction photons are absorbed or scattered"
# (p. 4744). With a wider beam or a larger detector, they add, "the scattered photons would have been able to
# significantly contribute to the detector response" (p. 4744). With TiO2 "only a qualitative validation of the model was possible" (p. 4744). They expect
# the model to serve catalysts that "scatter only a minor proportion of the useful photons" (p. 4746) and leave the
# others to a second paper. CA say the same from the other side: to separate absorption from scattering, "Two
# independent measurements are needed" (p. 176).
#
# This page puts numbers to those statements. It quantifies what BR say; it does not correct them.

# %% [markdown]
# ## The published model
#
# **Zero reflectance (BR Eqs. 3 to 17).** Particles of diameter $D_p$ and density $\rho_p$ at mass concentration $m$
# shade the light flux $G$:
#
# $$\frac{dG}{dx} = -\frac{G}{\lambda_0}, \qquad \lambda_0 = \frac{\rho_p D_p\,\alpha/\gamma}{m}, \qquad
#   \mathrm{LVREA} = \frac{G_0}{\lambda_0}e^{-x/\lambda_0},$$
#
# with $\alpha/\gamma = 2/3$ for a sphere. Without scattering $1/\lambda_0 = \beta = \kappa$ (Eq. 10). This is for a parallel beam (p. 4741). Where the
# page prints a ZRM value for diffuse light it uses $1-2E_3(t_0)$, the same assumption applied to each direction. From the equation follow
#
# - the critical loading $m_{crit} = 4.6\,\rho_p D_p(\alpha/\gamma)/L$ (Eq. 7), 4.6 being ln 100: 1 % of the light is lost at the rear;
# - the average size of a mixture, $D_{p,av} = \sum m_i/\sum(m_i/D_{pi})$ (Eq. 15);
# - the size from a transmission line, $D_p = L/[\rho_p(\alpha/\gamma)(-slope)]$ (Eq. 17), with *slope* that of $\ln(G_L/G_0)$ against $m$.
#
# **Radiative transfer in a slab (CA Eqs. 32, 33a, 33b).** The intensity $I$ depends on the depth $x$ and on the
# direction cosine $\mu$:
#
# $$\mu\frac{\partial I}{\partial x} + (\kappa+\sigma) I = \frac{\sigma}{2}\int_{-1}^{1} I(x,\mu')\,p(\mu,\mu')\,d\mu',
#   \qquad I(0,\mu>0) = I_0, \quad I(L,\mu<0) = 0 .$$
#
# $\kappa$ and $\sigma$ are the absorption and scattering coefficients, proportional to the catalyst loading
# (CA p. 173): $\kappa = \kappa^* C_{mp}$, $\sigma = \sigma^* C_{mp}$. The LVREA is $\kappa G$ with $G$ the intensity integrated over all
# directions (Eqs. 2, 3). The phase function $p$ is 1 for isotropic scattering (Eq. 13), which CA select as "the best
# model for representing scattering by titanium dioxide suspensions" (p. 193), or $\frac{8}{3\pi}(\sin\Omega_0 - \Omega_0\cos\Omega_0)$
# (Eq. 14), which they also tried and which sends more light back.
#
# **Dimensionless form (the page's notation).** Depth $t = \beta x$, optical thickness $t_0 = \beta L$, albedo
# $\omega = \sigma/\beta$, absorption share $1-\omega = \kappa/\beta$, and $g = G/q_0$ with $q_0$ the flux that enters. Then
# $\mathrm{LVREA}/(q_0\beta) = (1-\omega)g$, against $e^{-t}$ for the ZRM. $A$, $R$ and $T$ are the absorbed, reflected and transmitted fractions of $q_0$.
#
# **What the page derives (in neither paper).**
#
# - *Integral equation.* Integrating Eq. 32 along each direction gives, for isotropic scattering,
#   $g = g_0 + \frac{\omega}{2}\int_0^{t_0} E_1(|t-s|)\,g(s)\,ds$ with $g_0 = 2E_2(t)$ (diffuse light) or $e^{-t}$ (a beam). The check
#   values of this page come from it.
# - *Plateau.* In a slab so thick that no light leaves at the rear, $A$ depends on the absorption share and on the phase
#   function, not on the loading. CA draw such plateaus against the loading for their reactor (Figs. 26 and 27).
# - *Decay deep in the slab.* $g \sim e^{-kt}$ with $\frac{\omega}{2k}\ln\frac{1+k}{1-k} = 1$ for isotropic scattering, so the light decays with neither $\beta$ nor $\kappa$.
# - *Diffusion approximation (P1).* $G'' = 3\kappa\beta G$ with $\frac{G}{4} \mp \frac{G'}{6\beta} = q_0$ or $0$ at the two faces. This is the
#   isothermal slab of `B1.1` with Thiele modulus $L\sqrt{3\kappa\beta}$ and a film resistance at each face. Its plateau is
#   $4s/(3+2s)$ with $s = \sqrt{3(1-\omega)}$.
#
# | symbol | meaning | code |
# |---|---|---|
# | $t_0$ | optical thickness $\beta L$ | `t0` |
# | $1-\omega$ | absorption share $\kappa/\beta$ | `share` |
# | $p$ | phase function | `phase_matrix` |
# | $A, R, T$ | fractions of the entering light | `A`, `R`, `T` |
# | $k$ | decay constant deep in the slab, in units of $\beta$ | `Modes.k`, `exponent` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** BR: slopes -6.2, -35 and -95 m³/kg for Merck, Degussa P25 and Carlo Erba TiO2, density 3000 kg/m³ (assumed by
# them), path 5 cm, light of 366 nm (pp. 4744, 4745); glass beads of 2600 kg/m³ (assumed) in five sieve ranges (p. 4745). CA:
# reaction space of 1.2 cm, lamps from 310 to 410 nm with the peak "at about 350 nm" (p. 188), loadings 0.1, 0.25 and 0.5 g/L (Fig. 25).
#
# **Printed only as a figure:** $\kappa^*$ and $\sigma^*$ (CA Fig. 9), DIGITISED.
#
# **Not printed:** the wavelength of each marker of Fig. 9, the lamp spectrum, the glass optics, the acceptance angle of BR's detector.
#
# **CHOSEN by the page:**
#
# | choice | value | alternative |
# |---|---|---|
# | light at the window | diffuse (CA Eq. 33a) and a beam along $x$ (BR's test) | both are printed everywhere |
# | wavelengths of the headline | one at a time, markers 8 and 9 of Fig. 9 | all markers with $\kappa^* > 0$ for all powders, in R4 |
# | phase function | isotropic, as CA select | Eq. 14, and a forward-peaked one that is nobody's data; coefficients kept, and refitted |
# | sample cell of the refit | optical thickness 0.3 to 16 (not printed), lit by a beam | four values in that range |
# | window | returns no light (as in CA Eqs. 33a, 33b) | 10 % of the light leaving there comes back |
# | coefficients | as digitised | both ends of the reading error; 1 % of $\sigma^*$ moved to or from $\kappa^*$ |
# | directions | 16 per half range | 8 |
# | "any loading" | $t_0 = \max(40,\ 24/\sqrt{3\kappa/\beta})$ | twice that |
# | the P1 closure and its face conditions | Marshak form, 1/6 | not in the headline |
# | points of BR's Fig. 3 used in R7 | $C \ge 0.02$ kg/m³ (the markers below overlap) | not in the headline |
#
# The test condition of the numerical checks is also CHOSEN: P25 at marker 9 in 1.2 cm at CA's three loadings. The thresholds
# in the verdicts are CHOSEN: set after a planning calculation had given the values, some during the build; they guard numbers, they are not predictions.
#
# **Which wavelength is a marker?** Three readings of the axis of Fig. 9: A, the drawn axis; B, 275 to 405 nm in steps of 10; C, 280 to 410 nm in
# steps of 10. CA's text gives 290 to 410 nm (p. 176), which fits none of them exactly. The page therefore names markers. The lamp peak falls on marker 9 (A), between 8
# and 9 (B) or on marker 8 (C).

# %%
C0 = M.Config()
DATA = {"fig9": load_data("cassano2000-fig9.csv", page=PAGE), "fig3": load_data("brucato1997-fig3.csv", page=PAGE),
        "lines": load_data("brucato1997-fig3-lines.csv", page=PAGE),
        "glass": load_data("brucato1997-fig4-fig6.csv", page=PAGE),
        "fig27": load_data("cassano2000-fig27-plateau.csv", page=PAGE)}
DATA["errors"] = ERR = M.reading_errors(*(load_meta(f, page=PAGE) for f in (
    "cassano2000-fig9.csv", "brucato1997-fig3.csv", "brucato1997-fig3-lines.csv")))
F9 = M.Fig9(DATA["fig9"], C0)
N = {"pairs": len(F9.pairs), "verdicts": len(M.VERDICTS), "k_err": ERR["kappa"], "s_err": ERR["sigma"],
     "slope_err": ERR["slope"], "moved": C0.moved, "wall": C0.wall, "limit": M.C9_LIMIT,
     "cell_lo": min(C0.refit_cells), "cell_hi": max(C0.refit_cells), "det_lo": C0.detector_t0[0], "det_hi": C0.detector_t0[1],
     "det_share": C0.detector_share, "rise": C0.load_rise}
print("P25 (DIGITISED, CA Fig. 9)      wavelength in nm, reading")
print("marker  kappa*  sigma*   share      A      B      C")
for m in (8, 9, 10):
    k, s = F9("P25", m)
    print(f"{m:4d}  {k:7.0f} {s:7.0f}  {k / (k + s):6.4f}  " + "  ".join(f"{F9.wave[q][m - 1]:5.1f}" for q in "ABC"))

# %% [markdown]
# ## The data
#
# The bead sizes and slopes of BR are printed (tier 2). Four sets are DIGITISED (tier 4), each with a provenance sidecar that gives its
# reading error (printed below for Fig. 9): CA's coefficients (Fig. 9), BR's transmission points for TiO2 (Fig. 3) and glass beads
# (Figs. 4 and 6, drawn for context), and two plateau values of CA's Fig. 27. A fifth file holds two points on each of two lines drawn in
# BR's Fig. 3. **R1 and R2 below use printed numbers, except the slopes read from the lines of BR's Fig. 3 in the last paragraph of R1; R3 to R7 rest on digitised points.** CA reproduce Fig. 9 from Cabrera et al. (1996), which was
# not consulted.
#
# The check values are computed by an independent script (the integral equation above and an integral for the plateau), not by the page.

# %%
FILES = ["cassano2000-fig9.csv", "brucato1997-fig3.csv", "brucato1997-fig3-lines.csv", "brucato1997-fig4-fig6.csv",
         "cassano2000-fig27-plateau.csv", "check_values.csv"]
for f in FILES:
    print(cite_data(load_meta(f, page=PAGE)))
print(f"\nreading error of Fig. 9: kappa* +-{ERR['kappa']:.0f} cm2/g, sigma* +-{ERR['sigma']:.0f} cm2/g")

# %% [markdown]
# ## PyMRM implementation
#
# **Route 1, finite volumes with pymrm (`SlabRTE`).** The directions are Gauss points, 16 on each half range, and the unknowns
# $y_m = 2\pi I(\mu_m)/q_0$ live on shape `(n_t, n_dir)`: depth first, direction last. Each direction is a stream with velocity $\mu_m$:
#
# - `construct_convflux_upwind` with the velocity array $\mu$ on the second axis and one boundary condition per direction: light that
#   travels into the slab gets its value at the window or the rear face, light that leaves gets a zero normal gradient;
# - `construct_div` for the slab;
# - `construct_coefficient_matrix` with shape `((n, M, 1), (n, 1, M))` for the in-scattering: a dense block per cell that couples all directions.
#
# A beam is one more direction with $\mu = 1$ that receives no in-scattering. The system is linear: one sparse solve. Light in the
# directions with the smallest $\mu$ is absorbed in a thin layer at the faces; the faces are therefore placed with a tanh map with
# $dt/ds = 1$ at both ends. Results are extrapolated from 400, 800 and 1600 cells.
#
# **Route 2, eigenmodes (`Modes`).** For constant coefficients the same discrete directions give a sum of exponentials, exact in depth.
# It separates the depth error of route 1 from the error of the directions. It needs $\omega < 1$; the limit without absorption is
# extrapolated linearly from shares of $10^{-8}$ and $2\times10^{-8}$ (the gap that this removes is printed under Validation).
#
# **Which route gives which number.** The slab at 0.1 to 0.5 g/L comes from both. Plateaus, thickness searches and the transmission at
# 0.5 g/L come from the modes.
#
# Every row of the check table must agree within its tolerance before the Results section. The rows on the zero-reflectance model, the
# mixtures, the glass beads, the shares, the extinction ratios and the crossing of the $\kappa^*$ curves repeat the page's own arithmetic, and the rows
# `P1_*` (diffusion approximation), `thiele_*` (Thiele modulus) and `k_over_beta_*` (decay constant) the page's own formulas: they guard the transcription only. The rows on the slab come from the integral equation, which has no discrete directions.

# %%
B = {}
for name in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, (name,), DATA))
    TIMES[name] = time.time() - _s
with contextlib.redirect_stdout(io.StringIO()):
    CHECK = assert_check_values(M.check_rows(C0, B, DATA), page=PAGE)
_tab = load_data("check_values.csv", page=PAGE)
print(f"{len(CHECK)} of {len(_tab)} check values reproduced, each within its rtol (here worst |deviation|/rtol "
      f"{max(abs(CHECK[n]) / r for n, r in zip(_tab.name, _tab.rtol)):.2f})")
N |= {"printed": B["n_printed"], "corners": B["n_corners"], "tracked": len(B["mc_table"]), "slabs": len(B["cases"])}
assert B["c5_gap"] < 5e-6 and B["c7_gap"] < 1e-5 and B["c8_gap"] < 1e-6, "stop rule: the routes disagree"
assert B["c10_top"] == ("P25", 2)
assert B["c15_roots_m8"] == B["c15_roots_m9"] == 1, "stop rule: one crossing expected"

# %% [markdown]
# ## Results
#
# ### The message

# %%
say("**A light-transmission test in which the detector sees only the unscattered beam gives the extinction coefficient of a TiO2 slurry, the rate at which the beam loses light with depth; it does not give the "
    "fraction of the light that the catalyst absorbs.** Part of the lost light is only scattered and can leave the slurry again, while the zero-reflectance model of Brucato and "
    "Rizzuti counts all of it as absorbed. With the absorption and scattering coefficients that Cassano and Alfano draw for the TiO2 powder P25 (read from their figure), and "
    "scattering alike in all directions, the radiative transfer equation gives an absorbed fraction of <<p25_m9_diff:.0%>> to <<p25_m8_diff:.0%>> for diffuse light and "
    "<<p25_m9_col:.0%>> to <<p25_m8_col:.0%>> for a beam, in a slab without reflecting walls so thick that no light leaves at the rear, at the two data points on which the lamp peak can fall. "
    "A higher loading of the catalyst does not raise these values. They belong to this one set of coefficients: refitted for scattering that prefers the forward direction, the set gives "
    "<<refit_lo:.0%>> to <<refit_hi:.0%>>.\n\n"
    "**Scope.** The condition on the detector is BR's (p. 4744); R7 shows what a wide detector makes of the line. The two data points are markers 8 and 9 of CA's Fig. 9, one wavelength at a time. "
    "The height of the plateau is set by the absorption share of the extinction and by the phase function; over <<#pairs:d>> powder-marker pairs the highest is <<c10_max:.0%>>, for isotropic scattering.\n\n"
    "**The coefficients and the phase function belong together.** CA measure $\\beta^*$ by collimated transmittance, fit $\\sigma^*$ to the forward light collected by an "
    "integrating sphere with an assumed phase function, and take $\\kappa^*$ as the difference (pp. 176 to 178). CA's procedure ends with the isotropic phase function as the best "
    "(pp. 177, 178, 193); the caption of Fig. 9 does not name it. The refit of the message keeps the extinction and the calculated forward light through a cell of <<#cell_lo:g>> to <<#cell_hi:g>> extinction "
    "lengths (CHOSEN), with a CHOSEN forward-peaked function of mean cosine 0.5, nobody's data. A line that changes the phase function and keeps the coefficients of Fig. 9 is a sensitivity of the model, "
    "not an estimate for these powders: CA's Eq. 14 gives <<hl_eq14_min:.0%>> to <<hl_eq14_max:.0%>> over the same four cases, and the forward-peaked function "
    "<<hl_hg_min:.0%>> to <<hl_hg_max:.0%>> (<<fwd_c10_max:.0%>> for the highest of the <<#pairs:d>>). Of the forward-peaked model in their own Fig. 8, specular reflection, CA write that it "
    "\"can hardly be considered a good approximation for titanium dioxide\" (p. 177).\n\n"
    "**CA's own exception is this powder at low loading, not the thick slab of the headline.** They tested the set against fluxes measured in their reactor and found errors \"never larger than 12%\", "
    "\"except for the case of backward fluxes with low concentrations of Degussa P 25, employing the isotropic phase function\" (p. 193). In their Fig. 24b (p. 194) the isotropic line lies about 9 % and 5 % above the points at "
    "0.25 and 0.5 g/L, and about 20 % at 0.1 g/L to nearly 40 % at 0.025 g/L (own readings, each ± 3 percentage points). The refits were not compared with those backward fluxes.\n\n"
    "For black particles and a parallel beam, the case BR treat (p. 4741), the zero-reflectance model is exact.")

# %%
say("The headline (smallest and largest of the four plateaus: markers 8 and 9, diffuse light and a beam) at the alternatives below:\n\n"
    "| choice | smallest | largest |\n|---|---|---|\n"
    "| **as above** | <<hl_base_min:.3f>> | <<hl_base_max:.3f>> |\n"
    "| phase function of CA Eq. 14 | <<hl_eq14_min:.3f>> | <<hl_eq14_max:.3f>> |\n"
    "| forward-peaked (Henyey-Greenstein), mean cosine 0.5, CHOSEN, nobody's data | <<hl_hg_min:.3f>> | <<hl_hg_max:.3f>> |\n"
    "| reading error: $\\kappa^*$ - <<#k_err:.0f>>, $\\sigma^*$ + <<#s_err:.0f>> cm²/g | <<hl_low_min:.3f>> | <<hl_low_max:.3f>> |\n"
    "| reading error: $\\kappa^*$ + <<#k_err:.0f>>, $\\sigma^*$ - <<#s_err:.0f>> cm²/g | <<hl_high_min:.3f>> | <<hl_high_max:.3f>> |\n"
    "| <<#moved:.0%>> of $\\sigma^*$ counted as $\\kappa^*$, $\\beta^*$ kept (CHOSEN size) | <<hl_up_min:.3f>> | <<hl_up_max:.3f>> |\n"
    "| <<#moved:.0%>> of $\\sigma^*$ taken out of $\\kappa^*$, $\\beta^*$ kept (CHOSEN size) | <<hl_down_min:.3f>> | <<hl_down_max:.3f>> |\n"
    "| a window that sends back <<#wall:.0%>> of the light leaving there, in all directions alike (CHOSEN; the largest reaches <<#limit:.2f>> at <<wall_flip:.1%>>) | <<hl_wall_min:.3f>> | <<hl_wall_max:.3f>> |\n\n"
    "Half the directions or twice the thickness changes neither end by more than 1e-5 relative.\n\n"
    "**The absorption coefficient is a small difference.** $\\kappa^*$ is the difference $\\beta^* - \\sigma^*$ (CA p. 178) and <<share_p25_m9:.1%>> to <<share_p25_m8:.1%>> of $\\beta^*$ at these markers. "
    "CA print no uncertainty for it; the reading-error rows cover the digitisation only. The largest of the four reaches <<#limit:.2f>> when <<sigma_flip:.1%>> of $\\sigma^*$ is counted as $\\kappa^*$. "
    "CA's test against measured fluxes, with its exception for P25, is quoted under Scope.\n\n"
    "**The forward-peaked line**, per case, with $\\kappa^*$ and $\\sigma^*$ of Fig. 9 kept: marker 8 <<hg_m8_diff:.3f>> (diffuse) and <<hg_m8_col:.3f>> (beam), marker 9 "
    "<<hg_m9_diff:.3f>> and <<hg_m9_col:.3f>>; the largest reaches <<#limit:.2f>> at a mean cosine of <<c9_flip:.2f>>. It is a sensitivity at fixed coefficients, not an estimate.")

# %%
_cell = ("| {t:g} | <<refit_c{j}_min:.3f>> to <<refit_c{j}_max:.3f>> | "
         "{e} |\n")
_eq14 = lambda j: f"<<refit_eq14_c{j}_min:.3f>> to <<refit_eq14_c{j}_max:.3f>>" if f"refit_eq14_c{j}_min" in B else (
    "no $\\kappa^* \\ge 0$ fits at " + ("either marker" if C0.refit_cells[j - 1] < B["refit_eq14_from_m8"] else "marker 9"))
say("**Against the forward-peaked line with the coefficients kept, a refit moves the range either way, depending on what is kept.** This is a sensitivity, not a fit to data: the page has no measured forward light.\n\n"
    "- *$\\kappa^*$ and $\\sigma^*(1-g)$ kept* ($g$ the mean cosine, 0.5). This does not keep the measured $\\beta^*$. The four plateaus run from <<refit_sim_min:.3f>> to <<refit_sim_max:.3f>>; "
    "the largest reaches <<#limit:.2f>> at a mean cosine of <<refit_sim_flip:.2f>>.\n"
    "- *CA's two measurements kept*, $\\beta^*$ and the forward light through a sample cell (beam in, whole forward hemisphere out). The optical thickness of the cell is not printed; "
    "<<#cell_lo:g>> to <<#cell_hi:g>> is CHOSEN. The largest of the four is <<refit_c4_max:.2f>> to <<refit_c1_max:.2f>> and reaches <<#limit:.2f>> at a mean cosine of "
    "<<refit_cell_flip_lo:.2f>> to <<refit_cell_flip_hi:.2f>>.\n\n"
    "| optical thickness of the cell | mean cosine 0.5: smallest to largest | Eq. 14: smallest to largest |\n|---|---|---|\n"
    + "".join(_cell.format(t=t, j=j, e=_eq14(j)) for j, t in enumerate(C0.refit_cells, 1)) +
    "\nEq. 14 sends less light forward than isotropic scattering. In a cell thinner than <<refit_eq14_from_m8:.2f>> (marker 8) or <<refit_eq14_from_m9:.2f>> (marker 9) even a powder that absorbs nothing "
    "would pass less light than the measurement, so no $\\kappa^* \\ge 0$ exists there. What survives every case that has a solution: a narrow-beam transmission line does not fix the absorbed fraction.")

# %% [markdown]
# ### R1. The zero-reflectance arithmetic
#
# Five of BR's sizes follow from their printed slopes, the mixture size of Eq. 15 from the sieve means, and the critical loading from Eq. 7 with their
# assumed size of 1 µm and thickness of 3 cm.

# %%
P = M.PRINTED
print(f"{'BR result':<40}{'printed':>9}{'recomputed':>12}")
for lab, key, res in (("Merck TiO2, um", "size_merck", "zrm_merck"), ("Degussa P25, um", "size_p25", "zrm_p25"),
                      ("Carlo Erba TiO2, um", "size_carlo", "zrm_carlo"), ("beads 90-105 um, um", "size_glass", "zrm_glass"),
                      ("bead mixture from the slope, um", "size_mix", "zrm_mix"), ("bead mixture from Eq. 15, um", "size_mix_eq15", "zrm_mix_eq15"),
                      ("critical loading, 1 um and 3 cm, g/L", "mcrit", "zrm_mcrit")):
    print(f"{lab:<40}{P[key]:>9}{B[res]:12.4f}")
    USED.add(res)
say("<<c1_count:d>> of <<#printed:d>> agree at the printed digits. BR note that the P25 and Carlo Erba sizes are below what their geometric optics allows (p. 4745).\n\n"
    "**Misprints and conflicts.** BR Eq. 5 prints $\\beta$ for $\\gamma$ in one numerator. BR Eq. 17 has one minus sign too many: as printed, a negative slope gives a negative size. "
    "The line drawn through the P25 points of BR Fig. 3 has a slope of -<<line_p25:.1f>> ± <<#slope_err:.1f>> m³/kg (own reading), the text prints -35; a line through the origin fitted to the pH 7 points gives "
    "-<<fit_ph7:.1f>>. The Carlo Erba line, read the same way, gives -<<line_carlo:.1f>> for a printed -95. The largest beads are 210-250 µm in BR's list (p. 4745) and 212-250 µm "
    "in the mixture (p. 4746). CA p. 183 gives a radius of 5.2 cm for a reactor of 10 cm and 212.4 cm³: that volume needs a *diameter* of 5.2 cm (<<volume_diameter:.1f>> cm³; "
    "with the radius <<volume_radius:.1f>> cm³). CA Eq. 44 has no factor $2\\pi$ where Eq. 3 with axial symmetry gives one; this page does not use it, a kinetics page must settle it.")

# %% [markdown]
# ### R2. Glass beads: does the size from the light follow the sieve size?

# %%
say("The model says optical size = sieve size. A single factor between them (another density or shape) would still be a pass. "
    "The smallest class needs a factor of at least <<glass_needed:.3f>> to reach its optical size from inside its sieve range; the largest class allows at most <<glass_allowed:.3f>>. "
    "The ratio is <<c2_ratio:.3f>>, so **no single factor fits all five classes**. A power law through the class means has exponent <<c3_centre:.2f>> where the model needs 1; "
    "over the <<#corners:d>> combinations of sieve limits it runs from <<c3_min:.2f>> to <<c3_max:.2f>>, and leaving out one class gives <<c3_loo_min:.2f>> to <<c3_loo_max:.2f>>. "
    "BR see the \"systematic trend\" too and offer two reasons: the transparency of the glass and an uneven particle concentration (p. 4746). The page names no cause. "
    "They call the model \"quantitatively validated\", \"at least for approximate calculations\" (p. 4746).\n\n"
    "**The mixture.** A slope that prints as -0.21 allows sizes from <<c4_window_lo:.1f>> to <<c4_window_hi:.1f>> µm. Eq. 15 gives <<zrm_mix_eq15:.1f>> µm with the sieve means and <<c4_optical:.1f>> µm with the "
    "optical sizes of the two classes: both inside. The mass mean, <<c4_mass:.2f>> µm and <<c4_mass_low:.0f>> µm at the lowest sieve limits, is outside. "
    "So the test supports the harmonic mean, and it cannot tell sieve sizes from optical sizes.")

# %%
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7))
f3 = DATA["fig3"]
for (s, mk, c, slope) in (("Merck", "s", "C0", 6.2), ("P25 pH 7", "^", "C1", 35.0), ("P25 pH 3", "v", "C2", None), ("Carlo Erba", "o", "C3", 95.0)):
    q = f3[f3.series == s]
    ax[0].plot(q.C_kg_m3, q.ln_GL_G0, mk, ms=4, color=c, label=s)
    if slope:
        x = np.array([0, min(0.44, 5 / slope)])
        ax[0].plot(x, -slope * x, "-", lw=0.8, color=c)
ax[0].set(xlabel="C (kg/m³)", ylabel="ln(G_L/G_0)", title="BR Fig. 3 (DIGITISED), printed slopes", ylim=(-5, 0.1))
for s, mk, slope in (("Fig. 4, 90-105 um", "o", 0.27), ("Fig. 6, mixture", "s", 0.21)):
    q = DATA["glass"][DATA["glass"].series == s]
    ax[1].plot(q.C_kg_m3, q.ln_GL_G0, mk, ms=4, label=s.replace("um", "µm"))
    ax[1].plot([0, 4 / slope], [0, -4], "k-", lw=0.7)
ax[1].set(xlabel="C (kg/m³)", ylabel="ln(G_L/G_0)", title="Glass beads (DIGITISED), printed slopes")
lo, hi, opt = (np.array(P[k]) for k in ("sieve_lo", "sieve_hi", "optical"))
mid = (lo + hi) / 2
ax[2].errorbar(mid, opt, xerr=[mid - lo, hi - mid], fmt="o", ms=5, capsize=3, label="BR, printed")
x = np.array([40, 260.0])
ax[2].loglog(x, x, "k-", lw=0.8, label="model: exponent 1")
ax[2].loglog(x, np.exp(np.polyval(np.polyfit(np.log(mid), np.log(opt), 1), np.log(x))), "--", label="power-law fit")
ax[2].set(xlabel="sieve size (µm), bars: sieve range", ylabel="optical size (µm)", title="Five bead classes")
for a in ax:
    a.legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### R3. The slab at the test condition
#
# P25 at marker 9 (coefficients DIGITISED) in 1.2 cm.

# %%
print("fractions of the entering light, eigenmodes (finite volumes agree, see Validation)")
print("g/L    t0      light      A        R        T      ZRM: A")
for c, tag in zip(C0.loadings, ("low", "mid", "high")):
    for i in M.INLETS:
        q = B["cases"][c, i]
        USED.update(f"T_{n}_{i}_{tag}" for n in "ART")
        USED.add("t0_" + tag)
        print(f"{c:<5g} {q['t0']:6.3f}  {'diffuse' if i == 'diff' else 'beam':<8}" + " ".join(f"{getattr(q['modes'], n):8.3g}" if n == "T" else f"{getattr(q['modes'], n):8.4f}" for n in "ART")
              + f"  {M.zrm_absorbed(q['t0'], i):8.5f}")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
e9 = F9.share("P25", 9)
for c, col in zip(C0.loadings, ("C0", "C1", "C2")):
    q = B["cases"][c, "col"]
    beta = q["t0"] / C0.thickness
    x = np.linspace(0, C0.thickness, 400)
    ax[0].semilogy(x, [e9 * beta * q["modes"].g(beta * v) for v in x], color=col, label=f"{c} g/L, RTE")
    ax[0].semilogy(x, beta * np.exp(-beta * x), "--", lw=0.9, color=col)
    s = M.fv(q["t0"], 1 - e9, 400, n_dir=16, inlet="col", phase="iso", cosine=0.0, stretch=1.0)
    tc = (s["t_f"][1:] + s["t_f"][:-1]) / 2
    ax[0].semilogy(tc[::25] / beta, e9 * beta * s["g"][::25], ".", ms=5, color=col)
ax[0].plot([], [], "k.", ms=5, label="finite volumes, 400 cells, not extrapolated")
ax[0].set(xlabel="depth (cm)", ylabel="LVREA / q0 (1/cm)", ylim=(1e-5, 60), title="Beam, P25 marker 9: RTE (lines), ZRM (dashed)")
load = np.linspace(0.005, 0.5, 80)
for i, ls in (("diff", "-"), ("col", "--")):
    t = [F9.thickness(9, c) for c in load]
    s = [M.slab(v, e9, i) for v in t]
    lab = "diffuse" if i == "diff" else "beam"
    ax[1].plot(load, [v.A for v in s], "C0" + ls, label=f"A, RTE, {lab}")
    ax[1].plot(load, [v.R for v in s], "C3" + ls, lw=0.9, label=f"R, RTE, {lab}")
    ax[1].plot(load, [M.zrm_absorbed(v, i) for v in t], "k" + ls, lw=0.9, label=f"A, ZRM, {lab}")
ax[1].set(xlabel="loading (g/L)", ylabel="fraction of the entering light", title="Loading: the plateau, 1.2 cm")
for a in ax:
    a.legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### R4. The plateau of the powder-marker pairs, and what separates Aldrich and P25

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
for a, i, lab in zip(ax, M.INLETS, ("diffuse light", "beam")):
    for b, mk in zip(M.BRANDS, ("*-", "d-", "o-")):
        a.plot(range(1, 11), [B["plateaus"][b, m, i] for m in range(1, 11)], mk, ms=6, label=b)
    a.axhline(1, color="k", ls="--", lw=0.9, label="ZRM")
    a.axvspan(7.8, 9.2, color="0.9", zorder=0)
    a.set(xlabel="marker of CA Fig. 9 (DIGITISED)", title=f"Plateau of the absorbed fraction, {lab}", ylim=(0, 1.05))
    a.legend(fontsize=7)
ax[0].set_ylabel("A, any loading")
plt.tight_layout(); plt.show()
say("With isotropic scattering the highest plateau is <<c10_diff:.3f>> (diffuse) and <<c10_col:.3f>> (beam), both for P25 at marker 2; with every reading error in the direction that helps, <<c10_corner:.3f>>. "
    "One marker to either side of the headline pair the plateau of P25 is <<p25_m7_diff:.3f>> (diffuse) and <<p25_m7_col:.3f>> (beam) at marker 7 and <<p25_m10_diff:.3f>> and <<p25_m10_col:.3f>> at marker 10, "
    "so the range of the message mostly reflects which marker the lamp peak is on. "
    "Markers 11 to 14 are left out: there P25 is drawn at zero absorption and hides the other two.\n\n"
    "CA find Aldrich better than P25 in their reactor, call it surprising because P25 has \"a higher absorption coefficient\", and name back scattering as \"responsible for the better performance of the "
    "Aldrich catalyst\" (p. 196). In their own Fig. 9 **P25 has the lower $\\kappa^*$ at markers 8, 9 and 10**, by <<c16_gap:.0f>> cm²/g or more (the reading error is <<#k_err:.0f>>). The curves cross at "
    "<<kappa_cross_A:.0f>>, <<kappa_cross_B:.0f>> or <<kappa_cross_C:.0f>> nm (readings A, B, C). Exchanging the coefficients one at a time splits the logarithm of the plateau ratio: scattering carries "
    "<<c17_last_m8:.0%>> to <<c17_first_m8:.0%>> of it at marker 8, <<c17_last_m9:.0%>> to <<c17_first_m9:.0%>> at marker 9 and <<c17_last_m10:.0%>> to <<c17_first_m10:.0%>> at marker 10 (the two "
    "orders of the exchange). So at these markers scattering is part of the cause, and the lower absorption coefficient is the rest.\n\n"
    "The plateau ratio P25/Aldrich for diffuse light is <<ratio_m6:.2f>>, <<ratio_m7:.2f>>, <<ratio_m8:.2f>>, <<ratio_m9:.2f>>, <<ratio_m10:.2f>> at markers 6 to 10. "
    "The two plateaus drawn in CA Fig. 27 (" + " and ".join(f"{v:.3f}" for v in DATA["fig27"].plateau_tau_A) + " for Aldrich and P25, DIGITISED) have the ratio <<fig27_ratio:.2f>>. That is a scale, not a test: Fig. 27 is for the whole lamp spectrum, two dimensions and glass walls, which the page cannot rebuild.")

# %% [markdown]
# ### R5. Which exponent, how thick, and where the light is absorbed

# %%
say("**Neither $\\beta$ nor $\\kappa$ belongs in the exponential.** Deep in the slab the light decays as $e^{-kx}$. Over the <<#pairs:d>> pairs $k$ is at most <<c13_k:.2f>> $\\beta$, and $\\kappa$ is at most "
    "<<c13_share_over_k:.2f>> $k$. Putting $\\kappa$ in the exponential, $A = 1-e^{-\\kappa L}$, errs both ways for a beam on P25 at marker 9: <<c14_low:+.0%>> at 0.1 g/L "
    "and <<c14_high:+.0%>> at 0.5 g/L. It leaves out the longer path of scattered light, which would make it too low, and the reflected light, which would make it too high.\n\n"
    "**\"4.6\".** BR's critical loading makes the slab 4.6 extinction lengths thick, for 1 % loss at the rear. With CA's scattering a beam loses <<c11_m8:.0%>> (marker 8) and <<c11_m9:.0%>> (marker 9) there. "
    "A 1 % rear loss needs $t_0$ = <<tau1_m8:.1f>> and <<tau1_m9:.1f>>, which is <<c12_m8:.2f>> and <<c12_m9:.2f>> times ln 100. That is the light in all forward directions; the unscattered beam itself is down to 1 % at 4.6.\n\n"
    "**The ZRM bounds the total, not the local rate.** BR call their model one of the bounds of the real situation (p. 4741). A photon must meet a particle before it is absorbed, so at equal extinction the ZRM cannot give less total absorption than the RTE; "
    "over the <<#pairs:d>> pairs at $t_0$ = 1, 5 and 20 the difference is at least <<zrm_excess_min:.2f>> of the entering light. The local rate is another matter (beam, 0.5 g/L): at the window the ZRM is "
    "<<c15_wall_m8:.1f>> (marker 8) and <<c15_wall_m9:.1f>> (marker 9) times the RTE; beyond $t$ = <<c15_cross_m8:.2f>> and <<c15_cross_m9:.2f>> it is lower. At marker 9 the RTE puts <<beyond_m9:.0%>> of the absorbed light beyond that depth, the ZRM <<beyond_zrm_m9:.0%>>; "
    "at marker 8 <<beyond_m8:.0%>> and <<beyond_zrm_m8:.0%>>.")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
t = np.linspace(0.05, 20, 200)
for m, col in ((8, "C0"), (9, "C1")):
    e = F9.share("P25", m)
    ax[0].plot(t, [M.slab(v, e, "col").A for v in t], col, label=f"RTE, marker {m}")
    ax[0].plot(t, M.zrm_absorbed(e * t), col + ":", label=f"exp(-κx), marker {m}")
    q = M.slab(F9.thickness(m, 0.5), e, "col")
    z = np.linspace(0, 10, 200)
    ax[1].semilogy(z, [e * q.g(v) for v in z], col, label=f"RTE, marker {m}")
    ax[1].plot(B[f"c15_cross_m{m}"], np.exp(-B[f"c15_cross_m{m}"]), "ko", ms=4)
ax[0].plot(t, M.zrm_absorbed(t), "k--", label="ZRM")
ax[0].axvline(4.6, color="0.6", lw=0.8)
ax[0].set(xlabel="optical thickness t0", ylabel="absorbed fraction A", title="P25, beam: total")
ax[1].semilogy(z, np.exp(-z), "k--", label="ZRM")
ax[1].set(xlabel="t = βx", ylabel="LVREA/(q0 β)", title="P25, beam, 0.5 g/L: local rate and the crossing")
for a in ax:
    a.legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### R6. The diffusion approximation: a catalyst slab in disguise

# %%
say("The P1 slab is a diffusion-reaction problem: with $D = 1/(3\\beta)$ and $k_r = \\kappa$ it is `B1.1`'s isothermal slab, here with Thiele modulus <<thiele:.2f>> at 0.1 g/L. For diffuse light and isotropic scattering its plateau is "
    "<<c21_min:.1%>> to <<c21_max:.1%>> too high over the <<#pairs:d>> pairs; for a beam the same formula is off by <<p1_beam_min:.0%>> to <<p1_beam_max:.0%>>. At 0.1 g/L it gives <<p1_A:.4f>> where the RTE gives <<T_A_diff_low:.4f>>. It is a cheap model for these powders "
    "and not for black ones: without scattering it returns a plateau of <<p1_black:.3f>>, more than all the light.")

# %% [markdown]
# ### R7. The transmission test revisited
#
# BR's P25 points (Fig. 3) beside CA's P25 coefficients (Fig. 9), both DIGITISED.

# %%
fig, ax = plt.subplots(figsize=(6.6, 4))
for s, mk in (("P25 pH 7", "^"), ("P25 pH 3", "v")):
    q = f3[f3.series == s]
    ax.plot(q.C_kg_m3, q.ln_GL_G0, mk, ms=5, label=f"BR, {s}")
c = np.linspace(0.002, 0.115, 60)
ax.plot(c, [M.ceiling(B["c18_ref"] * v * 5e-3) for v in c], "C3", label="whole hemisphere, no absorption, CA's σ* at marker 11")
ax.plot(c, [M.ceiling(B["c18_sigma"] * v * 5e-3) for v in c], "C3--", label="the same with the largest σ* that fits")
ax.plot(c, -c * 35.0, "k-", lw=0.8, label="narrow beam, printed slope of BR")
bA = sum(F9.at(366.0, "A")) * 5e-3
ax.plot(c, -c * bA, "k:", label="narrow beam, CA's β* at 366 nm (reading A)")
ax.set(xlabel="C (kg/m³)", ylabel="ln(G_L/G_0)", ylim=(-5, 0), title="P25 at 366 nm, 5 cm")
ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
say("**The two P25 suspensions differ, on the numbers drawn and printed.** If BR's detector saw a narrow beam, as they describe, their slope of -35 m³/kg is an extinction coefficient of <<beta_br:.0f>> cm²/g. "
    "CA's $\\beta^*$ of P25 at 366 nm is <<c19_A:.1f>>, <<c19_B:.1f>> or <<c19_C:.1f>> times that (readings A, B, C). BR do not print the detector's acceptance angle, so take the other extreme: a detector that collects the whole forward "
    "hemisphere, and no absorption at all. With isotropic scattering, BR's <<c18_points:d>> points with $C \\ge 0.02$ kg/m³ then allow $\\sigma^*$ up to <<c18_sigma:.0f>> cm²/g, "
    "<<c18_ratio:.2f>> of CA's " + f"{B['c18_ref']:.0f}" + " at marker 11 in reading A (<<c18_corner:.2f>> with every reading error pushed the other way); with CA's Eq. 14 it is <<alt_c18_ratio:.2f>>, with the forward-peaked function (CHOSEN, mean cosine 0.5) <<fwd_c18_ratio:.2f>>. "
    "The bound needs scattering that is not strongly forward: the ratio passes 0.5 at a mean cosine of <<c18_flip_half:.2f>> and 1 at <<c18_flip_one:.2f>> (<<c18_flip_one_corner:.2f>> with the reading errors). "
    "Without absorption the hemisphere reading would need a $\\sigma^*$ that rises from <<c18_sigma:.0f>> to <<c18_sigma_max:.0f>> cm²/g over the points, while a narrow beam needs nearly one coefficient: "
    "$-\\ln(G_L/G_0)/C$ is <<narrow_min:.0f>> to <<narrow_max:.0f>> m³/kg over the same points. With absorption the shape of the line cannot exclude it: isotropic scattering with an absorption share of <<#det_share:g>> (CHOSEN, close to the best share) and one $\\beta^*$ of "
    "<<fit_beta:.0f>> cm²/g fits $\\ln(G_L/G_0)$ with an rms of <<fit_wide:.3f>>, the narrow beam with <<fit_narrow:.3f>>. At the largest share that CA's coefficients give at 366 nm the isotropic fit is worse (<<fit_ca_iso:.3f>>), "
    "and with a mean cosine of 0.8 (CHOSEN) it is not (<<fit_ca_hg:.3f>>), at a $\\beta^*$ of <<fit_ca_hg_beta:.0f>> cm²/g, near CA's own <<fit_ca_beta:.0f>> for that share. So the suspensions need not differ if BR's detector was wide and the scattering strongly forward; BR describe a thin beam and a small detector. The page does not decide.\n\n"
    "**A straight line is no proof of a narrow beam.** Let the detector collect the whole forward hemisphere, for P25 at markers 8 and 9 and optical thicknesses of <<#det_lo:g>> to <<#det_hi:g>>. The line stays nearly straight (squared correlation "
    "<<det_r2_min:.4f>> or more), and its slope is <<det_slope_iso_min:.2f>> to <<det_slope_iso_max:.2f>> of the extinction coefficient for isotropic scattering and <<det_slope_hg_min:.2f>> to <<det_slope_hg_max:.2f>> at a mean cosine of 0.5.\n\n"
    "**What the line cannot see.** At 366 nm the absorption share of CA's P25 is <<c20_A:.4f>>, <<c20_B:.4f>> or <<c20_C:.4f>> (readings A, B, C): almost only scattering. Take BR's own extinction at 0.1 kg/m³ in 5 cm. "
    "The ZRM absorbs <<br_line_zrm:.0%>> of the beam. The RTE with the same extinction and CA's share absorbs <<br_line_A:.1%>>, <<br_line_B:.1%>> or <<br_line_C:.1%>>. The narrow-beam transmission is the same in all four.")

# %% [markdown]
# ### Do the verdicts depend on the phase function?

# %%
print("limits that the claims use, at three phase functions (forward: mean cosine 0.5, CHOSEN)")
print(f"{'claim':<6}{'quantity':<20}{'limits':<14}{'isotropic':>10}{'Eq. 14':>10}{'forward':>10}   holds")
for c, rules in M.VERDICTS.items():
    for n, a, b in rules:
        lim = "= 1" if a == b else (f"> {a:g}" if b is None else f"< {b:g}")
        v = [B.get(p + n, B[n]) for p in ("", "alt_", "fwd_")]
        print(f"{c:<6}{n:<20}{lim:<14}" + "".join(f"{x:10.3f}" for x in v)
              + f"   Eq. 14: {'yes' if B['alt_verdicts'][c] else 'no'}, forward: {'yes' if B['fwd_verdicts'][c] else 'no'}")
FAILED = ", ".join(c for c, h in B["fwd_verdicts"].items() if not h)
say("With CA's Eq. 14, <<alt_held:d>> of <<#verdicts:d>> verdicts that depend on scattering hold. With the CHOSEN forward-peaked function <<fwd_held:d>> of <<#verdicts:d>> hold; it fails " + FAILED + ". The two limits on the "
    "plateau are the fragile ones: the headline cases reach <<#limit:.2f>> at a mean cosine of <<c9_flip:.2f>>, and the highest of the <<#pairs:d>> pairs reaches 0.75 at <<c10_flip:.2f>>. "
    "So, with the coefficients of Fig. 9 kept, the ranges of the message need nearly isotropic or backward scattering in the forward-peaked family tried; the statement that a narrow-beam transmission line does not fix the absorbed fraction does not.")

# %% [markdown]
# ## Validation
#
# Orders are given by two definitions: from three levels among themselves (self-convergence), and from the error against a reference that is exact in depth.

# %%
print("finite volumes, 400-800-1600 cells, absorbed fraction A")
print("g/L   light     order (levels)  orders against the modes   extrapolated A   modes A")
for (c, i), q in B["cases"].items():
    print(f"{c:<5g} {'diffuse' if i == 'diff' else 'beam':<9} {q['order']:8.4f}        {q['exact'][0]:.4f}, {q['exact'][1]:.4f}          {q['fv']['A']:.8f}     {q['modes'].A:.8f}")
print("\nphoton tracking against the modes, marker 9, 0.1 g/L, two anisotropic phase functions")
for k, i, a, mc, se, f in B["mc_table"]:
    print(f"{k:<5} {'diffuse' if i == 'diff' else 'beam':<8} modes {a:.5f}, finite volumes {f:.5f} (here tracking {mc:.4f} +- {se:.4f})")

# %%
say("- **Depth.** The extrapolated finite volumes agree with the modes in $A$ and $R$ to better than 5e-6 relative (here " + f"{B['c5_gap']:.1e}" + ") at three loadings and both inlets. The self-convergence order of $A$ is <<c6_order_min:.3f>> to <<c6_order_max:.3f>>, first order as "
    "expected of upwind transport; against the modes it is <<c6_exact_min:.3f>> to <<c6_exact_max:.3f>>. The transmission at 0.5 g/L is not yet asymptotic on these grids (order <<order_T_last:.2f>>), so it is taken from the modes.\n"
    "- **Directions.** 8 against 16 per half range changes $A$ and $R$ by less than 1e-5 (here " + f"{B['c7_gap']:.1e}" + ").\n"
    "- **No scattering.** The finite volumes return $1-e^{-t_0}$ and $1-2E_3(t_0)$ to better than 1e-6 (here " + f"{B['c8_gap']:.1e}" + ") at $t_0$ = 1 and 5: the RTE for black particles is BR's Eq. 8 for a beam, as they note (p. 4743), and the page's diffuse form of it.\n"
    "- **Loading that varies with depth.** The loading rises <<#rise:g>>-fold from window to rear (P25, marker 9, beam). Finite volumes with $\\beta(x)$ agree with the modes at $t=\\int_0^x\\beta\\,dx$, "
    "in $A$, $R$ and the light absorbed in the front half of the depth, to better than 1e-6 (here " + f"{B['loading_gap']:.1e}" + ").\n"
    "- **Independent route.** The check table: integral equation, no directions, no pymrm; it includes the slab, the plateaus, the 1 % thickness, the crossing of the local rates and the limit without absorption.\n"
    "- **Limit without absorption.** Extrapolating to zero share, instead of using the share of $10^{-8}$ itself, removes a relative gap of <<limit_gap:.1e>> from the check value that is most sensitive to it.\n"
    "- **Decay constant.** The eigenvalue and the root of the transcendental equation agree to better than 1e-9 over the <<#pairs:d>> pairs.\n"
    "- **Other phase functions.** The modes with Eq. 14 and with the forward-peaked function against photon tracking, which uses neither directions nor an averaged phase function: the largest deviation in <<#tracked:d>> cases is below 4 standard errors (here "
    + f"{B['mc_z']:.1f}" + "). The finite volumes agree with the modes to better than 5e-6 (here " + f"{B['phase_gap']:.1e}" + "); they share the averaged phase function.\n"
    "- **P1.** pymrm's second-order diffusion operator: order <<c22_order:.3f>> from three levels, <<c22_exact_order:.3f>> against the closed form, extrapolated gap below 1e-6 (here " + f"{B['c22_gap']:.1e}" + ").\n"
    "- **Photon balance.** $A + R + T$ equals the inflow to better than 1e-12 (here " + f"{B['c23_balance']:.0e}" + "). The finite volumes conserve photons by construction, so this is an identity and tests only the coding.")

# %% [markdown]
# ### Claims and the break table
#
# Every number above is registered, each but the photon balance (an identity) with a defect or a competing reading that makes its own check fail.

# %%
CH = "chosen"
V = lambda r=1e-6: dict(rtol=r)
D9 = "rests on DIGITISED Fig. 9"
SPEC = [
    ("c1_count", "exact", dict(margin=B["c1_margin"], min_margin=0.05, note=f"of {N['printed']} printed results; margin in half units")),
    ("c2_ratio", "bound", dict(min=1.1, basis=CH, note="factor needed over factor allowed; 1 would be a fit")),
    ("c3_max", "bound", dict(max=0.9, basis=CH, note=f"largest exponent over {N['corners']} sieve corners; model 1")),
    ("c4_count", "exact", dict(margin=B["c4_margin"], min_margin=1.0, note="harmonic mean in twice, mass mean out; margin in um")),
    ("c5_gap", "bound", dict(max=5e-6, basis="tolerance", note=f"finite volumes against eigenmodes, A and R, {N['slabs']} cases")),
    ("c6_order_min", "bound", dict(min=0.95, max=1.01, basis="theory", note=f"self-convergence order of A, {N['slabs']} cases, smallest")),
    ("c6_order_max", "bound", dict(min=0.95, max=1.01, basis="theory", note="the same, largest")),
    ("c7_gap", "bound", dict(max=1e-5, basis="tolerance", note="8 against 16 directions per half range")),
    ("c8_gap", "bound", dict(max=1e-6, basis="tolerance", note="no scattering, closed forms, t0 = 1 and 5")),
    ("c9_max", "bound", dict(max=M.C9_LIMIT, basis=CH, note="P25, markers 8 and 9, both inlets; " + D9)),
    ("c10_max", "bound", dict(max=0.75, basis=CH, note=f"largest of {N['pairs']} plateaus, both inlets; " + D9)),
    ("c11_min", "bound", dict(min=0.05, basis=CH, note="rear loss at t0 = 4.6, markers 8 and 9; " + D9)),
    ("c12_min", "bound", dict(min=1.5, basis=CH, note="t0 for 1 % rear loss over ln 100; " + D9)),
    ("c13_share_over_k", "bound", dict(max=0.5, basis=CH, note=f"kappa/k, {N['pairs']} pairs; " + D9)),
    ("c13_k", "bound", dict(max=0.9, basis=CH, note=f"k/beta, {N['pairs']} pairs; " + D9)),
    ("c14_low", "bound", dict(max=-0.2, basis=CH, note="exp(-kappa x) at 0.1 g/L; " + D9)),
    ("c14_high", "bound", dict(min=0.5, basis=CH, note="exp(-kappa x) at 0.5 g/L; " + D9)),
    ("c15_wall_min", "bound", dict(min=5.0, basis=CH, note="ZRM over RTE at the window; " + D9)),
    ("c15_roots", "exact", dict(note="crossings of the local rates, scan of the whole slab")),
    ("c16_gap", "bound", dict(min=5 * ERR["kappa"], basis=CH, note="cm2/g, 5 reading errors; DIGITISED Fig. 9")),
    ("c17_min", "bound", dict(min=0.4, max=0.95, basis=CH, note="part of scattering, markers 8-10, both orders; " + D9)),
    ("c17_max", "bound", dict(min=0.4, max=0.95, basis=CH, note="the same, largest")),
    ("c18_ratio", "bound", dict(max=0.5, basis=CH, note="isotropic; DIGITISED BR Fig. 3 and CA Fig. 9")),
    ("c19_min", "bound", dict(min=5.0, basis=CH, note="beta* CA over BR, smallest of readings A, B, C")),
    ("c20_max", "bound", dict(max=0.05, basis=CH, note="share at 366 nm, largest of readings A, B, C")),
    ("c21_min", "bound", dict(min=0.0, max=0.05, basis=CH, note=f"P1 plateau error, {N['pairs']} pairs, smallest")),
    ("c21_max", "bound", dict(min=0.0, max=0.05, basis=CH, note="the same, largest")),
    ("c22_order", "bound", dict(min=1.95, max=2.05, basis="theory", note="P1 in pymrm, 100-200-400 cells")),
    ("c22_gap", "bound", dict(max=1e-6, basis="tolerance", note="P1 in pymrm, extrapolated, against the closed form")),
    ("c23_balance", "bound", dict(max=1e-12, basis="identity", structural=True, note="holds by construction in finite volumes")),
    ("k_gap", "bound", dict(max=1e-9, basis="tolerance", note="eigenvalue against the transcendental equation")),
    ("zrm_excess_min", "bound", dict(min=0.0, basis="theory", note=f"ZRM minus RTE, absorbed fraction, {N['pairs']} pairs, 3 thicknesses")),
    ("hl_numeric", "bound", dict(max=1e-5, basis="tolerance", note="headline with 8 directions, or twice the thickness")),
    ("mc_z", "bound", dict(max=4.0, basis=CH, note=f"standard errors, seeded photon tracking, {N['tracked']} cases")),
    ("phase_gap", "bound", dict(max=5e-6, basis="tolerance", note=f"finite volumes (8 directions) against modes (16), {N['tracked']} cases")),
    ("alt_held", "exact", dict(margin=B["alt_margin"], min_margin=0.02, note=f"of {N['verdicts']} verdicts, CA Eq. 14; relative margin")),
    ("fwd_held", "exact", dict(margin=B["fwd_margin"], min_margin=0.02, note=f"of {N['verdicts']} verdicts, forward-peaked, CHOSEN")),
    ("det_slope_max", "bound", dict(max=0.5, basis=CH, note="slope seen by a hemisphere detector over beta, markers 8 and 9; " + D9)),
    ("loading_gap", "bound", dict(max=1e-6, basis="tolerance", note="loading that rises with depth: finite volumes in x against modes in t")),
    ("c18_points", "exact", dict(note="points of BR Fig. 3 with C of 0.02 kg/m3 or more")),
]
_have = {n for n, _, _ in SPEC}
_loose = {"limit_gap": 0.03, "fit_beta": 1e-4, "fit_ca_hg_beta": 1e-4, "line_p25": 1e-3, "line_carlo": 1e-3, "fit_ph7": 1e-3, "c9_flip": 1e-5, "c10_flip": 1e-5, "sigma_flip": 1e-5, "wall_flip": 1e-5, "refit_sim_flip": 1e-5, "refit_cell_flip_lo": 1e-5, "refit_cell_flip_hi": 1e-5,
          "c18_flip_half": 1e-5, "c18_flip_one": 1e-5, "c18_flip_one_corner": 1e-5, "c18_sigma_max": 1e-4, "c22_exact_order": 1e-4,
          "c6_exact_min": 1e-3, "c6_exact_max": 1e-3, "order_T_last": 1e-3, "T_T_diff_high": 1e-5, "T_T_col_high": 1e-5}
SPEC += [(n, "value", V(_loose.get(n, 1e-6))) for n in sorted(USED - _have)]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)

# %%
R = replace
ROWS = [  # (label, configuration, studies rerun)
    ("alpha/gamma = 1 instead of 2/3", R(C0, shape=1.0), ("zrm",)),
    ("largest bead class of the mixture 210-250 um", R(C0, mix_classes=((90.0, 105.0), (210.0, 250.0))), ("zrm",)),
    ("reactor length 12 cm instead of 10 cm", R(C0, reactor_length=12.0), ("zrm",)),
    ("optical sizes set to the sieve means", R(C0, optical_from="sieve"), ("zrm", "glass")),
    ("mixture slope -0.19 instead of -0.21", R(C0, mix_slope=0.19), ("zrm",)),
    ("0.1 % of the scattering lost, finite volumes only", R(C0, fv_scatter=0.999), ("ladder", "photons", "loading")),
    ("loading that varies: modes at t0 x/L instead of the integral of beta", R(C0, load_depth="x"), ("loading",)),
    ("uniform grid of 25, 50 and 100 cells", R(C0, ns=(25, 50, 100), stretch=np.inf), ("ladder",)),
    ("slab of 1.0 cm instead of 1.2 cm", R(C0, thickness=1.0), ("ladder", "p1")),
    ("2 against 4 directions per half range", R(C0, n_dir_low=2), ("directions", "headline")),
    ("albedo 0.01 in the check without scattering", R(C0, omega_none=0.01), ("none",)),
    ("Aldrich coefficients in place of P25", R(C0, p25_as="Aldrich"), ("plateaus", "headline")),
    ("every sigma* divided by 4", R(C0, sigma_scale=0.25), ("ladder", "plateaus", "causes", "headline")),
    ("kappa* of P25 10 % high", R(C0, kappa_p25=1.1), ("plateaus", "causes", "headline", "beam", "flip", "transmission", "margins", "refit")),
    ("sigma* of P25 given to Aldrich", R(C0, equal_sigma=True), ("causes",)),
    ("no scattering", R(C0, share=1.0), ("beam", "p1")),
    ("absorption share 0.5", R(C0, share=0.5), ("beam",)),
    ("absorption share 0.9", R(C0, share=0.9), ("beam", "detector")),
    ("every sigma* divided by 1000 in the decay constant", R(C0, sigma_scale=1e-3), ("exponent",)),
    ("Eq. 14 in the modes, isotropic closed form", R(C0, phase="eq14"), ("exponent",)),
    ("kappa exp(-beta x) as the simple model", R(C0, simple="kappa_front"), ("beam",)),
    ("kappa exp(-kappa x) as the simple model", R(C0, simple="kappa"), ("beam",)),
    ("path of 1 cm in the transmission test", R(C0, path_cm=1.0), ("transmission",)),
    ("slope of Carlo Erba (-95) for P25", R(C0, slope_br=95.0), ("transmission",)),
    ("330 nm instead of 366 nm", R(C0, wavelength=330.0), ("transmission", "detector")),
    ("only points with C of 0.03 kg/m3 or more", R(C0, window=0.03), ("transmission", "detector")),
    ("all points of Fig. 3", R(C0, window=0.0121), ("transmission", "detector")),
    ("concentration axis of Fig. 3 read 2 % off", R(C0, conc_scale=1.02), ("transmission", "hemisphere")),
    ("limit without absorption from a share of 1e-7", R(C0, limit_share=1e-7), ("limit",)),
    ("P1 face coefficient 1/3 instead of 1/6", R(C0, marshak=1 / 3), ("p1",)),
    ("P1 face coefficient 1/3, pymrm route only", R(C0, marshak_fv=1 / 3), ("p1",)),
    ("P1 unknowns placed at 0.4 of their cells", R(C0, p1_centre=0.4), ("p1",)),
    ("forward-peaked, mean cosine 0.7, for Eq. 14", R(C0, alt_phase=("hg", 0.7)), ("phase",)),
    ("sensitivity: mean cosine 0.3 instead of 0.5", R(C0, hg_cosine=0.3), ("forward", "headline", "refit", "detector")),
    ("sample cell of the refit lit by diffuse light, not a beam", R(C0, cell_inlet="diff"), ("refit",)),
    ("mean cosine 0.4 in the photon tracking only", R(C0, mc_cosine=0.4), ("photons",)),
    ("window returns 20 % instead of 10 %", R(C0, wall=0.2), ("headline",)),
    ("Fig. 27 plateau of Aldrich read as 0.50", R(C0, fig27_aldrich=0.50), ("plateaus",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = M.run(cfg, only, DATA)
    for name, kind, opt in SPEC:
        if name in Db and not opt.get("structural"):
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect or competing reading':<56} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<56} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by one row or more; open: {', '.join(_open) or 'none'} (the balance is structural)")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That the zero-reflectance model is wrong for black particles, or that BR missed the point. A cause for the trend of the glass beads or for the
# difference between the two P25 suspensions. That CA's Figs. 22 to 27 are reproduced. Anything about a whole lamp spectrum, a reaction rate or an optimum loading. That a plateau is a
# reactor efficiency: a real reactor has walls that send light back. Anything about BR's second paper, which was not consulted.

# %% [markdown]
# ## What pymrm adds
#
# The model is linear and could be solved without pymrm; the eigenmodes are more accurate. pymrm supplies the transport operator per direction with its own boundary condition,
# the in-scattering block, a flux form whose photon balance closes, the P1 slab, and the order and root checks. The finite-volume form carries over to a composition, so an absorption share, that varies with depth, which the
# eigenmodes as written do not. A loading of one powder that varies with depth needs neither: the share stays constant and the solution holds in $t=\int_0^x\beta\,dx$.
#
# Not new here: that the absorbed light levels off with the loading. BR explain with their model the plateau that earlier authors measured in the reaction (p. 4742). CA print it for their reactor ("the photon absorption rate reaches a plateau", p. 195, Fig. 26) and draw the absorbed fraction with its
# plateaus for Aldrich and P25 (Fig. 27, p. 196). BR announce for their Part 2 "a quantitative assessment of the approximations incurred by the ZRM model" when scattering is noticeable (p. 4746); that paper was not
# consulted. BR note that the RTE without scattering gives their model (p. 4743). The page adds the comparison with scattering, the plateaus per marker for a slab without walls, the phase-function tests with coefficients kept and refitted, and the P1 slab.

# %% [markdown]
# ## Reuse
#
# - **Do not take the absorbed light from a transmission line.** It gives $\beta$, and only when the detector does not see scattered light: a detector that collects
#   the whole forward hemisphere also gives a nearly straight line, with a slope less than half of $\beta$ for P25 at markers 8 and 9 (R7). The absorption share needs a second measurement, such as CA's diffuse transmittance with an integrating sphere (p. 176), and a phase function.
# - **Another powder:** `plateau(share, inlet)` needs $\kappa/\beta$ and a phase function (isotropic unless `cfg` is given); `slab(t0, share, inlet)` gives $A$, $R$, $T$ and the local rate.
# - **State the phase function.** Isotropic, Eq. 14 or a Henyey-Greenstein form with a mean cosine: `Config(phase=..., cosine=...)`. The plateau is sensitive to it.
# - **A quick estimate** for diffuse light, isotropic scattering and a small absorption share: the P1 plateau $4s/(3+2s)$, $s = \sqrt{3\kappa/\beta}$. For a beam it is too low (R6).
# - **Loading of one powder that varies with depth:** use `slab` unchanged, with $t=\int_0^x\beta\,dx$ and $t_0=\int_0^L\beta\,dx$. The local rate per volume is $\kappa(x)\,g(t(x))\,q_0$, with $\kappa$ at that depth.
# - **Composition that varies with depth:** give `SlabRTE` a function of $t$ for `omega`, the scattered share $1-\kappa/\beta$ (`slab` takes the absorbed share $\kappa/\beta$; neither checks which one it gets). With a jump in it the convergence is irregular: refine until the answer stands still.
# - **Related pages:** `B1.1` (the same slab as diffusion and reaction), `B1.6` (the operator with heat), `H1.1` (another transport model with flux conditions at both faces).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

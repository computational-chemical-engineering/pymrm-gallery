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
# title: "Visan et al. (2019): how diffusion changes the order in light intensity of a photocatalytic film"
# description: "Light absorption, diffusion and laminar flow in a coated photocatalytic channel. In 120 computed cases of a liquid channel 100 µm high, with light that decays over 1 µm and a rate proportional to the light and to the reactant concentration, the order in light falls from about 3/4 to below 1/3 over the decade of light around order 1/2."
# categories: [sec:J, struct:S3, struct:S6, struct:S7, tier:T2, data:tier6]
# date: 2026-12-23
# ---
#
# # Visan et al. (2019): how diffusion changes the order in light intensity of a photocatalytic film
#
# **Catalog ID:** `J6.8` · **Structures:** `S3`, `S6`, `S7` · **Tier:** T2
#
# The *order in light intensity* of a photocatalyst, a solid that uses light to drive a reaction, is 1 when the rate
# is proportional to the light and 1/2 when it follows the square root of the light. Recombination of the charges that
# the light makes is a known reason for 1/2; Visan et al. (2019) name slow diffusion of the reactant as another
# possible explanation of orders that vary with the light, and this page computes its effect for a rate proportional
# to the light and to the reactant concentration. **With a laminar liquid channel 100 µm high above a photocatalytic
# film, diffusion takes the order from about 3/4 to below 1/3 within the decade of light around order 1/2, and on
# towards zero.** Diffusion inside the film alone, lit from the liquid side, stops at 1/2, the textbook limit of
# strong diffusion limitation in pores. In the channel, over that decade, the rate constant calculated from the conversion stays
# within 9 % of a power law with an exponent close to 1/2, so a short series of scattered data can pass for a
# square-root law.
#
# In numbers, the order is the slope of ln(rate) against ln(intensity); it is 0 when more light changes nothing. For the channel
# with a first-order rate, the rate is here the rate constant that follows from the conversion, $-\ln(1-\text{conversion})$.
#
# **Conditions of these numbers.** The intrinsic order is 1. The channel is 100 µm high with one coated wall, the
# light decays by a factor e over 1 µm in the porous layer (its *decay length*), the layer is 0.3 to 10 decay lengths
# thick and lit from either side, the effective diffusivity of the layer is 0.045 to 0.55 of that in the liquid, and
# $D x/(\bar u H^2)$ is 0.01 to 1. The decade is centred on the intensity at which the order is 1/2. When the reactant saturates the
# catalyst the fall is steeper in the cases of section R5 (adsorption constant times feed concentration of 1 and 10), and
# the 9 % does not hold in the one channel case computed there at 10. Nothing here is measured: the paper prints equations
# and no kinetic data. An order between 1/2 and 1 also follows from recombination alone when traps or doping
# take part, so such an order is no proof of diffusion (section R6). A film lit through its support can take the order
# below 1/2 without any liquid above it, and returns to 1/2 at high light (section R2). For a thick layer lit through its support the order
# can rise again for a while beyond the decade before it goes to zero (section R3).

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J6.8-visan-photocatalytic-film-light-order"  # equals the page directory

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
# Imports. pymrm (in model.py): construct_grad, construct_div, construct_interface_matrices, NumJac, newton,
# checks.observed_orders and checks.find_roots. scipy: Bessel functions, Galerkin modes, the second routes.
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
# A photocatalyst absorbs light, which makes electrons and holes; a hole that reaches the surface can oxidise a
# reactant, and a hole that meets an electron is lost. If holes are lost in pairs with electrons and few of them
# react, their number grows with the square root of the light, and so does the rate. Visan et al. summarise this
# (p. 5350) and add: "The transition of the exponent from 0.5 to 1 is explained by the competition between
# electron-hole recombination and photocatalytic reactions", an assumption that they find "unreliable" at
# quantum efficiencies of "less than 1%". (The sentence does not name the assumption; the page reads it as that competition.) For
# the rate that they take from Nielsen et al., proportional to the product of holes and electrons (Eqs. 1 to 3), the order
# is 1; the review concludes that for ideal intrinsic semiconductors the rate is linear in light "if mass transfer is accurately
# accounted for" (p. 5355). Nielsen et al. also allow a constant order below 1, as a property of the material (pp. 5350 and 5351). For the orders found
# in the literature Visan et al. give "another possible explanation": at high intensity the reaction is fast and diffusion
# prevails (p. 5351). They support it with another paper of their group, not consulted here, in which the order remains 1
# over a wide range of light once transport is modelled. From Nielsen et al. they report an apparent order that falls to an asymptotic value as the catalyst gets thicker.
#
# This page puts numbers on that explanation. How low does diffusion push the order, how fast, and could one tell
# from a measured line? Both ends are textbook results: a rate limited by transport from the liquid does not depend
# on the light, and strong diffusion limitation inside a film gives order 1/2. The second also follows from the review for even light: the flux of
# Eq. 8 goes as $\phi\tanh\phi$, and $\phi^2$ is proportional to the light (Eq. 18, $\gamma=1$). The page computes how the order gets
# there when the light decays in the film and a channel lies above it.

# %% [markdown]
# ## The published model
#
# **Layer (Eqs. 6 and 18).** In a porous layer of thickness $\delta$ the reactant diffuses and reacts in first order,
#
# $$D_{eff}\frac{d^2c}{dy^2} - k(y)\,c = 0,\qquad D_{eff} = D\,\frac{\epsilon}{\tau},$$
#
# with no flux at the support, $y=-\delta$, and $c=c_s$ at the liquid face, $y=0$. The light follows Lambert-Beer,
# and the local rate constant follows the light to the power $\gamma$. The modified Thiele modulus (Eq. 18) holds the
# constant $k_f$ at the lit face: $\phi^2 = k_f\delta^2/D_{eff} \propto \Phi_0^{\gamma}$. The page takes $\gamma = 1$, the
# paper's conclusion for ideal intrinsic semiconductors (p. 5355).
#
# **Effectiveness factor (Eq. 17).** With $z_0 = 2\phi/(\gamma\alpha\delta)$ and $z_\delta = z_0 e^{-\gamma\alpha\delta/2}$, the form that solves
# Eq. 6 with this light is
#
# $$\eta = \frac{1}{\phi}\,\frac{K_1(z_\delta)\,I_1(z_0) - I_1(z_\delta)\,K_1(z_0)}{K_1(z_\delta)\,I_0(z_0) + I_1(z_\delta)\,K_0(z_0)}.$$
#
# Two terms of Eq. 17 as printed do not follow from the balance that the paper states: the factor in front is
# printed as $-1/\delta$ where $-1/\phi$ follows, and the argument of the second $K_1$ has the denominator $\gamma\alpha$ where
# $\gamma\alpha\delta$ follows. Section R1 gives the evidence.
#
# **Film and plug flow (Eqs. 10 to 14).** A stagnant film with coefficient $k_m$ in series, Carberry's criterion
# $\eta k/(k_m A) < 0.1$, and an apparent constant from $c_b = c_0\,e^{-k_{app}x/u}$. Eq. 13 is printed as $u\,dc_b/dx = r$;
# with $r$ the consumption, as in Eq. 6, the printed solution needs $-r$. For a film on a wall, $k_{app}$ of Eq. 14 has to be multiplied
# by $\delta/H$, the catalyst volume per liquid volume. Eqs. 11 and 14 carry $\phi\tanh\phi$, which holds for even light; with decaying light it is $\phi^2\eta$.
#
# | Symbol | Meaning | In `model.py` |
# |---|---|---|
# | $\gamma\alpha\delta$ | layer thickness in decay lengths | `L` |
# | $\phi/(\gamma\alpha\delta)$ | square root of the light, scaled | `Lam` |
# | $K_L/(D_{eff}\gamma\alpha)$ | uptake of the layer, $\phi^2\eta/(\gamma\alpha\delta)$ | `uptake` |
# | $D x/(\bar u H^2)$ | length of the channel, scaled | `X` |
# | $D_{eff}/D$ | diffusivity ratio $\epsilon/\tau$ | `ratio` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Printed.** A porosity of 0.45 and a decay length of "∼1 μm" (p. 5355); quantum efficiencies "less than 1%" (p. 5350);
# Carberry's 0.1 (Eq. 12, p. 5354). Page 5353 also gives an absorption coefficient of 0.023 1/nm at 300 nm for a porous layer with a *solid*
# fraction of 0.45, a decay length of 43 nm. All results depend on lengths relative to the decay length, and a shorter one gives the liquid more
# weight. The page uses 1 µm; the verdicts of the scan also hold at 43 nm (section R3).
#
# **Not printed, CHOSEN by the page.** The tortuosity (1 and 10, so that $D_{eff}/D$ runs from 0.045 to 0.55 with porosities 0.45 and 0.55);
# the channel height, 100 µm; the scaled length $X$ = 0.01, 0.1 and 1; the layer thickness, 0.3, 1, 3, 5 and 10 decay lengths.
# The paper does not name the lit side. Its Thiele modulus puts the full light at the liquid face, and Eq. 17 is the
# solution for that case. The page computes both sides.
#
# **Assumed.** Steady state; one coated wall; a parabolic velocity profile; no diffusion along the flow; the same
# concentration in the liquid and in the pore mouth; exponential light without back-scattering, even over the film.
# The second routes share these assumptions, so no check on this page tests them.
#
# **Order.** Unless stated otherwise the order is that of the rate constant from $-\ln(1-\text{conversion})$, which is
# meaningful for a rate of first order in the reactant.

# %%
C0 = M.Config()
cases = len(M.SIDES) * len(M.CASES_L) * len(M.CASES_RATIO) * len(M.CASES_X)
print(f"scan: {len(M.SIDES)} lit sides x {len(M.CASES_L)} thicknesses x {len(M.CASES_RATIO)} diffusivity ratios x {len(M.CASES_X)} lengths = {cases} cases")
print("decay length for 0.023 1/nm:", f"{1 / 0.023:.1f} nm")

# %% [markdown]
# ## The data
#
# The page has no measured and no digitised data. The review prints no rate, conversion or order as data: Table 1
# holds formulas, and Figs. 1 to 4 show optics taken from other papers. The page's check values are in two small tables.

# %%
for name in ("check_values.csv", "check_values_channel.csv"):
    print(f"{name}: {len(load_data(name, page=PAGE))} rows. {cite_data(load_meta(name, page=PAGE))}")
_t = [load_data(n, page=PAGE) for n in ("check_values.csv", "check_values_channel.csv")]
_lines = int(_t[1]["name"].str.startswith("lines_").sum())
say("Two small tables hold check values: <<a:d>> rows from separate SciPy scripts and <<b:d>> from the method of lines in `model.py`, on finer grids. "
    "The page is compared with them before the first result.", a=len(_t[0]) + len(_t[1]) - _lines, b=_lines)
CHECK = assert_check_values(M.check_quantities(), page=PAGE)

# %% [markdown]
# ## PyMRM implementation
#
# `CoatedChannel` holds the layer and the channel as two domains in one operator, with the light and the reaction in the layer
# and the flow in the channel:
#
# $$0 = \frac{D_{eff}}{D}\,\frac{\partial^2 c}{\partial y^2} - \kappa\,w(s)\,r(c)\ \ (\text{layer}),\qquad
#   6y(1-y)\frac{\partial c}{\partial X} = \frac{\partial^2 c}{\partial y^2}\ \ (\text{channel}).$$
#
# - **Common face:** `construct_interface_matrices` imposes equal concentration and equal flux, with the ratio $D_{eff}/D$ in the flux condition.
#   Support and far wall: no flux.
# - **Light:** the mean over each cell, not the value at a face or centre.
# - **Rate:** any function of $c$. `NumJac((2n, 1))` differentiates it, and `newton` with `bounds=(0, inf)` and
#   `damping="monotone"` solves each stage; every solve is checked for success.
# - **Flow:** an implicit two-stage march of second order (SDIRK2), with steps that grow from the inlet. For a first-order rate `exact_march`
#   integrates along the channel exactly instead (a sum over the modes of the operator), which separates the error across the channel from the error along it.
# - **Grid:** cells stretched to the common face on both sides.

# %%
demo = M.CoatedChannel(40, rate=M.saturating(10.0))
_g = 0.1 * 0.01
_f = np.where(demo.m > 0, _g, 1.0)


def _stage(u):
    r, jr = demo._reaction(u, demo.strength(1.0))
    return demo.m * (u - 1) - _f * (demo.A @ u - r), M.sp.diags_array(demo.m[:, 0], format="csc") - M.sp.diags_array(_f[:, 0], format="csc") @ (demo.A - jr)


_jac = checks.check_jacobian(_stage, np.linspace(0.3, 0.9, 80)[:, None])
assert _jac["ok"]
print(f"check_jacobian of one implicit stage: relative mismatch below 1e-4 (here {_jac['max_rel_error']:.1e})")
B, TIMES = {}, {}
for study in M.STUDIES:
    _s = time.time()
    B.update(M.run(C0, [study]))
    TIMES[study] = time.time() - _s
_two = dict(order_decade_low=M.Film().span(1)["low"], order_decade_high=M.Film().span(1)["high"],
            misfit_decade=M.Film().span(1)["misfit"], misfit_two_decades=M.Film().span(2)["misfit"],
            lines_low_K1=B["ch_low_1"], lines_high_K1=B["ch_high_1"], lines_low_K10=B["ch_low_2"], lines_high_K10=B["ch_high_2"])
CHECK2 = assert_check_values(_two, "check_values_channel.csv", page=PAGE)

# %% [markdown]
# ## Results
#
# ### R1. Eq. 17, repaired
#
# The pymrm layer solves Eq. 6 with the decaying light directly, at 12 points ($\phi$ = 0.5, 2 and 5; four pairs of
# $\alpha$ and $\delta$). Each reading of Eq. 17 is divided by that solution.

# %%
print("reading of Eq. 17 (lengths in micrometres)      largest factor off, 12 points")
for t, k in (("as printed", "c3_printed"), ("prefactor -1/phi only", "c3_prefactor_only"), ("argument with delta only", "c3_argument_only")):
    print(f"  {t:<44} {B[k]:.4g}")
print(f"  {'both':<44} 1 + less than 1e-6 (here {B['c1_gap']:.1e})")
say("With both terms repaired the formula and the solved layer agree to better than one part in a million at all 12 points. With one repair or none, "
    "the formula is off by a factor of at least <<m:.0f>> at some point. As printed its value also depends on the unit of length: "
    "at $\\phi$ = 2, a decay length of 2 µm and a layer of 4 µm it is <<u:.1e>> times larger in metres than in micrometres. The repaired form is for light from the "
    "liquid side. At low light it tends to $(1-e^{-\\gamma\\alpha\\delta})/(\\gamma\\alpha\\delta)$ and not to 1, because it counts the loss of light in "
    "the layer as well as that of reactant. (This says nothing about the paper from which the review took the formula; the page did not consult it.)",
    m=B["c3_least_miss"] + 1, u=B["c2_unit_ratio"])

# %% [markdown]
# ### R2. The layer alone, lit from either side
#
# For a rate of first order in the reactant, and with $c$ relative to the liquid outside,
#
# $$n = \frac{d\ln K}{d\ln\Phi_0} = \frac{\int w\,c^2\,ds}{\int w\,c\,ds}:$$
#
# the order is the mean relative concentration at which the molecules react. (Derived here; it holds for the layer and for a layer
# below a film, not for the channel. The uptake is the minimum over all profiles of $\int (D_{eff}c'^2 + k c^2)\,ds$, so its derivative to $k_f$ is $\int w c^2 ds$.)
# An order below 1/2 then says that the average molecule reacts where less than half of the reactant is left.

# %%
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
t = np.linspace(np.log(1e-3), np.log(1e6), 400)
for ax, side in zip(axs, M.SIDES):
    for L_, col in ((1.0, "C0"), (3.0, "C1"), (10.0, "C3")):
        ax.semilogx(np.exp(t), M.order_layer(np.exp(t / 2), L_, side), color=col, label=f"layer / decay length = {L_:g}")
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set(xlabel="light intensity (scaled, $k_f/(D_{eff}\\gamma^2\\alpha^2)$)", ylim=(0, 1.02), title="light from the liquid" if side == "liquid" else "light through the support")
axs[0].set_ylabel("order in light")
axs[0].legend()
fig.tight_layout()
plt.show()
say("**Light from the liquid side:** the order falls from 1 towards 1/2 and stays above it over the whole range computed (0.1 to 40 decay lengths, nine decades of light; lowest <<lo:.4f>>, at "
    "the strongest light). With thickness it reaches an asymptote, as the review reports from Nielsen et al.: at a scaled intensity of 1 it is <<a:.4f>> for 1 decay length and <<b:.4f>> for 10, within <<d:.0e>> of the value at 40.",
    lo=B["c5_lowest"], a=B["front_L1"], b=B["front_L10"], d=2e-5)
assert 0 < B["c5_asymptote"] < 2e-5
say("**Light through the support:** the reactant has to cross the dark part of the layer to reach the light. At the same intensity the order is <<a:.3f>>, <<b:.3f>> and <<c:.3f>> for 1, 3 and 10 decay lengths, "
    "with no asymptote among these. The lowest order over the light is <<m3:.3f>> for 3 and <<m5:.3f>> for 5 decay lengths, and it reaches 0.45 at a thickness of <<L:.3f>> decay lengths (searched from 0.8 to 4). "
    "At high light the order returns to 1/2. The panels differ in the lit side alone: the layer passes 1/2 when lit through its support and not when lit from the liquid.",
    a=B["back_L1"], b=B["back_L3"], c=B["back_L10"], m3=B["back_min_L3"], m5=B["back_min_L5"], L=B["c6_L"])

# %% [markdown]
# ### R3. The channel: the order over one decade of light
#
# The channel adds the liquid. The scan covers the 120 cases listed above; for each one the light at which the
# order is 1/2 is found as a root (it is crossed once in every case), and the order is read half a decade below and
# above it. All numbers over the scan are for a rate of first order in the reactant and hold over the cases computed.

# %%
named = M.Film()
c0 = named.half()
d = np.linspace(-2, 2, 161)
fig, ax = plt.subplots(figsize=(6.8, 4.3))
curves = np.array([r.order(r.half() + d * M.DECADE) for r in M.case_films()])
ax.fill_between(d, curves.min(0), curves.max(0), color="C0", alpha=0.25, label=f"{len(curves)} channel cases")
ax.plot(d, named.order(c0 + d * M.DECADE), "C0", label="named case")
ax.plot(d, 1 / (1 + 10**d), "k:", label="liquid film alone, $1/(1+I/I_{1/2})$")
ax.axhline(0.5, color="C3", lw=1, ls="--", label="square root of the light")
ax.axvspan(-0.5, 0.5, color="0.9", zorder=0)
ax.set(xlabel="log10 of light intensity over that at order 1/2", ylabel="order in light", ylim=(0, 1), title="In the channel the order passes 1/2 (first-order rate)")
ax.legend()
fig.tight_layout()
plt.show()
say("**Over one decade of light centred on order 1/2 the order falls from between <<a:.3f>> and <<b:.3f>> to between <<c:.3f>> and <<d:.3f>>** (<<n:d>> cases). In the named case "
    "($D_{eff}/D$ = 0.045, 5 decay lengths, light from the liquid side, $X$ = 0.01) it falls from <<e:.3f>> to <<f:.3f>>. The order stays between 0.45 and 0.55 over a factor of <<w1:.2f>> to <<w2:.2f>> in light, "
    "and between 0.40 and 0.60 over a factor of <<w3:.2f>> to <<w4:.2f>>.",
    a=B["c10_low_min"], b=B["c10_low_max"], c=B["c10_high_min"], d=B["c10_high_max"], n=B["cases"], e=named.span()["low"], f=named.span()["high"],
    w1=B["width_min"], w2=B["width_max"], w3=B["width40_min"], w4=B["width40_max"])
say("For a shorter channel or a slower layer the fall is gentler. A channel ten times shorter ($X$ = 0.001) gives extremes of <<a:.3f>> and <<b:.3f>>, and a layer with $D_{eff}/D$ = 0.01 gives <<c:.3f>> and <<d:.3f>>.",
    a=B["short_low"], b=B["short_high"], c=B["slow_low"], d=B["slow_high"])
_h = M.height_for_a_third()
_, _L, _side = M.highest_upper_end(_h)
assert 62 < _h < 63
say("A lower channel has a thinner liquid film. At $X$ = 0.01 and $D_{eff}/D$ = 0.045, where the scan has its highest upper-end orders, and at a decay length of 1 µm, "
    "the statement \"below 1/3\" holds for all thicknesses from 0.3 to 10 decay lengths down to a channel height of <<h:.0f>> µm (hardest case: about <<L:.1f>> decay lengths, <<s>>). "
    "At 100 µm the upper-end order stays at most <<t:.3f>> for all thicknesses from 0.3 to 10 decay lengths, computed with the same search (<<n:d>> thicknesses, both lit sides).",
    h=np.ceil(_h), L=_L, s=dict(support="lit through the support", liquid="lit from the liquid")[_side], t=np.ceil(1e3 * B["high_any_L"]) / 1e3, n=len(M.HEIGHT_L))
_short = M.scan_cases(C0.H, decay=1 / 23)          # 0.023 1/nm, in micrometres
_v = lambda k, m: [r[k][m] for r in _short]
_lo, _hi, _one, _two_ = _v("one", "low"), _v("one", "high"), _v("one", "misfit"), _v("two", "misfit")
assert min(_lo) >= 0.70 and max(_lo) <= 0.80 and max(_hi) <= 1 / 3 and 0.05 <= max(_one) <= 0.09 and min(_two_) >= 0.20
say("**At the second printed decay length,** <<d:.1f>> nm, with the channel as above and the layer 0.3 to 10 of these lengths thick, the <<n:d>> cases give <<a:.3f>> to <<b:.3f>> at the lower end of the decade and "
    "<<c:.3f>> to <<e:.3f>> at the upper end, and the best power law misses by <<f:.1f>> to <<g:.1f>> % over one decade and by <<h:.1f>> to <<i:.1f>> % over two. The verdicts of the scan stand.",
    d=1e3 / 23, n=len(_short), a=min(_lo), b=max(_lo), c=min(_hi), e=max(_hi), f=100 * min(_one), g=100 * max(_one), h=100 * min(_two_), i=100 * max(_two_))
say("**Towards zero.** Ten decades above order 1/2 the order is at most <<e:.4f>> in all <<n:d>> cases. With light from the liquid side it rises again in <<q:d>> of the <<h:d>> cases, lit through the support for a while in <<r:d>> of <<h:d>> "
    "(600 light levels from order 1/2 down to 0.02; rises below 1e-4 not counted). The case with 10 decay lengths, $D_{eff}/D$ = 0.045 and $X$ = 0.01 goes through <<lo:.3f>> at <<lod:.1f>> decades and back up to <<hi:.3f>> at <<hid:.1f>>. "
    "The largest return in any rising case is to <<rm:.3f>>, so none comes back to 1/2.",
    e=B["far_end_max"] + 5e-5, n=B["cases"], h=B["cases"] // 2, r=int(B["far_rises_support"]), q=int(B["far_rises_liquid"]), rm=B["far_return_max"], lo=B["far_dip"], lod=B["far_dip_at"], hi=B["far_top"], hid=B["far_top_at"])

# %%
print("which resistance does what (first order; light from the liquid side, thick layer; window 0.45 to 0.55)")
print("  no film, no resistance in the layer : order 1 at all light")
print("  layer only                          : order 1 to 1/2, the end value")
print(f"  film only                           : 1/(1 + Ca), a factor {(0.55 / 0.45) ** 2:.3f} in light inside the window")
print(f"  layer and film                      : a decade inside the window needs Bi = km/(Deff alpha) of at least {B['c7_biot']:.2f}")
say("**What it would take to look like a square-root law.** For the order to stay between 0.45 and 0.55 over a decade (first-order rate, light from the liquid side), the film Biot number on the decay length has to be at least <<b:.1f>>; "
    "between 0.40 and 0.60, <<b4:.1f>>. At a tortuosity of 10 and a decay length of 1 µm, these are liquid films of at most <<f:.2f>> µm and <<f4:.2f>> µm. The channel's own film, $H/\\mathrm{Sh}$, is at least <<o:.1f>> µm for $X$ of 0.01 and more: "
    "<<r:.1f>> and <<r4:.1f>> times too thick. A thin layer needs a higher Biot number than a thick one (<<b3:.0f>> at 0.3 decay lengths).",
    b=B["c7_biot"], b4=B["c7_biot_40"], f=B["c8_film_um"], f4=B["c8_film_um_40"], o=np.floor(10 * B["c8_own_um"]) / 10, r=B["c8_ratio"], r4=B["c8_ratio_40"], b3=B["c9_biot_L03"])

# %% [markdown]
# ### R4. What a power law hides
#
# A measured series is often fitted with rate = $b\,I^{n}$, both constants free. The best such line is the one with the smallest
# largest deviation from the computed curve.

# %%
fig, ax = plt.subplots(figsize=(6.6, 3.9))
for dec, col in ((1, "C0"), (2, "C3")):
    q = named.span(dec)
    x = np.linspace(-dec / 2, dec / 2, 201)
    y = named.log_rate(q["center"] + x * M.DECADE) - q["slope"] * x * M.DECADE
    y = y - (y.max() + y.min()) / 2
    ax.plot(x, 100 * np.expm1(y), color=col, label=f"{dec} decade{'s' if dec > 1 else ''}: best exponent {q['slope']:.3f}")
ax.axhline(0, color="k", lw=0.8)
ax.set(xlabel="log10 of light intensity over that at order 1/2", ylabel="curve above the best power law, %", title="Named case, first-order rate")
ax.legend()
fig.tight_layout()
plt.show()
say("**Over one decade the best power law misses the transport curve by <<a:.1f>> to <<b:.1f>> %; over two decades by <<c:.1f>> to <<d:.1f>> %** (<<n:d>> cases). Over the one decade its exponent is <<e:.3f>> to <<f:.3f>>: "
    "centred there, a transport curve looks like a square-root law. The deviation has a shape, high in the middle and low at both ends, which precise data could show within a decade; data with a scatter of the same size cannot be relied on to do so.",
    a=100 * B["c15_one_min"], b=100 * B["c15_one_max"], c=100 * B["c15_two_min"], d=100 * B["c15_two_max"], n=B["cases"], e=B["slope_min"], f=B["slope_max"])
say("A second trap is the measured quantity. For first-order kinetics the order of the conversion itself is lower than that of $-\\ln(1-\\text{conversion})$: by <<a:.1f>> % at 10 % conversion and by <<b:.1f>> % at 50 %.",
    a=100 * B["conv_low"], b=100 * B["conv_high"])

# %% [markdown]
# ### R5. A reactant that saturates the catalyst
#
# The review uses a first-order rate. A rate that saturates with concentration (Langmuir-Hinshelwood) is
# $r \propto c\,(1+K)/(1+Kc)$ with $K$ the adsorption constant times the feed concentration. $K = 0$ is first order. Here the
# rate itself is used, from the conversion, because $-\ln(1-\text{conversion})$ has no meaning as a rate constant for this law.

# %%
Ks = C0.saturation
print("orders half a decade below and above the light of order 1/2 (5 decay lengths, light from the liquid side)")
print("   K   channel, Deff/D 0.045, X 0.01      layer + film, Bi %.3f   layer + film, Bi %.3f" % (B["Bi_t10"], B["Bi_t1"]))
print("       pymrm march     method of lines")
for i, K in enumerate(Ks):
    print(f"  {K:4g}  " + "    ".join(f"{a[i][0]:.4f} {a[i][1]:.4f}" for a in (B["ch"], B["ch_lines"])) + "        "
          + "           ".join(f"{a[i][0]:.4f} {a[i][1]:.4f}" for a in (B["f_t10"], B["f_t1"])))
fig, ax = plt.subplots(figsize=(6.6, 4.0))
for K, col in zip(Ks, ("C0", "C1", "C3")):
    _r = M.film_rates(K, B["Bi_t10"], 80)
    _m = M.OrderCurve(_r, -7.0, 7.0, 33).at(0.5)
    _c = M.OrderCurve(_r, _m - 3.6, _m + 3.6, 61)
    _x = np.linspace(-1.5, 1.5, 121)
    ax.plot(_x, _c.order(_c.at(0.5) + _x * M.DECADE), color=col, label=f"K = {K:g}")
ax.axhline(0.5, color="k", lw=0.8, ls="--")
ax.axvspan(-0.5, 0.5, color="0.9", zorder=0)
ax.set(xlabel="log10 of light intensity over that at order 1/2", ylabel="order in light", ylim=(0, 1.02), title="Saturation makes the fall steeper (layer + film)")
ax.legend()
fig.tight_layout()
plt.show()
say("**Saturation makes the fall steeper.** In the channel the order drops over the decade from <<a0:.3f>> to <<b0:.3f>> for a first-order rate, from <<a1:.3f>> to <<b1:.3f>> at $K$ = 1 and from <<a2:.3f>> to <<b2:.3f>> at $K$ = 10. "
    "The layer below a film shows the same trend at both diffusivity ratios. Only $K$ changes between the rows; the light of order 1/2 moves with it.",
    a0=B["ch_low_0"], b0=B["ch_high_0"], a1=B["ch_low_1"], b1=B["ch_high_1"], a2=B["ch_low_2"], b2=B["ch_high_2"])
say("It also spoils the power law. At $K$ = 10 the best power law misses the channel rate from the conversion by <<m:.0f>> % over the decade, against <<m0:.0f>> % for a first-order rate in the same case. (The 9 % of the opening is for the rate constant.)",
    m=100 * B["sat_misfit"], m0=100 * B["sat_misfit_0"])
say("The other side of this is that an order near 1 does not tell how near the limit of transport is. In the layer-and-film model with $D_{eff}/D$ = 0.45, the rate at an order of 0.9 is <<p0:.0f>> % of the largest rate the film can supply for first order, "
    "and <<p1:.0f>> % at $K$ = 10. With $D_{eff}/D$ = 0.045 these are <<q0:.0f>> % and <<q1:.0f>> %.",
    p0=100 * B["f_t1_share_0"], p1=100 * B["f_t1_share_10"], q0=100 * B["f_t10_share_0"], q1=100 * B["f_t10_share_10"])

# %% [markdown]
# ### R6. Recombination without any transport
#
# Take a rate of first order in the holes. A share QE of the holes reacts (the quantum efficiency, read here as holes used per photon
# absorbed; the paper does not define it), and the rest is lost in steps of order $m$ in the holes with shares $f_m$. The hole balance gives
#
# $$n = \frac{1}{\mathrm{QE} + (1-\mathrm{QE})\sum_m m f_m}.$$
#
# With all losses in pairs ($m = 2$, equal numbers of electrons and holes) this is $1/(2-\mathrm{QE})$.

# %%
say("**Losses in pairs.** At a quantum efficiency of 1 % the competition with the reaction gives an order of <<a:.4f>> in even light and at most <<b:.4f>> in a layer that absorbs its own light (0.1 decay lengths to infinitely thick). "
    "This agrees with the paper's doubt: at such an efficiency that competition does not carry the order from 1/2 towards 1.", a=B["c14_even"], b=np.ceil(1e4 * B["c14_max"]) / 1e4)
say("**Other losses.** If traps or doping make the losses first order in holes, the order is 1 at any efficiency. If half of the losses is first order, it is <<a:.3f>>. Losses of third order alone give <<c:.3f>>. "
    "So an order between 1/2 and 1 follows from a mixture of loss steps with no transport at all, at the light level considered; the shares, and so the order, change with the light. It is no proof of diffusion. The review names both doping (p. 5350) and trap-assisted recombination (pp. 5350 and 5351); its Eq. 3, from Nielsen et al., has order 1.",
    a=B["c14b"], c=B["third_order"])

# %% [markdown]
# ### R7. Carberry's number read as an order
#
# The paper states that below a Carberry number of 0.1 "the reaction rate constant derived from the observed reaction rate reaches
# its intrinsic value" (p. 5354). How far the rate constant itself is off there is on `B1.7`. Here the same number is read as an order, for
# a rate of first order in the reactant and a wall whose own order is 1.

# %%
say("At a Carberry number of 0.1 the order is <<a:.3f>> for a film and <<b:.3f>> to <<c:.3f>> in the channel ($X$ from 0.001 to 1). The simple film estimate, $n = n_{layer}/(1+K_L/k_m)$ with $k_m$ from the mean Sherwood number over the length, "
    "stays within <<g:.4f>> of the channel's own order for uptake numbers $K_L H/D$ from 0.001 to 10 000 at the same lengths. Both statements are for a rate of first order: with saturation, section R5 gives the rate at an order of 0.9 as a very different share of what the film can supply.",
    a=B["c13_min"], b=B["c13_channel_min"], c=B["c13_channel_max"], g=np.ceil(1e4 * B["c12_gap"]) / 1e4)

# %% [markdown]
# ## Validation
#
# The two-domain operator is compared with Bessel functions for the layer times Galerkin modes for the channel, a route that shares
# no operator with it. For the saturating rate the second route is a method of lines in SciPy (own finite volumes over channel and layer,
# `solve_ivp` with BDF).

# %%
print("two-domain operator (exact along the channel) on 40, 80, 160 cells, Lam = sqrt(scaled light)")
print("side     Deff/D   X      Lam   K extrapolated  gap      order n  gap      convergence orders of K and n")
for r in B["route_rows"]:
    print(f"{r['side']:8s} {r['ratio']:5.3f} {r['X']:6g} {r['Lam']:5g}   {r['rich'][0]:11.6f}  <1e-6   {r['rich'][1]:.5f}  <1e-6    {r['orders'][0]:.2f} {r['orders'][1]:.2f}")
assert max(r["gap"].max() for r in B["route_rows"]) < 1e-6
say("**Across the channel (first order).** Convergence orders are self-convergence orders from the three grids. For the <<n:d>> cases lit from the liquid they are <<a:.3f>> to <<b:.3f>> (window 1.95 to 2.05), and the extrapolated values agree with the other route to better than "
    "2e-6 (here <<g:.1e>> for K and <<h:.1e>> for the order). For the <<m:d>> cases lit through the support the orders run from <<c:.3f>> to <<d:.3f>>, outside that window, which was set for the other side; the gaps there are also below 2e-6 (here <<e:.1e>>). "
    "The change on the finest grid is more than a thousand times the round-off.",
    n=sum(r["side"] == "liquid" for r in B["route_rows"]), m=sum(r["side"] != "liquid" for r in B["route_rows"]), a=B["c11_order_min"], b=B["c11_order_max"], g=B["c11_K_gap"], h=B["c11_n_gap"], c=B["c11_back_order_min"], d=B["c11_back_order_max"], e=B["c11_back_gap"])
print("implicit march, scaled light 1, cells = steps = 40, 80, 160: rate")
for K in Ks:
    m = B["march"][K]
    print(f"  K = {K:4g}: " + " ".join(f"{v:.6f}" for v in m["values"]) + f"   extrapolated {m['rich']:.6f}   self-convergence order {m['order']:.3f}")
say("**Along the channel.** The march, refined in both directions together, has orders <<a:.4f>> to <<b:.4f>>, and its extrapolated rate agrees with the exact first-order value to better than 1e-5 (here <<g:.1e>>). On 160 cells its error is <<t:.1e>>; with the flow direction exact it is <<x:.1e>>, "
    "so nearly all of it comes from the transverse grid. For the saturating rates the march and the method of lines agree to better than 1e-5 (here <<s:.1e>>).",
    a=B["m_order_min"], b=B["m_order_max"], g=B["m_gap"], t=B["m_total"], x=B["m_across"], s=B["m_sat_gap"])
say("**Orders with saturation.** Over the three values of $K$ the two routes differ by at most <<g:.0e>> in the order at the ends of the decade (threshold 0.005). They share no operator and no grid, and read the order from different light levels: "
    "the march uses three short curves through 5 light levels, the method of lines one curve through 27. A single curve through 9 levels over the same range would be off by about 0.01 at $K$ = 10 (printed below).", g=np.ceil(1e5 * B["c17_gap"]) / 1e5)
_sh = max(abs(M.FilmLayer(160, 5.0, B["Bi_t10"], rate=M.saturating(K)).uptake(2.0) / M.film_shooting(2.0, K, 5.0, B["Bi_t10"]) - 1) for K in Ks)
assert _sh < 5e-5
print(f"layer below a film, 160 cells, against SciPy shooting at scaled light 2, three K: gap below 5e-5 (here {_sh:.1e})")
_nine = [M.OrderCurve(M.MethodOfLines(40, K=10.0).rates(0.01), -1.4, 1.4, m).decade()[0] for m in (9, 27)]
print(f"one curve through 9 light levels, K = 10, method of lines: order at the low end {_nine[0]:.4f} against {_nine[1]:.4f} with 27")
assert 5e-3 < abs(_nine[0] - _nine[1]) < 1.5e-2

# %% [markdown]
# **What the check tables are.** Most of the 67 rows of the first table use Bessel functions and Galerkin modes, the same kind of scheme as this page's reference
# route: they guard the transcription. The independent routes are the pymrm operator (R1 and the tables above) and the method of lines. In the second table the four
# rows for the first-order rate come from a separate SciPy script and the four rows for the saturating rate from the method of lines on finer grids.
#
# **Identity.** The mean-concentration form of the order in R2 holds by construction. Its gap is that of the differences and the quadrature.

# %%
print(f"order as a mean concentration, 32 cases: gap below 1e-8 (here {B['c4_identity_gap']:.1e})")

# %% [markdown]
# ### Claims and break table
#
# Every number the page rests on is registered with its check. The thresholds of the verdicts were set when planning
# values of the quantities were already known, so a pass says that the result holds on this run, not that it was predicted. The break table injects one
# defect at a time and shows which claims fail.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
SPEC = [  # (name, kind, options)
    ("c1_gap", "bound", dict(max=1e-5, basis="tolerance", note="repaired Eq. 17 against the pymrm layer, 12 points")),
    ("c1_low_light", "bound", dict(max=1e-6, basis="theory", note="limit (1 - exp(-L))/L at phi = 1e-3")),
    ("c2_unit_ratio", "bound", dict(min=1e3, basis=CH, note="Eq. 17 as printed, metres over micrometres")),
    ("c3_least_miss", "bound", dict(min=0.05, basis=CH, note="least of the largest misses of three readings")),
    ("c3_printed", "value", V(1e-4)), ("c3_prefactor_only", "value", V(1e-4)), ("c3_argument_only", "value", V(1e-4)),
    ("c4_identity_gap", "bound", dict(max=1e-8, basis="identity", note="order = mean relative concentration; first order")),
    ("c5_lowest", "bound", dict(min=0.5, basis="theory", note="light from the liquid, 0.1 to 40 decay lengths")),
    ("c5_asymptote", "bound", dict(max=1e-4, basis=CH, note="order at 10 minus order at 40 decay lengths")),
    ("front_L1", "value", V(1e-6)), ("front_L10", "value", V(1e-6)),
    ("back_L1", "value", V(1e-6)), ("back_L3", "value", V(1e-6)), ("back_L10", "value", V(1e-6)),
    ("back_min_L3", "value", V(1e-6)), ("back_min_L5", "value", V(1e-6)),
    ("c6_L", "bound", dict(min=1.35, max=1.45, basis=CH, note="decay lengths at which the lowest order is 0.45")),
    ("c7_biot", "value", V(1e-6)), ("c7_biot_40", "value", V(1e-6)),
    ("c8_ratio", "bound", dict(min=5.0, basis=CH, note="channel's own film over the film needed, window 0.45 to 0.55")),
    ("c8_ratio_40", "bound", dict(min=5.0, basis=CH, note="the same, window 0.40 to 0.60")),
    ("c8_film_um", "value", V(1e-6)), ("c8_film_um_40", "value", V(1e-6)), ("c8_own_um", "value", V(1e-6)),
    ("c9_falls", "exact", dict(margin=B["c9_margin"], min_margin=0.01, note="of 3 steps in thickness, Biot number falls")),
    ("c9_thick_gap", "bound", dict(max=1e-3, basis=CH, note="10 decay lengths against the thick limit")),
    ("c9_biot_L03", "value", V(1e-6)),
    ("c10_low_min", "bound", dict(min=0.70, max=0.80, basis=CH, note="lowest order half a decade below, 120 cases")),
    ("c10_high_max", "bound", dict(max=1 / 3, basis=CH, note="highest order half a decade above, 120 cases")),
    ("c10_low_min_value", "value", V(1e-5)), ("c10_low_max", "value", V(1e-5)),
    ("c10_high_min", "value", V(1e-5)), ("c10_high_max_value", "value", V(1e-5)),
    ("c15_one_max", "bound", dict(max=0.10, min=0.05, basis=CH, note="best power law, one decade, 120 cases")),
    ("c15_opening", "bound", dict(max=0.09, min=0.05, basis=CH, note="the 9 % of the opening")),
    ("c15_two_min", "bound", dict(min=0.20, basis=CH, note="best power law, two decades, 120 cases")),
    ("c15_one_min", "value", V(1e-4)), ("c15_one_max_value", "value", V(1e-4)), ("c15_two_min_value", "value", V(1e-4)), ("c15_two_max", "value", V(1e-4)),
    ("slope_min", "value", V(1e-4)), ("slope_max", "value", V(1e-4)),
    ("width_min", "value", V(1e-5)), ("width_max", "value", V(1e-5)), ("width40_min", "value", V(1e-5)), ("width40_max", "value", V(1e-5)),
    ("short_low", "value", V(1e-5)), ("short_high", "value", V(1e-5)), ("slow_low", "value", V(1e-5)), ("slow_high", "value", V(1e-5)),
    ("far_end_max", "value", V(1e-4)), ("far_dip", "value", V(1e-5)), ("far_top", "value", V(1e-5)),
    ("far_return_max", "value", V(1e-5)),
    ("high_any_L", "bound", dict(max=1 / 3, basis=CH, note="highest upper-end order at 100 um over 0.3 to 10 decay lengths, both lit sides")),
    ("far_rises_liquid", "exact", dict(note="of 60 cases lit from the liquid, order rises somewhere")),
    ("far_rises_support", "exact", dict(note="of 60 cases lit through the support")),
    ("c11_K_gap", "bound", dict(max=2e-6, basis="tolerance", note="two routes, 24 cases lit from the liquid, extrapolated")),
    ("c11_n_gap", "bound", dict(max=2e-6, basis="tolerance", note="the same for the order in light")),
    ("c11_order_min", "bound", dict(min=1.95, max=2.05, basis="theory", note="self-convergence, 40, 80, 160 cells")),
    ("c11_order_max", "bound", dict(min=1.95, max=2.05, basis="theory", note="the same, largest")),
    ("c11_back_gap", "bound", dict(max=2e-6, basis="tolerance", note="12 cases lit through the support")),
    ("c11_back_order_min", "value", V(1e-3)), ("c11_back_order_max", "value", V(1e-3)),
    ("c11_signal", "bound", dict(min=1e3, basis="tolerance", note="finest difference over round-off, 36 cases")),
    ("m_gap", "bound", dict(max=1e-5, basis="tolerance", note="march, extrapolated, against the exact first-order rate")),
    ("m_order_min", "bound", dict(min=1.9, max=2.1, basis="theory", note="march, three K")),
    ("m_order_max", "bound", dict(min=1.9, max=2.1, basis="theory", note="march, three K")),
    ("m_sat_gap", "bound", dict(max=1e-5, basis="tolerance", note="march against the method of lines, K = 1 and 10")),
    ("m_signal", "bound", dict(min=1e3, basis="tolerance", note="finest difference over round-off")),
    ("m_total", "value", V(1e-3)), ("m_share", "value", V(1e-3)),
    ("c12_gap", "bound", dict(max=0.02, basis=CH, note="film estimate of the order, four lengths")),
    ("c12_gap_value", "value", V(1e-4)),
    ("c13_min", "bound", dict(min=0.9, basis=CH, note="order at a Carberry number of 0.1; first order")),
    ("c13_channel_min", "value", V(1e-6)), ("c13_channel_max", "value", V(1e-6)),
    ("conv_low", "value", V(1e-6)), ("conv_high", "value", V(1e-6)),
    ("c14_max", "bound", dict(max=0.51, basis=CH, note="losses in pairs, QE 1 %, 0.1 decay lengths to thick")),
    ("c14_max_value", "value", V(1e-6)), ("c14_even", "value", V(1e-6)),
    ("c14b", "bound", dict(min=0.6, basis=CH, note="half of the losses first order in holes")),
    ("c14b_value", "value", V(1e-6)), ("third_order", "value", V(1e-6)),
    ("sat_misfit", "value", V(1e-3)), ("sat_misfit_0", "value", V(1e-3)),
    ("c16_t10_low_rises", "exact", dict(margin=B["c16_t10_margin"], min_margin=0.005, note="of 2 steps in K, layer and film, Deff/D 0.045")),
    ("c16_t10_high_falls", "exact", dict(margin=B["c16_t10_margin"], min_margin=0.005, note="of 2 steps in K")),
    ("c16_t1_low_rises", "exact", dict(margin=B["c16_t1_margin"], min_margin=0.005, note="of 2 steps in K, Deff/D 0.45")),
    ("c16_t1_high_falls", "exact", dict(margin=B["c16_t1_margin"], min_margin=0.005, note="of 2 steps in K")),
    ("c16_ch_low_rises", "exact", dict(margin=B["c16_ch_margin"], min_margin=0.005, note="of 2 steps in K, channel")),
    ("c16_ch_high_falls", "exact", dict(margin=B["c16_ch_margin"], min_margin=0.005, note="of 2 steps in K, channel")),
    *[(f"ch_{e}_{i}", "value", V(1e-4)) for i in range(3) for e in ("low", "high")],
    *[(f"f_{t_}_share_{k}", "value", V(1e-4)) for t_ in ("t10", "t1") for k in (0, 10)],
    ("c17_gap", "bound", dict(max=0.005, basis=CH, note="orders at both ends of the decade, two routes, three K")),
]
TWICE = dict(c10_low_min_value="c10_low_min", c10_high_max_value="c10_high_max", c15_one_max_value="c15_one_max", c15_opening="c15_one_max",
             c15_two_min_value="c15_two_min", c12_gap_value="c12_gap", c14_max_value="c14_max", c14b_value="c14b")


def derive(R):
    """Claim values from a result dictionary (some claims share a source with a verdict)."""
    return {**R, **{a: R[b] for a, b in TWICE.items() if b in R}}


D0 = derive(B)
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(D0[name]), **opt)
    else:
        getattr(claims, kind)(name, float(D0[name]), **opt)

# %%
ROWS = [  # (label, configuration, studies rerun)
    ("light through the support where the page says from the liquid", replace(C0, side="support"), ("eq17", "layer", "far")),
    ("Eq. 17 as printed in place of the repaired form", replace(C0, repaired=(False, False)), ("eq17",)),
    ("both repairs in each of the three readings", replace(C0, readings=((True, True),) * 3), ("eq17",)),
    ("readings of Eq. 17 with lengths in metres", replace(C0, per_um=1e-6), ("eq17",)),
    ("mean concentration not weighted with the local rate", replace(C0, weighted=False), ("layer",)),
    ("decay length doubled in the layer model only", replace(C0, decay_factor=2.0), ("layer",)),
    ("width in light read in the square of the light", replace(C0, light_power=2.0), ("film",)),
    ("Biot number on the layer thickness, not on the decay length", replace(C0, biot_on_thickness=True), ("film",)),
    ("channel height 1 um", replace(C0, H=1.0), ("film",)),
    ("sensitivity: channel height 30 um, ranges of 1 and 0.9 decades", replace(C0, H=30.0, decades=(1.0, 0.9)), ("scan",)),
    ("half a decade and one decade in place of one and two", replace(C0, decades=(0.5, 1.0)), ("scan",)),
    ("channel height 30 um", replace(C0, H=30.0), ("outside", "far")),
    ("pymrm only: light at the lit face of each cell", replace(C0, light_rule="face"), ("routes", "march")),
    ("pymrm only: flux condition without Deff/D", replace(C0, flux_ratio=False), ("routes",)),
    ("pymrm only: flux condition without Deff/D, K = 1", replace(C0, flux_ratio=False, saturation=(1.0,)), ("channel_saturation",)),
    ("companion solve perturbed by 1e-6 instead of 1e-13", replace(C0, perturb=1e-6), ("routes", "march")),
    ("K = 0 in all three saturation cases", replace(C0, saturation=(0.0, 0.0, 0.0)), ("film_saturation", "channel_saturation")),
    ("K = 1 in all three saturation cases", replace(C0, saturation=(1.0, 1.0, 1.0)), ("film_saturation", "channel_saturation")),
    ("Carberry number 0.3", replace(C0, carberry=0.3), ("estimates",)),
    ("long-channel Sherwood number at every length", replace(C0, long_channel_sherwood=True), ("estimates",)),
    ("conversions of 20 % and 60 %", replace(C0, conversions=(0.2, 0.6)), ("estimates",)),
    ("quantum efficiency 10 %", replace(C0, qe=0.1), ("recombination",)),
    ("no share of first-order losses", replace(C0, first_order_share=0.0), ("recombination",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
_s = time.time()
BREAK = []
for row, cfg, only in ROWS:
    Db = derive(M.run(cfg, only))
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))
TIMES["break table"] = time.time() - _s

# %%
print(f"{'injected defect':<62} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    print(f"{r_:<62} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.3g}" for m_, x_ in hit[:3]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s; " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# **What the page does not claim.** That published half orders are, or are not, caused by transport: there are no measurements here.
# That Visan et al. say the order stops at 1/2: they say that it varies. That recombination is excluded as a cause. Anything about gases (in
# narrow pores $D/D_{eff}$ is much larger there, and a wide half-order range is possible), slurries, back-scattered light, or light that is uneven over the
# film, which mixes intensities and flattens the fall.

# %% [markdown]
# ## What pymrm adds
#
# For the first-order rate, little: the problem is linear, and Bessel functions and Galerkin modes from SciPy give the scan. pymrm supplies the
# model that these do not reach, a layer and a channel in one operator with any rate law, any light profile and any velocity profile, solved
# by `newton` with `NumJac`, and the checks `observed_orders`, `find_roots` and `check_jacobian`. The review has the order 1/2 from recombination, the remark
# that diffusion lowers the order, the equations from which the order 1/2 of strong diffusion limitation in a film follows (Eqs. 8 and 18), and the asymptote with thickness (from Nielsen et al.), and it describes the laminar microreactor with a porous film on its wall (p. 5355). The numbers for the channel and for light through the support, the repair of Eq. 17, the
# width of the half-order range and the saturating rate are the page's additions.

# %% [markdown]
# ## Reuse
#
# The functions and classes below are in `model.py`, imported here as `M` (so `M.Film`, `M.one_root`).
#
# - **Before reading a mechanism from an order in light,** compute what transport alone would give at your light. Take
#   `F = Film(H=..., decay=..., ratio=..., L=..., X=..., side=...)` (lengths in µm, `ratio` is $D_{eff}/D$, `L` in decay lengths; first order in
#   the reactant only). `F.order(t)` is the order at `t` $= \ln(k_f\,\ell^2/D_{eff})$, with $k_f$ the rate constant at the lit face and $\ell$ the decay
#   length. It is the order of $-\ln(1-\text{conversion})$, so compare it with the slope of that quantity in your data; the order of the
#   conversion itself is lower (section R4). If you know the conversion and not $k_f$, set `rate = -np.log(1 - conversion) / X` and find
#   `t = one_root(lambda t: float(F.log_rate(t)) - np.log(rate), *F._range())`; this needs a rate below the plateau of transport from the liquid.
#   `F.span()` returns the orders at both ends of the decade centred on order 1/2, which need not be your range, and the misfit of the best power
#   law there.
# - **Your own rate law:** `CoatedChannel(n, rate=f)` with `f(c)` relative to the rate at the feed concentration and `c` relative to the feed. Then
#   `march(ch.strength(Lam), X)` gives the outlet concentration. `rates = channel_rates(ch, X)` is the rate from the conversion, so its order also falls because the reactant runs out
#   (first-order rate without any transport limit: 1/2 at 72 % conversion); read it as transport only while the conversion is a few per cent. Find the light of order 1/2 with
#   `c = OrderCurve(rates, -7, 7, 21).at(0.5)` (a wide range of ln(light)), and give it to `local_decade(rates, c)`.
# - **Your own light profile:** `light=g`, with `g(s)` the light at a distance `s` (µm) from the lit face, relative to that face.
#   Give `decay=...` too: with your own profile it is only the length $\ell$ in `Lam` $= \sqrt{k_f\,\ell^2/D_{eff}}$, and it is 1 µm if you leave
#   it out. With your own rate law, $k_f$ is the rate at the lit face and the feed concentration, divided by that concentration.
# - **Your own channel:** `H`, `thickness`, `ratio` and `velocity=v`, with `v(y)` relative to the mean over $0 \le y \le 1$ and $y = 0$ at the film.
# - **Refine:** run 40, 80 and 160 cells. If you read an order from a curve through several light levels, add levels until it stops moving;
#   a saturating rate needs more.
# - **Related pages:** `B1.1` (effectiveness factor), `B1.7` (what Carberry's and Mears' criteria admit), `A3.15` and `I1.3` (channel with a reacting wall),
#   `J6.1` (light in a slurry).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
#
# %% [markdown]
# ---
# title: "Prince and Blanch (1990): bubble coalescence and break-up rates, and the contact time behind them"
# description: "Prince and Blanch (1990) compute bubble coalescence and break-up rates from collision, film-drainage and turbulent-eddy formulas and draw both in their Fig. 1 for eight bubble sizes. With equal numbers of bubbles, an eddy wave number of one over the eddy diameter and the dissipation rate of their Eq. 6, the page reproduces seven of the eight break-up points after one fitted number, but the coalescence equations, with the equivalent, mean or larger bubble radius as the contact length, then give more than twice the drawn coalescence rate at every point. That excess depends on these choices, and Fig. 1 alone does not show which input differs."
# categories: [sec:J, struct:S11, tier:T1, data:tier4]
# date: 2026-12-22
# ---
#
# # Prince and Blanch (1990): bubble coalescence and break-up rates, and the contact time behind them
#
# **Catalog ID:** `J2.9` · **Structures:** `S11` · **Tier:** T1
#
# Prince and Blanch (1990) compute how often bubbles in a bubble column merge and how often they break up, and their
# Fig. 1 draws both rates for eight bubble sizes at a gas velocity of `3.5 cm/s`, without the number of bubbles of each
# size.
#
# **With equal numbers of all sizes, water at `25 °C`, an eddy wave number of one over the eddy diameter and the
# dissipation rate of their Eq. 6, one fitted number (the bubbles per size) reproduces seven of the eight break-up
# points within 4.5 %. With that number and the bubble radius as the length in the contact time (for two unequal bubbles their
# equivalent, mean or larger radius), the coalescence equations give at least 2.39 times the drawn rate at all eight
# points, for every largest partner bubble (`0.15` to `0.31 cm³`) tested.**
#
# The excess depends on these choices: the smallest ratio of computed to drawn rate falls to one at 1.16 times the
# dissipation rate of Eq. 6, and if `3.5 cm/s` is the velocity at the pressure of the column base, where the Notation
# measures the gas rate, the power of the expanding gas, and with it the dissipation rate, is 1.19 times that of Eq. 6. Fig. 1 is a calculation of the
# authors, not a measurement, and alone it does not show which input differs.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.02.5"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "J2.9-prince-blanch-coalescence-contact-time"  # equals the page directory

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
# Imports. pymrm (in model.py): newton, checks.check_jacobian, checks.find_roots and
# checks.observed_orders. numpy and scipy: kernels, quadratures, class balance, collocation.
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


def say(text, **values):
    """Show Markdown in which <<name:format>> is replaced by a computed value."""
    display(Markdown(re.sub(r"<<(\w+):([^>]*)>>", lambda m: format(values[m[1]], m[2]), text)))


# %% [markdown]
# ## Background
#
# The size of the bubbles in a bubble column sets the interfacial area, and it results from two competing
# processes. Prince and Blanch wanted rates for each process apart, not only a bubble size. They
# derived both rates for isotropic turbulence, measured coalescence through the mixing of tracer gases
# between bubbles, and compared the two in a 27 cm column at superficial gas velocities of 0.58 to 5.2 cm/s.
#
# Prince and Blanch build the coalescence rate of bubbles from three collision mechanisms (turbulence, buoyancy,
# laminar shear) times an efficiency $\exp(-t/\tau)$, the drainage time of the liquid film against the time the bubbles
# stay in contact. Break-up comes from collisions with turbulent eddies that exceed a critical velocity. This page
# rebuilds both rates and asks whether the figures and the printed mean radii follow from the printed equations.
#
# Population balance codes need these two rates as source terms. The efficiency
# $\exp(-t/\tau)$ is the sensitive part, since both times are estimates and their ratio sits in an exponent.

# %% [markdown]
# ## The published model
#
# Page numbers are those of the journal. $r$ is a bubble radius, $d$ a diameter, $n_i$ the number
# concentration of class $i$.
#
# | quantity | equation as printed | code |
# |---|---|---|
# | dissipation rate (6), p. 1486 | $\epsilon = \dfrac{Qg}{\pi R_T^2}\dfrac{P_2\ln(P_1/P_2)}{P_1-P_2}$, $P_1 = P_2 + \rho_l g H_T$ | `dissipation` |
# | turbulent velocity (7), p. 1487 | $u_t = 1.4\,\epsilon^{1/3} d_b^{1/3}$ | `c_u` |
# | turbulent collisions (8), p. 1487 | $\theta^T_{ij} = 0.089\pi n_i n_j (d_{bi}+d_{bj})^2\epsilon^{1/3}(d_{bi}^{2/3}+d_{bj}^{2/3})^{1/2}$ | `collision_kernels` |
# | buoyant collisions (9), (2), p. 1486-1487 | $\theta^B_{ij} = n_i n_j \frac{\pi}{4}(r_{bi}+r_{bj})^2 (u_{ri}-u_{rj})$ | `collision_kernels` |
# | rise velocity (10), p. 1487 | $u_r = [2.14\sigma/(\rho_l d_b) + 0.505 g d_b]^{1/2}$ | `rise_velocity` |
# | laminar shear (11), (13), p. 1487 | $\theta^{LS}_{ij} = n_i n_j \frac43 (r_{bi}+r_{bj})^3 \cdot 5.3\,U_{l,max}/R_T$ | `circulation` |
# | centre-line velocity (14), (15), p. 1488 | $U_{l,max} = \dfrac{1-0.75\phi}{1-\phi}\dfrac{\phi g D_T^2}{48\nu_t}$, $\nu_t = 0.0536 D_T^{1.77}/\rho_l$ | `circulation` |
# | efficiency (16), p. 1488 | $\lambda_{ij} = \exp(-t_{ij}/\tau_{ij})$ | `coalescence_kernel` |
# | drainage time (18), p. 1488 | $t_{ij} = \{r_{ij}^3\rho_l/(16\sigma)\}^{1/2}\ln(h_o/h_f)$ | `drainage_time` |
# | contact time (20), p. 1488 | $\tau_{ij} = r_b^{2/3}/\epsilon^{1/3}$ | `contact_time` |
# | coalescence rate (22), p. 1489 | $\Gamma_T = \frac12\sum_i\sum_j(\theta^T_{ij}+\theta^B_{ij}+\theta^{LS}_{ij})\lambda_{ij}$ | `Fig1.rate` |
# | eddies (26), p. 1489 | $dN(k)/dk = 0.1k^2/\rho_l$ per mass of liquid | `breakup_frequency` |
# | critical velocity (29), p. 1490 | $u_{ci} = 1.52(\sigma/r_{bi})^{1/2}$ | `breakup_frequency` |
# | break-up rate (25), (32), p. 1489-1490 | $\beta_i = \sum_e n_i n_e \frac{\pi}{4}(r_{bi}+r_e)^2(u_{ti}^2+u_{te}^2)^{1/2}\exp(-u_{ci}^2/u_{te}^2)$ | `breakup_frequency` |
#
# **The factor $c$ of this page.** The page writes the efficiency as $\exp(-c\,t_{ij}/\tau_{ij})$, with $t$ and
# $\tau$ from the bubble radius and the film thicknesses of p. 1488. The symbol $c$ is the page's. The page uses $c = 1$
# for its baseline, with the corrected equivalent radius, the chosen contact length rule and the film thicknesses of p. 1488. Another film thickness, or one factor on a length for all pairs, is another value of $c$. Another rule for the
# length of unequal pairs is not: it changes the ratio from pair to pair. The page scores three such rules in Eq. 20
# (equivalent, mean and larger radius). The paper calls the choice of the characteristic length in Eq. 20 "arbitrary" and "an adjustable variable" (p. 1488).
#
# **Steps the print leaves open or in conflict.**
#
# - Eq. 19 prints $r_{ij} = \frac12(1/r_{bi}+1/r_{bj})^{-1}$, which is $r/4$ for two equal bubbles. The text says that
#   $r_{ij}$ replaces $r_b$ in the equation for equal bubbles, so it has to reduce to $r_b$. The page puts the
#   1/2 inside the bracket: $r_{ij} = 2r_ir_j/(r_i+r_j)$. The printed form is scored too.
# - Two initial film thicknesses are printed: $1\times10^{-4}$ m (p. 1488) and $10^{-3}$ cm (p. 1489). The final one is
#   $10^{-8}$ m in both places. The smaller $h_o$ is $c = 0.75$.
# - The critical Weber number 2.3 (p. 1490) belongs to the bubble radius, while Eq. 27 defines the number on the
#   diameter. Eq. 29 uses the radius and lacks the liquid density, which the page adds.
# - The relation between the wave number $k$ and the eddy size is not given as an equation. On p. 1486 the paper examines
#   the inertial subrange "in terms of the inverse radius or wave number" and writes $k_b$ for "the wave number
#   corresponding to the bubble size"; that passage is about the bubble, not the eddies of Eq. 26. The page takes
#   $k = 1/d_e$ for the eddies, which the rate per bubble of Fig. 14 supports (R1); the coalescence level in R2 depends on it.
# - Eq. 6 sets $P_1 = P_2 + \rho_l g H_T$, so $P_2$ is the pressure at the top. The sentence before Eq. 5 lets the bubbles ascend "from pressure $P_2$ to $P_1$" (p. 1486),
#   so $P_2$ is the pressure at the base, where the Notation measures $Q$ (p. 1496). The page uses Eq. 6 as printed and tests the other reading in R1 and R2.

# %% [markdown]
# ## Parameters and assumptions
#
# Printed: column 27 cm, liquid depth 2 m, eddies from 20 % of the bubble size up to the bubble size (p. 1489),
# $h_o = 1\times10^{-4}$ m and $h_f = 1\times10^{-8}$ m, ports 80 and 180 cm above the spargers (p. 1492).
#
# **CHOSEN by the page, where the paper prints no value, or a rule whose inputs it does not print:**
#
# - Water at 25 °C: 72.0 dyn/cm, 0.997 g/cm³, 0.00893 cm²/s, viscosities of water and air 0.890 and 0.0184 mPa s. These are typed in by the page and no
#   handbook was read for them. The verdicts are repeated at 20 °C (72.8 dyn/cm, 0.998 g/cm³, 0.01004 cm²/s, 1.002 and 0.0181 mPa s).
# - Pressure at the top of the column 101325 Pa.
# - The absolute value of $u_{ri}-u_{rj}$ in Eq. 9.
# - Equal numbers $n_i$ in the eight classes of Fig. 1; this one number is the free scale of the break-up curve. The
#   paper's own rule is Eq. 34 (p. 1491): the number of bubbles is the volume of gas divided by the average bubble size,
#   with $x_i$ the fraction of bubbles of class $i$. It prints neither the hold-up nor the fractions of Fig. 1, and the
#   fractions of Fig. 2 do not fit the break-up curve (R1). The gas fractions that the fitted number implies are in R2.
# - The largest bubble that takes part as a partner in the coalescence sums of Fig. 1. The base case takes the eight drawn
#   classes, 0.01 to 0.15 cm³. R2 repeats the scores with further classes of the same number up to 0.31 cm³.
# - The radius the page calls the mean radius: the radius of the mean bubble volume, $r((\sum_i n_i v_i)/\sum_i n_i)$, which is what both solvers return; the paper does not define its average. The class range of the steady balance: up to 1.2 cm³ in the base case. R3 repeats the radii on the eight classes alone.
#   Curves are fitted by the scale that makes the largest logarithmic deviation smallest.
# - The gas hold-up, which the paper used but does not print. Where a verdict needs one, the page takes
#   the correlation of **Akita and Yoshida (1973), Eq. 11** (p. 78), another paper's result:
#   $\phi/(1-\phi)^4 = 0.20\,(gD^2\rho_L/\gamma)^{1/8}(gD^3/\nu_L^2)^{1/12}\,U_G/\sqrt{gD}$. Their water-air columns had diameters of 15.2 and
#   60.0 cm, not 27 cm, and they recommend it "if used with caution".
# - Daughters uniform in volume, for the paper's "two daughter bubbles of random size" (p. 1494).
# - All thresholds of the claims.
#
# The page leaves out laminar shear below 4.0 cm/s, including in its Fig. 1 calculation at 3.5 cm/s. The paper expects shear collisions to be insignificant at relatively low gas rates (p. 1487). The salt solutions of the paper are not modelled:
# the surface-tension gradients are not printed.

# %%
C0, C20 = M.WATER_25, M.WATER_20
print("water, CHOSEN      sigma dyn/cm   rho g/cm3   nu cm2/s")
for t_, k_ in (("25 C", C0), ("20 C", C20)):
    print(f"{t_:>10} {k_.sigma:18.1f} {k_.rho:11.3f} {k_.nu:10.5f}")

# %% [markdown]
# ## The data
#
# The rates used here are printed only as figures (Table A1 prints rates per bubble of a simulation in the Appendix, which
# the page does not use), so the page works with points digitised from the page images. Fig. 1 is a computed curve
# of the paper: "Events are calculated at discrete bubble volumes and a smoothed curve drawn" (p. 1491). On the image both curves are
# straight between the eight class volumes, and the page reads the nodes. Figs. 5 and 6 hold measurements, Fig. 7 break-up rates that the
# paper derives from them (p. 1492), and Figs. 5 and 7 model curves; Fig. 8 has a model and
# a measured size distribution. Fig. 13 gives the average bubble volume for salt solutions at 5.2 cm/s (p. 1494); the page reads its
# zero-salt point only, on a 600 ppi render with the frame fitted on all four sides, because the scan is turned. The bars of Fig. 8 are rounded to whole percents before use.

# %%
FILES = dict(fig1="prince1990-fig1.csv", fig2="prince1990-fig2.csv", fig8="prince1990-fig8.csv",
             fig567="prince1990-figs5-6-7.csv", zero="prince1990-zero-salt.csv", fig13="prince1990-fig13.csv")
DATA = {k: load_data(f, page=PAGE) for k, f in FILES.items()}
for f in FILES.values():
    print(cite_data(load_meta(f, page=PAGE)))
print(DATA["fig1"].to_string(index=False))

# %% [markdown]
# ## PyMRM implementation
#
# There is no spatial operator on this page. The kernels are algebra and one Gauss rule in the eddy size (40 points).
#
# **Steady balance.** For the printed radii the page solves the balance that the paper simulated by Monte Carlo, in a
# closed vessel with gas volume fraction $\phi$:
#
# $$0 = \tfrac12\int_0^v K(v-w,w)n(v-w)n(w)\,dw - n\int_0^\infty K(v,w)n(w)\,dw + \int_v^\infty \tfrac{2}{w}b(w)n(w)\,dw - b(v)n(v), \qquad \int_0^\infty vn\,dv = \phi .$$
#
# The volumes are divided in equal classes $(i+\frac12)h$; $h = 0.02$ cm³ gives the paper's classes, and the page continues them up to 1.2 cm³. The class scheme is the page's own. The sum of
# two class volumes lies midway between two classes, and half goes to each. This keeps the gas volume and the number per event exactly.
# The last equation is replaced by the gas volume. `pymrm.newton` solves the quadratic system
# with its exact dense Jacobian from $n \propto \exp(-v/0.05)$.
#
# **Second route.** A Gauss-Legendre collocation in $v^{1/3}$, with every integral split at its kinks and its own Newton loop in NumPy,
# solves the same equations without classes (`Collocation`).
#
# **Check values.** The table below comes from a script that shares no code with this page. Its kernels are coded in SI units, the
# drainage time and the eddy integral are found by quadrature, and its balance rows come from a collocation. The page's
# functions must reproduce every row before the first result. The page computes the balance rows with the
# classes, so there the two routes differ. The rows of the fits on Fig. 1 use the page's own definition of the fit: they
# guard the transcription, not the method.

# %%
CHECK = assert_check_values({k: float(v) for k, v in M.check_values(DATA).items()}, page=PAGE)
B = M.run(C0, None, DATA)              # every study at 25 C
B20 = M.run(C20, [s for s in M.STUDIES if s not in ("corners", "flips")], DATA)
F0 = M.fig1(C0, DATA)

# %% [markdown]
# ## Results
#
# ### R0. The printed constants

# %%
say("| printed | where | recomputed |\n|---|---|---|\n"
    "| 1.52 in Eq. 29 | p. 1490, from Eqs. 28, 27 and 7 | <<a:.4f>> (25 °C), <<b:.4f>> (20 °C) |\n"
    "| Weber number 2.3 | p. 1490 | <<c:.3f>>, <<d:.3f>> on the radius; <<e:.3f>> on the diameter (25 °C) |\n"
    "| 0.089 in Eq. 8 | p. 1487, from Eqs. 1, 2 and 7 | <<f:.4f>> |\n"
    "| 5.3 in Eq. 13 | p. 1487, transition at \"approximately 0.7\" | <<g:.3f>> at 0.7, <<h:.3f>> at $1/\\sqrt{2}$ |\n"
    "| 0.5 % energy of a 20 % eddy | p. 1489 | <<i:.2f>> % |\n"
    "| microscale \"approximately 0.01 centimeters\" | p. 1487 | <<j:.4f>> to <<k:.4f>> cm (0.58 to 5.2 cm/s) |",
    a=B["c1_uc_25"], b=B["c1_uc_20"], c=B["c1_we_radius_25"], d=B["c1_we_radius_20"], e=B["c1_we_diameter_25"], f=B["r0_turb_const"],
    g=B["c18_const_07"], h=B["c18_const_net"], i=100 * B["r0_energy_ratio"], j=B["r0_microscale_0.58"], k=B["r0_microscale_5.2"])
say("At 20 °C the coefficient from the three equations rounds to 1.52 when written on the bubble radius. The 5.3 rounds correctly for transition points from <<a:.4f>> to <<b:.4f>>. "
    "That range holds $1/\\sqrt2$, where the parabola of Eq. 12 has no net flow, and not 0.7 itself, which gives 5.4. The energy ratio uses an eddy "
    "mass proportional to $d^3$ and the velocity of Eq. 7. At 3.5 cm/s Eq. 6 gives a dissipation rate of <<e:.4f>> m²/s³.",
    a=B["c18_alpha_low"], b=B["c18_alpha_high"], e=B["r0_eps_3.5"])

# %% [markdown]
# ### R1. One fitted scale matches seven break-up nodes within tolerance

# %%
v = M.VC
fig, ax = plt.subplots(figsize=(6.8, 4.4))
f1 = DATA["fig1"]
ax.plot(v, f1.breakup_1_cm3_s, "ks", mfc="none", label="Fig. 1, break-up (digitised)")
ax.plot(v, f1.coalescence_1_cm3_s, "ko", label="Fig. 1, coalescence (digitised)")
ax.plot(v, F0.n * F0.b, "C0-", label="Eq. 32, one free scale")
for c_, s_ in ((1.0, "C3--"), (2.0, "C3-")):
    ax.plot(v, F0.rate(c_), s_, label=f"Eq. 22, c = {c_:g}, same scale")
ax.set(xlabel="bubble volume, cm³", ylabel="events, 1/(cm³ s)", title="Fig. 1 at 3.5 cm/s", ylim=(0, 0.42))
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("After one free scale, $n_i$ = <<n:.4f>> bubbles per cm³ and class, the largest relative deviation on the seven nodes from 0.03 to 0.15 cm³ is "
    "<<a:.1f>> % (25 °C) and <<b:.1f>> % (20 °C), below the CHOSEN 8 %. The first node, 0.01 cm³, is left out because it lies on the axis "
    "of the figure: it reads <<d0:.4f>>, the computed value is <<c0:.5f>>, and the reading error is 0.0009 (all in 1/(cm³ s)). The difference, <<g0:.5f>>, is <<q0:.1f>> times that error, and with this node the score would be <<d8:.2f>> (<<e8:.2f>> at 20 °C).",
    n=B["c2_n_i"], a=100 * B["c2_dev_25"], b=100 * B["c2_dev_20"], d0=f1.breakup_1_cm3_s.iloc[0], c0=B["c2_first_computed"],
    g0=B["c2_first_gap"], q0=B["c2_first_gap"] / 0.0009, d8=B["c2_dev_all"], e8=B["c2_dev_all_20"])
say("The other readings, by the same score (largest relative deviation after one scale):\n\n| step | reading | deviation |\n|---|---|---|\n"
    "| as used | 1.52 on the radius, eddies from 0.20, Eq. 6 as printed, equal $n_i$ | <<r0:.3f>> |\n"
    "| critical velocity | Weber number 2.3 on the diameter | <<r1:.3f>> |\n| smallest eddy | 0.10 | <<r2:.3f>> |\n| | 0.15 | <<r3:.3f>> |\n"
    "| | 0.25 | <<r4:.3f>> |\n| | 0.30 | <<r5:.3f>> |\n| dissipation | gas rate at the base pressure (Notation): Eq. 6 times <<pr:.3f>> | <<r6:.3f>> |\n"
    "| class numbers | fractions of Fig. 2 | <<r7:.3f>> |\n\nA smallest eddy of 0.25 scores slightly better than the printed 0.20, so the score is no measurement of that limit.",
    r0=B["c2_dev_25"], r1=B["read_we_diameter"], r2=B["read_cut_0.1"], r3=B["read_cut_0.15"], r4=B["read_cut_0.25"], r5=B["read_cut_0.3"],
    r6=B["read_eps_base"], r7=B["read_fig2_weights"], pr=B["r0_pressure_ratio"])
_z = DATA["zero"]
say("**The wave number.** On the break-up curve the fitted scale absorbs the factor 8 between $k = 1/r_e$ and $k = 1/d_e$. On the coalescence curve it does not: that rate goes with $n_i^2$, "
    "and with $k = 1/r_e$ it would be <<kl:.2f>> to <<kh:.2f>> times the drawn one at $c = 1$ over the length rules and partner ranges of R2, not <<ll:.2f>> to <<lh:.2f>> times. "
    "Even without any drainage limit ($c = 0$) the mean level for the eight classes would then be only <<lk0:.3f>>, so no factor $c$ brings the computed rate up to the drawn one. "
    "The rate per bubble of Fig. 14 favours $k = 1/d_e$ for the tested size distributions, without requiring a hold-up. Fig. 14 has a model value of <<m:.3f>> 1/s per "
    "bubble at 5.2 cm/s without salt. With the bars of Fig. 8 as the size distribution, Eq. 32 gives <<a:.3f>> 1/s (measured bars) and <<b:.3f>> 1/s (model bars). "
    "The four ratios to Fig. 14 (two sets of bars, two temperatures) run from <<lo:.2f>> to <<hi:.2f>>, inside the CHOSEN 0.75 to 1.25. With $k = 1/r_e$ the rate is <<k2:.2f>> 1/s. "
    "Without the rounding of the bars to whole percents the measured bars give <<nr:.3f>> 1/s (the page found no number of bubbles for the photographs behind Fig. 8).",
    nr=float(DATA["fig8"].data @ M.breakup_frequency(M.VC, 5.2, C0) / DATA["fig8"].data.sum()),
    m=_z[(_z.figure == 14) & (_z.kind == "model")].per_bubble_1_s.iloc[0], a=B["c3_b_data"], b=B["c3_b_model"], lo=B["c3_ratio_min"], hi=B["c3_ratio_max"], k2=B["read_k_radius"],
    lk0=M.fig1(replace(C0, k_de=2 * C0.k_de), DATA).level(0.0), kl=B["read_k_radius_lvl_min"], kh=B["read_k_radius_lvl_max"], ll=B["lvl_min_100"], lh=B["lvl_max_100"])
say("**Eddies below 20 %.** The paper calls these \"unlikely to contribute significantly to the overall break-up rate\" (p. 1489). Extending the page's Eq. 32 calculation from 20 % down to 5 % of the bubble size raises "
    "the rate on the measured bars of Fig. 8 at 5.2 cm/s by <<a:.1f>> % relative to the rate with the 20 % cutoff. At 3.5 cm/s the increase is <<b:.2f>> % at 0.03 cm³ and <<c:.1f>> % at 0.15 cm³. "
    "For the larger bubbles the limit is part of the model, not a detail.",
    a=100 * B["c4_share_fig8"], b=100 * B["c4_share_003"], c=100 * B["c4_share_015"])

# %% [markdown]
# ### R2. The coalescence curve does not follow with the same scale
#
# With the chosen kernel and partner inputs fixed, the page calculates the Eq. 22 level using the scale $n_i$ from the break-up fit. The page separates the two things a curve can tell:
# its **level** (computed over drawn with $n_i$ kept) and its **shape** (the largest relative deviation after one more free scale).
# The sums run over all partner bubbles, and the paper does not print which sizes take part. The figure and the scores that name no other
# range use the eight drawn classes.

# %%
cs = np.linspace(0, 3.5, 141)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for q_, l_, s_ in (("harm", "equivalent radius $r_{ij}$", "C0"), ("mean", "mean radius", "C1"), ("max", "larger radius", "C2")):
    F_ = M.fig1(replace(C0, length=q_), DATA)
    ax[0].plot(cs, [F_.dev(c_) for c_ in cs], s_, label=f"contact length: {l_}")
for c_ in C0.closures:
    ax[0].axvline(c_, color="0.5", lw=0.8, ls=":")
ax[0].set(xlabel="factor c on t/τ", ylabel="largest relative deviation", title="Shape of the drawn curve (dotted: tested closures)", ylim=(0, 0.62))
ax[0].legend(fontsize=8)
_e = np.linspace(0.85, 1.25, 33)
for q_, l_, s_ in (("harm", "equivalent radius", "C0"), ("mean", "mean radius", "C1"), ("max", "larger radius", "C2")):
    ax[1].plot(_e, [M.fig1(replace(C0, eps_factor=float(x_), length=q_), DATA).shape_fit()[0] for x_ in _e], s_, label=f"shape, {l_}")
ax[1].plot(_e, [M.fig1(replace(C0, eps_factor=float(x_)), DATA).level_fit() for x_ in _e], "C3--", label="level, equivalent radius")
ax[1].axvline(1.0, color="0.5", lw=0.8, ls=":")
ax[1].set(xlabel="dissipation rate over Eq. 6", ylabel="factor c", title="c that fits, eight drawn classes")
ax[1].legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_c4 = B["lvl_closures"]
assert all(_c4[a_] > _c4[b_] for a_, b_ in zip(sorted(_c4), sorted(_c4)[1:]))   # a smaller c lies further above
say("**Level for the tested closures.** With $n_i$ from the break-up curve and Eq. 6 as printed, the computed coalescence rate at the baseline closure ($c = 1$) lies above the drawn one at every node, for three length rules in Eq. 20 "
    "and largest partners of 0.15, 0.19, 0.25 and 0.31 cm³: by a factor of <<lo:.3f>> to <<hi:.3f>>. The smallest computed-to-drawn ratios for the four readings are <<a:.2f>> ($c$ = 0.094), <<b:.2f>> (0.125), <<d:.2f>> (0.75) and <<lo:.3f>> (1). "
    "The verdict of the page is that the smallest factor exceeds 2 (CHOSEN, set after the first run of this scan).\n\n"
    "The factor falls with the dissipation rate. At 1.10 times Eq. 6 the smallest is <<m:.2f>>. It reaches one at <<e1:.3f>> times Eq. 6 (<<e2:.3f>> with water at 20 °C).",
    lo=B["lvl_min_100"], hi=B["lvl_max_100"], a=_c4[C0.closures[0]], b=_c4[C0.closures[1]], d=_c4[C0.closures[2]], m=B["lvl_min_110"], e1=B["lvl_eps_one_25"], e2=B["lvl_eps_one_20"])
_t = B["partner_table"]
_n = dict(harm="equivalent", mean="mean", max="larger")
display(Markdown("**The partner range.** Equal numbers $n_i$ in all classes, 25 °C. The best $c$ is by shape; the level is computed over drawn at $c = 1$, smallest to largest node.\n\n"
                 "| largest partner, cm³ | radius in Eq. 20 | best c | deviation there | deviation at c = 1 | level at c = 1 |\n|---|---|---|---|---|---|\n"
                 + "\n".join(f"| {p_} | {_n[q_]} | {x_[0]:.3f} | {x_[1]:.3f} | {x_[2]:.3f} | {x_[3]:.2f} to {x_[4]:.2f} |" for (p_, q_), x_ in _t.items())))
say("The shape verdicts below hold for the eight drawn classes and flip with the partner range. With partners up to 0.25 cm³ the deviations at $c = 1$ are <<a:.3f>>, <<b:.3f>> and <<c:.3f>>, all three below the CHOSEN threshold 0.20, "
    "and the best factor falls to <<d:.2f>> to <<e:.2f>> over the three rules and both temperatures; only the equivalent radius stays, barely, inside the window 1.6 to 2.4 used below. So the shape of the drawn curve fixes no value of $c$ without the sizes that take part.",
    a=B["wide_dev1_harm"], b=B["wide_dev1_mean"], c=B["wide_dev1_max"], d=B["wide_c_min"], e=B["wide_c_max"])
say("**Gas fraction implied by equal numbers.** The fitted $n_i$ is the number in every class, partner classes included, so the classes carry a gas fraction of <<a:.2f>> for the eight drawn classes, "
    "<<b:.2f>> with partners up to 0.19 cm³, <<c:.2f>> up to 0.25 cm³ and <<d:.2f>> up to 0.31 cm³, against <<e:.3f>> from the correlation of Akita and Yoshida at 3.5 cm/s. "
    "So equal numbers give <<x8:.1f>> times the gas fraction of the correlation for the eight classes, and <<x25:.1f>> and <<x31:.1f>> times with partners up to 0.25 and 0.31 cm³: the smaller factors $c$ of the wider ranges go with a hold-up further from it.",
    a=B["k1_phi_8"], b=B["k1_phi_19"], c=B["k1_phi_25"], d=B["k1_phi_31"], e=B["k1_phi_ay"],
    x8=B["k1_phi_8"] / B["k1_phi_ay"], x25=B["k1_phi_25"] / B["k1_phi_ay"], x31=B["k1_phi_31"] / B["k1_phi_ay"])

# %%
say("**Shape, for the eight drawn classes.** The four readings tested are $c$ = 0.094 and 0.125 (Eq. 19 as printed, with either $h_o$), and 0.75 and 1 (the corrected equivalent radius, $r_{ij} = r$ for equal bubbles, with either $h_o$). "
    "For the equivalent radius in Eq. 20, at 25 °C:\n\n| c | 0.094 | 0.75 | 1 | 1.5 | 2 | 2.5 |\n|---|---|---|---|---|---|---|\n| deviation | <<a:.3f>> | <<b:.3f>> | <<c:.3f>> | <<d:.3f>> | <<e:.3f>> | <<f:.3f>> |\n\n"
    "For the eight drawn classes with two length rules (equivalent and mean radius), the four closures and both temperatures, <<n:d>> cases, the smallest deviation is <<m:.3f>>: none of these cases comes within the CHOSEN threshold 0.20. "
    "At $c = 1$ the smallest deviation over the two rules is <<w:.3f>> when Eq. 6 is multiplied by 0.85 to 1.25. "
    "Using the larger radius of the pair as a third reading of Eq. 20 gives <<x:.3f>> at $c = 1$, inside the threshold, and <<xl:.3f>> to <<xh:.3f>> over the same range of Eq. 6. The threshold therefore does not separate the tested closures from the curve for every rule. "
    "The verdict also rests on the first node: without the node at 0.01 cm³ of the coalescence curve the deviations at $c = 1$ are <<y0:.3f>> to <<y1:.3f>> over the three rules, with the best $c$ at <<z0:.2f>> to <<z1:.2f>>.",
    a=B["r2_dev_0.09375"], b=B["r2_dev_0.75"], c=B["r2_dev_1"], d=B["r2_dev_1.5"], e=B["r2_dev_2"], f=B["r2_dev_2.5"], n=len(B["closures"]), m=B["c5_min"], w=B["c5_eps_min"], x=B["read_max_radius_dev_c1"],
    xl=B["larger_eps_min"], xh=B["larger_eps_max"], y0=B["drop_dev1_min"], y1=B["drop_dev1_max"], z0=B["drop_c_min"], z1=B["drop_c_max"])
_s = B["shape"]
say("The best factor by shape, for the eight drawn classes:\n\n| length in Eq. 20 | c at 25 °C | deviation | c at 20 °C |\n|---|---|---|---|\n"
    "| equivalent radius | <<a:.3f>> | <<b:.3f>> | <<c:.3f>> |\n| mean radius | <<d:.3f>> | <<e:.3f>> | <<f:.3f>> |\n| larger radius | <<g:.3f>> | <<h:.3f>> | <<i:.3f>> |\n\n"
    "All six lie in the CHOSEN window 1.6 to 2.4, from <<c0:.2f>> to <<c1:.2f>>. The smaller radius of the pair gives <<s:.3f>>, outside the chosen factor window, with a deviation of <<t:.3f>>. "
    "Moving the eight nodes by the reading error (all 256 corners of ±0.0009) changes the first value to between <<l:.2f>> and <<u:.2f>>.",
    a=_s[25, "harm"][0], b=_s[25, "harm"][1], c=_s[20, "harm"][0], d=_s[25, "mean"][0], e=_s[25, "mean"][1], f=_s[20, "mean"][0],
    g=_s[25, "max"][0], h=_s[25, "max"][1], i=_s[20, "max"][0], s=B["read_min_radius_c"], t=B["read_min_radius_dev"], l=B["c6_corner_min"], u=B["c6_corner_max"], c0=B["c6_min"], c1=B["c6_max"])
say("**Shape against the dissipation rate.** At <<n:d>> values from 0.85 to 1.25 times Eq. 6 the factor of the eight drawn classes lies between <<a:.2f>> and <<b:.2f>> for the equivalent radius, and between <<c:.2f>> and <<d:.2f>> over the three length rules.",
    n=len(M.EPS_SCAN), a=B["c6_eps_min"], b=B["c6_eps_max"], c=B["c6_eps3_min"], d=B["c6_eps3_max"])
_l = B["level"]
_rb = M.fig1(replace(C0, eps_factor=B["r0_pressure_ratio"]), DATA).ratio(1.0)   # eight classes, gas rate at the base pressure
say("**The factor from the level, for the eight drawn classes.** At $c = 1$ the computed curve is on average <<l1:.2f>> times the drawn one, at $c = 2$ it is <<l2:.2f>> times. The levels agree at $c$ = <<a:.3f>> (equivalent radius) and <<b:.3f>> (mean radius), "
    "at 20 °C <<c:.3f>> and <<d:.3f>>: all four in the CHOSEN window 1.7 to 2.3. With the larger radius it is <<e:.3f>> and <<f:.3f>> (20 °C), and the last lies outside. "
    "The curve of a class is taken as half its pair sum, as Eq. 22 writes for the total; if every event of a class is counted, the level gives <<nh:.2f>>, outside the window.\n\n"
    "**This agreement of level and shape flips.** The level is steep in the dissipation rate, since the scale $n_i$ enters squared. The factor from the level drops to 1.7 at <<x17:.3f>> times Eq. 6 and to 1.5 at <<x15:.3f>> times. "
    "If the gas rate is taken at the base pressure, as the Notation says, the dissipation rate is <<pr:.3f>> times Eq. 6, the level gives <<lb:.2f>>, and for the eight classes the computed rate is then <<q0:.2f>> to <<q1:.2f>> times the drawn one at $c = 1$. "
    "The break-up curve itself passes its 8 % threshold from <<y0:.3f>> to <<y1:.3f>> times Eq. 6, so Fig. 1 does not exclude a rate 10 % higher.",
    l1=B["r2_level_1"], l2=B["r2_level_2"], a=_l[25, "harm"], b=_l[25, "mean"], c=_l[20, "harm"], d=_l[20, "mean"], e=_l[25, "max"], f=_l[20, "max"],
    x17=B["flip_level_17"], x15=B["flip_level_15"], pr=B["r0_pressure_ratio"], lb=B["flip_level_base"], y0=B["flip_dev_low"], y1=B["flip_dev_high"], nh=B["flip_level_all"], q0=_rb.min(), q1=_rb.max())
say("**Where the two rates cross, for the eight drawn classes.** The drawn curves cross at <<a:.4f>> cm³. With $c = 2$ the computed ones cross at <<b:.4f>> cm³ (both as straight lines between the nodes, one crossing each), "
    "within the CHOSEN 0.003 cm³. With water at 20 °C they cross at <<b2:.4f>> cm³, a gap of <<g2:.4f>> cm³, which misses that limit. At $c = 1$ (25 °C) the crossing is at <<c1:.4f>> cm³.",
    a=B["c9_drawn"], b=B["c9_model"], b2=B20["c9_model"], g2=B20["c9_gap"], c1=F0.crossing(F0.rate(1.0), F0.n * F0.b))
assert B20["c9_gap"] > 0.003

# %%
print("contact time of Eq. 20 with the bubble radius, ms")
print("U, cm/s    0.01 cm3 (r = {:.3f} cm)   0.15 cm3 (r = {:.3f} cm)".format(*M.radius([0.01, 0.15])))
for u_ in (0.58, 3.5, 5.2):
    print(f"{u_:7.2f} {1e3 * M.contact_time(M.radius(0.01), u_):16.1f} {1e3 * M.contact_time(M.radius(0.15), u_):24.1f}")
say("**The contact time.** Page 1489 says that \"contact times in turbulent dispersions calculated by Eq. 20 are approximately 10 ms\". The sentence stands in the section on salt solutions, names no bubble size or gas rate, and sets the contact time against film thinning times of hundreds of milliseconds. "
    "It is an order of magnitude and no test of the curve for distilled water. With the bubble radius as the length, the smallest value over the classes of Fig. 1 (0.01 to 0.15 cm³) "
    "and the gas rates of the study (0.58 to 5.2 cm/s) is <<a:.1f>> ms. Eq. 20 is monotonic in both, so that is the corner of the range. For the measured mean radius of 0.22 cm at 5.2 cm/s it is <<b:.1f>> ms. "
    "The smallest value falls to 15 ms at <<f:.3f>> times Eq. 6 and reaches 10 ms only at <<g:.2f>> times. A contact time of 10 ms instead of <<b:.1f>> ms is a factor of <<h:.2f>> on $t/\\tau$.",
    a=B["c8_min"], b=B["c8_tau_022"], f=B["c8_eps_flip"], g=B["c8_eps_10ms"], h=B["c8_tau_022"] / 10)
say("**Two readings that come close in shape and level when the calculation uses the eight drawn classes.** Neither is a combination that the paper's text states, and the page credits neither to the authors.\n\n"
    "| reading | c | deviation, two length rules | level | contact time at 0.22 cm, 5.2 cm/s |\n|---|---|---|---|---|\n"
    "| A: film disk radius equal to the bubble diameter, $h_o$ = 1e-4 m | 2 | <<a:.3f>>, <<b:.3f>> | <<c:.2f>> | <<d:.1f>> ms |\n"
    "| B: contact length $r/4$ (Eq. 19 as printed, used in Eq. 20 alone), $h_o$ = 1e-3 cm | <<e:.3f>> | <<f:.3f>>, <<g:.3f>> | <<h:.2f>> | <<i:.2f>> ms |\n\n"
    "The equivalent radius is listed first and the mean radius second. The paper takes the radius of the film disk as \"a constant fraction of the bubble radius\" and, in Eq. 18, as the bubble radius itself (p. 1488). Reading A needs twice that, so it departs from the printed assumption. "
    "B also gives a contact time of the order of the 10 ms above. That alone selects no reading: with a wider partner range the best $c$ is smaller, and many pairs of lengths and film thicknesses give the same $c$.",
    a=B["r2_dev_2"], b=B["readA_dev_mean"], c=B["r2_level_2"], d=B["c8_tau_022"], e=B["readB_factor"], f=B["readB_dev"], g=B["readB_dev_mean"], h=B["readB_level"], i=B["c8_tau_quarter"])

# %% [markdown]
# ### R3. The printed mean radii alone do not decide the factor
#
# The paper predicts mean radii of 0.24 cm at 4.4 cm/s and 0.23 cm at 5.2 cm/s, and measured 0.22 cm at both (p. 1494). The radius of
# the steady balance depends on the hold-up, which is not printed. The page asks which hold-up each reading needs, and compares it with a working band at 5.2 cm/s, inferred from
# the plotted rates, the mean bubble volume without salt in Fig. 13 (p. 1495) and the page's break-up calculation (the band is given below the figure). The lower end follows from the figures of the paper alone (two model curves and the volume of Fig. 13); the upper end uses the
# page's own break-up rate per bubble. The largest bubble of the paper's simulation is not printed either. The figure and the first
# two tables continue the classes to 1.2 cm³ (CHOSEN); the eight classes alone follow after them. The hold-ups and factors $c$ with classes up to 1.2 cm³
# come from classes of 0.005 cm³; finer classes shift the hold-ups by up to about 0.002 and the factors $c$ by up to about 0.006.

# %%
BAND = M.with_band(C0, DATA).band
phis = np.linspace(0.03, 0.30, 28)
fig, ax = plt.subplots(figsize=(6.8, 4.3))
for (c_, s_), col in zip(M.CASES, ("C0", "C1", "C2", "C3")):
    ax.plot(phis, [M.steady(5.2, c_, s_, float(p_), 0.005, C0)["r"] for p_ in phis], col, label=f"c = {c_:g}, {'with' if s_ else 'no'} shear")
ax.axhspan(0.225, 0.235, color="0.6", alpha=0.4, label="printed 0.23 cm with its rounding")
ax.axvspan(*BAND, color="C4", alpha=0.15, label=f"hold-up {BAND[0]:.3f} to {BAND[1]:.3f} (see text)")
ax.axvline(B["r3_phi_ay_5.2"], color="k", lw=0.8, ls=":", label="Akita and Yoshida")
ax.set(xlabel="gas hold-up", ylabel="radius of the mean volume, cm", title="Steady balance at 5.2 cm/s", ylim=(0.15, 0.50))
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
_g = lambda k: "{1:.3f} ({0:.3f} to {2:.3f})".format(*B[k])   # noqa: E731
display(Markdown("Hold-up at 5.2 cm/s for which the radius of the mean bubble volume is 0.23 cm (0.225 and 0.235 cm in brackets):\n\n| c | no shear | with shear |\n|---|---|---|\n"
                 f"| 1 | {_g('need_1_none')} | {_g('need_1_shear')} |\n| 2 | {_g('need_2_none')} | **{_g('need_2_shear')}** |"))
_v13 = float(DATA["fig13"].bubble_volume_cm3.iloc[0])
say("The band at 5.2 cm/s is <<bl:.3f>> to <<bh:.3f>> (rounded to 0.001). Its lower end: the rate per volume of the model curve of Fig. 5 over the rate per bubble of Fig. 11, times the mean volume without salt of Fig. 13 (<<v13:.4f>> cm³), gives <<a:.3f>>. "
    "Its upper end: the model curve of Fig. 7 over the page's rate per bubble, times the same volume, gives <<b:.3f>>. "
    "With the rate per bubble of Fig. 14 in place of the page's the upper end is <<bf:.3f>>, from the figures of the paper alone (two model curves and the same volume). The correlation of Akita and Yoshida gives <<p:.3f>>. "
    "Fig. 6 has a smaller mean volume for the same gas rate, <<v6:.4f>> cm³, from the runs of Figs. 4 to 7; the page takes Fig. 13 because the rates per bubble of Figs. 11 and 14 belong to the salt experiments, and neither choice puts all factors in one run. With it the band would be <<l6:.3f>> to <<h6:.3f>>, and <<i8:d>> of the four cases with the eight classes "
    "and <<i12:d>> with classes up to 1.2 cm³ would lie inside it with the whole interval. "
    "With the measured point of Fig. 5 over the measured point of Fig. 12 the same product is <<m13:.3f>> (volume of Fig. 13) or <<m6:.3f>> (volume of Fig. 6). "
    "Both lie in the interval that $c = 2$ with shear needs with classes up to 1.2 cm³; with the eight classes alone the first lies in the interval of $c = 2$ with shear and the second in that of $c = 1$ without shear.\n\n"
    "**With classes up to 1.2 cm³, of the four cases, <<n:d>> lie outside the band with their whole interval. The fourth, $c = 2$ with laminar shear, needs <<l2:.3f>> to <<h2:.3f>>: its lower end is "
    "within 0.002 (CHOSEN limit) of the lower edge of the band, so the page does not decide whether it lies inside.** The smallest gap or overlap of any case with the band is <<m:.3f>>.\n\n"
    "**The count depends on the dissipation rate.** For $c = 1$ without shear the interval starts to touch the band at <<f1:.2f>> times Eq. 6, and its central value enters at <<f2:.2f>> times; the number of cases outside, with the band kept as it is, then falls from <<n:d>> to <<n1:d>>. "
    "The interval of $c = 2$ with shear leaves the upper edge of the band at <<f3:.2f>> times Eq. 6; with the figures of the paper alone the upper edge is <<bf:.3f>>, and the upper end of that interval, <<h2:.3f>>, stays below it. "
    "With half the printed shear constant the interval of $c = 2$ runs up to <<h:.3f>>.",
    bl=BAND[0], bh=BAND[1], v13=_v13, v6=float(DATA["fig567"].V_bottom_cm3.iloc[7]), l6=B["band6"][0], h6=B["band6"][1], i8=B["x8_inside_fig6"], i12=B["c14_inside_fig6"],
    a=B["band_low"], b=B["band_high"], p=B["r3_phi_ay_5.2"], n=B["c14_outside"], n1=B["c14_outside"] - 1, m=B["c14_margin"], f1=B["flip_c1_edge"], f2=B["flip_c1_enters"], h=B["flip_half_shear_high"],
    m13=B["band_meas_13"], m6=B["band_meas_6"], bf=B["band_high_fig"], l2=B["c14_need_2_low"], h2=B["c14_need_2_high"], f3=B["flip_c2_leaves"])
assert B["band_high_fig"] > B["c14_need_2_high"]
assert B["c14_need_2_low"] <= min(B["band_meas_13"], B["band_meas_6"]) and max(B["band_meas_13"], B["band_meas_6"]) <= B["c14_need_2_high"]
assert B["x8_need_2_shear"][0] <= B["band_meas_13"] <= B["x8_need_2_shear"][2] and B["x8_need_1_none"][0] <= B["band_meas_6"] <= B["x8_need_1_none"][2]
say("**At the hold-up of Akita and Yoshida, with classes up to 1.2 cm³** (<<p1:.4f>> at 4.4 and <<p2:.4f>> at 5.2 cm/s) the printed radii need $c$ = <<a:.2f>> and <<b:.2f>> with shear, <<lo:.2f>> to <<hi:.2f>> with the rounding, inside the CHOSEN window 1.6 to 2.2. "
    "Without shear they need <<c:.2f>> and <<d:.2f>>. This verdict rests on their correlation, used for a column size they did not test, and on the dissipation rate: the smallest of these values reaches 1.6 at <<f16:.2f>> times Eq. 6. "
    "At 1.10 times Eq. 6 the printed radii need <<e1:.2f>> and <<e2:.2f>> with shear, at the base-pressure rate <<e3:.2f>> and <<e4:.2f>>. "
    "At Eq. 6 as printed, the level and the radii with shear give factors near 2. At about 6 % higher dissipation the factor from the level leaves its chosen window; of the radii only the upper rounding edge at 5.2 cm/s does, and the printed radii are still inside at 10 % higher. The factor from the level is then down to 1.5.\n\n"
    "| mean radius, cm | 4.4 cm/s | 5.2 cm/s |\n|---|---|---|\n| printed | 0.24 | 0.23 |\n| c = 1, no shear | <<r1:.4f>> | <<r2:.4f>> |\n| c = 1, shear | <<r3:.4f>> | <<r4:.4f>> |\n"
    "| c = 2, no shear | <<r5:.4f>> | <<r6:.4f>> |\n| c = 2, shear (A) | <<r7:.4f>> | <<r8:.4f>> |\n| c = 1.890, shear (B) | <<r9:.4f>> | <<r10:.4f>> |\n\n"
    "Reading B rounds to both printed values; reading A gives 0.22 at 5.2 cm/s.",
    p1=B["r3_phi_ay_4.4"], p2=B["r3_phi_ay_5.2"], a=B["c15_need_44"], b=B["c15_need_52"], lo=B["c15_min"], hi=B["c15_max"], c=B["c15_none_44"], d=B["c15_none_52"],
    f16=B["flip_c15_16"], e1=B["c15_110_44"], e2=B["c15_110_52"], e3=B["c15_base_44"], e4=B["c15_base_52"],
    **{f"r{i + 1}": B[f"r3_radius_{k}_{U}"] for i, (k, U) in enumerate((k, U) for k in ("1_none", "1_shear", "2_none", "2_shear", "B_shear") for U in (4.4, 5.2))})
assert [round(B[f"r3_radius_{k}_{U}"], 2) for k in ("B_shear", "2_shear") for U in (4.4, 5.2)] == [0.24, 0.23, 0.24, 0.22]
_x = lambda k: "{1:.3f} ({0:.3f} to {2:.3f})".format(*B[f"x8_need_{k}"])   # noqa: E731
say("**The eight classes alone.** Figs. 2 and 8 of the paper show eight classes. In the solutions with classes up to 1.2 cm³, <<a:.0f>> to <<b:.0f>> % of the gas volume lies in bubbles above 0.16 cm³ "
    "(four cases at 5.2 cm/s, each at the hold-up that gives 0.23 cm). With the eight classes alone ($h$ = 0.02 cm³, no pair merges beyond the last class) the hold-ups for 0.23 cm at 5.2 cm/s, with 0.225 and 0.235 cm in brackets, are:\n\n"
    "| c | no shear | with shear |\n|---|---|---|\n" f"| 1 | {_x('1_none')} | {_x('1_shear')} |\n| 2 | {_x('2_none')} | {_x('2_shear')} |\n\n"
    "Now $c = 1$ without shear needs <<p:.3f>>, and its interval runs across the lower edge of the band; the number of the four cases inside <<bl:.3f>> to <<bh:.3f>> with the whole interval is <<n:d>> (<<n20:d>> with water at 20 °C). "
    "At the hold-up of Akita and Yoshida, $c = 1$ without shear gives <<r1:.4f>> cm at 4.4 cm/s and <<r2:.4f>> cm at 5.2 cm/s, which round to the printed 0.24 and 0.23. The printed radii then need $c$ = <<c1:.2f>> and <<c2:.2f>> without shear, <<c3:.2f>> and <<c4:.2f>> with it. "
    "**The printed radii alone do not decide the factor.** The paper prints no hold-up and no largest class. With the shear term, which it describes for rates above 4.0 cm/s (p. 1487), $c = 1$ needs a hold-up of <<h1:.3f>> (classes up to 1.2 cm³) or <<h2:.3f>> (eight classes), below the band, "
    "and at the hold-up of Akita and Yoshida the radii need $c$ = <<lo:.2f>> to <<hi:.2f>>. At that hold-up only the eight-class calculation without shear returns the printed radii at $c = 1$.",
    a=100 * B["x8_above_min"], b=100 * B["x8_above_max"], p=B["x8_hold_none"], n=B["x8_inside"], n20=B20["x8_inside"], r1=B["x8_r_44"], r2=B["x8_r_52"],
    c1=B["x8_c_none_44"], c2=B["x8_c_none_52"], c3=B["x8_c_shear_44"], c4=B["x8_c_shear_52"], bl=BAND[0], bh=BAND[1],
    h1=B["need_1_shear"][1], h2=B["x8_need_1_shear"][1], lo=min(B[k] for k in ("x8_c_shear_44", "x8_c_shear_52", "c15_need_44", "c15_need_52")), hi=max(B[k] for k in ("x8_c_shear_44", "x8_c_shear_52", "c15_need_44", "c15_need_52")))
assert max(B["need_1_shear"][1], B["x8_need_1_shear"][1], B["x8_hold_none"]) < BAND[0]
assert B["x8_need_1_none"][0] < BAND[0] < B["x8_need_1_none"][2]

# %%
print("number fractions at 5.2 cm/s in classes of 0.02 cm3 (last one open), each case at the hold-up that gives 0.23 cm")
print("class centre, cm3 " + " ".join(f"{x_:6.2f}" for x_ in v))
print("Fig. 8, model     " + " ".join(f"{x_:6.3f}" for x_ in M.bars(DATA["fig8"].model)))
print("Fig. 8, data      " + " ".join(f"{x_:6.3f}" for x_ in M.bars(DATA["fig8"].data)))
for (c_, s_), q_ in B["fig8_bins"].items():
    print(f"c = {c_:g}, {'shear   ' if s_ else 'no shear'}   " + " ".join(f"{x_:6.3f}" for x_ in q_))
_f = B["fig57_factors"]
say("**What the other figures say** (shown, no verdict rests on them). With each case adjusted to a radius of the mean bubble volume of 0.23 cm, the four cases have maximum bin-fraction differences of <<a:.3f>> to <<b:.3f>> from the model bars of Fig. 8. The mean volume of Fig. 2 (<<v2:.4f>> cm³ at 3.5 cm/s, no shear) needs a hold-up of <<n1:.3f>> at $c = 1$ and <<n2:.3f>> at $c = 2$; Akita and Yoshida give <<p:.3f>>, and at that hold-up it needs $c$ = <<cf:.2f>>. "
    "At $c = 2$ the hold-ups that the printed sizes need are <<n2:.3f>>, <<n44:.3f>> and <<n52:.3f>> at 3.5, 4.4 and 5.2 cm/s (without shear at 3.5 cm/s, with shear at the higher rates). "
    "Taking the number of bubbles from the break-up curve of Fig. 7 and the factor from the coalescence curve of Fig. 5 gives $c$ = <<lo:.2f>> to <<hi:.2f>> over <<k:d>> choices of gas rate, size distribution and shear. "
    "All <<k:d>> tested cases give factors above 1, with the fitted value depending on the gas rate, the assumed size distribution and the inclusion of shear.",
    a=B["fig8_gap_min"], b=B["fig8_gap_max"], v2=B["fig2_mean_volume"], n1=B["fig2_need_1"], n2=B["fig2_need_2"], p=M.holdup_akita(3.5), cf=B["fig2_c_ay"], n44=B["need_2_shear_44"], n52=B["c14_need_2_shear"], lo=B["fig57_min"], hi=B["fig57_max"], k=len(_f))

# %% [markdown]
# ### R4. Attraction in the film has a closed form, and it cannot raise the ratio
#
# Eq. 17 (p. 1488) contains the attraction between the film surfaces. The paper says that its inclusion "necessitates a numerical solution"
# and that it had "only a slight influence on the overall coalescence time". For clean water the
# drainage equation is separable, and the page derives
#
# $$\frac{t}{\{r^3\rho_l/(16\sigma)\}^{1/2}} = \frac{2}{m}\left[\sinh^{-1}\left(\frac{h_o}{h_*}\right)^{m/2} - \sinh^{-1}\left(\frac{h_f}{h_*}\right)^{m/2}\right],$$
#
# with $m = 3$ and $h_*^3 = Ar/(12\pi\sigma)$ for the printed term $A/(6\pi h^3)$, and $m = 4$ and $h_*^4 = Br/(2\sigma)$ for a retarded term
# $B/h^4$. The paper prints $B = 1.5\times10^{-19}$ erg cm (p. 1495) for its numerical solutions in the section on salt solutions, and no value of $A$; the page applies $B$ to water. For $h_* \to 0$ the right side is $\ln(h_o/h_f)$ of Eq. 18.
# Attraction adds to the driving force at every thickness, so it can only shorten the drainage.

# %%
print("retarded attraction, B = 1.5e-19 erg cm: drainage time over that of Eq. 18")
for (r_, h_), x_ in zip(((0.16, 1e-2), (0.16, 1e-3), (0.22, 1e-2), (0.22, 1e-3)), B["film_ratios"]):
    print(f"  r = {r_:.2f} cm, h_o = {h_:.0e} cm, h* = {1e7 * M.film_scale(r_, C0.B_ret, 4):.1f} nm: {x_:.4f}")
say("With the printed $B$ the drainage time falls to <<a:.3f>> to <<b:.3f>> of Eq. 18 for these radii and film thicknesses. A ratio above the printed one ($c > 1$) needs a longer drainage or a shorter contact, "
    "so attraction works in the wrong direction.", a=B["c11_min"], b=B["c11_max"])

# %% [markdown]
# ### R5. Which collisions count

# %%
print("collisions of the measured bars of Fig. 8, Eqs. 8 to 15")
print("U, cm/s   hold-up   shear / turbulence   shear / all")
for (u_, p_), x_ in B["share"].items():
    print(f"{u_:7.1f} {p_:9.4f} {B['over'][u_, p_]:20.3f} {x_:13.3f}")
say("The paper states that \"the turbulent collision mechanism dominates\" (p. 1490-1491) for its conditions. Omitting shear in the two low-rate cases, the largest buoyant-to-turbulent collision-rate ratio among the tested class pairs is "
    "<<a:.3f>> at 0.58 cm/s and <<b:.3f>> at 3.5 cm/s. It falls with the gas rate, because only the turbulent rate contains $\\epsilon$.\n\n"
    "Above 4.0 cm/s shear counts. The paper says that shear collisions \"become important at higher gas sparge rates when heterogeneous operation is achieved\" (p. 1491). With Eqs. 11 to 15 and the measured Fig. 8 size distribution, laminar shear accounts for <<lo:.0f>> to <<hi:.0f>> % of collisions at the five tested gas-rate/hold-up pairs (4.4 and 5.2 cm/s, hold-ups <<p:.4f>> to <<q:.3f>>). At 5.2 cm/s and the hold-up of Akita and Yoshida it is <<o:.2f>> times the turbulent rate. "
    "The size of the share needs a hold-up, which the paper does not print, so it is no test of the paper's expectation that shear \"will not play a significant role at the relatively low gas rates employed\" (p. 1487). Eq. 14 gives a centre-line velocity of <<u:.0f>> cm/s there, so the size of the term rests on that model. "
    "The paper also says that the circulation model \"was used to predict the maximum circulating velocity for the gas sparge rates above 4.0 cm/s\" (p. 1487), which here are 4.4 and 5.2 cm/s, and it lists laminar shear among the mechanisms that Eq. 22 needs (p. 1490). The captions of Figs. 5 and 8 do not mention shear. The page does not decide which of the two statements holds for the curves of the paper.",
    a=B["c17_ratio_0.58"], b=B["c17_ratio_3.5"], lo=100 * B["c16_share_min"], hi=100 * B["c16_share_max"], p=B["r3_phi_ay_4.4"], q=BAND[1], o=B["c16_over_turb_52"], u=B["c16_u_max_52"])

# %% [markdown]
# ### R6. The break-up points of Fig. 7 against the balance between the ports
#
# The paper has no direct measurement of break-up: "Bubble size results in conjunction with coalescence data were used to determine
# bubble break-up rates through use of a simple population balance" (p. 1492, Eqs. 35 and 36). The break-up points of Fig. 7 are the
# result of that balance, so the table below checks their consistency with Figs. 5 and 6, using the port balance derived below.
#
# Between the two ports the number of bubbles changes by break-up minus coalescence. Eqs. 35 and A5 give
# $\beta - \Gamma = (U_g/L_p)(1/\bar V_{top} - 1/\bar V_{bottom})$ with $L_p = 1$ m, and the hold-up cancels. Eq. 36 as printed carries an extra
# $H_T/L_p = 2$, which this balance does not give; the factor results if the number of bubbles in the whole column (Eq. 34) is divided by the volume between the ports (Eq. 35).

# %%
_u = DATA["fig567"].U_cm_s.to_numpy()
print("points of Figs. 5 to 7 (digitised), 1/(cm3 s)")
print("U, cm/s   break-up - coalescence, plotted   needed by Fig. 6   ratio")
for u_, a_, b_ in zip(_u, B["plotted"], B["need"]):
    print(f"{u_:7.2f} {a_:24.4f} {b_:24.4f} " + (f"{a_ / b_:14.2f}" if abs(b_) > 1e-9 else f"{'-':>14}"))
say("The ratio of plotted net bubble-number production to that inferred from the mean volumes in Fig. 6 is <<a:.2f>> and <<b:.2f>> at the two lowest gas rates, <<c0:.2f>> and <<c:.2f>> at 1.31 and 1.75 cm/s, <<d:.2f>> and <<e:.2f>> at 2.62 and 3.49 cm/s, and <<f:.2f>> at 4.37 cm/s. "
    "With the extra factor 2 of Eq. 36 the first two ratios would be half as large. "
    "At 5.2 cm/s the two ports have the same mean volume, and the two rates agree within the reading error of 0.01 1/(cm³ s). The page does not know where the differences come from; they lie inside the paper's data reduction and its digitised points, not between two independent measurements.",
    a=B["c19_ratio_058"], b=B["c19_ratio_087"], c=B["c19_ratio_175"],
    c0=B["c19_ratio_131"], d=B["c19_ratio_262"], e=B["c19_ratio_349"], f=B["c19_ratio_437"])

# %% [markdown]
# ## Validation
#
# None of these checks uses the figures.

# %%
print("steady balance at 5.2 cm/s, c = 2, shear, hold-up of Akita and Yoshida: classes against collocation")
print("    h, cm3   radius gap, cm   rate gap     order (rate)")
for h_, x_, y_, o_ in zip(M.LADDER, B["gap_r"], B["gap_rate"], (float("nan"), *B["order_rate"])):
    print(f"{h_:10.4f} {x_:14.2e} {y_:11.2e} " + (f"{o_:12.2f}" if np.isfinite(o_) else f"{'-':>12}"))
_o = B["own_orders"]
say("**Two routes for the balance.** On the finest classes the radius is <<a:.1e>> cm and the rate per bubble <<b:.2f>> % away from the collocation (CHOSEN limits 3e-4 cm and 0.3 %). "
    "The **orders against the collocation** are <<o1:.2f>> and <<o2:.2f>> for the last three levels, inside the CHOSEN window 1.0 to 1.35 of a first-order scheme. The **orders from successive differences** of the class results alone are "
    "<<s1:.2f>> and <<s2:.2f>>, and their extrapolated rate differs from the collocation by <<e:.1e>> relative. The collocation on a second, coarser set of panels changes the rate by "
    "less than 1e-5 (checked below). The two routes share the kernel functions, not the discretisation.",
    a=B["c12_r_gap"], b=100 * B["c12_rate_gap"], o1=B["order_rate"][1], o2=B["order_rate"][2], s1=_o[0], s2=_o[1], e=B["c12_limit_gap"])

# %%
print("the four cases at 5.2 cm/s, hold-up of Akita and Yoshida, h = 0.0025 cm3")
print("case               radius gap, cm   rate gap   largest class over peak")
_phi = B["r3_phi_ay_5.2"]
ROUTES = {}
for c_, s_ in M.CASES:
    a_, b_, z_ = M.steady(5.2, c_, s_, _phi, 0.0025, C0), M.reference(5.2, c_, s_, _phi, C0), M.reference(5.2, c_, s_, _phi, C0, coarse=True)
    ROUTES[c_, s_] = (abs(a_["r"] - b_["r"]), abs(a_["rate"] / b_["rate"] - 1), abs(z_["rate"] / b_["rate"] - 1))
    print(f"c = {c_:g}, {'shear   ' if s_ else 'no shear'} {ROUTES[c_, s_][0]:17.1e} {ROUTES[c_, s_][1]:10.1e} {'below 1e-3' if a_['tail'] < 1e-3 else 'ABOVE 1e-3':>16}")
assert max(x_[2] for x_ in ROUTES.values()) < 1e-5
say("The limits that were fixed for the case above also hold for the other three (largest gaps <<a:.1e>> cm and <<b:.2f>> %).", a=max(x_[0] for x_ in ROUTES.values()), b=100 * max(x_[1] for x_ in ROUTES.values()))
assert max(x_[0] for x_ in ROUTES.values()) < 3e-4 and max(x_[1] for x_ in ROUTES.values()) < 3e-3
say("**Film drainage.** The closed form of R4 agrees with adaptive quadrature of the clean-water drainage equation to better than 1e-10 for two radii and two film thicknesses "
    "(here <<g:.0e>>), using the Eq. 17 attraction term for $m = 3$ with an illustrative $A = 10^{-13}$ erg (the paper prints no value) and the retarded term for $m = 4$.", g=B["c10_gap"])
say("**Identities, true by construction.** The class scheme conserves the gas volume, and at steady state one bubble is lost per coalescence and one gained per break-up. Both hold to better than 1e-12 of the turnover "
    "(here <<v:.0e>> and <<n:.0e>>). They test the code, not the model. `check_jacobian` finds the exact Jacobian within 1e-5 of finite differences (here <<j:.0e>>).",
    v=B["c20_volume"], n=B["c20_number"], j=B["c20_jacobian"])

# %% [markdown]
# ### Claims and break table
#
# The page registers its claims with their checks. The break table then injects one defect, or one competing reading, at a time through
# the configuration, and shows which claims fail. A row named "sensitivity" swaps a CHOSEN value of the page for an alternative and is no defect. In the row with the
# wave number 1/r_e 55 claims have no value and are not counted as failed. For 53 the study stops: no factor c from 0 to 6, or no dissipation rate from 0.9 to 1.4 times
# Eq. 6, brings the computed level to the drawn one. For two no hold-up from 0.02 to 0.45 gives the printed radius.

# %%
V = lambda r: dict(rtol=r)   # noqa: E731
CH = "chosen"
W = lambda note, lo=None, hi=None: dict(min=lo, max=hi, basis=CH, note=note)   # noqa: E731
ID = lambda note: dict(max=1e-12, basis="identity", note=note)   # noqa: E731
SPEC = [  # (name, kind, options)
    ("c1_uc_25", "bound", W("1.52 within 2 %", 1.52 * 0.98, 1.52 * 1.02)), ("c1_uc_20", "bound", W("1.52 within 2 %", 1.52 * 0.98, 1.52 * 1.02)),
    ("c1_we_radius_25", "value", V(1e-6)), ("c1_we_radius_20", "value", V(1e-6)), ("c1_we_diameter_25", "value", V(1e-6)),
    ("r0_turb_const", "value", V(1e-9)), ("r0_energy_ratio", "value", V(1e-6)), ("r0_microscale_0.58", "value", V(1e-6)),
    ("r0_microscale_5.2", "value", V(1e-6)), ("r0_eps_3.5", "value", V(1e-6)), ("r0_pressure_ratio", "value", V(1e-6)),
    ("c18_tenths_07", "exact", dict(margin=B["c18_margin_07"], min_margin=0.005, note="tenths; Eq. 13 at 0.7 rounds to 5.4")),
    ("c18_tenths_net", "exact", dict(margin=B["c18_margin_net"], min_margin=0.005, note="tenths; Eq. 13 at 1/sqrt(2) rounds to 5.3")),
    ("c18_const_07", "value", V(1e-6)), ("c18_const_net", "value", V(1e-6)), ("c18_alpha_low", "value", V(1e-6)), ("c18_alpha_high", "value", V(1e-6)),
    ("c2_dev_25", "bound", W("DIGITISED Fig. 1, 7 nodes, one scale", hi=0.08)), ("c2_dev_20", "bound", W("the same with water at 20 C", hi=0.08)),
    ("c2_n_i", "value", V(1e-6)), ("c2_first_computed", "value", V(1e-6)),
    ("c3_ratio_min", "bound", W("rate per bubble over DIGITISED Fig. 14, 4 cases", 0.75, 1.25)), ("c3_ratio_max", "bound", W("the same, largest", 0.75, 1.25)),
    ("c3_b_data", "value", V(1e-6)), ("c3_b_model", "value", V(1e-6)),
    ("c4_share_fig8", "bound", W("added by eddies of 5 to 20 %, DIGITISED Fig. 8 data bars, 5.2 cm/s", 0.25)),
    ("c4_share_003", "bound", W("the same at 0.03 cm3, 3.5 cm/s", hi=0.02)), ("c4_share_015", "value", V(1e-6)),
    ("read_we_diameter", "value", V(1e-5)), ("read_cut_0.1", "value", V(1e-5)), ("read_cut_0.15", "value", V(1e-5)), ("read_cut_0.25", "value", V(1e-5)),
    ("read_cut_0.3", "value", V(1e-5)), ("read_eps_base", "value", V(1e-5)), ("read_fig2_weights", "value", V(1e-5)), ("read_k_radius", "value", V(1e-5)),
    ("read_min_radius_c", "value", V(1e-4)), ("read_min_radius_dev", "value", V(1e-4)), ("read_max_radius_dev_c1", "value", V(1e-5)),
    ("c2_first_gap", "value", V(1e-5)), ("c2_dev_all", "value", V(1e-5)),
    ("lvl_min_100", "bound", W("smallest computed over drawn coalescence, c = 1, Eq. 6 as printed, 3 length rules x 4 partner ranges, DIGITISED Fig. 1; the limit was set after the first run", 2.0)),
    ("lvl_smallest_100", "value", V(1e-5)), ("lvl_min_110", "value", V(1e-5)), ("lvl_eps_one_25", "value", V(1e-5)), ("lvl_eps_one_20", "value", V(1e-5)),
    ("wide_dev1_worst", "bound", W("largest shape deviation at c = 1 over 3 length rules, partners up to 0.25 cm3: the verdict of c5_min flips", hi=0.20)),
    *[(f"wide_dev1_{q_}", "value", V(1e-5)) for q_ in M.RULES], ("wide_c_min", "value", V(1e-4)), ("wide_c_max", "value", V(1e-4)),
    ("larger_eps_min", "value", V(1e-5)), ("larger_eps_max", "value", V(1e-5)), ("c6_eps3_min", "value", V(1e-4)), ("c6_eps3_max", "value", V(1e-4)),
    ("drop_dev1_min", "value", V(1e-5)), ("drop_dev1_max", "value", V(1e-5)), ("drop_c_min", "value", V(1e-4)), ("drop_c_max", "value", V(1e-4)),
    ("c5_min", "bound", W("eight drawn classes: smallest shape deviation, 4 closures x 2 lengths x 2 temperatures, DIGITISED Fig. 1", 0.20)),
    ("c5_eps_min", "value", V(1e-5)),
    ("c6_min", "bound", W("eight drawn classes: best c by shape, 3 lengths x 2 temperatures", 1.6, 2.4)), ("c6_max", "bound", W("the same, largest", 1.6, 2.4)),
    ("c6_eps_min", "bound", W("eight drawn classes, equivalent radius: best c by shape, Eq. 6 times 0.85 to 1.25", 1.6, 2.4)), ("c6_eps_max", "bound", W("the same, largest", 1.6, 2.4)),
    ("c6_harm", "value", V(1e-4)), ("c6_harm_dev", "value", V(1e-4)), ("c6_mean_dev", "value", V(1e-4)), ("c6_corner_min", "value", V(1e-4)), ("c6_corner_max", "value", V(1e-4)),
    ("c7_min", "bound", W("c by level, 2 lengths x 2 temperatures", 1.7, 2.3)), ("c7_max", "bound", W("the same, largest", 1.7, 2.3)),
    ("c7_harm", "value", V(1e-6)), ("c7_radius_max", "value", V(1e-6)),
    *[(f"r2_dev_{q_}", "value", V(1e-5)) for q_ in ("0.09375", "0.75", "1", "1.5", "2", "2.5")], ("r2_level_1", "value", V(1e-5)), ("r2_level_2", "value", V(1e-5)),
    ("readA_dev_mean", "value", V(1e-5)), ("readB_factor", "value", V(1e-9)), ("readB_dev", "value", V(1e-5)), ("readB_dev_mean", "value", V(1e-5)), ("readB_level", "value", V(1e-5)),
    ("c8_min", "bound", W("ms, Eq. 20 over 0.01 to 0.15 cm3 and 0.58 to 5.2 cm/s; printed: approximately 10", 15.0)),
    ("c8_tau_022", "value", V(1e-6)), ("c8_tau_quarter", "value", V(1e-6)), ("c8_eps_flip", "value", V(1e-6)), ("c8_eps_10ms", "value", V(1e-6)),
    ("c9_drawn", "value", V(1e-6)), ("c9_model", "value", V(1e-6)), ("c9_gap", "bound", W("cm3, crossing at c = 2 against DIGITISED Fig. 1", hi=0.003)),
    ("c10_gap", "bound", dict(max=1e-10, basis="tolerance", note="closed form against quadrature, 8 cases")),
    ("c11_min", "bound", W("drainage time over Eq. 18 with the printed B", 0.84, 0.90)), ("c11_max", "bound", W("the same, largest", 0.84, 0.90)),
    ("c12_r_gap", "bound", W("cm, classes at 0.0025 cm3 against the collocation", hi=3e-4)), ("c12_rate_gap", "bound", W("relative, the same", hi=3e-3)),
    ("c12_limit_gap", "bound", W("relative, extrapolated class rate against the collocation", hi=1e-3)),
    ("c13_order_min", "bound", W("order of the rate against the collocation", 1.0, 1.35)), ("c13_order_max", "bound", W("the same, largest", 1.0, 1.35)),
    ("c14_outside", "exact", dict(margin=B["c14_margin"], min_margin=0.002, note="of 4 cases with the whole rounding interval outside the hold-up band, classes up to 1.2 cm3")),
    ("c14_edge_gap", "bound", W("hold-up, lower end of the interval of c = 2 with shear against the lower edge of the band, classes up to 1.2 cm3", hi=0.002)),
    ("c14_need_2_shear", "value", V(1e-5)), ("c14_need_2_low", "value", V(1e-5)), ("c14_need_2_high", "value", V(1e-5)), ("c14_need_1_none", "value", V(1e-5)), ("c14_need_1_none_high", "value", V(1e-5)),
    ("c15_min", "bound", W("c needed at the Akita-Yoshida hold-up with shear, classes up to 1.2 cm3, 2 gas rates with rounding edges", 1.6, 2.2)), ("c15_max", "bound", W("the same, largest", 1.6, 2.2)),
    *[(f"c15_{k}_{t_}", "value", V(1e-5)) for k in ("need", "none", "110", "base") for t_ in (44, 52)],
    ("x8_hundredths_44", "exact", dict(margin=B["x8_margin_44"], min_margin=0.001, note="0.01 cm; eight classes, c = 1, no shear, 4.4 cm/s; printed 0.24")),
    ("x8_hundredths_52", "exact", dict(margin=B["x8_margin_52"], min_margin=0.001, note="0.01 cm; the same at 5.2 cm/s; printed 0.23")),
    ("x8_inside", "exact", dict(margin=B["x8_gap"], min_margin=0.002, note="of 4 cases with the whole rounding interval inside the hold-up band, eight classes alone")),
    *[(f"x8_{k}", "value", V(1e-5)) for k in ("r_44", "r_52", "hold_none", "hold_shear", "c_none_44", "c_none_52", "c_shear_44", "c_shear_52")],
    ("fig2_c_ay", "value", V(1e-5)), ("need_2_shear_44", "value", V(1e-5)), ("band_high_fig", "value", V(1e-6)),
    ("band_fig_fits", "exact", dict(margin=B["band_fig_margin"], min_margin=0.001, note="1 if the interval of c = 2 with shear ends inside the band of the figures alone")),
    *[(f"r3_radius_{k}_{U}", "value", V(1e-5)) for k in ("1_none", "1_shear", "2_none", "2_shear", "B_shear") for U in (4.4, 5.2)],
    ("r3_phi_ay_4.4", "value", V(1e-6)), ("r3_phi_ay_5.2", "value", V(1e-6)),
    ("c16_share_min", "bound", W("shear over all collisions, 4.4 and 5.2 cm/s, hold-up from that of Akita and Yoshida at 4.4 cm/s to the upper edge of the band", 0.40)), ("c16_share_max", "value", V(1e-6)),
    ("c16_over_turb_52", "value", V(1e-6)), ("c16_u_max_52", "value", V(1e-6)),
    ("c17_ratio_0.58", "bound", W("largest buoyant over turbulent rate, 36 pairs", hi=0.3)), ("c17_ratio_3.5", "bound", W("the same at 3.5 cm/s", hi=0.3)),
    ("c19_ratio_058", "bound", W("consistency of the paper's data reduction: plotted over needed number change, DIGITISED Figs. 5 to 7, 0.58 cm/s", hi=0.5)), ("c19_ratio_087", "bound", W("the same at 0.87 cm/s", hi=0.5)), *[(f"c19_ratio_{t_}", "value", V(1e-6)) for t_ in ("175", "262", "349")],
    ("c20_volume", "bound", ID("gas volume over turnover, two states")), ("c20_number", "bound", ID("coalescence over break-up at steady state")),
    ("c20_jacobian", "bound", dict(max=1e-5, basis="tolerance", note="check_jacobian, 60 classes, starting state")),
    ("fig8_gap_min", "value", V(1e-4)), ("fig8_gap_max", "value", V(1e-4)), ("fig2_need_1", "value", V(1e-5)), ("fig2_need_2", "value", V(1e-5)), ("fig57_min", "value", V(1e-5)), ("fig57_max", "value", V(1e-5)),
    ("band_low", "value", V(1e-6)), ("band_high", "value", V(1e-6)), ("band_meas_13", "value", V(1e-6)), ("band_meas_6", "value", V(1e-6)),
    *[(f"k1_phi_{t_}", "value", V(1e-5)) for t_ in ("8", "19", "25", "31", "ay")], ("read_k_radius_lvl_min", "value", V(1e-5)), ("read_k_radius_lvl_max", "value", V(1e-5)),
    *[(f"flip_{k}", "value", V(1e-5)) for k in ("level_17", "level_15", "level_base", "dev_low", "dev_high", "c1_edge", "c1_enters", "half_shear_high", "c2_leaves", "c15_16", "level_all")],
]
for name, kind, opt in SPEC:
    if kind == "exact":
        claims.exact(name, int(B[name]), **opt)
    else:
        getattr(claims, kind)(name, float(B[name]), **opt)
# numbers written by hand in the opening text
claims.says("4.5 %", "c2_dev_25")
claims.says("at least 2.39", "lvl_smallest_100")
claims.says("1.16", "lvl_eps_one_25")
claims.says("1.19", "r0_pressure_ratio")

# %%
_v = [(n_, k_, o_) for n_, k_, o_ in SPEC if n_ in B20 and (k_ == "exact" or (k_ == "bound" and o_["basis"] == CH))]
_bad = [n_ for n_, k_, o_ in _v if (B20[n_] != B[n_] if k_ == "exact" else not (o_["min"] or -np.inf) <= B20[n_] <= (o_["max"] or np.inf))]
say("**Water at 20 °C.** Of the <<n:d>> verdicts with a CHOSEN threshold or a count that were rerun with the 20 °C water and air properties, <<k:d>> hold" + ("; not at 20 °C: " + ", ".join(f"`{x_}`" for x_ in _bad) if _bad else "") + ".", n=len(_v), k=len(_v) - len(_bad))

# %%
R_ = lambda **k: replace(C0, **k)   # noqa: E731
ROWS = [  # (label, configuration, studies rerun)
    ("Eq. 28 without its viscosity factor", R_(visc_exp=0.0), ("constants",)),
    ("transition point 0.75 in Eq. 13", R_(alpha=0.75, alpha_net=0.75), ("constants",)),
    ("5.4 for the 5.3 of Eq. 13", R_(c_shear=5.4), ("constants", "mechanisms")),
    ("1.5 for the 1.4 of Eq. 7", R_(c_u=1.5), ("constants", "breakup")),
    ("liquid depth 2.5 m, viscosity 20 % higher", R_(H_T=250.0, nu=1.2 * C0.nu), ("constants", "radii")),
    ("Weber number 2.3 on the diameter", R_(c_uc=C0.c_uc / np.sqrt(2)), ("breakup",)),
    ("critical velocity doubled", R_(c_uc=2 * C0.c_uc), ("breakup",)),
    ("smallest eddy 0.10", R_(cut=0.10), ("constants", "breakup")),
    ("wave number 1/r_e", R_(k_de=2.0), ("breakup", "holdup", "readings", "coalescence", "partners")),
    ("surface tension 71 dyn/cm", R_(sigma=71.0), ("breakup", "readings", "coalescence", "partners", "corners", "contact", "holdup", "radii", "eight", "mechanisms", "figures", "flips")),
    ("c = 2 counted as a printed closure", R_(closures=(*C0.closures, 2.0)), ("coalescence",)),
    ("shape fit fed the computed curve at c = 1", R_(fit_target="c1"), ("coalescence",)),
    ("Eq. 22 without its 1/2", R_(half=1.0), ("coalescence", "partners")),
    ("Eq. 22 with 1/4 for its 1/2", R_(half=0.25), ("partners",)),
    ("sensitivity: c = 2 in the level bound", R_(c_level=2.0), ("partners",)),
    ("sensitivity: partners to 0.15, not 0.25 cm3", R_(partners_wide=0.15), ("partners",)),
    ("sensitivity: node 0.03, not 0.01 cm3, left out", R_(drop_node=1), ("partners",)),
    ("sensitivity: classes to 0.24, not 0.16 cm3", R_(v_top=0.24), ("eight",)),
    ("coalescence curve read 0.002 too high", R_(read_shift=0.002), ("coalescence", "partners")),
    ("crossing computed at c = 1", R_(c_cross=1.0), ("coalescence",)),
    ("reading B with contact length r/2", R_(contact_B=0.5), ("coalescence",)),
    ("contact length r/4", R_(contact=0.25), ("contact",)),
    ("film thickness 1e-3 cm in Eq. 18", R_(log_h=np.log(1e3)), ("coalescence", "partners", "radii", "eight")),
    ("pair length in Eq. 20: mean radius", R_(length="mean"), ("coalescence",)),
    ("dissipation rate 10 % higher", R_(eps_factor=1.1), ("contact", "coalescence", "partners", "holdup")),
    ("closed form alone: exponent m - 1", R_(film_power_closed=-1.0), ("film",)),
    ("attraction constant B 100 times larger", R_(B_ret=100 * C0.B_ret), ("film",)),
    ("classes alone: two equal halves as daughters", R_(daughters="halves"), ("balance",)),
    ("classes alone: quarter share of the edge cell lost", R_(edge_split=False), ("balance",)),
    ("coalescence loss 1 % low in the Jacobian alone", R_(jac_factor=0.99), ("balance",)),
    ("half the shear constant", R_(c_shear=C0.c_shear / 2), ("holdup", "mechanisms")),
    ("half the hold-up", R_(holdup_factor=0.5), ("radii",)),
    ("collision cross-section 4 times larger (geometric)", R_(cross_section=4.0), ("mechanisms",)),
    ("buoyant cross-section 4 times larger", R_(buoy_section=4.0), ("mechanisms",)),
    ("bottom volume at 0.58 cm/s read as 0.030 cm3", R_(v_bottom=((0, 0.030),)), ("ports",)),
    ("bottom volume at 0.87 cm/s read as 0.030 cm3", R_(v_bottom=((1, 0.030),)), ("ports",)),
    *[(f"mean volume of Fig. 13 times {f_:g} for the band", R_(v_band_factor=f_), ("figures", "holdup", "eight", "mechanisms", "flips")) for f_ in (0.88, 1.12)],
    ("bottom volume at 5.24 cm/s read as 0.038 cm3", R_(v_bottom=((7, 0.038),)), ("ports", "figures")),
    ("bottom volume at 5.24 cm/s read as 0.044 cm3", R_(v_bottom=((7, 0.044),)), ("figures",)),
    ("bottom volume at 2.62 cm/s read as 0.040 cm3", R_(v_bottom=((4, 0.040),)), ("ports",)),
    ("bottom volume at 3.49 cm/s read as 0.042 cm3", R_(v_bottom=((5, 0.042),)), ("ports",)),
    ("bottom volume at 1.75 cm/s read as 0.036 cm3", R_(v_bottom=((3, 0.036),)), ("ports",)),
]
claims.define_rows([r_ for r_, _, _ in ROWS])
BREAK = []
for row, cfg, only in ROWS:
    Db = M.run(cfg, only, DATA)
    for name, kind, opt in SPEC:
        if name in Db:
            BREAK.append((row, name, Db[name], claims.breaks(row, name, Db[name])))

# %%
print(f"{'injected defect or competing reading':<52} {'failed':>6}  examples (claim: value with the defect)")
for r_, _, _ in ROWS:
    hit = [(m_, x_) for q_, m_, x_, c_ in BREAK if q_ == r_ and c_]
    hit.sort(key=lambda t: claims.metrics[t[0]]["kind"] == "value")
    print(f"{r_:<52} {len(hit):6d}  " + "; ".join(f"{m_}: {x_:.4g}" for m_, x_ in hit[:4]))
_caught = {m_ for _, m_, _, c_ in BREAK if c_}
_open = sorted(set(claims.metrics) - _caught)
print(f"\n{len(ROWS)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; open: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.1f} s)")

# %% [markdown]
# **What the page does not claim.** That the authors made an error in their program, or used reading A or B: the two readings come close to the drawn
# curve for one CHOSEN set of sizes, which leaves the authors' choice of inputs unresolved, and a figure can show no more. A value of $c$ behind the drawn curve. That the model fails against data. A value of the paper's hold-up or water properties. That
# $c = 2$ is a measured quantity. That the level or the radii alone show the factor. That the authors' curves at 4.4 and
# 5.2 cm/s contain the shear term that p. 1487 describes. That the centre-line velocity of Eq. 14 is realistic. Anything about salt solutions, or about the numerical solutions behind the word "slight" in the paper.

# %% [markdown]
# ## What pymrm adds
#
# Little. pymrm has no coalescence or break-up operator, and the page uses no spatial operator. The kernels, the class balance and the
# collocation are NumPy, the quadrature that checks the drainage formula is SciPy. pymrm supplies `newton` for the steady quadratic balance and three checks:
# `check_jacobian`, `find_roots` (hold-ups, factors and crossings) and `observed_orders`.
#
# What the page adds to the paper: scores for the steps the paper leaves open, a closed form for the drainage time with attraction, and a direct
# solution of the steady balance where the paper used a Monte Carlo simulation.

# %% [markdown]
# ## Reuse
#
# - **Treat $c$ as a parameter and report it.** `coalescence_kernel(v1, v2, U, c, ...)` takes it as an argument. With the corrected equivalent radius, the baseline is $c = 1$ (or 0.75 with the smaller film thickness). On Fig. 1, with the scale
#   of the break-up curve and Eq. 6 as printed, these readings give rates more than twice the drawn rate at every node for the tested partner ranges, with the equivalent, mean or larger radius in Eq. 20. Fig. 1 does not fix a better value, because the best $c$ depends on the partner range.
# - **State which sizes take part.** The coalescence sums and the equilibrium radius both change with the largest bubble class.
# - **State the hold-up.** The equilibrium radius depends on it strongly, and hold-up and $c$ compensate each other.
# - **Decide on laminar shear knowingly.** With Eqs. 11 to 15 it is about as large as turbulence at 4.4 and 5.2 cm/s with the hold-up of Akita and Yoshida, and almost twice as large at the upper end of the hold-up band of R3. Pass the hold-up `phi` together with `shear=True`: `coalescence_kernel` raises a `ValueError` when `phi` is not above 0.
# - **Keep the eddy limit of 20 % with the constants.** For large bubbles the rate depends on it.
# - **Another liquid.** Update `sigma`, `rho`, `nu`, `mu_c` and `mu_d` in `Config`, and set `c_uc` to `sqrt(critical_weber(cfg)/2)`, since 1.52 contains the viscosity ratio of water and air.
#   The film thicknesses in `log_h` are the paper's for air and water, and the drainage time has no viscosity in it: it assumes mobile, clean surfaces. The page tested water only.
#   Eq. 15 works in cm, g, s only, although the Notation lists m²/s for the viscosity it defines.
# - **Related pages:** `J2.7` (coalescence and breakage kernels with fitted constants), `J2.6` (coagulation kernels without an efficiency),
#   `J2.1` (the general population balance), `F1.1` (the hold-up correlation).

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

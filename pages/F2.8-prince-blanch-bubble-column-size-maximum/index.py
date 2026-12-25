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
# title: "Prince and Blanch (1990): higher up their bubble column the largest bubbles came at a lower gas rate"
# description: "A bubble column as a population balance in height and bubble size. In the measurements of Prince and Blanch the largest bubbles came at a lower gas rate at the upper of two heights; their coalescence and break-up laws, carried up from the lower port, shift the maximum the same way, and at equilibrium they give no maximum between 0.58 and 3.5 cm/s."
# categories: [sec:F, struct:S2, struct:S3, struct:S11, tier:T1, data:tier4]
# date: 2026-12-24
# ---
#
# # Prince and Blanch (1990): higher up their bubble column the largest bubbles came at a lower gas rate
#
# **Catalog ID:** `F2.8` · **Structures:** `S2`, `S3`, `S11` · **Tier:** T1
#
# **In the bubble column of Prince and Blanch (1990) the largest bubbles came at a lower gas rate higher up: at about 1.75 cm/s at
# 1.8 m above the spargers, against about 3.5 cm/s at 0.8 m (eight gas rates, read from their Fig. 6; the paper does not comment
# on the shift).** The authors state that the bubble size had reached equilibrium between coalescence and break-up only at their two
# highest gas rates. Their own laws for the two processes, carried up from the sizes measured at 0.8 m, shift the maximum the same
# way; at equilibrium these laws give no maximum between 0.58 and 3.5 cm/s, the mean bubble volume only falls as the gas rate
# rises. So in these laws the maximum is there because the rise is too short to reach equilibrium; for the experiment the cause is
# not established. The sizes are not predicted: they move with the gas hold-up, which was measured but is not printed, and with the
# contact time of two bubbles, for which the paper gives an order of magnitude only.

# %% [markdown]
# With the gas hold-up of Akita and Yoshida (1973), Eq. 11, the maximum of these laws lies at about 1.9 cm/s after 1 m of rise and at
# about 1 cm/s after 4 m. At the corners of the contact times, hold-ups and dissipation rates tried (R3) it lies at 1.25 to 2.46 cm/s
# after 1 m and at 0.58 to 1.54 cm/s after 4 m, where 0.58 cm/s is the lower end of the search. At equilibrium the mean volume falls
# from 0.58 to 3.5 cm/s by a factor of 4 to 5.4 over the cases tried, and at 0.58 cm/s the computed volume at 1.8 m is at most a
# quarter of the equilibrium volume over the same cases. When no bubble larger than 0.16 cm³ may form, the end of the paper's bar
# charts (R5), the fall goes down to 1.9 and that share up to 0.31.

# %% [markdown]
# With the break-up law of Luo and Svendsen (1996) in place of the paper's, the hold-up of Eq. 11 and $c$ = 1 to 3 (the contact time of the
# paper's Eq. 20 divided by $c$), both statements stay but are weaker: the equilibrium volume falls by a factor of 2.2 to 3.1 over the same gas rates, and the maximum
# lies at 1.0 to 1.2 cm/s after 1 m. At 0.58 cm/s the computed volume at 1.8 m is 0.37 to 0.72 of the equilibrium volume, over the
# contact times, hold-ups and dissipation rates tried and two limits for the smallest bubble counted.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.25.3"  # replaced by the release tag at publication
PYMRM = ">=3.4.1,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "F2.8-prince-blanch-bubble-column-size-maximum"  # equals the page directory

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
import re
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from gallery_utils import Claims, assert_check_values, cite_data, load_claims, load_data, load_meta
from IPython.display import Markdown, display

import model as M

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
T_START, TIMES = time.time(), {}


def say(text, **v):
    """Prose whose numbers are written by code: ``<<name:format>>`` is filled from ``v``."""
    def fill(m):
        name, _, fmt = m.group(1).partition(":")
        return format(v[name], fmt)
    display(Markdown(re.sub(r"<<([^<>]+)>>", fill, text)))


def outward(x, digits, side):
    """``x`` rounded up ("most") or down ("least") in the last printed digit, for a bound in prose."""
    step = 10.0 ** -digits
    return (np.ceil(x / step) if side == "most" else np.floor(x / step)) * step


def timed(name, study, *args, **kwargs):
    """Run a study and keep its run time."""
    start = time.time()
    out = study(*args, **kwargs)
    TIMES[name] = TIMES.get(name, 0.0) + time.time() - start
    return out


# %% [markdown]
# ## Background
#
# Bubbles that rise through a column merge and break. Their size sets the interfacial area, and with it the mass
# transfer. One view is that away from the sparger the size of most bubbles "depends mainly on a balance between
# the coalescence and breakup rates" (Akita and Yoshida, 1974, p. 86); on p. 87 they find that the average size varies with the superficial gas
# velocity "to the -0.1 ± 0.02 power". A size measured at one height is then read as an equilibrium size.
#
# Prince and Blanch measured bubble volumes at two heights in one column at eight gas rates (their Fig. 6). They report "a
# maximum in the bubble size as a function of gas rate due to the competing effects of coalescence and break-up"
# (p. 1493), and explain it by rates: more gas first gives more collisions and more coalescence, and then break-up prevails. They find an equilibrium size "only at superficial velocities of 4.4 and 5.2 cm per second" (p. 1493). Their size
# calculation runs "until an equilibrium state is reached" (p. 1494), so they compare it with those two gas rates only. The
# paper computes no size against height and does not link the maximum to the height.
#
# This page carries the balance up the column. It asks what the paper's laws say at the six gas rates below 4 cm/s, for which the paper
# compares no computed size with a measured one, and what happens to the maximum on the way up. The paper's own computed equilibrium
# sizes do not rise with the gas rate either (Fig. 2 at 3.5 cm/s, the model bars of Fig. 8 at 5.2 cm/s and the printed radii at 4.4 and 5.2 cm/s; see The data).
# Page `J2.9` has the two rate laws and the equilibrium radii, page `J2.8` the second break-up law, page `J2.4` the pivots.

# %% [markdown]
# ## The published model
#
# **Rates** (Prince and Blanch; read as on page `J2.9`). With $d$ and $r$ the bubble diameter and radius:
#
# | quantity | equation | page | in `model.py` |
# |---|---|---|---|
# | dissipation rate | $\epsilon = U_g\,g\,P_2\ln(P_1/P_2)/(P_1-P_2)$, $P_1=P_2+\rho g H_T$ (Eq. 6) | 1486 | `dissipation` |
# | turbulent collisions | $0.089\,\pi\,(d_i+d_j)^2\epsilon^{1/3}(d_i^{2/3}+d_j^{2/3})^{1/2}$ (Eq. 8) | 1487 | `collision_rate` |
# | buoyant collisions | $\frac{\pi}{4}(r_i+r_j)^2\lvert u_{r,i}-u_{r,j}\rvert$, $u_r=[2.14\sigma/(\rho d)+0.505\,g d]^{1/2}$ (Eqs. 2, 9, 10) | 1486, 1487 | `collision_rate` |
# | laminar shear, above 4.0 cm/s | $\frac43(r_i+r_j)^3\,5.3\,U_{l,max}/R_T$ (Eqs. 11, 13 to 15) | 1487, 1488 | `shear_rate` |
# | efficiency | $\lambda=\exp(-c\,t_{ij}/\tau_{ij})$, $t_{ij}=(r_{ij}^3\rho/16\sigma)^{1/2}\ln(h_o/h_f)$, $\tau_{ij}=r_{ij}^{2/3}/\epsilon^{1/3}$ (Eqs. 16, 18, 20) | 1488 | `efficiency` |
# | break-up per bubble | $\int_{0.2d}^{d}\frac{0.1}{d_e^4}\frac{\pi}{4}(r+r_e)^2(u_t^2+u_{te}^2)^{1/2}e^{-u_c^2/u_{te}^2}\,dd_e$, $u_t=1.4(\epsilon d)^{1/3}$, $u_c=1.52(\sigma/\rho r)^{1/2}$ (Eqs. 7, 25, 26, 29, 32) | 1487 to 1490 | `prince_breakup` |
# | time between the ports | $t_r=L_p\phi/U_g$ (Eq. A5) | 1499 | `Balance.u_rise` |
#
# Three readings come from `J2.9`: the factor 1/2 of Eq. 19 sits inside the bracket, so that $r_{ij}=r$ for equal
# bubbles; the density is added in Eq. 29; the wave number in Eq. 26 is $1/d_e$. Eq. 20 prints $r_b$ and leaves unequal pairs open; $r_{ij}$ is used here
# (R5 has three other rules). The absolute value in Eq. 9 is added. Page 1489 has a second initial film thickness, $10^{-3}$ cm, which acts as $c=0.75$
# (R3 gives the share of the equilibrium volume at that value). The factor $c$ is not in the paper: it stands for the
# length in Eq. 20: the paper calls the choice of length "arbitrary", says it "may be considered to be an adjustable variable" and remarks on "the sensitivity of the model to this variable" (p. 1488). The printed closure is $c=1$. A bubble
# breaks into two daughters "of random size" (p. 1494), taken as uniform in volume.
#
# **The column** (this page). With $n(v,z)$ the number of bubbles per volume and unit of $v$ at the height $z$ above the
# lower port, and $u_b=U_g/\phi$ for all sizes (Eq. A5 has one time for all bubbles):
#
# $$\frac{\partial}{\partial z}\Big(u_b n-E\frac{\partial n}{\partial z}\Big)=\tfrac12\int_0^v K(v-w,w)\,n(v-w)\,n(w)\,dw-n\int_0^\infty K(v,w)\,n(w)\,dw+\int_v^\infty\frac{2}{w}\,b(w)\,n(w)\,dw-b(v)\,n(v).$$
#
# At $z=0$ the mean volume is the measured one; $\int_0^\infty v\,n\,dv=\phi$ at every height. The base case has no gas
# dispersion, $E=0$. **Equilibrium** is the right-hand side equal to zero, the state the paper computes by a Monte Carlo
# simulation.
#
# **Second break-up law.** Eq. 27 of Luo and Svendsen (1996, p. 1229) with its own daughters, as on page `J2.8`. Only the
# break-up term changes, but the daughters change with it, since they are part of that law.

# %% [markdown]
# ## Parameters and assumptions
#
# - **Printed:** column diameter 27 cm, liquid depth 2 m, sampling at 80 and 180 cm above the spargers (p. 1492); film
#   thicknesses $10^{-4}$ and $10^{-8}$ m (p. 1488; p. 1489 prints $10^{-3}$ cm for the first, which acts as $c=0.75$, see `J2.9`); smallest eddy 20 % of the bubble (p. 1489); shear from 4.0 cm/s (p. 1487).
# - **Gas hold-up, not printed.** The page takes Eq. 11 of Akita and Yoshida (1973, p. 78). They call it useful "if used with
#   caution". Their runs with water and air start at 23.8 m/h or 0.66 cm/s (Table I), so 0.58 cm/s lies below that range; their runs
#   with water and oxygen start at 14.5 m/h (Table II).
# - **CHOSEN by the page:** water at 25 °C (72.0 dyn/cm, 0.997 g/cm³, 0.00893 cm²/s; typed in, no handbook was read) and
#   at 20 °C as a reading (surface tension and density as in Table II of Akita and Yoshida, 1974; the viscosity is typed in); 1 atm above the liquid; $c$ = 1, 2 and 3; an exponential size distribution at the lower port;
#   constant $\phi$, $\epsilon$ and $u_b$ over the height; PCHIP between the eight lower-port sizes where a search needs
#   other gas rates; the gas dispersion scale; all thresholds.
# - **Heights beyond the column.** Rises longer than the 1.2 m above the lower port keep $\phi$ and $\epsilon$ of 2 m of water. They
#   show what a longer rise does in these laws, not a taller column.
# - **Range of the statements on shape:** 0.58 to 3.5 cm/s. At 4.0 cm/s the shear collisions switch on and the computed curve
#   has a step.

# %%
C0, FAST = M.BASE, M.FAST          # 77 pivots for the check table and the figure, 39 for scans and searches
IN = M.study_inputs(C0)
print("U_g (cm/s)   hold-up   rise velocity (cm/s)   time between the ports (s)   dissipation (m2/s3)")
for u_ in (0.58, 3.493):
    print(f"{u_:10.3f} {IN[f'r0_phi_{u_}']:9.4f} {IN[f'r0_rise_{u_}']:22.2f} {IN[f'r0_time_{u_}']:28.2f} {M.dissipation(u_) * 1e-4:21.4f}")

# %% [markdown]
# ## The data
#
# Fig. 6 (p. 1493) gives the mean bubble volume at the two ports, "corrected for differences in hydrostatic pressure".
# The points were digitised for page `J2.9` with a reading error of 0.0003 cm³, and **every comparison with them rests on
# digitised points**. What `J2.9` found about these rows:
#
# - The columns for Figs. 5 and 6 are measurements; the points of Fig. 7 are derived in the paper from the other two, by a number
#   balance. This page uses Fig. 6 and one point of Fig. 5, not Fig. 7.
# - Eq. 36, which gives those points, carries a factor $H_T/L_p=2$ that the balance between the ports does not give. It does
#   not touch Fig. 6.
# - Figs. 5, 6 and 7 do not close at low gas rates: the plotted rates carry a quarter to a third of the growth of
#   Fig. 6 at the two lowest rates (R1).
# - The hold-up is not printed, and $c=2$ is not a measured value.
#
# Three other figures show the same quantity. Fig. 13 (p. 1495) has a mean volume without salt at 5.2 cm/s, digitised here; Fig. 8
# (p. 1494) a size distribution at 5.2 cm/s, from `J2.9`. Fig. 2 (p. 1491) is a computed equilibrium distribution at 3.5 cm/s, treated on `J2.9`,
# as are the printed equilibrium radii at 4.4 and 5.2 cm/s. Here they serve one comparison only: the mean volume of the eight bars of Fig. 2 (digitised
# on `J2.9`; the bars sum to 1), that of the model bars of Fig. 8 (the column `model` of its file) and the printed radii of the paper's computation at 4.4 and 5.2 cm/s (p. 1494).

# %%
J29 = "J2.9-prince-blanch-coalescence-contact-time"
FIG = load_data("prince1990-figs5-6-7.csv", page=J29)
FIG8 = load_data("prince1990-fig8.csv", page=J29)
FIG13 = load_data("prince1990-fig13-zero-salt.csv", page=PAGE)
FIG2 = load_data("prince1990-fig2.csv", page=J29)
for name_, page_ in (("prince1990-figs5-6-7.csv", J29), ("prince1990-fig8.csv", J29), ("prince1990-fig2.csv", J29), ("prince1990-fig13-zero-salt.csv", PAGE)):
    print(cite_data(load_meta(name_, page=page_)))
PORTS = M.Ports(tuple(FIG.U_cm_s), tuple(FIG.V_bottom_cm3), tuple(FIG.V_top_cm3))
ZERO_SALT = float(FIG13.V_cm3.iloc[0])
MEAS = M.study_measured(PORTS, ZERO_SALT)
print(FIG[["U_cm_s", "V_bottom_cm3", "V_top_cm3"]].to_string(index=False))
PRINTED_RADIUS = {4.4: 0.24, 5.2: 0.23}                       # cm, mean radius of the paper's computed equilibrium (p. 1494)
V_FIG2 = float((FIG2.V_cm3 * FIG2.fraction).sum() / FIG2.fraction.sum())
V_FIG8 = float((FIG8.V_cm3 * FIG8.model).sum() / FIG8.model.sum())
say("**The sizes the paper computes.** The bars of its Fig. 2 (3.5 cm/s) have a mean volume of <<v:.3f>> cm³, the volume of a sphere of radius <<r:.2f>> cm, and the model bars of its Fig. 8 (5.2 cm/s) "
    "<<w:.3f>> cm³. So its computed equilibrium size is smaller at 5.2 than at 3.5 cm/s. The paper also prints mean radii of <<a:.2f>> and <<b:.2f>> cm at 4.4 and 5.2 cm/s, "
    "which fall in the same way.",
    v=V_FIG2, r=(3 * V_FIG2 / (4 * np.pi)) ** (1 / 3), w=V_FIG8, a=PRINTED_RADIUS[4.4], b=PRINTED_RADIUS[5.2])
assert V_FIG2 > V_FIG8 and (3 * V_FIG2 / (4 * np.pi)) ** (1 / 3) > PRINTED_RADIUS[4.4] > PRINTED_RADIUS[5.2]

# %% [markdown]
# ## PyMRM implementation
#
# **Size.** Geometric pivots $x_i$ from $10^{-5}$ to 5 cm³. Each merged or broken volume is shared between its two
# neighbouring pivots so that number and volume are kept (Kumar and Ramkrishna; page `J2.4`). The unknown is $w_i=x_in_i/\phi$, the
# share of the gas on pivot $i$, which sums to one.
#
# **Height.** `column` has the shape `(cells, pivots)`: height is the space axis and bubble size the field axis. The
# lower port is `{"a": 0, "b": 1, "d": w0}` ($w=w_0$), the top `{"outflow": True}`. `construct_convflux_upwind` on
# 50 and 100 cells with Richardson extrapolation is used without dispersion; `ConvFluxTVD` with van Leer and
# `construct_grad` with it. Coalescence is quadratic and break-up linear in $w$, so the Jacobian is exact: one dense block per cell.
#
# **Equilibrium.** `pymrm.newton` on one cell, with one equation replaced by $\sum w_i=1$.
#
# **Second route.** `Balance.march` integrates the same pivots with scipy's BDF. It checks the height scheme only, and it serves the
# scans and searches because it is fast.
#
# **Check values.** A separate script solves the same equations without pivots and without pymrm: collocation in $v^{1/3}$, kernels in SI units. All rows must agree
# before the first result. The script shares with this page the readings of the kernels, the hold-up law, the single rise
# velocity and the exponential start, so the table does not test those.

# %%
CHECK = assert_check_values({k: float(v) for k, v in timed("check table", M.check_values, PORTS).items()}, page=PAGE)

# %% [markdown]
# ## Results
#
# ### R1. The maximum lies at a lower gas rate at the upper port, in the data and in the laws

# %%
FIGURE = timed("figure", M.study_figure, C0, PORTS)
SHAPE = timed("shapes", M.study_shapes, FAST, PORTS)
SHAPE.update(timed("shapes", M.study_slope, FAST))
GROW = timed("shapes", M.study_growth, FAST, PORTS)
U = np.array(PORTS.rates)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 5.4))
ax.plot(U, PORTS.lower, "ks--", mfc="white", lw=1, label="measured, 0.8 m (lower port; start of the calculation)")
ax.plot(U, PORTS.upper, "ko-", lw=1, label="measured, 1.8 m (upper port)")
k_ = U < 4
ax.plot(U[k_], FIGURE["curves"][2.0][k_], "C0-", lw=2, label="computed, 1.8 m, c = 2")
for c_, s_ in ((1.0, ":"), (3.0, "--")):
    ax.plot(U[k_], FIGURE["curves"][c_][k_], "C0" + s_, lw=1.2, label=f"computed, 1.8 m, c = {c_:g}")
for y_, at_ in ((PORTS.lower, MEAS["c2b_rate_lower"]), (PORTS.upper, MEAS["c2b_rate_upper"])):
    ax.plot(at_, max(y_), "*", color="C3", ms=17, zorder=5)
for c_ in (1.0, 2.0, 3.0):
    y_ = FIGURE["curves"][c_][k_]
    ax.plot(U[k_][int(np.argmax(y_))], y_.max(), "*", color="C3", ms=10, zorder=5)
ax.plot([], [], "*", color="C3", ms=12, ls="none", label="largest value of a curve")
ax.set(xlabel="superficial gas velocity, cm/s", ylabel="mean bubble volume, cm³", ylim=(0, 0.115),
       title="Fig. 6 (digitised) and the computed upper port")
ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
scan_ = [float(u) for u in np.geomspace(0.58, 3.9, 24)]
lower_ = M.PchipInterpolator(PORTS.rates, PORTS.lower)
bx.plot(scan_, lower_(scan_), "k--", lw=1, label="lower port (measured)")
for i_, (h_, col_) in enumerate(((100.0, "C0"), (200.0, "C2"), (400.0, "C4"))):
    y_ = np.array([M.risen(u, float(lower_(u)), M.HEIGHTS, FAST)[M.HEIGHTS.index(h_)][0] for u in scan_])
    bx.plot(scan_, y_, color=col_, lw=2, label=f"after {h_ / 100:g} m of rise")
    bx.plot(scan_[int(np.argmax(y_))], y_.max(), "*", color="C3", ms=15, zorder=5)
bx.plot(scan_, M.equilibrium_curve(FAST, scan_), "0.45", lw=3, label="equilibrium")
bx.set(xlabel="superficial gas velocity, cm/s", ylabel="mean bubble volume, cm³", yscale="log",
       title="Computed, c = 2, at growing height")
bx.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
fig.tight_layout()
plt.show()

# %%
SHOW = (1.0, 2.0, 3.0)
print("U_g, cm/s                 " + "".join(f"{u:9.3f}" for u in U))
print("measured, lower port      " + "".join(f"{v:9.4f}" for v in PORTS.lower))
print("measured, upper port      " + "".join(f"{v:9.4f}" for v in PORTS.upper))
for c_ in SHOW:
    print(f"computed, upper port, c={c_:g} " + "".join(f"{v:9.4f}" for v in FIGURE["curves"][c_]))
for c_ in SHOW:
    print(f"equilibrium, c={c_:g}          " + "".join(f"{v:9.4f}" for v in M.equilibrium_curve(replace(C0, contact=c_), PORTS.rates)))
print("growth between the ports")
print("measured                  " + "".join(f"{b / a:9.2f}" for a, b in zip(PORTS.lower, PORTS.upper)))
for c_ in SHOW:
    print(f"computed, c={c_:g}             " + "".join(f"{v:9.2f}" for v in FIGURE["curves"][c_] / np.array(PORTS.lower)))

# %%
SCATTER = MEAS["r1_fig13"]                    # the page's one repeat: Fig. 13 against Fig. 6 at 5.2 cm/s
within_ = lambda v: [u_ for u_, x_ in zip(PORTS.rates, v) if max(v) / x_ <= SCATTER]     # rates not resolved from the largest value
up_set_, low_set_ = within_(PORTS.upper), within_(PORTS.lower)
say("**The data.** From 1.746 to 3.493 cm/s the volume rises by a factor <<a:.3f>> at the lower port and changes by a factor <<b:.3f>> at the upper port. "
    "With both points of a ratio at the unfavourable end of the reading error these are still above <<aw:.2f>> and below <<bw:.2f>>, so the shift is outside the reading error. "
    "It is not far above the scatter of the measurement: Fig. 13 has a second value for distilled water at 5.2 cm/s, <<r:.2f>> times that of Fig. 6 (the port is not stated), "
    "and each change is a factor of <<a:.2f>> (up at the lower port) and <<ib:.2f>> (down at the upper port). What supports the shift is the course of the two curves: the lower-port volume rises at <<n1:d>> of the <<m1:d>> steps up to 3.5 cm/s, "
    "and the upper-port volume falls at <<n2:d>> of the <<m2:d>> steps above 1.75 cm/s. The exact places are less certain. At the lower port the curve is flat above 3.5 cm/s: the next point is lower by less than twice "
    "the reading error. At the upper port the largest value is <<p:.3f>> and <<q:.3f>> times its two neighbours. Taking the scatter <<r:.2f>> as the resolution, the data put the upper maximum between "
    "<<ulo:.2f>> and <<uhi:.2f>> cm/s and the lower maximum at <<llo:.2f>> cm/s or above, not at one value, so the direction of the shift is firmer than its size. "
    "The two ranges meet at <<ml:.2f>> cm/s, so this resolution alone does not exclude the same gas rate at both ports. The paper does not comment on the shift.",
    a=MEAS["c2b_lower"], b=MEAS["c2b_upper"], ib=1 / MEAS["c2b_upper"], aw=outward(MEAS["c2b_lower_worst"], 2, "least"), bw=outward(MEAS["c2b_upper_worst"], 2, "most"),
    p=MEAS["r1_over_131"], q=MEAS["r1_over_262"], r=SCATTER,
    n1=int((np.diff(PORTS.lower[:6]) > 0).sum()), m1=len(PORTS.lower[:6]) - 1, n2=int((np.diff(PORTS.upper[3:]) < 0).sum()), m2=len(PORTS.upper[3:]) - 1,
    ulo=min(up_set_), uhi=max(up_set_), llo=min(low_set_), ml=max(up_set_))
assert max(up_set_) == min(low_set_)                                # the two ranges share one end point
assert PORTS.rates[3] == 1.746 and PORTS.rates[5] == 3.493 and len(PORTS.upper[3:]) == 5       # the steps counted in the text
assert up_set_ == [r_ for r_ in PORTS.rates if min(up_set_) <= r_ <= max(up_set_)] and low_set_ == [r_ for r_ in PORTS.rates if r_ >= min(low_set_)]
assert PORTS.lower[5] - PORTS.lower[6] < 2 * 0.0003
say("**The laws.** Started from the measured sizes at the lower port, the computed upper-port curve has an inner maximum for $c$ = 1, 1.5, 2, 2.5 and 3. "
    "Among the measured rates it is at 1.746 cm/s for <<n:d>> of the 5, and it stands at least <<p:.3f>> times above the larger end of the range 0.58 to 3.5 cm/s. At equilibrium "
    "the volume falls at every step between the six measured rates (largest ratio of successive values <<s:.3f>>) and on a scan of 24 rates "
    "for $c$ = 1, 2 and 3 (largest ratio <<f:.3f>>).",
    n=SHAPE["c2_at_1746"], p=outward(SHAPE["c2_prominence"], 3, "least"), s=SHAPE["c1_step"], f=SHAPE["c1_fine_step"])

# %%
TRACER = M.tracer_only(0.58, PORTS.lower[0], float(FIG.coalescence_data.iloc[0]))
SHARE_J29 = load_claims(J29)
SIX = PORTS.first(6)
GROW_LUO = [M.port_curve(replace(FAST, breakup="luo", contact=c_), SIX) / np.array(SIX.lower) for c_ in SHOW]
assert all((np.diff(g_) < 0).all() for g_ in GROW_LUO)
EXPONENT = [np.polyfit(np.log(SIX.rates), np.log([M.balanced(u_, replace(FAST, contact=c_))[1] for u_ in SIX.rates]), 1)[0] for c_ in SHOW]
say("**Growth between the ports.** The measured growth between the ports is <<g:.2f>> at the lowest gas rate and falls at <<n:d>> of the 7 steps. With the paper's laws and the hold-up of Eq. 11 "
    "the computed growth has an inner maximum for <<m:d>> of the 3 values of $c$ instead. This depends on the hold-up and on the break-up law: with the break-up law of Luo and Svendsen (R6) the "
    "computed growth falls at every step up to 3.5 cm/s for the same three values. In the data the "
    "upper curve rises up to 1.75 cm/s because the lower-port size rises more steeply than the growth falls. For the experiment the cause of the shift is not established here; what follows "
    "is about the laws.",
    g=MEAS["r1_growth_first"], n=MEAS["r1_growth_falls"], m=GROW["r1_growth_inner"])
say("At equilibrium the paper's laws give the volume-to-surface mean diameter as the gas velocity to the power <<a:.2f>>, <<b:.2f>> and <<c:.2f>> for $c$ = 1, 2 and 3 (a fit from 0.58 to 3.5 cm/s), "
    "steeper than the $-0.1$ that Akita and Yoshida found (Background).", a=EXPONENT[0], b=EXPONENT[1], c=EXPONENT[2])
say("The paper's own coalescence measurement does not support the growth at the lowest gas rate either. With the rate plotted in Fig. 5 and no break-up, 0.0180 cm³ would grow to <<t:.4f>> cm³ "
    "over the metre between the ports, not to the 0.0401 cm³ of Fig. 6. Page `J2.9` found a gap of the same kind with break-up included (Fig. 5 minus Fig. 7): the plotted rates carry <<a:.2f>> and <<b:.2f>> of the growth at the two lowest rates.",
    t=TRACER, a=SHARE_J29["c19_ratio_058"], b=SHARE_J29["c19_ratio_087"])

# %% [markdown]
# ### R2. What moves the maximum in these laws: the length of the rise

# %%
PEAK = timed("maximum", M.study_maximum, FAST, PORTS)
fig, ax = plt.subplots(figsize=(6.6, 4.1))
for c_, s_ in ((1.0, "o:"), (2.0, "o-"), (3.0, "o--")):
    ax.plot([PEAK["table"][c_, h] for h in M.HEIGHTS], [h / 100 for h in M.HEIGHTS], "C0" + s_, label=f"computed, c = {c_:g}")
ax.plot([MEAS["c2b_rate_lower"]], [0.0], "k*", ms=14, mfc="white", label="measured, lower port")
ax.plot([MEAS["c2b_rate_upper"]], [1.0], "k*", ms=14, label="measured, upper port")
ax.set(xlabel="gas velocity of the largest mean volume, cm/s", ylabel="rise above the lower port, m",
       title="The gas rate of the largest bubbles against height", xlim=(0.4, 4))
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
print("gas velocity (cm/s) of the largest mean volume; 0.58 is the lower end of the search")
print("rise, m " + "".join(f"{h / 100:8.1f}" for h in M.HEIGHTS))
for c_ in SHOW:
    print(f"c = {c_:g}   " + "".join(f"{PEAK['table'][c_, h]:8.2f}" for h in M.HEIGHTS))

# %%
FREE = timed("maximum", M.study_maximum, replace(FAST, breakup_factor=0.0), PORTS, (1.0, 3.0))
FREE2 = timed("maximum", M.study_maximum, replace(FAST, breakup_factor=0.0), PORTS, (2.0,), (100.0,))
LOWER0 = PORTS.lower[0]
SHARE_8M = M.risen(0.58, LOWER0, (800.0,), replace(FAST, contact=1.0))[0][0] / M.balanced(0.58, replace(FAST, contact=1.0))[0]
CORNER_MAX = timed("maximum", M.study_corner_maxima, FAST, PORTS)    # the maxima over all 60 cases of R3 equal those over its 8 corners
say("Each doubling of the rise from 1 to 4 m lowers the gas rate of the maximum by a factor <<r:.2f>> or less. It is <<a:.2f>> to <<b:.2f>> cm/s after 1 m and <<c:.2f>> to <<d:.2f>> "
    "cm/s after 4 m. Each value comes from a scan of 24 gas rates with one turning point at most, then a bounded search. After 8 m the maximum "
    "lies at <<e:.2f>> cm/s or less, and for $c=1$ it has reached the lower end of the search: the curve then falls all the way, as at equilibrium, but at 0.58 cm/s it is still at <<s:.2f>> of the equilibrium volume.",
    r=outward(PEAK["ratio"], 2, "most"), a=PEAK["min_1m"], b=PEAK["max_1m"], c=PEAK["min_4m"], d=PEAK["max_4m"], e=outward(PEAK["max_8m"], 2, "most"), s=SHARE_8M)
say("These ranges are for the hold-up of Eq. 11 and the dissipation rate of Eq. 6. Over the corners of the scan of R3 ($c$ = 1 and 3, hold-up 0.75 and 1.5 times, dissipation rate 0.85 and 1.193 times) the maximum lies at "
    "<<a:.2f>> to <<b:.2f>> cm/s after 1 m and at <<c:.2f>> to <<d:.2f>> cm/s after 4 m, where <<c:.2f>> cm/s is the lower end of the search. The maximum is lower after 4 m than after 1 m in <<k:d>> of the <<n:d>> corners.",
    a=CORNER_MAX["c3_peak_min_1m"], b=CORNER_MAX["c3_peak_max_1m"], c=CORNER_MAX["c3_peak_min_4m"], d=CORNER_MAX["c3_peak_max_4m"],
    k=CORNER_MAX["lower_after_4m"], n=CORNER_MAX["corners"])
assert min(PEAK["min_1m"], PEAK["min_4m"]) >= min(CORNER_MAX["c3_peak_min_1m"], CORNER_MAX["c3_peak_min_4m"]) and PEAK["max_1m"] <= CORNER_MAX["c3_peak_max_1m"]
assert PEAK["max_4m"] <= CORNER_MAX["c3_peak_max_4m"] and PEAK["min_4m"] >= CORNER_MAX["c3_peak_min_4m"] and PEAK["min_1m"] >= CORNER_MAX["c3_peak_min_1m"]
CAUSE = timed("maximum", M.study_free_causes, FAST, PORTS)
END = 3.9                                     # the upper end of the search
assert all(CAUSE[c_, "plain"][0] < END for c_ in (2.0, 3.0)) and all(CAUSE[c_, k_][0] == END for c_ in (2.0, 3.0) for k_ in ("efficiency 1.746", "efficiency 3.493"))
assert CAUSE[2.0, "one size"][0] == END and CAUSE[3.0, "one size"][0] < END
say("**Break-up.** With the break-up switched off, the maximum after 1 m lies at <<f:.2f>> cm/s ($c=3$), <<g:.2f>> cm/s ($c=2$) and at the upper end of the search ($c=1$), <<h:.1f>> cm/s. "
    "So in these laws a maximum near 1.9 cm/s needs the break-up. A very weak maximum stays without it at $c$ = 2 and 3 (<<p2:.1f>> and <<p3:.1f>> % above the end of the search). "
    "It goes when the dissipation rate in the efficiency is held at its value for 1.746 or 3.493 cm/s, at both $c$. At $c=2$ it also goes when all gas rates start from one volume, 0.030 cm³; at $c=3$ it stays then "
    "(<<s3:.1f>> % above the end).",
    f=FREE["min_1m"], g=FREE2["min_1m"], h=FREE["max_1m"], p2=100 * (CAUSE[2.0, "plain"][1] - 1), p3=100 * (CAUSE[3.0, "plain"][1] - 1), s3=100 * (CAUSE[3.0, "one size"][1] - 1))

# %% [markdown]
# ### R3. How far from equilibrium these laws put the lowest gas rates

# %%
FAR = timed("scan", M.study_distance, FAST, PORTS)
_corners = timed("scan", M.study_distance, FAST, PORTS, M.CORNERS)
assert all(abs(_corners[k] / v - 1) < 1e-12 for k, v in FAR.items())      # the extremes sit at corners of the scan
heights_ = np.linspace(5.0, 1000.0, 80)
fig, ax = plt.subplots(figsize=(6.6, 4.1))
for u_, v_, col_ in [(PORTS.rates[i], PORTS.lower[i], c) for i, c in ((0, "C0"), (3, "C2"), (5, "C1"))]:
    share_ = np.array([v for v, _ in M.risen(u_, v_, tuple(heights_), FAST)]) / M.balanced(u_, FAST)[0]
    ax.plot(np.r_[0, heights_ / 100], np.r_[v_ / M.balanced(u_, FAST)[0], share_], col_, lw=2, label=f"{u_:g} cm/s")
ax.axvline(1.0, color="k", lw=1, ls="--", label="upper port")
ax.axvline(1.2, color="k", lw=1, ls=":", label="surface of 2 m of water")
ax.set(xlabel="rise above the lower port, m", ylabel="mean volume / equilibrium volume", ylim=(0, 1.1), title="Approach to equilibrium, c = 2")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
say("The hold-up is not printed, and the paper calls its contact time (Eq. 20) an order of magnitude only, so the page varies them: $c$ from 1 to 3, hold-up 0.75 to 1.5 times Eq. 11, dissipation 0.85 to 1.193 times Eq. 6 (the "
    "last is Eq. 6 with the gas rate at the pressure of the base). At 0.58 cm/s, over these 60 cases:\n\n"
    "| | Prince and Blanch | break-up of Luo and Svendsen |\n|---|---|---|\n"
    "| volume at the upper port over equilibrium volume | <<a:.3f>> to <<b:.3f>> | <<c:.2f>> to <<d:.2f>> |\n"
    "| rise from the measured lower-port size to 0.9 of the equilibrium volume, m | <<e:.2f>> to <<f:.0f>> | <<g:.2f>> to <<h:.1f>> |\n"
    "| interfacial area at the equilibrium size over that computed at the upper port | <<i:.2f>> to <<j:.2f>> | <<k:.2f>> to <<l:.2f>> |",
    a=FAR["c7_prince_share_min"], b=FAR["c7_prince_share_max"], c=FAR["c7_luo_share_min"], d=FAR["c7_luo_share_max"],
    e=FAR["c7_prince_rise_min"], f=FAR["c7_prince_rise_max"], g=FAR["c7_luo_rise_min"], h=FAR["c7_luo_rise_max"],
    i=FAR["c7_prince_area_min"], j=FAR["c7_prince_area_max"], k=FAR["c7_luo_area_min"], l=FAR["c7_luo_area_max"])
assert 2.0 / (1 - 1.5 * M.holdup(0.58)) - 0.8 < 1.3
say("The liquid above the lower port is less than 1.3 m high, and the shortest rise in the 120 cases is <<m:.2f>> m. So in none of them do bubbles that start at the measured lower-port size reach 0.9 of the equilibrium volume "
    "in this column at 0.58 cm/s, and in all of them the equilibrium size understates the computed interfacial area.", m=FAR["c6_rise_min"])
assert max(FAR["c7_prince_area_max"], FAR["c7_luo_area_max"]) < 1
FILM = M.study_distance(FAST, PORTS, tuple((0.75, p_, e_) for p_ in (0.75, 1.5) for e_ in (0.85, 1.193)), laws=("prince",))
say("At $c=0.75$, which is the film thickness of p. 1489 and lies below the scan, the share of the equilibrium volume at 0.58 cm/s reaches <<a:.3f>> at the corners of the scan, "
    "against at most <<b:.3f>> for $c$ from 1 to 3.", a=FILM["c7_prince_share_max"], b=FAR["c7_prince_share_max"])
assert FILM["c7_prince_share_max"] > 0.25 > FAR["c7_prince_share_max"]
LUO_LIMITS = timed("scan", M.study_luo_limits, FAST, PORTS)
assert abs(LUO_LIMITS["lows"][0] / FAR["c7_luo_share_min"] - 1) < 1e-12 and abs(LUO_LIMITS["highs"][0] / FAR["c7_luo_share_max"] - 1) < 1e-12   # corners hold the extremes

# %%
STABLE = timed("stable", M.study_stable, FAST, PORTS)
print("4.366 and 5.24 cm/s: volume over equilibrium volume, growth between the ports; step of the volume from 3.493 to 4.366 cm/s")
for (s_, c_), q_ in STABLE["share"].items():
    g_ = STABLE["growth"][s_, c_]
    print(f"  {'with' if s_ else 'no  '} shear, c = {c_:3.1f}:  {q_[0]:.3f} {q_[1]:.3f}   {g_[0]:.2f} {g_[1]:.2f}   {100 * STABLE['step'][s_, c_]:+.0f} %")
STABLE_CASES = timed("stable", M.study_stable_cases, FAST, PORTS)
say("**The two highest gas rates.** The paper reads from Fig. 6 that the size is at equilibrium at 4.4 and 5.2 cm/s, where the two ports have nearly the same size. In the model, with the hold-up of Eq. 11, the "
    "upper port is within <<a:.1f>> % of its equilibrium there (without laminar shear within <<b:.1f>> %); over the corners of the scan of R3 it is within <<z:.0f>> %. That the ports agree is another matter: the lower-port size is "
    "not at the computed equilibrium, and the volume changes between the ports by a factor <<c:.2f>> and <<d:.2f>> at $c=1$. It stays within 8 % only near $c=2.4$ "
    "(<<e:.2f>> and <<f:.2f>>). The switch of the shear at 4.0 cm/s moves the curve by <<g:+.0f>> % at $c=1$ and <<h:+.0f>> % at $c=3$ from 3.5 to 4.4 cm/s, while the figure falls by "
    "<<i:.0f>> %. That is why the statements on shape stop at 3.5 cm/s. The paper expects that shear \"will not play a significant role\" at its gas rates (p. 1487), and its computed "
    "sizes do not step up from 3.5 to 4.4 cm/s (see The data).",
    a=outward(100 * STABLE["c5_gap"], 1, "most"), b=outward(100 * STABLE["c5_gap_no_shear"], 1, "most"), c=STABLE["growth"][True, 1.0][0], d=STABLE["growth"][True, 1.0][1],
    e=STABLE["growth"][True, 2.4][0], f=STABLE["growth"][True, 2.4][1], g=100 * STABLE["step"][True, 1.0], h=100 * STABLE["step"][True, 3.0],
    i=100 * (1 - PORTS.upper[6] / PORTS.upper[5]), z=outward(100 * STABLE_CASES["c5_gap_cases"], 0, "most"))

# %% [markdown]
# **Why the equilibrium size falls.** Without buoyant collisions both rates per bubble are $\epsilon^{1/3}d^{-2/3}$ times functions of
# $\epsilon^{2/3}d^{5/3}$, and the coalescence rate is also proportional to the hold-up. Then $V_{eq}\,\epsilon^{6/5}$ depends on the hold-up alone. The largest stable bubble in Eq. 28 of the paper (p. 1490) scales in the
# same way: its diameter goes as $\epsilon^{-0.4}$. Here a hold-up correction comes on top. Since $\epsilon$ is proportional to $U_g$, the size falls with gas rate unless it grows steeply with the hold-up.

# %%
SCALE = timed("scaling", M.study_scaling, FAST)
say("At a hold-up of 0.05 and without buoyant collisions, $V_{eq}\\epsilon^{6/5}$ is the same at 0.58 and 3.493 cm/s within 1e-3 (here <<g:.1e>>). To stop the fall, "
    "$V_{eq}$ would have to grow as the hold-up to the power <<a:.1f>> to <<b:.1f>>. With all collisions the computed power is <<c:.2f>> to <<d:.2f>> ($c$ = 1 to 3, three gas rates). "
    "So a falling equilibrium size is nearly built into these laws, and their curve turns because the rise is finite.",
    g=SCALE["r3_group_gap"], a=SCALE["r3_needed_min"], b=SCALE["r3_needed_max"], c=SCALE["r3_exponent_min"], d=SCALE["r3_exponent_max"])

# %% [markdown]
# ### R4. The level is set by the hold-up and the contact time

# %%
LEVEL = timed("level", M.study_level, FAST, PORTS)
say("Largest factor between the computed and the digitised upper-port volumes, six gas rates below 4 cm/s:\n\n| model | fitted constants | factor |\n|---|---|---|\n"
    "| printed closure, $c=1$ | 0 | <<a:.3f>> |\n| $c$ = <<b:.2f>>, the best value | 1 | <<d:.3f>> |\n| one constant size at all rates | 1 | <<e:.3f>> |\n"
    "| $c$ = 3.05 and 1.42 times the hold-up of Eq. 11 | 2 | <<f:.3f>> (<<g:.3f>> on all eight rates) |",
    a=LEVEL["c8_c1"], b=LEVEL["c8_best_c"], d=LEVEL["c8_alone"], e=LEVEL["c8_constant"], f=LEVEL["c8_pair"], g=LEVEL["c8_pair_eight"])
say("With $c$ alone fitted the laws do worse than one constant size, which also has one constant; with $c$ and the hold-up fitted they do better, with one constant more. The constants of the last row were fitted on all eight rates before this page was "
    "written and are evaluated here, not refitted. The page takes neither as a measurement: the table shows that the level cannot be judged "
    "without the hold-up. The maximum and the falling equilibrium are the statements that survive (R5).")

# %% [markdown]
# ### R5. Do the two statements survive the open choices?

# %%
SCAN = timed("scan", M.study_scan, FAST, PORTS)
READ = timed("readings", M.study_readings, FAST, PORTS)
say("**Open inputs, 60 cases.** Every case has an inner maximum of the upper-port volume (cases without one: <<n:d>>), at 1.31 cm/s in <<a:d>>, 1.746 in <<b:d>> and 2.62 in <<c:d>>. "
    "It stands at least <<p:.3f>> times above the larger end. The equilibrium volume falls at every step (largest ratio <<s:.3f>>), and from 0.58 to 3.493 cm/s by a factor <<x:.2f>> to <<y:.2f>>.",
    n=SCAN["c3_lost"], a=SCAN["c3_at_1310"], b=SCAN["c3_at_1746"], c=SCAN["c3_at_2620"], p=outward(SCAN["c3_prominence"], 3, "least"), s=SCAN["c3_step"],
    x=SCAN["c3_fall_min"], y=SCAN["c3_fall_max"])
rows_ = ["| reading, one change at a time | largest at, cm/s (c = 1, 2, 3) | above the larger end | largest equilibrium step | fall of the equilibrium volume, 0.58 to 3.493 cm/s | upper port over equilibrium, 0.58 cm/s |",
         "|---|---|---|---|---|---|"]
for i_ in range(0, len(READ["rows"]), 3):
    q_ = READ["rows"][i_:i_ + 3]
    rows_.append(f"| {q_[0][0]} | " + ", ".join(f"{r[2]:.2f}" for r in q_) + f" | {min(r[3] for r in q_):.2f} to {max(r[3] for r in q_):.2f} | {max(r[4] for r in q_):.3f} | "
                 f"{min(r[5] for r in q_):.2f} to {max(r[5] for r in q_):.2f} | {min(r[6] for r in q_):.2f} to {max(r[6] for r in q_):.2f} |")
display(Markdown("\n".join(rows_)))
say("In <<k:d>> of the <<t:d>> runs of this table one of the two statements is lost. The weakest maximum stands <<p:.3f>> times above the larger end, and the largest step of the equilibrium curve is "
    "<<s:.3f>>, for a size range that stops at 0.16 cm³ as in the paper's bar charts. The maximum also stays when all gas rates start from the same size, so in the laws it is not "
    "inherited from the lower port. The factor of the fall and the share of the equilibrium volume do depend on these readings: the fall is a factor <<x:.1f>> to <<y:.1f>> here, against <<u:.1f>> to <<w:.1f>> over the 60 cases, "
    "and the share reaches <<z:.2f>>.",
    k=READ["r5_lost"], t=READ["r5_total"], p=READ["r5_prominence"], s=READ["r5_step"], x=READ["r5_fall_min"], y=READ["r5_fall_max"], u=SCAN["c3_fall_min"], w=SCAN["c3_fall_max"], z=READ["r5_share_max"])

# %% [markdown]
# ### R6. The other break-up law

# %%
LUO = replace(FAST, breakup="luo")
SWAP = timed("Luo and Svendsen", M.study_swap, FAST, PORTS)
PEAK_LUO = timed("Luo and Svendsen", M.study_maximum, LUO, PORTS, SHOW, (100.0, 200.0, 400.0))
print("smallest bubble counted (cm3), c, largest at (cm/s), over the larger end, largest equilibrium step, fall 0.58 to 3.493 cm/s")
for r_ in SWAP["rows"]:
    print(f"  {r_[0]:7.0e}  {r_[1]:g}  {r_[2]:6.3f}  {r_[3]:.3f}  {r_[4]:.3f}  {r_[5]:.2f}")
say("With Eq. 27 of Luo and Svendsen for the break-up, an inner maximum stays in all 6 runs (runs without one: <<n:d>>), at least <<p:.3f>> times above the larger end. The largest step of "
    "the equilibrium curve is <<s:.3f>>, and the fall from 0.58 to 3.493 cm/s is a factor <<a:.2f>> to <<b:.2f>>. The maximum moves from <<c:.2f>> to <<d:.2f>> cm/s after 1 m, over <<e:.2f>> to <<f:.2f>> cm/s "
    "after 2 m, to the lower end of the search, <<g:.2f>> cm/s, after 4 m. This law makes many very small bubbles, so its number mean depends on the smallest bubble counted; "
    "the table therefore has two such limits, and no mean volume is quoted, only ratios; the share of R3 is <<lo1:.2f>> to <<hi1:.2f>> with the smallest bubble counted at 1e-5 cm³ and <<lo2:.2f>> to <<hi2:.2f>> "
    "with 1e-3 cm³. The equilibrium size gives <<h:.2f>> to <<i:.2f>> of the interfacial area computed at the upper port at 0.58 cm/s, from the "
    "volume-to-surface mean diameter, which hardly depends on that limit.",
    n=SWAP["c9_lost"], p=outward(SWAP["c9_prominence"], 3, "least"), s=SWAP["c9_step"], a=SWAP["c9_fall_min"], b=SWAP["c9_fall_max"], c=PEAK_LUO["min_1m"], d=PEAK_LUO["max_1m"],
    e=PEAK_LUO["min_2m"], f=PEAK_LUO["max_2m"], g=PEAK_LUO["max_4m"], h=SWAP["c9_area_min"], i=SWAP["c9_area_max"],
    lo1=LUO_LIMITS["lows"][0], hi1=LUO_LIMITS["highs"][0], lo2=LUO_LIMITS["lows"][1], hi2=LUO_LIMITS["highs"][1])
SWAP_SWARM = M.study_swap_holdup(FAST, PORTS)
print("hold-up from U = 25 phi (1 - phi)^1.4, c = 1: smallest bubble counted (cm3), largest upper-port volume at (cm/s), rise of the equilibrium volume at the two highest of the six rates (%), fall 0.58 to 3.493 cm/s")
for r_ in SWAP_SWARM["rows"]:
    print(f"  {r_[0]:7.0e}  {r_[1]:6.3f}  {r_[2]:+.1f}  {r_[3]:.2f}")
say("These runs use the hold-up of Eq. 11. With the hold-up from $U = 25\\phi(1-\\phi)^{1.4}$ and $c=1$ the equilibrium volume rises again, by <<a:.1f>> % with the smallest bubble counted at 1e-5 cm³ and "
    "<<b:.1f>> % at 1e-3 cm³, from <<u1:.2f>> to <<u2:.3f>> cm/s, and with 1e-5 cm³ the largest upper-port volume is at <<m:.3f>> cm/s, the end of the range. With this hold-up both statements stay at $c$ = 2 and 3, and with the paper's own break-up law at $c$ = 1, 2 and 3 (R5). "
    "The numbers above are for the hold-up of Eq. 11.",
    a=SWAP_SWARM["rows"][0][2], b=SWAP_SWARM["rows"][1][2], u1=PORTS.rates[4], u2=PORTS.rates[5], m=SWAP_SWARM["rows"][0][1])
assert SWAP_SWARM["rows"][0][1] == PORTS.rates[5] and min(r_[2] for r_ in SWAP_SWARM["rows"]) > 0
for swarm_ in [replace(LUO, contact=c_, first=1e-5, holdup_law="swarm") for c_ in (2.0, 3.0)]:
    assert M.prominence(M.port_curve(swarm_, SIX))[0] > 1 and M.largest_step(M.equilibrium_curve(swarm_, SIX.rates)) < 1

# %% [markdown]
# ### R7. Backmixing of the gas
#
# Mixing of the gas along the column could wash the maximum out. No dispersion coefficient of the gas was read for this page.
# As a scale it takes the coefficient of the *liquid* from Deckwer et al. (1974, Eq. 1, p. 2180), $E = 2.7\,D_T^{1.4}U_g^{0.3}$ cm²/s, a fit to their
# columns of 15 and 20 cm and to the data of other authors (mean error 30 %), times 1, 2, 5 and 10 (CHOSEN). With $E>0$ the height is a boundary-value problem: the lower-port
# distribution at $z=0$ and $\partial n/\partial z=0$ at the surface, 1.2 m higher.

# %%
MIX = timed("dispersion", M.study_dispersion, FAST, PORTS, (1.0, 2.0, 5.0, 10.0))
print("E / liquid value   mean volume at the upper port (cm3), c = 2, at " + ", ".join(f"{u:g}" for u in PORTS.rates[:6]) + " cm/s")
print(f"{0:16g}   " + " ".join(f"{v:.4f}" for v in MIX["plain"]))
for m_, y_ in MIX["table"].items():
    print(f"{m_:16g}   " + " ".join(f"{v:.4f}" for v in y_))
say("At $c=2$ and the hold-up of Eq. 11, at one and two times the liquid value the volume at the upper port is lower by at most <<a:.1f>> % and <<b:.1f>> %, and the largest value stays at <<c:.3f>> cm/s among the measured rates. An inner maximum stays "
    "up to ten times the liquid value, where it is <<e:.3f>> times the larger end. Its place changes: at five times it is at <<f:.2f>> cm/s.",
    a=outward(100 * MIX["c10_drop_1"], 1, "most"), b=outward(100 * MIX["c10_drop_2"], 1, "most"), c=MIX["c10_rate_2"], e=MIX["c10_prominence_10"], f=MIX["c10_rate_5"])
MIX_C1 = timed("dispersion", M.study_dispersion, replace(FAST, contact=1.0), PORTS, (1.0, 2.0))
MIX_H75 = timed("dispersion", M.study_dispersion, replace(FAST, holdup_factor=0.75), PORTS, (1.0, 2.0))
MIX_H15 = timed("dispersion", M.study_dispersion, replace(FAST, holdup_factor=1.5), PORTS, (1.0, 2.0))
say("At $c=1$ the drops are at most <<a:.1f>> % and <<b:.1f>> %: the 10 % that holds at $c=2$ does not hold at $c=1$. At 0.75 times the hold-up, with no dispersion the largest value is at <<c:.3f>> cm/s "
    "and with one or two times the liquid value it moves to <<d:.3f>> cm/s. An inner maximum stays in both: the dispersion changes its place by one measured rate. "
    "At 1.5 times the hold-up of Eq. 11 and $c=2$ the drops are at most <<e:.1f>> % and <<f:.1f>> %.",
    a=outward(100 * MIX_C1["c10_drop_1"], 1, "most"), b=outward(100 * MIX_C1["c10_drop_2"], 1, "most"), c=PORTS.rates[int(np.argmax(MIX_H75["plain"]))], d=MIX_H75["c10_rate_1"],
    e=outward(100 * MIX_H15["c10_drop_1"], 1, "most"), f=outward(100 * MIX_H15["c10_drop_2"], 1, "most"))
assert MIX_C1["c10_rate_1"] == MIX_C1["c10_rate_2"] == PORTS.rates[3] and MIX_H75["c10_rate_1"] == MIX_H75["c10_rate_2"] and 1 < MIX_C1["c10_prominence_1"] and 1 < MIX_H75["c10_prominence_1"]
assert 0 < int(np.argmax(MIX_H75["plain"])) < 5 and PORTS.rates.index(MIX_H75["c10_rate_1"]) == PORTS.rates.index(PORTS.rates[int(np.argmax(MIX_H75["plain"]))]) + 1

# %% [markdown]
# ### R8. Both curves of Fig. 6 from one rise
#
# So far the lower port was an input. Can the same laws give both ports? Here all gas rates start at the spargers from *one* mean volume,
# the same at every gas rate, and rise 0.8 and 1.8 m. The start volume and $c$ are fitted constants (CHOSEN; fitted on the six rates before this
# page was written, stored, and evaluated here). The start volume is not a measured size of the bubbles at the sparger.

# %%
SPARGE = timed("spargers", M.study_spargers, FAST, PORTS)
fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.plot(U, PORTS.lower, "ks", mfc="white", label="measured, 0.8 m")
ax.plot(U, PORTS.upper, "ko", label="measured, 1.8 m")
for law_, col_, name_ in (("prince", "C0", "Prince and Blanch"), ("luo", "C1", "break-up of Luo and Svendsen")):
    ax.plot(U[k_], SPARGE[law_][k_, 0], col_ + "--", label=f"{name_}, 0.8 m")
    ax.plot(U[k_], SPARGE[law_][k_, 1], col_ + "-", label=f"{name_}, 1.8 m")
ax.set(xlabel="superficial gas velocity, cm/s", ylabel="mean bubble volume, cm³", ylim=(0, 0.07), title="One start volume at the spargers for all gas rates")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()
say("Largest factor to the digitised points, two ports:\n\n| description | fitted constants | six rates (12 points) | eight rates (16 points) |\n|---|---|---|---|\n"
    "| Prince and Blanch, start 0.0116 cm³, $c$ = 1.97 | 2 | <<a:.2f>> | <<b:.2f>> |\n| break-up of Luo and Svendsen, start 0.0045 cm³, $c$ = 0.61 | 2 | <<c:.2f>> | <<d:.2f>> |\n"
    "| a constant for each port | 2 | <<e:.2f>> | <<e:.2f>> |\n| $a\\,U_g^m$, with a factor for the upper port | 3 | <<f:.2f>> | <<g:.2f>> |",
    a=SPARGE["r8_prince"], b=SPARGE["r8_prince_eight"], c=SPARGE["r8_luo"], d=SPARGE["r8_luo_eight"], e=MEAS["r8_constants"],
    f=MEAS["r8_power_law"], g=MEAS["r8_power_law_eight"])
assert abs(max(M.constant_factor(PORTS.lower), M.constant_factor(PORTS.upper)) / MEAS["r8_constants"] - 1) < 1e-12
say("On the six rates below the shear switch, one rise gives both curves within a factor <<a:.2f>>, closer than both descriptions without a model, and with the shift: "
    "among the measured rates the computed maximum is at <<h:.2f>> cm/s at 0.8 m and <<i:.2f>> cm/s at 1.8 m. On all eight rates the power law is slightly closer: the stored constants were fitted "
    "without the two rates where the shear acts. The other break-up law does as well on the six, so this result does not choose between the two laws.",
    a=outward(SPARGE["r8_prince"], 2, "most"), h=SPARGE["r8_prince_rate_80"], i=SPARGE["r8_prince_rate_180"])
assert SPARGE["r8_prince_eight"] > MEAS["r8_power_law_eight"]

# %% [markdown]
# ## Validation
#
# The check table above is the independent route for the whole balance. The checks below use no data.

# %%
AT_T = (1.746, PORTS.lower[3])                # the test condition: 1.746 cm/s, c = 2
HEIGHT = timed("grids", M.study_height_grid, C0, *AT_T)
V_REF = float(load_data("check_values.csv", page=PAGE).set_index("name").loc["V_eq_c2_1.746", "value"])
SIZE = timed("grids", M.study_size_grid, C0, AT_T[0], V_REF)
VOLUME = M.study_volume(C0, *AT_T)
JAC = M.study_jacobian(C0, 5.24, PORTS.lower[7])
FIT8 = M.exponential_bars(FIG8.V_cm3, FIG8["data"])
print("height, upwind cells 25, 50, 100, 200: relative error against BDF " + " ".join(f"{e:.2e}" for e in HEIGHT["errors"]))
print("  order from three successive grids " + " ".join(f"{o:.3f}" for o in HEIGHT["self"]) + "; order against BDF " + " ".join(f"{o:.3f}" for o in HEIGHT["against"]))
print("bubble size, pivot ratio 2, 2^(1/2), 2^(1/4), 2^(1/8): equilibrium volume (cm3) " + " ".join(f"{v:.6f}" for v in SIZE["values"]))
print("  order from three successive grids " + " ".join(f"{o:.3f}" for o in SIZE["orders"]) + "; order against the collocation " + " ".join(f"{o:.3f}" for o in SIZE["against"]))
say("**Height.** At 1.746 cm/s and $c=2$ the upwind scheme is first order by both definitions (window 0.9 to 1.1). The value extrapolated from 50 and 100 cells differs from the BDF march by "
    "less than 3e-4 (here <<a:.1e>>), and so it does on the 24 points of the figure (here <<b:.1e>>). The BDF route uses the same pivots, so this checks the height scheme only.",
    a=HEIGHT["c11_gap"], b=FIGURE["c11_curve_gap"])
say("**Bubble size.** The equilibrium volume converges with second order in the logarithm of the pivot ratio by both definitions (window 1.8 to 2.1). Its limit agrees with the collocation of the "
    "check table within 1e-4 (here <<c:.1e>>). That route shares the kernels' readings, not the discretisation.", c=SIZE["c12_gap"])
say("**Identity (holds by construction, tests the coding).** The gas volume at the upper port equals that at the lower port within 1e-12 (here <<d:.0e>>). **Jacobian.** The exact Jacobian agrees with "
    "central differences within 1e-5 (here <<e:.0e>>).", d=VOLUME["c13_volume"], e=JAC["c14_jacobian"])
say("**Start distribution.** The one size distribution that the paper plots from measurements (Fig. 8, 5.2 cm/s, port not stated) differs from an exponential of the same mean by at most <<f:.3f>> in the share of any bar. "
    "That supports the exponential start at that gas rate only; R5 has two other shapes.", f=outward(FIT8["r1_fig8"], 3, "most"))

# %% [markdown]
# ### Claims and break table
#
# Every number above is registered with its check. The thresholds were set with the values of a planning calculation known, so they are
# not blind predictions. Each
# row of the table then injects one defect, or takes one competing choice, through an argument of the same study.

# %%
OTHER = timed("other column", M.study_other_column, FAST)


def tagged(tag, study):
    """Scalar results of ``study`` under names that start with ``tag``."""
    return {f"{tag}{k}": v for k, v in study.items() if np.isscalar(v)}


def stable_values(study):
    """The registered numbers of ``study_stable``."""
    g, s = study["growth"], study["step"]
    return {"c5_gap": study["c5_gap"], "c5_gap_no_shear": study["c5_gap_no_shear"], "c5_growth_c1_44": g[True, 1.0][0],
            "c5_growth_c1_52": g[True, 1.0][1], "c5_growth_c24_44": g[True, 2.4][0], "c5_growth_c24_52": g[True, 2.4][1],
            "c5_step_c1": s[True, 1.0], "c5_step_c3": s[True, 3.0]}


FOUND = {}
for part_ in (IN, MEAS, SHAPE, GROW, FAR, SCALE, LEVEL, SCAN, READ, SWAP, MIX, SPARGE, HEIGHT, SIZE, VOLUME, JAC, FIT8, OTHER, stable_values(STABLE), CORNER_MAX, LUO_LIMITS,
              tagged("c4_", PEAK), tagged("c9_", PEAK_LUO), {"c11_curve_gap": FIGURE["c11_curve_gap"], "r1_tracer": TRACER, "r2_free_c3": FREE["min_1m"], "r2_free_c2": FREE2["min_1m"]}):
    FOUND.update(part_)
CH, V = "chosen", dict
SPEC = [  # (name, kind, options)
    *[(n_, "value", V(rtol=1e-6)) for n_ in ("r0_phi_0.58", "r0_phi_3.493", "r0_rise_0.58", "r0_rise_3.493", "r0_time_0.58", "r0_time_3.493")],
    ("c1_step", "bound", V(max=0.85, basis=CH, note="largest ratio of successive equilibrium volumes, 6 rates, 5 values of c")),
    ("c1_ratio", "bound", V(max=0.25, basis=CH, note="equilibrium volume at 3.493 over 0.58 cm/s")),
    ("c1_fine_step", "bound", V(max=0.99, basis=CH, note="the same ratio on 24 rates; 1 is no fall")),
    ("c2_prominence", "bound", V(min=1.1, basis=CH, note="upper port, largest value over the larger end, 0.58 to 3.493 cm/s")),
    ("c2_at_1746", "exact", V(note="of 5 values of c, largest at 1.746 among the DIGITISED rates")),
    ("c2b_lower", "bound", V(min=1.1, basis=CH, note="V(3.493)/V(1.746), lower port, DIGITISED")),
    ("c2b_upper", "bound", V(max=0.9, basis=CH, note="V(3.493)/V(1.746), upper port, DIGITISED")),
    ("c2b_lower_worst", "bound", V(min=1.1, basis=CH, note="the same at the unfavourable end of the reading error")),
    ("c2b_upper_worst", "bound", V(max=0.9, basis=CH, note="the same at the unfavourable end of the reading error")),
    ("c2b_rate_lower", "value", V(rtol=1e-6, note="largest of 8 DIGITISED points")), ("c2b_rate_upper", "value", V(rtol=1e-6, note="largest of 8 DIGITISED points")),
    *[(n_, "value", V(rtol=1e-3)) for n_ in ("r1_growth_first", "r1_over_131", "r1_over_262", "r1_fig13", "r1_tracer", "r1_fig8", "r8_constants", "r8_power_law", "r8_power_law_eight")],
    ("r1_growth_falls", "exact", V(note="of 7 steps, DIGITISED")), ("r1_growth_inner", "exact", V(note="of 3 values of c")),
    ("c3_lost", "exact", V(note="of 60 cases without an inner maximum")),
    *[(n_, "exact", V(note="of 60 cases")) for n_ in ("c3_at_1310", "c3_at_1746", "c3_at_2620")],
    ("c3_prominence", "bound", V(min=1.05, basis=CH, note="60 cases")), ("c3_step", "bound", V(max=0.85, basis=CH, note="60 cases")),
    *[(n_, "value", V(rtol=1e-3)) for n_ in ("c3_fall_min", "c3_fall_max")],
    ("c4_ratio", "bound", V(max=0.9, basis=CH, note="gas rate of the maximum, 2 m over 1 m and 4 m over 2 m")),
    ("c4_min_1m", "bound", V(min=1.31, max=2.62, basis=CH, note="cm/s, c = 1 to 3")), ("c4_max_1m", "bound", V(min=1.31, max=2.62, basis=CH, note="cm/s, c = 1 to 3")),
    *[(n_, "value", V(rtol=2e-3)) for n_ in ("c4_min_0.5m", "c4_max_0.5m", "c4_min_2m", "c4_max_2m", "c4_min_4m", "c4_max_4m", "c4_max_8m", "r2_free_c3", "r2_free_c2")],
    ("c5_gap", "bound", V(max=0.05, basis=CH, note="upper port against equilibrium at 4.366 and 5.24 cm/s, with shear")),
    *[(n_, "value", V(rtol=1e-3)) for n_ in stable_values(STABLE) if n_ != "c5_gap"],
    ("c6_rise_min", "bound", V(min=1.3, basis=CH, note="m, 120 cases; 1.3 m is above the liquid over the lower port")),
    ("c7_prince_share_max", "bound", V(max=0.26, basis=CH, note="upper-port over equilibrium volume at 0.58 cm/s, 60 cases")),
    *[(n_, "value", V(rtol=1e-3)) for n_ in FAR if n_ not in ("c6_rise_min", "c7_prince_share_max")],
    ("c8_c1", "bound", V(min=1.8, basis=CH, note="largest factor at c = 1, six DIGITISED points")),
    ("c8_alone_over_constant", "bound", V(min=1.0, basis=CH, note="best c alone is worse than one constant size")),
    ("c8_constant_over_pair", "bound", V(min=1.0, basis=CH, note="c and hold-up together are better than one constant size")),
    *[(n_, "value", V(rtol=1e-3)) for n_ in ("c8_best_c", "c8_alone", "c8_constant", "c8_pair", "c8_pair_eight")],
    ("c9_lost", "exact", V(note="of 6 runs without an inner maximum")),
    ("c9_prominence", "bound", V(min=1.1, basis=CH, note="Luo and Svendsen, 6 runs")), ("c9_step", "bound", V(max=0.9, basis=CH, note="Luo and Svendsen, 6 runs")),
    ("c9_area_min", "bound", V(min=1 / 1.45, max=0.8, basis=CH, note="area at the equilibrium size over that at the port")),
    ("c9_area_max", "bound", V(min=1 / 1.45, max=0.8, basis=CH, note="area at the equilibrium size over that at the port")),
    *[(n_, "value", V(rtol=2e-3)) for n_ in ("c9_fall_min", "c9_fall_max", "c9_min_1m", "c9_max_1m", "c9_min_2m", "c9_max_2m", "c9_max_4m")],
    ("c10_drop_1", "bound", V(max=0.1, basis=CH, note="gas dispersion 1 x the liquid value")), ("c10_drop_2", "bound", V(max=0.1, basis=CH, note="gas dispersion 2 x the liquid value")),
    *[(n_, "value", V(rtol=1e-6)) for n_ in ("c10_rate_1", "c10_rate_2", "c10_rate_5")], ("c10_prominence_10", "bound", V(min=1.02, basis=CH, note="gas dispersion 10 x the liquid value")),
    *[(n_, "bound", V(min=0.9, max=1.1, basis="theory", note="first order in height")) for n_ in ("c11_order_min", "c11_order_max", "c11_against_min", "c11_against_max")],
    ("c11_gap", "bound", V(max=3e-4, basis=CH, note="extrapolated upwind against BDF")), ("c11_curve_gap", "bound", V(max=3e-4, basis=CH, note="the same on the 24 points of the figure")),
    *[(n_, "bound", V(min=1.8, max=2.1, basis="theory", note="second order in the pivot ratio")) for n_ in ("c12_order_min", "c12_order_max", "c12_against_min", "c12_against_max")],
    ("c12_gap", "bound", V(max=1e-4, basis=CH, note="extrapolated pivots against the collocation")),
    ("c13_volume", "bound", V(max=1e-12, basis="identity", note="gas volume, upper over lower port, minus 1")),
    ("c14_jacobian", "bound", V(max=1e-5, basis="tolerance", note="central differences")),
    ("r3_group_gap", "bound", V(max=1e-3, basis="theory", note="scaling exact in the size, broken by the fixed pivots")),
    *[(n_, "value", V(rtol=2e-3)) for n_ in ("r3_exponent_min", "r3_exponent_max", "r3_needed_min", "r3_needed_max")],
    ("r5_lost", "exact", V(note=f"of {READ['r5_total']} runs that lose a statement")),
    ("r5_prominence", "value", V(rtol=1e-3)), ("r5_step", "bound", V(max=0.99, basis=CH, note="1 is no fall")),
    *[(n_, "value", V(rtol=1e-3, note="the readings of R5, six rates")) for n_ in ("r5_fall_min", "r5_share_max")],
    *[(n_, "value", V(rtol=2e-3, note="8 corners of the scan of R3, c = 2 not varied")) for n_ in ("c3_peak_min_1m", "c3_peak_max_1m", "c3_peak_min_4m", "c3_peak_max_4m")],
    *[(n_, "value", V(rtol=1e-3, note="two limits for the smallest bubble counted, corners of the scan of R3")) for n_ in ("c7_luo_share_lo", "c7_luo_share_hi")],
    ("r8_prince", "bound", V(max=1.25, basis=CH, note="12 DIGITISED points, stored constants")), ("r8_margin", "bound", V(min=1.0, basis=CH, note="factor of the power law over that of the laws, six rates")),
    *[(n_, "value", V(rtol=1e-3)) for n_ in ("r8_prince_eight", "r8_luo", "r8_luo_eight", "r8_prince_rate_80", "r8_prince_rate_180")],
    *[(n_, "value", V(rtol=1e-3)) for n_ in OTHER],
]
for name_, kind_, opt_ in SPEC:
    if kind_ == "exact":
        claims.exact(name_, int(FOUND[name_]), **opt_)
    else:
        getattr(claims, kind_)(name_, float(FOUND[name_]), **opt_)

# %%
FROZEN, NO_BREAK = dict(dissipation_at=3.493), dict(breakup_factor=0.0)
OWN = M.Ports(PORTS.rates, PORTS.lower, tuple(M.port_curve(FAST, PORTS)))
ENDS = (1.0, 3.0)                             # the extremes over c = 1, 2, 3 lie at c = 1 and 3: checked here
for t_ in (PEAK["table"], PEAK_LUO["table"]):
    assert all(min(t_[1.0, h], t_[3.0, h]) <= t_[2.0, h] <= max(t_[1.0, h], t_[3.0, h]) for _, h in t_)
SHORT = (25, 50, 100)
assert 0.9 < M.study_height_grid(FAST, *AT_T, ladder=SHORT)["c11_order_min"] < 1.1      # the short ladder without a defect
TEN, TENTH = dict(coalescence_factor=10.0, breakup_factor=10.0), dict(coalescence_factor=0.1, breakup_factor=0.1)
assert all(abs(M.study_corner_maxima(FAST, PORTS, M.EXTREME_CORNERS)[k_] / v_ - 1) < 1e-12 for k_, v_ in CORNER_MAX.items() if k_.startswith("c3_peak"))   # three corners hold the four extremes
ROWS = [  # (label, studies)
    ("dissipation rate frozen at its value for 3.493 cm/s", lambda f=replace(FAST, **FROZEN): {
        **M.study_shapes(f, PORTS), **M.study_slope(f), **M.study_scan(f, PORTS), **M.study_swap(f, PORTS), **M.study_growth(f, PORTS),
        **M.study_readings(f, PORTS, readings=M.READINGS[:3], variants=M.VARIANTS[:1])}),
    ("break-up switched off", lambda f=replace(FAST, **NO_BREAK): {
        **M.study_shapes(f, PORTS), **tagged("c4_", M.study_maximum(f, PORTS, ENDS)), **M.study_spargers(f, PORTS),
        **tagged("c9_", M.study_maximum(replace(f, breakup="luo"), PORTS, ENDS, (100.0, 200.0, 400.0))),
        **M.study_corner_maxima(f, PORTS, M.EXTREME_CORNERS)}),
    ("break-up left on in the test without break-up", lambda: {"r2_free_c3": PEAK["table"][3.0, 100.0], "r2_free_c2": PEAK["table"][2.0, 100.0]}),
    ("the two ports of Fig. 6 exchanged", lambda: M.study_measured(PORTS, ZERO_SALT, swapped=True)),
    ("Fig. 6 read 0.003 cm³ too high", lambda: M.study_measured(PORTS, ZERO_SALT, offset=0.003)),
    ("both rates ten times higher", lambda f=replace(FAST, **TEN): {**M.study_distance(f, PORTS, M.CORNERS), **M.study_luo_limits(f, PORTS)}),
    ("both rates ten times lower", lambda f=replace(FAST, **TENTH): stable_values(M.study_stable(f, PORTS))),
    ("the fit is fed the computed curve for c = 2", lambda: M.study_level(FAST, OWN)),
    ("the fitted hold-up factor left out", lambda: M.study_level(FAST, PORTS, (3.05, 1.0))),
    ("exponent 2/3 of the dissipation rate in Eq. 8", lambda: M.study_scaling(replace(FAST, collision_exponent=2 / 3))),
    ("hold-up 1.5 times Eq. 11", lambda f=replace(FAST, holdup_factor=1.5): {**M.study_scaling(f), **M.study_inputs(f)}),
    ("column diameter in millimetres in Deckwer's Eq. 1", lambda f=replace(FAST, dispersion_unit=10.0): M.study_dispersion(f, PORTS, (1.0, 2.0, 5.0, 10.0))),
    ("van Leer in place of upwind (39 pivots)", lambda: M.study_height_grid(FAST, *AT_T, ladder=SHORT, scheme="vanleer")),
    ("the BDF march read 1 cm below the port", lambda: {
        "c11_gap": M.study_height_grid(FAST, *AT_T, ladder=SHORT, read_at=99.0)["c11_gap"],
        "c11_curve_gap": M.study_figure(C0, PORTS, read_at=99.0)["c11_curve_gap"]}),
    ("break-up rate taken at the upper edge of each size cell", lambda: M.study_size_grid(replace(C0, breakup_edge=True), AT_T[0], V_REF)),
    ("one thousandth of each merged volume lost", lambda: M.study_volume(replace(C0, volume_lost=1e-3), *AT_T)),
    ("Jacobian 1 % too small", lambda: M.study_jacobian(C0, 5.24, PORTS.lower[7], 0.99)),
    ("Fig. 8 compared with a gamma distribution of order 3", lambda: M.exponential_bars(FIG8.V_cm3, FIG8["data"], "gamma")),
    ("drawn curve of Fig. 5 in place of its data", lambda: {"r1_tracer": M.tracer_only(0.58, PORTS.lower[0], float(FIG.coalescence_model.iloc[0]))}),
    ("the other column given the depth of this one", lambda: M.study_other_column(FAST, depth=200.0)),
]
claims.define_rows([label_ for label_, _ in ROWS])
NAMES = [n_ for n_, _, _ in SPEC]
BREAK = []
for label_, study_ in ROWS:
    with np.errstate(invalid="ignore"):           # with a defect in place scipy's BDF can try a step that overflows and rejects it
        got_ = timed("break table", study_)
    for n_ in NAMES:
        if n_ in got_:
            BREAK.append((label_, n_, float(got_[n_]), claims.breaks(label_, n_, float(got_[n_]))))
print(f"{'injected defect or competing choice':<58} {'fails':>5}  examples (claim: value with the defect)")
for label_, _ in ROWS:
    hit_ = [(n_, x_) for l_, n_, x_, caught_ in BREAK if l_ == label_ and caught_]
    print(f"{label_:<58} {len(hit_):5d}  " + "; ".join(f"{n_}: {x_:.3g}" for n_, x_ in hit_[:3]))
assert abs(next(x_ for l_, n_, x_, _ in BREAK if l_ == "break-up switched off" and n_ == "c1_step") - 1) < 1e-6     # no equilibrium without break-up
_open = sorted(set(claims.metrics) - {n_ for _, n_, _, caught_ in BREAK if caught_})
print(f"\n{len(ROWS)} rows, {len(claims.metrics)} claims; claims that no row fails: {', '.join(_open) or 'none'}")
print(f"run time (here {time.time() - T_START:.0f} s: " + ", ".join(f"{k} {v:.0f}" for k, v in TIMES.items()) + ")")

# %% [markdown]
# Without break-up there is no equilibrium: every bubble ends on the last pivot, so the equilibrium steps of the row "break-up switched off" are 1 (`c1_step`).
#
# Which rows of the check table are a second route: the balance rows come from the collocation and test the pivots and the height scheme; the rows for the
# hold-up, the dissipation rate, the kernels and the two rivals repeat the page's formulas in other code and guard the transcription only.
#
# **What the page does not claim.** That the height causes the maximum in the experiment. That Fig. 6 supports the paper's laws, a value of $c$ or either
# break-up law. That the paper's explanation is wrong: in these laws the "competing effects" give no maximum at equilibrium, and they do give one during
# the rise. That taller columns behave as the longer rises here. Anything on the shape above 3.5 cm/s. A dispersion coefficient of the gas.

# %% [markdown]
# ## What pymrm adds
#
# The two rate laws, the column, the data, the maximum and the remark that only the two highest gas rates are at equilibrium are
# those of Prince and Blanch. New on this page are the balance carried up the column and the comparison of the maximum at two heights.
#
# Without gas dispersion the column is an initial value problem, and scipy's `solve_ivp` does the job as well: R1 to R6 and R8
# could be computed without pymrm; here the marches of the scans are scipy's and the equilibria are solved with `pymrm.newton`. The result that needs the boundary-value solve is R7, backmixing of the gas. pymrm carries height as
# the space axis and bubble size as the field axis in one Newton system with an exact Jacobian, so going from R1 to R7 changes
# the scheme and the coefficient, not the model. pymrm has no operator for coalescence or break-up; those terms are NumPy.

# %% [markdown]
# ## Reuse
#
# - **Before reading a measured size as an equilibrium size, compute the rise it needs.** `approach(u_gas, cfg, v0)` gives the rise in cm
#   over which bubbles grow from the mean volume `v0` (cm³) to 0.9 of the equilibrium volume. It returns 0 for every `v0` above that,
#   also for bubbles far larger than equilibrium: compare `v0` with `balanced(u_gas, cfg)[0]` first. `approach` uses the number mean, which depends on the smallest bubbles; for the law of Luo and Svendsen follow `balance.sauter` over `balance.march` instead. Set `diameter`, `depth` (cm) and
#   `contact` in `Config`; the default `contact` is 2, not the printed closure 1. The example below does it for a column of
#   60 cm with 4 m of water at 2 cm/s and a start at 0.03 cm³.
# - **Supply your own hold-up.** The level depends on it. `holdup_factor` scales Eq. 11 of Akita and Yoshida, whose runs with water and air cover
#   23.8 to 894 m/h in columns of 15 cm and 44.2 to 1510 m/h (1.2 to 42 cm/s) in one of 60 cm.
# - **Do not use these laws for the effect of the column diameter.** Below 4.0 cm/s they contain it in the hold-up only, and in Eq. 11
#   it cancels. Measured sizes do depend on it: Akita and Yoshida (1974, p. 87) found for the volume-to-surface mean diameter an exponent of
#   $-0.3 \pm 0.04$ on the column diameter, from four liquids with air: water in columns of 7.7, 15 and 30 cm, and methanol, glycol and carbon tetrachloride in 7.7 and 15 cm.
# - **Backmixing:** `dispersed_port(balance, w0, multiple)` needs a dispersion coefficient of the gas, given as a multiple of the liquid
#   value; the page has only that scale. `domain` (lower port to surface) and `port` (the height read), both in cm above the lower port,
#   default to `Config.depth - 80` and `Config.depth - 100`, the values of this column (120 and 100 at a depth of 200 cm); set them for other ports. It returns the size distribution (`balance.mean` gives the mean volume). For a depth of 100 cm or less the defaults leave no room above the upper port and it raises `ValueError`: set `domain` and `port` yourself.
# - **Another break-up law:** `Config(breakup="luo")`. For that law compare Sauter diameters, not number means.
# - **Related pages:** `J2.9` (the two rate laws), `J2.8` (the second break-up law), `J2.4` (the fixed pivot), `J2.7` and `J2.1` (population balances),
#   `F2.1` (dispersion in tall columns), `F1.1` (the hold-up correlation).

# %%
OTHER_H75 = M.study_other_column(replace(FAST, holdup_factor=0.75))
say("Column of 60 cm with 4 m of water, 2 cm/s, start at 0.03 cm³: the rise to 0.9 of the equilibrium volume is <<a:.1f>>, <<b:.1f>> and <<c:.1f>> m for $c$ = 1, 2 and 3. If that size is found near the "
    "bottom of the 4 m, the top of the column is close to equilibrium for these $c$ at the hold-up of Eq. 11. At 0.75 times that hold-up the rises are <<d:.1f>>, <<e:.1f>> and <<f:.1f>> m, and for $c=3$ the 4 m are then not enough. "
    "So measure the hold-up first.",
    a=OTHER["reuse_rise_c1"], b=OTHER["reuse_rise_c2"], c=OTHER["reuse_rise_c3"], d=OTHER_H75["reuse_rise_c1"], e=OTHER_H75["reuse_rise_c2"], f=OTHER_H75["reuse_rise_c3"])
assert max(OTHER["reuse_rise_c1"], OTHER["reuse_rise_c2"], OTHER["reuse_rise_c3"]) < 4 < OTHER_H75["reuse_rise_c3"]
assert M.approach(3.0, FAST, 0.2) == 0.0 < M.balanced(3.0, FAST)[0] < 0.2          # a start above equilibrium gives 0
for literal_, name_ in (("3.5", "c2b_rate_lower"), ("1.75", "c2b_rate_upper"), ("1.9", "c4_min_1m"), ("1.9", "c4_max_1m"), ("1", "c4_min_4m"), ("1", "c4_max_4m"),
                        ("5.4", "c3_fall_max"), ("0.25", "c7_prince_share_max"), ("2.2", "c9_fall_min"), ("3.1", "c9_fall_max"),
                        ("0.37", "c7_luo_share_lo"), ("0.72", "c7_luo_share_hi"), ("1.0", "c9_min_1m"), ("1.2", "c9_max_1m"),
                        ("1.25", "c3_peak_min_1m"), ("2.46", "c3_peak_max_1m"), ("0.58", "c3_peak_min_4m"), ("1.54", "c3_peak_max_4m"),
                        ("1.9", "r5_fall_min"), ("0.31", "r5_share_max")):
    claims.says(literal_, name_)                # the numbers typed in the opening
assert claims["c3_fall_min"] > 4 and claims["c3_fall_max"] < 5.4 and claims["c7_prince_share_max"] < 0.25

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

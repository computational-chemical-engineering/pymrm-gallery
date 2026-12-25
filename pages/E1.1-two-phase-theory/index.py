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
# title: "Two-phase theory of fluidisation: what it costs to start the bubbles at minimum fluidisation"
# description: "Toomey and Johnstone postulated in 1952 that all gas beyond a critical velocity u_e passes as bubbles, and wrote u_mf for u_e in their equation (3). Four estimates printed in the paper, read off Lewis, Gilliland and Bauer's particles, put u_e 15 to 45 % above u_mf. This page works out what that costs equation (3): 31 % too much bubble gas at 2 u_mf for the mean estimate, if the dense-phase flow is constant."
# categories: [sec:E, struct:S7, tier:T0, data:tier2, phase:gas-solid]
# date: 2026-08-07
# ---
#
# # Two-phase theory of fluidisation: what it costs to start the bubbles at minimum fluidisation
#
# **Catalog ID:** `E1.1` · **Structures:** `S7` · **Tier:** T0
#
# **If the dense phase keeps a constant flow, Toomey and Johnstone's equation (3),
# $(u_f-u_{mf})A = V_g$, gives the bubbles 31 % too much gas at twice the minimum
# fluidisation velocity, by the mean of the paper's own four estimates of where bubbling
# starts.** Here $u_f$ is the superficial gas velocity, $u_{mf}$ its value at minimum
# fluidisation, $A$ the bed area and $V_g$ the gas flow in the bubbles. Their two-phase
# theory of 1952 says that a bed stays one phase up to a critical velocity $u_e$ and that
# all gas beyond it passes as bubbles; equation (3) puts $u_{mf}$ in the place of $u_e$,
# while the four estimates put $u_e$ 15 to 45 % above $u_{mf}$. On the same assumption the
# excess at $10u_{mf}$ is under 3 % for the mean ratio and 5 % for the lowest one, but the paper reports no measured bubble flow,
# so nothing here tests that assumption. The estimates are extrapolated from pressure
# drops of Lewis, Gilliland and Bauer on four particle sizes of 155 to 569 µm; the authors' own beads do
# not reach low enough velocities, as the paper says.
#
# Many bubbling-bed models, `E2.1` among them, start from one line:
#
# $$(u_f - u_{mf})\,A \;=\; V_g \qquad \text{(their equation 3)}$$
#
# *all* the gas beyond what minimum fluidisation needs leaves as bubbles. Kunii and
# Levenspiel's $\delta = (u_0-u_{mf})/u_b$, reproduced on the published
# [`E2.1`](../E2.1-kunii-levenspiel-bubbling-bed/) page, is that line divided by a
# bubble velocity, and `E2.1` **assumes** it: nothing on that page is compared with
# a measurement, and it says so.
#
# **The paper itself keeps two velocities apart.** Its postulate (p. 222) is that the
# bed stays single-phase up to a critical condition, reached at the velocity $u_e$, and
# that all gas beyond it passes as bubbles. Equation (3) puts $u_{mf}$ in the place of
# $u_e$. The printed ratios $u_{mf}/u_e =$ 0.85, 0.69, 0.83, 0.87 put $u_e$ 15 to 45 %
# above $u_{mf}$, so equation (3) assigns $(u_e-u_{mf})A$ too much gas to the bubbles.
#
# **Whose particles these are.** The four ratios are printed by Toomey and Johnstone,
# but they are read off **Lewis, Gilliland and Bauer's** four particle sizes, not off
# the five bead sizes tabulated in this paper. The authors say so in the sentence
# before them: only Lewis, Gilliland and Bauer's data *"extend to low enough
# velocities to obtain an accurate indication of the point of intersection"*. Their
# Figure 3 labels seven curves and separates them in its own legend, three
# *"AUTHORS' DATA"*, at $D_p = 0.0148''$, $0.00861''$ and $0.00418''$, and four
# *"DATA OF LEWIS, GILLILAND AND BAUER"*, at $0.0224''$, $0.0178''$, $0.0112''$ and
# $0.0061''$. Four of their curves, four printed ratios. So this page is a statement
# about **equation (3)**, not about this apparatus. Section 4 shows what the authors'
# own beads give, and why they do not test the ratio.
#
# **What the straight lines show.** The paper takes the good fit of the straight lines of
# Figure 3 as support for a dense-phase flow that does not depend on $u_f$ (p. 225). The
# lines are consistent with that, but they would be equally straight if the dense phase
# took a fixed share of the extra gas (section 4).
#
# The authors also name an effect that they do not compute: their beds drop a tenth of
# an atmosphere, so **$u_f$ itself is not a single number**. The excess velocity in
# equation (3) varies by about a quarter across the bed in the run computed here, at
# $1.66u_{mf}$ (a fifth, at $1.96u_{mf}$, if the air is at room temperature rather than
# the 200 °F the paper states), and by more at lower velocities. That part is a pymrm solve.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "main"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "E1.1-two-phase-theory"  # equals the page directory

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
import pandas as pd
import matplotlib.pyplot as plt
from pymrm.checks import find_roots, observed_orders
from gallery_utils import Claims, cite_data, load_claims, load_data, load_meta
from model import PATM, CompressibleBed, mu_air, rho_air

plt.rcParams.update({"figure.dpi": 120, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.autolayout": True})
claims = Claims(PAGE.split("-")[0])
BREAK = []   # (injected defect, claim, clean value, broken value, caught)


def brk(row, metric, broken):
    """One injected defect: ``broken`` is what claim ``metric`` becomes with it.

    ``broken`` may be a zero-argument callable; a solve that fails under the
    defect is recorded as nan (caught) with the reason in the row label."""
    if callable(broken):
        try:
            broken = broken()
        except Exception as exc:                       # noqa: BLE001
            row, broken = f"{row} [solve fails: {type(exc).__name__}]", np.nan
    caught = claims.breaks(row, metric, broken)
    BREAK.append((row, metric, claims[metric], broken, caught))
    return caught


# %% [markdown]
# ## Background
#
# A fluidised bed blown harder than $u_{mf}$ does not stay uniform. It splits into
# a dense, particle-rich *continuous* phase and gas voids, Toomey and Johnstone's
# *discontinuous* phase, everyone else's bubbles. The question the whole subject
# turns on is **how the gas divides between them**.
#
# The two-phase theory answers it with an accounting identity: the continuous phase
# keeps the flow it carries when bubbling starts, and every cubic foot per second
# above that goes into bubbles. With $u_{mf}$ for that flow, as in equation (3), it
# needs nothing measured except $u_{mf}$: no bubble size, no exchange coefficient, no
# interstitial velocity. It is the reason a bubbling-bed reactor model can be written
# on one page.
#
# Later work found less gas in the bubbles than this. Sit and Grace (1981, p. 334)
# call it a *"common observation that bubbles carry less gas through a freely
# bubbling fluidized bed than is predicted"* by the two-phase theory, and a *visible
# bubble flow factor* $Y<1$ in front of equation (3) expresses it. The 1952 paper
# contains a reason for $Y<1$ in its own text, four columns after the equation: the
# bubbles start above $u_{mf}$.
#
# **How this page is sourced.** Toomey and Johnstone (1952) predates DOIs; there is
# no DOI for it and none was invented. The reprint route was tried and *failed*,
# Kunii and Levenspiel (1968) state the relation as their equations 2 and 3 but
# never name it "two-phase theory", never attribute it to Toomey and Johnstone
# (their whole Literature Cited list was read), and never test it; Froment, De
# Wilde and Bischoff's third edition does not contain the string "Toomey" at all.
# So this page is built from the original, read off 400 dpi renders. **The PDF has
# no text layer whatsoever**, `pdftotext` returns one byte per page, so every
# digit here came off a picture of the printed page and every questionable one is
# flagged in the dataset sidecars.

# %% [markdown]
# ## The published model
#
# The paper's argument runs in three moves. All three are on journal page 223.
#
# **1. An empirical expansion law, borrowed.** Lewis, Gilliland and Bauer's
# correlation for how far a bed swells above its incipient height:
#
# $$1 - \frac{L_{mf}}{L_f} \;=\; \frac{0.065}{D_p^{0.5}}\,(u_f - u_{mf})
# \qquad (1)$$
#
# with $D_p$ in feet and velocities in ft/s, so the constant 0.065 carries
# $\mathrm{s\,ft^{-1/2}}$. The left-hand side is the fraction of the expanded bed
# that is void space *added by fluidisation*, the bubble fraction $\delta$.
#
# **2. The bubble flow.** Rewriting (1) with $V_b$, the volume of discontinuous
# phase held in the bed at any instant,
#
# $$\frac{V_b}{A L_f} = \frac{0.065}{D_p^{0.5}}(u_f - u_{mf}) \qquad (2)$$
#
# and then using
#
# $$(u_f - u_{mf})\,A = V_g \qquad (3)$$
#
# where $V_g$ is the volume of discontinuous phase *flowing* per unit time. **(3)
# is the two-phase theory with $u_e = u_{mf}$.** The postulate itself, on p. 222, is
# wider: *"the single-phase fluidization remains stable until a critical condition is
# reached, and then the system has the remarkable property of having all of the
# additional gas flow pass through the bed in the form of a discontinuous phase."*
# The energy argument below uses that form, $V_g = V - V_e$, and the Notation
# (p. 226) defines $u_e$ separately from $u_{mf}$.
#
# **3. What (1) and (3) together imply.** Dividing,
#
# $$t_d \;=\; \frac{V_b}{V_g} \;=\; \frac{0.065\,L_f}{D_p^{0.5}} \qquad (4)$$
#
# so the residence time of a bubble depends only on bed height and particle size,
# and the bubble velocity $L_f/t_d = D_p^{0.5}/0.065$ depends on **nothing but the
# particle diameter**, not on gas velocity, not on bubble size.
#
# The rest of the paper is a separate energy argument that ends in
#
# $$\Delta P_{ke} = (K D_p^{0.5} - k)(\rho_m-\rho_g) L_f \ln\frac{V}{V_e}
# \qquad (10)$$
#
# $$\ln\frac{V}{V_e} = \frac{1}{(K D_p^{0.5}-k)}\,\frac{\Delta P_{ke}}{\Delta P_{mf}}
# \qquad (11)$$
#
# for the pressure drop **in excess of the bed weight**, $\Delta P_{ke}$, which
# they attribute to kinetic-energy loss in particle collisions. Equation (11) is
# what makes this page possible: $V_e$ is the gas flow at which the discontinuous
# phase first appears, and it is obtained as the **intercept** of straight lines
# fitted to $\Delta P_{ke}/\Delta P_{mf}$ against $\ln G$. If (3) is right, that
# intercept must land on $u_{mf}$.
#
# The authors report where it actually lands, for **Lewis, Gilliland and Bauer's**
# particles, which is what the preceding sentence restricts it to:
#
# > *"Only the data of Lewis, Gilliland and Bauer (12) extend to low enough
# > velocities to obtain an accurate indication of the point of intersection. …
# > For the four particle diameters, the ratio $u_{mf}/u_e$ is 0.85, 0.69, 0.83,
# > 0.87."*
#
# and conclude that the critical velocity lies a little above incipient fluidisation:
#
# > *"Thus, only a slight increase in gas velocity over that at incipient
# > fluidization is needed to reach the critical condition where the discontinuous
# > phase forms."*
#
# This page works out what that increase does to equation (3), in which it is left out.

# %% [markdown]
# ## Parameters and assumptions
#
# Everything the page needs is either printed by the paper or is a unit
# conversion. Four things are assumptions and are named here so they can be
# argued with:
#
# 1. **Air temperature 200 °F.** The paper states that the fluidising medium was
#    *"filtered air, delivered to the system at about 200 °F. and one per cent
#    relative humidity"*. Gas viscosity enters only through the conversion from
#    the printed mass velocities $G$ to velocity ratios $u_f/u_{mf}$, and that
#    ratio turns out to depend on $\mu$ **alone** (below). The ratios $u_f/u_{mf}$ of
#    the lowest runs and the results of section 6 are therefore also given at 70 °F.
#    Section 7 uses 200 °F only; its largest ratio, 11.8, would be 10.5 at 70 °F.
# 2. **The five printed Reynolds numbers belong to bead sizes 5, 4, 3, 2, 1.** The
#    paper prints them as a bare ascending list with no labels. Ascending $Re$ with
#    ascending $D_p$ is the only sensible reading, and the bead numbering runs
#    largest-first. This is recorded as an inference in the dataset.
# 3. **The bed exhausts to atmosphere**, $P_{top} = 101\,325$ Pa. The gas leaves
#    through a cyclone (p. 220), so this is the natural datum; the page reports how
#    much the pymrm results move if it is 10 % higher, and a break row raises it
#    tenfold.
# 4. **Minimum-fluidisation velocity is pressure-independent.** In the viscous
#    regime $u_{mf}$ depends on $\mu$ and not on $\rho_g$, and the paper's own
#    $Re_{mf}$ run from 0.014 to 12.2, so all but the coarsest bead is deeply
#    viscous. Assumed constant with height in the compressible solve.
#
# The conversions: 1 in. = 0.0254 m; 1 in. H₂O = $1000 \times 9.80665 \times
# 0.0254$ Pa = 249.089 Pa (= 5.2023 lbf/ft², the classical engineering value);
# 1 lb/ft³ = 16.0185 kg/m³; 1 lb/(hr)(ft²) = $1.35623\times10^{-3}$ kg/(m² s).

# %%
# ---- unit conversions, all printed so nothing is retyped (mu_air, rho_air in model.py)
IN, FT       = 0.0254, 0.3048
INH2O        = 1000.0 * 9.80665 * 0.0254          # Pa per inch of water
LBF_FT2      = 47.880259                          # Pa per lbf/ft2
LB_FT3       = 16.0185                            # kg/m3 per lb/ft3
G_SI         = 0.45359237 / (3600 * 0.09290304)   # kg/(m2 s) per lb/(hr ft2)
G_ACC        = 9.80665                            # m/s2

T_PAPER, T_ROOM = 366.483, 294.261   # 200 F and 70 F
print(f"1 in.H2O = {INH2O:.3f} Pa = {INH2O / LBF_FT2:.4f} lbf/ft^2")
print(f"1 lb/(hr ft2) = {G_SI:.5e} kg/(m2 s);  P_top = {PATM:.0f} Pa")
print(f"mu_air(200 F) = {mu_air(T_PAPER):.4e} Pa s   rho_air(200 F) = {rho_air(T_PAPER):.5f} kg/m3")
print(f"mu_air( 70 F) = {mu_air(T_ROOM):.4e} Pa s   rho_air( 70 F) = {rho_air(T_ROOM):.5f} kg/m3")

# %% [markdown]
# ## The data
#
# Four files, all transcribed from 400 dpi renders of a scan with **no text
# layer at all**.
#
# | file | what it is |
# | --- | --- |
# | `..._table1_beads.csv` | Table 1, the five Scotchlite glass bead sizes, 5 rows |
# | `..._table2_pressure_losses.csv` | Table 2, 41 runs: mass velocity, $\Delta P_{mf}$, $L_{mf}$, $\Delta P_{ke}/\Delta P_{mf}$ |
# | `..._table3_wall_velocities.csv` | Table 3, 13 runs of particle velocity at the wall from 16-mm Fastax film, and $\Delta P_{ke}/L$ |
# | `..._printed_results.csv` | the scalars printed in the running text: the five $Re_{mf}$, the four $u_{mf}/u_e$, the 0.065 of eq. (1), the column geometry |
#
# **This page loads no other page's dataset**, so the cross-page reading rule does
# not bite. It does *cite* `E2.1`'s findings in prose (the split reproduced there
# against Kunii and Levenspiel's Appendix C, read from its claims below, and that page's own
# statement that nothing on it is compared with a measurement), and `E1.2` for
# single-bubble hydrodynamics, which this page deliberately stays out of.
#
# **Legibility is the binding constraint on Table 2's last column.** The ratio
# $\Delta P_{ke}/\Delta P_{mf}$ is set in a small typewriter face on microfilm and
# several cells are over-struck. Seventeen of its forty-one cells are **empty** in the CSV:
# eleven have no printed value and six are blotted. The blotted ones are not guessed, the playbook's rule, and the honest one, because no arithmetic
# constraint in the paper pins an individual cell of that column. The columns that
# *are* pinned are $\Delta P_{mf}$ and $L_{mf}$: their ratio must be the same for
# every run on one bead size, and that identity decides four otherwise ambiguous
# digits (recorded in the sidecar). The identity is the page's first result, so it
# is stated before it is used.

# %%
t1 = load_data("toomey_johnstone_1952_table1_beads.csv", page=PAGE)
t2 = load_data("toomey_johnstone_1952_table2_pressure_losses.csv", page=PAGE)
t3 = load_data("toomey_johnstone_1952_table3_wall_velocities.csv", page=PAGE)
pr = load_data("toomey_johnstone_1952_printed_results.csv", page=PAGE)
PRINTED = dict(zip(pr.symbol, pr.value))

print(cite_data(load_meta("toomey_johnstone_1952_table2_pressure_losses.csv", page=PAGE)))
print()
print(t1.drop(columns=["flags"]).to_string(index=False))
print(f"\nTable 2: {len(t2)} runs, {int(t2.dPke_over_dPmf.notna().sum())} with a legible ratio")
print(f"Table 3: {len(t3)} runs")
print(f"printed scalars: {len(pr)}")
E21 = load_claims("E2.1-kunii-levenspiel-bubbling-bed")
print(f"E2.1 (cited, not loaded as data): worst deviation of its split against Kunii and "
      f"Levenspiel's Appendix C = {E21['appendixC_max_dev']:.2%}")


# %%
# Table 1 is self-checking: the inch and micron columns are the same measurement.
def unit_dev(dp_in=None):
    """Worst relative gap between Table 1's inch and micron diameter columns."""
    d_in = t1.dp_in.to_numpy() if dp_in is None else np.asarray(dp_in, dtype=float)
    return float(np.abs(d_in * IN * 1e6 / t1.dp_micron.to_numpy() - 1).max())


t1["dp_micron_from_in"] = t1.dp_in * IN * 1e6
t1["unit_dev"] = t1.dp_micron_from_in / t1.dp_micron - 1
UNIT_DEV = unit_dev()
print(t1[["bead_no", "dp_in", "dp_micron", "dp_micron_from_in", "unit_dev"]].to_string(index=False))
print(f"\nworst inch<->micron inconsistency in Table 1: {UNIT_DEV:.4%}  "
      f"(rounding of the printed micron column is {0.5 / t1.dp_micron.min():.2%} at the smallest bead)")
claims.value("table1_unit_consistency", UNIT_DEV,
             note="one measurement in two units: detects an inconsistent pair, not a wrong diameter")
_d = t1.dp_in.to_numpy().copy(); _d[-1] = 0.00225
brk(f"Table 1 inch diameter of bead 5 read {_d[-1]} for {t1.dp_in.iloc[-1]}",
    "table1_unit_consistency", unit_dev(_d))

# %% [markdown]
# ## PyMRM implementation
#
# Most of this page is arithmetic on printed tables and is computed as such. One part
# is a one-dimensional transport problem: the expansion of the gas through the bed,
# which the authors name and do not compute.
#
# They write, after naming the rotation of particles by the wall effect as a first
# reason why equation (11) cannot be exactly straight:
#
# > *"Furthermore, there must be an expansion of the gas as the pressure changes
# > through the bed. Both of these effects would cause the data in Figure 3 to
# > show a slight curvature near the abscissa."*
#
# Their deepest bed, bead 1 at $L_{mf} = 25.0$ in., carries
# $\Delta P_{mf} = 44.3$ in. H₂O against one atmosphere, and the reference run used
# below carries 40.7 in. over 24.6 in. of bed, so the gas expands by about 10 %
# between distributor and surface, and $u_f$, the single number equation (3) is
# written in terms of, is 10 % larger at the top than at the bottom.
#
# **The model.** Take $s$ downward from the bed surface. Isothermal ideal gas,
# fixed mass flux, so $u(P) = u_{top} P_{top}/P$. The local pressure gradient is
# the local bed weight per unit volume, reduced by the bubble fraction:
#
# $$\frac{\mathrm{d}P}{\mathrm{d}s} = \bigl(1 - \delta(P)\bigr)\, w_{mf},
# \qquad w_{mf} = \frac{\Delta P_{mf}}{L_{mf}},
# \qquad \delta(P) = \max\!\left[0,\; a\,\bigl(u(P) - u_e\bigr)\right]$$
#
# with $a = 0.065/D_p^{0.5}$ from equation (1), and $u_e$ the dense-phase velocity,
# $u_{mf}$ in equation (3), $u_{mf}/0.81$ at the mean printed ratio, which is
# assumed here for bead 3. The bed surface sits where the solids inventory is used up,
# $\int_0^{L_f}(1-\delta)\,\mathrm{d}s = L_{mf}$, and $L_f$ is an unknown.
#
# **Why this needs a solver.** $\delta$ depends on $P$, $P$ depends on $\delta$
# through the weight, and the domain length is itself unknown. The `max` makes it
# genuinely piecewise: below a certain depth the gas is compressed enough that
# $u < u_e$ and the bed does not bubble at all.
#
# **Discretisation** (`model.py`, `CompressibleBed`). A cell-centred finite-volume
# grid on $\zeta = s/L_f$, with the pressure scaled to $p = P/P_{top}$ so that the
# unknowns are of order one and `newton`'s step test is relative.
# `construct_convflux_upwind` with $v = +1$ turns $\mathrm{d}P/\mathrm{d}s$ into a
# flux difference, `construct_div` with `nu=0` (a plane column) takes the
# divergence, and the weight $L_f w_{mf}(1-\delta)/P_{top}$ is the source, with its
# Jacobian from `NumJac((n, 1))` (one field: `(n, 1)`, never a bare `(n,)`). The
# operators are assembled once, in `_build_operators`. Boundary conditions, outward
# normal: at the surface $\zeta = 0$ a Dirichlet value $p = 1$ (`a = 0, b = 1,
# d = 1`); at the distributor $\zeta = 1$ `{"outflow": True}`, the face carries the
# adjacent cell value, which is what first-order upwind with $v > 0$ transports
# there. The distributor pressure is read from that face with
# `compute_boundary_values`, never from a cell centre. `newton` raises when it
# does not converge.
#
# **The bed height.** $L_f$ is the root of the inventory residual
# $L_f(1 - \bar\delta) - L_{mf}$. Its physical range is known before solving:
# $\delta \ge 0$ gives $L_f \ge L_{mf}$, and $\delta$ is largest at the surface
# pressure, so $L_f \le L_{mf}/(1 - \delta_{top})$. `pymrm.checks.find_roots` scans
# that range (widened by 0.1 % at both ends) and the page raises unless it finds
# exactly one sign change. Summing the upwind equations over the cells gives
# $P_{bottom} - P_{top} = w_{mf} L_f (1-\bar\delta)$, so at the root the
# distributor face pressure is $P_{top} + w_{mf} L_{mf}$, the exact value of the
# continuous problem; the Validation section measures it.
#
# **Two validation routes.** The equation separates: where the bed bubbles,
# $\mathrm{d}P/\mathrm{d}s = w_{mf}(b - c/P)$ with $b = 1 + a u_e$ and
# $c = a u_{top} P_{top}$, which integrates to
# $\bigl[P + (c/b)\ln(bP - c)\bigr]/b = w_{mf} s + \text{const}$, with a linear
# branch below the switch pressure $P_s = u_{top}P_{top}/u_e$. Evaluating it at
# $P = P_{top} + w_{mf} L_{mf}$ gives $L_f$ in closed form. An adaptive Runge-Kutta
# integration (`solve_ivp`, rtol 1e-12) from the surface with a terminal event at
# the same end pressure gives it a second time. These two routes share the end
# condition and the bed parameters, and the Runge-Kutta route calls the same
# $\delta(P)$ as the finite-volume solve; they share no discretisation, grid,
# Jacobian or root finder with it.

# %%
# The model class lives in model.py; its operators are assembled once in
# CompressibleBed._build_operators.
print(CompressibleBed.__doc__.split("\n\n")[0])

# %% [markdown]
# ## Results
#
# ### 1. The bed weight: Tables 1 and 2 are consistent
#
# The printed Discussion at the end of the paper contains this exchange:
#
# > **Max Leva:** *"Is it correct that your $\Delta P_{ke}$ constitutes an increase
# > in pressure drop over values one would calculate from the weight of the bed?"*
# >
# > **R. D. Toomey:** *"Yes. The pressure drop at the beginning of fluidization has
# > been both calculated and measured and the results checked very closely."*
#
# The claim cannot be tested from the tables with certainty.
# $\Delta P_{mf}/L_{mf}$ from Table 2 agrees with $(1-\epsilon)(\rho_s-\rho_g)g$ from
# Table 1 (maximum void fraction of the fixed bed) to the rounding of the printed
# digits. The paper gives 2 % as the average agreement of duplicate pressure drops
# (p. 220), so agreement this close suggests that the column is the calculated bed
# weight. The check shows that the two tables are consistent and that the digits are
# read correctly.

# %%
rho_g_paper = rho_air(T_PAPER)          # negligible against 170 lb/ft3, kept anyway


def bed_weight_table(eps=None, rho_s=None, inh2o=INH2O):
    """Table 2's dP_mf/L_mf against Table 1's (1-eps)(rho_s-rho_g)g, per bead.

    ``eps`` and ``rho_s`` override Table 1 entries ({bead: value}); ``inh2o`` is
    the in.H2O to Pa conversion."""
    rows = []
    for b, g in t2.groupby("bead_no"):
        r1 = t1[t1.bead_no == b].iloc[0]
        e = (eps or {}).get(b, r1.eps_max_fixed_bed)
        rs = (rho_s or {}).get(b, r1.rho_s_lb_ft3)
        w_meas = (g.dPmf_inH2O * inh2o / (g.Lmf_in * IN)).to_numpy()        # Pa/m, Table 2
        w_t1 = (1 - e) * (rs * LB_FT3 - rho_g_paper) * G_ACC
        rows.append(dict(bead=int(b), runs=len(g), w_table2_mean=w_meas.mean(),
                         w_table2_spread=np.ptp(w_meas) / w_meas.mean(), w_table1=w_t1,
                         dev_mean=w_meas.mean() / w_t1 - 1,
                         dev_worst_row=np.abs(w_meas / w_t1 - 1).max(),
                         eps_from_table2=1 - w_meas.mean() / ((rs * LB_FT3 - rho_g_paper) * G_ACC)))
    return pd.DataFrame(rows)


def bed_weight_metrics(**kw):
    """(worst single run, worst bead mean, bead 3's recovered voidage); bead 3 is
    excluded from the test because its voidage comes from this identity."""
    t = bed_weight_table(**kw)
    test = t[t.bead != 3]
    return (float(test.dev_worst_row.abs().max()), float(test.dev_mean.abs().max()),
            float(t[t.bead == 3].eps_from_table2.iloc[0]))


bw = bed_weight_table()
bw_test = bw[bw.bead != 3]
BW_WORST_ROW, BW_WORST_MEAN, EPS3_RECOVERED = bed_weight_metrics()
BW_TEST_ROWS = int(bw_test.runs.sum())

print(bw.to_string(index=False, float_format=lambda v: f"{v:11.5f}"))
print(f"\nTEST (beads 1, 2, 4, 5: {BW_TEST_ROWS} runs, printed voidages):")
print(f"  worst single run   : {BW_WORST_ROW:.3%}")
print(f"  worst bead mean    : {BW_WORST_MEAN:.3%}")
print(f"  within-bead spread : {bw_test.w_table2_spread.max():.3%}   "
      f"(run-to-run scatter of the same quantity inside one bead size)")
print(f"\nOUTPUT (bead 3, printed void fraction illegible):")
print(f"  epsilon recovered from Table 2 = {EPS3_RECOVERED:.5f}  -> the stored digit is "
      f"{t1[t1.bead_no == 3].eps_max_fixed_bed.iloc[0]:.3f}")
BW3_MEAN_DEV = float(abs(bw[bw.bead == 3].dev_mean.iloc[0]))
print(f"  bead 3 against the ROUNDED stored value: mean deviation {BW3_MEAN_DEV:.3%}, "
      f"which is the rounding of {EPS3_RECOVERED:.5f} to three figures and nothing else")

# --- where the residual actually comes from: the rounding budget of each input.
# Half a unit in the last printed place of every quantity that enters.
bud = []
for b, g in t2.groupby("bead_no"):
    r1 = t1[t1.bead_no == b].iloc[0]
    bud.append(dict(bead=int(b),
                    eps_budget=0.0005 / (1 - r1.eps_max_fixed_bed),
                    rho_s_budget=0.5 / r1.rho_s_lb_ft3,
                    table2_budget_min=float((0.05 / g.dPmf_inH2O + 0.05 / g.Lmf_in).min()),
                    table2_budget_max=float((0.05 / g.dPmf_inH2O + 0.05 / g.Lmf_in).max())))
bud = pd.DataFrame(bud)
print("\nrounding budget of each input (half a unit in the last printed place):")
print(bud.to_string(index=False, float_format=lambda v: f"{v:11.5f}"))
_wr = t2[t2.bead_no != 3].merge(bw[["bead", "w_table1"]], left_on="bead_no", right_on="bead")
_wr["dev"] = np.abs(_wr.dPmf_inH2O * INH2O / (_wr.Lmf_in * IN) / _wr.w_table1 - 1)
_w = _wr.loc[_wr.dev.idxmax()]
BW_WORST_BUDGET = float(0.05 / _w.dPmf_inH2O + 0.05 / _w.Lmf_in)
print(f"worst row is bead {int(_w.bead_no)} at G = {_w.G_lb_hr_ft2:.0f} "
      f"({_w.dPmf_inH2O} in.H2O / {_w.Lmf_in} in.): deviation {_w.dev:.4%} against a "
      f"Table-2 rounding floor of {BW_WORST_BUDGET:.4%} for that row alone")

# Is Table 2's dP_mf a measured column? Its scatter within a bead size, against the
# scatter that rounding the printed digits gives on its own.
def within_bead_rms(table2=t2, half_unit=0.05):
    """(rms scatter of dP_mf/L_mf about its bead mean, the rms expected from
    rounding both columns to +/- ``half_unit``), over the distinct (dP_mf, L_mf)
    pairs of the bead sizes that have more than one."""
    d = table2[["bead_no", "dPmf_inH2O", "Lmf_in"]].drop_duplicates()
    m = d.groupby("bead_no").bead_no.transform("size")
    d, m = d[m > 1], m[m > 1]
    q = d.dPmf_inH2O / d.Lmf_in
    dev = q / q.groupby(d.bead_no).transform("mean") - 1
    var = ((half_unit / d.dPmf_inH2O) ** 2 + (half_unit / d.Lmf_in) ** 2) / 3 * (1 - 1 / m)
    return float(np.sqrt((dev ** 2).mean())), float(np.sqrt(var.mean()))


BW_RMS, BW_ROUNDING_RMS = within_bead_rms()


def worst_over_rounding(eps=None):
    """Largest deviation of a run from Table 1's bed weight, as a fraction of the
    half units of all four printed inputs added up (beads 1, 2, 4, 5)."""
    tb = bed_weight_table(eps=eps).set_index("bead")
    q = 0.0
    for r in t2[t2.bead_no != 3].itertuples():
        r1 = t1[t1.bead_no == r.bead_no].iloc[0]
        budget = (0.05 / r.dPmf_inH2O + 0.05 / r.Lmf_in + 0.0005 / (1 - r1.eps_max_fixed_bed)
                  + 0.5 / r1.rho_s_lb_ft3)
        dev = abs(r.dPmf_inH2O * INH2O / (r.Lmf_in * IN) / tb.w_table1[r.bead_no] - 1)
        q = max(q, dev / budget)
    return float(q)


BW_OVER_ROUNDING = worst_over_rounding()
print(f"\nrms scatter of dP_mf/L_mf within a bead size: {BW_RMS:.3%}; rounding of the printed "
      f"digits alone gives {BW_ROUNDING_RMS:.3%}")
print(f"worst run against Table 1's bed weight: {BW_OVER_ROUNDING:.2f} of the rounding of all "
      f"four printed inputs")

# The arithmetic pin of the dataset sidecar: bead 3 at G = 988 has L_mf = 13.0, not 13.8.
_pin = t2[(t2.bead_no == 3) & (t2.G_lb_hr_ft2 == 988)].iloc[0]
_w3 = bw[bw.bead == 3].iloc[0]
_others = t2[(t2.bead_no == 3) & (t2.G_lb_hr_ft2 != 988)]
_w3_others = (_others.dPmf_inH2O * INH2O / (_others.Lmf_in * IN))
PIN_13p8 = float(abs(_pin.dPmf_inH2O * INH2O / (13.8 * IN) / _w3_others.mean() - 1))
PIN_OTHERS = float(np.abs(_w3_others / _w3_others.mean() - 1).max())
print(f"\narithmetic pin, bead 3 at G = 988: L_mf read {_pin.Lmf_in} puts dP_mf/L_mf "
      f"{abs(_pin.dPmf_inH2O * INH2O / (_pin.Lmf_in * IN) / _w3_others.mean() - 1):.2%} off the "
      f"other {len(_others)} bead-3 runs; 13.8 would put it {PIN_13p8:.1%} off, against a "
      f"worst {PIN_OTHERS:.2%} among those runs")

claims.value("bedweight_worst_row", BW_WORST_ROW)
claims.value("bedweight_worst_bead_mean", BW_WORST_MEAN)
claims.value("eps3_recovered", EPS3_RECOVERED)
claims.value("bedweight_within_bead_rms", BW_RMS)
claims.value("bedweight_rounding_rms", BW_ROUNDING_RMS)
claims.value("bedweight_worst_over_rounding", BW_OVER_ROUNDING)
_t2w = t2.copy(); _t2w.loc[_pin.name, "Lmf_in"] = 13.8
brk("L_mf of bead 3 at G = 988 read 13.8 for 13.0", "bedweight_within_bead_rms",
    within_bead_rms(_t2w)[0])
brk("Table 2 taken as printed to 0.2 instead of 0.1", "bedweight_rounding_rms",
    within_bead_rms(half_unit=0.1)[1])
brk(f"Table 1 eps of bead 2: {t1[t1.bead_no == 2].eps_max_fixed_bed.iloc[0]} -> 0.38",
    "bedweight_worst_over_rounding", worst_over_rounding(eps={2: 0.380}))
claims.value("bead3_pin_13p8_dev", PIN_13p8)
claims.value("bead3_others_worst_dev", PIN_OTHERS)
for _lab, _kw in [
        (f"Table 1 eps of bead 2: {t1[t1.bead_no == 2].eps_max_fixed_bed.iloc[0]} -> 0.38",
         dict(eps={2: 0.380})),
        (f"Table 1 rho_s of bead 4: {t1[t1.bead_no == 4].rho_s_lb_ft3.iloc[0]} -> 160 lb/ft3",
         dict(rho_s={4: 160.0})),
        (f"in.H2O taken as 5.0 lbf/ft2 instead of {INH2O / LBF_FT2:.4f}",
         dict(inh2o=5.0 * LBF_FT2))]:
    _m = bed_weight_metrics(**_kw)
    brk(_lab, "bedweight_worst_row", _m[0])
    brk(_lab, "bedweight_worst_bead_mean", _m[1])
brk(f"Table 1 rho_s of bead 3: {t1[t1.bead_no == 3].rho_s_lb_ft3.iloc[0]} -> 170 lb/ft3",
    "eps3_recovered", bed_weight_metrics(rho_s={3: 170.0})[2])
brk(f"L_mf of bead 3 at G = 988 taken as {_pin.Lmf_in} instead of 13.8 in the pin",
    "bead3_pin_13p8_dev",
    abs(_pin.dPmf_inH2O * INH2O / (13.0 * IN) / _w3_others.mean() - 1))
_o = _others.iloc[0]
_wo = _w3_others.copy(); _wo.iloc[0] = _o.dPmf_inH2O * INH2O / (_o.Lmf_in * 1.1 * IN)
brk(f"L_mf of bead 3 at G = {_o.G_lb_hr_ft2:.0f} read {_o.Lmf_in * 1.1:.1f} for {_o.Lmf_in}",
    "bead3_others_worst_dev", float(np.abs(_wo / _wo.mean() - 1).max()))

# %% [markdown]
# The two tables agree **within half a percent, over four bead sizes and twenty-five
# runs**. The rounding budget printed above says where that residual comes from: half
# a unit in the last place of $\epsilon$ buys under a tenth of a percent, $\rho_s$
# about three tenths, and Table 2's own last digits three tenths to nine tenths
# depending on the run. No run is further off than the rounding of its four printed
# inputs allows, and the scatter of $\Delta P_{mf}/L_{mf}$ within a bead size is the
# scatter that rounding alone gives, ten times below the 2 % between duplicate
# pressure drops. A column of measured pressure drops would scatter more, so the
# column is probably the calculated bed weight; the paper itself says on p. 224 that
# $\Delta P_{mf}$ *"equals the weight of the bed per unit area"*. The agreement is
# therefore a check on the tables and on the reading of the digits, not a measured
# confirmation of the bed weight. It is also the tool that decided four ambiguous
# digits of Table 2:
# each of them is the only reading that keeps $\Delta P_{mf}/L_{mf}$ on its bead's
# constant. The one place the identity is *used* rather than tested is bead 3,
# whose printed void fraction has an illegible middle digit; the identity returns
# it, and bead 3 is therefore excluded from the numbers above.
#
# ### 2. Table 3's derived column, recomputed, and a printed constant that is wrong
#
# Table 3 prints particle velocities $u_p$ from 16-mm Fastax film **and** the
# derived column $u_p/D_p^{0.5}$, the abscissa of the paper's Figure 5. The
# derived column can be recomputed from $u_p$ and Table 1's $D_p$.

# %%
dp_ft = dict(zip(t1.bead_no, t1.dp_in / 12.0))          # Table 1 diameters, feet


def table3_check(dp_in=None, up=None):
    """Table 3's u_p/D_p^0.5 recomputed from u_p and Table 1's D_p.

    ``dp_in`` overrides diameters ({bead: inch}); ``up`` overrides u_p cells
    ({(bead, G): ft/s}). Returns the per-row frame and the per-bead summary."""
    d = dict(dp_ft)
    d.update({b: v / 12.0 for b, v in (dp_in or {}).items()})
    t = t3.copy()
    for (b, G), v in (up or {}).items():
        t.loc[(t.bead_no == b) & (t.G_lb_hr_ft2 == G), "up_ft_s"] = v
    t["recomputed"] = t.up_ft_s / np.sqrt([d[b] for b in t.bead_no])
    t["rel_dev"] = t.recomputed / t.up_over_sqrt_dp_printed_ft05_s - 1
    t["dp_implied_in"] = 12.0 * (t.up_ft_s / t.up_over_sqrt_dp_printed_ft05_s) ** 2
    s = pd.DataFrame([dict(bead=int(b), rows=len(g), mean_dev=g.rel_dev.mean(),
                           spread=np.ptp(g.rel_dev), dp_printed=dp_ft[b] * 12,
                           dp_implied=g.dp_implied_in.mean())
                      for b, g in t.groupby("bead_no")])
    return t, s


def table3_metrics(**kw):
    """(worst deviation on beads 3 and 4, bead-2 offset, bead-2 spread, worst
    deviation on beads 3 and 4 without the two rows whose u_p last digit was set
    by the printed column)."""
    t, s = table3_check(**kw)
    b2 = s[s.bead == 2].iloc[0]
    pinned = ((t.bead_no == 4) & (t.G_lb_hr_ft2 == 103)) | ((t.bead_no == 3) & (t.G_lb_hr_ft2 == 272))
    return (float(t[t.bead_no != 2].rel_dev.abs().max()), float(b2.mean_dev), float(b2.spread),
            float(t[(t.bead_no != 2) & ~pinned].rel_dev.abs().max()))


t3c, summ = table3_check()
print(t3c[["bead_no", "G_lb_hr_ft2", "up_ft_s", "up_over_sqrt_dp_printed_ft05_s",
           "recomputed", "rel_dev", "dp_implied_in"]]
      .to_string(index=False, float_format=lambda v: f"{v:10.5f}"))
print("\n" + summ.to_string(index=False, float_format=lambda v: f"{v:10.5f}"))

T3_WORST_34, T3_B2_OFFSET, T3_B2_SPREAD, T3_WORST_34_NOPIN = table3_metrics()
T3_B2_DP_RATIO = float(summ[summ.bead == 2].dp_implied.iloc[0] / summ[summ.bead == 2].dp_printed.iloc[0])
print(f"\nbeads 3 and 4 : worst deviation {T3_WORST_34:.3%}  "
      f"({int((t3c.bead_no != 2).sum())} rows)")
print(f"bead 2        : offset {T3_B2_OFFSET:+.3%} on all four rows, "
      f"spread only {T3_B2_SPREAD:.4%}")
print(f"                implied D_p = {summ[summ.bead == 2].dp_implied.iloc[0]:.5f} in "
      f"against Table 1's {dp_ft[2] * 12:.5f} in  (x{T3_B2_DP_RATIO:.4f})")
print(f"                offset / spread = {abs(T3_B2_OFFSET) / T3_B2_SPREAD:.1f}: reading noise "
      f"cannot make a shift that many times larger than its own scatter")

# Apply the SAME criterion to beads 3 and 4 instead of stopping at bead 2.
print("\nthe same offset/spread criterion applied to every bead:")
for _, s in summ.iterrows():
    print(f"  bead {int(s.bead)}: offset {s.mean_dev:+.3%}  spread {s.spread:.3%}  "
          f"ratio {abs(s.mean_dev) / s.spread:5.1f}  implied D_p {s.dp_implied:.5f} in "
          f"vs printed {s.dp_printed:.5f} in  (x{s.dp_implied / s.dp_printed:.4f})")
T3_B4_OFFSET = float(summ[summ.bead == 4].mean_dev.iloc[0])
T3_B4_SPREAD = float(summ[summ.bead == 4].spread.iloc[0])
T3_B4_DP = float(summ[summ.bead == 4].dp_implied.iloc[0])
T3_B2_PRINTED_LOW = float(1.0 / (1.0 + T3_B2_OFFSET) - 1.0)
print(f"\nDIRECTION: the recomputation is HIGH by {T3_B2_OFFSET:+.3%}, i.e. the PRINTED "
      f"bead-2 column is LOW by {abs(T3_B2_PRINTED_LOW):.3%}")
print(f"  (a larger D_p in the divisor makes the printed value smaller, which is the "
      f"direction the explanation requires)")
print(f"bead 2 is {T3_B2_OFFSET / T3_B4_OFFSET:.1f}x worse than bead 4 in the offset, and "
      f"needs {(T3_B2_DP_RATIO - 1) / (T3_B4_DP / (dp_ft[4] * 12) - 1):.1f}x the "
      f"diameter error to explain it")

# Two cells of Table 3 were pinned by the column under test (bead 4 at G = 103,
# u_p last digit smudged; bead 3 at G = 272, u_p last digit struck out). Those two
# rows do not test the agreement. Report the metric without them.
print(f"\nbead 4 at G = 103 and bead 3 at G = 272 have a u_p last digit set by the printed "
      f"derived value, so those two rows do not test the agreement;\n  without them the worst "
      f"beads-3/4 row is {T3_WORST_34_NOPIN:.3%} against {T3_WORST_34:.3%} with them")

claims.value("table3_worst_dev_beads34", T3_WORST_34)
claims.value("table3_worst_dev_beads34_free", T3_WORST_34_NOPIN)
claims.value("table3_bead2_offset", abs(T3_B2_OFFSET))
claims.value("table3_bead2_spread", T3_B2_SPREAD)
claims.value("table3_bead4_offset", T3_B4_OFFSET)
claims.value("table3_bead2_dp_implied_in", float(summ[summ.bead == 2].dp_implied.iloc[0]), rtol=0.01,
             unit="in", note="mean over the four bead-2 rows")
_dp2 = round(float(summ[summ.bead == 2].dp_implied.iloc[0]), 4)
brk(f"Table 3 bead 2 D_p set to the implied {_dp2} in", "table3_bead2_offset",
    abs(table3_metrics(dp_in={2: _dp2})[1]))
for _f in (0.98, 1.02):
    brk(f"Table 3 bead 4 D_p {dp_ft[4] * 12} -> {dp_ft[4] * 12 * _f:.5f} in ({_f - 1:+.0%})",
        "table3_worst_dev_beads34", table3_metrics(dp_in={4: dp_ft[4] * 12 * _f})[0])
for _f in (0.98, 1.02):
    brk(f"Table 3 bead 4 D_p {dp_ft[4] * 12} -> {dp_ft[4] * 12 * _f:.5f} in ({_f - 1:+.0%}), pinned rows left out",
        "table3_worst_dev_beads34_free", table3_metrics(dp_in={4: dp_ft[4] * 12 * _f})[3])
_up = float(t3[(t3.bead_no == 2) & (t3.G_lb_hr_ft2 == 270)].up_ft_s.iloc[0])
brk(f"Table 3 u_p of bead 2 at G = 270 read {_up + 0.02:.2f} for {_up}", "table3_bead2_spread",
    table3_metrics(up={(2, 270): _up + 0.02})[2])
_pv = float(t3[(t3.bead_no == 2) & (t3.G_lb_hr_ft2 == 737)].up_over_sqrt_dp_printed_ft05_s.iloc[0])
_t3b = t3.copy()
_t3b.loc[(_t3b.bead_no == 2) & (_t3b.G_lb_hr_ft2 == 737), "up_over_sqrt_dp_printed_ft05_s"] = 68.3
brk(f"Table 3 printed u_p/D_p^0.5 of bead 2 at G = 737 read 68.3 for {_pv}", "table3_bead2_dp_implied_in",
    float((12.0 * (_t3b.up_ft_s / _t3b.up_over_sqrt_dp_printed_ft05_s) ** 2)[_t3b.bead_no == 2].mean()))
brk(f"Table 3 bead 4 D_p set to the implied {T3_B4_DP:.5f} in", "table3_bead4_offset",
    float(table3_check(dp_in={4: T3_B4_DP})[1].set_index("bead").mean_dev[4]))

# %% [markdown]
# **A printed defect, reported and not repaired.** Beads 3 and 4 recompute to
# within 0.79 % across nine rows. Two of those nine rows have a last digit of $u_p$
# that was set by the printed column, so they do not test the 0.79 %; the worst
# row without them is printed above. Bead size 2's four rows are *all* off by the
# same amount, and the peak-to-peak spread about that offset is forty-five times
# smaller than the offset itself. Reading noise cannot do that. A single wrong
# constant can: Table 3's $u_p/D_p^{0.5}$ column for bead size 2 was evaluated with
# $D_p = 0.0160$ in. where Table 1 prints 0.0148 in.
#
# **The direction.** The recomputation is *high* by the offset printed above, which
# is to say the **printed** column is *low*. That is the direction the explanation
# requires, a larger $D_p$ in the divisor makes the printed value smaller, and it
# is worth saying explicitly, because it is easy to state backwards and the sign is
# what identifies the defect as a wrong diameter rather than a wrong velocity.
#
# **Why the error is in Table 3 and not in Table 1.** Table 1 is internally
# consistent: its inch and micron columns agree to 0.71 %, above. That alone cannot
# exclude both Table-1 columns being wrong together, but Table 2 and the label on the
# authors' own curve in Figure 3 also print 0.0148 in. Repeated printings are not
# independent measurements, but only Table 3's arithmetic disagrees with them. Nothing
# is corrected here, the CSV stores what is printed.
#
# **Bead 4 carries a weaker version of the same signature, and this page says so
# rather than leaving it silent.** The per-bead table above applies the *same*
# criterion to all three beads instead of stopping at bead 2. Bead 3 has an
# offset/spread ratio well under one and is pure scatter. Bead 4 does not: its
# offset is several times its own spread, and it implies a diameter above the
# printed one, in the same direction as bead 2 and by a much smaller amount. So
# the honest reading is a **continuum**, not a clean two-way split, bead 2 is
# convicted at a size no reading noise reaches, bead 4 is a second and much weaker
# instance that the printed precision of the column ($u_p$ to two or three
# figures) cannot separate from a systematic rounding of the divisor. The break
# table below injects a $-2$ % diameter on bead 4 so that the reader can see what a
# wrong bead-4 constant would do to the metric that is supposed to catch it.
#
# ### 3. The exponent that cannot be reconciled
#
# Three statements in this paper are about the same power of $D_p$, and they do not
# fit together if the velocity of the first one is $u_e$.
#
# - **p. 225, in words:** *"There are several independent sources of evidence which
#   indicate that the velocity associated with the continuous phase is proportional
#   to the square root of the particle diameter."*, that is $u_e \sim D_p^{0.5}$
#   if this velocity is $u_e$. The sentence follows the argument of equations (12)
#   to (14). As evidence the paper then names equation (1), rearranged to the
#   velocity of the discontinuous phase, and the wall particle velocities of
#   Figure 5.
#
#   **A note on the symbol, because this page cites the paper closely.**
#   Equation (13) itself is printed as $u_t \sim D_p^{0.5}$, not $u_e$: eq. (12) on
#   p. 224 introduces $u_t$ as *"the terminal velocity of a freely falling
#   particle"*, eq. (13) carries the same narrow subscript stroke, and the Notation
#   on p. 226 separates the two, *"$e$ refers to the superficial gas velocity in
#   the continuous phase when the discontinuous phase is present; $t$ refers to the
#   terminal velocity or effective velocity which maintains the solid particles in
#   suspension"*. That the velocity of the sentence above is $u_e$ is this page's
#   reading of *"the velocity associated with the continuous phase"*; the
#   contradiction below holds for that reading.
# - **p. 224:** *"Values of the ratio [$u_{mf}/u_e$] show no dependence on particle
#   diameter."*, so $u_{mf} \sim u_e \sim D_p^{0.5}$.
# - **p. 221:** the five printed incipient-fluidisation Reynolds numbers,
#   0.014, 0.095, 0.55, 2.88, 12.2, for particles from 55 to 848 µm. Since
#   $Re_{mf} = D_p u_{mf}\rho/\mu$, these fix the exponent directly.

# %%
order = [5, 4, 3, 2, 1]
re_mf = np.array([PRINTED[f"Re_mf_bead{b}"] for b in order])
dp_um = np.array([float(t1[t1.bead_no == b].dp_micron.iloc[0]) for b in order])


def umf_fit(res=re_mf, dps=dp_um):
    """u_mf ~ D_p^m from Re_mf ~ D_p^(m+1): (m by least squares, its standard
    error, m from the two end points)."""
    x, y = np.log(dps), np.log(res)
    sl, ic = np.polyfit(x, y, 1)
    r = y - (sl * x + ic)
    se = np.sqrt((r ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
    return float(sl - 1.0), float(se), float((y[-1] - y[0]) / (x[-1] - x[0]) - 1.0)


UMF_EXPONENT, UMF_EXP_SE, UMF_EXP_2PT = umf_fit()
UMF_EXP_GAP = UMF_EXPONENT - 0.5
sl, ic = np.polyfit(np.log(dp_um), np.log(re_mf), 1)
resid = np.log(re_mf) - (sl * np.log(dp_um) + ic)
UMF_RESID_FACTOR = float(np.exp(np.abs(resid).max()))

print(pd.DataFrame(dict(bead=order, dp_micron=dp_um, Re_mf=re_mf,
                        ln_resid=resid)).to_string(index=False,
                                                   float_format=lambda v: f"{v:10.4f}"))
print(f"\nd ln(Re_mf) / d ln(D_p)      = {sl:.4f} +/- {UMF_EXP_SE:.4f}")
print(f"  => u_mf ~ D_p^{UMF_EXPONENT:.4f}   (least squares, {len(re_mf)} points)")
print(f"  => u_mf ~ D_p^{UMF_EXP_2PT:.4f}   (end points only, no fit)")
print("the p. 225 sentence + 'no dependence on D_p' requires u_mf ~ D_p^0.5")
print(f"gap = {UMF_EXP_GAP:.4f} +/- {UMF_EXP_SE:.4f}  ({UMF_EXP_GAP / UMF_EXP_SE:.1f} standard errors)")
print(f"worst point off the power law: factor {UMF_RESID_FACTOR:.3f}")


def ergun_umf_exponent(Ar, eps=0.42, a_visc=150.0, b_iner=1.75):
    """Local exponent d ln u_mf / d ln D_p of the Ergun equation at a fixed void
    fraction: a (1-eps)/eps^3 Re + 1.75/eps^3 Re^2 = Ar, Re ~ D_p u, Ar ~ D_p^3."""
    a, b = a_visc * (1 - eps) / eps ** 3, b_iner / eps ** 3
    Re = (-a + np.sqrt(a * a + 4 * b * Ar)) / (2 * b)
    return float(3 * (a + b * Re) / (a + 2 * b * Re) - 1)


ERGUN_VISCOUS = ergun_umf_exponent(1e-6)
ERGUN_INERTIAL = ergun_umf_exponent(1e20)
print(f"\nthe limits of the Ergun equation at one void fraction (0.42), computed: "
      f"viscous u_mf ~ D_p^{ERGUN_VISCOUS:.4f}, inertial u_mf ~ D_p^{ERGUN_INERTIAL:.4f}")

# The intercepts are Lewis, Gilliland and Bauer's, 0.0061 to 0.0224 in. Is the
# contradiction better or worse over THAT size range? Local (two-point) exponents:
lgb_lo, lgb_hi = 0.0061 * IN * 1e6, 0.0224 * IN * 1e6
print(f"\nlocal exponent between neighbouring beads (LGB's sizes span "
      f"{lgb_lo:.0f}-{lgb_hi:.0f} um):")
LOCAL = []
for i in range(len(order) - 1):
    loc = (np.log(re_mf[i + 1]) - np.log(re_mf[i])) / (np.log(dp_um[i + 1]) - np.log(dp_um[i])) - 1
    LOCAL.append(loc)
    over = "  <-- overlaps LGB's range" if (dp_um[i + 1] >= lgb_lo and dp_um[i] <= lgb_hi) else ""
    print(f"  beads {order[i]}->{order[i + 1]} ({dp_um[i]:.0f}->{dp_um[i + 1]:.0f} um): "
          f"u_mf ~ D_p^{loc:.4f}{over}")
print(f"the local exponent is nowhere near 0.5, but it is not uniform either: it runs from "
      f"{min(LOCAL):.2f} to {max(LOCAL):.2f}\nacross the bead range, so the five numbers do not "
      f"follow one power law.")

claims.value("ergun_exponent_viscous", ERGUN_VISCOUS, rtol=1e-6)
claims.value("ergun_exponent_inertial", ERGUN_INERTIAL, rtol=1e-6)
brk("Ergun exponents read at Ar = 1e3 instead of at the limits", "ergun_exponent_viscous",
    ergun_umf_exponent(1e3))
brk("Ergun exponents read at Ar = 1e3 instead of at the limits", "ergun_exponent_inertial",
    ergun_umf_exponent(1e3))
claims.value("umf_exponent", UMF_EXPONENT)
claims.value("umf_exponent_gap", UMF_EXP_GAP)
claims.value("umf_exponent_gap_in_se", UMF_EXP_GAP / UMF_EXP_SE)
claims.value("umf_exponent_two_point", UMF_EXP_2PT)
claims.value("umf_power_law_worst_factor", UMF_RESID_FACTOR)
claims.value("local_exponent_beads4to3", LOCAL[1])
claims.value("local_exponent_beads3to2", LOCAL[2])
claims.value("local_exponent_beads2to1", LOCAL[3])
claims.value("dp_range_ratio", dp_um[-1] / dp_um[0])
LGB_RATIO = lgb_hi / lgb_lo
claims.value("lgb_size_min_um", lgb_lo, rtol=0.01, unit="um")
claims.value("lgb_size_max_um", lgb_hi, rtol=0.01, unit="um")
brk("LGB size range read 0.0122 to 0.0224 in. instead of 0.0061 to 0.0224", "lgb_size_min_um", 2 * lgb_lo)
brk("LGB size range read 0.0061 to 0.0112 in. instead of 0.0061 to 0.0224", "lgb_size_max_um", lgb_hi / 2)
claims.value("lgb_range_ratio", LGB_RATIO, rtol=0.01)
brk("LGB size range read 0.0122 to 0.0224 in. instead of 0.0061 to 0.0224", "lgb_range_ratio",
    lgb_hi / (2 * lgb_lo))
brk(f"smallest bead ({dp_um[0]:.0f} um) dropped from the bead range", "dp_range_ratio",
    dp_um[-1] / dp_um[1])
for _lab, _kw in [("Re_mf list assigned to beads 1..5 instead of 5..1", dict(res=re_mf[::-1])),
                  (f"smallest bead ({dp_um[0]:.0f} um) dropped from the Re_mf fit",
                   dict(res=re_mf[1:], dps=dp_um[1:]))]:
    _m, _se, _m2 = umf_fit(**_kw)
    brk(_lab, "umf_exponent", _m)
    brk(_lab, "umf_exponent_gap", _m - 0.5)
    brk(_lab, "umf_exponent_gap_in_se", (_m - 0.5) / _se)
    brk(_lab, "umf_exponent_two_point", _m2)
_rb = re_mf.copy(); _rb[3] *= 10
_x, _y = np.log(dp_um), np.log(_rb)
_s, _c = np.polyfit(_x, _y, 1)
_lab = f"Re_mf of bead 2 read {_rb[3]:.1f} for {re_mf[3]} (decimal slip)"
brk(_lab, "umf_power_law_worst_factor", float(np.exp(np.abs(_y - (_s * _x + _c)).max())))
brk(_lab, "local_exponent_beads3to2", float(np.diff(_y)[2] / np.diff(_x)[2] - 1))
brk(_lab, "local_exponent_beads2to1", float(np.diff(_y)[3] / np.diff(_x)[3] - 1))
_rb = re_mf.copy(); _rb[2] *= 10
brk(f"Re_mf of bead 3 read {_rb[2]:.1f} for {re_mf[2]} (decimal slip)", "local_exponent_beads4to3",
    float(np.diff(np.log(_rb))[1] / np.diff(_x)[1] - 1))

# %% [markdown]
# $u_{mf} \propto D_p^{1.51}$ lies between the two limits of the Ergun equation at one
# void fraction, $D_p^{2}$ for viscous and $D_p^{0.5}$ for inertial flow (computed
# above). These beds are far from the inertial limit: the largest $Re_{mf}$ of the
# five printed values is below the value of about 40 at which the paper puts the
# transition to turbulent flow (p. 221). The single power law leaves a residual as
# large as a factor 1.39; its cause is not established here. The exponent is *not*
# 0.5. The p. 225 sentence, the claim that $u_{mf}/u_e$ is independent of particle
# size, and the five printed Reynolds numbers cannot all be true if the velocity of
# the p. 225 sentence is $u_e$: the exponent gap is one full unit.
#
# **Does it get better over the size range the intercepts actually come from?** No,
# and it is worth checking rather than assuming. Lewis, Gilliland and Bauer's four
# sizes (0.0061 to 0.0224 in., i.e. 155–569 µm) lie inside the range of these beads.
# The local two-point exponents printed above for the three bead pairs that overlap
# that span are 1.4, 2.1 and 0.8, and none is 0.5. What the
# local exponents do show is that a single power law is a poor description here,
# which is the caveat below rather than a sharpening of the claim.
#
# The standard error above is on the regression slope alone. The single power law
# is itself a poor description, the worst point is off it by a factor 1.39, so
# read the gap as an order-of-magnitude statement about the exponent rather than a
# formal hypothesis test. The two-point estimate, which uses no fit at all, gives
# the same answer.
#
# The paper marks the weak one itself: extending a constant Reynolds number to a range
# of particle sizes *"needs further verification"* (p. 225), and the $D_p^{0.5}$ of
# equation (13) rests on that extension. If $u_e \sim D_p^{0.5}$ is right, then
# $u_{mf}/u_e$ must change by a factor $(848/55)^{1.0} = 15$ across their own bead
# range, and by about 3.7 across Lewis, Gilliland and Bauer's sizes if the same
# exponent holds there. The four printed ratios for those sizes, 0.85, 0.69, 0.83,
# 0.87, span a factor 1.26. **This page takes the ratios, because they rest on
# measured pressure drops. Equation (13) rests on an assumed constant Reynolds
# number, and the other evidence that the paper names for $D_p^{0.5}$ is about the
# bubbles and the particles at the wall.** They are
# not direct measurements of $u_e$: each is an extrapolated intercept over a calculated
# $u_{mf}$.
#
# ### 4. What the ratios cost equation (3)
#
# **Whose ratios, once more, because everything below rests on it.** The four
# numbers 0.85, 0.69, 0.83, 0.87 are printed by Toomey and Johnstone and are the
# intercepts *they* read, but off **Lewis, Gilliland and Bauer's** four particle
# sizes, the only ones that reach low enough velocities for the extrapolation
# (p. 224, quoted above; Figure 3's legend and its four open-marker curves at
# $D_p = 0.0224''$, $0.0178''$, $0.0112''$, $0.0061''$ against the three
# authors' curves). Everything in this section is therefore a statement about
# **equation (3)**, backed by numbers this paper printed. It is not a measurement of
# $u_e$ for the Scotchlite beads of Tables 1-3.
#
# **What the intercept is.** It is the velocity at which $\Delta P_{ke}$ starts, and
# the paper takes that as the start of the bubbles. In the printed Discussion (p. 226)
# Max Leva suggests that $\Delta P_{ke}$ *"might be primarily due to the friction of the
# solids on the wall"*; Toomey disagrees. If Leva is right, the intercept need not
# be the onset of bubbles.
#
# **What the straight lines do not decide.** The derivation of equation (11) uses
# $V_g = V - V_e$: all gas beyond $V_e$ is bubble gas. If the dense phase takes a fixed
# share of that gas instead, $V_g = Y_0(V - V_e)$ with $Y_0 < 1$, the same steps (6) to
# (9) give the same straight line in $\ln V$ with the same intercept, and $Y_0$ only
# multiplies the fitted slope. So the lines are consistent with a constant dense-phase
# flow and do not show it. Everything computed below assumes it.
#
# Equation (3) is the statement $u_e = u_{mf}$, the intercept lands on incipient
# fluidisation. The printed ratios put it above. Write
# the **visible bubble flow factor**
#
# $$Y \;=\; \frac{V_g^{\text{from }u_e}}{V_g^{\text{eq. (3)}}}
# \;=\; \frac{u_f - u_e}{u_f - u_{mf}}
# \;=\; 1 - \frac{1/r - 1}{u_f/u_{mf} - 1},
# \qquad r \equiv u_{mf}/u_e .$$
#
# $Y \equiv 1$ is equation (3). Everything else is the paper's own printed
# numbers, and the assumption that the dense phase keeps the flow $u_e$.

# %%
r_vals = np.array([PRINTED[f"umf_over_ue_{i}"] for i in (1, 2, 3, 4)])
R_MEAN, R_MIN, R_MAX = float(r_vals.mean()), float(r_vals.min()), float(r_vals.max())
UE_OVER_UMF = 1.0 / R_MEAN
BUBBLE_ONSET = 1.0 / R_MEAN          # u_f/u_mf below which there are NO bubbles at all


def Y(x, r):
    """Visible bubble flow factor (u_f - u_e)/(u_f - u_mf) at u_f/u_mf = x, r = u_mf/u_e."""
    return 1.0 - (1.0 / r - 1.0) / (x - 1.0)


grid = np.array([1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0])
tab = pd.DataFrame(dict(u_over_umf=grid,
                        Y_mean_ratio=Y(grid, R_MEAN),
                        Y_at_r_min=Y(grid, R_MIN),
                        Y_at_r_max=Y(grid, R_MAX)))
print(f"printed ratios r = u_mf/u_e : {r_vals}   mean {R_MEAN:.4f}")
print(f"=> the dense phase carries u_e = {UE_OVER_UMF:.4f} u_mf "
      f"(range {1 / R_MAX:.4f} to {1 / R_MIN:.4f})")
print(f"=> no bubbles at all below u_f/u_mf = {BUBBLE_ONSET:.4f}\n")
print(tab.to_string(index=False, float_format=lambda v: f"{v:12.4f}"))

Y2 = float(Y(2.0, R_MEAN)); Y3 = float(Y(3.0, R_MEAN)); Y10 = float(Y(10.0, R_MEAN))
print(f"\nY(u_f = 2 u_mf)  = {Y2:.4f}   (equation (3) overstates the bubble flow by "
      f"{1 / Y2:.2f}x)")
print(f"Y(u_f = 3 u_mf)  = {Y3:.4f}")
print(f"Y(u_f = 10 u_mf) = {Y10:.4f}   (on the same assumption, a constant dense-phase "
      f"flow: {1 / Y10 - 1:.1%} too much bubble flow)")

SHORTFALL_ADD = float(1.0 - R_MEAN)          # u_mf is this far BELOW u_e, as a fraction of u_e
SHORTFALL_MUL = float(1.0 / R_MEAN - 1.0)    # u_e EXCEEDS u_mf by this fraction of u_mf
print(f"\nat the mean ratio u_mf lies {SHORTFALL_ADD:.2%} below u_e, and u_e lies "
      f"{SHORTFALL_MUL:.2%} above u_mf")
claims.value("Y_at_2umf", Y2)
claims.value("postulate_excess_at_2umf", 1 / Y2 - 1)
claims.value("excess_at_2umf_lowest_ue", 1 / Y(2.0, R_MAX) - 1)
claims.value("excess_at_2umf_highest_ue", 1 / Y(2.0, R_MIN) - 1)
claims.value("ue_excess_min", 1 / R_MAX - 1)
claims.value("ue_excess_max", 1 / R_MIN - 1)
claims.value("printed_ratio_spread", R_MAX / R_MIN)
_r1 = "u_mf/u_e forced to 1.0 (equation (3) as printed)"
brk(_r1, "postulate_excess_at_2umf", 1 / Y(2.0, 1.0) - 1)
brk(_r1, "excess_at_2umf_lowest_ue", 1 / Y(2.0, 1.0) - 1)
brk(_r1, "excess_at_2umf_highest_ue", 1 / Y(2.0, 1.0) - 1)
_ones = np.ones_like(r_vals)
brk(_r1, "ue_excess_min", 1 / _ones.max() - 1)
brk(_r1, "ue_excess_max", 1 / _ones.min() - 1)
_rv = r_vals.copy(); _rv[1] = 0.89
brk(f"printed ratio {r_vals[1]} read {_rv[1]}", "printed_ratio_spread", _rv.max() / _rv.min())
claims.value("Y_at_10umf_excess", 1 / Y10 - 1)
claims.value("Y_at_10umf_excess_lowest_ratio", 1 / Y(10.0, R_MIN) - 1)
brk("u_mf/u_e forced to 1.0 (equation (3) as printed)", "Y_at_10umf_excess_lowest_ratio",
    1 / Y(10.0, 1.0) - 1)
brk("u_mf/u_e forced to 1.0 (equation (3) as printed)", "Y_at_2umf", Y(2.0, 1.0))
brk("u_mf/u_e forced to 1.0 (equation (3) as printed)", "Y_at_10umf_excess", 1 / Y(10.0, 1.0) - 1)


# %% [markdown]
# **What the authors' own beads give.** If the four ratios are Lewis, Gilliland and
# Bauer's, the obvious question is what Toomey and Johnstone's *own* beads give.
# Equation (11) says $\Delta P_{ke}/\Delta P_{mf}$ is linear in $\ln G$ within one bed,
# so the intercept $G_e$ can be fitted on Table 2, restricted to runs sharing a bed
# height and to cells whose ratio is legible. Table 3 gives a second route: its
# $\Delta P_{ke}/L$ divided by $\Delta P_{mf}/L_{mf}$ is the same ratio, for thirteen
# runs. Compare $G_e$ with $G_{mf}$ from the printed $Re_{mf}$.

# %%
# eq. (11): dPke/dPmf = (K D^0.5 - k) ln(V/V_e), so a straight line in ln G whose
# zero is G_e. Only legible cells, and only runs sharing a bed height.
def own_bead_refit(table2=t2):
    """u_mf/u_e from fitting eq. (11) on Table 2, per bead (2, 3, 4) and bed height."""
    out = []
    for b in (2, 3, 4):
        gb = table2[(table2.bead_no == b) & table2.dPke_over_dPmf.notna()]
        for _, gg in gb.groupby(gb.Lmf_in.round()):       # same inventory, nearest inch
            if len(gg) < 3:
                continue
            s, c = np.polyfit(np.log(gg.G_lb_hr_ft2), gg.dPke_over_dPmf, 1)
            G_e = float(np.exp(-c / s))
            dpb = float(t1[t1.bead_no == b].dp_micron.iloc[0]) * 1e-6
            G_mf = float(PRINTED[f"Re_mf_bead{b}"] * mu_air(T_PAPER) / dpb / G_SI)
            out.append(dict(bead=b, pts=len(gg), Lmf_in=gg.Lmf_in.mean(),
                            G_e=G_e, G_mf=G_mf, umf_over_ue=G_mf / G_e))
    return pd.DataFrame(out)


refit = own_bead_refit()
print(refit.to_string(index=False, float_format=lambda v: f"{v:10.4f}"))
OWN_R = refit.umf_over_ue.to_numpy()
OWN_SPREAD = float(OWN_R.max() / OWN_R.min())
print(f"\nfor comparison, the four ratios the paper prints (LGB's particles): {r_vals}, "
      f"spread {r_vals.max() / r_vals.min():.2f}x, all below 1")
print(f"the authors' own beads give {np.round(OWN_R, 2)}, spread {OWN_SPREAD:.2f}x, "
      f"{'on both sides of 1' if OWN_R.min() < 1 < OWN_R.max() else 'on one side of 1'}: "
      f"{refit.pts.min()} or {refit.pts.max()} points per bead are too few to use")


def ratio_from_table3(row):
    """dPke/dPmf of a Table 3 run: its dPke/L over the bead's mean dPmf/L_mf."""
    return row.dPke_over_L_lb_ft3 * LBF_FT2 / FT / bw.set_index("bead").w_table2_mean[row.bead_no]


def bead2_refit_extended(factor=1.0):
    """Bead 2's u_mf/u_e when its lowest run, G = 141 (blotted in Table 2), is
    added from Table 3; ``factor`` corrupts that value."""
    low = t3[(t3.bead_no == 2) & (t3.G_lb_hr_ft2 == 141)].iloc[0]
    t = t2.copy()
    i = t[(t.bead_no == 2) & (t.G_lb_hr_ft2 == 141)].index[0]
    t.loc[i, "dPke_over_dPmf"] = factor * ratio_from_table3(low)
    return float(own_bead_refit(t).query("bead == 2").umf_over_ue.iloc[0])


def table3_lines(bump=None, factor=1.30, T=T_PAPER):
    """Straight line in ln G through Table 3's ratio, per bead: u_mf/u_e from its
    intercept and the largest residual. ``bump`` = (bead, G) corrupts one cell."""
    out = []
    for b, g in t3.groupby("bead_no"):
        y = np.array([ratio_from_table3(r) for r in g.itertuples()])
        G = g.G_lb_hr_ft2.to_numpy(dtype=float)
        if bump is not None and bump[0] == b:
            y[np.flatnonzero(G == bump[1])[0]] *= factor
        s, c = np.polyfit(np.log(G), y, 1)
        dpb = float(t1[t1.bead_no == b].dp_micron.iloc[0]) * 1e-6
        G_mf = float(PRINTED[f"Re_mf_bead{b}"] * mu_air(T) / dpb / G_SI)
        G_e = float(np.exp(-c / s))
        out.append(dict(bead=int(b), pts=len(G), G_e=G_e, G_mf=G_mf, umf_over_ue=G_mf / G_e,
                        worst_residual=float(np.abs(y - s * np.log(G) - c).max())))
    return pd.DataFrame(out).set_index("bead")


BEAD2_EXTENDED = bead2_refit_extended()
own_lines, own_lines70 = table3_lines(), table3_lines(T=T_ROOM)
LINE_RESIDUAL = float(own_lines.worst_residual.max())
print(f"with bead 2's lowest run taken from Table 3 its ratio {refit.umf_over_ue.iloc[0]:.2f} "
      f"becomes {BEAD2_EXTENDED:.2f}")
print("\nstraight lines through Table 3's dPke/L over dPmf/L_mf (200 F):")
print(own_lines.to_string(float_format=lambda v: f"{v:10.4f}"))
print(f"largest residual {LINE_RESIDUAL:.4f} in the ratio: the column appears to be taken from the "
      f"authors' fitted lines")
print(f"u_mf/u_e of those lines: {', '.join(f'{v:.2f}' for v in own_lines.umf_over_ue)} at 200 F, "
      f"{', '.join(f'{v:.2f}' for v in own_lines70.umf_over_ue)} at 70 F")
print(f"G_mf from the printed Re_mf: {', '.join(f'{v:.1f}' for v in own_lines.G_mf)} at 200 F, "
      f"{', '.join(f'{v:.1f}' for v in own_lines70.G_mf)} at 70 F")
claims.value("own_bead2_ratio_with_table3_run", BEAD2_EXTENDED)
claims.value("table3_line_worst_residual", LINE_RESIDUAL, note="in units of dPke/dPmf")
for _b, _g, _f in ((2, 141, 2.0), (3, 66, 1.3), (4, 103, 1.3)):
    claims.value(f"own_line_ratio_bead{_b}", float(own_lines.umf_over_ue[_b]), note="air at 200 F")
    brk(f"Table 3 dPke/L of bead {_b} at G = {_g} times {_f} in the line fit",
        f"own_line_ratio_bead{_b}", float(table3_lines((_b, _g), _f).umf_over_ue[_b]))
brk("Table 3 dPke/L of bead 3 at G = 272 raised 30 % in the line fit", "table3_line_worst_residual",
    float(table3_lines((3, 272)).worst_residual.max()))
brk("Table 3 dPke/L of bead 2 at G = 141 doubled", "own_bead2_ratio_with_table3_run",
    bead2_refit_extended(2.0))
claims.value("own_bead_ratio_spread", OWN_SPREAD)
_t2b = t2.copy()
_ib = _t2b[(_t2b.bead_no == 4) & (_t2b.G_lb_hr_ft2 == 201) & _t2b.dPke_over_dPmf.notna()].index[0]
_t2b.loc[_ib, "dPke_over_dPmf"] *= 1.3
brk(f"Table 2 dPke/dPmf of bead 4 at G = {t2.loc[_ib, 'G_lb_hr_ft2']:.0f} raised 30 %",
    "own_bead_ratio_spread",
    float(own_bead_refit(_t2b).umf_over_ue.max() / own_bead_refit(_t2b).umf_over_ue.min()))

# %% [markdown]
# **These beads do not test the ratio.** The refit of Table 2 has three or four legible
# cells per bead, too few points to use. The authors' own lines for these beads, which
# Table 3's $\Delta P_{ke}/L$ column lies on, give 1.02, 0.99 and 1.01 at the 200 °F of
# the paper. In Figure 3 these lines reach the abscissa next to the plotted points for
# the calculated $u_{mf}$, so they appear to be drawn through them and are no evidence
# that $u_e = u_{mf}$ either. (Those plotted points also lie nearer to the 200 °F values
# of $G_{mf}$ printed above than to the 70 °F ones.) The paper itself uses only Lewis,
# Gilliland and Bauer's data for the ratio.
#
# The next cell places Toomey and Johnstone's runs on the $Y$ curve. It assumes the mean
# ratio of Lewis, Gilliland and Bauer's particles for these beads, which is an
# assumption and not a result for them.

# %%
# Where do Toomey and Johnstone's OWN runs sit on this curve?
# u_f/u_mf = G D_p / (Re_mf mu): rho cancels, so it depends on viscosity alone.
def excess_ratio(G_lb, bead, T):
    """u_f/u_mf of a Table 2 run at air temperature T."""
    return (G_lb * G_SI) * (float(t1[t1.bead_no == bead].dp_micron.iloc[0]) * 1e-6) \
           / (PRINTED[f"Re_mf_bead{bead}"] * mu_air(T))


def run_coverage(r=R_MEAN):
    """Lowest and highest run per bead and their Y at both air temperatures."""
    rows = []
    for b, g in t2.groupby("bead_no"):
        x_lo = excess_ratio(g.G_lb_hr_ft2.min(), b, T_PAPER)
        x_hi = excess_ratio(g.G_lb_hr_ft2.max(), b, T_PAPER)
        x_lo70 = excess_ratio(g.G_lb_hr_ft2.min(), b, T_ROOM)
        rows.append(dict(bead=int(b), G_min=g.G_lb_hr_ft2.min(), G_max=g.G_lb_hr_ft2.max(),
                         u_over_umf_min=x_lo, u_over_umf_max=x_hi,
                         Y_at_G_min=Y(x_lo, r), Y_at_G_max=Y(x_hi, r),
                         u_over_umf_min_70F=x_lo70, Y_at_G_min_70F=Y(x_lo70, r)))
    c = pd.DataFrame(rows)
    # A run is "robustly bubbling" only if it clears the threshold 1/r at BOTH
    # assumed air temperatures. Below the threshold Y comes out negative, which is
    # not a negative flow: it says the run should not bubble at all.
    c["robust"] = (c.u_over_umf_min > 1 / r) & (c.u_over_umf_min_70F > 1 / r)
    return c


def lowest_robust(r=R_MEAN):
    """(Y at 200 F, Y at 70 F, bead) of the lowest robustly bubbling run, and the
    smallest relative distance of any lowest run to the threshold."""
    c = run_coverage(r)
    rob = c[c.robust]
    i = rob.Y_at_G_min.idxmin()
    x = np.concatenate([c.u_over_umf_min, c.u_over_umf_min_70F])
    return (float(rob.loc[i, "Y_at_G_min"]), float(rob.loc[i, "Y_at_G_min_70F"]),
            int(rob.loc[i, "bead"]), float(np.abs(x * r - 1).min()))


cov = run_coverage()
print(cov.drop(columns="robust").to_string(index=False, float_format=lambda v: f"{v:11.4f}"))
Y_LOWEST_ROBUST, Y_LOWEST_ROBUST_70F, LOWEST_BEAD, ROBUST_MARGIN = lowest_robust()
_r = cov[cov.bead == LOWEST_BEAD].iloc[0]
print(f"\nlowest run clearing the bubbling threshold at BOTH assumed air temperatures: "
      f"bead {LOWEST_BEAD} at u_f/u_mf = {_r.u_over_umf_min:.3f} "
      f"(200 F) / {_r.u_over_umf_min_70F:.3f} (70 F)")
print(f"  Y = {Y_LOWEST_ROBUST:.4f} at 200 F if Lewis, Gilliland and Bauer's mean ratio is assumed "
      f"for this bead: equation (3) then assigns {1 / Y_LOWEST_ROBUST:.2f}x the bubble flow")
print(f"  Y = {Y_LOWEST_ROBUST_70F:.4f} at  70 F: the same statement at "
      f"{1 / Y_LOWEST_ROBUST_70F:.2f}x")
print(f"  the authors' own line for this bead gives {own_lines.umf_over_ue[LOWEST_BEAD]:.2f} for that ratio")
print(f"  (the same bead is the lowest robust run at both temperatures, so the two "
      f"numbers describe one run; closest run to the threshold: {ROBUST_MARGIN:.1%} away)")

for _, rw in cov[~cov.robust].iterrows():
    up_here = t3[(t3.bead_no == rw.bead) & (t3.G_lb_hr_ft2 == rw.G_min)].up_ft_s
    print(f"\nbead {int(rw.bead)} at G = {rw.G_min:.0f}: u_f/u_mf = {rw.u_over_umf_min:.3f} "
          f"(200 F) or {rw.u_over_umf_min_70F:.3f} (70 F), threshold {BUBBLE_ONSET:.3f}")
    print(f"  Y = {Y(rw.u_over_umf_min, R_MEAN):+.4f} or {Y(rw.u_over_umf_min_70F, R_MEAN):+.4f}: "
          f"at 200 F the mean ratio of Lewis, Gilliland")
    print(f"  and Bauer's particles would put this run below the bubbling threshold; Table 3 prints a "
          f"non-zero\n  dPke/L and a wall velocity of {float(up_here.iloc[0]):.2f} ft/s there, so that "
          f"mean ratio does not carry over to bead {int(rw.bead)}")

claims.value("Y_lowest_robust_run", Y_LOWEST_ROBUST)
claims.value("Y_lowest_robust_run_70F", Y_LOWEST_ROBUST_70F)
claims.exact("lowest_robust_bead", LOWEST_BEAD, margin=ROBUST_MARGIN, min_margin=0.01,
             note="margin: smallest relative distance of a lowest run to the threshold 1/r")
_lr1 = lowest_robust(1.0)
brk("u_mf/u_e forced to 1.0 (equation (3) as printed)", "Y_lowest_robust_run", _lr1[0])
brk("u_mf/u_e forced to 1.0 (equation (3) as printed)", "Y_lowest_robust_run_70F", _lr1[1])
brk("u_mf/u_e forced to 1.0 (equation (3) as printed)", "lowest_robust_bead", _lr1[2])

# %%
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4))
x = np.linspace(1.02, 12, 600)
ax[0].fill_between(x, Y(x, R_MIN), Y(x, R_MAX), alpha=0.20, color="C0",
                   label="span of the four printed ratios")
ax[0].plot(x, Y(x, R_MEAN), "C0", lw=2, label=f"mean $r$ = {R_MEAN:.2f}")
ax[0].axhline(1.0, color="C3", lw=2, ls="--", label="equation (3)")
ax[0].axvline(BUBBLE_ONSET, color="0.4", lw=1, ls=":")
ax[0].set_xlim(1, 12); ax[0].set_ylim(-0.1, 1.15)
ax[0].set_xlabel(r"$u_f/u_{mf}$"); ax[0].set_ylabel(r"visible bubble flow factor $Y$")
ax[0].set_title("What the intercepts cost equation (3)")
ax[0].legend(fontsize=7, loc="lower right")

for b, g in cov.groupby("bead"):
    ax[1].plot([g.u_over_umf_min.iloc[0], g.u_over_umf_max.iloc[0]], [b, b],
               "o-", lw=2, ms=4)
ax[1].axvline(BUBBLE_ONSET, color="C3", ls="--", lw=1.5)
ax[1].text(BUBBLE_ONSET * 1.06, 4.5, "$u_e/u_{mf}$ at\nthe mean\nprinted ratio",
           fontsize=6.5, color="C3")
ax[1].set_xscale("log"); ax[1].set_xlabel(r"$u_f/u_{mf}$ (200 $^\circ$F air)")
ax[1].set_ylabel("bead size no."); ax[1].set_yticks([1, 2, 3, 4, 5])
ax[1].set_title("The authors' 41 runs")
plt.show()

# %% [markdown]
# ### 5. Figure 5 without digitising Figure 5
#
# The paper's Figure 5 plots $\Delta P_{ke}/L$ against $u_p/D_p^{0.5}$ and claims
#
# > *"Here again the square root of the particle diameter correlates the data on
# > velocities within a fluidized system."*
#
# Both axes are **columns of Table 3**, so the figure needs no digitising at all,
# the thirteen points are printed. The claim is that $D_p^{0.5}$ is the right
# normaliser, and that is testable by letting the exponent go free.

# %%
y5 = t3.dPke_over_L_lb_ft3.to_numpy()
up = t3.up_ft_s.to_numpy()
dpv = np.array([dp_ft[b] for b in t3.bead_no])


def ln_scatter(n, y=y5, dpvec=dpv):
    """Residual standard deviation of ln(dPke/L) against ln(u_p / D_p^n)."""
    xx = np.log(up) - n * np.log(dpvec)
    s, c = np.polyfit(xx, np.log(y), 1)
    return float(np.std(np.log(y) - (s * xx + c), ddof=2))


def fig5_fit(y=y5):
    """Free exponent and its one-sigma interval.

    ln y = s ln u_p + m ln D_p + c is linear in (s, m, c), and ln_scatter(n) is
    that fit restricted to m = -s n, so the free optimum is n = -m/s from one
    least-squares solve. The interval is where the scatter has risen by the
    one-sigma factor sqrt(1 + 1/dof): a find_roots scan over n in [-3, 6] must
    return exactly two crossings."""
    A = np.column_stack([np.log(up), np.log(dpv), np.ones_like(up)])
    (s, m, _), *_ = np.linalg.lstsq(A, np.log(y), rcond=None)
    n_best = float(-m / s)
    sc_best = ln_scatter(n_best, y)
    thr = sc_best * np.sqrt(1.0 + 1.0 / (len(y) - 3))
    r = find_roots(lambda n: ln_scatter(n, y) - thr, -3.0, 6.0, n_scan=64)
    if len(r["roots"]) != 2 or r["failed"]:
        raise ValueError(f"expected two crossings of the one-sigma level: {r['message']}")
    return n_best, sc_best, float(r["roots"][0]), float(r["roots"][1])


N_BEST, SC_BEST, FIG5_N_LO, FIG5_N_HI = fig5_fit()
SC_HALF, SC_NULL = ln_scatter(0.5), ln_scatter(0.0)
slope5, icpt5 = np.polyfit(np.log(up) - 0.5 * np.log(dpv), np.log(y5), 1)
FIG5_NULL_GAIN = float(SC_NULL / SC_HALF)
FIG5_HALF_COST = float(SC_HALF / SC_BEST - 1)
print(f"exponent n on D_p, free      : {N_BEST:.4f}   scatter {SC_BEST:.4f}")
print(f"n = 0.5, the paper's claim   : scatter {SC_HALF:.4f}  "
      f"({FIG5_HALF_COST:+.2%} worse than the optimum)")
print(f"n = 0,   no normalisation    : scatter {SC_NULL:.4f}   <-- NULL BASELINE "
      f"({FIG5_NULL_GAIN - 1:.0%} worse than n = 0.5)")
print(f"1-sigma interval on n        : [{FIG5_N_LO:.3f}, {FIG5_N_HI:.3f}]   "
      f"({len(y5)} points, {t3.bead_no.nunique()} bead sizes)")
print(f"\nfitted Figure 5 line at n = 0.5: "
      f"dPke/L = {np.exp(icpt5):.4f} (u_p/D_p^0.5)^{slope5:.4f}")
print(f"worst point off that line     : factor "
      f"{np.exp(np.abs(np.log(y5) - (slope5 * (np.log(up) - 0.5 * np.log(dpv)) + icpt5)).max()):.3f}")

claims.value("fig5_null_gain", FIG5_NULL_GAIN)


def null_gain_shift_bead2(factor):
    """Relative change of fig5_null_gain when bead 2's diameter is ``factor`` times
    its Table 1 value (the metric compares n = 0.5 with n = 0 and fits no power)."""
    dpx = dpv * np.where(t3.bead_no.to_numpy() == 2, factor, 1.0)
    return float(ln_scatter(0.0) / ln_scatter(0.5, dpvec=dpx) / FIG5_NULL_GAIN - 1.0)


_f_b2 = 0.0160 / 0.0148
SHIFT_B2_FOUND, SHIFT_B2_30 = null_gain_shift_bead2(_f_b2), null_gain_shift_bead2(1.3)
print(f"fig5_null_gain moves by {SHIFT_B2_FOUND:+.1%} when bead 2's diameter is {_f_b2 - 1:.1%} too "
      f"large (the defect found above) and by {SHIFT_B2_30:+.1%} when it is 30 % too large; "
      f"its tolerance is {claims.metrics['fig5_null_gain']['rtol']:.0%}")
claims.value("fig5_null_gain_shift_b2_found", SHIFT_B2_FOUND, rtol=0.02)
claims.value("fig5_null_gain_shift_b2_30", SHIFT_B2_30, rtol=0.02)
brk("bead 2 diameter left at its Table 1 value", "fig5_null_gain_shift_b2_found", null_gain_shift_bead2(1.0))
brk("bead 2 diameter left at its Table 1 value", "fig5_null_gain_shift_b2_30", null_gain_shift_bead2(1.0))
claims.value("fig5_n_best", N_BEST)
claims.value("fig5_half_cost", FIG5_HALF_COST)
claims.value("fig5_n_interval_lo", FIG5_N_LO)
claims.value("fig5_n_interval_hi", FIG5_N_HI)
claims.value("fig5_n_interval_width", FIG5_N_HI - FIG5_N_LO)
brk("Figure 5 exponent moved 0.5 -> 1.5", "fig5_null_gain", SC_NULL / ln_scatter(1.5))
_i5 = int(np.flatnonzero((t3.bead_no.to_numpy() == 3) & (t3.G_lb_hr_ft2.to_numpy() == 66))[0])
_y5 = y5.copy(); _y5[_i5] *= 1.3
_f5 = fig5_fit(_y5)
_lab5 = f"Table 3 dPke/L of bead 3 at G = 66 raised 30 % ({y5[_i5]} -> {_y5[_i5]:.3f})"
_i2 = int(np.flatnonzero((t3.bead_no.to_numpy() == 2) & (t3.G_lb_hr_ft2.to_numpy() == 737))[0])
_y2 = y5.copy(); _y2[_i2] *= 1.3
brk(f"Table 3 dPke/L of bead 2 at G = 737 raised 30 % ({y5[_i2]} -> {_y2[_i2]:.3f})", "fig5_n_best",
    fig5_fit(_y2)[0])
brk(_lab5, "fig5_half_cost", ln_scatter(0.5, _y5) / _f5[1] - 1)
brk(_lab5, "fig5_n_interval_lo", _f5[2])
brk(_lab5, "fig5_n_interval_hi", _f5[3])
brk(_lab5, "fig5_n_interval_width", _f5[3] - _f5[2])

# %% [markdown]
# **The claim survives in the weak sense and fails in the strong one.**
# Normalising by $D_p^{0.5}$ *does* help: it cuts the log scatter by a third
# against not normalising at all, so the square root is doing real work. But the
# data cannot tell $D_p^{0.5}$ from the free optimum: the one-sigma interval on the
# exponent, [0.47, 0.77], contains 0.5 comfortably and the paper's value costs 3 % in scatter. But
# that interval is narrower than it looks, because with three bead sizes and
# thirteen points a per-bead offset and a power of $D_p$ are nearly the same degree
# of freedom, the exponent is mostly being asked to line up three groups, not to
# resolve a physical scaling. *"The square root of the particle diameter correlates
# the data"* is supported. *Why* it should be the square root is not tested by
# Figure 5. The collapse metric `fig5_null_gain` compares $n = 0.5$ with $n = 0$ and
# fits no power. A bead-2 diameter that is 8 % too large, the defect found above, moves
# it by 3 %, inside its 5 % tolerance. A diameter 30 % too large moves it by 9 %.
#
# ### 5b. Two checks on Table 3's $\Delta P_{ke}/L$ column
#
# Table 3's $\Delta P_{ke}/L$, thirteen values hand-read off a microfilm scan, is the
# ordinate of Figure 5. The metric of that figure, `fig5_null_gain`, is a poor guard on
# it: the cell below corrupts each value in turn by $+30$ % and measures the drift.
#
# There are two better checks. The first is section 4's straight line: the column lies
# on it to 0.001 in $\Delta P_{ke}/\Delta P_{mf}$, so a misread cell stands out. The
# second is Table 2, which prints $\Delta P_{ke}/\Delta P_{mf}$ for the runs whose cells
# are legible, and also $\Delta P_{mf}$ and $L_{mf}$ for those runs, so
#
# $$\frac{\Delta P_{ke}}{\Delta P_{mf}}
#  \;=\; \frac{\Delta P_{ke}/L}{\Delta P_{mf}/L_{mf}}
#  \qquad\text{if the } L \text{ of Table 3 is } L_{mf}.$$
#
# Since Table 3's column appears to come from the authors' fitted lines, this measures
# the scatter of Table 2's runs about those lines. It is also the *partial recovery* of
# the illegible $\Delta P_{ke}/\Delta P_{mf}$ cells that the dataset sidecar refers to.

# %%
# ---- (a) can fig5_null_gain see a wrong dPke/L cell?  Corrupt each in turn.
_drift = []
for i in range(len(y5)):
    yy = y5.copy(); yy[i] *= 1.30
    _drift.append(ln_scatter(0.0, yy) / ln_scatter(0.5, yy) / FIG5_NULL_GAIN - 1.0)
_drift = np.array(_drift)
FIG5_MEDIAN_CELL_DRIFT = float(np.median(np.abs(_drift)))
print("drift in fig5_null_gain when ONE dPke/L cell is raised 30 %:")
print(pd.DataFrame(dict(bead=t3.bead_no.astype(int), G=t3.G_lb_hr_ft2, drift=_drift))
      .to_string(index=False, float_format=lambda v: f"{v:10.4f}"))
print(f"median |drift| {FIG5_MEDIAN_CELL_DRIFT:.2%}; "
      f"{int((np.abs(_drift) < claims.metrics['fig5_null_gain']['rtol']).sum())} of {len(_drift)} "
      f"sit inside the claim's own {claims.metrics['fig5_null_gain']['rtol']:.0%} tolerance")

# ---- (b) the cross-check, against Table 2's legible ratio column
cross = []
for _, r in t3.iterrows():
    m = t2[(t2.bead_no == r.bead_no) & (np.abs(t2.G_lb_hr_ft2 - r.G_lb_hr_ft2) <= 0.5)
           & t2.dPke_over_dPmf.notna()]
    if len(m) != 1:                    # ambiguous or illegible: no comparison exists
        print(f"  no comparison for bead {int(r.bead_no)} at G = {r.G_lb_hr_ft2:.0f}: "
              f"{len(m)} legible Table-2 rows match")
        continue
    q = m.iloc[0]
    w_run = q.dPmf_inH2O * INH2O / (q.Lmf_in * IN)                   # Pa/m
    inferred = r.dPke_over_L_lb_ft3 * LBF_FT2 / FT / w_run           # lbf/ft3 -> Pa/m
    cross.append(dict(bead=int(r.bead_no), G=r.G_lb_hr_ft2,
                      dPke_over_L=r.dPke_over_L_lb_ft3,
                      inferred_ratio=inferred, printed_ratio=q.dPke_over_dPmf,
                      dev=inferred / q.dPke_over_dPmf - 1.0))
cross = pd.DataFrame(cross)
print()
print(cross.to_string(index=False, float_format=lambda v: f"{v:12.5f}"))


def dpke_cross(bump=None, factor=1.30):
    """(RMS, worst |deviation|) between Table 3's dPke/L and Table 2's legible
    ratio column; ``bump`` = (bead, G) corrupts ONE dPke/L cell by ``factor``."""
    d = cross.dev.to_numpy().copy()
    if bump is not None:
        i = int(np.flatnonzero((cross.bead.to_numpy() == bump[0]) & (cross.G.to_numpy() == bump[1]))[0])
        d[i] = (1.0 + d[i]) * factor - 1.0
    return float(np.sqrt((d ** 2).mean())), float(np.abs(d).max())


DPKE_CROSS_RMS, DPKE_CROSS_WORST = dpke_cross()
print(f"\n{len(cross)} runs where BOTH columns are legible and the match is unambiguous")
print(f"  median |deviation| {np.median(cross.dev.abs()):.2%}, worst {DPKE_CROSS_WORST:.2%}, "
      f"RMS {DPKE_CROSS_RMS:.2%}")
print(f"  mean signed deviation {cross.dev.mean():+.2%}: centred, not offset, which is what "
      f"decides\n  that the L of Table 3 is L_mf and not the expanded L_f (section 6 puts a "
      f"number on that offset)")
claims.value("dPke_cross_check_rms", DPKE_CROSS_RMS)
claims.value("dPke_cross_check_worst", DPKE_CROSS_WORST)
for _bg in [(4, 103), (3, 272)]:
    brk(f"Table 3 dPke/L of bead {_bg[0]} at G = {_bg[1]} raised 30 %", "dPke_cross_check_rms",
        dpke_cross(_bg)[0])
_bw = tuple(cross.loc[cross.dev.abs().idxmax(), ["bead", "G"]])
brk(f"Table 3 dPke/L of bead {int(_bw[0])} at G = {_bw[1]:.0f} raised 30 %",
    "dPke_cross_check_worst", dpke_cross((_bw[0], _bw[1]))[1])

# %% [markdown]
# **What the cross-check says.** The two columns agree to a few per cent in the
# median, with one run several times worse. Table 3's column lies on straight lines in
# $\ln G$ to 0.001 in the ratio, so it is taken from the authors' fitted lines as far as
# the digits can tell, and the rms deviation is the scatter of Table 2's runs about
# those lines. That is not good enough to recover the illegible
# $\Delta P_{ke}/\Delta P_{mf}$ cells as data, which is why those cells stay empty
# in the CSV. The deviations scatter about **zero**, which is itself informative:
# had Table 3's $L$ meant the *expanded* height $L_f$, every inferred ratio would be
# high by the expansion ratio computed in section 6 (about a fifth), and they are
# not.
#
# A transcription error in the $\Delta P_{ke}/L$ column moves `dPke_cross_check_rms` and,
# more sharply, `table3_line_worst_residual`. The break table injects both.
#
# ### 6. What the pressure drop does to the superficial velocity
#
# Now the pymrm solve. The reference case is bead size 3 at its lowest bubbling
# run, $\Delta P_{mf} = 40.7$ in. H₂O, $L_{mf} = 24.6$ in., $G = 66.0$
# lb/(hr)(ft²), because that is a *deep* bed at the lowest of these velocities
# that clears the mean threshold at both air temperatures, and the bubble fraction of
# the model is still well below 1 there (0.19 at the surface). The bed is given $u_e = u_{mf}/0.81$, the mean printed ratio; for this bead that
# is an assumption (section 4).

# %%
BEAD_REF = 3
ref = t2[(t2.bead_no == BEAD_REF) & (t2.G_lb_hr_ft2 == 66.0)].iloc[0]
w_mf   = ref.dPmf_inH2O * INH2O / (ref.Lmf_in * IN)
L_mf   = ref.Lmf_in * IN
dp_ref = float(t1[t1.bead_no == BEAD_REF].dp_micron.iloc[0]) * 1e-6
a_exp  = PRINTED["eq1_coefficient"] / np.sqrt(dp_ref / FT) / FT        # s/m
u_mf   = PRINTED[f"Re_mf_bead{BEAD_REF}"] * mu_air(T_PAPER) / (dp_ref * rho_air(T_PAPER))
u_e_meas = u_mf / R_MEAN
u_top  = ref.G_lb_hr_ft2 * G_SI / rho_air(T_PAPER)
P_BOT  = PATM + w_mf * L_mf
PRESSURE_RATIO = P_BOT / PATM
_deep = t2.loc[t2.dPmf_inH2O.idxmax()]

print(f"deepest pressure drop in Table 2: bead {int(_deep.bead_no)}, {_deep.dPmf_inH2O} in.H2O over "
      f"L_mf = {_deep.Lmf_in} in.")
print(f"bed weight w_mf      = {w_mf:9.1f} Pa/m   (= {ref.dPmf_inH2O} in.H2O / {ref.Lmf_in} in.)")
print(f"L_mf                 = {L_mf:9.5f} m      P_bot/P_top = {PRESSURE_RATIO:.5f}")
print(f"u_mf  (from Re = {PRINTED[f'Re_mf_bead{BEAD_REF}']})  = {u_mf:9.5f} m/s")
print(f"u_e   (from r = {R_MEAN:.2f})      = {u_e_meas:9.5f} m/s")
print(f"u_top (from G = {ref.G_lb_hr_ft2})    = {u_top:9.5f} m/s   -> u_top/u_mf = {u_top / u_mf:.4f}")
print(f"a = 0.065/sqrt(D_p) = {a_exp:9.4f} s/m")
print(f"bubble velocity from eq. (4), sqrt(D_p)/0.065 = "
      f"{np.sqrt(dp_ref / FT) / PRINTED['eq1_coefficient']:.4f} ft/s")

# %%
N_REF = 1600


def reference_bed(T=T_PAPER, r=R_MEAN, a=a_exp, n=N_REF, x=None, **kw):
    """The reference run (bead 3, G = 66) at air temperature T, u_e = u_mf/r.

    ``x`` replaces the surface velocity by x u_mf; ``kw`` goes to CompressibleBed
    (P_top, v, P_inlet). Returns the bed and u_mf at T."""
    umf_T = PRINTED[f"Re_mf_bead{BEAD_REF}"] * mu_air(T) / (dp_ref * rho_air(T))
    ut = ref.G_lb_hr_ft2 * G_SI / rho_air(T) if x is None else x * umf_T
    return CompressibleBed(w_mf, a, umf_T / r, ut, L_mf, n=n, **kw), umf_T


def pymrm_results(xtol=1e-13, at="faces", **kw):
    """Bed height, profile and excess-velocity spread from the pymrm solve."""
    bd, umf = reference_bed(**kw)
    Lf = bd.Lf(xtol=xtol)
    s = bd.solve(Lf)
    return dict(bed=bd, u_mf=umf, Lf=Lf, sol=s, Lf_over_Lmf=Lf / L_mf,
                spread=bd.excess_spread(s, umf, at=at))


def eq1_single_uf(a=a_exp, r=R_MEAN, x=None, P=PATM):
    """L_f/L_mf from equation (1) with one velocity, read where the pressure is ``P``.

    u_e = u_mf/r replaces u_mf, as in the model; ``x`` sets the surface velocity to
    x u_mf (default: the reference run). ``P`` = P_top is the bed surface."""
    ut = u_top if x is None else x * u_mf
    return 1.0 / (1.0 - a * (ut * PATM / P - u_mf / r))


R200 = pymrm_results()
bed, sol, Lf_pymrm = R200["bed"], R200["sol"], R200["Lf"]
Lf_exact, Lf_ivp = bed.Lf_analytic(), bed.Lf_ivp()
EXCESS_SPREAD = R200["spread"]
EXCESS_EXACT = float((u_top - u_top * PATM / bed.P_bottom_exact()) / bed.mean_excess_velocity(u_mf))
LF_OVER_LMF = R200["Lf_over_Lmf"]
d_incompressible = a_exp * (u_top - u_e_meas)
LF_INCOMPRESSIBLE = eq1_single_uf()
EQ1_OVERPREDICTION = float(LF_INCOMPRESSIBLE / LF_OVER_LMF - 1.0)
P_MEAN = 0.5 * (PATM + P_BOT)
DELTA_SURFACE = float(bed.delta(PATM))
print(f"bubble fraction at the bed surface (largest in the bed): {DELTA_SURFACE:.3f}")
claims.value("delta_surface_ref", DELTA_SURFACE)
brk("u_e = u_mf/0.5 instead of u_mf/0.81", "delta_surface_ref",
    float(reference_bed(r=0.5)[0].delta(PATM)))


def eq1_deviation(P, x=None, a=a_exp):
    """Relative error of equation (1) with u_f read at pressure ``P``, against the
    closed-form height of the compressible bed."""
    bd, _ = reference_bed(x=x, a=a)
    return float(eq1_single_uf(x=x, P=P, a=a) * L_mf / bd.Lf_analytic() - 1.0)


EQ1_AT_MEAN, EQ1_AT_DISTRIBUTOR = eq1_deviation(P_MEAN), eq1_deviation(P_BOT)
X_EQ1 = (1.4, 1.6, 1.8, 2.0)                       # the whole bed bubbles in this range


def eq1_mean_pressure_worst(P=P_MEAN):
    """Largest error over X_EQ1 with u_f read at pressure ``P``."""
    return max(abs(eq1_deviation(P, x)) for x in X_EQ1)


EQ1_MEAN_WORST = eq1_mean_pressure_worst()
FACE_GAP = abs(sol["P_bottom"] - bed.P_bottom_exact()) / (w_mf * L_mf)
d_top, d_bot = bed.delta(sol["P_surface"]), bed.delta(sol["P_bottom"])
u_bot = u_top * PATM / sol["P_bottom"]

print(f"L_f  pymrm (n={N_REF}) = {Lf_pymrm / IN:.6f} in")
print(f"L_f  closed form    = {Lf_exact / IN:.6f} in")
print(f"L_f  solve_ivp      = {Lf_ivp / IN:.6f} in")
print(f"     closed form vs solve_ivp : below 1e-10 (here {abs(Lf_exact - Lf_ivp) / Lf_exact:.1e}); "
      f"the same end condition P(L_f) = P_top + w L_mf, integrated two ways")
print(f"     pymrm vs closed form     : {abs(Lf_pymrm - Lf_exact) / Lf_exact:.3e}")
print(f"distributor face pressure from compute_boundary_values minus P_top + w L_mf: "
      f"below 1e-9 of the bed pressure drop (here {FACE_GAP:.1e})")
print(f"\nL_f/L_mf compressible  = {LF_OVER_LMF:.5f}")
print(f"L_f/L_mf from eq. (1) with u_e in the place of u_mf and u_f read at the bed surface "
      f"= {LF_INCOMPRESSIBLE:.5f} ({EQ1_OVERPREDICTION:+.2%})")
EQ1_AS_PRINTED = eq1_single_uf(r=1.0)
print(f"L_f/L_mf from eq. (1) as printed, with u_mf and u_f at the surface = {EQ1_AS_PRINTED:.5f}")
print(f"  with u_f at the mean bed pressure {EQ1_AT_MEAN:+.2%}, at the distributor "
      f"{EQ1_AT_DISTRIBUTOR:+.2%}")
print("  error with u_f at the surface, by u_f/u_mf: "
      + ", ".join(f"{x}: {eq1_deviation(PATM, x):+.1%}" for x in X_EQ1))
print(f"  worst error with u_f at the mean bed pressure, u_f/u_mf = {X_EQ1[0]} to {X_EQ1[-1]}: "
      f"{EQ1_MEAN_WORST:.2%}")
print(f"\ndelta at the surface face     = {d_top:.5f}")
print(f"delta at the distributor face = {d_bot:.5f}   ratio {d_top / d_bot:.4f}")
print(f"(u_f - u_mf) surface {u_top - u_mf:.6f}  distributor {u_bot - u_mf:.6f}  "
      f"depth average {bed.mean_excess_velocity(u_mf):.6f} m/s")
print(f"  => the quantity in equation (3) varies by {EXCESS_SPREAD:.2%} across this bed "
      f"(face values; {EXCESS_EXACT:.2%} by quadrature of the closed form)")
print(f"Newton iterations at the root: {sol['nit']}")
print(f"\nexpansion ratio L_f/L_mf = {LF_OVER_LMF:.5f}: had Table 3's L meant L_f, the "
      f"inferred\n  dPke/dPmf of section 5b would all be {LF_OVER_LMF - 1:+.1%} high, and the "
      f"measured mean deviation is {cross.dev.mean():+.2%}. So L there is L_mf.")

claims.value("Lf_over_Lmf", LF_OVER_LMF)
claims.value("eq1_overprediction", EQ1_OVERPREDICTION, note="eq. (1) with u_e in the place of u_mf")
claims.value("eq1_as_printed_Lf_over_Lmf", EQ1_AS_PRINTED, note="eq. (1) with u_mf, u_f at the surface")
brk("eq. (1) coefficient 0.065 -> 0.078 (+20 %)", "eq1_as_printed_Lf_over_Lmf",
    eq1_single_uf(a=a_exp * 1.2, r=1.0))
claims.value("eq1_mean_pressure_worst", EQ1_MEAN_WORST,
             note="u_f read at the mean bed pressure, u_f/u_mf = 1.4 to 2.0")
claims.value("eq1_distributor_error", EQ1_AT_DISTRIBUTOR, note="u_f read at the distributor")
brk("u_f read at the bed surface instead of the mean pressure", "eq1_mean_pressure_worst",
    eq1_mean_pressure_worst(PATM))
brk("u_f read at the bed surface instead of the distributor", "eq1_distributor_error",
    eq1_deviation(PATM))
claims.value("excess_velocity_spread", EXCESS_SPREAD)
claims.value("pymrm_vs_closed_form", abs(Lf_pymrm - Lf_exact) / Lf_exact,
             note=f"first-order upwind at n = {N_REF}")
claims.bound("closed_form_vs_ivp", abs(Lf_exact - Lf_ivp) / Lf_exact, max=1e-10,
             basis="tolerance", note="solve_ivp rtol 1e-12")
claims.bound("distributor_face_identity", FACE_GAP, max=1e-9, basis="tolerance",
             note="summing the upwind equations gives P_bottom - P_inlet = w L_f (1 - mean delta), "
                  "which the inventory root sets to w L_mf; Newton and root tolerances")

# %%
# ---- the 70 F counterpart the Parameters section promises for EVERY velocity ratio.
# Only the gas properties change; the bed weight and eq. (1) do not depend on T.
R70 = pymrm_results(T=T_ROOM)
EXCESS_SPREAD_70F, LF_OVER_LMF_70F = R70["spread"], R70["Lf_over_Lmf"]
u_top_70 = R70["bed"].u_top
print(f"                                        200 F        70 F")
print(f"u_f/u_mf at the surface           {u_top / u_mf:11.4f} {u_top_70 / R70['u_mf']:11.4f}")
print(f"excess-velocity spread across bed {EXCESS_SPREAD:11.4%} {EXCESS_SPREAD_70F:11.4%}")
print(f"L_f/L_mf                          {LF_OVER_LMF:11.5f} {LF_OVER_LMF_70F:11.5f}")
claims.value("excess_velocity_spread_70F", EXCESS_SPREAD_70F)
claims.value("Lf_over_Lmf_70F", LF_OVER_LMF_70F)


def change_over_intercept(T, **kw):
    """Change of u_f across the bed as a fraction of u_e - u_mf at the mean ratio."""
    bd, umf = reference_bed(T=T, **kw)
    return float((bd.u_top - bd.u_top * bd.P_top / bd.P_bottom_exact()) / (bd.u_e - umf))


DU_OVER_INTERCEPT, DU_OVER_INTERCEPT_70F = (change_over_intercept(T) for T in (T_PAPER, T_ROOM))
print(f"\nchange of u_f across the bed, as a fraction of u_e - u_mf at the mean ratio: "
      f"{DU_OVER_INTERCEPT:.1%} (200 F), {DU_OVER_INTERCEPT_70F:.1%} (70 F)")
claims.value("uf_change_over_intercept", DU_OVER_INTERCEPT, note="reference run, air at 200 F")
claims.value("uf_change_over_intercept_70F", DU_OVER_INTERCEPT_70F, note="reference run, air at 70 F")
for _T, _m in ((T_PAPER, "uf_change_over_intercept"), (T_ROOM, "uf_change_over_intercept_70F")):
    brk(f"atmospheric datum x10 (bed pressure ratio {PRESSURE_RATIO:.3f} -> "
        f"{1 + w_mf * L_mf / (10 * PATM):.3f})", _m, change_over_intercept(_T, P_top=10 * PATM))

# %%
# the partial-bubbling window: bubbling at the top, none at the bottom
WIN_LO = 1.0 / R_MEAN
WIN_HI = PRESSURE_RATIO / R_MEAN
WINDOW_WIDTH = float(WIN_HI / WIN_LO - 1.0)
print(f"partial-bubbling window in u_f/u_mf (u_f read at the SURFACE): "
      f"[{WIN_LO:.4f}, {WIN_HI:.4f}]")
print(f"width {WINDOW_WIDTH:.2%}: exactly the bed's own pressure ratio, P_bot/P_top - 1 = "
      f"{PRESSURE_RATIO - 1:.2%}\n")


def partial_fraction(x=1.30, **kw):
    """Non-bubbling bottom fraction of the bed at a fixed u_f/u_mf = x (closed form)."""
    bd, _ = reference_bed(x=x, **kw)
    Ps, Lf_b = bd.P_switch(), bd.Lf_analytic()
    if Ps <= bd.P_top:                                # u <= u_e even at the surface
        return 1.0
    if Ps >= bd.P_bottom_exact():                     # u > u_e even at the distributor
        return 0.0
    return float(1.0 - bd.s_analytic(Ps) / Lf_b)


def branch_table(n=N_REF):
    rows = []
    for label, x in [("no bubbles anywhere", 1.15), ("at the lower switch", WIN_LO),
                     ("partial, window midpoint", 0.5 * (WIN_LO + WIN_HI)),
                     ("partial, fixed u_f/u_mf = 1.30", 1.30),
                     ("at the upper switch", WIN_HI), ("bubbling throughout", 1.66)]:
        bd, _ = reference_bed(x=x, n=n)
        Lf_b = bd.Lf_analytic()
        Lf_n = bd.Lf()
        rows.append(dict(case=label, u_over_umf=x, Lf_over_Lmf=Lf_b / L_mf,
                         non_bubbling_bottom_fraction=partial_fraction(x),
                         delta_mean=bd.solve(Lf_n)["delta"].mean(),
                         pymrm_vs_exact=abs(Lf_n - Lf_b) / Lf_b))
    return pd.DataFrame(rows)


branches = branch_table()
print(branches.to_string(index=False, float_format=lambda v: f"{v:14.6f}"))
PARTIAL_FRACTION = partial_fraction(1.30)
BRANCH_WORST = float(branches.pymrm_vs_exact.max())
print(f"\nboth branches and both switches solved at n = {N_REF}; worst pymrm-vs-exact "
      f"{BRANCH_WORST:.3e}")
claims.value("partial_bubbling_fraction_at_1p30", PARTIAL_FRACTION)
claims.value("partial_bubbling_window_width", WINDOW_WIDTH)
claims.value("shortfall_additive", SHORTFALL_ADD, note="1 - u_mf/u_e at the mean printed ratio")
claims.value("shortfall_multiplicative", SHORTFALL_MUL, note="u_e/u_mf - 1 at the mean printed ratio")
claims.value("window_lower_switch", WIN_LO, note="u_f/u_mf at the surface where bubbling starts")
claims.value("window_upper_switch", WIN_HI, note="u_f/u_mf at the surface where the bottom bubbles too")
_rf = 1.0                                           # equation (3): u_mf/u_e = 1
for _m, _b in (("shortfall_additive", 1.0 - _rf), ("shortfall_multiplicative", 1.0 / _rf - 1.0),
               ("window_lower_switch", 1.0 / _rf), ("window_upper_switch", PRESSURE_RATIO / _rf)):
    brk("u_mf/u_e forced to 1.0 (equation (3) as printed)", _m, _b)
claims.value("branch_worst_pymrm_vs_exact", BRANCH_WORST, note=f"first-order upwind at n = {N_REF}")
brk("u_mf/u_e forced to 1.0 (equation (3) as printed)", "partial_bubbling_fraction_at_1p30",
    partial_fraction(1.30, r=1.0))
brk(f"atmospheric datum x10 (bed pressure ratio {PRESSURE_RATIO:.3f} -> "
    f"{1 + w_mf * L_mf / (10 * PATM):.3f})", "partial_bubbling_fraction_at_1p30",
    partial_fraction(1.30, P_top=10 * PATM))
brk(f"atmospheric datum x10 (bed pressure ratio {PRESSURE_RATIO:.3f} -> "
    f"{1 + w_mf * L_mf / (10 * PATM):.3f})", "partial_bubbling_window_width",
    w_mf * L_mf / (10 * PATM))
brk("branch table on n = 50", "branch_worst_pymrm_vs_exact",
    float(branch_table(50).pymrm_vs_exact.max()))

# %%
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
s_ref = bed.x_c.ravel() * Lf_pymrm / IN
u_z = u_top * PATM / sol["P"]
ax[0].plot(sol["P"] / 1000, s_ref, "C0")
ax[0].invert_yaxis(); ax[0].set_xlabel("$P$, kPa"); ax[0].set_ylabel("depth below surface $s$, in.")
ax[0].set_title("pressure")
ax[1].plot(u_z / u_mf, s_ref, "C0", label=r"$u_f/u_{mf}$")
ax[1].axvline(u_e_meas / u_mf, color="C1", ls="--", label=r"$u_e/u_{mf}$, mean ratio")
ax[1].axvline(1.0, color="C3", ls=":", label=r"$u_{mf}$, eq. (3)")
ax[1].invert_yaxis(); ax[1].set_xlabel(r"$u/u_{mf}$, -"); ax[1].set_title("superficial velocity")
ax[1].legend(fontsize=7)
ax[2].plot(sol["delta"], s_ref, "C0")
ax[2].axvline(d_incompressible, color="C3", ls="--",
              label="eq. (1) with $u_e$, $u_f$ at the surface")
ax[2].invert_yaxis(); ax[2].set_xlabel(r"bubble fraction $\delta$, -")
ax[2].set_title("expansion"); ax[2].legend(fontsize=7)
plt.show()


# %% [markdown]
# **Three statements, all for this run, with the bed weight of Table 2.**
#
# 1. The quantity equation (3) is written in, the excess velocity $u_f - u_{mf}$,
#    is not a number. It varies by about a quarter between distributor and surface
#    in this deep bed at 200 °F, and by about a fifth at 70 °F. The gas velocity
#    changes across this bed by 64 % (200 °F) or 76 % (70 °F) of the difference
#    $u_e-u_{mf}$ that the mean intercept gives, so the expansion of the gas is smaller
#    than the intercept effect but not negligible beside it. A test of equation (3)
#    has to say where $u_f$ is evaluated.
# 2. Equation (1) with $u_e$ in the place of $u_{mf}$, and $u_f$ read at the bed surface,
#    over-predicts the expansion of this model by 4.2 % at the reference run; with $u_f$ at the mean bed pressure it is within about
#    0.2 % from 1.4 to $2u_{mf}$, and with $u_f$ at the distributor it is 3.8 % low. The
#    paper does not say where it reads $u_f$. The error of the surface reading grows
#    with velocity (printed above), because the change of $u_f$ across the bed is
#    proportional to $u_f$ and $L_f/L_{mf} = 1/(1-\delta)$ amplifies it. The
#    coefficient 0.065 belongs to $u_f-u_{mf}$; using it with $u_f-u_e$ is an
#    assumption. As printed, equation (1) gives $L_f/L_{mf} = 1.42$ for this run.
# 3. There is a band of superficial velocities, exactly as wide as the bed's own
#    pressure ratio, in which the top of the bed bubbles and the bottom does not.
#    With $u_f$ read at the surface the band starts at $u_e$, the threshold that the
#    Figure-3 intercepts are extrapolated to, and ends 10 % above it. The model has no $\Delta P_{ke}$, so it does not
#    give the curvature of Figure 3 itself, for which the paper names two causes:
#    particle rotation due to the wall, and gas expansion.
#
# ### 7. Where equation (4) stops meaning anything
#
# One more internal check, and it is the sharpest limit on the paper's own logic.
# Equation (1) is linear in $(u_f - u_{mf})$, so $\delta = 1$, a bed of pure
# bubbles, at a finite velocity. There the excess velocity $u_f - u_{mf}$ is
# $D_p^{0.5}/0.065$, which is *also* the bubble velocity equation (4) deduces. The
# two are the same number because $u_b = (u_f-u_{mf})/\delta$.

# %%
def eq4_limits(coeff=PRINTED["eq1_coefficient"], T=T_PAPER):
    """Per bead: eq. (4)'s bubble velocity, the velocity at which eq. (1) gives
    delta = 1, and how far Table 2's fastest run goes past it, for air at ``T``."""
    rows = []
    for b in sorted(t1.bead_no):
        dpb = float(t1[t1.bead_no == b].dp_micron.iloc[0]) * 1e-6
        ub_ft = np.sqrt(dpb / FT) / coeff                               # ft/s, eq. (4)
        umf_b = PRINTED[f"Re_mf_bead{b}"] * mu_air(T) / (dpb * rho_air(T))
        x_hi = excess_ratio(t2[t2.bead_no == b].G_lb_hr_ft2.max(), b, T)
        rows.append(dict(bead=int(b), u_b_eq4_ft_s=ub_ft, u_mf_ft_s=umf_b / FT,
                         u_at_delta_1_over_umf=1 + ub_ft * FT / umf_b,
                         max_run_u_over_umf=x_hi, overshoot=x_hi / (1 + ub_ft * FT / umf_b)))
    return pd.DataFrame(rows)


def wall_vs_bubble(coeff=PRINTED["eq1_coefficient"]):
    """Measured wall particle velocity against eq. (4)'s bubble velocity."""
    lim_ = eq4_limits(coeff).set_index("bead")
    up_max = t3.groupby("bead_no").up_ft_s.max()
    return pd.DataFrame([dict(bead=int(b), u_b_eq4_ft_s=lim_.u_b_eq4_ft_s[b],
                              u_p_max_measured_ft_s=float(up_max[b]),
                              ratio=float(up_max[b]) / lim_.u_b_eq4_ft_s[b]) for b in up_max.index])


lim = eq4_limits()
print(lim.to_string(index=False, float_format=lambda v: f"{v:14.4f}"))
EQ1_OVERSHOOT = float(lim.overshoot.max())
print(f"\nTable 2 pushes eq. (1) up to {EQ1_OVERSHOOT:.1f}x past the velocity at which it "
      f"predicts a bed of pure bubbles")
cmp = wall_vs_bubble()
print("\nmeasured wall particle velocity against the bubble velocity eq. (4) deduces:")
print(cmp.to_string(index=False, float_format=lambda v: f"{v:12.4f}"))
UP_OVER_UB = float(cmp.ratio.max())
print(f"\nparticles at the wall move up to {UP_OVER_UB:.2f}x faster than the bubbles that "
      f"are supposed to be dragging them")
claims.value("eq1_overshoot", EQ1_OVERSHOOT)
claims.value("eq1_overshoot_min", float(lim.overshoot.min()))
EQ1_OVERSHOOT_70F = float(eq4_limits(T=T_ROOM).overshoot.max())
print(f"the same largest ratio with air at 70 F: {EQ1_OVERSHOOT_70F:.1f}")
claims.value("eq1_overshoot_70F", EQ1_OVERSHOOT_70F)
claims.value("up_over_ub_eq4", UP_OVER_UB,
             note="exactly linear in eq. (1)'s coefficient, so its break row only rescales it")
_c12 = PRINTED["eq1_coefficient"] * 1.2
_lab = f"eq. (1) coefficient {PRINTED['eq1_coefficient']} -> {_c12:.3f} (+20 %)"
brk(_lab, "eq1_overshoot", float(eq4_limits(_c12).overshoot.max()))
brk(_lab, "eq1_overshoot_min", float(eq4_limits(_c12).overshoot.min()))
brk(_lab, "eq1_overshoot_70F", float(eq4_limits(_c12, T=T_ROOM).overshoot.max()))
brk(_lab, "up_over_ub_eq4", float(wall_vs_bubble(_c12).ratio.max()))

# %% [markdown]
# Equation (4) is the paper's cleanest-looking result, a bubble velocity that
# depends on nothing but particle size. It is obtained by dividing an expansion
# correlation by equation (3), and the expansion correlation is linear, so it
# must fail before $\delta$ reaches 1. The
# paper gives no range for it. The fastest runs of Table 2 lie 2.3 to 11.8 times above
# the velocity at which it predicts $\delta = 1$. And the paper's own Fastax
# measurements have particles at the wall moving several times faster than the
# bubbles equation (4) gives, which the authors touch on and never quantify. Their
# sentence, quoted exactly, is about the *number of collisions*, not the bubble
# velocity:
#
# > *"The dependence of the velocity of the discontinuous phase on $D_p^{0.5}$ will
# > affect this relationship in two ways. First, as the bubbles rise faster they
# > will move the particles correspondingly faster, and hence the number of
# > collisions from this effect should increase as $D_p^{0.5}$. This was partially
# > verified by the particle velocity measurements."*
#
# The clause this page needs is the first one, the velocity of the discontinuous
# phase goes as $D_p^{0.5}$, which is exactly what equation (4) asserts. The
# authors then check it against the particle velocities without putting the
# two numbers side by side; the table above does. The wall velocities come with the
# paper's own warning (p. 220): the filmed interval was short, and *"an unknown error
# could be introduced by using these as average velocities"*.

# %% [markdown]
# ## Validation
#
# Every number on the page is registered as a claim with how it is checked, and
# every claim has at least one row in the defect-injection table below that fails
# the claim's own check. The rows pass each defect through an argument or a
# physical parameter of the functions that computed the claim.
#
# ### The grid ladder and the two validation routes
#
# The finite-volume bed height is compared with the closed form and the
# Runge-Kutta route of the implementation section on six grids, at both assumed
# air temperatures. The reported numbers are the $n = 1600$ values; the observed
# order and the Richardson extrapolation (`pymrm.checks.observed_orders`) show that
# the ladder is in its asymptotic range. The excess-velocity spread from the face
# values is compared with the same quantity from the closed form, with the depth
# average of $u - u_{mf}$ taken by quadrature in $P$
# ($\int (u-u_{mf})\,\mathrm{d}s = \int (u-u_{mf})/(w_{mf}(1-\delta))\,\mathrm{d}P$),
# on every rung. The finest-rung difference is checked against the round-off and
# root-tolerance floor, so the order is not fitted to noise.

# %%
print("--- grid ladder on the pymrm solve (first-order upwind) ---")
NS = (50, 100, 200, 400, 800, 1600)
EPS = np.finfo(float).eps


def ladder(T=T_PAPER, xtol=1e-13, ns=NS):
    """L_f and the face-value excess spread on every rung."""
    return {n: pymrm_results(T=T, n=n, xtol=xtol) for n in ns}


LAD = ladder()
LAD70 = ladder(T_ROOM)
Lf_exact70 = R70["bed"].Lf_analytic()
EXACT70 = float((u_top_70 - u_top_70 * PATM / R70["bed"].P_bottom_exact())
                / R70["bed"].mean_excess_velocity(R70["u_mf"]))
OO = observed_orders(lambda n: LAD[n]["Lf"], NS)
lad = pd.DataFrame(dict(n=NS, Lf_in=[LAD[n]["Lf"] / IN for n in NS],
                        Lf_err_vs_closed_form=[abs(LAD[n]["Lf"] - Lf_exact) / Lf_exact for n in NS],
                        order=[np.nan, np.nan] + list(OO["orders"]),
                        spread_vs_quadrature_200F=[abs(LAD[n]["spread"] - EXCESS_EXACT) for n in NS],
                        spread_vs_quadrature_70F=[abs(LAD70[n]["spread"] - EXACT70) for n in NS],
                        Lf_err_70F=[abs(LAD70[n]["Lf"] - Lf_exact70) / Lf_exact70 for n in NS]))
print(lad.to_string(index=False, float_format=lambda v: f"{v:12.4g}"))
UPWIND_ORDER = float(OO["orders"][-1])
RICH_DEV = float(abs(OO["extrapolated"] - Lf_exact) / Lf_exact)
FINEST = abs(LAD[NS[-1]]["Lf"] - LAD[NS[-2]]["Lf"]) / Lf_exact
FLOOR = max(NS[-1] * EPS, 1e-13 / Lf_exact)        # round-off, and the root tolerance
SPREAD_GAP = max(abs(EXCESS_SPREAD - EXCESS_EXACT), abs(EXCESS_SPREAD_70F - EXACT70))
print(f"\nobserved order (finest triple)       {UPWIND_ORDER:.4f}")
print(f"Richardson limit vs closed form      below 1e-7 (here {RICH_DEV:.1e})")
print(f"finest difference / round-off floor  {FINEST / FLOOR:.1e}")
print(f"spread from face values vs quadrature, worst of 200 F and 70 F at n = {N_REF}: "
      f"below 1e-6 (here {SPREAD_GAP:.1e})")
claims.bound("upwind_order", UPWIND_ORDER, min=0.95, max=1.05, basis="theory",
             note="first-order upwind on a first-order equation")
claims.bound("grid_finest_over_roundoff", FINEST / FLOOR, min=1e3, basis="theory",
             note="finest-rung difference against max(n eps, root tolerance / L_f)")
claims.bound("richardson_vs_closed_form", RICH_DEV, max=1e-7, basis="theory",
             note="second-order remainder of a first-order Richardson extrapolation")
_CELL_GAP = abs(pymrm_results(at="cells")["spread"] - EXCESS_EXACT)
claims.bound("excess_spread_vs_quadrature", SPREAD_GAP, max=1e-6, basis="chosen",
             note="face values and the trapezoidal depth average against quadrature of the "
                  f"closed form; the cell-value reading is {_CELL_GAP:.1e} off")
_lx = {n: pymrm_results(n=n, xtol=1e-4)["Lf"] for n in NS}
_labx = "root tolerance xtol = 1e-4 m on every rung"
_N_SHORT = 3 * NS[-1] // 4        # the finest rung refined by 1.5 while labelled 2
brk(f"finest rung solved on n = {_N_SHORT} but labelled n = {NS[-1]}", "upwind_order",
    float(observed_orders(lambda n: LAD[n]["Lf"] if n < NS[-1]
                          else pymrm_results(n=_N_SHORT)["Lf"], NS)["orders"][-1]))
brk(_labx, "grid_finest_over_roundoff",
    abs(_lx[NS[-1]] - _lx[NS[-2]]) / Lf_exact / max(NS[-1] * EPS, 1e-4 / Lf_exact))
_oc = observed_orders(lambda n: pymrm_results(n=n)["Lf"], (25, 50, 100))
brk("Richardson extrapolation from the ladder 25, 50, 100", "richardson_vs_closed_form",
    abs(_oc["extrapolated"] - Lf_exact) / Lf_exact)
brk("spread read at the first and last cell values with a cell mean (at='cells')",
    "excess_spread_vs_quadrature", _CELL_GAP)

# %%
# ----- defect injection on the pymrm section: each row passes the defect through
# an argument or a physical parameter of the same functions that made the claims.
_dat = f"atmospheric datum x10 (bed pressure ratio {PRESSURE_RATIO:.3f} -> " \
       f"{1 + w_mf * L_mf / (10 * PATM):.3f})"
_c12 = PRINTED["eq1_coefficient"] * 1.2
_coef = f"eq. (1) coefficient {PRINTED['eq1_coefficient']} -> {_c12:.3f} (+20 %)"
_ROWS = [("u_mf/u_e forced to 1.0 (equation (3) as printed)", dict(r=1.0)),
         (_dat, dict(P_top=10 * PATM)),
         (_coef, dict(a=a_exp * 1.2)),
         (f"inlet Dirichlet set to P_bot = {P_BOT:.0f} Pa instead of P_top", dict(P_inlet=P_BOT)),
         ("upwind direction reversed, v = -1", dict(v=-1.0))]
for _lab, _kw in _ROWS:
    try:
        _R = pymrm_results(**_kw)
    except Exception as exc:                          # noqa: BLE001
        for _m in ("Lf_over_Lmf", "excess_velocity_spread"):
            brk(f"{_lab} [solve fails: {type(exc).__name__}]", _m, np.nan)
        continue
    brk(_lab, "Lf_over_Lmf", _R["Lf_over_Lmf"])
    brk(_lab, "excess_velocity_spread", _R["spread"])
    if "P_inlet" in _kw:
        brk(_lab, "distributor_face_identity",
            abs(_R["sol"]["P_bottom"] - PATM - w_mf * L_mf) / (w_mf * L_mf))
_Rz = pymrm_results(outlet_bc={"a": 1, "b": 0, "d": 0})
brk("zero-gradient outlet, distributor pressure read as the last cell value "
    "instead of compute_boundary_values", "distributor_face_identity",
    abs(float(_Rz["sol"]["P"].ravel()[-1]) - PATM - w_mf * L_mf) / (w_mf * L_mf))
_Rc = pymrm_results(a=a_exp * 1.2)
brk(_coef, "eq1_overprediction", eq1_single_uf(a=a_exp * 1.2) / _Rc["Lf_over_Lmf"] - 1)
_R70d = pymrm_results(T=T_ROOM, P_top=10 * PATM)
brk(_dat + " at 70 F", "excess_velocity_spread_70F", _R70d["spread"])
brk(_coef + " at 70 F", "Lf_over_Lmf_70F", pymrm_results(T=T_ROOM, a=a_exp * 1.2)["Lf_over_Lmf"])
_b50, _ = reference_bed(n=50)
brk("grid coarsened to n = 50", "pymrm_vs_closed_form", abs(_b50.Lf() - Lf_exact) / Lf_exact)
brk("solve_ivp rtol 1e-6 instead of 1e-12", "closed_form_vs_ivp",
    abs(bed.Lf_ivp(rtol=1e-6) - Lf_exact) / Lf_exact)

# A 10 % higher atmospheric datum, as a change relative to the reference bed.
def datum_changes(factor):
    _R = pymrm_results(P_top=factor * PATM)
    return (_R["spread"] / EXCESS_SPREAD - 1.0, _R["Lf_over_Lmf"] / LF_OVER_LMF - 1.0)


DATUM_SPREAD_CHANGE, DATUM_LF_CHANGE = datum_changes(1.1)
claims.value("datum_plus10_spread_change", DATUM_SPREAD_CHANGE,
             note="relative change of the excess-velocity spread for a 10 % higher datum")
claims.value("datum_plus10_Lf_change", DATUM_LF_CHANGE,
             note="relative change of L_f/L_mf for a 10 % higher datum")
_dx10 = datum_changes(10.0)
brk("atmospheric datum x10 instead of +10 % (relative change of the spread)",
    "datum_plus10_spread_change", _dx10[0])
brk("atmospheric datum x10 instead of +10 % (relative change of L_f/L_mf)",
    "datum_plus10_Lf_change", _dx10[1])

print(f"{'injected defect':<92} {'claim':<36} {'clean':>11} {'broken':>11}  caught")
for row, metric, clean, broken, caught in BREAK:
    shown = f"(here {clean:.2g})" if claims.metrics[metric]["kind"] == "bound" else f"{float(clean):11.5g}"
    print(f"{row[:92]:<92} {metric[:36]:<36} {shown:>11} {float(broken):11.5g}  {'yes' if caught else 'NO'}")
_caught = {m for _, m, _, _, c in BREAK if c}
_open = sorted(k for k in claims.metrics if k not in _caught and not claims.metrics[k].get("structural"))
print(f"\n{len(BREAK)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least one row; "
      f"structural: {', '.join(k for k in claims.metrics if claims.metrics[k].get('structural')) or 'none'}; "
      f"open: {', '.join(_open) or 'none'}")
print("rows that do not fail their claim: "
      + ("; ".join(f"{r} -> {m}" for r, m, _, _, c in BREAK if not c) or "none"))

# The moves the commentary below refers to, printed rather than typed.
_mv = {(r, m): b for r, m, _, b, _ in BREAK}
print(f"\natmospheric datum x10 moves  Lf_over_Lmf {LF_OVER_LMF:.5f} -> {_mv[(_dat, 'Lf_over_Lmf')]:.5f} "
      f"({_mv[(_dat, 'Lf_over_Lmf')] / LF_OVER_LMF - 1:+.2%})")
print(f"                             excess_velocity_spread {EXCESS_SPREAD:.5f} -> "
      f"{_mv[(_dat, 'excess_velocity_spread')]:.5f} "
      f"({_mv[(_dat, 'excess_velocity_spread')] / EXCESS_SPREAD - 1:+.1%})")
_r1 = "u_mf/u_e forced to 1.0 (equation (3) as printed)"
_R11 = pymrm_results(P_top=1.1 * PATM)
print(f"atmospheric datum +10 % moves Lf_over_Lmf {LF_OVER_LMF:.5f} -> {_R11['Lf_over_Lmf']:.5f} "
      f"({DATUM_LF_CHANGE:+.2%}), "
      f"excess_velocity_spread {EXCESS_SPREAD:.5f} -> {_R11['spread']:.5f} "
      f"({_R11['spread'] / EXCESS_SPREAD - 1:+.1%})")
print(f"u_mf/u_e forced to 1 moves   excess_velocity_spread {EXCESS_SPREAD:.5f} -> "
      f"{_mv[(_r1, 'excess_velocity_spread')]:.5f}: a compressibility ratio, nearly blind to u_e")

# %% [markdown]
# **Reading the break table.** The count line under it is printed by the code:
# every claim is failed by at least one row, and the rows that do not fail the claim
# they are listed against are kept because they measure an insensitivity the page
# relies on. The arithmetic rows touch only the identity they belong to; the
# Table-3 diameter rows leave every pymrm claim untouched, and the pymrm rows leave
# every transcription claim untouched.
#
# **The two rows on bead 4's diameter.** A $+2$ % diameter *lowers*
# `table3_worst_dev_beads34`, because bead 4's own rows already imply a diameter
# above the printed one (section 2), so $+2$ % walks towards the implied value. A
# row that makes the agreement look better proves nothing about whether the check
# would flag a wrong constant, so the $-2$ % row carries the demonstration and
# both are shown.
#
# **What the pymrm claims are and are not sensitive to.**
#
# - The atmospheric datum moves `Lf_over_Lmf` by a few per cent (printed above),
#   inside that claim's 5 % tolerance, because the bed height is fixed by the
#   solids inventory and the pressure only redistributes $\delta$. It collapses
#   `excess_velocity_spread` by an order, because that quantity *is* the
#   compressibility. Neither claim alone covers the pymrm section.
# - `excess_velocity_spread` is nearly blind to $u_e$ and to equation (1)'s
#   coefficient (printed above): it is a compressibility ratio, and both nearly
#   cancel out of it. The wrong inlet value and the reversed upwind direction are
#   the assembly defects that move it.
# - `distributor_face_identity` holds under every physical change (it is a
#   discrete conservation statement); a wrong inlet value breaks it, and so does reading
#   the distributor pressure from the last cell under a zero-gradient outlet.
#
# **What the Table 3 claims cannot see.**
#
# - `fig5_null_gain` does not flag the bead-2 defect. An 8 % error in one diameter
#   moves it by 3 %, and the metric stays inside its 5 % tolerance. A larger error,
#   for example 30 % for bead 2, moves it by 9 % and out of the tolerance. The bead-2
#   defect is found by the recomputation, not by the collapse.
# - `fig5_null_gain` also cannot detect a transcription error in the
#   $\Delta P_{ke}/L$ column itself: section 5b measures the drift from a $+30$ %
#   error in each single cell, and most of them sit inside the claim's own 5 %
#   tolerance. `dPke_cross_check_rms` and `table3_line_worst_residual` are the claims
#   that such an error moves, and some of its cells are injected above.
#
# **Which claims compare two printed quantities.** Only the bed-weight claims, the two
# Table 3 recomputation claims and the two checks on the $\Delta P_{ke}/L$ column compare
# two printed quantities that could disagree. They test the tables and the reading of
# the digits; the bed-weight column is probably calculated and the $\Delta P_{ke}/L$
# column probably comes from fitted lines, so they are not comparisons of two
# measurements. The rest are
# derived quantities whose break rows show sensitivity to an input, which is worth
# having and is not the same thing. `up_over_ub_eq4` is the extreme case: it is
# exactly linear in equation (1)'s coefficient, so its break row returns the value
# times 1.2.
#
# **Two quantities chosen so that they can fail.** The non-bubbling bottom
# fraction is evaluated at a fixed $u_f/u_{mf} = 1.30$, not at the middle of the
# partial-bubbling window, where it is about one half whatever the physics does
# (the branch table shows it); at the fixed velocity, forcing $u_{mf}/u_e$ to 1 or
# raising the datum drives it to zero. The bed-weight identity is tested on beads
# 1, 2, 4 and 5 only: bead 3's void fraction is computed from the identity, so its
# agreement (printed in section 1) is the rounding of the recovered value to three
# figures and nothing else.

# %%
# Numbers stated in the Markdown cells, each checked against its claim.
PROSE = [("15 %", "ue_excess_min"), ("45 %", "ue_excess_max"),
         ("0.79 %", "table3_worst_dev_beads34"), ("0.0160", "table3_bead2_dp_implied_in"),
         ("0.71 %", "table1_unit_consistency"), ("1.51", "umf_exponent"),
         ("1.39", "umf_power_law_worst_factor"), ("2.1", "local_exponent_beads3to2"),
         ("1.4", "local_exponent_beads4to3"), ("18 %", "excess_at_2umf_lowest_ue"),
         ("82 %", "excess_at_2umf_highest_ue"),
         ("0.8", "local_exponent_beads2to1"), ("15", "dp_range_ratio"),
         ("1.26", "printed_ratio_spread"), ("3.7", "lgb_range_ratio"), ("10.5", "eq1_overshoot_70F"), ("155", "lgb_size_min_um"), ("569", "lgb_size_max_um"), ("5 %", "Y_at_10umf_excess_lowest_ratio"), ("1.42", "eq1_as_printed_Lf_over_Lmf"), ("0.19", "delta_surface_ref"), ("11.8", "eq1_overshoot"), ("2.3", "eq1_overshoot_min"), ("0.47", "fig5_n_interval_lo"),
         ("0.77", "fig5_n_interval_hi"), ("3 %", "fig5_half_cost"), ("3 %", "fig5_null_gain_shift_b2_found"), ("9 %", "fig5_null_gain_shift_b2_30"),
         ("31 %", "postulate_excess_at_2umf"), ("under 3 %", "Y_at_10umf_excess"),
         ("5.4 %", "bead3_pin_13p8_dev"), ("0.35 %", "bead3_others_worst_dev"),
         ("10 %", "partial_bubbling_window_width"), ("20.5 %", "excess_velocity_spread_70F"),
         ("25.8 %", "excess_velocity_spread"),
         ("64 %", "uf_change_over_intercept"), ("76 %", "uf_change_over_intercept_70F"),
         ("4.2 %", "eq1_overprediction"), ("-3.8 %", "eq1_distributor_error"),
         ("0.2 %", "eq1_mean_pressure_worst"), ("0.001", "table3_line_worst_residual"),
         ("1.02", "own_line_ratio_bead2"), ("0.99", "own_line_ratio_bead3"),
         ("1.01", "own_line_ratio_bead4")]
for _lit, _name in PROSE:
    claims.says(_lit, _name)
print(f"{len(PROSE)} prose literals checked against {len({n for _, n in PROSE})} claims")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

# %% [markdown]
# ## What pymrm adds
#
# **On most of the results, nothing.** The bed-weight check, the Table 3 recomputation
# and the factor $Y$ are arithmetic on printed numbers. There is no operator, no grid and
# no Newton solve in them.
#
# What the page adds to the paper is three things.
#
# **The variation of the gas velocity that the authors name and do not compute.** They
# write that the gas must expand through the bed and that this, with the rotation of
# particles due to the wall, would curve Figure 3 near the abscissa. In the deep
# bed of bead 3's lowest run ($1.66u_{mf}$ at 200 °F, $1.96u_{mf}$ at 70 °F) the excess
# velocity $u_f - u_{mf}$ varies by about a quarter between distributor and surface at the
# paper's stated 200 °F and by about a fifth at 70 °F. And
# there is a band of superficial velocities, exactly as wide as the bed's pressure ratio,
# in which the top of the bed bubbles and the bottom does not. The model has no
# $\Delta P_{ke}$, so the curvature of Figure 3 itself is not computed.
#
# **The size of the error in equation (3).** The paper distinguishes $u_e$ from $u_{mf}$
# and prints their ratio; this page turns the ratio into the factor $Y$. The error
# propagates: $\delta = (u_0-u_{mf})/u_b$ on the `E2.1` page, and every conversion
# computed from it, takes $u_{mf}$ for $u_e$. $Y$ rests on Lewis, Gilliland and Bauer's
# four particle sizes and on a constant dense-phase flow, which nothing here tests.
#
# **A range of validity for equation (4).** The bubble velocity
# $D_p^{0.5}/0.065$ looks like the paper's cleanest result.
# It is an expansion correlation divided by equation (3), the correlation is
# linear in $(u_f-u_{mf})$, and it reaches $\delta = 1$ when the excess velocity
# $u_f-u_{mf}$ equals that bubble velocity.
# The fastest runs of Table 2 lie 2.3 to 11.8 times above the velocity at which it
# predicts $\delta = 1$.
#
# The pymrm machinery earns its place on the gas expansion only, and not as the only
# route: the equation separates, so the closed form gives these numbers and agrees
# with `solve_ivp` to round-off. The finite-volume solve is the one route that does not
# assume $P(L_f) = P_\text{top} + w L_{mf}$; it recovers it from the discrete
# equations (the `distributor_face_identity` claim). It is also the template for the
# case where the equation stops separating, for example a pressure-dependent
# property, and it needs both branches, both switches and a grid ladder to be trusted.

# %% [markdown]
# ## Reuse
#
# **If you are about to use $\delta = (u_0-u_{mf})/u_b$**, which is what many
# bubbling-bed models start from, the number to carry from this page is $Y$. At
# $u_0 = 2u_{mf}$ equation (3) assigns 31 % more gas to the bubbles than the mean
# printed ratio allows (18 % to 82 % for the single ratios), if the dense phase keeps the constant flow $u_e$. On the same
# assumption the error at $10u_{mf}$ is under 3 % for the mean ratio and 5 % for the lowest one, but nothing on this page tests that
# assumption, so do not take equation (3) as accurate at high velocity on this evidence.
# Two things follow:
#
# - a conversion computed from the two-phase split at low excess velocity comes out too
#   low if the intercepts are right, because the split sends too much gas through the
#   bubbles (first-order reaction, with the same bubble volume, exchange coefficient and
#   solids);
# - a bubble size *fitted* through this split absorbs the error. `E2.1`'s
#   bubble diameter is a fitted effective diameter, and its page says so. Do not
#   read a $Y$-corrected $d_b$ as a physical bubble.
#
# The ratios are for particles of 155 to 569 µm. The paper bases its work on particles
# *"within a limited range of sizes"* and limits *"all statements and conclusions"* to
# these conditions (p. 220). Geldart (1973, p. 286) says that in group B powders, which
# contain most materials of mean size 40 to 500 µm and density 1.4 to 4 g/cm³, bubbles start
# to form *"at or only slightly above minimum fluidization velocity"*. Where bubbling
# starts closer to $u_{mf}$ than these ratios say, $Y$ is closer to 1. Use a measured
# start of bubbling for your own particles if you have one.
#
# **If you are extracting numbers from a 1950s scan**, the transferable method here
# is the arithmetic pin. Four digits of Table 2 were decided not by looking harder
# at the pixels but by the constraint the table imposes on itself: $\Delta
# P_{mf}/L_{mf}$ must be constant for a given bead size, so 13.0 and 13.8 are not
# equally plausible readings, 13.8 puts that ratio 5.4 % off a quantity the other
# fifteen bead-3 runs agree on to within 0.35 %. Where no such constraint exists, the whole
# $\Delta P_{ke}/\Delta P_{mf}$ column, the cells are **empty**, not guessed.
#
# **If you are modelling a deep bed at low excess velocity**, the compressibility
# correction here is small in absolute terms and large in relative ones. A tenth of
# an atmosphere across the bed is a 10 % change in $u_f$ and a 20.5 % (70 °F) to
# 25.8 % (200 °F) change in $u_f - u_{mf}$ for the same run. The relative figure
# depends on how far above $u_{mf}$ you are, so it is the one to recompute for your
# own case rather than carry across. The `CompressibleBed` class in `model.py` is
# the whole of it: for another expansion law, override `delta`; `solve`, `Lf` and
# `Lf_ivp` then carry over, but `Lf_analytic` and `mean_excess_velocity` hold for
# equation (1) only and give wrong numbers without a warning. The law must fall with
# pressure and stay below 1.
#
# **What this page cannot conclude.**
#
# - **It cannot locate $u_e$ for Toomey and Johnstone's own beads.** The four
#   printed ratios come from Lewis, Gilliland and Bauer's four particle sizes, not
#   from the five bead sizes tabulated here, the paper says so explicitly, because
#   only their data *"extend to low enough velocities to obtain an accurate
#   indication of the point of intersection"*, and Figure 3 separates the two sets
#   in its own legend. This is stated in the title cell, in section 4 and in
#   `README.md` as well as here, because a reader who takes away *"their own beads
#   refute their own equation"* has been misled. Section 4 fits equation (11) to these
#   beads anyway: Table 2 leaves too few legible cells, and the lines behind Table 3
#   appear to be drawn through the calculated $u_{mf}$. The $Y$ curve on this page is
#   therefore a statement about equation (3), not about these beds.
# - **It does not test why the intercept sits above $u_{mf}$.** The paper's explanation is
#   that the bed first expands as a single phase, up to a void fraction of about 0.46
#   (which it takes from Ergun and Orning), and only then forms bubbles (pp. 221-222).
#   Nor does it show that the intercept is the onset of bubbles: Leva's objection
#   (section 4) stands beside Toomey's reply.
# - **It cannot tell whether the dense-phase flow stays constant.** The paper reports no
#   measured bubble flow, and the straight lines fit a fixed share as well (section 4).
# - **It cannot test the paper's energy-dissipation argument.**
#   Equations (5) to (10) end in $\Delta P_{ke}$, which this page does not model.
#   The paper leaves its heat-transfer data to a later paper (p. 220).
# - **Tier 2, not 6.** Unlike `E2.1`, this page works with numbers from an experimental
#   paper: tables and intercepts read off a microfilm scan. Some of the columns are
#   probably calculated or fitted (sections 1 and 4), and no independent dataset was
#   brought in. (`docs/data-strategy.md`
#   makes tier 2 *"tables printed in papers"* and tier 6 *"synthetic/reference
#   solution"*; the front matter of this notebook carries `data:tier2`.)

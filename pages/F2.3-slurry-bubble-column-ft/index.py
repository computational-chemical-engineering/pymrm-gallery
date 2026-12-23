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
# title: "A Fischer–Tropsch slurry bubble column: a misprinted prefactor, and a rate three times the measured one"
# description: "Maretto and Krishna's 7 m slurry column: large bubbles in plug flow over a well-mixed slurry. Their conversions are reproduced only with the printed rate prefactor divided by 10⁶ and with a rate measured in moles of CO plus H₂ used as moles of CO, three times the measured activity; the model follows their Figure 6 at 35 vol % solids and lies increasingly above it at lower solids."
# categories: [sec:F, struct:S7, struct:S8, tier:T1, data:tier4, phase:gas-liquid-solid]
# date: 2026-07-30
# ---
#
# # A Fischer–Tropsch slurry bubble column: a misprinted prefactor, and a rate three times the measured one
#
# **Catalog ID:** `F2.3` · **Structures:** `S7` (multiphase coupling), `S8` (reactor
# plus transport) · **Tier:** T1
#
# A commercial Fischer–Tropsch slurry reactor is 7 m across and 30 m tall, and the
# gas inside it travels two different ways. Small bubbles drift with the slurry and
# stay long enough to equilibrate with it. Large bubbles rise through the column in
# plug flow, and they shrink as the syngas they carry is converted.
#
# **Maretto and Krishna's (1999) model of that reactor, at 240 °C, 30 bar and 30 vol %
# solids in the slurry, converts 93.5 % of the syngas at a gas velocity of 0.12 m/s and
# 65.8 % at 0.40 m/s, where the authors' own curve (their Figure 6) shows 92 % and 62 %.
# It does so only with their use of the kinetics: the printed rate prefactor divided by
# $10^6$, and a rate that was measured as moles of CO plus H₂ entered as moles of CO, which
# is three times the measured activity. With the rate as measured the same column converts
# 73.1 % and 24.3 %. At 35 vol % solids the model follows the authors' curve within 0.3
# percentage points; at lower solids it lies above it, by up to 13.5 percentage points at 20 vol %,
# for a reason this page does not find. Every reactor comparison is model against model.**
#
# The whole reactor, gas profiles and liquid concentrations together, is one Newton
# solve on pymrm operators, checked against an independent ODE route. The holdup
# correlations are compared with the measured holdup of the paper's Figures 2 and 3.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.23.11"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "F2.3-slurry-bubble-column-ft"  # equals the page directory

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
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from pymrm.checks import find_roots, observed_orders
from gallery_utils import load_data, load_meta, load_claims, cite_data, Claims
from model import (D_L_PRINTED, NU_MEASURED, PARAMS, ColumnSolution, Operating, SlurryColumn,
                   hydrodynamics, reactor_ode)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
EPS = np.finfo(float).eps
BREAK = []   # (injected defect, claim, clean value, broken value, caught)


def brk(row, metric, broken):
    """One injected defect: ``broken`` is what claim ``metric`` becomes with it."""
    caught = claims.breaks(row, metric, broken)
    BREAK.append((row, metric, claims[metric], broken, caught))

# %% [markdown]
# ## Background
#
# The two-bubble-class picture comes from `F1.4`: above the regime transition a
# churn-turbulent column carries a **dilute phase** of fast large bubbles and a
# **dense phase** of slurry with small bubbles entrained in it.
#
# For a *slurry* reactor two things change. Catalyst particles promote
# coalescence, which destroys small bubbles: the dense-phase holdup falls as
# solids are added, and by about 38 vol % solids the small-bubble population is
# gone (the paper's eq. 7). Pressure works the other way: a commercial reactor runs
# at 30 bar, where the gas is 7 kg/m³ rather than 1.3, which delays the transition
# and puts *more* gas into small bubbles (eq. 11).
#
# The reactor model couples three things: large bubbles in plug flow, small
# bubbles and slurry treated as well mixed, and Fischer–Tropsch kinetics on
# cobalt. A distributed phase exchanging with lumped phases is the `S7`/`S8`
# structure.

# %% [markdown]
# ## The published model
#
# **Hydrodynamics** (eqs. 6 to 11). Small-bubble holdup falls linearly with the
# solids fraction $\varepsilon_s$ and rises with gas density; their rise velocity
# grows with $\varepsilon_s$:
#
# $$
# \varepsilon_{df} = \varepsilon_{df,\mathrm{ref}}
# \left(\frac{\rho_G}{\rho_{G,\mathrm{ref}}}\right)^{0.48}
# \left(1 - \frac{0.7}{\varepsilon_{df,\mathrm{ref}}}\varepsilon_s\right),
# \qquad
# V_{\mathrm{small}} = V_{\mathrm{small,ref}} + 0.8\,\varepsilon_s,
# $$
#
# $$
# U_{df} = \varepsilon_{df} V_{\mathrm{small}},\qquad
# \varepsilon_b = 0.3\,\min(D_T, 1)^{-0.18}\,(U-U_{df})^{0.58},\qquad
# \varepsilon = \varepsilon_b + \varepsilon_{df}(1-\varepsilon_b),
# $$
#
# with $\varepsilon_{df,\mathrm{ref}} = 0.27$ and $V_{\mathrm{small,ref}} = 0.095$
# m/s for paraffin oil. Eq. 9's coefficient is 0.3 here, against 0.268 in `F1.4`'s
# eq. 19 (Krishna and Ellenberger 1996, fitted to gas-liquid systems); this paper
# states eq. 9 for slurries above $\varepsilon_s = 0.16$. The diameter dependence
# is capped at $D_T = 1$ m.
#
# **Mass transfer** is tied to holdup (eqs. 13, 14):
# $(k_La)_{\mathrm{large}} = 0.5\,\varepsilon_b\sqrt{D_L/D_{L,\mathrm{ref}}}$ and
# $(k_La)_{\mathrm{small}} = 1.0\,\varepsilon_{df}\sqrt{D_L/D_{L,\mathrm{ref}}}$, with
# $D_{L,\mathrm{ref}} = 2\times10^{-9}$ m²/s and the solubility $m$ defined by
# $c_G = m\,c_L$.
#
# **Kinetics** are Yates and Satterfield's on cobalt (eqs. 1 to 3), with the
# partial pressures in equilibrium with the liquid:
#
# $$-R_{\mathrm{CO+H_2}} = \frac{a\,p_{\mathrm{H}_2}p_{\mathrm{CO}}}{(1+b\,p_{\mathrm{CO}})^2}.$$
#
# **Reactor** (eqs. 15 to 21). Large bubbles in plug flow at superficial velocity
# $U - U_{df}$, small bubbles and slurry well mixed:
#
# $$
# \frac{d}{dz}\Big[(U-U_{df})\,c_{G,i}\Big]
# = -(k_La)_{i,\mathrm{large}}\left(\frac{c_{G,i}}{m_i} - c_{L,i}\right),
# \qquad
# U_{df}\big(c^{\,i}_{G,i} - c_{G,i}^{\,\mathrm{small}}\big)
# = (k_La)_{i,\mathrm{small}}\left(\frac{c_{G,i}^{\,\mathrm{small}}}{m_i} - c_{L,i}\right) H,
# $$
#
# and per species a liquid balance (eqs. 19 and 20): the large-bubble transfer
# integrated over the height, plus the small-bubble transfer, equals
# $H\,\nu_i\,w_{\mathrm{cat}}\,R$, with $\nu_{\mathrm{CO}} = 1$ and
# $\nu_{\mathrm{H_2}} = 2$ and $w_{\mathrm{cat}} = \varepsilon_L\varepsilon_s\rho_p$ the
# catalyst per reactor volume. The large bubbles contract as syngas converts
# (eq. 21):
#
# $$U-U_{df} = (U^i-U_{df})(1+\alpha\,\chi),\qquad \alpha = -0.648 .$$
#
# **What $\chi$ is.** The paper calls it the syngas conversion. Read as the molar
# conversion of the large-bubble syngas, $\chi = 1 - (U-U_{df})\,r/(U^i-U_{df})$
# with $r = \sum_i c_{G,i}/\sum_i c^{\,i}_{G,i}$, eq. 21 closes to
# $(U-U_{df})/(U^i-U_{df}) = (1+\alpha)/(1+\alpha r)$. Read as $\chi = 1 - r$, a
# concentration ratio, it gives $1 + \alpha(1-r)$ instead. The page uses the molar
# reading, the only one under which the conversion leaving the column is the
# conversion eq. 21 was evaluated at, and measures what the other gives.
#
# | symbol | meaning | in the code |
# |---|---|---|
# | $c_{G,i}/c^{\,i}_{G,i}$ | large-bubble gas, relative to the feed | `y`, shape `(n, 2)` |
# | $m_i c_{L,i}/c^{\,i}_{G,i}$ | liquid, as the gas in equilibrium with it | `x`, shape `(2,)` |
# | $(U-U_{df})\,c_{G,i}/[(U^i-U_{df})c^{\,i}_{G,i}]$ | large-bubble molar flux | `q = s(r) y` |
# | $(k_La)_i/m_i$ | large- and small-bubble exchange | `Operating.K`, `Operating.K_s` |
# | $\varepsilon_L\varepsilon_s\rho_p$ | catalyst per reactor volume | `Operating.cat` |

# %% [markdown]
# ## Parameters and assumptions
#
# Table 1 of the paper: $T$ = 240 °C, $P$ = 30 bar, $D_T$ = 7 m, $H$ = 30 m,
# catalyst partial density 647 kg/m³, contraction factor $\alpha = -0.648$ at 5
# vol % inert. Solubilities $m_{\mathrm{CO}} = 2.478$ and $m_{\mathrm{H}_2} = 2.964$,
# diffusivities $17.2$ (CO) and $45.5 \times 10^{-9}$ m²/s (H₂). Feed H₂/CO = 2, the
# consumption ratio, so CO, H₂ and syngas conversions coincide. The feed is an
# ideal gas at $P$ and $T$ with 5 % inert.
#
# Assumptions taken from the paper: isothermal, no particle or liquid-solid
# resistance, $U_{df}$ constant along the height, only the large bubbles contract.
# Assumptions of this page: the liquid outflow term $A U_L^o c_L$ of eqs. 19 and 20
# is dropped because $U_L^o$ is not in Table 1 (its size is measured in the
# Results); eqs. 19 and 20 print the rate without a catalyst concentration, and it
# is taken per kg of catalyst with $\varepsilon_L\varepsilon_s\rho_p$ kg per m³ of
# reactor.
#
# **Three points where the printed paper cannot be used as it stands:**
#
# 1. **The prefactor.** Eq. 2 prints $a = 8.8533\times10^{3}$ mol/(s·kg$_{cat}$·bar²).
#    It is used as $8.8533\times10^{-3}$. Krishna and Sie (2000, eq. 18) print that
#    value, and Yates and Satterfield's own Table V gives $8.852\times10^{-3}$ at 220 °C
#    (computed below). The reactor results confirm it.
# 2. **The rate basis.** Eq. 1 is labelled $-R_{\mathrm{CO+H_2}}$, and that is what Yates
#    and Satterfield measured: moles of H₂ plus CO converted per mass of unreduced
#    catalyst (1991, p. 168). Eqs. 19 and 20 nevertheless put it into the CO balance with
#    coefficient 1 and into the H₂ balance with 2, that is, as a CO rate: three times the
#    measured activity. Krishna and Sie (2000, eq. 17) label the same law as the rate of
#    CO, in "mole CO per kilogram" of catalyst, so this is how the authors read it. The
#    page computes both. It follows eqs. 19 and 20 by default,
#    because only they reproduce the paper, and gives the rate as measured beside it.
# 3. **The diffusivities.** Page 284 gives "17.2" and "45.5" for "the H₂ and CO species",
#    in that order, which makes H₂ the slower molecule. Krishna and Sie (2000, p. 93)
#    print the same two numbers for "the CO and H₂ species", and so does their property
#    table. The page uses CO 17.2 and H₂ 45.5; the printed order is a comparison case.

# %%
p = PARAMS
print(f"T = {p['T'] - 273.15:.0f} C, P = {p['P'] / 1e5:.0f} bar, D_T = {p['DT']} m, "
      f"H = {p['H']} m, rho_p = {p['rho_p']} kg/m3, alpha = {p['alpha']}, "
      f"inert = {p['inert']}")
print(f"m = {p['m']}, D_L = {p['D_L']} m2/s, a = {p['a_pre']:.4e} (printed 8.8533e+03), "
      f"nu = {p['nu']} (eqs. 19 and 20)")
print(f"diffusivities as printed on p. 284, for comparison: D_L = {D_L_PRINTED} m2/s")
A_TABLE_V = 53.11      # mmol/(min g MPa2), Yates and Satterfield's Table V, a at 220 C


def table_v_prefactor(a=A_TABLE_V):
    """Table V's rate constant in the units of eq. 2, mol/(s kg_cat bar^2)."""
    return a / 60.0 / 10.0**2      # mmol/(min g) -> mol/(s kg) and 1/MPa2 -> 1/bar2


print(f"Yates and Satterfield's Table V at 220 C: {A_TABLE_V} mmol/(min g MPa2) = "
      f"{table_v_prefactor():.3e} mol/(s kg_cat bar2)")
claims.value("a_from_yates_table_v", table_v_prefactor(), rtol=1e-6)
N_REP = 1600          # cells over the 30 m height for every reported reactor number
PAPER = dict(conv_U012=0.96, conv_U040=0.63,          # section 5, eps_s = 0.30
             prod_U012=1200.0, prod_U040=2640.0)      # t C1/day, same runs
M_CH2 = 12.011 + 2 * 1.008                           # g/mol, the C1 unit of the products

# %% [markdown]
# ## The data
#
# Markers digitised from Figure 2: total gas holdup against superficial velocity
# at three slurry concentrations in a 0.10 m column at ambient conditions. The
# maintainer reviewed the extraction: where markers overlap the shape detector
# picks the wrong glyph, so series identity comes from which curve a marker sits
# on, not from its matched shape. Detections inside the merged cluster at the
# origin are carried with `resolved = no` and an empty `eps_s` and excluded from
# every number below.
#
# Two more readings are used. **Figure 6**: the authors' simulated conversion at four
# solids fractions, read at the seven velocities where the drawn curves bend.
# **Figure 3**: the measured holdup in a 0.38 m column at $\varepsilon_s$ = 0.35, only the
# markers above 0.13 m/s, where they can be told apart. Their reading errors are 0.003
# in conversion and 0.003 in holdup.

# %%
obs = load_data("maretto-krishna-1999-fig2.csv", page=PAGE)
meta = load_meta("maretto-krishna-1999-fig2.csv", page=PAGE)


def data_counts(use_resolved=True):
    """Rows, resolved markers and cluster detections; ``use_resolved`` False ignores the flag."""
    keep = (obs.resolved == "yes") if use_resolved else np.ones(len(obs), bool)
    return len(obs), int(keep.sum()), int((~keep).sum())


n_rows, n_res, n_clu = data_counts()
res = obs[obs.resolved == "yes"].copy()
print(f"{n_rows} rows: {n_res} resolved, {n_clu} in the merged cluster")
for s, g in res.groupby("eps_s"):
    print(f"   eps_s = {s:4.2f}   n = {len(g):3d}   U {g.U_m_s.min():.3f}-{g.U_m_s.max():.3f} m/s"
          f"   eps {g.eps_total.min():.3f}-{g.eps_total.max():.3f}")
print(f"\n{cite_data(meta)}")
print(f"review: {meta['review']['verdict']}")
fig6 = load_data("maretto-krishna-1999-fig6-reads.csv", page=PAGE)
fig3 = load_data("maretto-krishna-1999-fig3-038m.csv", page=PAGE)
print(f"Figure 6, the authors' simulation: {len(fig6)} readings, "
      f"{load_meta('maretto-krishna-1999-fig6-reads.csv', page=PAGE)['acquisition']['estimated_error']}")
print(f"Figure 3, 0.38 m column, eps_s = 0.35: {len(fig3)} markers above 0.13 m/s, "
      f"U {fig3.U_m_s.min():.3f}-{fig3.U_m_s.max():.3f} m/s")
claims.exact("data_rows", n_rows, structural=True,
             note="the length of the committed CSV; no model defect can change it")
claims.exact("data_resolved", n_res)
claims.exact("data_cluster", n_clu)

# %% [markdown]
# ## PyMRM implementation
#
# The reactor is one distributed phase exchanging with two lumped ones.
#
# **Large bubbles.** Their balance is written for the molar flux. In the
# dimensionless unknowns `y` the flux is `q = s(r) y`, with `s` the contraction of
# eq. 21, so first-order upwind with unit velocity on `q`
# (`construct_convflux_upwind`, `construct_div` with `nu = 0`) carries the
# upstream cell's $(U-U_{df})c$ through every face. The scheme is conservative for
# any velocity profile, and the operator is constant: it is assembled once. The
# inlet is $q = 1$ (`{"a": 0, "b": 1, "d": 1}`), the outlet `{"outflow": True}`,
# where gas leaves with the last cell's flux and no condition is imposed. The
# state has shape `(n, 2)`, height first and the species CO, H₂ last.
#
# **Small bubbles** close in one line (eqs. 17, 18), and are substituted into the
# **two liquid balances** (eqs. 19, 20). The unknown vector is the `2n` gas values
# followed by the 2 liquid values, and `pymrm.newton` solves the whole system with
# an exact sparse Jacobian: the constant convection block times the 2 × 2 blocks
# of $\partial q/\partial y$ per cell, the exchange diagonal, and the dense coupling
# rows of the height integral. No fixed-point loop over the liquid concentrations
# is needed. The exit is read on the outlet face with `compute_boundary_values`.
#
# `model.py` holds this as `Operating` (everything fixed at one operating point),
# `SlurryColumn` (operators, residual, Jacobian, solve) and `ColumnSolution`
# (conversions). `reactor_ode` is the independent route used in the Validation.

# %%
LOG = []   # every reported solve: (case, solution)


def solve(U, eps_s=0.30, n=N_REP, op_kw=None, record=True, tol=1e-12, maxfev=50,
          check=True, x_start=0.05, **col_kw):
    """One reactor solve, from y = 1 and x = ``x_start``; reported solves are logged
    for the balance checks."""
    sol = SlurryColumn(Operating(U, eps_s, **(op_kw or {})), n, **col_kw).solve(
        guess=np.concatenate([np.ones(2 * n), [x_start, x_start]]),
        tol=tol, maxfev=maxfev, check=check)
    if record:
        LOG.append(((U, eps_s, n, tuple(sorted((op_kw or {}).items())),
                     tuple(sorted(col_kw.items()))), sol))
    return sol


def conv(U, eps_s=0.30, read="face", **kw):
    """Syngas conversion, or nan where newton does not converge (a defect row)."""
    try:
        return solve(U, eps_s, **kw).syngas_conversion(read)
    except RuntimeError:
        return np.nan


demo = solve(0.40)
col = demo.col
print(f"{col.n} cells, {2 * col.n + 2} unknowns, Jacobian nnz "
      f"{col.residual(demo.u)[1].nnz}; newton from y = 1, x = 0.05 converges, "
      f"largest residual below 1e-10 (here {demo.resid:.1e})")

# %% [markdown]
# ## Results
#
# ### Hydrodynamics against Figure 2
#
# The figure's column is **0.10 m** at ambient conditions, so eq. 11's pressure
# factor is 1 and $\min(D_T, 1)^{-0.18} = 0.10^{-0.18}$: the only place on this
# page where the diameter term does anything. The comparison uses the same
# `hydrodynamics` function as the reactor. Markers with $U \le 2U_{df}$ are left
# out: eq. 9 describes the churn-turbulent regime, and the factor 2 is this page's
# choice of where that regime has begun. The $\varepsilon_s = 0$ markers jump from
# 0.014 to 0.140 m/s, so any cut in between selects the same eight; the break table
# moves the cut to $U_{df}$ and to $6U_{df}$.

# %%
FIG = dict(d_t=0.10, rho_g=PARAMS["rho_g_ref"])
SERIES = (0.0, 0.16, 0.35)
TAG = {0.0: "0", 0.16: "016", 0.35: "035"}


def holdup_stats(factor=2.0, rho_g=FIG["rho_g"], **over):
    """Per series: (U/(factor U_df) of every marker, mean |dev|, mean dev, n used)."""
    out = {}
    for s, g in res.groupby("eps_s"):
        h = hydrodynamics(g.U_m_s.values, s, d_t=FIG["d_t"], rho_g=rho_g, **over)
        ratio = g.U_m_s.values / (factor * h["U_df"])
        v = ratio > 1.0
        dev = h["eps"][v] / g.eps_total.values[v] - 1.0
        out[float(s)] = (ratio, float(np.abs(dev).mean()), float(dev.mean()), int(v.sum()))
    return out


HS = holdup_stats()
fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.4))
cols = {0.0: "tab:red", 0.16: "tab:green", 0.35: "tab:blue"}
UU = np.linspace(0.001, 0.5, 300)
for s, g in res.groupby("eps_s"):
    h = hydrodynamics(UU, s, **FIG)
    ax[0].plot(UU, h["eps"], color=cols[s], lw=1.9, label=rf"model, $\epsilon_s$ = {s}")
    ax[0].plot(g.U_m_s, g.eps_total, "o", ms=4.5, mfc="none", mew=1.2, color=cols[s])
    ax[0].axvline(2 * h["U_df"], color=cols[s], ls=":", lw=1.0)
    v = HS[s][0] > 1.0
    hv = hydrodynamics(g.U_m_s.values[v], s, **FIG)
    ax[1].plot(g.U_m_s.values[v], (hv["eps"] / g.eps_total.values[v] - 1) * 100, "o", ms=4.5,
               mfc="none", mew=1.2, color=cols[s], label=rf"$\epsilon_s$ = {s}")
ax[0].set(xlabel="superficial gas velocity $U$ [m/s]", ylabel=r"total gas holdup $\epsilon$",
          title="hydrodynamics against Figure 2\n(dotted: $2U_{df}$, below which markers are not used)",
          xlim=(0, 0.52), ylim=(0, 0.55))
ax[0].legend(fontsize=8)
ax[1].axhline(0, color="k", lw=1.1)
ax[1].set(xlabel="superficial gas velocity $U$ [m/s]", ylabel="(model - data)/data [%]",
          title="residuals of the markers used", ylim=(-40, 40))
ax[1].legend(fontsize=8)
fig.tight_layout(); plt.show()

print("holdup at U > 2 U_df (0.10 m column, ambient gas):")
for s in SERIES:
    ratio, mad, bias, n_v = HS[s]
    udf = hydrodynamics(0.1, s, **FIG)["U_df"]
    print(f"   eps_s = {s:4.2f}   U_df = {udf:.4f} m/s   n = {n_v:3d}   "
          f"mean |dev| {mad * 100:4.1f} %   bias {bias * 100:+5.1f} %")
    claims.count(f"n_used_eps_s_{TAG[s]}", ratio, 1.0, min_margin=0.02,
                 note="markers above 2 U_df; margin = nearest marker to the cut")
    claims.value(f"holdup_mad_eps_s_{TAG[s]}", mad, rtol=1e-6)
    claims.value(f"holdup_bias_eps_s_{TAG[s]}", bias, rtol=1e-6)
n_used = sum(HS[s][3] for s in SERIES)
print(f"{n_used} markers used, one set of constants, no refit on this page")
claims.exact("n_used_total", n_used)

# %% [markdown]
# **Eq. 9's coefficient: 0.3 here, 0.268 in `F1.4`.** The same markers, the same
# cut, the two coefficients:

# %%
HS268 = holdup_stats(C9=0.268)
print(f"   {'eps_s':>6}{'C = 0.300':>12}{'C = 0.268':>12}")
for s in SERIES:
    print(f"   {s:6.2f}{HS[s][1] * 100:11.1f} %{HS268[s][1] * 100:11.1f} %")
    claims.value(f"holdup_mad_C0268_eps_s_{TAG[s]}", HS268[s][1], rtol=1e-6)

# %% [markdown]
# This comparison is in-sample. The paper calls eq. 7 "obtained by experimental data
# fitting", and Krishna et al. (1997) fitted 0.3 to these experiments for slurries above
# $\varepsilon_s = 0.16$, keeping 0.268 below 0.10. The exponents 0.18 and 0.58 come from
# the gas-liquid fit of 1996. Nothing is refitted here, so the
# agreement checks the transcription, not how well the correlation predicts.
#
# 0.3 is the more consistent of the two across the three concentrations. 0.268
# fits $\varepsilon_s = 0.16$ better and is clearly worse at 0.35, the range this
# paper's eq. 9 is stated for.
#
# ### The reactor
#
# Conversion at $\varepsilon_s = 0.30$ over the paper's velocity range, on
# 1600 cells (the grid error is measured in the Validation):

# %%
U_LIST = (0.12, 0.20, 0.30, 0.40)
UTAG = {0.12: "U012", 0.20: "U020", 0.30: "U030", 0.40: "U040"}
X030 = {U: conv(U) for U in U_LIST}
print("reactor, eps_s = 0.30, the rate used as in eqs. 19 and 20:")
for U in U_LIST:
    print(f"   U = {U:.2f} m/s   conversion = {X030[U] * 100:5.1f} %")
    claims.value(f"conversion_{UTAG[U]}", X030[U], rtol=1e-4)
print(f"   the paper's text states {PAPER['conv_U012'] * 100:.0f} % at U = 0.12 and "
      f"{PAPER['conv_U040'] * 100:.0f} % at U = 0.40")

# The paper's productivities for the same two runs, converted back to conversion
# with this page's feed (ideal gas at P, T, 5 % inert, H2/CO = 2) and area.
area = np.pi * PARAMS["DT"] ** 2 / 4


def implied_conversion(prod_t_day, U, **over):
    """Conversion that a productivity in t C1/day implies for this page's feed."""
    op = Operating(U, 0.30, **over)
    return prod_t_day * 1e6 / (86400 * M_CH2 * U * area * op.c_in[0])


imp = {U: implied_conversion(PAPER[k], U) for U, k in ((0.12, "prod_U012"), (0.40, "prod_U040"))}
print(f"   its productivities, {PAPER['prod_U012']:.0f} and {PAPER['prod_U040']:.0f} t C1/day, imply "
      f"{imp[0.12] * 100:.1f} % and {imp[0.40] * 100:.1f} % for this feed")
claims.value("paper_implied_conversion_U012", imp[0.12], rtol=1e-6)
claims.value("paper_implied_conversion_U040", imp[0.40], rtol=1e-6)


def gaps(**over):
    """Model against the conversions the paper's productivities imply (points / 100)."""
    rec = not over
    return dict(gap_implied_U012=implied_conversion(PAPER["prod_U012"], 0.12, **over)
                - conv(0.12, op_kw=over, record=rec),
                gap_implied_U040=conv(0.40, op_kw=over, record=rec)
                - implied_conversion(PAPER["prod_U040"], 0.40, **over))


GP = gaps()
print(f"   model {GP['gap_implied_U012'] * 100:.1f} points below at U = 0.12, "
      f"{GP['gap_implied_U040'] * 100:.1f} points above at U = 0.40")
for k, v in GP.items():
    claims.value(k, v, rtol=1e-4)

# %%
F6_ES = (0.35, 0.30, 0.25, 0.20)
F6TAG = {0.35: "035", 0.30: "030", 0.25: "025", 0.20: "020"}
F6_N = 400      # cells for the 27 comparisons; the grid error is far below the reading error


def fig6_dev(law="molar", **over):
    """Model minus Figure 6 at every reading: ``{eps_s: array}`` over its velocities."""
    return {e: np.array([conv(u, e, n=F6_N, op_kw=over, record=False, law=law) - x
                         for u, x in zip(g.U_m_s, g.conversion)])
            for e, g in ((e, fig6[fig6.eps_s == e]) for e in F6_ES)}


def fig6_claims(dev):
    """Smallest and largest deviation per curve and the rms over all readings."""
    out = {f"fig6_dev_{w}_eps_s_{F6TAG[e]}": float(getattr(dev[e], w)())
           for e in (0.30, 0.25, 0.20) for w in ("min", "max")}
    out["fig6_absdev_max_eps_s_035"] = float(np.abs(dev[0.35]).max())
    out["fig6_rms"] = float(np.sqrt(np.mean(np.concatenate(list(dev.values())) ** 2)))
    return out


def fig6_alternatives(**over):
    """The same comparison with the other reading of eq. 21, and with the measured rate."""
    con, mea = fig6_dev(law="concentration", **over), fig6_dev(**{"nu": NU_MEASURED, **over})
    c, m = fig6_claims(con), fig6_claims(mea)
    return dict(fig6_absdev_max_eps_s_035_concentration=c["fig6_absdev_max_eps_s_035"],
                fig6_rms_concentration=c["fig6_rms"], fig6_rms_measured_rate=m["fig6_rms"])


def fig6_u90(eps_s, level=0.90):
    """Velocity at which a curve of Figure 6 passes ``level``; its segments are straight."""
    g = fig6[fig6.eps_s == eps_s].sort_values("U_m_s")
    return find_roots(lambda u: float(np.interp(u, g.U_m_s, g.conversion)) - level,
                      g.U_m_s.min(), g.U_m_s.max(), n_scan=40)["roots"][0]


D6 = fig6_dev()
F6 = {**fig6_claims(D6), **fig6_alternatives()}
print("model minus the paper's Figure 6 (conversion):")
print("   eps_s " + "".join(f"{u:>9.2f}" for u in sorted(set(fig6.U_m_s))) + "   m/s")
for e in F6_ES:
    print(f"   {e:5.2f} " + " " * 9 * (7 - len(D6[e])) + "".join(f"{d:+9.3f}" for d in D6[e]))


def fig6_reading(U, eps_s=0.30):
    """Figure 6's conversion at one of the velocities read."""
    return float(fig6[(fig6.eps_s == eps_s) & (fig6.U_m_s == U)].conversion.iloc[0])


f6_text, f6_text40 = fig6_reading(0.12), fig6_reading(0.40)
print(f"rms over {len(fig6)} readings: {F6['fig6_rms']:.3f}; with the rate as measured "
      f"{F6['fig6_rms_measured_rate']:.3f}")
for k, v in F6.items():
    claims.value(k, v, rtol=1e-3)
claims.value("fig6_reading_eps_s_030_U012", f6_text, rtol=1e-6)
claims.value("fig6_reading_eps_s_030_U040", f6_text40, rtol=1e-6)
claims.value("fig6_reading_eps_s_035_U030", fig6_reading(0.30, eps_s=0.35), rtol=1e-6)
U90_F6 = {e: fig6_u90(e) for e in (0.30, 0.35)}
print(f"Figure 6 passes 90 % at U = {U90_F6[0.30]:.3f} (eps_s = 0.30) and {U90_F6[0.35]:.3f} m/s (0.35)")
claims.value("fig6_u90_eps_s_030", U90_F6[0.30], rtol=1e-4)
claims.value("fig6_u90_eps_s_035", U90_F6[0.35], rtol=1e-4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.3))
US = np.linspace(0.12, 0.40, 8)
for es, c in ((0.20, "tab:blue"), (0.30, "tab:green"), (0.35, "tab:red")):
    ax[0].plot(US, [conv(u, es) * 100 for u in US], "-", color=c, lw=1.9,
               label=rf"model, $\epsilon_s$ = {es}")
    g = fig6[fig6.eps_s == es]
    ax[0].plot(g.U_m_s, g.conversion * 100, "s", color=c, mfc="none", ms=6)
ax[0].plot(US, [conv(u, op_kw=dict(nu=NU_MEASURED)) * 100 for u in US], "--", color="tab:green",
           lw=1.2, label=r"model, $\epsilon_s$ = 0.30, rate as measured")
ax[0].plot([], [], "ks", mfc="none", label="the paper's Figure 6")
ax[0].plot([0.12, 0.40], [PAPER["conv_U012"] * 100, PAPER["conv_U040"] * 100], "k*", ms=12,
           label=r"the paper's text, $\epsilon_s$ = 0.30")
ax[0].set(xlabel="inlet superficial gas velocity $U$ [m/s]", ylabel="syngas conversion [%]",
          ylim=(0, 105), title="conversion, model against the authors' simulation")
ax[0].legend(fontsize=7)
r = solve(0.30)
ax[1].plot(r.col.z_c, r.y[:, 0], lw=2, label="CO, $c_G/c_G^i$")
ax[1].plot(r.col.z_c, r.y[:, 1], lw=2, label="H$_2$, $c_G/c_G^i$")
ax[1].plot(r.col.z_c, r.s, "k--", lw=1.5, label="$(U-U_{df})/(U^i-U_{df})$")
ax[1].axhline(r.x[0], color="tab:blue", ls=":", lw=1)
ax[1].axhline(r.x[1], color="tab:orange", ls=":", lw=1)
ax[1].set(xlabel="height $z$ [m]", ylabel="relative to the inlet",
          title="large bubbles, $U$ = 0.30 m/s, $\\epsilon_s$ = 0.30\n(dotted: the liquid, as equilibrium gas)")
ax[1].legend(fontsize=8)
fig.tight_layout(); plt.show()

# %%
display(Markdown(
    "The model gives 93.5 % at $U$ = 0.12 m/s and 65.8 % at 0.40, against the 96 % and "
    "63 % the paper's text states. The text's productivities for the same runs imply "
    "96.3 % and 63.5 % with this page's feed, which confirms the feed basis (ideal gas "
    "at 30 bar and 240 °C, 5 % inert, a 7 m column) and the CH₂ unit of \"t C1\".\n\n"
    f"The text's 96 % is not what the paper's own Figure 6 shows: its curve for "
    f"$\\varepsilon_s$ = 0.30 reads {f6_text:.2f} at $U$ = 0.12 and {f6_text40:.2f} at 0.40. "
    f"At $U$ = 0.12 the text's two numbers, {PAPER['conv_U012'] * 100:.0f} % and "
    f"{PAPER['prod_U012']:.0f} t/day, are what Figures 6 and 7 show for $\\varepsilon_s$ = 0.35. "
    "Against Figure 6 the model lies within 0.003 of the $\\varepsilon_s$ = 0.35 curve at "
    "all seven velocities, the size of the reading error, and above the other three: by "
    "0.018 to 0.039 at 0.30, by 0.044 to 0.082 at 0.25 and by 0.089 to 0.135 at 0.20. This "
    "page does not identify what makes the misfit grow as the solids fraction falls."))

# %% [markdown]
# ### The prefactor and the rate basis, and what the alternatives give
#
# Eq. 2 at 240 °C and the feed partial pressures, and each decade of the
# prefactor with each basis of eq. 1 ("CO": as eqs. 19 and 20 use it; "syngas": moles
# of CO plus H₂, as it was measured), against the paper:

# %%
EXPONENTS = (3, -2, -3, -4)
READINGS = (("CO", PARAMS["nu"]), ("syngas", NU_MEASURED))   # eqs. 19 and 20; as measured


def decade_table(mantissa=8.8533, record=True, **over):
    """Conversion at U = 0.12 and 0.40 for each prefactor decade and rate reading."""
    out = {}
    for e in EXPONENTS:
        for lab, nu in READINGS:
            kw = {**over, "a_pre": mantissa * 10.0 ** e, "nu": nu}
            for U in (0.12, 0.40):
                out[f"conversion_a{e:+d}_{lab}_{UTAG[U]}"] = conv(U, op_kw=kw, record=record)
    return out


def rate_metrics(**over):
    """Eq. 1 at the feed (x = 1) for the corrected and the printed prefactor, and the
    mean CO rate the paper's 96 % at U = 0.12 needs, per kg of catalyst."""
    op = Operating(0.12, 0.30, **over)
    feed = op.liquid_sink(np.ones(2))[2]
    need = PAPER["conv_U012"] * op.U * op.c_in[0] / (op.p["H"] * op.cat)
    return dict(rate_feed_corrected=feed, rate_feed_printed=feed * 1e6,
                rate_needed_U012=need, rate_feed_over_needed=feed / need)


RM = rate_metrics()
print(f"rate at the feed, 9.5 bar CO and 19 bar H2: {RM['rate_feed_corrected']:.2e} "
      f"mol CO/(s kg_cat) with 8.8533e-3, {RM['rate_feed_printed']:.2e} with the printed 8.8533e+3")
print(f"mean CO rate the paper's 96 % at U = 0.12 needs: {RM['rate_needed_U012']:.2e} mol CO/(s kg_cat)")
for k, v in RM.items():
    claims.value(k, v, rtol=1e-6)
def rate_factor(**over):
    """Factor on the prefactor ``a`` that makes the model give the paper's 96 % at
    U = 0.12: the one root on 1 <= factor <= 4 (nan when the range holds none)."""
    a0 = {**PARAMS, **over}["a_pre"]
    out = find_roots(lambda f: conv(0.12, op_kw={**over, "a_pre": f * a0}, record=False,
                                    x_start=0.02)      # a fast rate leaves little CO in the liquid
                     - PAPER["conv_U012"], 1.0, 4.0, n_scan=12, log=True)
    if len(out["roots"]) > 1 or out["failed"]:
        raise RuntimeError(f"rate factor: {out['message']}")
    return dict(rate_factor_for_96pct_U012=out["roots"][0] if out["roots"] else np.nan)


RF = rate_factor()
print(f"prefactor scaled by {RF['rate_factor_for_96pct_U012']:.2f} gives the paper's 96 % "
      f"at U = 0.12 (one root on 1 to 4)")
claims.value("rate_factor_for_96pct_U012", RF["rate_factor_for_96pct_U012"], rtol=1e-4)
DT_TAB = decade_table()
print(f"\n   {'prefactor a':>14}{'rate of':>9}{'conv U=0.12':>13}{'conv U=0.40':>13}")
for e in EXPONENTS:
    for lab, _nu in READINGS:
        c1, c4 = DT_TAB[f"conversion_a{e:+d}_{lab}_U012"], DT_TAB[f"conversion_a{e:+d}_{lab}_U040"]
        print(f"   {8.8533 * 10.0 ** e:14.4e}{lab:>9}{c1 * 100:12.1f}%{c4 * 100:12.1f}%")
print(f"   {'paper':>14}{'':>9}{PAPER['conv_U012'] * 100:12.1f}%{PAPER['conv_U040'] * 100:12.1f}%")
for k, v in DT_TAB.items():
    claims.value(k, v, rtol=1e-4)

# %% [markdown]
# **The prefactor.** As printed, $8.8533\times10^{3}$ makes the rate at the feed
# 1.6e4 mol/(s·kg$_{cat}$), $10^6$ times the 1.6e-2 of $8.8533\times10^{-3}$; the
# catalyst then consumes whatever mass transfer delivers and the conversion is
# 99.6 % and 99.9 %, nearly independent of throughput. Only the $10^{-3}$ decade,
# used as a CO rate, comes near both published values; one decade either way
# misses one of them by tens of points. The rate at the feed, 1.6e-2, is 2.9 times
# the mean CO rate the 96 % needs (5.4e-3), as it must be: the liquid sits well
# below the feed partial pressures.
#
# **The rate basis.** Used as eqs. 19 and 20 write it, as a CO rate, the model gives
# 93.5 % and 65.8 %. With the rate as Yates and Satterfield measured it, moles of CO plus
# H₂, one third of it is CO and the same column converts 73.1 % and 24.3 %. Over
# Figure 6 the rms deviation is 0.067 with the authors' use and 0.33 with the measured
# basis. The authors' results are therefore reproduced only with their own reading of
# the rate, and that reading makes the catalyst three times as active as the
# measurement it cites.

# %%
C27 = load_claims("C2.7-yates-satterfield-fischer-tropsch")
P_CO_FIT = tuple(10.0 * C27[k] for k in ("r1_pco_lo_240", "r1_pco_hi_240"))   # MPa to bar, at 240 °C
P_FIT = (5.0, 15.0)   # bar: total pressures of the Yates and Satterfield measurements
#                       (Maretto and Krishna 1999, p. 280)


def p_co_liquid(**over):
    """CO partial pressure [bar] of the gas in equilibrium with the liquid, with the rate
    as measured, at eps_s = 0.30 and U = 0.12 and 0.40."""
    out = {}
    for U in (0.12, 0.40):
        sol = solve(U, op_kw={**over, "nu": NU_MEASURED}, record=not over)
        out[f"p_co_liquid_measured_{UTAG[U]}"] = float(sol.x[0] * sol.col.op.to_bar[0])
    return out


PCO = p_co_liquid()
for k, v in PCO.items():
    claims.value(k, v, rtol=1e-4)
display(Markdown(
    "The lower conversions are the ones that rest on the measured rate. Yates and "
    f"Satterfield measured at {P_FIT[0]:.0f} to {P_FIT[1]:.0f} bar, at 240 °C with CO partial pressures "
    f"of {P_CO_FIT[0]:.1f} to {P_CO_FIT[1]:.1f} bar (`C2.7`); the liquid here is in "
    f"equilibrium with {PCO['p_co_liquid_measured_U012']:.1f} bar of CO at $U$ = 0.12 and "
    f"{PCO['p_co_liquid_measured_U040']:.1f} at 0.40, so the "
    f"{DT_TAB['conversion_a-3_syngas_U040'] * 100:.1f} % is an extrapolation of their fit."))

# %% [markdown]
# ### What the contraction does
#
# At 100 % conversion eq. 21 shrinks the large-bubble flow to $1+\alpha$ = 0.352 of
# its inlet value. With 5 % inert, $\alpha = -0.648$ means 0.318 mol of gaseous
# product per mole of syngas converted, against 1/3 if all the water of
# CO + 2H₂ → (CH₂) + H₂O left as vapour and the hydrocarbon as liquid.

# %%
ALPHA = PARAMS["alpha"]


def contraction_metrics(**over):
    """At U = 0.40: exit flow and conversion of the large bubbles, the two readings."""
    s_m = solve(0.40, op_kw=over, record=not over)
    s_c = solve(0.40, op_kw=over, record=not over, law="concentration")
    op = s_m.col.op
    r_c = float(s_c.q_out @ op.w / s_c.s[-1])      # c/c_in on the outlet face
    out = dict(products_per_syngas=(op.p["alpha"] + 1 - op.p["inert"]) / (1 - op.p["inert"]),
               large_bubble_conversion_U040=s_m.large_bubble_conversion(),
               large_bubble_exit_flow_U040=1 + op.p["alpha"] * s_m.large_bubble_conversion(),
               concentration_reading_chi_gap_U040=s_c.large_bubble_conversion() - (1 - r_c))
    for U in (0.12, 0.40):
        xm = conv(U, op_kw=over, record=not over)
        xc = conv(U, op_kw=over, record=not over, law="concentration")
        x0 = conv(U, op_kw={**over, "alpha": 0.0}, record=not over)
        out[f"conversion_concentration_reading_{UTAG[U]}"] = xc
        out[f"conversion_no_contraction_{UTAG[U]}"] = x0
        out[f"contraction_worth_{UTAG[U]}"] = xm - x0
        out[f"reading_gap_{UTAG[U]}"] = xm - xc
    return out


CM = contraction_metrics()
XC = {U: CM[f"conversion_concentration_reading_{UTAG[U]}"] for U in (0.12, 0.40)}
X0 = {U: CM[f"conversion_no_contraction_{UTAG[U]}"] for U in (0.12, 0.40)}
print(f"gaseous product per mole of syngas converted: {CM['products_per_syngas']:.3f}")
print(f"U = 0.40: large-bubble syngas conversion {CM['large_bubble_conversion_U040'] * 100:.1f} %, "
      f"exit large-bubble flow {CM['large_bubble_exit_flow_U040']:.3f} of the inlet")
print(f"\n   {'eq. 21':<34}{'conv U=0.12':>13}{'conv U=0.40':>13}")
for lab, d in (("chi = molar conversion (used)", X030), ("chi = 1 - c/c_in", XC),
               ("no contraction, alpha = 0", X0)):
    print(f"   {lab:<34}{d[0.12] * 100:12.1f}%{d[0.40] * 100:12.1f}%")
print(f"   {'paper (productivity)':<34}{imp[0.12] * 100:12.1f}%{imp[0.40] * 100:12.1f}%")
print(f"with chi = 1 - c/c_in, eq. 21 is evaluated at a conversion "
      f"{CM['concentration_reading_chi_gap_U040'] * 100:.1f} points below the large-bubble "
      f"conversion that leaves the column (U = 0.40)")
for k, v in CM.items():
    claims.value(k, v, rtol=1e-4)

# %% [markdown]
# The contraction is worth 3.5 percentage points at $U$ = 0.12 and 6.5 at 0.40:
# shrinking bubbles rise more slowly and stay longer. The two readings of $\chi$
# differ by 0.3 and 2.1 points. At $\varepsilon_s$ = 0.30 and $U$ = 0.40 the concentration
# reading gives 63.7 %, where the paper's productivity implies 63.5 %, and the molar
# reading 65.8 %. Figure 6 does not settle it: on the $\varepsilon_s$ = 0.35 curve the
# molar reading is within 0.003 and the concentration reading misses by up to 0.023,
# but over all 27 readings the rms deviations are alike, 0.067 and 0.057. The page keeps
# the molar reading for its meaning: with $\chi = 1 - c/c_{\mathrm{in}}$, eq. 21 is
# evaluated at a conversion 16.2 points below the large-bubble conversion that leaves
# the column, while $\alpha = -0.648$ is defined "for 100% syngas conversion".
#
# ### The paper's sensitivity test
#
# At $U$ = 0.4 m/s and $\varepsilon_s$ = 0.25 the paper reports that a 10-fold
# increase or a 3-fold reduction of $k_La$ has a negligible effect on productivity,
# while doubling $a$ raises it by 60 %. At fixed $U$ productivity is proportional to
# conversion:

# %%
def sensitivity(**over):
    """Relative conversion change at U = 0.40, eps_s = 0.25 (the paper's test)."""
    rec = not over
    base = conv(0.40, 0.25, op_kw=over, record=rec)
    f = lambda **k: conv(0.40, 0.25, op_kw={**over, **k}, record=rec) / base - 1.0
    return dict(kla_third_change=f(kla_factor=1 / 3), kla_tenfold_change=f(kla_factor=10.0),
                a_double_change=f(a_pre=2 * {**PARAMS, **over}["a_pre"]))


SE = sensitivity()
SP = {f"{k}_printed_D": v for k, v in sensitivity(D_L=D_L_PRINTED).items() if k.startswith("kla")}
XP = {f"conversion_{UTAG[U]}_printed_D": conv(U, op_kw=dict(D_L=D_L_PRINTED)) for U in (0.12, 0.40)}
print(f"{'':12s}{'CO 17.2, H2 45.5':>18}{'as printed (H2 17.2, CO 45.5)':>32}")
print(f"kLa / 3   : {SE['kla_third_change'] * 100:+16.1f} %{SP['kla_third_change_printed_D'] * 100:+30.1f} %")
print(f"kLa x 10  : {SE['kla_tenfold_change'] * 100:+16.2f} %{SP['kla_tenfold_change_printed_D'] * 100:+30.2f} %")
_op = Operating(0.40, 0.25)
_x = {k: solve(0.40, 0.25, op_kw=dict(kla_factor=k), record=False).x for k in (1.0, 1 / 3)}
print(f"liquid at kLa and kLa / 3: CO {_x[1.0][0]:.3f} -> {_x[1 / 3][0]:.3f}, H2 {_x[1.0][1]:.3f} -> "
      f"{_x[1 / 3][1]:.3f} of the feed; b p_CO = {_op.b * _x[1.0][0] * _op.to_bar[0]:.1f}, so the "
      f"rate falls as CO rises")
print(f"a x 2     : {SE['a_double_change'] * 100:+16.1f} %   (paper: +60 %)")
print(f"conversion at eps_s = 0.30, U = 0.12 and 0.40, with the printed pair: "
      f"{XP['conversion_U012_printed_D'] * 100:.1f} % and {XP['conversion_U040_printed_D'] * 100:.1f} %")
for k, v in {**SE, **SP, **XP}.items():
    claims.value(k, v, rtol=1e-3 if k.startswith("kla_tenfold") else 1e-4)


def single_effects(**over):
    """Change of the rate at U = 0.40, eps_s = 0.25 when only the CO, or only the H2, of the
    liquid takes its value at kLa / 3 (the other stays at its value at kLa)."""
    xs = {k: solve(0.40, 0.25, op_kw={**over, "kla_factor": k}, record=not over).x
          for k in (1.0, 1 / 3)}
    rate = lambda x: Operating(0.40, 0.25, **over).liquid_sink(x)[2]
    r0 = rate(xs[1.0])
    return dict(rate_gain_lower_co_kla_third=rate([xs[1 / 3][0], xs[1.0][1]]) / r0 - 1.0,
                rate_loss_lower_h2_kla_third=1.0 - rate([xs[1.0][0], xs[1 / 3][1]]) / r0)


SINGLE = single_effects()
print(f"kLa / 3, one species at a time: the rate rises by "
      f"{SINGLE['rate_gain_lower_co_kla_third'] * 100:.1f} % with the CO alone and falls by "
      f"{SINGLE['rate_loss_lower_h2_kla_third'] * 100:.1f} % with the H2 alone")
for k, v in SINGLE.items():
    claims.value(k, v, rtol=1e-4)

# %% [markdown]
# Doubling $a$ adds 56.9 %, against the paper's 60 %. Ten times the mass transfer
# changes the productivity by -0.01 %, a third of it by +1.2 %: both negligible, as the
# paper says. The tenfold increase shows that the reactor is kinetically controlled at
# this condition. The small effect of the reduction is a net one: $b\,p_{\mathrm{CO}}$ is
# well above 1, so CO inhibits the rate; the lower CO in the liquid would raise the rate
# by 6.5 %, and the lower H₂ would reduce it by 4.9 %. With the diffusivities in the order they are
# printed, CO the faster molecule, the reduction would give -6.8 %, and the
# conversions at $\varepsilon_s$ = 0.30 would be 93.3 % and 65.7 %. The conversion
# comparison above therefore tests the kinetics, and hardly the mass transfer.
#
# ### Where the conversion drops to 90 %
#
# The paper advises single-pass conversions of about 90 % and says that requires
# $U$ below 0.3 m/s (its Figure 6). The velocity at which the model's conversion is
# 90 %, found as a root on $1.05\,U_{df} \le U \le 1$ m/s:

# %%
def u90(eps_s, hi=1.0, **over):
    """U at which the conversion is 0.90; None when the range holds no crossing."""
    lo = 1.05 * hydrodynamics(0.1, eps_s)["U_df"]
    rec = not over and hi == 1.0
    out = find_roots(lambda U: conv(U, eps_s, op_kw=over, record=rec) - 0.90, lo, hi,
                     n_scan=24, log=True)
    if len(out["roots"]) > 1 or out["failed"]:
        raise RuntimeError(f"u90 at eps_s = {eps_s}: {out['message']}")
    return (out["roots"][0] if out["roots"] else None), lo


U90 = {}
for es in (0.20, 0.30, 0.35):
    U90[es], lo = u90(es)
    print(f"   eps_s = {es:.2f}: " + (f"U = {U90[es]:.3f} m/s" if U90[es] is not None else
                                     f"below 90 % at every U from {lo:.3f} m/s up"))
best020 = conv(1.05 * hydrodynamics(0.1, 0.20)["U_df"], 0.20)
print(f"   eps_s = 0.20 at its lowest velocity: {best020 * 100:.1f} %")
claims.value("u90_eps_s_030", U90[0.30], rtol=1e-4)
claims.value("u90_eps_s_035", U90[0.35], rtol=1e-4)
claims.value("conversion_eps_s_020_lowest_U", best020, rtol=1e-4)
claims.exact("u90_crossings", sum(v is not None for v in U90.values()),
             margin=0.90 - best020, min_margin=0.005,
             note="eps_s = 0.20 stays below 0.90; margin = 0.90 - its best conversion")

# %% [markdown]
# At $\varepsilon_s$ = 0.30 the model crosses 90 % at 0.19 m/s and at 0.35 at
# 0.26 m/s; at 0.20 it never reaches 90 %. The paper's Figure 6 crosses 90 % at 0.16 m/s
# for 0.30 and at 0.26 m/s for 0.35, and at 0.30 m/s its highest curve reads 87 %.
# "Below 0.3 m/s" is therefore a rough limit, and only for the most concentrated slurry.
#
# ### Can the dropped liquid outflow explain the misfit?
#
# Eqs. 19 and 20 carry a term $A U_L^o c_L$ that removes dissolved syngas with the
# liquid; Table 1 does not give $U_L^o$. Dissolved syngas that leaves with the
# liquid is lost to the gas, so the term can only raise the gas-phase conversion:

# %%
def liquid_outflow(**over):
    """Conversion gain at U = 0.12 from a liquid outflow of 0.01, 0.1 and 1 m/s."""
    rec = not over
    base = conv(0.12, op_kw=over, record=rec)
    return {f"liquid_outflow_gain_{t}": conv(0.12, op_kw={**over, "u_liq": ul}, record=rec) - base
            for t, ul in (("ul001", 0.01), ("ul01", 0.1), ("ul1", 1.0))}


LQ = liquid_outflow()
for t, ul in (("ul001", 0.01), ("ul01", 0.1), ("ul1", 1.0)):
    print(f"   U_L = {ul:5.2f} m/s: conversion at U = 0.12 rises by "
          f"{LQ[f'liquid_outflow_gain_{t}'] * 100:.2f} points")
    claims.value(f"liquid_outflow_gain_{t}", LQ[f"liquid_outflow_gain_{t}"], rtol=1e-4)

# %% [markdown]
# A liquid flowing out as fast as the gas, 0.1 m/s, adds 0.31 percentage points; even
# 1 m/s adds 1.6. The conversion counts the syngas that leaves dissolved in the liquid as
# converted, so these gains are upper bounds on what the term can do. The term can only
# raise the conversion, and the model already lies above Figure 6: the dropped term does
# not explain that misfit.
#
# ### The diameter exponent of eq. 9
#
# The cap makes $\min(D_T, 1) = 1$ at the reactor's 7 m, so $1^{-0.18} = 1$ for any
# exponent: on the reactor path the $-0.18$ cannot be tested. On the Figure 2 path
# it is live, but every marker is at the one diameter of 0.10 m, so those data fix
# only the product $C\,D_T^{-0.18}$. The paper's Figure 3 adds a second diameter.

# %%
def diameter_metrics(**over):
    """The exponent on the reactor path and the figure path, and a sub-metre column."""
    rec = not over
    x7 = conv(0.40, op_kw=over, record=rec)
    x7_0 = conv(0.40, op_kw={**over, "dt_exp": 0.0}, record=rec)
    h010 = hydrodynamics(0.30, 0.30, d_t=0.10, **over)
    h7 = hydrodynamics(0.30, 0.30, **over)
    pp = {**PARAMS, **over}
    return dict(dt_exponent_reactor_conversion_shift_structural_zero=abs(x7_0 / x7 - 1),
                eps_b_ratio_0p10m_to_7m=h010["eps_b"] / h7["eps_b"],
                c_dt_product_0p10m=pp["C9"] * min(0.10, pp["dt_cap"]) ** pp["dt_exp"],
                conversion_U040_dt010=conv(0.40, op_kw={**over, "d_t": 0.10}, record=rec))


DM = diameter_metrics()
print(f"reactor path, U = 0.40: deleting the exponent changes the conversion by "
      f"less than 1e-15 (here {DM['dt_exponent_reactor_conversion_shift_structural_zero']:.1e})")
print(f"figure path: 0.10**-0.18 = {0.10 ** -0.18:.4f}, so C * D_T^n = "
      f"{DM['c_dt_product_0p10m']:.4f}")
print(f"eps_b at 0.10 m / eps_b at 7 m (U = 0.30, eps_s = 0.30): {DM['eps_b_ratio_0p10m_to_7m']:.4f}")
print(f"conversion at U = 0.40: {X030[0.40] * 100:.1f} % at 7 m, "
      f"{DM['conversion_U040_dt010'] * 100:.1f} % with eq. 9 at 0.10 m")
claims.bound("dt_exponent_reactor_conversion_shift_structural_zero",
             DM["dt_exponent_reactor_conversion_shift_structural_zero"], max=1e-15,
             basis="identity", note="1**x = 1 at any column wider than the cap")
for k in ("eps_b_ratio_0p10m_to_7m", "c_dt_product_0p10m", "conversion_U040_dt010"):
    claims.value(k, DM[k], rtol=1e-4)
print(f"\n    {'eq. 9 changed (figure path)':46s}{'MAD 0.00':>10}{'MAD 0.16':>10}{'MAD 0.35':>10}")
print(f"    {'as published (C = 0.3, exponent -0.18)':46s}"
      + "".join(f"{HS[s][1] * 100:9.1f}%" for s in SERIES))
EXP_ROWS = (("exponent -0.18 -> 0 (term deleted) (dt_exp)", dict(dt_exp=0.0)),
            ("exponent -0.18 -> -0.36 (dt_exp)", dict(dt_exp=-0.36)),
            ("exponent -0.18 -> -0.09 (dt_exp)", dict(dt_exp=-0.09)),
            ("exponent -0.36, C rescaled to hold C*D_T^n (dt_exp, C9)",
             dict(dt_exp=-0.36, C9=0.3 * 0.10 ** -0.18 / 0.10 ** -0.36)))
HS_EXP = {lab: holdup_stats(**kw) for lab, kw in EXP_ROWS}
for lab, _kw in EXP_ROWS:
    print(f"    {lab[:46]:46s}" + "".join(f"{HS_EXP[lab][s][1] * 100:9.1f}%" for s in SERIES))
resc = max(abs(HS_EXP[EXP_ROWS[3][0]][s][1] - HS[s][1]) for s in SERIES)
print(f"with C rescaled the mean deviations move by less than 1e-15 (here {resc:.1e})")
claims.bound("holdup_rescaled_C_shift", resc, max=1e-15, basis="identity", structural=True,
             note="all markers at one diameter: only C*D_T^n enters")

# %%
CENTROID_SHIFT = 0.0024   # holdup: the symbol's centroid lies this far below its half height
#                           (sidecar of the Figure 3 data)


def holdup_038(dt_exp=PARAMS["dt_exp"], rho_g=FIG["rho_g"], d_t=0.38, shift=0.0, **over):
    """Mean |dev| and mean dev of eq. 9 at Figure 3's 0.38 m markers, eps_s = 0.35;
    ``shift`` is added to the markers' holdup.

    ``C`` is rescaled so that ``C * 0.10**n`` keeps the value Figure 2 fixes."""
    c = PARAMS["C9"] * 0.10 ** (PARAMS["dt_exp"] - dt_exp)
    h = hydrodynamics(fig3.U_m_s.values, 0.35, d_t=d_t, rho_g=rho_g,
                      **{"C9": c, "dt_exp": dt_exp, **over})
    dev = h["eps"] / (fig3.eps_total.values + shift) - 1.0
    return float(np.abs(dev).mean()), float(dev.mean())


print(f"Figure 3, 0.38 m column, {len(fig3)} markers, C * 0.10^n held at "
      f"{DM['c_dt_product_0p10m']:.4f}:")
H038 = {n: holdup_038(n) for n in (-0.18, 0.0, -0.09, -0.36)}
for n, (mad, bias) in H038.items():
    print(f"   exponent {n:5.2f}   mean |dev| {mad * 100:5.1f} %   mean dev {bias * 100:+6.1f} %")
claims.value("holdup_mad_038m", H038[-0.18][0], rtol=1e-6)
claims.value("holdup_mad_038m_centroid", holdup_038(shift=-CENTROID_SHIFT)[0], rtol=1e-6)
claims.value("holdup_bias_038m_no_exponent", H038[0.0][1], rtol=1e-6)
claims.value("holdup_bias_038m_double_exponent", H038[-0.36][1], rtol=1e-6)

# %% [markdown]
# Deleting the exponent leaves the reactor's conversion unchanged, exactly. Figure 2
# alone cannot separate $C$ from the exponent: rescaling $C$ to hold $C\,D_T^{n}$ = 0.454
# reproduces it with any exponent. **Figure 3 can.** In its 0.38 m column at
# $\varepsilon_s$ = 0.35 eq. 9 is within 2.1 % of the markers on average (3.4 % if the
# symbols are read at their centroid), while the same
# $C\,D_T^{n}$ with no exponent is 26 % too high and with twice the exponent 17 % too low.
# Between 0.38 m and the 1 m cap the exponent is an extrapolation of these data, and it
# matters: eq. 9 at a 0.10 m column gives $\varepsilon_b$ 1.514 times the 7 m reactor's
# at the same $(U, \varepsilon_s)$ and moves the $U$ = 0.40 conversion from 65.8 % to 60.6 %.
#
# ## Validation
#
# **1. The grid, and an independent route.** `reactor_ode` integrates the same
# large-bubble balances as ODEs (`scipy.integrate.solve_ivp`, DOP853, rtol 1e-12)
# for given liquid concentrations, uses the exact transfer integral
# $(U^i-U_{df})(1-q(H))$, and solves the two liquid balances with
# `scipy.optimize.root`. It shares the closures (`Operating`: hydrodynamics,
# exchange, kinetics, contraction) and nothing of the finite-volume scheme, the
# Jacobian or `newton`. The pymrm conversion on six nested grids:

# %%
NS = (200, 400, 800, 1600, 3200, 6400)


def ladder(U, cap=None, ns=NS, cells=lambda n: n, **col_kw):
    """observed_orders of the conversion on rungs ``ns``, each solved on ``cells(n)``
    cells; ``cap`` solves rungs above it on n = cap."""
    return observed_orders(lambda n: solve(U, n=min(cells(n), cap or cells(n)), record=False,
                                           **col_kw).syngas_conversion(), ns)


U_ORD = (0.30, 0.40)     # velocities whose exit still depends on the profile
ODE = {U: reactor_ode(Operating(U, 0.30)) for U in U_LIST}
LAD = {U: ladder(U) for U in U_LIST}


def order_metrics(lad):
    """Smallest and largest observed order and the finest difference over round-off,
    over ``U_ORD`` (at 0.12 and 0.20 the exit is nearly equilibrated with the liquid)."""
    orders = np.concatenate([np.asarray(lad[U]["orders"]) for U in U_ORD])
    fin = [abs(lad[U]["values"][-1] - lad[U]["values"][-2]) / (EPS * abs(lad[U]["values"][-1]))
           for U in U_ORD]
    return dict(conversion_order_min=orders.min(), conversion_order_max=orders.max(),
                conversion_finest_over_roundoff=min(fin))


def grid_metrics(lad, ode):
    """Orders, finest difference over round-off, errors against the ODE route."""
    out = order_metrics(lad)
    v012 = np.asarray(lad[0.12]["values"])
    out["grid_dependence_U012"] = float(np.max(np.abs(np.diff(v012))))
    out["pymrm_vs_ode_n1600"] = max(abs(np.asarray(lad[U]["values"])[NS.index(N_REP)]
                                        - ode[U]["syngas_conversion"]) for U in U_LIST)
    out["richardson_vs_ode"] = max(abs(lad[U]["extrapolated"] - ode[U]["syngas_conversion"])
                                   for U in U_ORD)
    return out


GM = grid_metrics(LAD, ODE)
print(f"   {'U':>5}" + "".join(f"{n:>11d}" for n in NS) + f"{'ODE route':>13}")
for U in U_LIST:
    print(f"   {U:5.2f}" + "".join(f"{v:11.7f}" for v in LAD[U]["values"])
          + f"{ODE[U]['syngas_conversion']:13.9f}")
print("   observed orders (successive triples):")
for U in U_ORD:
    print(f"   {U:5.2f}  " + "  ".join(f"{o:.3f}" for o in LAD[U]["orders"]))
print(f"orders between {GM['conversion_order_min']:.3f} and {GM['conversion_order_max']:.3f}, "
      f"approaching 1 from above; the finest difference is at least "
      f"{GM['conversion_finest_over_roundoff']:.1e} times its round-off")
print(f"U = 0.12: the conversion changes by less than 1e-11 over the ladder "
      f"(here {GM['grid_dependence_U012']:.1e}): the large bubbles leave in equilibrium "
      f"with the liquid, whatever the profile; at 0.20 nearly so, and no order is read there")
print(f"pymrm on {N_REP} cells against the ODE route: {GM['pymrm_vs_ode_n1600']:.2e} worst (U = 0.40)")
print(f"Richardson limit of the finest triple against the ODE route: below 1e-7 "
      f"(here {GM['richardson_vs_ode']:.1e})")
claims.bound("conversion_order_min", GM["conversion_order_min"], min=0.95, basis="theory",
             note="first-order upwind, every triple at U = 0.30 and 0.40")
claims.bound("conversion_order_max", GM["conversion_order_max"], max=1.6, basis="theory",
             note="pre-asymptotic triples approach 1 from above")
claims.bound("conversion_finest_over_roundoff", GM["conversion_finest_over_roundoff"],
             min=1e3, basis="theory", note="the orders are not fitted to noise")
claims.bound("grid_dependence_U012", GM["grid_dependence_U012"], max=1e-11, basis="chosen",
             note="equilibrated exit; the round-off of the conversion is about 1e-15")
claims.value("pymrm_vs_ode_n1600", GM["pymrm_vs_ode_n1600"], rtol=0.05)
claims.bound("richardson_vs_ode", GM["richardson_vs_ode"], max=1e-7, basis="theory",
             note="second-order remainder after the first-order term is removed")

# %% [markdown]
# **2. The syngas balance, and what it can see.** With the outlet read on the face,
# feed minus exit (large and small bubbles) must equal what the liquid takes up,
# $H\nu_i w_{\mathrm{cat}} R$, per species. The conservative scheme makes this an
# identity: the cell fluxes telescope to the two end faces. And because the feed
# ratio equals the consumption ratio, the CO and H₂ conversions must be equal. Over
# every reported solve on this page:

# %%
def balance_gaps(sols, read="face"):
    """Worst |conversion - liquid uptake| and |X_CO - X_H2| over solutions.

    ``read`` is how the gas exit is read (``"face"``, or ``"cell"`` for the defect of
    standing the last cell in for the outlet face).

    The CO/H2 equality is taken over solves without liquid outflow: dissolved CO
    and H2 leave with the liquid in their own ratio, not the consumption ratio."""
    gb = max(np.max(np.abs(s.conversion(read) - s.conversion("reaction"))) for s in sols)
    gx = max(abs(float(np.diff(s.conversion(read))[0])) for s in sols
             if s.col.op.p["u_liq"] == 0.0)
    return gb, gx


clean = [s for _, s in LOG]
gap_bal, gap_x = balance_gaps(clean)
resid = max(s.resid for s in clean)
print(f"{len(clean)} solves: balance closes to below 1e-12 (here {gap_bal:.1e}); "
      f"CO and H2 conversions equal to below 1e-12 (here {gap_x:.1e})")
claims.bound("balance_gap_worst", gap_bal, max=1e-12, basis="identity",
             note="conservative fluxes, exit on the outlet face")
claims.bound("co_h2_conversion_gap_worst", gap_x, max=1e-12, basis="identity",
             note="feed ratio = consumption ratio")
claims.bound("newton_residual_worst", resid, max=1e-10, basis="tolerance",
             note="newton tol 1e-12 on order-one unknowns and rows")
print(f"largest newton residual over these solves below 1e-10 (here {resid:.1e})")
# the identity does not depend on how the contraction is read
ident = []
for lab, kw in (("chi = 1 - c/c_in", dict(law="concentration")),
                ("alpha = 0", dict(op_kw=dict(alpha=0.0)))):
    ss = [solve(U, record=False, **kw) for U in U_LIST]
    ident.append(balance_gaps(ss)[0] <= 1e-12)
    print(f"   with {lab:<18}: balance gap below 1e-12 (here {balance_gaps(ss)[0]:.1e})")
claims.exact("balance_blind_to_contraction", int(sum(ident)), structural=True,
             note="the identity holds for any contraction law; that is what this counts")

# %% [markdown]
# The balance holds whichever way eq. 21 is read, and with no contraction at all:
# it tests the scheme and the outlet reading, never the contraction law. That is
# why the contraction is decided above on what $\chi$ means, not on a residual.
#
# ### The break table
#
# Each row injects one defect through an argument of the model or a parameter
# override, and every claim is recomputed with it. **Transcription defects**: a
# transposed digit in eq. 2's mantissa, eq. 3's constant and the contraction
# factor, eq. 13's 0.5 read as 0.05, the feed inert fraction 0.05 read as 0.50.
# **Formula defects**: the advective form $(U-U_{df})\,dc/dz$, no outlet condition,
# a zero-gradient outlet read from the last cell, an H₂ coefficient of 2.1 in
# eq. 20, the eq. 9 cap at 10 m, the exponent and coefficient of eq. 9, the
# validity cut, the figure evaluated at the reactor's gas density, eq. 7's 0.27
# read as 0.72, the `resolved`
# flag ignored, Newton stopped early, a root scan stopped short, a grid ladder
# whose finest rung is not refined and an order study that includes the equilibrated
# $U$ = 0.12 exit. A transposed catalyst density is also a transcription row. The
# rows for the other reading of eq. 21 and for the printed order of the diffusivities
# are comparisons: they show which claims depend on them.

# %%
def reactor_claims(op_kw=None, **col_kw):
    """Every reactor claim that one solve per case decides, with a defect injected."""
    o = op_kw or {}
    out = {f"conversion_{UTAG[U]}": conv(U, op_kw=o, record=False, **col_kw) for U in U_LIST}
    if not col_kw:
        out.update(sensitivity(**o) if o else {})
        out.update(liquid_outflow(**o) if o else {})
        out.update(contraction_metrics(**o) if o else {})
        out.update(gaps(**o) if o else {})
    return out


def run_row(row, d):
    for k, v in d.items():
        brk(row, k, v)


TRANS = (("a 8.8533e-3 -> 8.5833e-3 (a_pre)", dict(a_pre=8.5833e-3)),
         ("eq. 13 constant 0.5 -> 0.05 (kla_large)", dict(kla_large=0.05)),
         ("alpha -0.648 -> -0.684 (alpha)", dict(alpha=-0.684)),
         ("b 2.226 -> 2.262 (b_pre)", dict(b_pre=2.262)),
         ("rho_p 647 -> 674 kg/m3 (rho_p)", dict(rho_p=674.0)))
for row, kw in TRANS:
    run_row(row, reactor_claims(kw))
    run_row(row, rate_metrics(**kw))
    run_row(row, rate_factor(**kw))
    run_row(row, diameter_metrics(**kw))
    gb_t, gx_t = balance_gaps([solve(U, op_kw=kw, record=False) for U in U_LIST])
    brk(row, "balance_gap_worst", gb_t)
    brk(row, "co_h2_conversion_gap_worst", gx_t)
row = "a 8.8533e-3 -> 8.5833e-3 (a_pre)"
run_row(row, decade_table(mantissa=8.5833, record=False))
for es, name in ((0.30, "u90_eps_s_030"), (0.35, "u90_eps_s_035")):
    brk(row, name, u90(es, a_pre=8.5833e-3)[0])
brk(row, "conversion_eps_s_020_lowest_U",
    conv(1.05 * hydrodynamics(0.1, 0.20)["U_df"], 0.20, op_kw=dict(a_pre=8.5833e-3), record=False))
brk("u90 scan stopped at U = 0.2 m/s (hi)", "u90_crossings",
    sum(u90(es, hi=0.2)[0] is not None for es in (0.20, 0.30, 0.35)))
row = "eq. 13 constant 0.5 -> 0.05 (kla_large)"
run_row(row, decade_table(record=False, kla_large=0.05))
brk(row, "grid_dependence_U012", float(np.max(np.abs(np.diff(observed_orders(
    lambda n: solve(0.12, n=n, op_kw=dict(kla_large=0.05), record=False).syngas_conversion(),
    NS)["values"])))))
row = "a 8.8533e-3 -> 8.5833e-3 (a_pre)"
run_row(row, fig6_claims(fig6_dev(a_pre=8.5833e-3)))
run_row(row, fig6_alternatives(a_pre=8.5833e-3))
run_row(row, {f"conversion_{UTAG[U]}_printed_D":
              conv(U, op_kw=dict(D_L=D_L_PRINTED, a_pre=8.5833e-3), record=False) for U in (0.12, 0.40)})
run_row(row, {f"{k}_printed_D": v for k, v in
              sensitivity(D_L=D_L_PRINTED, a_pre=8.5833e-3).items() if k.startswith("kla")})
row = "D_L as printed, CO and H2 swapped (D_L)"
run_row(row, reactor_claims(dict(D_L=D_L_PRINTED)))
run_row(row, fig6_claims(fig6_dev(D_L=D_L_PRINTED)))
brk("Table V's a at 240 C, 75.76, read for 220 C (a)", "a_from_yates_table_v",
    table_v_prefactor(75.76))
row = "Figure 6 crossing read at 0.89 (level)"
for es in (0.30, 0.35):
    brk(row, f"fig6_u90_eps_s_{F6TAG[es]}", fig6_u90(es, level=0.89))
brk("Figure 6 read on the eps_s = 0.25 curve (eps_s)", "fig6_reading_eps_s_030_U012",
    fig6_reading(0.12, eps_s=0.25))
brk("Figure 6 read on the eps_s = 0.25 curve (eps_s)", "fig6_reading_eps_s_030_U040",
    fig6_reading(0.40, eps_s=0.25))
brk("Figure 6 read on the eps_s = 0.30 curve (eps_s)", "fig6_reading_eps_s_035_U030",
    fig6_reading(0.30, eps_s=0.30))
run_row("a 8.8533e-3 -> 8.5833e-3 (a_pre)", p_co_liquid(a_pre=8.5833e-3))
run_row("a 8.8533e-3 -> 8.5833e-3 (a_pre)", single_effects(a_pre=8.5833e-3))
row = "0.38 m markers evaluated at the reactor's gas density, 7 kg/m3 (rho_g)"
brk(row, "holdup_mad_038m", holdup_038(rho_g=PARAMS["rho_g"])[0])
brk(row, "holdup_bias_038m_no_exponent", holdup_038(0.0, rho_g=PARAMS["rho_g"])[1])
brk(row, "holdup_bias_038m_double_exponent", holdup_038(-0.36, rho_g=PARAMS["rho_g"])[1])
brk("0.38 m markers evaluated at 0.10 m (d_t)", "holdup_mad_038m", holdup_038(d_t=0.10)[0])
brk("0.38 m markers evaluated at 0.10 m (d_t)", "holdup_mad_038m_centroid",
    holdup_038(d_t=0.10, shift=-CENTROID_SHIFT)[0])
row = "inert 0.05 -> 0.50 (inert)"
brk(row, "paper_implied_conversion_U012", implied_conversion(PAPER["prod_U012"], 0.12, inert=0.5))
brk(row, "paper_implied_conversion_U040", implied_conversion(PAPER["prod_U040"], 0.40, inert=0.5))
brk(row, "products_per_syngas", contraction_metrics(inert=0.5)["products_per_syngas"])
for row, kw in (("advective form (U - U_df) dc/dz (form)", dict(form="advective")),
                ("no outlet condition (outlet)", dict(outlet="none")),
                ("alternative reading of eq. 21, chi = 1 - c/c_in (law)", dict(law="concentration"))):
    run_row(row, reactor_claims(**kw))
for row, kw in (("advective form (U - U_df) dc/dz (form)", dict(form="advective")),
                ("zero-gradient outlet, exit read from the last cell (outlet, read)",
                 dict(outlet="zero_gradient"))):
    ss = [solve(U, record=False, **kw) for U in U_LIST]
    # for the zero-gradient outlet the defect is the reading: the last cell stands in
    # for the face
    brk(row, "balance_gap_worst", balance_gaps(ss, read="cell" if "outlet" in kw else "face")[0])
row = "advective form (U - U_df) dc/dz (form)"
lad_a = {U: ladder(U, form="advective") for U in U_LIST}
gm_a = grid_metrics(lad_a, ODE)
brk(row, "pymrm_vs_ode_n1600", gm_a["pymrm_vs_ode_n1600"])
brk(row, "richardson_vs_ode", gm_a["richardson_vs_ode"])
row = "H2 coefficient 2 -> 2.1 in eq. 20 (nu)"
brk(row, "co_h2_conversion_gap_worst",
    balance_gaps([solve(U, op_kw=dict(nu=(1.0, 2.1)), record=False) for U in U_LIST])[1])
brk("newton stopped after 2 iterations (maxfev)", "newton_residual_worst",
    max(solve(U, maxfev=2, check=False, record=False).resid for U in U_LIST))
# a grid ladder refined by a different factor than the 2 the orders are computed with
for step, ns_w, cells_w in ((2 ** 0.5, NS, lambda n: round((200 * n) ** 0.5)),
                            (4, (25, 50, 100, 200), lambda n: n * n // 25)):
    row = f"cells grow by {step:.3g} per rung, orders read with ratio 2 (cells)"
    om = order_metrics({U: ladder(U, ns=ns_w, cells=cells_w) for U in U_ORD})
    brk(row, "conversion_order_min", om["conversion_order_min"])
    brk(row, "conversion_order_max", om["conversion_order_max"])
row = f"finest rung solved on n = {NS[-2]} again (cap)"
gm_c = grid_metrics({U: ladder(U, cap=NS[-2]) for U in U_LIST}, ODE)
brk(row, "conversion_order_min", gm_c["conversion_order_min"])
brk(row, "conversion_order_max", gm_c["conversion_order_max"])
brk(row, "conversion_finest_over_roundoff", gm_c["conversion_finest_over_roundoff"])
row = "eq. 9 cap 1 m -> 10 m (dt_cap)"
run_row(row, diameter_metrics(dt_cap=10.0))
run_row(row, reactor_claims(dict(dt_cap=10.0)))
row = "exponent -0.18 -> -0.36 (dt_exp)"
run_row(row, {k: v for k, v in diameter_metrics(dt_exp=-0.36).items()
              if k != "dt_exponent_reactor_conversion_shift_structural_zero"})
for row, kw in (*EXP_ROWS, ("C 0.300 -> 0.268 (C9)", dict(C9=0.268)),
                ("validity cut 2 U_df -> U_df (factor)", dict(factor=1.0)),
                ("validity cut 2 U_df -> 6 U_df (factor)", dict(factor=6.0)),
                ("figure at the reactor's gas density, 7 kg/m3 (rho_g)",
                 dict(rho_g=PARAMS["rho_g"])),
                ("eps_df_ref 0.27 -> 0.72 (eps_df_ref)", dict(eps_df_ref=0.72))):
    hs = HS_EXP[row] if row in HS_EXP else holdup_stats(**kw)
    for s in SERIES:
        brk(row, f"holdup_mad_eps_s_{TAG[s]}", hs[s][1])
        brk(row, f"holdup_bias_eps_s_{TAG[s]}", hs[s][2])
    if {"factor", "rho_g", "eps_df_ref"} & set(kw):
        for s in SERIES:
            brk(row, f"n_used_eps_s_{TAG[s]}", hs[s][3])
        brk(row, "n_used_total", sum(hs[s][3] for s in SERIES))
row = "exponent -0.18 -> 0 (term deleted) (dt_exp)"
hs0 = holdup_stats(C9=0.268, dt_exp=0.0)
for s in SERIES:
    brk(row, f"holdup_mad_C0268_eps_s_{TAG[s]}", hs0[s][1])
_nr, _nres, _nclu = data_counts(use_resolved=False)
brk("resolved flag ignored (use_resolved)", "data_resolved", _nres)
brk("resolved flag ignored (use_resolved)", "data_cluster", _nclu)

# One line per claim: how many rows fail it, and the first of them.
by_claim = {}
for row, metric, clean_v, broken, caught in BREAK:
    by_claim.setdefault(metric, []).append((row, broken, caught))
print(f"{'claim':<46} {'clean':>12} {'rows':>4} {'fail':>4}  first failing row (its value)")
for metric in claims.metrics:
    c = claims.metrics[metric]
    rows_m = by_claim.get(metric, [])
    fails = [(r, b) for r, b, k in rows_m if k]
    clean_v = c["value"]
    shown = f"(here {clean_v:.1e})" if c["kind"] == "bound" else f"{float(clean_v):.5g}"
    first = (f"{fails[0][0]} ({float(fails[0][1]):.4g})" if fails
             else ("structural" if c.get("structural") else "NONE"))
    print(f"{metric[:46]:<46} {shown:>12} {len(rows_m):4d} {len(fails):4d}  {first}")
_caught = {mt for _, mt, _, _, c in BREAK if c}
_open = sorted(k for k in claims.metrics if k not in _caught
               and not claims.metrics[k].get("structural"))
print(f"\n{len(BREAK)} rows over {len(claims.metrics)} claims; {len(_caught)} claims are failed by at "
      f"least one row, {sum(bool(c.get('structural')) for c in claims.metrics.values())} are "
      f"structural; open: {', '.join(_open) or 'none'}")
for name in ("balance_gap_worst", "co_h2_conversion_gap_worst"):
    held = [r for r, _b, k in by_claim[name] if not k]
    fail = [r for r, _b, k in by_claim[name] if k]
    print(f"{name}: inside its bound under {len(held)} rows, failed by: {'; '.join(fail)}")

# %%
_bv = {(r, m): b for r, m, _c, b, _k in BREAK}
x_adv = _bv[("advective form (U - U_df) dc/dz (form)", "conversion_U040")]
x_none12 = _bv[("no outlet condition (outlet)", "conversion_U012")]
x_none40 = _bv[("no outlet condition (outlet)", "conversion_U040")]
display(Markdown(
    "**What the table shows.** The conversions, held to 1e-4 relative, fail on every "
    "transcription defect, including the transposed digit of eq. 2 that moves the "
    f"$U$ = 0.12 conversion by "
    f"{abs(_bv[('a 8.8533e-3 -> 8.5833e-3 (a_pre)', 'conversion_U012')] / X030[0.12] - 1) * 100:.1f} %. "
    "The advective form, which drops $c\\,d(U-U_{df})/dz$, breaks the syngas balance and "
    f"moves the $U$ = 0.40 conversion from {X030[0.40] * 100:.1f} % to {x_adv * 100:.1f} %. "
    "With no outlet condition no gas leaves the large bubbles by convection; `newton` "
    f"still converges at $U$ = 0.12, to {x_none12 * 100:.1f} %, a plausible number for "
    "the wrong reason, and "
    + ("fails at 0.40. " if np.isnan(x_none40) else f"gives {x_none40 * 100:.1f} % at 0.40. ")
    + "The balance and the CO/H₂ equality stay inside their bounds under every "
    "transcription row (they are identities) and fail only on the formula defects. Three "
    "claims are structural: `data_rows`, the length of the committed CSV, and the two that "
    "record what an identity cannot see, `holdup_rescaled_C_shift` (the figure cannot "
    "separate $C$ from the exponent) and `balance_blind_to_contraction`."))

# %% [markdown]
# ## What pymrm adds
#
# **The reactor as one Newton system.** Gas profiles and liquid concentrations are
# solved together with an exact sparse Jacobian, from a flat start, in a few
# iterations; the constant convection operator is assembled once, and writing the
# balance for the molar flux makes it conservative for the state-dependent
# velocity of eq. 21. The syngas balance closes to round-off on every solve, and the
# finite-volume conversion converges at first order to an independent ODE route.
#
# **What the paper's numbers rest on.** The prefactor as printed is $10^6$ too large;
# Krishna and Sie (2000) print the right one, and the decade table shows that the
# reactor confirms it. The rate that Yates and Satterfield measured as moles of CO plus
# H₂ enters eqs. 19 and 20 as moles of CO. The page computes the reactor both ways, so
# the difference between the authors' conversions and those of the measured rate is a
# number, not a remark. The sensitivity test (doubling $a$: +56.9 % here, +60 % in the
# paper) supports the kinetics.
#
# **What eq. 21's conversion has to be.** Read as a molar conversion the
# contraction is self-consistent; read as a concentration ratio it is inconsistent with
# its own exit by 16.2 points. The paper's results do not decide between them.
#
# **What is not established.** The reactor is never compared with a measurement:
# the paper compares with none, so every conversion is checked against the authors' own
# simulation output. The model lies above their Figure 6 by an amount that grows as the
# solids fraction falls, and the cause is not identified.
# The holdup is compared with measurements in 0.10 m and 0.38 m columns at ambient
# pressure, to which its coefficient was fitted, while the reactor runs at 7 m and
# 30 bar: eq. 11's pressure factor and the $D_T$ cap are used outside anything tested
# here. Axial dispersion in the slurry is assumed away.
#
# ## Reuse
#
# ```python
# from model import Operating, SlurryColumn, reactor_ode
#
# op = Operating(U=0.30, eps_s=0.30)                 # PARAMS overrides as keywords
# sol = SlurryColumn(op, n=1600).solve()             # pymrm, one newton solve
# sol.syngas_conversion(), reactor_ode(op)["syngas_conversion"]
# ```
#
# **`hydrodynamics`** takes $(U, \varepsilon_s)$ and returns the two-class split; it
# is the slurry extension of what [`F1.4`](../F1.4-krishna-ellenberger-holdup/)
# tests for gas-liquid systems. Use `F1.4`'s eq. 19 with 0.268 for solid-free
# systems and this one with 0.3 above $\varepsilon_s = 0.16$; they are not
# interchangeable.
#
# **Before changing `d_t`:** at and above 1 m the cap makes the exponent inert, so a
# 7 m and a 1.5 m column are the same here. Below 1 m the exponent is live; Figure 3
# supports it between 0.10 and 0.38 m, and from there to 1 m it is an extrapolation.
#
# **The solids fraction** must stay below 0.3857, where eq. 7 brings the small-bubble
# holdup to zero; `hydrodynamics` raises a `ValueError` above that.
#
# **`SlurryColumn` is the reusable pymrm piece**: a plug-flow phase whose velocity
# depends on its own composition, exchanging with lumped phases, in one Newton
# solve. Three things to carry over:
#
# - Write the balance for the molar flux, `q = s(state) y`, and convect `q` with a
#   constant unit-velocity operator. The advective form $(U-U_{df})\,dc/dz$ loses
#   $c\,d(U-U_{df})/dz$ and breaks the balance.
# - Give the outlet `{"outflow": True}` and read the exit with
#   `compute_boundary_values`. With no condition the outlet is closed to
#   convection; the solve can still converge to a plausible conversion.
# - Read eq. 21's conversion as molar, $s = (1+\alpha)/(1+\alpha r)$.
#
# **For a design with the Yates-Satterfield catalyst** pass `nu=(1/3, 2/3)`
# (`NU_MEASURED` in `model.py`): the default `nu=(1, 2)` reproduces the paper, not the
# measured rate (see [`C2.7`](../C2.7-yates-satterfield-fischer-tropsch/)). The rate was
# fitted at 5 to 15 bar; at 30 bar and low conversion it is extrapolated.
#
# **To adapt it:** replace `rate` and `kinetics`, set the solubilities,
# diffusivities, `inert` and `alpha` for the feed; the reactor geometry is `DT` and
# `H` in `PARAMS`. Change `rho_g` together with `P`: the gas density sets the
# small-bubble holdup and does not follow the pressure by itself.
#
# **Related pages.** [`F1.4`](../F1.4-krishna-ellenberger-holdup/) (the gas-liquid
# form of its holdup correlation), [`E2.1`](../E2.1-kunii-levenspiel-bubbling-bed/) (a
# fast, catalyst-poor phase exchanging with a slow one), `F2.2`, `C2.7`,
# [`F3.1`](../F3.1-hatta-regimes/) (when reaction moves into the film).
#
# **Cite the source, not this page:** Maretto, C. and Krishna, R., *Modelling of a
# bubble column slurry reactor for Fischer–Tropsch synthesis*, Catalysis Today
# **52**(2-3) 279–289 (1999),
# [doi:10.1016/S0920-5861(99)00082-6](https://doi.org/10.1016/S0920-5861(99)00082-6).
# The kinetics are from Yates, I. C. and Satterfield, C. N., Energy & Fuels **5**,
# 168–173 (1991), [doi:10.1021/ef00025a029](https://doi.org/10.1021/ef00025a029); the
# right prefactor and diffusivities are printed in Krishna, R. and Sie, S. T., Fuel
# Processing Technology **64**, 73–105 (2000),
# [doi:10.1016/S0378-3820(99)00128-9](https://doi.org/10.1016/S0378-3820(99)00128-9); the
# holdup correlations are fitted in Krishna, R. et al., AIChE Journal **43**, 311–316
# (1997), [doi:10.1002/aic.690430204](https://doi.org/10.1002/aic.690430204).

# %%
# Numbers stated in the Markdown cells, each checked against its claim.
PROSE = [("92 %", "fig6_reading_eps_s_030_U012"), ("62 %", "fig6_reading_eps_s_030_U040"),
         ("87 %", "fig6_reading_eps_s_035_U030"), ("3.4 %", "holdup_mad_038m_centroid"),
         ("6.5 %", "rate_gain_lower_co_kla_third"), ("4.9 %", "rate_loss_lower_h2_kla_third"),
         ("0.3 %", "fig6_absdev_max_eps_s_035"), ("13.5 %", "fig6_dev_max_eps_s_020"),
         ("93.5 %", "conversion_U012"), ("65.8 %", "conversion_U040"),
         ("96.3 %", "paper_implied_conversion_U012"), ("63.5 %", "paper_implied_conversion_U040"),
         ("8.852e-3", "a_from_yates_table_v"),
         ("1.6e4", "rate_feed_printed"), ("1.6e-2", "rate_feed_corrected"),
         ("5.4e-3", "rate_needed_U012"), ("2.9", "rate_feed_over_needed"),
         ("99.6 %", "conversion_a+3_CO_U012"), ("99.9 %", "conversion_a+3_CO_U040"),
         ("73.1 %", "conversion_a-3_syngas_U012"), ("24.3 %", "conversion_a-3_syngas_U040"),
         ("0.003", "fig6_absdev_max_eps_s_035"),
         ("0.018", "fig6_dev_min_eps_s_030"), ("0.039", "fig6_dev_max_eps_s_030"),
         ("0.044", "fig6_dev_min_eps_s_025"), ("0.082", "fig6_dev_max_eps_s_025"),
         ("0.089", "fig6_dev_min_eps_s_020"), ("0.135", "fig6_dev_max_eps_s_020"),
         ("0.067", "fig6_rms"), ("0.33", "fig6_rms_measured_rate"),
         ("0.023", "fig6_absdev_max_eps_s_035_concentration"), ("0.057", "fig6_rms_concentration"),
         ("0.16", "fig6_u90_eps_s_030"), ("0.26", "fig6_u90_eps_s_035"),
         ("0.318", "products_per_syngas"),
         ("3.5 %", "contraction_worth_U012"), ("6.5 %", "contraction_worth_U040"),
         ("0.3 %", "reading_gap_U012"), ("2.1 %", "reading_gap_U040"),
         ("63.7 %", "conversion_concentration_reading_U040"),
         ("16.2 %", "concentration_reading_chi_gap_U040"),
         ("56.9 %", "a_double_change"), ("-0.01 %", "kla_tenfold_change"),
         ("1.2 %", "kla_third_change"), ("-6.8 %", "kla_third_change_printed_D"),
         ("93.3 %", "conversion_U012_printed_D"), ("65.7 %", "conversion_U040_printed_D"),
         ("0.19", "u90_eps_s_030"), ("0.26", "u90_eps_s_035"),
         ("0.31 %", "liquid_outflow_gain_ul01"), ("1.6 %", "liquid_outflow_gain_ul1"),
         ("0.454", "c_dt_product_0p10m"), ("1.514", "eps_b_ratio_0p10m_to_7m"),
         ("2.1 %", "holdup_mad_038m"), ("26 %", "holdup_bias_038m_no_exponent"),
         ("-17 %", "holdup_bias_038m_double_exponent"),
         ("60.6 %", "conversion_U040_dt010")]
for _lit, _name in PROSE:   # a "%" literal on a points quantity reads as percentage points
    claims.says(_lit, _name)
print(f"{len(PROSE)} prose literals checked against claims; "
      f"{len(claims.metrics)} claims, {len(BREAK)} break rows")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload

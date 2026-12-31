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
# title: "Steam methane reforming: the Xu-Froment intrinsic kinetics"
# description: "The Xu-Froment rate equations, rebuilt from the printed 1989 tables, reproduce the 61 conversions of the paper's Figures 2 and 3, which are among the data the constants were fitted to, to 0.0017 on average."
# categories: [sec:C, struct:S1, struct:S2, tier:T1, data:tier2, data:tier4, phase:gas, phase:gas-solid]
# date: 2026-07-26
# ---
#
# # Steam methane reforming: the Xu-Froment intrinsic kinetics
#
# **Catalog ID:** `C2.1` · **Structures:** `S1` (0D/1D reaction network), `S2` (plug flow with reaction) · **Tier:** T1
#
# Many steam-reformer models use the three rate equations of Xu and Froment (1989),
# which this page rebuilds from the printed tables and solves for the isothermal
# laboratory bed. **With nothing fitted here, they reproduce the paper's 61 plotted
# measurements of conversion at 773 to 848 K, 10 bar, H₂O/CH₄ = 3 and H₂/CH₄ = 1.25 to
# 0.0017 on average, 2.7 % of the mean measured conversion.** These runs are among those
# the constants were estimated from, so the agreement tests the solution and would show a
# gross misreading of most constants; it does not test the law beyond its data. It hardly sees
# the adsorption constants of H₂ and CO: a factor of two in either changes the 0.0017 by about
# 0.0003 or less. The equilibrium constants are not printed in the paper and come from a
# correlation.

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2026.12.31.4"  # replaced by the release tag at publication
PYMRM = ">=3.3.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.1-xu-froment-smr"  # equals the page directory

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
import re
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from scipy.optimize import brentq
from pymrm.checks import observed_orders
from gallery_utils import Claims, cite_data, load_data, load_meta
from model import (ATOMS, R_KJ, SPECIES, STOICH, SteamReformer, XuFroment, half_ulp,
                   partial_pressures, reference_profile, reference_solution, round_trip,
                   shomate_equilibrium)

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
# Steam reforming is how most of the world's hydrogen is made. Methane and steam
# go into rows of tubes packed with a nickel catalyst, sitting in a fired furnace
# at 675-1000 K and 30 bar, and come out as synthesis gas. The tubes are the most
# expensive part of the plant and they fail by creep, so how fast the reaction
# actually runs, and therefore how much heat has to cross the tube wall and
# where, is a materials question as much as a chemical one.
#
# Most kinetic studies, the paper says, either neglect the (severe) diffusion
# limitation or resort to *effective* rate equations, which do not
# account for it explicitly. Effective constants have it absorbed in them, so they
# cannot be combined with a diffusion model without double-counting.
#
# Xu and Froment set out to measure the **intrinsic** kinetics instead, on
# catalyst crushed to 0.18-0.25 mm, where they show diffusion no longer limits,
# and to do it mechanistically rather than by curve-fitting a power law. They
# enumerated 11 candidate reactions, cut them down thermodynamically, built two
# surface mechanisms, generated 21 candidate sets of three rate equations from
# them, and discriminated between the sets on 220 steam-reforming runs plus 60
# runs on the reverse water-gas shift and methanation.
#
# What survived is the triangular scheme
#
# $$
# \mathrm{I}\;\;\mathrm{CH_4 + H_2O \rightleftharpoons CO + 3H_2}, \qquad
# \mathrm{II}\;\;\mathrm{CO + H_2O \rightleftharpoons CO_2 + H_2}, \qquad
# \mathrm{III}\;\;\mathrm{CH_4 + 2H_2O \rightleftharpoons CO_2 + 4H_2},
# $$
#
# with reaction III a *parallel* route to CO₂ rather than CO₂ being formed only
# through CO. That was the paper's substantive claim, and it came from the data:
# the ratio $V(\mathrm{II})$ does not extrapolate to the origin as space time
# goes to zero, from which the authors conclude that CO₂ is unlikely to be formed
# exclusively out of CO.

# %% [markdown]
# ## The published model
#
# **Rate equations** (the paper's Eqs. 3). All three share one denominator,
# because all three are assumed to occur on the same active sites:
#
# $$
# r_1 = \frac{k_1}{p_{\mathrm{H_2}}^{2.5}}
#       \left( p_{\mathrm{CH_4}} p_{\mathrm{H_2O}}
#              - \frac{p_{\mathrm{H_2}}^{3} p_{\mathrm{CO}}}{K_1} \right) \Big/ \mathrm{DEN}^2
# $$
#
# $$
# r_2 = \frac{k_2}{p_{\mathrm{H_2}}}
#       \left( p_{\mathrm{CO}} p_{\mathrm{H_2O}}
#              - \frac{p_{\mathrm{H_2}} p_{\mathrm{CO_2}}}{K_2} \right) \Big/ \mathrm{DEN}^2
# $$
#
# $$
# r_3 = \frac{k_3}{p_{\mathrm{H_2}}^{3.5}}
#       \left( p_{\mathrm{CH_4}} p_{\mathrm{H_2O}}^{2}
#              - \frac{p_{\mathrm{H_2}}^{4} p_{\mathrm{CO_2}}}{K_3} \right) \Big/ \mathrm{DEN}^2
# $$
#
# $$
# \mathrm{DEN} = 1 + K_{\mathrm{CO}} p_{\mathrm{CO}} + K_{\mathrm{H_2}} p_{\mathrm{H_2}}
#              + K_{\mathrm{CH_4}} p_{\mathrm{CH_4}}
#              + K_{\mathrm{H_2O}} \frac{p_{\mathrm{H_2O}}}{p_{\mathrm{H_2}}}
# $$
#
# There is **no $K_{\mathrm{CO_2}}$ term.** It was never statistically
# significant, from either data set, and the paper says so explicitly. Adding one
# is a common way to silently change the model.
#
# **Species rates** (Eq. 4), for steam reforming:
#
# $$
# r_{\mathrm{CO}} = r_1 - r_2, \qquad
# r_{\mathrm{CO_2}} = r_2 + r_3, \qquad
# r_{\mathrm{CH_4}} = r_1 + r_3
# $$
#
# **Reactor** (Eq. 1). The kinetic runs were done in an integral fixed bed,
# isothermal and isobaric, integrated in the space time $W/F^{0}_{\mathrm{CH_4}}$:
#
# $$
# \frac{\mathrm{d}x_{\mathrm{CH_4}}}{\mathrm{d}(W/F^{0}_{\mathrm{CH_4}})} = r_{\mathrm{CH_4}},
# \qquad
# \frac{\mathrm{d}x_{\mathrm{CO_2}}}{\mathrm{d}(W/F^{0}_{\mathrm{CH_4}})} = r_{\mathrm{CO_2}},
# \qquad x = 0 \;\text{at}\; W/F^{0}_{\mathrm{CH_4}} = 0 .
# $$
#
# Two of the three species rates are independent, so two conversions describe the
# whole composition: $x_{\mathrm{CH_4}}$, the total methane converted, and
# $x_{\mathrm{CO_2}}$, the part of it that ended up as CO₂. Per mol of methane
# fed, CH₄ is $1-x_{\mathrm{CH_4}}$, H₂O is $s - x_{\mathrm{CH_4}} - x_{\mathrm{CO_2}}$,
# H₂ is $h + 3x_{\mathrm{CH_4}} + x_{\mathrm{CO_2}}$, CO is
# $x_{\mathrm{CH_4}} - x_{\mathrm{CO_2}}$ and CO₂ is $x_{\mathrm{CO_2}}$, with $s$
# and $h$ the feed ratios H₂O/CH₄ and H₂/CH₄.
#
# | symbol | name in the code |
# |---|---|
# | $x_{\mathrm{CH_4}}, x_{\mathrm{CO_2}}$ | `u[:, 0]`, `u[:, 1]` of `SteamReformer` |
# | $W/F^{0}_{\mathrm{CH_4}}$ | `tau` |
# | $k_i, K_j$ | `XuFroment.constants(T)` |
# | $K_1, K_2, K_3$ | `XuFroment.equilibrium(T)` |
# | $r_1, r_2, r_3$ | `XuFroment.rates(...)` |
# | $s, h, p_t$ | `sr`, `hr`, `p_t` |

# %% [markdown]
# ## Parameters and assumptions
#
# **Assumptions:** isothermal and isobaric plug flow; intrinsic kinetics (the
# paper demonstrates no internal limitation at 0.18-0.25 mm and calculates
# external transport to be negligible); ideal gas; no carbon deposition, which
# the thermodynamic analysis rules out at these conditions; and the catalyst held
# at a fixed activity level, which is how the authors corrected their space times.
#
# **Three traps in this paper.** Each one silently changes the answer:
#
# 1. **The reference temperature is not the same for all parameters.**
#    $T_r = 648$ K for $k_1, k_2, k_3, K_{\mathrm{CO}}$ and $K_{\mathrm{H_2}}$,
#    but $T_r = 823$ K for $K_{\mathrm{CH_4}}$ and $K_{\mathrm{H_2O}}$. Using
#    648 K for all seven multiplies $K_{\mathrm{CH_4}}$ and $K_{\mathrm{H_2O}}$ by a
#    constant factor at every temperature (Validation, check 1, prints both).
# 2. **Three activity levels.** Table 6 is footnoted *reference activity*, the
#    partially deactivated catalyst. Multiply the rate coefficients by **1.225**
#    for the reverse water-gas shift and methanation reference level (the curves
#    in the paper's Figures 4 and 5 were drawn that way), and by **2.246** for
#    fresh catalyst. The steam-reforming data used here need *neither*.
# 3. **Most exponents do not survive OCR.** In the PDF text layer
#    $8.664 \times 10^{-7}$ comes out as `8.664 lo-'`. Every parameter below was
#    read from a 600 dpi render of the printed page instead, and none was
#    repaired by inference: a misread exponent is a wrong rate constant with no
#    outward sign. The Table 5 to Table 6 round trip in the validation section is
#    the check on that reading.
#
# **What the paper does not give: the equilibrium constants.** $K_1$, $K_2$ and
# $K_3$ appear in the rate equations but are tabulated nowhere in it, so they must
# come from elsewhere. This page uses the correlations usually quoted with these
# kinetics (Twigg, *Catalyst Handbook*, 2nd ed., 1989),
# $K_1 = \exp(-26830/T + 30.114)$ bar², $K_2 = \exp(4400/T - 4.036)$ and
# $K_3 = K_1 K_2$, and then tests them against the paper's own Table 7 reaction
# enthalpies. That tests their slopes only; their values are compared with NIST
# data under What pymrm adds.

# %%
par = load_data("xu-froment-1989-parameters.csv", page=PAGE)
par_txt = load_data("xu-froment-1989-parameters.csv", page=PAGE, dtype=str)  # as printed
obs = load_data("xu-froment-1989-conversion.csv", page=PAGE)
obs_meta = load_meta("xu-froment-1989-conversion.csv", page=PAGE)
cond = obs_meta["conditions"]

P_T = float(cond["pressure_bar"])     # total pressure, bar (figure captions)
SR = float(cond["h2o_ch4_molar"])     # H2O/CH4 in the feed (figure captions)
HR = float(cond["h2_ch4_molar"])      # H2/CH4 in the feed (Table 1)
TEMPS = [float(T) for T in cond["temperatures_K"]]   # K, the four curves
TAU_MAX = 0.45                        # g_cat h / mol_CH4, beyond the last run
N_TAU = 1000                          # cells in tau (Validation, check 4)
shomate = load_data("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer")
kin = XuFroment.from_table(par)       # Table 6 A, Table 5 E, the correlation above
print(f"p_t = {P_T} bar, H2O/CH4 = {SR}, H2/CH4 = {HR}, T = {TEMPS} K")

# %% [markdown]
# ## The data
#
# Two datasets extracted from the paper, both carrying a provenance sidecar, and one
# borrowed table of thermodynamic data.
#
# The **parameters** are Tables 5 and 6 read off a 600 dpi page render. The
# **measurements** are the experimental markers of Figures 2 and 3: total
# methane conversion and conversion into CO₂ against space time, at the
# conditions printed above, at four temperatures. The smooth curves on those
# figures are the authors' own model and were deliberately *not* extracted, so
# what follows compares this implementation against measurements rather than
# against someone else's fit. The sidecar records the cross-figure pairing of
# the two digitisations, the carbon closure $x_{\mathrm{CO_2}} \le x_{\mathrm{CH_4}}$
# and one merged glyph in Figure 2 that was recorded once rather than guessed.
#
# The **NIST data** are the Shomate coefficients in `nist-webbook-shomate.csv` of page
# `D3.8`. That page notes that the ranges of a species meet with small enthalpy steps
# (the largest here at 1300 K, for CH₄) and its sidecar that the H₂O row starts at 500 K; neither
# touches the temperatures of the runs. `D3.8` compares this page's
# correlation with the JANAF tables only at its own outlet temperatures, 1153 to 1412 K, and finds it 4 to 12 % low there.

# %%
print(par[["symbol", "A", "E_or_dH_kJ_per_mol", "value_at_Tref", "T_ref_K"]]
      .to_string(index=False))
print()
print(obs.groupby(["quantity", "temperature_K"]).size().unstack().to_string())
N_OBS = len(obs)
claims.exact("n_measurements", N_OBS, note="digitised markers of Figures 2 and 3")
brk("the markers of Figure 2 only", "n_measurements", int((obs.figure == 2).sum()))
print(f"\n{N_OBS} measurements ({(obs.quantity == 'x_CH4').sum()} x_CH4, "
      f"{(obs.quantity == 'x_CO2').sum()} x_CO2), W/F from {obs.W_F.min():.3f} to "
      f"{obs.W_F.max():.3f} g_cat h/mol_CH4")
claims.value("W_F_measured_max", obs.W_F.max(), unit="g_cat h/mol_CH4",
             note="the last measured space time; the computed bed ends at TAU_MAX")
_err = " ".join(obs_meta["acquisition"]["estimated_error"].split())
brk("the bed outlet TAU_MAX read as the last measurement", "W_F_measured_max", TAU_MAX)
print("digitisation error (sidecar): " + _err)
claims.value("digitisation_error_conversion",
             float(re.search(r"\+/-\s*([0-9.]+) in conversion", _err).group(1)),
             note="read from the data sidecar's estimated_error")
brk("regular expression matching the W/F error instead of the conversion error",
    "digitisation_error_conversion",
    float(re.search(r"\+/-\s*[0-9.]+ in conversion and \+/-\s*([0-9.]+) in W/F", _err).group(1)))
print(cite_data(obs_meta))
print(cite_data(load_meta("nist-webbook-shomate.csv", page="D3.8-degroote-froment-cpox-adiabatic-reformer")))

# %% [markdown]
# ## PyMRM implementation
#
# The reactor is pure convection with a source: $\mathrm{d}(v\,x)/\mathrm{d}\tau
# = r$ with $v = 1$ and $\tau = W/F^{0}_{\mathrm{CH_4}}$. That is
# `construct_convflux_upwind` followed by `construct_div` (`nu=0`), exactly as for
# a plug flow in space: the coordinate being a space time rather than a length
# changes nothing about the operators. Both are assembled once in
# `SteamReformer._build_operators`.
#
# **Boundary conditions**, on the outward normal. At the inlet ($-\tau$) the
# conversions are zero, $x = 0$: `{"a": 0, "b": 1, "d": 0}`. The outlet is a
# pure convective outflow, `{"outflow": True}`: what leaves is what the last cell
# holds, and no condition is imposed on the profile. The outlet value is read on
# the outlet face with `compute_boundary_values` (`SteamReformer.outlet`).
#
# **State and Jacobian.** The state is `(n_tau, 2)`, space time first and the two
# conversions last. The source at a cell depends only on that cell's two
# conversions, so the default `NumJac(shape)` stencil, which couples the last axis
# in full, has exactly the structure of the true Jacobian: one $2\times2$ block per
# cell. Nothing here needs `axes_diagonals`; the coupling between cells comes in
# analytically through the convection operator. `newton` starts from $x = 0$ and
# `solve` raises unless it converges.
#
# **What first-order upwind means here.** With $v = 1$ the upwind balance of cell
# $i$ is $(u_i - u_{i-1})/\Delta\tau = r(u_i)$: backward Euler in $\tau$. Reading
# a measurement at an arbitrary $\tau$ needs an interpolation, and two readings
# are natural: between cell centres, or between the upwind face values (each cell
# value placed at its downstream face). Both are first order; check 4 measures
# which one is closer to the exact profile.

# %%
def solve_all(k, n_tau=N_TAU, **kw):
    """The four isothermal reactors of Figures 2 and 3 for kinetics ``k``."""
    return {T: SteamReformer(k, T, P_T, SR, HR, tau_max=TAU_MAX, n_tau=n_tau, **kw).solve()
            for T in TEMPS}


models = solve_all(kin)
for T, m in models.items():
    print(f"T = {T:.0f} K   Newton iterations: {m.result.nit}   "
          f"backward error (here {m.backward_error():.1e})")

# %% [markdown]
# ## Results
#
# The two panels are the paper's Figures 2 and 3 rebuilt: markers are the
# digitised measurements, lines are this implementation. Nothing was fitted:
# the preexponential factors are Table 6 and the energies Table 5, as printed.

# %%
COL = {773.0: "tab:blue", 798.0: "tab:green", 823.0: "tab:orange", 848.0: "tab:red"}
MRK = {773.0: "o", 798.0: "^", 823.0: "s", 848.0: "D"}
FIELD = {"x_CH4": 0, "x_CO2": 1}

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharex=True)
for ax, (q, lab) in zip(axes, [("x_CH4", r"$x_{\mathrm{CH_4}}$, total methane converted"),
                               ("x_CO2", r"$x_{\mathrm{CO_2}}$, methane converted into CO$_2$")]):
    for T in TEMPS:
        m = models[T]
        ax.plot(m.tau_c, m.u[:, FIELD[q]], color=COL[T], lw=1.6)
        s = obs[(obs.quantity == q) & (obs.temperature_K == T)]
        ax.plot(s.W_F, s.value, MRK[T], color=COL[T], ms=5, mfc="none", mew=1.3,
                label=f"{T:.0f} K")
    ax.set_xlabel(r"$W/F^{0}_{\mathrm{CH_4}}$  (g$_\mathrm{cat}$ h / mol$_{\mathrm{CH_4}}$)")
    ax.set_ylabel(lab + "  (-)")
    ax.set_xlim(0, TAU_MAX)
    ax.set_ylim(0, None)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False,
           title="markers: measured   ·   lines: pymrm")
fig.suptitle("Xu & Froment (1989) Figures 2 and 3, reproduced from Tables 5 and 6", fontsize=11)
fig.tight_layout(rect=(0, 0.13, 1, 1))
plt.show()

# %%
def deviations(ms, read="centre"):
    """Model minus measurement at every digitised point, in the order of ``obs``."""
    return np.array([ms[r.temperature_K].at(r.W_F, FIELD[r.quantity], read=read) - r.value
                     for r in obs.itertuples()])


res = obs.copy()
res["dev"] = deviations(models)
res["model"] = res.value + res.dev
summary = (res.groupby(["quantity", "temperature_K"])["dev"]
             .agg(n="size", MAD=lambda s: s.abs().mean(),
                  worst=lambda s: s.abs().max(), bias="mean").round(5))
print(summary.to_string())
print(f"\noverall: n = {len(res)}   MAD = {res.dev.abs().mean():.5f}   "
      f"worst = {res.dev.abs().max():.5f}   bias = {res.dev.mean():+.5f}")

# %% [markdown]
# ## Validation
#
# Five checks. The first two test the *parameters*, the part of this page that a
# bad page render would silently corrupt; the third tests the mole bookkeeping;
# the fourth the discretisation and the solver against an independent
# integration; the fifth the model against the measurements. Every number is
# registered as a claim, and each check injects the defects it is meant to catch,
# through an argument or a parameter, and prints whether the claim's own check
# fails. The break table at the end of "What pymrm adds" collects every row.
#
# **What the deviations of check 1 are.** 5 of the 7 rows deviate by more than the
# printed digits of $E$, $A$ and the reference value allow together, so rounding
# is not the cause, although the 0.1 kJ/mol digit of $E$ alone allows 0.93 % on the
# `A` of `k1`. The deviations grow with $|E|/(R\,T_r)$, and all seven fall inside the
# rounding if $R\,T_r$ is slightly smaller, for example with $R = 8.312$ instead of
# 8.314 J/(mol K). The paper prints no value of $R$, so which of the two differs is
# not established. This common offset hides single-digit slips from the worst
# deviation, a `max()` over seven rows. The page therefore also divides each row by
# *its own* printed precision and sums the seven ratios, a statistic that every row
# reaches.

# %%
# 1. Table 5 -> Table 6 round trip. A = value(T_ref) exp(E / (R T_ref)) for the rate
#    coefficients, and the same with dH for the adsorption constants. It tests both
#    readings at once, and the split reference temperature, which is in the formula.
#    The printed digits come from the CSV read as text, so the precision of every
#    entry is the precision it was printed with.
ROWS = [dict(symbol=r.symbol, A=r.A, E=r.E_or_dH_kJ_per_mol, val=r.value_at_Tref,
             T_ref=float(r.T_ref_K)) for r in par_txt.itertuples()]


def rt_metrics(rows, T_ref=None, R=R_KJ):
    rt = round_trip(rows, T_ref=T_ref, R=R)
    return (max(r["rel_pct"] for r in rt), max(r["ratio"] for r in rt),
            sum(r["ratio"] for r in rt), rt)


def rows_with(symbol, key, new):
    """The printed rows with one entry of ``symbol`` replaced by the string ``new``."""
    out = [dict(r) for r in ROWS]
    for r in out:
        if r["symbol"] == symbol:
            r[key] = new
    return out


RT_WORST_PCT, RT_WORST_RATIO, RT_RATIO_SUM, RT = rt_metrics(ROWS)
print("1. Table 5 -> Table 6 round trip, each row against its own printed precision")
print(f"   {'symbol':6s} {'T_ref':>6s} {'A':>10s} {'A computed':>11s} {'rel %':>8s} "
      f"{'bound %':>8s} {'ratio':>7s}")
for r in RT:
    print(f"   {r['symbol']:6s} {r['T_ref']:6.0f} {r['A']:10.4g} {r['A_computed']:11.4g} "
          f"{r['rel_pct']:8.4f} {r['bound_pct']:8.4f} {r['ratio']:7.3f}")
E_SHARE = half_ulp(ROWS[0]["E"]) / (R_KJ * ROWS[0]["T_ref"]) * 100
print(f"   worst deviation {RT_WORST_PCT:.4f} %; half a unit of E = {ROWS[0]['E']} kJ/mol "
      f"at {ROWS[0]['T_ref']:.0f} K is {E_SHARE:.2f} % on A by itself")
print(f"   worst ratio to printed precision {RT_WORST_RATIO:.2f}, sum over the seven rows "
      f"{RT_RATIO_SUM:.3f}")

# The same rows with a slightly smaller gas constant: the common offset goes.
R_ALT = 8.312e-3   # kJ/(mol K)
ALT_PCT, ALT_RATIO, ALT_SUM, RT_ALT = rt_metrics(ROWS, R=R_ALT)
N_OVER = claims.count("param_round_trip_rows_over_precision", [r["ratio"] for r in RT], 1.0,
                      min_margin=0.05, note="rows whose deviation exceeds their printed precision")
print(f"   {N_OVER} of {len(RT)} rows deviate by more than their printed digits allow")
print(f"   with R = {R_ALT * 1e3:.3f} instead of {R_KJ * 1e3:.3f} J/(mol K) (R T_ref smaller by "
      f"{(1 - R_ALT / R_KJ) * 100:.3f} %): worst deviation {ALT_PCT:.4f} %, worst ratio "
      f"{ALT_RATIO:.2f}, sum {ALT_SUM:.3f}")
claims.value("param_round_trip_worst_ratio_R8312", ALT_RATIO,
             note="worst ratio to printed precision with R = 8.312 J/(mol K)")
brk("R = 8.312 instead of 8.314 J/(mol K) (round_trip(..., R=8.312e-3))",
    "param_round_trip_rows_over_precision", int(sum(r["ratio"] > 1 for r in RT_ALT)))

# The same round trip with 648 K forced on every parameter: the split reference
# temperature is not a detail one can round off.
TREF = {r["symbol"]: r["A_computed"] / r["A"] for r in round_trip(ROWS, T_ref=648.0)}
print("   with 648 K for every parameter:   "
      + "   ".join(f"{s} off by a factor of {TREF[s]:.3g}" for s in ("K_CH4", "K_H2O")))

claims.value("param_round_trip_worst_pct", RT_WORST_PCT, unit="%")
claims.value("param_round_trip_worst_ratio_to_precision", RT_WORST_RATIO)
claims.value("param_round_trip_ratio_sum", RT_RATIO_SUM)
claims.value("e_precision_share_pct", E_SHARE, unit="%",
             note="half a unit of k1's printed E at 648 K, as a share of A")
claims.value("tref_slip_factor_K_CH4", TREF["K_CH4"])
claims.value("tref_slip_factor_K_H2O", TREF["K_H2O"])

print("\n   injected transcription defects (each re-runs the round trip):")
print(f"   {'injected defect':46s}{'worst %':>10}{'worst ratio':>13}{'sum ratios':>12}"
      f"{'worst ratio, R = 8.312':>24}")
print(f"   {'as printed':46s}{RT_WORST_PCT:10.4f}{RT_WORST_RATIO:13.2f}{RT_RATIO_SUM:12.3f}"
      f"{ALT_RATIO:24.2f}")
ALT_DEFECT = []
RT_DEFECTS = [("K_CO", "A", "8.32e-5"), ("k3", "A", "1.002e15"), ("K_H2O", "A", "1.71e5"),
              ("k2", "A", "1.965e6"), ("k1", "A", "4.226e15"), ("k1", "E", "240.2"),
              ("K_CH4", "val", "0.1719"), ("k1", "E", "241.1"), ("k1", "A", "4.225e14"),
              ("K_CH4", "T_ref", 648.0)]
for sym, key, new in RT_DEFECTS:
    old = next(r[key] for r in ROWS if r["symbol"] == sym)
    lab = f"{sym} {key} {old} -> {new} (rows_with('{sym}', '{key}', {new!r}))"
    w, wr, sm, _ = rt_metrics(rows_with(sym, key, new))
    brk(lab, "param_round_trip_worst_pct", w)
    brk(lab, "param_round_trip_worst_ratio_to_precision", wr)
    brk(lab, "param_round_trip_ratio_sum", sm)
    ALT_DEFECT.append(rt_metrics(rows_with(sym, key, new), R=R_ALT)[1])
    brk(lab, "param_round_trip_worst_ratio_R8312", ALT_DEFECT[-1])
    print(f"   {lab[:46]:46s}{w:10.4f}{wr:13.2f}{sm:12.3f}{ALT_DEFECT[-1]:24.2f}")
_sum_rows = [c for r, mt, _, _, c in BREAK if mt == "param_round_trip_ratio_sum"]
_max_rows = [c for r, mt, _, _, c in BREAK if mt == "param_round_trip_worst_pct"]
print(f"   the sum fails its check for {sum(_sum_rows)} of {len(_sum_rows)} rows, the worst "
      f"deviation for {sum(_max_rows)} of {len(_max_rows)}; with R = 8.312 the worst ratio "
      f"exceeds 1 for {sum(v > 1 for v in ALT_DEFECT)} of {len(ALT_DEFECT)}")
_r = rows_with("k1", "E", "240.10")
brk("k1 E printed as 240.10 (one more digit)", "e_precision_share_pct",
    half_ulp(_r[0]["E"]) / (R_KJ * _r[0]["T_ref"]) * 100)
for sym, new in (("K_CH4", "-38.82"), ("K_H2O", "89.68")):
    old = next(r["E"] for r in ROWS if r["symbol"] == sym)
    f = {r["symbol"]: r["A_computed"] / r["A"]
         for r in round_trip(rows_with(sym, "E", new), T_ref=648.0)}
    brk(f"{sym} E {old} -> {new} (rows_with('{sym}', 'E', {new!r}))",
        f"tref_slip_factor_{sym}", f[sym])

# %% [markdown]
# The first column of that table is the blind spot made visible: several
# single-digit slips leave the worst deviation where it is, and the `k3`
# transposition, in the row that sets the maximum, moves it *down*. The sum of
# per-row ratios moves by more than its 5 % check for every injection but one,
# and that one is a change of one unit in the fourth significant figure of `k1`'s
# preexponential, below the printed precision, so no round trip built from these digits
# can resolve it. Compare the sum, not the maximum, when re-reading these tables.

# %%
# 2. Equilibrium correlation against the paper's own thermodynamics.
#    d ln K / d(1/T) = -dH/R, so the correlation slopes ARE reaction enthalpies and
#    can be compared with Table 7 (values at 948 K).
TABLE7 = {"I": 224.0, "II": -37.3, "III": 187.5}   # kJ/mol at 948 K, the paper's Table 7


def eq_worst_pct(k):
    dh = k.vant_hoff_enthalpies()
    return max(abs(dh[r] - TABLE7[r]) / abs(TABLE7[r]) * 100 for r in TABLE7)


print("2. van 't Hoff slopes of K_i against Xu & Froment Table 7 (948 K)")
for r, v in kin.vant_hoff_enthalpies().items():
    print(f"   dH_{r:<3s} correlation {v:8.2f}   paper {TABLE7[r]:8.2f} kJ/mol   "
          f"{abs(v - TABLE7[r]) / abs(TABLE7[r]) * 100:5.2f} %")
EQ_WORST = eq_worst_pct(kin)
claims.value("equilibrium_vs_table7_worst_pct", EQ_WORST, unit="%")
print(f"   worst {EQ_WORST:.2f} %; K3 = K1 K2 closes the triangle by construction")
a1, b1, a2, b2 = kin.eq
for lab, eq in ((f"K1 slope a1 {a1:g} -> 26380 (transposition)", (26380.0, b1, a2, b2)),
                (f"K2 slope a2 {a2:g} -> 4040 (transposition)", (a1, b1, 4040.0, b2)),
                (f"K1 intercept b1 {b1:g} -> {b1 + 1:g} (K1 x e)", (a1, b1 + 1, a2, b2)),
                (f"K2 intercept b2 {b2:g} -> {b2 + 1:g} (K2 x e)", (a1, b1, a2, b2 + 1))):
    w = eq_worst_pct(replace(kin, eq=eq))
    brk(lab + " (XuFroment(eq=...))", "equilibrium_vs_table7_worst_pct", w)
    print(f"   {lab:44s} check 2 worst {w:5.2f} %")

# %% [markdown]
# **What check 2 cannot see.** Only the slopes are compared. The two intercepts
# drop out of $\mathrm{d}\ln K/\mathrm{d}(1/T)$ entirely, so a +1 slip in either
# multiplies that $K$ by $e$ at every temperature and check 2 does not move at
# all: the two intercept rows above are its blind spot, shown rather than
# assumed. What sees them is check 5, the comparison against the measurements.

# %%
# 3. Atom balances along the reactor. The conversions are defined so that C, H and
#    O balance identically for the stoichiometry of the three reactions; this checks
#    the mole bookkeeping (model.STOICH), not the solver.
def atom_gap(ms, stoich=STOICH):
    """Largest |atoms(profile) - atoms(feed)| over every cell and reactor, mol per mol CH4 fed."""
    return max(float(np.abs(ATOMS @ (stoich @ m.u.T)).max()) for m in ms.values())


ATOM_GAP = atom_gap(models)
P_MIN = min(min(float(np.min(p)) for p in partial_pressures(m.u[:, 0], m.u[:, 1], P_T, SR, HR))
            for m in models.values()) / P_T
print(f"3. C, H and O balance along all four reactors to (here {ATOM_GAP:.1e}) mol per mol CH4 fed")
print(f"   smallest partial pressure over every cell and species: (here {P_MIN:.1e}) of p_t, positive")
claims.bound("atom_balance_worst", ATOM_GAP, max=1e-12, basis="identity",
             note="atoms of STOICH @ (x_CH4, x_CO2), every cell of the four reactors")
claims.bound("min_partial_pressure_rel", P_MIN, min=0.0, basis="theory", structural=True,
             note="every rate vanishes as one of its reactants does, so no pressure crosses "
                  "zero; the stoichiometry row below does not make one negative")
_s = STOICH.copy(); _s[2] = (3.0, 0.0)
brk("H2 formed as 3 x_CH4, no x_CO2 term (stoich row H2 = (3, 0))", "atom_balance_worst",
    atom_gap(solve_all(replace(kin, stoich=_s)), _s))
_s = STOICH.copy(); _s[3] = (1.0, -2.0)
_ms = solve_all(replace(kin, stoich=_s))
brk("CO formed as x_CH4 - 2 x_CO2 (stoich row CO = (1, -2))", "min_partial_pressure_rel",
    min(min(float(np.min(p)) for p in partial_pressures(m.u[:, 0], m.u[:, 1], P_T, SR, HR, _s))
        for m in _ms.values()) / P_T)

# %% [markdown]
# **Check 4: the discretisation, against an independent integration.** The same
# two ODEs are integrated by `scipy.integrate.solve_ivp` (Radau, implicit
# Runge-Kutta with its own step control, at `rtol` 1e-12), and both routes are read
# at every one of the measured space times at every temperature. The routes share
# the rate function and nothing else: no grid, no Jacobian, no linear solver.
# The finite-volume profile is then refined (500 to 4000 cells) and the observed
# order is taken from successive differences of all the measured-point values
# together, with a check that the finest difference is far above round-off.

# %%
def ref_at_obs(k=kin, rtol=1e-12):
    """The Radau route at every measured point, in the order of ``obs``."""
    out = np.empty(len(obs))
    for T in TEMPS:
        sel = (obs.temperature_K == T).to_numpy()
        prof = reference_profile(k, T, obs.W_F[sel].to_numpy(), P_T, SR, HR, rtol=rtol)
        out[sel] = prof[np.arange(sel.sum()), obs.quantity[sel].map(FIELD).to_numpy()]
    return out


REF_OBS = ref_at_obs()
REF_TOL_GAP = float(np.abs(ref_at_obs(rtol=1e-10) - REF_OBS).max())
MODEL_OBS = res.model.to_numpy()


def disc_error(ms, read="centre"):
    return float(np.abs(obs.value.to_numpy() + deviations(ms, read) - REF_OBS).max())


DISC = disc_error(models)
DISC_FACE = disc_error(models, "face")
MAD = float(res.dev.abs().mean())
print("4. finite volumes against Radau at the measured points, n_tau = "
      f"{N_TAU}: max |difference| {DISC:.2e} (centre read), {DISC_FACE:.2e} (face read)")
print(f"   = {DISC / MAD * 100:.1f} % of the mean deviation from the data; Radau rtol 1e-10 "
      f"against 1e-12 (here {REF_TOL_GAP:.0e})")
claims.value("disc_error_max_n1000", DISC,
             note="max over the measured points of |finite volumes - Radau|, centre read")
claims.value("disc_error_share_of_mad_pct", DISC / MAD * 100, unit="%")
claims.bound("radau_reference_tolerance_gap", REF_TOL_GAP, max=1e-8, basis="tolerance",
             note="Radau at rtol 1e-10 against 1e-12, at the measured points")
for lab, ms, rd in (("face read instead of centre read (at(..., read='face'))", models, "face"),
                    ("a quarter of the cells (n_tau = 250)", solve_all(kin, 250), "centre")):
    brk(lab, "disc_error_max_n1000", disc_error(ms, rd))
    brk(lab, "disc_error_share_of_mad_pct", disc_error(ms, rd) / MAD * 100)
brk("Radau reference at rtol 1e-5 (reference_profile(..., rtol=1e-5))",
    "radau_reference_tolerance_gap", float(np.abs(ref_at_obs(rtol=1e-5) - REF_OBS).max()))

NS = (500, 1000, 2000, 4000)
LADDER = {n: solve_all(kin, n) for n in (*NS, 4001)}
OO = observed_orders(lambda n: obs.value.to_numpy() + deviations(LADDER[n]), NS)
FINEST = float(np.abs(OO["values"][-1] - OO["values"][-2]).max())
print("   refinement at the measured points: max |change| "
      + ", ".join(f"{np.abs(OO['values'][i + 1] - OO['values'][i]).max():.2e}"
                  for i in range(len(NS) - 1))
      + "; observed orders " + ", ".join(f"{o:.3f}" for o in OO["orders"]))
print(f"   finest change {FINEST:.1e} = {FINEST / (NS[-1] * EPS):.1e} times n eps at {NS[-1]} cells")
claims.bound("grid_order_observed", OO["orders"][-1], min=0.95, max=1.05, basis="theory",
             note="first-order upwind, successive differences of all measured-point values, "
                  "1000 to 4000 cells")
claims.bound("grid_finest_over_roundoff", FINEST / (NS[-1] * EPS), min=1e4, basis="theory",
             note="finest ladder change over n eps (the upwind operator's condition grows as n)")
_oo = observed_orders(lambda n: obs.value.to_numpy() + deviations(LADDER[n], "nearest"), NS)
brk("nearest cell value instead of interpolation (at(..., read='nearest'))",
    "grid_order_observed", _oo["orders"][-1])
brk("ladder whose last rung is 4001 cells after 4000", "grid_finest_over_roundoff",
    float(np.abs(obs.value.to_numpy() + deviations(LADDER[4001])
                 - OO["values"][-1]).max()) / (4001 * EPS))

BE_WORST = max(m.backward_error() for m in models.values())
claims.bound("newton_backward_error_worst", BE_WORST, max=1e-8, basis="tolerance",
             note="pymrm.checks.residual_check over the four reactors; newton backward_tol 1e-8")
brk("Newton stopped after one iteration (solve(maxfev=1, strict=False))",
    "newton_backward_error_worst",
    max(SteamReformer(kin, T, P_T, SR, HR, TAU_MAX, N_TAU).solve(maxfev=1, strict=False)
        .backward_error() for T in TEMPS))

# %% [markdown]
# The two readings of the same upwind solution differ by a factor printed above,
# and the centre read is the closer one, at every grid of the ladder: backward
# Euler places each cell value a little behind the exact profile, and reading it
# half a cell upstream, at the centre, cancels part of that lag. The page reads at
# the centres. On 1000 cells the discretisation error at the measured points is a
# small fraction of the deviation from the data, and below the digitisation error
# of the sidecar (printed under The data), so it does not decide anything that
# follows.

# %%
# 5. Against the measurements, and the defects only the measurements can see.
LONG = 0.28   # W/F above which the reactions approach equilibrium (bins below)
BINS = [(0.12, 0.20), (0.20, LONG), (LONG, 0.42)]


def data_metrics(dev):
    """Deviation metrics from model-minus-measurement values in the order of ``obs``."""
    d = obs.assign(dev=dev)
    ch4 = d[d.quantity == "x_CH4"]
    out = {"mad_conversion": d.dev.abs().mean(), "max_dev_conversion": d.dev.abs().max(),
           "bias_conversion": d.dev.mean(), "mad_x_ch4": ch4.dev.abs().mean(),
           "mad_x_co2": d[d.quantity == "x_CO2"].dev.abs().mean(),
           "mad_rel_mean_pct": d.dev.abs().mean() / d.value.mean() * 100}
    for i, (lo, hi) in enumerate(BINS):
        out[f"bias_x_ch4_bin{i + 1}"] = ch4[(ch4.W_F >= lo) & (ch4.W_F < hi)].dev.mean()
    out["bias_short_over_long"] = out["bias_x_ch4_bin1"] / out["bias_x_ch4_bin3"]
    for T in TEMPS:
        s = ch4[(ch4.temperature_K == T) & (ch4.W_F >= LONG)]
        out[f"bias_long_{T:.0f}K"] = s.dev.mean()
    for T in (TEMPS[0], TEMPS[-1]):
        s = d[d.temperature_K == T]
        out[f"mad_rel_{T:.0f}K_pct"] = s.dev.abs().mean() / s.value.mean() * 100
    return {k: float(v) for k, v in out.items()}


DM = data_metrics(res.dev.to_numpy())
print(f"5. deviation from the {N_OBS} digitised measurements")
print(f"   MAD {DM['mad_conversion']:.5f}   worst {DM['max_dev_conversion']:.5f}   "
      f"bias {DM['bias_conversion']:+.5f} in conversion")
print(f"   relative to the mean measured conversion ({obs.value.mean():.4f}): "
      f"{DM['mad_rel_mean_pct']:.1f} %; at 773 K alone {DM['mad_rel_773K_pct']:.1f} %, at 848 K "
      f"{DM['mad_rel_848K_pct']:.1f} %")
for k, v in DM.items():
    claims.value(k, v, unit="%" if k.endswith("_pct") else "-")

DATA_CASES = [
    (f"K1 intercept b1 {b1:g} -> {b1 + 1:g} (XuFroment(eq=...))", replace(kin, eq=(a1, b1 + 1, a2, b2))),
    (f"K2 intercept b2 {b2:g} -> {b2 + 1:g} (XuFroment(eq=...))", replace(kin, eq=(a1, b1, a2, b2 + 1))),
    (f"K_CO A {kin.A['K_CO']:g} -> 8.32e-05 (kin.edited('K_CO', A=8.32e-5))", kin.edited("K_CO", A=8.32e-5)),
    (f"k1 A {kin.A['k1']:g} -> 4.255e+15 (kin.edited('k1', A=4.255e15))", kin.edited("k1", A=4.255e15)),
    (f"k3 A {kin.A['k3']:g} -> 1.002e+15 (kin.edited('k3', A=1.002e15))", kin.edited("k3", A=1.002e15)),
    (f"K_H2 A {kin.A['K_H2']:g} -> 6.21e-09 (kin.edited('K_H2', A=6.21e-9))", kin.edited("K_H2", A=6.21e-9)),
]
CASE_MODELS = {}
print(f"\n   {'injected defect (re-solves all four reactors)':64s}{'MAD':>9}{'worst':>9}{'bias':>10}"
      f"{'MAD x_CH4':>11}{'MAD x_CO2':>11}")
print(f"   {'as published':64s}{DM['mad_conversion']:9.5f}{DM['max_dev_conversion']:9.5f}"
      f"{DM['bias_conversion']:+10.5f}{DM['mad_x_ch4']:11.5f}{DM['mad_x_co2']:11.5f}")
for lab, k in DATA_CASES:
    CASE_MODELS[lab] = solve_all(k)
    b = data_metrics(deviations(CASE_MODELS[lab]))
    for name in DM:
        brk(lab, name, b[name])
    print(f"   {lab[:64]:64s}{b['mad_conversion']:9.5f}{b['max_dev_conversion']:9.5f}"
          f"{b['bias_conversion']:+10.5f}{b['mad_x_ch4']:11.5f}{b['mad_x_co2']:11.5f}")

fig, ax = plt.subplots(figsize=(6.2, 4.4))
for T in TEMPS:
    s = res[res.temperature_K == T]
    a, c = s[s.quantity == "x_CH4"], s[s.quantity == "x_CO2"]
    ax.plot(a.value, a.model, MRK[T], color=COL[T], ms=6, mfc="none", mew=1.3, label=f"{T:.0f} K")
    ax.plot(c.value, c.model, MRK[T], color=COL[T], ms=6, alpha=0.45)
lim = [0, 1.05 * res.value.max()]
ax.plot(lim, lim, "k-", lw=0.8)
ax.plot(lim, [v + 0.005 for v in lim], "k--", lw=0.6)
ax.plot(lim, [v - 0.005 for v in lim], "k--", lw=0.6)
ax.set(xlim=lim, ylim=lim, xlabel="measured conversion (-)",
       ylabel="pymrm, parameters of Tables 5 and 6 (-)",
       title="Parity: open $x_{CH_4}$, filled $x_{CO_2}$; dashed $\\pm$0.005")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %% [markdown]
# Both equilibrium intercepts, invisible to check 2, fail every deviation claim
# here. A transposed digit in an adsorption preexponential (`K_CO`, `K_H2`) is
# *not* caught by the measurements; it is caught by check 1, which is why the
# round trip has to be sharp enough to see it. The next cell changes the seven
# preexponential factors by a factor of two, one at a time: the measurements see $K_{\mathrm{CO}}$ and $K_{\mathrm{H_2}}$ least, and doubling
# either even brings the law a little closer to them.
#
# **The activity factors quoted in Reuse are exercised here, not validated.** The
# runs they belong to have a CO₂/H₂ feed (the paper's Figures 4 and 5, and the
# fresh catalyst). The same three rate equations describe them, but this page does
# not solve that feed. The rate coefficients
# multiplied by each factor are run against *these* data, the reference-level
# runs, and the fit gets worse.

# %%
FACTOR2 = {(s, f): data_metrics(deviations(solve_all(kin.edited(s, A=f * kin.A[s]))))["mad_conversion"]
           for s in kin.A for f in (0.5, 2.0)}
print(f"   MAD with one constant multiplied by a factor (as published {DM['mad_conversion']:.5f})")
for s in kin.A:
    print(f"   {s:6s}  x 0.5: {FACTOR2[s, 0.5]:.5f}   x 2: {FACTOR2[s, 2.0]:.5f}")
SHIFT2 = {k: abs(v - DM["mad_conversion"]) for k, v in FACTOR2.items()}
WEAK = ("K_CO", "K_H2")
claims.value("mad_shift_factor2_KCO_KH2_max", max(SHIFT2[s, f] for s in WEAK for f in (0.5, 2.0)),
             note="largest change of the mean absolute deviation when K_CO or K_H2 is halved or doubled")
claims.value("mad_shift_factor2_others_min", min(v for (s, _), v in SHIFT2.items() if s not in WEAK),
             note="smallest change for a halved or doubled k1, k2, k3, K_CH4 or K_H2O")
brk("K_CO x 10 instead of x 2 (kin.edited('K_CO', A=10 * A))", "mad_shift_factor2_KCO_KH2_max",
    abs(data_metrics(deviations(solve_all(kin.edited("K_CO", A=10 * kin.A["K_CO"]))))["mad_conversion"]
        - DM["mad_conversion"]))
brk("k2 x 1.2 instead of x 0.5 (kin.edited('k2', A=1.2 * A))", "mad_shift_factor2_others_min",
    abs(data_metrics(deviations(solve_all(kin.edited("k2", A=1.2 * kin.A["k2"]))))["mad_conversion"]
        - DM["mad_conversion"]))

ACT = {}
for f, what in ((1.225, "the paper's Figures 4 and 5"), (2.246, "fresh catalyst")):
    ACT[f] = data_metrics(deviations(solve_all(replace(kin, activity=f))))["mad_conversion"]
    print(f"   k1, k2, k3 x {f:5.3f} ({what:28s}): MAD against this page's data {ACT[f]:.5f}")
    claims.value(f"mad_activity_{f:.3f}".replace(".", "p"), ACT[f],
                 note="exercised, not validated: these data are the reference-level runs")
_k1 = replace(kin, eq=(a1, b1 + 1, a2, b2))
for f in ACT:
    brk(DATA_CASES[0][0], f"mad_activity_{f:.3f}".replace(".", "p"),
        data_metrics(deviations(solve_all(replace(_k1, activity=f))))["mad_conversion"])

# %% [markdown]
# ## What pymrm adds
#
# Two questions about this rate law can be answered by running it.
#
# None of this needs pymrm as such: the same two ODEs integrate with `solve_ivp`,
# and check 4 does exactly that. What the pymrm form buys is reuse (see Reuse).
#
# **Where does the residual come from?** The deviation is not uniform: the bias
# in methane conversion grows with space time.

# %%
print("bias in x_CH4, by space time (all four temperatures)")
for i, (lo, hi) in enumerate(BINS):
    n = int(((obs.quantity == "x_CH4") & (obs.W_F >= lo) & (obs.W_F < hi)).sum())
    print(f"   W/F {lo:.2f}-{hi:.2f}:  n = {n:2d}   bias = {DM[f'bias_x_ch4_bin{i + 1}']:+.5f}")
print(f"   short over long: {DM['bias_short_over_long']:.2f}")

# How far from equilibrium is the gas? beta_i = Q_i / K_i: 1 at equilibrium, where
# the rate of reaction i vanishes.
print("\napproach to equilibrium at 848 K (beta = Q/K; 1 = equilibrated)")
RS = {T: reference_solution(kin, T, TAU_MAX, P_T, SR, HR) for T in TEMPS}


def beta_ref(k, sol, T, tau):
    """beta_I, beta_II, beta_III on the Radau dense solution ``sol`` at space time ``tau``."""
    x = sol(tau)
    return np.array(k.beta(x[0], x[1], T, P_T, SR, HR))


for tau in (0.13, 0.20, 0.28, 0.35):
    b = beta_ref(kin, RS[848.0], 848.0, tau)
    print(f"   tau = {tau:.2f}:  I {b[0]:.3f}   II {b[1]:.3f}   III {b[2]:.3f}")
b = beta_ref(kin, RS[848.0], 848.0, TAU_MAX)
print(f"   outlet {TAU_MAX:.2f}:  I {b[0]:.3f}   II {b[1]:.3f}   III {b[2]:.3f}")


def beta_long(ms, k):
    """beta_I and beta_III at every measured x_CH4 point with W/F >= LONG."""
    s = obs[(obs.quantity == "x_CH4") & (obs.W_F >= LONG)]
    return np.array([ms[r.temperature_K].beta(r.W_F) for r in s.itertuples()])


BL = beta_long(models, kin)
print(f"\nat the measured points with W/F >= {LONG}: beta_I {BL[:, 0].min():.2f} to "
      f"{BL[:, 0].max():.2f}, beta_III {BL[:, 2].min():.2f} to {BL[:, 2].max():.2f}")
claims.value("beta_I_long_min", BL[:, 0].min())
claims.value("beta_I_long_max", BL[:, 0].max())
claims.value("beta_III_long_min", BL[:, 2].min())
claims.value("beta_III_long_max", BL[:, 2].max())
_bl = beta_long(CASE_MODELS[DATA_CASES[0][0]], DATA_CASES[0][1])
for j, name in ((0, "beta_I_long"), (2, "beta_III_long")):
    brk(DATA_CASES[0][0], f"{name}_min", _bl[:, j].min())
    brk(DATA_CASES[0][0], f"{name}_max", _bl[:, j].max())

# Sensitivity: K1, K2 and K3 each multiplied by 0.95 and 1.05, at the same
# measured long-space-time points the bias is taken over, on the same grid.
def k_halfspan(k, shift=0.05):
    out = {}
    for T in TEMPS:
        s = obs[(obs.quantity == "x_CH4") & (obs.W_F >= LONG) & (obs.temperature_K == T)]
        lo, hi = (SteamReformer(replace(k, eq_factor=f), T, P_T, SR, HR, TAU_MAX, N_TAU)
                  .solve().at(s.W_F.to_numpy(), 0) for f in (1 - shift, 1 + shift))
        out[T] = float(np.mean(np.abs(hi - lo)) / 2)
    return out


HS = k_halfspan(kin)


def k_halfspan_product(k, shift=0.05):
    """The same with K1 and K2 shifted and K3 kept at their product."""
    a1, b1, a2, b2 = k.eq
    out = {}
    for T in TEMPS:
        s = obs[(obs.quantity == "x_CH4") & (obs.W_F >= LONG) & (obs.temperature_K == T)]
        lo, hi = (SteamReformer(replace(k, eq=(a1, b1 + np.log(f), a2, b2 + np.log(f))),
                                T, P_T, SR, HR, TAU_MAX, N_TAU)
                  .solve().at(s.W_F.to_numpy(), 0) for f in (1 - shift, 1 + shift))
        out[T] = float(np.mean(np.abs(hi - lo)) / 2)
    return out


HSP = k_halfspan_product(kin)
print(f"\nsensitivity of x_CH4 to a 5 % shift in every K_i, at the measured points with "
      f"W/F >= {LONG}, against the bias there")
for T in TEMPS:
    n = int(((obs.quantity == "x_CH4") & (obs.W_F >= LONG) & (obs.temperature_K == T)).sum())
    print(f"   {T:.0f} K (n = {n:2d}):  |half-span| {HS[T]:.4f}   observed bias "
          f"{DM[f'bias_long_{T:.0f}K']:+.4f}   ratio {HS[T] / DM[f'bias_long_{T:.0f}K']:.2f}")
    claims.value(f"k_halfspan_long_{T:.0f}K", HS[T])
print("   with K1 and K2 shifted and K3 = K1 K2 kept: "
      + ", ".join(f"{HSP[T]:.4f} at {T:.0f} K" for T in TEMPS))
RATIO = {T: HS[T] / DM[f"bias_long_{T:.0f}K"] for T in TEMPS}
for T in TEMPS:
    claims.value(f"k_halfspan_bias_ratio_{T:.0f}K", RATIO[T],
                 note="half-span of a 5 % shift in every K_i over the observed bias, W/F >= LONG")
# the wording below holds only while the hot pair is comparable and the cold pair is not
HOT, COLD = (823.0, 848.0), (773.0, 798.0)
claims.bound("k_halfspan_ratio_hot_min", min(RATIO[T] for T in HOT), min=0.5, basis="chosen",
             note="'the same size' at 823 and 848 K: ratio within a factor of two of 1")
claims.bound("k_halfspan_ratio_hot_max", max(RATIO[T] for T in HOT), max=2.0, basis="chosen",
             note="'the same size' at 823 and 848 K: ratio within a factor of two of 1")
claims.bound("k_halfspan_ratio_cold_max", max(RATIO[T] for T in COLD), max=0.5, basis="chosen",
             note="at 773 and 798 K the shift is under half the bias, so the argument fails")
for lab, k in DATA_CASES[:2]:
    hb = k_halfspan(k)
    for T in TEMPS:
        brk(lab, f"k_halfspan_long_{T:.0f}K", hb[T])
    bb = data_metrics(deviations(CASE_MODELS[lab]))
    rb = {T: hb[T] / bb[f"bias_long_{T:.0f}K"] for T in TEMPS}
    for T in TEMPS:
        brk(lab, f"k_halfspan_bias_ratio_{T:.0f}K", rb[T])
    brk(lab, "k_halfspan_ratio_hot_min", min(rb[T] for T in HOT))
    brk(lab, "k_halfspan_ratio_hot_max", max(rb[T] for T in HOT))
    brk(lab, "k_halfspan_ratio_cold_max", max(rb[T] for T in COLD))
_h25 = k_halfspan(kin, 0.25)
brk("a 25 % shift in every K_i instead of 5 % (k_halfspan(k, shift=0.25))",
    "k_halfspan_ratio_hot_max", max(_h25[T] / DM[f"bias_long_{T:.0f}K"] for T in HOT))
brk("a 25 % shift in every K_i instead of 5 % (k_halfspan(k, shift=0.25))",
    "k_halfspan_ratio_cold_max", max(_h25[T] / DM[f"bias_long_{T:.0f}K"] for T in COLD))

# %%
display(Markdown(
    f"A 5 % shift in the equilibrium constants moves the long-space-time predictions by "
    f"{HS[823.0]:.4f} at 823 K and {HS[848.0]:.4f} at 848 K, against observed biases of "
    f"{DM['bias_long_823K']:+.4f} and {DM['bias_long_848K']:+.4f} there (ratios "
    f"{RATIO[823.0]:.2f} and {RATIO[848.0]:.2f}): the same size. Xu and Froment do not report "
    f"the $K_i$ they used, so a 5 % error in these constants could account for most of the "
    f"residual at 823 K and all of it at 848 K. It does not show that it does: the curves the paper "
    f"prints in Figure 2, drawn with the authors' own constants, also run above the markers at "
    f"these space times, above all of them at 773 and 798 K, most at 823 K and the last one at "
    f"848 K. The cause is not established. "
    f"**At 773 and 798 K a 5 % error is not enough.** There the gas is further from "
    f"equilibrium ($\\beta_\\mathrm{{I}}$ down to {BL[:, 0].min():.2f} at the measured points), "
    f"the same shift moves the prediction by only {HS[773.0]:.4f} and {HS[798.0]:.4f}, "
    f"{RATIO[773.0]:.2f} and {RATIO[798.0]:.2f} of the biases ({DM['bias_long_773K']:+.4f} and "
    f"{DM['bias_long_798K']:+.4f}). "
    f"At short space time the bias is {DM['bias_short_over_long']:.2f} of its long-space-time "
    f"value."))

# %%
# The correlation against equilibrium constants from NIST data, and the law with those.
def k_excess(k, T):
    """Percentage by which K1 and K2 of kinetics ``k`` lie above the NIST values."""
    return [100 * (a / b - 1) for a, b in zip(k.equilibrium(T), shomate_equilibrium(shomate, T))]


def nist_metrics(rows):
    """Deviation metrics of the law with K1, K2 from Shomate ``rows`` and K3 = K1 K2."""
    k = replace(kin, eq_fun=lambda T: shomate_equilibrium(rows, T))
    return data_metrics(deviations(solve_all(k)))


def k_excess_claims(k):
    """The K1 and K2 comparisons quoted below: over the four runs, at 573 K and at 1000 K."""
    e = np.array([k_excess(k, T) for T in TEMPS])
    low, high = k_excess(k, 573.0), k_excess(k, 1000.0)
    return {"K1_over_nist_min_pct": e[:, 0].min(), "K1_over_nist_max_pct": e[:, 0].max(),
            "K2_over_nist_min_pct": e[:, 1].min(), "K2_over_nist_max_pct": e[:, 1].max(),
            "K1_below_nist_573K_pct": -low[0], "K2_below_nist_573K_pct": -low[1],
            "K1_over_nist_1000K_pct": high[0]}


KEX = k_excess_claims(kin)
print("K of the correlation against NIST, %:")
for T in (573.0, 673.0, *TEMPS, 1000.0):
    print("   {:.0f} K:  K1 {:+.1f}   K2 {:+.1f}".format(T, *k_excess(kin, T)))
for name, v in KEX.items():
    claims.value(name, v, unit="%")
_kx = k_excess_claims(replace(kin, eq=(a1, b1 + 1, a2, b2 + 1)))
for name in KEX:
    brk("both intercepts one higher (XuFroment(eq=...))", name, _kx[name])

NM = nist_metrics(shomate)
_swap = shomate.copy()
_swap.loc[(_swap.species == "CH4") & (_swap.T_min_K < 1000), "F"] = -78.64376
_nm = nist_metrics(_swap)
NIST_CLAIMS = {"mad_conversion_nist": "mad_conversion",
               **{f"bias_long_nist_{T:.0f}K": f"bias_long_{T:.0f}K" for T in TEMPS}}
for name, src in NIST_CLAIMS.items():
    claims.value(name, NM[src], note="the law with K1, K2 from NIST data")
    brk("NIST F of CH4 -76.84376 -> -78.64376", name, _nm[src])
print(f"law with NIST constants: MAD {NM['mad_conversion']:.5f} (correlation {DM['mad_conversion']:.5f}), "
      f"mean deviation {NM['bias_conversion']:+.4f} ({DM['bias_conversion']:+.4f})")
display(Markdown(
    f"**The correlation is about that far off.** Against equilibrium constants computed from NIST data it is "
    f"{KEX['K1_over_nist_min_pct']:.0f} % high in $K_1$ and {KEX['K2_over_nist_max_pct']:.0f} % high in $K_2$ at "
    f"773 to 848 K. With the NIST constants in the same law the mean absolute deviation falls from "
    f"{DM['mad_conversion']:.4f} to {NM['mad_conversion']:.4f}, and the bias at long space time from "
    + ", ".join(f"{DM[f'bias_long_{T:.0f}K']:+.4f}" for T in TEMPS) + " to "
    + ", ".join(f"{NM[f'bias_long_{T:.0f}K']:+.4f}" for T in TEMPS)
    + " at 773, 798, 823 and 848 K. Most or all of the bias at the two hotter temperatures is then gone, and less than "
      "half of it at the two colder ones. This does not show that the correlation is the cause: the rate constants were "
      "fitted with the authors' own $K_i$, which the paper does not print, and the paper's own curves run above most of "
      "the same markers."))

# %% [markdown]
# **Where does each reaction of this law stop being kinetically controlled?** In the
# law the water-gas shift comes close to equilibrium before the two reforming
# reactions do. The paper plots the measured ratio of the shift, $V(\mathrm{II})$
# (the $\beta$ of this page), against space time at 3 and 5 bar (its Figure 6) and
# states that at 10 to 15 bar it is always close to 1; Part II (AIChE J. 35(1)
# 97-103) plots all three ratios along a commercial tube (its Figure 5). The $\beta$
# values below are those of the law, not measurements. The space time at which
# each reaction reaches $\beta = 0.90$ is root-found on the Radau reference
# profile (dense output), so it carries no grid error.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
tau = np.linspace(0.005, TAU_MAX, 200)
for T in TEMPS:
    b = np.array(models[T].beta(tau)).T
    axes[0].plot(tau, b[:, 0], color=COL[T], lw=1.6, label=f"{T:.0f} K")
    axes[0].plot(tau, b[:, 2], color=COL[T], lw=1.0, ls=":")
    axes[1].plot(tau, b[:, 1], color=COL[T], lw=1.6, label=f"{T:.0f} K")
for ax, ttl in zip(axes, ["reforming: I (solid), III (dotted)", "water-gas shift: II"]):
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhline(0.90, color="k", lw=0.6, ls="--")
    ax.set(xlabel=r"$W/F^{0}_{\mathrm{CH_4}}$  (g$_\mathrm{cat}$ h / mol$_{\mathrm{CH_4}}$)",
           xlim=(0, TAU_MAX), ylim=(0, 1.05), title=ttl)
axes[0].set_ylabel(r"$\beta = Q/K$  (-), 1 = equilibrated")
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Approach to equilibrium of each reaction in the Xu-Froment law", fontsize=11)
fig.tight_layout()
plt.show()


def tau90(k, sol, T, i, tau_end=TAU_MAX):
    """Space time at which beta_i reaches 0.90 on the Radau dense solution ``sol``
    (integrated to ``tau_end``); None if the bed ends first."""
    f = lambda t: beta_ref(k, sol, T, t)[i] - 0.90   # noqa: E731
    return brentq(f, models[T].tau_c[0], tau_end, xtol=1e-12) if f(tau_end) > 0 else None


def tau90_fv(m, i):
    """The same crossing root-found on the finite-volume profile of model ``m``."""
    f = lambda t: m.beta(t)[i] - 0.90   # noqa: E731
    return brentq(f, m.tau_c[0], TAU_MAX, xtol=1e-12) if f(TAU_MAX) > 0 else None


def beta_outlet(k, sol, T):
    return beta_ref(k, sol, T, TAU_MAX)


BO = {T: beta_outlet(kin, RS[T], T) for T in TEMPS}
N90 = claims.count("tau90_crossings_in_bed", [BO[T][i] for T in TEMPS for i in range(3)],
                   0.90, min_margin=0.005,
                   note="(T, reaction) pairs with beta > 0.90 at the outlet")
TAU90 = {(T, i): tau90(kin, RS[T], T, i) for T in TEMPS for i in range(3)}
print(f"space time (g_cat h/mol_CH4) at which beta reaches 0.90, and beta at the outlet "
      f"tau = {TAU_MAX}; {N90} of 12 crossings lie in the bed")
for T in TEMPS:
    hit = [f"{TAU90[T, i]:.3f}" if TAU90[T, i] is not None else ">0.45" for i in range(3)]
    print(f"   {T:.0f} K:  I {hit[0]:6s} II {hit[1]:6s} III {hit[2]:6s}  |  beta at the outlet "
          f"{BO[T][0]:.3f}, {BO[T][1]:.3f}, {BO[T][2]:.3f}   beta_II - beta_I {BO[T][1] - BO[T][0]:+.3f}")
for T in (823.0, 848.0):
    print(f"   {T:.0f} K: the shift reaches 0.90 at {TAU90[T, 1] / TAU90[T, 0]:.2f} of the space "
          "time reforming (I) needs")
GAP = [BO[T][1] - BO[T][0] for T in TEMPS]
claims.value("beta_gap_outlet_min", min(GAP))
claims.value("beta_gap_outlet_max", max(GAP))
for T in (823.0, 848.0):
    claims.value(f"tau90_ratio_II_I_{T:.0f}K", TAU90[T, 1] / TAU90[T, 0], rtol=1e-3)
for (T, i) in ((798.0, 1), (823.0, 0), (823.0, 1), (848.0, 0), (848.0, 1), (848.0, 2)):
    claims.value(f"tau90_{('I', 'II', 'III')[i]}_{T:.0f}K", TAU90[T, i], rtol=1e-3)

# The crossings above are root-found on the Radau profile; the finite-volume
# profile runs late by its first-order grid error. The largest gap, over the
# crossings that lie in the bed, is bounded by the grid error measured above.
CROSS = [(T, i) for (T, i) in TAU90 if TAU90[T, i] is not None]
FV_GAP = max(abs(tau90_fv(models[T], i) - TAU90[T, i]) for T, i in CROSS)
print(f"largest gap between the finite-volume ({N_TAU} cells) and the Radau crossing: {FV_GAP:.1e}")
claims.bound("beta90_fv_vs_radau_max", FV_GAP, max=1e-3, basis="theory",
             note="max over the in-bed crossings of |finite volumes - Radau|, first-order grid error")
_coarse = solve_all(kin, 100)
brk("a tenth of the cells (n_tau = 100), crossings root-found on the finite-volume profile",
    "beta90_fv_vs_radau_max",
    max(abs(tau90_fv(_coarse[T], i) - TAU90[T, i]) for T, i in CROSS))

_lab, _k = DATA_CASES[1]                 # the K2 intercept: the shift's equilibrium moves
_rs = {T: reference_solution(_k, T, TAU_MAX, P_T, SR, HR) for T in TEMPS}
_bo = {T: beta_outlet(_k, _rs[T], T) for T in TEMPS}
_gap = [_bo[T][1] - _bo[T][0] for T in TEMPS]
brk(_lab, "beta_gap_outlet_min", min(_gap))
brk(_lab, "beta_gap_outlet_max", max(_gap))
brk(_lab, "tau90_crossings_in_bed", int(sum(_bo[T][i] > 0.90 for T in TEMPS for i in range(3))))
# With K2 x e most crossings move past the outlet, so the broken crossings are
# root-found on the same ODEs integrated over a bed ten times longer, where every
# beta approaches 1 and each crossing is a finite space time.
TAU_LONG = 10 * TAU_MAX
_rs_long = {T: reference_solution(_k, T, TAU_LONG, P_T, SR, HR) for T in TEMPS}
for T in (823.0, 848.0):
    t2, t1 = (tau90(_k, _rs_long[T], T, i, TAU_LONG) for i in (1, 0))
    brk(_lab, f"tau90_ratio_II_I_{T:.0f}K", t2 / t1)
for (T, i) in ((798.0, 1), (823.0, 0), (823.0, 1), (848.0, 0), (848.0, 1), (848.0, 2)):
    brk(_lab, f"tau90_{('I', 'II', 'III')[i]}_{T:.0f}K", tau90(_k, _rs_long[T], T, i, TAU_LONG))

# %%
# V(II) of the measurements: each x_CH4 marker with the x_CO2 marker of the same run.
# At 773 K the CO in the gas, x_CH4 - x_CO2, is within the digitisation error, so V(II)
# cannot be formed there.
V2_T = (798.0, 823.0, 848.0)


def shift_ratios(k, ms, dx_co=0.0):
    """Measured and computed V(II) at every paired marker of 798 to 848 K."""
    out = []
    for T in V2_T:
        a, c = (obs[(obs.quantity == q) & (obs.temperature_K == T)] for q in ("x_CH4", "x_CO2"))
        for r in a.itertuples():
            y = c.value.iloc[int(np.abs(c.W_F.to_numpy() - r.W_F).argmin())]
            out.append((k.beta(r.value + dx_co, y, T, P_T, SR, HR)[1], ms[T].beta(r.W_F)[1]))
    return np.array(out, dtype=float)


V2 = shift_ratios(kin, models)
V2_MED = np.median(V2, axis=0)
claims.value("v2_measured_median", V2_MED[0], note="paired markers at 798 to 848 K, K2 of this page")
claims.value("v2_law_median", V2_MED[1], note="the law at the same space times")
N_V2 = claims.count("v2_law_below_measured", V2[:, 1] - V2[:, 0], 0.0, above=False, min_margin=1e-4,
                    note="paired markers at which the law's V(II) is below the measured one")
_v2 = shift_ratios(_k, CASE_MODELS[_lab])
for j, name in enumerate(("v2_measured_median", "v2_law_median")):
    brk(_lab, name, float(np.median(_v2[:, j])))
brk(_lab, "v2_law_below_measured", int(np.sum(_v2[:, 1] < _v2[:, 0])))
# a CO content larger by twice the reading error of the difference of two markers
_dx = 2 * np.sqrt(2) * claims["digitisation_error_conversion"]
N_V2_CLEAR = int(np.sum(V2[:, 1] < shift_ratios(kin, models, _dx)[:, 0]))
print(f"V(II) at {len(V2)} paired markers, 798 to 848 K: measured median {V2_MED[0]:.2f}, law "
      f"{V2_MED[1]:.2f}; the law is lower at {N_V2}, by more than twice the reading error at "
      f"{N_V2_CLEAR}")
display(Markdown(
    f"**The times above are for the law.** The measured conversions at 798 to 848 K give a "
    f"$V(\\mathrm{{II}})$ with median {V2_MED[0]:.2f} against {V2_MED[1]:.2f} for the law at the "
    f"same space times, so the measurements put the shift closer to equilibrium than the law "
    f"does. This holds for the median and for a $K_2$ within 5 % of the one used here; single "
    f"markers scatter widely around 1. In the paper's estimates per temperature $k_2$ comes only from the CO₂/H₂ runs at "
    f"573 to 673 K, because in the reforming runs the shift was too close to equilibrium to "
    f"estimate it."))

# %% [markdown]
# ### The break table
#
# Every number above is registered as a claim; each row injects one defect
# through an argument or a parameter and reports what the claim becomes, and
# whether the claim's own check catches it. A row that does not catch is kept
# when it shows a check's blind spot (the intercepts in check 2, the adsorption
# preexponentials in check 5, the fourth-figure slip in check 1).

# %%
print(f"{'injected defect':<70} {'claim':<42} {'clean':>11} {'broken':>11}  caught")
for row, metric, clean, broken, caught in BREAK:
    if claims.metrics[metric]["kind"] == "bound":
        shown, br = f"(here {clean:.2g})", f"{float(broken):.3g}"
    else:
        shown, br = f"{float(clean):11.5g}", f"{float(broken):11.5g}"
    print(f"{row[:70]:<70} {metric[:42]:<42} {shown:>11} {br:>11}  {'yes' if caught else 'NO'}")
_caught = {mt for _, mt, _, _, c in BREAK if c}
_open = sorted(k for k in claims.metrics if k not in _caught and not claims.metrics[k].get("structural"))
_struct = sorted(k for k in claims.metrics if claims.metrics[k].get("structural"))
print(f"\n{len(BREAK)} rows; {len(_caught)} of {len(claims.metrics)} claims are failed by at least "
      f"one row; structural: {', '.join(_struct) or 'none'}; open: {', '.join(_open) or 'none'}")

# %% [markdown]
# ## Reuse
#
# **The kinetics on their own.** `XuFroment.rates(x_CH4, x_CO2, T, p_t, sr, hr)`
# returns $r_1, r_2, r_3$ in kmol/(kg$_\mathrm{cat}$ h) and has no dependence on
# the reactor model. `partial_pressures` is the only piece tied to the
# single-feed parameterisation; swap it for a general mole-fraction vector and
# the rate equations carry over unchanged.
#
# **Three activity levels, and only one of them is tested here.** Multiply
# $k_1, k_2, k_3$ (`XuFroment(activity=...)`) by
#
# - **1** for the steam-reforming reference level: what this page uses, what
#   Tables 5 and 6 are, and the only level the measurements on this page
#   belong to;
# - **1.225** to reproduce the paper's Figures 4 and 5 (reverse water-gas shift
#   and methanation);
# - **2.246** for fresh catalyst.
#
# The last two are **transcriptions from the paper's text that nothing on this
# page validates.** Check 5 executes them, so they are at least run, and shows
# what they do to the fit against *these* data, which is to make it worse.
# Reproducing Figures 4 and 5 would need a CO₂/H₂ feed, which the same three
# rate equations describe but this page does not solve. Treat both factors as
# unchecked.
#
# **Range.** The paper's steam-reforming runs cover 773 to 848 K and 3 to 15 bar with
# H₂/CH₄ = 1.25; this page tests the set at 10 bar and H₂O/CH₄ = 3. Industrial tubes
# go up to 1000 K at about 30 bar, so use there is an extrapolation. They also hold large
# pellets, and the paper says that the equations must then be combined with the diffusion
# limitations (p. 95): in the commercial tube of Part II the effectiveness factors of
# reactions I and III are about 0.02 over most of its length (its Figure 6), so the rates at bulk conditions are
# about 40 to 60 times too high there. `D3.1` has such a pellet model. The rates of this page
# diverge as $p_{\mathrm{H_2}}$ goes to zero, as the paper notes: give the feed some
# hydrogen (`hr` > 0; `hr=0` stops with an error).
#
# **The round trip is the check on the parameter reading, and it has a floor.**
# Check 1 measures it: a slip smaller than a row's own printed precision is
# invisible, and the worst per-row deviation also hides slips below the common
# offset described there. If you re-read these tables from your own render, compute
# with $R = 8.312$ J/(mol K) (`round_trip(rows, R=8.312e-3)`): each row as printed is
# then inside its rounding, and a ratio above 1 points to a slip.
#
# **The equilibrium constants do not come from this paper**, and check 2 cannot see their
# intercepts. Against NIST data the correlation is 5 % high in $K_1$ and 2 % high in $K_2$ at
# 773 to 848 K, 13 % and 7 % low at 573 K, and within 2 % at 1000 K; at 1153 to 1412 K it
# is 4 to 12 % low (`D3.8`). With the NIST constants
# the mean deviation here falls from 0.0017 to 0.0013 (What pymrm adds). To use them, pass
# `eq_fun=lambda T: shomate_equilibrium(shomate, T)` to `XuFroment.from_table`, with `shomate` the table loaded
# under Parameters and assumptions; below 500 K the function stops with an error. Any other
# function that returns $K_1$ (bar²) and $K_2$ works too, and check 5 is the one to re-run. Do not
# tune the constants to remove the rest of the residual: the paper's own curves run above
# most of the same markers.
#
# **Going further with the same residual.** `SteamReformer.residual` is the whole
# model. To make the tube non-isothermal, add the temperature minus the feed
# temperature as a third entry on the last axis: after the constructor set
# `self.shape = (n_tau, 3)` and call `_build_operators()` again. Put the reaction heats and the
# wall flux in `reaction`, divided by the heat-capacity flow per mole of CH₄ fed, and call `rates` there with the local temperature and `kc=None`. The class
# computes the rate and adsorption constants once, at the constructor's `T`; if they stay
# there, the solver may still converge, but to a wrong profile. To resolve the pellet, keep
# this as the bulk equation and replace the rates in `reaction` by those observed for a
# pellet. `D3.1` does this with these kinetics, for a slab model of the catalyst ring in an
# industrial tube. `B1.1` and `D1.1` treat a single first-order reaction; the closed-form
# effectiveness factor of `D1.1` does not hold for these three reversible rates. First-order upwind is enough here because the error is checked
# at the points used (check 4); a profile with a sharp front would want
# `ConvFluxTVD`.
#
# **Related pages.** `B1.1` (intraparticle diffusion and reaction, the resistance
# these intrinsic kinetics deliberately exclude), `D3.1` (these kinetics in pellets in an
# industrial tube), `C2.2` (another rate law for the same reactions), `D1.1` (fixed-bed
# models in five steps, covers `D1.4`).
#
# **Cite the source, not this page**, for the kinetics: Xu, J. and Froment, G. F.,
# *Methane steam reforming, methanation and water-gas shift: I. Intrinsic
# kinetics*, AIChE Journal **35**(1) 88-96 (1989),
# [doi:10.1002/aic.690350109](https://doi.org/10.1002/aic.690350109).

# %%
# Prose numbers: each literal as written in the Markdown above, checked against its claim.
claims.says("61", "n_measurements")                    # opening
claims.says("0.0017", "mad_conversion")                # opening
claims.says("2.7", "mad_rel_mean_pct")                 # opening
claims.says("0.0003", "mad_shift_factor2_KCO_KH2_max")   # opening
for _n in ("K1_over_nist_min_pct", "K1_over_nist_max_pct"):
    claims.says("5", _n)                               # Reuse
for _n in ("K2_over_nist_min_pct", "K2_over_nist_max_pct"):
    claims.says("2", _n)                               # Reuse
claims.says("13", "K1_below_nist_573K_pct")            # Reuse
claims.says("7", "K2_below_nist_573K_pct")             # Reuse
claims.says("2", "K1_over_nist_1000K_pct")             # Reuse
claims.says("0.0013", "mad_conversion_nist")           # Reuse
claims.says("5", "param_round_trip_rows_over_precision")   # Validation intro
claims.says("0.93", "e_precision_share_pct")           # Validation intro
claims.report();   # the semicolon keeps the notebook from echoing the payload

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
# title: "Acid-catalysed cellulose to levulinic acid (Girisuta et al.): the residence time behind the stirred tank's 76 mol %"
# description: "Rebuilds the cellulose, glucose, HMF, levulinic acid network of Girisuta, Janssen and Heeres (2007) from its printed tables, marches the batch (the plug-flow reactor in residence time) with pymrm, solves the stirred tank with newton, and finds the conversion and residence time behind the printed 76 mol %, the residence time beyond which the stirred tank passes the best plug-flow yield, and why."
# categories: [sec:C, struct:S1, tier:T1, data:tier2]
# date: 2026-12-15
# ---
#
# # Acid-catalysed cellulose to levulinic acid (Girisuta et al., 2007)
#
# **Catalog ID:** `C2.26` · **Structures:** `S1` · **Tier:** T1
#
# Girisuta, Janssen and Heeres (2007) built a model on batch experiments that turn cellulose into levulinic acid in
# dilute sulfuric acid, and calculated with it that a stirred tank (CISTR) gives a higher levulinic acid yield than a plug-flow reactor (PFR)
# "at any conversion level", up to "~76 mol %" at 150 °C, 1 M acid and 1.7 wt % cellulose. **Do not plan a reactor on
# that 76 mol % without its residence time: in the rebuilt model the stirred tank reaches it at a conversion of
# 99.849 % with a mean residence time of 13779 min, about ten days (4 to 27 days within the rounding of the printed constants), and when both reactors get the same residence time, the plug-flow
# reactor gives more from about 21 to 520 min.** All these are values of the model; the paper reports no stirred-tank
# experiment. The stirred tank leads at equal conversion also when the desired and the side reactions have equal
# orders; the different orders decide whether it can pass the best yield of the plug-flow reactor. The page marches
# the batch, which stands for the plug-flow reactor, with pymrm and solves the stirred tank with newton, both ideal
# and isothermal.
#
# <!-- Page for the refreshed layout (docs/page-infrastructure.md): index.py is the source, index.ipynb its pair. -->

# %%
# Bootstrap: the pymrm this page was checked with, and the gallery files it was
# published with. Works in a checkout, in CI and on a fresh Colab VM.
GALLERY_REF = "gallery-2027.01.01.7"  # replaced by the release tag at publication
PYMRM = ">=3.4.0,<4"  # equals meta.yaml pymrm_min_version, up to the next major
PAGE = "C2.26-girisuta-cellulose-levulinic-acid"  # equals the page directory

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
# Imports. pymrm contributes newton (every BDF2 step and the stirred-tank balances), NumJac (the BDF2 steps of the ladders; the long marches use the exact Jacobian),
# find_roots (maxima, conversions, the crossover) and observed_orders (the time-step ladders). The second routes in
# closed_form.py use numpy and scipy; studies.py holds the marches and scans that the claims and the break table share.
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from gallery_utils import load_data, load_meta, cite_data, Claims, assert_check_values
import closed_form as cf
import model as M
import studies as S

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
claims = Claims(PAGE.split("-")[0])
TIMES, _t0 = {}, [time.perf_counter()]


def lap(name):
    """Wall time since the last lap, kept for the runtime table of the last cell."""
    now = time.perf_counter()
    TIMES[name], _t0[0] = now - _t0[0], now


def md(text):
    display(Markdown(text))


# %% [markdown]
# ## Background
#
# Levulinic acid is a platform chemical that dilute-acid hydrolysis of cellulose delivers in three steps: cellulose to glucose,
# glucose to 5-hydroxymethylfurfural (HMF), HMF to levulinic and formic acid. Scheme 3 gives each step a parallel loss to
# decomposition products for cellulose and to humins for glucose and HMF. The paper fits power laws to batch data,
# takes the glucose constants from a separate study and the HMF constants from the 2006 Green Chemistry paper by the same
# authors, and uses the network to compare ideal reactors.
#
# The paper's statements this page tests (quoted from the published version, journal p. 1706):
#
# - "It is clear that the yield of LA increases with the cellulose conversion";
# - "at any conversion level, the LA yield in a CISTR is always higher than that in a PFR";
# - "The highest obtainable yield is ~76 mol % at T = 150 °C, xCEL,0 = 1.7 wt %, and CH2SO4 = 1 M using a CISTR".
#
# The question is what sits behind those statements: the conversion and the residence time of the 76 mol %, and the
# mechanism of the ranking. The sources were read from the University of Groningen repository copies of the published
# versions (journal page numbers as printed; no PDF and no page image is stored here). Glucose constants are Table 2 of the
# 2007 paper, which cites Girisuta et al., Chem. Eng. Res. Des. 84 (2006) 339: that paper is not on disk and was not consulted.

# %% [markdown]
# ## The published model
#
# For the cellulose (C), glucose (G) and HMF (H) steps, with reactant concentration $c_s$ and proton concentration $C_{H^+}$
# (2007 eqs 9-20, 2006 eqs 6-9):
#
# $$R_{1s} = k_{1s}\,c_s^{a_s},\quad R_{2s} = k_{2s}\,c_s^{b_s},\quad
# k_{js} = k_{jRs}\exp\!\Big[-\frac{E_{js}}{R}\Big(\frac1T-\frac1{T_{Rs}}\Big)\Big]\,C_{H^+}^{\alpha_s\ \text{or}\ \beta_s}.$$
#
# Batch balances (eqs 21-24): $dC_{CEL}/dt = -R_{1C}-R_{2C}$, $dC_{GLC}/dt = R_{1C}-R_{1G}-R_{2G}$,
# $dC_{HMF}/dt = R_{1G}-R_{1H}-R_{2H}$, $dC_{LA}/dt = R_{1H}$. The page adds the three by-product lumps Scheme 3 names
# (decomposition products $D_C$, humins $Hu_G$ and $Hu_H$) so that the seven concentrations sum to $C_{CEL,0}$ exactly.
# The PFR is the batch solution read at $\tau = t$ (p. 1705; the cited "eqs 29-32" contain no $t$, a wording slip).
# The CISTR (eqs 34-38) at conversion $X$ has $C_{CEL}=(1-X)C_{CEL,0}$, $\tau = X C_{CEL,0}/(R_{1C}+R_{2C})$ and
# $C_i = \tau\,(\text{formation} - R_{1i} - R_{2i})$ for glucose and HMF, $C_{LA} = \tau R_{1H}$, $\Psi_{LA} = C_{LA}/C_{CEL,0}$.
# $X$, $Y$ and $\Psi$ are fractions here (the paper prints mol %).
#
# | symbol | code | | symbol | code |
# |---|---|---|---|---|
# | $k_{1R},k_{2R},E_1,E_2$ | `k1`, `k2`, `E1`, `E2` of `closed_form.constants` | | $a,b$ | orders `a`, `b` (C, G, H) |
# | $\alpha,\beta$ | `al`, `be` (acid orders) | | $T_R$ | `TR` (175 °C cellulose, 140 °C glucose and HMF) |
# | $C_{CEL,0}$ | `C0` | | $\tau$ | `tau`, min |

# %% [markdown]
# ## Parameters and assumptions
#
# The twenty-four constants of Tables 2-4 are read as strings from `data/` for the rebuilt cellulose network. R = 8.3144e-3
# kJ/(mol K) is printed (2007 nomenclature). **CHOSEN** by this page, with the supporting printed values where available:
#
# - $T[K] = T[°C] + 273.15$ (CHOSEN).
# - $C_{H^+} = C_{H_2SO_4}$ (CHOSEN): no rate equation states it, but the 2007 paper uses it in its mass-transfer estimate (p. 1702: with a partition ratio $m$ of ~8, 0.5 M sulfuric acid gives ~4 kmol/m³ of H⁺ in the cellulose, so ~0.5 M in the water; this is our reading of an estimate). The digitised Fig. 14 of the 2006 paper supports it too (section "The data"); $C_{H^+} = 2\,C_{H_2SO_4}$ is reported without a verdict.
# - $C_{CEL,0} = 0.110$ M (1.7 wt %) and 0.50 M (7.7 wt %): eq. 8 prints no numbers, only the water content of the cellulose, ~4 wt % (p. 1697). The printed pair "0.15 M ... 30 mol %" (p. 1699) gives 0.50 M at 7.7 wt %, and 0.110 M scales that to 1.7 wt %; the band [0.09, 0.116] M is reported.
# - $E_{2H}$ = 111.3 kJ/mol in the network (2007 Table 3, the paper that carries the page) and 111 in the HMF-only rows (2006 Table 2, that model's own paper).
# - The HMF step at 150 °C. The paper included the acid-catalysed decomposition of HMF in its kinetic model "only for the high-temperature (200 °C) experiments" (p. 1701). The page keeps the step at both temperatures, as eqs 35 to 37 of the continuous-reactor model carry $R_{1H}$ and $R_{2H}$; the paper's own batch-reactor curves contain it too: the 0.1 M line of its Fig. 13 (X = 99 %) lies on the model with the HMF side reaction and visibly below the model without it (our reading of the figure).
# - `max(c, 0)` in the rates, because $c^{0.88}$ and $c^{0.98}$ have an infinite slope at zero.
# - Isothermal batch, PFR and CISTR: eqs 29-38 contain no $T(t)$. The heat-up law (eq. 5, $T_i$ = 298.15 K, $h$ = 0.596 and 0.359 per min) is used only for the Fig. 4 batch.
# - The time marches (BDF2 with a backward-Euler start), the conversion grids (0.05 to 0.95 in steps of 0.05, then 0.99, 0.995, 0.999: 22 points; a 139-point grid to $1-10^{-6}$ for monotonicity), and the equal-order variant with $k_2$ matched at $C_{ref} = C_{CEL,0}$.
# - Half-unit corners of the printed digits, and a linearised adverse corner (all 24 constants moved together, each in the damaging direction), for the robustness of the verdicts. The 2007 paper's estimates (Tables 2-4) print no covariances, so the printed standard deviations are listed but support no verdict.

# %% [markdown]
# ## The data
#
# `data/` holds the printed parameter tables (`girisuta-2007-tables-2-4.csv`, `girisuta-2006-table2.csv`, strings as printed),
# two digitised figure sets used for overlays and deviation readings (Fig. 14 of the 2006 paper, Fig. 16 of the 2007 paper: labelled digitised;
# no verdict rests on them) and `check_values.csv`, 80 values from a script that uses numpy and scipy only and none of this page's code. Each
# has a provenance sidecar.

# %%
t7 = load_data("girisuta-2007-tables-2-4.csv", page=PAGE, dtype=str)
t6 = load_data("girisuta-2006-table2.csv", page=PAGE, dtype=str)
fig14 = load_data("girisuta-2006-fig14.csv", page=PAGE)
fig16 = load_data("girisuta-2007-fig16.csv", page=PAGE)
chk = load_data("check_values.csv", page=PAGE).set_index("name")["value"]
for nm in ("girisuta-2007-tables-2-4.csv", "girisuta-2006-table2.csv", "check_values.csv"):
    print(cite_data(load_meta(nm, page=PAGE)))
P = cf.constants(t7, t6)
C0 = S.C0_DEFAULT

# G07 Table 3 against G06 Table 2: every printed entry equal except E2H
t3 = t7[t7.step == "H"].set_index("parameter")
t2 = t6.set_index("parameter")
equal_entries = [p for p in t2.index if (t2.loc[p, "estimate"], t2.loc[p, "sd"]) == (t3.loc[p, "estimate"], t3.loc[p, "sd"])]
unequal_entries = [p for p in t2.index if p not in equal_entries]
print(f"Table 3 (2007) against Table 2 (2006): {len(equal_entries)} of {len(t2)} printed entries equal; different: {unequal_entries}")
print(t7[["step", "table", "parameter", "estimate", "sd", "unit", "T_R_C"]].to_string(index=False))
lap("data")

# %% [markdown]
# ## PyMRM implementation
#
# **The batch (PFR in residence time)** is an initial-value problem in time for seven species (`model.Network`), marched with the
# variable-step BDF2 formula started by one backward-Euler step. Each implicit step is solved by `pymrm.newton`; its Jacobian is
# `pymrm.NumJac` (a pointwise system of seven coupled fields, shape `(1, 7)`), on the unknowns scaled by $C_{CEL,0}$ (pitfall P7: the
# species run from 1 down to 1e-11 of it). The Newton solve of a step starts from a positive explicit predictor and the rates
# use `max(c, 0)` (pitfall P9). `success` is checked at every step. `NumJac` perturbs a scaled unknown by $\max(10^{-6}|c|, 10^{-6})$, which is wrong for a
# species far below $10^{-6}$: the marches that run into the finite extinction of the cellulose and the HMF (orders 0.98 and 0.88 are below one)
# use the exact Jacobian of the rates instead, and the page compares the two at one state (V3). A linear multistep step keeps the
# invariant $\sum_i C_i = C_{CEL,0}$ up to round-off: that is the round-off companion.
#
# **The CISTR** is three algebraic equations in sequence (`model.Cistr`). Glucose and HMF are solved by `newton` in $\ln C$ with residuals
# relative to $C$ (the concentrations span 1e-4 of the feed), and LA follows directly from its balance. **Maxima and crossings** are roots (`pymrm.checks.find_roots`): the glucose and
# HMF maxima are roots of the kinetic right-hand side evaluated at the Hermite-interpolated state, the batch conversions are roots of $X(t) - X$, and the stirred-tank
# conversions are roots in $u = \ln(1-X)$. **Orders** come from `pymrm.checks.observed_orders` and the quoted batch values are the Richardson values of the ladders.
#
# Nothing here is beyond scipy (`solve_ivp`, `brentq`, `fsolve` do all of it, and the check values and the second routes in
# `closed_form.py` use them): the fixed-step march exists so that the time-step study has a known order.

# %%
# every row of check_values.csv from the page's own functions (closed_form.py: scipy routes, hypergeometric closed forms), before any claim
t_adv = time.perf_counter()
adv = cf.adverse(P, C0, 150.0, 1.0)
lap("adverse corners (49 scipy supremum runs)")
computed = cf.check_rows(P, C0, adv=adv["corners"])
dev_rows = assert_check_values(computed, page=PAGE)
lap("check rows")

# %%
# the stirred-tank scans and the conversions behind the printed numbers (pymrm newton and find_roots)
tc = S.test_condition(P)                                  # ladder N = 200 * 2^j, j = 0..5, to tau = 100 min at 150 C, 1 M
lap("ladder tau = 100 min (6 levels)")
f4 = {v: S.fig4_variant(P, v) for v in (None, 0.596, 0.359)}
lap("Fig. 4 batch (3 variants, 4 levels)")
s150 = S.sup_march(P)
s200 = S.sup_march(P, TC=200.0, T=2e3, lam=10.0)
sE = S.sup_march(P, equal_orders=True, levels=(800, 1600, 3200))
lap("supremum marches (150 C, 200 C, equal orders)")
cr150 = S.cistr_roots(P, C0, 150.0, 1.0, sup=s150["value"])
cr200 = S.cistr_roots(P, C0, 200.0, 1.0, sup=s200["value"])
X76, tau76 = cr150[0.76]
xs = S.at_X(P, [0.99, 0.999, X76])
lap("conversion ladder to 160 min (6 levels)")
hm = S.hmf_only(P, E2H=P["E2H_G06"])
lap("HMF-only march (4 levels)")
rk = S.ranking(P)
n_rank, n_temp, diff_rank, diff_temp = S.ranking_counts(rk)
n_dec, steps = S.mono_decreases(P)
lap("rankings and monotonicity")
print(f"X(0.76) = {X76:.9f}, tau(0.76) = {tau76:.4f} min; tau_x = {cr150['cross'][1]:.4f} min (150 C), {cr200['cross'][1]:.5f} min (200 C)")

# %% [markdown]
# ## Results
#
# ### R1. The network from the printed tables

# %%
Kt = {TC: cf.kvec(P, TC, 1.0) for TC in (150.0, 200.0)}
rows = [{"step": s, "T (C)": int(TC), "k1 (M^(1-a)/min)": Kt[TC]["k1"][i], "k2 (M^(1-b)/min)": Kt[TC]["k2"][i],
         "a": Kt[TC]["a"][i], "b": Kt[TC]["b"][i]} for TC in Kt for i, s in enumerate(cf.STEPS)]
print(pd.DataFrame(rows).set_index(["T (C)", "step"]).to_string(float_format=lambda v: f"{v:.6g}"))
md(f"Table 3 of the 2007 paper equals Table 2 of the 2006 paper in {len(equal_entries)} of {len(t2)} printed entries; the entry that differs is "
   f"{', '.join(unequal_entries)}: 111.3 against 111 kJ/mol (the page uses each in its own network, and shows the effect once below). "
   "Eq. 16 prints $E_{2C}$ in the glucose side step; Table 2 and the nomenclature give $E_{2G}$, which the page uses (the break table shows what the printed form would change).")
# selectivity of the three steps against concentration: the mechanism figure
c = np.logspace(-8, 0, 200)
K = Kt[150.0]
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for i, (s, nm) in enumerate(zip(cf.STEPS, ("cellulose (a < b)", "glucose (a < b)", "HMF (a < b)"))):
    ax.semilogx(c, [cf.sigma(K, cc, i) for cc in c], label=f"{nm}: a = {K['a'][i]:.2f}, b = {K['b'][i]:.2f}")
ax.set_xlabel("concentration of the reactant, M"); ax.set_ylabel(r"$\sigma = R_1/(R_1+R_2)$"); ax.legend(fontsize=8)
ax.set_title("Selectivity of the three steps (150 C, 1 M)"); plt.show()

# %% [markdown]
# The page traces the crossover to the order differences between the desired and the side steps (the paper notes the order difference for glucose and HMF, p. 1703, and calls the cellulose orders
# 0.98 and 1.01 "similar"): a lower order of the desired step makes its selectivity rise as the reactant is depleted. A plug-flow reactor runs at the high concentrations
# at the inlet, a stirred tank at the low outlet concentrations. The rest of the page measures what that does.
#
# **G06 and the temperature.** The 2006 paper states that "The yield at full HMF conversion is independent of the temperature" (p. 701).
# In its closed form (Validation V1) the yield at full conversion is evaluated at 98 and 181 °C.

# %%
dYinf = S.temperature_independence(P)
g06 = S.g06_values(P)
yinf = {n: g06[n] for n in g06 if "YLA_inf" in n}
f14 = S.fig14_deviations(P, fig14)
md(f"At 1 M acid and 0.1 M initial HMF the yield at full conversion changes by {abs(yinf['hmf_YLA_inf_181C_1M_0p1M_E2H111'] - yinf['hmf_YLA_inf_98C_1M_0p1M_E2H111']):.4f} "
   f"(E2H = 111) and {abs(yinf['hmf_YLA_inf_181C_1M_0p1M_E2H111p3'] - yinf['hmf_YLA_inf_98C_1M_0p1M_E2H111p3']):.4f} (111.3) between 98 and 181 °C. "
   f"Across the half-unit corners of (E1H, E2H) for both readings the largest change is {dYinf:.4f}. With "
   f"C_H+ = C_H2SO4, the model t90 deviates from the digitised solid and dotted curves (0.05 and 1 M, 140 to 195 °C) by at most {100 * f14['sd']:.1f} %. The dashed curve, labelled 0.5 M, "
   f"deviates from the model at 0.1 M by at most {100 * f14['d01']:.1f} % and at 0.5 M by {100 * f14['d05']:.0f} %: an observation from a figure reading, not a finding about the legend.")

# %% [markdown]
# ### R2. The batch (PFR) in residence time
#
# At the test condition (150 °C, 1 M, 0.110 M) the glucose and HMF maxima are roots of the kinetic right-hand side evaluated at the Hermite-interpolated state at every level of the ladder. The
# reported values are Richardson values.

# %%
gl_t, gl_Y = tc["max_GLC_t"]["value"], tc["max_GLC_Y"]["value"]
hm_t, hm_Y = tc["max_HMF_t"]["value"], tc["max_HMF_Y"]["value"]
Y99 = {}
for TC, CH in ((150.0, 1.0), (150.0, 0.1), (200.0, 1.0), (200.0, 0.1)):
    Y99[(TC, CH)] = S.pfr_at_X_scipy(P, 0.99, C0, TC, CH)
md(f"Glucose passes through a maximum of {100 * gl_Y:.2f} % at {gl_t:.2f} min and HMF through {100 * hm_Y:.3f} % at {hm_t:.2f} min. At X = 99 % the LA yield is "
   f"{100 * xs[0.99]['Y']['value']:.2f} % after {xs[0.99]['tau']['value']:.1f} min (1 M, 150 °C; 0.1 M: {100 * Y99[(150.0, 0.1)][1]:.2f} % after {Y99[(150.0, 0.1)][0]:.0f} min; "
   f"200 °C: {100 * Y99[(200.0, 1.0)][1]:.2f} % after {Y99[(200.0, 1.0)][0]:.2f} min, 0.1 M: {100 * Y99[(200.0, 0.1)][1]:.2f} % after {Y99[(200.0, 0.1)][0]:.2f} min).")

# Fig. 4 batch (200 C, 0.05 M, 0.50 M): isothermal against the eq. 5 heat-up
t_iso, Y_iso = f4[None]["t"]["value"], f4[None]["Y"]["value"]
ratio = {h: f4[h]["t"]["value"] / t_iso for h in (0.596, 0.359)}
dYh = {h: abs(f4[h]["Y"]["value"] - Y_iso) / Y_iso for h in (0.596, 0.359)}
md(f"Fig. 4 batch (200 °C, 0.05 M, 0.50 M, isothermal): glucose maximum {100 * Y_iso:.2f} % at {t_iso:.2f} min. With the eq. 5 heat-up (T_i = 298.15 K, CHOSEN) the maximum moves to "
   f"{f4[0.596]['t']['value']:.2f} min (h = 0.596 per min) and {f4[0.359]['t']['value']:.2f} min (h = 0.359): {min(ratio.values()):.2f} to {max(ratio.values()):.2f} times later, while its height moves by at most {100 * max(dYh.values()):.1f} %. "
   "Heat-up changes the peak time much more than the peak height.")
# printed measured maximum: 0.15 M, 30 mol %, at 7.7 wt %; the model above it at every variant and every C0 in the rounding band
C0_band = (0.475, 0.50, 0.525)
above = np.array([[S.glucose_max_single(P, c0, v) for c0 in C0_band] for v in (None, 0.596, 0.359)])
md(f"The paper prints a measured maximum of 0.15 M, 30 mol %, at 7.7 wt %. The model maximum is at least {100 * above.min():.2f} % across the three variants and the sampled C_CEL,0 values {C0_band} M, "
   "chosen from the rounding band of the pair 0.15 M, 30 mol %. The experimental curve could peak between samples, so this is a comparison with the reported sampled maximum.")
lap("R2 prose")
t_grid = np.logspace(-1.5, 3.3, 400)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, s, TC in zip(axs, (s150, s200), (150, 200)):
    Y = s["traj"].at(np.minimum(t_grid, s["traj"].t[-1])) / C0
    for i, nm in enumerate(("cellulose", "glucose", "HMF x 10", "LA")):
        ax.semilogx(t_grid, Y[:, i] * (10 if nm.startswith("HMF") else 1), label=nm)
    ax.set_xlabel("batch time = PFR residence time, min"); ax.set_ylabel("concentration / C_CEL,0"); ax.set_title(f"{TC} C, 1 M, 0.110 M"); ax.set_xlim(t_grid[0], 3e3 if TC == 150 else 3e2)
axs[0].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# ### R3. Fig. 16 rebuilt: the yield against conversion
#
# $\Psi_{LA}$ against $X_{CEL}$ for both reactors at 150 and 200 °C, from the march (PFR: root of $X(t) - X$) and from `newton` (CISTR). The overlay
# points are digitised from the paper's Fig. 16 (labelled; no verdict rests on them).

# %%
f16dev = S.fig16_deviation(P, fig16)
psi_c = {TC: S.cistr_curve(P, S.MONO_GRID, C0, TC) for TC in (150.0, 200.0)}
md(f"At the {len(S.X_GRID)} conversions of the grid the stirred tank is above the plug-flow reactor at {n_rank} of {2 * len(S.X_GRID)} (conversion, temperature) pairs, smallest gap {diff_rank.min():.2e}; "
   f"150 °C is above 200 °C at {n_temp} of {2 * len(S.X_GRID)} (conversion, reactor) pairs, smallest gap {diff_temp.min():.2e}. Along the {len(S.MONO_GRID)}-point grid to X = 1 - 1e-6 the stirred-tank yield "
   f"decreases at {n_dec} points (smallest step {steps.min():.2e}). The digitised points of Fig. 16 (X = 90 to 99 %) lie within {f16dev:.2f} points of the rebuilt curves (a reading).")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
Xp = {TC: 1.0 - s["traj"].y[:, 0] / C0 for TC, s in ((150, s150), (200, s200))}
for TC, s, col in ((150, s150, "C0"), (200, s200, "C1")):
    Yp = s["traj"].y[:, 3] / C0
    ok = (Xp[TC] > 0.01) & (Xp[TC] < 1 - 1e-6) & (np.arange(len(Yp)) > 1)
    pc = psi_c[float(TC)]
    axs[0].plot(Xp[TC][ok], Yp[ok], "-", color=col, label=f"PFR {TC} C")
    axs[0].plot(S.MONO_GRID, pc["psi"], "--", color=col, label=f"CISTR {TC} C")
    axs[1].loglog(1 - Xp[TC][ok], Yp[ok], "-", color=col); axs[1].loglog(1 - S.MONO_GRID, pc["psi"], "--", color=col)
    g = fig16[fig16.T_C == TC]
    for ax, xx in ((axs[0], g.X_CEL_percent / 100.0), (axs[1], 1 - g.X_CEL_percent / 100.0)):
        ax.plot(xx, g.Psi_LA_PFR_percent / 100.0, "o", ms=4, color=col, mfc="none"); ax.plot(xx, g.Psi_LA_CISTR_percent / 100.0, "s", ms=4, color=col, mfc="none")
axs[0].axhline(0.76, color="k", lw=0.8, ls=":"); axs[0].set_xlabel("cellulose conversion X"); axs[0].set_ylabel(r"$\Psi_{LA}$"); axs[0].legend(fontsize=8)
axs[1].set_xlabel("1 - X (log)"); axs[1].invert_xaxis(); axs[1].set_ylabel(r"$\Psi_{LA}$ (log)"); axs[1].set_title("open markers: digitised Fig. 16")
plt.tight_layout(); plt.show()

# %% [markdown]
# ### R4. The yield against residence time: the message
#
# The paper compares the reactors at equal conversion. A design asks for yield at a residence time. The PFR yield is the batch yield at $\tau = t$; the CISTR yield is the parametric curve
# $(\tau(X), \Psi(X))$. The PFR yield approaches the batch-yield supremum as residence time increases. The intermediates are asserted below $10^{-13}\,C_{CEL,0}$ at the end of the marches.
# The stirred-tank yield crosses the PFR supremum at the residence time $\tau_x$, found from $\Psi_{CISTR}(X) = \Psi_{PFR,\max}$.

# %%
sup150, sup200, supE_v = s150["value"], s200["value"], sE["value"]
print(f"intermediates left at the end of the marches: {s150['left']:.1e}, {s200['left']:.1e}, {sE['left']:.1e} of C_CEL,0 (150 C, 200 C, equal orders)")
Ke = cf.kvec(cf.modify(P, C0, equal_orders=True), 150.0, 1.0)
pe = S.cistr_curve(P, S.MONO_GRID, C0, 150.0, equal_orders=True)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, TC, s, cr, col in ((axs[0], 150, s150, cr150, "C0"), (axs[1], 200, s200, cr200, "C1")):
    tt = np.logspace(-1, np.log10(s["traj"].t[-1]), 500)
    ax.semilogx(tt, s["traj"].at(tt)[:, 3] / C0, "-", color=col, label="PFR (batch)")
    pc = psi_c[float(TC)]
    ax.semilogx(pc["tau"], pc["psi"], "--", color=col, label="CISTR")
    ax.axhline(s["value"], color="k", lw=0.7, ls=":"); ax.axvline(cr["cross"][1], color="k", lw=0.7, ls=":")
    ax.set_xlabel("residence time, min"); ax.set_ylabel(r"$\Psi_{LA}$"); ax.set_title(f"{TC} C: PFR maximum and the crossover residence time"); ax.set_ylim(0, 0.9)
axs[0].axvline(tau76, color="r", lw=0.7, ls="-.")
tt = np.logspace(-1, 4.3, 400)
axs[0].semilogx(tt, sE["traj"].at(np.minimum(tt, sE["traj"].t[-1]))[:, 3] / C0, "-", color="C2", lw=0.8, label="equal orders: PFR")
axs[0].semilogx(pe["tau"], pe["psi"], "--", color="C2", lw=0.8, label="equal orders: CISTR"); axs[0].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %%
psi999 = float(S.cistr_curve(P, [0.999], C0)["psi"][0])
pfr_at76 = xs[X76]
md(f"**The 76 mol % of the stirred tank needs X = {100 * X76:.3f} % and a residence time of {tau76:.0f} min ({tau76 / 1440:.1f} days) at 150 °C, 1 M, 0.110 M.** A PFR at that conversion gives {100 * pfr_at76['Y']['value']:.2f} % in {pfr_at76['tau']['value']:.0f} min, "
   f"and at most {100 * sup150:.2f} % at any residence time (in the model; the paper states 60 mol % as its highest measured yield, in a batch at this condition, p. 1696, and its Fig. 9 shows measured yields up to about 66 mol %, our reading). The 76 mol % is a model value: the paper reports batch experiments only. The stirred tank crosses that yield at τ_x = {cr150['cross'][1]:.1f} min ({cr150['cross'][1] / 60:.1f} h; X = {100 * cr150['cross'][0]:.2f} %). At 200 °C: PFR maximum {100 * sup200:.2f} %, τ_x = {cr200['cross'][1]:.2f} min. "
   f"For the paper's \"about 76 mol %\" read as 75.5 to 76.5 %, the conversion runs from {100 * cr150[0.755][0]:.3f} to {100 * cr150[0.765][0]:.3f} % and the residence time from {cr150[0.755][1]:.0f} to {cr150[0.765][1]:.0f} min. "
   f"The paper states that the yield increases with the conversion, and in its Fig. 16a the stirred-tank curve runs into the right-hand edge of the axis at 75 to 78 mol % (our reading; the frame hides its end); it prints neither the conversion nor the residence time for it. "
   f"In the rebuilt model the CISTR yield passes 76 mol % at X = {100 * X76:.3f} % and τ = {tau76:.0f} min and is {100 * psi999:.2f} % at X = 0.999 (no decrease along the 139-point conversion grid), "
   "so in the rebuilt model 76 mol % is a point on a rising curve and not a maximum in the conversion.")
adv_c = adv["corners"]
ms_c0 = {c0: S.message_set(P, c0, temps=(150.0,))[150.0] for c0 in (0.09, 0.116)}
ms_h2 = S.message_set(P, temps=(150.0,), H_factor=2)[150.0]
ms_e2 = S.message_set(P, temps=(150.0,), E2H=P["E2H_G06"])[150.0]
md(f"Robustness at 150 °C. Half-unit rounding of the 24 printed constants, moved together in the damaging direction (a linearised corner, not a bound): X(76 %) {100 * adv_c['X76_low']:.2f} %, τ(76 %) {adv_c['tau76_low']:.0f} min at the low corner; "
   f"τ_x from {adv_c['taux_low']:.1f} to {adv_c['taux_high']:.1f} min. At C_CEL,0 = 0.116 and 0.09 M, τ_x is {ms_c0[0.116]['taux']:.1f} and {ms_c0[0.09]['taux']:.1f} min, respectively. "
   f"E2H = 111 in the network: τ_x = {ms_e2['taux']:.2f} min. With C_H+ = 2 C_H2SO4 (reported, no verdict) τ_x = {ms_h2['taux']:.1f} min and τ(76 %) = {ms_h2['tau76']:.0f} min.")
lap("R4 and robustness")
win = S.equal_tau_window(P, C0)
md(f"At equal residence time and 150 °C the plug-flow reactor is ahead of the stirred tank from {win['t_lo']:.1f} to {win['t_hi']:.1f} min, by up to {100 * win['gap_max']:.1f} points (near {win['t_gap']:.0f} min); "
   f"beyond {win['t_hi']:.1f} min the stirred tank is ahead. The paper compares the two at equal conversion only.")
lap("equal residence time")

# %% [markdown]
# **Verdicts**, each with its margin printed; a miss is recorded and never re-windowed. Rules fixed in the plan, after a planning computation (the windows 420 to 600 min and [1.85, 2.05] included):
# (a) X(0.76) > 0.99 and τ(0.76) > 1440 min at the printed values and at the adverse-low half-unit corner;
# (b) one crossover found in each nominal root search at 150 and 200 °C, and 420 min < τ_x(150 °C) < 600 min at the printed values and at both adverse corners;
# (c) Ψ_CISTR strictly increasing along the 139-point grid (zero decreases), at both temperatures;
# (d) in the equal-order variant (derived below) Ψ_CISTR(X) stays below σ_C σ_G σ_H at every conversion of the grid, so that no crossover exists.

# %%
def verdict_a(X, tau, Xl, taul):
    """(a): the four inequalities and the smallest distance to their thresholds (relative)."""
    ok = bool(X > 0.99 and tau > 1440.0 and Xl > 0.99 and taul > 1440.0)
    return ok, min((X - 0.99) / 0.99, (tau - 1440.0) / 1440.0, (Xl - 0.99) / 0.99, (taul - 1440.0) / 1440.0)


def verdict_b(taux, lo, hi):
    """(b): 420 < tau_x < 600 at the nominal value and both corners; the smallest relative distance to 420 or 600."""
    v = np.array([taux, lo, hi])
    return bool(np.all((v > 420.0) & (v < 600.0))), float(np.min(np.minimum((v - 420.0) / 420.0, (600.0 - v) / 600.0)))


va, va_margin = verdict_a(X76, tau76, adv_c["X76_low"], adv_c["tau76_low"])
vb, vb_margin = verdict_b(cr150["cross"][1], adv_c["taux_low"], adv_c["taux_high"])
Qe = cf.modify(P, C0, equal_orders=True)
psi_e, tau_e, K_e = S.cistr_psi(P, C0, 150.0, 1.0, equal_orders=True)
prod_e = cf.equal_order_sup(K_e)
below_e = prod_e - np.array([psi_e(x) for x in S.X_GRID])
md(f"(a) {'holds' if va else 'FAILS'}: X(0.76) = {X76:.6f} and τ(0.76) = {tau76:.0f} min at the printed values, {adv_c['X76_low']:.5f} and {adv_c['tau76_low']:.0f} min at the low corner (smallest relative distance to a threshold {va_margin:.3f}). "
   f"(b) The 150 °C time window {'holds' if vb else 'FAILS'}: τ_x = {cr150['cross'][1]:.1f} min with corners {adv_c['taux_low']:.1f} and {adv_c['taux_high']:.1f} min (smallest relative distance to 420 or 600 min: {vb_margin:.3f}). The nominal searches recorded {cr150['n_cross']} root(s) at 150 °C and {cr200['n_cross']} at 200 °C. "
   f"(c) {'holds' if n_dec == 0 else 'FAILS'}: {n_dec} decreases along the 139-point grid at both temperatures; Ψ_CISTR = {100 * psi_c[150.0]['psi'][-1]:.2f} % at X = 1 - 1e-6, still rising. "
   f"(d) {'holds' if (below_e > 0).all() else 'FAILS'}: σ_C σ_G σ_H = {prod_e:.5f}, Ψ_CISTR(0.999) = {psi_e(0.999):.5f}, margin {below_e[-1]:.2e}, and no crossover.")

# %% [markdown]
# **Why the stirred tank can pass the best plug-flow yield.** For a step with selectivity $\sigma(c) = 1/(1 + (k_2/k_1)\,c^{\,b-a})$, a lower order of the desired step ($a < b$) makes
# $\sigma$ rise as $c \to 0$. In the equal-order variant (CHOSEN to isolate the order effect: $b := a$ in every step and $k_2$ rescaled by $C_{ref}^{\,b-a}$ with
# $C_{ref} = C_{CEL,0}$, so that $R_2$ is unchanged at the feed) each $\sigma_s = k_{1s}/(k_{1s}+k_{2s})$ is a constant, the PFR supremum is exactly
# $\sigma_C\sigma_G\sigma_H$ (derived here: the loss ratio does not depend on concentration) and the CISTR yield is
# $\Psi = \sigma_H(\tau R_{1G} - C_{HMF})/C_0 < \sigma_H\sigma_G(\tau R_{1C} - C_{GLC})/C_0 < \sigma_C\sigma_G\sigma_H X < \sigma_C\sigma_G\sigma_H$ for every finite $\tau$ (hypothesis: equal orders within each step, any $k_2$).
# So in that variant the stirred tank never reaches the best the PFR can give, and the crossover cannot exist: verdict (d).
# For the printed orders ($a_C = 0.98 < b_C = 1.01$, $a_G = 1.09 < b_G = 1.30$, $a_H = 0.88 < b_H = 1.23$) each selectivity tends to 1 as the concentration tends to zero, so $\Psi_{CISTR} \to 1$
# as $X \to 1$. This is a property of the fitted power law far below the fitted concentrations (the cellulose factor goes as $((1-X)C_{CEL,0})^{0.03}$). It puts the extrapolated supremum at the boundary $X \to 1$.
# The paper states that the yield increases with the conversion and calls ~76 mol % the highest obtainable yield in a CISTR; on the rebuilt model the CISTR yield keeps rising along the conversion grid (verdict (c)), so in the rebuilt model 76 mol % is a point on a rising curve and not a maximum in the conversion.
#
# **Basis of the comparison.** The ranking of the paper is at equal conversion (CHOSEN basis of R3). At equal residence time (the basis of R4; the paper does not compare there) R4 plots both yields
# and reports $\tau_x$, where the stirred-tank yield crosses the PFR supremum.

# %%
lead_eq = S.lead_summary(P, C0, equal_orders=True)
lead_pr = S.lead_summary(P, C0, temps=(150.0,))
lead_eq_all = np.concatenate([lead_eq["by_T"][TC]["lead"] for TC in (150.0, 200.0)])
X_lead = S.X_GRID[lead_eq["imax150"]]
i999 = len(S.X_GRID) - 1
md(f"**The paper's ranking at equal conversion does not need the order differences.** In the equal-order variant ($b := a$ in every step, $k_2$ matched to the printed value at the feed concentration $C_{{CEL,0}}$) "
   f"the stirred tank still leads at {lead_eq['count'] // 2} of {len(S.X_GRID)} conversions at each temperature, by at most {100 * lead_eq['max150']:.1f} points (150 °C, X = {X_lead:.2f}). "
   f"At X = 0.80 it has the longer residence time ({lead_eq['tau_cistr80']:.0f} against {lead_eq['tau_pfr80']:.0f} min) and leaves less glucose unreacted "
   f"({100 * lead_eq['glc_cistr80']:.1f} against {100 * lead_eq['glc_pfr80']:.1f} % of the feed). The printed orders raise the lead at X = 0.80 from {100 * lead_eq['lead80']:.1f} to {100 * lead_pr['lead80']:.1f} points "
   f"and at X = 0.999 from {100 * lead_eq['by_T'][150.0]['lead'][i999]:.1f} to {100 * lead_pr['by_T'][150.0]['lead'][i999]:.1f} points. "
   "What the order differences decide is whether the stirred tank reaches the best plug-flow yield (verdict (d)).")
lap("lead at equal conversion")

# %% [markdown]
# ## Validation
#
# Each item can fail; the number is printed.
#
# - **V1 analytical.** The 2006 paper's HMF-only network has a closed form (derived here with the Gauss hypergeometric function; the paper integrates numerically). Started with HMF only (140 °C, 1 M, 0.1 M), the page's full-network march must reproduce the closed-form $t_{90}$ and $Y_{LA}(X = 0.9)$ (Richardson, window 1e-8). The extinction time and the yield at full conversion come from the closed form only: the march cannot resolve a finite extinction.
# - **V2 theorem.** The equal-order PFR supremum from the march against $\sigma_C\sigma_G\sigma_H$ (window 1e-8). With equal orders the selectivity split is constant at every step, so the march reproduces the product of the step selectivities to round-off; checked at the production step.
# - **V3 time-step ladder** at the test condition, $\tau$ = 100 min, N = 200 · 2^j, j = 0..5: the orders of C_CEL in [1.95, 2.05] and of C_LA in [1.85, 2.05] (every order of the quantity; windows fixed before the run); Richardson C_LA within 1e-8 of the check row; round-off companion $\max|\sum y - C_0|/C_0$ at most 1e-13 at every level and at least 100 times below the finest C_LA difference. The orders of C_GLC and C_HMF are printed for the $\tau$ = 100 min ladder and not judged. The NumJac Jacobian against the exact one at one state.
# - **V4 stirred tank.** `newton` in ln C against bracketed root finding (`brentq`) on the 22-point conversion grid (window 1e-10). The conversions and residence times at the three target yields are checked separately against the check table.
# - **V5 conversion.** $\tau$ and $Y_{LA}$ at X = 0.99, 0.999 and X(0.76) from `find_roots` on the march against the conversion-domain integration (eqs 29-32 with $dt/dX = C_0/(R_{1C}+R_{2C})$; window 1e-8).

# %%
def maxrel(pairs):
    return max(S.rel(a, b) for a, b in pairs)


K_NAMES = [n for n in chk.index if n.startswith(("k1", "k2")) and n.endswith("_1M")]
v1_t = S.rel(hm["t90"]["value"], chk["hmf_t90_min_140C_1M_0p1M"])
v1_Y = S.rel(hm["Y90"]["value"], chk["hmf_YLA_X90_140C_1M_0p1M"])
v1_closed = cf.hmf_closed(cf.kvec(cf.modify(P, E2H=P["E2H_G06"]), 140.0, 1.0), 0.1, 0.9)
v2 = S.rel(sE["value"], cf.equal_order_sup(Ke))
orders = {nm: tc[nm]["orders"] for nm in ("CEL", "GLC", "HMF", "LA")}
levels = tc["levels"]
v3_rich = S.rel(tc["LA"]["value"], chk["pfr_LA_over_C0_tau100"])
comp = max(tc["companion"].values())
la_diff = abs(tc["LA"]["by_level"][levels[-1]] - tc["LA"]["by_level"][levels[-2]])
ladder_tab = pd.DataFrame({"N": levels, "C_CEL/C0": [tc["CEL"]["by_level"][n] for n in levels], "C_GLC/C0": [tc["GLC"]["by_level"][n] for n in levels],
                           "C_HMF/C0": [tc["HMF"]["by_level"][n] for n in levels], "C_LA/C0": [tc["LA"]["by_level"][n] for n in levels],
                           "max|sum y - C0|/C0": [tc["companion"][n] for n in levels]}).set_index("N")
print(ladder_tab.to_string(float_format=lambda v: f"{v:.10g}"))
display(pd.DataFrame({k: np.round(v, 3) for k, v in orders.items()}, index=[f"{levels[i]}-{levels[i + 2]}" for i in range(len(orders["CEL"]))]).rename_axis("levels"))
net_j, K_j = S.network(P, 150.0, 1.0, C0)
tr_j = net_j.march(M.uniform_grid(10.0, 400))
y_j = tr_j.y[-1]
src = lambda u: (net_j.f(C0 * u.reshape(7), 10.0) / C0).reshape(1, 7)
J_num = net_j.numjac(src, (y_j / C0).reshape(1, 7))[1].toarray()
J_exact = net_j.jacobian(y_j, 10.0)
v3_jac = float(np.abs(J_num - J_exact).max() / np.abs(J_exact).max())
v4 = max(max(S.rel(S.cistr_curve(P, [x], C0)["psi"][0], cf.cistr(K, C0, x)["psi"]), S.rel(S.cistr_curve(P, [x], C0)["tau"][0], cf.cistr(K, C0, x)["tau"])) for x in S.X_GRID)
xd = {X: cf.pfr_x_domain(K, C0, X) for X in (0.99, 0.999, X76)}
v5 = max(max(S.rel(xs[X]["tau"]["value"], xd[X][0]), S.rel(xs[X]["Y"]["value"] * C0, xd[X][1])) for X in xd)
md(f"V1: t90 deviates from the closed form by {v1_t:.1e} and Y(X = 0.9) by {v1_Y:.1e} (closed form {v1_closed[1]:.6f} min and {v1_closed[0]:.6f}; hypergeometric form and quadrature agree to {abs(v1_closed[0] / cf.hmf_closed(cf.kvec(cf.modify(P, E2H=P['E2H_G06']), 140.0, 1.0), 0.1, 0.9)[2] - 1):.1e}). "
   f"V2: the equal-order PFR supremum {sE['value']:.9f} deviates from σ_C σ_G σ_H = {cf.equal_order_sup(Ke):.9f} by {v2:.1e}. "
   f"V3: the orders of C_CEL are {', '.join(f'{o:.3f}' for o in orders['CEL'])} and of C_LA {', '.join(f'{o:.3f}' for o in orders['LA'])} (C_GLC and C_HMF are in the table, not judged); "
   f"Richardson C_LA deviates from the check row by {v3_rich:.1e}; the round-off companion is at most {comp:.1e}, the finest C_LA difference {la_diff:.1e}; the NumJac Jacobian differs from the exact one by {v3_jac:.1e} (relative to its largest entry) at τ = 10 min. "
   f"V4: newton against brentq on the {len(S.X_GRID)}-point grid: {v4:.1e}. V5: the conversion-domain integration against the march at X = 0.99, 0.999 and X(0.76): {v5:.1e}.")
lap("validation")

# %% [markdown]
# ### Claims and the break table
#
# Every number above is a claim with a break row that moves it, or is labelled structural. A row injects a defect through a call argument or a parameter
# (never by editing a result): the six constants of the network (`eq16_as_printed`, `H_factor`, `E2H`, `k2RG`, the orders and activation energies), a heat-up
# argument, or a defect in one route only (the march, `newton`, the conversion-domain integration, the exact Jacobian), which is what moves a route gap. A row on a shortened ladder is compared with the undefected shortened ladder.
# The break rows for the R4 supremum use scipy LSODA, as do the robustness values, to keep the page's runtime short. The equal-order validation break reruns the march.

# %%
ROWS = ["eq. 16 as printed (E2C in k2G)", "C_H+ = 2 C_H2SO4", "E2H = 120 kJ/mol", "k2RG = 0.0131 (one printed unit high)",
        "no heat-up (T_i = T_oven)", "slow heat-up (h = 0.15 per min)", "k2RG = 0.020", "k2RG = 0.0013",
        "orders of the glucose and HMF steps swapped", "E1 and E2 swapped for cellulose and glucose",
        "equal orders in all three steps", "equal orders in the cellulose step only",
        "march only: a_H = 0.89", "march only: b_H = a_H + 0.01", "newton only: a_G = 1.10", "conversion-domain route only: k1RC = 0.411",
        "backward-Euler steps instead of BDF2", "decomposition lump left out of the invariant", "exact Jacobian only: a_H = 0.89", "desired orders above the side orders: a_G = 2.0 (b_G = 1.09), a_H = 1.6 (b_H = 0.88)"]
claims.define_rows(ROWS)
R = {i: ROWS[i] for i in range(len(ROWS))}

# ---- R1
claims.bound("r1_k_dev", maxrel((computed[n], chk[n]) for n in K_NAMES), max=1e-11, basis="tolerance", note="12 rate constants against the check table (rtol 1e-11)")
claims.exact("r1_table3_equal", len(equal_entries), structural=True, note="entries of 2007 Table 3 equal to 2006 Table 2 as printed strings: a comparison of printed text no row can move")
claims.exact("r1_table3_total", len(t2), structural=True, note="entries of 2006 Table 2")
G06_NAMES = list(g06)
claims.bound("r1_g06_dev", maxrel((g06[n], chk[n]) for n in G06_NAMES), max=1e-11, basis="tolerance", note="four t90, the extinction time and four yields at full conversion against the check table")
claims.bound("r1_g06_dYinf", dYinf, max=0.01, basis="chosen", note="window of the 2006 statement 'independent of the temperature', fixed before the run: 0.01 in yield")
claims.value("r1_fig14_dev_solid_dotted", f14["sd"], rtol=0.05, unit="-", note="digitised reading; evidence only")
claims.value("r1_fig14_dev_dashed_as_0p1", f14["d01"], rtol=0.05, unit="-", note="digitised reading; evidence only")
claims.value("r1_fig14_dev_dashed_as_0p5", f14["d05"], rtol=0.05, unit="-", note="digitised reading; evidence only")
# ---- R2
r2_pairs = [(tc["max_GLC_t"]["value"], chk["pfr_GLC_max_t_min"]), (tc["max_GLC_Y"]["value"], chk["pfr_GLC_max_over_C0"]),
            (tc["max_HMF_t"]["value"], chk["pfr_HMF_max_t_min"]), (tc["max_HMF_Y"]["value"], chk["pfr_HMF_max_over_C0"]),
            (f4[None]["t"]["value"], chk["fig4_GLC_max_t_min_isothermal"]), (f4[None]["Y"]["value"], chk["fig4_GLC_max_over_C0_isothermal"]),
            (f4[None]["HMF"]["value"], chk["fig4_HMF_max_over_C0_isothermal"])]
for h in (0.596, 0.359):
    r2_pairs += [(f4[h]["t"]["value"], chk[f"fig4_GLC_max_t_min_h{h:g}"]), (f4[h]["Y"]["value"], chk[f"fig4_GLC_max_over_C0_h{h:g}"])]
claims.bound("r2_max_dev", maxrel(r2_pairs), max=1e-8, basis="tolerance", note="Richardson values of the 4 test-condition and 7 Fig. 4 maxima against the check table")
claims.value("r2_glc_max_Y", gl_Y, rtol=1e-4); claims.value("r2_glc_max_t", gl_t, rtol=1e-4)
claims.value("r2_hmf_max_Y", hm_Y, rtol=1e-4); claims.value("r2_hmf_max_t", hm_t, rtol=1e-4)
for (TC, CH), (t99, y99) in Y99.items():
    tag = f"{int(TC)}C_{CH:g}M".replace(".", "p")
    claims.value(f"r2_Y99_{tag}", y99, rtol=1e-4); claims.value(f"r2_t99_{tag}", t99, rtol=1e-4)
claims.bound("r2_heatup_time_ratio_min", min(ratio.values()), min=2.0, basis="chosen", note="heat-up moves the glucose maximum at least twice as late; window fixed before the run")
claims.bound("r2_heatup_height_move_max", max(dYh.values()), max=0.02, basis="chosen", note="heat-up moves the glucose maximum height by at most 2 %; window fixed before the run")
claims.bound("r2_model_above_printed_min", above.min(), min=0.305, basis="chosen", note="the printed 0.15 M, 30 mol % rounds to at most 0.305; 9 model maxima (3 variants x 3 C0)")
# ---- R3 and (c)
claims.count("r3_rank_equal_X", diff_rank, 0.0, min_margin=1e-4, relative=False, note="CISTR above PFR at 22 conversions x 2 temperatures")
claims.count("r3_rank_temperature", diff_temp, 0.0, min_margin=1e-4, relative=False, note="150 C above 200 C at 22 conversions x 2 reactors")
claims.count("c_decreases", steps, 0.0, min_margin=1e-5, above=False, relative=False, note="decreases of Psi_CISTR along the 139-point grid at 150 and 200 C")
claims.value("c_psi_X999", psi999, rtol=1e-6)
claims.value("r3_fig16_dev_points", f16dev, rtol=0.05, note="digitised reading; evidence only")
# ---- (a), (b), (d)
a_pairs = [(cr150[0.755][0], chk["cistr_X_at_psi75p5"]), (cr150[0.755][1], chk["cistr_tau_min_at_psi75p5"]), (X76, chk["cistr_X_at_psi76"]),
           (tau76, chk["cistr_tau_min_at_psi76"]), (cr150[0.765][0], chk["cistr_X_at_psi76p5"]), (cr150[0.765][1], chk["cistr_tau_min_at_psi76p5"])]
claims.bound("a_dev", maxrel(a_pairs), max=1e-10, basis="tolerance", note="X and tau at Psi = 0.755, 0.76, 0.765 against the check table")
claims.value("a_X76", X76, rtol=1e-6); claims.value("a_tau76", tau76, rtol=1e-6)
claims.value("a_X755", cr150[0.755][0], rtol=1e-6); claims.value("a_tau755", cr150[0.755][1], rtol=1e-6)
claims.value("a_X765", cr150[0.765][0], rtol=1e-6); claims.value("a_tau765", cr150[0.765][1], rtol=1e-6)
claims.value("a_pfr_Y_at_X76", pfr_at76["Y"]["value"], rtol=1e-6); claims.value("a_pfr_tau_at_X76", pfr_at76["tau"]["value"], rtol=1e-6)
claims.exact("a_verdict", va, margin=va_margin, min_margin=0.005, note="X(0.76) > 0.99 and tau(0.76) > 1440 min at the printed values and the adverse-low corner")
claims.value("a_X76_low_corner", adv_c["X76_low"], rtol=1e-6); claims.value("a_tau76_low_corner", adv_c["tau76_low"], rtol=1e-6)
claims.value("a_X76_high_corner", adv_c["X76_high"], rtol=1e-6); claims.value("a_tau76_high_corner", adv_c["tau76_high"], rtol=1e-6)
claims.exact("b_roots_150", cr150["n_cross"]); claims.exact("b_roots_200", cr200["n_cross"])
claims.value("b_taux_150", cr150["cross"][1], rtol=1e-6); claims.value("b_taux_200", cr200["cross"][1], rtol=1e-6)
claims.bound("b_dev", maxrel([(cr150["cross"][1], chk["cross_tau_min_150C"]), (cr200["cross"][1], chk["cross_tau_min_200C"])]), max=1e-6, basis="tolerance", note="tau_x against the check table (rtol 1e-6)")
claims.exact("b_window", vb, margin=vb_margin, min_margin=0.05, note="420 min < tau_x < 600 min at the printed values and both adverse corners")
claims.value("b_taux_low_corner", adv_c["taux_low"], rtol=1e-6); claims.value("b_taux_high_corner", adv_c["taux_high"], rtol=1e-6)
claims.count("d_below_count", below_e, 0.0, min_margin=1e-4, relative=False, note="equal-order variant: sigma_C sigma_G sigma_H minus Psi_CISTR at the 22 conversions")
claims.value("d_margin_X999", below_e[-1], rtol=1e-4)
claims.count("w1_eq_lead_count", lead_eq_all, 0.0, min_margin=1e-4, relative=False, note="equal-order variant: stirred-tank yield above plug-flow yield at the 22 conversions x 2 temperatures (k2 matched at the feed concentration)")
claims.value("w1_eq_lead_max150", lead_eq["max150"], rtol=1e-4, note="largest equal-order lead at 150 C (X = 0.80), fraction of the feed")
claims.value("m3_tau_lo", win["t_lo"], rtol=1e-4, note="residence time at which the stirred tank falls behind the plug-flow reactor at equal residence time, 150 C")
claims.value("m3_tau_hi", win["t_hi"], rtol=1e-4, note="residence time beyond which the stirred tank is ahead at equal residence time, 150 C")
claims.value("m3_gap_max", win["gap_max"], rtol=1e-4, note="largest plug-flow lead at equal residence time, fraction of the feed")
claims.value("w1_lead_X80_printed", lead_pr["lead80"], rtol=1e-4, note="lead at X = 0.80 and 150 C with the printed orders, fraction of the feed")
claims.value("w1_eq_lead_X999", lead_eq["by_T"][150.0]["lead"][i999], rtol=1e-3, note="lead at X = 0.999 and 150 C with equal orders, fraction of the feed")
claims.value("w1_lead_X999_printed", lead_pr["by_T"][150.0]["lead"][i999], rtol=1e-4, note="lead at X = 0.999 and 150 C with the printed orders, fraction of the feed")
claims.value("a_tau76_low_days", adv_c["tau76_low"] / 1440, rtol=1e-6, note="residence time of the 76 mol % at the low rounding corner, days")
claims.value("a_tau76_high_days", adv_c["tau76_high"] / 1440, rtol=1e-6, note="residence time of the 76 mol % at the high rounding corner, days")
# ---- R4 and its robustness
claims.value("r4_sup_150", sup150, rtol=1e-6); claims.value("r4_sup_200", sup200, rtol=1e-6)
claims.bound("r4_sup_dev", maxrel([(sup150, chk["pfr_YLA_sup_150C"]), (sup200, chk["pfr_YLA_sup_200C"])]), max=1e-8, basis="tolerance", note="Richardson supremum of the march against the check table")
claims.value("r4_taux_C0_lo", ms_c0[0.116]["taux"], rtol=1e-6); claims.value("r4_taux_C0_hi", ms_c0[0.09]["taux"], rtol=1e-6)
claims.value("r4_taux_H2", ms_h2["taux"], rtol=1e-6); claims.value("r4_tau76_H2", ms_h2["tau76"], rtol=1e-6)
claims.value("r4_taux_E2H111", ms_e2["taux"], rtol=1e-6)
# ---- V1 to V5
claims.bound("v1_t90_dev", v1_t, max=1e-8, basis="tolerance", note="HMF-only march (Richardson) against the closed form")
claims.bound("v1_Y90_dev", v1_Y, max=1e-8, basis="tolerance", note="HMF-only march (Richardson) against the closed form")
claims.bound("v2_dev", v2, max=1e-8, basis="tolerance", note="equal-order PFR supremum by the march against the product of selectivities")
for nm in ("CEL", "LA"):
    lo, hi = (1.95, 2.05) if nm == "CEL" else (1.85, 2.05)
    claims.bound(f"v3_{nm.lower()}_order_min", orders[nm].min(), min=lo, max=hi, basis="theory", note="BDF2 is second order; window fixed before the run, applied to every order of the quantity")
    claims.bound(f"v3_{nm.lower()}_order_max", orders[nm].max(), min=lo, max=hi, basis="theory", note="BDF2 is second order; window fixed before the run, applied to every order of the quantity")
claims.bound("v3_rich_dev", v3_rich, max=1e-8, basis="tolerance", note="Richardson C_LA at tau = 100 min against the check table")
claims.bound("v3_companion", comp, max=1e-13, basis="tolerance", note="round-off companion max|sum y - C0|/C0 over the ladder")
claims.bound("v3_companion_margin", la_diff / comp, min=100.0, basis="chosen", note="finest C_LA difference over the companion: the orders are not fitted to round-off")
claims.bound("v3_jac_dev", v3_jac, max=1e-4, basis="tolerance", note="NumJac forward differences against the exact Jacobian, relative to its largest entry")
claims.bound("v4_dev", v4, max=1e-10, basis="tolerance", note="newton in ln C against brentq, Psi and tau on the 22 conversions")
claims.bound("v5_dev", v5, max=1e-8, basis="tolerance", note="march (Richardson) against the conversion-domain integration, tau and C_LA at three conversions")

# %% [markdown]
# **Break table.** Each row below runs the study of its claims once with the defect injected through the argument named in its label.

# %%
CHK_SHORT = S.SHORT
F4_SHORT = (400, 800, 1600)
tc_s0 = S.sub_study(tc, CHK_SHORT)                 # the undefected shortened ladders: the first levels of the production ladders
f4_s0 = {v: S.sub_study(f4[v], F4_SHORT) for v in f4}
shifted = lambda x0, d, u: x0 + (d - u)
rec = claims.breaks


def row(i, targets):
    """Record the claims of row ``i``: ``targets`` maps claim name to the value the claim takes under the defect."""
    for name, v in targets.items():
        rec(R[i], name, v)


# row 0: eq. 16 as printed
kd = S.k_values(P, C0, eq16_as_printed=True)
ms = S.message_set(P, C0, eq16_as_printed=True)
t_d = S.test_condition(P, levels=CHK_SHORT, eq16_as_printed=True)
row(0, {"r1_k_dev": maxrel((kd[n], chk[n]) for n in K_NAMES), "b_taux_150": ms[150.0]["taux"], "b_taux_200": ms[200.0]["taux"],
        "b_dev": maxrel([(ms[150.0]["taux"], chk["cross_tau_min_150C"]), (ms[200.0]["taux"], chk["cross_tau_min_200C"])]),
        "v3_rich_dev": S.rel(t_d["LA"]["value"], tc_s0["LA"]["value"])})
# row 1: C_H+ = 2 C_H2SO4
g2 = S.g06_values(P, H_factor=2)
f2 = S.fig14_deviations(P, fig14, H_factor=2)
ms2 = S.message_set(P, C0, H_factor=2)
t99_2 = {key: S.pfr_at_X_scipy(P, 0.99, C0, key[0], key[1], H_factor=2)[0] for key in Y99}
t99_tg = {f"r2_t99_{int(TC)}C_{CH:g}M".replace(".", "p"): t99_2[(TC, CH)] for (TC, CH) in Y99}
row(1, {**t99_tg, "r1_g06_dev": maxrel((g2[n], chk[n]) for n in G06_NAMES), "r1_fig14_dev_solid_dotted": f2["sd"], "r1_fig14_dev_dashed_as_0p1": f2["d01"],
        "r1_fig14_dev_dashed_as_0p5": f2["d05"], "b_window": verdict_b(ms2[150.0]["taux"], adv_c["taux_low"], adv_c["taux_high"])[0]})
# row 2: E2H = 120
row(2, {"r1_g06_dYinf": S.temperature_independence(P, E2H=120.0)})
# row 3: k2RG = 0.0131 on the shortened ladders
t_k = S.test_condition(P, levels=CHK_SHORT, k2RG=0.0131)
f4_k = {None: S.fig4_variant(P, None, levels=F4_SHORT, k2RG=0.0131)}
pairs_k = [(t_k["max_GLC_t"]["value"], tc_s0["max_GLC_t"]["value"]), (t_k["max_GLC_Y"]["value"], tc_s0["max_GLC_Y"]["value"]),
           (t_k["max_HMF_t"]["value"], tc_s0["max_HMF_t"]["value"]), (t_k["max_HMF_Y"]["value"], tc_s0["max_HMF_Y"]["value"])]
for v in f4_k:
    pairs_k += [(f4_k[v]["t"]["value"], f4_s0[v]["t"]["value"]), (f4_k[v]["Y"]["value"], f4_s0[v]["Y"]["value"]), (f4_k[v]["HMF"]["value"], f4_s0[v]["HMF"]["value"])]
y99_k = {key: S.pfr_at_X_scipy(P, 0.99, C0, key[0], key[1], k2RG=0.0131) for key in Y99}
y99_0 = {key: S.pfr_at_X_scipy(P, 0.99, C0, key[0], key[1]) for key in Y99}
tg = {"r2_max_dev": maxrel(pairs_k),
      "r2_glc_max_Y": shifted(gl_Y, t_k["max_GLC_Y"]["value"], tc_s0["max_GLC_Y"]["value"]), "r2_glc_max_t": shifted(gl_t, t_k["max_GLC_t"]["value"], tc_s0["max_GLC_t"]["value"]),
      "r2_hmf_max_Y": shifted(hm_Y, t_k["max_HMF_Y"]["value"], tc_s0["max_HMF_Y"]["value"]), "r2_hmf_max_t": shifted(hm_t, t_k["max_HMF_t"]["value"], tc_s0["max_HMF_t"]["value"])}
for (TC, CH) in Y99:
    tag = f"{int(TC)}C_{CH:g}M".replace(".", "p")
    tg[f"r2_t99_{tag}"] = shifted(Y99[(TC, CH)][0], y99_k[(TC, CH)][0], y99_0[(TC, CH)][0])
    tg[f"r2_Y99_{tag}"] = shifted(Y99[(TC, CH)][1], y99_k[(TC, CH)][1], y99_0[(TC, CH)][1])
row(3, tg)
# row 4: no heat-up
f4_n = {h: S.fig4_variant(P, h, levels=F4_SHORT, Ti=200.0 + cf.K0) for h in (0.596,)}
row(4, {"r2_heatup_time_ratio_min": min(f4_n[h]["t"]["value"] / f4_s0[None]["t"]["value"] for h in f4_n)})
# row 5: slow heat-up
f4_h = S.fig4_variant(P, 0.15, levels=F4_SHORT)
row(5, {"r2_heatup_height_move_max": abs(f4_h["Y"]["value"] - f4_s0[None]["Y"]["value"]) / f4_s0[None]["Y"]["value"]})
# row 6: k2RG = 0.020 against the printed 30 mol %
row(6, {"r2_model_above_printed_min": min(S.glucose_max_single(P, c0, v, k2RG=0.020) for v in (None, 0.596, 0.359) for c0 in C0_band)})
# row 7: k2RG = 0.0013, the message
ms7_all = S.message_set(P, C0, k2RG=0.0013)
ms7 = ms7_all[150.0]
W7 = S.equal_tau_window(P, C0, k2RG=0.0013)
ms7_h2 = S.message_set(P, C0, temps=(150.0,), H_factor=2, k2RG=0.0013)[150.0]
y76_7 = S.pfr_at_X_scipy(P, ms7["X76"], C0, k2RG=0.0013)
adv7 = cf.adverse(cf.modify(P, C0, k2RG=0.0013), C0, 150.0, 1.0)["corners"]
va7 = verdict_a(ms7["X76"], ms7["tau76"], adv7["X76_low"], adv7["tau76_low"])
row(7, {"a_X76": ms7["X76"], "a_tau76": ms7["tau76"], "a_X755": ms7["X755"], "a_tau755": ms7["tau755"], "a_X765": ms7["X765"], "a_tau765": ms7["tau765"],
        "a_dev": maxrel([(ms7["X755"], chk["cistr_X_at_psi75p5"]), (ms7["tau755"], chk["cistr_tau_min_at_psi75p5"]), (ms7["X76"], chk["cistr_X_at_psi76"]),
                         (ms7["tau76"], chk["cistr_tau_min_at_psi76"]), (ms7["X765"], chk["cistr_X_at_psi76p5"]), (ms7["tau765"], chk["cistr_tau_min_at_psi76p5"])]),
        "a_verdict": va7[0], "a_pfr_Y_at_X76": y76_7[1], "a_pfr_tau_at_X76": y76_7[0], "a_X76_low_corner": adv7["X76_low"], "a_tau76_low_corner": adv7["tau76_low"], "a_X76_high_corner": adv7["X76_high"], "a_tau76_high_corner": adv7["tau76_high"],
        "b_taux_low_corner": adv7["taux_low"], "b_taux_high_corner": adv7["taux_high"], "r4_sup_150": ms7["sup"],
        "r4_sup_200": ms7_all[200.0]["sup"],
        "r4_sup_dev": maxrel([(ms7["sup"], chk["pfr_YLA_sup_150C"]), (ms7_all[200.0]["sup"], chk["pfr_YLA_sup_200C"])]),
        "r4_taux_C0_lo": S.message_set(P, 0.116, temps=(150.0,), k2RG=0.0013)[150.0]["taux"], "r4_taux_C0_hi": S.message_set(P, 0.09, temps=(150.0,), k2RG=0.0013)[150.0]["taux"],
        "r4_taux_H2": ms7_h2["taux"], "r4_tau76_H2": ms7_h2["tau76"],
        "r4_taux_E2H111": S.message_set(P, C0, temps=(150.0,), E2H=P["E2H_G06"], k2RG=0.0013)[150.0]["taux"],
        "w1_eq_lead_max150": S.lead_summary(P, C0, temps=(150.0,), equal_orders=True, k2RG=0.0013)["max150"],
        "w1_lead_X80_printed": S.lead_summary(P, C0, temps=(150.0,), k2RG=0.0013)["lead80"],
        "w1_eq_lead_X999": S.lead_summary(P, C0, temps=(150.0,), equal_orders=True, k2RG=0.0013)["by_T"][150.0]["lead"][i999],
        "w1_lead_X999_printed": S.lead_summary(P, C0, temps=(150.0,), k2RG=0.0013)["by_T"][150.0]["lead"][i999],
        "a_tau76_low_days": adv7["tau76_low"] / 1440, "a_tau76_high_days": adv7["tau76_high"] / 1440,
        "m3_tau_lo": W7["t_lo"], "m3_tau_hi": W7["t_hi"], "m3_gap_max": W7["gap_max"]})
lap("break rows 0-7")
# row 8: orders of the glucose and HMF steps swapped
r8 = S.ranking(P, C0, swap_orders_GH=True)
n8, _, d8, _ = S.ranking_counts(r8)
nd8, st8 = S.mono_decreases(P, C0, swap_orders_GH=True)
row(8, {"r3_rank_equal_X": n8, "c_decreases": nd8, "r3_fig16_dev_points": S.fig16_deviation(P, fig16, C0, swap_orders_GH=True),
        "c_psi_X999": S.cistr_curve(P, [0.999], C0, swap_orders_GH=True)["psi"][0]})
# row 9: E1 and E2 swapped for cellulose and glucose
r9 = S.ranking(P, C0, swap_E_CG=True)
row(9, {"r3_rank_temperature": S.ranking_counts(r9)[1]})
# row 10: equal orders everywhere (no crossover)
ms10 = S.message_set(P, C0, equal_orders=True)
row(10, {"b_roots_150": ms10[150.0]["n_cross"], "b_roots_200": ms10[200.0]["n_cross"]})
# row 11: equal orders in the cellulose step only
psi_c11, _, K_c11 = S.cistr_psi(P, C0, 150.0, 1.0, equal_orders_C_only=True)
prod_c11 = cf.equal_order_sup(K_c11)
v11 = prod_c11 - np.array([psi_c11(x) for x in S.X_GRID])
row(11, {"d_below_count": int(np.sum(v11 > 0)), "d_margin_X999": v11[-1]})
# row 12: march only, a_H = 0.89 (the closed form keeps 0.88)
h12 = S.hmf_only(P, levels=(200, 400, 800), E2H=P["E2H_G06"], aH=0.89)
h12_0 = S.hmf_only(P, levels=(200, 400, 800), E2H=P["E2H_G06"])
row(12, {"v1_t90_dev": S.rel(h12["t90"]["value"], v1_closed[1]), "v1_Y90_dev": S.rel(h12["Y90"]["value"], v1_closed[0])})
# row 13: march only, b_H = a_H + 0.01 inside the equal-order variant
s13 = S.sup_march(P, levels=(800, 1600, 3200), equal_orders=True, bH_variant=P["H"]["a"] + 0.01)
row(13, {"v2_dev": S.rel(s13["value"], cf.equal_order_sup(Ke))})
# row 14: newton only, a_G = 1.10
cs14 = S.cistr_curve(P, S.X_GRID, C0, aG=1.10)
row(14, {"v4_dev": max(max(S.rel(cs14["psi"][i], cf.cistr(K, C0, x)["psi"]), S.rel(cs14["tau"][i], cf.cistr(K, C0, x)["tau"])) for i, x in enumerate(S.X_GRID))})
# row 15: conversion-domain route only, k1RC = 0.411
K15 = cf.kvec(cf.modify(P, C0, k1RC=0.411), 150.0, 1.0)
xd15 = {X: cf.pfr_x_domain(K15, C0, X) for X in (0.99, 0.999, X76)}
row(15, {"v5_dev": max(max(S.rel(xs[X]["tau"]["value"], xd15[X][0]), S.rel(xs[X]["Y"]["value"] * C0, xd15[X][1])) for X in xd15)})
# row 16: backward Euler everywhere
t16 = S.test_condition(P, levels=CHK_SHORT, scheme="BE")
row(16, {"v3_cel_order_min": t16["CEL"]["orders"].min(), "v3_cel_order_max": t16["CEL"]["orders"].max(),
         "v3_la_order_min": t16["LA"]["orders"].min(), "v3_la_order_max": t16["LA"]["orders"].max()})
# row 17: the decomposition lump left out of the invariant
t17 = S.test_condition(P, levels=CHK_SHORT, drop_lump_D=True)
c17 = max(t17["companion"].values())
row(17, {"v3_companion": c17, "v3_companion_margin": abs(t17["LA"]["by_level"][CHK_SHORT[-1]] - t17["LA"]["by_level"][CHK_SHORT[-2]]) / c17})
# row 18: exact Jacobian only, a_H = 0.89
net18, _ = S.network(P, 150.0, 1.0, C0, aH=0.89)
row(18, {"v3_jac_dev": float(np.abs(J_num - net18.jacobian(y_j, 10.0)).max() / np.abs(J_exact).max())})
# row 19: b := a in every step, then a_G and a_H raised alone, so the desired steps of glucose and HMF have higher orders than their side steps
l19 = S.lead_summary(P, C0, equal_orders=True, aG=2.0, aH=1.6)
row(19, {"w1_eq_lead_count": int(sum(np.sum(l19["by_T"][TC]["lead"] > 0) for TC in (150.0, 200.0)))})
lap("break rows 8-19")

# %% [markdown]
# ## What pymrm adds
#
# `pymrm.newton` solves every BDF2 step, with a `pymrm.NumJac` Jacobian on the ladders that stay above 1e-6 of C_CEL,0 and the exact Jacobian on the marches that reach the finite extinction (NumJac's perturbation is a fixed 1e-6 for unknowns below 1, and the scaled species fall to about 1e-20); `newton` in ln C with an analytic derivative solves the stirred-tank balances. scipy LSODA gives the PFR supremum of the adverse corners, the robustness values and the break rows; the scipy event route gives the X = 99 % values at 0.1 M and at 200 °C.
#
# `pymrm.checks.find_roots` locates the maxima, the conversions, X(76 %) and the crossover as roots (and returns no root where the equal-order variant has none);
# `pymrm.checks.observed_orders` reads the time-step ladders. The network is stiff (the HMF time scale is about 1 min against 24 min for cellulose at 150 °C) and not Lipschitz at zero
# (orders 0.88 and 0.98): that is what pitfalls P9 and P7 are about, and why the page starts each Newton solve from a positive predictor, scales the unknowns by $C_{CEL,0}$ and uses
# the exact Jacobian where species fall to 1e-20. **Nothing here is beyond scipy**: `solve_ivp`, `fsolve` and `brentq` do all of it, and the check values and `closed_form.py` use them. The fixed-step
# march exists so that the time-step study has a known order, and pymrm contributes the checked roots and the observed orders.

# %% [markdown]
# ## Reuse
#
# To rebuild the network for other power-law constants, replace the two printed-table CSVs (same columns) and call `closed_form.constants`. `studies.sup_march` marches to T = 2e4 min, enough at 150 °C and 1 M; for slower rates (lower temperature or acid concentration) raise `T` until the returned `left` is small, because the plug-flow maximum is reached only once the intermediates are used up (the function warns when `left` exceeds 1e-6). Every break row is a call argument of `closed_form.modify`
# or of a study in `studies.py`. The page's conclusions are for ideal isothermal reactors and a pseudo-homogeneous power-law model, are not design numbers, and say nothing about fructose or other feedstocks.
# Related pages: `B3.9` (lumped competing paths and heat-up), `C1.5` (power laws and Arrhenius at printed precision), `C2.11` (selectivity), `C2.7` (CSTR against PFR), `C2.8` (reaction networks), `C2.13`.
#
# **Limits.** The residence times are those of an ideal CISTR and PFR with $C_{H^+} = C_{H_2SO_4}$ and $C_{CEL,0}$ = 0.110 M (both CHOSEN); $\Psi_{CISTR} \to 1$ is a power-law extrapolation to vanishing concentrations and no prediction; the digitised points are a reading;
# the glucose constants are the 2007 paper's Table 2 as printed, from a paper not consulted; the HMF constants come from experiments at 98 to 181 °C (2006 abstract, p. 701), so the HMF step at 200 °C extrapolates them.

# %%
md("Runtime split (seconds, this machine): " + ", ".join(f"{k} {v:.1f}" for k, v in TIMES.items()) + f"; total {sum(TIMES.values()):.0f}.")

# %%
# Claims: prints every registered number, writes agreement.json for CI, and
# raises when a claim fails its own check or has no break row.
claims.report();   # the semicolon keeps the notebook from echoing the payload
